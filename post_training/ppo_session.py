"""Live recurrent action sampling and complete-episode rollout collection."""
from __future__ import annotations

import copy
import time
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.storage import RolloutStorage

from data_collection.data_loader import MinMaxNormalizer
from training.decoder_inputs import normalize_decoder_state
from training.interpolator import normalize_pose
from post_training.rewards import REWARD_VERSION, RewardConfig, placed_blocks, reward_components


def bound_orientation(previous, target, limit):
    previous = normalize_pose(np.r_[np.zeros(3), previous])[3:]
    target = normalize_pose(np.r_[np.zeros(3), target])[3:]
    dot = float(np.dot(previous, target))
    if dot < 0:
        target, dot = -target, -dot
    omega = float(np.arccos(np.clip(dot, -1., 1.)))
    if omega < 1e-9:
        return previous
    fraction = min(1., limit / (2 * omega))
    result = (np.sin((1 - fraction) * omega) * previous + np.sin(fraction * omega) * target) / np.sin(omega)
    return result / np.linalg.norm(result)


class RolloutSession:
    def __init__(self, checkpoint, tokenizer, actor, critic, config=RewardConfig(), device='cpu'):
        self.checkpoint, self.actor, self.critic, self.config, self.device = checkpoint, actor, critic, config, device
        self.reference = copy.deepcopy(tokenizer).to(device).eval()
        self.normalizer = MinMaxNormalizer(checkpoint['normalization'])
        if 'desired_pressure' not in checkpoint['action_names']:
            raise ValueError('PPO pressure reward requires a checkpoint with desired_pressure')
        self.reset()

    def reset(self):
        self.actor.reset(hidden_state=torch.zeros(1, 1, self.actor.rnn.rnn.hidden_size, device=self.device))
        self.reference_hidden = None
        self.previous_command = None
        self.previous_orientation = None
        self.pending = None
        self.transitions = []
        self.tick_index = 0
        self.start_time = None
        self.last_time = None
        self.generation = None
        self.reward_totals = {}
        self.nonzero_reward_count = 0
        self.records = []
        self.telemetry = {}
        self.previous_observed_force = None
        self.zero_contact_events = 0
        self.penalized_contact_losses = 0
        self.last_zero_contact_time = None
        self.latest_reward = self.latest_reward_target = self.latest_reward_force = self.latest_reward_time = None
        self.latest_contact_loss_penalty = None
        self.last_penalty_time = None

    def _reference(self, latent, condition):
        with torch.no_grad():
            output, self.reference_hidden = self.reference.decode_steps(
                torch.as_tensor(latent, dtype=torch.float32, device=self.device).reshape(1, 1, -1),
                torch.as_tensor(condition, dtype=torch.float32, device=self.device).reshape(1, 1, -1),
                self.reference_hidden)
        values = output[0, 0].cpu().numpy()
        unpacked, offset = {}, 0
        for key in self.checkpoint['action_names']:
            dim = self.checkpoint['action_dims'][key]
            unpacked[key] = self.normalizer.denormalize(key, self.checkpoint['sampling']['actions'][key][0],
                                                        values[offset:offset + dim])
            offset += dim
        return {'pose': normalize_pose(unpacked['desired_pose_7d']),
                'gripper': float(unpacked['gripper_q_des'][0]),
                'pressure': float(unpacked['desired_pressure'][0])}

    def step(self, simulation_time, generation, state, latent):
        """Complete the prior transition, then sample the next command."""
        if self.start_time is None:
            self.start_time, self.generation = simulation_time, generation
        if generation != self.generation:
            raise ValueError('reset or missing decoder ticks invalidated episode')
        if simulation_time - self.start_time >= 15.0:
            return None, 'timeout'
        if self.last_time is not None and not 0 < simulation_time - self.last_time <= .05:
            raise ValueError('reset or missing decoder ticks invalidated episode')
        self.last_time = simulation_time
        tick_index = self.tick_index
        self.tick_index += 1
        forces = [float(np.asarray(state[k]).item()) for k in ('left_fingertip_force', 'right_fingertip_force')]
        current_force = max(forces)
        zero_event = (self.previous_observed_force is not None and
                      self.previous_observed_force > self.config.contact_record_threshold_n and current_force == 0.0)
        if zero_event:
            self.zero_contact_events += 1
            self.last_zero_contact_time = simulation_time
        self.previous_observed_force = current_force
        self.telemetry = {'updated_at_unix': time.time(), 'simulation_time': simulation_time,
                          'left_force': forces[0], 'right_force': forces[1], 'measured_force': current_force,
                          'contact_threshold': self.config.contact_record_threshold_n,
                          'next_action_recorded': current_force > self.config.contact_record_threshold_n,
                          'recorded_transitions': len(self.transitions),
                          'last_transition_recorded': False, 'last_reward': self.latest_reward,
                          'reward_target': self.latest_reward_target, 'reward_force': self.latest_reward_force,
                          'reward_time': self.latest_reward_time, 'current_target': None,
                          'force_error': (None if self.latest_reward_target is None else
                                          self.latest_reward_force - self.latest_reward_target),
                          'episode_reward': sum(self.reward_totals.values()),
                          'nonzero_reward_count': self.nonzero_reward_count,
                          'last_contact_loss_penalty': self.latest_contact_loss_penalty,
                          'last_penalty_time': self.last_penalty_time,
                          'penalized_contact_losses': self.penalized_contact_losses,
                          'reward_version': REWARD_VERSION,
                          'zero_contact_events': self.zero_contact_events,
                          'last_zero_contact_time': self.last_zero_contact_time}
        blocks = {key: state[key + '_position'] for key in ('rectangle_1', 'rectangle_2')}
        placed = placed_blocks(blocks, self.config)
        if self.pending is not None:
            p = self.pending
            measured = {'position': state['current_pose_7d'][:3],
                        'gripper': float(np.asarray(state['gripper_q']).item()),
                        'forces': [float(np.asarray(state[k]).item()) for k in ('left_fingertip_force', 'right_fingertip_force')]}
            position = np.asarray(p['state']['position'][:2], dtype=np.float64)
            in_destination = any(np.linalg.norm(position - np.asarray(slot, dtype=np.float64))
                                 <= self.config.destination_tolerance_m for slot in self.config.destination_slots)
            penalized_loss = zero_event and not in_destination
            reward, components = reward_components(measured['forces'], p['reference']['pressure'], self.config,
                                                    contact_loss_outside_destination=penalized_loss)
            for name, value in components.items():
                self.reward_totals[name] = self.reward_totals.get(name, 0.0) + value
            transition = p['transition']
            transition.rewards = torch.tensor([reward], dtype=torch.float32, device=self.device)
            transition.dones = torch.tensor([len(placed) == 2], device=self.device)
            self.transitions.append(transition)
            if reward != 0.0:
                self.nonzero_reward_count += 1
            if penalized_loss:
                self.penalized_contact_losses += 1
                self.latest_contact_loss_penalty = components['contact_loss']
                self.last_penalty_time = simulation_time
            self.latest_reward, self.latest_reward_target = reward, p['reference']['pressure']
            self.latest_reward_force, self.latest_reward_time = current_force, simulation_time
            self.telemetry.update(last_transition_recorded=True, last_reward=reward,
                                  reward_target=p['reference']['pressure'],
                                  reward_force=current_force, reward_time=simulation_time,
                                  force_error=current_force - p['reference']['pressure'],
                                  episode_reward=sum(self.reward_totals.values()),
                                  nonzero_reward_count=self.nonzero_reward_count,
                                  last_contact_loss_penalty=self.latest_contact_loss_penalty,
                                  last_penalty_time=self.last_penalty_time,
                                  penalized_contact_losses=self.penalized_contact_losses,
                                  recorded_transitions=len(self.transitions))
            self.records.append({'simulation_time': p['time'], 'next_simulation_time': simulation_time,
                                 'generation': generation, 'latent': p['latent'].tolist(),
                                 'decoder_input': p['condition'].tolist(), 'hidden': p['hidden'].tolist(),
                                 'sampled_action': p['sample'].tolist(), 'command': p['command'].tolist(),
                                 'command_orientation': p['orientation'].tolist(),
                                 'log_probability': float(transition.actions_log_prob.item()),
                                 'value': float(transition.values.item()), 'state': p['state'],
                                 'reference': {'pose': p['reference']['pose'].tolist(),
                                               'gripper': p['reference']['gripper'],
                                               'pressure': p['reference']['pressure']},
                                 'next_state': {'position': np.asarray(measured['position']).tolist(),
                                                'gripper': measured['gripper'], 'forces': measured['forces'],
                                                'blocks': {k: np.asarray(v).tolist() for k, v in blocks.items()}},
                                 'reward': reward, 'reward_components': components, 'reward_version': REWARD_VERSION,
                                 'contact_loss_outside_destination': penalized_loss,
                                 'in_destination_zone': in_destination})
            self.pending = None
        if len(placed) == 2:
            return None, 'success'
        condition = normalize_decoder_state(state, self.checkpoint['decoder_schema'])
        reference = self._reference(latent, condition)
        self.telemetry['current_target'] = reference['pressure']
        if self.previous_command is None:
            self.previous_command = np.r_[state['current_pose_7d'][:3], float(np.asarray(state['gripper_q']).item())]
            self.previous_orientation = normalize_pose(state['current_pose_7d'])[3:]
        decoder_input = np.r_[latent, condition].astype(np.float32)
        obs = TensorDict({'decoder': torch.as_tensor(decoder_input, device=self.device).reshape(1, -1),
                          'critic': torch.as_tensor(np.r_[decoder_input, self.previous_command], dtype=torch.float32,
                                                    device=self.device).reshape(1, -1)}, batch_size=[1])
        contact = max(forces) > self.config.contact_record_threshold_n
        transition = RolloutStorage.Transition() if contact else None
        if transition is not None:
            transition.observations = obs
            transition.hidden_states = (self.actor.get_hidden_state().detach().clone(), None)
            transition.tick_index = tick_index
        with torch.no_grad():
            sampled_action = self.actor(obs, stochastic_output=True).detach()
            if transition is not None:
                transition.actions = sampled_action
                transition.actions_log_prob = self.actor.get_output_log_prob(sampled_action).detach()
                transition.distribution_params = tuple(p.detach().clone() for p in self.actor.output_distribution_params)
                transition.values = self.critic(obs).detach()
        sample = sampled_action[0].cpu().numpy()
        gmin, gmax = self.checkpoint['normalization']['gripper_q_des']
        target_position = reference['pose'][:3]
        target_gripper = float(sample[0] * np.where(np.abs(gmax - gmin) < 1e-8, 1, gmax - gmin).item() + gmin.item())
        delta = target_position - self.previous_command[:3]
        norm = np.linalg.norm(delta)
        if norm > self.config.max_position_delta_m:
            delta *= self.config.max_position_delta_m / norm
        command = np.r_[self.previous_command[:3] + delta,
                        np.clip(target_gripper, max(0, self.previous_command[3] - self.config.max_gripper_delta),
                                min(1, self.previous_command[3] + self.config.max_gripper_delta))]
        if transition is not None:
            self.pending = {'transition': transition, 'reference': reference, 'command': command,
                            'time': simulation_time, 'latent': np.asarray(latent).copy(),
                            'condition': condition.copy(), 'hidden': transition.hidden_states[0].cpu().numpy(),
                            'sample': sample.copy(), 'state': {'position': np.asarray(state['current_pose_7d']).tolist(),
                            'gripper': float(np.asarray(state['gripper_q']).item()), 'forces': forces}}
        self.previous_command = command.copy()
        self.previous_orientation = bound_orientation(self.previous_orientation, reference['pose'][3:],
                                                      self.config.max_orientation_delta_rad)
        if self.pending is not None:
            self.pending['orientation'] = self.previous_orientation.copy()
        pose = np.r_[command[:3], self.previous_orientation]
        return (pose, float(command[3]), reference['pressure']), None
