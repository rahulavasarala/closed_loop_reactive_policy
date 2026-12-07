#!/usr/bin/env python3
"""Fine-tune the fast decoder using successful live MuJoCo rollouts and RSL-RL."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'training'))

import redis
import numpy as np
import yaml
from high_level_controller.markovian_expert import ExpertPolicy, Phase, PolicyConfig
from post_training.ppo_batch import PPOBatchTrainer
from post_training.ppo_core import make_models
from post_training.ppo_session import RolloutSession
from post_training.rewards import REWARD_VERSION, RewardConfig
from training.inference_runner import main as run_inference
from training.gui_helpers import build_fields

COMMAND_KEY = 'inference_runner::command'
STATUS_KEY = 'inference_runner::status'
RESET_KEY = 'sim::franka::reset'
GENERATION_KEY = 'sim::franka::reset_generation'
FORCE_KEYS = ('sim::franka::left_fingertip_force', 'sim::franka::right_fingertip_force')
CHECKPOINT_INTERVAL = 5


class TrainingHook:
    """Coordinate sequential episodes without moving PPO logic into MuJoCo."""
    def __init__(self, output, attempts, iterations, auto_start=False, reward_config=None):
        self.output = Path(output)
        self.attempts, self.iterations = attempts, iterations
        self.auto_start = auto_start
        self.reward_config = reward_config or RewardConfig()
        self.phase = 'paused'
        self.last_command = None
        self.last_poll = 0.0
        self.episode_start = None
        self.last_state = None
        self.telemetry = {}
        self.last_outcome = None
        self.last_update = None
        self.last_penalty_event = None
        self.episode_elapsed = None

    def initialize(self, checkpoint, tokenizer, client, settings):
        self.client, self.settings = client, settings
        self.output.mkdir(parents=True, exist_ok=True)
        self.actor, self.critic, _ = make_models(checkpoint, tokenizer, device=settings['device'])
        self.session = RolloutSession(checkpoint, tokenizer, self.actor, self.critic,
                                      config=self.reward_config, device=settings['device'])
        self.trainer = PPOBatchTrainer(checkpoint, tokenizer, self.actor, self.critic,
                                       attempts=self.attempts, device=settings['device'])
        if 'ppo_training' in checkpoint:
            saved = checkpoint['ppo_training']
            if saved.get('actor_mode') != 'gripper_only':
                raise ValueError('This PPO checkpoint used a different action space; start a new gripper-only run from the original checkpoint')
            self.actor.load_state_dict(saved['actor'])
            self.critic.load_state_dict(saved['critic'])
            self.trainer.optimizer_state = saved['optimizer']
            self.trainer.iteration = saved['iteration']
            if saved.get('reference') is not None:
                self.session.reference.load_state_dict(saved['reference'])
        self.trainer.reference_state = self.session.reference.state_dict()
        existing = self.client.get(COMMAND_KEY)
        if existing:
            try:
                self.last_command = json.loads(existing).get('id')
            except (ValueError, AttributeError):
                pass
        self._status('paused')
        if self.auto_start:
            self._reset()

    def _status(self, state):
        self.last_state = state
        self.client.set(STATUS_KEY, json.dumps({'state': state, 'iteration': self.trainer.iteration,
                                               'iterations': self.iterations, 'attempts': self.attempts,
                                               'attempt': sum(self.trainer.batch.counts.values()) + 1,
                                               'episode_elapsed': self.episode_elapsed,
                                               'telemetry': self.telemetry, 'last_outcome': self.last_outcome,
                                               'last_update': self.last_update, 'last_penalty_event': self.last_penalty_event,
                                               'reward_version': REWARD_VERSION}), ex=5)

    def _reset(self):
        raw = self.client.get(GENERATION_KEY)
        if raw is None:
            raise RuntimeError('simulator reset generation is unavailable')
        self.reset_generation = int(json.loads(raw))
        self.client.set(RESET_KEY, '1')
        self.reset_requested_at = time.monotonic()
        self.phase = 'resetting'
        self.episode_start = None
        self.episode_elapsed = None
        self.telemetry = {}
        self.session.reset()
        self.home_policy = ExpertPolicy(self.client, PolicyConfig(), reset=False)
        self._status('resetting')

    def _begin_homing(self):
        self.phase = 'homing'
        self.home_started_at = self.home_last_state_at = time.monotonic()
        self.home_next_tick = 0.0
        self.home_settled_since = None
        print(f'PPO: moving to randomized home {self.home_policy.start_home_position.tolist()}', flush=True)
        self._status('homing')

    def _home_step(self, now, wall):
        if wall - self.home_started_at > 30.0:
            raise RuntimeError('robot did not settle at randomized home within 30 seconds')
        if wall < self.home_next_tick:
            return
        self.home_next_tick = wall + 1.0 / self.home_policy.config.rate_hz
        state = self.home_policy._read_state()
        if state is None:
            if wall - self.home_last_state_at > 5.0:
                raise RuntimeError('simulator state unavailable during randomized homing')
            return
        self.home_last_state_at = wall
        sim_time = state['simulation_time']
        if self.home_policy.phase_started_at is None:
            self.home_policy._set_phase(Phase.START_HOME, sim_time)
            self.home_policy._start_trajectory(state, self.home_policy.start_home_position,
                                               self.home_policy.config.start_home_duration_s, arc_height=0.0)
        done = self.home_policy._follow_trajectory(state, 1.0, 0.0)
        error = np.linalg.norm(state['position'] - self.home_policy.start_home_position)
        if done and error <= self.home_policy.config.start_home_tolerance_m:
            if self.home_settled_since is None:
                self.home_settled_since = sim_time
            if (sim_time - self.home_settled_since >= self.home_policy.config.start_home_settle_s
                    and now is not None and abs(now - sim_time) <= .1):
                self.episode_start = sim_time
                self.phase = 'running'
                print(f'PPO: randomized home reached (error {error:.4f} m)', flush=True)
                self._status('running')
        else:
            self.home_settled_since = None

    def _command(self):
        raw = self.client.get(COMMAND_KEY)
        if not raw:
            return None
        try:
            command = json.loads(raw)
            request_id, action = command['id'], command['action']
        except (ValueError, TypeError, KeyError):
            return None
        if request_id == self.last_command:
            return None
        self.last_command = request_id
        return action

    def poll(self, now):
        wall = time.monotonic()
        if self.phase == 'running' and now is not None and self.episode_start is not None:
            self.episode_elapsed = max(0.0, now - self.episode_start)
        if wall - self.last_poll >= .1:
            self.last_poll = wall
            command = self._command()
            if command == 'exit':
                self.phase = 'exit'
            elif command == 'stop':
                if self.phase == 'running':
                    self.phase = 'paused'
                    self._status('paused')
                    return 'interrupted'
                self.phase = 'paused'
                self._status('paused')
            elif command == 'start' and self.phase == 'paused':
                self._reset()
            self._status(self.phase)
        if self.phase == 'exit':
            return 'exit'
        if self.phase == 'resetting':
            raw_generation = self.client.get(GENERATION_KEY)
            raw_reset = self.client.get(RESET_KEY)
            if raw_generation is not None and int(json.loads(raw_generation)) > self.reset_generation and raw_reset == '0':
                self._begin_homing()
            elif wall - self.reset_requested_at > 5:
                raise RuntimeError('simulator did not acknowledge reset')
        if self.phase == 'homing':
            self._home_step(now, wall)
        if self.phase != 'running':
            return 'pause'
        if now is None:
            return 'pause'
        if now - self.episode_start >= 15.0:
            return 'timeout'
        return 'run'

    def decode(self, timestamp, generation, state, latent):
        result = self.session.step(timestamp, generation, state, latent)
        self.telemetry = self.session.telemetry.copy()
        if self.telemetry.get('last_penalty_time') is not None:
            self.last_penalty_event = {'amount': self.telemetry['last_contact_loss_penalty'],
                                       'simulation_time': self.telemetry['last_penalty_time'],
                                       'iteration': self.trainer.iteration + 1,
                                       'attempt': sum(self.trainer.batch.counts.values()) + 1}
        return result

    def finish(self, outcome):
        self.last_outcome = outcome
        print(f'PPO episode {outcome}: {len(self.session.transitions)} transitions; '
              f'reward components {self.session.reward_totals}', flush=True)
        record = {'iteration': self.trainer.iteration, 'outcome': outcome,
                  'transitions': len(self.session.transitions), 'rewards': self.session.reward_totals,
                  'reward_version': REWARD_VERSION, 'reward_max': self.reward_config.force_weight,
                  'reward_sigma_n': self.reward_config.force_sigma_n,
                  'contact_loss_penalty': self.reward_config.contact_loss_penalty,
                  'nonzero_reward_count': self.session.nonzero_reward_count,
                  'nonzero_reward_fraction': (self.session.nonzero_reward_count / len(self.session.transitions)
                                              if self.session.transitions else None)}
        with (self.output / 'episodes.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        episode_path = self.output / f'episode_{uuid.uuid4().hex}.jsonl'
        with episode_path.open('w', encoding='utf-8') as stream:
            for transition in self.session.records:
                stream.write(json.dumps(transition) + '\n')
        summary = self.trainer.finish_episode(self.session, outcome)
        if summary is not None:
            summary.update(reward_version=REWARD_VERSION, reward_max=self.reward_config.force_weight,
                           reward_sigma_n=self.reward_config.force_sigma_n,
                           contact_loss_penalty=self.reward_config.contact_loss_penalty)
            self.last_update = {'iteration': self.trainer.iteration,
                                'accepted_steps': summary['accepted_steps'],
                                'updated': summary['losses'] is not None}
            with (self.output / 'iterations.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(summary) + '\n')
            if self.trainer.iteration % CHECKPOINT_INTERVAL == 0:
                self.trainer.save(self.output / f'iteration_{self.trainer.iteration:03d}.ckpt')
            print(f'PPO iteration: {summary}', flush=True)
            if self.trainer.iteration >= self.iterations:
                self.phase = 'exit'
                self._status('complete')
                return
        if self.phase != 'paused':
            self._reset()


def send_command(client, action):
    client.set(COMMAND_KEY, json.dumps({'id': uuid.uuid4().hex, 'action': action}))


def format_gui_status(status, force_values, now=None):
    """Format live Redis forces and timestamped decoder telemetry for the GUI."""
    now = time.time() if now is None else now
    status = status or {}
    telemetry = status.get('telemetry') or {}

    def number(value, suffix=''):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return '--'
        return f'{value:.3f}{suffix}' if np.isfinite(value) else '--'

    forces = []
    for value in (force_values or (None, None)):
        try:
            parsed = np.asarray(json.loads(value), dtype=float).reshape(-1)
            forces.append(float(parsed[0]) if parsed.size == 1 and np.isfinite(parsed[0]) else None)
        except (TypeError, ValueError, json.JSONDecodeError):
            forces.append(None)
    if len(forces) != 2:
        forces = [None, None]
    measured = max(forces) if all(value is not None for value in forces) else None
    age = now - telemetry.get('updated_at_unix', now) if telemetry else None
    fresh = age is not None and 0 <= age <= 1.0
    event_count = telemetry.get('zero_contact_events', 0)
    event_time = telemetry.get('last_zero_contact_time')
    event = (f'{event_count} this episode; last at {number(event_time, " s sim")}'
             if event_time is not None else 'None this episode')
    last_update = status.get('last_update')
    update = ('--' if not last_update else
              f"Iteration {last_update['iteration']}: "
              f"{'updated' if last_update['updated'] else 'skipped'} ({last_update['accepted_steps']} steps)")
    iteration = status.get('iteration')
    attempt = status.get('attempt')
    progress = ('--' if iteration is None or attempt is None else
                f"Iteration {min(iteration + 1, status.get('iterations', iteration + 1))}/{status.get('iterations', '?')}, "
                f"attempt {attempt}/{status.get('attempts', '?')}")
    elapsed = number(status.get('episode_elapsed'), ' s')
    reward_time = telemetry.get('reward_time')
    recorded = telemetry.get('recorded_transitions', 0)
    nonzero = telemetry.get('nonzero_reward_count', 0)
    penalty = status.get('last_penalty_event')
    if penalty:
        penalty_text = (f"{number(penalty.get('amount'))} at {number(penalty.get('simulation_time'), ' s sim')} "
                        f"(iteration {penalty.get('iteration', '?')}, attempt {penalty.get('attempt', '?')}); "
                        f"{telemetry.get('penalized_contact_losses', 0)} this episode")
    elif telemetry.get('last_contact_loss_penalty') is not None:
        penalty_text = (f"{number(telemetry['last_contact_loss_penalty'])} at "
                        f"{number(telemetry.get('last_penalty_time'), ' s sim')}; "
                        f"{telemetry.get('penalized_contact_losses', 0)} this episode")
    else:
        penalty_text = 'None yet'
    return {
        'state': status.get('state', 'Waiting for runner'),
        'progress': progress,
        'elapsed': elapsed,
        'measured': number(measured, ' N'),
        'fingertips': f"{number(forces[0], ' N')} / {number(forces[1], ' N')}",
        'target': number(telemetry.get('current_target'), ' N') if fresh else '-- (no fresh decoder data)',
        'recording': (f"{'Yes' if telemetry.get('next_action_recorded') else 'No'} "
                      f"(threshold > {number(telemetry.get('contact_threshold'), ' N')})" if fresh else '--'),
        'reward': (f"{number(telemetry.get('last_reward'))} at {number(reward_time, ' s sim')}"
                   if reward_time is not None else '--'),
        'reward_pair': (f"measured {number(telemetry.get('reward_force'), ' N')}; "
                        f"target {number(telemetry.get('reward_target'), ' N')}; "
                        f"error {number(telemetry.get('force_error'), ' N')}" if reward_time is not None else '--'),
        'total': f"{number(telemetry.get('episode_reward'))} ({telemetry.get('recorded_transitions', 0)} transitions)" if telemetry else '--',
        'nonzero': f'{nonzero}/{recorded} ({100 * nonzero / recorded:.1f}%)' if recorded else '-- (0 transitions)',
        'loss_penalty': penalty_text,
        'reward_version': status.get('reward_version') or '--',
        'event': event,
        'last_outcome': status.get('last_outcome') or '--',
        'update': update,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--settings', type=Path, default=ROOT / 'training' / 'inference_settings.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'ppo')
    parser.add_argument('--attempts', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--reward-config', type=Path, help='YAML mapping of reward and action-bound overrides')
    parser.add_argument('--no-gui', action='store_true', help='start immediately without a GUI')
    args = parser.parse_args()
    if args.attempts < 1 or args.iterations < 1:
        parser.error('--attempts and --iterations must be positive')
    settings = yaml.safe_load(args.settings.read_text())
    reward_config = RewardConfig(**(yaml.safe_load(args.reward_config.read_text()) or {})) if args.reward_config else RewardConfig()
    hook = TrainingHook(args.output, args.attempts, args.iterations, auto_start=args.no_gui,
                        reward_config=reward_config)
    argv = ['--checkpoint', args.checkpoint, '--settings', str(args.settings), '--device', 'cpu']
    if args.no_gui:
        run_inference(argv, training_hook=hook)
        return

    import tkinter as tk
    from tkinter import ttk
    client = redis.Redis(host=settings['redis_host'], port=settings['redis_port'], decode_responses=True)
    root = tk.Tk()
    root.title('PPO inference control')
    frame = ttk.Frame(root, padding=16)
    frame.grid(sticky='nsew')
    labels = (
        ('state', 'Status'), ('progress', 'Training progress'), ('elapsed', 'Episode time'),
        ('measured', 'Measured force from Redis (max)'), ('fingertips', 'Left / right fingertip force'),
        ('target', 'Current predicted desired force'), ('recording', 'Next transition eligible'),
        ('reward', 'Last recorded total reward'), ('reward_pair', 'Last reward measurement / target'),
        ('total', 'Episode total reward / recorded'), ('nonzero', 'Nonzero rewards this episode'),
        ('reward_version', 'Reward version'), ('event', '> threshold to zero events'),
        ('loss_penalty', 'Last applied contact-loss penalty'),
        ('last_outcome', 'Previous episode outcome'), ('update', 'Last PPO update'),
    )
    fields = build_fields(frame, labels)
    row = len(labels)
    ttk.Button(frame, text='Start', command=lambda: send_command(client, 'start')).grid(row=row, column=0, pady=(10, 0))
    ttk.Button(frame, text='Stop', command=lambda: send_command(client, 'stop')).grid(row=row, column=1, pady=(10, 0))
    errors = []

    def worker():
        try:
            run_inference(argv, training_hook=hook)
        except BaseException as exc:
            errors.append((exc, traceback.format_exc()))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def refresh():
        if not thread.is_alive():
            root.quit()
            return
        try:
            raw_status = client.get(STATUS_KEY)
            values = format_gui_status(json.loads(raw_status) if raw_status else None, client.mget(FORCE_KEYS))
            for key, value in values.items():
                fields[key].configure(text=value)
        except (redis.RedisError, ValueError, TypeError):
            fields['state'].configure(text='Redis unavailable or invalid status')
        root.after(200, refresh)

    def close():
        send_command(client, 'exit')
        root.quit()

    root.protocol('WM_DELETE_WINDOW', close)
    root.after(200, refresh)
    try:
        root.mainloop()
    finally:
        if thread.is_alive():
            send_command(client, 'exit')
            thread.join(timeout=10)
        client.close()
        root.destroy()
    if errors:
        print(errors[0][1], file=sys.stderr)
        raise errors[0][0]


if __name__ == '__main__':
    main()
