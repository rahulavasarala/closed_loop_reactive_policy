import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import numpy as np

RSL_AVAILABLE = importlib.util.find_spec('rsl_rl') is not None


@unittest.skipUnless(RSL_AVAILABLE, 'requires rsl-rl-lib')
class RslPpoTest(unittest.TestCase):
    def test_recurrent_update_and_export(self):
        from rsl_rl.storage import RolloutStorage
        from training.action_tokenizer import ActionTokenizer
        from post_training.ppo_core import make_models, train_episodes, export_tokenizer
        from post_training.ppo_batch import contact_segments

        torch.manual_seed(13)
        checkpoint = {'action_names': ['desired_pose_7d', 'desired_pressure', 'gripper_q_des'],
                      'action_dims': {'desired_pose_7d': 7, 'desired_pressure': 1, 'gripper_q_des': 1}}
        tokenizer = ActionTokenizer(8, 9, 2, 2, 4, 8, 8, 1e-6)
        actor, critic, obs = make_models(checkpoint, tokenizer)
        self.assertEqual(actor.distribution.output_dim, 1)
        before = actor.rnn.rnn.weight_ih_l0.detach().clone()
        episodes = []
        for _ in range(2):
            actor.reset()
            actor.reset(hidden_state=torch.zeros(1, 1, 8))
            episode = []
            for i in range(5):
                obs = obs.clone()
                obs['decoder'] = torch.randn(1, 6)
                obs['critic'] = torch.randn(1, 10)
                transition = RolloutStorage.Transition()
                transition.observations = obs
                transition.hidden_states = (actor.get_hidden_state().detach().clone(), None)
                with torch.no_grad():
                    transition.actions = actor(obs, stochastic_output=True).detach()
                    transition.actions_log_prob = actor.get_output_log_prob(transition.actions).detach()
                    transition.distribution_params = tuple(p.detach().clone() for p in actor.output_distribution_params)
                    transition.values = critic(obs).detach()
                transition.rewards = torch.tensor([float(i + 1)])
                transition.dones = torch.tensor([i == 4])
                transition.tick_index = i
                if i in (1, 2, 4):
                    episode.append(transition)
            episodes.append(episode)
        segments = contact_segments(episodes)
        self.assertEqual([len(s) for s in segments], [2, 1, 2, 1])
        result = train_episodes(actor, critic, segments, epochs=1, sequence_length=3)
        self.assertIsNotNone(result)
        self.assertFalse(torch.equal(before, actor.rnn.rnn.weight_ih_l0))
        export_tokenizer(tokenizer, actor)
        self.assertTrue(torch.equal(tokenizer.rnn.weight_ih_l0, actor.rnn.rnn.weight_ih_l0))
        self.assertEqual(tokenizer.output.out_features, 9)

    def test_session_records_only_contact_and_continues_after_loss(self):
        from training.action_tokenizer import ActionTokenizer
        from post_training.ppo_core import make_models
        from post_training.ppo_session import RolloutSession

        checkpoint = {'action_names': ['desired_pose_7d', 'desired_pressure', 'gripper_q_des'],
                      'action_dims': {'desired_pose_7d': 7, 'desired_pressure': 1, 'gripper_q_des': 1},
                      'sampling': {'actions': {'desired_pose_7d': ('SPATIAL', 2, 8),
                                               'desired_pressure': ('TS', 2, 8),
                                               'gripper_q_des': ('TS', 2, 8)}},
                      'normalization': {'desired_pose_7d': (np.zeros(3), np.ones(3)),
                                        'desired_pressure': (np.zeros(1), np.ones(1)),
                                        'gripper_q_des': (np.zeros(1), np.ones(1))},
                      'decoder_schema': [{'key': k, 'dim': 1, 'min': np.zeros(1), 'span': np.ones(1)}
                                         for k in ('left_fingertip_force', 'right_fingertip_force')]}
        tokenizer = ActionTokenizer(8, 9, 2, 2, 4, 8, 8, 1e-6)
        actor, critic, _ = make_models(checkpoint, tokenizer)
        session = RolloutSession(checkpoint, tokenizer, actor, critic)
        state = {'current_pose_7d': np.array([.4, 0, .5, 1, 0, 0, 0]), 'gripper_q': np.array([.5]),
                 'left_fingertip_force': np.array([0]), 'right_fingertip_force': np.array([0]),
                 'rectangle_1_position': np.array([.4, .2, .07]),
                 'rectangle_2_position': np.array([.5, .2, .07])}
        command, outcome = session.step(0, 1, state, np.zeros(4))
        self.assertIsNone(outcome)
        self.assertLessEqual(np.linalg.norm(command[0][:3] - state['current_pose_7d'][:3]), .0100001)
        first_pose = command[0].copy()
        session.reset()
        with torch.no_grad():
            actor.rnn.rnn.weight_ih_l0.add_(10.)
            actor.mlp.output.weight.add_(10.)
        second, _ = session.step(0, 1, state, np.zeros(4))
        np.testing.assert_allclose(second[0], first_pose)
        session.step(.033, 1, state, np.zeros(4))
        self.assertEqual(len(session.transitions), 0)
        with self.assertRaisesRegex(ValueError, 'missing decoder ticks'):
            session.step(1, 1, state, np.zeros(4))
        _, outcome = session.step(15., 1, state, np.zeros(4))
        self.assertEqual(outcome, 'timeout')
        session.reset()
        initial = {**state, 'left_fingertip_force': np.array([.1])}
        reference = {'pose': state['current_pose_7d'], 'gripper': .5, 'pressure': 2.}
        with patch.object(session, '_reference', return_value=reference):
            session.step(0, 1, initial, np.zeros(4))
            session.step(.033, 1, state, np.zeros(4))
        self.assertEqual(len(session.transitions), 0)
        session.reset()
        initial = {**state, 'left_fingertip_force': np.array([.101])}
        zero_reference = {**reference, 'pressure': 0.}
        with patch.object(session, '_reference', side_effect=[reference, zero_reference, zero_reference]):
            session.step(0, 1, initial, np.zeros(4))
            _, outcome = session.step(.033, 1, state, np.zeros(4))
            _, next_outcome = session.step(.066, 1, state, np.zeros(4))
        self.assertIsNone(outcome)
        self.assertIsNone(next_outcome)
        self.assertEqual(len(session.transitions), 1)
        self.assertEqual(len(session.records), 1)
        self.assertEqual(session.records[0]['reward'], -5.)
        self.assertEqual(session.records[0]['reference']['pressure'], 2.)
        self.assertFalse(session.transitions[0].dones.item())
        self.assertEqual(session.telemetry['zero_contact_events'], 1)
        self.assertEqual(session.telemetry['last_zero_contact_time'], .033)
        self.assertEqual(session.telemetry['last_reward'], -5.)
        self.assertEqual(session.telemetry['reward_target'], 2.)
        self.assertEqual(session.telemetry['current_target'], 0.)
        self.assertFalse(session.telemetry['last_transition_recorded'])
        self.assertEqual(session.telemetry['nonzero_reward_count'], 1)
        self.assertEqual(session.telemetry['penalized_contact_losses'], 1)
        self.assertEqual(session.telemetry['episode_reward'], -5.)
        session.reset()
        with patch.object(session, '_reference', return_value=zero_reference):
            session.step(0, 1, initial, np.zeros(4))
            session.step(.033, 1, state, np.zeros(4))
            session.step(.066, 1, state, np.zeros(4))
        self.assertEqual(len(session.transitions), 1)
        self.assertEqual(session.records[0]['reward'], -4.)
        self.assertEqual(session.records[0]['reward_components']['contact_loss'], -5.)
        self.assertEqual(session.records[0]['reward_components']['force'], 1.)
        self.assertIsNone(session.step(.099, 1, state, np.zeros(4))[1])
        self.assertEqual(session.telemetry['nonzero_reward_count'], 1)
        self.assertEqual(session.telemetry['recorded_transitions'], 1)
        with patch.object(session, '_reference', return_value=zero_reference):
            session.step(.132, 1, initial, np.zeros(4))
            session.step(.165, 1, initial, np.zeros(4))
        self.assertEqual(session.telemetry['last_contact_loss_penalty'], -5.)
        self.assertEqual(session.telemetry['last_penalty_time'], .033)
        self.assertEqual(session.telemetry['penalized_contact_losses'], 1)
        self.assertNotEqual(session.telemetry['last_reward'], -5.)
        session.reset()
        at_destination = {**initial, 'current_pose_7d': np.array([.31, -.2, .3, 1, 0, 0, 0])}
        released = {**at_destination, 'left_fingertip_force': np.array([0.])}
        with patch.object(session, '_reference', return_value=zero_reference):
            session.step(0, 1, at_destination, np.zeros(4))
            _, outcome = session.step(.033, 1, released, np.zeros(4))
        self.assertIsNone(outcome)
        self.assertEqual(session.records[0]['reward'], 1.)
        self.assertEqual(session.records[0]['reward_components']['contact_loss'], 0.)
        self.assertTrue(session.records[0]['in_destination_zone'])
        self.assertEqual(session.telemetry['penalized_contact_losses'], 0)
        session.reset()
        low_force = {**state, 'left_fingertip_force': np.array([.05])}
        with patch.object(session, '_reference', return_value=reference):
            session.step(0, 1, initial, np.zeros(4))
            _, outcome = session.step(.033, 1, low_force, np.zeros(4))
            _, next_outcome = session.step(.066, 1, state, np.zeros(4))
        self.assertIsNone(outcome)
        self.assertIsNone(next_outcome)
        self.assertEqual(session.records[0]['reward_components']['contact_loss'], 0.)
        self.assertEqual(session.telemetry['penalized_contact_losses'], 0)
        session.reset()
        self.assertEqual(session.telemetry, {})
        self.assertEqual(session.zero_contact_events, 0)

    def test_reset_and_timeout_are_based_on_simulation_time(self):
        from post_training.ppo_training import TrainingHook, GENERATION_KEY, RESET_KEY
        hook = TrainingHook('/unused', 1, 1)
        hook.client = MagicMock()
        values = {GENERATION_KEY: '5', RESET_KEY: '0', 'sim::franka::simulation_time': '0.0'}
        hook.client.get.side_effect = lambda key: values.get(key)
        hook.trainer = MagicMock()
        hook.trainer.iteration = 0
        hook.trainer.batch.counts = {'success': 0, 'timeout': 0, 'interrupted': 0}
        hook.session = MagicMock()
        hook._reset()
        hook.client.set.assert_any_call(RESET_KEY, '1')
        self.assertEqual(hook.poll(0.0), 'pause')
        values[GENERATION_KEY] = '6'
        with patch.object(hook, '_home_step') as home:
            self.assertEqual(hook.poll(0.0), 'pause')
            self.assertEqual(hook.phase, 'homing')
            home.assert_called_once()
        hook.phase = 'running'
        hook.episode_start = 0.0
        self.assertEqual(hook.poll(14.99), 'run')
        self.assertEqual(hook.poll(15.0), 'timeout')

    def test_home_must_settle_before_episode_clock_starts(self):
        from post_training.ppo_training import TrainingHook
        hook = TrainingHook('/unused', 1, 1)
        hook.home_policy = MagicMock()
        hook.home_policy.start_home_position = np.array([.4, 0, .5])
        hook.home_policy.config.rate_hz = 100
        hook.home_policy.config.start_home_duration_s = .5
        hook.home_policy.config.start_home_tolerance_m = .005
        hook.home_policy.config.start_home_settle_s = .3
        hook.home_policy.phase_started_at = 0.
        hook.home_policy._follow_trajectory.return_value = True
        hook._status = MagicMock()
        hook.home_started_at = hook.home_last_state_at = 1.
        hook.home_next_tick = 0.
        hook.home_settled_since = None
        hook.phase = 'homing'
        hook.home_policy._read_state.return_value = {'position': np.array([.4, 0, .5]), 'simulation_time': 2.}
        hook._home_step(2., 1.)
        self.assertEqual(hook.phase, 'homing')
        self.assertIsNone(hook.episode_start)
        hook.home_policy._read_state.return_value['simulation_time'] = 2.31
        hook._home_step(2.31, 1.1)
        self.assertEqual(hook.phase, 'running')
        self.assertEqual(hook.episode_start, 2.31)

    def test_orientation_increment_is_bounded(self):
        from post_training.ppo_session import bound_orientation
        q = bound_orientation([1, 0, 0, 0], [0, 1, 0, 0], .1)
        self.assertAlmostEqual(np.linalg.norm(q), 1.)
        self.assertAlmostEqual(2 * np.arccos(q[0]), .1)

    def test_gui_formats_live_and_paired_reward_telemetry(self):
        from post_training.ppo_training import format_gui_status
        status = {'state': 'running', 'iteration': 0, 'iterations': 10, 'attempt': 2, 'attempts': 20,
                  'episode_elapsed': 3.5, 'telemetry': {'updated_at_unix': 100., 'current_target': 2.,
                  'next_action_recorded': False, 'contact_threshold': .1, 'last_reward': 1.,
                  'reward_target': 0., 'reward_force': 0., 'force_error': 0., 'reward_time': 3.,
                  'episode_reward': 1., 'recorded_transitions': 1, 'nonzero_reward_count': 1,
                  'zero_contact_events': 1, 'last_zero_contact_time': 3.,
                  'last_contact_loss_penalty': -5., 'last_penalty_time': 2.9, 'penalized_contact_losses': 1},
                  'reward_version': 'gaussian_force_tracking_with_contact_loss_v4'}
        fields = format_gui_status(status, ['0', '0.1'], now=100.1)
        self.assertEqual(fields['measured'], '0.100 N')
        self.assertEqual(fields['target'], '2.000 N')
        self.assertIn('1.000', fields['reward'])
        self.assertIn('target 0.000 N', fields['reward_pair'])
        self.assertIn('1 this episode', fields['event'])
        self.assertIn('No', fields['recording'])
        self.assertIn('0.100 N', fields['recording'])
        self.assertEqual(fields['nonzero'], '1/1 (100.0%)')
        self.assertEqual(fields['reward_version'], 'gaussian_force_tracking_with_contact_loss_v4')
        self.assertEqual(fields['loss_penalty'], '-5.000 at 2.900 s sim; 1 this episode')
        stale = format_gui_status(status, [None, None], now=102.)
        self.assertEqual(stale['measured'], '--')
        self.assertIn('no fresh decoder data', stale['target'])
        self.assertIn('1.000', stale['reward'])
        self.assertEqual(format_gui_status({}, [None, None])['nonzero'], '-- (0 transitions)')
        self.assertEqual(format_gui_status({}, [None, None])['loss_penalty'], 'None yet')
        next_episode = {'last_penalty_event': {'amount': -5., 'simulation_time': 2.9,
                                                'iteration': 1, 'attempt': 3}, 'telemetry': {}}
        self.assertIn('-5.000 at 2.900 s sim (iteration 1, attempt 3); 0 this episode',
                      format_gui_status(next_episode, [None, None])['loss_penalty'])

    def test_hook_keeps_last_penalty_across_episode_reset(self):
        from post_training.ppo_training import TrainingHook
        hook = TrainingHook('/unused', 20, 10)
        hook.session = MagicMock()
        hook.session.step.return_value = (None, None)
        hook.session.telemetry = {'last_penalty_time': 3.2, 'last_contact_loss_penalty': -5.}
        hook.trainer = MagicMock()
        hook.trainer.iteration = 1
        hook.trainer.batch.counts = {'success': 1, 'timeout': 1, 'interrupted': 0}
        hook.decode(3.2, 0, {}, np.zeros(4))
        hook.client = MagicMock()
        hook.client.get.return_value = '1'
        hook._reset()
        self.assertEqual(hook.telemetry, {})
        self.assertEqual(hook.last_penalty_event,
                         {'amount': -5., 'simulation_time': 3.2, 'iteration': 2, 'attempt': 3})

    def test_episode_summary_records_reward_version_and_fraction(self):
        from post_training.ppo_training import TrainingHook
        with tempfile.TemporaryDirectory() as directory:
            hook = TrainingHook(directory, 2, 1)
            hook.phase = 'paused'
            hook.trainer = MagicMock()
            hook.trainer.iteration = 0
            hook.trainer.finish_episode.return_value = None
            hook.session = MagicMock()
            hook.session.transitions = [1, 2]
            hook.session.records = []
            hook.session.nonzero_reward_count = 1
            hook.session.reward_totals = {'force': 2.}
            hook.finish('timeout')
            record = json.loads((Path(directory) / 'episodes.jsonl').read_text())
            self.assertEqual(record['reward_version'], 'gaussian_force_tracking_with_contact_loss_v4')
            self.assertEqual(record['contact_loss_penalty'], 5.)
            self.assertEqual(record['reward_sigma_n'], .2)
            self.assertEqual(record['nonzero_reward_fraction'], .5)
            hook.session.transitions = []
            hook.session.nonzero_reward_count = 0
            hook.finish('timeout')
            records = (Path(directory) / 'episodes.jsonl').read_text().splitlines()
            self.assertIsNone(json.loads(records[-1])['nonzero_reward_fraction'])

    def test_checkpoints_saved_every_five_completed_iterations(self):
        from post_training.ppo_training import TrainingHook
        with tempfile.TemporaryDirectory() as directory:
            hook = TrainingHook(directory, 20, 20)
            hook.phase = 'paused'
            hook.trainer = MagicMock()
            hook.trainer.finish_episode.return_value = {'accepted_steps': 0, 'losses': None}
            hook.session = MagicMock()
            hook.session.transitions = []
            hook.session.records = []
            hook.session.nonzero_reward_count = 0
            hook.session.reward_totals = {}
            for iteration in range(1, 11):
                hook.trainer.iteration = iteration
                hook.finish('timeout')
            saved = [call.args[0].name for call in hook.trainer.save.call_args_list]
            self.assertEqual(saved, ['iteration_005.ckpt', 'iteration_010.ckpt'])
            self.assertEqual(len((Path(directory) / 'iterations.jsonl').read_text().splitlines()), 10)

    def test_default_training_schedule(self):
        from post_training.ppo_training import main
        from post_training.ppo_batch import PPOBatchTrainer
        with patch('sys.argv', ['ppo_training.py', '--checkpoint', 'unused.ckpt', '--no-gui']), \
             patch('post_training.ppo_training.run_inference') as run:
            main()
        hook = run.call_args.kwargs['training_hook']
        self.assertEqual((hook.attempts, hook.iterations), (10, 20))
        self.assertEqual(PPOBatchTrainer({}, MagicMock(), MagicMock(), MagicMock()).attempts, 10)

    def test_timeout_contact_data_reaches_update(self):
        from rsl_rl.storage import RolloutStorage
        from post_training.ppo_batch import PPOBatchTrainer
        trainer = PPOBatchTrainer({}, MagicMock(), MagicMock(), MagicMock(), attempts=2)
        session = MagicMock()
        t = RolloutStorage.Transition()
        t.tick_index = 1
        t.dones = torch.tensor([False])
        session.transitions = [t]
        with patch('post_training.ppo_batch.train_episodes', return_value=None) as update:
            self.assertIsNone(trainer.finish_episode(session, 'timeout'))
            summary = trainer.finish_episode(session, 'timeout')
        self.assertEqual(summary['accepted_steps'], 2)
        self.assertEqual(len(update.call_args.args[2]), 2)
        self.assertIsNone(summary['losses'])
        self.assertEqual(summary['outcomes']['timeout'], 2)

    def test_noncontact_steps_split_recurrent_segments(self):
        from rsl_rl.storage import RolloutStorage
        from post_training.ppo_batch import contact_segments
        transitions = []
        for index in (1, 2, 4):
            t = RolloutStorage.Transition()
            t.tick_index = index
            t.dones = torch.tensor([False])
            transitions.append(t)
        segments = contact_segments([transitions])
        self.assertEqual([len(s) for s in segments], [2, 1])
        self.assertTrue(all(bool(s[-1].dones.item()) for s in segments))
        self.assertFalse(transitions[1].dones.item())
