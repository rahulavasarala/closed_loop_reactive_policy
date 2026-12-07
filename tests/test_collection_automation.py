"""Checks for automated expert collection and motion pruning."""
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from data_collection.data_recorder import EpisodeRecorder, RECORDING_ACK_KEY
from data_collection.data_synchronizer import SynchronizationError, _prune_mask
from high_level_controller.markovian_expert import ExpertPolicy, Phase, PolicyConfig


class CollectionAutomationTest(unittest.TestCase):
    def test_recorder_acknowledges_only_after_action(self):
        redis = MagicMock()
        recorder = EpisodeRecorder(Path('/unused'), redis, 'unused')
        with patch.object(recorder, 'start') as start, patch.object(
            recorder, 'stop_and_save', return_value=Path('/episodes/one')
        ) as stop:
            recorder.handle_command(json.dumps({'id': 'a', 'action': 'start'}))
            start.assert_called_once()
            ack = json.loads(redis.set.call_args.args[1])
            self.assertEqual((redis.set.call_args.args[0], ack['id'], ack['ok']), (RECORDING_ACK_KEY, 'a', True))
            recorder.handle_command(json.dumps({'id': 'b', 'action': 'stop'}))
            stop.assert_called_once()
            self.assertEqual(json.loads(redis.set.call_args.args[1])['episode_path'], '/episodes/one')
            start.side_effect = RuntimeError('busy')
            recorder.handle_command(json.dumps({'id': 'c', 'action': 'start'}))
            ack = json.loads(redis.set.call_args.args[1])
            self.assertFalse(ack['ok'])
            self.assertEqual(ack['error'], 'busy')

    def test_trials_reset_and_save_before_next_trial(self):
        policy = ExpertPolicy(MagicMock(), PolicyConfig(rate_hz=10000), num_trials=2, record=True)
        events = []
        policy._reset_simulator = lambda: events.append('reset')
        policy._request_recording = lambda action: events.append(action)
        policy._ensure_recorder_idle = lambda: events.append('idle')
        policy._move_to_start_home = lambda: (events.append('home') or {
            'simulation_time': 1.0,
            'objects': {'rectangle_1': (np.array([0., .1, 0.]), None),
                        'rectangle_2': (np.array([0., .3, 0.]), None)},
        })
        policy._read_state = lambda: {'position': np.zeros(3), 'simulation_time': 1.0}
        policy._begin_approach = lambda state: events.append('approach')
        def step(state):
            policy.phase = Phase.COMPLETE
        policy.step = step
        policy.redis.get.return_value = 'true'
        policy.run()
        self.assertEqual(events, ['idle', 'reset', 'home', 'start', 'approach', 'stop',
                                  'idle', 'reset', 'home', 'start', 'approach', 'stop'])

    def test_pressure_recording_alongside_dataset_recording(self):
        pressure = MagicMock()
        policy = ExpertPolicy(MagicMock(), PolicyConfig(rate_hz=10000), num_trials=2,
                              record=True, pressure_recorder=pressure)
        state = {'position': np.array([.4, 0., .5]), 'simulation_time': 1.,
                 'objects': {'rectangle_1': (np.array([.4, .1, .06]), np.array([1., 0., 0., 0.])),
                             'rectangle_2': (np.array([.4, .3, .06]), np.array([1., 0., 0., 0.]))}}
        policy._reset_simulator = MagicMock()
        policy._ensure_recorder_idle = MagicMock()
        policy._request_recording = MagicMock()
        policy._move_to_start_home = lambda: state
        policy._read_state = lambda: state
        policy.redis.get.return_value = 'true'
        policy.step = lambda _: setattr(policy, 'phase', Phase.COMPLETE)
        policy.run()
        self.assertEqual([call.args for call in pressure.start_trial.call_args_list], [(1, 1, 1.), (2, 2, 1.)])
        self.assertEqual([call.args for call in pressure.finish_trial.call_args_list], [('success',), ('success',)])
        self.assertEqual([call.args[0] for call in policy._request_recording.call_args_list],
                         ['start', 'stop', 'start', 'stop'])

    def test_interrupted_expert_trial_finalizes_pressure_recording(self):
        pressure = MagicMock()
        policy = ExpertPolicy(MagicMock(), PolicyConfig(rate_hz=10000), pressure_recorder=pressure)
        state = {'position': np.array([.4, 0., .5]), 'simulation_time': 1.,
                 'objects': {'rectangle_1': (np.array([.4, .1, .06]), np.array([1., 0., 0., 0.])),
                             'rectangle_2': (np.array([.4, .3, .06]), np.array([1., 0., 0., 0.]))}}
        policy._reset_simulator = MagicMock()
        policy._move_to_start_home = lambda: state
        policy._read_state = lambda: state
        policy.step = lambda _: setattr(policy, 'shutdown_requested', True)
        policy.run()
        pressure.start_trial.assert_called_once_with(1, 1, 1.)
        pressure.finish_trial.assert_called_once_with('interrupted')

    def test_home_waits_until_measured_position_settles(self):
        policy = ExpertPolicy(MagicMock(), PolicyConfig(start_home_duration_s=0.1), record=True)
        policy.start_home_position = np.array([.4, 0., .5])
        policy.redis.get.return_value = 'false'
        samples = iter([
            {'position': np.zeros(3), 'simulation_time': 0.},
            {'position': np.array([.4, 0., .5]), 'simulation_time': 1.},
            {'position': np.zeros(3), 'simulation_time': 1.2},
            {'position': np.array([.4, 0., .5]), 'simulation_time': 1.3},
            {'position': np.array([.4, 0., .5]), 'simulation_time': 1.7},
        ])
        policy._read_state = lambda: next(samples)
        policy._write_command = MagicMock()
        with patch('high_level_controller.markovian_expert.time.sleep'):
            state = policy._move_to_start_home()
        self.assertEqual(state['simulation_time'], 1.7)
        self.assertEqual(policy._write_command.call_count, 5)

    def test_existing_recording_is_stopped_before_reset(self):
        policy = ExpertPolicy(MagicMock(), PolicyConfig(), record=True)
        policy.redis.get.return_value = 'true'
        policy._request_recording = MagicMock()
        policy._ensure_recorder_idle()
        policy._request_recording.assert_called_once_with('stop')

    def test_home_requires_measured_position(self):
        policy = ExpertPolicy(MagicMock(), PolicyConfig())
        policy.phase = Phase.RETURN_HOME
        policy.phase_started_at = 0.0
        policy._follow_trajectory = lambda *args: True
        policy.step({'simulation_time': 5., 'position': np.zeros(3)})
        self.assertEqual(policy.phase, Phase.RETURN_HOME)
        policy.step({'simulation_time': 5., 'position': np.array([.4, 0., .5])})
        self.assertEqual(policy.phase, Phase.COMPLETE)

    def test_prune_pose_position_and_intersect_scalar(self):
        pose = np.zeros((6, 7)); pose[:, 3] = 1
        pose[:, 0] = [0, 0, 0, 1, 1, 1]
        pose[:, 4] = np.arange(6)  # orientation must be ignored
        arrays = {'simulation_timestamps': np.arange(6) / 60,
                  'desired_pose_7d': pose, 'gripper_q_des': np.array([0, 0, 1, 1, 1, 1])}
        np.testing.assert_array_equal(_prune_mask(arrays, [('desired_pose_7d', .1)]),
                                      [False, False, True, False, False, True])
        np.testing.assert_array_equal(_prune_mask(arrays, [('desired_pose_7d', .1), ('gripper_q_des', .1)]),
                                      [False, True, True, False, False, True])
        with self.assertRaises(SynchronizationError):
            _prune_mask(arrays, [('missing', .1)])
        with self.assertRaises(SynchronizationError):
            _prune_mask(arrays, [('gripper_q_des', float('nan'))])


if __name__ == '__main__':
    unittest.main()
