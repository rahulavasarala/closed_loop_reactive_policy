import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'training'))
from interpolator import ActionInterpolator
from inference_runner import (accept_prediction, at_or_before, make_observations, plan_overlap,
                              publish_pressure_reference, validate_settings, InferenceControl, InferenceTrials,
                              decode_mixed, format_inference_telemetry)
from data_collection.data_recorder import EpisodeRecorder, LOW_DIMENSIONAL_MODALITIES


class FakeRedis:
    def __init__(self):
        self.values = {}

    def pipeline(self, transaction=False):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set(self, key, value):
        self.values[key] = json.loads(value)

    def execute(self):
        pass

    def mget(self, keys):
        return [json.dumps(self.values.get(key, 0)) for key in keys]

    def get(self, key):
        return json.dumps(self.values.get(key, 0))


class InferenceTest(unittest.TestCase):
    def test_inference_gui_formats_fresh_and_stale_predictions(self):
        info = {'state': 'running', 'trial': 2, 'num_trials': 3, 'attempt': 4,
                'episode_elapsed': 4., 'prediction': 1.5, 'prediction_updated_at': 100.,
                'record_pressure': True, 'zero_events': 1, 'last_zero_time': 2.}
        values = {'sim::franka::left_fingertip_force': '0.2', 'sim::franka::right_fingertip_force': '0.4'}
        fields = format_inference_telemetry(info, values, now=100.5)
        self.assertEqual(fields['target'], '1.500 N')
        self.assertEqual(fields['measured'], '0.400 N')
        self.assertEqual(fields['trial'], '2 / 3 (attempt 4)')
        self.assertEqual(fields['recording'], 'Recording')
        self.assertIn('1 this trial', fields['event'])
        self.assertIn('no fresh prediction', format_inference_telemetry(info, values, now=102.)['target'])
        self.assertEqual(format_inference_telemetry({}, {}, now=102.)['measured'], '--')

    def test_trial_outcomes_and_interrupted_retry(self):
        control = InferenceTrials(num_trials=2, record_pressure=True, headless=True)
        client = MagicMock()
        client.get.return_value = None
        with patch('inference_runner.PressureRecorder') as factory:
            factory.return_value.error = None
            control.initialize({}, None, client, {'_checkpoint_path': 'p', '_checkpoint_digest': 'digest'})
        recorder = factory.return_value
        control.phase, control.attempt, control.last_sim = 'paused', 1, 4.
        control.finish('interrupted')
        self.assertEqual(control.completed, 0)
        self.assertEqual(control.phase, 'paused')
        recorder.finish_trial.assert_called_with('interrupted', 4.)
        control._reset = MagicMock()
        control.phase = 'running'
        control.finish('success')
        self.assertEqual(control.completed, 1)
        control._reset.assert_called_once()
        control.phase = 'running'
        control.finish('timeout')
        self.assertEqual(control.completed, 2)
        self.assertEqual(control.phase, 'complete')
        self.assertEqual(control.poll(None), 'exit')

    def test_two_trial_lifecycle_with_pressure_recording(self):
        control = InferenceTrials(num_trials=2, record_pressure=True, headless=True)
        values = {'sim::franka::reset_generation': '1', 'sim::franka::reset': '0'}
        client = MagicMock()
        client.get.side_effect = lambda key: values.get(key)
        client.set.side_effect = lambda key, value, **_: values.__setitem__(key, value)
        client.mget.return_value = ['[0.4, 0.2, 0.06]', '[0.5, 0.2, 0.06]']
        with patch('inference_runner.PressureRecorder') as factory:
            factory.return_value.error = None
            control.initialize({}, None, client, {'_checkpoint_path': 'p', '_checkpoint_digest': 'digest'})
        recorder = factory.return_value

        def home(now, wall):
            control.attempt += 1
            control.episode_start, control.phase = now, 'running'
            recorder.start_trial(control.completed + 1, control.attempt, now)

        with patch.object(control, '_home', side_effect=home):
            values['inference_runner::command'] = json.dumps({'id': '1', 'action': 'start'})
            self.assertEqual(control.poll(0.), 'pause')
            values.update({'sim::franka::reset_generation': '2', 'sim::franka::reset': '0'})
            self.assertEqual(control.poll(0.), 'run')
            control.on_prediction(2., 1.)
            recorder.set_prediction.assert_called_once_with(2., 1.)
            self.assertEqual(control.poll(15.1), 'timeout')
            control.finish('timeout')
            values.update({'sim::franka::reset_generation': '3', 'sim::franka::reset': '0'})
            self.assertEqual(control.poll(0.), 'run')
            client.mget.return_value = ['[0.31, -0.20, 0.07]', '[0.49, -0.20, 0.07]']
            control.last_success_check = 0.
            self.assertEqual(control.poll(1.), 'success')
            control.finish('success')
            self.assertEqual(control.poll(1.), 'exit')
        self.assertEqual([call.args[:2] for call in recorder.start_trial.call_args_list], [(1, 1), (2, 2)])
        self.assertEqual([call.args[0] for call in recorder.finish_trial.call_args_list], ['timeout', 'success'])

    def test_trial_home_waits_for_settle(self):
        control = InferenceTrials(num_trials=1)
        control.home_policy = MagicMock()
        control.home_policy.start_home_position = np.array([.4, 0., .5])
        control.home_policy.config.rate_hz = 100
        control.home_policy.config.start_home_tolerance_m = .005
        control.home_policy.config.start_home_settle_s = .3
        control.home_policy.phase_started_at = 0.
        control.home_policy._follow_trajectory.return_value = True
        control.home_policy._read_state.return_value = {'position': np.array([.4, 0., .5]), 'simulation_time': 2.}
        control.home_started = control.home_last_state = 1.
        control.home_next, control.home_settled = 0., None
        control.phase = 'homing'
        control._home(2., 1.)
        self.assertEqual(control.phase, 'homing')
        control.home_policy._read_state.return_value['simulation_time'] = 2.31
        control._home(2.31, 1.1)
        self.assertEqual(control.phase, 'running')
        self.assertEqual(control.episode_start, 2.31)
        self.assertEqual(control.attempt, 1)

    def test_external_simulation_reset_interrupts_trial(self):
        control = InferenceTrials()
        control.client = MagicMock()
        control.phase, control.last_sim, control.episode_start = 'running', 5., 1.
        self.assertEqual(control.poll(0.), 'interrupted')
        self.assertEqual(control.phase, 'paused')

    def test_success_requires_two_distinct_destination_slots(self):
        control = InferenceTrials()
        control.client = MagicMock()
        control.client.mget.return_value = ['[0.31, -0.20, 0.07]', '[0.32, -0.20, 0.07]']
        self.assertFalse(control._success())
        control.client.mget.return_value = ['[0.31, -0.20, 0.07]', '[0.49, -0.20, 0.07]']
        self.assertTrue(control._success())

    def test_gripper_only_inference_uses_frozen_pose_and_pressure(self):
        with patch('inference_runner.decode_increment', side_effect=[('trained pose', .7, 99, 'trained hidden'),
                                                                      ('frozen pose', .2, 2., 'frozen hidden')]):
            pose, grip, pressure, hidden = decode_mixed({}, object(), object(), None, {}, None)
        self.assertEqual((pose, grip, pressure), ('frozen pose', .7, 2.))
        self.assertEqual(hidden, ('trained hidden', 'frozen hidden'))
    def test_redis_start_stop_control(self):
        client = MagicMock()
        commands = [None, json.dumps({'id': '1', 'action': 'start'}),
                    json.dumps({'id': '2', 'action': 'stop'}), json.dumps({'id': '3', 'action': 'exit'})]
        client.get.side_effect = commands
        control = InferenceControl()
        control.initialize({}, None, client, {})
        with patch('inference_runner.time.monotonic', side_effect=[1., 2., 3.]):
            self.assertEqual(control.poll(None), 'run')
            self.assertEqual(control.poll(None), 'pause')
            self.assertEqual(control.poll(None), 'exit')

    def test_interpolation_and_redis_targets(self):
        redis = FakeRedis()
        interpolator = ActionInterpolator(redis)
        interpolator.initialize(1., [0, 0, 0, 1, 0, 0, 0], .2)
        interpolator.set_target(1., 2., [2, 0, 0, -1, 0, 0, 0], .8)
        interpolator.publish(1.5)
        np.testing.assert_allclose(redis.values['sim::franka::desired_cartesian_position'], [1, 0, 0])
        np.testing.assert_allclose(redis.values['sim::franka::desired_cartesian_orientation'], [1, 0, 0, 0])
        self.assertAlmostEqual(redis.values['sim::franka::gripper_q_des'], .5)
        self.assertNotIn('sim::franka::desired_pressure', redis.values)
        interpolator.hold(1.5)
        np.testing.assert_allclose(interpolator.value_at(4.)[0][:3], [1, 0, 0])
        with self.assertRaises(ValueError):
            interpolator.set_target(2., 3., [0, 0, 0, 1, 0, 0, 0], float('nan'))

    def test_waypoints_queue_and_late_first_target(self):
        interpolator = ActionInterpolator(FakeRedis())
        interpolator.initialize(0., [0, 0, 0, 1, 0, 0, 0], 0.)
        interpolator.set_target(10., 11., [1, 0, 0, 1, 0, 0, 0], .5)
        interpolator.set_target(10., 12., [2, 0, 0, 1, 0, 0, 0], 1.)
        np.testing.assert_allclose(interpolator.value_at(10.5)[0][:3], [.5, 0, 0])
        np.testing.assert_allclose(interpolator.value_at(11.5)[0][:3], [1.5, 0, 0])
        interpolator.hold(11.5)
        self.assertEqual(len(interpolator.waypoints), 0)

    def test_pressure_reference_is_separate_from_interpolator_and_control(self):
        redis = FakeRedis()
        publish_pressure_reference(redis, 1.25)
        self.assertEqual(redis.values['sim::franka::predicted_desired_pressure'], 1.25)
        self.assertNotIn('sim::franka::desired_pressure', redis.values)
        publish_pressure_reference(redis, None)
        with self.assertRaises(ValueError):
            publish_pressure_reference(redis, float('nan'))

    def test_plan_overlap_preserves_latents_and_timing(self):
        active = {'anchor': 1., 'latent': np.arange(12).reshape(3, 4)}
        anchor, prefix = plan_overlap(active, 1, 2, 4 / 30)
        self.assertAlmostEqual(anchor, 1. + 4 / 30)
        np.testing.assert_array_equal(prefix, active['latent'][1:3])
        prefix[0, 0] = -1
        self.assertNotEqual(active['latent'][1, 0], -1)

    def test_response_deadline_and_reset_generation(self):
        request = {'anchor': 1., 'id': 4, 'generation': 3, 'prefix': np.ones((1, 2))}
        meta = {'status': 'ok', 'request_id': 4, 'anchor_time': 1.}
        arrays = {'latent': np.array([[1., 1.], [2., 3.]]), 'latent_times': np.array([1., 1.1])}
        result = accept_prediction(request, meta, arrays, 1.05, 3, 2, 2, .1)
        self.assertAlmostEqual(result['deadline'], 1.1)
        with self.assertRaisesRegex(ValueError, 'late'):
            accept_prediction(request, meta, arrays, 1.1, 3, 2, 2, .1)
        with self.assertRaisesRegex(ValueError, 'invalid'):
            accept_prediction(request, meta, arrays, 1.05, 4, 2, 2, .1)
        arrays['latent'][0, 0] = 5
        with self.assertRaisesRegex(ValueError, 'invalid'):
            accept_prediction(request, meta, arrays, 1.05, 3, 2, 2, .1)

    def test_live_buffers_bounded_and_reset(self):
        client = FakeRedis()
        for name in ('rectangle_1_position', 'rectangle_2_position'):
            client.values[LOW_DIMENSIONAL_MODALITIES[name]] = [0, 0, 0]
        recorder = EpisodeRecorder(Path('.'), client, 'unused')
        for i in range(70):
            client.values[LOW_DIMENSIONAL_MODALITIES['simulation_time']] = i / 60
            recorder.capture_low_dimensional()
        self.assertEqual(len(recorder.live_snapshot()[0]), 50)
        self.assertEqual(len(recorder._low_dimensional['simulation_time']['values']), 0)
        class Camera:
            calibration = {'camera_name': 'top_down_camera'}
            generation = 0

            def read_latest(self):
                self.generation += 1
                return SimpleNamespace(generation=self.generation, rgb=np.zeros((2, 2, 3), dtype=np.uint8),
                                       depth_m=np.ones((2, 2)), capture_system_timestamp_ns=1)
        recorder._camera_reader = Camera()
        for i in range(15):
            recorder.capture_camera()
        self.assertEqual(len(recorder.live_snapshot()[1]), 10)
        client.values[LOW_DIMENSIONAL_MODALITIES['simulation_time']] = 0
        recorder.capture_low_dimensional()
        self.assertEqual(len(recorder.live_snapshot()[0]), 1)
        self.assertEqual(len(recorder.live_snapshot()[1]), 0)

    def test_observations_use_causal_history(self):
        checkpoint = {'timeline_hz': 60., 'sampling': {'obs': {'rgb': ('RGB', 2, 2),
                      'current_pose_7d': ('SPATIAL', 1, 2)}},
                      'observation_shapes': {'rgb': [2, 3, 2, 2], 'current_pose_7d': [2, 7]},
                      'normalization': {'current_pose_7d': (np.zeros(3), np.ones(3))}}
        pose = np.array([.1, .2, .3, 1, 0, 0, 0])
        low = [(t, 0, {'current_pose_7d': pose}) for t in (0., 1/60, 2/60)]
        cameras = [(t, 0, SimpleNamespace(rgb=np.full((2, 2, 3), value, dtype=np.uint8)), {})
                   for t, value in ((0., 0), (2/60, 255))]
        obs = make_observations(checkpoint, low, cameras, 2/60)
        self.assertEqual(obs['rgb'][0].mean(), 0.)
        self.assertEqual(obs['rgb'][1].mean(), 1.)
        with self.assertRaisesRegex(ValueError, 'not enough observation history'):
            at_or_before(low, -1.)

    def test_invalid_rates(self):
        ckpt = {'horizon': 8, 'timeline_hz': 60, 'sampling': {'actions': {'x': ('TS', 2, 8)}},
                'config': {'tokenizer': {'latent_horizon': 2}, 'diffusion': {'max_inpaint_latents': 1}}}
        settings = {'action_hz': 30, 'planner_hz': 7.5, 'num_actions_to_execute': 4, 'inpaint_latents': 1,
                    'fast_decoder_hz': 30, 'control_hz': 500,
                    'state_max_age_seconds': .2, 'camera_max_age_seconds': .3, 'request_timeout_seconds': 2}
        validate_settings(settings, ckpt)
        settings['action_hz'] = 60
        with self.assertRaisesRegex(ValueError, 'action_hz'):
            validate_settings(settings, ckpt)
        settings['action_hz'] = 30
        settings['fast_decoder_hz'] = 60
        with self.assertRaisesRegex(ValueError, 'fast_decoder_hz'):
            validate_settings(settings, ckpt)
        settings['fast_decoder_hz'] = 30
        settings['num_actions_to_execute'] = 3
        with self.assertRaisesRegex(ValueError, 'latent segments'):
            validate_settings(settings, ckpt)


if __name__ == '__main__':
    unittest.main()
