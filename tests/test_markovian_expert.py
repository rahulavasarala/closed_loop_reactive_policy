"""Behavioral checks for the expert's object selection and destination order."""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from high_level_controller.markovian_expert import ExpertPolicy, PolicyConfig, main


class BlockOrderTest(unittest.TestCase):
    def test_near_block_first_independent_of_name_and_destination(self):
        policy = ExpertPolicy(MagicMock(), PolicyConfig())
        for near in ("rectangle_1", "rectangle_2"):
            objects = {
                name: (np.array([0.4, 0.1 if name == near else 0.3, 0.06]), np.array([1., 0., 0., 0.]))
                for name in ("rectangle_1", "rectangle_2")
            }
            policy._new_trial()
            policy._select_block_order({"objects": objects})
            self.assertEqual(policy._current_block({"objects": objects})[0], near)
            np.testing.assert_allclose(policy._destination_goal()[:2], [0.31, -0.20])
            policy.block_index = 1
            self.assertNotEqual(policy._current_block({"objects": objects})[0], near)
            np.testing.assert_allclose(policy._destination_goal()[:2], [0.49, -0.20])

    def test_equal_y_is_deterministic(self):
        policy = ExpertPolicy(MagicMock(), PolicyConfig())
        objects = {name: (np.array([0.4, 0.2, 0.06]), None)
                   for name in ("rectangle_1", "rectangle_2")}
        policy._select_block_order({"objects": objects})
        self.assertEqual(policy.block_order, ["rectangle_1", "rectangle_2"])


class ObserveTest(unittest.TestCase):
    def test_observer_reads_telemetry_without_writing(self):
        client = MagicMock()
        client.mget.return_value = ['[0.1, 0.2, 0.3]', '[1, 0, 0, 0]', '0.4', '2.0', '3.5', '1.2', '1.3']
        policy = ExpertPolicy(client, PolicyConfig())
        with patch('high_level_controller.markovian_expert.time.sleep',
                   side_effect=lambda _: setattr(policy, 'shutdown_requested', True)):
            policy.observe()
        snapshot = policy.gui_snapshot()
        self.assertEqual(snapshot['phase'], 'observing')
        self.assertEqual(snapshot['position'], [0.1, 0.2, 0.3])
        self.assertEqual((snapshot['pressure'], snapshot['left_force'], snapshot['right_force']),
                         (2.0, 1.2, 1.3))
        self.assertEqual(snapshot['predicted_pressure'], 3.5)
        self.assertIn('sim::franka::predicted_desired_pressure', client.mget.call_args.args[0])
        self.assertIsNotNone(snapshot['age'])
        client.set.assert_not_called()
        client.pipeline.assert_not_called()

    def test_observe_main_does_not_enter_command_paths(self):
        with patch('sys.argv', ['markovian_expert.py', '--observe']), \
             patch('high_level_controller.markovian_expert.redis.Redis') as client, \
             patch('high_level_controller.markovian_expert.run_gui') as gui:
            self.assertEqual(main(), 0)
        self.assertTrue(gui.call_args.kwargs['observe'])
        client.return_value.mget.assert_not_called()
        client.return_value.set.assert_not_called()
        client.return_value.pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
