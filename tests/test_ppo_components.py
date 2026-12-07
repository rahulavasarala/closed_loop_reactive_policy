import unittest
import math

from post_training.rewards import RewardConfig, placed_blocks, reward_components
from post_training.rollouts import DecoderTick, EpisodeBatch, TransitionCollector


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.config = RewardConfig()
    def test_gaussian_force_tracking_including_zero_target(self):
        self.assertEqual(reward_components([2, 1], 2, self.config)[0], 1.)
        self.assertAlmostEqual(reward_components([2.2, 1], 2, self.config)[0], math.exp(-.5))
        self.assertAlmostEqual(reward_components([2.4, 1], 2, self.config)[0], math.exp(-2))
        self.assertAlmostEqual(reward_components([1.8, 1], 2, self.config)[0], math.exp(-.5))
        far_reward = reward_components([0, 0], 2, self.config)[0]
        self.assertGreater(far_reward, 0.)
        self.assertTrue(math.isclose(far_reward, math.exp(-50), rel_tol=1e-12))
        self.assertEqual(reward_components([10, 1], 2, self.config)[0], 0.)
        self.assertEqual(reward_components([0, 0], 0, self.config)[0], 1.)
        self.assertAlmostEqual(reward_components([.1, 0], 0, self.config)[0], math.exp(-.125))
        self.assertAlmostEqual(reward_components([0, 0], 2, RewardConfig(force_sigma_n=3))[0], math.exp(-2/9))
        total, components = reward_components([0, 0], 0, self.config, contact_loss_outside_destination=True)
        self.assertEqual(total, -4.)
        self.assertEqual(components, {'force': 1., 'contact_loss': -5.})
        with self.assertRaises(ValueError):
            RewardConfig(force_sigma_n=0)
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            reward_components([-1, -.1], 0, self.config)

    def test_distinct_destination_matching(self):
        blocks = {'a': [.31, -.20, .07], 'b': [.32, -.20, .07]}
        self.assertEqual(len(placed_blocks(blocks, self.config)), 1)
        blocks['b'] = [.49, -.20, .07]
        self.assertEqual(placed_blocks(blocks, self.config), {'a', 'b'})


class TransitionTest(unittest.TestCase):
    @staticmethod
    def tick(time, generation):
        return DecoderTick(time, generation, {'time': time}, None, None, 0., 0., None)

    def test_pair_and_reject_reset_and_gaps(self):
        collector = TransitionCollector(.05)
        self.assertIsNone(collector.push(self.tick(1., 0)))
        previous, next_observation = collector.push(self.tick(1.03, 0))
        self.assertEqual(previous.simulation_time, 1.)
        self.assertEqual(next_observation['time'], 1.03)
        self.assertIsNone(collector.push(self.tick(1.04, 1)))
        self.assertIsNone(collector.push(self.tick(1.2, 1)))
        self.assertIsNone(collector.push(self.tick(1.2, 1)))
        collector.clear()
        self.assertIsNone(collector.push(self.tick(1.23, 1)))

    def test_batch_excludes_failures(self):
        batch = EpisodeBatch(3)
        batch.finish([1, 2], 'timeout')
        batch.finish([3], 'success')
        batch.finish([], 'interrupted')
        self.assertTrue(batch.complete)
        self.assertEqual(batch.retained, [(1, 2), (3,)])
        self.assertEqual(batch.counts, {'success': 1, 'timeout': 1, 'interrupted': 1})
        with self.assertRaises(RuntimeError):
            batch.finish([4], 'success')

    def test_timeout_retained_and_interrupted_discarded(self):
        batch = EpisodeBatch(2)
        batch.finish([1], 'timeout')
        batch.finish([2], 'interrupted')
        self.assertEqual(batch.retained, [(1,)])
