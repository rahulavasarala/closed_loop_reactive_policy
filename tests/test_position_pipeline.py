"""Exercise state-only recording, synchronization, and policy observations."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from data_collection.data_recorder import EpisodeRecorder, LOW_DIMENSIONAL_MODALITIES
from data_collection.data_synchronizer import synchronize_episode
from data_collection.data_loader import SynchronizedEpisodeDataset


class FakeRedis:
    def __init__(self):
        self.values = {}

    def set(self, key, value, **kwargs):
        self.values[key] = value

    def mget(self, keys):
        return [self.values.get(key) for key in keys]


class PositionPipelineTest(unittest.TestCase):
    def test_state_recording_and_training_inputs(self):
        self.assertEqual(LOW_DIMENSIONAL_MODALITIES['rectangle_1_position'], 'sim::objects::rectangle_1::position')
        self.assertEqual(LOW_DIMENSIONAL_MODALITIES['rectangle_2_position'], 'sim::objects::rectangle_2::position')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = FakeRedis()
            recorder = EpisodeRecorder(root / 'raw', client, 'unused', record_camera=False)
            recorder.start()
            for i in range(10):
                for name, key in LOW_DIMENSIONAL_MODALITIES.items():
                    value = [0.1, 0.2, 0.3, 1, 0, 0, 0] if name.endswith('_pose_7d') else [0.1]
                    if name == 'simulation_time':
                        value = i / 60
                    if name.startswith('rectangle_'):
                        value = [0.1 + i / 100, 0.2, 0.3] if name.startswith('rectangle_1') else [0.4, 0.5, 0.6]
                    client.values[key] = json.dumps(value)
                recorder.capture_low_dimensional()
            raw = recorder.stop_and_save()
            self.assertFalse((raw / 'rgb.mp4').exists())
            with np.load(raw / 'rectangle_1_position.npz') as data:
                self.assertEqual(data['values'].shape, (10, 3))
                np.testing.assert_allclose(data['values'][-1], [0.19, 0.2, 0.3])
            synchronized = root / 'sync' / raw.name
            synchronize_episode(raw, synchronized)
            with np.load(synchronized / 'timeline.npz') as data:
                self.assertEqual(data['rectangle_2_position'].shape, (10, 3))
                self.assertNotIn('camera_frame_indices', data)
            config = yaml.safe_load(Path('data_collection/data_loader_positions.yaml').read_text())
            config.update(synchronized_root=str(root / 'sync'), normalization_path=str(root / 'normalization.npz'), train_ratio=1.0)
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            dataset = SynchronizedEpisodeDataset(path)
            sample = dataset[3]
            self.assertEqual(tuple(sample['obs']['rectangle_1_position'].shape), (2, 3))
            self.assertNotIn('point_cloud', sample['obs'])
            from training.train_diffusion_policy_rdp import ObservationEncoder
            from omegaconf import OmegaConf
            encoder = ObservationEncoder(sample['obs'], [240, 320], False,
                                         OmegaConf.create({'use_color': True}))
            self.assertIsNone(encoder.point_encoder)
            self.assertEqual(len(encoder.images), 0)
            output = encoder({k: v.unsqueeze(0) for k, v in sample['obs'].items()})
            self.assertTrue(output.isfinite().all())
            from training.inference_runner import make_observations
            episode = dataset.episodes[0]
            names = list(config['obs'])
            low = [(float(t), 0, {name: episode.timeline[name][i] for name in names})
                   for i, t in enumerate(episode.timeline['simulation_timestamps'])]
            checkpoint = {'timeline_hz': 60., 'normalization': dataset.normalizer.statistics,
                          'sampling': {'obs': {name: (spec['type'], spec['dss'], spec['obs_horizon'])
                                               for name, spec in config['obs'].items()}},
                          'observation_shapes': {name: list(value.shape) for name, value in sample['obs'].items()}}
            live = make_observations(checkpoint, low, [], low[6][0])
            for name, expected in dataset[6]['obs'].items():
                np.testing.assert_allclose(live[name], expected.numpy(), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
