"""End-to-end checks for recorded and synchronized RGB-D videos."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from data_collection.data_loader import DatasetConfigurationError, SynchronizedEpisodeDataset
from data_collection.data_recorder import EpisodeRecorder, RgbdFrame, ENCODER_QUEUE_SIZE
from data_collection.data_synchronizer import SynchronizationError, synchronize_episode
from data_collection.video_io import decode_depth, encode_depth, read_video


class FakeRedis:
    def __init__(self):
        self.values = {}

    def set(self, *args, **kwargs):
        self.values[args[0]] = args[1]

    def get(self, key):
        return self.values.get(key)


class FakeCamera:
    def __init__(self, calibration):
        self.calibration = calibration
        self.frame = None

    def read_latest(self):
        return self.frame

    def close(self):
        pass


class VideoPipelineTest(unittest.TestCase):
    def test_record_align_and_load_across_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            redis = FakeRedis()
            recorder = EpisodeRecorder(root / 'raw', redis, 'unused')
            recorder.start()
            stamps = np.array([0., .028, .061, .096, .14], dtype=np.float64)
            depth_frames = [np.full((16, 16), .5 + i * .2, np.float32) for i in range(5)]
            calibration = {'camera_name': 'top_down_camera', 'width': 16, 'height': 16,
                'fx': 10., 'fy': 10., 'cx': 7.5, 'cy': 7.5, 'near': .01, 'far': 10.,
                'camera_to_base': np.eye(4).tolist(), 'camera_axes': 'mujoco',
                'pixel_origin': 'top_left', 'depth_type': 'camera_z_meters'}
            camera = FakeCamera(calibration)
            recorder._camera_reader = camera
            for i, timestamp in enumerate(stamps):
                camera.frame = RgbdFrame(np.full((16, 16, 3), i * 40, np.uint8), depth_frames[i], i, i + 1)
                redis.values['sim::franka::simulation_time'] = str(timestamp)
                recorder.capture_camera()
                b = recorder._low_dimensional['gripper_q_des']
                b['values'].append(np.array([i / 4], np.float32))
                b['simulation_timestamps'].append(timestamp)
                b['system_timestamps'].append(i)
            deadline = time.monotonic() + 5
            while len(recorder._encoder.timestamps['simulation_timestamps']) < 5 and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual(len(recorder._encoder.timestamps['simulation_timestamps']), 5)
            self.assertLessEqual(recorder._encoder.frames.qsize(), ENCODER_QUEUE_SIZE)
            raw = recorder.stop_and_save()
            self.assertTrue((raw / 'camera_calibration.json').is_file())
            with np.load(raw / 'camera_timestamps.npz') as recorded:
                np.testing.assert_allclose(recorded['simulation_timestamps'], stamps)
                np.testing.assert_array_equal(recorded['capture_system_timestamps'], np.arange(5))
            raw_depth = list(read_video(raw / 'depth.mp4'))
            np.testing.assert_array_equal(raw_depth[0], encode_depth(depth_frames[0]))
            sync = root / 'episodes' / 'ep1'
            synchronize_episode(raw, sync, chunk_size=2)
            metadata = json.loads((sync / 'metadata.json').read_text())
            self.assertEqual([c['count'] for c in metadata['chunks']], [2, 2, 1])
            decoded_depth = [frame for chunk in metadata['chunks'] for frame in read_video(sync / chunk['depth'])]
            np.testing.assert_array_equal(np.stack(decoded_depth), np.stack(raw_depth))
            config = {'synchronized_root': str(sync.parent), 'train_ratio': 1.,
                      'obs': {'rgb': {'type': 'RGB', 'dss': 2, 'obs_horizon': 3}},
                      'actions': {'gripper_q_des': {'type': 'TS', 'dss': 2, 'action_horizon': 1}}}
            path = root / 'loader.yaml'
            path.write_text(yaml.safe_dump(config))
            dataset = SynchronizedEpisodeDataset(path)
            sample = dataset[8]['obs']
            self.assertEqual(tuple(sample['rgb'].shape), (3, 3, 16, 16))
            depth = dataset._camera_frames(dataset.episodes[0], np.array([2, 3, 3]), 'depth')
            expected = np.stack([decode_depth(raw_depth[i]) for i in (2, 3, 3)])
            np.testing.assert_allclose(depth, expected, atol=1e-6)
            config['obs']['depth'] = {'type': 'DEPTH', 'dss': 2, 'obs_horizon': 3}
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(DatasetConfigurationError, 'DEPTH is not a supported modality'):
                SynchronizedEpisodeDataset(path)
            del config['obs']['depth']
            path.write_text(yaml.safe_dump(config))
            with self.assertRaises(SynchronizationError):
                synchronize_episode(raw, root / 'bad', chunk_size=0)
            depth_path = sync / metadata['chunks'][0]['depth']
            original = depth_path.read_bytes()
            depth_path.write_bytes(b'corrupted video')
            dataset._rgb_cache.clear()
            with self.assertRaisesRegex(DatasetConfigurationError, 'cannot decode|invalid frame'):
                dataset._decode_chunk(dataset.episodes[0], 0, 'depth')
            depth_path.write_bytes(original)
            (sync / metadata['chunks'][0]['rgb']).unlink()
            with self.assertRaisesRegex(DatasetConfigurationError, 'missing or invalid'):
                SynchronizedEpisodeDataset(path)

    def test_depth_clamping_and_lossless_video(self):
        with tempfile.TemporaryDirectory() as directory:
            from data_collection.video_io import VideoWriter
            source = np.linspace(-1., 5., 256, dtype=np.float32).reshape(16, 16)
            source[0, 0] = np.nan
            expected = encode_depth(source)
            writer = VideoWriter(Path(directory) / 'depth.mp4', 16, 16, lossless=True)
            writer.write(expected)
            writer.close()
            actual = list(read_video(Path(directory) / 'depth.mp4'))[0]
            np.testing.assert_array_equal(actual, expected)
            depth = decode_depth(actual)
            np.testing.assert_array_less(depth, np.full_like(depth, 3.001))
            np.testing.assert_array_less(np.full_like(depth, .049), depth)

    def test_encoder_failure_retains_incomplete_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            redis = FakeRedis()
            recorder = EpisodeRecorder(Path(directory), redis, 'unused')
            recorder.start()
            camera = FakeCamera({'camera_name': 'test'})
            camera.frame = RgbdFrame(np.zeros((3, 3, 3), np.uint8), np.ones((3, 3), np.float32), 1, 1)
            recorder._camera_reader = camera
            redis.values['sim::franka::simulation_time'] = '1.0'
            recorder.capture_camera()
            recorder._encoder.thread.join(timeout=5)
            self.assertIsNotNone(recorder._encoder.error)
            with self.assertRaisesRegex(RuntimeError, 'video encoder failed'):
                recorder.check_encoder()
            self.assertEqual(redis.values['data_recorder::recording'], 'false')
            self.assertTrue((recorder._temporary_path / 'INCOMPLETE.txt').is_file())
            self.assertFalse(recorder._episode_path.exists())

    def test_empty_recording_is_marked_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            redis = FakeRedis()
            recorder = EpisodeRecorder(Path(directory), redis, 'unused')
            recorder.start()
            with self.assertRaisesRegex(RuntimeError, 'no complete RGB-D'):
                recorder.stop_and_save()
            self.assertEqual(redis.values['data_recorder::recording'], 'false')
            self.assertTrue((recorder._temporary_path / 'INCOMPLETE.txt').is_file())
            self.assertFalse(recorder._episode_path.exists())

    def test_close_finalizes_active_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            redis = FakeRedis()
            recorder = EpisodeRecorder(Path(directory), redis, 'unused')
            recorder.start()
            camera = FakeCamera({'camera_name': 'test'})
            camera.frame = RgbdFrame(np.zeros((16, 16, 3), np.uint8), np.ones((16, 16), np.float32), 1, 1)
            recorder._camera_reader = camera
            redis.values['sim::franka::simulation_time'] = '1.0'
            recorder.capture_camera()
            output = recorder._episode_path
            recorder.close()
            self.assertTrue((output / 'rgb.mp4').exists())
            self.assertTrue((output / 'depth.mp4').exists())
            self.assertEqual(redis.values['data_recorder::recording'], 'false')

    def test_full_queue_stops_without_dropping_silently(self):
        started = threading.Event()
        release = threading.Event()
        class SlowWriter:
            def __init__(self, *args, **kwargs): pass
            def write(self, frame):
                started.set()
                release.wait(5)
            def close(self): pass
        with tempfile.TemporaryDirectory() as directory, patch('data_collection.data_recorder.VideoWriter', SlowWriter):
            redis = FakeRedis()
            recorder = EpisodeRecorder(Path(directory), redis, 'unused')
            recorder.start()
            camera = FakeCamera({'camera_name': 'test'})
            recorder._camera_reader = camera
            redis.values['sim::franka::simulation_time'] = '1.0'
            def capture(i):
                camera.frame = RgbdFrame(np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), np.float32), i, i + 1)
                recorder.capture_camera()
            capture(0)
            self.assertTrue(started.wait(2))
            for i in range(1, ENCODER_QUEUE_SIZE + 1): capture(i)
            errors = []
            def overflow():
                try: capture(ENCODER_QUEUE_SIZE + 1)
                except RuntimeError as error: errors.append(str(error))
            thread = threading.Thread(target=overflow)
            thread.start()
            deadline = time.monotonic() + 2
            while recorder.recording and time.monotonic() < deadline: time.sleep(.01)
            release.set()
            thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertTrue(errors and 'queue is full' in errors[0])
            self.assertEqual(redis.values['data_recorder::recording'], 'false')
            self.assertTrue((recorder._temporary_path / 'INCOMPLETE.txt').exists())
            self.assertFalse(recorder._episode_path.exists())


if __name__ == '__main__':
    unittest.main()
