"""Geometry and synchronized point-cloud integration tests."""
import json
import tempfile
import unittest
import os
import shutil
import subprocess
import sys
from unittest.mock import patch
from pathlib import Path

import numpy as np
import yaml

from data_collection.create_point_cloud import augment_point_cloud, create_point_cloud
import torch
from data_collection.data_loader import DatasetConfigurationError, SynchronizedEpisodeDataset
from data_collection.data_synchronizer import synchronize_episode
from data_collection.video_io import VideoWriter, encode_depth


def write_video_pair(directory, colors, depths, *, chunk=False):
    height, width = depths.shape[1:]
    rgb_name = 'rgb_000000.mp4' if chunk else 'rgb.mp4'
    depth_name = 'depth_000000.mp4' if chunk else 'depth.mp4'
    rgb = VideoWriter(directory / rgb_name, width, height, lossless=False, gop_size=2 if chunk else None)
    depth = VideoWriter(directory / depth_name, width, height, lossless=True, gop_size=2 if chunk else None)
    try:
        for color, distance in zip(colors, depths):
            rgb.write(color)
            depth.write(encode_depth(distance))
    finally:
        rgb.close()
        depth.close()
    if chunk:
        (directory / 'metadata.json').write_text(json.dumps({
            'format_version': 2, 'gop_size': 2, 'inverse_depth': False, 'depth_range': [.05, 3.], 'camera_fps': 30,
            'height': height, 'width': width,
            'camera_frame_count': len(colors),
            'chunks': [{'rgb': rgb_name, 'depth': depth_name, 'start': 0, 'count': len(colors)}],
        }))
    else:
        (directory / 'camera_metadata.json').write_text(json.dumps({
            'format_version': 1, 'inverse_depth': False, 'depth_range': [.05, 3.], 'frame_count': len(colors),
        }))


class PointCloudTest(unittest.TestCase):
    def setUp(self):
        self.calibration = {'camera_name': 'top_down_camera', 'width': 2, 'height': 2,
                            'fx': 1., 'fy': 1., 'cx': 0., 'cy': 0., 'near': .1, 'far': 5.,
                            'camera_to_base': [[1, 0, 0, 0], [0, 1, 0, 0],
                                               [0, 0, 1, 2], [0, 0, 0, 1]],
                            'camera_axes': 'mujoco', 'pixel_origin': 'top_left',
                            'depth_type': 'camera_z_meters'}
        self.params = {'workspace_min': [-2., -2., -2.], 'workspace_max': [2., 2., 2.],
                       'num_points': 4, 'augmentation': {'color_jitter': 0., 'position_noise_std_m': 0.,
                                                           'translation_m': 0., 'rotation_deg': 0.}}

    def test_backprojection_order_crop_and_determinism(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        rgb[0, 1] = [255, 128, 0]
        depth = np.array([[0., 1.], [np.nan, 5.]], dtype=np.float32)
        result = create_point_cloud(rgb, depth, self.calibration, self.params, seed=9)
        expected = np.array([1., 128/255., 0., 1., 0., 1.])
        np.testing.assert_allclose(result, np.tile(expected, (4, 1)), atol=1e-6)
        np.testing.assert_array_equal(result, create_point_cloud(rgb, depth, self.calibration, self.params, seed=9))
        self.params['workspace_max'] = [.5, .5, .5]
        with self.assertRaisesRegex(ValueError, 'no valid points'):
            create_point_cloud(rgb, depth, self.calibration, self.params)

    def test_224_camera_still_samples_1024_points(self):
        self.calibration.update(width=224, height=224, fx=270., fy=270., cx=111.5, cy=111.5)
        self.params['num_points'] = 1024
        rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
        depth = np.ones((224, 224), dtype=np.float32)
        cloud = create_point_cloud(rgb, depth, self.calibration, self.params, seed=42)
        self.assertEqual(cloud.shape, (1024, 6))
        self.assertTrue(np.isfinite(cloud).all())

    def test_transform_rotation_and_saturated_depth(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
        depth = np.array([[1., 3.]], dtype=np.float32)
        self.calibration.update(width=2, height=1, fx=1., fy=1., cx=0., cy=0.,
                                camera_to_base=[[0, -1, 0, 1], [1, 0, 0, 2],
                                                [0, 0, 1, 3], [0, 0, 0, 1]])
        self.params.update(workspace_min=[.9, 1.9, 1.9], workspace_max=[1.1, 2.1, 2.1])
        actual = create_point_cloud(rgb, depth, self.calibration, self.params, depth_range=(.05, 3.))
        np.testing.assert_allclose(actual, np.tile([1, 0, 0, 1, 2, 2], (4, 1)))
        with self.assertRaisesRegex(ValueError, 'no valid points'):
            create_point_cloud(rgb, np.full_like(depth, 3.), self.calibration, self.params, depth_range=(.05, 3.))

    def test_training_augmentation_reproducible_and_temporally_consistent(self):
        cloud = np.tile(np.array([[.5, .5, .5, .1, .2, .3], [.3, .4, .5, .4, .2, .3]], np.float32), (2, 1, 1))
        self.params['augmentation'] = {'color_jitter': .05, 'position_noise_std_m': 0.,
                                       'translation_m': .01, 'rotation_deg': 3.}
        torch.manual_seed(42)
        a = augment_point_cloud(cloud, self.params)
        torch.manual_seed(42)
        b = augment_point_cloud(cloud, self.params)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[0], a[1])
        self.assertFalse(np.allclose(a, cloud))
        self.assertLessEqual(np.max(np.abs(a[..., :3] - cloud[..., :3])), .050001)
        np.testing.assert_allclose(np.linalg.norm(a[0, 0, 3:] - a[0, 1, 3:]),
                                   np.linalg.norm(cloud[0, 0, 3:] - cloud[0, 1, 3:]), atol=1e-6)
        self.params['augmentation']['position_noise_std_m'] = .002
        torch.manual_seed(42)
        c = augment_point_cloud(cloud, self.params)
        self.assertFalse(np.array_equal(c[0, :, 3:], c[1, :, 3:]))

    def test_loader_windows_and_legacy_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = root / 'episodes' / 'episode_1'
            episode.mkdir(parents=True)
            write_video_pair(episode, np.stack([np.full((2, 2, 3), n, np.uint8) for n in (40, 200)]),
                             np.ones((2, 2, 2), np.float32), chunk=True)
            np.savez(episode / 'timeline.npz', simulation_timestamps=np.arange(4)/60,
                     camera_frame_indices=np.array([0, 0, 1, 1]), camera_simulation_timestamps=np.array([0., 2/60]),
                     desired_pose=np.ones((4, 1), np.float32))
            (episode / 'camera_calibration.json').write_text(json.dumps(self.calibration))
            config = {'synchronized_root': str(root / 'episodes'), 'train_ratio': 1.,
                      'obs': {'point_cloud': {'type': 'POINT_CLOUD', 'dss': 2, 'obs_horizon': 2}},
                      'actions': {'desired_pose': {'type': 'TS', 'dss': 1, 'action_horizon': 2}}}
            (root / 'loader.yaml').write_text(yaml.safe_dump(config))
            (root / 'params.yaml').write_text(yaml.safe_dump(self.params))
            ds = SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml')
            with patch('data_collection.data_loader.create_point_cloud', wraps=create_point_cloud) as build:
                cloud = ds[2]['obs']['point_cloud'].numpy()
                np.testing.assert_array_equal(ds[2]['obs']['point_cloud'].numpy(), cloud)
                self.assertEqual(build.call_count, 4)
            uncached = SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml',
                                                   rgb_cache_bytes=0, depth_cache_bytes=0)
            np.testing.assert_array_equal(uncached[2]['obs']['point_cloud'].numpy(), cloud)
            self.assertEqual(uncached.frame_reader.sizes['rgb'], 0)
            self.assertEqual(cloud.shape, (2, 4, 6))
            self.assertGreater(cloud[1, :, :3].mean(), cloud[0, :, :3].mean())
            shutil.copytree(episode, episode.parent / 'episode_2')
            config['train_ratio'] = .5
            (root / 'loader.yaml').write_text(yaml.safe_dump(config))
            self.params['augmentation']['translation_m'] = .01
            (root / 'params.yaml').write_text(yaml.safe_dump(self.params))
            train = SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml')
            viewer = SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml',
                                                augment_point_clouds=False)
            validation = SynchronizedEpisodeDataset(root / 'loader.yaml', split='validation',
                                                    point_cloud_parameters=root / 'params.yaml')
            torch.manual_seed(10)
            augmented = train[0]['obs']['point_cloud'].numpy()
            torch.manual_seed(10)
            np.testing.assert_array_equal(augmented, train[0]['obs']['point_cloud'].numpy())
            torch.manual_seed(11)
            self.assertFalse(np.array_equal(augmented, train[0]['obs']['point_cloud'].numpy()))
            unaugmented = viewer[0]['obs']['point_cloud'].numpy()
            self.assertFalse(np.array_equal(augmented, unaugmented))
            np.testing.assert_array_equal(validation[0]['obs']['point_cloud'].numpy(), unaugmented)
            config['train_ratio'] = 1.
            (root / 'loader.yaml').write_text(yaml.safe_dump(config))
            (episode / 'camera_calibration.json').unlink()
            with self.assertRaisesRegex(DatasetConfigurationError, 'requires recorded fixed-camera calibration'):
                SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml')

    def test_synchronizer_copies_camera_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw'
            raw.mkdir()
            timestamps = np.arange(3, dtype=np.float64) / 30
            common = {'simulation_timestamps': timestamps, 'system_timestamps': np.arange(3, dtype=np.int64)}
            write_video_pair(raw, np.zeros((3, 2, 2, 3), np.uint8), np.ones((3, 2, 2), np.float32))
            np.savez(raw / 'camera_timestamps.npz', **common, capture_system_timestamps=np.arange(3))
            np.savez(raw / 'state.npz', values=np.zeros((3, 1), np.float32), **common)
            (raw / 'camera_calibration.json').write_text(json.dumps(self.calibration))
            synchronize_episode(raw, root / 'synchronized')
            copied = json.loads((root / 'synchronized/camera_calibration.json').read_text())
            self.assertEqual(copied, self.calibration)

    def test_dp3_two_stage_training_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = root / 'episodes' / 'ep1'
            episode.mkdir(parents=True)
            self.calibration.update(width=32, height=32, fx=20., fy=20., cx=15.5, cy=15.5)
            (episode / 'camera_calibration.json').write_text(json.dumps(self.calibration))
            write_video_pair(episode, np.stack([np.full((32, 32, 3), n, np.uint8) for n in (40, 80, 120, 160)]),
                             np.ones((4, 32, 32), np.float32), chunk=True)
            poses = np.tile(np.array([.4, 0., .5, 1., 0., 0., 0.], np.float32), (8, 1))
            np.savez(episode / 'timeline.npz', simulation_timestamps=np.arange(8)/60,
                     camera_frame_indices=np.repeat(np.arange(4), 2), camera_simulation_timestamps=np.arange(4)/30,
                     current_pose_7d=poses, desired_pose_7d=poses,
                     gripper_q_des=np.linspace(0, 1, 8, dtype=np.float32),
                     desired_pressure=np.linspace(0, 2, 8, dtype=np.float32),
                     left_fingertip_force=np.zeros((8, 3), np.float32), right_fingertip_force=np.ones((8, 3), np.float32))
            config = {'synchronized_root': str(root / 'episodes'), 'train_ratio': 1.,
                      'obs': {'point_cloud': {'type': 'POINT_CLOUD', 'dss': 2, 'obs_horizon': 2},
                              'rgb': {'type': 'RGB', 'dss': 2, 'obs_horizon': 2},
                              'current_pose_7d': {'type': 'SPATIAL', 'dss': 1, 'obs_horizon': 3}},
                      'actions': {'desired_pose_7d': {'type': 'SPATIAL', 'dss': 2, 'action_horizon': 8},
                                  'gripper_q_des': {'type': 'TS', 'dss': 2, 'action_horizon': 8},
                                  'desired_pressure': {'type': 'TS', 'dss': 2, 'action_horizon': 8}}}
            (root / 'loader.yaml').write_text(yaml.safe_dump(config))
            self.params['num_points'] = 16
            (root / 'params.yaml').write_text(yaml.safe_dump(self.params))
            repo = Path(__file__).resolve().parent.parent
            cmd = [sys.executable, str(repo / 'training/train_diffusion_policy_rdp.py'),
                   f'loader_config={root / "loader.yaml"}', f'point_cloud_parameters={root / "params.yaml"}',
                   'device=cpu', 'tokenizer.epochs=1', 'tokenizer.latent_horizon=2',
                   'tokenizer.decoder_input_keys=[left_fingertip_force,current_pose_7d]',
                   'diffusion.epochs=1', 'diffusion.max_train_steps=1', 'diffusion.max_inpaint_latents=1',
                   'dataloader.batch_size=2', 'dataloader.num_workers=0', 'diffusion.down_dims=[32,64,128]', 'diffusion.image_size=[32,32]',
                   'diffusion.dp3.feature_dim=16', 'diffusion.inference_steps=2', f'hydra.run.dir={root / "run"}']
            env = dict(os.environ, OMP_NUM_THREADS='2', HF_HOME=str(root / 'hf'))
            result = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((root / 'run/checkpoints/latest.ckpt').is_file())
            sys.path.insert(0, str(repo / 'training'))
            from inference_common import checkpoint_digest, load_models, pack_message, unpack_message
            from inference_server import predict
            from inference_runner import decode_increment, validate_settings
            checkpoint, at, policy = load_models(root / 'run/checkpoints/latest.ckpt')
            self.assertEqual([f['key'] for f in checkpoint['decoder_schema']], ['left_fingertip_force', 'current_pose_7d'])
            policy.inference_steps = 2
            dataset = SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml')
            np.testing.assert_allclose(dataset[0]['actions']['gripper_q_des'][:, 0].numpy(),
                                       np.array([1, 3, 5, 7, 7, 7, 7, 7]) / 7, atol=1e-6)
            observations = {key: value.numpy() for key, value in dataset[0]['obs'].items()}
            observations['latent_prefix'] = np.zeros((1, at.n_embed), dtype=np.float32)
            observations['prefix_times'] = np.array([1.])
            metadata = {'request_id': 17, 'anchor_time': 1.}
            request, observations = unpack_message(pack_message(metadata, observations))
            response, prediction = predict(checkpoint, policy, 'cpu', request, observations)
            self.assertEqual(response['request_id'], 17)
            self.assertEqual(prediction['latent'].shape, (2, 16))
            np.testing.assert_allclose(np.diff(prediction['action_times']), 1/30)
            state = {'left_fingertip_force': np.zeros(3), 'current_pose_7d': poses[0]}
            pose, grip, pressure, _ = decode_increment(checkpoint, at, prediction['latent'][0], state, None)
            self.assertEqual(pose.shape, (7,))
            self.assertTrue(np.isfinite(grip))
            self.assertTrue(np.isfinite(pressure))
            state_changed = {'left_fingertip_force': np.ones(3) * 5, 'current_pose_7d': poses[0]}
            pose_changed, _, _, _ = decode_increment(checkpoint, at, prediction['latent'][0], state_changed, None)
            self.assertGreater(np.linalg.norm(pose_changed - pose), 1e-7)
            import zmq
            endpoint = f'ipc://{root / "inference.sock"}'
            server = subprocess.Popen([sys.executable, str(repo / 'training/inference_server.py'),
                                       '--checkpoint', str(root / 'run/checkpoints/latest.ckpt'),
                                       '--bind', endpoint], cwd=repo, env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            context = zmq.Context()
            sock = context.socket(zmq.REQ)
            sock.setsockopt(zmq.LINGER, 0)
            try:
                sock.connect(endpoint)
                wire_metadata = {**metadata, 'checkpoint_digest': checkpoint_digest(root / 'run/checkpoints/latest.ckpt')}
                sock.send_multipart(pack_message(wire_metadata, observations))
                if not sock.poll(20000):
                    if server.poll() is not None:
                        self.fail(f'inference server exited: {server.stderr.read().decode()}')
                    self.fail('inference server timed out')
                response, output = unpack_message(sock.recv_multipart())
                self.assertEqual(response['status'], 'ok')
                self.assertEqual(output['latent'].shape, (2, 16))
                wire_metadata['checkpoint_digest'] = 'mismatch'
                sock.send_multipart(pack_message(wire_metadata, observations))
                self.assertTrue(sock.poll(5000))
                response, _ = unpack_message(sock.recv_multipart())
                self.assertEqual(response['status'], 'error')
                self.assertIn('checkpoints differ', response['error'])
            finally:
                sock.close()
                context.term()
                server.terminate()
                server.wait(timeout=10)
                server.stderr.close()
            validate_settings({'action_hz': 30, 'planner_hz': 7.5, 'num_actions_to_execute': 4,
                               'fast_decoder_hz': 30, 'inpaint_latents': 1,
                               'control_hz': 500, 'state_max_age_seconds': .2,
                               'camera_max_age_seconds': .3, 'request_timeout_seconds': 2}, checkpoint)
            result = subprocess.run(cmd + ['resume=true', 'diffusion.epochs=2'], cwd=repo, env=env,
                                    text=True, capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('diffusion epoch=1', result.stdout)
            self.params['num_points'] = 12
            (root / 'params.yaml').write_text(yaml.safe_dump(self.params))
            result = subprocess.run(cmd + ['resume=true'], cwd=repo, env=env, text=True,
                                    capture_output=True, timeout=90)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Checkpoint point-cloud parameters or calibration differ', result.stderr)


if __name__ == '__main__':
    unittest.main()
