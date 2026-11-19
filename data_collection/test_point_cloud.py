"""Geometry and synchronized point-cloud integration tests."""
import json
import tempfile
import unittest
from unittest.mock import patch
import os
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import yaml

from data_collection.create_point_cloud import create_point_cloud
from data_collection.data_loader import DatasetConfigurationError, SynchronizedEpisodeDataset
from data_collection.data_synchronizer import synchronize_episode


class PointCloudTest(unittest.TestCase):
    def setUp(self):
        self.calibration = {'camera_name': 'top_down_camera', 'width': 2, 'height': 2,
                            'fx': 1., 'fy': 1., 'cx': 0., 'cy': 0., 'near': .1, 'far': 5.,
                            'camera_to_base': [[1, 0, 0, 0], [0, 1, 0, 0],
                                               [0, 0, 1, 2], [0, 0, 0, 1]],
                            'camera_axes': 'mujoco', 'pixel_origin': 'top_left',
                            'depth_type': 'camera_z_meters'}
        self.params = {'workspace_min': [-2., -2., -2.], 'workspace_max': [2., 2., 2.],
                       'depth_min': .1, 'depth_max': 4., 'num_points': 4}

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

    def test_loader_windows_and_legacy_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = root / 'episodes' / 'episode_1'
            episode.mkdir(parents=True)
            with av.open(str(episode / 'rgb.mp4'), 'w') as container:
                stream = container.add_stream('libx264', rate=30)
                stream.width = stream.height = 2
                stream.pix_fmt = 'yuv420p'
                for value in (40, 200):
                    frame = av.VideoFrame.from_ndarray(np.full((2, 2, 3), value, np.uint8), format='rgb24')
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            np.savez(episode / 'depth.npz', values=np.ones((2, 2, 2), np.float32))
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
            cloud = ds[2]['obs']['point_cloud'].numpy()
            self.assertEqual(cloud.shape, (2, 4, 6))
            self.assertGreater(cloud[1, :, :3].mean(), cloud[0, :, :3].mean())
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
            np.savez(raw / 'rgb.npz', values=np.zeros((3, 2, 2, 3), np.uint8), **common)
            np.savez(raw / 'depth.npz', values=np.ones((3, 2, 2), np.float32), **common)
            np.savez(raw / 'state.npz', values=np.zeros((3, 1), np.float32), **common)
            (raw / 'camera_calibration.json').write_text(json.dumps(self.calibration))
            with patch('data_collection.data_synchronizer._encode_rgb_mp4'):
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
            with av.open(str(episode / 'rgb.mp4'), 'w') as container:
                stream = container.add_stream('libx264', rate=30)
                stream.width = stream.height = 32
                stream.pix_fmt = 'yuv420p'
                for value in (40, 80, 120, 160):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), value, np.uint8), format='rgb24')
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            np.savez(episode / 'depth.npz', values=np.ones((4, 32, 32), np.float32))
            poses = np.tile(np.array([.4, 0., .5, 1., 0., 0., 0.], np.float32), (8, 1))
            np.savez(episode / 'timeline.npz', simulation_timestamps=np.arange(8)/60,
                     camera_frame_indices=np.repeat(np.arange(4), 2), camera_simulation_timestamps=np.arange(4)/30,
                     current_pose_7d=poses, desired_pose_7d=poses,
                     gripper_q_des=np.linspace(0, 1, 8, dtype=np.float32),
                     left_fingertip_force=np.zeros((8, 3), np.float32), right_fingertip_force=np.ones((8, 3), np.float32))
            config = {'synchronized_root': str(root / 'episodes'), 'train_ratio': 1.,
                      'obs': {'point_cloud': {'type': 'POINT_CLOUD', 'dss': 2, 'obs_horizon': 2},
                              'rgb': {'type': 'RGB', 'dss': 2, 'obs_horizon': 2},
                              'current_pose_7d': {'type': 'SPATIAL', 'dss': 1, 'obs_horizon': 3}},
                      'actions': {'desired_pose_7d': {'type': 'SPATIAL', 'dss': 2, 'action_horizon': 8},
                                  'gripper_q_des': {'type': 'TS', 'dss': 2, 'action_horizon': 8}}}
            (root / 'loader.yaml').write_text(yaml.safe_dump(config))
            self.params['num_points'] = 16
            (root / 'params.yaml').write_text(yaml.safe_dump(self.params))
            repo = Path(__file__).resolve().parent.parent
            cmd = [sys.executable, str(repo / 'training/train_diffusion_policy_rdp.py'),
                   f'loader_config={root / "loader.yaml"}', f'point_cloud_parameters={root / "params.yaml"}',
                   'device=cpu', 'tokenizer.epochs=1', 'diffusion.epochs=1', 'diffusion.max_train_steps=1',
                   'dataloader.batch_size=2', 'diffusion.down_dims=[32,64,128]', 'diffusion.image_size=[32,32]',
                   'diffusion.dp3.feature_dim=16', 'diffusion.inference_steps=2', f'hydra.run.dir={root / "run"}']
            env = dict(os.environ, OMP_NUM_THREADS='2', HF_HOME=str(root / 'hf'))
            result = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((root / 'run/checkpoints/latest.ckpt').is_file())
            sys.path.insert(0, str(repo / 'training'))
            from inference_common import checkpoint_digest, load_models, pack_message, unpack_message
            from inference_server import predict
            from inference_runner import decode_step, validate_settings
            checkpoint, at, policy = load_models(root / 'run/checkpoints/latest.ckpt')
            policy.inference_steps = 2
            dataset = SynchronizedEpisodeDataset(root / 'loader.yaml', point_cloud_parameters=root / 'params.yaml')
            np.testing.assert_allclose(dataset[0]['actions']['gripper_q_des'][:, 0].numpy(),
                                       np.array([1, 3, 5, 7, 7, 7, 7, 7]) / 7, atol=1e-6)
            observations = {key: value.numpy() for key, value in dataset[0]['obs'].items()}
            metadata = {'request_id': 17, 'anchor_time': 1.}
            request, observations = unpack_message(pack_message(metadata, observations))
            response, prediction = predict(checkpoint, policy, 'cpu', request, observations)
            self.assertEqual(response['request_id'], 17)
            self.assertEqual(prediction['latent'].shape, (2, 16))
            np.testing.assert_allclose(np.diff(prediction['action_times']), 1/30)
            state = {'left_fingertip_force': np.zeros(3), 'right_fingertip_force': np.ones(3)}
            pose, grip = decode_step(checkpoint, at, prediction['latent'], prediction['action_times'], 0,
                                     [(1., 0, state)], 1.)
            self.assertEqual(pose.shape, (7,))
            self.assertTrue(np.isfinite(grip))
            state_changed = {'left_fingertip_force': np.ones(3) * 5, 'right_fingertip_force': np.ones(3)}
            pose_changed, _ = decode_step(checkpoint, at, prediction['latent'], prediction['action_times'], 0,
                                          [(1., 0, state_changed)], 1.)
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
            validate_settings({'action_hz': 30, 'planner_hz': 10, 'num_actions_to_execute': 3,
                               'control_hz': 120, 'state_max_age_seconds': .2,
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
