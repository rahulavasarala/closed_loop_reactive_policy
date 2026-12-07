import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'training'))
from action_tokenizer import ActionTokenizer
from inference_server import predict
from train_diffusion_policy_rdp import LatentPolicy


class InpaintingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.tokenizer = ActionTokenizer(8, 3, 2, 2, 4, 8, 8, 1e-6)
        config = SimpleNamespace(image_size=(2, 2), pretrained=False, dp3=SimpleNamespace(use_color=False),
                                 max_inpaint_latents=1, diffusion_step_embed_dim=16, down_dims=[16, 32, 64],
                                 inference_steps=3)
        self.policy = LatentPolicy({'state': torch.zeros(1, 3)}, 4, 2, config)
        self.obs = {'state': torch.zeros(2, 1, 3)}

    def test_tokenizer_segments_and_causal_state(self):
        actions = torch.randn(1, 8, 3)
        first = self.tokenizer.encode(actions, deterministic=True)[0]
        actions[:, 4:] += 10
        second = self.tokenizer.encode(actions, deterministic=True)[0]
        torch.testing.assert_close(first[:, :1], second[:, :1])
        forces = torch.randn(1, 8, 2)
        latents = first.repeat_interleave(4, dim=1)
        whole, _ = self.tokenizer.decode_steps(latents, forces)
        part, hidden = self.tokenizer.decode_steps(latents[:, :4], forces[:, :4])
        remainder, _ = self.tokenizer.decode_steps(latents[:, 4:], forces[:, 4:], hidden)
        torch.testing.assert_close(whole, torch.cat((part, remainder), dim=1))
        with self.assertRaises(ValueError):
            ActionTokenizer(8, 3, 2, 3, 4, 8, 8, 1e-6)

    def test_prefix_is_clamped_on_every_sampling_step(self):
        prefix = torch.randn(2, 1, 4)
        calls = []
        def capture(module, args):
            calls.append(args[0].detach().clone())
        hook = self.policy.unet.register_forward_pre_hook(capture)
        out = self.policy.sample(self.obs, prefix)
        hook.remove()
        torch.testing.assert_close(out[:, :1], prefix)
        self.assertEqual(len(calls), 3)
        for value in calls:
            torch.testing.assert_close(value[:, :1, :4], self.policy.normalize_latent(prefix))
            self.assertTrue(torch.all(value[:, 0, 4] == 1))
            self.assertTrue(torch.all(value[:, 1:, 4] == 0))

    def test_loss_ignores_prefix_and_padding(self):
        class FakeUNet(nn.Module):
            def forward(self, x, t, global_cond):
                out = torch.zeros_like(x[..., :4])
                out[:, 0] = 10000
                out[:, 2:] = 10000
                return out
        self.policy.unet = FakeUNet()
        with patch('torch.randint', side_effect=[torch.ones(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)]), \
             patch('torch.randn_like', side_effect=lambda x: torch.ones_like(x)):
            loss = self.policy.loss(self.obs, torch.zeros(2, 2, 4))
        self.assertAlmostEqual(loss.item(), 1.0)

    def test_server_prefix_and_timestamps(self):
        ckpt = {'observation_shapes': {'state': [1, 3]}, 'sampling': {'actions': {'a': ('TS', 2, 8)}},
                'horizon': 8, 'timeline_hz': 60.}
        metadata = {'anchor_time': 5., 'request_id': 3}
        arrays = {'state': np.zeros((1, 3), np.float32), 'latent_prefix': np.full((1, 4), .25, np.float32),
                  'prefix_times': np.array([5.])}
        _, result = predict(ckpt, self.policy, 'cpu', metadata, arrays)
        np.testing.assert_allclose(result['latent'][0], arrays['latent_prefix'][0], atol=1e-6)
        np.testing.assert_allclose(result['latent_times'], [5., 5. + 4/30])
        arrays['prefix_times'][0] += 1
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            predict(ckpt, self.policy, 'cpu', metadata, arrays)

    def test_training_backward(self):
        actions = torch.randn(2, 8, 3)
        force = torch.randn(2, 8, 2)
        loss = self.tokenizer.compute_loss_and_metric({'action': actions, 'extended_obs': {'decoder_input': force}})['loss']
        loss.backward()
        self.assertIsNotNone(self.tokenizer.encoder[0].weight.grad)
        z = self.tokenizer.encode(actions)[0].detach()
        self.policy.loss(self.obs, z).backward()
        self.assertIsNotNone(next(self.policy.unet.parameters()).grad)

    def test_48_actions_encode_to_eight_latents(self):
        model = ActionTokenizer(48, 9, 2, 8, 16, 32, 32, 1e-6)
        actions = torch.randn(2, 48, 9)
        latents = model.encode(actions)[0]
        self.assertEqual(tuple(latents.shape), (2, 8, 16))
        self.assertEqual(model.segment_steps, 6)
        decoded, _ = model.decode_steps(latents.repeat_interleave(6, dim=1), torch.randn(2, 48, 2))
        self.assertEqual(tuple(decoded.shape), (2, 48, 9))


class DecoderInputsTest(unittest.TestCase):
    def make_episode(self, name='ep', pose_width=7):
        from types import SimpleNamespace
        n = 6
        return SimpleNamespace(name=name, length=n, timeline={
            'left_fingertip_force': np.arange(n, dtype=np.float32).reshape(-1, 1),
            'right_fingertip_force': np.arange(n, dtype=np.float32).reshape(-1, 1) * 2,
            'current_pose_7d': np.tile(np.arange(pose_width, dtype=np.float32), (n, 1)),
        })

    def test_schema_input_order_and_previous_tick(self):
        from decoder_inputs import build_decoder_schema, normalize_decoder_state
        from train_diffusion_policy_rdp import RDPDataset
        from types import SimpleNamespace
        ep = self.make_episode()
        keys = ['current_pose_7d', 'left_fingertip_force']
        schema = build_decoder_schema(keys, [ep], [ep])
        dataset = RDPDataset.__new__(RDPDataset)
        class Stub:
            episodes = [ep]
            _anchors = [(0, 0), (0, 2)]
            frame_reader = SimpleNamespace(ensure_process=lambda: None, metrics={})
            def __getitem__(self, index):
                return {'obs': {}, 'actions': {}}
        dataset.dataset = Stub()
        dataset.action_spec = SimpleNamespace(horizon=3, dss=2)
        dataset.decoder_values = [np.concatenate([(ep.timeline[f['key']] - f['min']) / f['span'] for f in schema], axis=1)]
        first = dataset[0]['extended_obs']['decoder_input'].numpy()
        second = dataset[1]['extended_obs']['decoder_input'].numpy()
        np.testing.assert_allclose(first[:, -1], [0., .2, .6])
        np.testing.assert_allclose(second[:, -1], [.2, .6, 1.])
        live = normalize_decoder_state({'current_pose_7d': ep.timeline['current_pose_7d'][1],
                                        'left_fingertip_force': ep.timeline['left_fingertip_force'][1]}, schema)
        np.testing.assert_allclose(live, first[1])

    def test_schema_rejects_missing_invalid_and_width_mismatch(self):
        from decoder_inputs import build_decoder_schema, normalize_decoder_state
        ep = self.make_episode()
        for keys in ([], ['unknown'], ['left_fingertip_force', 'left_fingertip_force']):
            with self.assertRaises(ValueError):
                build_decoder_schema(keys, [ep], [ep])
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            build_decoder_schema(['current_pose_7d'], [ep], [self.make_episode('other', 6)])
        schema = build_decoder_schema(['left_fingertip_force'], [ep], [ep])
        for state in ({}, {'left_fingertip_force': [float('nan')]}, {'left_fingertip_force': [1, 2]}):
            with self.assertRaises(ValueError):
                normalize_decoder_state(state, schema)

    def test_old_checkpoint_rejected(self):
        import tempfile
        from inference_common import load_models
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'old.ckpt'
            torch.save({'inference_schema_version': 2}, path)
            with self.assertRaisesRegex(ValueError, 'retrain'):
                load_models(path)

    def test_action_only_loader_skips_observations(self):
        from train_diffusion_policy_rdp import ActionOnlyDataset
        from types import SimpleNamespace
        ep = self.make_episode()
        spec = SimpleNamespace(horizon=3, dss=2)
        class Source:
            _anchors = [(0, 2)]
            episodes = [ep]
            config = SimpleNamespace(actions={'left_fingertip_force': spec})
            @staticmethod
            def _action_indices(anchor, specification, length):
                return np.clip(anchor + 1 + np.arange(specification.horizon) * specification.dss, 0, length - 1)
            @staticmethod
            def _values_at(episode, specification, indices):
                return episode.timeline['left_fingertip_force'][indices]
            def __getitem__(self, index):
                raise AssertionError('must not load camera observations')
        rdp = SimpleNamespace(dataset=Source(), action_spec=spec,
                              decoder_values=[ep.timeline['right_fingertip_force']])
        class RDP:
            dataset, action_spec, decoder_values = rdp.dataset, rdp.action_spec, rdp.decoder_values
            def __len__(self):
                return 1
        sample = ActionOnlyDataset(RDP())[0]
        np.testing.assert_allclose(sample['action_dict']['left_fingertip_force'].numpy().ravel(), [3, 5, 5])
        np.testing.assert_allclose(sample['extended_obs']['decoder_input'].numpy().ravel(), [2, 6, 10])
        self.assertEqual(sample['obs_dict'], {})


if __name__ == '__main__':
    unittest.main()
