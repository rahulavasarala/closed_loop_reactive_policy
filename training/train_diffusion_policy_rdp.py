#!/usr/bin/env python3
"""Train an RDP action tokenizer and latent policy directly from synchronized episodes."""
from __future__ import annotations

import copy
import math
import random
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# The trainer and RDP package live in training/; the data loader lives at the
# repository root. Resolve both independently of the caller's working directory.
TRAINING_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = TRAINING_ROOT.parent
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TRAINING_ROOT))
OmegaConf.register_new_resolver('rdp_repo_root', lambda: str(REPOSITORY_ROOT), replace=True)
from data_collection.data_loader import SynchronizedEpisodeDataset, load_config
from reactive_diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from reactive_diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusers import DDIMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from action_tokenizer import ActionTokenizer
from decoder_inputs import build_decoder_schema, episode_values, same_decoder_schema

class RDPDataset(Dataset):
    """Adapt loader windows with causal, configurable decoder inputs."""
    def __init__(self, config_path, decoder_input_keys, split='train', decoder_schema=None, point_cloud_parameters=None,
                 rgb_cache_bytes=128 * 1024**2, depth_cache_bytes=128 * 1024**2):
        config = load_config(config_path)
        if any(s.modality_type == 'DEPTH' for s in config.observations.values()):
            raise ValueError('DEPTH observations are not supported by the RDP encoder')
        if any(s.modality_type in ('RGB', 'DEPTH') or 'force' in s.name.lower()
               for s in config.actions.values()):
            raise ValueError('Actions must contain only non-tactile low-dimensional modalities')
        action_specs = list(config.actions.values())
        if len({(s.horizon, s.dss) for s in action_specs}) != 1:
            raise ValueError('All action modalities must have the same horizon and dss')
        self.dataset = SynchronizedEpisodeDataset(config_path, split=split, point_cloud_parameters=point_cloud_parameters,
                                                   rgb_cache_bytes=rgb_cache_bytes, depth_cache_bytes=depth_cache_bytes)
        self.action_names = sorted(config.actions)
        self.action_spec = action_specs[0]
        train = self.dataset.episodes if split == 'train' else self.dataset._load_split('train')
        self.decoder_schema = build_decoder_schema(decoder_input_keys, train, self.dataset.episodes, decoder_schema)
        self.decoder_values = [np.concatenate([(episode_values(ep, f['key']) - f['min']) / f['span']
                                               for f in self.decoder_schema], axis=-1).astype(np.float32)
                               for ep in self.dataset.episodes]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        self.dataset.frame_reader.ensure_process()
        before = self.dataset.frame_reader.metrics.copy()
        sample = self.dataset[index]
        episode_index, anchor = self.dataset._anchors[index]
        episode = self.dataset.episodes[episode_index]
        action_indices = anchor + 1 + np.arange(self.action_spec.horizon) * self.action_spec.dss
        indices = np.clip(action_indices - self.action_spec.dss, 0, episode.length - 1)
        inputs = self.decoder_values[episode_index][indices]
        return {'obs_dict': sample['obs'], 'action_dict': sample['actions'],
                'extended_obs': {'decoder_input': torch.from_numpy(inputs.astype(np.float32))},
                'load_metrics': {k: v - before[k] for k, v in self.dataset.frame_reader.metrics.items()}}

    def __getitems__(self, indices):
        reader = self.dataset.frame_reader
        reader.ensure_process()
        before = reader.metrics.copy()
        try:
            self.dataset.prefetch_batch(indices)
            prefetched = {k: v - before[k] for k, v in reader.metrics.items()}
            samples = [self[index] for index in indices]
            if samples:
                for key, value in prefetched.items():
                    samples[0]['load_metrics'][key] += value
            return samples
        finally:
            self.dataset._batch_frames = None


class ActionOnlyDataset(Dataset):
    """Read action and decoder windows without decoding camera observations."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        rdp = self.dataset
        source = rdp.dataset
        episode_index, anchor = source._anchors[index]
        episode = source.episodes[episode_index]
        actions = {}
        for key, spec in source.config.actions.items():
            indices = source._action_indices(anchor, spec, episode.length)
            actions[key] = torch.from_numpy(source._values_at(episode, spec, indices))
        indices = np.clip(anchor + 1 + np.arange(rdp.action_spec.horizon) * rdp.action_spec.dss
                          - rdp.action_spec.dss, 0, episode.length - 1)
        inputs = rdp.decoder_values[episode_index][indices]
        return {'obs_dict': {}, 'action_dict': actions,
                'extended_obs': {'decoder_input': torch.from_numpy(inputs.astype(np.float32))}}


def pack_actions(batch, names):
    return torch.cat([batch['action_dict'][key] for key in names], dim=-1)


class ObservationEncoder(nn.Module):
    def __init__(self, sample, image_size, pretrained, dp3_config):
        super().__init__()
        self.names = sorted(sample)
        self.image_size = tuple(image_size)
        self.images = nn.ModuleDict()
        self.point_encoder = None
        self.use_pc_color = dp3_config.use_color
        self.output_dim = 0
        for key in self.names:
            value = sample[key]
            if key == 'point_cloud':
                if value.ndim != 3 or value.shape[-1] != 6:
                    raise ValueError('point_cloud must have shape [T,N,6] in RGBXYZ order')
                from reactive_diffusion_policy.model.vision.dp3_encoder import DP3Encoder
                point_cfg = OmegaConf.create({'out_channels': dp3_config.feature_dim,
                                              'use_layernorm': dp3_config.use_layernorm,
                                              'final_norm': dp3_config.final_norm})
                self.point_encoder = DP3Encoder({'point_cloud': list(value.shape[1:])},
                                                out_channel=dp3_config.feature_dim,
                                                pointcloud_encoder_cfg=point_cfg,
                                                use_pc_color=self.use_pc_color,
                                                point_cloud_only=True)
                self.output_dim += value.shape[0] * self.point_encoder.output_shape()
            elif value.ndim == 4:
                if value.shape[1] != 3:
                    raise ValueError(f'{key}: expected RGB with three channels')
                import timm
                self.images[key] = timm.create_model('resnet18', pretrained=pretrained, num_classes=0)
                def replace_batch_norm(module):
                    for child_name, child in module.named_children():
                        if isinstance(child, nn.BatchNorm2d):
                            setattr(module, child_name, nn.GroupNorm(max(1, child.num_features // 16), child.num_features))
                        else:
                            replace_batch_norm(child)
                replace_batch_norm(self.images[key])
                self.output_dim += value.shape[0] * self.images[key].num_features
            elif value.ndim == 2:
                self.output_dim += value.numel()
            else:
                raise ValueError(f'{key}: unsupported observation shape {tuple(value.shape)}')

    def forward(self, obs):
        features = []
        for key in self.names:
            x = obs[key]
            if key == 'point_cloud':
                b, t, n, _ = x.shape
                x = torch.cat((x[..., 3:6], x[..., :3]), dim=-1) if self.use_pc_color else x[..., 3:6]
                x = self.point_encoder({'point_cloud': x.reshape(b*t, n, -1)}).reshape(b, t, -1)
            elif key in self.images:
                b, t, c, h, w = x.shape
                x = F.interpolate(x.reshape(b*t, c, h, w), size=self.image_size,
                                  mode='bilinear', align_corners=False)
                x = self.images[key](x).reshape(b, t, -1)
            features.append(x.flatten(start_dim=1))
        return torch.cat(features, dim=-1)


class LatentPolicy(nn.Module):
    def __init__(self, sample, latent_dim, latent_horizon, config):
        super().__init__()
        self.encoder = ObservationEncoder(sample, config.image_size, config.pretrained, config.dp3)
        self.latent_horizon = latent_horizon
        self.padded_horizon = math.ceil(latent_horizon / 4) * 4
        self.max_inpaint_latents = int(config.max_inpaint_latents)
        if not 0 <= self.max_inpaint_latents < latent_horizon:
            raise ValueError('max_inpaint_latents must be nonnegative and shorter than the latent horizon')
        self.unet = ConditionalUnet1D(input_dim=latent_dim + 1, output_dim=latent_dim, global_cond_dim=self.encoder.output_dim,
                                     diffusion_step_embed_dim=config.diffusion_step_embed_dim,
                                     down_dims=list(config.down_dims), kernel_size=3,
                                     n_groups=8, cond_predict_scale=True)
        self.noise_scheduler = DDIMScheduler(num_train_timesteps=100, beta_start=0.0001,
                                             beta_end=0.02, beta_schedule='squaredcos_cap_v2',
                                             clip_sample=True, set_alpha_to_one=True,
                                             steps_offset=0, prediction_type='epsilon')
        self.inference_steps = config.inference_steps
        self.register_buffer('latent_min', torch.zeros(latent_dim))
        self.register_buffer('latent_span', torch.ones(latent_dim))

    def normalize_latent(self, latent):
        return 2 * (latent - self.latent_min) / self.latent_span - 1

    def loss(self, obs, latent):
        latent = self.normalize_latent(latent)
        lengths = torch.randint(0, self.max_inpaint_latents + 1, (latent.shape[0],), device=latent.device)
        prefix = torch.arange(self.padded_horizon, device=latent.device)[None, :] < lengths[:, None]
        if self.padded_horizon != self.latent_horizon:
            latent = F.pad(latent.transpose(1, 2), (0, self.padded_horizon-self.latent_horizon), mode='replicate').transpose(1, 2)
        noise = torch.randn_like(latent)
        t = torch.randint(0, 100, (latent.shape[0],), device=latent.device).long()
        noisy = self.noise_scheduler.add_noise(latent, noise, t)
        noisy = torch.where(prefix[..., None], latent, noisy)
        predicted = self.unet(torch.cat((noisy, prefix[..., None].to(noisy.dtype)), dim=-1), t, global_cond=self.encoder(obs))
        mask = ~prefix[:, :self.latent_horizon]
        error = (predicted[:, :self.latent_horizon] - noise[:, :self.latent_horizon]).square()
        return (error * mask[..., None]).sum() / (mask.sum() * latent.shape[-1])

    @torch.no_grad()
    def sample(self, obs, prefix=None):
        cond = self.encoder(obs)
        x = torch.randn(cond.shape[0], self.padded_horizon, self.latent_min.numel(), device=cond.device)
        if prefix is None:
            prefix = x[:, :0]
        if prefix.ndim != 3 or prefix.shape[0] != x.shape[0] or prefix.shape[2] != x.shape[2] or prefix.shape[1] > self.max_inpaint_latents:
            raise ValueError('invalid latent prefix shape')
        count = prefix.shape[1]
        clean = self.normalize_latent(prefix)
        mask = torch.zeros(x.shape[:2], device=x.device, dtype=x.dtype)
        mask[:, :count] = 1
        self.noise_scheduler.set_timesteps(self.inference_steps, device=cond.device)
        for t in self.noise_scheduler.timesteps:
            x[:, :count] = clean
            predicted = self.unet(torch.cat((x, mask[..., None]), dim=-1), t, global_cond=cond)
            x = self.noise_scheduler.step(predicted, t, x).prev_sample
        x[:, :count] = clean
        x = x[:, :self.latent_horizon]
        return (x + 1) * self.latent_span / 2 + self.latent_min


def to_device(batch, device):
    return {k: {n: x.to(device) for n, x in v.items()} for k, v in batch.items() if k != 'load_metrics'}


def encode(at, actions):
    return at.encode(actions)[0]


def check_checkpoint(state, meta):
    if any(state.get(key) != meta[key] for key in ('inference_schema_version', 'action_names', 'horizon', 'action_dim', 'sampling')):
        raise ValueError('Checkpoint does not match configured action schema')
    old_tokenizer = state.get('config', {}).get('tokenizer', {})
    new_tokenizer = meta['config']['tokenizer']
    architecture = ('latent_horizon', 'n_embed', 'conv_latent_dims', 'rnn_latent_dims')
    if any(old_tokenizer.get(k) != new_tokenizer.get(k) for k in architecture) or state.get('config', {}).get('diffusion', {}).get('max_inpaint_latents') != meta['config']['diffusion']['max_inpaint_latents']:
        raise ValueError('Checkpoint tokenizer or inpainting configuration differs')
    if state.get('point_cloud') != meta.get('point_cloud'):
        raise ValueError('Checkpoint point-cloud parameters or calibration differ')
    if set(state['normalization']) != set(meta['normalization']) or any(
        not np.array_equal(a, b)
        for key in state['normalization']
        for a, b in zip(state['normalization'][key], meta['normalization'][key])
    ) or not same_decoder_schema(state.get('decoder_schema', []), meta['decoder_schema']):
        raise ValueError('Checkpoint normalization differs from the current training split')


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def save_best_validation(path, loss, best_loss, payload):
    """Keep the complete inference checkpoint for the lowest finite validation loss."""
    if math.isfinite(loss) and loss < best_loss:
        save(path, {**payload, 'validation_loss': loss})
        print(f'Saved best validation checkpoint: {path} (loss={loss:.6f})', flush=True)
        return loss
    return best_loss


@hydra.main(version_base=None, config_path='.', config_name='train_diffusion_policy_rdp')
def main(cfg):
    if cfg.stage not in ('both', 'tokenizer', 'diffusion'):
        raise ValueError('stage must be both, tokenizer, or diffusion')
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    dataset = RDPDataset(to_absolute_path(cfg.loader_config), cfg.tokenizer.decoder_input_keys,
                         point_cloud_parameters=to_absolute_path(cfg.point_cloud_parameters),
                         rgb_cache_bytes=int(cfg.dataloader.get('rgb_cache_mb', 128) * 1024**2),
                         depth_cache_bytes=int(cfg.dataloader.get('depth_cache_mb', 128) * 1024**2))
    loader_options = {'num_workers': cfg.dataloader.num_workers,
                      'persistent_workers': cfg.dataloader.num_workers > 0}
    if cfg.dataloader.num_workers > 0:
        loader_options['prefetch_factor'] = cfg.dataloader.get('prefetch_factor', 2)
        # Data workers are created after CUDA and video libraries initialize.
        # Spawn avoids inheriting their threads and locks through fork.
        loader_options['multiprocessing_context'] = 'spawn'
    loader = DataLoader(dataset, batch_size=cfg.dataloader.batch_size, shuffle=True,
                        **loader_options)
    # Action-only windows are cheap; avoid starting worker processes every epoch.
    tokenizer_loader = DataLoader(ActionOnlyDataset(dataset), batch_size=cfg.dataloader.batch_size, shuffle=True,
                                  num_workers=0)
    val_loader = None
    tokenizer_val_loader = None
    if dataset.dataset.episode_splits['validation']:
        val_dataset = RDPDataset(to_absolute_path(cfg.loader_config), cfg.tokenizer.decoder_input_keys,
                                 split='validation', decoder_schema=dataset.decoder_schema,
                                 point_cloud_parameters=to_absolute_path(cfg.point_cloud_parameters),
                                 rgb_cache_bytes=int(cfg.dataloader.get('rgb_cache_mb', 128) * 1024**2),
                                 depth_cache_bytes=int(cfg.dataloader.get('depth_cache_mb', 128) * 1024**2))
        val_loader = DataLoader(val_dataset, batch_size=cfg.dataloader.batch_size, shuffle=False,
                                num_workers=cfg.dataloader.num_workers)
        tokenizer_val_loader = DataLoader(ActionOnlyDataset(val_dataset), batch_size=cfg.dataloader.batch_size,
                                          shuffle=False, num_workers=0)
    first = dataset[0]
    action_dim = sum(first['action_dict'][k].shape[-1] for k in dataset.action_names)
    horizon = dataset.action_spec.horizon
    at = ActionTokenizer(horizon, action_dim, sum(f['dim'] for f in dataset.decoder_schema), cfg.tokenizer.latent_horizon,
                         cfg.tokenizer.n_embed, cfg.tokenizer.conv_latent_dims, cfg.tokenizer.rnn_latent_dims,
                         cfg.tokenizer.kl_multiplier).to(device)
    output = Path(HydraConfig.get().runtime.output_dir)
    checkpoint = Path(to_absolute_path(cfg.tokenizer_checkpoint)) if cfg.tokenizer_checkpoint else output / 'checkpoints' / 'tokenizer.ckpt'
    meta = {'config': OmegaConf.to_container(cfg, resolve=True), 'action_names': dataset.action_names,
            'decoder_schema': dataset.decoder_schema, 'normalization': dataset.dataset.normalizer.statistics,
            'horizon': horizon, 'action_dim': action_dim,
            'inference_schema_version': 3,
            'observation_shapes': {k: list(v.shape) for k, v in first['obs_dict'].items()},
            'action_dims': {k: int(v.shape[-1]) for k, v in first['action_dict'].items()},
            'timeline_hz': 60.0, 'action_start_offset_ticks': 1,
            'point_cloud': ({'parameters': dataset.dataset.point_cloud_parameters,
                             'calibrations': dataset.dataset.camera_calibrations,
                             'dp3': OmegaConf.to_container(cfg.diffusion.dp3, resolve=True)}
                            if dataset.dataset.point_cloud_parameters is not None else None),
            'sampling': {section: {key: (spec.modality_type, spec.dss, spec.horizon)
                                   for key, spec in specs.items()}
                         for section, specs in (('obs', dataset.dataset.config.observations),
                                                ('actions', dataset.dataset.config.actions))}}
    if cfg.stage in ('both', 'tokenizer'):
        optimizer = torch.optim.AdamW(at.optim_params, lr=cfg.tokenizer.lr, weight_decay=cfg.tokenizer.weight_decay)
        scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.tokenizer.warmup_steps, max(1, len(loader)*cfg.tokenizer.epochs))
        start = 0
        if cfg.resume and checkpoint.is_file():
            state = torch.load(checkpoint, map_location=device, weights_only=False)
            check_checkpoint(state, meta)
            at.load_state_dict(state['tokenizer']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler']); start = state['epoch'] + 1
        at.train()
        for epoch in range(start, cfg.tokenizer.epochs):
            losses = []
            total = min(len(tokenizer_loader), max(1, cfg.diffusion.max_train_steps)) if cfg.diffusion.max_train_steps else len(tokenizer_loader)
            with tqdm(total=total, desc=f'Tokenizer {epoch + 1}/{cfg.tokenizer.epochs}', unit='batch') as progress:
                for raw in tokenizer_loader:
                    batch = to_device(raw, device)
                    loss = at.compute_loss_and_metric({'action': pack_actions(batch, dataset.action_names), 'extended_obs': batch['extended_obs']})['loss']
                    optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step(); losses.append(loss.item())
                    progress.set_postfix(loss=f'{np.mean(losses):.6f}', refresh=False)
                    progress.update()
                    if cfg.diffusion.max_train_steps and len(losses) >= cfg.diffusion.max_train_steps: break
            print(f'tokenizer epoch={epoch} loss={np.mean(losses):.6f}', flush=True)
            if val_loader is not None:
                at.eval(); val_losses = []
                with torch.no_grad():
                    for raw in tqdm(tokenizer_val_loader, desc='Tokenizer validation', unit='batch', leave=False):
                        batch = to_device(raw, device)
                        val_losses.append(at.compute_loss_and_metric({'action': pack_actions(batch, dataset.action_names), 'extended_obs': batch['extended_obs']})['loss'].item())
                print(f'tokenizer validation_loss={np.mean(val_losses):.6f}', flush=True)
                at.train()
            if epoch % cfg.diffusion.checkpoint_every == 0 or epoch == cfg.tokenizer.epochs-1:
                save(checkpoint, {**meta, 'tokenizer': at.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch})
    else:
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Tokenizer checkpoint required: {checkpoint}')
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        check_checkpoint(state, meta)
        at.load_state_dict(state['tokenizer'])
    if cfg.stage == 'tokenizer': return
    at.eval()
    for p in at.optim_params: p.requires_grad_(False)
    policy = LatentPolicy(first['obs_dict'], at.n_embed, at.downsampled_input_h, cfg.diffusion).to(device)
    with torch.no_grad():
        lo = torch.full((at.n_embed,), float('inf'), device=device); hi = -lo
        for raw in tqdm(tokenizer_loader, desc='Latent statistics', unit='batch'):
            batch = to_device(raw, device)
            z = encode(at, pack_actions(batch, dataset.action_names))
            lo = torch.minimum(lo, z.amin(dim=(0, 1))); hi = torch.maximum(hi, z.amax(dim=(0, 1)))
        policy.latent_min.copy_(lo); policy.latent_span.copy_(torch.where(hi-lo < 1e-4, torch.ones_like(lo), hi-lo))
    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(ema_policy, power=0.75, max_value=0.9999)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.diffusion.lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=cfg.diffusion.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.diffusion.warmup_steps, max(1, len(loader)*cfg.diffusion.epochs))
    policy_path = output / 'checkpoints' / 'latest.ckpt'
    best_path = output / 'checkpoints' / 'best_val.ckpt'
    best_val_loss = float('inf')
    start = 0
    if cfg.resume and policy_path.is_file():
        state = torch.load(policy_path, map_location=device, weights_only=False)
        check_checkpoint(state, meta)
        policy.load_state_dict(state['policy']); ema_policy.load_state_dict(state['ema_policy']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler']); ema.optimization_step = state['ema_step']; start = state['epoch'] + 1
    if cfg.resume and best_path.is_file():
        best_state = torch.load(best_path, map_location='cpu', weights_only=False)
        check_checkpoint(best_state, meta)
        best_val_loss = float(best_state['validation_loss'])
        del best_state
    for epoch in range(start, cfg.diffusion.epochs):
        policy.train(); losses = []
        data_seconds = train_seconds = 0.0
        metrics = {key: 0.0 for key in ('frame_hits', 'frame_misses', 'rgb_hits', 'rgb_misses', 'depth_hits',
                                          'depth_misses', 'decode_seconds', 'point_cloud_seconds')}
        total = min(len(loader), max(1, cfg.diffusion.max_train_steps)) if cfg.diffusion.max_train_steps else len(loader)
        with tqdm(total=total, desc=f'Diffusion {epoch + 1}/{cfg.diffusion.epochs}', unit='batch') as progress:
            wait_start = time.perf_counter()
            for raw in loader:
                train_start = time.perf_counter()
                data_seconds += train_start - wait_start
                for key in metrics:
                    metrics[key] += raw['load_metrics'][key].sum().item()
                batch = to_device(raw, device)
                with torch.no_grad(): z = encode(at, pack_actions(batch, dataset.action_names))
                loss = policy.loss(batch['obs_dict'], z)
                optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step(); ema.step(policy); losses.append(loss.item())
                progress.set_postfix(loss=f'{np.mean(losses):.6f}', refresh=False)
                progress.update()
                train_seconds += time.perf_counter() - train_start
                wait_start = time.perf_counter()
                if cfg.diffusion.max_train_steps and len(losses) >= cfg.diffusion.max_train_steps: break
        print(f'diffusion epoch={epoch} loss={np.mean(losses):.6f} '
              f'data_wait_seconds={data_seconds:.2f} train_seconds={train_seconds:.2f} '
              f'frame_hits={int(metrics["frame_hits"])} frame_misses={int(metrics["frame_misses"])} '
              f'rgb_hit_rate={metrics["rgb_hits"] / max(1, metrics["rgb_hits"] + metrics["rgb_misses"]):.3f} '
              f'depth_hit_rate={metrics["depth_hits"] / max(1, metrics["depth_hits"] + metrics["depth_misses"]):.3f} '
              f'decode_worker_seconds={metrics["decode_seconds"]:.2f} '
              f'point_cloud_worker_seconds={metrics["point_cloud_seconds"]:.2f}', flush=True)
        validation_loss = None
        if val_loader is not None:
            ema_policy.eval(); val_losses = []
            with torch.no_grad():
                for raw in tqdm(val_loader, desc='Diffusion validation', unit='batch', leave=False):
                    batch = to_device(raw, device)
                    z = encode(at, pack_actions(batch, dataset.action_names))
                    val_losses.append(ema_policy.loss(batch['obs_dict'], z).item())
            validation_loss = float(np.mean(val_losses))
            print(f'diffusion validation_loss={validation_loss:.6f}', flush=True)
        payload = {**meta, 'tokenizer': at.state_dict(), 'policy': policy.state_dict(), 'ema_policy': ema_policy.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'ema_step': ema.optimization_step, 'epoch': epoch}
        if validation_loss is not None:
            best_val_loss = save_best_validation(best_path, validation_loss, best_val_loss, payload)
        if epoch % cfg.diffusion.checkpoint_every == 0 or epoch == cfg.diffusion.epochs-1:
            save(policy_path, payload)


if __name__ == '__main__':
    main()
