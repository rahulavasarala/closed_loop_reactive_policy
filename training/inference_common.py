"""Checkpoint loading and safe ZeroMQ array serialization for RDP inference."""
from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

try:
    from .train_diffusion_policy_rdp import LatentPolicy
    from .action_tokenizer import ActionTokenizer
    from .decoder_inputs import validate_decoder_schema
except ImportError:
    from train_diffusion_policy_rdp import LatentPolicy
    from action_tokenizer import ActionTokenizer
    from decoder_inputs import validate_decoder_schema


def pack_message(metadata, arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **{key: np.asarray(value) for key, value in arrays.items()})
    return [json.dumps(metadata, allow_nan=False).encode('utf-8'), stream.getvalue()]


def unpack_message(parts):
    if len(parts) != 2:
        raise ValueError('expected JSON and NPZ message frames')
    metadata = json.loads(parts[0].decode('utf-8'))
    with np.load(io.BytesIO(parts[1]), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    return metadata, arrays


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_models(path, device='cpu', include_policy=True):
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    required = ('inference_schema_version', 'observation_shapes', 'action_dims', 'sampling',
                'normalization', 'decoder_schema', 'tokenizer', 'config', 'ema_policy',
                'timeline_hz', 'action_start_offset_ticks', 'action_names', 'action_dim', 'horizon')
    if checkpoint.get('inference_schema_version') != 3 or any(k not in checkpoint for k in required):
        raise ValueError('Incompatible checkpoint schema; retrain tokenizer and diffusion policy with inpainting')
    dims = checkpoint['action_dims']
    if set(checkpoint['action_names']) not in ({'desired_pose_7d', 'gripper_q_des'}, {'desired_pose_7d', 'gripper_q_des', 'desired_pressure'}) or dims.get('desired_pose_7d') != 7 or dims.get('gripper_q_des') != 1 or ('desired_pressure' in dims and dims['desired_pressure'] != 1):
        raise ValueError('Inference requires pose and gripper targets and optionally scalar desired_pressure')
    specs = checkpoint['sampling']['actions']
    if len({specs[k][1] for k in checkpoint['action_names']}) != 1:
        raise ValueError('Action modalities must have matching rates')
    cfg = OmegaConf.create(checkpoint['config'])
    validate_decoder_schema(checkpoint['decoder_schema'], cfg.tokenizer.decoder_input_keys)
    at = ActionTokenizer(checkpoint['horizon'], checkpoint['action_dim'], sum(f['dim'] for f in checkpoint['decoder_schema']),
                         cfg.tokenizer.latent_horizon, cfg.tokenizer.n_embed, cfg.tokenizer.conv_latent_dims,
                         cfg.tokenizer.rnn_latent_dims, cfg.tokenizer.kl_multiplier).to(device)
    at.load_state_dict(checkpoint['tokenizer'])
    at.eval()
    policy = None
    if include_policy:
        sample = {key: torch.zeros(shape) for key, shape in checkpoint['observation_shapes'].items()}
        # Checkpoint weights supersede any pretrained initialization and should
        # never require a download during deployment.
        cfg.diffusion.pretrained = False
        policy = LatentPolicy(sample, at.n_embed, at.downsampled_input_h, cfg.diffusion).to(device)
        policy.load_state_dict(checkpoint['ema_policy'])
        policy.eval()
    return checkpoint, at, policy
