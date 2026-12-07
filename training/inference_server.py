#!/usr/bin/env python3
"""ZeroMQ server: normalized observation windows in, timestamped latent plan out."""
import argparse
import time

import numpy as np
import torch
import zmq

from inference_common import checkpoint_digest, load_models, pack_message, unpack_message


def predict(checkpoint, policy, device, metadata, observations, expected_digest=None):
    if expected_digest is not None and metadata.get('checkpoint_digest') != expected_digest:
        raise ValueError('runner and server checkpoints differ')
    expected = checkpoint['observation_shapes']
    observations = dict(observations)
    prefix = observations.pop('latent_prefix', None)
    prefix_times = observations.pop('prefix_times', None)
    if set(observations) != set(expected):
        raise ValueError(f'Expected observation keys {sorted(expected)}')
    for key, shape in expected.items():
        if observations[key].shape != tuple(shape) or not np.isfinite(observations[key]).all():
            raise ValueError(f'{key}: expected finite observation of shape {shape}')
    anchor = float(metadata['anchor_time'])
    if not np.isfinite(anchor):
        raise ValueError('anchor_time must be finite')
    stride = next(iter(checkpoint['sampling']['actions'].values()))[1]
    latent_horizon = policy.latent_horizon
    segment = checkpoint['horizon'] // latent_horizon
    if prefix is None or prefix_times is None or prefix.ndim != 2 or prefix.shape[1] != policy.latent_min.numel() or prefix.shape[0] > policy.max_inpaint_latents:
        raise ValueError('invalid latent prefix')
    expected_prefix_times = anchor + np.arange(len(prefix)) * segment * stride / checkpoint['timeline_hz']
    if not np.isfinite(prefix).all() or prefix_times.shape != expected_prefix_times.shape or not np.allclose(prefix_times, expected_prefix_times, rtol=0, atol=1e-6):
        raise ValueError('invalid prefix values or timestamps')
    obs = {key: torch.from_numpy(np.asarray(value, dtype=np.float32)).unsqueeze(0).to(device)
           for key, value in observations.items()}
    with torch.no_grad():
        prefix_tensor = torch.as_tensor(prefix, dtype=torch.float32, device=device).unsqueeze(0)
        latent = policy.sample(obs, prefix_tensor)[0].cpu().numpy()
    action_times = anchor + np.arange(checkpoint['horizon']) * stride / checkpoint['timeline_hz']
    latent_times = action_times[::segment]
    return {'request_id': metadata['request_id'], 'anchor_time': anchor}, {'latent': latent, 'action_times': action_times, 'latent_times': latent_times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--bind', default='tcp://127.0.0.1:5557')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--inference-steps', type=int, help='override DDIM denoising steps (1–100)')
    args = parser.parse_args()
    checkpoint, _, policy = load_models(args.checkpoint, args.device)
    if args.inference_steps is not None:
        if not 1 <= args.inference_steps <= 100:
            parser.error('--inference-steps must be between 1 and 100')
        policy.inference_steps = args.inference_steps
    digest = checkpoint_digest(args.checkpoint)
    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.bind(args.bind)
    print(f'Inference server ready on {args.bind}', flush=True)
    try:
        while True:
            parts = socket.recv_multipart()
            start = time.monotonic()
            try:
                meta, observations = unpack_message(parts)
                response, arrays = predict(checkpoint, policy, args.device, meta, observations, digest)
                response['inference_seconds'] = time.monotonic() - start
                response['status'] = 'ok'
            except Exception as exc:
                response, arrays = {'status': 'error', 'error': str(exc)}, {}
            socket.send_multipart(pack_message(response, arrays))
    except KeyboardInterrupt:
        pass
    finally:
        socket.close(linger=0)


if __name__ == '__main__':
    main()
