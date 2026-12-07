"""Convert top-left RGB and metric camera-Z depth into base-frame RGBXYZ."""
from pathlib import Path

import numpy as np
import torch
import yaml


def load_point_cloud_parameters(path):
    with Path(path).open(encoding='utf-8') as stream:
        params = yaml.safe_load(stream)
    low = np.asarray(params['workspace_min'], dtype=np.float64)
    high = np.asarray(params['workspace_max'], dtype=np.float64)
    if (low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all()
            or not np.isfinite(high).all() or np.any(low >= high)):
        raise ValueError('point-cloud workspace bounds must be finite increasing 3-vectors')
    count = int(params['num_points'])
    if count < 1:
        raise ValueError('point-cloud point count must be positive')
    raw_augmentation = params.get('augmentation', {})
    if not isinstance(raw_augmentation, dict):
        raise ValueError('point-cloud augmentation must be a mapping')
    keys = ('color_jitter', 'position_noise_std_m', 'translation_m', 'rotation_deg')
    augmentation = {key: float(raw_augmentation.get(key, 0.0)) for key in keys}
    if not all(np.isfinite(value) and value >= 0 for value in augmentation.values()):
        raise ValueError('point-cloud augmentation strengths must be finite and nonnegative')
    return {'workspace_min': low.tolist(), 'workspace_max': high.tolist(),
            'num_points': count, 'augmentation': augmentation}


def prepare_point_cloud(calibration):
    """Validate static calibration once per camera rather than once per frame."""
    if (calibration.get('camera_axes') != 'mujoco' or calibration.get('pixel_origin') != 'top_left'
            or calibration.get('depth_type') != 'camera_z_meters'):
        raise ValueError('missing or incompatible camera calibration')
    fx, fy, cx, cy = (float(calibration[k]) for k in ('fx', 'fy', 'cx', 'cy'))
    transform = np.asarray(calibration['camera_to_base'], dtype=np.float64)
    if (not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0
            or transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
        raise ValueError('invalid camera intrinsics or camera-to-base transform')
    near, far = float(calibration['near']), float(calibration['far'])
    if not (np.isfinite([near, far]).all() and 0 < near < far):
        raise ValueError('invalid camera clipping planes')
    width, height = calibration.get('width'), calibration.get('height')
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError('invalid camera dimensions')
    x_offsets = np.arange(width, dtype=np.float64) - cx
    y_offsets = np.arange(height, dtype=np.float64) - cy
    return fx, fy, transform, near, far, x_offsets, y_offsets


def create_point_cloud(rgb, depth, calibration, params, seed=0, depth_range=None, prepared=None):
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    h, w = depth.shape
    if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
        raise ValueError('RGB must be uint8 [H,W,3] and match depth')
    if calibration.get('width') != w or calibration.get('height') != h:
        raise ValueError('missing or incompatible camera calibration')
    fx, fy, transform, near, far, x_offsets, y_offsets = prepared if prepared is not None else prepare_point_cloud(calibration)
    valid = np.isfinite(depth) & (depth > near) & (depth < far)
    if depth_range is not None:
        zmin, zmax = depth_range
        valid &= (depth > zmin + 1e-6) & (depth < zmax - 1e-6)
    v, u = np.nonzero(valid)
    d = depth[v, u].astype(np.float64)
    camera = np.stack((x_offsets[u]*d/fx, -y_offsets[v]*d/fy, -d), axis=1)
    xyz = camera @ transform[:3, :3].T + transform[:3, 3]
    inside = np.all((xyz >= params['workspace_min']) & (xyz <= params['workspace_max']), axis=1)
    xyz, u, v = xyz[inside], u[inside], v[inside]
    if len(xyz) == 0:
        raise ValueError('point-cloud crop contains no valid points')
    rng = np.random.default_rng(seed)
    n = params['num_points']
    chosen = rng.choice(len(xyz), n, replace=len(xyz) < n)
    return np.concatenate((rgb[v[chosen], u[chosen]].astype(np.float32)/255.,
                           xyz[chosen].astype(np.float32)), axis=1)


def augment_point_cloud(cloud, params):
    """Apply one robot-frame rigid transform to an entire observation history."""
    cloud = np.asarray(cloud, dtype=np.float32).copy()
    config = params['augmentation']
    uniform = lambda size, bound: (torch.rand(size).numpy() * 2. - 1.) * bound
    color_delta = uniform(3, config['color_jitter'])
    translation = uniform(3, config['translation_m'])
    roll, pitch, yaw = np.deg2rad(uniform(3, config['rotation_deg']))
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    rotation = rz @ ry @ rx
    center = (np.asarray(params['workspace_min']) + np.asarray(params['workspace_max'])) / 2.
    noise = torch.randn(cloud[..., 3:6].shape).numpy() * config['position_noise_std_m']
    cloud[..., :3] = np.clip(cloud[..., :3] + color_delta, 0., 1.)
    cloud[..., 3:6] = (cloud[..., 3:6] - center) @ rotation.T + center + translation + noise
    return cloud
