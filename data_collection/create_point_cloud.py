"""Convert top-left RGB and metric camera-Z depth into base-frame RGBXYZ."""
from pathlib import Path

import numpy as np
import yaml


def load_point_cloud_parameters(path):
    with Path(path).open(encoding='utf-8') as stream:
        params = yaml.safe_load(stream)
    low = np.asarray(params['workspace_min'], dtype=np.float64)
    high = np.asarray(params['workspace_max'], dtype=np.float64)
    if (low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all()
            or not np.isfinite(high).all() or np.any(low >= high)):
        raise ValueError('point-cloud workspace bounds must be finite increasing 3-vectors')
    depth_min, depth_max = float(params['depth_min']), float(params['depth_max'])
    count = int(params['num_points'])
    if not (np.isfinite(depth_min) and np.isfinite(depth_max) and 0 <= depth_min < depth_max and count > 0):
        raise ValueError('invalid point-cloud depth range or point count')
    return {'workspace_min': low.tolist(), 'workspace_max': high.tolist(),
            'depth_min': depth_min, 'depth_max': depth_max, 'num_points': count}


def create_point_cloud(rgb, depth, calibration, params, seed=0):
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    h, w = depth.shape
    if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
        raise ValueError('RGB must be uint8 [H,W,3] and match depth')
    if (calibration.get('camera_axes') != 'mujoco' or calibration.get('pixel_origin') != 'top_left'
            or calibration.get('depth_type') != 'camera_z_meters'
            or calibration.get('width') != w or calibration.get('height') != h):
        raise ValueError('missing or incompatible camera calibration')
    fx, fy, cx, cy = (float(calibration[k]) for k in ('fx', 'fy', 'cx', 'cy'))
    transform = np.asarray(calibration['camera_to_base'], dtype=np.float64)
    if (not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0
            or transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])):
        raise ValueError('invalid camera intrinsics or camera-to-base transform')
    near = max(float(calibration['near']), params['depth_min'])
    far = min(float(calibration['far']), params['depth_max'])
    valid = np.isfinite(depth) & (depth > near) & (depth < far)
    v, u = np.nonzero(valid)
    d = depth[v, u].astype(np.float64)
    camera = np.stack(((u-cx)*d/fx, -(v-cy)*d/fy, -d), axis=1)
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
