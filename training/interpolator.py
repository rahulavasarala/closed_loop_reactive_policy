"""Simulation-time pose and gripper interpolation for the Panda Redis interface."""
import json
from collections import deque

import numpy as np


def normalize_pose(pose):
    pose = np.asarray(pose, dtype=np.float64).copy()
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('pose must be a finite XYZ + wxyz quaternion')
    norm = np.linalg.norm(pose[3:])
    if norm < 1e-8:
        raise ValueError('pose quaternion has zero norm')
    pose[3:] /= norm
    return pose


class ActionInterpolator:
    def __init__(self, redis_client):
        self.redis = redis_client
        self.start = self.end = None
        self.waypoints = deque()

    def initialize(self, now, pose, gripper):
        if not np.isfinite(gripper):
            raise ValueError('gripper target must be finite')
        self.start = self.end = (float(now), normalize_pose(pose), float(np.clip(gripper, 0, 1)))
        self.waypoints.clear()

    def value_at(self, now):
        if self.start is None:
            raise RuntimeError('interpolator has no initial target')
        while self.waypoints and self.waypoints[0][0] <= now:
            self.start = self.waypoints.popleft()
        self.end = self.waypoints[0] if self.waypoints else self.start
        t0, p0, g0 = self.start
        t1, p1, g1 = self.end
        alpha = np.clip((now - t0) / (t1 - t0), 0., 1.) if t1 > t0 else 1.
        p1 = p1.copy()
        if np.dot(p0[3:], p1[3:]) < 0:
            p1[3:] *= -1
        pose = normalize_pose((1-alpha)*p0 + alpha*p1)
        return pose, float((1-alpha)*g0 + alpha*g1)

    def set_target(self, now, target_time, pose, gripper):
        if target_time <= now:
            raise ValueError('target time must be in the future')
        if not np.isfinite(gripper):
            raise ValueError('gripper target must be finite')
        previous_pose, previous_gripper = self.value_at(now)
        if not self.waypoints:
            self.start = (float(now), previous_pose, previous_gripper)
        if self.waypoints and target_time <= self.waypoints[-1][0]:
            raise ValueError('waypoints must have increasing timestamps')
        self.waypoints.append((float(target_time), normalize_pose(pose), float(np.clip(gripper, 0, 1))))
        self.end = self.waypoints[0]

    def hold(self, now):
        pose, gripper = self.value_at(now)
        self.initialize(now, pose, gripper)

    def publish(self, now):
        pose, gripper = self.value_at(now)
        with self.redis.pipeline(transaction=False) as pipe:
            pipe.set('sim::franka::desired_cartesian_position', json.dumps(pose[:3].tolist()))
            pipe.set('sim::franka::desired_cartesian_orientation', json.dumps(pose[3:].tolist()))
            pipe.set('sim::franka::gripper_q_des', json.dumps(gripper))
            pipe.execute()
