"""Reward components for recurrent policy fine-tuning in simulation.

All targets come from a frozen reference decoder.  Forces are MuJoCo touch
sensor forces in newtons; gripper openings are normalized to [0, 1].
"""
from dataclasses import dataclass
import math

import numpy as np

REWARD_VERSION = 'gaussian_force_tracking_with_contact_loss_v4'


@dataclass(frozen=True)
class RewardConfig:
    force_weight: float = 1.0
    contact_record_threshold_n: float = 0.1
    force_sigma_n: float = 0.2
    contact_loss_penalty: float = 5.0
    max_position_delta_m: float = 0.01
    max_gripper_delta: float = 0.05
    max_orientation_delta_rad: float = 0.1
    destination_tolerance_m: float = 0.05
    destination_slots: tuple = ((0.31, -0.20), (0.49, -0.20))

    def __post_init__(self):
        for key in ('force_sigma_n', 'max_position_delta_m',
                    'max_gripper_delta', 'max_orientation_delta_rad', 'destination_tolerance_m'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        for key in ('force_weight', 'contact_record_threshold_n', 'contact_loss_penalty'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f'{key} must be finite and nonnegative')


def _vector(value, size, name):
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if value.size != size or not np.isfinite(value).all():
        raise ValueError(f'{name} must contain {size} finite values')
    return value


def placed_blocks(blocks, config):
    """Return block names in either destination; each slot can hold one block."""
    names = sorted(blocks)
    if len(names) != 2 or len(config.destination_slots) != 2:
        raise ValueError('expected exactly two blocks and two destination slots')
    positions = [_vector(blocks[name], 3, name)[:2] for name in names]
    slots = [_vector(slot, 2, 'destination slot') for slot in config.destination_slots]
    distances = np.array([[np.linalg.norm(pos - slot) for slot in slots] for pos in positions])
    # Pick the best one-to-one matching, including when only one block is placed.
    assignments = ((0, 1), (1, 0))
    best = max(assignments, key=lambda a: (sum(distances[i, a[i]] <= config.destination_tolerance_m
                                               for i in range(2)),
                                           -sum(distances[i, a[i]] for i in range(2))))
    return {names[i] for i in range(2) if distances[i, best[i]] <= config.destination_tolerance_m}


def reward_components(forces, desired_pressure, config=RewardConfig(), *, contact_loss_outside_destination=False):
    """Track the pre-action target and penalize contact loss outside a destination."""
    measured = float(np.max(_vector(forces, 2, 'forces')))
    if measured < 0.0:
        raise ValueError('measured pressure must be nonnegative')
    pressure = float(desired_pressure)
    if not math.isfinite(pressure):
        raise ValueError('desired pressure must be finite')
    error = (measured - pressure) / config.force_sigma_n
    force = config.force_weight * math.exp(-0.5 * error * error)
    penalty = -config.contact_loss_penalty if contact_loss_outside_destination else 0.0
    return force + penalty, {'force': force, 'contact_loss': penalty}
