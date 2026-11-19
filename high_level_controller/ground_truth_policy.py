#!/usr/bin/env python3
"""Redis-driven expert demonstration policy for randomized Panda pick-and-place."""

from __future__ import annotations

import argparse
import json
import signal
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np
import redis


HOME_ORIENTATION = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
BLOCK_NAMES = ("rectangle_1", "rectangle_2")
BLOCK_HALF_EXTENTS = np.array([0.03, 0.02, 0.02], dtype=np.float64)
MAX_GRIPPER_APERTURE_METERS = 0.08


@dataclass(frozen=True)
class PolicyConfig:
    """Expert-policy hyperparameters; all gripper openings are normalized."""

    rate_hz: float = 100.0
    arc_height: float = 0.08
    approach_duration_s: float = 3.0
    grasp_descend_duration_s: float = 1.5
    transport_duration_s: float = 3.0
    lower_duration_s: float = 0.8
    grasp_link7_height_offset: float = 0.19
    approach_above_block_height: float = 0.10
    transport_end_height: float = 0.18
    desired_pressure_n: float = 2.0
    grasp_hold_s: float = 1
    release_hold_s: float = 0.1
    destination_slots: tuple[tuple[float, float, float], ...] = (
        (0.31, -0.20, 0.07),
        (0.49, -0.20, 0.07),
    )


class Phase(Enum):
    APPROACH = auto()
    DESCEND_TO_GRASP = auto()
    GRASP = auto()
    TRANSPORT = auto()
    LOWER = auto()
    RELEASE = auto()
    COMPLETE = auto()


@dataclass
class ParabolicTrajectory:
    start: np.ndarray
    goal: np.ndarray
    start_time: float
    duration_s: float
    arc_height: float

    def position(self, simulation_time: float) -> tuple[np.ndarray, bool]:
        progress = np.clip((simulation_time - self.start_time) / self.duration_s, 0.0, 1.0)
        position = (
            (1.0 - progress) * self.start
            + progress * self.goal
            + np.array([0.0, 0.0, 4.0 * self.arc_height * progress * (1.0 - progress)])
        )
        return position, bool(progress >= 1.0)


def parabolic_position(start: np.ndarray, goal: np.ndarray, progress: float, arc_height: float) -> np.ndarray:
    progress = float(np.clip(progress, 0.0, 1.0))
    return (
        (1.0 - progress) * start
        + progress * goal
        + np.array([0.0, 0.0, 4.0 * arc_height * progress * (1.0 - progress)])
    )


class ExpertPolicy:
    def __init__(self, client: redis.Redis, config: PolicyConfig) -> None:
        self.redis = client
        self.config = config
        self.phase = Phase.APPROACH
        self.block_index = 0
        self.phase_started_at: float | None = None
        self.trajectory: ParabolicTrajectory | None = None
        self.grasp_opening = 1.0
        self.shutdown_requested = False

    @staticmethod
    def _decode(raw: str | None, expected_size: int | None = None) -> np.ndarray | None:
        if raw is None:
            return None
        try:
            value = np.asarray(json.loads(raw), dtype=np.float64).reshape(-1)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not np.isfinite(value).all() or (expected_size is not None and value.size != expected_size):
            return None
        return value

    def _read_state(self) -> dict[str, Any] | None:
        keys = [
            "sim::franka::current_pose_7d",
            "sim::objects::rectangle_1::position",
            "sim::objects::rectangle_1::orientation",
            "sim::objects::rectangle_2::position",
            "sim::objects::rectangle_2::orientation",
            "sim::franka::simulation_time",
        ]
        try:
            raw = self.redis.mget(keys)
        except redis.RedisError as error:
            print(f"Expert policy Redis read failed: {error}")
            return None
        values = [
            self._decode(item, expected_size)
            for item, expected_size in zip(raw, (7, 3, 4, 3, 4, 1))
        ]
        if any(value is None for value in values):
            return None
        current_pose, rect1_pos, rect1_quat, rect2_pos, rect2_quat, sim_time = values
        return {
            "position": current_pose[:3],
            "objects": {
                "rectangle_1": (rect1_pos, rect1_quat),
                "rectangle_2": (rect2_pos, rect2_quat),
            },
            "simulation_time": float(sim_time[0]),
        }

    def _write_command(self, position: np.ndarray, opening: float, pressure: float) -> None:
        values = {
            "sim::franka::desired_cartesian_position": position.tolist(),
            "sim::franka::desired_cartesian_orientation": HOME_ORIENTATION.tolist(),
            "sim::franka::gripper_q_des": float(np.clip(opening, 0.0, 1.0)),
            "sim::franka::gripper_tau": 0.0,
            "sim::franka::desired_pressure": float(max(pressure, 0.0)),
        }
        try:
            with self.redis.pipeline(transaction=False) as pipeline:
                for key, value in values.items():
                    pipeline.set(key, json.dumps(value, separators=(",", ":")))
                pipeline.execute()
        except redis.RedisError as error:
            print(f"Expert policy Redis write failed: {error}")

    def _set_phase(self, phase: Phase, simulation_time: float) -> None:
        self.phase = phase
        self.phase_started_at = simulation_time
        self.trajectory = None
        if phase is Phase.COMPLETE:
            print(f"Expert policy: {phase.name.lower()}")
        else:
            print(f"Expert policy: {phase.name.lower()} (block {self.block_index + 1}/{len(BLOCK_NAMES)})")

    def _phase_elapsed(self, simulation_time: float) -> float:
        return 0.0 if self.phase_started_at is None else simulation_time - self.phase_started_at

    def _current_block(self, state: dict[str, Any]) -> tuple[str, np.ndarray, np.ndarray]:
        name = BLOCK_NAMES[self.block_index]
        position, orientation = state["objects"][name]
        return name, position, orientation

    def _begin_approach(self, state: dict[str, Any]) -> None:
        """Start an open-gripper approach without staging at the home pose."""
        _, block_position, block_orientation = self._current_block(state)
        self.grasp_opening = self._grasp_opening_for_block(block_orientation)
        self._set_phase(Phase.APPROACH, state["simulation_time"])
        self._start_trajectory(
            state,
            self._above_grasp_goal(block_position),
            self.config.approach_duration_s,
        )

    def _grasp_opening_for_block(self, _: np.ndarray) -> float:
        # The rectangular prism sides are 0.06 m and 0.04 m.  Use their
        # average aperture, independent of each block's randomized yaw.
        average_block_width = 2.0 * np.mean(BLOCK_HALF_EXTENTS[:2])
        return float(np.clip(average_block_width / MAX_GRIPPER_APERTURE_METERS, 0.0, 1.0))

    def _grasp_goal(self, object_position: np.ndarray) -> np.ndarray:
        return object_position + np.array([0.0, 0.0, self.config.grasp_link7_height_offset])

    def _above_grasp_goal(self, object_position: np.ndarray) -> np.ndarray:
        goal = self._grasp_goal(object_position).copy()
        goal[2] += self.config.approach_above_block_height
        return goal

    def _destination_goal(self) -> np.ndarray:
        slot = np.asarray(self.config.destination_slots[self.block_index], dtype=np.float64)
        return self._grasp_goal(slot)

    def _transport_goal(self) -> np.ndarray:
        goal = self._destination_goal().copy()
        goal[2] += self.config.transport_end_height
        return goal

    def _start_trajectory(
        self,
        state: dict[str, Any],
        goal: np.ndarray,
        duration_s: float,
        arc_height: float | None = None,
    ) -> None:
        self.trajectory = ParabolicTrajectory(
            start=state["position"].copy(),
            goal=goal,
            start_time=state["simulation_time"],
            duration_s=duration_s,
            arc_height=self.config.arc_height if arc_height is None else arc_height,
        )

    def _follow_trajectory(self, state: dict[str, Any], opening: float, pressure: float) -> bool:
        if self.trajectory is None:
            raise RuntimeError("trajectory phase has no trajectory")
        position, completed_by_time = self.trajectory.position(state["simulation_time"])
        self._write_command(position, opening, pressure)
        return completed_by_time

    def step(self, state: dict[str, Any]) -> None:
        simulation_time = state["simulation_time"]
        if self.phase_started_at is None:
            self._begin_approach(state)

        if self.phase is Phase.APPROACH:
            if self._follow_trajectory(state, 1.0, 0.0):
                _, block_position, _ = self._current_block(state)
                self._set_phase(Phase.DESCEND_TO_GRASP, simulation_time)
                self._start_trajectory(
                    state,
                    self._grasp_goal(block_position),
                    self.config.grasp_descend_duration_s,
                    arc_height=0.0,
                )
            return

        if self.phase is Phase.DESCEND_TO_GRASP:
            if self._follow_trajectory(state, 1.0, 0.0):
                self._set_phase(Phase.GRASP, simulation_time)
            return

        if self.phase is Phase.GRASP:
            self._write_command(state["position"], self.grasp_opening, self.config.desired_pressure_n)
            if self._phase_elapsed(simulation_time) >= self.config.grasp_hold_s:
                self._set_phase(Phase.TRANSPORT, simulation_time)
                self._start_trajectory(state, self._transport_goal(), self.config.transport_duration_s)
            return

        if self.phase is Phase.TRANSPORT:
            if self._follow_trajectory(state, self.grasp_opening, self.config.desired_pressure_n):
                self._set_phase(Phase.LOWER, simulation_time)
                self._start_trajectory(
                    state, self._destination_goal(), self.config.lower_duration_s, arc_height=0.0
                )
            return

        if self.phase is Phase.LOWER:
            if self.trajectory is None:
                self._start_trajectory(
                    state, self._destination_goal(), self.config.lower_duration_s, arc_height=0.0
                )
            if self._follow_trajectory(state, self.grasp_opening, self.config.desired_pressure_n):
                self._set_phase(Phase.RELEASE, simulation_time)
            return

        if self.phase is Phase.RELEASE:
            self._write_command(state["position"], 1.0, 0.0)
            if self._phase_elapsed(simulation_time) >= self.config.release_hold_s:
                self.block_index += 1
                if self.block_index >= len(BLOCK_NAMES):
                    self._set_phase(Phase.COMPLETE, simulation_time)
                    print("Expert policy completed both block transfers.")
                else:
                    self._begin_approach(state)
            return

        if self.phase is Phase.COMPLETE:
            self._write_command(state["position"], 1.0, 0.0)
            return

    def run(self) -> None:
        period_s = 1.0 / self.config.rate_hz
        next_tick = time.monotonic()
        while not self.shutdown_requested:
            state = self._read_state()
            if state is not None:
                self.step(state)
            next_tick += period_s
            time.sleep(max(0.0, next_tick - time.monotonic()))
            if next_tick < time.monotonic() - period_s:
                next_tick = time.monotonic()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument(
        "--reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="request a randomized simulator reset before starting (default: true)",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    client = redis.Redis(host=arguments.redis_host, port=arguments.redis_port, decode_responses=True)
    policy = ExpertPolicy(client, PolicyConfig())

    # Override the OSC's startup home target as soon as a measured pose exists.
    # This makes the initial commanded motion the approach to the randomized
    # block, rather than a home-pose staging move.
    initial_state: dict[str, Any] | None = None
    state_deadline = time.monotonic() + 5.0
    while initial_state is None and time.monotonic() < state_deadline:
        initial_state = policy._read_state()
        if initial_state is None:
            time.sleep(0.01)
    if initial_state is None:
        print("Expert policy: waiting for simulator/controller state.")
    else:
        policy._write_command(initial_state["position"], 1.0, 0.0)

    if arguments.reset:
        client.set("sim::franka::desired_pressure", json.dumps(0.0))
        client.set("sim::franka::gripper_q_des", json.dumps(1.0))
        client.set("sim::franka::reset", "1")
        reset_deadline = time.monotonic() + 5.0
        while time.monotonic() < reset_deadline:
            try:
                if client.get("sim::franka::reset") == "0":
                    break
            except redis.RedisError:
                pass
            time.sleep(0.01)
        else:
            print("Expert policy: reset was not acknowledged; continuing with available state.")

    def request_shutdown(*_: object) -> None:
        policy.shutdown_requested = True

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    try:
        policy.run()
    finally:
        # Leave the robot holding no pressure and with an open gripper.
        policy._write_command(np.array([0.4, 0.0, 0.3]), 1.0, 0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
