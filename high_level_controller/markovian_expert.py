#!/usr/bin/env python3
"""Redis-driven expert demonstration policy for randomized Panda pick-and-place."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any

import numpy as np
import redis


HOME_POSITION = np.array([0.4, 0.0, 0.5], dtype=np.float64)
HOME_ORIENTATION = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
BLOCK_NAMES = ("rectangle_1", "rectangle_2")
BLOCK_HALF_EXTENTS = np.array([0.015, 0.01, 0.01], dtype=np.float64)
MAX_GRIPPER_APERTURE_METERS = 0.08
RECORDING_KEY = "data_recorder::recording"
RECORDING_COMMAND_KEY = "data_recorder::command"
RECORDING_ACK_KEY = "data_recorder::ack"

def run_gui(policy: "ExpertPolicy", observe: bool = False) -> None:
    """Display policy telemetry in Tk's main thread while the policy runs."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Expert policy — observe" if observe else "Expert policy")
    frame = ttk.Frame(root, padding=16)
    frame.grid(sticky="nsew")
    labels = (
        ("status", "Status"), ("phase", "Task phase"), ("block", "Block"),
        ("position", "Desired link7 position (m)"),
        ("orientation", "Desired orientation (w, x, y, z)"),
        ("opening", "Desired gripper opening (0–1)"),
        ("pressure", "Desired force (N)"),
        ("left_force", "Left touch force (N)"),
        ("right_force", "Right touch force (N)"),
    )
    if observe:
        labels += (("predicted_pressure", "Inference pressure reference (N)\nsim::franka::predicted_desired_pressure"),)
    fields = {}
    for row, (key, label) in enumerate(labels):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 16), pady=4)
        fields[key] = ttk.Label(frame, text="--")
        fields[key].grid(row=row, column=1, sticky="w", pady=4)

    errors: list[BaseException] = []

    def run_policy() -> None:
        try:
            policy.observe() if observe else policy.run()
        except BaseException as error:
            errors.append(error)
            policy.shutdown_requested = True

    worker = threading.Thread(target=run_policy, daemon=True)
    worker.start()

    def refresh() -> None:
        if policy.shutdown_requested:
            root.quit()
            return
        snapshot = policy.gui_snapshot()
        age = snapshot["age"]
        fields["status"].configure(text="Waiting for simulator state" if age is None else
                                   f"Data stale ({age:.1f} s)" if age > 1 else "Live")
        for key in ("phase", "block"):
            fields[key].configure(text=snapshot[key])
        for key in ("position", "orientation"):
            value = snapshot[key]
            text = "--" if value is None else ", ".join(f"{n:.3f}" for n in value)
            fields[key].configure(text=text)
        scalar_fields = ("opening", "pressure", "left_force", "right_force")
        if observe:
            scalar_fields += ("predicted_pressure",)
        for key in scalar_fields:
            value = snapshot[key]
            fields[key].configure(text="--" if value is None else f"{value:.3f}")
        root.after(200, refresh)

    def close() -> None:
        policy.shutdown_requested = True
        root.quit()

    root.protocol("WM_DELETE_WINDOW", close)
    root.after(0, refresh)
    try:
        root.mainloop()
    finally:
        policy.shutdown_requested = True
        worker.join()
        root.destroy()
    if errors:
        raise errors[0]


@dataclass(frozen=True)
class PolicyConfig:
    """Expert-policy hyperparameters; all gripper openings are normalized."""

    rate_hz: float = 100.0
    arc_height: float = 0.08
    approach_duration_s: float = 1.5
    start_home_duration_s: float = 0.5
    start_home_tolerance_m: float = 0.005
    start_home_settle_s: float = 0.3
    start_home_min: tuple[float, float, float] = (0.35, -0.05, 0.45)
    start_home_max: tuple[float, float, float] = (0.45, 0.05, 0.55)
    grasp_descend_duration_s: float = 1.0
    transport_duration_s: float = 1.5
    return_home_duration_s: float = 1.0
    return_home_tolerance_m: float = 0.03
    lower_duration_s: float = 0.8
    # link7 to fingertip pad center: 0.107 + 0.0584 + 0.0445 m.
    grasp_link7_height_offset: float = 0.2099
    approach_above_block_height: float = 0.10
    approach_tolerance_m: float = 0.005
    grasp_tolerance_m: float = 0.005
    transport_end_height: float = 0.18
    desired_pressure_n: float = 2.0
    grasp_close_duration_s: float = 1.75
    grasp_hold_s: float = 0.5
    release_hold_s: float = 0.1
    destination_slots: tuple[tuple[float, float, float], ...] = (
        (0.31, -0.20, 0.07),
        (0.49, -0.20, 0.07),
    )


class Phase(Enum):
    START_HOME = auto()
    WAIT_RECORDING = auto()
    APPROACH = auto()
    DESCEND_TO_GRASP = auto()
    GRASP = auto()
    TRANSPORT = auto()
    LOWER = auto()
    RELEASE = auto()
    RETURN_HOME = auto()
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
    def __init__(self, client: redis.Redis, config: PolicyConfig, sync: bool = False,
                 num_trials: int = 1, record: bool = False, reset: bool = True,
                 pressure_recorder=None) -> None:
        self.redis = client
        self.config = config
        self.phase = Phase.START_HOME
        self.sync = sync
        self.num_trials = num_trials
        self.record = record
        self.reset_initial = reset
        self.recording_started = False
        self.pressure_recorder = pressure_recorder
        self.pressure_trial_started = False
        self.trial_number = 0
        self.start_home_position = np.random.default_rng().uniform(
            config.start_home_min, config.start_home_max
        )
        self.block_index = 0
        self.block_order = list(BLOCK_NAMES)
        self.phase_started_at: float | None = None
        self.trajectory: ParabolicTrajectory | None = None
        self.grasp_opening = 1.0
        self.grasp_start_opening = 1.0
        self.grasp_target: np.ndarray | None = None
        self.shutdown_requested = False
        self._gui_lock = threading.Lock()
        self._gui_data: dict[str, Any] = {
            "phase": "waiting", "block": "--", "position": None,
            "orientation": None, "opening": None, "pressure": None,
            "left_force": None, "right_force": None, "predicted_pressure": None, "updated_at": None,
        }

    def gui_snapshot(self) -> dict[str, Any]:
        with self._gui_lock:
            snapshot = self._gui_data.copy()
        updated_at = snapshot.pop("updated_at")
        snapshot["age"] = None if updated_at is None else max(0.0, time.monotonic() - updated_at)
        return snapshot

    def observe(self) -> None:
        """Read telemetry only, without running the policy or changing Redis keys."""
        keys = (
            ("position", "sim::franka::desired_cartesian_position", 3),
            ("orientation", "sim::franka::desired_cartesian_orientation", 4),
            ("opening", "sim::franka::gripper_q_des", 1),
            ("pressure", "sim::franka::desired_pressure", 1),
            ("predicted_pressure", "sim::franka::predicted_desired_pressure", 1),
            ("left_force", "sim::franka::left_fingertip_force", 1),
            ("right_force", "sim::franka::right_fingertip_force", 1),
        )
        with self._gui_lock:
            self._gui_data.update(phase="observing", block="--")
        while not self.shutdown_requested:
            try:
                raw = self.redis.mget([key for _, key, _ in keys])
                values = {name: self._decode(value, size)
                          for (name, _, size), value in zip(keys, raw)}
                with self._gui_lock:
                    for name, value in values.items():
                        self._gui_data[name] = (None if value is None else
                                                float(value[0]) if value.size == 1 else value.tolist())
                    if any(value is not None for value in values.values()):
                        self._gui_data["updated_at"] = time.monotonic()
            except redis.RedisError as error:
                print(f"Expert observer Redis read failed: {error}")
            time.sleep(1.0 / self.config.rate_hz)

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
            "sim::franka::left_fingertip_force",
            "sim::franka::right_fingertip_force",
            "sim::franka::gripper_q",
        ]
        try:
            raw = self.redis.mget(keys)
        except redis.RedisError as error:
            print(f"Expert policy Redis read failed: {error}")
            return None
        values = [
            self._decode(item, expected_size)
            for item, expected_size in zip(raw[:6], (7, 3, 4, 3, 4, 1))
        ]
        if any(value is None for value in values):
            return None
        current_pose, rect1_pos, rect1_quat, rect2_pos, rect2_quat, sim_time = values
        left_force = self._decode(raw[6], 1)
        right_force = self._decode(raw[7], 1)
        gripper_opening = self._decode(raw[8], 1)
        with self._gui_lock:
            self._gui_data.update(
                left_force=None if left_force is None else float(left_force[0]),
                right_force=None if right_force is None else float(right_force[0]),
                updated_at=time.monotonic(),
            )
        return {
            "position": current_pose[:3],
            "objects": {
                "rectangle_1": (rect1_pos, rect1_quat),
                "rectangle_2": (rect2_pos, rect2_quat),
            },
            "simulation_time": float(sim_time[0]),
            "gripper_opening": None if gripper_opening is None else float(gripper_opening[0]),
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
            with self._gui_lock:
                self._gui_data.update(position=values["sim::franka::desired_cartesian_position"],
                                      orientation=values["sim::franka::desired_cartesian_orientation"],
                                      opening=values["sim::franka::gripper_q_des"],
                                      pressure=values["sim::franka::desired_pressure"])
        except redis.RedisError as error:
            print(f"Expert policy Redis write failed: {error}")

    def _set_phase(self, phase: Phase, simulation_time: float) -> None:
        self.phase = phase
        self.phase_started_at = simulation_time
        self.trajectory = None
        with self._gui_lock:
            self._gui_data.update(phase=phase.name.lower().replace("_", " "),
                                  block="complete" if phase in (Phase.RETURN_HOME, Phase.COMPLETE) else
                                  f"{self.block_index + 1}/{len(BLOCK_NAMES)} ({self.block_order[self.block_index]})")
        if phase in (Phase.RETURN_HOME, Phase.COMPLETE):
            print(f"Expert policy: {phase.name.lower()}")
        else:
            print(f"Expert policy: {phase.name.lower()} (block {self.block_index + 1}/{len(BLOCK_NAMES)})")

    def _phase_elapsed(self, simulation_time: float) -> float:
        return 0.0 if self.phase_started_at is None else simulation_time - self.phase_started_at

    def _current_block(self, state: dict[str, Any]) -> tuple[str, np.ndarray, np.ndarray]:
        name = self.block_order[self.block_index]
        position, orientation = state["objects"][name]
        return name, position, orientation

    def _select_block_order(self, state: dict[str, Any]) -> None:
        self.block_order = sorted(BLOCK_NAMES, key=lambda name: state["objects"][name][0][1])
        print(f"Expert policy: pick order {', '.join(self.block_order)}")

    def _begin_approach(self, state: dict[str, Any]) -> None:
        """Start an open-gripper approach without staging at the home pose."""
        if self.pressure_recorder is not None and not self.pressure_trial_started:
            self.pressure_recorder.start_trial(self.trial_number, self.trial_number, state['simulation_time'])
            self.pressure_trial_started = True
        _, block_position, block_orientation = self._current_block(state)
        self.grasp_opening = self._grasp_opening_for_block(block_orientation)
        self._set_phase(Phase.APPROACH, state["simulation_time"])
        self._start_trajectory(
            state,
            self._above_grasp_goal(block_position),
            self.config.approach_duration_s,
        )

    def _grasp_opening_for_block(self, _: np.ndarray) -> float:
        # The rectangular prism sides are 0.03 m and 0.02 m. Use their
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
        if self.phase is Phase.WAIT_RECORDING:
            self._write_command(self.start_home_position, 1.0, 0.0)
            try:
                recording = self.redis.get(RECORDING_KEY)
            except redis.RedisError:
                recording = None
            if recording is not None and recording.strip().lower() in ("true", "1"):
                self._begin_approach(state)
            return

        if self.phase is Phase.APPROACH:
            done = self._follow_trajectory(state, 1.0, 0.0)
            _, block_position, _ = self._current_block(state)
            above_goal = self._above_grasp_goal(block_position)
            if done:
                # Hold the current block-centered target until the robot catches up.
                self._write_command(above_goal, 1.0, 0.0)
            if done and np.linalg.norm(state["position"] - above_goal) <= self.config.approach_tolerance_m:
                self.grasp_target = self._grasp_goal(block_position)
                self._set_phase(Phase.DESCEND_TO_GRASP, simulation_time)
                self._start_trajectory(
                    state,
                    self.grasp_target,
                    self.config.grasp_descend_duration_s,
                    arc_height=0.0,
                )
                # Keep the commanded horizontal position fixed throughout descent.
                self.trajectory.start[:2] = self.grasp_target[:2]
            return

        if self.phase is Phase.DESCEND_TO_GRASP:
            done = self._follow_trajectory(state, 1.0, 0.0)
            if done and np.linalg.norm(state["position"] - self.grasp_target) <= self.config.grasp_tolerance_m:
                measured_opening = state.get("gripper_opening")
                self.grasp_start_opening = float(np.clip(
                    1.0 if measured_opening is None else measured_opening, 0.0, 1.0
                ))
                self._set_phase(Phase.GRASP, simulation_time)
            return

        if self.phase is Phase.GRASP:
            elapsed = self._phase_elapsed(simulation_time)
            close_duration = max(0.0, self.config.grasp_close_duration_s)
            progress = 1.0 if close_duration == 0.0 else float(np.clip(elapsed / close_duration, 0.0, 1.0))
            opening = self.grasp_start_opening + progress * (self.grasp_opening - self.grasp_start_opening)
            # The simulator's force loop changes the aperture immediately, so enable
            # it only after the timed position ramp has finished.
            pressure = self.config.desired_pressure_n if progress >= 1.0 else 0.0
            self._write_command(self.grasp_target, opening, pressure)
            if elapsed >= close_duration + max(0.0, self.config.grasp_hold_s):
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
                    self._set_phase(Phase.RETURN_HOME, simulation_time)
                    self._start_trajectory(state, HOME_POSITION, self.config.return_home_duration_s)
                else:
                    self._begin_approach(state)
            return

        if self.phase is Phase.RETURN_HOME:
            done = self._follow_trajectory(state, 1.0, 0.0)
            if done and np.linalg.norm(state["position"] - HOME_POSITION) <= self.config.return_home_tolerance_m:
                self._set_phase(Phase.COMPLETE, simulation_time)
                print("Expert policy completed both block transfers and returned home.")
            return

        if self.phase is Phase.COMPLETE:
            self._write_command(HOME_POSITION, 1.0, 0.0)
            return

    def _request_recording(self, action: str, timeout: float = 120.0) -> None:
        if action == "start":
            status = self.redis.get(RECORDING_KEY)
            if status is None or status.strip().lower() not in ("false", "0"):
                raise RuntimeError("recorder is unavailable or already recording")
        request_id = uuid.uuid4().hex
        self.redis.set(RECORDING_COMMAND_KEY, json.dumps({"id": request_id, "action": action}), ex=180)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = self.redis.get(RECORDING_ACK_KEY)
            if raw:
                try:
                    ack = json.loads(raw)
                except (TypeError, ValueError):
                    ack = {}
                if ack.get("id") == request_id:
                    if not ack.get("ok"):
                        raise RuntimeError(f"recorder {action} failed: {ack.get('error')}")
                    if action == "stop":
                        print(f"Expert policy: saved {ack.get('episode_path')}")
                    return
            if self.shutdown_requested and action == "start":
                raise RuntimeError("shutdown while waiting for recording to start")
            time.sleep(0.02)
        raise RuntimeError(f"timed out waiting for recorder to {action}")

    def _reset_simulator(self) -> None:
        self.redis.set("sim::franka::desired_pressure", json.dumps(0.0))
        self.redis.set("sim::franka::gripper_q_des", json.dumps(1.0))
        self.redis.set("sim::franka::reset", "1")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not self.shutdown_requested:
            if self.redis.get("sim::franka::reset") == "0":
                return
            time.sleep(0.01)
        raise RuntimeError("simulator reset was not acknowledged")

    def _new_trial(self) -> None:
        self.phase = Phase.START_HOME
        self.phase_started_at = None
        self.trajectory = None
        self.grasp_target = None
        self.block_index = 0
        self.block_order = list(BLOCK_NAMES)
        self.start_home_position = np.random.default_rng().uniform(
            self.config.start_home_min, self.config.start_home_max)

    def _ensure_recorder_idle(self) -> None:
        status = self.redis.get(RECORDING_KEY)
        if status is None:
            raise RuntimeError("recorder is unavailable before reset")
        if status.strip().lower() in ("true", "1"):
            print("Expert policy: stopping active recording before reset")
            self._request_recording("stop")
            self.recording_started = False
        elif status.strip().lower() not in ("false", "0"):
            raise RuntimeError("invalid recorder status before reset")

    def _move_to_start_home(self) -> dict[str, Any]:
        """Move and settle at the random home target before starting the expert."""
        print(f"Expert policy: moving to randomized home {self.start_home_position.tolist()}")
        deadline = time.monotonic() + 30.0
        last_state = time.monotonic()
        settled_since = None
        last_simulation_time = None
        while time.monotonic() < deadline and not self.shutdown_requested:
            if self.record:
                status = self.redis.get(RECORDING_KEY)
                if status is None or status.strip().lower() not in ("false", "0"):
                    raise RuntimeError("recorder is unavailable or recording during homing")
            state = self._read_state()
            if state is None:
                if time.monotonic() - last_state > 5.0:
                    raise RuntimeError("simulator state unavailable while moving to home")
            else:
                last_state = time.monotonic()
                if self.phase_started_at is None:
                    self._set_phase(Phase.START_HOME, state["simulation_time"])
                    self._start_trajectory(state, self.start_home_position,
                                           self.config.start_home_duration_s, arc_height=0.0)
                done = self._follow_trajectory(state, 1.0, 0.0)
                error = np.linalg.norm(state["position"] - self.start_home_position)
                if done and error <= self.config.start_home_tolerance_m:
                    if settled_since is None:
                        settled_since = state["simulation_time"]
                    if state["simulation_time"] - settled_since >= self.config.start_home_settle_s:
                        print(f"Expert policy: randomized home reached (error {error:.4f} m)")
                        return state
                else:
                    settled_since = None
                last_simulation_time = state["simulation_time"]
            time.sleep(1.0 / self.config.rate_hz)
        if self.shutdown_requested:
            raise RuntimeError("shutdown while moving to randomized home")
        raise RuntimeError(f"robot did not settle at randomized home within 30 seconds (simulation time {last_simulation_time})")

    def run(self) -> None:
        period_s = 1.0 / self.config.rate_hz
        next_tick = time.monotonic()
        try:
            for trial in range(self.num_trials):
                if self.shutdown_requested:
                    break
                if self.record:
                    self._ensure_recorder_idle()
                if trial > 0 or self.reset_initial:
                    self._reset_simulator()
                self._new_trial()
                self.trial_number = trial + 1
                print(f"Expert policy: trial {trial + 1}/{self.num_trials}")
                state = self._move_to_start_home()
                self._select_block_order(state)
                if self.record:
                    self._request_recording("start")
                    self.recording_started = True
                    state = self._read_state()
                    if state is None:
                        raise RuntimeError("simulator state unavailable after starting recording")
                if self.sync:
                    self._set_phase(Phase.WAIT_RECORDING, state["simulation_time"])
                    print(f"Expert policy: waiting for {RECORDING_KEY} = true")
                else:
                    self._begin_approach(state)
                last_state = time.monotonic()
                home_started = None
                while not self.shutdown_requested and self.phase is not Phase.COMPLETE:
                    state = self._read_state()
                    if state is not None:
                        last_state = time.monotonic()
                        self.step(state)
                    elif time.monotonic() - last_state > 5.0:
                        raise RuntimeError("simulator state unavailable for 5 seconds")
                    if self.recording_started:
                        status = self.redis.get(RECORDING_KEY)
                        if status is None or status.strip().lower() not in ("true", "1"):
                            raise RuntimeError("recorder stopped or became unavailable during trial")
                    if self.phase is Phase.RETURN_HOME:
                        if home_started is None:
                            home_started = time.monotonic()
                        elif time.monotonic() - home_started > 30.0:
                            raise RuntimeError("robot did not reach home within 30 seconds")
                    else:
                        home_started = None
                    next_tick += period_s
                    time.sleep(max(0.0, next_tick - time.monotonic()))
                    if next_tick < time.monotonic() - period_s:
                        next_tick = time.monotonic()
                if self.recording_started:
                    self._request_recording("stop")
                    self.recording_started = False
                if self.pressure_trial_started:
                    self.pressure_recorder.finish_trial('interrupted' if self.shutdown_requested else 'success')
                    self.pressure_trial_started = False
                if not self.shutdown_requested:
                    print(f"Expert policy: finished trial {trial + 1}/{self.num_trials}")
        finally:
            if self.pressure_trial_started:
                self.pressure_recorder.finish_trial('interrupted')
                self.pressure_trial_started = False
            if self.recording_started:
                try:
                    self._request_recording("stop")
                    self.recording_started = False
                except Exception as error:
                    print(f"Expert policy: could not save interrupted recording: {error}")
            self.shutdown_requested = True


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--gui", action="store_true", help="show the expert policy window")
    parser.add_argument("--observe", action="store_true", help="show live telemetry without sending commands or resetting")
    parser.add_argument("--sync", action="store_true", help="wait at the starting pose for the recorder to start")
    parser.add_argument("--num-trials", type=int, default=1, help="number of attempts (default: 1)")
    parser.add_argument("--record", action="store_true", help="start and stop the recorder for each trial")
    parser.add_argument("--record-pressure", action="store_true", help="save per-trial pressure CSV files")
    parser.add_argument("--pressure-output", type=Path, default=Path('runs/pressure_trials'),
                        help="root directory for pressure recordings")
    parser.add_argument(
        "--reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="request a randomized simulator reset before starting (default: true)",
    )
    arguments = parser.parse_args()
    if arguments.num_trials < 1:
        parser.error("--num-trials must be positive")
    if arguments.sync and arguments.record:
        parser.error("--sync and --record cannot be combined")
    if arguments.observe and (arguments.sync or arguments.record or arguments.record_pressure or arguments.num_trials != 1):
        parser.error("--observe cannot be combined with --sync, --record, --record-pressure, or --num-trials")
    return arguments


def main() -> int:
    arguments = parse_arguments()
    client = redis.Redis(host=arguments.redis_host, port=arguments.redis_port, decode_responses=True)
    pressure_recorder = None
    if arguments.record_pressure:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from data_collection.pressure_recorder import PressureRecorder
        pressure_recorder = PressureRecorder(client, 'expert', arguments.pressure_output)
    policy = ExpertPolicy(client, PolicyConfig(), sync=arguments.sync,
                          num_trials=arguments.num_trials, record=arguments.record,
                          reset=arguments.reset, pressure_recorder=pressure_recorder)

    def request_shutdown(*_: object) -> None:
        policy.shutdown_requested = True

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    if arguments.observe:
        run_gui(policy, observe=True)
        return 0

    # Override the OSC's startup home target as soon as a measured pose exists.
    # Hold the measured pose until the random starting trajectory begins.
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

    try:
        if arguments.gui:
            run_gui(policy)
        else:
            policy.run()
    finally:
        # Leave the robot holding no pressure and with an open gripper.
        policy._write_command(HOME_POSITION if policy.phase is Phase.COMPLETE else
                              np.array([0.4, 0.0, 0.3]), 1.0, 0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
