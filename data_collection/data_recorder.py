#!/usr/bin/env python3
"""Terminal-controlled RGB-D and robot-state episode recorder."""

from __future__ import annotations

import argparse
import json
import os
import select
import struct
import sys
import termios
import time
import tty
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from typing import Any

import numpy as np
import redis


CAMERA_MAGIC = b"MJCSHM4\0"
CAMERA_VERSION = 4
CAMERA_GLOBAL_HEADER_SIZE = 320
CAMERA_SLOT_HEADER_SIZE = 64
RGB8_BOTTOM_LEFT = 1
DEPTH_FLOAT32_CAMERA_Z_BOTTOM_LEFT = 1
PIXEL_ORIGIN_BOTTOM_LEFT = 1

LOW_DIMENSIONAL_MODALITIES = {
    "qpos": "sim::franka::qpos",
    "qvel": "sim::franka::qvel",
    "gripper_q": "sim::franka::gripper_q",
    "gripper_dq": "sim::franka::gripper_dq",
    "current_pose_7d": "sim::franka::current_pose_7d",
    "desired_pose_7d": "sim::franka::desired_pose_7d",
    "commanded_torques": "sim::franka::commanded_torques",
    "gripper_q_des": "sim::franka::gripper_q_des",
    "gripper_tau": "sim::franka::gripper_tau",
    "desired_pressure": "sim::franka::desired_pressure",
    "left_fingertip_force": "sim::franka::left_fingertip_force",
    "right_fingertip_force": "sim::franka::right_fingertip_force",
    "simulation_time": "sim::franka::simulation_time",
}
SIMULATION_TIME_KEY = LOW_DIMENSIONAL_MODALITIES["simulation_time"]


class CameraSharedMemoryError(RuntimeError):
    """Raised when the simulator camera shared-memory contract is unavailable."""


@dataclass(frozen=True)
class RgbdFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    capture_system_timestamp_ns: int
    generation: int


class CameraSharedMemoryReader:
    """Reads latest complete RGB-D frames from simulator-owned POSIX shared memory."""

    def __init__(self, name: str = "panda_wrist_camera") -> None:
        self._shared_memory: shared_memory.SharedMemory | None = None
        self._buffer: memoryview | None = None
        try:
            self._shared_memory = shared_memory.SharedMemory(
                name=name.lstrip("/"), create=False
            )
            # The simulator owns unlinking this mapping. Prevent Python's resource
            # tracker from unlinking it when this reader exits.
            resource_tracker.unregister(self._shared_memory._name, "shared_memory")
            self._buffer = self._shared_memory.buf
            self._read_header()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _u32(buffer: memoryview, offset: int) -> int:
        return struct.unpack_from("<I", buffer, offset)[0]

    @staticmethod
    def _u64(buffer: memoryview, offset: int) -> int:
        return struct.unpack_from("<Q", buffer, offset)[0]

    @staticmethod
    def _i64(buffer: memoryview, offset: int) -> int:
        return struct.unpack_from("<q", buffer, offset)[0]

    def _read_header(self) -> None:
        if self._buffer is None:
            raise CameraSharedMemoryError("camera shared memory is closed")
        if len(self._buffer) < CAMERA_GLOBAL_HEADER_SIZE:
            raise CameraSharedMemoryError("camera shared memory is smaller than its header")
        if bytes(self._buffer[:8]) != CAMERA_MAGIC:
            raise CameraSharedMemoryError("camera shared memory is not calibrated RGB-D v4")
        if self._u32(self._buffer, 8) != CAMERA_VERSION:
            raise CameraSharedMemoryError("unsupported camera shared-memory version")
        if self._u32(self._buffer, 12) != CAMERA_GLOBAL_HEADER_SIZE:
            raise CameraSharedMemoryError("unexpected camera global-header size")

        self.width = self._u32(self._buffer, 16)
        self.height = self._u32(self._buffer, 20)
        channels = self._u32(self._buffer, 24)
        rgb_stride = self._u32(self._buffer, 28)
        rgb_format = self._u32(self._buffer, 32)
        self.slot_count = self._u32(self._buffer, 36)
        self.slot_header_size = self._u32(self._buffer, 40)
        self.slot_size = self._u64(self._buffer, 48)
        mapping_size = self._u64(self._buffer, 56)
        self.rgb_payload_size = self._u64(self._buffer, 88)
        self.depth_payload_offset = self._u64(self._buffer, 96)
        self.depth_payload_size = self._u64(self._buffer, 104)
        depth_stride = self._u32(self._buffer, 112)
        depth_format = self._u32(self._buffer, 116)
        pixel_origin = self._u32(self._buffer, 120)
        fovy, near, far = struct.unpack_from('<3d', self._buffer, 128)
        transform = np.array(struct.unpack_from('<16d', self._buffer, 152)).reshape(4, 4)
        name = bytes(self._buffer[280:312]).split(b'\0', 1)[0].decode('ascii')
        focal = self.height / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
        self.calibration = {'camera_name': name, 'width': self.width, 'height': self.height,
                            'fx': focal, 'fy': focal, 'cx': (self.width - 1) / 2.0,
                            'cy': (self.height - 1) / 2.0, 'near': near, 'far': far,
                            'camera_to_base': transform.tolist(), 'camera_axes': 'mujoco',
                            'pixel_origin': 'top_left', 'depth_type': 'camera_z_meters'}

        expected_rgb_size = self.width * self.height * 3
        expected_depth_size = self.width * self.height * np.dtype(np.float32).itemsize
        expected_logical_mapping_size = (
            CAMERA_GLOBAL_HEADER_SIZE + self.slot_count * self.slot_size
        )
        valid = (
            self.width > 0
            and self.height > 0
            and channels == 3
            and rgb_stride == self.width * 3
            and rgb_format == RGB8_BOTTOM_LEFT
            and self.slot_count > 0
            and self.slot_header_size == CAMERA_SLOT_HEADER_SIZE
            and self.rgb_payload_size == expected_rgb_size
            and self.depth_payload_offset == expected_rgb_size
            and self.depth_payload_size == expected_depth_size
            and depth_stride == self.width * np.dtype(np.float32).itemsize
            and depth_format == DEPTH_FLOAT32_CAMERA_Z_BOTTOM_LEFT
            and pixel_origin == PIXEL_ORIGIN_BOTTOM_LEFT
            and 0 < fovy < 180 and 0 < near < far and np.isfinite(transform).all()
            and mapping_size == expected_logical_mapping_size
            and mapping_size <= len(self._buffer)
            and self.slot_size >= self.slot_header_size + expected_rgb_size + expected_depth_size
        )
        if not valid:
            raise CameraSharedMemoryError(
                "invalid RGB-D shared-memory header "
                f"(declared_mapping_size={mapping_size}, "
                f"expected_logical_mapping_size={expected_logical_mapping_size}, "
                f"actual_mapping_size={len(self._buffer)})"
            )

    def read_latest(self) -> RgbdFrame | None:
        for _ in range(4):
            generation = self._u64(self._buffer, 72)
            if generation == 0:
                return None
            slot_offset = CAMERA_GLOBAL_HEADER_SIZE + (generation % self.slot_count) * self.slot_size
            slot_generation_before = self._u64(self._buffer, slot_offset)
            if slot_generation_before != generation:
                continue
            capture_timestamp_ns = self._i64(self._buffer, slot_offset + 8)
            payload_size = self._u64(self._buffer, slot_offset + 16)
            if payload_size != self.rgb_payload_size + self.depth_payload_size:
                continue

            payload_offset = slot_offset + self.slot_header_size
            rgb = np.ndarray(
                (self.height, self.width, 3),
                dtype=np.uint8,
                buffer=self._buffer,
                offset=payload_offset,
            ).copy()
            depth = np.ndarray(
                (self.height, self.width),
                dtype=np.dtype("<f4"),
                buffer=self._buffer,
                offset=payload_offset + self.depth_payload_offset,
            ).copy()
            slot_generation_after = self._u64(self._buffer, slot_offset)
            if slot_generation_before == slot_generation_after == generation:
                return RgbdFrame(
                    rgb=np.ascontiguousarray(np.flipud(rgb)),
                    depth_m=np.ascontiguousarray(np.flipud(depth)),
                    capture_system_timestamp_ns=capture_timestamp_ns,
                    generation=generation,
                )
        return None

    def close(self) -> None:
        if self._buffer is not None:
            self._buffer.release()
            self._buffer = None
        if self._shared_memory is not None:
            self._shared_memory.close()
            self._shared_memory = None


class RawTerminalInput:
    """Restores the terminal even when recording is interrupted."""

    def __enter__(self) -> "RawTerminalInput":
        if not sys.stdin.isatty():
            raise RuntimeError("data recorder requires an interactive terminal for R-key control")
        self._file_descriptor = sys.stdin.fileno()
        self._attributes = termios.tcgetattr(self._file_descriptor)
        tty.setcbreak(self._file_descriptor)
        return self

    def read_key(self) -> str | None:
        readable, _, _ = select.select([self._file_descriptor], [], [], 0)
        if not readable:
            return None
        return os.read(self._file_descriptor, 1).decode(errors="ignore")

    def __exit__(self, *_: object) -> None:
        termios.tcsetattr(self._file_descriptor, termios.TCSADRAIN, self._attributes)


class EpisodeRecorder:
    def __init__(self, output_root: Path, redis_client: redis.Redis, camera_name: str) -> None:
        self._output_root = output_root
        self._redis = redis_client
        self._camera_name = camera_name
        self._camera_reader: CameraSharedMemoryReader | None = None
        self._recording = False
        self._last_camera_generation: int | None = None
        self._last_warning_ns = 0
        self._buffer_lock = threading.Lock()
        self._live_low_dimensional = deque(maxlen=50)
        self._live_camera = deque(maxlen=10)
        self._clear_episode()

    def _clear_episode(self) -> None:
        self._camera_calibration = None
        self._low_dimensional = {
            name: {"values": [], "simulation_timestamps": [], "system_timestamps": []}
            for name in LOW_DIMENSIONAL_MODALITIES
        }
        self._rgb = {"values": [], "simulation_timestamps": [], "system_timestamps": [],
                     "capture_system_timestamps": []}
        self._depth = {"values": [], "simulation_timestamps": [], "system_timestamps": [],
                       "capture_system_timestamps": []}

    def _warn(self, message: str) -> None:
        now_ns = time.time_ns()
        if now_ns - self._last_warning_ns >= 1_000_000_000:
            print(f"Recorder warning: {message}", file=sys.stderr)
            self._last_warning_ns = now_ns

    @staticmethod
    def _decode_value(raw: str | None) -> np.ndarray | None:
        if raw is None:
            return None
        try:
            value = np.asarray(json.loads(raw), dtype=np.float64)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        return value if value.size and np.isfinite(value).all() else None

    def start(self) -> None:
        self._clear_episode()
        self._last_camera_generation = None
        self._recording = True
        print("Recording started. Press r again to stop and save.")

    def capture_low_dimensional(self) -> None:
        keys = list(LOW_DIMENSIONAL_MODALITIES.values())
        try:
            raw_values = self._redis.mget(keys)
        except redis.RedisError as error:
            self._warn(f"Redis low-dimensional read failed: {error}")
            return
        decoded = {
            name: self._decode_value(raw)
            for name, raw in zip(LOW_DIMENSIONAL_MODALITIES, raw_values)
        }
        if any(value is None for value in decoded.values()):
            self._warn("skipping incomplete low-dimensional Redis sample")
            return

        simulation_time = float(decoded["simulation_time"].item())
        system_timestamp_ns = time.time_ns()
        with self._buffer_lock:
            if self._live_low_dimensional and simulation_time < self._live_low_dimensional[-1][0]:
                self._live_low_dimensional.clear()
                self._live_camera.clear()
            self._live_low_dimensional.append((simulation_time, system_timestamp_ns, decoded))
        if not self._recording:
            return
        for name, value in decoded.items():
            buffer = self._low_dimensional[name]
            buffer["values"].append(value)
            buffer["simulation_timestamps"].append(simulation_time)
            buffer["system_timestamps"].append(system_timestamp_ns)

    def _camera(self) -> CameraSharedMemoryReader | None:
        if self._camera_reader is not None:
            return self._camera_reader
        try:
            self._camera_reader = CameraSharedMemoryReader(self._camera_name)
        except (FileNotFoundError, CameraSharedMemoryError) as error:
            self._warn(f"camera unavailable: {error}")
        return self._camera_reader

    def capture_camera(self) -> None:
        reader = self._camera()
        if reader is None:
            return
        frame = reader.read_latest()
        if frame is None or frame.generation == self._last_camera_generation:
            return
        if self._camera_calibration is not None and self._camera_calibration != reader.calibration:
            raise CameraSharedMemoryError('camera calibration changed during recording')
        self._camera_calibration = reader.calibration
        try:
            raw_simulation_time = self._redis.get(SIMULATION_TIME_KEY)
        except redis.RedisError as error:
            self._warn(f"Redis camera timestamp read failed: {error}")
            return
        simulation_time_value = self._decode_value(raw_simulation_time)
        if simulation_time_value is None or simulation_time_value.size != 1:
            self._warn("skipping camera frame with no simulation timestamp")
            return

        self._last_camera_generation = frame.generation
        system_timestamp_ns = time.time_ns()
        simulation_time = float(simulation_time_value.item())
        with self._buffer_lock:
            self._live_camera.append((simulation_time, system_timestamp_ns, frame, reader.calibration))
        if not self._recording:
            return
        for buffer, value in ((self._rgb, frame.rgb), (self._depth, frame.depth_m)):
            buffer["values"].append(value)
            buffer["simulation_timestamps"].append(simulation_time)
            buffer["system_timestamps"].append(system_timestamp_ns)
            buffer["capture_system_timestamps"].append(frame.capture_system_timestamp_ns)

    @staticmethod
    def _save_modality(path: Path, buffer: dict[str, list[Any]]) -> None:
        if not buffer["values"]:
            return
        arrays = {
            "values": np.asarray(buffer["values"]),
            "simulation_timestamps": np.asarray(
                buffer["simulation_timestamps"], dtype=np.float64
            ),
            "system_timestamps": np.asarray(buffer["system_timestamps"], dtype=np.int64),
        }
        if "capture_system_timestamps" in buffer:
            arrays["capture_system_timestamps"] = np.asarray(
                buffer["capture_system_timestamps"], dtype=np.int64
            )
        np.savez_compressed(path, **arrays)

    def stop_and_save(self) -> Path | None:
        if not self._recording:
            return None
        self._recording = False
        episode_name = datetime.now(timezone.utc).strftime("episode_%Y%m%dT%H%M%S_%fZ")
        episode_path = self._output_root / episode_name
        episode_path.mkdir(parents=True, exist_ok=False)
        for name, buffer in self._low_dimensional.items():
            self._save_modality(episode_path / f"{name}.npz", buffer)
        self._save_modality(episode_path / "rgb.npz", self._rgb)
        self._save_modality(episode_path / "depth.npz", self._depth)
        if self._camera_calibration is not None:
            (episode_path / 'camera_calibration.json').write_text(
                json.dumps(self._camera_calibration, indent=2) + '\n', encoding='utf-8')
        print(f"Saved episode to {episode_path}")
        return episode_path

    def close(self) -> None:
        if self._camera_reader is not None:
            self._camera_reader.close()
            self._camera_reader = None

    def live_snapshot(self):
        """Return consistent copies of the bounded state and RGB-D histories."""
        with self._buffer_lock:
            return list(self._live_low_dimensional), list(self._live_camera)

    @property
    def recording(self) -> bool:
        return self._recording


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "episodes",
        help="directory in which timestamped episode directories are created",
    )
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--camera-shm", default="panda_wrist_camera")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    redis_client = redis.Redis(
        host=arguments.redis_host,
        port=arguments.redis_port,
        decode_responses=True,
    )
    recorder = EpisodeRecorder(arguments.output_root, redis_client, arguments.camera_shm)
    low_dimensional_period = 1.0 / 60.0
    camera_period = 1.0 / 30.0
    next_low_dimensional = time.monotonic()
    next_camera = time.monotonic()

    print("Recorder ready. Press r to start/stop an episode; Ctrl-C exits.")
    try:
        with RawTerminalInput() as keyboard:
            while True:
                key = keyboard.read_key()
                if key is not None and key.lower() == "r":
                    if recorder.recording:
                        recorder.stop_and_save()
                    else:
                        recorder.start()

                now = time.monotonic()
                if now >= next_low_dimensional:
                    recorder.capture_low_dimensional()
                    next_low_dimensional = now + low_dimensional_period
                if now >= next_camera:
                    recorder.capture_camera()
                    next_camera = now + camera_period
                time.sleep(0.001)
    except KeyboardInterrupt:
        if recorder.recording:
            recorder.stop_and_save()
    finally:
        recorder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
