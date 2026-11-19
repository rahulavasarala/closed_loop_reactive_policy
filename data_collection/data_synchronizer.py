#!/usr/bin/env python3
"""Synchronize recorder episodes onto a 60 Hz RGB-D-aligned timeline.

The recorder keeps every modality in its own timestamped ``.npz`` file.  This
tool crops an episode to the interval shared by every modality, resamples the
low-dimensional signals at 60 Hz, and writes a compact training-ready episode.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import numpy as np


TIMELINE_FPS = 60.0
CAMERA_FPS = 30
RGB_FILE = "rgb.npz"
DEPTH_FILE = "depth.npz"


class SynchronizationError(RuntimeError):
    """Raised when a recorded episode cannot be synchronized safely."""


@dataclass(frozen=True)
class TimedModality:
    """One recorder modality with simulation-time timestamps."""

    name: str
    values: np.ndarray
    simulation_timestamps: np.ndarray
    system_timestamps: np.ndarray
    capture_system_timestamps: np.ndarray | None = None

    @property
    def start_time(self) -> float:
        return float(self.simulation_timestamps[0])

    @property
    def end_time(self) -> float:
        return float(self.simulation_timestamps[-1])


def _load_modality(path: Path, *, camera: bool = False) -> TimedModality:
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"values", "simulation_timestamps", "system_timestamps"}
            missing = required.difference(archive.files)
            if missing:
                raise SynchronizationError(f"{path} is missing {sorted(missing)}")
            values = np.asarray(archive["values"])
            timestamps = np.asarray(archive["simulation_timestamps"], dtype=np.float64)
            system_timestamps = np.asarray(archive["system_timestamps"], dtype=np.int64)
            capture_timestamps = (
                np.asarray(archive["capture_system_timestamps"], dtype=np.int64)
                if "capture_system_timestamps" in archive.files
                else None
            )
    except (OSError, ValueError) as error:
        raise SynchronizationError(f"cannot read {path}: {error}") from error

    if values.ndim < 1 or values.shape[0] == 0:
        raise SynchronizationError(f"{path} has no samples")
    sample_count = values.shape[0]
    if timestamps.shape != (sample_count,) or system_timestamps.shape != (sample_count,):
        raise SynchronizationError(f"{path} has inconsistent value/timestamp lengths")
    if capture_timestamps is not None and capture_timestamps.shape != (sample_count,):
        raise SynchronizationError(f"{path} has inconsistent capture timestamp length")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0.0):
        raise SynchronizationError(f"{path} simulation timestamps must be finite and increasing")
    if not np.isfinite(values).all():
        raise SynchronizationError(f"{path} contains non-finite values")
    if camera and values.ndim < 3:
        raise SynchronizationError(f"{path} is not an image sequence")
    return TimedModality(path.stem, values, timestamps, system_timestamps, capture_timestamps)


def _load_episode(input_directory: Path) -> tuple[TimedModality, TimedModality, dict[str, TimedModality]]:
    rgb_path = input_directory / RGB_FILE
    depth_path = input_directory / DEPTH_FILE
    if not rgb_path.is_file() or not depth_path.is_file():
        raise SynchronizationError("episode requires rgb.npz and depth.npz")
    rgb = _load_modality(rgb_path, camera=True)
    depth = _load_modality(depth_path, camera=True)
    if rgb.values.shape[0] != depth.values.shape[0]:
        raise SynchronizationError("RGB and depth frame counts do not match")
    if rgb.values.ndim != 4 or rgb.values.shape[-1] != 3 or rgb.values.dtype != np.uint8:
        raise SynchronizationError("RGB frames must be uint8 [N, H, W, 3]")
    if depth.values.ndim != 3 or depth.values.dtype != np.float32:
        raise SynchronizationError("depth frames must be float32 [N, H, W]")
    if rgb.values.shape[1:3] != depth.values.shape[1:3]:
        raise SynchronizationError("RGB and depth frame dimensions do not match")
    if not np.array_equal(rgb.simulation_timestamps, depth.simulation_timestamps):
        raise SynchronizationError("RGB and depth simulation timestamps do not match")

    low_dimensional: dict[str, TimedModality] = {}
    for path in sorted(input_directory.glob("*.npz")):
        if path.name in {RGB_FILE, DEPTH_FILE}:
            continue
        modality = _load_modality(path)
        if modality.name in low_dimensional:
            raise SynchronizationError(f"duplicate modality name {modality.name}")
        low_dimensional[modality.name] = modality
    if not low_dimensional:
        raise SynchronizationError("episode contains no low-dimensional modalities")
    return rgb, depth, low_dimensional


def _normalized_quaternions(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise SynchronizationError("pose stream contains a near-zero quaternion")
    return quaternions / norms


def _slerp(quaternions0: np.ndarray, quaternions1: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """Shortest-path, batch quaternion spherical interpolation."""
    q0 = _normalized_quaternions(quaternions0)
    q1 = _normalized_quaternions(quaternions1)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    angle = np.arccos(dot)
    sin_angle = np.sin(angle)
    fraction = fractions.reshape((-1, 1))
    linear = (1.0 - fraction) * q0 + fraction * q1
    spherical = (
        np.sin((1.0 - fraction) * angle) / np.maximum(sin_angle, 1e-12) * q0
        + np.sin(fraction * angle) / np.maximum(sin_angle, 1e-12) * q1
    )
    return _normalized_quaternions(np.where(sin_angle < 1e-6, linear, spherical))


def _interpolate_linear(modality: TimedModality, timeline: np.ndarray) -> np.ndarray:
    values = modality.values.astype(np.float64, copy=False)
    trailing_shape = values.shape[1:]
    flattened = values.reshape(values.shape[0], -1)
    result = np.empty((timeline.size, flattened.shape[1]), dtype=np.float64)
    for index in range(flattened.shape[1]):
        result[:, index] = np.interp(timeline, modality.simulation_timestamps, flattened[:, index])
    return result.reshape((timeline.size,) + trailing_shape).astype(np.float32)


def _interpolate_pose(modality: TimedModality, timeline: np.ndarray) -> np.ndarray:
    if modality.values.ndim != 2 or modality.values.shape[1] != 7:
        raise SynchronizationError(f"{modality.name} must have shape [N, 7]")
    values = modality.values.astype(np.float64, copy=False)
    positions = np.empty((timeline.size, 3), dtype=np.float64)
    for index in range(3):
        positions[:, index] = np.interp(
            timeline, modality.simulation_timestamps, values[:, index]
        )
    upper_indices = np.searchsorted(modality.simulation_timestamps, timeline, side="right")
    upper_indices = np.clip(upper_indices, 1, values.shape[0] - 1)
    lower_indices = upper_indices - 1
    t0 = modality.simulation_timestamps[lower_indices]
    t1 = modality.simulation_timestamps[upper_indices]
    fractions = (timeline - t0) / (t1 - t0)
    orientations = _slerp(values[lower_indices, 3:], values[upper_indices, 3:], fractions)
    return np.concatenate((positions, orientations), axis=1).astype(np.float32)


def _timeline(start_time: float, end_time: float) -> np.ndarray:
    if end_time <= start_time:
        raise SynchronizationError("shared episode interval is empty")
    sample_count = int(np.floor((end_time - start_time) * TIMELINE_FPS + 1e-9)) + 1
    timeline = start_time + np.arange(sample_count, dtype=np.float64) / TIMELINE_FPS
    return timeline[timeline <= end_time + 1e-9]


def _encode_rgb_mp4(frames: np.ndarray, output_path: Path) -> None:
    try:
        import av  # Imported lazily so loader-only users do not need PyAV at import time.
    except ImportError as error:
        raise SynchronizationError(
            "PyAV is required to write rgb.mp4; install the data-collection environment"
        ) from error

    height, width = frames.shape[1:3]
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=CAMERA_FPS)
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = 2
        stream.codec_context.max_b_frames = 0
        stream.time_base = Fraction(1, CAMERA_FPS)
        for frame_index, pixels in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = frame_index
            frame.time_base = Fraction(1, CAMERA_FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def synchronize_episode(input_directory: Path, output_directory: Path) -> None:
    """Synchronize one recorder episode and write the training-ready output."""
    rgb, depth, low_dimensional = _load_episode(input_directory)
    all_modalities: Iterable[TimedModality] = (rgb, depth, *low_dimensional.values())
    shared_start = max(modality.start_time for modality in all_modalities)
    shared_end = min(modality.end_time for modality in all_modalities)
    camera_indices = np.flatnonzero(
        (rgb.simulation_timestamps >= shared_start)
        & (rgb.simulation_timestamps <= shared_end)
    )
    if camera_indices.size < 2:
        raise SynchronizationError("shared interval contains fewer than two camera frames")

    first_camera_index = int(camera_indices[0])
    last_camera_index = int(camera_indices[-1])
    retained_rgb = rgb.values[first_camera_index:last_camera_index + 1]
    retained_depth = depth.values[first_camera_index:last_camera_index + 1]
    retained_camera_timestamps = rgb.simulation_timestamps[
        first_camera_index:last_camera_index + 1
    ]
    timeline = _timeline(float(retained_camera_timestamps[0]), float(retained_camera_timestamps[-1]))
    if timeline.size < 2:
        raise SynchronizationError("synchronized timeline contains fewer than two samples")

    timeline_arrays: dict[str, np.ndarray] = {
        "simulation_timestamps": timeline,
        "camera_frame_indices": np.searchsorted(
            retained_camera_timestamps, timeline, side="right"
        ).clip(1, retained_camera_timestamps.size).astype(np.int64) - 1,
        "camera_simulation_timestamps": retained_camera_timestamps,
    }
    for name, modality in low_dimensional.items():
        if name.endswith("_pose_7d"):
            timeline_arrays[name] = _interpolate_pose(modality, timeline)
        else:
            timeline_arrays[name] = _interpolate_linear(modality, timeline)

    if output_directory.exists():
        raise SynchronizationError(f"output already exists: {output_directory}")
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = Path(
        tempfile.mkdtemp(prefix=f".{output_directory.name}.", dir=output_directory.parent)
    )
    try:
        _encode_rgb_mp4(retained_rgb, temporary_directory / "rgb.mp4")
        depth_arrays = {
            "values": retained_depth,
            "simulation_timestamps": retained_camera_timestamps,
            "system_timestamps": depth.system_timestamps[first_camera_index:last_camera_index + 1],
        }
        if depth.capture_system_timestamps is not None:
            depth_arrays["capture_system_timestamps"] = depth.capture_system_timestamps[
                first_camera_index:last_camera_index + 1
            ]
        np.savez_compressed(temporary_directory / "depth.npz", **depth_arrays)
        np.savez_compressed(temporary_directory / "timeline.npz", **timeline_arrays)
        calibration_path = input_directory / 'camera_calibration.json'
        if calibration_path.is_file():
            shutil.copyfile(calibration_path, temporary_directory / 'camera_calibration.json')
        (temporary_directory / "metadata.json").write_text(
            json.dumps(
                {
                    "source_episode": input_directory.name,
                    "timeline_fps": TIMELINE_FPS,
                    "camera_fps": CAMERA_FPS,
                    "camera_frame_count": int(retained_rgb.shape[0]),
                    "timeline_sample_count": int(timeline.size),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_directory, output_directory)
    except Exception:
        shutil.rmtree(temporary_directory, ignore_errors=True)
        raise


def _episode_directories(input_root: Path, requested: list[str]) -> list[Path]:
    if requested:
        episodes = [input_root / name for name in requested]
    elif (input_root / RGB_FILE).is_file():
        episodes = [input_root]
    else:
        episodes = sorted(path for path in input_root.iterdir() if path.is_dir())
    return episodes


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(__file__).resolve().parent / "episodes",
        help="recorder episode directory or directory containing recorder episodes",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "synchronized_episodes",
        help="directory for synchronized episode directories",
    )
    parser.add_argument(
        "--episode",
        action="append",
        default=[],
        help="episode directory name below --input-root (repeatable)",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if not arguments.input_root.is_dir():
        print(f"Input root does not exist: {arguments.input_root}", file=sys.stderr)
        return 2
    episodes = _episode_directories(arguments.input_root, arguments.episode)
    if not episodes:
        print("No recorder episodes found.", file=sys.stderr)
        return 2
    failures = 0
    for episode in episodes:
        try:
            synchronize_episode(episode, arguments.output_root / episode.name)
            print(f"Synchronized {episode.name}")
        except (SynchronizationError, OSError, ValueError) as error:
            failures += 1
            print(f"Skipping {episode.name}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
