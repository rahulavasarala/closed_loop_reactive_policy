#!/usr/bin/env python3
"""Synchronize recorder episodes onto a 60 Hz RGB-D-aligned timeline.

The recorder stores camera videos with timestamps and low-dimensional NPZ files.
This tool aligns them and writes paired camera chunks and a 60 Hz timeline.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from itertools import zip_longest

import numpy as np

try:
    from .video_io import VideoWriter, read_video
except ImportError:
    from video_io import VideoWriter, read_video


TIMELINE_FPS = 60.0
CAMERA_FPS = 30
RGB_FILE = "rgb.mp4"
DEPTH_FILE = "depth.mp4"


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


def _load_episode(input_directory: Path) -> tuple[TimedModality, dict[str, TimedModality], dict]:
    rgb_path = input_directory / RGB_FILE
    depth_path = input_directory / DEPTH_FILE
    if not rgb_path.is_file() or not depth_path.is_file():
        raise SynchronizationError("episode requires rgb.mp4 and depth.mp4")
    try:
        with np.load(input_directory / "camera_timestamps.npz", allow_pickle=False) as archive:
            timestamps = np.asarray(archive["simulation_timestamps"], dtype=np.float64)
            system = np.asarray(archive["system_timestamps"], dtype=np.int64)
            capture = np.asarray(archive["capture_system_timestamps"], dtype=np.int64)
        metadata = json.loads((input_directory / "camera_metadata.json").read_text())
        if metadata["format_version"] != 1 or metadata["inverse_depth"] is not False:
            raise ValueError("unsupported camera format")
        zrange = np.asarray(metadata["depth_range"], dtype=np.float64)
        if zrange.shape != (2,) or not np.isfinite(zrange).all() or zrange[0] >= zrange[1]:
            raise ValueError("invalid depth range")
        if timestamps.ndim != 1 or timestamps.size < 2 or system.shape != timestamps.shape or capture.shape != timestamps.shape:
            raise ValueError("invalid camera timestamp lengths")
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0) or metadata["frame_count"] != timestamps.size:
            raise ValueError("invalid camera timestamps or frame count")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise SynchronizationError(f"invalid camera metadata in {input_directory}: {error}") from error
    camera = TimedModality("camera", np.empty((len(timestamps), 0)), timestamps, system, capture)

    low_dimensional: dict[str, TimedModality] = {}
    for path in sorted(input_directory.glob("*.npz")):
        if path.name == "camera_timestamps.npz":
            continue
        modality = _load_modality(path)
        if modality.name in low_dimensional:
            raise SynchronizationError(f"duplicate modality name {modality.name}")
        low_dimensional[modality.name] = modality
    if not low_dimensional:
        raise SynchronizationError("episode contains no low-dimensional modalities")
    return camera, low_dimensional, metadata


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


def _prune_mask(arrays: dict[str, np.ndarray], specs: list[tuple[str, float]]) -> np.ndarray:
    """Intersect maximal low-motion intervals, retaining their last sample."""
    size = len(arrays["simulation_timestamps"])
    intersection = [(0, size - 1)]
    seen: set[str] = set()
    for name, threshold in specs:
        if name in seen:
            raise SynchronizationError(f"duplicate prune key {name!r}")
        seen.add(name)
        if not np.isfinite(threshold) or threshold < 0:
            raise SynchronizationError(f"invalid prune threshold for {name!r}")
        if name not in arrays or name in ("simulation_timestamps", "camera_frame_indices", "camera_simulation_timestamps"):
            raise SynchronizationError(f"unknown prune modality {name!r}")
        values = np.asarray(arrays[name], dtype=np.float64)
        if name.endswith("_pose_7d") and values.shape == (size, 7):
            values = values[:, :3]
        elif values.shape in ((size,), (size, 1)):
            values = values.reshape(size, 1)
        else:
            raise SynchronizationError(f"prune modality {name!r} must be a scalar or 7D pose")
        if not np.isfinite(values).all():
            raise SynchronizationError(f"prune modality {name!r} contains non-finite values")
        intervals = []
        start = 0
        while start < size:
            end = start
            minimum = maximum = values[start].copy()
            while end + 1 < size:
                low = np.minimum(minimum, values[end + 1])
                high = np.maximum(maximum, values[end + 1])
                if np.linalg.norm(high - low) > threshold:
                    break
                minimum, maximum = low, high
                end += 1
            intervals.append((start, end))
            start = end + 1
        combined = []
        left = right = 0
        while left < len(intersection) and right < len(intervals):
            a, b = intersection[left]
            c, d = intervals[right]
            if max(a, c) <= min(b, d):
                combined.append((max(a, c), min(b, d)))
            if b <= d:
                left += 1
            if d <= b:
                right += 1
        intersection = combined
    keep = np.ones(size, dtype=bool)
    for start, end in intersection:
        keep[start:end] = False
    return keep


def synchronize_episode(input_directory: Path, output_directory: Path, chunk_size: int = 300,
                        prune_specs: list[tuple[str, float]] | None = None) -> None:
    """Synchronize one recorder episode and write the training-ready output."""
    if chunk_size < 1:
        raise SynchronizationError("chunk size must be positive")
    if not (input_directory / RGB_FILE).exists() and not (input_directory / DEPTH_FILE).exists():
        return _synchronize_state_episode(input_directory, output_directory, prune_specs)
    camera, low_dimensional, camera_metadata = _load_episode(input_directory)
    all_modalities: Iterable[TimedModality] = (camera, *low_dimensional.values())
    shared_start = max(modality.start_time for modality in all_modalities)
    shared_end = min(modality.end_time for modality in all_modalities)
    camera_indices = np.flatnonzero(
        (camera.simulation_timestamps >= shared_start)
        & (camera.simulation_timestamps <= shared_end)
    )
    if camera_indices.size < 2:
        raise SynchronizationError("shared interval contains fewer than two camera frames")

    first_camera_index = int(camera_indices[0])
    last_camera_index = int(camera_indices[-1])
    retained_camera_timestamps = camera.simulation_timestamps[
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

    selected_camera_indices = np.arange(first_camera_index, last_camera_index + 1)
    if prune_specs:
        keep = _prune_mask(timeline_arrays, prune_specs)
        retained_count = int(keep.sum())
        if retained_count < 2:
            raise SynchronizationError("pruning retained fewer than two timeline samples")
        original_timestamps = timeline[keep].copy()
        for name in low_dimensional:
            timeline_arrays[name] = timeline_arrays[name][keep]
        retained_frames, first_rows, remapped = np.unique(
            timeline_arrays["camera_frame_indices"][keep], return_index=True, return_inverse=True)
        selected_camera_indices = retained_frames + first_camera_index
        timeline = timeline[0] + np.arange(retained_count, dtype=np.float64) / TIMELINE_FPS
        timeline_arrays["source_simulation_timestamps"] = original_timestamps
        timeline_arrays["simulation_timestamps"] = timeline
        timeline_arrays["camera_frame_indices"] = remapped.astype(np.int64)
        retained_camera_timestamps = timeline[first_rows]
        timeline_arrays["camera_simulation_timestamps"] = retained_camera_timestamps
        if "simulation_time" in low_dimensional:
            timeline_arrays["simulation_time"] = timeline.astype(np.float32).reshape(
                timeline_arrays["simulation_time"].shape)
        removed = len(keep) - retained_count
        print(f"Pruned {input_directory.name}: {removed}/{len(keep)} samples ({removed / TIMELINE_FPS:.2f} s)")

    if output_directory.exists():
        raise SynchronizationError(f"output already exists: {output_directory}")
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = Path(
        tempfile.mkdtemp(prefix=f".{output_directory.name}.", dir=output_directory.parent)
    )
    try:
        chunks = []
        rgb_writer = depth_writer = None
        frame_count = 0
        retained_index = 0
        selected_camera_set = set(int(i) for i in selected_camera_indices)
        frame_shape = None
        try:
            for index, (rgb, depth) in enumerate(zip_longest(
                read_video(input_directory / RGB_FILE), read_video(input_directory / DEPTH_FILE)
            )):
                if rgb is None or depth is None or rgb.shape != depth.shape:
                    raise SynchronizationError("RGB/depth videos have inconsistent frame counts or dimensions")
                if frame_shape is None:
                    frame_shape = rgb.shape
                elif rgb.shape != frame_shape:
                    raise SynchronizationError("camera frame dimensions changed during the episode")
                frame_count += 1
                if index not in selected_camera_set:
                    continue
                if retained_index % chunk_size == 0:
                    if rgb_writer is not None:
                        rgb_writer.close()
                        rgb_writer = None
                        depth_writer.close()
                        depth_writer = None
                    chunk_index = retained_index // chunk_size
                    rgb_name, depth_name = f"rgb_{chunk_index:06d}.mp4", f"depth_{chunk_index:06d}.mp4"
                    height, width = rgb.shape[:2]
                    rgb_writer = VideoWriter(temporary_directory / rgb_name, width, height, lossless=False, gop_size=2)
                    depth_writer = VideoWriter(temporary_directory / depth_name, width, height, lossless=True, gop_size=2)
                    chunks.append({"rgb": rgb_name, "depth": depth_name, "start": retained_index, "count": 0})
                rgb_writer.write(rgb)
                depth_writer.write(depth)
                chunks[-1]["count"] += 1
                retained_index += 1
        finally:
            try:
                if rgb_writer is not None:
                    rgb_writer.close()
            finally:
                if depth_writer is not None:
                    depth_writer.close()
        if frame_count != len(camera.simulation_timestamps):
            raise SynchronizationError("camera video frame count does not match timestamps")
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
                    "camera_frame_count": int(len(retained_camera_timestamps)),
                    "timeline_sample_count": int(timeline.size),
                    "format_version": 2,
                    "gop_size": 2,
                    "depth_range": camera_metadata["depth_range"],
                    "inverse_depth": False,
                    "height": int(frame_shape[0]),
                    "width": int(frame_shape[1]),
                    "chunks": chunks,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_directory, output_directory)
    except BaseException:
        shutil.rmtree(temporary_directory, ignore_errors=True)
        raise


def _synchronize_state_episode(input_directory: Path, output_directory: Path,
                               prune_specs: list[tuple[str, float]] | None) -> None:
    modalities = {path.stem: _load_modality(path) for path in sorted(input_directory.glob('*.npz'))}
    if not modalities or 'camera_timestamps' in modalities:
        raise SynchronizationError('invalid state-only episode')
    timeline = _timeline(max(m.start_time for m in modalities.values()),
                         min(m.end_time for m in modalities.values()))
    if timeline.size < 2:
        raise SynchronizationError('synchronized timeline contains fewer than two samples')
    arrays = {'simulation_timestamps': timeline}
    for name, modality in modalities.items():
        arrays[name] = (_interpolate_pose(modality, timeline) if name.endswith('_pose_7d')
                        else _interpolate_linear(modality, timeline))
    if prune_specs:
        keep = _prune_mask(arrays, prune_specs)
        if keep.sum() < 2:
            raise SynchronizationError('pruning retained fewer than two timeline samples')
        arrays = {name: values[keep] for name, values in arrays.items()}
        arrays['source_simulation_timestamps'] = arrays['simulation_timestamps'].copy()
        arrays['simulation_timestamps'] = timeline[0] + np.arange(keep.sum()) / TIMELINE_FPS
        if 'simulation_time' in arrays:
            arrays['simulation_time'] = arrays['simulation_timestamps'].astype(np.float32).reshape(arrays['simulation_time'].shape)
        removed = len(keep) - int(keep.sum())
        print(f'Pruned {input_directory.name}: {removed}/{len(keep)} samples ({removed / TIMELINE_FPS:.2f} s)')
    if output_directory.exists():
        raise SynchronizationError(f'output already exists: {output_directory}')
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{output_directory.name}.', dir=output_directory.parent))
    try:
        np.savez_compressed(temporary / 'timeline.npz', **arrays)
        (temporary / 'metadata.json').write_text(json.dumps({
            'format_version': 3, 'source_episode': input_directory.name,
            'timeline_fps': TIMELINE_FPS, 'timeline_sample_count': len(arrays['simulation_timestamps']),
        }, indent=2) + '\n')
        os.replace(temporary, output_directory)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _episode_directories(input_root: Path, requested: list[str]) -> list[Path]:
    if requested:
        episodes = [input_root / name for name in requested]
    elif (input_root / RGB_FILE).is_file() or (input_root / 'simulation_time.npz').is_file():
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
    parser.add_argument("--chunk-size", type=int, default=300, help="camera frames per video chunk (default: 300)")
    parser.add_argument("--prune", nargs=2, action="append", default=[], metavar=("KEY", "THRESHOLD"),
                        help="remove low-motion intervals; repeat for multiple scalar or 7D pose keys")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        prune_specs = [(name, float(threshold)) for name, threshold in arguments.prune]
    except ValueError:
        print("Prune thresholds must be numbers.", file=sys.stderr)
        return 2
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
            synchronize_episode(episode, arguments.output_root / episode.name, arguments.chunk_size, prune_specs)
            print(f"Synchronized {episode.name}")
        except (SynchronizationError, OSError, ValueError) as error:
            failures += 1
            print(f"Skipping {episode.name}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
