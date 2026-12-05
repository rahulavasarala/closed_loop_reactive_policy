#!/usr/bin/env python3
"""Interactively inspect synchronized RGB-D dataset samples in one figure."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

try:  # Supports both `python -m data_collection.data_loader_vis` and direct execution.
    from .data_loader import SynchronizedEpisodeDataset
except ImportError:  # pragma: no cover - direct script execution path
    from data_loader import SynchronizedEpisodeDataset


def _as_numpy(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _quaternion_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Return the world rotation matrix for a normalized [w, x, y, z] quaternion."""
    normalized = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(normalized)
    if norm < 1e-8:
        raise ValueError("cannot draw an orientation for a zero quaternion")
    w, x, y, z = normalized / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class DatasetViewer:
    """One figure that can be redrawn in place for successive dataset samples."""

    def __init__(self, dataset: SynchronizedEpisodeDataset, initial_index: int) -> None:
        self.dataset = dataset
        self.index = initial_index
        self.point_cloud_step = -1
        self._point_cloud_axes: dict[str, Any] = {}
        self.figure = plt.figure(figsize=(18, 10), constrained_layout=True)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.figure.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.render()

    def _modality_entries(
        self, sample: dict[str, Any], modality_type: str
    ) -> list[tuple[str, str, Any, np.ndarray]]:
        entries: list[tuple[str, str, Any, np.ndarray]] = []
        for section_name, specifications in (
            ("obs", self.dataset.config.observations),
            ("actions", self.dataset.config.actions),
        ):
            for name, specification in specifications.items():
                if specification.modality_type == modality_type:
                    entries.append(
                        (section_name, name, specification, _as_numpy(sample[section_name][name]))
                    )
        return entries

    def _set_equal_3d_limits(self, axis: Any, points: np.ndarray) -> None:
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = 0.5 * (minimum + maximum)
        radius = max(float(np.max(maximum - minimum)) * 0.55, 0.05)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_zlim(center[2] - radius, center[2] + radius)
        axis.set_box_aspect((1.0, 1.0, 1.0))

    def _draw_spatial(self, axis: Any, entries: list[tuple[str, str, Any, np.ndarray]]) -> None:
        all_positions: list[np.ndarray] = []
        denormalized: list[tuple[str, str, np.ndarray]] = []
        section_styles = {
            "obs": {"color": "tab:blue", "linestyle": "-", "marker": "o"},
            "actions": {"color": "tab:orange", "linestyle": "--", "marker": "s"},
        }
        for section_name, name, specification, values in entries:
            poses = self.dataset.normalizer.denormalize(name, specification.modality_type, values)
            positions = poses[:, :3]
            all_positions.append(positions)
            denormalized.append((section_name, name, poses))

        position_stack = np.concatenate(all_positions, axis=0)
        triad_length = max(float(np.max(position_stack.max(axis=0) - position_stack.min(axis=0))) * 0.08, 0.025)
        for section_name, name, poses in denormalized:
            style = section_styles[section_name]
            axis.plot(
                poses[:, 0], poses[:, 1], poses[:, 2],
                label=f"{section_name}.{name}",
                linewidth=2,
                markersize=4,
                **style,
            )
            for position, quaternion in zip(poses[:, :3], poses[:, 3:]):
                rotation = _quaternion_rotation_matrix(quaternion)
                for axis_index, color in enumerate(("r", "g", "b")):
                    direction = rotation[:, axis_index] * triad_length
                    axis.quiver(
                        position[0], position[1], position[2],
                        direction[0], direction[1], direction[2],
                        color=color,
                        arrow_length_ratio=0.2,
                        linewidth=1.0,
                    )
        self._set_equal_3d_limits(axis, position_stack)
        axis.set_title("Spatial poses: XYZ trajectories and local orientation axes")
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_zlabel("Z (m)")
        axis.legend(loc="best")

    def _draw_time_series(self, axis: Any, name: str, entries: list[tuple[str, Any, np.ndarray]]) -> None:
        section_styles = {
            "obs": {"color": "tab:blue", "linestyle": "-", "marker": "o"},
            "actions": {"color": "tab:orange", "linestyle": "--", "marker": "s"},
        }
        for section_name, specification, values in entries:
            signal = self.dataset.normalizer.denormalize(name, specification.modality_type, values)
            if section_name == "obs":
                ticks = np.arange(-(specification.horizon - 1), 1) * specification.dss
            else:
                ticks = 1 + np.arange(specification.horizon) * specification.dss
            for channel in range(signal.shape[1]):
                axis.plot(
                    ticks,
                    signal[:, channel],
                    label=f"{section_name}[{channel}]",
                    markersize=3,
                    **section_styles[section_name],
                )
        axis.axvline(0, color="black", linestyle=":", linewidth=1.2, label="observation boundary")
        axis.set_title(name)
        axis.set_xlabel("60 Hz ticks relative to observation anchor")
        axis.set_ylabel("value")
        axis.grid(alpha=0.3)
        axis.legend(loc="best", ncol=2, fontsize="small")

    def render(self) -> None:
        sample = self.dataset[self.index]
        rgb_entries = self._modality_entries(sample, "RGB")
        point_cloud_entries = self._modality_entries(sample, "POINT_CLOUD")
        spatial_entries = self._modality_entries(sample, "SPATIAL")
        time_series: dict[str, list[tuple[str, Any, np.ndarray]]] = defaultdict(list)
        for section_name, name, specification, values in self._modality_entries(sample, "TS"):
            time_series[name].append((section_name, specification, values))

        panel_count = len(rgb_entries) + len(point_cloud_entries) + bool(spatial_entries) + len(time_series)
        point_cloud_views = {
            name: (axis.elev, axis.azim, axis.roll, axis.get_xlim3d(), axis.get_ylim3d(), axis.get_zlim3d())
            for name, axis in self._point_cloud_axes.items()
        }
        self._point_cloud_axes = {}
        self.figure.clear()
        self.figure.suptitle(
            f"episode={sample['episode']} | anchor={sample['anchor_index']} | "
            f"sample={self.index}/{len(self.dataset) - 1}\n"
            "←/→: step 1   Space: +100   b: −100   [ / ]: point-cloud history",
            fontsize=13,
        )
        if panel_count == 0:
            axis = self.figure.add_subplot()
            axis.text(0.5, 0.5, "No displayable modalities configured", ha="center", va="center")
            axis.axis("off")
            self.figure.canvas.draw_idle()
            return

        columns = 2
        rows = int(np.ceil(panel_count / columns))
        grid = self.figure.add_gridspec(rows, columns)
        panel_index = 0
        for section_name, name, _specification, values in rgb_entries:
            axis = self.figure.add_subplot(grid[panel_index // columns, panel_index % columns])
            axis.imshow(np.transpose(values[-1], (1, 2, 0)))
            axis.set_title(f"{section_name}.{name}: last frame")
            axis.axis("off")
            panel_index += 1
        for section_name, name, _specification, values in point_cloud_entries:
            axis = self.figure.add_subplot(
                grid[panel_index // columns, panel_index % columns], projection="3d"
            )
            axis.mouse_init(rotate_btn=1, pan_btn=2, zoom_btn=3)
            step = max(-values.shape[0], min(self.point_cloud_step, -1))
            points = values[step]
            xyz = points[:, 3:6]
            axis.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=points[:, :3],
                         s=3, depthshade=False)
            self._set_equal_3d_limits(axis, xyz)
            axis.set_xlabel("Base X (m)")
            axis.set_ylabel("Base Y (m)")
            axis.set_zlabel("Base Z (m)")
            axis.set_title(f"{section_name}.{name}: frame {values.shape[0] + step + 1}/{values.shape[0]} ({len(points)} points)")
            if name in point_cloud_views:
                elev, azim, roll, xlim, ylim, zlim = point_cloud_views[name]
                axis.view_init(elev=elev, azim=azim, roll=roll)
                axis.set_xlim3d(xlim)
                axis.set_ylim3d(ylim)
                axis.set_zlim3d(zlim)
            self._point_cloud_axes[name] = axis
            panel_index += 1
        if spatial_entries:
            axis = self.figure.add_subplot(
                grid[panel_index // columns, panel_index % columns], projection="3d"
            )
            self._draw_spatial(axis, spatial_entries)
            panel_index += 1
        for name in sorted(time_series):
            axis = self.figure.add_subplot(grid[panel_index // columns, panel_index % columns])
            self._draw_time_series(axis, name, time_series[name])
            panel_index += 1
        self.figure.canvas.draw_idle()

    def _on_scroll(self, event: Any) -> None:
        axis = event.inaxes
        if axis not in self._point_cloud_axes.values() or event.button not in ('up', 'down'):
            return
        scale = 0.85 if event.button == 'up' else 1.0 / 0.85
        for getter, setter in ((axis.get_xlim3d, axis.set_xlim3d),
                               (axis.get_ylim3d, axis.set_ylim3d),
                               (axis.get_zlim3d, axis.set_zlim3d)):
            low, high = getter()
            center = (low + high) / 2
            half = (high - low) * scale / 2
            setter(center - half, center + half)
        self.figure.canvas.draw_idle()

    def _on_key_press(self, event: Any) -> None:
        if event.key in ("[", "]"):
            horizons = [spec.horizon for spec in self.dataset.config.observations.values()
                        if spec.modality_type == "POINT_CLOUD"]
            if horizons:
                change = -1 if event.key == "[" else 1
                next_step = int(np.clip(self.point_cloud_step + change, -max(horizons), -1))
                if next_step != self.point_cloud_step:
                    self.point_cloud_step = next_step
                    self.render()
            return
        steps = {
            "right": 1,
            "left": -1,
            " ": 100,
            "space": 100,
            "b": -100,
        }
        step = steps.get(event.key)
        if step is None:
            return
        next_index = int(np.clip(self.index + step, 0, len(self.dataset) - 1))
        if next_index != self.index:
            self.index = next_index
            self.render()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "data_loader.yaml",
    )
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--index", type=int, default=0, help="initial dataset sample index")
    parser.add_argument("--point-cloud-parameters", type=Path,
                        help="point-cloud parameters YAML (defaults to data_collection/point_cloud_parameters.yaml)")
    parser.add_argument("--save", type=Path, help="save one static unified figure instead of opening it")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    dataset = SynchronizedEpisodeDataset(arguments.config, split=arguments.split,
                                         point_cloud_parameters=arguments.point_cloud_parameters,
                                         augment_point_clouds=False)
    if not 0 <= arguments.index < len(dataset):
        raise SystemExit(f"--index must be between 0 and {len(dataset) - 1}")
    viewer = DatasetViewer(dataset, arguments.index)
    if arguments.save:
        arguments.save.parent.mkdir(parents=True, exist_ok=True)
        viewer.figure.savefig(arguments.save, dpi=150)
        plt.close(viewer.figure)
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
