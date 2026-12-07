"""PyTorch dataset loader for synchronized RGB-D robot episodes.

Samples are anchored on a shared 60 Hz timeline.  Observation windows end at
the anchor; action windows begin at the immediately following timeline tick.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml
if __package__:
    from .create_point_cloud import augment_point_cloud, create_point_cloud, load_point_cloud_parameters, prepare_point_cloud
    from .frame_reader import FrameReader
else:
    from create_point_cloud import augment_point_cloud, create_point_cloud, load_point_cloud_parameters, prepare_point_cloud
    from frame_reader import FrameReader


VALID_MODALITY_TYPES = {"RGB", "TS", "SPATIAL", "POINT_CLOUD"}
NORMALIZATION_VERSION = 2


class DatasetConfigurationError(ValueError):
    """Raised when the data-loader YAML or synchronized data is invalid."""


@dataclass(frozen=True)
class ModalitySpec:
    name: str
    modality_type: str
    dss: int
    horizon: int


@dataclass(frozen=True)
class LoaderConfig:
    root: Path
    split_seed: int
    train_ratio: float
    obs_padding: bool
    act_padding: bool
    observations: dict[str, ModalitySpec]
    actions: dict[str, ModalitySpec]
    normalization_path: Path


@dataclass(frozen=True)
class Episode:
    name: str
    directory: Path
    timeline: dict[str, np.ndarray]
    metadata: dict[str, Any]

    @property
    def length(self) -> int:
        return int(self.timeline["simulation_timestamps"].shape[0])


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DatasetConfigurationError(f"{name} must be a mapping")
    return value


def _parse_modalities(section: Any, horizon_key: str, section_name: str) -> dict[str, ModalitySpec]:
    section_mapping = _require_mapping(section, section_name)
    parsed: dict[str, ModalitySpec] = {}
    for name, raw_specification in section_mapping.items():
        specification = _require_mapping(raw_specification, f"{section_name}.{name}")
        modality_type = str(specification.get("type", "")).upper()
        if modality_type == "DEPTH":
            raise DatasetConfigurationError('DEPTH is not a supported modality; depth is decoded internally for point clouds')
        if modality_type not in VALID_MODALITY_TYPES:
            raise DatasetConfigurationError(
                f"{section_name}.{name}.type must be one of {sorted(VALID_MODALITY_TYPES)}"
            )
        try:
            dss = int(specification["dss"])
            horizon = int(specification[horizon_key])
        except (KeyError, TypeError, ValueError) as error:
            raise DatasetConfigurationError(
                f"{section_name}.{name} requires integer dss and {horizon_key}"
            ) from error
        if dss < 1 or horizon < 1:
            raise DatasetConfigurationError(
                f"{section_name}.{name} dss and {horizon_key} must be positive"
            )
        parsed[str(name)] = ModalitySpec(str(name), modality_type, dss, horizon)
    if not parsed:
        raise DatasetConfigurationError(f"{section_name} cannot be empty")
    return parsed


def load_config(config_path: str | Path) -> LoaderConfig:
    """Load and validate a data-loader configuration file."""
    path = Path(config_path).expanduser().resolve()
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw_config = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as error:
        raise DatasetConfigurationError(f"cannot read {path}: {error}") from error
    config = _require_mapping(raw_config, "configuration")

    try:
        root = Path(config["synchronized_root"])
    except KeyError as error:
        raise DatasetConfigurationError("synchronized_root is required") from error
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    try:
        split_seed = int(config.get("split_seed", 42))
        train_ratio = float(config.get("train_ratio", 0.8))
    except (TypeError, ValueError) as error:
        raise DatasetConfigurationError("split_seed must be an integer and train_ratio a number") from error
    if not 0.0 < train_ratio <= 1.0:
        raise DatasetConfigurationError("train_ratio must be in the interval (0, 1]")

    normalization_raw = config.get("normalization_path", "normalization.npz")
    normalization_path = Path(str(normalization_raw))
    if not normalization_path.is_absolute():
        normalization_path = (root / normalization_path).resolve()
    return LoaderConfig(
        root=root,
        split_seed=split_seed,
        train_ratio=train_ratio,
        obs_padding=bool(config.get("obs_padding", True)),
        act_padding=bool(config.get("act_padding", True)),
        observations=_parse_modalities(config.get("obs"), "obs_horizon", "obs"),
        actions=_parse_modalities(config.get("actions"), "action_horizon", "actions"),
        normalization_path=normalization_path,
    )


def discover_episode_splits(config: LoaderConfig) -> dict[str, tuple[str, ...]]:
    """Discover synchronized episodes and partition them deterministically."""
    if not config.root.is_dir():
        raise DatasetConfigurationError(f"synchronized_root does not exist: {config.root}")
    episode_names = sorted(
        directory.name
        for directory in config.root.iterdir()
        if directory.is_dir()
        and (directory / "timeline.npz").is_file()
        and (directory / "metadata.json").is_file()
    )
    if not episode_names:
        raise DatasetConfigurationError("no complete synchronized episodes were found")
    shuffled = np.asarray(episode_names, dtype=object)[
        np.random.default_rng(config.split_seed).permutation(len(episode_names))
    ]
    if config.train_ratio == 1.0:
        return {
            "train": tuple(str(name) for name in shuffled),
            "validation": (),
        }
    if len(shuffled) < 2:
        raise DatasetConfigurationError(
            "at least two synchronized episodes are required when train_ratio is below 1"
        )
    train_count = int(np.floor(config.train_ratio * len(shuffled)))
    train_count = min(max(train_count, 1), len(shuffled) - 1)
    return {
        "train": tuple(str(name) for name in shuffled[:train_count]),
        "validation": tuple(str(name) for name in shuffled[train_count:]),
    }


def _load_synchronized_episode(directory: Path) -> Episode:
    timeline_path = directory / "timeline.npz"
    if not timeline_path.is_file() or not (directory / "metadata.json").is_file():
        raise DatasetConfigurationError(f"{directory} is not a synchronized episode")
    try:
        with np.load(timeline_path, allow_pickle=False) as archive:
            timeline = {key: np.asarray(archive[key]) for key in archive.files}
        metadata = json.loads((directory / "metadata.json").read_text())
        if metadata.get('format_version') == 3:
            if metadata.get('timeline_fps') != 60.0:
                raise ValueError('invalid state-only timeline rate')
        else:
            if metadata["format_version"] != 2 or metadata.get('gop_size') != 2 or metadata["inverse_depth"] is not False:
                raise ValueError("unsupported synchronized video format; resynchronize the raw episode with GOP 2")
            if not isinstance(metadata.get('camera_fps'), (int, float)) or not np.isfinite(metadata['camera_fps']) or metadata['camera_fps'] <= 0:
                raise ValueError('invalid camera frame rate')
            if not isinstance(metadata["height"], int) or not isinstance(metadata["width"], int) or metadata["height"] < 1 or metadata["width"] < 1:
                raise ValueError("invalid camera dimensions")
            zrange = np.asarray(metadata["depth_range"], dtype=float)
            if zrange.shape != (2,) or not np.isfinite(zrange).all() or zrange[0] >= zrange[1]:
                raise ValueError("invalid depth range")
            expected_start = 0
            for chunk in metadata["chunks"]:
                if chunk["start"] != expected_start or not isinstance(chunk["count"], int) or chunk["count"] < 1:
                    raise ValueError("invalid chunk boundaries")
                for kind in ("rgb", "depth"):
                    name = chunk[kind]
                    if Path(name).name != name or not (directory / name).is_file():
                        raise ValueError(f"missing or invalid {kind} chunk: {name}")
                expected_start += chunk["count"]
            if expected_start != metadata["camera_frame_count"] or expected_start < 1:
                raise ValueError("chunk frame counts do not match metadata")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DatasetConfigurationError(f"cannot load synchronized episode {directory}: {error}") from error

    required_timeline = {"simulation_timestamps"}
    if metadata['format_version'] == 2:
        required_timeline.update({"camera_frame_indices", "camera_simulation_timestamps"})
    missing = required_timeline.difference(timeline)
    if missing:
        raise DatasetConfigurationError(f"{directory}/timeline.npz is missing {sorted(missing)}")
    timestamps = np.asarray(timeline["simulation_timestamps"], dtype=np.float64)
    if timestamps.ndim != 1 or timestamps.size == 0 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0.0):
        raise DatasetConfigurationError(f"{directory} has invalid timeline timestamps")
    if metadata['format_version'] == 2:
        frame_indices = np.asarray(timeline["camera_frame_indices"], dtype=np.int64)
        if frame_indices.shape != timestamps.shape or np.any(frame_indices < 0) or np.any(frame_indices >= metadata["camera_frame_count"]):
            raise DatasetConfigurationError(f"{directory} has invalid camera frame indices")
        if np.asarray(timeline["camera_simulation_timestamps"]).shape != (metadata["camera_frame_count"],):
            raise DatasetConfigurationError(f"{directory} has invalid camera timestamps")
    for name, values in timeline.items():
        if name in required_timeline:
            continue
        if np.asarray(values).shape[0] != timestamps.size:
            raise DatasetConfigurationError(f"{directory} modality {name} is not timeline-aligned")
    return Episode(directory.name, directory, timeline, metadata)


def _modality_specs(config: LoaderConfig) -> dict[str, ModalitySpec]:
    combined: dict[str, ModalitySpec] = {}
    for specification in (*config.observations.values(), *config.actions.values()):
        if specification.modality_type == 'POINT_CLOUD':
            continue  # RGB is scaled and XYZ stays in meters; no fitted normalizer.
        existing = combined.get(specification.name)
        if existing is not None and existing.modality_type != specification.modality_type:
            raise DatasetConfigurationError(
                f"modality {specification.name} is assigned conflicting types"
            )
        combined[specification.name] = specification
    return combined


def _validate_episode_modalities(episode: Episode, specifications: Mapping[str, ModalitySpec]) -> None:
    for name, specification in specifications.items():
        if specification.modality_type == "RGB":
            continue
        if name not in episode.timeline:
            raise DatasetConfigurationError(f"episode {episode.name} is missing modality {name}")
        values = np.asarray(episode.timeline[name])
        if values.ndim not in {1, 2} or not np.isfinite(values).all():
            raise DatasetConfigurationError(f"episode {episode.name} has invalid modality {name}")
        if specification.modality_type == "SPATIAL":
            if values.shape[1] != 7:
                raise DatasetConfigurationError(f"SPATIAL modality {name} must have shape [N, 7]")
            norms = np.linalg.norm(values[:, 3:], axis=1)
            if np.any(norms < 1e-8):
                raise DatasetConfigurationError(f"SPATIAL modality {name} has a zero quaternion")


def _safe_span(minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    span = maximum - minimum
    return np.where(np.abs(span) < 1e-8, 1.0, span)


class MinMaxNormalizer:
    """Serializable min/max normalizer fit only from training episodes."""

    def __init__(
        self,
        statistics: dict[str, tuple[np.ndarray, np.ndarray]],
        training_episode_names: tuple[str, ...] | None = None,
    ) -> None:
        self.statistics = statistics
        self.training_episode_names = training_episode_names

    @classmethod
    def fit(cls, episodes: list[Episode], specifications: Mapping[str, ModalitySpec]) -> "MinMaxNormalizer":
        statistics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, specification in specifications.items():
            if specification.modality_type == "RGB":
                statistics[name] = (np.asarray(0.0, dtype=np.float32), np.asarray(255.0, dtype=np.float32))
                continue
            if specification.modality_type == "SPATIAL":
                values = np.concatenate([episode.timeline[name][:, :3] for episode in episodes], axis=0)
            else:
                values = np.concatenate([episode.timeline[name] for episode in episodes], axis=0)
            statistics[name] = (
                np.asarray(np.min(values, axis=0), dtype=np.float32),
                np.asarray(np.max(values, axis=0), dtype=np.float32),
            )
        return cls(statistics, tuple(episode.name for episode in episodes))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata: dict[str, Any] = {
            "version": NORMALIZATION_VERSION,
            "modalities": {},
            "training_episode_names": self.training_episode_names,
        }
        arrays: dict[str, np.ndarray] = {}
        for index, (name, (minimum, maximum)) in enumerate(sorted(self.statistics.items())):
            prefix = f"stat_{index}"
            metadata["modalities"][name] = prefix
            arrays[f"{prefix}_minimum"] = minimum
            arrays[f"{prefix}_maximum"] = maximum
        arrays["metadata_json"] = np.asarray(json.dumps(metadata))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path, specifications: Mapping[str, ModalitySpec]) -> "MinMaxNormalizer":
        try:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata_json"].item()))
                if metadata.get("version") != NORMALIZATION_VERSION:
                    raise DatasetConfigurationError(f"unsupported normalization file: {path}")
                statistics = {}
                for name in specifications:
                    prefix = metadata["modalities"][name]
                    statistics[name] = (
                        np.asarray(archive[f"{prefix}_minimum"], dtype=np.float32),
                        np.asarray(archive[f"{prefix}_maximum"], dtype=np.float32),
                    )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise DatasetConfigurationError(f"cannot load normalization file {path}: {error}") from error
        training_episode_names = metadata.get("training_episode_names")
        if training_episode_names is not None:
            training_episode_names = tuple(str(name) for name in training_episode_names)
        return cls(statistics, training_episode_names)

    def normalize(self, name: str, modality_type: str, values: np.ndarray) -> np.ndarray:
        minimum, maximum = self.statistics[name]
        if modality_type == "SPATIAL":
            result = values.astype(np.float32, copy=True)
            result[..., :3] = (result[..., :3] - minimum) / _safe_span(minimum, maximum)
            quaternion = result[..., 3:]
            result[..., 3:] = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
            return result
        return ((values.astype(np.float32) - minimum) / _safe_span(minimum, maximum)).astype(np.float32)

    def denormalize(self, name: str, modality_type: str, values: np.ndarray) -> np.ndarray:
        """Map normalized values back to their recorded units for inspection."""
        minimum, maximum = self.statistics[name]
        if modality_type == "SPATIAL":
            result = values.astype(np.float32, copy=True)
            result[..., :3] = result[..., :3] * _safe_span(minimum, maximum) + minimum
            return result
        return (values.astype(np.float32) * _safe_span(minimum, maximum) + minimum).astype(np.float32)


class SynchronizedEpisodeDataset(Dataset[dict[str, Any]]):
    """Dataset yielding normalized observation/action windows from synchronized episodes."""

    def __init__(self, config_path: str | Path, split: str = "train",
                 point_cloud_parameters: str | Path | None = None,
                 augment_point_clouds: bool = True, rgb_cache_bytes: int = 128 * 1024**2,
                 depth_cache_bytes: int = 128 * 1024**2) -> None:
        self.config = load_config(config_path)
        self.point_cloud_parameters = None
        self.camera_calibrations = {}
        self._point_cloud_projection = {}
        for name, spec in self.config.observations.items():
            if (name == 'point_cloud') != (spec.modality_type == 'POINT_CLOUD'):
                raise DatasetConfigurationError('point-cloud observations must use key point_cloud and type POINT_CLOUD')
        if any(spec.modality_type == 'POINT_CLOUD' for spec in self.config.observations.values()):
            params_path = Path(point_cloud_parameters) if point_cloud_parameters else Path(__file__).with_name('point_cloud_parameters.yaml')
            self.point_cloud_parameters = load_point_cloud_parameters(params_path)
        if any(spec.modality_type == 'POINT_CLOUD' for spec in self.config.actions.values()):
            raise DatasetConfigurationError('point clouds are only supported as observations')
        self.episode_splits = discover_episode_splits(self.config)
        if split not in self.episode_splits:
            raise DatasetConfigurationError(f"unknown split {split!r}")
        self.split = split
        self.augment_point_clouds = split == 'train' and augment_point_clouds
        self._specifications = _modality_specs(self.config)
        self.frame_reader = FrameReader(rgb_cache_bytes, depth_cache_bytes)
        self._batch_frames = None
        self.episodes = self._load_split(split)
        train_episodes = self.episodes if split == "train" else self._load_split("train")
        if self.point_cloud_parameters is not None:
            for episode in train_episodes + self.episodes:
                path = episode.directory / 'camera_calibration.json'
                try:
                    calibration = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError) as error:
                    raise DatasetConfigurationError(f'{episode.name}: point cloud requires recorded fixed-camera calibration: {path}') from error
                if calibration.get('camera_name') != 'top_down_camera':
                    raise DatasetConfigurationError(f'{episode.name}: expected fixed top_down_camera calibration')
                self.camera_calibrations[episode.name] = calibration
                try:
                    self._point_cloud_projection[episode.name] = prepare_point_cloud(calibration)
                except (ValueError, KeyError) as error:
                    raise DatasetConfigurationError(f'{episode.name}: {error}') from error
        expected_training_episode_names = tuple(episode.name for episode in train_episodes)
        if self.config.normalization_path.is_file():
            with np.load(self.config.normalization_path, allow_pickle=False) as archive:
                stored_metadata = json.loads(str(archive['metadata_json'].item()))
                stored_modalities = stored_metadata['modalities']
            if stored_metadata.get('version') != NORMALIZATION_VERSION or not set(self._specifications).issubset(stored_modalities):
                self.normalizer = MinMaxNormalizer.fit(train_episodes, self._specifications)
                self.normalizer.save(self.config.normalization_path)
                loaded_normalizer = self.normalizer
            else:
                loaded_normalizer = MinMaxNormalizer.load(self.config.normalization_path, self._specifications)
            if loaded_normalizer.training_episode_names == expected_training_episode_names:
                self.normalizer = loaded_normalizer
            else:
                self.normalizer = MinMaxNormalizer.fit(train_episodes, self._specifications)
                self.normalizer.save(self.config.normalization_path)
        else:
            self.normalizer = MinMaxNormalizer.fit(train_episodes, self._specifications)
            self.normalizer.save(self.config.normalization_path)
        self._anchors = self._build_anchor_index()
        if not self._anchors:
            raise DatasetConfigurationError(f"split {split} has no valid sample anchors")

    def _load_split(self, split: str) -> list[Episode]:
        episodes: list[Episode] = []
        for episode_name in self.episode_splits[split]:
            episode = _load_synchronized_episode(self.config.root / episode_name)
            if episode.metadata["format_version"] == 3 and any(spec.modality_type in ("RGB", "DEPTH", "POINT_CLOUD") for spec in self.config.observations.values()):
                raise DatasetConfigurationError(f"episode {episode.name} has no camera data")
            _validate_episode_modalities(episode, self._specifications)
            episodes.append(episode)
        return episodes

    def _anchor_is_valid(self, episode: Episode, anchor: int) -> bool:
        for specification in self.config.observations.values():
            first_index = anchor - (specification.horizon - 1) * specification.dss
            if first_index < 0 and not self.config.obs_padding:
                return False
        for specification in self.config.actions.values():
            last_index = anchor + 1 + (specification.horizon - 1) * specification.dss
            if last_index >= episode.length and not self.config.act_padding:
                return False
        return True

    def _build_anchor_index(self) -> list[tuple[int, int]]:
        return [
            (episode_index, anchor)
            for episode_index, episode in enumerate(self.episodes)
            for anchor in range(episode.length)
            if self._anchor_is_valid(episode, anchor)
        ]

    def __len__(self) -> int:
        return len(self._anchors)

    def _camera_frames(self, episode: Episode, indices: np.ndarray, kind: str) -> np.ndarray:
        try:
            if self._batch_frames is not None:
                return np.stack([self._batch_frames[(episode.directory, kind, int(index))] for index in indices])
            return self.frame_reader.frames(episode, indices, kind)
        except ValueError as exc:
            raise DatasetConfigurationError(str(exc)) from exc

    def prefetch_batch(self, indices):
        """Group requested video frames by episode and stream before sampling."""
        requested = {}
        for index in indices:
            episode_index, anchor = self._anchors[index]
            episode = self.episodes[episode_index]
            for spec in self.config.observations.values():
                if spec.modality_type not in ('RGB', 'POINT_CLOUD'):
                    continue
                obs_indices = self._observation_indices(anchor, spec, episode.length)
                frames = episode.timeline['camera_frame_indices'][obs_indices]
                for kind in (('rgb', 'depth') if spec.modality_type == 'POINT_CLOUD' else ('rgb',)):
                    requested.setdefault((episode_index, kind), set()).update(map(int, frames))
        batch = {}
        for (episode_index, kind), indices_for_stream in requested.items():
            episode = self.episodes[episode_index]
            ordered = sorted(indices_for_stream)
            values = self.frame_reader.frames(episode, ordered, kind)
            for index, value in zip(ordered, values):
                batch[(episode.directory, kind, index)] = value
        self._batch_frames = batch

    def __getitems__(self, indices):
        try:
            self.prefetch_batch(indices)
            return [self[index] for index in indices]
        finally:
            self._batch_frames = None

    def _values_at(self, episode: Episode, specification: ModalitySpec, indices: np.ndarray) -> np.ndarray:
        if specification.modality_type == 'POINT_CLOUD':
            frame_indices = episode.timeline['camera_frame_indices'][indices]
            try:
                rgb = self._camera_frames(episode, frame_indices, 'rgb')
                depth = self._camera_frames(episode, frame_indices, 'depth')
                started = time.perf_counter()
                clouds = np.stack([create_point_cloud(color, distance, self.camera_calibrations[episode.name],
                                                      self.point_cloud_parameters, seed=int(frame_index),
                                                      depth_range=episode.metadata['depth_range'],
                                                      prepared=self._point_cloud_projection[episode.name])
                                   for color, distance, frame_index in zip(rgb, depth, frame_indices)])
                self.frame_reader.metrics['point_cloud_seconds'] += time.perf_counter() - started
                return augment_point_cloud(clouds, self.point_cloud_parameters) if self.augment_point_clouds else clouds
            except (ValueError, KeyError) as error:
                raise DatasetConfigurationError(f'{episode.name}: {error}') from error
        if specification.modality_type == "RGB":
            frame_indices = episode.timeline["camera_frame_indices"][indices]
            values = self._camera_frames(episode, frame_indices, 'rgb')
        else:
            values = episode.timeline[specification.name][indices]
            if values.ndim == 1:
                values = values[:, np.newaxis]
        normalized = self.normalizer.normalize(specification.name, specification.modality_type, values)
        if specification.modality_type == "RGB":
            return np.transpose(normalized, (0, 3, 1, 2))
        return normalized

    @staticmethod
    def _observation_indices(anchor: int, specification: ModalitySpec, episode_length: int) -> np.ndarray:
        indices = anchor - np.arange(specification.horizon - 1, -1, -1) * specification.dss
        return np.clip(indices, 0, episode_length - 1)

    @staticmethod
    def _action_indices(anchor: int, specification: ModalitySpec, episode_length: int) -> np.ndarray:
        indices = anchor + 1 + np.arange(specification.horizon) * specification.dss
        return np.clip(indices, 0, episode_length - 1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_index, anchor = self._anchors[index]
        episode = self.episodes[episode_index]
        observations = {
            name: torch.from_numpy(
                self._values_at(
                    episode,
                    specification,
                    self._observation_indices(anchor, specification, episode.length),
                )
            )
            for name, specification in self.config.observations.items()
        }
        actions = {
            name: torch.from_numpy(
                self._values_at(
                    episode,
                    specification,
                    self._action_indices(anchor, specification, episode.length),
                )
            )
            for name, specification in self.config.actions.items()
        }
        return {
            "obs": observations,
            "actions": actions,
            "episode": episode.name,
            "anchor_index": anchor,
        }


def make_dataloader(
    config_path: str | Path,
    split: str = "train",
    *,
    batch_size: int = 1,
    shuffle: bool | None = None,
    num_workers: int = 0,
    point_cloud_parameters: str | Path | None = None,
    augment_point_clouds: bool = True,
    **kwargs: Any,
) -> DataLoader:
    """Create a standard PyTorch ``DataLoader`` for a configured split."""
    dataset = SynchronizedEpisodeDataset(config_path, split=split, point_cloud_parameters=point_cloud_parameters,
                                         augment_point_clouds=augment_point_clouds)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train" if shuffle is None else shuffle),
        num_workers=num_workers,
        **kwargs,
    )
