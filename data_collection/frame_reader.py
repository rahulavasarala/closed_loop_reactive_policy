"""Bounded, per-process random-access RGB and depth frame reader."""
from collections import OrderedDict, defaultdict
from fractions import Fraction
import os
import time
import math

import av
import numpy as np

if __package__:
    from .video_io import decode_depth
else:
    from video_io import decode_depth


class FrameReader:
    def __init__(self, rgb_cache_bytes=128 * 1024**2, depth_cache_bytes=128 * 1024**2):
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (rgb_cache_bytes, depth_cache_bytes)):
            raise ValueError('frame cache budgets must be nonnegative integers')
        self.budgets = {'rgb': rgb_cache_bytes, 'depth': depth_cache_bytes}
        self._reset()

    def _reset(self):
        self.pid = os.getpid()
        self.caches = {'rgb': OrderedDict(), 'depth': OrderedDict()}
        self.sizes = {'rgb': 0, 'depth': 0}
        self.metrics = {'frame_hits': 0, 'frame_misses': 0, 'decode_seconds': 0.0,
                        'rgb_hits': 0, 'rgb_misses': 0, 'depth_hits': 0, 'depth_misses': 0,
                        'point_cloud_seconds': 0.0}

    def __getstate__(self):
        return {'budgets': self.budgets}

    def __setstate__(self, state):
        self.budgets = state['budgets']
        self._reset()

    def ensure_process(self):
        if os.getpid() != self.pid:
            self._reset()

    def _put(self, kind, key, value):
        cache = self.caches[kind]
        previous = cache.pop(key, None)
        if previous is not None:
            self.sizes[kind] -= previous.nbytes
        if value.nbytes > self.budgets[kind]:
            return
        cache[key] = value
        self.sizes[kind] += value.nbytes
        while self.sizes[kind] > self.budgets[kind]:
            _, old = cache.popitem(last=False)
            self.sizes[kind] -= old.nbytes

    def frames(self, episode, indices, kind):
        self.ensure_process()
        indices = np.asarray(indices, dtype=np.int64)
        if kind not in self.caches or indices.ndim != 1 or not len(indices) or np.any(indices < 0) or np.any(indices >= episode.metadata['camera_frame_count']):
            raise ValueError('invalid camera frame request')
        chunks = episode.metadata['chunks']
        starts = np.asarray([chunk['start'] for chunk in chunks])
        missing = defaultdict(set)
        found = {}
        cache = self.caches[kind]
        for index in np.unique(indices):
            index = int(index)
            key = (episode.directory, index)
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                self.metrics['frame_hits'] += 1
                self.metrics[f'{kind}_hits'] += 1
                found[index] = cached
            else:
                self.metrics['frame_misses'] += 1
                self.metrics[f'{kind}_misses'] += 1
                chunk_index = int(np.searchsorted(starts, index, side='right') - 1)
                missing[chunk_index].add(index)
        for chunk_index, targets in missing.items():
            chunk = chunks[chunk_index]
            path = episode.directory / chunk[kind]
            groups = defaultdict(set)
            for index in targets:
                local = index - chunk['start']
                groups[(local // 2) * 2].add(local)
            started = time.perf_counter()
            try:
                with av.open(str(path), mode='r') as container:
                    stream = container.streams.video[0]
                    if stream.codec_context.name != 'h264' or stream.width != episode.metadata['width'] or stream.height != episode.metadata['height'] or stream.average_rate is None or not math.isclose(float(stream.average_rate), float(episode.metadata['camera_fps']), rel_tol=1e-6):
                        raise ValueError('invalid camera stream codec, dimensions, or frame rate')
                    base = Fraction(stream.time_base)
                    rate = Fraction(str(episode.metadata['camera_fps']))
                    start_pts = stream.start_time or 0
                    for gop, wanted in sorted(groups.items()):
                        remaining = set(wanted)
                        seek_pts = start_pts + int(Fraction(gop, 1) / rate / base)
                        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                        first = True
                        for frame in container.decode(stream):
                            if frame.pts is None:
                                raise ValueError('camera frame has no timestamp')
                            frame_base = Fraction(frame.time_base or stream.time_base)
                            position = (Fraction(frame.pts, 1) * frame_base - start_pts * base) * rate
                            local = round(position)
                            if abs(float(position - local)) > 1e-6:
                                raise ValueError('camera frame timestamp is not frame-aligned')
                            if first:
                                if local != gop or not frame.key_frame:
                                    raise ValueError('camera video does not satisfy the GOP-2 keyframe contract')
                                first = False
                            if local > max(wanted):
                                break
                            if local not in remaining:
                                continue
                            pixels = frame.to_ndarray(format='rgb24')
                            if pixels.shape != (episode.metadata['height'], episode.metadata['width'], 3):
                                raise ValueError('invalid camera frame dimensions')
                            value = np.ascontiguousarray(pixels if kind == 'rgb' else decode_depth(pixels, tuple(episode.metadata['depth_range'])))
                            index = chunk['start'] + local
                            found[index] = value
                            self._put(kind, (episode.directory, index), value)
                            remaining.remove(local)
                            if not remaining:
                                break
            except Exception as exc:
                raise ValueError(f'cannot decode {kind} frames from {path}: {exc}') from exc
            finally:
                self.metrics['decode_seconds'] += time.perf_counter() - started
        if any(int(i) not in found for i in indices):
            raise ValueError(f'camera stream is missing requested {kind} frames')
        return np.stack([found[int(i)] for i in indices])
