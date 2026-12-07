"""RGB video and losslessly stored HueCodec depth frames."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import huecodec
import numpy as np

DEPTH_RANGE = (0.05, 3.0)
CAMERA_FPS = 30


def encode_depth(depth: np.ndarray, zrange: tuple[float, float] = DEPTH_RANGE) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    depth = np.nan_to_num(depth, nan=zrange[1], posinf=zrange[1], neginf=zrange[0])
    return huecodec.depth2rgb(np.clip(depth, *zrange), zrange=zrange, inv_depth=False)


def decode_depth(rgb: np.ndarray, zrange: tuple[float, float] = DEPTH_RANGE) -> np.ndarray:
    return np.asarray(huecodec.rgb2depth(rgb, zrange=zrange, inv_depth=False), dtype=np.float32)


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, *, lossless: bool, gop_size: int | None = None) -> None:
        self.container = av.open(str(path), mode="w")
        options = {"crf": "0" if lossless else "23", "preset": "medium"}
        if gop_size is not None:
            if gop_size < 1:
                raise ValueError('gop_size must be positive')
            options['x264-params'] = f'keyint={gop_size}:min-keyint={gop_size}:scenecut=0:open-gop=0:bframes=0'
        self.stream = self.container.add_stream(
            "libx264rgb" if lossless else "libx264", rate=CAMERA_FPS,
            options=options,
        )
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "rgb24" if lossless else "yuv420p"
        self.stream.codec_context.max_b_frames = 0
        self.stream.time_base = Fraction(1, CAMERA_FPS)
        self.count = 0
        self.closed = False

    def write(self, pixels: np.ndarray) -> None:
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (self.stream.height, self.stream.width, 3):
            raise ValueError("video frame must be uint8 [height, width, 3]")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
        frame.pts = self.count
        frame.time_base = Fraction(1, CAMERA_FPS)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


def read_video(path: Path):
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")
