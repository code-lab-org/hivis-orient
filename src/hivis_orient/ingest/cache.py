"""Local image store and frame loading."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from ..parallel import pmap


def image_path(settings: Settings, variant: str, cam_id: str, filename: str) -> Path:
    return settings.image_dir / variant / cam_id / filename


def read_rgb(path: Path | str, width: int | None = None) -> np.ndarray | None:
    """Read a JPEG as RGB uint8 (unicode-safe on Windows), optionally resized to `width`."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if width and img.shape[1] != width:
        h = int(round(img.shape[0] * width / img.shape[1]))
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    return img


def read_frames(paths: list[str], width: int, workers: int | None = None) -> list[np.ndarray | None]:
    """The images at ``width`` pixels, read in parallel; None for those that cannot be read."""
    return pmap(lambda p: read_rgb(p, width), paths, workers)


def native_size(path: Path | str) -> tuple[int, int] | None:
    """(width, height) of an image file, None if it cannot be read."""
    img = read_rgb(path)
    return None if img is None else (img.shape[1], img.shape[0])


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# linear luminance contribution of each uint8 value, per channel (R, G, B)
_LUM_TABLES = [c * srgb_to_linear(np.arange(256)) for c in (0.2126, 0.7152, 0.0722)]


def luminance_linear(rgb: np.ndarray) -> np.ndarray:
    """Linear-light luminance of a uint8 RGB image (float32)."""
    r, g, b = _LUM_TABLES
    return r[rgb[..., 0]] + g[rgb[..., 1]] + b[rgb[..., 2]]


def min_channel(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel minimum over the 3 channels; ~10x faster than ``rgb.min(axis=-1)``."""
    return np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
