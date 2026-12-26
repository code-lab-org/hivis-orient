"""Sharp aerial photos and lidar relief around a camera, one image per camera, cached on disk.

The National Map's cached tiles stop at zoom 16 (about 2 m per pixel). The image services behind
them have the original photos: NAIP (0.6 m or finer, not in Alaska or Hawaii), and "NAIP Plus",
which covers more but is several times slower. Both take seconds per request, so one image is
fetched for the whole neighbourhood instead of many tiles.
"""
from __future__ import annotations

import io
import json
import logging
import math
import threading
from pathlib import Path

import numpy as np

from ..config import AERIAL_SERVICES, THREEDEP_EXPORT, Settings
from .http import Http

log = logging.getLogger(__name__)

HALF_M = 400.0                # from the camera to the edge of the image
SIZE_PX = 2000                # 0.4 m per pixel
KINDS = ("photo", "relief")
BLANK_SHARE = 0.3             # more pure black or white than this: no coverage
_R = 6378137.0
_locks: dict[Path, threading.Lock] = {}
_guard = threading.Lock()


def _box(lat: float, lon: float) -> tuple[float, float, float, float]:
    """Web Mercator (x0, y0, x1, y1) of the square around the camera."""
    k = HALF_M / math.cos(math.radians(lat))
    x, y = _R * math.radians(lon), _R * math.asinh(math.tan(math.radians(lat)))
    return x - k, y - k, x + k, y + k


def bounds(lat: float, lon: float) -> list[list[float]]:
    """[[south, west], [north, east]] of the images."""
    x0, y0, x1, y1 = _box(lat, lon)
    ll = lambda x, y: [round(math.degrees(math.atan(math.sinh(y / _R))), 7), round(math.degrees(x / _R), 7)]   # noqa: E731
    return [ll(x0, y0), ll(x1, y1)]


def _blank(data: bytes) -> bool:
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return float(((a == 0).all(axis=2) | (a == 255).all(axis=2)).mean()) > BLANK_SHARE


def fetch(kind: str, lat: float, lon: float, settings: Settings, http: Http | None = None) -> Path | None:
    """The cached JPEG of ``kind`` around the camera, downloaded if need be; None if there is none."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    path = settings.cache_dir / "aerial" / f"{kind}_{lat:.5f}_{lon:.5f}_{HALF_M:.0f}_{SIZE_PX}.jpg"
    with _guard:
        lock = _locks.setdefault(path, threading.Lock())
    with lock:                                                   # one download per image
        if path.exists():
            return path
        http = http or Http(default_interval=0.2 * settings.throttle_scale)
        params = {"bbox": ",".join(f"{v:.1f}" for v in _box(lat, lon)), "bboxSR": 3857, "imageSR": 3857,
                  "size": f"{SIZE_PX},{SIZE_PX}", "format": "jpg", "f": "image"}
        if kind == "relief":
            params["renderingRule"] = json.dumps({"rasterFunction": "Hillshade Multidirectional"})
        for url in AERIAL_SERVICES if kind == "photo" else (THREEDEP_EXPORT,):
            try:
                data = http.get(url, params=params, timeout=90).content
                if _blank(data):
                    continue
            except Exception as e:  # noqa: BLE001 - try the next service
                log.warning("no %s image from %s: %s", kind, url.split("/services/")[-1], e)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            return path
    return None
