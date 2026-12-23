"""USGS National Map imagery tiles (USGSImageryOnly, max zoom 16) around a camera."""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

from ..api.http import Http
from ..config import USGS_IMAGERY_TILES, Settings


def _tile_xy(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    y = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
    return x, y


def imagery_patch(lat: float, lon: float, settings: Settings, half_m: float = 300.0,
                  z: int = 16, http: Http | None = None) -> tuple[np.ndarray, float, tuple[float, float]] | None:
    """Returns (rgb image, metres per pixel, (cx, cy) camera pixel) or None if unavailable."""
    http = http or Http()
    cache = settings.cache_dir / "tiles"
    x, y = _tile_xy(lat, lon, z)
    mpp = 156543.03392 * math.cos(math.radians(lat)) / 2 ** z
    r_tiles = int(math.ceil(half_m / (mpp * 256))) + 1
    tx0, ty0 = int(x) - r_tiles, int(y) - r_tiles
    size = 2 * r_tiles + 1
    mosaic = np.zeros((size * 256, size * 256, 3), np.uint8)
    got = 0
    for i in range(size):
        for j in range(size):
            tx, ty = tx0 + i, ty0 + j
            p = cache / f"{z}_{ty}_{tx}.jpg"
            try:
                if not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    r = http.get(USGS_IMAGERY_TILES.format(z=z, y=ty, x=tx))
                    p.write_bytes(r.content)
                tile = np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB"))
                mosaic[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = tile
                got += 1
            except Exception:  # noqa: BLE001 - leave tile black
                continue
    if got == 0:
        return None
    cx, cy = (x - tx0) * 256, (y - ty0) * 256
    hp = half_m / mpp
    x0, x1 = int(max(0, cx - hp)), int(min(mosaic.shape[1], cx + hp))
    y0, y1 = int(max(0, cy - hp)), int(min(mosaic.shape[0], cy + hp))
    return mosaic[y0:y1, x0:x1], mpp, (cx - x0, cy - y0)
