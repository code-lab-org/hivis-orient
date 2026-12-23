"""USGS National Map imagery tiles (USGSImageryOnly, max zoom 16) around a camera."""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

from ..api.http import Http
from ..config import USGS_IMAGERY_TILES, Settings

TILE = 256      # tile size in pixels


def _tile_xy(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    y = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
    return x, y


def imagery_patch(lat: float, lon: float, settings: Settings, half_m: float = 300.0,
                  z: int = 16, http: Http | None = None) -> tuple[np.ndarray, float, tuple[float, float]] | None:
    """Returns (rgb image, metres per pixel, (cx, cy) camera pixel) or None if unavailable."""
    http = http or Http(default_interval=0.2 * settings.throttle_scale)
    cache = settings.cache_dir / "tiles"
    x, y = _tile_xy(lat, lon, z)
    mpp = 156543.03392 * math.cos(math.radians(lat)) / 2 ** z
    # crop window in global pixels at this zoom, and the tiles it touches
    cx, cy, hp = x * TILE, y * TILE, half_m / mpp
    x0, x1, y0, y1 = (math.floor(v) for v in (cx - hp, cx + hp, cy - hp, cy + hp))
    patch = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    got = 0
    for tx in range(x0 // TILE, (x1 - 1) // TILE + 1):
        for ty in range(y0 // TILE, (y1 - 1) // TILE + 1):
            p = cache / f"{z}_{ty}_{tx}.jpg"
            try:
                if not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    r = http.get(USGS_IMAGERY_TILES.format(z=z, y=ty, x=tx))
                    p.write_bytes(r.content)
                tile = np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB"))
                # the part of this tile inside the window
                u0, u1 = max(x0, tx * TILE), min(x1, (tx + 1) * TILE)
                v0, v1 = max(y0, ty * TILE), min(y1, (ty + 1) * TILE)
                patch[v0 - y0:v1 - y0, u0 - x0:u1 - x0] = tile[v0 - ty * TILE:v1 - ty * TILE,
                                                               u0 - tx * TILE:u1 - tx * TILE]
                got += 1
            except Exception:  # noqa: BLE001 - leave tile black
                continue
    return (patch, mpp, (cx - x0, cy - y0)) if got else None
