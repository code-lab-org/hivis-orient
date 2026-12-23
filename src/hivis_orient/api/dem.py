"""USGS 3DEP elevation around a camera, via the public 3DEPElevation ImageServer.

The DEM is requested in the local UTM zone (metres) as a float32 GeoTIFF, decoded with
OpenCV and cached as ``.npz`` under ``data/dem``. No credentials are needed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyproj

from ..config import THREEDEP_EXPORT
from .http import Http

log = logging.getLogger(__name__)

VALID_RANGE_M = (-500.0, 9000.0)   # outside this the service's fill values (+-3.4e38, -9999 ...)
NODATA_RIM_PX = 2                  # pixels next to gaps (coastlines) carry resampling artefacts
# Bump whenever the request or the cleaning changes what a cached grid holds: the version is
# part of the file name and is stored in the file, so grids made by older code (e.g. bilinear
# resampling, no gap rim) are never loaded. v2: nearest-neighbour request + _clean().
CACHE_VERSION = 2


def _clean(z: np.ndarray) -> np.ndarray:
    """NaN for fill values, and for a thin rim around every gap (spurious values at coasts)."""
    from scipy.ndimage import binary_dilation
    z = z.astype(np.float32, copy=True)
    bad = ~np.isfinite(z) | (z < VALID_RANGE_M[0]) | (z > VALID_RANGE_M[1])
    if bad.any():
        bad = binary_dilation(bad, iterations=NODATA_RIM_PX)
    z[bad] = np.nan
    return z


@dataclass
class Dem:
    z: np.ndarray        # (ny, nx) float32 elevation in metres, NaN where missing; row 0 = north
    x0: float            # UTM easting of the left edge of column 0
    y0: float            # UTM northing of the top edge of row 0
    res: float           # pixel size (m)
    epsg: int

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear elevation at UTM coordinates (NaN outside the grid or over gaps)."""
        from scipy.ndimage import map_coordinates
        col = (np.asarray(x) - self.x0) / self.res - 0.5
        row = (self.y0 - np.asarray(y)) / self.res - 0.5
        return map_coordinates(self.z, [row.ravel(), col.ravel()], order=1, mode="constant",
                               cval=np.nan, prefilter=False).reshape(np.shape(x))


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


def to_utm(lat: float, lon: float, epsg: int) -> tuple[float, float]:
    return pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)


def grid_bearing_of_north(lat: float, lon: float, epsg: int) -> float:
    """Grid bearing (deg, clockwise from grid north) of true north at (lat, lon).

    A ray at true azimuth ``a`` has grid bearing ``a + grid_bearing_of_north``.
    """
    t = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
    x0, y0 = t.transform(lon, lat)
    x1, y1 = t.transform(lon, lat + 0.01)
    return float(np.degrees(np.arctan2(x1 - x0, y1 - y0)))


def fetch_dem(lat: float, lon: float, radius_m: float, size: int, cache_dir: Path,
              http: Http | None = None) -> Dem:
    """Square DEM of half-width ``radius_m`` centred on the camera, ``size`` x ``size`` pixels."""
    epsg = utm_epsg(lat, lon)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{lat:.5f}_{lon:.5f}_{int(radius_m)}_{size}_v{CACHE_VERSION}.npz"
    if path.exists():
        # cached grids were cleaned before saving; cleaning again would widen the NaN rim
        d = np.load(path)
        if "version" in d.files and int(d["version"]) == CACHE_VERSION:
            return Dem(d["z"].astype(np.float32, copy=False), float(d["x0"]), float(d["y0"]),
                       float(d["res"]), int(d["epsg"]))
        log.warning("ignoring DEM cache %s from another cache version", path.name)

    import cv2
    x, y = to_utm(lat, lon, epsg)
    bbox = (x - radius_m, y - radius_m, x + radius_m, y + radius_m)
    params = {
        "bbox": ",".join(f"{v:.2f}" for v in bbox), "bboxSR": epsg, "imageSR": epsg,
        "size": f"{size},{size}", "format": "tiff", "pixelType": "F32", "compression": "None",
        "noDataInterpretation": "esriNoDataMatchAny", "interpolation": "RSP_NearestNeighbor",
        "f": "image",
    }
    http = http or Http(default_interval=0.5)
    r = http.get(THREEDEP_EXPORT, params=params, timeout=180)
    level = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # GeoTIFF tags are unknown to OpenCV
    try:
        z = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
    finally:
        cv2.utils.logging.setLogLevel(level)
    if z is None or z.ndim != 2:
        raise RuntimeError(f"3DEP returned an undecodable image ({r.headers.get('content-type')})")
    z = _clean(z)
    res = 2.0 * radius_m / size
    dem = Dem(z, bbox[0], bbox[3], res, epsg)
    np.savez_compressed(path, z=z, x0=dem.x0, y0=dem.y0, res=res, epsg=epsg, version=CACHE_VERSION)
    log.info("3DEP DEM %.0f km at %.0f m cached (%s)", 2 * radius_m / 1000, res, path.name)
    return dem
