"""Terrain horizon (elevation angle of the skyline vs true azimuth) seen from a point.

Rays are marched through a fine near-field DEM and a coarse far-field DEM; the horizon is
the maximum apparent elevation angle along each ray, with earth curvature and standard
atmospheric refraction (k = 0.13) applied.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
REFRACTION_K = 0.13
SEA_LEVEL_M = 2.0


@dataclass
class Horizon:
    az: np.ndarray       # true azimuth (deg), uniform step starting at 0
    el: np.ndarray       # horizon elevation angle (deg); NaN where no terrain was found
    dist: np.ndarray     # distance (m) to the horizon-forming terrain
    step: float

    def at(self, az_deg: np.ndarray) -> np.ndarray:
        """Nearest-sample lookup (az may be any real number; NaN in -> NaN out)."""
        az = np.asarray(az_deg, dtype=float)
        ok = np.isfinite(az)
        i = np.rint(np.where(ok, az, 0.0) / self.step).astype(int) % len(self.az)
        return np.where(ok, self.el[i], np.nan)

    def relief(self, width_deg: float) -> np.ndarray:
        """Max-min horizon elevation in a window of ``width_deg`` centred on each azimuth."""
        n = len(self.az)
        k = max(1, int(round(width_deg / self.step / 2)))
        el = np.nan_to_num(self.el, nan=np.nanmin(self.el) if np.isfinite(self.el).any() else 0.0)
        ext = np.concatenate([el[-k:], el, el[:k]])
        from numpy.lib.stride_tricks import sliding_window_view
        win = sliding_window_view(ext, 2 * k + 1)[:n]
        return win.max(axis=1) - win.min(axis=1)


def horizon_profile(dems: list, x: float, y: float, z0: float, north_grid_bearing: float,
                    min_dist: float = 200.0, step: float = 0.1) -> Horizon:
    """Horizon from UTM point (x, y) at height z0 (m).

    ``dems`` are :class:`~hivis_orient.api.dem.Dem` objects ordered fine -> coarse; each is
    used out to 95% of its half-width (and beyond the previous one's reach).
    """
    az = np.arange(0.0, 360.0, step)
    gb = np.radians(az + north_grid_bearing)
    s, c = np.sin(gb)[:, None], np.cos(gb)[:, None]
    best = np.full(len(az), -np.inf)
    dist = np.full(len(az), np.nan)
    gap = np.zeros(len(az), bool)      # ray crosses DEM gaps or reaches sea level (open water)
    start = min_dist
    for dem in dems:
        reach = 0.95 * dem.z.shape[0] * dem.res / 2.0
        if reach <= start:
            continue
        d = np.arange(start, reach, dem.res)[None, :]
        z = dem.sample(x + d * s, y + d * c)
        gap |= ~np.isfinite(z).all(axis=1)
        edge = z[:, -1]
        gap |= np.isfinite(edge) & (edge <= SEA_LEVEL_M)   # ocean stored as ~0 m: horizon lies beyond
        drop = d ** 2 * (1.0 - REFRACTION_K) / (2.0 * EARTH_RADIUS_M)
        el = np.degrees(np.arctan2(z - z0 - drop, d))
        el = np.where(np.isfinite(el), el, -np.inf)
        k = np.argmax(el, axis=1)
        e = el[np.arange(len(az)), k]
        better = e > best
        best[better] = e[better]
        dist[better] = d[0, k[better]]
        start = reach
    # rays over open water (DEM gaps) see at least the sea horizon, dipped below level by
    # the camera's height
    sea = sea_horizon_deg(z0)
    over_sea = gap & ~(best > sea)
    best[over_sea] = sea
    dist[over_sea] = np.nan
    return Horizon(az, best, dist, step)


def sea_horizon_deg(height_m: float) -> float:
    """Apparent elevation of the sea horizon (negative: dip) seen from ``height_m`` above sea level."""
    h = max(float(height_m), 0.0)
    return -float(np.degrees(np.sqrt(2.0 * h * (1.0 - REFRACTION_K) / EARTH_RADIUS_M)))
