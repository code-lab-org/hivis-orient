"""E3 – specular sun glint on water.

For a horizontal water surface the specular point is seen along the mirrored sun
direction (az_sun, -el_sun), independent of camera height. Rough water spreads the
glint into a glitter pattern elongated toward the camera; its intensity-weighted
centroid is still close to the specular point, so glint observations are weighted
below direct sun detections in the calibration.
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_glint(rgb: np.ndarray, region: np.ndarray, thresh: int = 245,
                 min_px: int = 6, max_spread_frac: float = 0.08) -> dict | None:
    if region.sum() < 50:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bright = (gray >= thresh) & region
    n = int(bright.sum())
    if n < min_px:
        return None
    ys, xs = np.nonzero(bright)
    w = gray[ys, xs].astype(float) - thresh + 1.0
    u, v = np.average(xs, weights=w), np.average(ys, weights=w)
    su = np.sqrt(np.average((xs - u) ** 2, weights=w))
    sv = np.sqrt(np.average((ys - v) ** 2, weights=w))
    W = gray.shape[1]
    if max(su, sv) > max_spread_frac * W:
        return None
    # fraction of the water region that is bright: very large = overexposed/whitewater, not glint
    frac = n / float(region.sum())
    if frac > 0.15:
        return None
    return {"u": float(u), "v": float(v), "area": n, "spread_u": float(su), "spread_v": float(sv),
            "score": float(1.0 / (1.0 + max(su, sv) / 5.0))}
