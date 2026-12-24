"""E2 – direct sun detections; also drives E3 (glint) so native frames are read once.

A detection is a compact saturated blob with a bright halo (bloom). Each detection pairs
an image point with a known world direction (the sun, or its specular mirror for glint),
which the calibration step (fusion.calibrate) turns into yaw/pitch/roll/focal length.
Statically saturated pixels (white structures) are excluded; remaining false positives
(bright clouds, reflections) are rejected by the RANSAC fit because they do not follow
the sun's trajectory.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from ..geometry.circular import angdiff
from ..ingest.cache import min_channel, read_rgb
from ..parallel import pmap
from . import glint as glint_mod
from .base import Context, Evidence


def _annulus_mean(gray: np.ndarray, cx: float, cy: float, r0: float, r1: float) -> float:
    h, w = gray.shape
    x0, x1 = int(max(0, cx - r1)), int(min(w, cx + r1 + 1))
    y0, y1 = int(max(0, cy - r1)), int(min(h, cy + r1 + 1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    ring = (d >= r0) & (d <= r1)
    return float(gray[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0


def detect_sun(rgb: np.ndarray, valid: np.ndarray, static_sat: np.ndarray,
               min_area: int = 4, sat_thresh: int = 250) -> dict | None:
    sat = (min_channel(rgb) >= sat_thresh) & valid & ~static_sat
    if np.count_nonzero(sat) < min_area:
        return None
    n, lab, stats, cents = cv2.connectedComponentsWithStats(sat.astype(np.uint8), connectivity=8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    areas = stats[:, cv2.CC_STAT_AREA]
    ids = np.flatnonzero((areas >= min_area) & (areas <= 0.03 * H * W))
    ids = ids[ids > 0]                      # 0 is the background
    bws, bhs = stats[ids, cv2.CC_STAT_WIDTH], stats[ids, cv2.CC_STAT_HEIGHT]
    fills = areas[ids] / (bws * bhs)
    aspects = np.minimum(bws, bhs) / np.maximum(bws, bhs)
    # bloom <= 1 bounds the score: measure it from the highest bound down, and stop when no
    # remaining blob can win (the margin covers rounding)
    bounds = fills * aspects * np.log1p(areas[ids]) * (1 + 1e-9)
    best, best_id = None, 0
    for k in np.argsort(-bounds, kind="stable"):
        if best is not None and bounds[k] < best["score"]:
            break
        i, area, fill, aspect = int(ids[k]), int(areas[ids[k]]), float(fills[k]), float(aspects[k])
        r = np.sqrt(area / np.pi)
        cx, cy = cents[i]
        bloom = _annulus_mean(gray, cx, cy, 1.5 * r + 2, 3.0 * r + 5) / 255.0
        score = bloom * fill * aspect * np.log1p(area)
        # equal scores: the first blob in scan order
        if best is None or score > best["score"] or (score == best["score"] and i < best_id):
            best_id = i
            best = {"u": float(cx), "v": float(cy), "area": area, "bloom": bloom,
                    "fill": fill, "aspect": aspect, "score": float(score)}
    if best is None or best["bloom"] < 0.6 or best["aspect"] < 0.35:
        return None
    return best


def drop_static(obs: pd.DataFrame, width: int, radius_frac: float = 0.02,
                min_az_diff: float = 15.0, max_neighbors: int = 2) -> pd.DataFrame:
    """Remove detections that recur at the same pixel while the sun moves (static bright objects).

    The sun and its glint move across the image as the solar azimuth changes, so many
    detections at one location spanning a wide range of solar azimuths are not solar.
    """
    if obs.empty:
        return obs
    uv = obs[["u", "v"]].to_numpy()
    az = obs["sun_az"].to_numpy()
    d = np.hypot(uv[:, None, 0] - uv[None, :, 0], uv[:, None, 1] - uv[None, :, 1])
    daz = angdiff(az[:, None], az[None, :])
    n = ((d < radius_frac * width) & (daz > min_az_diff)).sum(axis=1)
    return obs[n <= max_neighbors].reset_index(drop=True)


def run(ctx: Context, max_frames: int = 1500) -> tuple[Evidence, Evidence]:
    W, H = ctx.native_size
    m = ctx.masks.resized(W, H)
    valid = m.valid
    trusted_seg = m.seg_source.startswith("segformer")
    # sky dilated a little: the sun's core often sits at the edge of the segmented sky
    sky_d = cv2.dilate(m.sky.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    fr = ctx.frames.reset_index(drop=True)
    sel = fr[(fr["day_type"] == "clear") & (fr["sun_el"] > -1.0)]
    if len(sel) > max_frames:
        sel = sel.iloc[np.linspace(0, len(sel) - 1, max_frames).astype(int)]
    has_water = bool(m.water.any())
    glint_region = m.water & valid & ~m.static_sat

    def scan(frame: tuple[str, float]) -> tuple[dict | None, dict | None]:
        """Sun and glint detections in one native-resolution frame."""
        path, sun_el = frame
        rgb = read_rgb(path)
        if rgb is None:
            return None, None
        if rgb.shape[1] != W:
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        d = detect_sun(rgb, valid, m.static_sat)
        if d is not None:
            v, u = int(round(d["v"])), int(round(d["u"]))
            if sky_d[v, u]:
                kind = "sun"
            elif m.water[v, u]:
                kind = "glint"
            else:
                kind = "unknown"
            # saturated ground objects (white concrete, cars) are not the sun
            d = None if trusted_seg and kind == "unknown" else {"kind": kind, **d}
        g = glint_mod.detect_glint(rgb, glint_region) if has_water and sun_el > 2.0 else None
        return d, None if g is None else {"kind": "glint", **g}

    found = pmap(scan, zip(sel["path"], sel["sun_el"]), ctx.settings.cpu_workers)
    sun_rows, glint_rows = [], []
    for (i, r), (d, g) in zip(sel.iterrows(), found):
        base = {"frame": i, "time": r["time"], "sun_az": r["sun_az"], "sun_el": r["sun_el"]}
        if d is not None:
            sun_rows.append({**base, **d})
        if g is not None:
            glint_rows.append({**base, **g})
    sun_obs = drop_static(pd.DataFrame(sun_rows), W)
    glint_obs = drop_static(pd.DataFrame(glint_rows), W)
    e2 = Evidence("E2_sun_detect", available=len(sun_obs) > 0, observations=sun_obs,
                  params={"n_detections": int(len(sun_obs)), "frames_scanned": int(len(sel))},
                  note=f"{len(sun_obs)} bright-blob detections in {len(sel)} clear frames")
    e3 = Evidence("E3_glint", available=len(glint_obs) > 0, observations=glint_obs,
                  params={"n_detections": int(len(glint_obs)), "water_mask_px": int(m.water.sum())},
                  note=(f"{len(glint_obs)} glint detections" if has_water else "no water mask"))
    return e2, e3
