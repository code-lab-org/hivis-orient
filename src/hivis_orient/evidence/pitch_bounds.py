"""Bounds on a camera's pitch from the sky and water in the image.

Two one-sided tests in the central columns of the image, where the lens model matters least:

* skyline: the sky's lower edge cannot be below the bare-earth terrain horizon (trees and
  buildings only raise it). If the median skyline is below it, the pitch is too steep by at
  least the difference.
* water: water cannot appear above the horizon. If the median top of the water is above
  0 deg, the pitch is too shallow by at least that much.

Together they bound the correction c (deg, added to the pitch) that the model needs:
``c_min <= c <= c_max``. Medians over columns are used, so obstructions (which raise the
skyline) make the steep bound weaker, never wrong; segmentation errors in a few columns do not
move it. :func:`check` tests a finished camera model against its terrain horizon (the horizon
check, :mod:`hivis_orient.horizon_check`), :func:`yaw_free_bounds` a pitch whose yaw is not
known yet (:mod:`hivis_orient.evidence.gravity`).

:func:`level_check` applies the same two limits to every column rather than to the median of the
central ones, so it also finds a horizon that is tilted (a wrong roll) but right in the middle.
"""
from __future__ import annotations

import numpy as np

from ..geometry.camera import Camera, az_el
from ..geometry.horizon import Horizon
from .skyline_dem import extract_skyline

H_MAX_M = 30.0            # highest plausible camera above the ground (lowest terrain horizon)
CENTRAL_FRAC = 0.3        # columns within this fraction of the half-width of the centre
MIN_COLUMNS = 15
TOL_DEG = 0.5             # a bound beyond this marks the pitch as too steep / too shallow
CONFLICT_DEG = 2.0        # bounds crossing by more than this conflict (mask or model trouble);
                          # crossing by less, they pin the correction down (skyline at the horizon)
LEVEL_TOL_DEG = 2.0       # level_check: sky this far below the horizon, or water above it, ...
LEVEL_SHARE = 0.25        # ... in this share of the columns marks the horizon as wrong
LEVEL_COLUMNS = 0.1       # columns it needs, as a fraction of the image width
DIP_DEG = 0.2             # dip of the sea-level horizon from H_MAX_M (0.18 deg): no sky can be lower


def check(cam, sky: np.ndarray, water: np.ndarray, overlay: np.ndarray, horizon) -> dict:
    """Pitch-correction bounds for a camera model (see the module docstring).

    ``sky``/``water``/``overlay`` are masks at the camera model's image size; ``horizon`` a
    :class:`~hivis_orient.geometry.horizon.Horizon` for a camera H_MAX_M above the ground."""
    h, w = sky.shape
    out: dict = {"n_skyline_columns": 0, "n_water_columns": 0}
    central = lambda u: np.abs(u - w / 2) <= CENTRAL_FRAC * w / 2   # noqa: E731
    # skyline
    u, v = extract_skyline(sky, overlay)
    if u.size:
        keep = central(u)
        u, v = u[keep], v[keep]
    c_min = None
    if u.size >= MIN_COLUMNS:
        az, el = az_el(cam.pixel_rays(np.column_stack([u, v])))
        hz = horizon.at(az)
        ok = np.isfinite(hz) & np.isfinite(el)
        if ok.sum() >= MIN_COLUMNS:
            r = el[ok] - hz[ok]
            out |= {"n_skyline_columns": int(ok.sum()), "skyline_el_deg": round(float(np.median(el[ok])), 2),
                    "terrain_horizon_el_deg": round(float(np.median(hz[ok])), 2),
                    "skyline_minus_horizon_deg": round(float(np.median(r)), 2),
                    "terrain_horizon_dist_m": None if not np.isfinite(horizon.dist).any() else
                    round(float(np.nanmedian(horizon.dist[np.rint(np.mod(az[ok], 360) / horizon.step)
                                                           .astype(int) % len(horizon.az)])), 0)}
            c_min = -float(np.median(r))
    # top of the water
    c_max = None
    cols = np.flatnonzero(water.any(axis=0) & central(np.arange(w) + 0.5))
    if cols.size >= MIN_COLUMNS:
        top = water[:, cols].argmax(axis=0).astype(float)
        _, el = az_el(cam.pixel_rays(np.column_stack([cols + 0.5, top])))
        el = el[np.isfinite(el)]
        if el.size >= MIN_COLUMNS:
            out |= {"n_water_columns": int(el.size), "water_top_el_deg": round(float(np.median(el)), 2)}
            c_max = -float(np.median(el))
    out |= {"pitch_correction_min_deg": None if c_min is None else round(c_min, 2),
            "pitch_correction_max_deg": None if c_max is None else round(c_max, 2),
            "verdict": verdict(c_min, c_max)}
    return out


def yaw_free_bounds(sky: np.ndarray, water: np.ndarray, overlay: np.ndarray, pitch: float, roll: float,
                    hfov: float, hfov_sd: float) -> dict:
    """The pitch range the image allows before the yaw is known.

    The same two tests as :func:`check`, against the lowest horizon possible anywhere: the
    sea-level horizon seen from H_MAX_M (``-DIP_DEG``). The sky's lower edge cannot be below
    it, and water cannot be above 0 deg. The tests are repeated at the HFOV +-2 sd and the
    weaker bound of each is kept, since the elevation of an off-centre row depends on the
    field of view. Returns ``pitch_min_deg`` / ``pitch_max_deg`` (None where the image gives
    no bound), with TOL_DEG of slack, and ``conflict`` when they cross by more than
    CONFLICT_DEG (a mask error: then neither should be used)."""
    h, w = sky.shape
    flat = Horizon(np.arange(0.0, 360.0), np.full(360, -DIP_DEG), np.full(360, np.nan), 1.0)
    c_lo, c_hi = [], []
    for hf in (float(np.clip(hfov - 2 * hfov_sd, 20, 150)), float(np.clip(hfov + 2 * hfov_sd, 20, 150))):
        r = check(Camera.from_hfov(0.0, pitch, roll, hf, w, h), sky, water, overlay, flat)
        c_lo.append(r["pitch_correction_min_deg"])
        c_hi.append(r["pitch_correction_max_deg"])
    c_min = None if any(c is None for c in c_lo) else min(c_lo)
    c_max = None if any(c is None for c in c_hi) else max(c_hi)
    lo = None if c_min is None else pitch + c_min - TOL_DEG
    hi = None if c_max is None else pitch + c_max + TOL_DEG
    conflict = lo is not None and hi is not None and lo > hi + CONFLICT_DEG
    return {"pitch_min_deg": None if lo is None else round(lo, 2),
            "pitch_max_deg": None if hi is None else round(hi, 2), "conflict": bool(conflict)}


def level_check(cam, sky: np.ndarray, water: np.ndarray, overlay: np.ndarray) -> dict:
    """Whether the camera model puts sky below, or water above, any possible horizon.

    ``share`` is the part of the image's columns that break either limit by more than
    LEVEL_TOL_DEG, ``worst_deg`` how far the worst tenth of the columns is beyond it. ``ok`` is
    None where too few columns show a skyline or the top of the water to tell."""
    h, w = sky.shape
    u, v = extract_skyline(sky, overlay)
    cols = np.flatnonzero(water.any(axis=0))
    sides = {"sky": (u, v, -1.0, -DIP_DEG),
             "water": (cols + 0.5, water[:, cols].argmax(axis=0).astype(float), 1.0, 0.0)}
    out: dict = {"ok": None}
    for name, (uu, vv, sign, limit) in sides.items():
        if len(uu) < LEVEL_COLUMNS * w:
            continue
        _, el = az_el(cam.pixel_rays(np.column_stack([uu, vv])))
        over = sign * (el[np.isfinite(el)] - limit)          # deg beyond the limit
        if over.size < LEVEL_COLUMNS * w:
            continue
        bad = float((over > LEVEL_TOL_DEG).mean()) >= LEVEL_SHARE
        out[name] = {"share": round(float((over > LEVEL_TOL_DEG).mean()), 2),
                     "worst_deg": round(float(np.percentile(over, 90)), 1)}
        out["ok"] = (out["ok"] is not False) and not bad
    return out


def level_flag(check: dict) -> str | None:
    """The warning for a failed :func:`level_check`."""
    if check["ok"] is not False:
        return None
    name = max((k for k in ("sky", "water") if k in check), key=lambda k: check[k]["share"])
    c = check[name]
    return (f"horizon looks wrong: {name} up to {c['worst_deg']:.0f} deg {'below' if name == 'sky' else 'above'} "
            f"level in {100 * c['share']:.0f}% of the columns (pitch or roll off)")


def verdict(c_min: float | None, c_max: float | None) -> str:
    """The verdict on bounds ``c_min <= c <= c_max`` for the pitch correction c (deg)."""
    if c_min is None and c_max is None:
        return "no skyline or water in the central columns"
    if c_min is not None and c_max is not None and c_min > c_max + CONFLICT_DEG:
        return "inconsistent (skyline and water bounds conflict: check the masks)"
    if c_min is not None and c_min > TOL_DEG:
        return f"pitch too steep by at least {c_min:.1f} deg"
    if c_max is not None and c_max < -TOL_DEG:
        return f"pitch too shallow by at least {-c_max:.1f} deg"
    return "consistent"
