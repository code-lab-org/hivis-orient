"""Horizon check: bounds on the pitch error of a camera model from the image itself.

Two one-sided tests in the central columns of the image (where the lens model matters
least), under the camera model of an orientation result:

* skyline: the sky's lower edge cannot be below the bare-earth terrain horizon (trees and
  buildings only raise it). The terrain horizon is rendered from 3DEP for a camera
  ``H_MAX_M`` above the ground (the lowest it can plausibly be) and terrain beyond
  ``dem_min_dist_m``; ignoring near terrain only lowers it, so the bound stays valid. NIMS
  positions can be tens of metres off, which matters in valleys (cameras follow the
  waterways), so the horizon is the lowest seen from positions within ``POSITION_RADIUS_M``
  of the NIMS point, or near the reviewed position (reviews/orientation_reviews.csv) where
  there is one. If the median skyline is below that horizon, the pitch is too steep by at
  least the difference.
* water: water cannot appear above the horizon. If the median top of the water is above
  0 deg, the pitch is too shallow by at least that much.

Together they bound the correction c (deg, added to the pitch) that the model needs:
``c_min <= c <= c_max``. A model with c_min > TOL is "too steep", one with c_max < -TOL
"too shallow". Medians over columns are used, so obstructions (which raise the skyline)
make the steep bound weaker, never wrong; segmentation errors in a few columns do not move it.

    python -m hivis_orient.horizon_check [--source outputs_all] [--fallback outputs_final]
                                         [--out outputs_horizon] [--workers 4] CAM_ID ...
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import DEM_FAR_SIZE, DEM_NEAR_SIZE, Settings
from .parallel import shared_workers

log = logging.getLogger(__name__)

H_MAX_M = 30.0            # highest plausible camera above the ground (lowest terrain horizon)
CENTRAL_FRAC = 0.3        # columns within this fraction of the half-width of the centre
MIN_COLUMNS = 15
TOL_DEG = 0.5             # a bound beyond this marks the pitch as too steep / too shallow
CONFLICT_DEG = 2.0        # bounds crossing by more than this conflict (mask or model trouble);
                          # crossing by less, they pin the correction down (skyline at the horizon)
POSITION_RADIUS_M = 40.0  # NIMS position uncertainty (coordinates rounded, gauge vs camera)
POSITION_STEP_M = 20.0
REVIEWED_RADIUS_M = 10.0  # a reviewed position (placed on imagery) is good to about this


def check(cam, sky: np.ndarray, water: np.ndarray, overlay: np.ndarray, horizon) -> dict:
    """Pitch-correction bounds for a camera model (see the module docstring).

    ``sky``/``water``/``overlay`` are masks at the camera model's image size; ``horizon`` a
    :class:`~hivis_orient.geometry.horizon.Horizon` for a camera H_MAX_M above the ground."""
    from .evidence.skyline_dem import extract_skyline
    from .geometry.camera import az_el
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


DIP_DEG = 0.2             # dip of the sea-level horizon from H_MAX_M (0.18 deg): no sky can be lower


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
    from .geometry.camera import Camera
    from .geometry.horizon import Horizon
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


def _horizon(lat: float, lon: float, settings: Settings, radius_m: float = POSITION_RADIUS_M):
    """The lowest terrain horizon (per azimuth) seen from H_MAX_M above the ground at
    positions on a POSITION_STEP_M grid within ``radius_m`` of (lat, lon)."""
    from .api.dem import fetch_dem, grid_bearing_of_north, to_utm
    from .api.http import Http
    from .geometry.horizon import Horizon, horizon_profile
    s = settings
    http = Http(default_interval=0.5 * s.throttle_scale)
    near = fetch_dem(lat, lon, s.dem_near_radius_m, DEM_NEAR_SIZE, s.dem_dir, http)
    far = fetch_dem(lat, lon, s.dem_radius_m, DEM_FAR_SIZE, s.dem_dir, http)
    x0, y0 = to_utm(lat, lon, near.epsg)
    gb = grid_bearing_of_north(lat, lon, near.epsg)
    g = np.arange(-radius_m, radius_m + 1e-6, POSITION_STEP_M) if radius_m >= POSITION_STEP_M else np.zeros(1)
    best = None
    for dx in g:
        for dy in g:
            if np.hypot(dx, dy) > radius_m + 1e-6 and (dx or dy):
                continue
            z = float(near.sample(np.array([x0 + dx]), np.array([y0 + dy]))[0])
            if not np.isfinite(z):
                continue
            hz = horizon_profile([near, far], x0 + dx, y0 + dy, z + H_MAX_M, gb, s.dem_min_dist_m)
            if best is None:
                best = hz
            else:
                low = hz.el < best.el
                best = Horizon(best.az, np.where(low, hz.el, best.el), np.where(low, hz.dist, best.dist), best.step)
    if best is None:
        raise RuntimeError("no DEM at the camera position")
    return best


def analyze(cam_id: str, settings: Settings, source: Path, fallback: Path | None, out: Path) -> list[dict]:
    from .geometry.camera import Camera
    from .height import N_GROUPS, PER_GROUP, _epoch_dirs, _frames
    from .ingest.cache import read_rgb, to_gray
    from .pipeline import _median_images
    from .preprocess.masks import overlay_mask
    from .preprocess.segment import segment_sky_water
    from .reviews import azimuth as reviewed_azimuth
    from .reviews import lookup as reviewed
    rows = []
    for ed in _epoch_dirs(cam_id, source, fallback):
        t0 = time.time()
        o = json.loads((ed / "orientation.json").read_text())
        est, cm = o.get("estimate") or {}, o.get("camera_model")
        row = {"camId": cam_id, "epoch": ed.name, "confidence": est.get("confidence"),
               "geometry_source": est.get("geometry_source"), "pitch_deg": None if not cm else round(cm["pitch"], 2),
               "k1": None if not cm else round(cm["k1"], 3), "hfov_deg": est.get("hfov_deg")}
        try:
            if not cm:
                raise RuntimeError("no camera model")
            cam = Camera(**{k: cm[k] for k in ("yaw", "pitch", "roll", "f", "width", "height", "k1")})
            review = reviewed(cam_id, ed.name)
            if reviewed_azimuth(review) is not None:
                cam = replace(cam, yaw=reviewed_azimuth(review))
            frames = _frames(settings, cam_id, o["epoch"]["days"])
            if len(frames) < 3:
                raise RuntimeError(f"only {len(frames)} clear frames available")
            meds = [m for m in _median_images(frames, N_GROUPS, PER_GROUP)
                    if m.shape[1] == cam.width and m.shape[0] == cam.height]
            if not meds:
                raise RuntimeError("frames do not match the camera model's size")
            sky, water, _ = segment_sky_water(meds)
            grays = [to_gray(im) for im in (read_rgb(p) for p in frames["path"])
                     if im is not None and im.shape[:2] == (cam.height, cam.width)]
            ov = overlay_mask(np.stack(grays), settings.cpu_workers) if len(grays) >= 3 else np.zeros_like(sky)
            lat, lon = float(o["camera"]["lat"]), float(o["camera"]["lng"])
            radius = POSITION_RADIUS_M
            if review and review["lat"] is not None and review["lng"] is not None:
                lat, lon, radius = review["lat"], review["lng"], REVIEWED_RADIUS_M
            hz = _horizon(lat, lon, settings, radius)
            res = check(cam, sky, water, ov, hz)
            res |= {"reviewed_azimuth": reviewed_azimuth(review) is not None,
                    "reviewed_position": bool(review and review["lat"] is not None),
                    "position_radius_m": radius, "camera_model": cm,
                    "camDesc": o["camera"].get("camDesc")}
            odir = out / cam_id / ed.name
            odir.mkdir(parents=True, exist_ok=True)
            (odir / "horizon.json").write_text(json.dumps(res, indent=2, default=float))
            _figure(meds[0], cam, sky, water, ov, hz, res, f"{cam_id} {ed.name}", odir / "horizon_check.png")
            row |= {k: v for k, v in res.items() if k not in ("camera_model", "camDesc")}
        except Exception as e:  # noqa: BLE001 - report and continue
            log.exception("%s %s failed", cam_id, ed.name)
            row["verdict"] = f"error: {e}"
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
    return rows


def _figure(img, cam, sky, water, overlay, horizon, res, title, path):
    """The image with the model's level line (0 deg), the terrain horizon and the skyline."""
    from .evidence.skyline_dem import extract_skyline
    from .geometry.camera import az_el
    from .report import plots
    plt = plots.plt
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.imshow(img)
    ax.axvspan(w / 2 - CENTRAL_FRAC * w / 2, w / 2 + CENTRAL_FRAC * w / 2, color="white", alpha=0.08, lw=0)
    # level line and terrain horizon across the view
    us = np.linspace(0, w - 1, 200)
    az, _ = az_el(cam.pixel_rays(np.column_stack([us, np.full_like(us, h / 2)])))
    for el, col, lab in ((np.zeros_like(az), plots.TEXT, "level (0 deg) in the camera model"),
                         (horizon.at(az), plots.SLOTS[1], f"terrain horizon (camera {H_MAX_M:g} m up)")):
        uv, front = cam.project_azel(az, el)
        ok = front & np.isfinite(uv).all(axis=1)
        ax.plot(uv[ok, 0], uv[ok, 1], color=col, lw=1.6, label=lab)
    u, v = extract_skyline(sky, overlay)
    ax.plot(u, v, ".", color=plots.SLOTS[0], ms=2, label="skyline (segmented)")
    cols = np.flatnonzero(water.any(axis=0))
    ax.plot(cols + 0.5, water[:, cols].argmax(axis=0), ".", color=plots.SLOTS[2], ms=2, label="top of the water")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    lo, hi = res.get("pitch_correction_min_deg"), res.get("pitch_correction_max_deg")
    ax.set_title(f"{title}\n{res['verdict']}; pitch correction in "
                 f"[{'-' if lo is None else f'{lo:+.1f}'}, {'-' if hi is None else f'{hi:+.1f}'}] deg "
                 f"(model pitch {cam.pitch:.1f}, k1 {cam.k1:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _run(args_tuple):
    return analyze(*args_tuple)


def main(argv=None) -> None:
    from .height import _init, update_summary
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cam_ids", nargs="*")
    ap.add_argument("--source", default="outputs_all")
    ap.add_argument("--fallback", default="outputs_final")
    ap.add_argument("--out", default="outputs_horizon")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    cams = list(a.cam_ids) or sorted(d.name for d in Path(a.fallback).iterdir() if d.is_dir())
    settings = replace(Settings(), progress=False, cpu_workers=shared_workers(a.workers)).ensure()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, settings, Path(a.source), Path(a.fallback) if a.fallback else None, out) for c in cams]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(4,)) as ex:
        futs = {ex.submit(_run, j): j[0] for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                got = f.result()
            except Exception as e:  # noqa: BLE001
                got = [{"camId": futs[f], "verdict": f"error: {e}"}]
            for r in got:
                print(f"[{k}/{len(jobs)}] {r['camId']} {r.get('epoch', '')} ({r.get('confidence')}, "
                      f"pitch {r.get('pitch_deg')}, k1 {r.get('k1')}): {r.get('verdict')} "
                      f"[{r.get('pitch_correction_min_deg')}, {r.get('pitch_correction_max_deg')}]", flush=True)
            update_summary(out / "horizon_summary.csv", got)


if __name__ == "__main__":
    main()
