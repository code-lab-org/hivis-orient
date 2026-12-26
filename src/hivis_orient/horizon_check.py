"""Horizon check: bounds on the pitch error of a camera model from the image itself.

Under the camera model of an orientation result, the sky must not reach below the terrain
horizon and water must not reach above it (:mod:`hivis_orient.evidence.pitch_bounds`). The terrain
horizon is rendered from 3DEP for a camera ``H_MAX_M`` above the ground (the lowest it can
plausibly be) and terrain beyond ``dem_min_dist_m``; ignoring near terrain only lowers it, so the
bound stays valid. NIMS positions can be tens of metres off, which matters in valleys (cameras
follow the waterways), so the horizon is the lowest seen from positions within
``POSITION_RADIUS_M`` of the NIMS point, or within the position tolerance of the review
(reviews/orientation_reviews.csv) where there is one.

The result bounds the correction c (deg, added to the pitch) that the model needs:
``c_min <= c <= c_max``. A model with c_min > TOL is "too steep", one with c_max < -TOL
"too shallow".

    hivis-orient --output-dir outputs_all horizon [--out outputs_all_horizon] [--workers 4] CAM_ID ...
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from . import reviews
from .config import DEM_FAR_SIZE, DEM_NEAR_SIZE, Settings
from .evidence.pitch_bounds import CENTRAL_FRAC, H_MAX_M, check
from .finished import finished_epochs, load_scene, run_cameras

log = logging.getLogger(__name__)

POSITION_RADIUS_M = 40.0  # NIMS position uncertainty (coordinates rounded, gauge vs camera)
POSITION_STEP_M = 20.0
MAX_POSITION_STEPS = 6     # steps from the centre to the edge: a wide tolerance gets a coarser grid


def _offsets(radius_m: float) -> np.ndarray:
    """Position offsets (m) to try along each axis: symmetric, with the centre and both edges."""
    if radius_m < POSITION_STEP_M:
        return np.zeros(1)
    n = min(int(np.ceil(radius_m / POSITION_STEP_M)), MAX_POSITION_STEPS)
    return np.linspace(-radius_m, radius_m, 2 * n + 1)


def _horizon(lat: float, lon: float, settings: Settings, radius_m: float = POSITION_RADIUS_M):
    """The lowest terrain horizon (per azimuth) seen from H_MAX_M above the ground at
    positions on a grid (POSITION_STEP_M or finer, coarser for a wide radius) within ``radius_m``
    of (lat, lon)."""
    from .api.dem import fetch_dem, grid_bearing_of_north, to_utm
    from .api.http import Http
    from .geometry.horizon import Horizon, horizon_profile
    s = settings
    http = Http(default_interval=0.5 * s.throttle_scale)
    near = fetch_dem(lat, lon, s.dem_near_radius_m, DEM_NEAR_SIZE, s.dem_dir, http)
    far = fetch_dem(lat, lon, s.dem_radius_m, DEM_FAR_SIZE, s.dem_dir, http)
    x0, y0 = to_utm(lat, lon, near.epsg)
    gb = grid_bearing_of_north(lat, lon, near.epsg)
    g = _offsets(radius_m)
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
    rows = []
    for ep in finished_epochs(cam_id, source, fallback):
        t0 = time.time()
        est, cm = ep.estimate, ep.camera_model
        row = {"camId": cam_id, "epoch": ep.name, "confidence": est.get("confidence"),
               "geometry_source": est.get("geometry_source"), "pitch_deg": None if not cm else round(cm["pitch"], 2),
               "k1": None if not cm else round(cm["k1"], 3), "hfov_deg": est.get("hfov_deg")}
        try:
            sc = load_scene(ep, settings)
            radius = reviews.position_tol(sc.review) or POSITION_RADIUS_M
            hz = _horizon(sc.lat, sc.lon, settings, radius)
            res = check(sc.cam, sc.sky, sc.water, sc.overlay, hz)
            res |= {"reviewed_azimuth": sc.azimuth_reviewed,
                    "reviewed_position": sc.position_reviewed,
                    "position_radius_m": radius, "camera_model": cm,
                    "camDesc": ep.camera.get("camDesc")}
            odir = out / cam_id / ep.name
            odir.mkdir(parents=True, exist_ok=True)
            (odir / "horizon.json").write_text(json.dumps(res, indent=2, default=float))
            _figure(sc.medians[0], sc.cam, sc.sky, sc.water, sc.overlay, hz, res, f"{cam_id} {ep.name}", odir / "horizon_check.png")
            row |= {k: v for k, v in res.items() if k not in ("camera_model", "camDesc")}
        except Exception as e:  # noqa: BLE001 - report and continue
            log.exception("%s %s failed", cam_id, ep.name)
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


def _line(r: dict) -> str:
    return (f"{r['camId']} {r.get('epoch', '')} ({r.get('confidence')}, "
            f"pitch {r.get('pitch_deg')}, k1 {r.get('k1')}): {r.get('verdict')} "
            f"[{r.get('pitch_correction_min_deg')}, {r.get('pitch_correction_max_deg')}]")


def run(cams: list[str], settings: Settings, source: Path, fallback: Path | None, out: Path,
        workers: int = 4) -> None:
    """The horizon check of ``cams`` from their finished results, written to ``out``."""
    if not cams:
        return
    out.mkdir(parents=True, exist_ok=True)
    run_cameras(analyze, [(c, settings, source, fallback, out) for c in cams], workers,
                out / "horizon_summary.csv", _line, failed=lambda e: {"verdict": f"error: {e}"})


def main(argv=None) -> None:
    """``python -m hivis_orient.horizon_check``: the same as ``hivis-orient horizon``."""
    import sys

    from .cli import main as cli
    cli(["horizon", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
