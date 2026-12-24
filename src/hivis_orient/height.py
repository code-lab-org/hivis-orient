"""Prototype: camera height above the ground where it is mounted, for cameras already
analysed for orientation, given against the ground of the TAT-C HIVIS catalog at the gauge
position (``ground + height`` = camera elevation, both in the 3DEP vertical datum).

    python -m hivis_orient.height [--source outputs_all] [--fallback outputs_final]
                                  [--out outputs_height] [--workers 4] [--no-gauge]
                                  [--no-yaw-check] CAM_ID ...

For each analysed epoch it reads the orientation result and the frame manifest, downloads a
few clear midday frames from S3 (into ``data/cache/height_frames``, separate from the
pipeline's image cache), segments the water on median images, fetches 3DEP elevation (1 m
within 400 m of the camera, ~6 m to 3 km) and fits the height
(:mod:`hivis_orient.evidence.water_height`). The water level is bounded by the NWIS gauge
at the frame times where the gauge's datum is published (:mod:`hivis_orient.api.nwis`),
else by the lidar's flattened water surface. Reviewed orientations
(``reviews/orientation_reviews.csv``, :mod:`hivis_orient.reviews`) replace the pipeline's
azimuth (and position). ``--yaw-check`` adds a full-circle yaw scan of the shoreline match
as a diagnostic. Writes ``height.json`` and ``height_fit.png``
per epoch and ``height_summary.csv``.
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
import pandas as pd

from .config import DEM_NEAR_SIZE, Settings
from .datum import (AS_PUBLISHED, EGM2008, KEPT_AS_GIVEN, datum_zero_above_egm2008, local_datum,
                    table_vertical_datum)
from .parallel import shared_workers

log = logging.getLogger(__name__)

FINE_RADIUS_M, FINE_SIZE = 400.0, 800        # 1 m
NEAR_RADIUS_M = 3000.0                       # at DEM_NEAR_SIZE: 6 m
N_GROUPS, PER_GROUP = 3, 8
# the TAT-C HIVIS catalog (sibling repository), whose ground elevations heights are given against
TATC_TABLE = Path(__file__).resolve().parents[3] / "tatc" / "src" / "tatc" / "resources" / "systems" / "tables" / "hivis.csv"


def vertical_datum(state: str | None) -> str:
    """Vertical datum of 3DEP heights at a camera (see :mod:`hivis_orient.datum`)."""
    return local_datum(state) or "3DEP local datum (unsupported)"


def catalog_ground(table: Path | None) -> dict[str, tuple[float, float, float]]:
    """{camId: (latitude, longitude, ground)} from the TAT-C HIVIS table, if available."""
    if table is None or not Path(table).exists():
        return {}
    t = pd.read_csv(table, dtype={"id": str})
    return {r.id: (float(r.latitude), float(r.longitude), float(r.ground)) for r in t.itertuples()}


def tatc_record(cam_id: str, cam: dict, fit, terr, catalog: dict, table_datum: str = AS_PUBLISHED,
                zero_fn=datum_zero_above_egm2008) -> dict:
    """The camera for the TAT-C catalog, at the gauge (catalog) position.

    The camera elevation (3DEP datum, e.g. NAVD 88) is put in the table's vertical datum
    and the table's ground subtracted, so that ``ground + height`` is the camera elevation
    in that datum whatever it is: as published (3DEP), or above EGM2008 once TAT-C converts
    its tables (code-lab-org/tatc#266). Where TAT-C keeps the ground as given (Hawaii, local
    mean sea level taken as the geoid), so does the camera elevation. The ground in the 3DEP datum is recorded too, so the
    height stays traceable when the table changes."""
    local = local_datum(cam.get("stateAbrv"))
    g1m = float(terr.dems[0].sample(np.array([terr.x0]), np.array([terr.y0]))[0])
    if cam_id in catalog:
        lat, lon, ground = catalog[cam_id]
        source, datum = "TAT-C hivis.csv (3DEP 1/3 arc-second at the catalog position)", table_datum
    else:
        lat, lon, ground = float(cam["lat"]), float(cam["lng"]), g1m
        source, datum = "3DEP 1 m at the NIMS position (camera not in the TAT-C table)", AS_PUBLISHED
    rec = {"id": cam_id, "latitude": lat, "longitude": lon, "ground": round(ground, 2),
           "ground_source": source, "table_vertical_datum": datum, "dem_vertical_datum": local,
           "ground_1m_at_position": round(g1m, 2)}
    zero = 0.0
    if datum == EGM2008 and local in KEPT_AS_GIVEN:
        rec["datum_note"] = f"{local} taken as the EGM2008 geoid, as TAT-C keeps this ground as given"
        rec["datum_zero_above_egm2008"] = 0.0
    elif datum == EGM2008:
        zero = zero_fn(round(lat, 6), round(lon, 6), local) if local else None
        if zero is None:
            rec["flag"] = f"no conversion from {local or 'the local datum'} to EGM2008 here; no height"
            return rec
        rec["datum_zero_above_egm2008"] = round(zero, 3)
    elif datum != AS_PUBLISHED:
        rec["flag"] = f"table vertical datum {datum!r} not supported; no height"
        return rec
    rec["ground_3dep_datum"] = round(ground - zero, 2)
    if fit.available and fit.note == "fitted":
        zc = fit.z_w + fit.H                                   # 3DEP datum
        rec |= {"camera_elev_3dep_datum": round(zc, 2), "camera_elev": round(zc + zero, 2),
                "height": round(zc + zero - ground, 2),
                "height_interval": [round(fit.zc_lo + zero - ground, 2), round(fit.zc_hi + zero - ground, 2)]}
        if zc + zero - ground <= 0:
            rec["flag"] = ("camera below the catalog ground at the gauge position (the gauge may stand "
                           "on higher ground than the camera); TAT-C needs a positive height")
    return rec


def _epoch_dirs(cam_id: str, source: Path, fallback: Path | None) -> list[Path]:
    for root in (source, fallback):
        if root is None:
            continue
        st = root / cam_id / "_status.json"
        if root == source and st.exists() and json.loads(st.read_text()).get("status") != "ok":
            continue
        dirs = sorted(d for d in (root / cam_id).glob("epoch*") if (d / "orientation.json").exists())
        if dirs:
            return dirs
    return []


def _frames(settings: Settings, cam_id: str, days: list[str]) -> pd.DataFrame:
    from .api.http import Http
    from .api.nims import image_url
    from .api.s3 import download_many
    man = pd.read_parquet(settings.data_dir / "manifests" / f"{cam_id}.parquet")
    man = man[man["date_local"].astype(str).isin(days) & (man["day_type"] == "clear")]
    man = man[man["sun_el"] >= 0.6 * man.groupby("date_local")["sun_el"].transform("max")]
    if man.empty:
        return man
    out = []
    ds = sorted(man["date_local"].unique())
    for chunk in np.array_split(np.array(ds, dtype=object), min(N_GROUPS, len(ds))):
        sub = man[man["date_local"].isin(list(chunk))]
        out.append(sub.iloc[np.linspace(0, len(sub) - 1, min(PER_GROUP, len(sub))).astype(int)])
    sel = pd.concat(out).copy()
    dest = settings.cache_dir / "height_frames" / cam_id
    sel["path"] = [str(dest / f) for f in sel["filename"]]
    errs = download_many(Http(default_interval=settings.min_interval_s3),
                         [(image_url(r.camId, r.filename, r.variant), Path(r.path)) for r in sel.itertuples()],
                         workers=4, progress=False)
    if errs:
        log.warning("%s: %d frames failed to download", cam_id, len(errs))
    return sel[[Path(p).exists() for p in sel["path"]]]


def _terrain(lat: float, lon: float, settings: Settings):
    from .api.dem import fetch_dem, grid_bearing_of_north, to_utm
    from .api.http import Http
    from .evidence.water_height import Terrain
    http = Http(default_interval=0.5)
    fine = fetch_dem(lat, lon, FINE_RADIUS_M, FINE_SIZE, settings.dem_dir, http)
    near = fetch_dem(lat, lon, NEAR_RADIUS_M, DEM_NEAR_SIZE, settings.dem_dir, http)
    x, y = to_utm(lat, lon, fine.epsg)
    return Terrain([fine, near], [FINE_RADIUS_M - 10, NEAR_RADIUS_M - 10], x, y,
                   grid_bearing_of_north(lat, lon, fine.epsg))


# the water level from the gauge: tolerance terms (m)
GAUGE_SLOPE_TOL = 0.10      # water surface between the gauge and the view, wind, the mask edge
GAUGE_ACC_UNKNOWN = 0.30    # gauge datum accuracy when not published
GAUGE_MAX_TOL = 1.0         # looser than this, the gauge adds little to the lidar's bound
GAUGE_SPREAD_NOTE = 1.0     # flag a stage range (10th-90th percentile) this large among the frames


def _gauge_level(camera: dict, frames: pd.DataFrame, settings: Settings) -> dict:
    """The water level at the gauge at the frame times, in the DEM's datum, and whether the
    height fit should use it (``level_tol``: (median level, tolerance))."""
    from .api.nwis import gauge_levels
    datum = local_datum(camera.get("stateAbrv")) or ""
    g = gauge_levels(str(camera.get("nwisId") or ""), frames["time"], datum,
                     float(camera["lat"]), float(camera["lng"]), settings)
    out = {"site": g.site, "source": g.source, "datum": g.datum, "note": g.datum_note,
           "n_levels": g.n, "n_frames": int(len(frames)), "qualifiers": g.qualifiers, "used": False}
    lv = g.levels[np.isfinite(g.levels)]
    if g.datum is None or lv.size < max(3, len(frames) // 2):
        out["reason"] = g.datum_note or f"gauge levels at only {lv.size} of {len(frames)} frames"
        return out
    p10, q25, med, q75, p90 = np.percentile(lv, [10, 25, 50, 75, 90])
    acc = g.datum_accuracy_m if np.isfinite(g.datum_accuracy_m) else GAUGE_ACC_UNKNOWN
    tol = float(np.sqrt(acc ** 2 + GAUGE_SLOPE_TOL ** 2 + ((q75 - q25) / 2) ** 2))
    out |= {"median_m": round(float(med), 3), "p10_m": round(float(p10), 3), "p90_m": round(float(p90), 3),
            "min_m": round(float(lv.min()), 3), "max_m": round(float(lv.max()), 3),
            "datum_accuracy_m": round(float(acc), 3), "tolerance_m": round(tol, 3)}
    if p90 - p10 > GAUGE_SPREAD_NOTE:
        out["flag"] = (f"stage varied by {p90 - p10:.1f} m (10th-90th percentile) among the frames: "
                       "the segmented water mixes water levels")
    if tol > GAUGE_MAX_TOL:
        out["reason"] = f"gauge tolerance {tol:.2f} m too loose to use"
        return out
    out |= {"used": True, "level_tol": (float(med), tol)}
    return out


def _dem_blockiness(dem) -> float:
    """Share of equal horizontal neighbours on sloping ground: ~0 for lidar, high where a
    coarse DEM was resampled to 1 m."""
    z = dem.z
    g = np.hypot(*np.gradient(z))
    d = np.diff(z, axis=1)[:, :] == 0
    slope = (g[:, 1:] > 0.02) & np.isfinite(z[:, 1:])
    return float(d[slope].mean()) if slope.any() else float("nan")


def analyze(cam_id: str, settings: Settings, source: Path, fallback: Path | None, out: Path,
            catalog: dict | None = None, table_datum: str = AS_PUBLISHED, use_gauge: bool = True,
            yaw_check: bool = False) -> list[dict]:
    from .evidence.water_height import fit_height
    from .geometry.camera import Camera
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
        row = {"camId": cam_id, "epoch": ed.name, "source": str(ed.parent.parent.name),
               "confidence": est.get("confidence")}
        odir = out / cam_id / ed.name
        odir.mkdir(parents=True, exist_ok=True)
        try:
            if not cm:
                raise RuntimeError("no camera model")
            cam = Camera(**{k: cm[k] for k in ("yaw", "pitch", "roll", "f", "width", "height", "k1")})
            yaw_sd = float(est.get("azimuth_sd_deg") or 5.0)
            lat, lon = float(o["camera"]["lat"]), float(o["camera"]["lng"])
            review = reviewed(cam_id, ed.name)
            if reviewed_azimuth(review) is not None:              # a person's correction wins
                cam = replace(cam, yaw=reviewed_azimuth(review))
                yaw_sd = review["azimuth_tol_deg"] / 2
            if review and review["lat"] is not None and review["lng"] is not None:
                lat, lon = review["lat"], review["lng"]
            frames = _frames(settings, cam_id, o["epoch"]["days"])
            if len(frames) < 3:
                raise RuntimeError(f"only {len(frames)} clear frames available")
            meds = _median_images(frames, N_GROUPS, PER_GROUP)
            meds = [m for m in meds if m.shape[1] == cam.width and m.shape[0] == cam.height]
            if not meds:
                raise RuntimeError("frames do not match the camera model's size")
            sky, water, seg = segment_sky_water(meds)
            grays = [to_gray(im) for im in (read_rgb(p) for p in frames["path"]) if im is not None
                     and im.shape[:2] == (cam.height, cam.width)]
            ov = overlay_mask(np.stack(grays), settings.cpu_workers) if len(grays) >= 3 else np.zeros_like(water)
            terr = _terrain(lat, lon, settings)
            gauge = _gauge_level(o["camera"], frames, settings) if use_gauge else {"used": False,
                                                                                   "reason": "not requested"}
            fit = fit_height(cam, water, ~ov, terr, yaw_sd=yaw_sd,
                             pitch_sd=max(0.2, float(est.get("elevation_sd_deg") or 1.0)),
                             water_level=gauge.get("level_tol"), yaw_check=yaw_check,
                             workers=settings.cpu_workers)
            if review:
                fit.flags.append(f"review ({review.get('source')}): "
                                 + (f"azimuth {reviewed_azimuth(review):g} +- {review['azimuth_tol_deg']:g} deg"
                                    if reviewed_azimuth(review) is not None else "pipeline azimuth kept")
                                 + (", position reviewed" if review["lat"] is not None else ""))
            if gauge.get("flag") and fit.available:
                fit.flags.append(gauge["flag"])
            res = fit.to_dict() | {"gauge": {k: v for k, v in gauge.items() if k != "level_tol"},
                                   "review": review, "segmentation": seg, "n_frames": int(len(frames)),
                                   "dem_blockiness": round(_dem_blockiness(terr.dems[0]), 3),
                                   "camera": o["camera"], "estimate": est, "camera_model": cm}
            if res["dem_blockiness"] > 0.3:
                res["flags"].append("DEM near the camera looks resampled from coarse data, not 1 m lidar")
            res["vertical_datum"] = vertical_datum(o["camera"].get("stateAbrv"))
            res["tatc"] = tatc_record(cam_id, o["camera"], fit, terr, catalog or {}, table_datum)
            (odir / "height.json").write_text(json.dumps(res, indent=2, default=float))
            if fit.available:
                _figure(meds[0], fit, terr, cam, lat, lon, f"{cam_id} {ed.name}", odir / "height_fit.png")
            row |= {k: res[k] for k in ("available", "note")}
            row |= {"tatc_ground": res["tatc"]["ground"], "tatc_height": res["tatc"].get("height"),
                    "tatc_height_lo": (res["tatc"].get("height_interval") or [None, None])[0],
                    "tatc_height_hi": (res["tatc"].get("height_interval") or [None, None])[1],
                    "camera_elev": res["tatc"].get("camera_elev"),
                    "table_vertical_datum": res["tatc"]["table_vertical_datum"],
                    "dem_vertical_datum": res["vertical_datum"], "tatc_flag": res["tatc"].get("flag"),
                    "height_above_ground_m": res["height_above_ground_m"]}
            row |= {"A_lo": res["height_above_ground_interval_m"][0],
                    "A_hi": res["height_above_ground_interval_m"][1],
                    "over_water": res["over_water"], "ground_relief_m": res["ground_relief_m"],
                    "height_above_water_m": res["height_above_water_m"], "iou": res["iou"],
                    "shoreline_f": res["shoreline_f"],
                    "dem_blockiness": res["dem_blockiness"],
                    "H_lo": res["height_interval_m"][0], "H_hi": res["height_interval_m"][1],
                    "dx": res["camera_offset_m"][0], "dy": res["camera_offset_m"][1],
                    "dyaw": res["yaw_correction_deg"], "water_vs_dem_m": None if not fit.available
                    else round(fit.z_w - fit.z_w_ref, 2),
                    "water_source": res["water_level_source"], "gauge_level_m": gauge.get("median_m"),
                    "gauge_tol_m": gauge.get("tolerance_m"),
                    "gauge_vs_dem_m": None if gauge.get("median_m") is None or not fit.available
                    else round(gauge["median_m"] - fit.z_w_ref, 2),
                    "gauge_spread_m": None if gauge.get("p90_m") is None
                    else round(gauge["p90_m"] - gauge["p10_m"], 2),
                    "gauge_note": gauge.get("reason") or gauge.get("note"),
                    "reviewed": bool(review), "orientation_yaw": round(cam.yaw % 360, 1),
                    "yaw_check_best": (res.get("yaw_check") or {}).get("best_yaw_deg"),
                    "yaw_check_prefers_other": (res.get("yaw_check") or {}).get("prefers_other"),
                    "flags": " | ".join(res["flags"])}
        except Exception as e:  # noqa: BLE001 - report and continue with the next epoch
            log.exception("%s %s failed", cam_id, ed.name)
            row |= {"available": False, "note": f"error: {e}"}
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
    return rows


def _figure(img, fit, terr, cam, lat, lon, title, path):
    import cv2

    from .report import plots
    plt = plots.plt
    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0])

    # (a) image: segmented water and the predicted water outline at the best fit
    ax = fig.add_subplot(gs[0])
    h, w = img.shape[:2]
    obs = cv2.resize(fit.obs_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    pred = cv2.resize(fit.pred_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    base = img.astype(float) / 255
    base[obs] = 0.55 * base[obs] + 0.45 * np.array([0.0, 0.72, 0.58])
    ax.imshow(base)
    ax.contour(pred.astype(float), levels=[0.5], colors=[plots.SLOTS[1]], linewidths=1.6)
    ax.set_title("segmented water (aqua)\nwater predicted by the fit (orange outline)", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)

    # (b) map: DEM shading, water at the fitted level, camera positions and view wedge
    ax = fig.add_subplot(gs[1])
    dem = terr.dems[0]
    r = 150.0
    c0 = int((terr.x0 - r - dem.x0) / dem.res)
    r0 = int((dem.y0 - (terr.y0 + r)) / dem.res)
    n = int(2 * r / dem.res)
    z = dem.z[r0:r0 + n, c0:c0 + n]
    gy, gx = np.gradient(z)
    shade = np.clip(0.6 + 0.4 * (-gx - gy) / np.sqrt(2) / np.hypot(1, np.hypot(gx, gy)) * 3, 0, 1)
    rgb = np.dstack([shade] * 3) * 0.85 + 0.15
    wet = z <= fit.z_w
    rgb[wet] = 0.5 * rgb[wet] + 0.5 * np.array([0.0, 0.72, 0.58])
    ax.imshow(rgb, extent=[-r, r, -r, r])
    yaw = cam.yaw + fit.dyaw
    for a in (yaw - cam.hfov / 2, yaw + cam.hfov / 2):
        b = np.radians(a + terr.grid_bearing)
        ax.plot([fit.dx, fit.dx + 130 * np.sin(b)], [fit.dy, fit.dy + 130 * np.cos(b)],
                color=plots.SLOTS[1], lw=1.2)
    ax.plot(0, 0, marker="^", color=plots.TEXT, ms=8, ls="none", label="NIMS location")
    ax.plot(fit.dx, fit.dy, marker="^", color=plots.SLOTS[1], ms=9, ls="none", mec="white", mew=1,
            label=f"fitted ({fit.dx:+.0f}, {fit.dy:+.0f}) m, ground {fit.ground_at_camera:.1f} m")
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"1 m DEM\nwater at {fit.z_w:.2f} m (DEM water {fit.z_w_ref:.2f} m)", fontsize=9)
    ax.grid(False)

    # (c) height profile
    ax = fig.add_subplot(gs[2])
    ok = (fit.profile_iou > -0.5) & np.isfinite(fit.profile_A)
    if np.isfinite(fit.A_lo):
        ax.axvspan(fit.A_lo, fit.A_hi, color=plots.SLOTS[1], alpha=0.12, lw=0, label="reported interval")
    ax.plot(fit.profile_A[ok], fit.profile_iou[ok], color=plots.SLOTS[0], lw=0, marker="o", ms=5,
            label="profiled solutions")
    ax.axvline(fit.A, color=plots.TEXT, lw=1)
    ax.set_xlabel("height above the ground under the camera (m)")
    ax.set_ylabel("score (shoreline F x IoU - position prior)")
    ax.set_title(f"{fit.note}: above ground {fit.A:.1f} m [{fit.A_lo:.1f}, {fit.A_hi:.1f}]\n"
                 f"above water {fit.H:.1f} m; IoU {fit.iou:.3f}, shoreline F {fit.shore_f:.3f}", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def update_summary(path: Path, rows: list[dict]) -> None:
    """Put the rows of the cameras just run into the summary, in place of any earlier rows of
    those cameras. The rows of all other cameras are kept as they are in the file."""
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)      # text: written back unchanged
        old = old[~old["camId"].isin(new["camId"])]
        if len(old):
            new = pd.concat([old, new.astype(object)], ignore_index=True)
    new.to_csv(path, index=False)


def _init(threads: int):
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        import cv2
        cv2.setNumThreads(threads)
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass


def _run(args_tuple):
    return analyze(*args_tuple)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cam_ids", nargs="*")
    ap.add_argument("--cams", help="file with one camId per line")
    ap.add_argument("--source", default="outputs_all")
    ap.add_argument("--fallback", default="outputs_final")
    ap.add_argument("--out", default="outputs_height")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tatc-table", default=str(TATC_TABLE),
                    help="TAT-C HIVIS table whose ground elevations the heights are given against")
    ap.add_argument("--yaw-check", action=argparse.BooleanOptionalAction, default=False,
                    help="also scan the shoreline match over all yaws (a diagnostic; slower, same heights)")
    ap.add_argument("--no-gauge", action="store_true",
                    help="bound the water level by the lidar water surface only, not the NWIS gauge")
    a = ap.parse_args(argv)
    cams = list(a.cam_ids)
    if a.cams:
        cams += [c.strip() for c in Path(a.cams).read_text().splitlines() if c.strip()]
    if not cams:
        cams = sorted(d.name for d in Path(a.fallback).iterdir() if d.is_dir())
    settings = replace(Settings(), progress=False, cpu_workers=shared_workers(a.workers)).ensure()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    catalog = catalog_ground(Path(a.tatc_table) if a.tatc_table else None)
    table_datum = table_vertical_datum(Path(a.tatc_table).parents[1] / "hivis.yml") if a.tatc_table else AS_PUBLISHED
    print(f"TAT-C table ground datum: {table_datum}")
    if not catalog:
        print(f"TAT-C table not found ({a.tatc_table}); heights use the 1 m DEM at the NIMS positions")
    jobs = [(c, settings, Path(a.source), Path(a.fallback) if a.fallback else None, out, catalog, table_datum,
             not a.no_gauge, a.yaw_check) for c in cams]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(4,)) as ex:
        futs = {ex.submit(_run, j): j[0] for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                got = f.result()
            except Exception as e:  # noqa: BLE001
                got = [{"camId": futs[f], "available": False, "note": f"error: {e}"}]
            for r in got:
                print(f"[{k}/{len(jobs)}] {r['camId']} {r.get('epoch', '')}: "
                      f"tatc height {r.get('tatc_height')} [{r.get('tatc_height_lo')}, {r.get('tatc_height_hi')}] "
                      f"(ground {r.get('tatc_ground')}), above fitted ground {r.get('height_above_ground_m')}, "
                      f"above water {r.get('height_above_water_m')} "
                      f"IoU={r.get('iou')} water from {r.get('water_source')} "
                      f"(gauge {r.get('gauge_level_m')} +- {r.get('gauge_tol_m')}, vs lidar {r.get('gauge_vs_dem_m')}) "
                      f"{r.get('note')} ({r.get('seconds')} s)", flush=True)
            update_summary(out / "height_summary.csv", got)


if __name__ == "__main__":
    main()
