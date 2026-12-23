"""End-to-end orientation analysis for one camera."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .api.http import Http
from .api.nims import NimsClient
from .api.nldi import NldiClient
from .api.weather import WeatherClient
from .config import Settings
from .evidence import (gravity, illumination_stats, metadata_prior, shadow_vp, skyline_dem,
                       sun_detect)
from .evidence.base import Context, Evidence
from .fusion.calibrate import build_observations, calibrate
from .fusion.posterior import fuse
from .geometry.camera import Camera
from .ingest.cache import read_rgb, to_gray
from .ingest.epochs import detect_epochs
from .ingest.sampler import fetch_camera, summarize_manifest
from .preprocess.masks import Masks, overlay_mask, static_saturation
from .preprocess.segment import segment_sky_water
from .preprocess.shading import compute_shading
from .report import plots
from .report.basemap import imagery_patch
from .report.writer import write_json

log = logging.getLogger(__name__)

MIN_CLEAR_FRAMES = 40
MIN_CLEAR_DAYS = 3


def _load_frames(paths: list[str], width: int, workers: int = 8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda p: read_rgb(p, width), paths))


def _native_size(path: str) -> tuple[int, int] | None:
    img = read_rgb(path)
    return None if img is None else (img.shape[1], img.shape[0])


def _median_images(frames: pd.DataFrame, n_groups: int = 3, per_group: int = 12) -> list[np.ndarray]:
    """Native-resolution per-pixel medians of bright clear frames, split chronologically."""
    clear = frames[(frames["day_type"] == "clear")]
    if clear.empty:
        clear = frames
    # frames near each day's maximum sun elevation
    clear = clear[clear["sun_el"] >= 0.6 * clear.groupby("date_local")["sun_el"].transform("max")]
    days = sorted(clear["date_local"].unique())
    out = []
    for chunk in np.array_split(np.array(days, dtype=object), min(n_groups, max(1, len(days)))):
        sub = clear[clear["date_local"].isin(list(chunk))]
        if sub.empty:
            continue
        sub = sub.iloc[np.linspace(0, len(sub) - 1, min(per_group, len(sub))).astype(int)]
        imgs = [im for im in (read_rgb(p) for p in sub["path"]) if im is not None]
        if not imgs:
            continue
        shape = imgs[0].shape
        imgs = [im for im in imgs if im.shape == shape]
        out.append(np.median(np.stack(imgs), axis=0).astype(np.uint8))
    return out


def analyze_camera(cam_id: str, settings: Settings | None = None, use_prior: bool = True,
                   refresh: bool = False, make_plots: bool = True) -> list[dict]:
    settings = (settings or Settings()).ensure()
    http = Http(min_interval={"api.waterdata.usgs.gov": settings.min_interval_api,
                              "archive-api.open-meteo.com": 0.5, "api.water.usgs.gov": 0.25},
                default_interval=0.0)
    nims = NimsClient(settings, http)
    cam = nims.camera(cam_id)
    if cam is None:
        raise ValueError(f"unknown camId {cam_id}")
    log.info("%s: sampling and downloading frames", cam_id)
    man = fetch_camera(cam, settings, nims, WeatherClient(settings, http), http, refresh=refresh)
    if man.empty:
        raise RuntimeError(f"{cam_id}: no frames could be sampled")
    man = man[man["available"]].reset_index(drop=True)
    msum = summarize_manifest(man)

    flow = None
    if cam.get("nwisId"):
        try:
            flow = NldiClient(settings, http).flow_info(str(cam["nwisId"]), float(cam["lat"]), float(cam["lng"]))
        except Exception as e:  # noqa: BLE001
            log.warning("%s: NLDI lookup failed: %s", cam_id, e)

    # ---- load frames (analysis resolution), group by native size ---------------
    log.info("%s: loading %d frames", cam_id, len(man))
    sizes = {}
    for d, g in man.groupby("date_local"):
        sizes[d] = _native_size(g["path"].iloc[len(g) // 2])
    man["native_size"] = man["date_local"].map(sizes)
    man = man[man["native_size"].notna()].reset_index(drop=True)
    imgs = _load_frames(man["path"].tolist(), settings.analysis_width, settings.download_workers)
    ok = [i for i, im in enumerate(imgs) if im is not None]
    man = man.iloc[ok].reset_index(drop=True)
    imgs = [imgs[i] for i in ok]

    results = []
    out_root = settings.output_dir / cam_id
    epoch_no = 0
    for nsize, idx in man.groupby("native_size").groups.items():
        sub = man.loc[idx].reset_index(drop=True)
        sub_imgs = [imgs[i] for i in idx]
        hset = {im.shape for im in sub_imgs}
        if len(hset) > 1:
            shape = max(hset, key=lambda s: sum(im.shape == s for im in sub_imgs))
            keep = [i for i, im in enumerate(sub_imgs) if im.shape == shape]
            sub, sub_imgs = sub.iloc[keep].reset_index(drop=True), [sub_imgs[i] for i in keep]
        rgb_all = np.stack(sub_imgs)
        gray_all = np.stack([to_gray(im) for im in sub_imgs])
        ov = overlay_mask(gray_all)

        # ---- view epochs from per-day medians -----------------------------------
        day_meds = {}
        for d, g in sub.groupby("date_local"):
            gi = g.index[g["sun_el"] > 5].to_numpy()
            if len(gi) == 0:
                gi = g.index.to_numpy()
            day_meds[d] = np.median(gray_all[gi], axis=0).astype(np.uint8)
        epochs, ediag = detect_epochs(day_meds, mask=~ov)
        for ep in epochs:
            fi = sub.index[sub["date_local"].isin(ep.days)].to_numpy()
            frames = sub.loc[fi].reset_index(drop=True)
            n_clear = int((frames["day_type"] == "clear").sum())
            n_cdays = frames.loc[frames["day_type"] == "clear", "date_local"].nunique()
            ep_info = {"index": epoch_no, "start": str(ep.start), "end": str(ep.end),
                       "days": [str(d) for d in sorted(ep.days)], "n_frames": int(len(frames)),
                       "n_clear_frames": n_clear, "native_size": list(nsize)}
            if n_clear < MIN_CLEAR_FRAMES or n_cdays < MIN_CLEAR_DAYS:
                log.info("%s epoch %d skipped (%d clear frames / %d days)", cam_id, epoch_no, n_clear, n_cdays)
                results.append({"camId": cam_id, "epoch": ep_info, "skipped": True})
                epoch_no += 1
                continue
            res = analyze_epoch(cam, settings, frames, rgb_all[fi], tuple(nsize), ov, flow, epoch_no,
                                use_prior, out_root / f"epoch{epoch_no}", make_plots)
            res["epoch"] = ep_info
            res["sampling"] = msum
            res["epoch_detection"] = ediag
            write_json(out_root / f"epoch{epoch_no}" / "orientation.json", res)
            results.append(res)
            epoch_no += 1
    return results


def analyze_epoch(cam: dict, settings: Settings, frames: pd.DataFrame, rgb: np.ndarray,
                  native_size: tuple[int, int], overlay: np.ndarray, flow, epoch_no: int,
                  use_prior: bool, out_dir: Path, make_plots: bool) -> dict:
    cam_id = cam["camId"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = Context(cam=cam, settings=settings, frames=frames, rgb=rgb, native_size=native_size,
                  flow=flow, epoch_index=epoch_no)
    log.info("%s epoch %d: preprocessing (%d frames)", cam_id, epoch_no, len(frames))

    # ---- masks and segmentation --------------------------------------------------
    ctx.medians = _median_images(frames)
    W, H = native_size
    h, w = rgb.shape[1:3]
    sky_n, water_n, seg_src = segment_sky_water(ctx.medians) if ctx.medians else (
        np.zeros((H, W), bool), np.zeros((H, W), bool), "none")
    import cv2
    rs = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)  # noqa: E731
    ss = static_saturation(rgb, overlay)
    ctx.masks = Masks(overlay=overlay, static_sat=ss, sky=rs(sky_n) & ~overlay, water=rs(water_n) & ~overlay,
                      seg_source=seg_src)
    lit = ctx.clear & (frames["sun_el"].to_numpy() > 15)
    ctx.shading = compute_shading(rgb, ctx.masks.ground, lit, groups=frames["date_local"].astype(str).to_numpy())

    # ---- evidence ------------------------------------------------------------------
    e6, prior = gravity.run(ctx)
    ctx.prior = prior
    e1 = metadata_prior.run(ctx)
    e2, e3 = sun_detect.run(ctx)
    e4 = illumination_stats.run(ctx)
    e5 = shadow_vp.run(ctx)

    obs = build_observations(e2.observations, e3.observations)
    calib = calibrate(obs, W, H, prior)
    e7 = skyline_dem.run(ctx, calib)   # after calibration: uses its geometry when accepted
    cal_ev = Evidence("E2E3_sun_glint_calibration", calib.accepted, params=calib.to_dict(),
                      note="accepted" if calib.accepted else f"not accepted: {calib.reason}")
    if calib.accepted:
        from .geometry.circular import vonmises_ll
        cal_ev.ll_yaw = vonmises_ll(ctx.grid, calib.camera.yaw, max(calib.sd.get("yaw", 1.0), 1.0))
    evidence = [e1, e4, e5, e7]
    # fuse() adds the calibration term itself from `calib`
    est = fuse(ctx.grid, evidence, calib, prior, use_prior=use_prior)
    est.modules[cal_ev.name] = cal_ev.summary(ctx.grid)
    estd = est.to_dict()

    if calib.accepted:
        final_cam = Camera(est.yaw, calib.camera.pitch, calib.camera.roll, calib.camera.f, W, H,
                           k1=calib.camera.k1)
    else:
        final_cam = Camera.from_hfov(est.yaw, est.pitch, est.roll, est.hfov, W, H)

    stated = metadata_prior.stated_azimuth(cam.get("camDesc") or "")
    result = {
        "camera": {k: cam.get(k) for k in ("camId", "nwisId", "camName", "camDesc", "lat", "lng", "tz", "stateAbrv")},
        "run": {"use_metadata_prior": use_prior, "segmentation": seg_src,
                "analysis_size": [w, h], "version": "0.1.0"},
        "estimate": estd,
        "camera_model": final_cam.to_dict(),
        "evidence": {
            e.name: {**e.summary(ctx.grid)} for e in [e1, e2, e3, e4, e5, e6, e7]
        } | {cal_ev.name: est.modules.get(cal_ev.name, cal_ev.summary(ctx.grid))},
        "modules_vs_final": est.modules,
        "validation": {
            "stated_azimuth_deg": stated,
            "error_vs_stated_deg": (None if stated is None else
                                    float(abs((est.yaw - stated + 180) % 360 - 180))),
        },
    }

    if make_plots:
        files = {}
        curves = {e.name: e.ll_yaw for e in [e1, e4, e5, e7] if e.available and e.ll_yaw is not None}
        if calib.accepted:
            curves[cal_ev.name] = cal_ev.ll_yaw
        try:
            files["polar"] = plots.polar_yaw(ctx.grid, curves, est.posterior, estd,
                                             f"{cam_id} (epoch {epoch_no})", out_dir / "yaw_evidence.png").name
            bg = ctx.medians[0] if ctx.medians else rgb[len(rgb) // 2]
            year = pd.Timestamp(frames["time"].iloc[-1]).year
            det = calib.inliers if calib.accepted else None
            files["sun_overlay"] = plots.sun_overlay(bg, final_cam, float(cam["lat"]), float(cam["lng"]), year,
                                                     out_dir / "sun_track_overlay.png", det).name
            if e7.diagnostics.get("fit") is not None:
                files["skyline"] = plots.skyline_match(bg, e7.diagnostics, (W, H), est.yaw,
                                                       f"{cam_id} (epoch {epoch_no}): terrain skyline (3DEP)",
                                                       out_dir / "skyline_match.png").name
            if e4.available:
                files["illumination"] = plots.illumination_curves(e4.diagnostics, est.yaw,
                                                                  out_dir / "illumination_stats.png").name
            patch = imagery_patch(float(cam["lat"]), float(cam["lng"]), settings)
            bearings = {}
            if flow is not None:
                bearings["downstream flow (NHD)"] = flow.downstream_bearing_deg
            fm = plots.fov_map(patch, estd, out_dir / "fov_map.png",
                               f"{cam_id}: view wedge on USGS imagery", bearings)
            if fm:
                files["fov_map"] = fm.name
            _save_masks_png(ctx, out_dir / "masks.png")
            files["masks"] = "masks.png"
        except Exception as e:  # noqa: BLE001 - plots must not kill the analysis
            log.warning("%s: plotting failed: %s", cam_id, e)
        result["figures"] = files
    if calib.inliers is not None:
        calib.inliers.drop(columns=["group"], errors="ignore").to_csv(out_dir / "sun_glint_inliers.csv", index=False)
    return result


def _save_masks_png(ctx: Context, path: Path) -> None:
    import matplotlib.pyplot as plt
    m = ctx.masks
    base = ctx.rgb[len(ctx.rgb) // 2].astype(float) / 255
    over = base.copy()
    over[m.sky] = 0.5 * over[m.sky] + 0.5 * np.array([0.15, 0.49, 0.88])
    over[m.water] = 0.5 * over[m.water] + 0.5 * np.array([0.0, 0.72, 0.58])
    over[m.overlay] = 0.3 * over[m.overlay]
    over[m.static_sat] = [0.93, 0.27, 0.28]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    ax[0].imshow(over)
    ax[0].set_title(f"sky (blue) / water (aqua) / overlay (dark) / static-saturated (red) — {m.seg_source}")
    ax[1].imshow((ctx.shading.reference / ctx.shading.reference.max()) ** (1 / 2.2), cmap="gray")
    ax[1].set_title("lit reference (sunlit appearance)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
