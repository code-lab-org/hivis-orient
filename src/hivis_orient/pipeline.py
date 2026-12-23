"""End-to-end orientation analysis for one camera."""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from .api.http import Http
from .api.nims import NimsClient
from .api.nldi import NldiClient
from .api.weather import WeatherClient
from .config import S3_BASE, Settings
from .evidence import (gravity, illumination_stats, metadata_prior, shadow_vp, skyline_dem,
                       sun_detect)
from .evidence.base import Context, Evidence
from .fusion.calibrate import CalibResult, build_observations, calibrate
from .fusion.posterior import Estimate, fuse
from .geometry.camera import Camera
from .geometry.circular import angdiff
from .ingest.cache import read_rgb, to_gray
from .ingest.epochs import detect_epochs
from .ingest.sampler import fetch_camera, summarize_manifest
from .preprocess.masks import Masks, overlay_mask, resize_mask, static_saturation
from .preprocess.segment import segment_sky_water
from .preprocess.shading import compute_shading
from .report import plots
from .report.basemap import imagery_patch
from .report.writer import write_json

log = logging.getLogger(__name__)

class NoUsableFrames(RuntimeError):
    """The camera has no frames the pipeline can use (e.g. one image a day, or too little
    history); not an error worth retrying."""


MIN_CLEAR_FRAMES = 40
MIN_CLEAR_DAYS = 3

# every file analyze_epoch / analyze_camera may write to an epoch directory
EPOCH_FILES = ("orientation.json", "yaw_evidence.png", "sun_track_overlay.png", "illumination_stats.png",
               "skyline_match.png", "fov_map.png", "masks.png", "sun_glint_inliers.csv")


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
    k = settings.throttle_scale
    http = Http(min_interval={"api.waterdata.usgs.gov": settings.nims_interval * k,
                              "archive-api.open-meteo.com": 0.5 * k, "api.water.usgs.gov": 0.25 * k,
                              urlparse(S3_BASE).netloc: settings.min_interval_s3 * k},
                default_interval=0.0)
    nims = NimsClient(settings, http)
    cam = nims.camera(cam_id)
    if cam is None:
        raise ValueError(f"unknown camId {cam_id}")
    log.info("%s: sampling and downloading frames", cam_id)
    man = fetch_camera(cam, settings, nims, WeatherClient(settings, http), http, refresh=refresh)
    if man.empty:
        raise NoUsableFrames(f"{cam_id}: no frames could be sampled (too few daylight frames per day, "
                             f"or too little history; see the log)")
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
    analysed = {r["epoch"]["index"] for r in results if not r.get("skipped")}
    if analysed:
        _remove_stale_epochs(out_root, analysed)
    else:
        # nothing loaded or every epoch was skipped, which a download or weather outage can
        # cause: keep the earlier results rather than delete them all
        log.warning("%s: no epoch analysed; keeping the results of earlier runs", cam_id)
    return results


def _remove_stale_epochs(out_root: Path, current: set[int]) -> None:
    """Delete the results of epochs an earlier run found and this one did not, which would
    otherwise stay in summary.csv. Only files this package writes are removed."""
    for d in sorted(out_root.glob("epoch*")):
        m = re.fullmatch(r"epoch(\d+)", d.name)
        if not m or int(m[1]) in current or not d.is_dir():
            continue
        log.info("removing results of a previous run: %s", d)
        for name in EPOCH_FILES:
            (d / name).unlink(missing_ok=True)
        if not any(d.iterdir()):
            d.rmdir()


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
    ss = static_saturation(rgb, overlay)
    ctx.masks = Masks(overlay=overlay, static_sat=ss, sky=resize_mask(sky_n, w, h) & ~overlay,
                      water=resize_mask(water_n, w, h) & ~overlay,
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
    est = fuse(ctx.grid, [e1, e4, e5, e7], calib, prior, use_prior=use_prior)
    estd = est.to_dict()
    # report the likelihoods as fused (systematic errors applied), plus the calibration
    reported = {e.name: e for e in [e1, e2, e3, e4, e5, e6, e7]} | {e.name: e for e in est.evidence}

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
        "evidence": {name: e.summary(ctx.grid) for name, e in reported.items()},
        "modules_vs_final": est.modules,
        "validation": {
            "stated_azimuth_deg": stated,
            "error_vs_stated_deg": None if stated is None else float(angdiff(est.yaw, stated)),
        },
    }

    if make_plots:
        result["figures"] = _save_figures(ctx, est, final_cam, calib, e4, e7, out_dir)
    if calib.inliers is not None:
        calib.inliers.drop(columns=["group"], errors="ignore").to_csv(out_dir / "sun_glint_inliers.csv", index=False)
    return result


def _save_figures(ctx: Context, est: Estimate, final_cam: Camera, calib: CalibResult, e4: Evidence,
                  e7: Evidence, out_dir: Path) -> dict[str, str]:
    """Write the diagnostic figures; returns {key: file name}. A figure that fails is logged
    and skipped: it must not stop the analysis or the other figures."""
    cam_id, lat, lon = ctx.cam["camId"], float(ctx.cam["lat"]), float(ctx.cam["lng"])
    label = f"{cam_id} (epoch {ctx.epoch_index})"
    estd = est.to_dict()
    bg = ctx.medians[0] if ctx.medians else ctx.rgb[len(ctx.rgb) // 2]

    def polar():
        curves = {e.name: e.ll_yaw for e in est.evidence if e.available and e.ll_yaw is not None}
        return plots.polar_yaw(ctx.grid, curves, est.posterior, estd, label, out_dir / "yaw_evidence.png")

    def sun_overlay():
        year = pd.Timestamp(ctx.frames["time"].iloc[-1]).year
        return plots.sun_overlay(bg, final_cam, lat, lon, year, out_dir / "sun_track_overlay.png",
                                 calib.inliers if calib.accepted else None)

    def skyline():
        return plots.skyline_match(bg, e7.diagnostics, ctx.native_size, est.yaw,
                                   f"{label}: terrain skyline (3DEP)", out_dir / "skyline_match.png")

    def illumination():
        return plots.illumination_curves(e4.diagnostics, est.yaw, out_dir / "illumination_stats.png")

    def fov_map():
        bearings = {} if ctx.flow is None else {"downstream flow (NHD)": ctx.flow.downstream_bearing_deg}
        return plots.fov_map(imagery_patch(lat, lon, ctx.settings), estd, out_dir / "fov_map.png",
                             f"{cam_id}: view wedge on USGS imagery", bearings)

    def masks():
        return _save_masks_png(ctx, out_dir / "masks.png")

    draw = {"polar": polar, "sun_overlay": sun_overlay}
    if e7.diagnostics.get("fit") is not None:
        draw["skyline"] = skyline
    if e4.available:
        draw["illumination"] = illumination
    draw |= {"fov_map": fov_map, "masks": masks}
    files = {}
    for key, fn in draw.items():
        try:
            path = fn()
        except Exception as e:  # noqa: BLE001
            log.warning("%s: figure %s failed: %s", label, key, e)
            plots.plt.close("all")      # the failed figure is still open
            continue
        if path is not None:            # no imagery for fov_map
            files[key] = path.name
    return files


def _save_masks_png(ctx: Context, path: Path) -> Path:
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
    return path
