"""End-to-end orientation analysis for one camera."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd

from . import __version__
from .api.http import Http
from .api.nims import NimsClient
from .api.nldi import flow_info
from .api.weather import WeatherClient
from .config import S3_BASE, Settings
from .evidence import (gravity, illumination_stats, metadata_prior, shadow_vp, skyline_dem,
                       sun_detect)
from .evidence.base import Context, Evidence, GeometryPrior
from .evidence.pitch_bounds import level_check, level_flag
from .fusion.calibrate import CalibResult, build_observations, calibrate
from .fusion.posterior import Estimate, fuse
from .fusion.reliability import aspect_class, for_settings
from .fusion.transfer import Carried, carry
from .geometry.camera import Camera
from .geometry.circular import angdiff
from .ingest.cache import native_size, read_frames, to_gray
from .ingest.epochs import detect_epochs
from .ingest.sampler import append_to_manifest, fetch_camera, summarize_manifest, targeted_frames
from .preprocess.masks import Masks, overlay_mask, resize_mask, static_saturation
from .preprocess.medians import median_images
from .preprocess.segment import segment_sky_water
from .preprocess.shading import compute_shading
from .report.figures import save_figures
from .report.writer import save_likelihoods, write_json

log = logging.getLogger(__name__)


class NoUsableFrames(RuntimeError):
    """The camera has no frames the pipeline can use (e.g. one image a day, or too little
    history); not an error worth retrying."""


MIN_CLEAR_FRAMES = 40
MIN_CLEAR_DAYS = 3

# every file analyze_epoch / analyze_camera may write to an epoch directory
EPOCH_FILES = ("orientation.json", "yaw_evidence.png", "sun_track_overlay.png", "illumination_stats.png",
               "skyline_match.png", "fov_map.png", "masks.png", "sun_glint_inliers.csv", "likelihoods.npz")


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
    if "resampled" not in man:
        man["resampled"] = False
    man["resampled"] = man["resampled"].fillna(False).astype(bool)
    msum = summarize_manifest(man)
    weather = WeatherClient(settings, http)

    def resampler(in_view, first, last, exclude):
        return targeted_frames(cam, settings, nims, weather, http, in_view, first, last, exclude,
                               max_days=settings.resample_max_days)

    if settings.reviewed_positions:
        cam = _reviewed_position(cam, nims)
    flow = flow_info(cam, settings, http, log)     # NLDI, else NHD high-resolution flowlines

    # ---- load frames (analysis resolution), group by native size ---------------
    log.info("%s: loading %d frames", cam_id, len(man))
    sizes = {}
    for d, g in man.groupby("date_local"):
        sizes[d] = native_size(g["path"].iloc[len(g) // 2])
    man["native_size"] = man["date_local"].map(sizes)
    man = man[man["native_size"].notna()].reset_index(drop=True)
    imgs = read_frames(man["path"].tolist(), settings.analysis_width, settings.cpu_workers)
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
        ov = overlay_mask(gray_all, settings.cpu_workers)

        # ---- view epochs from per-day medians -----------------------------------
        day_meds = {}
        for d, g in sub.groupby("date_local"):
            gi = g.index[g["sun_el"] > 5].to_numpy()
            if len(gi) == 0:
                gi = g.index.to_numpy()
            day_meds[d] = np.median(gray_all[gi], axis=0).astype(np.uint8)
        epochs, ediag = detect_epochs(day_meds, mask=~ov)
        works = []                                  # (evidence, epoch description, its days)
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
            works.append((epoch_evidence(cam, settings, frames, rgb_all[fi], tuple(nsize), ov, flow, epoch_no,
                                         resampler=resampler), ep_info, ep.days))
            epoch_no += 1

        # ---- fuse; epochs without a calibration get it from the ones that have one -----
        carried = _carry_between(works, day_meds, use_prior, ~ov, settings.cpu_workers)
        for work, ep_info, _ in works:
            i = ep_info["index"]
            res = finish_epoch(work, use_prior, out_root / f"epoch{i}", make_plots, carried.get(i))
            res["epoch"] = ep_info
            res["sampling"] = msum
            res["epoch_detection"] = ediag
            write_json(out_root / f"epoch{i}" / "orientation.json", res)
            results.append(res)
    results.sort(key=lambda r: r["epoch"]["index"])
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


@dataclass
class EpochEvidence:
    """What :func:`epoch_evidence` finds in one view epoch, ready to fuse."""
    ctx: Context
    prior: GeometryPrior
    e1: Evidence
    e2: Evidence
    e3: Evidence
    e4: Evidence
    e5: Evidence
    e6: Evidence
    e7: Evidence
    calib: CalibResult
    context: dict

    def fuse(self, use_prior: bool, carried: Carried | None = None) -> Estimate:
        return fuse(self.ctx.grid, [self.e1, self.e4, self.e5, self.e7], self.calib, self.prior,
                    use_prior=use_prior, reliability=self.ctx.reliability, context=self.context, carried=carried)


def _carry_between(works: list, day_meds: dict, use_prior: bool, mask: np.ndarray, workers: int) -> dict:
    """{epoch index: orientation carried over from the best-matching class A epoch}."""
    if len(works) < 2:
        return {}
    sources = [w for w in works if w[0].calib.accepted and w[0].fuse(use_prior).confidence == "A"]
    out: dict[int, Carried] = {}
    for work, info, days in works:
        found = [carry(s_info["index"], s.calib, {d: day_meds[d] for d in s_days}, {d: day_meds[d] for d in days},
                       mask, workers) for s, s_info, s_days in sources if s is not work]
        found = [c for c in found if c is not None]
        if found:
            c = out[info["index"]] = max(found, key=lambda c: c.n_inliers)
            log.info("%s epoch %d: epoch %d's calibration gives yaw %.1f (%d of %d day pairs agree)",
                     work.ctx.cam["camId"], info["index"], c.source, c.camera.yaw, c.n_pairs, c.n_compared)
    return out


def epoch_evidence(cam: dict, settings: Settings, frames: pd.DataFrame, rgb: np.ndarray,
                   native_size: tuple[int, int], overlay: np.ndarray, flow, epoch_no: int,
                   resampler=None) -> EpochEvidence:
    """Everything one view epoch says about its orientation on its own."""
    cam_id = cam["camId"]
    ctx = Context(cam=cam, settings=settings, frames=frames, rgb=rgb, native_size=native_size,
                  flow=flow, epoch_index=epoch_no, reliability=for_settings(settings))
    log.info("%s epoch %d: preprocessing (%d frames)", cam_id, epoch_no, len(frames))

    # ---- masks and segmentation --------------------------------------------------
    ctx.medians = median_images(frames)
    W, H = native_size
    h, w = rgb.shape[1:3]
    sky_n, water_n, seg_src = segment_sky_water(ctx.medians) if ctx.medians else (
        np.zeros((H, W), bool), np.zeros((H, W), bool), "none")
    ss = static_saturation(rgb, overlay)
    ctx.masks = Masks(overlay=overlay, static_sat=ss, sky=resize_mask(sky_n, w, h) & ~overlay,
                      water=resize_mask(water_n, w, h) & ~overlay,
                      seg_source=seg_src)
    lit = ctx.clear & (frames["sun_el"].to_numpy() > 15)
    ctx.shading = compute_shading(rgb, ctx.masks.ground, lit, groups=frames["date_local"].astype(str).to_numpy(),
                                  workers=settings.cpu_workers)

    # ---- evidence ------------------------------------------------------------------
    e6, prior = gravity.run(ctx)
    ctx.prior = prior
    e1 = metadata_prior.run(ctx)
    e2, e3 = sun_detect.run(ctx)
    e4 = illumination_stats.run(ctx)
    e5 = shadow_vp.run(ctx)

    obs = build_observations(e2.observations, e3.observations)
    calib = calibrate(obs, W, H, prior)
    if resampler is not None and settings.resample_track and calib.wants_more_data:
        calib, e2, e3 = _resample(ctx, calib, e2, e3, prior, resampler)
    e7 = skyline_dem.run(ctx, calib)   # after calibration: uses its geometry when accepted
    context = epoch_context(ctx, e4, e5, e7)
    return EpochEvidence(ctx, prior, e1, e2, e3, e4, e5, e6, e7, calib, context)


def finish_epoch(work: EpochEvidence, use_prior: bool, out_dir: Path, make_plots: bool,
                 carried: Carried | None = None) -> dict:
    """Fuse an epoch's evidence, and write its curves and figures to ``out_dir``."""
    ctx, calib, cam = work.ctx, work.calib, work.ctx.cam
    e1, e2, e3, e4, e5, e6, e7 = work.e1, work.e2, work.e3, work.e4, work.e5, work.e6, work.e7
    W, H = ctx.native_size
    h, w = ctx.rgb.shape[1:3]
    out_dir.mkdir(parents=True, exist_ok=True)
    est = work.fuse(use_prior, carried)
    # report the likelihoods as fused (systematic errors applied), plus the calibration
    reported = {e.name: e for e in [e1, e2, e3, e4, e5, e6, e7]} | {e.name: e for e in est.evidence}

    fitted = calib.camera if calib.accepted else carried.camera if carried is not None else None
    if fitted is not None:
        final_cam = Camera(est.yaw, fitted.pitch, fitted.roll, fitted.f, W, H, k1=fitted.k1)
    else:
        final_cam = Camera.from_hfov(est.yaw, est.pitch, est.roll, est.hfov, W, H)

    level = level_check(final_cam.scaled(w, h), ctx.masks.sky, ctx.masks.water, ctx.masks.overlay)
    if (warning := level_flag(level)) is not None:
        est.flags.append(warning)
    estd = est.to_dict()

    stated = metadata_prior.stated_azimuth(cam.get("camDesc") or "")
    result = {
        "camera": {k: cam.get(k) for k in ("camId", "nwisId", "camName", "camDesc", "lat", "lng", "tz", "stateAbrv")}
        | {k: cam[k] for k in ("position_source", "nims_lat", "nims_lng") if k in cam},
        "run": {"use_metadata_prior": use_prior, "segmentation": ctx.masks.seg_source,
                "analysis_size": [w, h], "version": __version__,
                "reliability": ctx.reliability.source},
        "context": work.context,
        "estimate": estd,
        "camera_model": final_cam.to_dict(),
        "level_check": level,
        "evidence": {name: e.summary(ctx.grid) for name, e in reported.items()},
        "modules_vs_final": est.modules,
        "validation": {
            "stated_azimuth_deg": stated,
            "error_vs_stated_deg": None if stated is None else float(angdiff(est.yaw, stated)),
        },
    }

    save_likelihoods(out_dir / "likelihoods.npz", ctx.grid, [e1, e4, e5, e7], est.posterior)
    if make_plots:
        result["figures"] = save_figures(ctx, est, final_cam, calib, e4, e7, out_dir)
    if calib.inliers is not None:
        calib.inliers.drop(columns=["group"], errors="ignore").to_csv(out_dir / "sun_glint_inliers.csv", index=False)
    return result


def epoch_context(ctx: Context, e4: Evidence, e5: Evidence, e7: Evidence) -> dict:
    """Scene features that choose each module's reliability bin (fusion/reliability.py),
    recorded so the reliabilities can be refitted from saved results."""
    m = ctx.masks
    W, H = ctx.native_size
    fr = ctx.frames
    clear = fr[fr["day_type"] == "clear"]
    gaps = pd.to_datetime(clear["time"], utc=True).sort_values().groupby(clear["date_local"]).diff()
    gap = gaps.dt.total_seconds().div(60).median()
    out = {
        "sky_frac": round(float(m.sky.mean()), 4), "water_frac": round(float(m.water.mean()), 4),
        "ground_frac": round(float(m.ground.mean()), 4), "aspect": aspect_class(W, H),
        "n_clear_frames": int(len(clear)), "n_clear_days": int(clear["date_local"].nunique()),
        "cadence_min": None if not np.isfinite(gap) else round(float(gap), 1),
        "prior_source": ctx.prior.source, "prior_pitch_deg": round(ctx.prior.pitch, 2),
        "prior_hfov_deg": round(ctx.prior.hfov, 2),
        "glare_used": bool(e4.params.get("glare_used", False)) if e4.available else False,
        "e5_n_segments": e5.params.get("n_segments"),
        "e7_used": e7.ll_yaw is not None,
    }
    if e7.ll_yaw is not None:
        out["e7_lens_robust"] = e7.params.get("systematic_sd_deg") is None
        out["e7_fit_ok"] = bool(e7.params.get("fit_ok", False))
    return out


def _in_view(ctx: Context, cam: Camera, kinds: set[str]):
    """``f(sun_az, sun_el) -> bool``: whether camera model ``cam`` (native size) puts the sun
    in the sky region, or its glint on the water, for each sun position."""
    W, H = ctx.native_size
    m = ctx.masks.resized(W, H)
    sky = cv2.dilate(m.sky.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)

    def hits(az, el, mask):
        uv, front = cam.project_azel(az, el)
        ok = cam.in_view(uv, front)
        u = np.clip(np.nan_to_num(uv[:, 0]).round().astype(int), 0, W - 1)
        v = np.clip(np.nan_to_num(uv[:, 1]).round().astype(int), 0, H - 1)
        return ok & mask[v, u]

    def f(az, el):
        az, el = np.asarray(az, float), np.asarray(el, float)
        out = np.zeros(len(az), bool)
        if "sun" in kinds and m.sky.any():
            out |= hits(az, el, sky) & (el > -1.0)
        if "glint" in kinds and m.water.any():
            out |= hits(az, -el, m.water) & (el > 2.0)
        return out
    return f


def _resample(ctx: Context, calib: CalibResult, e2: Evidence, e3: Evidence, prior, resampler):
    """Targeted re-sampling for a fit rejected only for want of data: fetch clear days of this
    epoch on which the fit predicts the sun or glint in view, detect on them, and calibrate
    again on all detections. The new frames are added to the manifest (a rerun uses them as
    ordinary frames, and does not re-sample)."""
    fr = ctx.frames
    if "resampled" in fr and fr["resampled"].astype(bool).any():
        return calib, e2, e3
    kinds = set(calib.inliers["kind"]) if calib.inliers is not None else {"sun", "glint"}
    dates = sorted(set(fr["date_local"]))
    try:
        extra = resampler(_in_view(ctx, calib.camera, kinds), dates[0], dates[-1], set(dates))
    except Exception as e:  # noqa: BLE001 - more data is a bonus; never fatal
        log.warning("%s: targeted re-sampling failed: %s", ctx.cam.get("camId"), e)
        return calib, e2, e3
    info = {"kinds": sorted(kinds), "days": 0, "frames": 0, "before": calib.to_dict()}
    if extra is None or extra.empty:
        calib.resampling = info | {"note": "no clear day with the sun or glint predicted in view"}
        return calib, e2, e3
    off = len(fr)
    x2, x3 = sun_detect.run(replace(ctx, frames=extra))

    def joined(old: pd.DataFrame | None, new: pd.DataFrame | None) -> pd.DataFrame:
        """Detections of the sampled frames and of the new ones (frame numbers kept apart)."""
        parts = [d for d in (old, None if new is None or new.empty else new.assign(frame=new["frame"] + off))
                 if d is not None and not d.empty]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    s_new, g_new = x2.observations, x3.observations
    s_all, g_all = joined(e2.observations, s_new), joined(e3.observations, g_new)
    W = ctx.native_size[0]
    s_all, g_all = sun_detect.drop_static(s_all, W), sun_detect.drop_static(g_all, W)
    new = calibrate(build_observations(s_all, g_all), *ctx.native_size, prior)
    info |= {"days": int(extra["date_local"].nunique()), "frames": int(len(extra)),
             "new_sun_detections": 0 if s_new is None else int(len(s_new)),
             "new_glint_detections": 0 if g_new is None else int(len(g_new)),
             "accepted_after": bool(new.accepted)}
    new.resampling = info
    append_to_manifest(ctx.settings, ctx.cam["camId"], extra)
    log.info("%s epoch %d: targeted re-sampling of %d frames on %d days -> calibration %s",
             ctx.cam.get("camId"), ctx.epoch_index, len(extra), info["days"],
             "accepted" if new.accepted else "still rejected")
    e2 = replace(e2, observations=s_all, available=len(s_all) > 0,
                 params={**e2.params, "n_detections": int(len(s_all))})
    e3 = replace(e3, observations=g_all, available=len(g_all) > 0,
                 params={**e3.params, "n_detections": int(len(g_all))})
    return new, e2, e3


def _reviewed_position(cam: dict, nims: NimsClient) -> dict:
    """``cam`` at its reviewed position, or a co-located camera's (same NIMS coordinates)."""
    from .reviews import reviewed_position
    try:
        others = nims.cameras()
    except Exception:  # noqa: BLE001
        others = []
    pos = reviewed_position(cam["camId"], float(cam["lat"]), float(cam["lng"]), others)
    if pos is None:
        return cam
    lat, lng, src = pos
    log.info("%s: using %s (%.6f, %.6f)", cam["camId"], src, lat, lng)
    return {**cam, "lat": lat, "lng": lng, "position_source": src,
            "nims_lat": cam["lat"], "nims_lng": cam["lng"]}
