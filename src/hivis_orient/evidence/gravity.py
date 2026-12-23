"""E6 – pitch, roll and field of view from single-image geometry.

Primary: GeoCalib (Veicht et al., ECCV 2024; github.com/cvg/GeoCalib), which predicts
gravity direction and focal length with uncertainties. It is run on a few median
images of the epoch and combined by inverse-variance weighting.
Cross-check / fallback: vertical vanishing point from near-vertical LSD segments
(RANSAC), giving pitch and roll for the prior focal length.
Conventions are converted to this package's (see geometry.camera).
"""
from __future__ import annotations

import logging
from functools import lru_cache

import cv2
import numpy as np

from ..geometry.camera import focal_from_hfov, gravity_from_vertical_vp, hfov_from_focal
from .base import Context, Evidence, GeometryPrior

log = logging.getLogger(__name__)


def _import_geocalib():
    import torch
    # Recent PyTorch releases dropped TorchScript (torch.jit.script), which GeoCalib applies
    # as a decorator at import time. Scripting is only an optimization, so run eagerly.
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn=None, *a, **k: fn
    import geocalib
    return geocalib


@lru_cache(maxsize=1)
def _geocalib():
    return _import_geocalib().GeoCalib()


@lru_cache(maxsize=1)
def geocalib_available() -> bool:
    try:
        _import_geocalib()
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("GeoCalib unavailable (%s: %s); E6 falls back to vanishing points / priors",
                    type(e).__name__, e)
        return False


def run_geocalib(rgb: np.ndarray) -> dict:
    """Returns pitch/roll (this package's convention), hfov and their 1-sigma, in degrees."""
    import torch
    model = _geocalib()
    img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        res = model.calibrate(img)
    cam, grav = res["camera"], res["gravity"]
    roll, pitch = [float(np.degrees(v)) for v in grav.rp.reshape(-1, 2)[0].tolist()]
    f = float(cam.f.reshape(-1)[0]) if cam.f.numel() == 1 else float(cam.f.reshape(-1)[0])
    h, w = rgb.shape[:2]
    vfov = float(np.degrees(cam.vfov.reshape(-1)[0]))
    out = {
        # Converted with the empirically determined signs below.
        "pitch": GEOCALIB_PITCH_SIGN * pitch,
        "roll": GEOCALIB_ROLL_SIGN * roll,
        "hfov": hfov_from_focal(f, w),
        "vfov": vfov,
        "pitch_sd": float(np.degrees(res["pitch_uncertainty"].reshape(-1)[0])),
        "roll_sd": float(np.degrees(res["roll_uncertainty"].reshape(-1)[0])),
        "vfov_sd": float(np.degrees(res["vfov_uncertainty"].reshape(-1)[0])),
    }
    # convert vfov sd to hfov sd (small-angle, same focal)
    out["hfov_sd"] = out["vfov_sd"] * out["hfov"] / max(out["vfov"], 1e-6)
    return out


# Sign conversion from GeoCalib to this package, determined empirically on a HIVIS frame:
# * pitch: cropping the bottom half (view tilted further down) gave -35 deg vs -6.5 deg for
#   the top half, so GeoCalib's pitch is negative when looking down, as here (+1).
# * roll: rotating the image content counter-clockwise by 8 deg raised GeoCalib's roll by
#   ~+9 deg; here positive roll means content appears rotated clockwise, so the sign flips (-1).
GEOCALIB_PITCH_SIGN = 1.0
GEOCALIB_ROLL_SIGN = -1.0


def vertical_vp(rgb: np.ndarray, exclude: np.ndarray | None = None, max_tilt_deg: float = 25.0,
                iters: int = 500, seed: int = 0) -> tuple[np.ndarray | None, int]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None, 0
    L = lines.reshape(-1, 4)
    d = L[:, 2:] - L[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    tilt = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))
    keep = (length > 0.04 * gray.shape[1]) & (tilt < max_tilt_deg)
    if exclude is not None:
        mid = ((L[:, :2] + L[:, 2:]) / 2).astype(int)
        keep &= ~exclude[np.clip(mid[:, 1], 0, gray.shape[0] - 1), np.clip(mid[:, 0], 0, gray.shape[1] - 1)]
    L, length = L[keep], length[keep]
    if len(L) < 6:
        return None, len(L)
    P1 = np.column_stack([L[:, :2], np.ones(len(L))])
    P2 = np.column_stack([L[:, 2:], np.ones(len(L))])
    lines_h = np.cross(P1, P2)
    lines_h /= np.linalg.norm(lines_h[:, :2], axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    best, best_score = None, -1.0
    mids = (L[:, :2] + L[:, 2:]) / 2
    dirs = (L[:, 2:] - L[:, :2]) / length[:, None]
    for _ in range(iters):
        i, j = rng.choice(len(L), 2, replace=False)
        vp = np.cross(lines_h[i], lines_h[j])
        if np.linalg.norm(vp) < 1e-12:
            continue
        w = vp[None, :2] - vp[2] * mids
        wn = np.linalg.norm(w, axis=1) + 1e-12
        sin_e = np.abs(dirs[:, 0] * w[:, 1] - dirs[:, 1] * w[:, 0]) / wn
        inl = sin_e < np.sin(np.radians(1.5))
        score = float(length[inl].sum())
        if score > best_score:
            best, best_score, best_inl = vp, score, inl
    if best is None or best_inl.sum() < 5:
        return None, 0
    # least-squares refinement: smallest singular vector of inlier lines
    _, _, vt = np.linalg.svd(lines_h[best_inl] * length[best_inl, None])
    return vt[-1], int(best_inl.sum())


def run(ctx: Context) -> tuple[Evidence, GeometryPrior]:
    s = ctx.settings
    base = GeometryPrior(s.pitch_prior_deg[0], s.pitch_prior_deg[1], s.roll_prior_deg[0],
                         s.roll_prior_deg[1], s.hfov_prior_deg[0], s.hfov_prior_deg[1], "default")
    if not ctx.medians:
        return Evidence("E6_gravity", False, note="no median images"), base
    params: dict = {}
    est = []
    W = ctx.medians[0].shape[1]
    H = ctx.medians[0].shape[0]
    excl = ctx.masks.resized(W, H).overlay if ctx.masks is not None else None
    if geocalib_available():
        for img in ctx.medians:
            try:
                # remove the burned-in text/logo so it is not read as scene structure
                clean = img if excl is None else cv2.inpaint(img, excl.astype(np.uint8) * 255, 5,
                                                             cv2.INPAINT_TELEA)
                est.append(run_geocalib(clean))
            except Exception as e:  # noqa: BLE001
                log.warning("GeoCalib failed: %s", e)
    vp, n_vp = vertical_vp(ctx.medians[0], excl)
    if vp is not None:
        f_prior = focal_from_hfov(base.hfov if not est else np.mean([e["hfov"] for e in est]), W)
        p_vp, r_vp = gravity_from_vertical_vp(vp, f_prior, (W - 1) / 2, (H - 1) / 2)
        # Receding horizontal edges (deck, railings) of a down-looking camera also appear
        # near-vertical and converge upward; reject implausible solutions.
        if -70.0 <= p_vp <= 30.0 and abs(r_vp) <= 15.0:
            params.update({"vp_pitch_deg": p_vp, "vp_roll_deg": r_vp, "vp_inliers": n_vp})
        else:
            params.update({"vp_rejected": {"pitch": p_vp, "roll": r_vp, "inliers": n_vp}})
            vp = None

    if est:
        def comb(k):
            v = np.array([e[k] for e in est])
            sd = np.array([max(e[k + "_sd"], 0.3) for e in est])
            w = 1 / sd ** 2
            mean = float((w * v).sum() / w.sum())
            # combine statistical sd with between-image spread
            spread = float(v.std()) if len(v) > 1 else 0.0
            return mean, float(np.sqrt(1 / w.sum() + spread ** 2))
        pitch, psd = comb("pitch")
        roll, rsd = comb("roll")
        hfov, hsd = comb("hfov")
        # GeoCalib's stated uncertainties are optimistic on out-of-domain scenes: floor them
        prior = GeometryPrior(pitch, max(psd, 3.0), roll, max(rsd, 1.0), hfov, max(hsd, 10.0), "geocalib")
        params.update({"geocalib": est, "method": "geocalib"})
    elif vp is not None and n_vp >= 8:
        prior = GeometryPrior(params["vp_pitch_deg"], 6.0, params["vp_roll_deg"], 2.0,
                              base.hfov, base.hfov_sd, "vertical_vp")
        params["method"] = "vertical_vp"
    else:
        prior = base
        params["method"] = "default_prior"
    params.update({"pitch_deg": prior.pitch, "pitch_sd": prior.pitch_sd, "roll_deg": prior.roll,
                   "roll_sd": prior.roll_sd, "hfov_deg": prior.hfov, "hfov_sd": prior.hfov_sd})
    return Evidence("E6_gravity", prior.source != "default", params=params,
                    note=params["method"]), prior
