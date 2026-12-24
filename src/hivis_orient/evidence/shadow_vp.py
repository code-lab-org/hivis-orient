"""E5 – cast-shadow vanishing points.

On horizontal ground, shadows of vertical edges are horizontal lines pointing along the
anti-solar azimuth (az_sun + 180). Their images all pass through the vanishing point
V_t = K R h_t with h_t = d(az_sun, 0) (d and -d share a vanishing point). Shadow
boundaries are found with LSD on the log shading-ratio image, which suppresses albedo
edges; segments that persist across frames (static edges) are discarded.

For every yaw on the grid (and nuisance pitch samples) each segment's angular deviation
e from the line joining its midpoint to V_t is scored with a mixture
    p(e) = pi * HalfNormal(e; sigma) + (1 - pi) * Uniform(0, 90)
(shadows of non-vertical objects are the outliers). The log-likelihood is tempered so
each frame contributes roughly one segment's worth of information. There is an
exact 180 deg ambiguity (the evidence is *axial*): the fusion counts E5 as support for
the axis of view only, and other modules must decide which way along it.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import logsumexp

from ..geometry.camera import enu_dir, focal_from_hfov, rotations, vp_sin_error
from ..parallel import pmap
from .base import Context, Evidence

PI_IN, SIGMA_DEG = 0.25, 2.0


def shadow_segments(log_ratio: np.ndarray, region: np.ndarray, min_len: float,
                    min_contrast: float = 0.35) -> np.ndarray:
    """Line segments (x1,y1,x2,y2) along shadow boundaries inside `region`."""
    lr = np.clip(log_ratio.astype(np.float32), -2.5, 0.5)
    img = ((lr + 2.5) / 3.0 * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    lsd = cv2.createLineSegmentDetector()
    lines = lsd.detect(img)[0]
    if lines is None:
        return np.zeros((0, 4))
    L = lines.reshape(-1, 4)
    d = L[:, 2:] - L[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    L, d, length = L[length >= min_len], d[length >= min_len], length[length >= min_len]
    if len(L) == 0:
        return np.zeros((0, 4))
    h, w = region.shape
    keep = np.ones(len(L), bool)
    n = np.column_stack([-d[:, 1], d[:, 0]]) / length[:, None]
    for t in (0.0, 0.5, 1.0):
        p = L[:, :2] + t * d
        xi = np.clip(p[:, 0].round().astype(int), 0, w - 1)
        yi = np.clip(p[:, 1].round().astype(int), 0, h - 1)
        keep &= region[yi, xi]
    mid = L[:, :2] + 0.5 * d
    a = mid + 3 * n
    b = mid - 3 * n
    ai = np.clip(a.round().astype(int), [0, 0], [w - 1, h - 1])
    bi = np.clip(b.round().astype(int), [0, 0], [w - 1, h - 1])
    contrast = np.abs(lr[ai[:, 1], ai[:, 0]] - lr[bi[:, 1], bi[:, 0]])
    keep &= contrast >= min_contrast
    return L[keep]


def _persistence(segs_per_frame: list[np.ndarray], shape) -> np.ndarray:
    acc = np.zeros(shape, np.float32)
    for segs in segs_per_frame:
        m = np.zeros(shape, np.uint8)
        for x1, y1, x2, y2 in segs:
            cv2.line(m, (int(x1), int(y1)), (int(x2), int(y2)), 1, 3)
        acc += m
    return acc / max(len(segs_per_frame), 1)


def yaw_loglik(segments: list[np.ndarray], sun_az: np.ndarray, grid: np.ndarray, prior,
               w: int, h: int, n_pitch: int = 5) -> np.ndarray:
    """Log-likelihood over yaw of per-frame shadow segments given solar azimuths."""
    n = len(grid)
    if n % 2 == 0 and np.allclose(grid[n // 2:] - grid[: n // 2], 180.0):
        # yaw and yaw + 180 have the same vanishing points: compute one half
        half = _yaw_loglik(segments, sun_az, grid[: n // 2], prior, w, h, n_pitch)
        ll = np.concatenate([half, half])
    else:
        ll = _yaw_loglik(segments, sun_az, grid, prior, w, h, n_pitch)
    return ll - ll.max()


def _yaw_loglik(segments: list[np.ndarray], sun_az: np.ndarray, grid: np.ndarray, prior,
                w: int, h: int, n_pitch: int) -> np.ndarray:
    f = focal_from_hfov(prior.hfov, w)
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    sun_h = enu_dir(np.asarray(sun_az), np.zeros(len(sun_az)))
    pitches, lw = prior.pitch_samples(n_pitch)
    norm_in = 2.0 / (np.radians(SIGMA_DEG) * np.sqrt(2 * np.pi))  # half-normal density (per rad)
    ll_p = []
    for p in pitches:
        KR = np.einsum("ij,yjk->yik", K, rotations(grid, p, prior.roll))  # (Y,3,3)
        ll = np.zeros(len(grid))
        for j, s in enumerate(segments):
            if len(s) == 0:
                continue
            V = KR @ sun_h[j]                                          # (Y,3)
            mid = (s[:, :2] + s[:, 2:]) / 2                            # (M,2)
            dvec = s[:, 2:] - s[:, :2]
            dvec = dvec / np.linalg.norm(dvec, axis=1, keepdims=True)
            sin_e = vp_sin_error(V, mid, dvec)                         # (Y,M)
            e = np.arcsin(np.clip(sin_e, 0, 1))                        # radians, [0, pi/2]
            dens = PI_IN * norm_in * np.exp(-0.5 * (e / np.radians(SIGMA_DEG)) ** 2) \
                + (1 - PI_IN) / (np.pi / 2)
            ll += np.log(dens).sum(axis=1) / len(s)                    # ~one segment per frame
        ll_p.append(ll)
    return logsumexp(np.array(ll_p) + lw[:, None], axis=0)


def run(ctx: Context, min_sun_el: float = 8.0, max_frames: int = 600) -> Evidence:
    fr = ctx.frames.reset_index(drop=True)
    sel = np.flatnonzero(ctx.clear & (fr["sun_el"].to_numpy() > min_sun_el))
    if len(sel) > max_frames:
        sel = sel[np.linspace(0, len(sel) - 1, max_frames).astype(int)]
    if len(sel) < 10:
        return Evidence("E5_shadow_vp", False, note="too few clear frames")
    w, h = ctx.size
    region = (ctx.masks.ground | ctx.masks.water) & ~ctx.masks.overlay & ~ctx.masks.sky
    region = cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    min_len = max(10.0, 0.04 * w)
    segs = pmap(lambda i: shadow_segments(ctx.shading.log_ratio[i], region, min_len), sel, ctx.settings.cpu_workers)
    pers = _persistence(segs, (h, w))
    clean = []
    for s in segs:
        if len(s) == 0:
            clean.append(s)
            continue
        mid = ((s[:, :2] + s[:, 2:]) / 2).round().astype(int)
        p = pers[np.clip(mid[:, 1], 0, h - 1), np.clip(mid[:, 0], 0, w - 1)]
        clean.append(s[p < 0.3])
    n_seg = int(sum(len(s) for s in clean))
    frames_with = int(sum(len(s) > 0 for s in clean))
    if n_seg < 20 or frames_with < 5:
        return Evidence("E5_shadow_vp", False, params={"n_segments": n_seg},
                        note=f"only {n_seg} moving shadow segments")

    pr = ctx.prior
    ll = yaw_loglik(clean, fr["sun_az"].to_numpy()[sel], ctx.grid, pr, w, h)
    # frames within a day share shadow casters: ~2 effective frames per day
    n_days = int(fr.loc[sel, "date_local"].nunique())
    ll = ll * min(1.0, 2.0 * n_days / max(frames_with, 1))
    # exactly 180-deg symmetric (V_t is the same point for yaw and yaw + 180): axial
    return Evidence("E5_shadow_vp", True, ll_yaw=ll, axial=True,
                    params={"n_segments": n_seg, "frames_with_segments": frames_with,
                            "hfov_used": pr.hfov, "pitch_used": pr.pitch},
                    diagnostics={"frames": sel.tolist()},
                    note=f"{n_seg} shadow segments in {frames_with} frames")
