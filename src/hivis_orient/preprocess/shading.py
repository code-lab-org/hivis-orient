"""Intrinsic-image style shading ratios and shadow masks from a static-camera sequence.

For a fixed camera, the per-pixel upper percentile of exposure-normalised luminance over
clear frames approximates the fully sunlit appearance (reflectance x direct+ambient).
The ratio of each frame to that reference removes albedo, leaving shading and cast
shadows (cf. Weiss 2001; Sunkavalli et al. 2007).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ingest.cache import luminance_linear
from ..parallel import pmap


@dataclass
class Shading:
    log_ratio: np.ndarray        # (N,h,w) float16, log(L_t / g_t / Ref)
    reference: np.ndarray        # (h,w) float32
    gain: np.ndarray             # (N,) exposure normalisation
    shadow_frac: np.ndarray      # (N,) fraction of ground pixels in shadow
    shadow_thresh: float


def compute_shading(rgb: np.ndarray, ground: np.ndarray, lit_frames: np.ndarray,
                    groups: np.ndarray | None = None, shadow_ratio: float = 0.5,
                    ref_pct: float = 90.0, min_group: int = 6, workers: int | None = None) -> Shading:
    """rgb: (N,h,w,3) uint8; ground: (h,w) bool; lit_frames: (N,) bool frames used for the reference.

    groups: optional (N,) labels (e.g. local date). A separate lit reference is built per
    group with enough lit frames, so seasonal changes (foliage, snow, water level) do not
    masquerade as shadow; within one day only the illumination moves.
    """
    n, h = rgb.shape[:2]
    L = np.empty(rgb.shape[:3], np.float32)
    g = np.empty(n, np.float32)
    ground_px = ground if ground.any() else np.ones_like(ground)

    def normalise(i: int) -> None:
        lum = luminance_linear(rgb[i])
        g[i] = max(np.float32(np.percentile(lum[ground_px], 75)), np.float32(1e-4))
        L[i] = lum / g[i]

    pmap(normalise, range(n), workers)
    sel = lit_frames if lit_frames.sum() >= 5 else np.ones(n, bool)

    def lit_reference(stack: np.ndarray) -> np.ndarray:
        return np.maximum(np.percentile(stack, ref_pct, axis=0).astype(np.float32), 1e-4)

    ref = np.stack(pmap(lambda y: lit_reference(L[sel, y]), range(h), workers))
    groups = np.zeros(n, int) if groups is None else np.asarray(groups)
    log_ratio = np.empty(L.shape, np.float16)
    frac = np.empty(n, np.float32)
    denom = max(int(ground.sum()), 1)

    def ratios(gval) -> None:
        gi = np.flatnonzero(groups == gval)
        lr = np.maximum(L[gi], 1e-5)
        lit = lr[sel[gi]]
        lr /= ref if len(lit) < min_group else lit_reference(lit)
        np.log(lr, out=lr)
        log_ratio[gi] = lr
        frac[gi] = ((lr < np.log(shadow_ratio)) & ground).reshape(len(gi), -1).sum(axis=1) / denom

    pmap(ratios, np.unique(groups), workers)
    return Shading(log_ratio, ref, g, frac, shadow_ratio)
