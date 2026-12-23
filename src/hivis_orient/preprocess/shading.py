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


@dataclass
class Shading:
    log_ratio: np.ndarray        # (N,h,w) float16, log(L_t / g_t / Ref)
    reference: np.ndarray        # (h,w) float32
    gain: np.ndarray             # (N,) exposure normalisation
    shadow_frac: np.ndarray      # (N,) fraction of ground pixels in shadow
    shadow_thresh: float


def compute_shading(rgb: np.ndarray, ground: np.ndarray, lit_frames: np.ndarray,
                    groups: np.ndarray | None = None, shadow_ratio: float = 0.5,
                    ref_pct: float = 90.0, min_group: int = 6) -> Shading:
    """rgb: (N,h,w,3) uint8; ground: (h,w) bool; lit_frames: (N,) bool frames used for the reference.

    groups: optional (N,) labels (e.g. local date). A separate lit reference is built per
    group with enough lit frames, so seasonal changes (foliage, snow, water level) do not
    masquerade as shadow; within one day only the illumination moves.
    """
    n = rgb.shape[0]
    L = np.empty(rgb.shape[:3], np.float32)
    for i in range(n):
        L[i] = luminance_linear(rgb[i])
    g = np.array([np.percentile(L[i][ground], 75) if ground.any() else np.percentile(L[i], 75)
                  for i in range(n)], np.float32)
    g = np.maximum(g, 1e-4)
    L /= g[:, None, None]                         # in place to bound memory
    sel = lit_frames if lit_frames.sum() >= 5 else np.ones(n, bool)
    ref = np.maximum(np.percentile(L[sel], ref_pct, axis=0).astype(np.float32), 1e-4)
    np.maximum(L, 1e-5, out=L)
    if groups is None:
        groups = np.zeros(n, int)
    groups = np.asarray(groups)
    for gval in np.unique(groups):
        gi = np.flatnonzero(groups == gval)
        gl = gi[sel[gi]]
        r = ref if len(gl) < min_group else np.maximum(
            np.percentile(L[gl], ref_pct, axis=0).astype(np.float32), 1e-4)
        L[gi] /= r[None]
    np.log(L, out=L)
    lr = L
    shadow = lr < np.log(shadow_ratio)
    gm = ground[None]
    denom = max(int(ground.sum()), 1)
    frac = (shadow & gm).reshape(n, -1).sum(axis=1) / denom
    return Shading(lr.astype(np.float16), ref, g, frac.astype(np.float32), shadow_ratio)
