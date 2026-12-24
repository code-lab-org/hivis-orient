"""The parallel / pruned versions of the per-frame stages must give what the plain formulas give."""
import cv2
import numpy as np
import pytest

from hivis_orient.evidence import sun_detect
from hivis_orient.evidence.base import Evidence, GeometryPrior
from hivis_orient.evidence.shadow_vp import _yaw_loglik, yaw_loglik
from hivis_orient.geometry.circular import yaw_grid
from hivis_orient.ingest.cache import luminance_linear
from hivis_orient.parallel import pmap
from hivis_orient.preprocess.masks import overlay_mask
from hivis_orient.preprocess.shading import compute_shading


def test_pmap_keeps_order_restores_opencv_threads_and_raises():
    before = cv2.getNumThreads()
    seen = []
    assert pmap(lambda x: seen.append(cv2.getNumThreads()) or x * 2, range(50), 4) == [2 * x for x in range(50)]
    assert set(seen) == {1} and cv2.getNumThreads() == before
    with pytest.raises(ZeroDivisionError):
        pmap(lambda x: 1 // x, [1, 0, 2], 2)
    assert cv2.getNumThreads() == before
    assert pmap(str, []) == []


# --------------------------------------------------------------------------- overlay
def _overlay_reference(gray):
    n, h, w = gray.shape
    m = np.zeros((h, w), bool)
    m[: int(0.11 * h), : int(0.42 * w)] = True
    m[: int(0.08 * h), int(0.86 * w):] = True
    if n >= 5:
        sd, med = gray.astype(np.float32).std(axis=0), np.median(gray, axis=0)
        band = np.zeros_like(m)
        band[: int(0.2 * h)] = band[int(0.85 * h):] = True
        const = (sd < 4.0) & ((med > 225) | (med < 25)) & band
        const = cv2.dilate(const.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        m |= const
        bar = np.zeros_like(m)
        bar[const.mean(axis=1) > 0.6] = True
        m |= cv2.dilate(bar.astype(np.uint8), np.ones((5, 1), np.uint8)).astype(bool) & band
    return m


@pytest.mark.parametrize("n", [3, 5, 24])
def test_overlay_mask_matches_whole_image_statistics(n):
    rng = np.random.default_rng(n)
    gray = rng.integers(0, 256, (n, 90, 120), dtype=np.uint8)
    gray[:, 14:17, 60:80] = 250          # text outside the fixed boxes
    gray[:, 82:] = 5                     # caption bar
    gray[:, 40:50, 30:60] = 255          # constant, but not in a band
    got = overlay_mask(gray, 4)
    assert np.array_equal(got, _overlay_reference(gray))
    assert not got[45, 45] and (n < 5 or (got[15, 70] and got[86].all()))


# --------------------------------------------------------------------------- shading
def _shading_reference(rgb, ground, lit, groups, min_group=6):
    L = np.stack([luminance_linear(x) for x in rgb])
    g = np.array([np.percentile(x[ground] if ground.any() else x, 75) for x in L], np.float32)
    g = np.maximum(g, 1e-4)
    L = L / g[:, None, None]
    sel = lit if lit.sum() >= 5 else np.ones(len(L), bool)
    ref = np.maximum(np.percentile(L[sel], 90.0, axis=0).astype(np.float32), 1e-4)
    L = np.maximum(L, 1e-5)
    groups = np.zeros(len(L), int) if groups is None else groups
    out = np.empty_like(L)
    for v in np.unique(groups):
        gi = np.flatnonzero(groups == v)
        gl = gi[sel[gi]]
        r = ref if len(gl) < min_group else np.maximum(np.percentile(L[gl], 90.0, axis=0).astype(np.float32), 1e-4)
        out[gi] = np.log(L[gi] / r)
    frac = ((out < np.log(0.5)) & ground).reshape(len(L), -1).sum(axis=1) / max(int(ground.sum()), 1)
    return out.astype(np.float16), ref, g, frac.astype(np.float32)


@pytest.mark.parametrize("case", ["normal", "few_lit", "no_ground", "no_groups"])
def test_shading_matches_the_direct_computation(case):
    rng = np.random.default_rng(0)
    n = 30
    rgb = (rng.random((n, 24, 32, 3)) * rng.uniform(20, 255, (n, 1, 1, 1))).astype(np.uint8)
    rgb[3] = 0                                                    # a black frame
    ground = np.zeros((24, 32), bool)
    if case != "no_ground":
        ground[8:] = True
    lit = np.zeros(n, bool)
    lit[:3 if case == "few_lit" else 25] = True
    groups = None if case == "no_groups" else np.array(["a"] * 14 + ["b"] * 12 + ["c"] * 4)   # c: too small
    got = compute_shading(rgb, ground, lit, groups=groups, workers=4)
    for a, b in zip((got.log_ratio, got.reference, got.gain, got.shadow_frac),
                    _shading_reference(rgb, ground, lit, groups)):
        assert a.dtype == b.dtype and np.array_equal(a, b)


# --------------------------------------------------------------------------- sun detection
def _detect_reference(rgb, valid, static_sat, min_area=4, sat_thresh=250):
    sat = (rgb.min(axis=-1) >= sat_thresh) & valid & ~static_sat
    if sat.sum() < min_area:
        return None
    n, _, stats, cents = cv2.connectedComponentsWithStats(sat.astype(np.uint8), connectivity=8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    best = None
    for i in range(1, n):
        area, bw, bh = int(stats[i, 4]), int(stats[i, 2]), int(stats[i, 3])
        if area < min_area or area > 0.03 * H * W:
            continue
        fill, aspect, r = area / (bw * bh), min(bw, bh) / max(bw, bh), np.sqrt(area / np.pi)
        cx, cy = cents[i]
        bloom = sun_detect._annulus_mean(gray, cx, cy, 1.5 * r + 2, 3.0 * r + 5) / 255.0
        score = bloom * fill * aspect * np.log1p(area)
        if best is None or score > best["score"]:
            best = {"u": cx, "v": cy, "area": area, "bloom": bloom, "fill": fill, "aspect": aspect, "score": score}
    return None if best is None or best["bloom"] < 0.6 or best["aspect"] < 0.35 else best


def test_pruned_sun_detection_matches_scoring_every_blob():
    rng = np.random.default_rng(0)
    found = 0
    for _ in range(80):
        rgb = np.full((120, 160, 3), int(rng.integers(60, 245)), np.uint8)
        for _ in range(int(rng.integers(0, 14))):
            c = (int(rng.integers(0, 160)), int(rng.integers(0, 120)))
            r = int(rng.integers(1, 14))
            cv2.circle(rgb, c, 2 * r, (int(rng.integers(100, 249)),) * 3, -1)
            cv2.ellipse(rgb, c, (r, max(1, int(r * rng.random()))), 0, 0, 360, (255,) * 3, -1)
        valid, static = np.ones((120, 160), bool), np.zeros((120, 160), bool)
        valid[:12, :60], static[100:, 140:] = False, True
        got = sun_detect.detect_sun(rgb, valid, static)
        assert got == _detect_reference(rgb, valid, static)
        found += got is not None
    assert 10 < found < 80


def test_equal_blobs_give_the_first_one():
    rgb = np.full((100, 200, 3), 200, np.uint8)
    for x in (40, 100, 160):
        rgb[50:56, x:x + 6] = 255
    clear = np.zeros((100, 200), bool)
    got = sun_detect.detect_sun(rgb, ~clear, clear)
    assert got == _detect_reference(rgb, ~clear, clear) and got["u"] == 42.5


# --------------------------------------------------------------------------- E5
def test_half_grid_shadow_likelihood_matches_the_full_grid():
    rng = np.random.default_rng(0)
    segs = [rng.uniform(0, 270, (int(k), 4)) for k in rng.integers(0, 6, 25)]
    az, prior = rng.uniform(70, 290, 25), GeometryPrior(-12, 6, 1.5, 2, 80, 10)
    for grid in (yaw_grid(1.0), yaw_grid(8.0), np.arange(0.0, 180.0)):     # 8.0: 45 points; last: a half circle
        full = _yaw_loglik(segs, az, grid, prior, 360, 270, 5)
        got = yaw_loglik(segs, az, grid, prior, 360, 270)
        assert got.shape == grid.shape and np.allclose(got, full - full.max(), rtol=0, atol=1e-9)


def test_axial_peak_is_reported_below_180_whichever_side_rounding_favours():
    grid = yaw_grid(1.0)
    for side in (43, 223):
        ll = np.cos(np.radians(2 * (grid - 43)))
        ll[side] += 1e-12
        assert Evidence("E5_shadow_vp", True, ll, axial=True).summary(grid)["peak_yaw_deg"] == 43.0
        assert Evidence("E4", True, ll).summary(grid)["peak_yaw_deg"] == side
