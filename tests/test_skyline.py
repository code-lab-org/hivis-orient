"""E7 terrain-skyline matching on synthetic horizons and DEMs (no network)."""
import numpy as np

from hivis_orient.api.dem import Dem
from hivis_orient.evidence.skyline_dem import SkyGeom, extract_skyline, match_skyline
from hivis_orient.geometry.camera import Camera, az_el
from hivis_orient.geometry.circular import angdiff, yaw_grid
from hivis_orient.geometry.horizon import Horizon, horizon_profile

W, H = 360, 270
GRID = yaw_grid(1.0)


def mountain_horizon(step=0.1) -> Horizon:
    az = np.arange(0, 360, step)
    a = np.radians(az)
    el = 2.5 + 2.0 * np.sin(2 * a) + 1.5 * np.sin(5 * a + 1.0) + 4.0 * np.exp(-0.5 * ((az - 140) / 6) ** 2)
    return Horizon(az, el, np.full_like(az, 5000.0), step)


def render_sky(cam: Camera, hz: Horizon) -> np.ndarray:
    vv, uu = np.mgrid[0:H, 0:W]
    rays = cam.pixel_rays(np.column_stack([uu.ravel() + 0.5, vv.ravel() + 0.5]))
    az, el = az_el(rays)
    return (el > hz.at(az)).reshape(H, W)


def test_recovers_yaw_with_prior_geometry():
    hz = mountain_horizon()
    truth = Camera.from_hfov(123.0, -5.0, 1.5, 80.0, W, H, k1=-0.15)
    u, v = extract_skyline(render_sky(truth, hz))
    geom = SkyGeom(-3.0, 3.0, 0.0, 2.0, 75.0, 12.0, k1=(0.0, -0.18))
    sm = match_skyline(u, v, W, H, hz, geom, GRID)
    assert angdiff(sm.yaw, 123.0) < 1.5
    assert angdiff(GRID[np.argmax(sm.ll_yaw)], 123.0) <= 2
    assert abs(sm.pitch - (-5.0)) < 1.5
    assert sm.matched_frac > 0.7 and sm.fit_ok


def test_obstructions_above_terrain_tolerated():
    hz = mountain_horizon()
    truth = Camera.from_hfov(250.0, -8.0, 0.0, 70.0, W, H)
    sky = render_sky(truth, hz)
    sky[:, 40:180] &= np.arange(H)[:, None] < 60          # a tree line well above the terrain
    u, v = extract_skyline(sky)
    geom = SkyGeom(-8.0, 0.4, 0.0, 0.4, 70.0, 1.0, k1=(0.0,), calibrated=True)
    sm = match_skyline(u, v, W, H, hz, geom, GRID)
    assert angdiff(sm.yaw, 250.0) < 1.0
    assert sm.obstructed_frac > 0.25 and sm.violated_frac < 0.05


def test_extract_skyline_handles_overlay():
    sky = np.zeros((H, W), bool)
    sky[:100] = True
    ov = np.zeros_like(sky)
    ov[:20, :80] = True                 # text box inside the sky: columns stay valid
    ov[:120, 300:] = True               # box covering the sky edge: columns rejected
    sky[ov] = False
    u, v = extract_skyline(sky, ov)
    assert np.all(v == 100)
    assert u.min() < 1 and u.max() < 300


def test_flat_horizon_has_no_relief():
    az = np.arange(0, 360, 0.1)
    hz = Horizon(az, 0.2 + 0.1 * np.sin(np.radians(az)), np.full_like(az, 1e4), 0.1)
    assert hz.relief(80).max() < 1.0
    assert mountain_horizon().relief(80).max() > 5.0


def test_horizon_profile_hill_and_grid_convergence():
    res, n = 20.0, 600                      # 12 km square, camera at the centre (0, 0)
    x0, y0 = -n * res / 2, n * res / 2
    xs = x0 + (np.arange(n) + 0.5) * res
    ys = y0 - (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    hx, hy = 2000 * np.sin(np.radians(60)), 2000 * np.cos(np.radians(60))   # grid bearing 60, 2 km
    z = 200.0 * np.exp(-((X - hx) ** 2 + (Y - hy) ** 2) / (2 * 150.0 ** 2))
    dem = Dem(z.astype(np.float32), x0, y0, res, 32612)
    hz = horizon_profile([dem], 0.0, 0.0, 5.0, north_grid_bearing=0.0)
    k = int(np.nanargmax(hz.el))
    assert angdiff(hz.az[k], 60.0) < 0.5
    assert abs(hz.el[k] - np.degrees(np.arctan2(195.0, 2000.0))) < 0.3
    assert abs(hz.dist[k] - 2000.0) < 3 * res
    # grid north 10 deg east of true north: the hill's true azimuth is 50 deg
    hz2 = horizon_profile([dem], 0.0, 0.0, 5.0, north_grid_bearing=10.0)
    assert angdiff(hz2.az[int(np.nanargmax(hz2.el))], 50.0) < 0.5


def test_periodic_horizon_is_ambiguous():
    az = np.arange(0, 360, 0.1)
    hz = Horizon(az, 3.0 + 2.0 * np.sin(np.radians(6 * az)), np.full_like(az, 5000.0), 0.1)  # repeats every 60 deg
    truth = Camera.from_hfov(75.0, -5.0, 0.0, 50.0, W, H)
    u, v = extract_skyline(render_sky(truth, hz))
    sm = match_skyline(u, v, W, H, hz, SkyGeom(-5.0, 0.4, 0.0, 0.4, 50.0, 1.0, k1=(0.0,), calibrated=True), GRID)
    from hivis_orient.evidence.skyline_dem import MIN_PEAK_MARGIN
    assert sm.peak_margin < MIN_PEAK_MARGIN and not sm.fit_ok


def test_horizon_lookup_passes_nan_through():
    hz = mountain_horizon()
    out = hz.at(np.array([10.0, np.nan, 370.0]))
    assert np.isnan(out[1]) and out[0] == out[2]


def test_columns_without_rays_do_not_poison_the_likelihood():
    """Uncalibrated sweep reaching HFOV ~105 deg with k1 = -0.18: edge columns of those
    configurations have no ray. They score the outlier floor instead of turning the
    likelihood into NaN, and the yaw is still recovered."""
    hz = mountain_horizon()
    truth = Camera.from_hfov(123.0, -5.0, 1.5, 80.0, W, H, k1=-0.10)
    u, v = extract_skyline(render_sky(truth, hz))
    geom = SkyGeom(-3.0, 3.0, 0.0, 2.0, 90.0, 15.0, k1=(0.0, -0.18))
    sm = match_skyline(u, v, W, H, hz, geom, GRID)
    assert np.isfinite(sm.ll_yaw).all() and np.isfinite(sm.n_eff)
    assert angdiff(sm.yaw, 123.0) < 2.0


def test_cached_dem_is_not_cleaned_twice(tmp_path):
    from hivis_orient.api.dem import CACHE_VERSION, _clean, fetch_dem
    z = np.zeros((40, 40), np.float32)
    z[20, 20] = -9999.0                              # one fill value -> NaN with a 2 px rim
    clean = _clean(z)
    lat, lon, radius, size = 45.0, -120.0, 1000.0, 40
    np.savez_compressed(tmp_path / f"{lat:.5f}_{lon:.5f}_{int(radius)}_{size}_v{CACHE_VERSION}.npz",
                        z=clean, x0=0.0, y0=0.0, res=50.0, epsg=32611, version=CACHE_VERSION)
    dem = fetch_dem(lat, lon, radius, size, tmp_path)     # served from the cache, no request
    assert np.array_equal(np.isnan(dem.z), np.isnan(clean))


class _NoHttp:
    def get(self, *a, **k):
        raise AssertionError("cache should have been used")


class _FakeHttp:
    """Serves a flat 100 m DEM as a float32 TIFF, counting requests."""
    calls = 0

    def get(self, url, params=None, timeout=None):
        import cv2
        n = int(params["size"].split(",")[0])
        ok, buf = cv2.imencode(".tiff", np.full((n, n), 100.0, np.float32))
        type(self).calls += 1
        return type("R", (), {"content": buf.tobytes(), "headers": {}})()


def test_dem_cache_from_an_older_version_is_refetched(tmp_path):
    """Grids cached by older code (unversioned name, or another version inside) are ignored."""
    from hivis_orient.api.dem import CACHE_VERSION, fetch_dem
    lat, lon, radius, size = 45.0, -120.0, 1000.0, 40
    stale = np.full((size, size), 5000.0, np.float32)
    np.savez_compressed(tmp_path / f"{lat:.5f}_{lon:.5f}_{int(radius)}_{size}.npz",
                        z=stale, x0=0.0, y0=0.0, res=50.0, epsg=32611)
    np.savez_compressed(tmp_path / f"{lat:.5f}_{lon:.5f}_{int(radius)}_{size}_v{CACHE_VERSION}.npz",
                        z=stale, x0=0.0, y0=0.0, res=50.0, epsg=32611, version=CACHE_VERSION - 1)
    _FakeHttp.calls = 0
    dem = fetch_dem(lat, lon, radius, size, tmp_path, http=_FakeHttp())
    assert _FakeHttp.calls == 1 and np.allclose(dem.z, 100.0)
    again = fetch_dem(lat, lon, radius, size, tmp_path, http=_NoHttp())   # new file is current
    assert np.allclose(again.z, 100.0)


def _bluff_horizon() -> Horizon:
    """A single smooth bluff ~2.4 deg high and ~70 deg wide over a flat floodplain."""
    az = np.arange(0, 360, 0.1)
    return Horizon(az, 0.2 + 2.4 * np.exp(-0.5 * (angdiff(az, 255.0) / 30.0) ** 2), np.full_like(az, 3000.0), 0.1)


def test_lens_check_passes_a_sharp_mountain_skyline():
    from hivis_orient.evidence.skyline_dem import check_lens
    hz = mountain_horizon()
    truth = Camera.from_hfov(290.0, -14.0, 3.0, 104.0, W, H, k1=-0.45)
    u, v = extract_skyline(render_sky(truth, hz))
    geom = SkyGeom(-14.0, 0.3, 3.0, 0.4, 104.0, 0.7, k1=(-0.45,), calibrated=True)
    sm = check_lens(match_skyline(u, v, W, H, hz, geom, GRID), u, v, W, H, hz, geom, GRID)
    assert sm.lens_shift < 2.0 and sm.lens_margin > 20
    assert sm.lens_robust and sm.fit_ok and angdiff(sm.yaw, 290.0) < 1.0


def test_lens_check_flags_a_smooth_low_relief_bluff():
    """Fremont-like: a broad bluff can be matched with a confident-looking peak, but the match
    does not survive a few degrees of HFOV error, so it must not count as a fitted skyline."""
    from hivis_orient.evidence.skyline_dem import USE_RELIEF_DEG, check_lens
    hz = _bluff_horizon()
    truth = Camera.from_hfov(290.0, -14.0, 3.0, 104.0, W, H, k1=-0.45)
    u, v = extract_skyline(render_sky(truth, hz))
    geom = SkyGeom(-14.0, 0.3, 3.0, 0.4, 104.0, 0.7, k1=(-0.45,), calibrated=True)
    sm = check_lens(match_skyline(u, v, W, H, hz, geom, GRID), u, v, W, H, hz, geom, GRID)
    assert sm.relief_in_view >= USE_RELIEF_DEG        # passes the relief rule on its own
    assert not sm.lens_robust and not sm.fit_ok
    assert sm.params()["lens_shift_deg"] is not None and sm.params()["fit_ok"] is False


def test_module_can_widen_its_systematic_error_in_fusion():
    from hivis_orient.evidence.base import Evidence, GeometryPrior
    from hivis_orient.fusion.posterior import fuse
    from hivis_orient.geometry.circular import credible_arc, posterior, vonmises_ll
    prior = GeometryPrior(-5, 3, 0, 3, 70, 15)
    widths = []
    for extra in ({}, {"systematic_sd_deg": 15.0}):
        e = Evidence("E7_skyline_dem", True, vonmises_ll(GRID, 120.0, 1.0), params=dict(extra))
        raw = e.ll_yaw.copy()
        fused = fuse(GRID, [e], None, prior).evidence[0]
        widths.append(credible_arc(GRID, posterior(fused.ll_yaw), 0.68)[2])
        assert np.array_equal(e.ll_yaw, raw)              # the input is left untouched
    assert widths[0] < 5 and widths[1] > 12


def test_tabulated_likelihood_matches_the_formula():
    """offset_ll (lookup table) equals column_ll in every column to within one table step
    (0.005 deg x the steepest slope, 5.2 nats/deg), for offsets that are not multiples of the
    step, columns without a ray (NaN) and out-of-range residuals; and it sums over columns."""
    from hivis_orient.evidence.skyline_dem import LL_STEP_DEG, column_ll, offset_ll
    r = np.random.default_rng(0).normal(0, 3, (20, 50))
    r[:, 0], r[:, 1], r[:, 2], r[:, 3] = np.nan, 179.0, -1.8e308, np.inf
    deltas = np.append(np.arange(-0.9371, 1.0, 0.25), [-15.0, 15.0])
    exact = np.array([column_ll(r + d) for d in deltas])                      # (delta, yaw, col)
    tab = offset_ll(r.reshape(-1, 1), deltas).reshape(exact.shape)            # one column at a time
    assert np.abs(tab - exact).max() < 5.3 * LL_STEP_DEG
    assert np.allclose(offset_ll(r, deltas), tab.sum(axis=2), atol=1e-9)


def test_terrain_horizon_is_computed_once_per_camera(tmp_path, monkeypatch):
    from hivis_orient.api import dem as dem_mod
    from hivis_orient.config import Settings
    from hivis_orient.evidence.skyline_dem import terrain_horizon
    calls = []

    def fake_fetch(lat, lon, radius_m, size, cache_dir, http=None):
        calls.append(radius_m)
        x, y = dem_mod.to_utm(lat, lon, 32611)
        return Dem(np.full((50, 50), 100.0, np.float32), x - radius_m, y + radius_m, radius_m / 25, 32611)
    monkeypatch.setattr(dem_mod, "fetch_dem", fake_fetch)
    first = terrain_horizon(45.0, -118.0, Settings(tmp_path / "a", tmp_path / "o"))
    assert terrain_horizon(45.0, -118.0, Settings(tmp_path / "a", tmp_path / "o")) is first and len(calls) == 2
    # another camera height or camera is a different horizon
    assert terrain_horizon(45.0, -118.0, Settings(tmp_path / "a", tmp_path / "o", camera_height_m=9.0)) is not first
    assert terrain_horizon(45.0, -118.1, Settings(tmp_path / "a", tmp_path / "o")) is not first
