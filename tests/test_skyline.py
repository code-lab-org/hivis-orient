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
    geom = SkyGeom(-3.0, 3.0, 0.0, 2.0, 75.0, 12.0, (0.0, -0.18))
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
    geom = SkyGeom(-8.0, 0.4, 0.0, 0.4, 70.0, 1.0, (0.0,), calibrated=True)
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
    sm = match_skyline(u, v, W, H, hz, SkyGeom(-5.0, 0.4, 0.0, 0.4, 50.0, 1.0, (0.0,), calibrated=True), GRID)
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
    geom = SkyGeom(-3.0, 3.0, 0.0, 2.0, 90.0, 15.0, (0.0, -0.18))
    sm = match_skyline(u, v, W, H, hz, geom, GRID)
    assert np.isfinite(sm.ll_yaw).all() and np.isfinite(sm.n_eff)
    assert angdiff(sm.yaw, 123.0) < 2.0


def test_cached_dem_is_not_cleaned_twice(tmp_path):
    from hivis_orient.api.dem import _clean, fetch_dem
    z = np.zeros((40, 40), np.float32)
    z[20, 20] = -9999.0                              # one fill value -> NaN with a 2 px rim
    clean = _clean(z)
    lat, lon, radius, size = 45.0, -120.0, 1000.0, 40
    np.savez_compressed(tmp_path / f"{lat:.5f}_{lon:.5f}_{int(radius)}_{size}.npz",
                        z=clean, x0=0.0, y0=0.0, res=50.0, epsg=32611)
    dem = fetch_dem(lat, lon, radius, size, tmp_path)     # served from the cache, no request
    assert np.array_equal(np.isnan(dem.z), np.isnan(clean))
