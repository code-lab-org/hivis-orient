"""Camera height above water from a synthetic channel."""
import numpy as np
import pytest

from hivis_orient.api.dem import Dem
from hivis_orient.evidence import water_height as wh
from hivis_orient.geometry.camera import Camera


def _channel_dem(half=400.0, res=1.0) -> Dem:
    """A river 30 m wide running north-south 15-45 m east of the camera, water flattened at
    z = 0, banks rising 0.4 m/m to a 3 m floodplain; a levee on the far side."""
    n = int(2 * half / res)
    xs = -half + (np.arange(n) + 0.5) * res
    X = np.broadcast_to(xs[None, :], (n, n))
    dist = np.maximum(np.maximum(15.0 - X, X - 45.0), 0.0)
    z = np.minimum(3.0, 0.4 * dist)
    z = z + np.where((X > 80) & (X < 90), 2.0, 0.0)
    z = np.where(dist == 0, 0.0, z).astype(np.float32)
    return Dem(z, -half, half, res, 32615)


def _terrain() -> wh.Terrain:
    return wh.Terrain([_channel_dem()], [395.0], 0.0, 0.0, 0.0)


def _observed(cam: Camera, terr: wh.Terrain, H: float, dx=0.0, dy=0.0, width=240):
    h = int(round(cam.height * width / cam.width))
    valid = np.ones((h, width), bool)
    rays = wh.fit_rays(cam, valid)
    prof = wh.ray_profiles(rays, terr, dx, dy, 0.0)
    pred = wh.predict_water(prof, wh.S_FINE, rays.tan_dep, [0.0], [H])[0, 0]
    img = np.zeros(h * width, bool)
    img[rays.idx] = pred
    return img.reshape(h, width), valid


def test_predict_water_occlusion_and_range():
    terr = _terrain()
    cam = Camera.from_hfov(90.0, -15.0, 0.0, 80.0, 720, 480)
    water, _ = _observed(cam, terr, 8.0)
    assert 0.05 < water.mean() < 0.6
    # nothing below the camera's own bank is water: the bottom rows see the near bank
    assert not water[-5:].any()


def test_fit_recovers_height_and_offset(monkeypatch):
    # a smaller search than the default keeps the test fast
    monkeypatch.setattr(wh, "N_CANDIDATES", 2)
    monkeypatch.setattr(wh, "PROFILE_GRID", np.geomspace(2.0, 30.0, 10))
    monkeypatch.setattr(wh, "FINE_WIDTH", 160)
    monkeypatch.setattr(wh, "NM_MAXFEV", 50)
    terr = _terrain()
    cam = Camera.from_hfov(90.0, -15.0, 0.0, 80.0, 720, 480)
    water, valid = _observed(cam, terr, 8.0, dx=-6.0, dy=4.0)
    fit = wh.fit_height(cam, water, valid, terr, yaw_sd=0.5, pitch_sd=0.2, xy_radius=20.0)
    assert fit.available and fit.iou > 0.9
    # height, cross-channel offset and water level trade off along a ridge, so a ~10% error
    # is expected even with perfect masks; the interval must reach the truth
    assert abs(fit.H - 8.0) < 1.2
    assert fit.H_lo - 0.5 <= 8.0 <= fit.H_hi + 0.5
    assert abs(fit.dx + 6.0) < 5.0        # across the channel; along it (dy) is unconstrained
    assert fit.note.startswith("fitted")
    # the camera stands on the 3 m floodplain: 5 m above the ground under it
    assert abs(fit.A - 5.0) < 1.2 and not fit.over_water
    assert fit.A_lo - 0.5 <= 5.0 <= fit.A_hi + 0.5


def test_no_water_in_view():
    terr = _terrain()
    cam = Camera.from_hfov(270.0, -15.0, 0.0, 80.0, 720, 480)   # looking away from the river
    water, valid = _observed(cam, terr, 8.0)
    fit = wh.fit_height(cam, water, valid, terr)
    assert not fit.available and "too little water" in fit.note


def test_predict_water_matches_brute_force():
    """The running-maximum occlusion test equals marching each ray step by step."""
    rng = np.random.default_rng(0)
    steps = wh.S_COARSE
    prof = rng.normal(0.0, 1.5, (40, len(steps))).astype(np.float32)
    tan_dep = rng.uniform(0.02, 0.6, 40)
    H = np.array([0.7, 2.0, 5.0])
    got = wh.predict_water(prof, steps, tan_dep, [0.0, 0.5], H)
    for iz, zw in enumerate([0.0, 0.5]):
        for ih, h in enumerate(H):
            for i in range(40):
                want = False
                s_hit = h / tan_dep[i]
                for k, s in enumerate(steps):
                    ray = zw + h - s * tan_dep[i]
                    if ray <= zw:                   # reached the plane between steps k-1 and k
                        if k == 0:
                            z = prof[i, 0]
                        else:
                            w = (s_hit - steps[k - 1]) / (s - steps[k - 1])
                            z = (1 - w) * prof[i, k - 1] + w * prof[i, k]
                        want = bool(z <= zw)
                        break
                    if prof[i, k] >= ray:           # terrain above the ray first
                        break
                assert got[iz, ih, i] == want, (iz, ih, i)


def _reference_score(sc: wh._Scorer, pose, zws, Hs):
    """The scorer written out from the predicted masks: one mask per water level and height."""
    from scipy.ndimage import maximum_filter
    h, w = sc.rays.shape
    prof = wh.ray_profiles(sc.rays, sc.terr, *pose, steps=sc.steps)
    pred = wh.predict_water(prof, sc.steps, sc.rays.tan_dep, zws, Hs)
    iou = (pred & sc.obs).sum(-1) / np.maximum((pred | sc.obs).sum(-1), 1)
    img = np.zeros(pred.shape[:2] + (h * w,), bool)
    img[..., sc.rays.idx] = pred
    b = wh._boundary(img.reshape(pred.shape[:2] + (h, w)), sc.dom)
    prec = (b & sc.near_obs).sum((-1, -2)) / np.maximum(b.sum((-1, -2)), 1)
    k = 2 * sc.tol + 1
    rec = (maximum_filter(b, size=(1, 1, k, k)) & sc.b_obs).sum((-1, -2)) / max(sc.n_shore, 1)
    f = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    score = f * iou - wh.PRIOR_WEIGHT * 0.5 * ((pose[0] ** 2 + pose[1] ** 2) / wh.PRIOR_SD_M ** 2)
    g = float(sc.terr.dems[0].sample(np.array([sc.terr.x0 + pose[0]]), np.array([sc.terr.y0 + pose[1]]))[0])
    if np.isfinite(g):
        score = np.where(np.asarray(zws)[:, None] + np.asarray(Hs)[None, :] < g - wh.UNDERGROUND_TOL, -1.0, score)
    return score, iou, f


def test_scorer_matches_the_predicted_masks():
    """The lowest-visible-level shortcut gives exactly the scores of the full masks: rough
    terrain with a gap, two DEM tiers, an uneven domain, and any number of threads."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(1)
    z = gaussian_filter(rng.normal(size=(500, 500)), 8)
    z = np.maximum(2.0 * z / z.std(), -1.0).astype(np.float32) + 1.0
    z[300:340, 260:300] = np.nan
    far = Dem(np.repeat(np.repeat(z[::6, ::6], 2, 0), 2, 1), -500.0, 500.0, 6.0, 32615)
    terr = wh.Terrain([Dem(z, -250.0, 250.0, 1.0, 32615), far], [240.0, 1200.0], 0.0, 0.0, 1.5)
    cam = Camera.from_hfov(130.0, -8.0, 2.0, 70.0, 720, 540)
    valid = gaussian_filter(rng.normal(size=(90, 120)), 5) > -0.08
    rays = wh.fit_rays(cam, valid)
    obs = wh.predict_water(wh.ray_profiles(rays, terr, 1, 2, 0), wh.S_FINE, rays.tan_dep, [0.1], [8.0])[0, 0]
    obs ^= rng.random(obs.size) < 0.01
    grids = [(wh.ZW_OFFSETS, wh.H_GRID), (wh.ZW_FINE, np.array([7.3])), (np.zeros(3), np.array([9.0, 2.0, 2000.0]))]
    informative = 0
    for tol, workers in ((1, 1), (3, 4)):
        sc = wh._Scorer(rays, terr, obs, tol, wh.S_FINE)
        for zws, Hs in grids:
            for pose in ((0.0, 0.0, 0.0), (-12.5, 7.0, 1.3), (30.0, -22.0, -4.0)):
                got = sc(pose, zws, Hs, details=True, workers=workers)
                want = _reference_score(sc, pose, zws, Hs)
                for a, b in zip(got, want):
                    np.testing.assert_array_equal(a, b)
                informative += int((want[2] > 0.05).any())
    assert informative > 6                       # the comparison is not between empty masks


def test_gauge_level_bounds_the_water(monkeypatch):
    monkeypatch.setattr(wh, "N_CANDIDATES", 2)
    monkeypatch.setattr(wh, "PROFILE_GRID", np.geomspace(2.0, 30.0, 10))
    monkeypatch.setattr(wh, "FINE_WIDTH", 160)
    monkeypatch.setattr(wh, "NM_MAXFEV", 50)
    terr = _terrain()
    cam = Camera.from_hfov(90.0, -15.0, 0.0, 80.0, 720, 480)
    water, valid = _observed(cam, terr, 8.0, dx=-6.0, dy=4.0)
    fit = wh.fit_height(cam, water, valid, terr, yaw_sd=0.5, pitch_sd=0.2, xy_radius=20.0,
                        water_level=(0.05, 0.15))
    assert fit.available and fit.water_source == "gauge"
    assert -0.1 - 1e-9 <= fit.z_w <= 0.2 + 1e-9
    assert abs(fit.H - 8.0) < 1.2 and fit.H_lo - 0.5 <= 8.0 <= fit.H_hi + 0.5
    assert fit.to_dict()["gauge_water_level_m"] == 0.05
    assert not any("gauge water level" in f for f in fit.flags)    # agrees with the lidar


def test_lidar_water_is_water_below_its_level():
    """A gauge level below the lidar's flattened surface still sees the channel as water."""
    terr = _terrain()
    cam = Camera.from_hfov(90.0, -15.0, 0.0, 80.0, 720, 480)
    rays = wh.fit_rays(cam, np.ones((96, 144), bool))
    flat = wh.predict_water(wh.ray_profiles(rays, terr, 0, 0, 0), wh.S_FINE, rays.tan_dep, [-0.5], [8.5])
    assert not flat.any()                       # the flattened surface at 0 is above the plane
    carved = wh.carve_water(terr, 0.0, -0.55)
    assert carved.dems[0] is terr.dems[0]       # ground for the height above ground is unchanged
    assert 0.02 < carved.water_frac[0] < 0.1    # the 30 m channel in an 800 m tile (not the floodplain)
    got = wh.predict_water(wh.ray_profiles(rays, carved, 0, 0, 0), wh.S_FINE, rays.tan_dep, [-0.5], [8.5])
    want = wh.predict_water(wh.ray_profiles(rays, terr, 0, 0, 0), wh.S_FINE, rays.tan_dep, [0.0], [8.0])
    assert got.sum() > 0.8 * want.sum()


def test_yaw_scan_flags_a_wrong_orientation():
    terr = wh.carve_water(_terrain(), 0.0)
    true = Camera.from_hfov(90.0, -15.0, 0.0, 80.0, 720, 480)
    water, valid = _observed(true, terr, 8.0, width=wh.COARSE_WIDTH)
    wrong = Camera(270.0, true.pitch, true.roll, true.f, true.width, true.height, true.k1)
    rays = wh.fit_rays(wrong, valid)
    sc = wh._Scorer(rays, terr, water.ravel()[rays.idx], 1, wh.S_COARSE)
    out = wh._yaw_scan(sc, np.array([0.0]), wrong.yaw, 5.0, 20.0)
    assert out["prefers_other"] and abs(out["best_yaw_deg"] - 90.0) <= 10.0
    ok = wh._yaw_scan(sc.__class__(wh.fit_rays(true, valid), terr, water.ravel()[wh.fit_rays(true, valid).idx], 1,
                                   wh.S_COARSE), np.array([0.0]), true.yaw, 5.0, 20.0)
    assert not ok["prefers_other"]


def test_near_channel_constrains_the_height(monkeypatch):
    """The pitch sensitivity and floor are reported, and the yaw stays within its limit."""
    monkeypatch.setattr(wh, "N_CANDIDATES", 1)
    monkeypatch.setattr(wh, "PROFILE_GRID", np.geomspace(2.0, 30.0, 6))
    monkeypatch.setattr(wh, "FINE_WIDTH", 120)
    monkeypatch.setattr(wh, "NM_MAXFEV", 30)
    terr = _terrain()
    cam = Camera.from_hfov(90.0, -15.0, 0.0, 80.0, 720, 480)
    water, valid = _observed(cam, terr, 8.0)
    fit = wh.fit_height(cam, water, valid, terr, yaw_sd=0.5, pitch_sd=0.1, xy_radius=10.0)
    assert np.isfinite(fit.pitch_sensitivity) and fit.pitch_sensitivity >= 0
    assert "+0.50" in fit.pitch_check            # the pitch floor
    assert not fit.note.startswith("far shoreline")   # a near channel constrains the height
    assert abs(fit.dyaw) <= 1.0 + 1e-6
    assert (fit.note, fit.flags) == wh._labels(fit, 10.0, 0.5, [])


def test_refinement_stays_within_the_yaw_limit():
    """A score that keeps rising with the yaw correction is followed to the limit, not past it."""
    class Rising:
        def __call__(self, pose, zws, Hs, workers=1):
            return np.full((len(zws), len(Hs)), 0.5 + 0.005 * pose[2] - 0.001 * abs(pose[0] - 3.0))

    obj = wh._Objective(Rising(), 48.0, 5.0)
    assert obj((0.0, 0.0, 5.0), [0.0], [8.0])[0] > 0 and obj((0.0, 0.0, 5.1), [0.0], [8.0])[0] == -1.0
    assert obj((0.0, -49.0, 0.0), [0.0], [8.0])[0] == -1.0
    for yaw0 in (0.0, 5.0, -5.0):                # also from a start on the limit
        r = wh._nelder_mead(obj, (0.0, 0.0, yaw0), (4.0, 4.0, 1.25), [0.0], [8.0])
        assert 4.0 < r.pose[2] <= 5.0 + 1e-6


def test_hopeless_searches_stop_early():
    """A search far below the best ends after HOPELESS_EVALS evaluations with the best it found; one
    that is close, or has no limit, runs on to the same result."""
    class Hill:
        def __call__(self, pose, zws, Hs, workers=1):
            return np.full((len(zws), len(Hs)), 0.5 - 0.01 * np.hypot(pose[0] - 9.0, pose[1] + 7.0))

    def run(**kw):
        obj = wh._Objective(Hill(), 48.0, 5.0)
        return wh._nelder_mead(obj, (0.0, 0.0, 0.0), (4.0, 4.0, 1.0), [0.0], [8.0], **kw), obj.n

    full, n_full = run()
    stopped, n = run(give_up=0.7)
    assert n == wh.HOPELESS_EVALS < n_full
    assert 0.3 < stopped.score < full.score and stopped.H == 8.0
    close, n = run(give_up=stopped.score - 0.01)
    assert n == n_full and close.score == full.score


GOOD = dict(H=8.0, dx=2.0, dy=-3.0, dyaw=0.1, z_w=0.0, z_w_ref=0.0, iou=0.95, shore_f=0.9, score=0.85, A=5.0,
            ground_relief=0.3, pitch_sensitivity=0.5, profile_H=np.array([2.0, 5.0, 8.0, 12.0, 30.0]),
            profile_iou=np.array([0.2, 0.6, 0.85, 0.5, 0.1]))


@pytest.mark.parametrize("change, note, flag", [
    ({}, "fitted", None),
    ({"iou": 0.5}, "poor match; height not reliable", "poor match (IoU 0.50)"),
    ({"dy": -40.0}, "unreliable (camera offset at the edge of the search)", "camera offset at the edge"),
    ({"pitch_sensitivity": 3.0}, "far shoreline only; height not constrained", "far shoreline only"),    # relative
    ({"pitch_sensitivity": 5.0, "H": 25.0}, "far shoreline only; height not constrained", "far shoreline only"),
    ({"shore_f": 0.6}, "weak shoreline match; height not reliable", "weak shoreline match"),
    ({"A": 0.6}, "too close to the ground; height not reliable", "camera only 0.6 m above"),
    ({"A": -2.0}, "too close to the ground; height not reliable", "camera 2.0 m below"),
    ({"profile_iou": np.full(5, 0.85)}, "not constrained", "height not constrained by this view: heights 2-30 m"),
    ({"profile_iou": np.array([0.85, 0.85, 0.85, 0.5, 0.1])}, "upper bound only", "only an upper bound"),
    ({"profile_iou": np.array([0.2, 0.6, 0.85, 0.85, 0.85])}, "lower bound only", "only a lower bound"),
    ({"profile_iou": np.array([0.7, 0.6, 0.85, 0.5, 0.1])}, "fitted (irregular profile)", "irregular height profile"),
    ({"A_lo": 3.0, "A_hi": 8.1}, "wide interval; height not reliable", "wide interval: heights 3.0-8.1 m"),
    ({"A_lo": 3.0, "A_hi": 7.9, "H_lo": 1.0, "H_hi": 9.0}, "fitted", None),
    ({"A": np.nan, "H_lo": 5.0, "H_hi": 11.0}, "wide interval; height not reliable", "wide interval: heights 5.0-11.0 m"),
    # flags that leave the height usable
    ({"dyaw": 3.9}, "fitted", "yaw correction at the edge"),
    ({"H": 39.5}, "fitted", "height at the top of the search range"),
    ({"over_water": True}, "fitted", "the fitted position is over water"),
    ({"ground_relief": 2.5}, "fitted", "steep ground at the camera"),
    ({"z_w_gauge": -0.8}, "fitted", "gauge water level -0.80 m"),
    ({"z_w_gauge": 0.3}, "fitted", None),
    ({"A": np.nan}, "fitted", None)])             # no DEM ground at the camera
def test_labels(change, note, flag):
    """Each problem gives its note and one flag."""
    got, flags = wh._labels(wh.HeightFit(True, "", **(GOOD | change)), 40.0, 2.0, [])
    assert got == note
    assert flags == [] if flag is None else len(flags) == 1 and flags[0].startswith(flag)


def test_labels_with_several_problems():
    """The most serious problem names the fit, every one is flagged, and rivals are listed."""
    rival = wh.Solution(0.84, np.array([10.0, -4.0, 0.0]), 0.25, 20.0)
    note, flags = wh._labels(wh.HeightFit(True, "", **(GOOD | {"A": 0.6, "shore_f": 0.6})), 40.0, 2.0, [rival])
    assert note == "weak shoreline match; height not reliable"
    assert [f.split(" ")[0] for f in flags] == ["another", "camera", "weak"]
    assert "H 20.0 m at offset (10, -4) m, water +0.25 m (score 0.840)" in flags[0]


def test_span_ignores_missing_values():
    assert wh._span([3.0, np.nan, -1.0]) == (-1.0, 3.0)
    assert np.isnan(wh._span([np.nan])).all() and np.isnan(wh._span([])).all()
