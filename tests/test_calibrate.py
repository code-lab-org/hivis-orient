"""Synthetic sun/glint observations through a known camera must be recovered."""
import numpy as np
import pandas as pd
import pytest

from hivis_orient.evidence.base import GeometryPrior
from hivis_orient.fusion.calibrate import build_observations, calibrate
from hivis_orient.geometry.camera import Camera
from hivis_orient.geometry.sun import sun_position

LAT, LON = 39.7, -105.0


def synth(cam: Camera, glint: bool, noise_px=1.0, n_out=8, seed=0):
    rng = np.random.default_rng(seed)
    days = ["2024-03-20", "2024-05-01", "2024-06-21", "2024-09-01", "2024-12-21"]
    t = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{d} 11:00", f"{d} 23:59", freq="15min", tz="UTC")
                                         for d in days]))
    sp = sun_position(t, LAT, LON)
    sp = sp[sp.sun_el > 0]
    sign = -1 if glint else 1
    uv, fr = cam.project_azel(sp.sun_az.to_numpy(), sign * sp.sun_el.to_numpy())
    vis = cam.in_view(uv, fr)
    rows = []
    for (ti, r), (u, v), ok in zip(sp.iterrows(), uv, vis):
        if ok:
            rows.append({"frame": len(rows), "time": ti, "sun_az": r.sun_az, "sun_el": r.sun_el,
                         "kind": "glint" if glint else "sun",
                         "u": u + rng.normal(0, noise_px), "v": v + rng.normal(0, noise_px)})
    for k in range(n_out):  # false positives (bright clouds, reflections)
        r = sp.iloc[rng.integers(len(sp))]
        rows.append({"frame": 1000 + k, "time": r.name, "sun_az": r.sun_az, "sun_el": r.sun_el,
                     "kind": "unknown", "u": rng.uniform(0, cam.width), "v": rng.uniform(0, cam.height)})
    return pd.DataFrame(rows)


PRIOR = GeometryPrior(-10, 15, 0, 3, 75, 20)


@pytest.mark.parametrize("yaw,pitch,roll,hfov", [(180, 5, 1.5, 70), (120, -8, -2, 95), (235, 10, 0.5, 55)])
def test_sun_calibration_recovers_camera(yaw, pitch, roll, hfov):
    truth = Camera.from_hfov(yaw, pitch, roll, hfov, 720, 540)
    det = synth(truth, glint=False)
    assert (det.kind == "sun").sum() >= 5
    res = calibrate(build_observations(det), 720, 540, PRIOR)
    assert res.accepted, res.reason
    c = res.camera
    assert abs((c.yaw - yaw + 180) % 360 - 180) < 1.0
    assert abs(c.pitch - pitch) < 1.0
    assert abs(c.roll - roll) < 1.0
    assert abs(c.hfov - hfov) < 3.0


def test_fusion_adds_the_calibration_once_and_leaves_inputs_alone():
    """fuse() supplies the calibration's yaw term itself, floored at 1 deg, and reports it."""
    from hivis_orient.evidence.base import Evidence
    from hivis_orient.fusion.calibrate import EVIDENCE_NAME, CalibResult
    from hivis_orient.fusion.posterior import fuse
    from hivis_orient.geometry.circular import vonmises_ll, yaw_grid
    grid = yaw_grid(1.0)
    cam = Camera.from_hfov(140, -5, 0, 70, 720, 540)
    calib = CalibResult(True, cam, {"yaw": 0.2, "pitch": 0.2, "roll": 0.2, "hfov": 0.5}, n_inliers=30)
    e4 = Evidence("E4_illumination_stats", True, vonmises_ll(grid, 150, 30))
    raw = e4.ll_yaw.copy()
    first, again = (fuse(grid, [e4], calib, PRIOR) for _ in range(2))
    assert np.array_equal(e4.ll_yaw, raw) and first.to_dict() == again.to_dict()
    assert [e.name for e in first.evidence] == ["E4_illumination_stats", EVIDENCE_NAME]
    assert np.allclose(first.evidence[-1].ll_yaw, vonmises_ll(grid, 140, 1.0))
    assert first.confidence == "A" and abs(first.yaw - 140) < 1 and EVIDENCE_NAME in first.modules

    rejected = fuse(grid, [e4], CalibResult(False, None, reason="too few observations"), PRIOR)
    assert not rejected.modules[EVIDENCE_NAME]["available"] and rejected.geometry_source == PRIOR.source


def test_glint_calibration_recovers_downward_camera():
    truth = Camera.from_hfov(170, -25, 0.0, 85, 720, 540)
    det = synth(truth, glint=True, noise_px=3.0)
    assert (det.kind == "glint").sum() >= 5
    res = calibrate(build_observations(det), 720, 540, PRIOR)
    assert res.accepted, res.reason
    assert abs((res.camera.yaw - 170 + 180) % 360 - 180) < 2.0
    assert abs(res.camera.pitch + 25) < 2.0


def test_outliers_only_is_rejected():
    rng = np.random.default_rng(3)
    t = pd.date_range("2024-06-21 14:00", periods=30, freq="20min", tz="UTC")
    sp = sun_position(t, LAT, LON)
    det = pd.DataFrame({"frame": range(30), "time": t, "sun_az": sp.sun_az, "sun_el": sp.sun_el,
                        "kind": "unknown", "u": rng.uniform(0, 720, 30), "v": rng.uniform(0, 540, 30)})
    res = calibrate(build_observations(det), 720, 540, PRIOR)
    assert not res.accepted


def test_calibration_with_barrel_distortion():
    truth = Camera.from_hfov(200, -5, 1.0, 95, 720, 540, k1=-0.15)
    det = synth(truth, glint=False, noise_px=1.0)
    det2 = synth(truth, glint=True, noise_px=2.0, n_out=0, seed=1)
    det2["frame"] += 5000
    res = calibrate(build_observations(det, det2), 720, 540, PRIOR)
    assert res.accepted, res.reason
    assert abs((res.camera.yaw - 200 + 180) % 360 - 180) < 1.5
    assert abs(res.camera.pitch + 5) < 1.5
    assert res.rms_deg < 0.6


def test_many_random_detections_over_many_days_rejected():
    rng = np.random.default_rng(7)
    days = pd.date_range("2024-03-01", periods=10, freq="20D", tz="UTC")
    t = pd.DatetimeIndex(np.concatenate([pd.date_range(d + pd.Timedelta(hours=14), periods=15, freq="40min")
                                         for d in days]))
    sp = sun_position(t, LAT, LON)
    n = len(t)
    det = pd.DataFrame({"frame": range(n), "time": t, "sun_az": sp.sun_az.to_numpy(),
                        "sun_el": sp.sun_el.to_numpy(), "kind": rng.choice(["sun", "glint", "unknown"], n),
                        "u": rng.uniform(0, 720, n), "v": rng.uniform(0, 540, n)})
    res = calibrate(build_observations(det), 720, 540, PRIOR)
    assert not res.accepted, res.to_dict()


def test_near_outliers_do_not_survive_as_inliers():
    """Detections 4-5 deg off must fall outside the 3 deg tolerance (regression: the refine
    loop used to stop at the loose 6 deg first-pass tolerance, inflating the RMS so that a
    clean calibration was rejected)."""
    rng = np.random.default_rng(1)
    truth = Camera.from_hfov(200, -5, 1, 70, 1280, 720)
    t = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{d} 17:00", f"{d} 23:59", freq="20min", tz="UTC")
                                         for d in ["2024-11-20", "2024-12-05", "2024-12-21", "2025-01-10"]]))
    sp = sun_position(t, LAT, LON)
    uv, fr = truth.project_azel(sp.sun_az.to_numpy(), sp.sun_el.to_numpy())
    sp = sp[truth.in_view(uv, fr, margin=-20) & (sp.sun_el > 1).to_numpy()]
    sp = sp.iloc[np.linspace(0, len(sp) - 1, 40).round().astype(int)]
    bad = set(rng.choice(40, 6, replace=False).tolist())
    rows = []
    for k, (ti, r) in enumerate(sp.iterrows()):
        off = rng.uniform(4.0, 5.0) if k in bad else 0.0
        uvk, _ = truth.project_azel([r.sun_az + off], [r.sun_el])
        rows.append({"frame": k, "time": ti, "sun_az": r.sun_az, "sun_el": r.sun_el, "kind": "sun",
                     "u": uvk[0, 0] + rng.normal(0, 1), "v": uvk[0, 1] + rng.normal(0, 1)})
    res = calibrate(build_observations(pd.DataFrame(rows)), 1280, 720, PRIOR)
    assert res.accepted, res.reason
    assert res.n_inliers == 34
    assert res.inliers["err_deg"].max() < 3.0
    from hivis_orient.fusion.calibrate import TRACK_MIN_PAIRS
    assert res.track_pairs >= TRACK_MIN_PAIRS and res.track_coherence > 0.9
    assert abs((res.camera.yaw - 200 + 180) % 360 - 180) < 0.5


def test_fit_stays_finite_for_pixels_without_a_ray():
    """Detections where the lens model gives no ray (here a focal length so short that the
    corners lie 90+ deg off-axis) must not break the fit (regression: least_squares raised
    on NaN residuals)."""
    from hivis_orient.fusion.calibrate import K1_BOUNDS, _fit, _ObsArrays
    W, H = 720, 540
    cam = Camera.from_hfov(200, -5, 0, 95, W, H)
    obs = build_observations(synth(cam, glint=False, n_out=0), pd.DataFrame())
    corners = obs.iloc[:4].copy()
    corners[["u", "v"]] = [[2, 2], [W - 2, 2], [2, H - 2], [W - 2, H - 2]]
    corners["group"] = [f"corner{i}" for i in range(4)]
    obs = pd.concat([obs, corners], ignore_index=True)
    A = _ObsArrays(obs)
    sel = np.ones(len(obs), bool)
    f_short = 0.9 * np.sqrt(-K1_BOUNDS[0]) * np.hypot(W, H) / 2    # corners at r_d > 1/sqrt(-k1)
    x0 = [200.0, -5.0, 0.0, np.log(f_short), K1_BOUNDS[0]]
    assert not np.isfinite(Camera(200, -5, 0, f_short, W, H, k1=K1_BOUNDS[0]).pixel_rays([[2, 2]])).all()
    res = _fit(A, sel, x0, W, H, PRIOR, fit_k1=True)
    assert np.isfinite(res.x).all() and np.isfinite(res.fun).all()


def test_isolated_detections_without_a_sun_track_are_rejected():
    """One detection per day tests positions only: even an exact fit is not accepted without
    visible sun motion between consecutive detections."""
    truth = Camera.from_hfov(200, -5, 1, 70, 1280, 720)
    days = pd.date_range("2024-10-01", periods=90, freq="2D", tz="UTC")
    t = pd.DatetimeIndex([d + pd.Timedelta(minutes=21 * 60 + 30 * (i % 4)) for i, d in enumerate(days)])
    sp = sun_position(t, LAT, LON)
    uv, fr = truth.project_azel(sp.sun_az.to_numpy(), sp.sun_el.to_numpy())
    vis = truth.in_view(uv, fr) & (sp.sun_el > 1).to_numpy()
    rows = [{"frame": k, "time": ti, "sun_az": r.sun_az, "sun_el": r.sun_el, "kind": "sun",
             "u": u, "v": v} for k, ((ti, r), (u, v)) in enumerate(zip(sp[vis].iterrows(), uv[vis]))]
    assert len(rows) >= 10
    res = calibrate(build_observations(pd.DataFrame(rows)), 1280, 720, PRIOR)
    assert res.track_pairs == 0
    assert not res.accepted and "no coherent sun track" in res.reason
    # every other gate passes: the track check alone rejects it
    assert res.rms_deg < 1.0 and res.n_inliers >= max(1.5 * res.null_max_inliers, res.null_max_inliers + 4)
    assert abs((res.camera.yaw - 200 + 180) % 360 - 180) < 1.0   # the geometry itself is fine


def test_measured_roll_bounds_the_fit():
    from hivis_orient.fusion.calibrate import roll_bounds
    assert roll_bounds(PRIOR) == (-45.0, 45.0)                       # default prior: no bound
    measured = GeometryPrior(-10, 15, 0.0, 1.0, 75, 20, "geocalib")
    lo, hi = roll_bounds(measured)
    assert lo == pytest.approx(-3 * np.hypot(1, 1)) and hi == pytest.approx(3 * np.hypot(1, 1))
    # a level camera is still recovered under the bound
    truth = Camera.from_hfov(170, -25, 0.5, 85, 720, 540)
    res = calibrate(build_observations(synth(truth, glint=True, noise_px=3.0)), 720, 540, measured)
    assert res.accepted, res.reason
    assert not res.roll_at_bound and res.to_dict()["roll_bounds_deg"] == [lo, hi]
    # data that need a 15 deg roll cannot get it when GeoCalib measured a level camera
    tilted = Camera.from_hfov(170, -25, 15.0, 85, 720, 540)
    res = calibrate(build_observations(synth(tilted, glint=True, noise_px=3.0)), 720, 540, measured)
    # (glints near the image centre let pitch and yaw absorb most of it)
    assert lo - 1e-6 <= res.camera.roll <= hi + 1e-6
    assert not res.accepted or abs((res.camera.yaw - 170 + 180) % 360 - 180) < 5.0


def test_scalar_rotation_matches_the_array_version():
    from hivis_orient.geometry.camera import rotation, rotations
    a = np.random.default_rng(0).uniform([-400, -90, -180], [400, 90, 180], (200, 3))
    a = np.vstack([a, [[0, 0, 0], [90, 0, 0], [180, -90, 45], [-90, 90, 180]]])
    np.testing.assert_allclose([rotation(*x) for x in a], rotations(*a.T), rtol=0, atol=1e-14)
