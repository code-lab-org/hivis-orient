import numpy as np
import pytest

from hivis_orient.geometry.camera import Camera, enu_dir, gravity_from_vertical_vp
from hivis_orient.geometry.circular import angdiff, credible_arc, posterior, vonmises_ll, yaw_grid


def test_optical_axis_projects_to_center():
    cam = Camera.from_hfov(37, -12, 3, 80, 720, 540)
    uv, front = cam.project_azel([37], [-12])
    assert front[0]
    assert np.allclose(uv[0], [cam.cx, cam.cy], atol=1e-6)


def test_right_is_clockwise_and_up_is_top():
    cam = Camera.from_hfov(90, 0, 0, 80, 720, 540)
    uv, _ = cam.project_azel([100, 90], [0, 10])
    assert uv[0, 0] > cam.cx          # larger azimuth -> right
    assert uv[1, 1] < cam.cy          # higher elevation -> up


def test_positive_roll_horizon_descends_right():
    cam = Camera.from_hfov(0, 0, 5, 80, 720, 540)
    uv, _ = cam.project_azel([-20, 20], [0, 0])
    assert uv[1, 1] > uv[0, 1]


@pytest.mark.parametrize("k1", [0.0, -0.08])
def test_pixel_ray_roundtrip(k1):
    cam = Camera.from_hfov(200, -20, -4, 95, 720, 540, k1=k1)
    rng = np.random.default_rng(0)
    d = enu_dir(200 + rng.uniform(-30, 30, 50), -20 + rng.uniform(-20, 20, 50))
    uv, fr = cam.project_dirs(d)
    back = cam.pixel_rays(uv)
    assert np.allclose(back, d, atol=1e-6)


def test_gravity_from_vertical_vp():
    cam = Camera.from_hfov(123, -17, 4, 70, 720, 540)
    vp = cam.vanishing_point_h(np.array([0, 0, 1.0]))[0]
    p, r = gravity_from_vertical_vp(vp, cam.f, cam.cx, cam.cy)
    assert p == pytest.approx(-17, abs=1e-6)
    assert r == pytest.approx(4, abs=1e-6)


def test_circular_helpers():
    g = yaw_grid(1.0)
    p = posterior(vonmises_ll(g, 355, 10))
    lo, hi, hw = credible_arc(g, p, 0.95)
    assert angdiff(g[np.argmax(p)], 355) < 1
    assert 15 < hw < 25
    assert angdiff(lo, 335) < 3 and angdiff(hi, 15) < 3


def test_smooth_ll_widens_but_keeps_peak():
    from hivis_orient.geometry.circular import smooth_ll
    g = yaw_grid(1.0)
    ll = vonmises_ll(g, 10, 2)
    sm = smooth_ll(ll, g, 8)
    assert angdiff(g[np.argmax(sm)], 10) <= 1
    _, _, hw_raw = credible_arc(g, posterior(ll), 0.68)
    _, _, hw_sm = credible_arc(g, posterior(sm), 0.68)
    assert 7 < hw_sm < 10 and hw_raw < 3


def test_rotations_batched_matches_scalar():
    from hivis_orient.geometry.camera import rotation, rotations
    rng = np.random.default_rng(2)
    a = rng.uniform([0, -80, -30], [360, 80, 30], (20, 3))
    batched = rotations(a[:, 0], a[:, 1], a[:, 2])
    assert batched.shape == (20, 3, 3)
    assert np.allclose(batched, np.stack([rotation(*x) for x in a]), atol=1e-14)
    assert np.allclose(batched @ batched.transpose(0, 2, 1), np.eye(3), atol=1e-12)


def test_division_model_roundtrip_to_wide_angles():
    """Strong barrel distortion (division model): exact round trip for directions up to
    80 deg off-axis, every pixel of the frame has a ray, and HFOV is the true angle."""
    for k1 in (-0.35, -0.26, -0.1, 0.1):
        cam = Camera.from_hfov(0, 0, 0, 75, 360, 202, k1=k1)
        assert abs(cam.hfov - 75.0) < 1e-9
        th = np.radians(np.linspace(0.0, 80.0 if k1 < 0 else 40.0, 40))
        ang = np.linspace(0, 2 * np.pi, 40)
        rn = np.tan(th)
        d = np.column_stack([rn * np.cos(ang), rn * np.sin(ang), np.ones_like(rn)])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d = d @ cam.R                                    # camera frame -> world
        uv, _ = cam.project_dirs(d)
        assert np.isfinite(uv).all()
        assert np.allclose(cam.pixel_rays(uv), d, atol=1e-9)
        vv, uu = np.mgrid[0:202:3, 0:360:3]
        assert np.isfinite(cam.pixel_rays(np.column_stack([uu.ravel(), vv.ravel()]))).all()


def test_true_fov_matches_edge_pixel_rays():
    """hfov / vfov equal the angle between the rays through opposite edge midpoints."""
    cam = Camera.from_hfov(0, 0, 0, 100, 720, 540, k1=-0.22)
    l, r, t, b = cam.pixel_rays(np.array([[-0.5, cam.cy], [719.5, cam.cy], [cam.cx, -0.5], [cam.cx, 539.5]]))
    assert abs(np.degrees(np.arccos(l @ r)) - cam.hfov) < 1e-6
    assert abs(np.degrees(np.arccos(t @ b)) - cam.vfov) < 1e-6
    assert abs(cam.hfov - 100.0) < 1e-9


def test_pixels_beyond_90_deg_have_no_ray():
    """Division model, k1 < 0: radii r_d >= 1/sqrt(-k1) are 90 deg or more off-axis (no ray);
    directions behind the camera never project."""
    from hivis_orient.geometry.camera import undistort_radius
    k1 = -0.3
    assert np.isnan(undistort_radius([1 / np.sqrt(-k1) + 1e-6, 3.0], k1)).all()
    assert np.isfinite(undistort_radius([1 / np.sqrt(-k1) - 1e-3], k1)).all()
    cam = Camera.from_hfov(0, 0, 0, 75, 360, 202, k1=k1)
    uv, front = cam.project_azel([150.0], [0.0])
    assert not front[0] and not cam.in_view(uv, front)[0]
