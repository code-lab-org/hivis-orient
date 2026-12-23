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


def test_pixel_ray_roundtrip_up_to_the_fold():
    """Strong barrel distortion: round trip right up to the largest radius the model makes."""
    k1 = -0.26
    cam = Camera.from_hfov(0, 0, 0, 75, 360, 202, k1=k1)
    rn_max = 1 / np.sqrt(-3 * k1)
    rn = np.linspace(0.0, 0.999 * rn_max, 40)
    ang = np.linspace(0, 2 * np.pi, 40)
    d = np.column_stack([rn * np.cos(ang), rn * np.sin(ang), np.ones_like(rn)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d @ cam.R                                    # camera frame -> world
    uv, _ = cam.project_dirs(d)
    assert np.isfinite(uv).all()
    assert np.allclose(cam.pixel_rays(uv), d, atol=1e-7)


def test_pixels_beyond_the_fold_have_no_ray():
    """k1 = -0.26 at HFOV 75: the image edge lies past the largest radius the model can
    produce. Those pixels used to get rays tens of degrees off; now they are NaN, and
    directions past the fold no longer project back into the image."""
    cam = Camera.from_hfov(0, 0, 0, 75, 360, 202, k1=-0.26)
    rays = cam.pixel_rays(np.array([[0.0, 101.0], [cam.cx, cam.cy], [45.0, 101.0]]))
    assert np.isnan(rays[0]).all()
    assert np.isfinite(rays[1:]).all()
    uv, front = cam.project_azel([-60.0], [0.0])     # far outside: would fold back inside
    assert front[0] and np.isnan(uv).all()
    assert not cam.in_view(uv, front)[0]
