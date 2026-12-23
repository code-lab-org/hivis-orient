"""Synthetic pole shadows on a ground plane: E5 must peak at the true yaw (mod 180)."""
import numpy as np

from hivis_orient.evidence.base import GeometryPrior
from hivis_orient.evidence.shadow_vp import yaw_loglik
from hivis_orient.geometry.camera import Camera, enu_dir
from hivis_orient.geometry.circular import angdiff, yaw_grid


def synth_segments(cam: Camera, sun_az: np.ndarray, rng, per_frame=6, outliers=4, cam_h=6.0):
    segs = []
    for az in sun_az:
        s_dir = enu_dir(az + 180, 0)
        rows = []
        tries = 0
        while len(rows) < per_frame and tries < 500:
            tries += 1
            # random ground point in a 60x60 m area in front of the camera
            fwd = enu_dir(cam.yaw, 0)
            right = enu_dir(cam.yaw + 90, 0)
            P = fwd * rng.uniform(8, 60) + right * rng.uniform(-30, 30) + np.array([0, 0, -cam_h])
            Q = P + s_dir * rng.uniform(3, 8)
            uv, fr = cam.project_dirs(np.stack([P / np.linalg.norm(P), Q / np.linalg.norm(Q)]))
            if cam.in_view(uv, fr).all() and np.linalg.norm(uv[1] - uv[0]) > 12:
                rows.append(np.concatenate([uv[0], uv[1]]))
        for _ in range(outliers):
            a = rng.uniform(0, cam.width, 2)
            b = a + rng.normal(0, 30, 2)
            rows.append(np.array([a[0], rng.uniform(0, cam.height), b[0], rng.uniform(0, cam.height)]))
        segs.append(np.array(rows))
    return segs


def test_shadow_vp_recovers_yaw():
    rng = np.random.default_rng(1)
    truth = Camera.from_hfov(140, -20, 0, 80, 360, 270)
    sun_az = np.concatenate([np.linspace(100, 260, 15), np.linspace(70, 290, 15)])
    segs = synth_segments(truth, sun_az, rng)
    prior = GeometryPrior(-20, 2, 0, 1, 80, 5)
    ll = yaw_loglik(segs, sun_az, yaw_grid(1.0), prior, 360, 270)
    peak = yaw_grid(1.0)[np.argmax(ll)]
    assert min(angdiff(peak, 140), angdiff(peak, 320)) < 4
