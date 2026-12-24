"""Horizon check on a synthetic view: flat plain, water out to 500 m, true pitch -10 deg."""
import numpy as np

from hivis_orient.evidence import pitch_bounds as pb
from hivis_orient.geometry.camera import Camera, az_el
from hivis_orient.geometry.horizon import Horizon

W, H = 360, 240
TRUE = Camera.from_hfov(90.0, -10.0, 0.0, 90.0, W, H, -0.2)
CAM_H = 10.0


def _masks():
    vv, uu = np.mgrid[0:H, 0:W]
    _, el = az_el(TRUE.pixel_rays(np.column_stack([uu.ravel() + 0.5, vv.ravel() + 0.5])))
    el = el.reshape(H, W)
    sky = el > -np.degrees(np.arctan(CAM_H / 3000.0))          # plain to 3 km, then sky
    water = el < -np.degrees(np.arctan(CAM_H / 500.0))         # water out to 500 m
    return sky, water, np.zeros_like(sky)


# the terrain horizon for a camera H_MAX_M up: lower than the true one (H_MAX_M > CAM_H)
HZ = Horizon(np.arange(0, 360, 0.1), np.full(3600, -np.degrees(np.arctan(pb.H_MAX_M / 3000.0))),
             np.full(3600, 3000.0), 0.1)


def test_true_model_is_consistent():
    sky, water, ov = _masks()
    r = pb.check(TRUE, sky, water, ov, HZ)
    assert r["verdict"] == "consistent", r
    assert r["pitch_correction_min_deg"] <= 0.1 <= 1.0 <= r["pitch_correction_max_deg"]


def test_too_steep_and_too_shallow():
    sky, water, ov = _masks()
    steep = Camera(TRUE.yaw, TRUE.pitch - 2.0, TRUE.roll, TRUE.f, W, H, TRUE.k1)
    r = pb.check(steep, sky, water, ov, HZ)
    assert r["verdict"].startswith("pitch too steep") and 1.5 < r["pitch_correction_min_deg"] < 2.0
    shallow = Camera(TRUE.yaw, TRUE.pitch + 3.0, TRUE.roll, TRUE.f, W, H, TRUE.k1)
    r = pb.check(shallow, sky, water, ov, HZ)
    assert r["verdict"].startswith("pitch too shallow") and -3.0 < r["pitch_correction_max_deg"] < -1.5


def test_no_sky_no_water():
    z = np.zeros((H, W), bool)
    assert pb.check(TRUE, z, z, z, HZ)["verdict"].startswith("no skyline")


def test_verdicts():
    assert pb.verdict(-27.2, -28.2) == "pitch too shallow by at least 28.2 deg"    # pinned down
    assert pb.verdict(1.1, 0.8).startswith("pitch too steep")
    assert pb.verdict(3.0, 0.0).startswith("inconsistent")
    assert pb.verdict(None, 2.0) == "consistent"
