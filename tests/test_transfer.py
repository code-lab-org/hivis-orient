"""Carrying a calibration from one view epoch to another (synthetic scenery, no network)."""
import datetime as dt
from dataclasses import replace

import cv2
import numpy as np
import pytest

from hivis_orient.evidence.base import GeometryPrior
from hivis_orient.fusion import transfer
from hivis_orient.fusion.calibrate import CalibResult
from hivis_orient.fusion.posterior import fuse
from hivis_orient.geometry.camera import Camera, angles_from_rotation, rotation
from hivis_orient.geometry.circular import angdiff, yaw_grid

PRIOR = GeometryPrior(-10.0, 5.0, 0.0, 3.0, 75.0, 10.0, "geocalib")
W, H = 360, 240
SD = {"yaw": 0.3, "pitch": 0.3, "roll": 0.3, "hfov": 1.0}


def _scene(seed=0):
    """Random blobs on the sphere: (directions, gray values, sizes in deg)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(9000, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True), rng.integers(0, 255, 9000), rng.uniform(0.4, 1.6, 9000)


def _photo(cam, scene, seed):
    dirs, value, size = scene
    img = np.full((cam.height, cam.width), 128, np.uint8)
    uv, front = cam.project_dirs(dirs)
    for (u, v), g, s in zip(uv[front], value[front], size[front]):
        if -20 < u < cam.width + 20 and -20 < v < cam.height + 20:
            cv2.circle(img, (int(round(u)), int(round(v))), max(1, int(np.radians(s) * cam.f)), int(g), -1)
    noise = np.random.default_rng(seed).normal(0, 6, img.shape)
    return np.clip(cv2.GaussianBlur(img, (3, 3), 0) + noise, 0, 255).astype(np.uint8)


def _days(cam, scene, first, n=4):
    start = dt.date(2026, 1, 1) + dt.timedelta(first)
    return {start + dt.timedelta(i): _photo(cam, scene, first + i) for i in range(n)}


CAM_A = Camera.from_hfov(100.0, -12.0, 2.0, 75.0, W, H, k1=-0.1)
CAM_B = replace(CAM_A, yaw=118.0, pitch=-15.0, roll=-3.0)


@pytest.mark.parametrize("angles", [(286.0, -12.0, -7.0), (3.0, 20.0, 170.0), (180.0, 0.0, 0.0)])
def test_angles_from_rotation_inverts_rotation(angles):
    assert np.allclose(angles_from_rotation(rotation(*angles)), angles)


def test_carry_recovers_the_turned_view():
    scene = _scene()
    calib = CalibResult(True, CAM_A, SD)
    c = transfer.carry(3, calib, _days(CAM_A, scene, 0), _days(CAM_B, scene, 30), None)
    assert c is not None and c.source == 3 and c.n_pairs >= transfer.MIN_VOTES
    assert angdiff(c.camera.yaw, 118.0) < 1 and abs(c.camera.pitch + 15) < 1 and abs(c.camera.roll + 3) < 1
    assert (c.camera.f, c.camera.k1) == (CAM_A.f, CAM_A.k1)
    assert c.sd["yaw"] >= transfer.SD_FLOOR_DEG


def test_carry_declines_other_scenery_and_blank_images():
    calib, a = CalibResult(True, CAM_A, SD), _days(CAM_A, _scene(), 0)
    assert transfer.carry(0, calib, a, _days(CAM_B, _scene(9), 30), None) is None
    assert transfer.carry(0, calib, a, {dt.date(2026, 3, 1): np.zeros((H, W), np.uint8)}, None) is None
    assert transfer.carry(0, calib, a, {}, None) is None


def test_day_pairs_prefer_near_days_then_the_same_season():
    a = [dt.date(2025, 1, 1) + dt.timedelta(i) for i in range(300)]
    pairs = transfer._day_pairs(a, [dt.date(2026, 1, 5), dt.date(2026, 6, 1)])
    assert len(pairs) == len(set(pairs)) == transfer.MAX_PAIRS
    assert (dt.date(2025, 1, 5), dt.date(2026, 1, 5)) in pairs


def _carried(yaw):
    return transfer.Carried(1, replace(CAM_A, yaw=yaw), {"yaw": 1.6, "pitch": 1.6, "roll": 1.6, "hfov": 1.0},
                            18.0, 9, 200, 40)


def test_fuse_uses_a_carried_orientation_where_there_is_no_calibration():
    grid = yaw_grid()
    est = fuse(grid, [], CalibResult(False, None, reason="too few observations"), PRIOR, carried=_carried(118.0))
    assert est.confidence == "B" and est.geometry_source == "carried_calibration"
    assert angdiff(est.yaw, 118.0) < 0.1 and est.pitch == CAM_A.pitch
    assert any("carried over from epoch 1" in f for f in est.flags)
    assert not any("weak" in f for f in est.flags)
    assert fuse(grid, [], None, PRIOR).geometry_source == PRIOR.source


def test_a_calibration_is_kept_and_compared_with_the_carried_orientation():
    grid, calib = yaw_grid(), CalibResult(True, CAM_A, SD)
    alone, same, other = (fuse(grid, [], calib, PRIOR, carried=c) for c in (None, _carried(101.0), _carried(150.0)))
    assert alone.yaw == same.yaw == other.yaw and other.geometry_source == "sun_glint_calibration"
    assert not any("contradicts" in f for f in same.flags)
    assert any("contradicts epoch 1" in f for f in other.flags)
