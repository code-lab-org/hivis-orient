"""Loading finished orientation results for the height and horizon tools."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from hivis_orient import finished
from hivis_orient.config import Settings
from hivis_orient.preprocess.medians import bright_groups

W, H = 64, 48
MODEL = {"yaw": 10.0, "pitch": -12.0, "roll": 0.5, "f": 50.0, "width": W, "height": H, "k1": -0.1}
DAYS = [f"2026-05-{d:02d}" for d in range(1, 7)]


def _epoch(root, cam="CAM", name="epoch0", model=MODEL, status=None):
    d = root / cam / name
    d.mkdir(parents=True)
    (d / "orientation.json").write_text(json.dumps({
        "camera": {"camId": cam, "lat": 40.0, "lng": -90.0}, "camera_model": model, "epoch": {"days": DAYS},
        "estimate": {"azimuth_sd_deg": 3.0}}), encoding="utf-8")
    if status:
        (root / cam / "_status.json").write_text(json.dumps({"status": status}), encoding="utf-8")


def _manifest(per_day=10):
    return pd.DataFrame([{"camId": "CAM", "filename": f"{d}_{k}.jpg", "variant": "720", "date_local": d,
                          "day_type": "clear", "sun_el": 6.0 * (k + 1)} for d in DAYS for k in range(per_day)])


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """A camera with a manifest, whose downloads write a noisy grey image, and no reviews."""
    s = Settings(data_dir=tmp_path / "data", output_dir=tmp_path / "out", cpu_workers=1).ensure()
    (s.data_dir / "manifests").mkdir(parents=True, exist_ok=True)
    _manifest().to_parquet(s.data_dir / "manifests" / "CAM.parquet")
    rng = np.random.default_rng(0)

    def download(http, items, **kw):
        for _, p in items:
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), rng.integers(90, 110, (H, W, 3), np.uint8))
        return []

    def segment(images):
        sky = np.zeros((H, W), bool)
        sky[:10] = True
        return sky, ~sky, "test"
    monkeypatch.setattr(finished, "download_many", download)
    monkeypatch.setattr(finished, "segment_sky_water", segment)
    monkeypatch.setattr(finished.reviews, "lookup", lambda cam, epoch: None)
    return s


def test_epochs_come_from_the_fallback_when_the_source_run_failed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _epoch(a, status="failed")
    _epoch(b, name="epoch0")
    _epoch(b, name="epoch1")
    got = finished.finished_epochs("CAM", a, b)
    assert [(e.name, e.source) for e in got] == [("epoch0", "b"), ("epoch1", "b")]
    assert finished.finished_epochs("CAM", a, None) == [] and finished.finished_epochs("OTHER", a, b) == []
    _epoch(a, cam="GOOD", status="ok")
    assert finished.finished_epochs("GOOD", a, b)[0].source == "a"


def test_scene_without_a_review(tmp_path, settings):
    _epoch(tmp_path / "src")
    (ep,) = finished.finished_epochs("CAM", tmp_path / "src", None)
    sc = finished.load_scene(ep, settings)
    assert (sc.cam.yaw, sc.cam.pitch, sc.yaw_sd, sc.lat, sc.lon) == (10.0, -12.0, 3.0, 40.0, -90.0)
    assert not sc.azimuth_reviewed and not sc.position_reviewed and sc.segmentation == "test"
    assert len(sc.frames) == finished.N_GROUPS * finished.PER_GROUP and len(sc.medians) == finished.N_GROUPS
    assert sc.sky.shape == sc.water.shape == sc.overlay.shape == (H, W)


@pytest.mark.parametrize("azimuth,lat,lng", [(200.0, None, None), (None, 41.0, -91.0), (200.0, 41.0, -91.0),
                                             (200.0, 41.0, None)])
def test_a_review_replaces_the_azimuth_and_position(tmp_path, settings, monkeypatch, azimuth, lat, lng):
    monkeypatch.setattr(finished.reviews, "lookup", lambda cam, epoch: {
        "azimuth_deg": azimuth, "azimuth_tol_deg": 5.0, "lat": lat, "lng": lng})
    _epoch(tmp_path / "src")
    sc = finished.load_scene(finished.finished_epochs("CAM", tmp_path / "src", None)[0], settings)
    assert sc.azimuth_reviewed == (azimuth is not None) and sc.position_reviewed == (lng is not None)
    assert (sc.cam.yaw, sc.yaw_sd) == ((200.0, 2.5) if azimuth is not None else (10.0, 3.0))
    assert (sc.lat, sc.lon) == ((41.0, -91.0) if lng is not None else (40.0, -90.0))


def test_unusable_epochs_say_why(tmp_path, settings):
    def load(**kw):
        root = tmp_path / f"src{len(list(tmp_path.iterdir()))}"
        _epoch(root, **kw)
        return finished.load_scene(finished.finished_epochs("CAM", root, None)[0], settings)
    with pytest.raises(RuntimeError, match="no camera model"):
        load(model=None)
    with pytest.raises(RuntimeError, match="do not match the camera model's size"):
        load(model=MODEL | {"width": 2 * W})
    _manifest().iloc[:0].to_parquet(settings.data_dir / "manifests" / "CAM.parquet")
    with pytest.raises(RuntimeError, match="only 0 clear frames"):
        load()


def test_bright_groups_split_the_days_in_order():
    groups = bright_groups(_manifest(), 3, 4)
    assert [sorted(set(g.date_local)) for g in groups] == [DAYS[:2], DAYS[2:4], DAYS[4:]]
    assert all(len(g) == 4 and (g.sun_el >= 36.0).all() for g in groups)       # 0.6 x the day's 60 deg
    assert bright_groups(_manifest().iloc[:0], 3, 4) == []
