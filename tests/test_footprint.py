"""Footprint maps and the checks of a camera model against its photo (no network)."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hivis_orient import footprint as fp
from hivis_orient.api.dem import Dem
from hivis_orient.config import Settings
from hivis_orient.evidence.pitch_bounds import level_check, level_flag
from hivis_orient.evidence.water_height import Terrain
from hivis_orient.finished import FinishedEpoch
from hivis_orient.geometry.camera import Camera, az_el
from hivis_orient.geometry.circular import posterior, vonmises_ll, yaw_grid

GRID = yaw_grid()
CAM = Camera.from_hfov(90.0, -10.0, 0.0, 60.0, 360, 240)
SURE = fp.View(CAM, GRID, posterior(vonmises_ll(GRID, 90.0, 1.0)), 0.3, 0.3, 0.5, 5.0, 0.01, 0.5)


def _at(f, east, north):
    return f.p[np.argmin(abs(f.x - north)), np.argmin(abs(f.x - east))]


def test_a_well_known_camera_has_a_sharp_wedge():
    f = fp.footprint(SURE, n_draws=100)
    assert _at(f, 60, 0) == 1.0 and _at(f, -60, 0) == 0 and _at(f, 0, 60) == 0
    assert _at(f, 110, 0) == 0                                  # beyond the range
    assert f.best[np.argmin(abs(f.x)), np.argmin(abs(f.x - 60))]
    assert f.area_m2 == pytest.approx(np.pi * 100 ** 2 * 60 / 360, rel=0.1)
    e, n, r = f.disk()
    assert 50 < e < 80 and abs(n) < 5 and r == pytest.approx(np.sqrt(f.area_m2 / np.pi))
    assert f.overlap[30] > 0.9 and f.min_cell_m <= 30


def test_doubt_about_the_direction_stays_in_the_map():
    both = posterior(np.logaddexp(vonmises_ll(GRID, 90.0, 5.0), vonmises_ll(GRID, 270.0, 5.0)))
    f = fp.footprint(replace(SURE, p_yaw=both), n_draws=300)
    assert _at(f, 60, 0) == pytest.approx(0.5, abs=0.12) and _at(f, -60, 0) == pytest.approx(0.5, abs=0.12)
    assert _at(f, 0, 60) == 0
    sure = fp.footprint(SURE, n_draws=100)
    assert all(f.overlap[s] < sure.overlap[s] for s in (10, 30, 100)) and f.min_cell_m > sure.min_cell_m


def test_a_camera_looking_up_sees_no_ground():
    f = fp.footprint(replace(SURE, cam=replace(CAM, pitch=60.0)), n_draws=20)
    assert not f.best.any() and f.min_cell_m is None and f.disk() == (0.0, 0.0, 0.0)


def _masks(cam, horizon_el=0.0):
    """Sky above and water below the line at ``horizon_el`` as camera ``cam`` sees them."""
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    _, el = az_el(cam.pixel_rays(np.column_stack([u.ravel(), v.ravel()]) + 0.5))
    el = el.reshape(u.shape)
    return el > horizon_el, el < horizon_el - 1.0, np.zeros(u.shape, bool)


def test_level_check_finds_a_tilted_and_a_shifted_horizon():
    cam = replace(CAM, pitch=-5.0)
    masks = _masks(cam)
    good = level_check(cam, *masks)
    assert good["ok"] is True and level_flag(good) is None
    # right in the middle, 8 deg of roll: up to 4 deg off at the edges
    tilted = level_check(replace(cam, roll=8.0), *masks)
    assert tilted["ok"] is False and "horizon looks wrong" in level_flag(tilted)
    steep, shallow = (level_check(replace(cam, pitch=p), *masks) for p in (-9.0, 0.0))
    assert steep["ok"] is False and "sky" in level_flag(steep)
    assert shallow["ok"] is False and "water" in level_flag(shallow)
    # trees only raise the skyline; with no skyline or water there is nothing to tell
    assert level_check(cam, *_masks(cam, 5.0)[:1], *masks[1:])["ok"] is True
    none = np.zeros((240, 360), bool)
    assert level_check(cam, none, none, none)["ok"] is None


def _river(east0):
    """Flat banks at 10 m and a river at 5 m, 80 m wide, whose near bank is ``east0`` m east."""
    z = np.full((600, 600), 10.0, np.float32) + np.random.default_rng(0).normal(0, 0.2, (600, 600)).astype(np.float32)
    z[:, 300 + east0:380 + east0] = 5.0
    return Terrain([Dem(z, 0.0, 600.0, 1.0, 32615)], [290.0], 300.0, 300.0, 0.0)


def test_water_check_finds_a_camera_on_the_wrong_bank():
    _, water, overlay = _masks(CAM)
    assert fp.water_check(CAM, water, overlay, _river(5))["ok"] is True
    assert fp.water_check(CAM, water, overlay, _river(-85))["ok"] is False        # the river is behind it
    assert fp.water_check(replace(CAM, yaw=270.0), water, overlay, _river(-85))["ok"] is True
    assert fp.water_check(CAM, np.zeros_like(water), overlay, _river(-85))["ok"] is None


def _finished(tmp_path, cam="X", **est):
    d = tmp_path / "out" / cam / "epoch0"
    d.mkdir(parents=True)
    r = {"camera": {"lat": 40.0, "lng": -90.0}, "run": {}, "epoch": {"index": 0, "start": "2026-01-01", "end": "2026-02-01"},
         "camera_model": CAM.to_dict(), "estimate": {
             "azimuth_deg": 90.0, "azimuth_sd_deg": 1.0, "elevation_sd_deg": 0.3, "roll_sd_deg": 0.3, "hfov_sd_deg": 0.5,
             "confidence": "A", "geometry_source": "sun_glint_calibration"} | est}
    (d / "orientation.json").write_text(json.dumps(r))
    return FinishedEpoch(cam, d, r)


def test_yaw_posterior_sources(tmp_path):
    ep = _finished(tmp_path)
    grid, p = fp.yaw_posterior(ep)                              # no curves: the azimuth and its sd
    assert grid[np.argmax(p)] == 90
    saved = np.zeros(360)
    saved[200] = 1.0
    np.savez(ep.path / "likelihoods.npz", grid=GRID, posterior=saved)
    assert np.argmax(fp.yaw_posterior(ep)[1]) == 200
    old = _finished(tmp_path, "OLD", geometry_source="geocalib", confidence="C")
    np.savez(old.path / "likelihoods.npz", grid=GRID, E5_shadow_vp=6 * np.cos(np.radians(2 * (GRID - 30))))
    p = fp.yaw_posterior(old)[1]                                # fused again: two-sided
    assert p[30] == pytest.approx(p[210]) and p[30] > 3 * p[120]


def test_view_uses_fitted_heights_and_widens_a_wrong_horizon(tmp_path):
    ep, table = _finished(tmp_path), tmp_path / "height_summary.csv"
    pd.DataFrame({"camId": ["X", "Y"], "epoch": "epoch0", "note": "fitted", "height_above_water_m": [8.0, 3.0],
                  "H_lo": 7.0, "H_hi": 9.0}).to_csv(table, index=False)
    view, lat, lon, src = fp.view_of(ep, table)
    assert (view.height, src, lat, lon) == (8.0, "fitted", 40.0, -90.0) and view.pitch_sd == 0.3
    view, *_, src = fp.view_of(ep, tmp_path / "none.csv", {"ok": False, "sky": {"share": 0.9, "worst_deg": 5.0}})
    assert (view.height, src) == (fp.HEIGHT_M, "assumed") and view.pitch_sd == view.roll_sd == 5.0


def test_the_map_says_whose_position_it_uses(tmp_path, monkeypatch):
    monkeypatch.setattr("hivis_orient.report.basemap.imagery_patch", lambda *a, **k: None)
    ep, s = _finished(tmp_path), Settings(data_dir=tmp_path / "d", output_dir=tmp_path / "out")
    labels = []
    monkeypatch.setattr("matplotlib.axes.Axes.scatter", lambda *a, label=None, **k: labels.append(label))
    review = {"azimuth_deg": None, "azimuth_tol_deg": 22.5, "lat": 40.001, "lng": -90.0, "flag": "wrong"}
    for r, sd in ((None, fp.POSITION_SD_M), (review, 5.0),
                  (review | {"position_tol_m": 40.0}, 20.0)):
        monkeypatch.setattr(fp.reviews, "lookup", lambda cam, epoch, r=r: r)
        view, lat, lon, _ = fp.view_of(ep)
        assert (lat, view.position_sd) == (r["lat"] if r else 40.0, sd)
        fp._figure(fp.footprint(view, 100.0, 5.0), lat, lon, view.placed, "", tmp_path / "f.png", s)
    assert labels == ["published position", "reviewed position", "reviewed position"]
    monkeypatch.setattr(fp.reviews, "lookup", lambda cam, epoch: review | {"lat": None, "lng": None, "position_tol_m": 60.0})
    view, lat, *_ = fp.view_of(ep)                              # the published position, as good as the reviewer says
    assert (lat, view.position_sd, view.placed) == (40.0, 30.0, False)


def test_analyze_writes_the_map(tmp_path, monkeypatch):
    monkeypatch.setattr("hivis_orient.report.basemap.imagery_patch", lambda *a, **k: None)
    _finished(tmp_path)
    out = tmp_path / "fp"
    out.mkdir()
    s = Settings(data_dir=tmp_path / "d", output_dir=tmp_path / "out")
    rows = fp.analyze("X", s, tmp_path / "out", None, out, None, 100.0, 5.0, False)
    assert rows[0]["status"] == "not fully checked", rows[0]
    pd.DataFrame(rows).to_csv(out / "footprint_summary.csv", index=False)
    assert fp._collect(out) == 1 and "class A" in fp._line(rows[0])
    d = out / "X" / "epoch0"
    kinds = {f["properties"]["kind"]: f for f in json.loads((d / "footprint.geojson").read_text())["features"]}
    ring = np.array(kinds["best_estimate"]["geometry"]["coordinates"][0])
    assert ring[:, 0].min() > -90.0001 and ring[:, 0].max() == pytest.approx(-90 + 100 / 85394, abs=1e-4)    # to the east
    assert kinds["equal_area_disk"]["properties"]["radius_m"] > 30
    cells = pd.read_csv(d / "footprint_cells.csv")
    assert cells["probability"].between(0, 1).all() and cells["best_estimate"].any()
    assert (d / "footprint.png").exists()


def test_a_camera_somewhere_else_has_no_usable_cell_size(tmp_path, monkeypatch):
    monkeypatch.setattr("hivis_orient.report.basemap.imagery_patch", lambda *a, **k: None)
    monkeypatch.setattr(fp, "_checks", lambda *a: ({"ok": True}, {"ok": False}, ["position or direction looks wrong"]))
    _finished(tmp_path)
    s = Settings(data_dir=tmp_path / "d", output_dir=tmp_path / "out")
    (row,) = fp.analyze("X", s, tmp_path / "out", None, tmp_path / "fp", None, 100.0, 5.0, True)
    assert row["status"] == "check" and row["min_cell_m"] is None and row["overlap_100m"] > 0


def test_a_reviewer_knows_what_is_wrong_and_how_high(tmp_path, monkeypatch):
    ep = _finished(tmp_path)
    review = {"flag": "wrong", "wrong_parts": "position;azimuth;tilt", "azimuth_deg": None, "azimuth_tol_deg": 22.5,
              "lat": None, "lng": None, "height_m": 9.0, "height_tol_m": 1.8}
    monkeypatch.setattr(fp.reviews, "lookup", lambda cam, epoch: review)
    view, *_, src = fp.view_of(ep)
    assert (view.height, src) == (9.0, "reviewed") and view.height_log_sd == pytest.approx(0.1)
    assert view.p_yaw.max() == view.p_yaw.min() and view.position_sd == fp.WRONG_POSITION_SD_M
    assert view.pitch_sd == view.roll_sd == fp.WRONG_TILT_SD_DEG
    monkeypatch.setattr("hivis_orient.report.basemap.imagery_patch", lambda *a, **k: None)
    s = Settings(data_dir=tmp_path / "d", output_dir=tmp_path / "out")
    (row,) = fp.analyze("X", s, tmp_path / "out", None, tmp_path / "fp", None, 100.0, 5.0, False)
    assert row["status"] == "check" and "azimuth is wrong" in row["flags"]


def test_seen_polygon_matches_the_map():
    geometry, area = fp.seen_polygon(CAM, 5.0, 40.0, -90.0)
    lon = np.array(geometry["coordinates"][0])[:, 0]
    assert geometry["type"] == "Polygon" and lon.min() > -90.0001 and lon.max() == pytest.approx(-90 + 100 / 85394, abs=5e-5)
    assert area == pytest.approx(fp.footprint(SURE, cell_m=2.5, n_draws=2).best.sum() * 2.5 ** 2, rel=0.02)
