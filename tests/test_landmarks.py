"""Azimuth and position from points matched between photo and map."""
from dataclasses import replace

import numpy as np
import pytest

from hivis_orient.geometry.camera import Camera
from hivis_orient.landmarks import solve, solve_matches

CAM = Camera.from_hfov(0.0, -10.0, 2.0, 80.0, 720, 540, -0.1)
TRUE = replace(CAM, yaw=130.0)


def _matches(pos, az=(100.0, 118.0, 133.0, 160.0), r=(40.0, 150.0, 60.0, 90.0)):
    """Photo points (fractions) and map points (m) of landmarks seen from ``pos``."""
    az, r = np.array(az), np.array(r)
    uv, front = TRUE.project_azel(az, -np.degrees(np.arctan(4.0 / r)))
    assert TRUE.in_view(uv, front).all()
    return uv / [719, 539], np.add(pos, np.column_stack([r * np.sin(np.radians(az)), r * np.cos(np.radians(az))]))


def test_azimuth_from_a_placed_camera():
    uv, en = _matches((0, 0))
    for n in (1, 4):
        s = solve(CAM, uv[:n], en[:n], 5.0)
        assert s["azimuth_deg"] == pytest.approx(130, abs=0.3) and s["n"] == n
    one = solve(CAM, uv[:1], en[:1], 5.0)
    assert one["azimuth_tol_deg"] > 2 * s["azimuth_tol_deg"]                 # 5 m at 40 m is 7 deg


def test_position_and_azimuth():
    uv, en = _matches((60, -45))
    s = solve(CAM, uv, en, 100.0)
    assert s["azimuth_deg"] == pytest.approx(130, abs=1) and not s["ambiguous"]
    assert np.hypot(s["east_m"] - 60, s["north_m"] + 45) < 3
    en[1] += 60                                                              # a wrong match
    bad = solve(CAM, uv, en, 100.0)
    assert bad["rms_deg"] > 1 and bad["position_tol_m"] > 2 * s["position_tol_m"]


def test_matches_in_degrees_and_a_known_azimuth():
    from pyproj import Transformer
    t = Transformer.from_crs("+proj=aeqd +lat_0=40 +lon_0=-90 +datum=WGS84 +units=m", "EPSG:4326", always_xy=True)
    uv, en = _matches((60, -45))
    lng, lat = t.transform(en[:, 0], en[:, 1])
    m = [{"u": u, "v": v, "lat": a, "lng": o} for (u, v), a, o in zip(uv, lat, lng)]
    r = solve_matches(CAM, m[:2], 40.0, -90.0, 15.0)
    assert r["azimuth"] and r["position"] is None and r["needed"] == 3
    r = solve_matches(CAM, m[:2], 40.0, -90.0, 15.0, yaw_prior=(130.0, 1.0))["position"]
    lng, lat = t.transform(60, -45)
    assert r["used_known_azimuth"] and r["lat"] == pytest.approx(lat, abs=5e-5) and r["lng"] == pytest.approx(lng, abs=5e-5)
    assert solve_matches(CAM, [], 40.0, -90.0, 15.0)["azimuth"] is None
    with pytest.raises(ValueError):
        solve_matches(CAM, [m[0] | {"lat": float("nan")}], 40.0, -90.0, 15.0)
