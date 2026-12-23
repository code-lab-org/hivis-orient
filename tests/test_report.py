"""Map tiles and figure output (no network)."""
import io
import types

import numpy as np
import pytest
from PIL import Image

from hivis_orient import pipeline
from hivis_orient.config import Settings
from hivis_orient.evidence.base import Context, Evidence
from hivis_orient.report import basemap


class _Tiles:
    """Serves tiles whose pixels encode their own global position."""

    def __init__(self):
        self.calls = 0

    def get(self, url):
        self.calls += 1
        y, x = (int(v) for v in url.split("/")[-2:])
        v, u = np.mgrid[y * 256:(y + 1) * 256, x * 256:(x + 1) * 256]
        buf = io.BytesIO()
        Image.fromarray(np.stack([u % 251, v % 241, (u + v) % 239], axis=-1).astype(np.uint8)).save(buf, "PNG")
        return types.SimpleNamespace(content=buf.getvalue())


@pytest.mark.parametrize("lat,lon,most", [(39.7, -105.0, 9), (25.3, -80.4, 9), (64.8, -147.7, 16)])
def test_imagery_patch_requests_only_the_tiles_it_shows(tmp_path, lat, lon, most):
    http, s = _Tiles(), Settings(tmp_path, tmp_path)
    img, mpp, (cx, cy) = basemap.imagery_patch(lat, lon, s, http=http)
    assert http.calls <= most
    assert abs(img.shape[0] * mpp - 600) < 2 * mpp and abs(img.shape[1] * mpp - 600) < 2 * mpp
    assert abs(cx - img.shape[1] / 2) < 1.5 and abs(cy - img.shape[0] / 2) < 1.5
    x, y = basemap._tile_xy(lat, lon, 16)                   # every pixel is at its true position
    u0, v0 = round(x * 256 - cx), round(y * 256 - cy)
    v, u = np.mgrid[v0:v0 + img.shape[0], u0:u0 + img.shape[1]]
    assert np.array_equal(img, np.stack([u % 251, v % 241, (u + v) % 239], axis=-1))
    basemap.imagery_patch(lat, lon, s, http=None)           # served from the cache


def test_one_failing_figure_does_not_stop_the_others(tmp_path, monkeypatch, caplog):
    def ok(name):
        return lambda *a, **k: tmp_path / name

    def broken(*a, **k):
        raise ValueError("boom")
    monkeypatch.setattr(pipeline.plots, "polar_yaw", broken)
    monkeypatch.setattr(pipeline.plots, "sun_overlay", ok("sun_track_overlay.png"))
    monkeypatch.setattr(pipeline.plots, "illumination_curves", ok("illumination_stats.png"))
    monkeypatch.setattr(pipeline, "imagery_patch", broken)
    monkeypatch.setattr(pipeline, "_save_masks_png", ok("masks.png"))
    import pandas as pd
    ctx = Context({"camId": "X", "lat": 40, "lng": -105}, Settings(tmp_path, tmp_path),
                  pd.DataFrame({"time": [pd.Timestamp("2024-05-01", tz="UTC")]}), np.zeros((1, 4, 4, 3), np.uint8), (4, 4))
    est = types.SimpleNamespace(to_dict=dict, evidence=[], posterior=None, yaw=0.0)
    files = pipeline._save_figures(ctx, est, None, types.SimpleNamespace(accepted=False, inliers=None),
                                   Evidence("E4", True), Evidence("E7", False), tmp_path)
    assert list(files) == ["sun_overlay", "illumination", "masks"]
    assert "figure polar failed: boom" in caplog.text and "figure fov_map failed" in caplog.text
