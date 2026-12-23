import numpy as np
import pandas as pd

from hivis_orient.evidence.sun_detect import drop_static
from hivis_orient.ingest.epochs import Alignment, detect_epochs, same_view


def test_drop_static_removes_fixed_bright_spot_keeps_moving_sun():
    az = np.linspace(90, 250, 20)
    moving = pd.DataFrame({"u": np.linspace(50, 650, 20), "v": 100.0, "sun_az": az})
    static = pd.DataFrame({"u": 400.0 + np.random.default_rng(0).normal(0, 1, 20), "v": 450.0, "sun_az": az})
    out = drop_static(pd.concat([moving, static], ignore_index=True), 720)
    assert (out["v"] == 100.0).sum() == 20
    assert (out["v"] == 450.0).sum() == 0


def test_same_view_thresholds():
    assert same_view(Alignment(True, 100, 0.005, 0.2, 1.003))
    assert not same_view(Alignment(True, 100, 0.05, 0.2, 1.0))
    assert not same_view(Alignment(False, 5, np.inf, np.inf, np.nan))


def _scene(seed, shift=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((270, 360), np.uint8)
    for _ in range(60):
        x, y = rng.integers(10, 330), rng.integers(10, 240)
        img[y:y + rng.integers(5, 25), x:x + rng.integers(5, 25)] = rng.integers(60, 255)
    return np.roll(img, shift, axis=1)


def test_epochs_split_only_on_confident_view_change():
    days = {f"2024-01-{d:02d}": _scene(1) for d in range(1, 5)}
    days["2024-01-05"] = np.full((270, 360), 128, np.uint8)        # featureless (fog): unverified
    days.update({f"2024-01-{d:02d}": _scene(1, shift=40) for d in range(6, 9)})   # camera bumped
    epochs, diag = detect_epochs(days)
    assert diag["2024-01-05"]["status"] == "unverified"
    assert len(epochs) == 2
    assert set(epochs[1].days) == {"2024-01-06", "2024-01-07", "2024-01-08"}


def test_fast_pixel_helpers_match_the_direct_formulas():
    from hivis_orient.ingest.cache import luminance_linear, min_channel, srgb_to_linear
    rgb = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    lum = luminance_linear(rgb)
    assert lum.dtype == np.float32
    assert np.allclose(lum, srgb_to_linear(rgb) @ np.array([0.2126, 0.7152, 0.0722]), atol=1e-6)
    assert np.array_equal(min_channel(rgb), rgb.min(axis=-1))
