"""A "fitted" height is kept only if it is fitted on most sets of frames."""
import json

import numpy as np
import pandas as pd
import pytest

from hivis_orient import height
from hivis_orient.config import Settings
from hivis_orient.evidence.water_height import HeightFit
from hivis_orient.preprocess.medians import bright_groups


def _fit(note="fitted", A=3.0):
    fit = HeightFit(True, note)
    fit.A, fit.H, fit.z_w, fit.flags = A, A + 1.0, 100.0, []
    return fit


def _check(*notes):
    """frame_check of a fitted height whose refits have these notes (None: too few frames)."""
    first, taken = _fit(), []

    def refit(take):
        note = notes[len(taken)]
        taken.append(take)
        if note is None:
            raise RuntimeError("only 0 clear frames available")
        return _fit(note, 3.0 + len(taken))
    return first, height.frame_check(first, refit), taken


@pytest.mark.parametrize("notes,n,kept", [
    (("fitted", "fitted", "fitted"), 4, True),
    (("fitted", "upper bound only", "fitted"), 3, True),
    (("fitted", None, "fitted"), 3, True),
    (("fitted", "fitted (irregular profile)", "upper bound only"), 2, False),
    ((None, None, "fitted"), 2, False),
    ((None, None, None), 1, False)])
def test_three_of_four(notes, n, kept):
    fit, res, _ = _check(*notes)
    assert (res["n_fitted"], res["n_sets"], len(res["fits"])) == (n, 4, 4)
    assert fit.note == ("fitted" if kept else height.FRAMES_NOTE)
    assert bool(fit.flags) != kept
    if not kept:
        assert f"only {n} of 4" in fit.flags[0]


def test_the_heights_and_reasons_are_recorded():
    fit, res, _ = _check("fitted", None, "poor match")
    assert [r["height_above_ground_m"] for r in res["fits"]] == [3.0, 4.0, None, 6.0]
    assert res["height_range_m"] == 3.0 and "only 0 clear frames" in res["fits"][2]["note"]
    assert "3.0, 4.0, -, 6.0 m" in fit.flags[0]
    json.dumps(res)


def test_the_sets_share_no_day_and_cover_all():
    days = [f"2026-05-{d:02d}" for d in range(1, 21)]
    man = pd.DataFrame([{"date_local": d, "sun_el": 50.0 + k, "k": k} for d in days for k in range(4)])
    sets = [{d for g in bright_groups(man, 3, 100, take) for d in g["date_local"]} for take in _check(*["fitted"] * 3)[2]]
    assert len(sets) == height.FRAME_SETS and sum(map(len, sets)) == len(days) and set.union(*sets) == set(days)


@pytest.mark.parametrize("first,refits,note", [("fitted", ["fitted"] * 3, "fitted"),
                                               ("fitted", ["poor match"] * 3, height.FRAMES_NOTE),
                                               ("poor match", [], "poor match")])
def test_the_tool_refits_only_fitted_views(tmp_path, monkeypatch, first, refits, note):
    """...and gives no TAT-C height for a view that fails the check."""
    from types import SimpleNamespace
    d = tmp_path / "src" / "CAM" / "epoch0"
    d.mkdir(parents=True)
    (d / "orientation.json").write_text(json.dumps({"camera": {"lat": 41.0, "lng": -96.0, "stateAbrv": "NE"}}))
    dem = SimpleNamespace(sample=lambda x, y: np.full(np.shape(x), 99.0), z=np.zeros((3, 3)))
    terr = SimpleNamespace(dems=[dem], x0=0.0, y0=0.0)
    notes = iter([first, *refits])
    monkeypatch.setattr(height, "load_scene", lambda ep, s, take=slice(None): SimpleNamespace(
        cam=SimpleNamespace(yaw=0.0), review=None, segmentation="t", frames=[], medians=[None], lat=41.0, lon=-96.0))
    monkeypatch.setattr(height, "_fit", lambda *a, **k: (_fit(next(notes)), {"used": False}, terr))
    monkeypatch.setattr(height, "_figure", lambda *a: None)
    (row,) = height.analyze("CAM", Settings(tmp_path / "d", tmp_path / "o"), tmp_path / "src", None, tmp_path / "out")
    assert row["note"] == note and next(notes, None) is None
    assert (row["tatc_height"] is not None) == (note == "fitted")
    saved = json.loads((tmp_path / "out" / "CAM" / "epoch0" / "height.json").read_text())
    assert (saved["frame_check"] is None) == (first != "fitted") and row["frame_check_fitted"] == {
        "fitted": 4, height.FRAMES_NOTE: 1}.get(note)
