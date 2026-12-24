"""The height and horizon summaries keep the cameras that a run does not include."""
import pandas as pd

from hivis_orient.finished import update_summary


def _row(cam, epoch, h, **kw):
    return {"camId": cam, "epoch": epoch, "available": True, "height_above_water_m": h, "tatc_flag": None, **kw}


def _read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_a_rerun_replaces_only_its_own_camera(tmp_path):
    p = tmp_path / "height_summary.csv"
    update_summary(p, [_row("A", "epoch0", 5.17), _row("A", "epoch1", 6.0)])
    update_summary(p, [_row("B", "epoch0", 0.1 + 0.2, flags="x, y | z")])
    before = _read(p)
    assert list(before.camId) == ["A", "A", "B"]
    # A now has one epoch and a new column; B's row keeps its exact text
    update_summary(p, [_row("A", "epoch0", 4.0, note="fitted")])
    after = _read(p)
    assert list(zip(after.camId, after.epoch)) == [("B", "epoch0"), ("A", "epoch0")]
    a, b = after[after.camId == "A"].iloc[0], after[after.camId == "B"].iloc[0]
    assert a.height_above_water_m == "4.0" and a.note == "fitted" and a.tatc_flag == ""
    was = before[before.camId == "B"].iloc[0]
    assert all(b[c] == was[c] for c in before.columns) and b.note == ""


def test_a_failed_rerun_is_shown_and_no_result_changes_nothing(tmp_path):
    p = tmp_path / "height_summary.csv"
    update_summary(p, [])
    assert not p.exists()
    update_summary(p, [_row("A", "epoch0", 5.0), _row("B", "epoch0", 7.0)])
    update_summary(p, [])
    assert list(_read(p).camId) == ["A", "B"]
    update_summary(p, [{"camId": "A", "available": False, "note": "error: boom"}])
    t = _read(p).set_index("camId")
    assert list(t.index) == ["B", "A"] and t.at["B", "height_above_water_m"] == "7.0"
    assert t.at["A", "note"] == "error: boom" and t.at["A", "height_above_water_m"] == ""
