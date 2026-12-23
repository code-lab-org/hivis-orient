"""Command-line edge cases and output housekeeping (no network)."""
import logging

import pytest

from hivis_orient import cli, pipeline
from hivis_orient.config import Settings


def _main(tmp_path, *argv):
    cli.main(["--data-dir", str(tmp_path / "data"), "--output-dir", str(tmp_path / "out"), *argv])


@pytest.mark.parametrize("cmd", ["validate", "summarize"])
def test_commands_without_results_say_so(tmp_path, capsys, cmd):
    _main(tmp_path, cmd)
    assert "no results" in capsys.readouterr().out
    assert not (tmp_path / "out" / "summary.csv").exists()


def test_fetch_skips_an_unknown_camera_and_continues(tmp_path, monkeypatch, capsys, caplog):
    import pandas as pd

    from hivis_orient.api import nims
    from hivis_orient.ingest import sampler
    monkeypatch.setattr(nims.NimsClient, "camera", lambda self, cid: None if cid == "nope" else {"camId": cid})
    monkeypatch.setattr(sampler, "fetch_camera", lambda cam, *a, **k: pd.DataFrame())
    with caplog.at_level(logging.ERROR):
        _main(tmp_path, "fetch", "nope", "good")
    assert "unknown camId nope" in caplog.text
    assert "good {'frames': 0}" in capsys.readouterr().out


def test_stale_epochs_are_removed_but_other_files_are_kept(tmp_path):
    for name in ("epoch0", "epoch1", "epoch2", "epoch10", "epoch_notes"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "orientation.json").write_text("{}")
    (tmp_path / "epoch2" / "my_notes.txt").write_text("keep")
    pipeline._remove_stale_epochs(tmp_path, {0})
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        "epoch0/orientation.json", "epoch2/my_notes.txt", "epoch_notes/orientation.json"]
    assert not (tmp_path / "epoch1").exists() and not (tmp_path / "epoch10").exists()


def test_a_run_that_analyses_nothing_keeps_earlier_results(tmp_path, monkeypatch, caplog):
    import pandas as pd
    out = tmp_path / "o"
    for name in ("epoch0", "epoch1"):
        (out / "x" / name).mkdir(parents=True)
        (out / "x" / name / "orientation.json").write_text("{}")
    monkeypatch.setattr(pipeline.NimsClient, "camera", lambda self, cid: {"camId": cid})
    # every frame failed to download, as in an S3 outage
    monkeypatch.setattr(pipeline, "fetch_camera", lambda *a, **k: pd.DataFrame(
        {"available": [False, False], "path": [None, None], "date_local": ["2024-06-01"] * 2}))
    with caplog.at_level(logging.WARNING):
        assert pipeline.analyze_camera("x", Settings(tmp_path / "d", out), make_plots=False) == []
    assert "no epoch analysed" in caplog.text
    assert (out / "x" / "epoch0" / "orientation.json").exists()
    assert (out / "x" / "epoch1" / "orientation.json").exists()


def test_analyze_honours_the_s3_interval(tmp_path, monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def fake_http(min_interval=None, default_interval=0.2):
        seen.update(min_interval)
        raise Stop
    monkeypatch.setattr(pipeline, "Http", fake_http)
    with pytest.raises(Stop):
        pipeline.analyze_camera("x", Settings(tmp_path / "d", tmp_path / "o", min_interval_s3=1.5))
    assert seen["usgs-nims-images.s3.amazonaws.com"] == 1.5
