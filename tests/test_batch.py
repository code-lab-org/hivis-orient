"""Batch mode: camera selection, resumable status files, frame clean-up (no network)."""
import json

import pandas as pd
import pytest

from hivis_orient import batch
from hivis_orient.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", output_dir=tmp_path / "out").ensure()


def test_eligible_cameras_filters_inactive_hidden_ptz_and_unlocated():
    now = pd.Timestamp.now(tz="UTC")
    cat = pd.DataFrame({
        "camId": ["ok", "old", "hidden", "ptz", "nolat", "young"],
        "newestImageDT": [now, now - pd.Timedelta(days=90), now, now, now, now],
        "createdDate": [now - pd.Timedelta(days=400)] * 5 + [now - pd.Timedelta(days=10)],
        "lat": [40.0, 40, 40, 40, None, 40], "lng": [-100.0] * 6,
        "hideCam": [False, False, True, None, False, False],
        "camDesc": ["river", "river", "river", "PTZ camera on bridge", "river", "river"],
        "stateAbrv": ["NE", "NE", "NE", "NE", "NE", "KS"],
    })
    assert batch.eligible_cameras(cat)["camId"].tolist() == ["ok", "young"]
    assert batch.eligible_cameras(cat, min_history_days=90)["camId"].tolist() == ["ok"]
    assert batch.eligible_cameras(cat, states=["ks"])["camId"].tolist() == ["young"]


def test_plan_skips_finished_and_failed_cameras(settings):
    batch._write_status(settings, "a", {"camId": "a", "status": "ok"})
    batch._write_status(settings, "b", {"camId": "b", "status": "failed"})
    batch._write_status(settings, "d", {"camId": "d", "status": "no_data"})
    assert batch.plan(["a", "b", "c", "d"], settings) == (["c"], ["a", "d"], ["b"])
    assert batch.plan(["a", "b", "c", "d"], settings, retry_failed=True)[0] == ["b", "c"]
    assert batch.plan(["a", "b", "c"], settings, retry_failed=True)[0] == ["b", "c"]
    assert batch.plan(["a", "b", "c"], settings, force=True)[0] == ["a", "b", "c"]


def _fake_analyze(cam_id, settings, use_prior=True, make_plots=True):
    if cam_id == "daily":
        from hivis_orient.pipeline import NoUsableFrames
        raise NoUsableFrames("no frames could be sampled")
    if cam_id == "bad":
        raise RuntimeError("no frames could be sampled")
    return [{"epoch": {"index": 0}, "estimate": {"confidence": "B"}},
            {"epoch": {"index": 1}, "estimate": None}]


def test_run_batch_records_status_frees_frames_and_resumes(settings, monkeypatch):
    import hivis_orient.pipeline as pipeline
    monkeypatch.setattr(pipeline, "analyze_camera", _fake_analyze)
    for c in ("good", "bad"):
        d = settings.image_dir / settings.image_variant / c
        d.mkdir(parents=True)
        (d / "f.jpg").write_bytes(b"x")
    lines = []
    status = batch.run_batch(["good", "bad"], settings, workers=1, echo=lines.append)
    st = status.set_index("camId")
    assert st.loc["good", "status"] == "ok" and st.loc["good", "classes"] == "B"
    assert pd.isna(st.loc["good"].get("note"))
    assert st.loc["bad", "status"] == "failed" and "no frames" in st.loc["bad", "error"]
    assert not (settings.image_dir / settings.image_variant / "good").exists()     # frames freed
    assert (settings.output_dir / "batch_status.csv").exists()
    assert (settings.output_dir / "good" / "run.log").exists()
    assert json.loads(batch.status_path(settings, "good").read_text())["version"]

    # a second run has nothing to do; --retry-failed reruns only the failure
    calls = []
    monkeypatch.setattr(pipeline, "analyze_camera", lambda c, *a, **k: calls.append(c) or _fake_analyze(c, *a, **k))
    batch.run_batch(["good", "bad"], settings, workers=1, echo=lines.append)
    assert calls == []
    batch.run_batch(["good", "bad"], settings, workers=1, retry_failed=True, echo=lines.append)
    assert calls == ["bad"]


def test_run_batch_keeps_frames_when_asked_and_stops_on_low_disk(settings, monkeypatch):
    import hivis_orient.pipeline as pipeline
    monkeypatch.setattr(pipeline, "analyze_camera", _fake_analyze)
    d = settings.image_dir / settings.image_variant / "good"
    d.mkdir(parents=True)
    batch.run_batch(["good"], settings, workers=1, opts=batch.BatchOptions(keep_images=True), echo=print)
    assert d.exists()
    lines = []
    batch.run_batch(["other"], settings, workers=1, min_free_gb=1e9, echo=lines.append)
    assert batch.read_status(settings, "other") is None
    assert any("free disk" in ln for ln in lines)


def test_worker_settings_keep_the_throttle_and_have_no_progress_bars(settings, monkeypatch):
    import hivis_orient.pipeline as pipeline
    seen = []
    monkeypatch.setattr(pipeline, "analyze_camera", lambda c, s, **k: seen.append(s) or _fake_analyze(c, s))
    base = Settings(data_dir=settings.data_dir, output_dir=settings.output_dir, throttle_scale=2.0)
    batch.run_batch(["good"], base, workers=1, echo=lambda *_: None)
    assert seen[0].throttle_scale == 2.0 and seen[0].progress is False
    assert base.progress is True                       # caller's settings untouched


@pytest.mark.parametrize("asked, workers, each", [(1, 1, 8), (4, 4, 8), (8, 8, 4), (40, 32, 1)])
def test_all_workers_together_keep_to_the_download_limit(settings, monkeypatch, asked, workers, each):
    seen = []

    class Pool(batch._InProcess):
        def __init__(self, max_workers=1, mp_context=None, initializer=None, initargs=()):
            super().__init__()
            seen.append((max_workers, initargs))

        def submit(self, fn, cam_id, s, opts):
            seen.append(s)
            return super().submit(lambda: {"camId": cam_id, "status": "ok"})

    monkeypatch.setattr(batch, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(batch, "_InProcess", Pool)
    batch.run_batch([f"c{i}" for i in range(50)], settings, workers=asked, min_free_gb=0, echo=lambda *_: None)
    s = seen[1]
    assert s.download_workers == each and workers * each <= batch.MAX_BATCH_DOWNLOADS
    assert s.throttle_scale == settings.throttle_scale and 1 <= s.cpu_workers <= settings.cpu_workers
    if workers > 1:
        assert seen[0][0] == workers and isinstance(seen[0][1][1], batch.Pacer)


def test_cameras_without_usable_frames_are_not_failures(settings, monkeypatch):
    import hivis_orient.pipeline as pipeline
    monkeypatch.setattr(pipeline, "analyze_camera", _fake_analyze)
    lines = []
    batch.run_batch(["daily"], settings, workers=1, echo=lines.append)
    st = batch.read_status(settings, "daily")
    assert st["status"] == "no_data" and "no frames" in st["note"]
    assert any("no data 1, failed 0" in ln for ln in lines)
    assert batch.plan(["daily"], settings, retry_failed=True)[0] == []
