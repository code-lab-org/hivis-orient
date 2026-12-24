"""How the height tool shares threads between its processes, and its yaw-scan option."""
import pytest

from hivis_orient import height, parallel


@pytest.mark.parametrize("cpus,processes,threads", [(32, 1, 8), (32, 2, 8), (32, 4, 4), (32, 8, 2), (32, 40, 1),
                                                    (8, 1, 4), (8, 4, 1), (1, 4, 1), (None, 4, 1)])
def test_shared_workers(monkeypatch, cpus, processes, threads):
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: cpus)
    assert parallel.shared_workers(processes) == threads


@pytest.mark.parametrize("argv,scan", [([], False), (["--yaw-check"], True), (["--no-yaw-check"], False)])
def test_height_tool_options(monkeypatch, tmp_path, argv, scan):
    jobs = []

    class Pool:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, fn, job): jobs.append(job)

    monkeypatch.setenv("HIVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HIVIS_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(height, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(height, "as_completed", lambda futs: [])
    height.main(["CAM", "--out", str(tmp_path / "out"), "--tatc-table", "", "--workers", "4", *argv])
    (job,) = jobs
    assert job[0] == "CAM" and job[1].cpu_workers == 2 and job[-1] is scan
