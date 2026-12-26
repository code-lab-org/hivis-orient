"""The commands that run on finished results: which cameras, and which directories (no network)."""
import numpy as np
import pytest

from hivis_orient import cli, finished, footprint, height, horizon_check


def _epoch(root, cam, status=None):
    d = root / cam / "epoch0"
    d.mkdir(parents=True)
    (d / "orientation.json").write_text("{}")
    if status:
        (root / cam / "_status.json").write_text(f'{{"status": "{status}"}}')


@pytest.fixture
def calls(monkeypatch):
    seen = []
    for module in (height, horizon_check, footprint):
        monkeypatch.setattr(module, "run", lambda *a, _n=module.__name__, **k: seen.append((_n, a, k)))
    return seen


@pytest.mark.parametrize("command,module,suffix", [("height", height, "_height"),
                                                   ("horizon", horizon_check, "_horizon"),
                                                   ("footprint", footprint, "_footprint")])
def test_directories_follow_the_output_dir(tmp_path, calls, command, module, suffix):
    src = tmp_path / "outputs_x"
    _epoch(src, "A")
    cli.main(["--data-dir", str(tmp_path / "d"), "--output-dir", str(src), command, "A"])
    (name, (cams, settings, source, fallback, out), kw), = calls
    assert name == module.__name__ and cams == ["A"] and kw["workers"] == 4
    assert (source, fallback, out) == (src, None, tmp_path / f"outputs_x{suffix}")
    assert not settings.progress


@pytest.mark.parametrize("module", [height, horizon_check, footprint])
def test_python_m_form_is_the_same_command(tmp_path, monkeypatch, calls, module):
    monkeypatch.setenv("HIVIS_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("HIVIS_OUTPUT_DIR", str(tmp_path / "o"))
    _epoch(tmp_path / "s", "A")
    (tmp_path / "cams.txt").write_text("A  # a comment\n\n")
    module.main(["--cams", str(tmp_path / "cams.txt"), "--source", str(tmp_path / "s"), "--fallback",
                 str(tmp_path / "f"), "--out", str(tmp_path / "z"), "--workers", "2"])
    (name, (cams, _, source, fallback, out), kw), = calls
    assert name == module.__name__ and cams == ["A"] and kw["workers"] == 2
    assert (source, fallback, out) == (tmp_path / "s", tmp_path / "f", tmp_path / "z")


def test_camera_ids(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _epoch(a, "one", "ok")
    _epoch(a, "two", "failed")
    _epoch(b, "two")
    (a / "three").mkdir()                       # a directory without a result
    assert finished.camera_ids([], a, None) == ["one"]
    assert finished.camera_ids([], a, b) == ["one", "two"]
    assert capsys.readouterr().out == ""
    assert finished.camera_ids(["two", "one"], a, None) == ["one"]
    assert "two: no finished results" in capsys.readouterr().out
    assert finished.camera_ids([], tmp_path / "missing", None) == []
    assert "no finished results in" in capsys.readouterr().out


def test_horizon_positions_cover_any_tolerance():
    from hivis_orient.horizon_check import _offsets
    assert _offsets(40.0).tolist() == np.arange(-40.0, 40.1, horizon_check.POSITION_STEP_M).tolist()
    assert _offsets(10.0).tolist() == [0]                       # closer than the grid step: the centre only
    for r in (25.0, 300.0):
        g = _offsets(r)
        assert g[0] == -r and g[-1] == r and 0 in g and len(g) <= 13
