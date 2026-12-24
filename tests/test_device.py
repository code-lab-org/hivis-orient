"""Running the deep models on the GPU, and falling back to the CPU (no torch or GPU needed)."""
import sys
from types import SimpleNamespace

import pytest

from hivis_orient import parallel


@pytest.fixture
def gpu(monkeypatch):
    """A stand-in for a CUDA build of torch; returns the calls that free GPU memory."""
    freed = []
    cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: freed.append(1))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(parallel, "_cpu_only", False)
    monkeypatch.delenv("HIVIS_DEVICE", raising=False)
    return freed


def test_device_choice(gpu, monkeypatch):
    assert parallel.torch_device() == "cuda" and parallel.on_device(lambda d: d) == "cuda"
    monkeypatch.setenv("HIVIS_DEVICE", "CPU")
    assert parallel.torch_device() == "cpu" and parallel.on_device(lambda d: d) == "cpu"


def test_out_of_gpu_memory_repeats_on_the_cpu_and_stays_there(gpu, caplog):
    calls = []

    def model(device):
        calls.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return "labels"

    assert parallel.on_device(model) == "labels" and calls == ["cuda", "cpu"]
    assert "out of memory" in caplog.text and gpu == [1]
    assert parallel.on_device(model) == "labels" and calls == ["cuda", "cpu", "cpu"]


def test_other_errors_and_cpu_memory_errors_are_raised(gpu, monkeypatch):
    def fail(message):
        def f(device):
            raise RuntimeError(message)
        return f

    with pytest.raises(RuntimeError, match="shape"):
        parallel.on_device(fail("shape mismatch"))
    assert parallel.torch_device() == "cuda"
    monkeypatch.setenv("HIVIS_DEVICE", "cpu")
    with pytest.raises(RuntimeError, match="out of memory"):
        parallel.on_device(fail("out of memory"))
