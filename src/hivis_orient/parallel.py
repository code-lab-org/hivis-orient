"""Thread-pool map for the per-frame image work, and the device the deep models run on."""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

import cv2

log = logging.getLogger(__name__)

_cpu_only = False      # set once the GPU has run out of memory in this process


def default_workers() -> int:
    return min(8, os.cpu_count() or 1)


def shared_workers(processes: int) -> int:
    """Threads for each of ``processes`` running at once: half the logical CPUs between them (about
    one thread per physical core), at most :func:`default_workers`. The numpy work is limited by
    memory, so more threads than cores make simultaneous processes slower, not faster."""
    return max(1, min(default_workers(), (os.cpu_count() or 1) // (2 * max(1, processes))))


def pmap(fn: Callable, items: Iterable, workers: int | None = None) -> list:
    """``[fn(x) for x in items]`` on a thread pool, in order. JPEG decoding, OpenCV and the numpy
    kernels release the GIL.

    OpenCV's own threads are off meanwhile: on small images they compete with the pool and
    use several times the CPU time for no gain. The setting is global to the process, so
    ``pmap`` must not be nested or called from several threads at once."""
    items = list(items)
    workers = min(workers or default_workers(), len(items))
    if workers <= 1:
        return [fn(x) for x in items]
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, items))
    finally:
        cv2.setNumThreads(threads)


def torch_device() -> str:
    """'cuda' when PyTorch can use a GPU, else 'cpu'. ``HIVIS_DEVICE=cpu`` forces the CPU."""
    if _cpu_only or os.environ.get("HIVIS_DEVICE", "").strip().lower() == "cpu":
        return "cpu"
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def on_device(fn: Callable[[str], object]):
    """``fn(device)`` on :func:`torch_device`. If the GPU runs out of memory, ``fn`` is repeated on
    the CPU, and this process stays on the CPU: the callers' own fallbacks (a heuristic sky
    mask, default geometry) would change the results, the CPU only takes longer."""
    global _cpu_only
    device = torch_device()
    try:
        return fn(device)
    except RuntimeError as e:          # torch.OutOfMemoryError, or a CUDA library's own error
        if device == "cpu" or "out of memory" not in str(e).lower():
            raise
        log.warning("GPU out of memory; running the models on the CPU from now on (fewer --workers may help)")
    _cpu_only = True
    out = fn("cpu")
    import torch
    torch.cuda.empty_cache()
    return out
