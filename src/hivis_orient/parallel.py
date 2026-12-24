"""Thread-pool map for the per-frame image work, and the device the deep models run on."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

import cv2


def default_workers() -> int:
    return min(8, os.cpu_count() or 1)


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
    import torch
    if os.environ.get("HIVIS_DEVICE", "").strip().lower() == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
