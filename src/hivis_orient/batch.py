"""Batch runs over many cameras: selection, worker processes, resumable status, disk budget.

Each camera runs in a worker process (models load once per worker). A camera's outcome is
written atomically to ``<output>/<camId>/_status.json``; a rerun skips cameras whose status
is ``ok`` or ``no_data`` (``--force`` reruns them, ``--retry-failed`` retries failures), so an
interrupted
batch resumes where it stopped. After a camera finishes, its downloaded frames are deleted
unless ``keep_images``: the frame manifest is kept, so a later rerun downloads the same
frames again. New cameras are not started while free disk space is below ``min_free_gb``.
The workers share one set of request slots per host (api.http.Pacer), so the batch as a whole
sends API requests no faster than a single run does, and a worker can use the slots that the
others leave idle. S3 image downloads are limited to MAX_BATCH_DOWNLOADS threads in total.
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from . import __version__
from .api.http import Pacer, use_pacer
from .config import Settings

log = logging.getLogger(__name__)

STATUS_FILE = "_status.json"
MAX_BATCH_DOWNLOADS = 32      # S3 download threads of all workers together; also the most workers
PTZ_PATTERN = r"\bPTZ\b|pan tilt|trail cam"
# rough per-camera costs measured on the pilot (720p frames, plots on)
EST_IMAGES_MB, EST_DEM_MB, EST_OUTPUT_MB, EST_CPU_MIN = 33.0, 17.0, 2.5, 1.0


def eligible_cameras(catalog: pd.DataFrame, active_days: int = 30, min_history_days: int = 0,
                     states: list[str] | None = None) -> pd.DataFrame:
    """Cameras worth analysing: recent images, located, not hidden, not pan-tilt-zoom (a moving
    view has no fixed orientation)."""
    now = pd.Timestamp.now(tz="UTC")
    d = catalog
    keep = (d["newestImageDT"] > now - pd.Timedelta(days=active_days)) & d["lat"].notna() & d["lng"].notna()
    keep &= d["hideCam"] != True  # noqa: E712 - column holds True/False/None
    keep &= ~d["camDesc"].fillna("").str.contains(PTZ_PATTERN, case=False, regex=True)
    if min_history_days:
        keep &= d["createdDate"] < now - pd.Timedelta(days=min_history_days)
    if states:
        keep &= d["stateAbrv"].isin([s.upper() for s in states])
    return d[keep].sort_values("camId").reset_index(drop=True)


# --------------------------------------------------------------------------- status files
def status_path(settings: Settings, cam_id: str) -> Path:
    return settings.output_dir / cam_id / STATUS_FILE


def read_status(settings: Settings, cam_id: str) -> dict | None:
    p = status_path(settings, cam_id)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_status(settings: Settings, cam_id: str, status: dict) -> None:
    p = status_path(settings, cam_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)


def collect_status(settings: Settings) -> pd.DataFrame:
    rows = []
    for p in sorted(settings.output_dir.glob(f"*/{STATUS_FILE}")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- worker
@dataclass
class BatchOptions:
    use_prior: bool = True
    make_plots: bool = True
    keep_images: bool = False


def _echo(*args) -> None:
    print(*args, flush=True)      # progress must reach a redirected log as it happens


def _worker_init(threads: int, pacer: Pacer | None = None) -> None:
    use_pacer(pacer)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in logging.getLogger().handlers:   # the console gets warnings; run.log gets INFO
        h.setLevel(logging.WARNING)
    try:
        import cv2
        cv2.setNumThreads(threads)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        torch.set_num_threads(threads)
    except Exception:  # noqa: BLE001
        pass


def run_one(cam_id: str, settings: Settings, opts: BatchOptions) -> dict:
    """Analyse one camera, write its status file, free its frames. Never raises."""
    from .pipeline import NoUsableFrames, analyze_camera
    t0 = time.time()
    out_dir = settings.output_dir / cam_id
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    level = root.level
    root.setLevel(logging.INFO)
    status = {"camId": cam_id, "version": __version__, "started": pd.Timestamp.now(tz="UTC").isoformat()}
    try:
        res = analyze_camera(cam_id, settings, use_prior=opts.use_prior, make_plots=opts.make_plots)
        est = [r["estimate"] for r in res if r.get("estimate")]
        status |= {"status": "ok", "n_epochs": len(res), "n_estimated": len(est),
                   "classes": "".join(sorted(e["confidence"] for e in est))}
        if not est:     # finished, but too little clear-sky data; a retry would not help
            status["note"] = "no epoch with enough clear frames"
    except NoUsableFrames as e:       # e.g. one image a day: nothing to retry
        status |= {"status": "no_data", "note": str(e)[:500]}
    except Exception as e:  # noqa: BLE001 - one camera must not stop the batch
        logging.getLogger(__name__).error("%s failed: %s\n%s", cam_id, e, traceback.format_exc())
        status |= {"status": "failed", "error": f"{type(e).__name__}: {e}"[:500]}
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(level)
    if not opts.keep_images:
        img = settings.image_dir / settings.image_variant / cam_id
        if img.is_dir():
            shutil.rmtree(img, ignore_errors=True)
    status["seconds"] = round(time.time() - t0, 1)
    status["finished"] = pd.Timestamp.now(tz="UTC").isoformat()
    _write_status(settings, cam_id, status)
    return status


class _InProcess:
    """Executor stand-in for --workers 1: runs each camera in this process (easier debugging)."""

    def __init__(self, initializer=None, initargs=()):
        if initializer:
            initializer(*initargs)

    def submit(self, fn, *args):
        f: Future = Future()
        try:
            f.set_result(fn(*args))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------- driver
def plan(cam_ids: list[str], settings: Settings, force: bool = False, retry_failed: bool = False):
    """Split cameras into (todo, done, failed-skipped) from their status files."""
    todo, done, skipped = [], [], []
    for c in cam_ids:
        st = read_status(settings, c)
        if st is None or force:
            todo.append(c)
        elif st.get("status") in ("ok", "no_data"):
            done.append(c)
        elif retry_failed:
            todo.append(c)
        else:
            skipped.append(c)
    return todo, done, skipped


def estimate_cost(n: int, workers: int, keep_images: bool) -> dict:
    disk = n * (EST_DEM_MB + EST_OUTPUT_MB + (EST_IMAGES_MB if keep_images else 0)) / 1024
    return {"cameras": n, "disk_gb": round(disk, 1),
            "peak_image_gb": round((n if keep_images else workers) * EST_IMAGES_MB / 1024, 1),
            "hours": round(n * EST_CPU_MIN / 60 / max(workers, 1), 1)}


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def run_batch(cam_ids: list[str], settings: Settings, workers: int = 4, opts: BatchOptions | None = None,
              force: bool = False, retry_failed: bool = False, min_free_gb: float = 20.0,
              echo=_echo) -> pd.DataFrame:
    """Run the cameras that still need it; returns the status table of the whole output dir."""
    from .report.writer import summary_rows
    opts = opts or BatchOptions()
    todo, done, skipped = plan(cam_ids, settings, force, retry_failed)
    echo(f"{len(cam_ids)} cameras: {len(todo)} to run, {len(done)} already done, "
         f"{len(skipped)} failed earlier (use --retry-failed)")
    if not todo:
        return collect_status(settings)

    if workers > MAX_BATCH_DOWNLOADS:
        echo(f"limiting {workers} workers to {MAX_BATCH_DOWNLOADS}")
    workers = max(1, min(workers, len(todo), MAX_BATCH_DOWNLOADS))
    threads = max(1, (os.cpu_count() or 2) // workers)
    settings = replace(settings, progress=False, cpu_workers=min(settings.cpu_workers, threads),
                       download_workers=min(settings.download_workers, MAX_BATCH_DOWNLOADS // workers))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))   # inherited by the spawned workers

    t0, n_ok, n_none, n_fail = time.time(), 0, 0, 0
    queue = list(todo)
    running: dict = {}
    stopped_for_disk = False
    ctx = multiprocessing.get_context()
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init,
                                initargs=(threads, Pacer(ctx)))
            if workers > 1 else _InProcess())
    with pool as ex:
        try:
            while queue or running:
                while queue and len(running) < workers:
                    if free_gb(settings.data_dir) < min_free_gb:
                        if not stopped_for_disk:
                            echo(f"free disk below {min_free_gb:g} GB: not starting more cameras")
                        stopped_for_disk = True
                        queue.clear()
                        break
                    c = queue.pop(0)
                    running[ex.submit(run_one, c, settings, opts)] = c
                if not running:
                    break
                fin, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in fin:
                    c = running.pop(f)
                    try:
                        st = f.result()
                    except Exception as e:  # noqa: BLE001 - worker crash (e.g. out of memory)
                        st = {"camId": c, "status": "failed", "error": f"worker: {type(e).__name__}: {e}"[:500],
                              "version": __version__}
                        _write_status(settings, c, st)
                    n_ok += st.get("status") == "ok"
                    n_none += st.get("status") == "no_data"
                    n_fail += st.get("status") not in ("ok", "no_data")
                    k = n_ok + n_none + n_fail
                    rate = (time.time() - t0) / k
                    eta_h = rate * (len(queue) + len(running)) / 3600
                    detail = {"ok": st.get("classes", ""), "no_data": "no usable frames"}.get(
                        st.get("status"), st.get("error", "")[:80])
                    echo(f"[{k}/{len(todo)}] {c}: {st.get('status')} {st.get('seconds', 0):.0f}s {detail}"
                         f"  (ok {n_ok}, no data {n_none}, failed {n_fail}, ETA {eta_h:.1f} h)")
        except KeyboardInterrupt:
            echo("interrupted: waiting for running cameras to finish (Ctrl-C again to abort)")
            queue.clear()
            for f in list(running):
                f.cancel()
            raise
        finally:
            status = collect_status(settings)
            if not status.empty:
                status.to_csv(settings.output_dir / "batch_status.csv", index=False)
            df = summary_rows(settings.output_dir)
            if not df.empty:
                df.to_csv(settings.output_dir / "summary.csv", index=False)
    echo(f"batch done in {(time.time() - t0) / 3600:.2f} h: ok {n_ok}, no data {n_none}, failed {n_fail}"
         + (" (stopped early: low disk space)" if stopped_for_disk else ""))
    return status
