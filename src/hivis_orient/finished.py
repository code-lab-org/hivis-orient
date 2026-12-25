"""What the tools that run on finished orientation results share (:mod:`hivis_orient.height`,
:mod:`hivis_orient.horizon_check`, :mod:`hivis_orient.footprint`): finding a camera's finished view epochs, loading one as a
:class:`Scene` (camera model, frames and masks, with a person's review applied), running
cameras in parallel, and the summary file.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import reviews
from .api.http import Http
from .api.nims import image_url
from .api.s3 import download_many
from .config import Settings
from .geometry.camera import Camera
from .ingest.cache import read_rgb, to_gray
from .preprocess.masks import overlay_mask
from .preprocess.medians import bright_groups, median_images
from .preprocess.segment import segment_sky_water

log = logging.getLogger(__name__)

N_GROUPS, PER_GROUP = 3, 8      # median images per epoch, and frames in each
MIN_FRAMES = 3
WORKER_THREADS = 4              # OpenCV and PyTorch threads of a worker process


@dataclass
class FinishedEpoch:
    """A view epoch with an ``orientation.json``, in directory ``path``."""
    cam_id: str
    path: Path
    result: dict                # the orientation.json

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def source(self) -> str:
        """Name of the output directory it comes from."""
        return self.path.parent.parent.name

    @property
    def camera(self) -> dict:
        return self.result["camera"]

    @property
    def estimate(self) -> dict:
        return self.result.get("estimate") or {}

    @property
    def camera_model(self) -> dict | None:
        return self.result.get("camera_model")


@dataclass
class Scene:
    """A finished epoch ready to analyse. Images and masks have the camera model's size."""
    cam: Camera                 # with the reviewed azimuth, where there is one
    yaw_sd: float
    lat: float                  # the reviewed position, where there is one
    lon: float
    review: dict | None
    frames: pd.DataFrame        # a few bright clear frames
    medians: list[np.ndarray]
    sky: np.ndarray
    water: np.ndarray
    overlay: np.ndarray
    segmentation: str           # how sky and water were segmented

    @property
    def azimuth_reviewed(self) -> bool:
        return reviews.azimuth(self.review) is not None

    @property
    def position_reviewed(self) -> bool:
        return _reviewed_position(self.review) is not None


def _reviewed_position(review: dict | None) -> tuple[float, float] | None:
    if not review or review["lat"] is None or review["lng"] is None:
        return None
    return review["lat"], review["lng"]


def _epoch_dirs(cam_id: str, source: Path, fallback: Path | None) -> list[Path]:
    """The camera's epochs under ``source``, or under ``fallback`` where ``source`` has none or
    its last batch run did not succeed."""
    for root in (source, fallback):
        if root is None:
            continue
        st = root / cam_id / "_status.json"
        if root == source and st.exists() and json.loads(st.read_text(encoding="utf-8")).get("status") != "ok":
            continue
        dirs = sorted(d for d in (root / cam_id).glob("epoch*") if (d / "orientation.json").exists())
        if dirs:
            return dirs
    return []


def finished_epochs(cam_id: str, source: Path, fallback: Path | None) -> list[FinishedEpoch]:
    """The camera's finished epochs (see :func:`_epoch_dirs` for where they come from)."""
    return [FinishedEpoch(cam_id, d, json.loads((d / "orientation.json").read_text(encoding="utf-8")))
            for d in _epoch_dirs(cam_id, source, fallback)]


def camera_ids(wanted: list[str], source: Path, fallback: Path | None) -> list[str]:
    """The cameras to run: those of ``wanted`` with finished results (the others are named), or
    every camera that has some."""
    ids = wanted or sorted({d.name for root in (source, fallback) if root and root.is_dir()
                            for d in root.iterdir() if d.is_dir()})
    found = [c for c in ids if _epoch_dirs(c, source, fallback)]
    where = f"{source}" + (f" or {fallback}" if fallback else "")
    for c in wanted:
        if c not in found:
            print(f"{c}: no finished results in {where}")
    if not wanted and not found:
        print(f"no finished results in {where}")
    return found


def _frames(settings: Settings, cam_id: str, days: list[str], take: slice = slice(None)) -> pd.DataFrame:
    """A few bright clear frames of the epoch's days, downloaded to ``height_frames``."""
    man = pd.read_parquet(settings.data_dir / "manifests" / f"{cam_id}.parquet")
    man = man[man["date_local"].astype(str).isin(days) & (man["day_type"] == "clear")]
    groups = bright_groups(man, N_GROUPS, PER_GROUP, take)
    if not groups:
        return man.iloc[:0]
    sel = pd.concat(groups)
    dest = settings.cache_dir / "height_frames" / cam_id
    sel["path"] = [str(dest / f) for f in sel["filename"]]
    errs = download_many(Http(default_interval=settings.min_interval_s3),
                         [(image_url(r.camId, r.filename, r.variant), Path(r.path)) for r in sel.itertuples()],
                         workers=4, progress=False)
    if errs:
        log.warning("%s: %d frames failed to download", cam_id, len(errs))
    return sel[[Path(p).exists() for p in sel["path"]]]


def load_scene(ep: FinishedEpoch, settings: Settings, take: slice = slice(None)) -> Scene:
    """The epoch's camera model, a few of its frames and their masks. A person's review replaces
    the pipeline's azimuth and position. ``take`` limits the frames to some of the days (see
    :func:`~hivis_orient.preprocess.medians.bright_groups`). Raises RuntimeError where the epoch
    cannot be used."""
    cm = ep.camera_model
    if not cm:
        raise RuntimeError("no camera model")
    cam = Camera(**{k: cm[k] for k in ("yaw", "pitch", "roll", "f", "width", "height", "k1")})
    yaw_sd = float(ep.estimate.get("azimuth_sd_deg") or 5.0)
    review = reviews.lookup(ep.cam_id, ep.name)
    if reviews.azimuth(review) is not None:
        cam, yaw_sd = replace(cam, yaw=reviews.azimuth(review)), review["azimuth_tol_deg"] / 2
    lat, lon = _reviewed_position(review) or (float(ep.camera["lat"]), float(ep.camera["lng"]))

    frames = _frames(settings, ep.cam_id, ep.result["epoch"]["days"], take)
    if len(frames) < MIN_FRAMES:
        raise RuntimeError(f"only {len(frames)} clear frames available")
    size = (cam.height, cam.width)
    medians = [m for m in median_images(frames, N_GROUPS, PER_GROUP) if m.shape[:2] == size]
    if not medians:
        raise RuntimeError("frames do not match the camera model's size")
    sky, water, segmentation = segment_sky_water(medians)
    grays = [to_gray(im) for im in map(read_rgb, frames["path"]) if im is not None and im.shape[:2] == size]
    overlay = (overlay_mask(np.stack(grays), settings.cpu_workers) if len(grays) >= MIN_FRAMES
               else np.zeros_like(water))
    return Scene(cam, yaw_sd, lat, lon, review, frames, medians, sky, water, overlay, segmentation)


def update_summary(path: Path, rows: list[dict]) -> None:
    """Put the rows of the cameras just run into the summary, in place of any earlier rows of
    those cameras. The rows of all other cameras are kept as they are in the file."""
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)      # text: written back unchanged
        old = old[~old["camId"].isin(new["camId"])]
        if len(old):
            new = pd.concat([old, new.astype(object)], ignore_index=True)
    new.to_csv(path, index=False)


def _init_worker(threads: int) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        import cv2
        cv2.setNumThreads(threads)
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass


def run_cameras(analyze: Callable[..., list[dict]], jobs: list[tuple], workers: int, summary: Path,
                line: Callable[[dict], str], failed: Callable[[Exception], dict]) -> None:
    """``analyze(*job)`` for every job (its first item is the camera ID) in ``workers`` processes.

    As each camera finishes, its rows are printed (formatted by ``line``) and put in ``summary``. A
    camera whose process failed gets one row with the columns of ``failed(error)``."""
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(WORKER_THREADS,)) as ex:
        futs = {ex.submit(analyze, *j): j[0] for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                rows = f.result()
            except Exception as e:  # noqa: BLE001
                rows = [{"camId": futs[f], **failed(e)}]
            for r in rows:
                print(f"[{k}/{len(jobs)}] {line(r)}", flush=True)
            update_summary(summary, rows)
