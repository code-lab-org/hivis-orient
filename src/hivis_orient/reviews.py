"""Reviewed camera orientations: corrections from a person checking the results.

``reviews/orientation_reviews.csv`` (one row per camera, or per epoch) gives a reviewed view
azimuth with a tolerance (half-width, deg; e.g. 22.5 for a compass point) and, optionally,
a reviewed camera position. The reviews are used

* to validate the orientation pipeline (``hivis_orient validate``: proxy ``reviewed``), never
  as a prior there, so that they stay independent of it; and
* by the height fit, the horizon check and the footprint maps, in place of the pipeline's azimuth
  and position.

Columns: camId, epoch (blank for every epoch, else an index or ``epochN``), azimuth_deg,
azimuth_tol_deg, lat, lng (blank to keep the NIMS position), position_tol_m (how far off the position
can be, whether it is the reviewed or the NIMS one; blank for DEFAULT_POSITION_TOL_M around a reviewed
position and each tool's own assumption around a NIMS one), source, date, note, flag (``ok``: the
pipeline is right; ``wrong``; ``unsure``; blank). A row may carry only a flag and a note,
with no azimuth: then the pipeline's azimuth is kept. ``hivis_orient review`` edits the file.
"""
from __future__ import annotations

import csv
import logging
import threading
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

REVIEWS = Path(__file__).resolve().parents[2] / "reviews" / "orientation_reviews.csv"
DEFAULT_TOL_DEG = 22.5
DEFAULT_POSITION_TOL_M = 10.0    # a position placed on imagery
FIELDS = ["camId", "epoch", "azimuth_deg", "azimuth_tol_deg", "lat", "lng", "position_tol_m", "source", "date", "note",
          "flag"]
FLAGS = ("ok", "wrong", "unsure")
_write_lock = threading.Lock()


def _epoch_index(v) -> int | None:
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
        return None
    s = str(v).strip().lower().removeprefix("epoch")
    return int(float(s))


@lru_cache(maxsize=4)
def load(path: str | None = None) -> pd.DataFrame:
    p = Path(path) if path else REVIEWS
    if not p.exists():
        return pd.DataFrame(columns=["camId", "epoch", "azimuth_deg", "azimuth_tol_deg", "lat", "lng"])
    try:
        t = pd.read_csv(p, dtype={"camId": str})
    except Exception as e:  # noqa: BLE001 - a broken review file must not stop a run
        log.warning("cannot read %s: %s", p, e)
        return pd.DataFrame(columns=["camId", "epoch", "azimuth_deg", "azimuth_tol_deg", "lat", "lng"])
    t["epoch_index"] = [_epoch_index(v) for v in t.get("epoch", [None] * len(t))]
    return t


def lookup(cam_id: str, epoch=None, path: str | None = None) -> dict | None:
    """The review of a camera epoch (an epoch-specific row first, then a camera-wide one)."""
    t = load(path)
    if t.empty:
        return None
    rows = t[t["camId"] == cam_id]
    if rows.empty:
        return None
    e = _epoch_index(epoch)
    exact = rows[rows["epoch_index"] == e] if e is not None else rows.iloc[0:0]
    r = (exact if not exact.empty else rows[rows["epoch_index"].isna()])
    if r.empty:
        return None
    r = r.iloc[0]

    def num(k):
        v = r.get(k)
        return None if v is None or pd.isna(v) else float(v)
    return {"azimuth_deg": num("azimuth_deg"), "azimuth_tol_deg": num("azimuth_tol_deg") or DEFAULT_TOL_DEG,
            "lat": num("lat"), "lng": num("lng"), "position_tol_m": num("position_tol_m"),
            **{k: (None if pd.isna(r.get(k)) else str(r.get(k))) for k in ("source", "date", "note", "flag")}}


def read_rows(path: str | Path | None = None) -> list[dict]:
    """The review file's rows as strings (blank for missing values), in file order."""
    p = Path(path) if path else REVIEWS
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return [{k: (v or "") for k, v in r.items() if k is not None} for r in csv.DictReader(f)]


def _key(r: dict) -> tuple[str, int | None]:
    return str(r.get("camId", "")).strip(), _epoch_index(r.get("epoch"))


def _cell(v: str, always: bool = False) -> str:
    """A CSV cell; notes are always quoted, as in the hand-written rows, to keep diffs small."""
    v = str(v)
    if v and (always or any(c in v for c in ',"\n\r')):
        return '"' + v.replace('"', '""') + '"'
    return v


def upsert(review: dict, path: str | Path | None = None, delete: bool = False) -> list[dict]:
    """Add or replace the review of (camId, epoch), or delete it; other rows and columns are kept.

    ``epoch`` blank means every epoch of the camera. Returns the file's rows after the change."""
    p = Path(path) if path else REVIEWS
    review = {k: ("" if v is None else str(v).strip()) for k, v in review.items()}
    if not review.get("camId"):
        raise ValueError("camId is required")
    if review.get("flag") and review["flag"] not in FLAGS:
        raise ValueError(f"flag must be one of {FLAGS}")
    for k in ("azimuth_deg", "azimuth_tol_deg", "lat", "lng"):
        if review.get(k):
            float(review[k])                       # raises ValueError on a bad number
    if review.get("position_tol_m") and not 0 < float(review["position_tol_m"]) < float("inf"):
        raise ValueError("position_tol_m must be more than 0")
    if review.get("azimuth_deg"):
        review["azimuth_deg"] = f"{float(review['azimuth_deg']) % 360:g}"
    review.setdefault("date", date.today().isoformat())
    review["date"] = review["date"] or date.today().isoformat()
    with _write_lock:
        rows = read_rows(p)
        fields = list(rows[0].keys()) if rows else []
        fields += [k for k in FIELDS if k not in fields]
        key = _key(review)
        kept = [r for r in rows if _key(r) != key]
        if not delete:
            new = {k: review.get(k, "") for k in fields}
            # replace in place, so that the file stays in the reviewer's order
            idx = next((i for i, r in enumerate(rows) if _key(r) == key), None)
            if idx is None:
                kept.append(new)
            else:
                kept.insert(sum(1 for r in rows[:idx] if _key(r) != key), new)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            f.write(",".join(_cell(k) for k in fields) + "\n")
            for r in kept:
                f.write(",".join(_cell(r.get(k, ""), always=(k == "note")) for k in fields) + "\n")
        tmp.replace(p)
        load.cache_clear()
    return kept


CO_LOCATED_M = 5.0       # NIMS coordinates this close: one site (often the gauge's coordinates)


def _reviewed_latlng(cam_id: str, path: str | None = None) -> tuple[float, float] | None:
    """A reviewed position for the camera: its camera-wide row, else any epoch's."""
    t = load(path)
    if t.empty or "lat" not in t:
        return None
    rows = t[(t["camId"] == cam_id) & t["lat"].notna() & t["lng"].notna()]
    if rows.empty:
        return None
    rows = rows.sort_values("epoch_index", na_position="first")
    return float(rows["lat"].iloc[0]), float(rows["lng"].iloc[0])


def reviewed_position(cam_id: str, lat: float, lng: float, cameras: list[dict] | None = None,
                      path: str | None = None) -> tuple[float, float, str] | None:
    """(lat, lng, source) of a reviewed camera position, if there is one.

    The camera's own reviewed position comes first. Otherwise, a camera whose NIMS
    coordinates are within CO_LOCATED_M of this one's (typically two cameras that were both
    given the gauge's coordinates) and that has a reviewed position lends it: the reviewed
    point is on site, while the shared NIMS point can be far off. Only positions are taken
    from reviews, never azimuths, so the reviews stay independent validation data."""
    own = _reviewed_latlng(cam_id, path)
    if own is not None:
        return own[0], own[1], "reviewed position"
    if not cameras:
        return None
    k = 111_320.0
    for c in cameras:
        oid = c.get("camId")
        if oid == cam_id or c.get("lat") is None or c.get("lng") is None:
            continue
        d = float(np.hypot((float(c["lat"]) - lat) * k, (float(c["lng"]) - lng) * k * np.cos(np.radians(lat))))
        if d <= CO_LOCATED_M:
            pos = _reviewed_latlng(oid, path)
            if pos is not None:
                return pos[0], pos[1], f"reviewed position of co-located camera {oid}"
    return None


def position_tol(review: dict | None) -> float | None:
    """How far off the camera's position can be (m), None if the review does not say: its
    ``position_tol_m``, which also holds for a NIMS position that the reviewer kept, else the
    default for a reviewed position."""
    if not review:
        return None
    if (review.get("position_tol_m") or 0) > 0:
        return review["position_tol_m"]
    return None if review.get("lat") is None or review.get("lng") is None else DEFAULT_POSITION_TOL_M


def azimuth(review: dict | None) -> float | None:
    """The reviewed azimuth to use, if any: none when the reviewer flagged it ``unsure``
    (the reviewed position, if given, is still used)."""
    if not review or review.get("azimuth_deg") is None:
        return None
    return None if (review.get("flag") or "").strip().lower() == "unsure" else review["azimuth_deg"]
