"""JSON / CSV output helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evidence.base import Evidence


POSTERIOR_KEY = "posterior"      # in likelihoods.npz, next to the modules' curves


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


def _clean(o):
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(data), f, indent=2, default=_default)
    return path


def save_likelihoods(path: Path, grid: np.ndarray, evidence: list[Evidence],
                     posterior: np.ndarray | None = None) -> Path:
    """The raw yaw curves of each module (before the reliability calibration), and each
    component's, so the fusion can be re-run and its reliabilities refitted offline.
    ``posterior`` is the fused yaw probability on the grid (hivis_orient.footprint draws from it)."""
    arrays = {"grid": grid}
    if posterior is not None:
        arrays[POSTERIOR_KEY] = np.asarray(posterior, np.float32)
    for e in evidence:
        if e.ll_yaw is not None:
            arrays[e.name] = np.asarray(e.ll_yaw, np.float32)
        for c, ll in e.components.items():
            arrays[f"{e.name}.{c}"] = np.asarray(ll, np.float32)
    np.savez_compressed(path, **arrays)
    return path


def _reviewed(cam_id: str, epoch) -> float | None:
    """Reviewed azimuth (reviews/orientation_reviews.csv), for validation only."""
    try:
        from ..reviews import azimuth, lookup
        return azimuth(lookup(cam_id, epoch))
    except Exception:  # noqa: BLE001 - a broken review file must not stop the summary
        return None


def summary_rows(output_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(output_dir).glob("*/epoch*/orientation.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        est = d.get("estimate", {})
        e1 = d.get("evidence", {}).get("E1_metadata_prior", {})
        stream = [x["azimuth"] for x in e1.get("directives", []) or []
                  if x.get("kind") in ("downstream", "upstream")]
        rows.append({
            "camId": d["camera"]["camId"],
            "epoch": d["epoch"]["index"],
            "epoch_start": d["epoch"]["start"],
            "epoch_end": d["epoch"]["end"],
            "lat": d["camera"]["lat"],
            "lng": d["camera"]["lng"],
            **{k: est.get(k) for k in ("azimuth_deg", "azimuth_sd_deg", "elevation_deg", "elevation_sd_deg",
                                       "roll_deg", "hfov_deg", "hfov_sd_deg", "confidence", "geometry_source")},
            "azimuth_ci95_lo": (est.get("azimuth_ci95_deg") or [None, None])[0],
            "azimuth_ci95_hi": (est.get("azimuth_ci95_deg") or [None, None])[1],
            "p_opposite_direction": est.get("p_opposite_direction"),
            "stated_azimuth_deg": d.get("validation", {}).get("stated_azimuth_deg"),
            "reviewed_azimuth_deg": _reviewed(d["camera"]["camId"], d["epoch"]["index"]),
            "stream_azimuth_deg": stream[0] if stream else None,
            "metadata_prior_used": d.get("run", {}).get("use_metadata_prior"),
            "flags": " | ".join(est.get("flags", [])),
            "n_frames": d["epoch"].get("n_frames"),
        })
    return pd.DataFrame(rows)
