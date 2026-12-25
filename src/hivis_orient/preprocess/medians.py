"""Median images of a view: bright clear frames, which segment and register best."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ingest.cache import read_rgb


def bright_groups(frames: pd.DataFrame, n_groups: int, per_group: int,
                  take: slice = slice(None)) -> list[pd.DataFrame]:
    """Up to ``per_group`` frames near each day's highest sun from each of ``n_groups`` periods
    (the days split chronologically). ``take`` picks the days of each period to use."""
    frames = frames[frames["sun_el"] >= 0.6 * frames.groupby("date_local")["sun_el"].transform("max")]
    days = sorted(frames["date_local"].unique())
    out = []
    for chunk in np.array_split(np.array(days, dtype=object), min(n_groups, max(1, len(days)))):
        sub = frames[frames["date_local"].isin(list(chunk[take]))]
        if not sub.empty:
            out.append(sub.iloc[np.linspace(0, len(sub) - 1, min(per_group, len(sub))).astype(int)])
    return out


def median_images(frames: pd.DataFrame, n_groups: int = 3, per_group: int = 12) -> list[np.ndarray]:
    """Native-resolution per-pixel medians of the bright clear frames of each period."""
    clear = frames[frames["day_type"] == "clear"]
    out = []
    for sub in bright_groups(frames if clear.empty else clear, n_groups, per_group):
        imgs = [im for im in (read_rgb(p) for p in sub["path"]) if im is not None]
        if not imgs:
            continue
        shape = imgs[0].shape
        out.append(np.median(np.stack([im for im in imgs if im.shape == shape]), axis=0).astype(np.uint8))
    return out
