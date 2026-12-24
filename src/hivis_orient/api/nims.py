"""Client for the USGS National Imagery Management System (NIMS) API used by HIVIS."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..config import NIMS_BASE, S3_BASE, Settings
from .http import Http, JsonCache

FILENAME_RE = re.compile(r"^(?P<cam>.+?)___(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})Z\.jpg$")

CAMERA_FIELDS = [
    "camId", "nwisId", "camName", "camDesc", "lat", "lng", "stateAbrv", "tz",
    "createdDate", "modifiedDate", "newestImageDT", "TL_enabled", "hideCam",
    "overlayDir", "thumbDir", "smallDir", "tlDir", "locus",
]


def filename_time(fn: str) -> pd.Timestamp:
    """UTC timestamp encoded in a NIMS image filename."""
    m = FILENAME_RE.match(fn.rsplit("/", 1)[-1])
    if not m:
        raise ValueError(f"Not a NIMS image filename: {fn}")
    return pd.Timestamp(datetime.strptime(m["ts"], "%Y-%m-%dT%H-%M-%S").replace(tzinfo=timezone.utc))


def iso(ts: pd.Timestamp | datetime) -> str:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.000Z")


class NimsClient:
    def __init__(self, settings: Settings, http: Http | None = None):
        self.s = settings.ensure()
        self.http = http or Http(min_interval={
            "api.waterdata.usgs.gov": settings.nims_interval * settings.throttle_scale})
        self.cache = JsonCache(settings.cache_dir)

    def _headers(self) -> dict:
        return {"X-Api-Key": self.s.waterdata_api_key} if self.s.waterdata_api_key else {}

    def _get(self, path: str, params: dict) -> Any:
        return self.http.get_json(NIMS_BASE + path, params=params, headers=self._headers())

    # ---- cameras -------------------------------------------------------
    def cameras(self, enabled: bool = True, max_age_s: float = 24 * 3600) -> list[dict]:
        params = {"enabled": "true"} if enabled else {}
        return self.cache.get_or_fetch(
            f"nims:cameras:{enabled}", lambda: self._get("cameras", params), max_age_s=max_age_s
        )

    def camera(self, cam_id: str) -> dict | None:
        for c in self.cameras():
            if c.get("camId") == cam_id:
                return c
        data = self._get("cameras", {"camId": cam_id})
        return data[0] if data else None

    def catalog(self, enabled: bool = True) -> pd.DataFrame:
        rows = []
        for c in self.cameras(enabled):
            row = {k: c.get(k) for k in CAMERA_FIELDS}
            ingest = c.get("ingest") or {}
            row["ingest_intr_min"] = ingest.get("intr")
            rows.append(row)
        df = pd.DataFrame(rows)
        for col in ("lat", "lng", "ingest_intr_min"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ("hideCam", "TL_enabled"):
            df[col] = df[col].map(lambda v: bool(v) if isinstance(v, bool) else str(v).lower() == "true")
        for col in ("nwisId", "camDesc", "camName", "stateAbrv", "tz", "locus"):
            df[col] = df[col].astype("string")
        for col in ("createdDate", "modifiedDate", "newestImageDT"):
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        return df

    # ---- files -----------------------------------------------------------
    def list_files(self, cam_id: str, after: pd.Timestamp | None = None,
                   before: pd.Timestamp | None = None, limit: int = 50000,
                   cache: bool = True) -> list[str]:
        """Image filenames for a camera (newest first), optionally within [after, before)."""
        params: dict[str, Any] = {"camId": cam_id, "limit": limit}
        if after is not None:
            params["after"] = iso(after)
        if before is not None:
            params["before"] = iso(before)
        key = "nims:listFiles:" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        # Closed historical windows never change, so cache them indefinitely.
        closed = before is not None and pd.Timestamp(before) < pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)
        if cache and closed:
            return self.cache.get_or_fetch(key, lambda: self._get("listFiles", params))
        return self._get("listFiles", params)

    def list_files_range(self, cam_id: str, start: pd.Timestamp, end: pd.Timestamp,
                         limit: int = 50000) -> list[str]:
        """Every filename in [start, end), listed one calendar quarter (UTC) at a time.

        A few quarter-long requests replace one request per sampled day (the keyless NIMS limit
        is 2000 requests an hour); quarter-aligned windows keep the cache keys stable between
        runs, so closed quarters are never requested twice. A window that reaches ``limit`` is
        split in half until it does not."""
        start, end = pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")
        edges = list(pd.date_range(start.tz_localize(None).to_period("Q").to_timestamp(), end.tz_localize(None),
                                   freq="QS", tz="UTC")) + [end]
        out: list[str] = []
        todo = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
        while todo:
            a, b = todo.pop(0)
            files = self.list_files(cam_id, after=a, before=b, limit=limit)
            if len(files) >= limit and b - a > pd.Timedelta(minutes=10):
                mid = a + (b - a) / 2
                todo[:0] = [(a, mid), (mid, b)]
                continue
            out.extend(files)
        return [f for f in dict.fromkeys(out) if start <= filename_time(f) < end]


def image_url(cam_id: str, filename: str, variant: str = "720") -> str:
    """Public S3 URL of an image. variant: 'overlay' (full res), '720', or 'thumbnail'."""
    if variant not in {"overlay", "720", "thumbnail"}:
        raise ValueError(variant)
    return f"{S3_BASE}{variant}/{cam_id}/{filename}"
