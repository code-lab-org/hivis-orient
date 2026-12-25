"""Select clear-sky (and a few overcast) days for a camera, list and download their frames."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.http import Http
from ..api.nims import NimsClient, filename_time, image_url
from ..api.s3 import download_many
from ..api.weather import WeatherClient
from ..config import Settings
from ..geometry.sun import daylight_bounds, sun_position
from .cache import image_path

log = logging.getLogger(__name__)


def daily_weather(weather: WeatherClient, lat: float, lon: float, tz: str,
                  start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Daily daytime cloud statistics indexed by local date."""
    h = weather.hourly(lat, lon, start, end)
    sp = sun_position(h.index, lat, lon)
    h = h.join(sp)
    h = h[h["sun_el"] > 10]
    h["date_local"] = h.index.tz_convert(tz).date
    g = h.groupby("date_local")
    d = pd.DataFrame({
        "cloud_mean": g["cloud_cover"].mean(),
        "cloud_max": g["cloud_cover"].max(),
        "direct_sum": g["direct_radiation"].sum(),
        "sw_sum": g["shortwave_radiation"].sum(),
        "hours": g.size(),
    })
    d["direct_frac"] = d["direct_sum"] / d["sw_sum"].clip(lower=1)
    return d[d["hours"] >= 4]


def choose_days(daily: pd.DataFrame, clear_per_month: int, overcast_per_season: int,
                clear_max_cloud: float = 30.0, overcast_min_cloud: float = 85.0) -> pd.DataFrame:
    """Rank candidate days. Returns all candidates with a 'rank' within their month/season group."""
    d = daily.copy()
    d.index = pd.to_datetime(d.index)
    d["month"] = d.index.to_period("M")
    d["season"] = d.index.to_period("Q")
    clear = d[(d["cloud_mean"] <= clear_max_cloud)].copy()
    clear["score"] = clear["cloud_mean"] - 50.0 * clear["direct_frac"]
    clear = clear.sort_values("score")
    clear["rank"] = clear.groupby("month").cumcount()
    clear["day_type"] = "clear"
    over = d[(d["cloud_mean"] >= overcast_min_cloud)].copy()
    over["score"] = -over["cloud_mean"] + 100.0 * over["direct_frac"]
    over = over.sort_values("score")
    over["rank"] = over.groupby("season").cumcount()
    over["day_type"] = "overcast"
    clear["quota"] = clear_per_month
    over["quota"] = overcast_per_season
    return pd.concat([clear, over])


def sampling_window(cam: dict, settings: Settings) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(start, end) UTC of the days that can be sampled: the lookback window ending at the
    newest image, and at least 6 days ago (the weather archive's delay)."""
    now = pd.Timestamp.now(tz="UTC")
    end = pd.to_datetime(cam.get("newestImageDT") or now, utc=True)
    created = pd.to_datetime(cam.get("createdDate") or end - pd.Timedelta(days=settings.lookback_days), utc=True)
    start = max(created, end - pd.Timedelta(days=settings.lookback_days))
    return start, min(end, now - pd.Timedelta(days=6))


def _listing(nims: NimsClient, cam_id: str, start: pd.Timestamp, end: pd.Timestamp):
    """All filenames of the window (a few quarter-long, mostly cached requests), sorted by time."""
    listed = nims.list_files_range(cam_id, start - pd.Timedelta(days=1), end + pd.Timedelta(days=2))
    ftimes = pd.DatetimeIndex([filename_time(f) for f in listed], tz="UTC")
    order = np.argsort(ftimes.asi8)
    return np.asarray(listed, dtype=object)[order], ftimes[order]


def _daylight(ftimes: pd.DatetimeIndex, day: pd.Timestamp, tz: str, lat: float, lon: float,
              settings: Settings) -> slice:
    """Where the daylight of local date ``day`` lies in the sorted ``ftimes``."""
    bounds = daylight_bounds(day, tz, lat, lon, settings.min_sun_elevation_deg)
    if bounds is None:
        return slice(0, 0)
    return slice(*(int(ftimes.searchsorted(pd.Timestamp(b))) for b in bounds))


def _day_rows(files: np.ndarray, times: pd.DatetimeIndex, day: pd.Timestamp, day_type: str, cloud_mean: float,
              min_spacing_min: float) -> pd.DataFrame:
    """Manifest rows of one day: the frames (in time order) at least ``min_spacing_min`` apart."""
    keep, last = [], None
    for t in times:
        ok = last is None or (t - last).total_seconds() >= min_spacing_min * 60
        keep.append(ok)
        last = t if ok else last
    df = pd.DataFrame({"filename": files, "time": times})[keep]
    df["date_local"], df["day_type"], df["cloud_mean"] = day.date(), day_type, cloud_mean
    return df


def _manifest(rows: list[pd.DataFrame], cam_id: str, lat: float, lon: float, settings: Settings) -> pd.DataFrame:
    """The rows of all days with their sun positions and local paths."""
    man = pd.concat(rows, ignore_index=True)
    sp = sun_position(man["time"], lat, lon)
    man["sun_az"], man["sun_el"] = sp["sun_az"].to_numpy(), sp["sun_el"].to_numpy()
    man.insert(0, "camId", cam_id)
    man["variant"] = settings.image_variant
    man["path"] = [str(image_path(settings, settings.image_variant, cam_id, f)) for f in man["filename"]]
    return man


def _download(man: pd.DataFrame, http: Http, settings: Settings, progress: bool = False) -> pd.DataFrame:
    """Download the manifest's frames; ``available`` tells which are there."""
    items = [(image_url(r.camId, r.filename, r.variant), Path(r.path)) for r in man.itertuples()]
    errs = download_many(http, items, workers=settings.download_workers, progress=progress)
    if errs:
        log.warning("%s: %d downloads failed", man["camId"].iloc[0], len(errs))
    man["available"] = [(Path(p).exists() and Path(p).stat().st_size > 0) for p in man["path"]]
    return man


def sample_camera(cam: dict, settings: Settings, nims: NimsClient, weather: WeatherClient,
                  min_spacing_min: float = 10.0, min_files_per_day: int = 2,
                  target_frames_per_day: float = 30.0, max_quota_mult: int = 4) -> pd.DataFrame:
    """Build the frame manifest for one camera (does not download).

    Sparse cameras (hourly or less, often only 2-6 daylight frames) get proportionally
    more sampled days per month, up to ``max_quota_mult`` times the configured quota.
    """
    cam_id, tz = cam["camId"], cam.get("tz") or "UTC"
    lat, lon = float(cam["lat"]), float(cam["lng"])
    start, wx_end = sampling_window(cam, settings)
    if wx_end <= start:
        log.warning("%s: history too short for weather-based sampling", cam_id)
        return pd.DataFrame()
    daily = daily_weather(weather, lat, lon, tz, start, wx_end)
    cands = choose_days(daily, settings.clear_days_per_month, settings.overcast_days_per_season)
    listed, ftimes = _listing(nims, cam_id, start, wx_end)

    rows = []
    most_files = 0          # most daylight frames found on any listed day (for the log)
    taken: dict[tuple, int] = {}
    per_day: list[int] = []
    mult = 1
    for date, c in cands.iterrows():
        group = (c["day_type"], c["month"] if c["day_type"] == "clear" else c["season"])
        if len(per_day) >= 3:
            mult = int(np.clip(np.ceil(target_frames_per_day / max(np.median(per_day), 1)), 1, max_quota_mult))
        quota = c["quota"] * mult
        if taken.get(group, 0) >= quota or c["rank"] > quota + 6:
            continue
        at = _daylight(ftimes, pd.Timestamp(date), tz, lat, lon, settings)
        n_files = at.stop - at.start
        most_files = max(most_files, n_files)
        if n_files < min_files_per_day:
            continue
        df = _day_rows(listed[at], ftimes[at], pd.Timestamp(date), c["day_type"], c["cloud_mean"], min_spacing_min)
        rows.append(df)
        per_day.append(len(df))
        taken[group] = taken.get(group, 0) + 1
    if not rows:
        log.warning("%s: no sampled day has %d or more daylight frames (at most %d per day)",
                    cam_id, min_files_per_day, most_files)
        return pd.DataFrame()
    man = _manifest(rows, cam_id, lat, lon, settings)
    return man[man["sun_el"] > settings.min_sun_elevation_deg].reset_index(drop=True)


def manifest_path(settings: Settings, cam_id: str):
    return settings.data_dir / "manifests" / f"{cam_id}.parquet"


def fetch_camera(cam: dict, settings: Settings, nims: NimsClient | None = None,
                 weather: WeatherClient | None = None, http: Http | None = None,
                 refresh: bool = False) -> pd.DataFrame:
    """Sample days, write the manifest, and download frames. Returns the manifest."""
    settings.ensure()
    nims = nims or NimsClient(settings)
    weather = weather or WeatherClient(settings)
    http = http or Http(default_interval=settings.min_interval_s3)
    mp = manifest_path(settings, cam["camId"])
    if mp.exists() and not refresh:
        man = pd.read_parquet(mp)
    else:
        man = sample_camera(cam, settings, nims, weather)
        if man.empty:
            return man
        mp.parent.mkdir(parents=True, exist_ok=True)
        man.to_parquet(mp, index=False)
    return _download(man, http, settings, settings.progress)


def summarize_manifest(man: pd.DataFrame) -> dict:
    if man.empty:
        return {"frames": 0}
    return {
        "frames": int(len(man)),
        "days_clear": int(man.loc[man.day_type == "clear", "date_local"].nunique()),
        "days_overcast": int(man.loc[man.day_type == "overcast", "date_local"].nunique()),
        "first": str(man["time"].min()),
        "last": str(man["time"].max()),
        "sun_az_range": [float(np.nanmin(man["sun_az"])), float(np.nanmax(man["sun_az"]))],
    }


def targeted_frames(cam: dict, settings: Settings, nims: NimsClient, weather: WeatherClient, http: Http,
                    in_view, first: pd.Timestamp, last: pd.Timestamp, exclude: set,
                    max_days: int = 12, max_cloud: float = 30.0, min_predicted: int = 2,
                    min_spacing_min: float = 10.0) -> pd.DataFrame:
    """Extra clear-day frames where a provisional sun/glint fit predicts the sun or glint in
    view, downloaded and in manifest form (``resampled`` = True).

    ``in_view(sun_az, sun_el)`` returns a bool per frame time. Clear days between ``first``
    and ``last`` (local dates of one view epoch) and not in ``exclude`` are ranked by how
    many of their frames the fit predicts in view; the best ``max_days`` days with at
    least ``min_predicted`` such frames are taken, each with its predicted frames and one
    neighbour either side, so that consecutive detections can form a sun track.

    The prediction only chooses which days to look at; the detections in them are new data,
    so a wrong fit predicts frames in which nothing is found."""
    cam_id, tz = cam["camId"], cam.get("tz") or "UTC"
    lat, lon = float(cam["lat"]), float(cam["lng"])
    start, wx_end = sampling_window(cam, settings)
    if wx_end <= start:
        return pd.DataFrame()
    daily = daily_weather(weather, lat, lon, tz, start, wx_end)
    days = [pd.Timestamp(d) for d, r in daily.iterrows() if r["cloud_mean"] <= max_cloud
            and first <= pd.Timestamp(d).date() <= last and pd.Timestamp(d).date() not in exclude]
    if not days:
        return pd.DataFrame()
    listed, ftimes = _listing(nims, cam_id, start, wx_end)
    picks = []
    for day in days:
        at = _daylight(ftimes, day, tz, lat, lon, settings)
        if at.stop - at.start < min_predicted:
            continue
        t = ftimes[at]
        sp = sun_position(t, lat, lon)
        hit = np.asarray(in_view(sp["sun_az"].to_numpy(), sp["sun_el"].to_numpy()), bool)
        if hit.sum() < min_predicted:
            continue
        take = hit | np.r_[hit[1:], False] | np.r_[False, hit[:-1]]
        picks.append((int(hit.sum()), -float(daily.loc[day.date(), "cloud_mean"]), day,
                      at.start + np.flatnonzero(take)))
    if not picks:
        return pd.DataFrame()
    picks.sort(key=lambda x: (x[0], x[1]), reverse=True)
    rows = [_day_rows(listed[idx], ftimes[idx], day, "clear", -neg_cloud, min_spacing_min)
            for _, neg_cloud, day, idx in picks[:max_days]]
    man = _manifest(rows, cam_id, lat, lon, settings)
    man["resampled"] = True
    man = _download(man, http, settings)
    return man[man["available"]].reset_index(drop=True)


def append_to_manifest(settings: Settings, cam_id: str, extra: pd.DataFrame) -> None:
    """Add targeted frames to the camera's manifest, so a rerun uses them as ordinary frames."""
    mp = manifest_path(settings, cam_id)
    if extra.empty or not mp.exists():
        return
    man = pd.read_parquet(mp)
    if "resampled" not in man:
        man["resampled"] = False
    add = extra.drop(columns=["available"], errors="ignore")
    add = add[~add["filename"].isin(man["filename"])]
    out = pd.concat([man, add[[c for c in man.columns if c in add.columns]]], ignore_index=True)
    out["resampled"] = out["resampled"].fillna(False).astype(bool)
    out.sort_values("time").reset_index(drop=True).to_parquet(mp, index=False)
