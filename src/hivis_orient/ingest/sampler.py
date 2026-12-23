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


def sample_camera(cam: dict, settings: Settings, nims: NimsClient, weather: WeatherClient,
                  min_spacing_min: float = 10.0, min_files_per_day: int = 2,
                  target_frames_per_day: float = 30.0, max_quota_mult: int = 4) -> pd.DataFrame:
    """Build the frame manifest for one camera (does not download).

    Sparse cameras (hourly or less, often only 2-6 daylight frames) get proportionally
    more sampled days per month, up to ``max_quota_mult`` times the configured quota.
    """
    cam_id, tz = cam["camId"], cam.get("tz") or "UTC"
    lat, lon = float(cam["lat"]), float(cam["lng"])
    now = pd.Timestamp.now(tz="UTC")
    end = pd.to_datetime(cam.get("newestImageDT") or now, utc=True)
    created = pd.to_datetime(cam.get("createdDate") or end - pd.Timedelta(days=settings.lookback_days), utc=True)
    start = max(created, end - pd.Timedelta(days=settings.lookback_days))
    wx_end = min(end, now - pd.Timedelta(days=6))
    if wx_end <= start:
        log.warning("%s: history too short for weather-based sampling", cam_id)
        return pd.DataFrame()
    daily = daily_weather(weather, lat, lon, tz, start, wx_end)
    cands = choose_days(daily, settings.clear_days_per_month, settings.overcast_days_per_season)

    # all filenames of the window in a few month-long requests; days are cut out locally
    listed = nims.list_files_range(cam_id, start - pd.Timedelta(days=1), wx_end + pd.Timedelta(days=2))
    ftimes = pd.DatetimeIndex([filename_time(f) for f in listed], tz="UTC")
    order = np.argsort(ftimes.asi8)
    listed, ftimes = np.asarray(listed, dtype=object)[order], ftimes[order]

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
        bounds = daylight_bounds(pd.Timestamp(date), tz, lat, lon, settings.min_sun_elevation_deg)
        if bounds is None:
            continue
        lo, hi = ftimes.searchsorted(pd.Timestamp(bounds[0])), ftimes.searchsorted(pd.Timestamp(bounds[1]))
        files = list(listed[lo:hi])
        most_files = max(most_files, len(files))
        if len(files) < min_files_per_day:
            continue
        times = pd.DatetimeIndex([filename_time(f) for f in files])
        df = pd.DataFrame({"filename": files, "time": times}).sort_values("time")
        # enforce a minimum spacing
        keep, last = [], None
        for t in df["time"]:
            ok = last is None or (t - last).total_seconds() >= min_spacing_min * 60
            keep.append(ok)
            if ok:
                last = t
        df = df[keep]
        df["date_local"] = pd.Timestamp(date).date()
        df["day_type"] = c["day_type"]
        df["cloud_mean"] = c["cloud_mean"]
        rows.append(df)
        per_day.append(len(df))
        taken[group] = taken.get(group, 0) + 1
    if not rows:
        log.warning("%s: no sampled day has %d or more daylight frames (at most %d per day)",
                    cam_id, min_files_per_day, most_files)
        return pd.DataFrame()
    man = pd.concat(rows, ignore_index=True)
    sp = sun_position(man["time"], lat, lon)
    man["sun_az"] = sp["sun_az"].to_numpy()
    man["sun_el"] = sp["sun_el"].to_numpy()
    man = man[man["sun_el"] > settings.min_sun_elevation_deg].reset_index(drop=True)
    man.insert(0, "camId", cam_id)
    man["variant"] = settings.image_variant
    man["path"] = [str(image_path(settings, settings.image_variant, cam_id, f)) for f in man["filename"]]
    return man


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
    items = [(image_url(r.camId, r.filename, r.variant), Path(r.path)) for r in man.itertuples()]
    errs = download_many(http, items, workers=settings.download_workers, progress=settings.progress)
    if errs:
        log.warning("%s: %d downloads failed", cam["camId"], len(errs))
    man["available"] = [(Path(p).exists() and Path(p).stat().st_size > 0) for p in man["path"]]
    return man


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
