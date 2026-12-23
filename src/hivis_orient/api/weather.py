"""Open-Meteo historical weather (ERA5) for clear-sky day selection."""
from __future__ import annotations

import pandas as pd

from ..config import OPEN_METEO_ARCHIVE, Settings
from .http import Http, JsonCache


class WeatherClient:
    def __init__(self, settings: Settings, http: Http | None = None):
        self.http = http or Http(min_interval={"archive-api.open-meteo.com": 0.5})
        self.cache = JsonCache(settings.cache_dir)

    def hourly(self, lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly cloud cover (%), shortwave and direct radiation (W/m2), UTC index."""
        params = {
            "latitude": round(float(lat), 4),
            "longitude": round(float(lon), 4),
            "start_date": pd.Timestamp(start).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp(end).strftime("%Y-%m-%d"),
            "hourly": "cloud_cover,cloud_cover_low,shortwave_radiation,direct_radiation",
            "timezone": "UTC",
        }
        key = "openmeteo:" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        data = self.cache.get_or_fetch(key, lambda: self.http.get_json(OPEN_METEO_ARCHIVE, params=params))
        h = data["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df.set_index("time")
