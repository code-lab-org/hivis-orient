"""Solar ephemeris (NREL SPA via pvlib)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib


def sun_position(times, lat: float, lon: float, altitude_m: float = 0.0) -> pd.DataFrame:
    """Apparent (refraction-corrected) solar azimuth/elevation in degrees for UTC times."""
    idx = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    sp = pvlib.solarposition.get_solarposition(idx, lat, lon, altitude=altitude_m)
    return pd.DataFrame(
        {"sun_az": sp["azimuth"].to_numpy(), "sun_el": sp["apparent_elevation"].to_numpy()},
        index=idx,
    )


def daylight_bounds(date_local: pd.Timestamp, tz: str, lat: float, lon: float,
                    min_el: float = -2.0, step_min: int = 10) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """UTC interval of a local calendar day during which sun elevation > min_el."""
    start = pd.Timestamp(date_local.date(), tz=tz)
    t = pd.date_range(start, start + pd.Timedelta(days=1), freq=f"{step_min}min").tz_convert("UTC")
    sp = sun_position(t, lat, lon)
    up = sp.index[sp["sun_el"].to_numpy() > min_el]
    if len(up) == 0:
        return None
    return up[0] - pd.Timedelta(minutes=step_min), up[-1] + pd.Timedelta(minutes=step_min)


def clear_sky_ghi(times, lat: float, lon: float) -> np.ndarray:
    loc = pvlib.location.Location(lat, lon)
    cs = loc.get_clearsky(pd.DatetimeIndex(pd.to_datetime(times, utc=True)), model="ineichen")
    return cs["ghi"].to_numpy()
