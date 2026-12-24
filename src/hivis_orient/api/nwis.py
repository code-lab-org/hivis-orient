"""USGS NWIS water levels at a gauge: the gauge datum and the stage at given times.

The water surface elevation at a time is the gauge height (parameter 00065, feet above the
gauge datum) plus the datum's elevation (``altitude``), or a water-level elevation series
(62615 lake or 63160 stream, feet above NAVD 88) where the site has one. It is returned in
metres in a requested vertical datum (that of the DEM it is compared with): NGVD 29 datums
are converted to NAVD 88 with NOAA's VERTCON grid (via PROJ; only coordinates are sent).

The USGS water data API (collections ``continuous``, ``monitoring-locations`` and
``time-series-metadata``) is used; it replaces waterservices.usgs.gov, which shuts down on
2027-02-22. It shares the host, the optional key and the request spacing of the NIMS client.
A request that fails is not cached, so the next run asks again.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from ..config import Settings
from .http import Http, JsonCache

log = logging.getLogger(__name__)

WATERDATA = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/"
PAGE = 50000                                # values per request (the most the service allows)
FT = 0.3048
FT_US = 1200 / 3937
STAGE = "00065"
ELEVATION_NAVD88 = ("63160", "62615")       # stream / lake water level above NAVD 88 (ft)
MAX_GAP = pd.Timedelta("35min")             # a stage value further than this from a frame is not used
MAX_SPAN_DAYS = 370                         # frame times are fetched in ranges of at most this


@dataclass
class GaugeLevels:
    site: str
    datum: str | None                       # vertical datum of `levels` (None: not available)
    datum_note: str = ""
    datum_accuracy_m: float = np.nan        # stated accuracy of the gauge datum's elevation
    levels: np.ndarray = field(default_factory=lambda: np.empty(0))   # m, one per time; NaN if none
    stages_m: np.ndarray = field(default_factory=lambda: np.empty(0))  # m above the gauge datum
    source: str = ""                        # parameter used
    qualifiers: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(np.isfinite(self.levels).sum()) if self.levels.size else int(np.isfinite(self.stages_m).sum())


def _items(collection: str, params: dict, http: Http, settings: Settings) -> list[dict]:
    """The properties of every matching feature, over all result pages, each with its ``id``."""
    headers = {"X-Api-Key": settings.waterdata_api_key} if settings.waterdata_api_key else {}
    url, query = f"{WATERDATA}{collection}/items", {"f": "json", "skipGeometry": "true", **params}
    out: list[dict] = []
    while url:
        d = http.get_json(url, params=query, headers=headers)
        features = d["features"]
        out += [{"id": f.get("id"), **f["properties"]} for f in features]
        # the link to the next page carries the query
        url = next((x["href"] for x in d.get("links", []) if x.get("rel") == "next"), None) if features else None
        query = None
    return out


def site_info(site: str, http: Http, cache: JsonCache, settings: Settings) -> dict:
    """The gauge's record (``altitude`` and ``altitude_accuracy`` in feet, ``vertical_datum``,
    ...), or {} for an unknown site."""
    def fetch():
        got = _items("monitoring-locations", {"id": f"USGS-{site}"}, http, settings)
        return got[0] if got else {}
    return cache.get_or_fetch(f"usgs-site:{site}", fetch, max_age_s=30 * 86400)


def _iv(site: str, start: pd.Timestamp, end: pd.Timestamp, http: Http, cache: JsonCache,
        settings: Settings) -> dict:
    """{parameter: [(UTC ISO time, value, qualifiers), ...]} from the continuous values. Where a
    parameter has several series (a backup sensor), the one USGS marks as primary is used."""
    codes = ",".join((STAGE, *ELEVATION_NAVD88))
    time = f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}"
    where = {"monitoring_location_id": f"USGS-{site}", "parameter_code": codes}

    def fetch():
        found: dict[str, dict[str, list]] = {}                    # parameter -> series -> values
        fields = "time,value,qualifier,approval_status,parameter_code,time_series_id"
        for v in _items("continuous", where | {"time": time, "limit": PAGE, "properties": fields}, http, settings):
            if v["value"] in (None, ""):                          # e.g. an equipment fault
                continue
            notes = [v.get("approval_status"), *(v.get("qualifier") or [])]
            found.setdefault(v["parameter_code"], {}).setdefault(v["time_series_id"], []).append(
                (pd.Timestamp(v["time"]).tz_convert("UTC").isoformat(), float(v["value"]),
                 ",".join(n for n in notes if n)))
        primary: set[str] = set()
        if any(len(series) > 1 for series in found.values()):
            primary = {m["id"] for m in _items("time-series-metadata", where, http, settings)
                       if m.get("primary") == "Primary"}
        # the primary series, else (none marked, or it has no values here) the one with most values
        return {code: series[max(series, key=lambda i: (i in primary, len(series[i])))]
                for code, series in found.items()}
    return cache.get_or_fetch(f"usgs-iv:{site}:{codes}:{time}", fetch)


def _nearest(series: list, times: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    s = pd.DataFrame(series, columns=["t", "v", "q"])
    s["t"] = pd.to_datetime(s["t"], utc=True)
    s = s.sort_values("t").drop_duplicates("t")
    m = pd.merge_asof(pd.DataFrame({"t": times}).sort_values("t"), s, on="t", direction="nearest",
                      tolerance=MAX_GAP)
    m = m.set_index("t").reindex(times)
    return m["v"].to_numpy(float), sorted({x for s in m["q"].dropna() for x in s.split(",") if x})


def _ranges(times: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    ts = times.sort_values()
    out, start = [], ts[0]
    for a, b in zip(ts[:-1], ts[1:]):
        if (b - start).days >= MAX_SPAN_DAYS:
            out.append((start, a))
            start = b
    out.append((start, ts[-1]))
    return [(a - MAX_GAP, b + MAX_GAP) for a, b in out]


def datum_shift_to(datum_cd: str | None, target: str, lat: float, lon: float) -> tuple[float | None, str]:
    """Metres to add to a height in ``datum_cd`` to put it in ``target``; None if unknown."""
    d = (datum_cd or "").strip().upper()
    if d == target.upper():
        return 0.0, ""
    if d == "NGVD29" and target.upper() == "NAVD88":
        import pyproj
        pyproj.network.set_network_enabled(True)
        try:
            t = pyproj.Transformer.from_crs("EPSG:4267+5702", "EPSG:4269+5703", always_xy=True, only_best=True)
            z = t.transform(lon, lat, 0.0, errcheck=True)[2]
        except pyproj.exceptions.ProjError:
            return None, "no NGVD 29 to NAVD 88 conversion here"
        return float(z), f"gauge datum converted from NGVD 29 (VERTCON, {z:+.2f} m)"
    return None, f"gauge datum {datum_cd or 'not given'}; no conversion to {target}"


def gauge_levels(site: str, times, target_datum: str, lat: float, lon: float,
                 settings: Settings | None = None, http: Http | None = None) -> GaugeLevels:
    """Water surface elevations (m, in ``target_datum``) at a gauge at the given times."""
    settings = settings or Settings()
    http = http or Http(min_interval={urlparse(WATERDATA).netloc: settings.nims_interval * settings.throttle_scale})
    cache = JsonCache(settings.cache_dir / "nwis")
    times = pd.DatetimeIndex(pd.to_datetime(list(times), utc=True))
    out = GaugeLevels(site, None, levels=np.full(len(times), np.nan), stages_m=np.full(len(times), np.nan))
    if not site or not site.isdigit() or len(times) == 0:
        out.datum_note = "no NWIS site"
        return out
    series: dict[str, list] = {}
    try:
        for a, b in _ranges(times):
            for code, vals in _iv(site, a, b, http, cache, settings).items():
                series.setdefault(code, []).extend(vals)
    except Exception as e:  # noqa: BLE001 - the height fit can do without a gauge
        log.warning("gauge %s: water level request failed: %s", site, e)
        out.datum_note = "gauge water level request failed (not cached; run again to retry)"
        return out
    if STAGE in series:
        stage_ft, q = _nearest(series[STAGE], times)
        out.stages_m, out.qualifiers = stage_ft * FT, q
    n_stage = int(np.isfinite(out.stages_m).sum())
    for code in ELEVATION_NAVD88:              # an elevation series is absolute: no datum needed
        if code in series:
            elev_ft, q = _nearest(series[code], times)
            # used unless the stage series covers more of the frames
            if np.isfinite(elev_ft).any() and np.isfinite(elev_ft).sum() >= n_stage:
                shift, note = datum_shift_to("NAVD88", target_datum, lat, lon)
                if shift is not None:
                    out.levels, out.datum, out.source = elev_ft * FT + shift, target_datum, code
                    out.datum_note, out.qualifiers = note or f"parameter {code} (above NAVD 88)", q
                    out.datum_accuracy_m = 0.0
                    return out
    if not np.isfinite(out.stages_m).any():
        out.datum_note = "no gauge height at the frame times"
        return out
    try:
        info = site_info(site, http, cache, settings)
    except Exception as e:  # noqa: BLE001
        log.warning("gauge %s: site request failed: %s", site, e)
        out.datum_note = "gauge datum request failed (not cached; run again to retry)"
        return out
    try:
        alt = float(info.get("altitude"))
    except (TypeError, ValueError):
        out.datum_note = "gauge datum elevation not published"
        return out
    shift, note = datum_shift_to(info.get("vertical_datum"), target_datum, lat, lon)
    if shift is None:
        out.datum_note = note
        return out
    # the altitude is in feet (US survey feet for NGVD 29; the difference is below 1 mm here)
    datum_m = alt * (FT_US if (info.get("vertical_datum") or "").upper() == "NGVD29" else FT) + shift
    out.levels, out.datum, out.source = datum_m + out.stages_m, target_datum, f"{STAGE} + gauge datum"
    out.datum_note = note or f"gauge datum {alt:g} ft {info.get('vertical_datum')}"
    try:
        out.datum_accuracy_m = float(info.get("altitude_accuracy")) * FT
    except (TypeError, ValueError):
        out.datum_accuracy_m = np.nan
    return out
