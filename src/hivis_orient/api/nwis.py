"""USGS NWIS water levels at a gauge: the gauge datum and the stage at given times.

The water surface elevation at a time is the gauge height (parameter 00065, feet above the
gauge datum) plus the datum's elevation (``alt_va``), or a water-level elevation series
(62615 lake or 63160 stream, feet above NAVD 88) where the site has one. It is returned in
metres in a requested vertical datum (that of the DEM it is compared with): NGVD 29 datums
are converted to NAVD 88 with NOAA's VERTCON grid (via PROJ; only coordinates are sent).

The legacy services at waterservices.usgs.gov (``site`` and ``iv``) are used: they need no
key and are not counted against the api.waterdata.usgs.gov limits the NIMS client shares.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Settings
from .http import Http, JsonCache

log = logging.getLogger(__name__)

NWIS = "https://waterservices.usgs.gov/nwis/"
FT = 0.3048
FT_US = 1200 / 3937
STAGE = "00065"
ELEVATION_NAVD88 = ("63160", "62615")       # stream / lake water level above NAVD 88 (ft)
MAX_GAP = pd.Timedelta("35min")             # a stage value further than this from a frame is not used
MAX_SPAN_DAYS = 370                         # frame times are fetched in ranges of at most this
                                            # (the service takes ~15 s a request, whatever its span)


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


def _rdb(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 2:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)


def site_info(site: str, http: Http, cache: JsonCache) -> dict:
    """The NWIS site record (``alt_va``, ``alt_acy_va``, ``alt_datum_cd``, ...), or {}."""
    def fetch():
        try:
            r = http.get(NWIS + "site/", params={"format": "rdb", "sites": site, "siteOutput": "expanded"})
        except Exception as e:  # noqa: BLE001 - unknown site ids return 404
            log.info("NWIS site %s: %s", site, e)
            return {}
        t = _rdb(r.text)
        return {} if t.empty else {k: (None if pd.isna(v) else v) for k, v in t.iloc[0].items()}
    return cache.get_or_fetch(f"nwis-site:{site}", fetch, max_age_s=30 * 86400)


def _iv(site: str, start: pd.Timestamp, end: pd.Timestamp, http: Http, cache: JsonCache) -> dict:
    """{parameter: [(UTC ISO time, value, qualifiers), ...]} from the instantaneous values."""
    params = {"format": "json", "sites": site, "parameterCd": ",".join((STAGE, *ELEVATION_NAVD88)),
              "startDT": start.strftime("%Y-%m-%dT%H:%MZ"), "endDT": end.strftime("%Y-%m-%dT%H:%MZ")}

    def fetch():
        try:
            d = http.get_json(NWIS + "iv/", params=params)
        except Exception as e:  # noqa: BLE001
            log.info("NWIS iv %s: %s", site, e)
            return {}
        out: dict[str, list] = {}
        for ts in d.get("value", {}).get("timeSeries", []):
            code = ts["variable"]["variableCode"][0]["value"]
            nodata = ts["variable"].get("noDataValue")
            for block in ts.get("values", []):
                vals = [(pd.Timestamp(v["dateTime"]).tz_convert("UTC").isoformat(), float(v["value"]),
                         ",".join(v.get("qualifiers", []))) for v in block.get("value", [])
                        if v.get("value") not in (None, "") and float(v["value"]) != nodata]
                if vals and code not in out:          # the first series with data, per parameter
                    out[code] = vals
        return out
    return cache.get_or_fetch(f"nwis-iv:{params}", fetch)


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
    http = http or Http(default_interval=1.0)
    cache = JsonCache(settings.cache_dir / "nwis")
    times = pd.DatetimeIndex(pd.to_datetime(list(times), utc=True))
    out = GaugeLevels(site, None, levels=np.full(len(times), np.nan), stages_m=np.full(len(times), np.nan))
    if not site or not site.isdigit() or len(times) == 0:
        out.datum_note = "no NWIS site"
        return out
    series: dict[str, list] = {}
    for a, b in _ranges(times):
        for code, vals in _iv(site, a, b, http, cache).items():
            series.setdefault(code, []).extend(vals)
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
    info = site_info(site, http, cache)
    if not np.isfinite(out.stages_m).any():
        out.datum_note = "no gauge height at the frame times"
        return out
    try:
        alt = float(info.get("alt_va"))
    except (TypeError, ValueError):
        out.datum_note = "gauge datum elevation not published"
        return out
    shift, note = datum_shift_to(info.get("alt_datum_cd"), target_datum, lat, lon)
    if shift is None:
        out.datum_note = note
        return out
    # alt_va is in feet (US survey feet for NGVD 29; the difference is below 1 mm here)
    datum_m = alt * (FT_US if (info.get("alt_datum_cd") or "").upper() == "NGVD29" else FT) + shift
    out.levels, out.datum, out.source = datum_m + out.stages_m, target_datum, f"{STAGE} + gauge datum"
    out.datum_note = note or f"gauge datum {alt:g} ft {info.get('alt_datum_cd')}"
    try:
        out.datum_accuracy_m = float(info.get("alt_acy_va")) * FT
    except (TypeError, ValueError):
        out.datum_accuracy_m = np.nan
    return out
