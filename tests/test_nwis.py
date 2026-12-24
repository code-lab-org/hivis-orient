"""Gauge water levels from USGS water data API responses (no network)."""
import numpy as np
import pandas as pd

from hivis_orient.api import nwis
from hivis_orient.api.http import JsonCache


class _Http:
    """Canned water data API answers: continuous values (in pages), a site record and the
    series' metadata. ``fail`` names a collection whose requests raise."""

    def __init__(self, values: list[dict], site: dict | None = None, primary: str | None = None, page: int = 1000):
        self.values, self.site, self.primary, self.page = values, site, primary, page
        self.calls, self.headers, self.fail = [], [], None

    def get_json(self, url, params=None, headers=None):
        collection = url.split("/collections/")[1].split("/")[0]
        self.calls.append(collection)
        self.headers.append(headers)
        if collection == self.fail:
            raise ConnectionError("the service is down")
        if collection == "monitoring-locations":
            return {"features": [{"id": "USGS-1", "properties": self.site}] if self.site else []}
        if collection == "time-series-metadata":
            ids = {v["time_series_id"] for v in self.values}
            return {"features": [{"id": i, "properties": {"primary": "Primary" if i == self.primary else None}}
                                 for i in ids]}
        at = int(url.split("cursor=")[1]) if "cursor=" in url else 0
        assert (params is None) == (at > 0)              # the next link carries the query itself
        links = [{"rel": "self", "href": url}]
        if at + self.page < len(self.values):
            links.append({"rel": "next", "href": f"{url.split('?')[0]}?cursor={at + self.page}"})
        return {"links": links, "features": [{"id": str(i), "properties": v}
                                             for i, v in enumerate(self.values[at:at + self.page])]}


def _iv(code: str, values: list[tuple[str, float | None]], series: str = "s1") -> list[dict]:
    return [{"parameter_code": code, "time_series_id": series, "time": t, "value": None if v is None else str(v),
             "approval_status": "Provisional", "qualifier": None if v is not None else ["EQUIP"]} for t, v in values]


SITE = {"altitude": 989.25, "altitude_accuracy": 0.09, "vertical_datum": "NAVD88"}
STAGE = [("2026-02-23T18:00:00+00:00", 1.20), ("2026-02-23T18:15:00+00:00", 1.30),
         ("2026-02-23T18:30:00+00:00", None)]


def _settings(tmp_path):
    from dataclasses import replace

    from hivis_orient.config import Settings
    return replace(Settings(), data_dir=tmp_path)


def test_stage_plus_gauge_datum(tmp_path):
    http = _Http(_iv("00065", STAGE), SITE)
    times = ["2026-02-23T18:02Z", "2026-02-23T18:14Z", "2026-02-23T19:00Z", "2026-02-24T18:00Z"]
    g = nwis.gauge_levels("06887000", times, "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    assert g.datum == "NAVD88" and g.source.startswith("00065")
    want = (989.25 + np.array([1.20, 1.30])) * 0.3048
    assert np.allclose(g.levels[:2], want)
    # no value within MAX_GAP: 45 min from the last value (18:30 has none: an equipment fault), a day later
    assert np.isnan(g.levels[2:]).all() and g.n == 2
    assert np.isclose(g.datum_accuracy_m, 0.09 * 0.3048)
    assert g.datum_note == "gauge datum 989.25 ft NAVD88"
    # cached: a second call makes no requests
    n = len(http.calls)
    nwis.gauge_levels("06887000", times, "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    assert len(http.calls) == n


def test_elevation_series_needs_no_datum(tmp_path):
    http = _Http(_iv("63160", [("2026-03-08T18:00:00+00:00", 700.0)]))
    g = nwis.gauge_levels("05330000", ["2026-03-08T18:00Z"], "NAVD88", 44.7, -93.6, _settings(tmp_path), http)
    assert g.source == "63160" and np.isclose(g.levels[0], 700.0 * 0.3048)
    assert http.calls == ["continuous"]


def test_no_conversion_between_unrelated_datums(tmp_path):
    site = SITE | {"vertical_datum": "LMSL"}
    http = _Http(_iv("00065", STAGE), site)
    g = nwis.gauge_levels("06887000", ["2026-02-23T18:02Z"], "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    assert g.datum is None and "LMSL" in g.datum_note
    assert nwis.datum_shift_to("NAVD88", "NAVD88", 0, 0) == (0.0, "")


def test_placeholder_site_ids_are_skipped(tmp_path):
    g = nwis.gauge_levels("", ["2026-02-23T18:02Z"], "NAVD88", 0, 0, _settings(tmp_path), _Http([]))
    assert g.datum is None and g.n == 0


def test_ranges_cover_the_times():
    t = pd.DatetimeIndex(pd.to_datetime(["2025-01-01", "2025-06-01", "2026-03-01"], utc=True))
    r = nwis._ranges(t)
    assert len(r) == 2 and r[0][0] < t[0] and r[-1][1] > t[-1]


def test_stage_series_wins_when_it_covers_more_frames(tmp_path):
    iv = _iv("00065", STAGE) + _iv("63160", [("2026-02-23T17:35:00+00:00", 990.0)], "s2")
    http = _Http(iv, SITE)
    g = nwis.gauge_levels("06887000", ["2026-02-23T18:00Z", "2026-02-23T18:15Z", "2026-02-23T19:00Z"],
                          "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    # the elevation series reaches one frame (18:00), the stage series two (18:00, 18:15)
    assert g.source.startswith("00065")


def _levels(tmp_path, http):
    return nwis.gauge_levels("06887000", ["2026-02-23T18:02Z", "2026-02-23T18:14Z"], "NAVD88", 39.24, -96.57,
                             _settings(tmp_path), http)


def test_failed_requests_are_reported_and_not_cached(tmp_path):
    http = _Http(_iv("00065", STAGE), SITE)
    for collection, note in (("continuous", "water level request failed"),
                             ("monitoring-locations", "datum request failed")):
        http.fail = collection
        g = _levels(tmp_path, http)
        assert g.datum is None and note in g.datum_note
    http.fail = None                                     # the service is back: the next run gets the levels
    g = _levels(tmp_path, http)
    assert g.datum == "NAVD88" and g.n == 2


def test_an_empty_answer_is_cached(tmp_path):
    http = _Http([], SITE)
    for _ in range(2):
        assert _levels(tmp_path, http).datum_note == "no gauge height at the frame times"
    assert http.calls == ["continuous"]


def test_all_pages_are_read(tmp_path):
    http = _Http(_iv("00065", STAGE), SITE, page=1)
    assert _levels(tmp_path, http).n == 2
    assert http.calls.count("continuous") == 3


def test_the_primary_series_is_used(tmp_path):
    backup = [(t, 9.0) for t, _ in STAGE]                # more values than the primary series
    iv = _iv("00065", backup, "backup") + _iv("00065", STAGE, "main")
    http = _Http(iv, SITE, primary="main")
    g = _levels(tmp_path, http)
    assert np.allclose(g.stages_m, np.array([1.20, 1.30]) * 0.3048)
    # none marked as primary: the series with most values
    g = _levels(tmp_path / "other", _Http(iv, SITE))
    assert np.allclose(g.stages_m, 9.0 * 0.3048)


def test_the_api_key_is_sent_as_a_header(tmp_path):
    from dataclasses import replace
    http = _Http(_iv("00065", STAGE), SITE)
    for key, want in ((None, {}), ("abc", {"X-Api-Key": "abc"})):
        s = replace(_settings(tmp_path / str(key)), waterdata_api_key=key)
        nwis.gauge_levels("06887000", ["2026-02-23T18:02Z"], "NAVD88", 39.24, -96.57, s, http)
        assert http.headers[-1] == want
