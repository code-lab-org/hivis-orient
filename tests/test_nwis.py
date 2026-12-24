"""Gauge water levels from NWIS responses (no network)."""
import numpy as np
import pandas as pd

from hivis_orient.api import nwis
from hivis_orient.api.http import JsonCache


class _Resp:
    def __init__(self, text):
        self.text = text


class _Http:
    """Canned NWIS answers: a stage series every 15 min and a site record."""

    def __init__(self, iv: dict, site_rdb: str):
        self.iv, self.site_rdb, self.calls = iv, site_rdb, []

    def get_json(self, url, params=None, headers=None):
        self.calls.append(url)
        return self.iv

    def get(self, url, params=None, headers=None, **kw):
        self.calls.append(url)
        return _Resp(self.site_rdb)


def _iv(code: str, values: list[tuple[str, float]]) -> dict:
    return {"value": {"timeSeries": [{
        "variable": {"variableCode": [{"value": code}], "noDataValue": -999999.0},
        "values": [{"value": [{"dateTime": t, "value": str(v), "qualifiers": ["P"]} for t, v in values]}]}]}}


SITE = ("agency_cd\tsite_no\talt_va\talt_acy_va\talt_datum_cd\n5s\t15s\t8s\t3s\t10s\n"
        "USGS\t06887000\t989.25\t.09\tNAVD88\n")
STAGE = [("2026-02-23T12:00:00.000-06:00", 1.20), ("2026-02-23T12:15:00.000-06:00", 1.30),
         ("2026-02-23T12:30:00.000-06:00", -999999.0)]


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
    # no value within MAX_GAP: 45 min from the last value (12:30 is the no-data marker), a day later
    assert np.isnan(g.levels[2:]).all() and g.n == 2
    assert np.isclose(g.datum_accuracy_m, 0.09 * 0.3048)
    # cached: a second call makes no requests
    n = len(http.calls)
    nwis.gauge_levels("06887000", times, "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    assert len(http.calls) == n


def test_elevation_series_needs_no_datum(tmp_path):
    http = _Http(_iv("63160", [("2026-03-08T12:00:00.000-06:00", 700.0)]), "")
    g = nwis.gauge_levels("05330000", ["2026-03-08T18:00Z"], "NAVD88", 44.7, -93.6, _settings(tmp_path), http)
    assert g.source == "63160" and np.isclose(g.levels[0], 700.0 * 0.3048)
    assert not any("site" in c for c in http.calls)


def test_no_conversion_between_unrelated_datums(tmp_path):
    site = SITE.replace("NAVD88", "LMSL")
    http = _Http(_iv("00065", STAGE), site)
    g = nwis.gauge_levels("06887000", ["2026-02-23T18:02Z"], "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    assert g.datum is None and "LMSL" in g.datum_note
    assert nwis.datum_shift_to("NAVD88", "NAVD88", 0, 0) == (0.0, "")


def test_placeholder_site_ids_are_skipped(tmp_path):
    g = nwis.gauge_levels("", ["2026-02-23T18:02Z"], "NAVD88", 0, 0, _settings(tmp_path), _Http({}, ""))
    assert g.datum is None and g.n == 0


def test_ranges_cover_the_times():
    t = pd.DatetimeIndex(pd.to_datetime(["2025-01-01", "2025-06-01", "2026-03-01"], utc=True))
    r = nwis._ranges(t)
    assert len(r) == 2 and r[0][0] < t[0] and r[-1][1] > t[-1]


def test_stage_series_wins_when_it_covers_more_frames(tmp_path):
    iv = _iv("00065", STAGE)
    iv["value"]["timeSeries"] += _iv("63160", [("2026-02-23T11:35:00.000-06:00", 990.0)])["value"]["timeSeries"]
    http = _Http(iv, SITE)
    g = nwis.gauge_levels("06887000", ["2026-02-23T18:00Z", "2026-02-23T18:15Z", "2026-02-23T19:00Z"],
                          "NAVD88", 39.24, -96.57, _settings(tmp_path), http)
    # the elevation series reaches one frame (18:00), the stage series two (18:00, 18:15)
    assert g.source.startswith("00065")
