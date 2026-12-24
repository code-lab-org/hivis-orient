"""Heights for the TAT-C catalog do not depend on the vertical datum of its table."""
from types import SimpleNamespace

import numpy as np
import pytest

from hivis_orient import datum
from hivis_orient.height import tatc_record

ZERO = -0.69        # NAVD 88's zero above EGM2008, roughly, in Nebraska


class _Dem:
    def sample(self, x, y):
        return np.full(np.shape(x), 323.4)


def _fit(zc=330.0, lo=329.0, hi=331.5):
    return SimpleNamespace(available=True, note="fitted", z_w=321.0, H=zc - 321.0, zc_lo=lo, zc_hi=hi)


TERR = SimpleNamespace(dems=[_Dem()], x0=0.0, y0=0.0)
CAM = {"lat": "41.0622222", "lng": "-96.3247222", "stateAbrv": "NE"}


def _record(table_ground, table_datum, fit=None):
    catalog = {"cam": (41.062222, -96.324722, table_ground)}
    return tatc_record("cam", CAM, fit or _fit(), TERR, catalog, table_datum, zero_fn=lambda lat, lon, d: ZERO)


def test_height_is_the_same_in_either_table_datum():
    navd = _record(323.16, datum.AS_PUBLISHED)
    egm = _record(323.16 + ZERO, datum.EGM2008)        # the same ground, converted as TAT-C would
    assert navd["height"] == pytest.approx(330.0 - 323.16)
    assert egm["height"] == pytest.approx(navd["height"])
    assert egm["height_interval"] == pytest.approx(navd["height_interval"])
    assert egm["ground_3dep_datum"] == pytest.approx(323.16)
    # ground + height is the camera elevation in the table's datum
    assert egm["ground"] + egm["height"] == pytest.approx(330.0 + ZERO, abs=0.01)
    assert navd["ground"] + navd["height"] == pytest.approx(330.0, abs=0.01)


def test_hawaii_is_kept_as_given():
    # TAT-C keeps Hawaii's grounds as given (local mean sea level taken as the geoid)
    rec = tatc_record("cam", CAM | {"stateAbrv": "HI"}, _fit(), TERR, {"cam": (21.3, -157.8, 323.16)},
                      datum.EGM2008, zero_fn=lambda lat, lon, d: ZERO)
    assert rec["height"] == pytest.approx(330.0 - 323.16)
    assert rec["camera_elev"] == pytest.approx(330.0) and rec["datum_zero_above_egm2008"] == 0.0
    assert "LMSL" in rec["datum_note"] and "flag" not in rec


def test_no_height_without_a_conversion():
    rec = tatc_record("cam", CAM | {"stateAbrv": "GU"}, _fit(), TERR, {"cam": (13.4, 144.7, 10.0)},
                      datum.EGM2008, zero_fn=lambda lat, lon, d: ZERO)
    assert "height" not in rec and "no conversion" in rec["flag"]
    # and where the grids do not reach
    rec = tatc_record("cam", CAM, _fit(), TERR, {"cam": (41.06, -96.32, 322.47)},
                      datum.EGM2008, zero_fn=lambda lat, lon, d: None)
    assert "height" not in rec and "no conversion" in rec["flag"]


def test_camera_below_the_catalog_ground_is_flagged():
    rec = _record(335.0, datum.AS_PUBLISHED)
    assert rec["height"] < 0 and "positive height" in rec["flag"]


def test_table_vertical_datum(tmp_path):
    p = tmp_path / "hivis.yml"
    p.write_text("id: hivis\nstations:\n  file: hivis.csv\n  provenance:\n    source: 3DEP 1/3 arc-second DEM "
                 "(meters above mean sea level)\ndefault_configuration: camera\n")
    assert datum.table_vertical_datum(p) == datum.AS_PUBLISHED
    p.write_text("id: hivis\nstations:\n  file: hivis.csv\n  provenance:\n    source: 3DEP, converted to "
                 "elevations above the EGM2008 geoid\ndefault_configuration: camera\n")
    assert datum.table_vertical_datum(p) == datum.EGM2008
    p.write_text("id: hivis\nstations:\n  file: hivis.csv\n  vertical_datum: EGM2008\n")
    assert datum.table_vertical_datum(p) == datum.EGM2008
    assert datum.table_vertical_datum(tmp_path / "missing.yml") == datum.AS_PUBLISHED


def test_local_datums():
    assert datum.local_datum("NE") == "NAVD88" and datum.local_datum("AK") == "NAVD88"
    assert datum.local_datum("PR") == "PRVD02" and datum.local_datum("HI") == datum.LMSL
    assert datum.local_datum("GU") is None
