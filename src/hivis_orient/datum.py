"""Vertical datums for heights given against the TAT-C catalog's ground elevations.

3DEP elevations (the DEM the camera heights are measured with, and the source of the TAT-C
HIVIS table's ``ground``) are above NAVD 88 in the conterminous US and Alaska, PRVD02 in
Puerto Rico and VIVD09 in the US Virgin Islands. TAT-C may store ``ground`` above the
EGM2008 geoid instead (code-lab-org/tatc#266). In Hawaii 3DEP heights are above local mean
sea level, which TAT-C keeps as given (taken as the geoid), so they need no conversion. A camera height is the camera elevation minus
the ground, both in the table's datum, so that ``ground + height`` is the camera there.

:func:`datum_zero_above_egm2008` mirrors ``get_datum_zeros`` of TAT-C's
``validate_system_coops.py``: the datum's zero as a NAD 83(2011) ellipsoid height (NOAA
hybrid geoid), transformed to ITRF2014 at epoch 2010.0, minus the EGM2008 geoid height.
The grids come from the PROJ CDN (only coordinates are sent).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# the vertical CRS of 3DEP heights by state or territory (NAD 83(2011) horizontal)
_VERTICAL_CRS = {"NAVD88": "EPSG:5703", "PRVD02": "EPSG:6641", "VIVD09": "EPSG:6642"}
LMSL = "LMSL"                                 # local mean sea level (Hawaii)
_TERRITORY_DATUM = {"PR": "PRVD02", "VI": "VIVD09", "HI": LMSL}
_UNSUPPORTED = {"GU", "AS", "MP"}             # local datums with no conversion here (as in TAT-C)
# datums TAT-C keeps as given in its EGM2008 tables (local mean sea level taken as the geoid)
KEPT_AS_GIVEN = {LMSL}
ITRF, EPOCH = "EPSG:7912", 2010.0             # as TAT-C's validate_system_coops.py
EGM2008 = "EGM2008"
AS_PUBLISHED = "3DEP (as published)"


def local_datum(state: str | None) -> str | None:
    """The vertical datum of 3DEP heights in a state or territory; None where unsupported."""
    s = (state or "").upper()
    if s in _UNSUPPORTED:
        return None
    return _TERRITORY_DATUM.get(s, "NAVD88")


def table_vertical_datum(system_yml: Path | None) -> str:
    """The vertical datum of a TAT-C station table's ``ground``, from its system file: an
    explicit ``vertical_datum`` key if the file has one, else EGM2008 when the provenance
    says its elevations are above the EGM2008 geoid, else the 3DEP datums as published."""
    if system_yml is None or not Path(system_yml).exists():
        return AS_PUBLISHED
    text = Path(system_yml).read_text(encoding="utf-8")
    m = re.search(r"^\s*vertical_datum:\s*['\"]?([A-Za-z0-9 ]+)", text, re.MULTILINE)
    if m:
        return EGM2008 if "EGM2008" in m.group(1).upper().replace(" ", "") else m.group(1).strip()
    stations = text.split("stations:", 1)[-1].split("default_configuration:", 1)[0]
    return EGM2008 if re.search(r"EGM\s?2008", stations) else AS_PUBLISHED


@lru_cache(maxsize=4096)
def datum_zero_above_egm2008(lat: float, lon: float, datum: str) -> float | None:
    """Height (m) of a vertical datum's zero above the EGM2008 geoid at a point, or None
    where no grid covers it."""
    import math

    import pyproj
    if datum not in _VERTICAL_CRS:
        return None
    pyproj.network.set_network_enabled(True)
    try:
        to_ell = pyproj.Transformer.from_crs(f"EPSG:6318+{_VERTICAL_CRS[datum].split(':')[1]}", "EPSG:6319",
                                             always_xy=True, only_best=True)
        _, _, h83 = to_ell.transform(lon, lat, 0.0, errcheck=True)
        to_itrf = pyproj.Transformer.from_crs("EPSG:6319", ITRF, always_xy=True)
        _, _, h_itrf, _ = to_itrf.transform(lon, lat, h83, EPOCH, errcheck=True)
        egm = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True, only_best=True)
        n_egm = -egm.transform(lon, lat, 0.0, errcheck=True)[2]
    except pyproj.exceptions.ProjError:
        return None
    out = h_itrf - n_egm
    # a "ballpark" vertical transformation (no grid) returns the ellipsoid height unchanged
    if not math.isfinite(out) or abs(h83) < 1e-9:
        return None
    return float(out)
