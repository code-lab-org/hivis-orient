"""USGS NLDI client: river flowlines at a gauge and the local downstream flow bearing."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import linemerge

from ..config import NLDI_BASE, Settings
from .http import Http, JsonCache


@dataclass
class FlowInfo:
    downstream_bearing_deg: float     # direction of flow at the point nearest the camera (true north, cw)
    distance_to_river_m: float        # camera lat/lng to nearest flowline
    bearing_to_river_deg: float       # from camera to nearest flowline point
    nearest_lonlat: tuple[float, float]
    method: str


class LocalENU:
    """Equirectangular local tangent plane (adequate at km scale)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = 111320.0 * math.cos(math.radians(lat0))
        self.ky = 110540.0

    def fwd(self, lon, lat):
        return (np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * self.ky

    def inv(self, x, y):
        return np.asarray(x) / self.kx + self.lon0, np.asarray(y) / self.ky + self.lat0

    def line(self, coords) -> LineString:
        c = np.asarray(coords)[:, :2]
        x, y = self.fwd(c[:, 0], c[:, 1])
        return LineString(np.column_stack([x, y]))


def bearing_of(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360.0


class NldiClient:
    def __init__(self, settings: Settings, http: Http | None = None):
        self.http = http or Http()
        self.cache = JsonCache(settings.cache_dir)

    def flowlines(self, nwis_id: str, mode: str = "DM", distance_km: float = 2.0) -> list[dict]:
        url = f"{NLDI_BASE}nwissite/USGS-{nwis_id}/navigation/{mode}/flowlines"
        params = {"distance": distance_km}
        key = f"nldi:{nwis_id}:{mode}:{distance_km}"
        data = self.cache.get_or_fetch(key, lambda: self.http.get_json(url, params=params),
                                       max_age_s=180 * 86400)
        return data.get("features", []) if isinstance(data, dict) else []

    def flow_info(self, nwis_id: str, lat: float, lon: float) -> FlowInfo | None:
        try:
            dm = self.flowlines(nwis_id, "DM")
        except Exception:  # noqa: BLE001 - site may be unknown to NLDI
            return None
        if not dm:
            return None
        try:
            um = self.flowlines(nwis_id, "UM")
        except Exception:  # noqa: BLE001
            um = []
        enu = LocalENU(lat, lon)
        p = Point(0.0, 0.0)

        def merged(features) -> LineString | None:
            lines = [enu.line(shape(f["geometry"]).coords) for f in features
                     if f.get("geometry", {}).get("type") == "LineString"]
            for f in features:
                g = f.get("geometry", {})
                if g.get("type") == "MultiLineString":
                    lines.extend(enu.line(part) for part in g["coordinates"])
            if not lines:
                return None
            m = linemerge(lines)
            if isinstance(m, MultiLineString):
                m = min(m.geoms, key=lambda g: g.distance(p))
            return m

        dm_line = merged(dm)
        if dm_line is None or dm_line.length < 10:
            return None
        um_line = merged(um) if um else None

        s = dm_line.project(p)
        nearest = dm_line.interpolate(s)
        a, b = Point(dm_line.coords[0]), Point(dm_line.coords[-1])
        if um_line is not None:
            # The DM endpoint that touches the upstream network is the upstream end.
            downstream_is_plus = a.distance(um_line) <= b.distance(um_line)
            method = "nldi_dm_um"
        else:
            downstream_is_plus = (dm_line.length - s) >= s
            method = "nldi_dm"
        d = 75.0
        p0 = dm_line.interpolate(max(0.0, s - d))
        p1 = dm_line.interpolate(min(dm_line.length, s + d))
        dx, dy = p1.x - p0.x, p1.y - p0.y
        if not downstream_is_plus:
            dx, dy = -dx, -dy
        nlon, nlat = enu.inv(nearest.x, nearest.y)
        return FlowInfo(
            downstream_bearing_deg=bearing_of(dx, dy),
            distance_to_river_m=float(nearest.distance(p)),
            bearing_to_river_deg=bearing_of(nearest.x, nearest.y),
            nearest_lonlat=(float(nlon), float(nlat)),
            method=method,
        )
