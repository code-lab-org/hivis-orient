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


# ---- fallback: NHD high-resolution flowlines (covers Alaska, which NHDPlus/NLDI does not) ----
NHD_FLOWLINE_QUERY = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6/query"
NHD_RADIUS_M = 500.0
NHD_WITH_DIGITIZED = 1          # flowdir: geometry is digitized in the direction of flow
# words that name the kind of water body, not which one ("North Fork Anchor River" -> north, anchor)
_GENERIC = {"river", "creek", "fork", "branch", "brook", "run", "stream", "slough", "bayou",
            "canal", "ditch", "drain", "channel", "the", "of", "and", "lake", "reservoir", "inlet",
            "outlet", "tributary", "wash", "arroyo", "kill", "spring", "springs"}
LOCAL_SPAN_M = 75.0
NAMED_EXTRA_M = 50.0            # an unnamed flowline this much nearer beats an unmatched named one
_ABBR = {"st": "saint", "ste": "sainte", "mt": "mount", "ft": "fort", "r": "river", "cr": "creek",
         "ck": "creek", "br": "branch", "trib": "tributary"}


def _words(text: str) -> set[str]:
    import re
    return {_ABBR.get(w, w) for w in re.findall(r"[a-z0-9']+", (text or "").lower())}


def name_score(gnis_name: str | None, text: str) -> int:
    """Number of distinctive words of an NHD name found in ``text`` (0 unless all are)."""
    core = _words(gnis_name or "") - _GENERIC
    return len(core) if core and core <= _words(text) else 0


def local_bearing(line: LineString, p: Point, span: float = LOCAL_SPAN_M) -> float:
    """Bearing of ``line``'s own direction around the point nearest ``p``."""
    s = line.project(p)
    p0 = line.interpolate(max(0.0, s - span))
    p1 = line.interpolate(min(line.length, s + span))
    return bearing_of(p1.x - p0.x, p1.y - p0.y)


def nhd_flow(features: list[dict], lat: float, lon: float, text: str = "") -> FlowInfo | None:
    """Flow direction from NHD flowlines (ArcGIS JSON features with ``paths`` in lon/lat).

    Only flowlines digitized with the flow are used. A river named in ``text`` (the camera's
    name and description) is preferred to a nearer unnamed ditch or tributary; otherwise the
    named river nearest the camera, unless an unnamed flowline is more than NAMED_EXTRA_M
    nearer (small creeks are often unnamed in NHD). The chosen river's segments
    are merged keeping their direction, so the bearing at the camera points downstream."""
    enu = LocalENU(lat, lon)
    p = Point(0.0, 0.0)
    segs = []
    for f in features:
        a = f.get("attributes", {})
        if a.get("flowdir") != NHD_WITH_DIGITIZED:
            continue
        for path in (f.get("geometry") or {}).get("paths", []):
            if len(path) >= 2:
                line = enu.line(path)
                segs.append((a.get("gnis_name") or "", line, line.distance(p)))
    if not segs:
        return None
    scores = {n: name_score(n, text) for n, _, _ in segs}
    best = max(scores.values())
    if best > 0:
        pool = [s for s in segs if scores[s[0]] == best]
        method = "nhd_hr_named"
    elif any(n for n, _, _ in segs) and (min(s[2] for s in segs if s[0])
                                         <= min(s[2] for s in segs) + NAMED_EXTRA_M):
        pool = [s for s in segs if s[0]]
        method = "nhd_hr_nearest_named"
    else:
        pool = segs
        method = "nhd_hr_nearest"
    name = min(pool, key=lambda s: s[2])[0]
    lines = [ln for n, ln, _ in pool if n == name]
    m = linemerge(lines, directed=True) if len(lines) > 1 else lines[0]
    if isinstance(m, MultiLineString):
        m = min(m.geoms, key=lambda g: g.distance(p))
    nearest = m.interpolate(m.project(p))
    nlon, nlat = enu.inv(nearest.x, nearest.y)
    return FlowInfo(
        downstream_bearing_deg=local_bearing(m, p),
        distance_to_river_m=float(nearest.distance(p)),
        bearing_to_river_deg=bearing_of(nearest.x, nearest.y),
        nearest_lonlat=(float(nlon), float(nlat)),
        method=f"{method}:{name}" if name else method,
    )


class NhdClient:
    """NHD high-resolution flowlines near a point (The National Map, no key)."""

    def __init__(self, settings: Settings, http: Http | None = None):
        self.http = http or Http()
        self.cache = JsonCache(settings.cache_dir)

    def flowlines(self, lat: float, lon: float, radius_m: float = NHD_RADIUS_M) -> list[dict]:
        params = {"geometry": f"{lon:.6f},{lat:.6f}", "geometryType": "esriGeometryPoint",
                  "inSR": 4326, "distance": radius_m, "units": "esriSRUnit_Meter",
                  "spatialRel": "esriSpatialRelIntersects", "outSR": 4326, "f": "json",
                  "outFields": "gnis_name,flowdir,ftype,fcode", "returnGeometry": "true"}
        key = f"nhd:{lat:.6f}:{lon:.6f}:{radius_m}"

        def fetch():
            d = self.http.get_json(NHD_FLOWLINE_QUERY, params=params)
            if isinstance(d, dict) and d.get("error"):
                raise RuntimeError(f"NHD query failed: {d['error']}")
            return d
        data = self.cache.get_or_fetch(key, fetch, max_age_s=180 * 86400)
        return data.get("features", []) if isinstance(data, dict) else []

    def flow_info(self, lat: float, lon: float, text: str = "") -> FlowInfo | None:
        return nhd_flow(self.flowlines(lat, lon), lat, lon, text)


def flow_info(cam, settings: Settings, http: Http | None = None, log=None) -> FlowInfo | None:
    """NLDI flow at the camera's gauge, else NHD high-resolution flowlines near the camera."""
    try:
        lat, lon = float(cam["lat"]), float(cam["lng"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if cam.get("nwisId"):
        try:
            fi = NldiClient(settings, http).flow_info(str(cam["nwisId"]), lat, lon)
            if fi is not None:
                return fi
        except Exception as e:  # noqa: BLE001
            if log:
                log.warning("%s: NLDI lookup failed: %s", cam.get("camId"), e)
    try:
        text = f"{cam.get('camName') or ''} {cam.get('camDesc') or ''}"
        return NhdClient(settings, http).flow_info(lat, lon, text)
    except Exception as e:  # noqa: BLE001
        if log:
            log.warning("%s: NHD flowline lookup failed: %s", cam.get("camId"), e)
        return None
