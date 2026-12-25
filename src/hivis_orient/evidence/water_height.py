"""Camera height above the ground where it is mounted, from the water seen in the image and
a lidar DEM.

Every cue used for orientation measures a direction, which does not change when the camera
moves up or down. Height needs a metric reference; here it is the shape of the channel in
the USGS 3DEP DEM (1 m lidar in most of the US, with water surfaces flattened).

Model
-----
The camera sits at (x0 + dx, y0 + dy, z_w + H): (x0, y0) is the NIMS location, z_w the
elevation of the water surface and H the height above it. Orientation and lens (yaw, pitch,
roll, f, k1) come from the orientation analysis; a small yaw correction ``dyaw`` is fitted
too. A pixel whose ray points below the horizon reaches the plane z = z_w at horizontal
distance H / tan(depression). It *sees water* when the DEM there is at or below z_w and no
terrain rises above the ray before that point. That predicts a water mask for any (dx, dy,
dyaw, z_w, H), which is compared with the segmented water mask by intersection over union
(IoU). The search is a grid: DEM profiles along the rays depend only on (dx, dy, dyaw), so
they are sampled once per horizontal pose and every (z_w, H) is evaluated on them in one
vectorised step.

The match is scored by the shoreline F-measure (predicted and segmented water edges within
``SHORE_TOL_FRAC`` of the width of each other) times the IoU, minus a soft prior on the
camera's distance from the NIMS position: the IoU alone is dominated by open water, which
many wrong poses match. Heights below ``H_MIN`` above the water are not considered.

The reported interval is the range of H whose profile score (pose and water level
re-optimised at each fixed H) is within ``SCORE_TOL`` of the maximum, widened by refitting
with the pitch moved by its standard error (pitch and H trade off directly: the depression of
the shoreline fixes H / distance).

The camera elevation z_w + H minus the DEM ground at the fitted position is the height above
the ground (the quantity of interest); its interval is taken over every profiled solution
within the tolerance, each with its own position. Where that position is over water in the
bare-earth DEM the camera is probably on a bridge, whose deck the DEM does not contain.

Limits: the DEM is bare earth (no bridges, buildings or trees), lidar water surfaces are
flattened at the level of the survey day, and the median image mixes the water levels of
the sampled days, so H is the height above a typical water level, good to the stage range.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from ..geometry.camera import Camera, az_el
from ..parallel import default_workers, pmap

log = logging.getLogger(__name__)

COARSE_WIDTH = 80                  # image width (px) for the grid search
FINE_WIDTH = 200                   # image width (px) for the refinement
N_CANDIDATES = 3                   # distinct coarse optima refined at fine resolution
NM_MAXFEV = 80
H_MIN = 1.5                        # lowest camera height above the water considered (m)
PROFILE_GRID = np.geomspace(H_MIN, 40.0, 20)   # heights profiled (m), plus some near the best
PROFILE_NEAR = np.array([0.85, 0.92, 1.08, 1.15])
JAGGED = 0.05                      # a profile point this far below both neighbours marks it irregular
DIP_TOL = 0.02                     # profile points this far below a neighbour are re-fitted from its pose
REFIT_PASSES = 3
HOPELESS_EVALS = 8                 # a profile search still HOPELESS_GAP below the best score after this many
HOPELESS_GAP = 0.2                 # evaluations is stopped: later ones gained at most 0.11 in 14 real fits,
                                   # and only scores within SCORE_TOL of the best count
WEAK_SHORE = 0.6                   # shoreline F x IoU (whole image) below this is a weak match, not "fitted"
YAW_EDGE = 0.2                     # deg: a yaw correction this close to its limit is flagged (the search's xatol)
BAND_FRAC = 0.12                   # fine-stage pixels within this fraction of the width of water
ZW_FINE = np.round(np.arange(-0.5, 0.51, 0.1), 2)
COARSE_TIE = 0.02                  # coarse poses this close to the best score count as alternatives
MIN_DEPRESSION_DEG = 0.3           # rays closer to the horizon reach no water within range
MAX_RANGE_M = 3000.0
H_GRID = np.concatenate([np.arange(H_MIN, 10.0, 0.5), np.arange(10.0, 41.0, 1.0)])
SHORE_TOL_FRAC = 0.01              # shoreline match tolerance, as a fraction of the image width
MIN_SHORE_PX = 25                  # segmented shoreline pixels needed (fine image)
PRIOR_SD_M = 25.0                  # soft prior on the camera's distance from the NIMS position
PRIOR_WEIGHT = 0.02                # score lost at one PRIOR_SD_M (x 1/2 r^2 / sd^2)
SCORE_TOL = 0.02                   # solutions within this of the best score are acceptable
ZW_OFFSETS = np.array([-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
GAUGE_GRID = np.linspace(-1.0, 1.0, 5)  # coarse water levels across the gauge tolerance
RAY_CHUNK = 512                    # rays scored together (one thread's unit of work; no effect on scores)
GAUGE_DIFF_NOTE = 0.5              # flag a gauge level this far from the lidar water surface (m)
ZW_RANGE = (-1.0, 1.5)             # water level allowed relative to the DEM's water surface (m)
RELIEF_RADIUS_M = 3.0              # ground relief around the camera: sensitivity to its position
OVER_WATER_TOL = 0.3               # ground this close to the DEM water level counts as water
UNDERGROUND_TOL = 0.5              # camera may not be further below the DEM ground at its position
MIN_ABOVE_GROUND = 1.0             # m: a camera fitted closer than this to the ground under it is implausible
MAX_INTERVAL_M = 5.0               # m: a height whose interval is wider than this is not "fitted"
MIN_WATER_FRAC = 0.05              # of the valid pixels below the horizon
MIN_IOU = 0.75
# lidar water: 3DEP replaces water by a flat (hydro-flattened) surface at the level of the
# flight. Those cells are water at any water level, so when a gauge puts the water below
# that surface, ray tracing uses them just below the lowest level searched (the ground under
# the camera still uses the DEM as published).
# Cells at or below the reference are water too (narrow channels are not flattened).
FLAT_SLOPE = 0.002                 # m per m: cells at most this steep to both neighbours are flat
FLAT_MIN_AREA_M2 = 300.0           # a flat patch at least this large is water
FLAT_ABOVE_REF_M = 1.0             # ... and at most this far above the water level reference
CARVE_MARGIN_M = 0.05
# yaw check: the shoreline score over the full circle (coarse), to catch orientation errors
YAW_SCAN_STEP = 10.0               # deg
YAW_SCAN_POS_STEP = 20.0           # m, camera offsets within the search radius
YAW_FLAG_MARGIN = 0.15             # yaw outside the orientation's window scoring this much more ("prefers_other")
# The yaw scan is a diagnostic only: in the pilot its preferred yaw was wrong wherever it was
# checked (a channel looks alike upstream and downstream, and from either bank).
# pitch: the height from a distant shoreline moves fast with the pitch
PITCH_SD_FLOOR = 0.5               # deg: smallest pitch uncertainty assumed (camera model, lens, DEM)
FAR_SHORE_REL = 0.3                # a 1 deg pitch change moving the height by more than this share,
FAR_SHORE_M_PER_DEG = 4.0          # or by more than this (a shoreline ~230 m away): the shorelines
                                   # in view are too far to constrain the height. The absolute test
                                   # matters because a wrong, large height has a small relative one.


@dataclass
class Terrain:
    """DEM tiers in one UTM frame, finest first, with the radius each is used out to."""
    dems: list                     # api.dem.Dem
    ranges: list[float]            # max horizontal distance (m) from the camera for each tier
    x0: float                      # nominal camera position (UTM)
    y0: float
    grid_bearing: float            # grid bearing of true north (deg)
    trace_dems: list | None = None  # tiers for ray tracing, lidar water carved (see carve_water)
    water_frac: list | None = None  # share of each tier carved as lidar water

    def sample(self, x: np.ndarray, y: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Elevation at (x, y) for ray tracing, taking each point from the finest tier whose
        range covers its distance ``s`` from the camera."""
        out = np.full(np.shape(x), np.nan, np.float32)
        lo = -np.inf
        for dem, r in zip(self.trace_dems or self.dems, self.ranges):
            sel = (s > lo) & (s <= r)
            if sel.any():
                out[sel] = dem.sample(x[sel], y[sel])
            lo = r
        return out


@dataclass
class Rays:
    """Fit pixels below the horizon: horizontal grid direction and tan(depression)."""
    idx: np.ndarray                # flat indices into the fit image
    az: np.ndarray                 # true azimuth (deg)
    tan_dep: np.ndarray            # tan(depression) > 0
    shape: tuple[int, int]         # (h, w) of the fit image




def fit_rays(cam: Camera, valid: np.ndarray) -> Rays:
    """Rays of the valid fit-image pixels that point at least MIN_DEPRESSION_DEG down."""
    h, w = valid.shape
    c = cam.scaled(w, h)
    vv, uu = np.mgrid[0:h, 0:w]
    d = c.pixel_rays(np.column_stack([uu.ravel(), vv.ravel()]).astype(float))
    az, el = az_el(d)
    ok = valid.ravel() & np.isfinite(el) & (el < -MIN_DEPRESSION_DEG)
    idx = np.flatnonzero(ok)
    return Rays(idx, az[idx], np.tan(np.radians(-el[idx])), (h, w))


def distances(step_frac: float) -> np.ndarray:
    """Sample distances along a ray, 0.5 m to MAX_RANGE_M, spaced by ``step_frac``."""
    n = int(np.ceil(np.log(MAX_RANGE_M / 0.5) / np.log1p(step_frac))) + 1
    return np.unique(np.round(np.geomspace(0.5, MAX_RANGE_M, n), 3))


S_FINE = distances(0.05)
S_COARSE = distances(0.08)


def ray_profiles(rays: Rays, terr: Terrain, dx: float, dy: float, dyaw: float,
                 steps: np.ndarray = S_FINE) -> np.ndarray:
    """DEM elevation (n_rays, n_steps) along each ray's ground track."""
    b = np.radians(rays.az + dyaw + terr.grid_bearing)
    s = steps[None, :]
    x = terr.x0 + dx + np.sin(b)[:, None] * s
    y = terr.y0 + dy + np.cos(b)[:, None] * s
    return terr.sample(x, y, np.broadcast_to(s, x.shape))


def predict_water(prof: np.ndarray, steps: np.ndarray, tan_dep: np.ndarray, zws, H) -> np.ndarray:
    """Predicted water flags (len(zws), len(H), n_rays) for water planes at elevations
    ``zws`` and camera heights ``H`` above them.

    A ray drops a_k = s_k tan(dep) by step k and reaches the plane where a_k = H. It sees
    water if the DEM there (interpolated between steps) is at or below the plane and no earlier step has terrain above
    the ray, i.e. DEM_k - z_w >= H - a_k. With M_k the running maximum of DEM_k + a_k, some
    step before the hit blocks the ray iff M at the last such step is >= z_w + H; M does not
    depend on z_w, so every plane is evaluated from one pass."""
    zws = np.atleast_1d(np.asarray(zws, float))
    H = np.atleast_1d(np.asarray(H, float))
    n_k = len(steps)
    rows = np.arange(prof.shape[0])[None, :]
    k_hit = np.searchsorted(steps, H[:, None] / tan_dep[None, :])          # (nH, n)
    in_range = k_hit < n_k
    # DEM at the exact point where the ray meets the plane, between steps k-1 and k
    k1 = np.minimum(k_hit, n_k - 1)
    k0 = np.maximum(k1 - 1, 0)
    s_hit = H[:, None] / tan_dep[None, :]
    span = steps[k1] - steps[k0]
    w = np.clip(np.where(span > 0, (s_hit - steps[k0]) / np.where(span > 0, span, 1.0), 1.0), 0.0, 1.0)
    at_hit = (1.0 - w) * prof[rows, k0] + w * prof[rows, k1]
    at_hit = np.where(np.isfinite(at_hit), at_hit, np.inf)                  # no DEM: not water
    reach = np.maximum.accumulate(np.where(np.isfinite(prof), prof + steps[None, :] * tan_dep[:, None],
                                           -np.inf), axis=1)
    reach_b = np.where(k_hit > 0, reach[rows, np.maximum(k_hit - 1, 0)], -np.inf)
    z = zws[:, None, None]
    return in_range[None] & (at_hit[None] <= z) & (reach_b[None] < z + H[None, :, None])


def _resize(m: np.ndarray, w: int, h: int, all_of: bool = False) -> np.ndarray:
    import cv2
    f = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    return f >= 0.999 if all_of else f > 0.5


def lidar_water(dem, zref: float) -> np.ndarray:
    """Cells of a DEM tier that were water when the lidar was flown: at or below the water
    level reference, or in large patches of (nearly) flat cells (hydro-flattened) no more
    than FLAT_ABOVE_REF_M above it."""
    from scipy.ndimage import binary_opening, label
    z = dem.z
    tol = FLAT_SLOPE * dem.res
    dx = np.abs(np.diff(z, axis=1))
    dy = np.abs(np.diff(z, axis=0))
    fx = np.zeros(z.shape, bool)
    fy = np.zeros(z.shape, bool)
    fx[:, :-1] |= dx <= tol
    fx[:, 1:] |= dx <= tol
    fy[:-1, :] |= dy <= tol
    fy[1:, :] |= dy <= tol
    flat = fx & fy & np.isfinite(z) & (z <= zref + FLAT_ABOVE_REF_M)
    flat = binary_opening(flat)                      # drop thin flat lines (road crowns, ridges)
    lab, n = label(flat)
    if n == 0:
        return np.isfinite(z) & (z <= zref)
    size = np.bincount(lab.ravel())
    keep = size >= max(20, FLAT_MIN_AREA_M2 / dem.res ** 2)
    keep[0] = False
    return keep[lab] | (np.isfinite(z) & (z <= zref))


def carve_water(terr: Terrain, zref: float, z_floor: float | None = None) -> Terrain:
    """The terrain with lidar water cells lowered to ``z_floor`` (default CARVE_MARGIN_M
    below ``zref``) for ray tracing: a water level down to ``z_floor`` (a gauge reading lower
    than on the day of the flight) then still sees the channel as water. Only as deep as
    needed: the shoreline falls between ray steps, interpolated towards the carved cells."""
    z_floor = zref - CARVE_MARGIN_M if z_floor is None else z_floor
    from dataclasses import replace as dc_replace
    trace, frac = [], []
    for dem in terr.dems:
        m = lidar_water(dem, zref)
        z = dem.z.copy()
        z[m] = np.minimum(z[m], z_floor)
        trace.append(dc_replace(dem, z=z))
        frac.append(float(m.mean()))
    return dc_replace(terr, trace_dems=trace, water_frac=frac)


def water_level_reference(terr: Terrain) -> float:
    """A first guess of the water surface elevation: the lowest elevation shared by many
    flat DEM cells near the camera (lidar flattens water), else a low percentile."""
    dem = terr.dems[0]
    z = dem.z
    cx = int((terr.x0 - dem.x0) / dem.res)
    cy = int((dem.y0 - terr.y0) / dem.res)
    r = int(200 / dem.res)
    win = z[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    flat = (np.diff(win, axis=0)[:, :-1] == 0) & (np.diff(win, axis=1)[:-1, :] == 0)
    vals = win[:-1, :-1][flat & np.isfinite(win[:-1, :-1])]
    if vals.size > 500:
        u, cnt = np.unique(np.round(vals, 2), return_counts=True)
        common = u[cnt > 300]
        if common.size:
            return float(common.min())     # water is the lowest flattened surface
    return float(np.nanpercentile(win, 2))


@dataclass
class HeightFit:
    available: bool
    note: str
    H: float = np.nan
    H_lo: float = np.nan
    H_hi: float = np.nan
    dx: float = np.nan
    dy: float = np.nan
    dyaw: float = np.nan
    z_w: float = np.nan
    z_w_ref: float = np.nan
    iou: float = np.nan
    ground_at_camera: float = np.nan
    A: float = np.nan                     # height above the DEM ground at the fitted position
    A_lo: float = np.nan
    A_hi: float = np.nan
    zc_lo: float = np.nan                 # camera elevation interval (DEM datum)
    zc_hi: float = np.nan
    ground_relief: float = np.nan         # ground range within RELIEF_RADIUS_M of the camera
    over_water: bool = False              # bare-earth ground under the camera is the water surface
    coarse_H_range: tuple = (np.nan, np.nan)
    flags: list = field(default_factory=list)
    profile_H: np.ndarray | None = None
    profile_iou: np.ndarray | None = None
    profile_A: np.ndarray | None = None   # height above ground of each profiled solution
    pitch_check: dict = field(default_factory=dict)
    pred_mask: np.ndarray | None = None   # fine fit image: predicted water at the best fit
    obs_mask: np.ndarray | None = None    # fine fit image: segmented water (valid rays only)
    valid_mask: np.ndarray | None = None
    score: float = np.nan                 # shoreline F-measure x IoU - position prior, at the best fit
    shore_f: float = np.nan               # shoreline F-measure at the best fit
    water_source: str = "lidar"           # what bounds the water level: "lidar" or "gauge"
    yaw_check: dict = field(default_factory=dict)
    pitch_sensitivity: float = np.nan     # m of height per degree of pitch, at the fitted pose
    z_w_gauge: float = np.nan             # gauge water level (DEM datum) and its tolerance
    z_w_gauge_tol: float = np.nan

    def to_dict(self) -> dict:
        def r(v, n=2):
            return None if v is None or not np.isfinite(v) else round(float(v), n)
        return {"available": self.available, "note": self.note,
                "height_above_ground_m": r(self.A), "height_above_ground_interval_m": [r(self.A_lo), r(self.A_hi)],
                "ground_relief_m": r(self.ground_relief), "over_water": bool(self.over_water),
                "height_above_water_m": r(self.H), "height_interval_m": [r(self.H_lo), r(self.H_hi)],
                "coarse_height_range_m": [r(v) for v in self.coarse_H_range],
                "water_surface_elev_m": r(self.z_w), "dem_water_level_m": r(self.z_w_ref),
                "camera_offset_m": [r(self.dx, 1), r(self.dy, 1)], "yaw_correction_deg": r(self.dyaw, 2),
                "iou": r(self.iou, 3), "shoreline_f": r(self.shore_f, 3), "score": r(self.score, 3),
                "water_level_source": self.water_source, "gauge_water_level_m": r(self.z_w_gauge),
                "gauge_water_tolerance_m": r(self.z_w_gauge_tol),
                "camera_elev_m": r(self.z_w + self.H), "camera_elev_interval_m": [r(self.zc_lo), r(self.zc_hi)],
                "ground_elev_at_camera_m": r(self.ground_at_camera),
                "pitch_check": self.pitch_check, "pitch_sensitivity_m_per_deg": r(self.pitch_sensitivity),
                "yaw_check": self.yaw_check, "flags": self.flags}


class _Hopeless(Exception):
    """Ends a search that cannot come near the best solution."""


class Solution(NamedTuple):
    """A camera pose with its water level and height above it, and how well it matches."""
    score: float
    pose: np.ndarray                      # dx, dy (m), dyaw (deg)
    zw: float
    H: float

    @property
    def elevation(self) -> float:
        """Camera elevation (DEM datum)."""
        return self.zw + self.H


def _boundary(m: np.ndarray, dom: np.ndarray) -> np.ndarray:
    """Pixels of masks ``m`` (..., h, w) on a water/non-water edge with a 4-neighbour, both
    inside the domain ``dom`` (h, w)."""
    b = np.zeros_like(m)
    vr = dom[:, 1:] & dom[:, :-1]
    d = (m[..., :, 1:] != m[..., :, :-1]) & vr
    b[..., :, 1:] |= d
    b[..., :, :-1] |= d
    vd = dom[1:, :] & dom[:-1, :]
    d = (m[..., 1:, :] != m[..., :-1, :]) & vd
    b[..., 1:, :] |= d
    b[..., :-1, :] |= d
    return b


class _Scorer:
    """How well the predicted water matches the segmented water at a pose.

    The score is the shoreline F-measure (predicted and segmented water edges within
    ``tol`` pixels of each other: precision and recall) times the IoU of the water, minus a
    soft prior on the camera's distance from the NIMS position; -1 where the camera would
    be underground. The IoU alone is dominated by open water, which many wrong poses match;
    the shorelines carry the information about height.

    A pixel that sees water at one water level also does at any higher one (the camera rises
    with the water), so :func:`predict_water` over all levels reduces to one number per height
    and pixel: the index of the lowest level (``zws`` ascending) at which it sees water. The
    masks, their edges and the counts below all follow from that index, exactly."""

    def __init__(self, rays: Rays, terr: Terrain, obs: np.ndarray, tol: int, steps: np.ndarray):
        import cv2
        self.rays, self.terr, self.obs, self.tol, self.steps = rays, terr, obs, int(tol), steps
        h, w = rays.shape
        dom = np.zeros(h * w, bool)
        dom[rays.idx] = True
        self.dom = dom.reshape(h, w)
        img = np.zeros(h * w, bool)
        img[rays.idx] = obs
        self.b_obs = _boundary(img.reshape(h, w), self.dom)
        self.n_shore = int(self.b_obs.sum())
        dist = cv2.distanceTransform((~self.b_obs).astype(np.uint8), cv2.DIST_L2, 3)
        self.near_obs = dist <= self.tol
        self.right = self.dom[:, 1:] & self.dom[:, :-1]      # pixel pairs inside the domain
        self.down = self.dom[1:, :] & self.dom[:-1, :]
        # the pixels within tol of each segmented shoreline pixel (h * w: outside the image)
        o = np.arange(-self.tol, self.tol + 1)
        y, x = np.nonzero(self.b_obs)
        yy = y[:, None] + np.repeat(o, len(o))[None, :]
        xx = x[:, None] + np.tile(o, len(o))[None, :]
        self.shore_nb = np.where((yy >= 0) & (yy < h) & (xx >= 0) & (xx < w), yy * w + xx, h * w)
        # rays of similar depression need similar numbers of steps
        order = np.argsort(-rays.tan_dep, kind="stable")
        self.chunks = [order[i:i + RAY_CHUNK] for i in range(0, len(order), RAY_CHUNK)]
        self._plan: tuple = (None, None)

    def _hits(self, Hs: np.ndarray) -> list:
        """Where each ray reaches the water plane, per chunk of rays. It depends on the heights
        only, which stay the same through a search over poses, so the last one is kept."""
        key, plan = self._plan
        if key == Hs.tobytes():
            return plan
        steps, n_k, plan = self.steps, len(self.steps), []
        for c in self.chunks:
            tan_dep = self.rays.tan_dep[c]
            s_hit = Hs[:, None] / tan_dep[None, :]
            k_hit = np.searchsorted(steps, s_hit)                               # (nH, n)
            k1 = np.minimum(k_hit, n_k - 1)
            k0 = np.maximum(k1 - 1, 0)
            span = steps[k1] - steps[k0]
            w = np.clip(np.where(span > 0, (s_hit - steps[k0]) / np.where(span > 0, span, 1.0), 1.0), 0.0, 1.0)
            n_s = int(k1.max()) + 1                 # steps past the farthest hit are never used
            row = np.arange(len(c))[None, :] * n_s
            sub = Rays(self.rays.idx[c], self.rays.az[c], tan_dep, self.rays.shape)
            plan.append((sub, steps[:n_s], steps[None, :n_s] * tan_dep[:, None], row + k0, row + k1, w,
                         row + np.maximum(k_hit - 1, 0), k_hit == 0, k_hit >= n_k))
        self._plan = (Hs.tobytes(), plan)
        return plan

    def lowest_level(self, pose, zws: np.ndarray, Hs: np.ndarray, workers: int = 1) -> np.ndarray:
        """Index of the lowest of the ascending ``zws`` at which each pixel sees water, (H, h * w);
        len(zws) where none does. ``predict_water(...)[z]`` is ``lowest_level(...) <= z``."""
        h, w = self.rays.shape
        out = np.full((len(Hs), h * w), len(zws), np.uint8 if len(zws) < 255 else np.int32)

        def one(part):
            sub, steps, drop, i0, i1, wt, i_block, at_start, beyond = part
            prof = ray_profiles(sub, self.terr, *pose, steps=steps)
            flat = prof.ravel()
            at_hit = (1.0 - wt) * flat[i0] + wt * flat[i1]
            at_hit[~np.isfinite(at_hit)] = np.inf                               # no DEM: not water
            reach = np.maximum.accumulate(np.where(np.isfinite(prof), prof + drop, -np.inf), axis=1)
            block = reach.ravel()[i_block]
            block[at_start] = -np.inf
            iz = np.searchsorted(zws, at_hit, side="left")                      # first z >= DEM
            for j, H in enumerate(Hs):                                          # first z + H > terrain
                np.maximum(iz[j], np.searchsorted(zws + H, block[j], side="right"), out=iz[j])
            iz[beyond] = len(zws)
            out[:, sub.idx] = iz

        pmap(one, self._hits(Hs), workers)
        return out

    def __call__(self, pose, zws, Hs, details: bool = False, workers: int = 1):
        zws = np.atleast_1d(np.asarray(zws, float))
        Hs = np.atleast_1d(np.asarray(Hs, float))
        if (np.diff(zws) < 0).any():
            raise ValueError("water levels must be ascending")
        (h, w), nz, nh = self.rays.shape, len(zws), len(Hs)
        iz = self.lowest_level(pose, zws, Hs, workers)                          # (H, h * w)

        def upto(v, at=None):
            """Per height, the number of ``v`` (at the flat positions ``at``) <= each z: (Z, H)."""
            j = np.repeat(np.arange(nh), v.shape[1]) if at is None else at // (h * w)
            n = np.bincount(j * (nz + 1) + v.ravel(), minlength=nh * (nz + 1))
            return n.reshape(nh, nz + 1)[:, :nz].cumsum(1).T

        on = iz[:, self.rays.idx]
        inter = upto(on[:, self.obs])
        union = upto(on) + int(self.obs.sum()) - inter
        iou_ = inter / np.maximum(union, 1)
        # a pixel is on an edge at the levels where it and its neighbours differ: from the
        # lowest index among them up to the highest
        img = iz.reshape(nh, h, w)
        lo, hi = img.copy(), img.copy()
        for a, b, ok in ((np.s_[:, :, 1:], np.s_[:, :, :-1], self.right), (np.s_[:, 1:], np.s_[:, :-1], self.down)):
            for p, q in ((a, b), (b, a)):
                np.minimum(lo[p], img[q], out=lo[p], where=ok)
                np.maximum(hi[p], img[q], out=hi[p], where=ok)
        lo, hi = lo.reshape(nh, h * w), hi.reshape(nh, h * w)
        edge = np.flatnonzero(lo < hi)
        el, eh = lo.ravel()[edge], hi.ravel()[edge]
        nb = upto(el, edge) - upto(eh, edge)
        near = self.near_obs.ravel()[edge % (h * w)]
        prec = (upto(el[near], edge[near]) - upto(eh[near], edge[near])) / np.maximum(nb, 1)
        pad = np.zeros((nh, 1), lo.dtype)                                       # outside: never an edge
        lo_s = np.concatenate([lo, pad], 1)[:, self.shore_nb]                   # (H, shore, near)
        hi_s = np.concatenate([hi, pad], 1)[:, self.shore_nb]
        hit = np.stack([((lo_s <= z) & (z < hi_s)).any(-1).sum(-1) for z in range(nz)])
        rec = hit / max(self.n_shore, 1)
        f = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
        r2 = (pose[0] ** 2 + pose[1] ** 2) / PRIOR_SD_M ** 2
        sc = f * iou_ - PRIOR_WEIGHT * 0.5 * r2
        g = float(self.terr.dems[0].sample(np.array([self.terr.x0 + pose[0]]),
                                           np.array([self.terr.y0 + pose[1]]))[0])
        if np.isfinite(g):
            sc = np.where(zws[:, None] + Hs[None, :] < g - UNDERGROUND_TOL, -1.0, sc)
        return (sc, iou_, f) if details else sc


class _Objective:
    """Best score over grids of water level and height at a pose, -1 outside the search: camera
    offsets up to ``bound`` (m) and yaw corrections up to ``yaw_bound`` (deg). Without the yaw
    limit a weak shoreline match can turn the camera far from its measured direction."""

    def __init__(self, scorer: _Scorer, bound: float, yaw_bound: float, workers: int | None = None):
        self.scorer, self.bounds = scorer, np.array([bound, bound, yaw_bound]) + 1e-9
        self.workers = workers or default_workers()
        self.n = 0

    def __call__(self, pose, zws, Hs) -> tuple[float, float, float]:
        if (np.abs(pose) > self.bounds).any():
            return -1.0, float(zws[0]), float(Hs[0])
        self.n += 1
        sc = self.scorer(tuple(pose), zws, Hs, workers=self.workers)
        iz, ih = np.unravel_index(int(np.argmax(sc)), sc.shape)
        return float(sc[iz, ih]), float(zws[iz]), float(Hs[ih])


def _nelder_mead(obj: _Objective, x0, scale, zws, Hs, maxfev: int = NM_MAXFEV,
                 give_up: float = -np.inf) -> Solution:
    """Maximise the score over (dx, dy, dyaw) by Nelder-Mead; the score is a staircase in
    the pose, which Nelder-Mead tolerates better than gradient or coordinate searches. A search that
    is still below ``give_up`` after HOPELESS_EVALS evaluations ends there."""
    from scipy.optimize import minimize
    x0 = np.asarray(x0, float)
    best = Solution(-np.inf, x0.copy(), float(np.atleast_1d(zws)[0]), float(np.atleast_1d(Hs)[0]))

    n = 0

    def f(p):
        nonlocal best, n
        sc, zw, H = obj(p, zws, Hs)
        if sc > best.score:
            best = Solution(sc, np.array(p, float), zw, H)
        n += 1
        if n == HOPELESS_EVALS and best.score < give_up:
            raise _Hopeless
        return -sc

    step = np.where(np.abs(x0 + scale) > obj.bounds, -1.0, 1.0) * scale      # start inside the search
    simplex = np.vstack([x0, x0 + np.diag(step)])
    try:
        minimize(f, x0, method="Nelder-Mead",
                 options={"initial_simplex": simplex, "xatol": 0.2, "fatol": 1e-4, "maxfev": maxfev})
    except _Hopeless:
        pass
    return best


def _yaw_scan(sc: "_Scorer", zws, yaw0: float, ysd: float, xy_radius: float,
              workers: int | None = None) -> dict:
    """Best coarse shoreline score at each yaw around the circle (camera offsets on a
    YAW_SCAN_POS_STEP grid), and whether a yaw outside the orientation's window (+-2 sd)
    beats every yaw inside it by YAW_FLAG_MARGIN."""
    grid = np.arange(-xy_radius, xy_radius + 1e-6, YAW_SCAN_POS_STEP)
    yaws = np.arange(0.0, 360.0, YAW_SCAN_STEP)
    offsets = [(dx, dy) for dx in grid for dy in grid]
    turns = [(y - yaw0 + 180.0) % 360.0 - 180.0 for y in yaws]
    sc._hits(H_GRID)                                          # shared by the threads
    peak = iter(pmap(lambda p: float(sc(p, zws, H_GRID).max()), [(*o, d) for d in turns for o in offsets],
                     workers))
    curve, where = [], []
    for _ in yaws:
        best = (-1.0, 0.0, 0.0)
        for dx, dy in offsets:
            v = next(peak)
            if v > best[0]:
                best = (v, float(dx), float(dy))
        curve.append(best[0])
        where.append(best[1:])
    curve = np.array(curve)
    win = max(2 * ysd, YAW_SCAN_STEP)
    inside = np.abs((yaws - yaw0 + 180.0) % 360.0 - 180.0) <= win
    i, j = int(np.argmax(curve)), int(np.argmax(np.where(inside, curve, -np.inf)))
    return {"yaw_deg": yaws.tolist(), "score": np.round(curve, 3).tolist(),
            "best_yaw_deg": float(yaws[i]), "best_score": round(float(curve[i]), 3),
            "best_offset_m": list(where[i]), "orientation_yaw_deg": round(float(yaw0) % 360, 1),
            "window_deg": round(float(win), 1), "window_best_score": round(float(curve[j]), 3),
            "prefers_other": bool(not inside[i] and curve[i] - curve[j] >= YAW_FLAG_MARGIN)}


# ------------------------------------------------------------------ the steps of the fit
class _View(NamedTuple):
    """The masks at one image width, for the pixels whose rays reach the water plane."""
    rays: Rays
    obs: np.ndarray                       # segmented water, per ray
    valid: np.ndarray                     # (h, w)

    def scorer(self, terr: Terrain, steps: np.ndarray) -> _Scorer:
        return _Scorer(self.rays, terr, self.obs, max(1, round(SHORE_TOL_FRAC * self.rays.shape[1])), steps)

    def image(self, values: np.ndarray) -> np.ndarray:
        """A (h, w) mask from one value per ray."""
        out = np.zeros(self.valid.size, bool)
        out[self.rays.idx] = values
        return out.reshape(self.valid.shape)


@dataclass
class _Problem:
    """What stays fixed during a fit: the camera model, the masks, the terrain and the search limits."""
    cam: Camera
    water: np.ndarray
    valid: np.ndarray
    terr: Terrain
    zref: float                           # water level of the lidar
    levels: np.ndarray                    # water levels of the grid search
    level_limits: tuple[float, float]
    yaw_sd: float
    pitch_sd: float
    xy_radius: float
    workers: int | None

    @property
    def xy_step(self) -> float:
        return self.xy_radius / 5

    @property
    def scale(self) -> tuple[float, float, float]:
        """First steps of the refinement in dx, dy, dyaw."""
        return self.xy_step / 2, self.xy_step / 2, max(0.25, self.yaw_sd / 2)

    def levels_near(self, z0: float) -> np.ndarray:
        return np.unique(np.clip(z0 + ZW_FINE, *self.level_limits))

    def ground(self, dx: float, dy: float) -> float:
        return float(self.terr.dems[0].sample(np.array([self.terr.x0 + dx]), np.array([self.terr.y0 + dy]))[0])


class _Coarse(NamedTuple):
    """The grid search: every score, and the best level and height of each pose, best first."""
    poses: np.ndarray                     # (P, 3)
    scores: np.ndarray                    # (P, levels, H_GRID)
    ranked: list[Solution]


def _view(cam: Camera, water: np.ndarray, valid: np.ndarray, width: int, band: np.ndarray | None = None) -> _View:
    """The masks at ``width``, limited to the pixels of ``band`` if given."""
    h = max(8, int(round(water.shape[0] * width / water.shape[1])))
    v = _resize(valid, width, h, all_of=True)
    rays = fit_rays(cam, v if band is None else v & band)
    return _View(rays, _resize(water, width, h).ravel()[rays.idx], v)


def _unusable(coarse: _View, fine: _View, terr: Terrain) -> str | None:
    """Why the view cannot give a height, or None."""
    if coarse.rays.idx.size < 50:
        return "too few image pixels below the horizon"
    if coarse.obs.mean() < MIN_WATER_FRAC:
        return f"too little water in view ({100 * coarse.obs.mean():.1f}% of the pixels below the horizon)"
    shore = fine.scorer(terr, S_FINE).n_shore
    if shore < MIN_SHORE_PX:
        return f"no shoreline in view ({shore} edge pixels between water and land)"
    return None


def _search(p: _Problem, scorer: _Scorer) -> _Coarse:
    """Step 1: scores on a grid of camera offsets and yaw corrections, each with every water
    level and height."""
    grid = np.arange(-p.xy_radius, p.xy_radius + 1e-6, p.xy_step)
    dyaws = np.linspace(-2 * p.yaw_sd, 2 * p.yaw_sd, int(min(9, 2 * np.ceil(p.yaw_sd) + 1)))
    poses = np.array([(dx, dy, dyaw) for dyaw in dyaws for dx in grid for dy in grid])
    scorer._hits(H_GRID)                                      # shared by the threads
    scores = np.stack(pmap(lambda q: scorer(tuple(q), p.levels, H_GRID), poses, p.workers))
    flat = scores.reshape(len(poses), -1)
    ranked = [Solution(float(f[k]), pose, float(p.levels[k // len(H_GRID)]), float(H_GRID[k % len(H_GRID)]))
              for f, pose, k in zip(flat, poses, flat.argmax(1))]
    ranked.sort(key=lambda s: (-s.score, np.hypot(s.pose[0], s.pose[1])))
    return _Coarse(poses, scores, ranked)


def _starts(ranked: list[Solution], yaw_sd: float) -> list[Solution]:
    """The best N_CANDIDATES coarse solutions that differ in height, water level or yaw."""
    out: list[Solution] = []
    for s in ranked:
        if len(out) == N_CANDIDATES:
            break
        if all(abs(s.H - u.H) > 0.15 * u.H + 0.3 or abs(s.zw - u.zw) > 0.4 or abs(s.pose[2] - u.pose[2]) > yaw_sd
               for u in out):
            out.append(s)
    return out


def _band(p: _Problem, coarse: _View, starts: list[Solution], shape: tuple[int, int]) -> np.ndarray:
    """The part of a ``shape`` image within BAND_FRAC of water, segmented or predicted by a start."""
    import cv2
    near = coarse.obs.copy()
    for s in starts:
        near |= predict_water(ray_profiles(coarse.rays, p.terr, *s.pose, steps=S_COARSE), S_COARSE,
                              coarse.rays.tan_dep, [s.zw], [s.H])[0, 0]
    h, w = shape
    k = 2 * int(BAND_FRAC * w) + 1
    return cv2.dilate(cv2.resize(coarse.image(near).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST),
                      np.ones((k, k), np.uint8)) > 0


def _refine(p: _Problem, obj: _Objective, starts: list[Solution]) -> list[Solution]:
    """Step 2: each start optimised over pose, water level and height; best first."""
    out = []
    for s in starts:
        Hs = np.unique(np.round(np.arange(max(H_MIN, s.H * 0.6), s.H * 1.6 + 0.5, max(0.05, s.H / 40)), 2))
        out.append(_nelder_mead(obj, s.pose, p.scale, p.levels_near(s.zw), Hs))
    return sorted(out, key=lambda s: -s.score)


def _profile(p: _Problem, obj: _Objective, coarse: _Coarse, best: Solution) -> tuple[list[Solution], Solution]:
    """Step 3: the best solution at each of a range of fixed heights, in order of height, and the
    best of all (included in them: it may come from a candidate between the heights). Searches far
    below the best are cut short, so low scores are approximate."""
    heights = np.unique(np.round(np.concatenate([PROFILE_GRID, best.H * PROFILE_NEAR]), 2))
    small = tuple(v / 2 for v in p.scale)
    found: dict[int, Solution] = {}
    seeded: set[tuple[int, int]] = set()     # (j, k): height j was started from neighbour k's pose

    def fit_at(j: int, pose, z0: float) -> Solution:
        return _nelder_mead(obj, pose, small, p.levels_near(z0), heights[j:j + 1], maxfev=NM_MAXFEV // 2,
                            give_up=best.score - HOPELESS_GAP)

    # Outwards from the best height. Each starts from the best of: the best coarse pose for that
    # height, the poses found for the neighbouring heights, and the best pose so far.
    for j in np.argsort(np.abs(heights - best.H)):
        at_h = coarse.scores[:, :, int(np.argmin(np.abs(H_GRID - heights[j])))]
        i, iz = np.unravel_index(int(np.argmax(at_h)), at_h.shape)
        cands = [(coarse.poses[i], float(p.levels[iz]))]
        for k in (j - 1, j + 1):
            if k in found:
                cands.append((found[k].pose, found[k].zw))
                seeded.add((j, k))
        cands.append((best.pose, best.zw))
        found[j] = fit_at(j, *max(cands, key=lambda c: obj(c[0], p.levels_near(c[1]), heights[j:j + 1])[0]))
        if found[j].score > best.score + 1e-9:
            best = found[j]
    # The outward sweep starts each height only from the neighbour nearer the best fit, so a
    # point the optimiser misses drags the points beyond it down too. Re-fit any point left
    # below a neighbour from that neighbour's pose: a dip from an optimiser miss is not a
    # property of the view.
    for _ in range(REFIT_PASSES):
        redo = [(j, k) for j in found for k in (j - 1, j + 1)
                if k in found and (j, k) not in seeded and found[k].score - found[j].score > DIP_TOL]
        if not redo:
            break
        for j, k in redo:
            seeded.add((j, k))
            r = fit_at(j, found[k].pose, found[k].zw)
            if r.score > found[j].score + 1e-9:
                found[j] = r
                seeded.difference_update({(j - 1, j), (j + 1, j)})   # its neighbours may gain from it
                if r.score > best.score + 1e-9:
                    best = r
    return sorted([*found.values(), best], key=lambda s: s.H), best


def _pitch_check(p: _Problem, best: Solution) -> dict[str, float]:
    """The height (only) refitted with the pitch moved by -+``pitch_sd``."""
    Hs = np.unique(np.round(np.arange(max(H_MIN, best.H * 0.5), best.H * 1.8, max(0.05, best.H / 100)), 2))
    out = {}
    for d in (-p.pitch_sd, p.pitch_sd):
        view = _view(replace(p.cam, pitch=p.cam.pitch + d), p.water, p.valid, FINE_WIDTH)
        sc = view.scorer(p.terr, S_FINE)(tuple(best.pose), p.levels_near(best.zw), Hs).max(0)
        out[f"{d:+.2f}"] = float(Hs[int(np.argmax(sc))])
    return out


def _span(values) -> tuple[float, float]:
    """(lowest, highest) of the finite values; NaN where there are none."""
    v = [float(x) for x in values if np.isfinite(x)]
    return (min(v), max(v)) if v else (np.nan, np.nan)


def _labels(fit: HeightFit, xy_radius: float, yaw_sd: float, rivals: list[Solution]) -> tuple[str, list[str]]:
    """Step 4: the note (what the height is good for; only "fitted" is meant for use) and the flags of
    a finished fit. ``rivals`` are different solutions that match about as well."""
    H, A, iou, zref = fit.H, fit.A, fit.iou, fit.z_w_ref
    prof_H, prof = fit.profile_H, fit.profile_iou
    match = fit.shore_f * iou
    at_edge = max(abs(fit.dx), abs(fit.dy)) >= xy_radius - 1e-6
    fits_lowest, fits_highest = prof[0] >= fit.score - SCORE_TOL, prof[-1] >= fit.score - SCORE_TOL
    # irregular: a point still well below both neighbours after the re-fits (a steep but smooth
    # peak, or a second mode, is not irregular)
    irregular = bool((np.minimum(prof[:-2], prof[2:]) - prof[1:-1] > JAGGED).any())
    low = A < MIN_ABOVE_GROUND                            # False without DEM ground (A is NaN)
    sens = fit.pitch_sensitivity
    far = H > 0 and (sens / H > FAR_SHORE_REL or sens > FAR_SHORE_M_PER_DEG)
    weak = match < WEAK_SHORE
    lo, hi = (fit.A_lo, fit.A_hi) if np.isfinite(A) else (fit.H_lo, fit.H_hi)     # H without DEM ground
    wide = hi - lo > MAX_INTERVAL_M                       # False without an interval (NaN)

    flags = []
    if at_edge:
        flags.append(f"camera offset at the edge of the search ({xy_radius:g} m)")
    if yaw_sd > 0.5 and abs(fit.dyaw) >= 2 * yaw_sd - YAW_EDGE:
        flags.append("yaw correction at the edge of the search")
    if H >= H_GRID.max() - 1:
        flags.append("height at the top of the search range")
    if fits_lowest and fits_highest:
        flags.append(f"height not constrained by this view: heights {prof_H[0]:g}-{prof_H[-1]:g} m fit "
                     f"within {SCORE_TOL} of the best score (e.g. no near shoreline in view)")
    elif fits_lowest:
        flags.append(f"only an upper bound: heights down to {prof_H[0]:g} m (the lowest profiled) fit as well")
    elif fits_highest:
        flags.append(f"only a lower bound: heights up to {prof_H[-1]:g} m (the highest profiled) fit as well")
    if wide:
        flags.append(f"wide interval: heights {lo:.1f}-{hi:.1f} m fit about as well "
                     f"(more than {MAX_INTERVAL_M:g} m apart)")
    if irregular:
        flags.append("irregular height profile (the fit is not well behaved; interval unreliable)")
    if rivals:
        flags.append("another pose fits as well: " + "; ".join(
            f"H {r.H:.1f} m at offset ({r.pose[0]:.0f}, {r.pose[1]:.0f}) m, water {r.zw - zref:+.2f} m "
            f"(score {r.score:.3f})" for r in rivals))
    if A < -0.5:
        flags.append(f"camera {-A:.1f} m below the DEM ground at its position")
    elif low:
        flags.append(f"camera only {A:.1f} m above the DEM ground at its position (implausible below "
                     f"{MIN_ABOVE_GROUND:g} m: the position, water level or orientation is probably off)")
    if fit.over_water:
        flags.append("the fitted position is over water in the bare-earth DEM (bridge or pier mount?): "
                     "the height above ground is the height above the water or channel below, "
                     "not above the mounting structure")
    if fit.ground_relief > 2.0:
        flags.append(f"steep ground at the camera: the ground varies {fit.ground_relief:.1f} m within "
                     f"{RELIEF_RADIUS_M:g} m, so position errors change the height above ground")
    if abs(fit.z_w_gauge - zref) > GAUGE_DIFF_NOTE:       # False without a gauge (NaN)
        flags.append(f"gauge water level {fit.z_w_gauge - zref:+.2f} m from the lidar's flattened water surface")
    if far:
        flags.append(f"far shoreline only: a 1 deg pitch error moves the height by {sens:.1f} m "
                     f"({100 * sens / H:.0f}%); the height is not constrained by this view")
    if iou < MIN_IOU:
        flags.append(f"poor match (IoU {iou:.2f})")
    elif weak:
        flags.append(f"weak shoreline match (shoreline F x IoU {match:.2f} over the whole image)")

    # the most serious problem names the fit
    for problem, note in ((iou < MIN_IOU, "poor match; height not reliable"),
                          (at_edge, "unreliable (camera offset at the edge of the search)"),
                          (far, "far shoreline only; height not constrained"),
                          (weak, "weak shoreline match; height not reliable"),
                          (low, "too close to the ground; height not reliable"),
                          (fits_lowest and fits_highest, "not constrained"),
                          (fits_lowest, "upper bound only"),
                          (fits_highest, "lower bound only"),
                          (wide, "wide interval; height not reliable"),
                          (irregular, "fitted (irregular profile)")):
        if problem:
            return note, flags
    return "fitted", flags


def fit_height(cam: Camera, water: np.ndarray, valid: np.ndarray, terr: Terrain,
               yaw_sd: float = 1.0, pitch_sd: float = 0.3, xy_radius: float = 40.0,
               water_level: tuple[float, float] | None = None, yaw_check: bool = False,
               workers: int | None = None) -> HeightFit:
    """Fit the camera height above the water from image masks of any resolution.

    1. :func:`_search`: grid search of camera offset and yaw correction on a COARSE_WIDTH image, with grids
       of water level and height at every pose.
    2. :func:`_refine`: Nelder-Mead from the N_CANDIDATES best coarse poses that differ in height, water
       level or yaw, on a FINE_WIDTH image. The yaw correction stays within the +-2 ``yaw_sd``
       of the grid search.
    3. :func:`_profile`: the height fixed at values from 0.5 to 40 m (and near the best), the pose
       and water level re-optimised for each. The interval is the range of heights whose profile
       score is within SCORE_TOL of the best, widened by the effect of the pitch error (:func:`_pitch_check`).
    4. :func:`_labels`: the note and the flags, from the finished fit alone.

    The water level is searched within ZW_RANGE of the lidar's flattened water surface, or,
    given ``water_level`` (level, tolerance) from a gauge at the frame times in the DEM's
    datum, within the tolerance of that level. Height above water trades off against the
    water level, so a gauge level removes most of that freedom.

    With ``yaw_check`` the shoreline score is also scanned over the full circle of yaw
    (:func:`_yaw_scan`) and reported as a diagnostic; it neither flags nor changes the fit.
    ``workers`` threads are used (default :func:`default_workers`); they do not change the result.

    The pitch uncertainty is at least PITCH_SD_FLOOR. Where a 1 deg pitch change moves the
    height by more than FAR_SHORE_REL of it or by more than FAR_SHORE_M_PER_DEG, the
    shorelines in view are too far away to constrain the height, and the note says so. It also
    says so where the shoreline match is weak (below WEAK_SHORE): many poses then score about
    the same, and the reported interval is too narrow. The same goes for a camera fitted less than
    MIN_ABOVE_GROUND above the ground under it, and for an interval wider than MAX_INTERVAL_M. Only a
    "fitted" height is meant for use."""
    pitch_sd = max(float(pitch_sd), PITCH_SD_FLOOR)
    yaw_sd = float(np.clip(yaw_sd, 0.5, 15.0))
    small, whole = (_view(cam, water, valid, w) for w in (COARSE_WIDTH, FINE_WIDTH))
    reason = _unusable(small, whole, terr)
    if reason:
        return HeightFit(False, reason)

    zref = water_level_reference(terr)
    if water_level is not None:
        zg, ztol = float(water_level[0]), float(water_level[1])
        levels, limits = zg + ztol * GAUGE_GRID, (zg - ztol, zg + ztol)
        if limits[0] < zref:        # below the lidar's water: its channel is still water
            terr = carve_water(terr, zref, limits[0] - CARVE_MARGIN_M)
    else:
        # without a gauge a level below the lidar's surface cannot be told from the image
        zg = ztol = np.nan
        levels, limits = zref + ZW_OFFSETS, (zref + ZW_RANGE[0], zref + ZW_RANGE[1])
    p = _Problem(cam, water, valid, terr, zref, levels, limits, yaw_sd, pitch_sd, xy_radius, workers)

    scorer = small.scorer(terr, S_COARSE)
    coarse = _search(p, scorer)
    yaw_scan = _yaw_scan(scorer, levels, cam.yaw, yaw_sd, xy_radius, workers) if yaw_check else {}
    starts = _starts(coarse.ranked, yaw_sd)
    # refined in a band around the water, where the shorelines are
    near_water = _view(cam, water, valid, FINE_WIDTH, _band(p, small, starts, whole.valid.shape))
    obj = _Objective(near_water.scorer(terr, S_FINE), xy_radius + p.xy_step, 2 * yaw_sd, workers)
    refined = _refine(p, obj, starts)
    profile, best = _profile(p, obj, coarse, refined[0])
    pitch_check = _pitch_check(p, best)
    log.info("height fit: %d coarse poses, %d fine evaluations", len(coarse.poses), obj.n)

    # intervals: every solution that matches about as well, and the heights at the moved pitch
    # (at a fixed pose the pitch moves the camera elevation, hence A, by the same amount as H)
    rivals = [r for r in refined if r.score >= best.score - SCORE_TOL and abs(r.H - best.H) > 0.15 * best.H]
    as_good = [s for s in profile if s.score >= best.score - SCORE_TOL] + rivals
    as_good += [best._replace(H=h) for h in pitch_check.values()]
    H_lo, H_hi = _span(s.H for s in as_good)
    zc_lo, zc_hi = _span(s.elevation for s in as_good)
    A_lo, A_hi = _span(s.elevation - p.ground(*s.pose[:2]) for s in as_good)

    # the match over the whole image, and the ground at the camera
    dx, dy, dyaw = (float(v) for v in best.pose)
    _, iou, shore_f = whole.scorer(terr, S_FINE)((dx, dy, dyaw), [best.zw], [best.H], details=True)
    seen = predict_water(ray_profiles(whole.rays, terr, dx, dy, dyaw), S_FINE, whole.rays.tan_dep,
                         [best.zw], [best.H])[0, 0]
    ground = p.ground(dx, dy)
    ring = [p.ground(dx + RELIEF_RADIUS_M * np.sin(t), dy + RELIEF_RADIUS_M * np.cos(t))
            for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)] + [ground]
    near_best = [s.H for s in coarse.ranked if s.score >= coarse.ranked[0].score - COARSE_TIE]

    fit = HeightFit(
        True, "", H=best.H, H_lo=H_lo, H_hi=H_hi, dx=dx, dy=dy, dyaw=dyaw, z_w=best.zw, z_w_ref=zref,
        iou=float(iou[0, 0]), shore_f=float(shore_f[0, 0]), score=best.score,
        ground_at_camera=ground, A=best.elevation - ground, A_lo=A_lo, A_hi=A_hi, zc_lo=zc_lo, zc_hi=zc_hi,
        ground_relief=float(np.nanmax(ring) - np.nanmin(ring)),
        over_water=bool(np.isfinite(ground) and ground <= zref + OVER_WATER_TOL),
        coarse_H_range=(min(near_best), max(near_best)),
        profile_H=np.array([s.H for s in profile]), profile_iou=np.array([s.score for s in profile]),
        profile_A=np.array([s.elevation - p.ground(*s.pose[:2]) for s in profile]),
        pitch_check=pitch_check, yaw_check=yaw_scan,
        pitch_sensitivity=abs(pitch_check[f"{pitch_sd:+.2f}"] - pitch_check[f"{-pitch_sd:+.2f}"]) / (2 * pitch_sd),
        pred_mask=whole.image(seen), obs_mask=whole.image(whole.obs), valid_mask=whole.valid,
        water_source="lidar" if water_level is None else "gauge", z_w_gauge=zg, z_w_gauge_tol=ztol)
    fit.note, fit.flags = _labels(fit, xy_radius, yaw_sd, rivals)
    return fit
