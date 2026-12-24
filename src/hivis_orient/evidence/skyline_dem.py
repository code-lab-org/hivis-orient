"""E7 - terrain skyline matching against USGS 3DEP.

The horizon seen from the camera is rendered from a 3DEP DEM (elevation angle vs true
azimuth). The image skyline is taken from the sky mask: in each column, the lower edge of
the sky region that starts at the top of the frame. Each skyline pixel becomes a ray
(azimuth relative to the optical axis, elevation) through the camera model; yaw only adds
a constant to the azimuth, so the match is a 1-D circular search.

Likelihood per skyline column, residual r = image elevation - DEM horizon elevation:

* r ~ 0   terrain forms the skyline (Gaussian, sd ``SIGMA_DEG``);
* r > 0   trees, buildings or bridges above the bare-earth horizon: flat in r (uniform
          up to ``OBSTRUCT_SPAN_DEG``), so how far an obstruction rises above the terrain
          carries no yaw information and cannot pull the fit sideways;
* r < 0   the DEM horizon would poke into the sky: penalised, bounded by a small outlier
          floor for segmentation errors.

Pitch is profiled as a constant elevation offset (prior from E6 or the sun calibration);
roll, HFOV and lens distortion are marginalised over a few prior samples. Columns are
strongly correlated, and DEM, camera-position and segmentation errors leave a residual
floor of ~0.3-0.5 deg that is correlated over several degrees, so the summed
log-likelihood is tempered to ~1 independent column per 5 deg of skyline. A skyline that
several distant yaws fit about equally well (``MIN_PEAK_MARGIN``) is reported but not
used: this is common where the terrain horizon has similar bumps in many directions. Terrain closer than ``dem_min_dist_m`` is ignored because NIMS
coordinates can be tens of metres off (sometimes they are the gauge's).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from ..geometry.camera import Camera, az_el
from ..geometry.circular import angdiff, wrap180
from ..geometry.horizon import Horizon, horizon_profile
from .base import Context, Evidence, GeometryPrior, gaussian_samples

log = logging.getLogger(__name__)

NAME = "E7_skyline_dem"
SIGMA_DEG = 0.5            # skyline/DEM agreement where terrain forms the skyline
P_OBSTRUCT = 0.4           # prior share of columns whose skyline is above the terrain
OBSTRUCT_SPAN_DEG = 25.0   # obstructions rise anywhere up to this far above the terrain horizon
P_OUTLIER, OUTLIER_SPAN = 0.03, 40.0
DEG_PER_EFFECTIVE_COLUMN = 5.0
MIN_PEAK_MARGIN = 3.0      # nats: best yaw vs best yaw > 15 deg away, to use the module at all
FIT_OK_MARGIN = 6.0        # nats: for the "terrain skyline matched" verdict
MAX_COLUMNS = 120
MIN_COLUMNS = 30
MIN_RELIEF_DEG = 1.0       # terrain horizon flatter than this (in any view-wide window) carries no yaw
USE_RELIEF_DEG = 2.0       # relief within the fitted view needed to use the match: several times the
                           # 0.3-0.5 deg residual floor, so tree lines over low bluffs do not count
K1_UNCALIBRATED = (0.0, -0.18)   # first-order barrel term typical of HIVIS lenses; division-model sun
                                 # calibrations of the widest pilot lenses reach -0.4 .. -0.5
# Lens-model check. On a smooth, low-relief skyline (a broad bluff) the match can slide along
# the feature to absorb a small error in the scale of the image (HFOV, distortion): the pilot's
# Fremont skyline moved 21 deg when the calibrated HFOV changed by 4.5 deg, with a confident-
# looking peak either way. The match is repeated with the HFOV off by +-LENS_CHECK_HFOV_DEG; it
# is robust only if the yaw stays within LENS_SHIFT_MAX_DEG and the peak margin stays at
# FIT_OK_MARGIN or more. Otherwise E7 is kept as a coarse cue with a SENSITIVE_SD_DEG systematic
# error instead of the posterior's default 3 deg.
LENS_CHECK_HFOV_DEG = 5.0
LENS_SHIFT_MAX_DEG = 5.0
SENSITIVE_SD_DEG = 15.0


@dataclass
class SkyGeom(GeometryPrior):
    """Camera geometry for the match: a prior, or the sun/glint calibration when accepted."""
    k1: tuple = (0.0,)           # lens distortion values to marginalise over
    calibrated: bool = False


# --------------------------------------------------------------------------- skyline
def extract_skyline(sky: np.ndarray, overlay: np.ndarray | None = None, min_sky: int = 3
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(u, v) of the sky's lower edge in each column whose sky region starts at the top.

    Overlay pixels (burned-in text/logo) are passed through but may not form the edge.
    ``u`` is the column centre, ``v`` the boundary between the last sky row and the first
    non-sky row (continuous pixel coordinates).
    """
    h, w = sky.shape
    ov = np.zeros_like(sky) if overlay is None else overlay.astype(bool)
    passable = sky.astype(bool) | ov
    blocked = ~passable
    first = np.where(blocked.any(axis=0), blocked.argmax(axis=0), h)
    us, vs = [], []
    for u in range(w):
        vb = first[u]
        if vb == 0 or vb >= h - 2:
            continue
        if ov[vb - 1, u] or sky[:vb, u].sum() < min_sky:
            continue
        us.append(u + 0.5)
        vs.append(float(vb))
    return np.asarray(us), np.asarray(vs)


# --------------------------------------------------------------------------- likelihood
LL_FLOOR = float(np.log(P_OUTLIER / OUTLIER_SPAN))


def column_ll(r: np.ndarray, sigma: float = SIGMA_DEG) -> np.ndarray:
    """Per-column log-likelihood of residual ``r`` (deg).

    NaN residuals (a column the lens model cannot map to a ray for this geometry) score
    the outlier floor, the minimum for any residual.
    """
    g = (1 - P_OBSTRUCT - P_OUTLIER) * np.exp(-0.5 * (r / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    with np.errstate(over="ignore"):
        o = (P_OBSTRUCT / OBSTRUCT_SPAN_DEG) / (1.0 + np.exp(-1.7 * r / sigma)) \
            / (1.0 + np.exp(1.7 * (r - OBSTRUCT_SPAN_DEG) / sigma))
    ll = np.log(g + o + P_OUTLIER / OUTLIER_SPAN)
    return np.where(np.isnan(ll), LL_FLOOR, ll)


# column_ll tabulated for match_skyline, which needs it for ~10^8 residuals. Rounding to the
# table step changes a residual by at most 0.005 deg (1% of SIGMA_DEG).
LL_STEP_DEG = 0.005
_LL_MAX_R, _LL_MAX_DELTA = 180.0, 15.0     # largest |residual| kept, largest pitch offset (_configs)
_LL_ZERO = round((_LL_MAX_R + _LL_MAX_DELTA) / LL_STEP_DEG) + 1      # table index of r = 0
_LL_TABLE = column_ll(np.arange(-_LL_ZERO, _LL_ZERO + 1) * LL_STEP_DEG)


def offset_ll(r: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """``column_ll(r + delta)`` summed over the last axis (columns), for each pitch offset.

    ``r`` is (yaw, col), the result (delta, yaw). An offset only shifts the table index, so
    the residuals are converted to indices once.
    """
    ok = ~np.isnan(r)
    # beyond +-180 deg the likelihood is at its floor: clipping only bounds the index
    i = np.rint(np.clip(np.where(ok, r, 0.0), -_LL_MAX_R, _LL_MAX_R) / LL_STEP_DEG).astype(np.int32) + _LL_ZERO
    shifts = np.rint(np.asarray(deltas) / LL_STEP_DEG).astype(np.int32)
    return np.stack([np.where(ok, _LL_TABLE[i + s], LL_FLOOR).sum(axis=1) for s in shifts])


def _configs(g: SkyGeom):
    if g.calibrated:
        rolls = gaussian_samples(g.roll, g.roll_sd, 3 if g.roll_sd > 0.3 else 1)
        hfovs = gaussian_samples(g.hfov, g.hfov_sd, 3 if g.hfov_sd > 0.5 else 1, 20, 150)
        psd = max(g.pitch_sd, 0.3)
    else:
        rolls = gaussian_samples(g.roll, max(g.roll_sd, 1.0), 5)
        hfovs = gaussian_samples(g.hfov, max(g.hfov_sd, 15.0), 7, 25, 130)
        psd = max(g.pitch_sd, 5.0)   # single-image pitch can be badly off on these scenes
    k1s = np.asarray(g.k1, float)
    lk = np.full(len(k1s), -np.log(len(k1s)))
    out = []
    for r, lr in zip(*rolls):
        for hf, lh in zip(*hfovs):
            for k1, l1 in zip(k1s, lk):
                out.append((float(r), float(hf), float(k1), float(lr + lh + l1)))
    half = min(2.5 * psd, _LL_MAX_DELTA)
    step = 0.25 if half <= 3 else 0.5
    deltas = np.arange(-half, half + 1e-9, step)
    return out, deltas, -0.5 * (deltas / psd) ** 2


@dataclass
class SkylineMatch:
    ll_yaw: np.ndarray
    yaw: float
    pitch: float
    roll: float
    hfov: float
    k1: float
    residual: np.ndarray        # per used column at the best fit (deg)
    az: np.ndarray              # true azimuth of each used column at the best fit
    el: np.ndarray              # elevation of each used column at the best fit
    n_columns: int
    n_eff: float
    matched_frac: float
    obstructed_frac: float
    violated_frac: float
    relief_in_view: float
    peak_margin: float
    lens_shift: float = float("nan")      # largest yaw change with the HFOV off by +-LENS_CHECK_HFOV_DEG
    lens_margin: float = float("nan")     # smallest peak margin over those perturbed matches

    @property
    def lens_robust(self) -> bool:
        """False when the lens check ran and failed; True when it passed or did not run."""
        if not np.isfinite(self.lens_shift):
            return True
        return self.lens_shift <= LENS_SHIFT_MAX_DEG and self.lens_margin >= FIT_OK_MARGIN

    @property
    def fit_ok(self) -> bool:
        return (self.matched_frac >= 0.5 and self.violated_frac <= 0.1 and self.n_columns >= 40
                and self.relief_in_view >= USE_RELIEF_DEG and self.peak_margin >= FIT_OK_MARGIN
                and self.lens_robust)

    def params(self) -> dict:
        return {"skyline_yaw_deg": round(self.yaw, 2), "skyline_pitch_deg": round(self.pitch, 2),
                "skyline_roll_deg": round(self.roll, 2), "skyline_hfov_deg": round(self.hfov, 1),
                "skyline_k1": self.k1, "n_columns": self.n_columns, "n_eff": round(self.n_eff, 1),
                "matched_frac": round(self.matched_frac, 2), "obstructed_frac": round(self.obstructed_frac, 2),
                "violated_frac": round(self.violated_frac, 2), "relief_in_view_deg": round(self.relief_in_view, 2),
                "peak_margin_nats": round(self.peak_margin, 1),
                "lens_shift_deg": None if not np.isfinite(self.lens_shift) else round(self.lens_shift, 1),
                "lens_margin_nats": None if not np.isfinite(self.lens_margin) else round(self.lens_margin, 1),
                "fit_ok": self.fit_ok}


def match_skyline(u: np.ndarray, v: np.ndarray, width: int, height: int, horizon: Horizon,
                  geom: SkyGeom, grid: np.ndarray) -> SkylineMatch:
    """Yaw log-likelihood on ``grid`` and the best joint fit."""
    if len(u) > MAX_COLUMNS:
        keep = np.unique(np.linspace(0, len(u) - 1, MAX_COLUMNS).round().astype(int))
        u, v = u[keep], v[keep]
    uv = np.column_stack([u, v])
    hz = Horizon(horizon.az, np.nan_to_num(horizon.el, nan=0.0), horizon.dist, horizon.step)
    configs, deltas, lw_d = _configs(geom)

    # temper by the angular extent of the skyline (nominal geometry)
    cam0 = Camera.from_hfov(0.0, geom.pitch, geom.roll, geom.hfov, width, height, geom.k1[0])
    az0, _ = az_el(cam0.pixel_rays(uv))
    rel0 = wrap180(az0)
    span = float(np.nanmax(rel0) - np.nanmin(rel0)) if np.isfinite(rel0).any() else 0.0
    n = len(u)
    n_eff = float(np.clip(span / DEG_PER_EFFECTIVE_COLUMN, 5, n))
    w = n_eff / n

    total = np.full(len(grid), -np.inf)
    best = (-np.inf, None)
    for roll, hfov, k1, lw_c in configs:
        cam = Camera.from_hfov(0.0, geom.pitch, roll, hfov, width, height, k1)
        az_rel, el = az_el(cam.pixel_rays(uv))
        hy = hz.at(az_rel[None, :] + grid[:, None])                         # (yaw, col)
        ll = w * offset_ll(el[None, :] - hy, deltas)                        # (delta, yaw)
        ll += lw_d[:, None] + lw_c
        total = np.logaddexp(total, logsumexp(ll, axis=0))
        i, j = np.unravel_index(int(np.argmax(ll)), ll.shape)
        if ll[i, j] > best[0]:
            best = (ll[i, j], (roll, hfov, k1, float(deltas[i]), float(grid[j]), az_rel, el))

    roll, hfov, k1, delta, yaw0, az_rel, el = best[1]
    # sub-grid yaw refinement for the best configuration
    fine = yaw0 + np.arange(-1.5, 1.51, 0.1)
    r_f = el[None, :] + delta - hz.at(az_rel[None, :] + fine[:, None])
    yaw = float(fine[int(np.argmax(column_ll(r_f).sum(axis=1)))]) % 360.0
    r = el + delta - hz.at(az_rel + yaw)
    az_true = (az_rel + yaw) % 360.0

    rel_ok = az_rel[np.isfinite(az_rel)]
    lo, hi = (yaw + wrap180(rel_ok).min(), yaw + wrap180(rel_ok).max()) if rel_ok.size else (yaw, yaw)
    view = hz.at(np.arange(lo, hi + horizon.step, horizon.step))
    relief = float(np.nanmax(view) - np.nanmin(view)) if np.isfinite(view).any() else 0.0
    llz = total - total.max()
    far = angdiff(grid, grid[int(np.argmax(total))]) > 15
    margin = float(-llz[far].max()) if far.any() else 0.0
    return SkylineMatch(
        ll_yaw=total, yaw=yaw, pitch=geom.pitch + delta, roll=roll, hfov=hfov, k1=k1,
        residual=r, az=az_true, el=el + delta, n_columns=n, n_eff=n_eff,
        matched_frac=float(np.mean(np.abs(r) < 2 * SIGMA_DEG)),
        obstructed_frac=float(np.mean(r >= 2 * SIGMA_DEG)),
        violated_frac=float(np.mean(r <= -2 * SIGMA_DEG)),
        relief_in_view=relief, peak_margin=margin)


def check_lens(sm: SkylineMatch, u: np.ndarray, v: np.ndarray, width: int, height: int,
               horizon: Horizon, geom: SkyGeom, grid: np.ndarray) -> SkylineMatch:
    """Repeat the match with the HFOV off by +-LENS_CHECK_HFOV_DEG; record how far the yaw
    moves and how low the peak margin falls (see LENS_CHECK_HFOV_DEG)."""
    shifts, margins = [], [sm.peak_margin]
    for dh in (-LENS_CHECK_HFOV_DEG, LENS_CHECK_HFOV_DEG):
        alt = match_skyline(u, v, width, height, horizon, replace(geom, hfov=geom.hfov + dh), grid)
        shifts.append(float(angdiff(alt.yaw, sm.yaw)))
        margins.append(alt.peak_margin)
    return replace(sm, lens_shift=max(shifts), lens_margin=min(margins))


# --------------------------------------------------------------------------- module
def _geometry(ctx: Context, calib) -> SkyGeom:
    if calib is not None and calib.accepted:
        c = calib.camera
        sd = calib.sd
        return SkyGeom(c.pitch, float(sd.get("pitch", 0.5)), c.roll, float(sd.get("roll", 0.5)),
                       c.hfov, float(sd.get("hfov", 1.0)), k1=(c.k1,), calibrated=True)
    return SkyGeom(**vars(ctx.prior), k1=K1_UNCALIBRATED)


def terrain_horizon(lat: float, lon: float, settings) -> Horizon:
    s = settings
    return _terrain_horizon(lat, lon, s.dem_dir, s.dem_near_radius_m, s.dem_radius_m, s.camera_height_m,
                            s.dem_min_dist_m, s.throttle_scale)


@lru_cache(maxsize=1)      # every view epoch of a camera sees the same terrain
def _terrain_horizon(lat: float, lon: float, dem_dir: Path, near_radius_m: float, radius_m: float,
                     camera_height_m: float, min_dist_m: float, throttle_scale: float = 1.0) -> Horizon:
    from ..api.dem import fetch_dem, grid_bearing_of_north, to_utm
    from ..api.http import Http
    from ..config import DEM_FAR_SIZE, DEM_NEAR_SIZE
    http = Http(default_interval=0.5 * throttle_scale)
    near = fetch_dem(lat, lon, near_radius_m, DEM_NEAR_SIZE, dem_dir, http)
    far = fetch_dem(lat, lon, radius_m, DEM_FAR_SIZE, dem_dir, http)
    x, y = to_utm(lat, lon, near.epsg)
    z_ground = float(near.sample(np.array([x]), np.array([y]))[0])
    if not np.isfinite(z_ground):
        z_ground = float(np.nanmin(near.z)) if np.isfinite(near.z).any() else 0.0
    return horizon_profile([near, far], x, y, z_ground + camera_height_m,
                           grid_bearing_of_north(lat, lon, near.epsg), min_dist_m)


def run(ctx: Context, calib=None) -> Evidence:
    s = ctx.settings
    if not s.use_dem:
        return Evidence(NAME, False, note="disabled (--no-dem)")
    m = ctx.masks
    if m is None or not m.sky.any():
        return Evidence(NAME, False, note="no sky in view")
    w, h = ctx.size
    u, v = extract_skyline(m.sky, m.overlay)
    if len(u) < MIN_COLUMNS:
        return Evidence(NAME, False, note=f"too little skyline ({len(u)} columns)")
    try:
        hz = terrain_horizon(float(ctx.cam["lat"]), float(ctx.cam["lng"]), s)
    except Exception as e:  # noqa: BLE001 - network / service problems must not stop the run
        log.warning("%s: 3DEP horizon unavailable: %s", ctx.cam.get("camId"), e)
        return Evidence(NAME, False, note=f"DEM unavailable: {type(e).__name__}")
    if not np.isfinite(hz.el).any():
        return Evidence(NAME, False, note="no DEM coverage")

    geom = _geometry(ctx, calib)
    relief_max = float(np.nanmax(hz.relief(geom.hfov)))
    diag = {"horizon_az": hz.az[::5], "horizon_el": hz.el[::5], "horizon_dist": hz.dist[::5],
            "skyline_uv": np.column_stack([u, v]), "relief_max_deg": relief_max,
            "geometry": "calibration" if geom.calibrated else "prior"}
    if relief_max < MIN_RELIEF_DEG:
        return Evidence(NAME, False, diagnostics=diag,
                        note=f"terrain horizon flat (max relief {relief_max:.1f} deg in a view-wide window)")

    sm = match_skyline(u, v, w, h, hz, geom, ctx.grid)
    diag.update({"fit": sm, "analysis_size": (w, h)})
    params = sm.params() | {"relief_max_deg": round(relief_max, 2),
                            "geometry_from": diag["geometry"]}
    if sm.matched_frac < 0.3 or sm.relief_in_view < USE_RELIEF_DEG:
        return Evidence(NAME, True, None, params=params, diagnostics=diag,
                        note="skyline mostly non-terrain (trees/structures) or flat in view; not used")
    if sm.peak_margin < MIN_PEAK_MARGIN:
        return Evidence(NAME, True, None, params=params, diagnostics=diag,
                        note=f"ambiguous skyline (yaws > 15 deg apart fit within {sm.peak_margin:.1f} nats); not used")
    sm = check_lens(sm, u, v, w, h, hz, geom, ctx.grid)
    diag["fit"] = sm
    params = sm.params() | {"relief_max_deg": round(relief_max, 2), "geometry_from": diag["geometry"]}
    if not sm.lens_robust:
        params["systematic_sd_deg"] = SENSITIVE_SD_DEG
        note = (f"lens-sensitive skyline match (HFOV +-{LENS_CHECK_HFOV_DEG:g} deg moves the yaw "
                f"{sm.lens_shift:.1f} deg, margin down to {sm.lens_margin:.1f} nats); "
                f"down-weighted to +-{SENSITIVE_SD_DEG:g} deg")
    else:
        note = "terrain skyline matched" if sm.fit_ok else "weak terrain skyline match"
    return Evidence(NAME, True, sm.ll_yaw, params=params, diagnostics=diag, note=note)
