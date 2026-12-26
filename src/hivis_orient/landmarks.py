"""A camera's azimuth, and its position, from landmarks matched between a photo and a map.

A person clicks the same thing (a bridge pier, a building corner, a bend in the bank) in the photo
and on the map. The photo point's horizontal direction, relative to the view, follows from the
camera model; its bearing on the map follows from the camera's position. Each match so gives one
equation. Heights of landmarks are not known, so vertical angles are not used.

The unknowns are the azimuth, the position, and the small errors of pitch, roll and field of view.
All but the azimuth always have a prior: with a tight one on the position the matches give the
azimuth, with a wide one they give both (from three matches, or from two where the azimuth is
already known, as with a sun calibration).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .geometry.camera import Camera, az_el

CLICK_SD_DEG = 0.5            # a click in the photo, with what the lens model leaves over
MAP_SD_M = 2.0                # a click on the map
MIN_RANGE_M = 5.0             # a landmark is taken to be at least this far
WIDE_POSITION_SD_M = 100.0    # "position unknown"
MIN_TOL_DEG, MIN_TOL_M = 1.0, 2.0
AMBIGUOUS_COST = 4.0          # another solution within this chi-square of the best is a rival
DISTINCT_DEG, DISTINCT_M = 5.0, 10.0


def _wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def solve(cam: Camera, uv: np.ndarray, en: np.ndarray, position_sd: float, *, pitch_sd: float = 3.0,
          roll_sd: float = 3.0, hfov_sd: float = 5.0, yaw_prior: tuple[float, float] | None = None) -> dict:
    """Azimuth and position of ``cam`` from matches: ``uv`` (n, 2) photo points as fractions of the
    image's width and height, ``en`` (n, 2) map points in metres east and north of the nominal position.

    ``yaw_prior`` is (azimuth, sd). Returns the azimuth (deg), the camera's offset (m), their
    tolerances (two standard deviations, larger where the matches disagree), the misfit of each match
    (deg), and whether a clearly different solution fits about as well."""
    from scipy.optimize import least_squares
    uv, en = np.atleast_2d(np.asarray(uv, float)), np.atleast_2d(np.asarray(en, float))
    if len(uv) != len(en) or not len(uv):
        raise ValueError("no matches")
    px = uv * [cam.width - 1, cam.height - 1]
    prior_sd = np.array([position_sd, position_sd, pitch_sd, roll_sd, hfov_sd])
    hfov = cam.hfov

    def relative(p):                    # directions of the photo points for a camera facing north
        c = replace(cam, yaw=0.0, pitch=cam.pitch + p[3], roll=cam.roll + p[4]) if not p[5] else \
            Camera.from_hfov(0.0, cam.pitch + p[3], cam.roll + p[4], float(np.clip(hfov + p[5], 10, 170)),
                             cam.width, cam.height, cam.k1)
        return az_el(c.pixel_rays(px))[0]

    def misfit(p):
        d = en - p[1:3]
        return _wrap(np.degrees(np.arctan2(d[:, 0], d[:, 1])) - relative(p) - p[0])

    if not np.isfinite(relative(np.zeros(6))).all():
        raise ValueError("a photo point is outside the lens model")

    def sds(p):
        r = np.maximum(np.hypot(*(en - p[1:3]).T), MIN_RANGE_M)
        return np.hypot(CLICK_SD_DEG, np.degrees(np.arctan(MAP_SD_M / r)))

    def residuals(p, sd):
        r = np.concatenate([misfit(p) / sd, p[1:] / prior_sd])
        return r if yaw_prior is None else np.append(r, _wrap(p[0] - yaw_prior[0]) / yaw_prior[1])

    fits, step = [], 1.2 * position_sd
    for de in (-step, 0.0, step):
        for dn in (-step, 0.0, step):
            p = np.array([0.0, de, dn, 0.0, 0.0, 0.0])
            z = np.exp(1j * np.radians(misfit(p))).mean()
            p[0] = np.degrees(np.angle(z)) if yaw_prior is None else yaw_prior[0]
            for _ in range(3):          # the weights follow from the distances of the last solution
                sd = sds(p)
                s = least_squares(residuals, p, args=(sd,), x_scale=np.r_[1.0, prior_sd], max_nfev=60)
                p = s.x
            fits.append((2 * s.cost, p, s.jac, sd))
    fits.sort(key=lambda f: f[0])
    chi2, p, jac, sd = fits[0]
    rival = any(c < chi2 + AMBIGUOUS_COST and (abs(_wrap(q[0] - p[0])) > DISTINCT_DEG
                                               or np.hypot(*(q[1:3] - p[1:3])) > max(DISTINCT_M, position_sd / 4))
                for c, q, *_ in fits[1:])
    dof = len(uv) - 1 + (yaw_prior is not None)
    cov = np.linalg.pinv(jac.T @ jac) * max(1.0, chi2 / dof if dof else 1.0)
    pos_sd = float(np.sqrt(np.linalg.eigvalsh(cov[1:3, 1:3])[-1]))          # along the worst direction
    m = misfit(p)
    return {"azimuth_deg": round(float(p[0]) % 360, 1), "azimuth_tol_deg": round(max(2 * float(np.sqrt(cov[0, 0])), MIN_TOL_DEG), 1),
            "east_m": round(float(p[1]), 2), "north_m": round(float(p[2]), 2),
            "position_tol_m": round(max(2 * pos_sd, MIN_TOL_M), 1),
            "misfit_deg": [round(float(v), 1) for v in m], "rms_deg": round(float(np.sqrt(np.mean(m ** 2))), 1),
            "ambiguous": bool(rival), "n": len(uv)}


def solve_matches(cam: Camera, matches: list[dict], lat: float, lon: float, position_sd: float,
                  yaw_prior: tuple[float, float] | None = None, **sds) -> dict:
    """``{"azimuth": ..., "position": ...}``: the azimuth with the camera about where it is said to
    be, and azimuth and position together (None where there are too few matches). ``matches`` have
    ``u``, ``v`` (fractions of the photo) and ``lat``, ``lng``. The azimuth alone is solved
    without ``yaw_prior``, so that it checks the known azimuth instead of repeating it."""
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m", always_xy=True)
    uv = np.array([[m["u"], m["v"]] for m in matches], float).reshape(-1, 2)
    en = np.array([t.transform(m["lng"], m["lat"]) for m in matches], float).reshape(-1, 2)
    if not (np.isfinite(uv).all() and np.isfinite(en).all()):
        raise ValueError("matches need u, v, lat and lng")
    out = {"azimuth": None, "position": None, "needed": 2 if yaw_prior else 3}
    if len(uv):
        out["azimuth"] = solve(cam, uv, en, position_sd, **sds)
    if len(uv) >= out["needed"]:
        r = solve(cam, uv, en, WIDE_POSITION_SD_M, yaw_prior=yaw_prior, **sds)
        lng, la = t.transform(r["east_m"], r["north_m"], direction="INVERSE")
        out["position"] = r | {"lat": round(la, 6), "lng": round(lng, 6), "used_known_azimuth": yaw_prior is not None}
    return out
