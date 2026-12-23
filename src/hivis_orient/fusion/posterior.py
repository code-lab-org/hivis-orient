"""Combine evidence into a final orientation estimate with uncertainty and a confidence class.

Yaw: sum of per-module log-likelihoods on the grid (the metadata prior is optional).
If the sun/glint calibration is accepted it contributes a von Mises term with its fitted
standard deviation, and it supplies pitch/roll/HFOV; otherwise those come from E6.

Confidence classes
  A  accepted sun/glint calibration (geometric, sub-degree to few-degree accuracy); a
     marginal fit (< 2x the permutation-null inlier count) needs an agreeing image cue
  B  at least two independent image cues are informative and agree with the result, and
     the 95% azimuth interval is at most 120 deg wide (rules out 180-deg-ambiguous posteriors)
  C  otherwise (weak image evidence; result driven by the prior or by one cue)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..evidence.base import Evidence, GeometryPrior
from ..geometry.circular import angdiff, circ_mean, credible_arc, information, posterior, smooth_ll
from .calibrate import CalibResult

INFO_MIN = 0.3        # nats: a module counts as informative above this
AGREE_NATS = 2.0      # a module agrees if the result lies within this many nats of its maximum
# Systematic-error floors (deg): model mismatch that more frames cannot average away
# (non-vertical shadow casters, sloped ground, errors in the pitch/HFOV used, scene-specific
# photometry; for E7, camera position error and DEM/segmentation error). Each likelihood is
# convolved with a von Mises kernel of this width.
SYSTEMATIC_SD = {"E4_illumination_stats": 20.0, "E5_shadow_vp": 8.0, "E7_skyline_dem": 3.0}


def _ll_at(ll: np.ndarray, grid: np.ndarray, yaw: float) -> float:
    """Normalised log-likelihood (max = 0) at the grid point nearest `yaw`."""
    i = int(np.argmin(angdiff(grid, yaw)))
    return float(ll[i] - np.nanmax(ll))


def with_systematic_error(e: Evidence, grid: np.ndarray) -> Evidence:
    """``e`` with its yaw likelihood widened by its module's systematic error (a copy)."""
    if not e.available or e.ll_yaw is None or e.name not in SYSTEMATIC_SD:
        return e
    # a module may widen its own systematic error for this camera (E7: lens-sensitive match)
    sd = max(SYSTEMATIC_SD[e.name], float(e.params.get("systematic_sd_deg", 0.0)))
    return replace(e, ll_yaw=smooth_ll(e.ll_yaw, grid, sd))


@dataclass
class Estimate:
    yaw: float
    yaw_ci68: tuple
    yaw_ci95: tuple
    yaw_sd: float
    pitch: float
    pitch_sd: float
    roll: float
    roll_sd: float
    hfov: float
    hfov_sd: float
    confidence: str
    geometry_source: str
    posterior: np.ndarray
    modules: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    evidence: list = field(default_factory=list)     # as fused: systematic errors applied, calibration last

    def to_dict(self) -> dict:
        return {
            "azimuth_deg": round(self.yaw, 2),
            "azimuth_ci68_deg": [round(x, 1) for x in self.yaw_ci68],
            "azimuth_ci95_deg": [round(x, 1) for x in self.yaw_ci95],
            "azimuth_sd_deg": round(self.yaw_sd, 2),
            "elevation_deg": round(self.pitch, 2),
            "elevation_sd_deg": round(self.pitch_sd, 2),
            "roll_deg": round(self.roll, 2),
            "roll_sd_deg": round(self.roll_sd, 2),
            "hfov_deg": round(self.hfov, 2),
            "hfov_sd_deg": round(self.hfov_sd, 2),
            "confidence": self.confidence,
            "geometry_source": self.geometry_source,
            "flags": self.flags,
        }


def fuse(grid: np.ndarray, evidence: list[Evidence], calib: CalibResult | None,
         prior: GeometryPrior, use_prior: bool = True) -> Estimate:
    """Combine the evidence modules and the sun/glint calibration. The inputs are not modified;
    the likelihoods actually summed are returned in ``Estimate.evidence``."""
    evidence = [with_systematic_error(e, grid) for e in evidence]
    calibrated = calib is not None and calib.accepted
    cal_ev = None if calib is None else calib.evidence(grid)
    data_ev = [e for e in evidence if e.available and e.ll_yaw is not None and not e.is_prior]
    prior_ev = [e for e in evidence if e.available and e.ll_yaw is not None and e.is_prior]

    ll = np.zeros_like(grid)
    for e in data_ev:
        ll += e.ll_yaw - np.nanmax(e.ll_yaw)
    ll_data_only = ll.copy()
    if use_prior:
        for e in prior_ev:
            ll += e.ll_yaw - np.nanmax(e.ll_yaw)

    flags: list[str] = []
    if calibrated:
        stat_peak = grid[int(np.argmax(ll_data_only))] if data_ev else None
        if stat_peak is not None and information(ll_data_only) > INFO_MIN and \
                _ll_at(ll_data_only, grid, calib.camera.yaw) < -2 * AGREE_NATS:
            flags.append(f"calibration yaw {calib.camera.yaw:.0f} disagrees with statistical cues ({stat_peak:.0f})")
        ll += cal_ev.ll_yaw
        pitch, roll, hfov = calib.camera.pitch, calib.camera.roll, calib.camera.hfov
        psd, rsd, hsd = (calib.sd.get(k, np.nan) for k in ("pitch", "roll", "hfov"))
        geo_src = "sun_glint_calibration"
    else:
        pitch, psd, roll, rsd, hfov, hsd = (prior.pitch, prior.pitch_sd, prior.roll, prior.roll_sd,
                                            prior.hfov, prior.hfov_sd)
        geo_src = prior.source

    p = posterior(ll)
    k = int(np.argmax(p))
    # refine MAP with a local circular mean
    win = (np.arange(-3, 4) + k) % len(grid)
    yaw = circ_mean(grid[win], p[win])
    lo68, hi68, hw68 = credible_arc(grid, p, 0.68)
    lo95, hi95, hw95 = credible_arc(grid, p, 0.95)

    # per-module agreement
    modules = {}
    informative_agree = 0
    for e in evidence:
        s = e.summary(grid)
        if "peak_yaw_deg" in s:
            s["diff_from_final_deg"] = float(angdiff(s["peak_yaw_deg"], yaw))
            s["loglik_at_result"] = _ll_at(e.ll_yaw, grid, yaw)
            s["agrees"] = s["loglik_at_result"] >= -AGREE_NATS
            if not e.is_prior and s.get("information_nats", 0) > INFO_MIN:
                if s["agrees"]:
                    informative_agree += 1
                else:
                    flags.append(f"{e.name} disfavours the result (peak {s['peak_yaw_deg']:.0f} deg, "
                                 f"log-lik {s['loglik_at_result']:.1f})")
        modules[e.name] = s
    if cal_ev is not None:
        modules[cal_ev.name] = cal_ev.summary(grid)
        evidence.append(cal_ev)

    width95 = (hi95 - lo95) % 360 + (grid[1] - grid[0])
    if calibrated:
        conf = "A"
        nm = calib.null_max_inliers
        if nm and calib.n_inliers < 2 * nm and informative_agree == 0:
            # marginal geometric fit with no independent corroboration
            conf = "B"
            flags.append(f"sun/glint calibration marginal ({calib.n_inliers} inliers vs null {nm}) and "
                         "uncorroborated; verify sun_track_overlay.png visually")
    elif informative_agree >= 2 and width95 <= 120:
        conf = "B"
    else:
        conf = "C"
    if information(ll_data_only) < INFO_MIN and not calibrated:
        flags.append("image evidence weak; azimuth mainly from metadata prior" if prior_ev and use_prior
                     else "image evidence weak")

    return Estimate(yaw, (lo68, hi68), (lo95, hi95), hw68, pitch, float(psd), roll, float(rsd),
                    hfov, float(hsd), conf, geo_src, p, modules, flags, evidence)
