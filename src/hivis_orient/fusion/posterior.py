"""Combine evidence into a final orientation estimate with uncertainty and a confidence class.

Yaw: sum of per-module log-likelihoods on the grid (the metadata prior is optional). Each
statistical curve is first calibrated by its fitted reliability (fusion/reliability.py):
tempered, widened by its systematic error, and mixed with a flat outlier share, so that
no single module can be both confidently and wrongly decisive.
If the sun/glint calibration is accepted it contributes a von Mises term with its fitted
standard deviation, and it supplies pitch/roll/HFOV; otherwise those come from E6. An
orientation carried over from a calibrated epoch of the same camera (fusion/transfer.py) does
the same for an epoch without a calibration of its own.

The yaw has two parts that the modules constrain differently: the *axis* of view and the
*sense* along it. E5 (shadow vanishing points) is exactly 180-degree symmetric: it can
confirm the axis, never the sense. Agreement is judged accordingly.

Confidence classes
  A  accepted sun/glint calibration (geometric, sub-degree to few-degree accuracy); a
     marginal fit (< 2x the permutation-null inlier count) needs an agreeing image cue
  B  without a calibration: at least two informative image cues agree with the result
     (axial cues on the axis), at least one non-axial image cue favours this sense over
     the opposite one by SENSE_NATS and none favours the opposite, the posterior mass
     near the opposite direction is at most P_FLIP_MAX, and the 95% azimuth interval is
     at most 120 deg wide. Before these rules, class B was in practice "E4 says so": E5
     agreed with either sense, and E4's shadow cue chose the wrong one in two thirds of
     the sun-calibrated cameras (median error of reviewed B results: 134 deg).
     Also B: an orientation carried over from a class A epoch of the camera
  C  otherwise (weak image evidence; result driven by the prior or by one cue)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..evidence.base import Evidence, GeometryPrior
from ..geometry.circular import angdiff, circ_mean, credible_arc, information, posterior
from .calibrate import CalibResult
from .reliability import Reliability, context_bin, load
from .transfer import CHECK_DEG, NAME, Carried

INFO_MIN = 0.3        # nats: a module counts as informative above this
AGREE_NATS = 2.0      # a module agrees if the result lies within this many nats of its maximum
SENSE_NATS = 1.0      # a module favours a sense if it prefers it to the opposite by this much
P_FLIP_MAX = 0.10     # class B: posterior mass within FLIP_HALF_DEG of the opposite direction
FLIP_HALF_DEG = 45.0


def _ll_at(ll: np.ndarray, grid: np.ndarray, yaw: float) -> float:
    """Normalised log-likelihood (max = 0) at the grid point nearest `yaw`."""
    i = int(np.argmin(angdiff(grid, yaw)))
    return float(ll[i] - np.nanmax(ll))


def sense_margin(ll: np.ndarray, grid: np.ndarray, yaw: float) -> float:
    """How much ``ll`` prefers ``yaw`` to the opposite direction (nats)."""
    return _ll_at(ll, grid, yaw) - _ll_at(ll, grid, (yaw + 180.0) % 360.0)


def p_opposite(p: np.ndarray, grid: np.ndarray, yaw: float, half: float = FLIP_HALF_DEG) -> float:
    """Posterior mass within ``half`` deg of the direction opposite ``yaw``."""
    return float(p[angdiff(grid, (yaw + 180.0) % 360.0) <= half].sum())


def calibrated(e: Evidence, grid: np.ndarray, rel: Reliability, context: dict | None = None) -> Evidence:
    """``e`` with its yaw likelihood calibrated by its reliability (a copy).

    A module with components (E4) is the sum of its calibrated components; a component
    marked unused is left out. Priors (E1) are calibrated inside their module and pass
    through. A module may widen its own systematic error for this camera
    (``params['systematic_sd_deg']``; E7 when its lens check fails)."""
    if not e.available or e.ll_yaw is None or e.is_prior:
        return e
    ctx = context or {}
    used = {}
    if e.components:
        total = None
        for c, ll in e.components.items():
            key = f"{e.name}.{c}"
            p = rel.curve(key, context_bin(key, ctx))
            cal = p.apply(ll, grid)
            used[c] = {"bin": context_bin(key, ctx), "use": p.use, "tau": p.tau, "sd": p.sd, "eps": p.eps, "n": p.n}
            if cal is not None:
                total = cal if total is None else total + cal
        ll_out = total
    else:
        b = context_bin(e.name, ctx)
        p = rel.curve(e.name, b)
        own = float(e.params.get("systematic_sd_deg", 0.0))
        if own > p.sd:
            p = replace(p, sd=own)
        ll_out = p.apply(e.ll_yaw, grid)
        used = {"bin": b, "use": p.use, "tau": p.tau, "sd": p.sd, "eps": p.eps, "n": p.n}
    out = replace(e, ll_yaw=ll_out, params={**e.params, "reliability": used})
    if ll_out is None:
        out = replace(out, note=e.note + " (not used: reliability)")
    return out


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
    evidence: list = field(default_factory=list)     # as fused (calibrated curves), calibration last
    p_flip: float = float("nan")                     # posterior mass near the opposite direction

    def to_dict(self) -> dict:
        return {
            "azimuth_deg": round(self.yaw, 2),
            "azimuth_ci68_deg": [round(x, 1) for x in self.yaw_ci68],
            "azimuth_ci95_deg": [round(x, 1) for x in self.yaw_ci95],
            "azimuth_sd_deg": round(self.yaw_sd, 2),
            "p_opposite_direction": round(self.p_flip, 3),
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
         prior: GeometryPrior, use_prior: bool = True, reliability: Reliability | None = None,
         context: dict | None = None, carried: Carried | None = None) -> Estimate:
    """Combine the evidence modules and the sun/glint calibration. The inputs are not modified;
    the likelihoods actually summed are returned in ``Estimate.evidence``. ``context`` holds
    the epoch's scene features, which choose each module's reliability bin. ``carried`` is the
    orientation from a calibrated epoch of the camera: used where this epoch has no accepted
    calibration, and compared with the calibration where it has one."""
    rel = reliability or load()
    evidence = [calibrated(e, grid, rel, context) for e in evidence]
    is_cal = calib is not None and calib.accepted
    cal_ev = None if calib is None else calib.evidence(grid)
    use_carried = carried is not None and not is_cal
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
    if is_cal:
        stat_peak = grid[int(np.argmax(ll_data_only))] if data_ev else None
        if stat_peak is not None and information(ll_data_only) > INFO_MIN and \
                _ll_at(ll_data_only, grid, calib.camera.yaw) < -2 * AGREE_NATS:
            flags.append(f"calibration yaw {calib.camera.yaw:.0f} disagrees with statistical cues ({stat_peak:.0f})")
        ll += cal_ev.ll_yaw
        pitch, roll, hfov = calib.camera.pitch, calib.camera.roll, calib.camera.hfov
        psd, rsd, hsd = (calib.sd.get(k, np.nan) for k in ("pitch", "roll", "hfov"))
        geo_src = "sun_glint_calibration"
        if carried is not None and angdiff(carried.camera.yaw, calib.camera.yaw) > max(CHECK_DEG, 3 * carried.sd["yaw"]):
            flags.append(f"calibration yaw {calib.camera.yaw:.0f} contradicts epoch {carried.source}, whose "
                         f"calibration gives {carried.camera.yaw:.0f} for this view")
    elif use_carried:
        if data_ev and information(ll_data_only) > INFO_MIN and \
                _ll_at(ll_data_only, grid, carried.camera.yaw) < -2 * AGREE_NATS:
            flags.append(f"orientation carried over from epoch {carried.source} ({carried.camera.yaw:.0f}) disagrees "
                         f"with statistical cues ({grid[int(np.argmax(ll_data_only))]:.0f})")
        ll += carried.evidence(grid).ll_yaw
        pitch, roll, hfov = carried.camera.pitch, carried.camera.roll, carried.camera.hfov
        psd, rsd, hsd = (carried.sd[k] for k in ("pitch", "roll", "hfov"))
        geo_src = "carried_calibration"
        flags.append(f"orientation carried over from epoch {carried.source} by matching the scenery "
                     f"(turned {carried.turn_deg:.0f} deg)")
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
    pf = p_opposite(p, grid, yaw)

    # per-module agreement, on the axis and on the sense
    modules = {}
    informative_agree, sense_for, sense_against = 0, 0, []
    for e in evidence:
        s = e.summary(grid)
        if "peak_yaw_deg" in s:
            s["diff_from_final_deg"] = float(angdiff(s["peak_yaw_deg"], yaw))
            s["loglik_at_result"] = _ll_at(e.ll_yaw, grid, yaw)
            s["agrees"] = s["loglik_at_result"] >= -AGREE_NATS
            if not e.axial:
                s["sense_margin_nats"] = sense_margin(e.ll_yaw, grid, yaw)
            informative = s.get("information_nats", 0) > INFO_MIN
            if e.is_prior:
                if use_prior and s.get("sense_margin_nats", 0) <= -SENSE_NATS:
                    flags.append(f"{e.name} favours the opposite direction ({(yaw + 180) % 360:.0f} deg)")
            elif informative:
                if s["agrees"]:
                    informative_agree += 1
                else:
                    flags.append(f"{e.name} disfavours the result (peak {s['peak_yaw_deg']:.0f} deg, "
                                 f"log-lik {s['loglik_at_result']:.1f})")
                if not e.axial:
                    if s["sense_margin_nats"] >= SENSE_NATS:
                        sense_for += 1
                    elif s["sense_margin_nats"] <= -SENSE_NATS:
                        sense_against.append(e.name)
        modules[e.name] = s
    for name in sense_against:
        flags.append(f"{name} favours the opposite direction ({(yaw + 180) % 360:.0f} deg)")
    if cal_ev is not None:
        modules[cal_ev.name] = cal_ev.summary(grid)
        evidence.append(cal_ev)
    if carried is not None:
        modules[NAME] = carried.evidence(grid).summary(grid)
        evidence.append(carried.evidence(grid))

    width95 = (hi95 - lo95) % 360 + (grid[1] - grid[0])
    if is_cal:
        conf = "A"
        nm = calib.null_max_inliers
        if nm and calib.n_inliers < 2 * nm and informative_agree == 0:
            # marginal geometric fit with no independent corroboration
            conf = "B"
            flags.append(f"sun/glint calibration marginal ({calib.n_inliers} inliers vs null {nm}) and "
                         "uncorroborated; verify sun_track_overlay.png visually")
    elif use_carried:
        conf = "B"
    elif (informative_agree >= 2 and sense_for >= 1 and not sense_against and pf <= P_FLIP_MAX
          and width95 <= 120):
        conf = "B"
    else:
        conf = "C"
        # (no width test: a posterior split between the two senses is wide by construction)
        if informative_agree >= 2 and (sense_for == 0 or pf > P_FLIP_MAX):
            flags.append(f"axis supported but the direction is uncertain (p_opposite {pf:.2f}); "
                         f"check whether the view is {(yaw + 180) % 360:.0f} deg")
    if information(ll_data_only) < INFO_MIN and not is_cal and not use_carried:
        flags.append("image evidence weak; azimuth mainly from metadata prior" if prior_ev and use_prior
                     else "image evidence weak")

    return Estimate(yaw, (lo68, hi68), (lo95, hi95), hw68, pitch, float(psd), roll, float(rsd),
                    hfov, float(hsd), conf, geo_src, p, modules, flags, evidence, pf)
