"""Offline fitting and evaluation of the fusion, from saved results.

Every analysed epoch saves its modules' raw yaw curves (``likelihoods.npz``) and its scene
context (``orientation.json``). Epochs whose yaw is known give a test of the fusion that
needs no re-run:

* **calibration truth**: an accepted sun/glint calibration fixes the yaw to ~1 deg. Hiding
  it and fusing the remaining modules shows how the fusion does on its own, which is the
  situation of every camera without a calibration (two thirds of the network). These
  cameras see the sun, so they look higher and wider than average; the context bins
  (sky in view, shadow edges) are there to keep the fitted values from depending on that.
  E7 is left out on them when it ran with the calibration's geometry (as it does once a
  calibration is accepted), which uncalibrated cameras do not have.
* **review truth**: azimuths from reviews/orientation_reviews.csv (not flagged unsure), for
  epochs without a calibration. Coarser (often +-22.5 deg), but from the cameras that matter.

``hivis-orient fit-reliability`` fits the reliability table (fusion/reliability.py): for each
curve and context bin, the temper, systematic error and outlier share that maximise the
likelihood of the true yaw; for each kind of metadata directive, its spread and outlier
share; and the regressions that correct GeoCalib's pitch and HFOV.

``hivis-orient evaluate`` scores the fusion with calibrations hidden, in camera-grouped
cross-validation (each fold's table is fitted without its cameras), against the rules used
before the reliability table (fixed systematic-error widths, E4's shadow term with its
original sign, and class B from any two agreeing cues). Reviews are only ever used here,
never in a run's fusion.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence.base import Evidence, GeometryPrior
from .evidence.metadata_prior import directive_ll
from .fusion.posterior import (AGREE_NATS, INFO_MIN, _ll_at, fuse)
from .fusion.reliability import (CurveParams, DirectiveParams, GeometryCorrection, Reliability,
                                 aspect_class, context_bin)
from .geometry.circular import angdiff, credible_arc, information, posterior, smooth_ll, vonmises_ll

log = logging.getLogger(__name__)

CURVE_KEYS = ("E4_illumination_stats.glare", "E4_illumination_stats.shadow_pos",
              "E4_illumination_stats.shadow_neg", "E5_shadow_vp", "E7_skyline_dem")
MIN_BIN = 25              # epochs needed to fit a context bin on its own (else: pooled "*")
MIN_POOLED = 15           # epochs needed to fit a curve at all (else: built-in default)
USE_MIN_NATS = 0.01       # mean information about the true yaw a curve must add to be used,
USE_MIN_Z = 2.0           # ... by this many standard errors (the best of ~200 settings on pure
                          # noise clears a fixed small threshold by chance)
TAUS = (0.25, 0.5, 1.0, 2.0)
SDS = (0.0, 3.0, 8.0, 15.0, 25.0, 40.0)
EPSS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95)
DIRECTIVE_SDS = (10.0, 15.0, 20.0, 25.0, 35.0, 45.0, 60.0, 75.0, 90.0)


@dataclass
class EpochData:
    cam_id: str
    epoch: int
    d: dict                                  # orientation.json
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    grid: np.ndarray | None = None
    truth: float | None = None
    truth_source: str | None = None          # "calibration" | "review"
    truth_tol: float = 1.0

    @property
    def context(self) -> dict:
        return self.d.get("context") or {}

    @property
    def calib(self) -> dict:
        return self.d.get("evidence", {}).get("E2E3_sun_glint_calibration", {})


def _truth(d: dict, cam_id: str, epoch: int, use_reviews: bool) -> tuple[float | None, str | None, float]:
    c = d.get("evidence", {}).get("E2E3_sun_glint_calibration", {})
    if c.get("accepted") and c.get("camera"):
        return float(c["camera"]["yaw"]) % 360, "calibration", 1.0
    if use_reviews:
        from .reviews import azimuth, lookup
        r = lookup(cam_id, epoch)
        az = azimuth(r)
        if az is not None:
            return float(az) % 360, "review", float(r.get("azimuth_tol_deg") or 22.5)
    return None, None, 1.0


def load_epochs(sources: list[Path], use_reviews: bool = True, need_curves: bool = True) -> list[EpochData]:
    """Epochs under ``sources`` (output directories); a camera found in several is taken from
    the first. ``need_curves``: only epochs with a likelihoods.npz."""
    seen, out = set(), []
    for src in sources:
        here = set()
        for p in sorted(Path(src).glob("*/epoch*/orientation.json")):
            cam_id = p.parent.parent.name
            if cam_id in seen:
                continue
            here.add(cam_id)
            npz = p.with_name("likelihoods.npz")
            if need_curves and not npz.exists():
                continue
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            d["_src"] = str(src)
            ep = int(d["epoch"]["index"])
            e = EpochData(cam_id, ep, d)
            if npz.exists():
                z = np.load(npz)
                e.grid = z["grid"]
                e.curves = {k: z[k].astype(float) for k in z.files if k != "grid"}
            e.truth, e.truth_source, e.truth_tol = _truth(d, cam_id, ep, use_reviews)
            e7 = d.get("evidence", {}).get("E7_skyline_dem", {})
            if e.truth_source == "calibration" and e7.get("geometry_from") == "calibration":
                # E7 ran with the calibration's pitch/roll/HFOV, which the cameras it is meant
                # for do not have: its curve would flatter it here
                e.curves.pop("E7_skyline_dem", None)
            out.append(e)
        seen |= here
    return out


# ------------------------------------------------------------------ evidence from saved data
def _rkind(x: dict) -> str:
    if x.get("reliability_kind"):
        return x["reliability_kind"]
    k = x.get("kind", "")
    if k == "cardinal" or k == "river_in_view":
        return k
    if k.startswith("bank"):
        return "bank"
    return "name_stream" if str(x.get("text", "")).startswith("name:") else "stream"


def directives(e: EpochData) -> list[dict]:
    return e.d.get("evidence", {}).get("E1_metadata_prior", {}).get("directives") or []


def e1_evidence(e: EpochData, grid: np.ndarray, rel: Reliability | None, legacy: bool = False) -> Evidence:
    ds = directives(e)
    if not ds:
        return Evidence("E1_metadata_prior", False, is_prior=True)
    ll = np.zeros_like(grid)
    for x in ds:
        if legacy:
            ll += vonmises_ll(grid, float(x["azimuth"]), float(x["sigma"]))
        else:
            ll += directive_ll(grid, float(x["azimuth"]), float(x["sigma"]), _rkind(x), rel)[0]
    return Evidence("E1_metadata_prior", True, ll_yaw=ll, is_prior=True)


def evidence_from(e: EpochData) -> list[Evidence]:
    """The epoch's image modules, rebuilt from its saved curves (raw, before calibration)."""
    c, ev = e.curves, e.d.get("evidence", {})
    out = []
    if "E4_illumination_stats" in c:
        comps = {k.split(".", 1)[1]: v for k, v in c.items() if k.startswith("E4_illumination_stats.")}
        out.append(Evidence("E4_illumination_stats", True, ll_yaw=c["E4_illumination_stats"], components=comps))
    if "E5_shadow_vp" in c:
        out.append(Evidence("E5_shadow_vp", True, ll_yaw=c["E5_shadow_vp"], axial=True))
    if "E7_skyline_dem" in c:
        p = ev.get("E7_skyline_dem", {})
        params = {"systematic_sd_deg": p["systematic_sd_deg"]} if p.get("systematic_sd_deg") else {}
        out.append(Evidence("E7_skyline_dem", True, ll_yaw=c["E7_skyline_dem"], params=params))
    return out


def geometry_prior(e: EpochData) -> GeometryPrior:
    g = e.d.get("evidence", {}).get("E6_gravity", {})
    return GeometryPrior(g.get("pitch_deg", -10.0), g.get("pitch_sd", 15.0), g.get("roll_deg", 0.0),
                         g.get("roll_sd", 3.0), g.get("hfov_deg", 75.0), g.get("hfov_sd", 20.0),
                         g.get("method", "default"))


def fuse_epoch(e: EpochData, rel: Reliability, use_prior: bool = True):
    """The fusion of ``e`` with its calibration hidden."""
    grid = e.grid
    return fuse(grid, [e1_evidence(e, grid, rel)] + evidence_from(e), None, geometry_prior(e),
                use_prior=use_prior, reliability=rel, context=e.context)


# The rules before the reliability table, for comparison: fixed systematic-error widths,
# E4 = glare + shadow with its original sign, and class B from two informative agreeing cues.
LEGACY_SD = {"E4_illumination_stats": 20.0, "E5_shadow_vp": 8.0, "E7_skyline_dem": 3.0}


def legacy_epoch(e: EpochData, use_prior: bool = True) -> tuple[float, str, float]:
    """(yaw, class, 95% width) under the earlier rules, calibration hidden."""
    grid = e.grid
    ll, agree = np.zeros_like(grid), 0
    curves = []
    for ev in evidence_from(e):
        x = ev.ll_yaw
        if ev.name == "E4_illumination_stats" and "shadow_pos" in ev.components:
            x = ev.components.get("glare", 0.0) + ev.components["shadow_pos"]
        sd = max(LEGACY_SD[ev.name], float(ev.params.get("systematic_sd_deg", 0.0)))
        x = smooth_ll(np.asarray(x, float) - np.max(x), grid, sd)
        curves.append(x)
        ll += x - x.max()
    if use_prior:
        e1 = e1_evidence(e, grid, None, legacy=True)
        if e1.available:
            ll += e1.ll_yaw - e1.ll_yaw.max()
    p = posterior(ll)
    yaw = float(grid[int(np.argmax(p))])
    for x in curves:
        if information(x) > INFO_MIN and _ll_at(x, grid, yaw) >= -AGREE_NATS:
            agree += 1
    lo, hi, _ = credible_arc(grid, p, 0.95)
    width = (hi - lo) % 360 + (grid[1] - grid[0])
    return yaw, ("B" if agree >= 2 and width <= 120 else "C"), width


# ------------------------------------------------------------------ fitting
def _score_curve(lls: list[np.ndarray], grid: np.ndarray, truths: np.ndarray, p: CurveParams) -> float:
    """Mean log calibrated likelihood of the true yaw (nats above a flat curve)."""
    idx = [int(np.argmin(angdiff(grid, t))) for t in truths]
    return float(np.mean([p.apply(ll, grid)[i] for ll, i in zip(lls, idx)]))


def fit_curve(lls: list[np.ndarray], grid: np.ndarray, truths: np.ndarray) -> CurveParams:
    """Grid search of (tau, sd, eps) by mean log-likelihood of the true yaws."""
    idx = np.array([int(np.argmin(angdiff(grid, t))) for t in truths])
    best, best_s, best_v = None, -np.inf, None
    for tau in TAUS:
        for sd in SDS:
            base = [CurveParams(tau=tau, sd=sd, eps=0.0).apply(ll, grid) for ll in lls]
            q = np.exp(np.array([b[i] for b, i in zip(base, idx)]))          # density ratio at truth
            for eps in EPSS:
                v = np.log((1 - eps) * q + eps)
                if v.mean() > best_s:
                    best, best_s, best_v = (tau, sd, eps), float(v.mean()), v
    tau, sd, eps = best
    se = float(best_v.std(ddof=1) / np.sqrt(len(best_v))) if len(best_v) > 1 else np.inf
    use = best_s > USE_MIN_NATS and best_s > USE_MIN_Z * se
    return CurveParams(tau=tau, sd=sd, eps=eps, use=bool(use), n=len(lls))


def fit_directive(pairs: list[tuple[float, float, float]], grid: np.ndarray) -> DirectiveParams:
    """(sd floor, eps) of one directive kind from (mu, sigma, truth) triples."""
    idx = [int(np.argmin(angdiff(grid, t))) for _, _, t in pairs]
    best, best_s = None, -np.inf
    for sd in DIRECTIVE_SDS:
        q = []
        for (mu, sig, _), i in zip(pairs, idx):
            x = np.exp(vonmises_ll(grid, mu, max(sig, sd)))
            q.append(x[i] / x.mean())
        q = np.asarray(q)
        for eps in EPSS:
            s = float(np.mean(np.log((1 - eps) * q + eps)))
            if s > best_s:
                best, best_s = (sd, eps), s
    return DirectiveParams(sd=best[0], eps=best[1], n=len(pairs))


def fit_geometry(epochs: list[EpochData]) -> GeometryCorrection | None:
    """GeoCalib -> calibrated camera regressions, from epochs with an accepted calibration."""
    rows = []
    for e in epochs:
        c = e.calib
        g = e.d.get("evidence", {}).get("E6_gravity", {})
        if not c.get("accepted") or g.get("method") != "geocalib":
            continue
        cam = c.get("camera") or {}
        if any(cam.get(k) is None for k in ("pitch", "hfov", "roll")):
            continue
        W, H = e.d["epoch"]["native_size"]
        rows.append({"gp": g.get("geocalib_pitch_deg", g.get("pitch_deg")), "gh": g.get("geocalib_hfov_deg", g.get("hfov_deg")),
                     "gr": g.get("geocalib_roll_deg", g.get("roll_deg")), "p": cam["pitch"], "h": cam["hfov"],
                     "r": cam["roll"], "asp": aspect_class(W, H)})
    if len(rows) < 30:
        return None
    t = pd.DataFrame(rows).dropna()
    a, b = np.polyfit(t["gp"], t["p"], 1)
    psd = float(np.std(t["p"] - (a * t["gp"] + b)))
    asps = sorted(t["asp"].unique())
    X = np.column_stack([t["gh"]] + [(t["asp"] == s).astype(float) for s in asps])
    coef, *_ = np.linalg.lstsq(X, t["h"], rcond=None)
    hsd = float(np.std(t["h"] - X @ coef))
    dr = t["gr"] - t["r"]
    rsd = float(1.4826 * np.median(np.abs(dr - np.median(dr))))
    return GeometryCorrection(pitch_slope=round(float(a), 3), pitch_offset=round(float(b), 2), pitch_sd=round(psd, 2),
                              hfov_slope=round(float(coef[0]), 3),
                              hfov_intercept={s: round(float(c), 2) for s, c in zip(asps, coef[1:])},
                              hfov_sd=round(hsd, 2), roll_sd=round(max(rsd, 1.0), 2), n=len(t))


def fit_reliability(epochs: list[EpochData], geometry_epochs: list[EpochData] | None = None,
                    truth_sources: tuple[str, ...] = ("calibration",)) -> Reliability:
    """The reliability table fitted on ``epochs`` with truth from ``truth_sources``."""
    train = [e for e in epochs if e.truth is not None and e.truth_source in truth_sources and e.grid is not None]
    rel = Reliability(source="fitted")
    if not train:
        return rel
    grid = train[0].grid
    for key in CURVE_KEYS:
        have = [e for e in train if key in e.curves]
        if len(have) < MIN_POOLED:
            continue
        by: dict[str, list] = {"*": have}
        for e in have:
            b = context_bin(key, e.context)
            if b not in (None, "*"):
                by.setdefault(b, []).append(e)
        rel.curves[key] = {}
        for b, es in by.items():
            if b != "*" and len(es) < MIN_BIN:
                continue
            rel.curves[key][b] = fit_curve([e.curves[key] for e in es], grid, np.array([e.truth for e in es]))
    pairs: dict[str, list] = {}
    for e in train:
        for x in directives(e):
            pairs.setdefault(_rkind(x), []).append((float(x["azimuth"]), float(x["sigma"]), e.truth))
    for k, ps in pairs.items():
        if len(ps) >= MIN_POOLED:
            rel.directives[k] = fit_directive(ps, grid)
    g = fit_geometry(geometry_epochs if geometry_epochs is not None else epochs)
    if g is not None:
        rel.geometry = g
    rel.meta = {"n_train_epochs": len(train), "truth_sources": list(truth_sources),
                "n_cameras": len({e.cam_id for e in train})}
    return rel


# ------------------------------------------------------------------ evaluation
def _folds(epochs: list[EpochData], k: int, seed: int = 0) -> list[set[str]]:
    cams = sorted({e.cam_id for e in epochs})
    rng = np.random.default_rng(seed)
    rng.shuffle(cams)
    return [set(cams[i::k]) for i in range(k)]


def evaluate(epochs: list[EpochData], rel: Reliability | None = None, folds: int = 5,
             use_prior: bool = True, truth_sources=("calibration",)) -> pd.DataFrame:
    """One row per epoch with a known yaw: the new fusion (calibration hidden) and the
    earlier rules. With ``rel`` None the table is refitted per fold without the fold's
    cameras (cross-validation); otherwise ``rel`` is used as given."""
    test = [e for e in epochs if e.truth is not None and e.grid is not None]
    geom_all = epochs
    rows = []
    split = _folds(test, folds) if rel is None else [{e.cam_id for e in test}]
    for held in split:
        r = rel or fit_reliability([e for e in epochs if e.cam_id not in held], geom_all, truth_sources)
        for e in (x for x in test if x.cam_id in held):
            est = fuse_epoch(e, r, use_prior)
            ly, lc, lw = legacy_epoch(e, use_prior)
            err, lerr = float(angdiff(est.yaw, e.truth)), float(angdiff(ly, e.truth))
            rows.append({"camId": e.cam_id, "epoch": e.epoch, "truth_source": e.truth_source, "truth": e.truth,
                         "truth_tol": e.truth_tol, "yaw": round(est.yaw, 1), "err": round(err, 1),
                         "class": est.confidence, "p_flip": round(est.p_flip, 3),
                         "width95": round((est.yaw_ci95[1] - est.yaw_ci95[0]) % 360 + 1, 0),
                         "legacy_yaw": ly, "legacy_err": round(lerr, 1), "legacy_class": lc,
                         "sky_frac": e.context.get("sky_frac"), "flags": " | ".join(est.flags)})
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> str:
    """Accuracy of the new and earlier fusion on the evaluation rows."""
    out = []
    for src, g in df.groupby("truth_source"):
        ok = lambda x, tol: (x <= np.maximum(20, tol)).mean()       # noqa: E731
        out.append(f"\ntruth = {src} (n = {len(g)}; calibration hidden)")
        out.append(f"  {'':10s} {'<20 deg':>8s} {'<45 deg':>8s} {'flip>135':>9s} {'median':>7s}")
        for lab, col in (("new", "err"), ("earlier", "legacy_err")):
            e = g[col]
            out.append(f"  {lab:10s} {ok(e, g['truth_tol']):8.0%} {(e <= 45).mean():8.0%} "
                       f"{(e > 135).mean():9.0%} {e.median():7.1f}")
        for lab, cls, col in (("new", "class", "err"), ("earlier", "legacy_class", "legacy_err")):
            parts = []
            for c, gc in g.groupby(cls):
                parts.append(f"{c}: n={len(gc)} <20 {ok(gc[col], gc['truth_tol']):.0%} flip {(gc[col] > 135).mean():.0%}")
            out.append(f"  {lab} by class   " + "; ".join(parts))
        bins = pd.cut(g["p_flip"], [-0.01, 0.1, 0.3, 0.5, 1.0])
        cal = g.groupby(bins, observed=True).apply(lambda x: f"{len(x)}: {(x['err'] > 135).mean():.0%}",
                                                   include_groups=False)
        out.append("  p_flip bin -> observed flip rate   " + "; ".join(f"{k}: {v}" for k, v in cal.items()))
    return "\n".join(out)


def table_text(rel: Reliability) -> str:
    lines = [f"reliability ({rel.source}; {rel.meta})"]
    for k, by in rel.curves.items():
        for b, p in by.items():
            lines.append(f"  {k:36s} {b:14s} n={p.n:4d} use={p.use!s:5s} tau={p.tau:<4g} sd={p.sd:<4g} eps={p.eps:g}")
    for k, p in rel.directives.items():
        lines.append(f"  E1 directive {k:23s} n={p.n:4d} sd>={p.sd:g} eps={p.eps:g}")
    g = rel.geometry
    lines.append(f"  geometry: pitch = {g.pitch_slope} * gc {g.pitch_offset:+} (sd {g.pitch_sd}); "
                 f"hfov = {g.hfov_slope} * gc + {g.hfov_intercept} (sd {g.hfov_sd}); roll sd >= {g.roll_sd} "
                 f"(n={g.n})")
    return "\n".join(lines)
