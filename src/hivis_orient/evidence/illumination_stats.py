"""E4 – illumination statistics vs. sun position (works without sky or sun in view).

Two per-frame features from clear-sky frames:

* glare  G_t = z(sqrt(sky_sat_t)): the saturated fraction of the *sky* region rises as
  the sun approaches the optical axis (sun disc, aureole, flare). Used only when at least
  2% of the image is sky. (A whole-image veiling-glare ratio was rejected: front-lit,
  shadowless scenes are also low-contrast, which confounds it.)
* shadow S_t: fraction of ground pixels in cast shadow. The original idea was that facing
  the sun (back-lit) shows the shadowed sides of objects and shadows cast toward the camera,
  while with the sun behind the camera they are hidden (opposition effect). On the batch's
  sun-calibrated cameras the opposite holds twice as often: flare and auto-exposure lift
  the shadows when the camera faces the sun. Both signs are therefore kept as separate
  components (``shadow_pos``: more shadow facing the sun; ``shadow_neg``: less), and the
  fusion weights each by its fitted reliability (fusion/reliability.py).

For each candidate yaw (and nuisance pitch samples) let a_t be the angle between the
sun and the optical axis. Models (with sun-elevation covariates, Frisch-Waugh profiling):
    G_t ~ c + b * exp(-a_t^2 / 2 s^2),   b >= 0, s = 35 deg
    S_t ~ c + b * cos(a_t),               b >= 0 (shadow_pos) or b <= 0 (shadow_neg)
The profile log-likelihood -n_eff/2 * log(RSS) is tempered with n_eff = min(N, 2 * days)
to account for temporal autocorrelation.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from ..geometry.camera import enu_dir
from ..ingest.cache import min_channel
from .base import Context, Evidence

GLARE_SIGMA_DEG = 35.0


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 1e-9 else (np.nanstd(x) + 1e-9))


def sky_saturation(rgb: np.ndarray, sky: np.ndarray) -> float:
    return float((min_channel(rgb)[sky] >= 250).mean())


def _residualize(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(Z, y.T if y.ndim > 1 else y, rcond=None)
    fit = (Z @ beta)
    return y - (fit.T if y.ndim > 1 else fit)


def profile_rss(y: np.ndarray, X: np.ndarray, Z: np.ndarray, sign: int = 1) -> np.ndarray:
    """RSS of y ~ Z + b*X[k] with sign*b >= 0, for each row k of X (K,N). Returns (RSS (K,),
    unconstrained b (K,))."""
    yr = _residualize(y, Z)
    Xr = _residualize(X, Z)
    xy = Xr @ yr
    xx = np.einsum("kn,kn->k", Xr, Xr)
    yy = yr @ yr
    b = np.where(xx > 1e-12, xy / np.maximum(xx, 1e-12), 0.0)
    return np.where(sign * b > 0, yy - b * xy, yy), b


def run(ctx: Context, min_sun_el: float = 3.0) -> Evidence:
    fr = ctx.frames.reset_index(drop=True)
    sel = np.flatnonzero(ctx.clear & (fr["sun_el"].to_numpy() > min_sun_el))
    if len(sel) < 20:
        return Evidence("E4_illumination_stats", False, note=f"only {len(sel)} clear daylight frames")
    sky = ctx.masks.sky & ~ctx.masks.static_sat
    use_glare = sky.mean() >= 0.02
    G = None
    if use_glare:
        G = robust_z(np.sqrt(np.array([sky_saturation(ctx.rgb[i], sky) for i in sel])))
        use_glare = bool(np.isfinite(G).all() and np.nanstd(G) > 1e-6)
    S = ctx.shading.shadow_frac[sel].astype(float)
    el = fr["sun_el"].to_numpy()[sel]
    az = fr["sun_az"].to_numpy()[sel]
    Z = np.column_stack([np.ones_like(el), el / 90.0, 1.0 / np.tan(np.radians(np.clip(el, 3, 89))) / 10.0])
    sun = enu_dir(az, el)                                    # (N,3)
    n_days = fr.loc[sel, "date_local"].nunique()
    n_eff = float(min(len(sel), 2 * n_days))

    grid = ctx.grid
    pitches, lw = ctx.prior.pitch_samples(5)
    ll_g_all, ll_s_all, ll_n_all, bg, bs = [], [], [], [], []
    for p in pitches:
        axis = enu_dir(grid, np.full_like(grid, p))          # (Y,3)
        cosa = np.clip(axis @ sun.T, -1, 1)                  # (Y,N)
        a = np.degrees(np.arccos(cosa))
        Xg = np.exp(-0.5 * (a / GLARE_SIGMA_DEG) ** 2)
        if use_glare:
            rss_g, b_g = profile_rss(G, Xg, Z)
        else:
            rss_g, b_g = np.ones(len(grid)), np.zeros(len(grid))
        rss_s, b_s = profile_rss(S, cosa, Z)
        rss_n, _ = profile_rss(S, cosa, Z, sign=-1)
        ll_g_all.append(-0.5 * n_eff * np.log(rss_g / len(sel) + 1e-12))
        ll_s_all.append(-0.5 * n_eff * np.log(rss_s / len(sel) + 1e-12))
        ll_n_all.append(-0.5 * n_eff * np.log(rss_n / len(sel) + 1e-12))
        bg.append(b_g)
        bs.append(b_s)
    ll_g = logsumexp(np.array(ll_g_all) + lw[:, None], axis=0)
    ll_s = logsumexp(np.array(ll_s_all) + lw[:, None], axis=0)
    ll_n = logsumexp(np.array(ll_n_all) + lw[:, None], axis=0)
    components = {"shadow_pos": ll_s - ll_s.max(), "shadow_neg": ll_n - ll_n.max()}
    if use_glare:
        components["glare"] = ll_g - ll_g.max()
    # default combination (plots, and fusion without a reliability table): glare and the
    # sign of the shadow term that the sun-calibrated cameras support
    ll = ll_g + ll_n
    k = int(np.argmax(ll))
    diag = {
        "frames": sel.tolist(), "glare": None if G is None or not use_glare else G.tolist(),
        "shadow": S.tolist(),
        "sun_az": az.tolist(), "sun_el": el.tolist(),
        "ll_glare": (ll_g - ll_g.max()).tolist(), "ll_shadow": (ll_n - ll_n.max()).tolist(),
    }
    params = {
        "n_frames": int(len(sel)), "n_days": int(n_days), "n_eff": n_eff,
        "glare_used": use_glare,
        "peak_yaw_glare_deg": float(grid[int(np.argmax(ll_g))]) if use_glare else None,
        "peak_yaw_shadow_deg": float(grid[int(np.argmax(ll_n))]),
        "peak_yaw_shadow_pos_deg": float(grid[int(np.argmax(ll_s))]),
        "glare_amplitude_at_peak": float(np.array(bg)[len(pitches) // 2][k]),
        "shadow_amplitude_at_peak": float(np.array(bs)[len(pitches) // 2][k]),
    }
    return Evidence("E4_illumination_stats", True, ll_yaw=ll, params=params, diagnostics=diag,
                    components=components,
                    note=f"{len(sel)} clear frames over {n_days} days")
