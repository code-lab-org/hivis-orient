"""Circular statistics on an azimuth grid."""
from __future__ import annotations

import numpy as np


def wrap360(a):
    return np.mod(a, 360.0)


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def angdiff(a, b):
    """Smallest absolute angular difference in degrees."""
    return np.abs(wrap180(np.asarray(a) - np.asarray(b)))


def yaw_grid(step: float = 1.0) -> np.ndarray:
    return np.arange(0.0, 360.0, step)


def vonmises_ll(grid_deg: np.ndarray, mu_deg: float, sigma_deg: float) -> np.ndarray:
    """Unnormalised von Mises log-likelihood with kappa ~ 1/sigma^2."""
    kappa = 1.0 / np.radians(sigma_deg) ** 2
    return kappa * (np.cos(np.radians(grid_deg - mu_deg)) - 1.0)


def normalize_ll(ll: np.ndarray) -> np.ndarray:
    ll = np.asarray(ll, dtype=float)
    return ll - np.nanmax(ll)


def posterior(ll: np.ndarray) -> np.ndarray:
    p = np.exp(normalize_ll(ll))
    p = np.nan_to_num(p)
    s = p.sum()
    return p / s if s > 0 else np.full_like(p, 1.0 / len(p))


def circ_mean(angles_deg, weights=None) -> float:
    a = np.radians(np.asarray(angles_deg, dtype=float))
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=float)
    return float(np.degrees(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())) % 360.0)


def circ_std(angles_deg, weights=None) -> float:
    a = np.radians(np.asarray(angles_deg, dtype=float))
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=float)
    R = np.hypot((w * np.sin(a)).sum(), (w * np.cos(a)).sum()) / w.sum()
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(R, 1e-12)))))


def credible_arc(grid_deg: np.ndarray, p: np.ndarray, mass: float) -> tuple[float, float, float]:
    """Contiguous arc around the MAP holding `mass` probability. Returns (lo, hi, halfwidth)."""
    n = len(p)
    step = grid_deg[1] - grid_deg[0]
    i = int(np.argmax(p))
    lo = hi = i
    acc = p[i]
    while acc < mass and (hi - lo + 1) < n:
        pl, ph = p[(lo - 1) % n], p[(hi + 1) % n]
        if pl >= ph:
            lo -= 1
            acc += pl
        else:
            hi += 1
            acc += ph
    lo_deg = float(grid_deg[lo % n])
    hi_deg = float(grid_deg[hi % n])
    return lo_deg, hi_deg, float((hi - lo + 1) * step / 2.0)


def information(ll: np.ndarray) -> float:
    """KL divergence (nats) of the normalised likelihood from uniform: 0 = uninformative."""
    p = posterior(ll)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] * len(p))))


def smooth_ll(ll: np.ndarray, grid_deg: np.ndarray, sigma_deg: float) -> np.ndarray:
    """Log of the likelihood circularly convolved with a von Mises kernel (systematic error floor)."""
    if sigma_deg <= 0:
        return ll
    step = grid_deg[1] - grid_deg[0]
    lag = np.arange(len(grid_deg)) * step
    k = np.exp(vonmises_ll(lag, 0.0, sigma_deg))
    k /= k.sum()
    L = np.exp(normalize_ll(ll))
    conv = np.real(np.fft.ifft(np.fft.fft(L) * np.fft.fft(k)))
    return np.log(np.maximum(conv, 1e-300))
