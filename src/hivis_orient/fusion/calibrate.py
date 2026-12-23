"""Robust camera calibration from sun / glint observations.

Each observation pairs a pixel (u, v) with a known world direction: the sun
(az, el) or, for glint, its mirror (az, -el). 'unknown' detections may be either; the
better-fitting interpretation is used. Parameters: yaw, pitch, roll, log f.
RANSAC (single-observation hypotheses over a focal-length sweep) finds a consistent
subset; scipy least_squares refines it, with a soft-L1 loss on the observations and weak
Gaussian priors that stay quadratic (outside the robust loss, so they are never discounted).
Residuals are angular (unit-vector differences, ~radians) so points behind the camera
remain well behaved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..evidence.base import GeometryPrior
from ..geometry.camera import Camera, enu_dir, focal_from_hfov, rotations

SIGMA_DEG = {"sun": 0.4, "glint": 1.2, "unknown": 0.8}


@dataclass
class CalibResult:
    accepted: bool
    camera: Camera | None
    sd: dict = field(default_factory=dict)          # yaw, pitch, roll, hfov standard deviations
    n_obs: int = 0
    n_inliers: int = 0
    rms_deg: float = float("nan")
    inliers: pd.DataFrame | None = None
    reason: str = ""
    null_max_inliers: int | None = None
    track_pairs: int = 0                  # consecutive same-day inlier pairs with visible sun motion
    track_coherence: float = float("nan") # share of those whose image motion follows the prediction

    def to_dict(self) -> dict:
        d = {"accepted": self.accepted, "n_obs": self.n_obs, "n_inliers": self.n_inliers,
             "null_max_inliers": self.null_max_inliers, "track_pairs": self.track_pairs,
             "track_coherence": self.track_coherence,
             "rms_deg": self.rms_deg, "reason": self.reason, "sd": self.sd}
        if self.camera is not None:
            d["camera"] = self.camera.to_dict()
        return d


def build_observations(*frames: pd.DataFrame) -> pd.DataFrame:
    """Combine detection tables into rows with target directions. 'unknown' -> two rows."""
    rows = []
    for df in frames:
        if df is None or df.empty:
            continue
        for r in df.itertuples():
            kinds = ["sun", "glint"] if r.kind == "unknown" else [r.kind]
            for k in kinds:
                el = r.sun_el if k == "sun" else -r.sun_el
                rows.append({"u": r.u, "v": r.v, "t_az": r.sun_az, "t_el": el, "kind": k,
                             "s_az": r.sun_az, "s_el": r.sun_el,
                             "src_kind": r.kind, "group": f"{r.kind}:{r.frame}:{r.u:.1f}",
                             "time": r.time, "sigma_deg": SIGMA_DEG[r.kind if r.kind != "unknown" else "unknown"]})
    return pd.DataFrame(rows)


# division model; -0.35 (sized for the old polynomial model) stopped four wide pilot lenses.
# At k1 = -0.6 a 110-deg 4:3 frame still has a ray at every pixel (corner r_d ~1.0 < 1/sqrt(0.6))
K1_BOUNDS = (-0.6, 0.15)
K1_PRIOR_SD = 0.08
MIN_INLIERS_K1 = 20


HFOV_HYPOTHESES = (45.0, 60.0, 75.0, 90.0, 110.0)

# Sun-track check. A real sun or glint track moves through the image the way the sun moves;
# isolated detections (one per day, or glitter far apart in time) only test positions, which a
# flexible camera (roll, f, k1) can fit by chance even when the permutation null is beaten.
TRACK_MAX_GAP_H = 2.0      # consecutive detections further apart in time are not a pair
TRACK_MIN_MOVE = 0.02      # predicted motion of at least this fraction of the image width
TRACK_COS_MIN = 0.5        # a pair "follows" the sun if observed and predicted motion agree this well
TRACK_MIN_PAIRS = 4
TRACK_MIN_COHERENCE = 0.7


def _camera(x, W, H) -> Camera:
    return Camera(float(x[0]), float(x[1]), float(x[2]), float(np.exp(x[3])), W, H,
                  k1=float(x[4]) if len(x) > 4 else 0.0)


def _angles(cos_ang: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(cos_ang, -1, 1)))


def angular_errors(cam: Camera, obs: pd.DataFrame) -> np.ndarray:
    """Angle (deg) between each observation's pixel ray and its target direction."""
    rays = cam.pixel_rays(obs[["u", "v"]].to_numpy())
    d = enu_dir(obs["t_az"].to_numpy(), obs["t_el"].to_numpy())
    return _angles((rays * d).sum(axis=1))


def track_coherence(ib: pd.DataFrame, cam: Camera) -> tuple[int, float]:
    """(pairs, coherence) for inliers ``ib``: consecutive same-day, same-kind detections whose
    predicted image motion is visible; coherence is the share whose observed motion points the
    same way (cosine > ``TRACK_COS_MIN``)."""
    if ib is None or len(ib) < 2:
        return 0, float("nan")
    t = pd.to_datetime(ib["time"], utc=True)
    uv_p, _ = cam.project_dirs(enu_dir(ib["t_az"].to_numpy(float), ib["t_el"].to_numpy(float)))
    df = pd.DataFrame({"t": t.to_numpy(), "day": t.dt.date.to_numpy(), "kind": ib["kind"].to_numpy(),
                       "u": ib["u"].to_numpy(float), "v": ib["v"].to_numpy(float),
                       "up": uv_p[:, 0], "vp": uv_p[:, 1]}).sort_values("t")
    cos = []
    for _, g in df.groupby(["day", "kind"], sort=False):
        if len(g) < 2:
            continue
        gap = np.diff(g["t"].to_numpy()).astype("timedelta64[s]").astype(float) / 3600
        dp = np.diff(g[["up", "vp"]].to_numpy(), axis=0)
        do = np.diff(g[["u", "v"]].to_numpy(), axis=0)
        mp, mo = np.hypot(*dp.T), np.hypot(*do.T)
        use = (gap <= TRACK_MAX_GAP_H) & np.isfinite(mp) & (mp >= TRACK_MIN_MOVE * cam.width)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = (dp * do).sum(axis=1) / (mp * np.maximum(mo, 1e-6))
        cos.extend(c[use].tolist())
    if not cos:
        return 0, float("nan")
    return len(cos), float(np.mean(np.asarray(cos) > TRACK_COS_MIN))


class _ObsArrays:
    """The observation table as numpy arrays, built once per :func:`calibrate` call.

    The RANSAC loop scores thousands of hypotheses; reading DataFrame columns and running
    a pandas groupby for each one dominated the run time.
    """

    def __init__(self, obs: pd.DataFrame):
        self.uv = obs[["u", "v"]].to_numpy(float)
        self.t_az = obs["t_az"].to_numpy(float)
        self.t_el = obs["t_el"].to_numpy(float)
        self.d = enu_dir(self.t_az, self.t_el)
        self.sig = np.radians(obs["sigma_deg"].to_numpy(float))
        _, gid = np.unique(obs["group"].astype(str).to_numpy(), return_inverse=True)
        self.gid = gid.reshape(-1)
        self.order = np.argsort(self.gid, kind="stable")
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.gid[self.order]) != 0])
        self.shared = len(self.starts) < len(self.gid)     # some detection has 2 readings

    def errors(self, cam: Camera) -> np.ndarray:
        return _angles((cam.pixel_rays(self.uv) * self.d).sum(axis=1))

    def best_per_group(self, err: np.ndarray, tol: float) -> np.ndarray:
        """Inlier mask (same shape as ``err``, last axis = observations) allowing at most
        one interpretation per detection group."""
        inl = err < tol
        if not self.shared:
            return inl
        e = np.where(inl, err, np.inf)
        best = np.minimum.reduceat(e[..., self.order], self.starts, axis=-1)
        return inl & (e == best[..., self.gid])


def _hypothesis_counts(A: _ObsArrays, idx: np.ndarray, f0: float, roll: float, W: int, H: int,
                       tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-observation hypotheses (yaw, pitch) at focal ``f0`` and their inlier counts."""
    cx, cy = (W - 1) / 2, (H - 1) / 2
    u, v, t_az, t_el = A.uv[idx, 0], A.uv[idx, 1], A.t_az[idx], A.t_el[idx]
    yaw = (t_az - np.degrees(np.arctan2(u - cx, f0)) / np.maximum(np.cos(np.radians(t_el)), 0.2)) % 360
    pitch = t_el + np.degrees(np.arctan2(v - cy, f0))
    R = rotations(yaw, pitch, roll)                                             # (M,3,3)
    rc = np.column_stack([(A.uv[:, 0] - cx) / f0, (A.uv[:, 1] - cy) / f0, np.ones(len(A.uv))])
    rc /= np.linalg.norm(rc, axis=1, keepdims=True)                             # (N,3), k1 = 0
    err = _angles(np.einsum("nj,mjk,nk->mn", rc, R, A.d, optimize=True))      # (M,N)
    return A.best_per_group(err, tol).sum(axis=1), yaw, pitch


ROBUST_SCALE = 2.0      # soft-L1 scale of the observation residuals (units of sigma)


def soft_l1(r: np.ndarray, scale: float = ROBUST_SCALE) -> np.ndarray:
    """Signed residual whose square is the soft-L1 cost: rho(r) = 2 c^2 (sqrt(1 + (r/c)^2) - 1).
    Equal to r for |r| << c and growing like sqrt(|r|) beyond it."""
    z = (np.asarray(r, float) / scale) ** 2
    return np.sign(r) * scale * np.sqrt(2.0 * (np.sqrt(1.0 + z) - 1.0))


def _fit(A: _ObsArrays, sel: np.ndarray, x0, W, H, prior: GeometryPrior, fit_k1: bool = False):
    """Robust fit of (yaw, pitch, roll, log f, k1) to observations ``sel`` (bool mask);
    k1 is held at 0 unless fit_k1. The robust loss applies to the observations only: the
    prior terms stay Gaussian, so a prior cannot be discounted as an outlier (with the loss
    on everything, roll could drift ~10 deg from a 3 deg prior at little cost)."""
    uv, d = A.uv[sel], A.d[sel]
    sig = A.sig[sel][:, None]
    # HFOV prior on the true field of view (through the lens model), in log pinhole-focal
    # units so it is the same as a log f prior when k1 = 0
    lf0 = np.log(focal_from_hfov(prior.hfov, W))
    lf_sd = abs(np.log(focal_from_hfov(max(prior.hfov - prior.hfov_sd, 5), W)) - lf0)

    def resid(x):
        cam = _camera(x, W, H)
        r = (cam.pixel_rays(uv) - d) / sig
        # pixels with no ray (beyond 90 deg off-axis for the division model) are charged
        # the largest possible unit-vector difference (2) so the solver stays finite
        r = np.where(np.isfinite(r), r, 2.0 / sig)
        pri = np.array([(x[1] - prior.pitch) / max(prior.pitch_sd, 1e-3),
                        (x[2] - prior.roll) / max(prior.roll_sd, 1e-3),
                        (np.log(focal_from_hfov(min(cam.hfov, 179.0), W)) - lf0) / max(lf_sd, 1e-3),
                        x[4] / (K1_PRIOR_SD if fit_k1 else 1e-4)])
        return np.concatenate([soft_l1(r.ravel()), pri])

    x0 = np.r_[np.asarray(x0, float)[:4], (x0[4] if len(x0) > 4 else 0.0) if fit_k1 else 0.0]
    x0[4] = np.clip(x0[4], *K1_BOUNDS)
    lb = [-np.inf, -89.0, -45.0, -np.inf, K1_BOUNDS[0]]
    ub = [np.inf, 89.0, 45.0, np.inf, K1_BOUNDS[1]]
    x0[1] = np.clip(x0[1], -88.9, 88.9)
    x0[2] = np.clip(x0[2], -44.9, 44.9)
    res = least_squares(resid, x0, loss="linear", x_scale=[5, 5, 2, 0.1, 0.05],
                        bounds=(lb, ub))
    return res


def permuted(obs: pd.DataFrame, rng) -> pd.DataFrame:
    """Null data: re-pair detections (pixels) with sun positions/times of other detections."""
    groups = obs["group"].unique()
    first = obs.drop_duplicates("group").set_index("group")
    perm = dict(zip(groups, rng.permutation(groups)))
    src = first.loc[[perm[g] for g in obs["group"]], ["s_az", "s_el", "time"]].to_numpy()
    out = obs.copy()
    out["s_az"], out["s_el"], out["time"] = src[:, 0].astype(float), src[:, 1].astype(float), src[:, 2]
    out["t_az"] = out["s_az"]
    out["t_el"] = np.where(out["kind"] == "glint", -out["s_el"], out["s_el"])
    return out


def calibrate(obs: pd.DataFrame, W: int, H: int, prior: GeometryPrior,
              min_inliers: int = 5, tol_deg: float = 3.0, seed: int = 0,
              null_trials: int = 5) -> CalibResult:
    """Fit the camera to sun/glint observations.

    Acceptance requires (a) the geometric/consistency gates below and (b) a permutation
    null test: the inlier count must clearly exceed the best count obtained after
    randomly re-pairing detections with sun positions (``null_trials`` times). The null
    adapts to each scene's clutter (static highlights, clouds, glitter) and to the number
    of detections, which a fixed inlier threshold cannot.
    """
    if obs is None or obs.empty:
        return CalibResult(False, None, reason="no observations")
    obs = obs.reset_index(drop=True)
    n_groups = obs["group"].nunique()
    if n_groups < min_inliers:
        return CalibResult(False, None, n_obs=n_groups, reason="too few observations")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(obs))
    if len(idx) > 400:
        idx = rng.choice(idx, 400, replace=False)
    A = _ObsArrays(obs)

    # --- RANSAC over single-observation hypotheses and an HFOV sweep -------------
    hyps = []
    for hf in HFOV_HYPOTHESES:
        f0 = focal_from_hfov(hf, W)
        counts, yaws, pitches = _hypothesis_counts(A, idx, f0, prior.roll, W, H, 2 * tol_deg)
        hyps.extend(zip(counts.tolist(), yaws.tolist(), pitches.tolist(), [f0] * len(idx)))
    hyps.sort(key=lambda h: -h[0])

    best = None
    tried = set()
    for n_in, yaw, pitch, f0 in hyps[:15]:
        key = (round(yaw / 3), round(pitch / 3), round(f0 / 20))
        if key in tried or n_in < 3:
            continue
        tried.add(key)
        x = np.array([yaw, pitch, prior.roll, np.log(f0), 0.0])
        inl = A.best_per_group(A.errors(_camera(x, W, H)), 2 * tol_deg)
        res, fitted = None, None
        for it in range(4):
            if inl.sum() < 3:
                break
            res = _fit(A, inl, x, W, H, prior, fit_k1=inl.sum() >= MIN_INLIERS_K1)
            x, fitted = res.x, inl
            # the first pass gathers inliers at twice the tolerance; stop only once the
            # set selected at the final tolerance is stable
            new = A.best_per_group(A.errors(_camera(x, W, H)), tol_deg if it >= 1 else 2 * tol_deg)
            if it >= 1 and np.array_equal(new, inl):
                break
            inl = new
        if res is None or inl.sum() < 3:
            continue
        if not np.array_equal(inl, fitted):
            # iterations ran out: refit so the parameters and covariance match `inl`
            res = _fit(A, inl, x, W, H, prior, fit_k1=inl.sum() >= MIN_INLIERS_K1)
            x = res.x
        err = A.errors(_camera(x, W, H))
        score = (int(inl.sum()), -float(np.nanmedian(err[inl])))
        if best is None or score > best[0]:
            best = (score, x, inl, res)
    if best is None:
        return CalibResult(False, None, n_obs=n_groups, reason="no consistent hypothesis")

    _, x, inl, res = best
    x[0] %= 360.0
    cam = _camera(x, W, H)
    err = A.errors(cam)
    ib = obs[inl].copy()
    ib["err_deg"] = err[inl]
    n_in = int(ib["group"].nunique())
    span_h = (pd.to_datetime(ib["time"]).max() - pd.to_datetime(ib["time"]).min()).total_seconds() / 3600
    n_days = pd.to_datetime(ib["time"]).dt.date.nunique()
    az_span = float(np.ptp(ib["t_az"])) if n_in else 0.0
    rms = float(np.sqrt(np.mean(ib["err_deg"] ** 2)))

    # covariance from the Jacobian (includes priors), inflated by reduced chi^2
    try:
        J = res.jac
        dof = max(1, J.shape[0] - J.shape[1])
        s2 = max(1.0, 2 * res.cost / dof)
        cov = np.linalg.pinv(J.T @ J) * s2
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        # true HFOV depends on log f and k1: propagate their joint covariance numerically
        g = np.zeros(2)
        for j, h in ((0, 1e-4), (1, 1e-4)):
            xp, xm = x.copy(), x.copy()
            xp[3 + j] += h
            xm[3 + j] -= h
            g[j] = (_camera(xp, W, H).hfov - _camera(xm, W, H).hfov) / (2 * h)
        dh = float(np.sqrt(max(g @ cov[3:5, 3:5] @ g, 0.0)))
        sds = {"yaw": float(sd[0]), "pitch": float(sd[1]), "roll": float(sd[2]), "hfov": dh}
    except Exception:  # noqa: BLE001
        sds = {}

    glint_frac = float((ib["kind"] == "glint").mean()) if n_in else 0.0
    # Two acceptance tiers. Small sets must fit tightly; large sets spread over several days
    # and a wide range of solar azimuth are themselves strong protection against a chance
    # alignment, so they tolerate more centroid noise (flare, glitter, residual distortion).
    rms_max = 1.0 + 1.0 * glint_frac        # glint centroids are noisier than the sun's disc
    strict = n_in >= min_inliers and (n_days >= 2 or span_h >= 1.5) and az_span >= 5.0 and rms < rms_max
    broad_max = rms_max + 0.5
    broad = n_in >= 8 and n_days >= 3 and az_span >= 10.0 and rms < broad_max
    ok = strict or broad
    if broad and not strict:
        rms_max = broad_max
    null_max = None
    if ok and null_trials > 0 and "s_az" in obs.columns:
        nrng = np.random.default_rng(seed + 1)
        null_counts = [calibrate(permuted(obs, nrng), W, H, prior, min_inliers, tol_deg, seed + 2 + k,
                                 null_trials=0).n_inliers for k in range(null_trials)]
        null_max = int(max(null_counts))
        ok = n_in >= max(1.5 * null_max, null_max + 4)
    pairs, coh = track_coherence(ib, cam)
    tracked = pairs >= TRACK_MIN_PAIRS and coh >= TRACK_MIN_COHERENCE
    if null_trials > 0:          # the nested null fits only count inliers
        ok = ok and tracked
    reason = "" if ok else (
        f"inliers={n_in} days={n_days} span_h={span_h:.1f} az_span={az_span:.1f} rms={rms:.2f} "
        f"(max {rms_max:.2f}) null_max_inliers={null_max} track_pairs={pairs} "
        f"track_coherence={coh:.2f}" + ("" if tracked else " (no coherent sun track)"))
    out = CalibResult(ok, cam, sds, n_groups, n_in, rms, ib, reason)
    out.null_max_inliers = null_max
    out.track_pairs, out.track_coherence = pairs, coh
    return out
