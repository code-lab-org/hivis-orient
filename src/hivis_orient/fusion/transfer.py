"""Carry a sun/glint calibration from one view epoch of a camera to another.

An epoch ends when the view moves, and each epoch is calibrated on its own. Where one epoch has
an accepted calibration and another does not, the scenery both can see gives the rotation
between the two views, and with it the other epoch's yaw, pitch and roll. The lens is taken to
be the same (epochs of one image size only).

Features of day medians are matched between the epochs and turned into rays with the calibrated
lens. A turn of the camera is one rotation of all those rays, whatever their distance, so each
pair of days gives a rotation by RANSAC. A single pair can lock on to something that moved or
repeats (foliage, ripples, a second bridge pier), so several pairs of days have to agree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..evidence.base import Evidence
from ..geometry.camera import Camera, angles_from_rotation
from ..geometry.circular import angdiff, vonmises_ll
from ..ingest.epochs import _prep
from ..parallel import pmap
from .calibrate import CalibResult

NAME = "carried_calibration"
MAX_PAIRS = 40            # pairs of days compared: half the closest in time, half in season
RATIO = 0.75              # Lowe's ratio test
RAY_TOL_DEG = 1.0         # a match fits a rotation if its rays agree this well
MIN_PAIR_INLIERS = 10     # matches one pair of days needs to vote
MIN_SPREAD = 0.15         # their standard deviation across the image, as a fraction of its width
AGREE_DEG = 2.0           # pairs of days agree if their rotations differ by less than this
MIN_VOTES = 3             # agreeing pairs of days needed ...
MIN_INLIERS = 60          # ... and matches they need in total
DOMINANCE = 2.0           # they need this many times the matches of the pairs that disagree
SD_FLOOR_DEG = 1.5        # error of a transfer between two calibrated epochs (0.4 to 2.5 deg seen)
CHECK_DEG = 5.0           # two calibrated epochs contradict each other beyond this


@dataclass
class Carried:
    """An orientation carried over from epoch ``source``."""
    source: int
    camera: Camera
    sd: dict                    # yaw, pitch, roll, hfov (deg)
    turn_deg: float             # angle between the two views
    n_pairs: int                # agreeing pairs of days
    n_inliers: int
    n_compared: int
    pair_days: list = field(default_factory=list)

    def evidence(self, grid: np.ndarray) -> Evidence:
        """The yaw term (von Mises, like a calibration's)."""
        ll = vonmises_ll(grid, self.camera.yaw, self.sd["yaw"])
        return Evidence(name=NAME, available=True, ll_yaw=ll, params=self.to_dict(),
                        note=f"carried over from epoch {self.source}")

    def to_dict(self) -> dict:
        return {"source_epoch": self.source, "turn_deg": round(self.turn_deg, 2),
                "day_pairs_agreeing": self.n_pairs, "day_pairs_compared": self.n_compared,
                "n_inliers": self.n_inliers, "sd": {k: round(float(v), 2) for k, v in self.sd.items()},
                "camera": self.camera.to_dict()}


def _features(gray: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    sift = cv2.SIFT_create(2000, contrastThreshold=0.02)
    m8 = None if mask is None else cv2.erode(mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    kp, desc = sift.detectAndCompute(_prep(gray), m8)
    if desc is None or len(kp) < MIN_PAIR_INLIERS:
        return np.empty((0, 2)), None
    desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-9))      # RootSIFT
    return np.array([k.pt for k in kp], float) + 0.5, desc.astype(np.float32)


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation R that best maps unit vectors ``a`` to ``b`` (b = R a)."""
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def _angle(r1: np.ndarray, r2: np.ndarray) -> float:
    """Angle (deg) of the rotation between two rotations."""
    return float(np.degrees(np.arccos(np.clip((np.trace(r1 @ r2.T) - 1.0) / 2.0, -1.0, 1.0))))


def fit_rotation(a: np.ndarray, b: np.ndarray, n_iter: int = 1000, seed: int = 0
                 ) -> tuple[np.ndarray, np.ndarray] | None:
    """RANSAC rotation of rays ``a`` to ``b`` and its inliers, or None."""
    if len(a) < MIN_PAIR_INLIERS:
        return None
    rng = np.random.default_rng(seed)
    cos_tol = np.cos(np.radians(RAY_TOL_DEG))
    best = None
    for _ in range(n_iter):
        i = rng.choice(len(a), 2, replace=False)
        inl = np.einsum("ij,ij->i", a @ _kabsch(a[i], b[i]).T, b) > cos_tol
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(5):
        if best.sum() < MIN_PAIR_INLIERS:
            return None
        r = _kabsch(a[best], b[best])
        best = np.einsum("ij,ij->i", a @ r.T, b) > cos_tol
    return (r, best) if best.sum() >= MIN_PAIR_INLIERS else None


def _day_pairs(days_a: list, days_b: list) -> list[tuple]:
    """The pairs of days to compare: the closest in time, then the closest in season."""
    apart = {(a, b): abs((a - b).days) for a in days_a for b in days_b}
    season = {k: min(d % 365, 365 - d % 365) for k, d in apart.items()}
    near = sorted(apart, key=lambda k: (apart[k], k))[:MAX_PAIRS // 2]
    alike = [k for k in sorted(apart, key=lambda k: (season[k], apart[k], k)) if k not in set(near)]
    return near + alike[:MAX_PAIRS - len(near)]


def carry(source: int, calib: CalibResult, medians_a: dict, medians_b: dict, mask: np.ndarray | None,
          workers: int = 1) -> Carried | None:
    """The orientation of the epoch with day medians ``medians_b`` (date -> gray image), from the
    accepted calibration of epoch ``source`` with ``medians_a``. ``mask`` marks the usable pixels
    (not burned-in text, which never moves). None if the views do not match well enough."""
    pairs = _day_pairs(sorted(medians_a), sorted(medians_b))
    if not pairs:
        return None
    h, w = next(iter(medians_a.values())).shape
    cam = calib.camera.scaled(w, h)
    jobs = sorted({("a", a) for a, _ in pairs} | {("b", b) for _, b in pairs})
    feats = dict(zip(jobs, pmap(lambda k: _features((medians_a if k[0] == "a" else medians_b)[k[1]], mask),
                                jobs, workers)))

    def vote(pair):
        (ua, da), (ub, db) = feats["a", pair[0]], feats["b", pair[1]]
        if da is None or db is None:
            return None
        good = [m for m, *rest in cv2.BFMatcher().knnMatch(da, db, k=2)
                if rest and m.distance < RATIO * rest[0].distance]
        ua, ub = ua[[m.queryIdx for m in good]], ub[[m.trainIdx for m in good]]
        ra, rb = (cam.pixel_rays(u) @ cam.R.T for u in (ua, ub))          # in the camera frame
        ok = np.isfinite(ra).all(axis=1) & np.isfinite(rb).all(axis=1)
        ra, rb, ua = ra[ok], rb[ok], ua[ok]
        fit = fit_rotation(ra, rb)
        if fit is None or ua[fit[1]].std(axis=0).max() < MIN_SPREAD * w:
            return None
        return fit[0], ra[fit[1]], rb[fit[1]], pair

    votes = [v for v in pmap(vote, pairs, workers) if v is not None]
    if not votes:
        return None
    n = np.array([len(v[1]) for v in votes])
    agree = np.array([[_angle(v[0], u[0]) < AGREE_DEG for u in votes] for v in votes])
    k = int(np.argmax(agree @ n))
    a = agree[k]
    if a.sum() < MIN_VOTES or n[a].sum() < MIN_INLIERS or n[a].sum() < DOMINANCE * n[~a].sum():
        return None
    chosen = [v for v, use in zip(votes, a) if use]
    rel = _kabsch(np.vstack([v[1] for v in chosen]), np.vstack([v[2] for v in chosen]))
    r_a = calib.camera.R
    yaw, pitch, roll = angles_from_rotation(rel @ r_a)
    each = np.array([angles_from_rotation(v[0] @ r_a) for v in chosen])
    spread = {"yaw": angdiff(each[:, 0], yaw), "pitch": each[:, 1] - pitch, "roll": angdiff(each[:, 2], roll)}
    sd = {key: float(np.sqrt(np.nan_to_num(calib.sd.get(key, 0.0)) ** 2 + SD_FLOOR_DEG ** 2 + np.mean(d ** 2)))
          for key, d in spread.items()}
    sd["hfov"] = float(np.nan_to_num(calib.sd.get("hfov", 0.0)))
    c = calib.camera
    return Carried(source, Camera(yaw, pitch, roll, c.f, c.width, c.height, k1=c.k1), sd,
                   _angle(rel, np.eye(3)), int(a.sum()), int(n[a].sum()), len(pairs),
                   [tuple(map(str, v[3])) for v in chosen])
