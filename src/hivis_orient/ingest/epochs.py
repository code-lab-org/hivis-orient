"""Split a camera's history into stable view epochs (detects bumps / re-aims / replacements)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Alignment:
    ok: bool
    inliers: int
    shift_frac: float      # translation as a fraction of image width
    rotation_deg: float
    scale: float


@dataclass
class Epoch:
    index: int
    days: list = field(default_factory=list)     # in the order added; days[0] is the reference

    @property
    def start(self):
        return min(self.days) if self.days else None

    @property
    def end(self):
        return max(self.days) if self.days else None


def _prep(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(g)


def orb_features(gray: np.ndarray, mask: np.ndarray | None = None) -> tuple:
    """ORB (keypoints, descriptors, image shape) of a grayscale image, for :func:`align`."""
    orb = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
    m8 = None if mask is None else (mask > 0).astype(np.uint8) * 255
    kp, desc = orb.detectAndCompute(_prep(gray), m8)
    return kp, desc, gray.shape


def align(a: tuple, b: tuple) -> Alignment:
    """RANSAC similarity alignment of two images given their :func:`orb_features`."""
    (ka, da, shape), (kb, db, _) = a, b
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return Alignment(False, 0, np.inf, np.inf, np.nan)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(da, db, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.8 * rest[0].distance]
    if len(good) < 8:
        return Alignment(False, len(good), np.inf, np.inf, np.nan)
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return Alignment(False, 0, np.inf, np.inf, np.nan)
    n_in = int(inl.sum())
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    # displacement of the image centre
    h, w = shape[:2]
    c = np.array([w / 2, h / 2, 1.0])
    shift = float(np.linalg.norm(M @ c - c[:2]) / w)
    return Alignment(n_in >= 15, n_in, shift, rot, scale)


def same_view(al: Alignment, max_shift: float = 0.02, max_rot: float = 1.0, max_scale: float = 0.02) -> bool:
    return (al.ok and al.shift_frac <= max_shift and abs(al.rotation_deg) <= max_rot
            and abs(al.scale - 1.0) <= max_scale)


def detect_epochs(day_medians: dict, mask: np.ndarray | None = None) -> tuple[list[Epoch], dict]:
    """Group days (sorted keys of `day_medians`, gray uint8 images) into view epochs.

    A day joins the current epoch if it aligns with that epoch's reference; otherwise
    it joins an earlier epoch it matches (camera returned to a previous view) or
    starts a new epoch.

    Alignment failures (snow, foliage, fog, night-like exposure) are *not* evidence of a
    moved camera: a new epoch starts only when an alignment succeeds with a transform
    that is clearly different. Days that cannot be aligned to anything join the current
    epoch and are flagged ``unverified``.
    """
    epochs: list[Epoch] = []
    diag: dict = {}
    feats = {day: orb_features(img, mask) for day, img in day_medians.items()}
    for day in sorted(day_medians):
        if not epochs:
            epochs.append(Epoch(index=0, days=[day]))
            diag[str(day)] = {"epoch": 0, "status": "first"}
            continue
        best: tuple[Alignment, Epoch] | None = None
        placed = False
        for ep in [epochs[-1]] + epochs[:-1][::-1]:
            # compare with the epoch reference and its most recent days (seasonally closer)
            for ref in dict.fromkeys([ep.days[0], *ep.days[-3:]]):
                al = align(feats[ref], feats[day])
                if best is None or al.inliers > best[0].inliers:
                    best = (al, ep)
                if same_view(al):
                    ep.days.append(day)
                    diag[str(day)] = {"epoch": ep.index, "status": "aligned", "inliers": al.inliers,
                                      "shift": al.shift_frac, "rot": al.rotation_deg, "scale": al.scale}
                    placed = True
                    break
            if placed:
                break
        if placed:
            continue
        al, _ = best
        if al.ok and al.inliers >= 30:
            ep = Epoch(index=len(epochs), days=[day])
            epochs.append(ep)
            diag[str(day)] = {"epoch": ep.index, "status": "view_change", "inliers": al.inliers,
                              "shift": al.shift_frac, "rot": al.rotation_deg, "scale": al.scale}
        else:
            epochs[-1].days.append(day)
            diag[str(day)] = {"epoch": epochs[-1].index, "status": "unverified", "inliers": al.inliers}
    return epochs, diag
