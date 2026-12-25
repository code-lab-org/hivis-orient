"""Pinhole camera model in a local East-North-Up (ENU) world frame.

Conventions
-----------
* Azimuth: degrees clockwise from true north. Elevation: degrees above horizontal.
* ``yaw``   – azimuth of the optical axis.
* ``pitch`` – elevation of the optical axis (negative = looking down).
* ``roll``  – rotation about the optical axis. Positive roll makes the horizon
  appear rotated clockwise in the image (descending to the right).
* Camera frame: x right, y down, z forward. Pixel (u, v) has origin top-left.
* Focal length ``f`` is in pixels of an image ``width`` x ``height``; the
  principal point is the image centre.
* Lens distortion: one-parameter division model (Fitzgibbon 2001),
  x_n = x_d / (1 + k1 r_d^2) in normalised coordinates, k1 < 0 for barrel. To first
  order k1 equals the coefficient of the polynomial model x_d = x_n (1 + k1 r_n^2), but
  the polynomial folds back on itself at r_n^2 = -1/(3 k1), which for the k1 fitted to
  HIVIS lenses (about -0.2) lies inside the frame. The division model maps every
  direction less than 90 deg off-axis to a pixel and back (closed form both ways); only
  pixels at r_d^2 >= -1/k1 (90 deg or more off-axis) have no ray. For k1 > 0
  (pincushion) the valid region is r_d^2 <= 1/k1.
* ``hfov`` / ``vfov`` are the true angles subtended by the image width / height through
  the lens model (equal to the pinhole value when k1 = 0); ``from_hfov`` inverts them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np


def enu_dir(az_deg, el_deg) -> np.ndarray:
    """Unit ENU vector(s) for azimuth/elevation in degrees. Shape (..., 3)."""
    az = np.radians(np.asarray(az_deg, dtype=float))
    el = np.radians(np.asarray(el_deg, dtype=float))
    ce = np.cos(el)
    return np.stack([np.sin(az) * ce, np.cos(az) * ce, np.sin(el)], axis=-1)


def az_el(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v, dtype=float)
    az = np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0
    el = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return az, el


def rotations(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    """World(ENU)->camera rotations for broadcastable angle arrays. Shape (..., 3, 3);
    rows are camera x(right), y(down), z(forward) in world."""
    psi, th, phi = np.broadcast_arrays(*(np.radians(np.asarray(a, dtype=float))
                                         for a in (yaw_deg, pitch_deg, roll_deg)))
    sp, cp, st, ct = np.sin(psi), np.cos(psi), np.sin(th), np.cos(th)
    sf, cf = np.sin(phi)[..., None], np.cos(phi)[..., None]
    fwd = np.stack([sp * ct, cp * ct, st], axis=-1)
    right0 = np.stack([cp, -sp, np.zeros_like(psi)], axis=-1)
    up0 = np.stack([-sp * st, -cp * st, ct], axis=-1)          # right0 x fwd
    right = cf * right0 + sf * up0
    up = -sf * right0 + cf * up0
    return np.stack([right, -up, fwd], axis=-2)


def rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """World(ENU)->camera rotation; rows are camera x(right), y(down), z(forward) in world.

    The same arithmetic as :func:`rotations` without its array handling: the calibration calls this
    thousands of times per camera."""
    psi, th, phi = np.radians(float(yaw_deg)), np.radians(float(pitch_deg)), np.radians(float(roll_deg))
    sp, cp, st, ct, sf, cf = np.sin(psi), np.cos(psi), np.sin(th), np.cos(th), np.sin(phi), np.cos(phi)
    ux, uy = -sp * st, -cp * st
    return np.array([[cf * cp + sf * ux, cf * -sp + sf * uy, cf * 0.0 + sf * ct],
                     [-(-sf * cp + cf * ux), -(-sf * -sp + cf * uy), -(-sf * 0.0 + cf * ct)],
                     [sp * ct, cp * ct, st]])


def angles_from_rotation(r: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees of a world->camera rotation (inverse of :func:`rotation`)."""
    yaw, pitch = (float(x) for x in az_el(r[2]))
    level = rotation(yaw, pitch, 0.0)
    return yaw, pitch, float(np.degrees(np.arctan2(-(r[0] @ level[1]), r[0] @ level[0])))


def undistort_radius(rd, k1: float) -> np.ndarray:
    """Undistorted normalised radius r_n = r_d / (1 + k1 r_d^2) (division model).

    NaN where the pixel has no ray: k1 < 0 and r_d^2 >= -1/k1 (90 deg or more off-axis),
    or k1 > 0 and r_d^2 > 1/k1 (past the maximum of the pincushion mapping)."""
    rd = np.asarray(rd, dtype=float)
    if not k1:
        return rd.copy()
    den = 1.0 + k1 * rd ** 2
    ok = den > 0 if k1 < 0 else k1 * rd ** 2 <= 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, rd / den, np.nan)


def distort_radius(rn, k1: float) -> np.ndarray:
    """Distorted normalised radius for undistorted radius r_n (inverse of
    :func:`undistort_radius`): the root of k1 r_n r_d^2 - r_d + r_n = 0 that tends to r_n
    as k1 -> 0. NaN for k1 > 0 and r_n > 1 / (2 sqrt(k1)), which the model cannot reach."""
    rn = np.asarray(rn, dtype=float)
    if not k1:
        return rn.copy()
    disc = 1.0 - 4.0 * k1 * rn ** 2
    with np.errstate(invalid="ignore"):
        return np.where(disc >= 0, 2.0 * rn / (1.0 + np.sqrt(np.where(disc >= 0, disc, 0.0))), np.nan)


def _half_angle(half_px: float, f: float, k1: float) -> float:
    """Angle (deg) off-axis of the image point ``half_px`` pixels from the centre."""
    rd = float(half_px / f)
    k = k1 * (rd * rd)
    if (k1 < 0 and 1.0 + k <= 0) or (k1 > 0 and k > 1.0):      # no ray there (see undistort_radius)
        return 90.0
    return float(np.degrees(np.arctan(rd / (1.0 + k))))


def focal_from_hfov(hfov_deg: float, width: float) -> float:
    return (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)


def hfov_from_focal(f: float, width: float) -> float:
    return float(np.degrees(2.0 * np.arctan((width / 2.0) / f)))


@dataclass
class Camera:
    yaw: float
    pitch: float
    roll: float
    f: float
    width: int
    height: int
    k1: float = 0.0

    @classmethod
    def from_hfov(cls, yaw, pitch, roll, hfov_deg, width, height, k1=0.0) -> "Camera":
        """Camera whose image width subtends ``hfov_deg`` through the lens model."""
        rd = float(distort_radius(np.tan(np.radians(hfov_deg) / 2.0), k1))
        f = (width / 2.0) / rd if np.isfinite(rd) and rd > 0 else focal_from_hfov(hfov_deg, width)
        return cls(yaw, pitch, roll, f, width, height, k1)

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    @property
    def hfov(self) -> float:
        return 2.0 * _half_angle(self.width / 2.0, self.f, self.k1)

    @property
    def vfov(self) -> float:
        return 2.0 * _half_angle(self.height / 2.0, self.f, self.k1)

    @property
    def R(self) -> np.ndarray:
        return rotation(self.yaw, self.pitch, self.roll)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def scaled(self, width: int, height: int) -> "Camera":
        s = width / self.width
        return replace(self, f=self.f * s, width=width, height=height)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hfov"] = self.hfov
        d["vfov"] = self.vfov
        return d

    # ---- projection ------------------------------------------------------
    def project_dirs(self, d_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world directions. Returns (uv (N,2), in_front (N,) bool)."""
        pc = np.atleast_2d(d_world) @ self.R.T
        z = pc[:, 2]
        front = z > 1e-9
        zs = np.where(front, z, np.nan)
        xn, yn = pc[:, 0] / zs, pc[:, 1] / zs
        if self.k1:
            rn = np.hypot(xn, yn)
            with np.errstate(invalid="ignore", divide="ignore"):
                s = np.where(rn > 0, distort_radius(rn, self.k1) / np.where(rn > 0, rn, 1.0), 1.0)
            xn, yn = xn * s, yn * s
        uv = np.column_stack([self.cx + self.f * xn, self.cy + self.f * yn])
        return uv, front

    def project_azel(self, az_deg, el_deg):
        return self.project_dirs(enu_dir(az_deg, el_deg))

    def in_view(self, uv: np.ndarray, front: np.ndarray, margin: float = 0.0) -> np.ndarray:
        u, v = uv[:, 0], uv[:, 1]
        with np.errstate(invalid="ignore"):
            return (front & (u >= -margin) & (u <= self.width - 1 + margin)
                    & (v >= -margin) & (v <= self.height - 1 + margin))

    def pixel_rays(self, uv: np.ndarray) -> np.ndarray:
        """World unit direction for each pixel (N,2) -> (N,3); NaN rows for pixels with no
        ray (90 deg or more off-axis for k1 < 0; see :func:`undistort_radius`)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        xd = (uv[:, 0] - self.cx) / self.f
        yd = (uv[:, 1] - self.cy) / self.f
        xn, yn = xd, yd
        if self.k1:
            rd = np.hypot(xd, yd)
            s = np.where(rd > 0, undistort_radius(rd, self.k1) / np.where(rd > 0, rd, 1.0), 1.0)
            xn, yn = xd * s, yd * s
        n = np.sqrt(xn * xn + yn * yn + 1.0)
        rc = np.empty((len(xn), 3))
        rc[:, 0], rc[:, 1], rc[:, 2] = xn / n, yn / n, 1.0 / n
        return rc @ self.R

    def vanishing_point_h(self, d_world: np.ndarray) -> np.ndarray:
        """Homogeneous image vanishing point(s) of world direction(s) (ignores k1). (N,3)"""
        return (np.atleast_2d(d_world) @ self.R.T) @ self.K.T


def vp_sin_error(vp_h: np.ndarray, mids: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """|sin| of the angle between image segments (midpoints and unit directions, (M,2)) and the
    lines from their midpoints to homogeneous vanishing points (..., 3). Shape (..., M)."""
    w = vp_h[..., None, :2] - vp_h[..., None, 2:3] * mids
    return np.abs(dirs[:, 0] * w[..., 1] - dirs[:, 1] * w[..., 0]) / (np.linalg.norm(w, axis=-1) + 1e-12)


def gravity_from_vertical_vp(vp_h: np.ndarray, f: float, cx: float, cy: float) -> tuple[float, float]:
    """Pitch and roll (deg) from the homogeneous vertical vanishing point and focal length."""
    Kinv = np.linalg.inv(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]))
    u = Kinv @ np.asarray(vp_h, dtype=float)
    u /= np.linalg.norm(u)
    if u[1] > 0:  # world 'up' must point toward image top (negative y)
        u = -u
    # In camera coords up = (-sin(roll)cos(pitch)?..) -> derive from rotation():
    # camera rows: right, down, fwd. up_world in camera coords = (right.z, down.z, fwd.z)
    #   right.z = sin(roll)*up0.z = sin(roll)*cos(pitch); down.z = -cos(roll)*cos(pitch); fwd.z = sin(pitch)
    pitch = np.degrees(np.arcsin(np.clip(u[2], -1, 1)))
    roll = np.degrees(np.arctan2(u[0], -u[1]))
    return float(pitch), float(roll)
