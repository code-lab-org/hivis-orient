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
  principal point is the image centre. Optional radial term ``k1``
  (x_d = x_n (1 + k1 r^2)) for wide lenses. For barrel distortion (k1 < 0) the
  model is monotonic only up to r_n^2 = 1 / (-3 k1), so it cannot produce distorted
  radii beyond (2/3) / sqrt(-3 k1): directions beyond that project to NaN and pixels
  beyond it have no ray (NaN).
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
    """World(ENU)->camera rotation; rows are camera x(right), y(down), z(forward) in world."""
    return rotations(yaw_deg, pitch_deg, roll_deg)


def undistort_radius(rd: np.ndarray, k1: float, max_iter: int = 60) -> np.ndarray:
    """Undistorted radius r_n with r_n (1 + k1 r_n^2) = rd, on the monotonic branch.

    NaN where k1 < 0 and ``rd`` exceeds the largest radius the model can produce.
    Newton's method from r_n = rd approaches the root from one side without
    overshooting (the cubic is concave for k1 < 0 and convex for k1 > 0), so it never
    jumps past the fold the way the plain fixed-point iteration can.
    """
    rd = np.asarray(rd, dtype=float)
    if not k1:
        return rd.copy()
    rn = rd.copy()
    if k1 < 0:
        rd_max = (2.0 / 3.0) / np.sqrt(-3.0 * k1)
        rn = np.where(rd <= rd_max, rn, np.nan)
    for _ in range(max_iter):
        g = rn * (1.0 + k1 * rn ** 2) - rd
        dg = np.maximum(1.0 + 3.0 * k1 * rn ** 2, 1e-12)
        step = g / dg
        rn = rn - step
        if not np.nanmax(np.abs(step), initial=0.0) > 1e-13:
            break
    return rn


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
        return cls(yaw, pitch, roll, focal_from_hfov(hfov_deg, width), width, height, k1)

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    @property
    def hfov(self) -> float:
        return hfov_from_focal(self.f, self.width)

    @property
    def vfov(self) -> float:
        return hfov_from_focal(self.f, self.height)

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
            r2 = xn ** 2 + yn ** 2
            s = 1 + self.k1 * r2
            if self.k1 < 0:
                # past the fold the model maps back inwards: no valid image point
                with np.errstate(invalid="ignore"):
                    s = np.where(r2 <= -1.0 / (3.0 * self.k1), s, np.nan)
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
        """World unit direction for each pixel (N,2) -> (N,3); NaN rows for pixels the
        distortion model cannot produce (k1 < 0, beyond the fold radius)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        xd = (uv[:, 0] - self.cx) / self.f
        yd = (uv[:, 1] - self.cy) / self.f
        xn, yn = xd, yd
        if self.k1:
            rd = np.hypot(xd, yd)
            s = undistort_radius(rd, self.k1) / np.where(rd > 0, rd, 1.0)
            s = np.where(rd > 0, s, 1.0)
            xn, yn = xd * s, yd * s
        rc = np.column_stack([xn, yn, np.ones_like(xn)])
        rc /= np.linalg.norm(rc, axis=1, keepdims=True)
        return rc @ self.R

    def vanishing_point_h(self, d_world: np.ndarray) -> np.ndarray:
        """Homogeneous image vanishing point(s) of world direction(s) (ignores k1). (N,3)"""
        return (np.atleast_2d(d_world) @ self.R.T) @ self.K.T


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
