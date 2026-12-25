"""Diagnostic figures (static PNG, light mode).

Colours follow the validated reference palette: categorical slots in fixed order per
evidence module (identity never by rank), one-hue blue ramp for sun elevation, text in
neutral inks, recessive grids.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..geometry.camera import Camera  # noqa: E402
from ..geometry.circular import posterior, wrap180  # noqa: E402
from ..geometry.sun import sun_position  # noqa: E402

TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e0e0e0", "#ffffff"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODULE_COLOR = {  # fixed identity -> slot
    "E1_metadata_prior": SLOTS[0],
    "E2E3_sun_glint_calibration": SLOTS[1],
    "carried_calibration": SLOTS[5],
    "E4_illumination_stats": SLOTS[2],
    "E5_shadow_vp": SLOTS[3],
    "E7_skyline_dem": SLOTS[4],
}
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})


def polar_yaw(grid: np.ndarray, curves: dict[str, np.ndarray], post: np.ndarray, est: dict,
              title: str, path: Path) -> Path:
    """Normalised likelihood per evidence module plus the fused posterior (compass rose)."""
    fig = plt.figure(figsize=(6.2, 5.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    th = np.radians(np.append(grid, grid[0]))
    for name, ll in curves.items():
        p = posterior(ll)
        r = p / p.max()
        ax.plot(th, np.append(r, r[0]), lw=2, color=MODULE_COLOR.get(name, TEXT2), label=name)
    r = post / post.max()
    ax.plot(th, np.append(r, r[0]), lw=2.5, color=TEXT, label="fused posterior")
    lo, hi = est["azimuth_ci95_deg"]
    span = (hi - lo) % 360
    arc = np.radians(lo + np.linspace(0, span, 50))
    ax.fill_between(arc, 0, 1.08, color=TEXT, alpha=0.08, lw=0)
    ax.plot([np.radians(est["azimuth_deg"])] * 2, [0, 1.1], color=TEXT, lw=1.2, ls="--")
    ax.set_ylim(0, 1.12)
    ax.set_yticklabels([])
    ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax.set_title(f"{title}\nazimuth {est['azimuth_deg']:.0f}\u00b0 (95%: {lo:.0f}\u2013{hi:.0f}\u00b0), "
                 f"class {est['confidence']}", pad=14)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def sun_overlay(img: np.ndarray, cam: Camera, lat: float, lon: float, year: int, path: Path,
                detections: pd.DataFrame | None = None, title: str = "") -> Path:
    """Predicted sun (solid) and glint (dashed) tracks on solstices/equinox, horizon and compass ticks."""
    h, w = img.shape[:2]
    c = cam.scaled(w, h)
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.6))
    ax.imshow(img)
    ax.grid(False)
    dates = [(f"{year}-06-21", "Jun 21"), (f"{year}-03-20", "Mar 20"), (f"{year}-12-21", "Dec 21")]
    for k, (d, lab) in enumerate(dates):
        t = pd.date_range(f"{d} 00:00", f"{d} 23:59", freq="5min", tz="UTC")
        sp = sun_position(t, lat, lon)
        sp = sp[sp["sun_el"] > -1]
        col = SLOTS[k]
        for sign, ls, suffix in ((1, "-", ""), (-1, "--", " glint")):
            uv, fr = c.project_azel(sp["sun_az"].to_numpy(), sign * sp["sun_el"].to_numpy())
            vis = c.in_view(uv, fr, margin=0)
            if vis.sum() >= 2:
                u = np.where(vis, uv[:, 0], np.nan)
                v = np.where(vis, uv[:, 1], np.nan)
                ax.plot(u, v, ls, color=col, lw=2, label=lab + suffix)
    az = np.arange(0, 360, 0.5)
    uv, fr = c.project_azel(az, np.zeros_like(az))
    vis = c.in_view(uv, fr)
    ax.plot(np.where(vis, uv[:, 0], np.nan), np.where(vis, uv[:, 1], np.nan), color="white", lw=1, alpha=0.8)
    for a, name in [(0, "N"), (45, "NE"), (90, "E"), (135, "SE"), (180, "S"), (225, "SW"), (270, "W"), (315, "NW")]:
        p, f = c.project_azel([a], [0])
        if c.in_view(p, f)[0]:
            ax.annotate(name, (p[0, 0], p[0, 1]), color="white", fontsize=9, ha="center", va="bottom",
                        fontweight="bold", xytext=(0, 4), textcoords="offset points")
    if detections is not None and len(detections):
        s = w / cam.width
        ax.scatter(detections["u"] * s, detections["v"] * s, s=36, facecolor="none",
                   edgecolor="white", linewidth=1.5, label="detections (inliers)")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"yaw {cam.yaw:.1f}\u00b0  pitch {cam.pitch:.1f}\u00b0  roll {cam.roll:.1f}\u00b0  "
                 f"HFOV {cam.hfov:.0f}\u00b0")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right", fontsize=8, labelcolor=TEXT, frameon=True, facecolor="white", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def skyline_match(img: np.ndarray, diag: dict, native_size: tuple[int, int], final_yaw: float,
                  title: str, path: Path) -> Path:
    """E7: 3DEP horizon projected with the skyline fit over the image, and the azimuth profile."""
    sm = diag["fit"]
    aw, ah = diag["analysis_size"]
    h, w = img.shape[:2]
    cam = Camera.from_hfov(sm.yaw, sm.pitch, sm.roll, sm.hfov, aw, ah, sm.k1).scaled(w, h)
    haz, hel = np.asarray(diag["horizon_az"]), np.asarray(diag["horizon_el"])
    sky_uv = np.asarray(diag["skyline_uv"]) * (w / aw)
    dem_col, sky_col = MODULE_COLOR["E7_skyline_dem"], SLOTS[0]

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 8 * h / w + 3.4),
                                 gridspec_kw={"height_ratios": [1.0, 0.45]})
    ax.imshow(img)
    ax.grid(False)
    ax.plot(sky_uv[:, 0], sky_uv[:, 1], color="white", lw=1.2, ls="--", label="image skyline (sky mask)")
    uv, fr = cam.project_azel(haz, np.nan_to_num(hel, nan=-0.05))
    # only directions near the field of view (cheap guard: behind-camera and far off-axis
    # points are never drawn, whatever the lens model)
    near = np.abs(wrap180(haz - sm.yaw)) <= sm.hfov / 2 + 5
    vis = cam.in_view(uv, fr, margin=2) & near
    ax.plot(np.where(vis, uv[:, 0], np.nan), np.where(vis, uv[:, 1], np.nan), color=dem_col, lw=2,
            label="3DEP terrain horizon")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=8, labelcolor=TEXT, frameon=True, facecolor="white", framealpha=0.85)
    ax.set_title(title)

    rel = wrap180(haz - sm.yaw)
    o = np.argsort(rel)
    bx.plot(rel[o], hel[o], color=dem_col, lw=2, label="3DEP terrain horizon")
    srel = wrap180(sm.az - sm.yaw)
    bx.scatter(srel, sm.el, s=10, color=sky_col, label="image skyline (fitted rays)", zorder=3)
    half = sm.hfov / 2
    bx.axvspan(-half, half, color=GRID, alpha=0.5, lw=0, label="field of view")
    bx.set_xlim(-180, 180)
    bx.set_xticks(range(-180, 181, 45))
    bx.set_xlabel(f"azimuth relative to skyline-fit view azimuth {sm.yaw:.1f}\u00b0 (\u00b0)")
    bx.set_ylabel("elevation (\u00b0)")
    top = max(np.nanmax(hel), np.nanmax(sm.el)) if len(sm.el) else np.nanmax(hel)
    bx.set_ylim(min(-1.0, np.nanmin(hel) - 0.5), top + 1.0)
    bx.legend(loc="upper right", fontsize=8)
    bx.set_title(f"fit: yaw {sm.yaw:.1f}\u00b0  pitch {sm.pitch:.1f}\u00b0  roll {sm.roll:.1f}\u00b0  "
                 f"HFOV {sm.hfov:.0f}\u00b0  |  matched {sm.matched_frac:.0%}, above terrain "
                 f"{sm.obstructed_frac:.0%}, below {sm.violated_frac:.0%}  |  final yaw {final_yaw:.1f}\u00b0",
                 fontsize=8, fontweight="normal")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def illumination_curves(diag: dict, yaw: float, path: Path) -> Path:
    """Glare and shadow features against sun azimuth relative to the estimated view azimuth."""
    rel = wrap180(np.asarray(diag["sun_az"]) - yaw)
    el = np.asarray(diag["sun_el"])
    panels = [(k, lab) for k, lab in (("glare", "sky saturation (robust z)"),
                                      ("shadow", "visible shadow fraction")) if diag.get(k) is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), sharex=True, squeeze=False)
    axes = axes[0]
    for ax, (key, lab) in zip(axes, panels):
        sc = ax.scatter(rel, np.asarray(diag[key]), c=el, cmap=BLUE_RAMP, s=12, vmin=0, vmax=max(60, el.max()))
        ax.axvline(0, color=TEXT2, lw=1, ls="--")
        ax.set_xlabel("sun az \u2212 view az (\u00b0);  0 = sun ahead")
        ax.set_ylabel(lab)
        ax.set_xlim(-180, 180)
        ax.set_xticks(range(-180, 181, 60))
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("sun elevation (\u00b0)")
    fig.suptitle("E4 illumination statistics (clear-sky frames)", fontweight="bold", fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def fov_map(patch, est: dict, path: Path, title: str = "", extra_bearings: dict | None = None) -> Path | None:
    """Field-of-view wedge (with 95% azimuth arc) on USGS orthoimagery."""
    if patch is None:
        return None
    img, mpp, (cx, cy) = patch
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.imshow(img)
    ax.grid(False)
    R = min(img.shape[0], img.shape[1]) * 0.45

    def ray(az, r=R):
        a = np.radians(az)
        return cx + r * np.sin(a), cy - r * np.cos(a)

    yaw, hf = est["azimuth_deg"], est["hfov_deg"]
    lo, hi = est["azimuth_ci95_deg"]
    angs = yaw - hf / 2 + np.linspace(0, hf, 40)
    pts = [ray(a) for a in angs]
    xs = [cx] + [p[0] for p in pts] + [cx]
    ys = [cy] + [p[1] for p in pts] + [cy]
    ax.fill(xs, ys, color=SLOTS[0], alpha=0.25, lw=0)
    ax.plot(xs, ys, color=SLOTS[0], lw=2, label=f"FOV {hf:.0f}\u00b0")
    span = (hi - lo) % 360
    arc = [ray(lo + t, R * 1.05) for t in np.linspace(0, span, 40)]
    ax.plot([p[0] for p in arc], [p[1] for p in arc], color="white", lw=3, solid_capstyle="round",
            label="95% azimuth interval")
    ax.plot(*zip((cx, cy), ray(yaw, R * 1.05)), color="white", lw=1.5, ls="--")
    for k, (name, b) in enumerate((extra_bearings or {}).items()):
        ax.annotate("", xy=ray(b, R * 0.35), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color=SLOTS[2 + k], lw=2))
        ax.plot([], [], color=SLOTS[2 + k], lw=2, label=name)
    ax.scatter([cx], [cy], s=40, color="white", edgecolor=TEXT, zorder=5)
    bar_m = 100
    ax.plot([15, 15 + bar_m / mpp], [img.shape[0] - 15] * 2, color="white", lw=3)
    ax.text(15, img.shape[0] - 22, f"{bar_m} m", color="white", fontsize=8)
    ax.text(img.shape[1] - 20, 25, "N\u2191", color="white", fontsize=11, ha="right", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
