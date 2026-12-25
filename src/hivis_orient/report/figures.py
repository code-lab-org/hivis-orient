"""The diagnostic figures of a view epoch, drawn from its analysis (the plots themselves are in
:mod:`hivis_orient.report.plots`)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..evidence.base import Context, Evidence
from ..fusion.calibrate import CalibResult
from ..fusion.posterior import Estimate
from ..geometry.camera import Camera
from . import plots
from .basemap import imagery_patch

log = logging.getLogger(__name__)


def save_figures(ctx: Context, est: Estimate, final_cam: Camera, calib: CalibResult, e4: Evidence,
                  e7: Evidence, out_dir: Path) -> dict[str, str]:
    """Write the diagnostic figures; returns {key: file name}. A figure that fails is logged
    and skipped: it must not stop the analysis or the other figures."""
    cam_id, lat, lon = ctx.cam["camId"], float(ctx.cam["lat"]), float(ctx.cam["lng"])
    label = f"{cam_id} (epoch {ctx.epoch_index})"
    estd = est.to_dict()
    bg = ctx.medians[0] if ctx.medians else ctx.rgb[len(ctx.rgb) // 2]

    def polar():
        curves = {e.name: e.ll_yaw for e in est.evidence if e.available and e.ll_yaw is not None}
        return plots.polar_yaw(ctx.grid, curves, est.posterior, estd, label, out_dir / "yaw_evidence.png")

    def sun_overlay():
        year = pd.Timestamp(ctx.frames["time"].iloc[-1]).year
        return plots.sun_overlay(bg, final_cam, lat, lon, year, out_dir / "sun_track_overlay.png",
                                 calib.inliers if calib.accepted else None)

    def skyline():
        return plots.skyline_match(bg, e7.diagnostics, ctx.native_size, est.yaw,
                                   f"{label}: terrain skyline (3DEP)", out_dir / "skyline_match.png")

    def illumination():
        return plots.illumination_curves(e4.diagnostics, est.yaw, out_dir / "illumination_stats.png")

    def fov_map():
        bearings = {} if ctx.flow is None else {"downstream flow (NHD)": ctx.flow.downstream_bearing_deg}
        return plots.fov_map(imagery_patch(lat, lon, ctx.settings), estd, out_dir / "fov_map.png",
                             f"{cam_id}: view wedge on USGS imagery", bearings)

    def masks():
        return masks_figure(ctx, out_dir / "masks.png")

    draw = {"polar": polar, "sun_overlay": sun_overlay}
    if e7.diagnostics.get("fit") is not None:
        draw["skyline"] = skyline
    if e4.available:
        draw["illumination"] = illumination
    draw |= {"fov_map": fov_map, "masks": masks}
    files = {}
    for key, fn in draw.items():
        try:
            path = fn()
        except Exception as e:  # noqa: BLE001
            log.warning("%s: figure %s failed: %s", label, key, e)
            plots.plt.close("all")      # the failed figure is still open
            continue
        if path is not None:            # no imagery for fov_map
            files[key] = path.name
    return files


def masks_figure(ctx: Context, path: Path) -> Path:
    """The scene masks over a frame, beside the sunlit reference image."""
    m = ctx.masks
    base = ctx.rgb[len(ctx.rgb) // 2].astype(float) / 255
    over = base.copy()
    over[m.sky] = 0.5 * over[m.sky] + 0.5 * np.array([0.15, 0.49, 0.88])
    over[m.water] = 0.5 * over[m.water] + 0.5 * np.array([0.0, 0.72, 0.58])
    over[m.overlay] = 0.3 * over[m.overlay]
    over[m.static_sat] = [0.93, 0.27, 0.28]
    fig, ax = plots.plt.subplots(1, 2, figsize=(10, 3.9))
    ax[0].imshow(over)
    ax[0].set_title(f"sky (blue) / water (aqua) / overlay (dark) / static-saturated (red) — {m.seg_source}")
    ax[1].imshow((ctx.shading.reference / ctx.shading.reference.max()) ** (1 / 2.2), cmap="gray")
    ax[1].set_title("lit reference (sunlit appearance)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plots.plt.close(fig)
    return path
