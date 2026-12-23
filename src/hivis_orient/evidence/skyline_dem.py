"""E7 – terrain skyline matching against USGS 3DEP (phase 4, not yet implemented).

Planned: fetch a ~20 km 3DEP DEM around the camera (py3dep), render the horizon
elevation-angle profile from the camera position, extract the skyline from the sky mask,
and search yaw (then refine yaw/pitch/roll/f) by profile correlation.
"""
from __future__ import annotations

from .base import Context, Evidence


def run(ctx: Context) -> Evidence:
    return Evidence("E7_skyline_dem", False, note="not implemented (phase 4)")
