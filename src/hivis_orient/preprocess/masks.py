"""Masks for the burned-in text overlay / logo and for statically saturated pixels."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..ingest.cache import min_channel
from ..parallel import pmap


def resize_mask(m: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


@dataclass
class Masks:
    """Boolean masks at analysis resolution (True = pixel belongs to the class)."""
    overlay: np.ndarray          # burned-in text / logo -> invalid
    static_sat: np.ndarray       # saturated in many frames regardless of sun (white objects)
    sky: np.ndarray
    water: np.ndarray
    seg_source: str = "none"

    @property
    def valid(self) -> np.ndarray:
        return ~self.overlay

    @property
    def ground(self) -> np.ndarray:
        return ~self.overlay & ~self.sky & ~self.water

    def resized(self, w: int, h: int) -> "Masks":
        return Masks(*(resize_mask(m, w, h) for m in (self.overlay, self.static_sat, self.sky, self.water)),
                     seg_source=self.seg_source)


def overlay_mask(gray_stack: np.ndarray, workers: int | None = None) -> np.ndarray:
    """Overlay text (top-left) and USGS logo (top-right).

    Combines fixed boxes that cover the NIMS overlay layout with a data-driven term:
    pixels in the top band whose value is nearly constant across frames taken under
    very different illumination are burned-in graphics.
    """
    n, h, w = gray_stack.shape
    m = np.zeros((h, w), bool)
    m[: int(0.11 * h), : int(0.42 * w)] = True      # station / date text block
    m[: int(0.08 * h), int(0.86 * w):] = True       # logo
    if n >= 5:
        band = np.zeros_like(m)
        band[: int(0.2 * h)] = True          # text / logo at the top (most cameras)
        band[int(0.85 * h):] = True          # caption bar at the bottom (some cameras)

        def constant(row: int) -> np.ndarray:
            g = gray_stack[:, row]
            med = np.median(g, axis=0)
            return (g.astype(np.float32).std(axis=0) < 4.0) & ((med > 225) | (med < 25))

        const = np.zeros_like(m)
        rows = np.flatnonzero(band[:, 0])
        const[rows] = pmap(constant, rows, workers)
        const = cv2.dilate(const.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        m |= const
        # a solid caption bar: rows that are mostly constant graphics -> mask the full rows
        rows = const.mean(axis=1) > 0.6
        bar = np.zeros_like(m)
        bar[rows] = True
        m |= cv2.dilate(bar.astype(np.uint8), np.ones((5, 1), np.uint8)).astype(bool) & band
    return m


def static_saturation(rgb_stack: np.ndarray, overlay: np.ndarray, frac: float = 0.25,
                      thresh: int = 248) -> np.ndarray:
    sat = (min_channel(rgb_stack) >= thresh).mean(axis=0) >= frac
    sat &= ~overlay
    return cv2.dilate(sat.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
