"""Shared types for evidence modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..config import Settings
from ..geometry.circular import information, yaw_grid


@dataclass
class GeometryPrior:
    """Current belief about pitch / roll / HFOV (Gaussian), refined as evidence arrives."""
    pitch: float
    pitch_sd: float
    roll: float
    roll_sd: float
    hfov: float
    hfov_sd: float
    source: str = "default"

    def pitch_samples(self, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Pitch values and normalised log-weights for marginalising nuisance pitch."""
        if k <= 1 or self.pitch_sd <= 0.5:
            return np.array([self.pitch]), np.array([0.0])
        z = np.linspace(-2, 2, k)
        lw = -0.5 * z ** 2
        return self.pitch + z * self.pitch_sd, lw - np.log(np.exp(lw).sum())


@dataclass
class Evidence:
    name: str
    available: bool
    ll_yaw: np.ndarray | None = None          # log-likelihood over the yaw grid
    observations: pd.DataFrame | None = None
    params: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    is_prior: bool = False

    def summary(self, grid: np.ndarray) -> dict:
        d: dict[str, Any] = {"available": self.available, "note": self.note, "is_prior": self.is_prior}
        if self.ll_yaw is not None and np.isfinite(self.ll_yaw).any():
            d["peak_yaw_deg"] = float(grid[int(np.nanargmax(self.ll_yaw))])
            d["information_nats"] = information(self.ll_yaw)
        d.update({k: v for k, v in self.params.items()})
        return d


@dataclass
class Context:
    cam: dict
    settings: Settings
    frames: pd.DataFrame            # epoch frames, aligned with `rgb`
    rgb: np.ndarray                 # (N,h,w,3) uint8 at analysis resolution
    native_size: tuple[int, int]    # (W,H) of the downloaded variant
    masks: Any = None               # preprocess.masks.Masks (analysis res)
    shading: Any = None             # preprocess.shading.Shading
    medians: list = field(default_factory=list)      # native-res RGB median images
    prior: GeometryPrior | None = None
    flow: Any = None                # api.nldi.FlowInfo
    grid: np.ndarray = field(default_factory=lambda: yaw_grid(1.0))
    epoch_index: int = 0

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[2], self.rgb.shape[1]

    @property
    def scale(self) -> float:
        """analysis px per native px"""
        return self.rgb.shape[2] / self.native_size[0]

    @property
    def clear(self) -> np.ndarray:
        return (self.frames["day_type"] == "clear").to_numpy()
