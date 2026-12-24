"""Shared types for evidence modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..config import Settings
from ..geometry.circular import information, yaw_grid


def gaussian_samples(mean: float, sd: float, k: int, lo: float = -np.inf,
                     hi: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """``k`` values within +-2 sd (clipped to [lo, hi]) and their normalised log-weights, for
    marginalising a Gaussian nuisance parameter."""
    if k <= 1 or sd <= 1e-6:
        return np.array([mean]), np.array([0.0])
    z = np.linspace(-2, 2, k)
    lw = -0.5 * z ** 2
    return np.clip(mean + z * sd, lo, hi), lw - np.log(np.exp(lw).sum())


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
        return gaussian_samples(self.pitch, self.pitch_sd, k if self.pitch_sd > 0.5 else 1)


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
    # A 180-degree-symmetric likelihood (E5: a shadow direction and its reverse share a
    # vanishing point). It constrains the axis of view only, never which way along it.
    axial: bool = False
    # Named partial log-likelihoods (E4: glare and the two shadow signs), each weighted by
    # its own reliability in the fusion; ll_yaw is then only their default combination.
    components: dict[str, np.ndarray] = field(default_factory=dict)

    def summary(self, grid: np.ndarray) -> dict:
        d: dict[str, Any] = {"available": self.available, "note": self.note, "is_prior": self.is_prior}
        if self.axial:
            d["axial"] = True
        if self.ll_yaw is not None and np.isfinite(self.ll_yaw).any():
            peak = float(grid[int(np.nanargmax(self.ll_yaw))])
            # an axial curve has two equal peaks: report the one below 180, not whichever rounding favours
            d["peak_yaw_deg"] = peak % 180.0 if self.axial else peak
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
    reliability: Any = None         # fusion.reliability.Reliability (None: the packaged table)

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[2], self.rgb.shape[1]

    @property
    def clear(self) -> np.ndarray:
        return (self.frames["day_type"] == "clear").to_numpy()
