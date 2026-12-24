"""How far to trust each evidence curve, learned from epochs whose yaw is known.

Each statistical module gives a yaw log-likelihood ``ll``. Before the curves are summed,
each one is turned into a calibrated likelihood with three parameters, which depend on the
module (or a component of it) and on a coarse *context bin* describing the scene:

    q(y)  = normalised  exp(tau * ll)  convolved with a von Mises kernel of width ``sd``
    L(y)  = (1 - eps) * q(y) / mean(q) + eps

* ``tau`` tempers a curve whose frames are not independent (autocorrelation).
* ``sd`` is the systematic error that more frames cannot average away.
* ``eps`` is the probability that the module is simply wrong for this camera (a uniform
  outlier component), which bounds how strongly one confident module can pull the result.
  This replaced fixed systematic-error widths alone: those let E4's shadow cue, wrong in
  two thirds of the sun-calibrated cameras, decide the 180-degree sense of most class-B
  results.

The parameters are fitted by maximum likelihood of the known yaw (``hivis-orient
fit-reliability``) on epochs with an accepted sun/glint calibration (yaw to ~1 deg) and on
reviewed epochs, and stored in ``reliability.json`` next to this module. The same file holds
the corrections applied to GeoCalib's pitch and field of view, fitted against the same
calibrations, and the reliability of each kind of metadata directive (E1).

A module or component with ``use: false`` is left out of the fusion.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..geometry.circular import smooth_ll

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).with_name("reliability.json")


@dataclass(frozen=True)
class CurveParams:
    tau: float = 1.0
    sd: float = 0.0
    eps: float = 0.2
    use: bool = True
    n: int = 0                  # epochs the values were fitted on (0: a default)

    def apply(self, ll: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
        """The calibrated log-likelihood on ``grid`` (None when the curve is not used)."""
        if not self.use or ll is None or not np.isfinite(ll).any():
            return None
        x = self.tau * (np.nan_to_num(ll, nan=np.nanmin(ll)) - np.nanmax(ll))
        if self.sd > 0:
            x = smooth_ll(x, grid, self.sd)
        q = np.exp(x - x.max())
        q /= q.mean()
        return np.log((1.0 - self.eps) * q + self.eps)


@dataclass(frozen=True)
class DirectiveParams:
    sd: float
    eps: float
    n: int = 0


@dataclass(frozen=True)
class GeometryCorrection:
    """GeoCalib -> calibrated camera: pitch = a * pitch_gc + b (residual sd), HFOV =
    slope * hfov_gc + intercept(aspect) (residual sd), and a floor on the roll sd."""
    pitch_slope: float = 0.92
    pitch_offset: float = -9.1
    pitch_sd: float = 7.9
    hfov_slope: float = 0.59
    hfov_intercept: dict = field(default_factory=lambda: {"16:9": 46.2, "3:2": 61.6, "4:3": 51.2})
    hfov_sd: float = 14.9
    roll_sd: float = 2.5
    n: int = 0

    def pitch(self, pitch_gc: float) -> float:
        return self.pitch_slope * pitch_gc + self.pitch_offset

    def hfov(self, hfov_gc: float, aspect: str) -> float:
        b = self.hfov_intercept.get(aspect, float(np.mean(list(self.hfov_intercept.values()))))
        return float(np.clip(self.hfov_slope * hfov_gc + b, 20.0, 150.0))


def aspect_class(width: int, height: int) -> str:
    """Coarse aspect ratio of a frame: a proxy for the camera hardware."""
    r = height / max(width, 1)
    return "16:9" if r < 0.6 else "3:2" if r < 0.7 else "4:3"


# Defaults where no fitted value exists: the systematic-error widths used before fitted
# reliabilities existed, with a moderate outlier share. E4's shadow term with its original
# sign (more shadow when facing the sun) is off: on sun-calibrated cameras it points the
# wrong way twice as often as the right way.
DEFAULT_CURVES: dict[str, CurveParams] = {
    "E4_illumination_stats.glare": CurveParams(sd=20.0, eps=0.3),
    "E4_illumination_stats.shadow_pos": CurveParams(sd=20.0, eps=0.5, use=False),
    "E4_illumination_stats.shadow_neg": CurveParams(sd=20.0, eps=0.5),
    "E5_shadow_vp": CurveParams(sd=8.0, eps=0.3),
    "E7_skyline_dem": CurveParams(sd=3.0, eps=0.2),
}
DEFAULT_DIRECTIVES: dict[str, DirectiveParams] = {
    "cardinal": DirectiveParams(25.0, 0.2),
    "stream": DirectiveParams(35.0, 0.2),
    "name_stream": DirectiveParams(45.0, 0.25),
    "bank": DirectiveParams(60.0, 0.3),
    "river_in_view": DirectiveParams(75.0, 0.3),
}


@dataclass
class Reliability:
    curves: dict[str, dict[str, CurveParams]] = field(default_factory=dict)   # key -> bin -> params
    directives: dict[str, DirectiveParams] = field(default_factory=dict)
    geometry: GeometryCorrection = field(default_factory=GeometryCorrection)
    source: str = "defaults"
    meta: dict = field(default_factory=dict)

    def curve(self, key: str, bin_: str | None = None) -> CurveParams:
        """Parameters for curve ``key`` in context ``bin_``: the bin's, else the key's pooled
        ``*`` entry, else the built-in default."""
        by_bin = self.curves.get(key, {})
        if bin_ is not None and bin_ in by_bin:
            return by_bin[bin_]
        if "*" in by_bin:
            return by_bin["*"]
        return DEFAULT_CURVES.get(key, CurveParams())

    def directive(self, kind: str) -> DirectiveParams:
        return self.directives.get(kind, DEFAULT_DIRECTIVES.get(kind, DirectiveParams(45.0, 0.3)))

    def to_dict(self) -> dict:
        return {"source": self.source, "meta": self.meta,
                "geometry": asdict(self.geometry),
                "directives": {k: asdict(v) for k, v in self.directives.items()},
                "curves": {k: {b: asdict(p) for b, p in v.items()} for k, v in self.curves.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Reliability":
        return cls(curves={k: {b: CurveParams(**p) for b, p in v.items()} for k, v in d.get("curves", {}).items()},
                   directives={k: DirectiveParams(**v) for k, v in d.get("directives", {}).items()},
                   geometry=GeometryCorrection(**d["geometry"]) if d.get("geometry") else GeometryCorrection(),
                   source=d.get("source", "file"), meta=d.get("meta", {}))

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")
        return path


@lru_cache(maxsize=4)
def load(path: str | None = None) -> Reliability:
    """The reliability table at ``path`` (default: the packaged one; built-in defaults when
    that file is missing or unreadable)."""
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        if path:
            log.warning("reliability table %s not found; using defaults", p)
        return Reliability()
    try:
        r = Reliability.from_dict(json.loads(p.read_text(encoding="utf-8")))
        r.meta = {**r.meta, "path": str(p)}
        return r
    except Exception as e:  # noqa: BLE001 - a broken table must not stop a run
        log.warning("cannot read reliability table %s (%s); using defaults", p, e)
        return Reliability()


def for_settings(settings) -> Reliability:
    p = getattr(settings, "reliability_path", None)
    return load(str(p) if p else None)


# ---------------------------------------------------------------- context bins
def sky_bin(sky_frac: float | None) -> str:
    if sky_frac is None:
        return "*"
    return "sky<2%" if sky_frac < 0.02 else "sky2-15%" if sky_frac < 0.15 else "sky>15%"


def segments_bin(n: int | None) -> str:
    if n is None:
        return "*"
    return "seg<150" if n < 150 else "seg150-600" if n < 600 else "seg>600"


def context_bin(key: str, ctx: dict) -> str | None:
    """The context bin of curve ``key`` for an epoch with context features ``ctx``.

    Bins are deliberately coarse: they are fitted on a few hundred epochs. E4's glare and
    shadow terms depend on how much sky is in view (glare needs sky; flare from a sun in or
    near the frame lifts shadows); E5 on how many moving shadow edges were found; E7 on
    whether its lens check passed."""
    if key.startswith("E4_"):
        return sky_bin(ctx.get("sky_frac"))
    if key == "E5_shadow_vp":
        return segments_bin(ctx.get("e5_n_segments"))
    if key == "E7_skyline_dem":
        return "robust" if ctx.get("e7_lens_robust", True) else "lens_sensitive"
    return None
