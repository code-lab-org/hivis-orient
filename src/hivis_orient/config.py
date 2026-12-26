"""Paths, service endpoints, rate limits and analysis defaults.

The data and output directories and the API key can be set with environment variables
(``HIVIS_DATA_DIR``, ``HIVIS_OUTPUT_DIR``, ``WATERDATA_API_KEY``); any value can be changed by
passing a modified :class:`Settings` to pipeline functions.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .parallel import default_workers

NIMS_BASE = "https://api.waterdata.usgs.gov/nims/v0/"
S3_BASE = "https://usgs-nims-images.s3.amazonaws.com/"
NLDI_BASE = "https://api.water.usgs.gov/nldi/linked-data/"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
THREEDEP_EXPORT = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
AERIAL_SERVICES = tuple(     # aerial photos at full resolution, the quicker service first
    f"https://imagery.nationalmap.gov/arcgis/rest/services/{s}/ImageServer/exportImage"
    for s in ("USGSNAIPImagery", "USGSNAIPPlus"))
USGS_IMAGERY_TILES = (
    "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}"
)

# A generic client name; no personal details are sent to external services.
USER_AGENT = f"hivis-orient/{__version__} (research pipeline; python-requests)"

# Pixels across the near and far terrain models. The orientation, height and horizon tools request
# the same sizes, so that they share the cached files.
DEM_NEAR_SIZE, DEM_FAR_SIZE = 1000, 1250


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("HIVIS_DATA_DIR", "data"))
    output_dir: Path = field(default_factory=lambda: _env_path("HIVIS_OUTPUT_DIR", "outputs"))
    # Optional api.data.gov key for api.waterdata.usgs.gov (higher rate limits).
    waterdata_api_key: str | None = field(default_factory=lambda: os.environ.get("WATERDATA_API_KEY"))

    # Politeness: minimum seconds between requests to the same host.
    min_interval_api: float = 0.25    # with WATERDATA_API_KEY
    # Without a key api.waterdata.usgs.gov allows 2000 requests per hour per address (then 429
    # OVER_RATE_LIMIT): keep below it. In batch mode it applies to all workers together.
    min_interval_api_keyless: float = 1.9
    min_interval_s3: float = 0.0
    download_workers: int = 8         # S3 download threads (batch mode shares out batch.MAX_BATCH_DOWNLOADS)
    # Threads for decoding and analysing frames (batch mode: at most each worker's share of the CPUs)
    cpu_workers: int = field(default_factory=default_workers)
    # Multiplies every per-host request interval. Batch workers share their request slots
    # (api.http.Pacer), so the batch as a whole keeps to single-run rates without it.
    throttle_scale: float = 1.0
    progress: bool = True             # download progress bars (off in batch workers)

    # Sampling
    lookback_days: int = 365          # history window ending at the newest image
    clear_days_per_month: int = 2
    overcast_days_per_season: int = 1
    min_sun_elevation_deg: float = -2.0
    image_variant: str = "720"        # '720' | 'overlay' | 'thumbnail'

    # Analysis
    analysis_width: int = 360         # working width for statistics (px)
    hfov_prior_deg: tuple[float, float] = (75.0, 20.0)   # mean, sd (typical fixed cameras)
    pitch_prior_deg: tuple[float, float] = (-10.0, 15.0)
    roll_prior_deg: tuple[float, float] = (0.0, 3.0)

    # E7 terrain skyline (USGS 3DEP)
    use_dem: bool = True
    dem_radius_m: float = 25000.0     # far-field DEM half-width (~40 m pixels)
    dem_near_radius_m: float = 3000.0 # near-field DEM half-width (~6 m pixels)
    dem_min_dist_m: float = 200.0     # ignore terrain closer than this (camera position error)
    camera_height_m: float = 5.0      # assumed camera height above the DEM surface

    # Fusion: per-module reliabilities and GeoCalib corrections (None: the packaged
    # fusion/reliability.json; see fusion/reliability.py and `hivis-orient fit-reliability`)
    reliability_path: Path | None = None
    # Targeted re-sampling for a sun/glint fit that fails only for want of a sun track
    resample_track: bool = True
    resample_max_days: int = 12
    # Camera positions from reviews (reviews/orientation_reviews.csv) for the position-
    # dependent modules (flow bearing, river-in-view, E7); co-located cameras without their
    # own reviewed position share their neighbour's. Off by default: reviews validate.
    reviewed_positions: bool = False

    @property
    def nims_interval(self) -> float:
        """Seconds between NIMS requests from one process (before throttle_scale)."""
        return self.min_interval_api if self.waterdata_api_key else self.min_interval_api_keyless

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def image_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def dem_dir(self) -> Path:
        return self.data_dir / "dem"

    def ensure(self) -> "Settings":
        for p in (self.data_dir, self.output_dir, self.cache_dir, self.image_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self
