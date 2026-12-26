"""The ground (or water) each camera sees, as a probability map: for observing system simulations.

A simulation that samples a camera needs the polygon it views on a horizontal plane, not its
angles, and how far to trust that polygon at the simulation's cell size. For every finished
epoch this draws camera models from what is known about the azimuth (the fused posterior, so a
view that could face either way stays two-sided), the pitch, roll and field of view, the height
above the plane and the position, and projects a grid of ground cells into each. The share of
draws that see a cell is the probability that the camera sees it.

The plane is flat and level, and nothing hides it: banks, trees and bridges are not modelled.
Cells beyond ``max_range_m`` do not count, however clear the view.

Written per epoch:

* ``footprint.geojson``: the camera, the best-estimate polygon, the areas seen with at least the
  probabilities CONTOURS, and the equal-area disk (for tools that take a point and a radius);
* ``footprint_cells.csv``: the probability of every cell (centre latitude and longitude);
* ``footprint.png``: the map on imagery.

``footprint_summary.csv`` has one row per epoch, and ``footprints.geojson`` all best-estimate
polygons. The ``overlap_*`` columns are the expected share of the best-estimate footprint that a
simulation with cells of that size puts in the right cells; ``min_cell_m`` is the smallest size
where it reaches USABLE_OVERLAP (empty where the water check below fails: the spread of the draws
does not cover a camera that is somewhere else).

Two checks compare the camera model with the photo (``status`` "check" if either fails):

* the horizon (:func:`~hivis_orient.evidence.pitch_bounds.level_check`);
* the water: where the photo shows a lot of water and the view from the published position covers
  almost none on the lidar map, the position or the direction is off.

    hivis-orient --output-dir outputs_all footprint [--out outputs_all_footprint] [--max-range 100] CAM_ID ...
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import reviews
from .config import Settings
from .evidence.pitch_bounds import level_check, level_flag
from .finished import FinishedEpoch, _reviewed_position, finished_epochs, load_scene, run_cameras
from .geometry.camera import Camera, az_el
from .geometry.circular import posterior, vonmises_ll, yaw_grid
from .report.writer import POSTERIOR_KEY

log = logging.getLogger(__name__)

N_DRAWS = 500
CELL_M = 5.0
MAX_RANGE_M = 100.0             # TAT-C's HIVIS instrument sees a disk of this radius
CONTOURS = (0.25, 0.5, 0.75)
SCALES_M = (10, 30, 100, 250, 500, 1000)       # cell sizes the overlap is given for
USABLE_OVERLAP = 0.8
HEIGHT_M = 5.0                  # height above the plane where no fitted height is available ...
HEIGHT_LOG_SD = 0.5             # ... and its spread (68%: 3 to 8 m)
WRONG_POSITION_SD_M = 50.0      # a published position that a reviewer says is wrong, with no better one
WRONG_TILT_SD_DEG = 8.0         # the same for pitch and roll
POSITION_SD_M = 15.0            # published position, per axis (coordinates are often the gauge's)

WATER_RANGE_M = 150.0           # water check: image pixels that meet the plane within this distance
WATER_HEIGHTS_M = (5.0, 10.0)   # tried in turn: the height is not known
WATER_MIN_SHARE = 0.3           # the photo must show at least this share of water ...
WATER_RATIO = 0.3               # ... and the map less than this fraction of it


@dataclass
class View:
    """What is known about a camera, for drawing camera models from."""
    cam: Camera
    grid: np.ndarray            # azimuths (deg) ...
    p_yaw: np.ndarray           # ... and their probabilities
    pitch_sd: float
    roll_sd: float
    hfov_sd: float
    height: float               # above the plane (m)
    height_log_sd: float
    position_sd: float          # per axis (m)
    placed: bool = False        # the position is a reviewer's, not the published one


@dataclass
class Footprint:
    cell_m: float
    x: np.ndarray               # (n,) cell centres east and north of the nominal position (m) ...
    p: np.ndarray               # (n, n) probability that the camera sees the cell; row = north
    best: np.ndarray            # (n, n) seen by the best-estimate camera
    overlap: dict               # {cell size: expected overlap}
    area_m2: float              # expected area seen

    @property
    def min_cell_m(self) -> int | None:
        return next((s for s in SCALES_M if self.overlap[s] >= USABLE_OVERLAP), None)

    def disk(self) -> tuple[float, float, float]:
        """(east, north, radius) of the disk with the expected area, at the centre of the map."""
        e, n = np.meshgrid(self.x, self.x)
        w = self.p.sum()
        if w <= 0:
            return 0.0, 0.0, 0.0
        return float((self.p * e).sum() / w), float((self.p * n).sum() / w), float(np.sqrt(self.area_m2 / np.pi))


def _seen(cam: Camera, height: float, dx: float, dy: float, e: np.ndarray, n: np.ndarray,
          max_range: float) -> np.ndarray:
    """Which points (east, north) of the plane ``height`` below a camera at (dx, dy) it sees."""
    out = np.zeros(e.shape, bool)
    near = np.hypot(e - dx, n - dy) <= max_range
    d = np.column_stack([e[near] - dx, n[near] - dy, np.full(int(near.sum()), -height)])
    uv, front = cam.project_dirs(d)
    out[near] = cam.in_view(uv, front)
    return out


def _overlap(best: np.ndarray, draws: np.ndarray, e: np.ndarray, n: np.ndarray, rng) -> dict:
    """Expected share of the best footprint's area in the same cells as the drawn footprints',
    for each cell size, averaged over positions of the camera within a cell."""
    from scipy.sparse import csr_matrix
    masks = np.vstack([best, draws]).astype(np.float32)
    area = masks.sum(axis=1, keepdims=True)
    if area[0, 0] == 0:
        return {s: 0.0 for s in SCALES_M}
    masks /= np.maximum(area, 1.0)
    out = {}
    for s in SCALES_M:
        shares = []
        for ox, oy in rng.uniform(0, s, (8, 2)):
            key = np.floor((e + ox) / s).astype(np.int64) * 100_003 + np.floor((n + oy) / s).astype(np.int64)
            _, idx = np.unique(key, return_inverse=True)
            w = masks @ csr_matrix((np.ones(len(e), np.float32), (np.arange(len(e)), idx.ravel())))
            shares.append(np.minimum(w[0], w[1:]).sum(axis=1).mean())
        out[s] = round(float(np.mean(shares)), 3)
    return out


def footprint(view: View, max_range_m: float = MAX_RANGE_M, cell_m: float = CELL_M, n_draws: int = N_DRAWS,
              seed: int = 0) -> Footprint:
    """The probability map of ``view`` (see the module docstring)."""
    rng = np.random.default_rng(seed)
    half = np.ceil((max_range_m + 3 * view.position_sd) / cell_m) * cell_m
    x = np.arange(-half + cell_m / 2, half, cell_m)
    e, n = (a.ravel() for a in np.meshgrid(x, x))
    c = view.cam
    step = view.grid[1] - view.grid[0]
    yaw = rng.choice(view.grid, n_draws, p=view.p_yaw / view.p_yaw.sum()) + rng.uniform(-step / 2, step / 2, n_draws)
    pitch = c.pitch + rng.normal(0, view.pitch_sd, n_draws)
    roll = c.roll + rng.normal(0, view.roll_sd, n_draws)
    hfov = np.clip(c.hfov + rng.normal(0, view.hfov_sd, n_draws), 20, 150)
    height = view.height * np.exp(rng.normal(0, view.height_log_sd, n_draws))
    pos = rng.normal(0, view.position_sd, (n_draws, 2))
    draws = np.array([_seen(Camera.from_hfov(yaw[i], pitch[i], roll[i], hfov[i], c.width, c.height, k1=c.k1),
                            height[i], *pos[i], e, n, max_range_m) for i in range(n_draws)])
    best = _seen(c, view.height, 0.0, 0.0, e, n, max_range_m)
    p = draws.mean(axis=0)
    shape = (len(x), len(x))
    return Footprint(cell_m, x, p.reshape(shape), best.reshape(shape), _overlap(best, draws, e, n, rng),
                     float(p.sum() * cell_m ** 2))


# ------------------------------------------------------------------ from finished results
def yaw_posterior(ep: FinishedEpoch) -> tuple[np.ndarray, np.ndarray]:
    """(azimuth grid, probability) of a finished epoch: the reviewed azimuth, else the fused
    posterior; results written before it was saved are fused again from their curves."""
    review = reviews.lookup(ep.cam_id, ep.name)
    az = reviews.azimuth(review)
    if "azimuth" in reviews.uncorrected(review):
        grid = yaw_grid()
        return grid, np.full(len(grid), 1.0 / len(grid))          # known to be wrong: any direction
    if az is not None:
        grid = yaw_grid()
        return grid, posterior(vonmises_ll(grid, az, max(review["azimuth_tol_deg"] / 2, 1.0)))
    npz = ep.path / "likelihoods.npz"
    saved = np.load(npz) if npz.exists() else {}
    if POSTERIOR_KEY in saved:
        return saved["grid"], saved[POSTERIOR_KEY].astype(float)
    if "grid" in saved and ep.estimate.get("geometry_source") != "sun_glint_calibration":
        from .evaluate import EpochData, fuse_epoch
        from .fusion.reliability import load
        e = EpochData(ep.cam_id, int(ep.result["epoch"]["index"]), ep.result)
        e.grid, e.curves = saved["grid"], {k: saved[k].astype(float) for k in saved.files if k != "grid"}
        return e.grid, fuse_epoch(e, load(), ep.result["run"].get("use_metadata_prior", True)).posterior
    grid, est = yaw_grid(), ep.estimate
    return grid, posterior(vonmises_ll(grid, est["azimuth_deg"], max(est.get("azimuth_sd_deg") or 1.0, 1.0)))


def _fitted_height(heights: Path | None, ep: FinishedEpoch) -> dict | None:
    """The epoch's row of the height summary, where its height was "fitted"."""
    if heights is None or not heights.exists():
        return None
    df = pd.read_csv(heights)
    r = df[(df["camId"] == ep.cam_id) & (df["epoch"] == ep.name) & (df["note"] == "fitted")]
    return None if r.empty else r.iloc[0].to_dict()


def view_of(ep: FinishedEpoch, heights: Path | None = None, level: dict | None = None) -> tuple[View, float, float, str]:
    """(view, latitude, longitude, where the height comes from) of a finished epoch."""
    cm, est = ep.camera_model, ep.estimate
    if not cm:
        raise RuntimeError("no camera model")
    cam = Camera(**{k: cm[k] for k in ("yaw", "pitch", "roll", "f", "width", "height", "k1")})
    review = reviews.lookup(ep.cam_id, ep.name)
    if reviews.azimuth(review) is not None:
        cam = replace(cam, yaw=reviews.azimuth(review))
    placed, tol, faults = _reviewed_position(review), reviews.position_tol(review), reviews.uncorrected(review)
    lat, lon = placed or (float(ep.camera["lat"]), float(ep.camera["lng"]))
    grid, p = yaw_posterior(ep)
    # a horizon seen to be wrong by some angle: the fit's own sd is no guide to the error
    off = max((c["worst_deg"] for c in (level or {}).values() if isinstance(c, dict)), default=0.0) \
        if level and level["ok"] is False else 0.0
    if "tilt" in faults:
        off = max(off, WRONG_TILT_SD_DEG)
    position_sd = tol / 2 if tol is not None else WRONG_POSITION_SD_M if "position" in faults else POSITION_SD_M
    height, log_sd, src = HEIGHT_M, HEIGHT_LOG_SD, "assumed"
    h = _fitted_height(heights, ep)
    if h is not None:
        height, src = float(h["height_above_water_m"]), "fitted"
        log_sd = float(np.log(h["H_hi"] / h["H_lo"]) / 2)
    if reviews.height(review) is not None:
        height, h_tol = reviews.height(review)
        log_sd, src = max(h_tol / 2 / height, 0.02), "reviewed"
    sd = lambda k, default: float(est.get(k) if est.get(k) is not None else default)   # noqa: E731
    return (View(cam, grid, p, max(sd("elevation_sd_deg", 8.0), off), max(sd("roll_sd_deg", 3.0), off),
                 sd("hfov_sd_deg", 10.0), height, log_sd, position_sd,
                 placed is not None),
            lat, lon, src)


def water_check(cam: Camera, water: np.ndarray, overlay: np.ndarray, terr) -> dict:
    """The share of water in the lower part of the photo, and on the lidar map where that part
    would lie for a camera at the nominal position (the best of WATER_HEIGHTS_M). ``ok`` is None
    where the photo shows too little water to tell."""
    from .evidence.water_height import lidar_water, water_level_reference
    dem = terr.dems[0]
    wet = lidar_water(dem, water_level_reference(terr))
    h, w = water.shape
    v, u = (a.ravel() for a in np.mgrid[0:h:6, 0:w:6])
    keep = ~overlay[v, u]
    v, u = v[keep], u[keep]
    az, el = az_el(cam.pixel_rays(np.column_stack([u, v]) + 0.5))
    a = np.radians(az + terr.grid_bearing)
    photo, mapped = [], []
    for height in WATER_HEIGHTS_M:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = height / np.tan(np.radians(-el))
        g = (el < 0) & (r <= WATER_RANGE_M)
        if not g.any():
            continue
        i = np.floor((dem.y0 - terr.y0 - r[g] * np.cos(a[g])) / dem.res).astype(int)
        j = np.floor((terr.x0 + r[g] * np.sin(a[g]) - dem.x0) / dem.res).astype(int)
        inside = (i >= 0) & (j >= 0) & (i < wet.shape[0]) & (j < wet.shape[1])
        on = np.zeros(len(i), bool)
        on[inside] = wet[i[inside], j[inside]]
        photo.append(float(water[v[g], u[g]].mean()))
        mapped.append(float(on.mean()))
    if not photo:
        return {"ok": None}
    ok = None if min(photo) < WATER_MIN_SHARE else any(m >= WATER_RATIO * q for q, m in zip(photo, mapped))
    return {"ok": ok, "photo_share": round(float(np.mean(photo)), 2), "map_share": round(max(mapped), 2)}


def _checks(ep: FinishedEpoch, settings: Settings) -> tuple[dict, dict, list[str]]:
    """(horizon check, water check, warnings) from the epoch's frames."""
    from .height import _terrain
    try:
        sc = load_scene(ep, settings)
        level = level_check(sc.cam, sc.sky, sc.water, sc.overlay)
        flags = [f for f in [level_flag(level)] if f]
    except Exception as e:  # noqa: BLE001 - the map does not need the frames
        log.warning("%s %s: not checked against the photo: %s", ep.cam_id, ep.name, e)
        return {"ok": None}, {"ok": None}, [f"not checked against the photo: {e}"]
    try:
        water = water_check(sc.cam, sc.water, sc.overlay, _terrain(sc.lat, sc.lon, settings))
    except Exception as e:  # noqa: BLE001
        log.warning("%s %s: water not checked: %s", ep.cam_id, ep.name, e)
        return level, {"ok": None}, flags + [f"water not checked: {e}"]
    if water["ok"] is False:
        flags.append(f"position or direction looks wrong: the photo is {100 * water['photo_share']:.0f}% water, "
                     f"the map {100 * water['map_share']:.0f}% where the camera should be looking")
    return level, water, flags


# ------------------------------------------------------------------ output
def _to_lonlat(lat: float, lon: float):
    """f(east, north) -> (lon, lat) for metres from the camera."""
    from pyproj import Transformer
    t = Transformer.from_crs(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m", "EPSG:4326",
                             always_xy=True)
    return t.transform


def _polygon(mask: np.ndarray, fp: Footprint, lonlat) -> dict | None:
    """GeoJSON geometry of the cells in ``mask`` (one or more polygons), None if there are none."""
    from shapely import box, transform, unary_union
    from shapely.geometry import mapping
    if not mask.any():
        return None
    h = fp.cell_m / 2
    i, j = np.nonzero(mask)
    shape = unary_union(box(fp.x[j] - h, fp.x[i] - h, fp.x[j] + h, fp.x[i] + h)).simplify(fp.cell_m * 0.75)
    return mapping(transform(shape, lambda xy: np.round(np.column_stack(lonlat(xy[:, 0], xy[:, 1])), 7)))


def seen_polygon(cam: Camera, height: float, lat: float, lon: float, max_range_m: float = MAX_RANGE_M,
                 cell_m: float = CELL_M / 2) -> tuple[dict | None, float]:
    """(GeoJSON geometry, area in m2) of the ground that one camera model sees."""
    x = np.arange(-max_range_m + cell_m / 2, max_range_m, cell_m)
    e, n = np.meshgrid(x, x)
    best = _seen(cam, height, 0.0, 0.0, e.ravel(), n.ravel(), max_range_m).reshape(e.shape)
    return (_polygon(best, Footprint(cell_m, x, best.astype(float), best, {}, 0.0), _to_lonlat(lat, lon)),
            float(best.sum() * cell_m ** 2))


def _write(fp: Footprint, lat: float, lon: float, props: dict, odir: Path) -> None:
    lonlat = _to_lonlat(lat, lon)
    feature = lambda kind, geometry, **kw: {"type": "Feature", "geometry": geometry,        # noqa: E731
                                            "properties": {"kind": kind, **kw}}
    de, dn, radius = fp.disk()
    dlon, dlat = lonlat(de, dn)
    features = [feature("camera", {"type": "Point", "coordinates": [lon, lat]}),
                feature("best_estimate", _polygon(fp.best, fp, lonlat), **props)]
    features += [feature("probability", _polygon(fp.p >= c, fp, lonlat), at_least=c) for c in CONTOURS]
    features.append(feature("equal_area_disk", {"type": "Point", "coordinates": [round(dlon, 7), round(dlat, 7)]},
                            radius_m=round(radius, 1)))
    (odir / "footprint.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                                            encoding="utf-8")
    i, j = np.nonzero(fp.p > 0)
    clon, clat = lonlat(fp.x[j], fp.x[i])
    pd.DataFrame({"latitude": np.round(clat, 7), "longitude": np.round(clon, 7),
                  "east_m": fp.x[j], "north_m": fp.x[i], "probability": np.round(fp.p[i, j], 3),
                  "best_estimate": fp.best[i, j]}).to_csv(odir / "footprint_cells.csv", index=False)


def _figure(fp: Footprint, lat: float, lon: float, placed: bool, title: str, path: Path, settings: Settings) -> None:
    from .report import plots
    from .report.basemap import imagery_patch
    plt = plots.plt
    half = float(fp.x[-1] + fp.cell_m / 2)
    ext = (-half, half, -half, half)
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    patch = imagery_patch(lat, lon, settings, half_m=half)
    if patch is not None:
        img, mpp, (cx, cy) = patch
        ax.imshow(img, extent=(-cx * mpp, (img.shape[1] - cx) * mpp, (cy - img.shape[0]) * mpp, cy * mpp))
    im = ax.imshow(np.where(fp.p >= 0.02, fp.p, np.nan), extent=ext, origin="lower", cmap=plots.BLUE_RAMP,
                   vmin=0, vmax=1, alpha=0.65)
    if fp.best.any():
        ax.contour(fp.x, fp.x, fp.best.astype(float), [0.5], colors=[plots.SLOTS[1]], linewidths=2)
        ax.plot([], [], color=plots.SLOTS[1], lw=2, label="best estimate")
    de, dn, r = fp.disk()
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(de + r * np.cos(t), dn + r * np.sin(t), color="white", lw=1.5, ls="--", label="equal-area disk")
    ax.scatter([0], [0], s=40, color="white", edgecolor=plots.TEXT, zorder=5,
               label="reviewed position" if placed else "published position")
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.grid(False)
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#777777", framealpha=0.8, labelcolor="white")
    fig.colorbar(im, ax=ax, label="probability that the camera sees it", shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def analyze(cam_id: str, settings: Settings, source: Path, fallback: Path | None, out: Path, heights: Path | None,
            max_range_m: float, cell_m: float, checks: bool) -> list[dict]:
    rows = []
    for ep in finished_epochs(cam_id, source, fallback):
        t0 = time.time()
        info = ep.result.get("epoch", {})
        row = {"camId": cam_id, "epoch": ep.name, "start": info.get("start"), "end": info.get("end"),
               "confidence": ep.estimate.get("confidence")}
        try:
            level, water, flags = _checks(ep, settings) if checks else ({"ok": None}, {"ok": None}, [])
            view, lat, lon, height_source = view_of(ep, heights, level)
            faults = reviews.uncorrected(reviews.lookup(cam_id, ep.name))
            flags += [f"the reviewer says the {f} is wrong, without a better value" for f in faults]
            fp = footprint(view, max_range_m, cell_m)
            de, dn, radius = fp.disk()
            dlon, dlat = _to_lonlat(lat, lon)(de, dn)
            if not fp.best.any():
                flags.append("the best-estimate camera sees no ground within range")
            row |= {"status": "check" if False in (level["ok"], water["ok"]) or faults or not fp.best.any() else
                    "ok" if checks and None not in (level["ok"], water["ok"]) else "not fully checked",
                    "latitude": lat, "longitude": lon, "azimuth_deg": round(view.cam.yaw, 1),
                    "hfov_deg": round(view.cam.hfov, 1), "height_m": round(view.height, 2),
                    "height_source": height_source, "max_range_m": max_range_m,
                    "area_m2": round(fp.area_m2), "min_cell_m": None if water["ok"] is False else fp.min_cell_m}
            row |= {f"overlap_{s}m": v for s, v in fp.overlap.items()}
            row |= {"disk_latitude": round(dlat, 6), "disk_longitude": round(dlon, 6), "disk_radius_m": round(radius, 1),
                    "photo_water_share": water.get("photo_share"), "map_water_share": water.get("map_share"),
                    "horizon_ok": level["ok"], "flags": " | ".join(flags)}
            odir = out / cam_id / ep.name
            odir.mkdir(parents=True, exist_ok=True)
            _write(fp, lat, lon, {k: v for k, v in row.items() if k != "seconds"}, odir)
            _figure(fp, lat, lon, view.placed, f"{cam_id} {ep.name}: class {row['confidence']}, {row['status']}",
                    odir / "footprint.png", settings)
        except Exception as e:  # noqa: BLE001 - report and continue
            log.exception("%s %s failed", cam_id, ep.name)
            row |= {"status": "error", "flags": f"error: {e}"}
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
    return rows


def _collect(out: Path) -> int:
    """``footprints.geojson``: the best-estimate polygons of every epoch in the summary."""
    features = []
    summary = pd.read_csv(out / "footprint_summary.csv")
    for r in summary[summary["status"] != "error"].itertuples():
        d = json.loads((out / r.camId / r.epoch / "footprint.geojson").read_text(encoding="utf-8"))
        features += [f for f in d["features"] if f["properties"]["kind"] == "best_estimate" and f["geometry"]]
    (out / "footprints.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                                            encoding="utf-8")
    return len(features)


def _line(r: dict) -> str:
    if r["status"] == "error":
        return f"{r['camId']} {r.get('epoch', '')}: {r['flags']}"
    size = "" if r["min_cell_m"] is None else f"usable from {r['min_cell_m']} m cells, "
    return (f"{r['camId']} {r['epoch']}: class {r['confidence']}, {r['area_m2']:.0f} m2, {size}{r['status']}" + (f" ({r['flags']})" if r["flags"] else ""))


def run(cams: list[str], settings: Settings, source: Path, fallback: Path | None, out: Path, workers: int = 4,
        heights: Path | None = None, max_range_m: float = MAX_RANGE_M, cell_m: float = CELL_M,
        checks: bool = True) -> None:
    """Footprints of ``cams`` from their finished results, written to ``out``."""
    if not cams:
        return
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, settings, source, fallback, out, heights, max_range_m, cell_m, checks) for c in cams]
    run_cameras(analyze, jobs, workers, out / "footprint_summary.csv", _line,
                failed=lambda e: {"epoch": "", "status": "error", "flags": f"error: {e}"})
    print(f"{_collect(out)} footprints -> {out / 'footprints.geojson'}")


def main(argv=None) -> None:
    """``python -m hivis_orient.footprint``: the same as ``hivis-orient footprint``."""
    import sys

    from .cli import main as cli
    cli(["footprint", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
