"""A local web page for a person to review the orientation results, one camera epoch at a time.

``hivis_orient --output-dir outputs_all review`` serves, on 127.0.0.1 only, the field-of-view
map of each epoch (an interactive one on USGS imagery, and the pipeline's ``fov_map.png``) with
the other diagnostic figures, frames from the camera (loaded by the browser from the public
NIMS S3 bucket, chosen from the epoch's frame manifest), and a form whose flag, azimuth, position and note are written to
``reviews/orientation_reviews.csv`` (:mod:`hivis_orient.reviews`). Standard library only.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

from . import reviews
from .config import S3_BASE, USGS_IMAGERY_TILES, Settings

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("review_ui.html")
FIGURES = ("fov_map.png", "sun_track_overlay.png", "skyline_match.png", "yaw_evidence.png",
           "masks.png", "illumination_stats.png")


def _num(v):
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def frames(manifest: Path, days: list[str] | None, tz: str | None, limit: int = 40) -> dict:
    """Frames of an epoch to show: on each sampled day the one with the sun highest (clear days
    first), at most ``limit`` days spread over the epoch. The default is the clear-day frame with
    the sun highest. URLs point at the public S3 bucket (thumbnail, 720 px, full resolution)."""
    if not manifest.exists():
        return {"frames": [], "best": None}
    m = pd.read_parquet(manifest, columns=["camId", "filename", "time", "date_local", "day_type", "sun_az", "sun_el"])
    m["date_local"] = m["date_local"].astype(str)
    if days:
        m = m[m["date_local"].isin(set(days))]
    m = m[m["sun_el"].fillna(-90) > 0]
    if m.empty:
        return {"frames": [], "best": None}
    m["clear"] = m["day_type"].eq("clear")
    per_day = m.sort_values("sun_el").groupby("date_local").tail(1).sort_values("time")
    if len(per_day) > limit:          # spread over the epoch, keeping the default frame
        keep = set(per_day.iloc[[round(i * (len(per_day) - 1) / (limit - 1)) for i in range(limit)]].index)
        keep.add(per_day.sort_values(["clear", "sun_el"]).index[-1])
        per_day = per_day.loc[sorted(keep, key=lambda i: per_day.at[i, "time"])]
    best = per_day.sort_values(["clear", "sun_el"]).index[-1]
    out = []
    for i, r in per_day.iterrows():
        t = pd.Timestamp(r["time"])
        try:
            local = t.tz_convert(tz).strftime("%Y-%m-%d %H:%M %Z") if tz else None
        except Exception:  # noqa: BLE001 - an unknown zone only loses the local time
            local = None
        base = f"{S3_BASE}{{}}/{r['camId']}/{r['filename']}"
        out.append({"filename": r["filename"], "utc": t.strftime("%Y-%m-%d %H:%M UTC"), "local": local,
                    "dayType": r["day_type"], "sunAz": round(float(r["sun_az"]), 1),
                    "sunEl": round(float(r["sun_el"]), 1), "thumb": base.format("thumbnail"),
                    "small": base.format("720"), "full": base.format("overlay")})
    return {"frames": out, "best": list(per_day.index).index(best)}


def flow_lookup(settings: Settings | None):
    """camId -> the NHD flow at the camera (downstream and upstream bearings, nearest flowline
    point), from NLDI flowlines; cached on disk by the pipeline's runs, fetched on a miss."""
    if settings is None:
        return lambda it: None
    from .api.nldi import NldiClient
    client, memo, lock = NldiClient(settings), {}, threading.Lock()

    def lookup(it: dict) -> dict | None:
        cam_id = it["camId"]
        with lock:
            if cam_id not in memo:
                f = None
                if it.get("_nwis") and it.get("lat") is not None:
                    try:
                        f = client.flow_info(str(it["_nwis"]), it["lat"], it["lng"])
                    except Exception as e:  # noqa: BLE001 - no flow only loses the arrow
                        log.warning("flow of %s: %s", cam_id, e)
                memo[cam_id] = None if f is None else {
                    "downstream": round(f.downstream_bearing_deg, 1),
                    "upstream": round((f.downstream_bearing_deg + 180) % 360, 1),
                    "nearest": [f.nearest_lonlat[1], f.nearest_lonlat[0]],
                    "distance": round(f.distance_to_river_m, 1), "method": f.method}
            return memo[cam_id]
    return lookup


def collect(output_dir: Path) -> list[dict]:
    """One entry per analysed camera epoch, with what the page shows about it."""
    items = []
    for p in sorted(output_dir.glob("*/epoch*/orientation.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            log.warning("skipping %s: %s", p, e)
            continue
        cam, est, ep = d.get("camera", {}), d.get("estimate") or {}, d.get("epoch", {})
        e1 = (d.get("evidence") or {}).get("E1_metadata_prior") or {}
        stream = [x.get("azimuth") for x in e1.get("directives") or [] if x.get("kind") in ("downstream", "upstream")]
        items.append({
            "camId": cam.get("camId", p.parent.parent.name),
            "dir": p.parent.parent.name,
            "epoch": ep.get("index", int(p.parent.name.removeprefix("epoch") or 0)),
            "epochDir": p.parent.name,
            "start": ep.get("start"), "end": ep.get("end"), "nFrames": ep.get("n_frames"),
            "name": cam.get("camName"), "desc": cam.get("camDesc"),
            "lat": _num(cam.get("lat")), "lng": _num(cam.get("lng")),
            "azimuth": est.get("azimuth_deg"), "azimuthSd": est.get("azimuth_sd_deg"),
            "ci95": est.get("azimuth_ci95_deg"), "hfov": est.get("hfov_deg"),
            "elevation": est.get("elevation_deg"), "roll": est.get("roll_deg"),
            "confidence": est.get("confidence"), "source": est.get("geometry_source"),
            "flags": est.get("flags") or [],
            "stated": (d.get("validation") or {}).get("stated_azimuth_deg"),
            "stream": stream[0] if stream else None,
            "figures": [f for f in FIGURES if (p.parent / f).exists()],
            "tz": cam.get("tz"), "_days": ep.get("days"), "_nwis": cam.get("nwisId"),
        })
    for it in items:                       # epochs per camera, to offer "all epochs" sensibly
        it["nEpochs"] = sum(1 for x in items if x["camId"] == it["camId"])
    return items


def make_handler(output_dir: Path, review_path: Path, items: list[dict], manifests: Path | None = None,
                 flow=None):
    by_key = {(it["dir"], it["epochDir"]): it for it in items}
    by_dir = {it["dir"]: it for it in items}
    flow = flow or (lambda it: None)
    public = [{k: v for k, v in it.items() if not k.startswith("_")} for it in items]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console quiet
            log.debug(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=300" if ctype.startswith("image/") else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                html = PAGE.read_text(encoding="utf-8").replace("__TILES__", USGS_IMAGERY_TILES)
                return self._send(200, html.encode(), "text/html; charset=utf-8")
            if path == "/api/items":
                return self._json({"outputDir": str(output_dir), "reviewFile": str(review_path), "items": public})
            if path.startswith("/api/flow/"):
                it = by_dir.get(path[len("/api/flow/"):].split("/")[0])
                return self._json(None if it is None else flow(it))
            if path.startswith("/api/frames/"):
                it = by_key.get(tuple(path[len("/api/frames/"):].split("/")[:2]))
                if it is None or manifests is None:
                    return self._json({"frames": [], "best": None})
                try:
                    return self._json(frames(manifests / f"{it['camId']}.parquet", it["_days"], it["tz"]))
                except Exception as e:  # noqa: BLE001 - a broken manifest only loses the frames
                    log.warning("frames of %s: %s", it["camId"], e)
                    return self._json({"frames": [], "best": None, "error": str(e)})
            if path == "/api/reviews":
                return self._json(reviews.read_rows(review_path))
            if path.startswith("/fig/"):
                f = (output_dir / path[len("/fig/"):]).resolve()
                if f.is_file() and f.is_relative_to(output_dir) and f.name in FIGURES:
                    return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "image/png")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/review":
                return self._send(404, b"not found", "text/plain")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                delete = bool(body.pop("delete", False))
                rows = reviews.upsert({k: body.get(k) for k in reviews.FIELDS if k in body}, review_path, delete)
            except (ValueError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
            self._json(rows)

    return Handler


def serve(output_dir: Path, review_path: Path | None = None, host: str = "127.0.0.1", port: int = 8765,
          open_browser: bool = True, manifests: Path | None = None, settings: Settings | None = None) -> None:
    output_dir = Path(output_dir).resolve()
    review_path = Path(review_path) if review_path else reviews.REVIEWS
    print(f"reading results in {output_dir} ...", flush=True)
    items = collect(output_dir)
    if not items:
        print(f"no orientation.json under {output_dir}")
        return
    httpd = ThreadingHTTPServer((host, port), make_handler(output_dir, review_path, items, manifests,
                                                           flow_lookup(settings)))
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"{len(items)} camera epochs; reviews go to {review_path}\nreview page: {url}  (Ctrl+C to stop)",
          flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
