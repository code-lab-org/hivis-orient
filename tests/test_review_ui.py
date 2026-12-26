"""The review page's server: items from orientation.json, figures, review writes."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from hivis_orient import reviews, review_ui


def _fixture(tmp_path):
    ed = tmp_path / "out" / "XX_Cam" / "epoch0"
    ed.mkdir(parents=True)
    (ed / "orientation.json").write_text(json.dumps({
        "camera": {"camId": "XX_Cam", "lat": "40.1", "lng": "-105.2", "camName": "Cam"},
        "estimate": {"azimuth_deg": 90.0, "azimuth_ci95_deg": [85, 95], "hfov_deg": 60, "confidence": "A"},
        "epoch": {"index": 0, "start": "2026-01-01", "end": "2026-02-01", "days": ["2026-01-05", "2026-01-06"]}}))
    (ed / "fov_map.png").write_bytes(b"\x89PNG fake")
    (ed / "secret.txt").write_text("no")
    return tmp_path / "out", tmp_path / "reviews.csv"


def test_collect(tmp_path):
    out, _ = _fixture(tmp_path)
    (it,) = review_ui.collect(out)
    assert it["camId"] == "XX_Cam" and it["lat"] == 40.1 and it["figures"] == ["fov_map.png"] and it["nEpochs"] == 1


def test_server_round_trip(tmp_path):
    out, rpath = _fixture(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), review_ui.make_handler(out.resolve(), rpath, review_ui.collect(out)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "basemap.nationalmap.gov" in page and "__TILES__" not in page
        assert json.loads(urllib.request.urlopen(base + "/api/items").read())["items"][0]["camId"] == "XX_Cam"
        assert urllib.request.urlopen(base + "/fig/XX_Cam/epoch0/fov_map.png").read().startswith(b"\x89PNG")
        for bad in ("/fig/XX_Cam/epoch0/secret.txt", "/fig/../reviews.csv"):
            try:
                urllib.request.urlopen(base + bad)
                raise AssertionError(bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404
        req = urllib.request.Request(base + "/api/review", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"camId": "XX_Cam", "epoch": "", "flag": "wrong",
                                                      "azimuth_deg": "270", "note": "flipped"}).encode())
        rows = json.loads(urllib.request.urlopen(req).read())
        assert rows[0]["flag"] == "wrong"
        reviews.load.cache_clear()
        assert reviews.lookup("XX_Cam", 0, str(rpath))["azimuth_deg"] == 270
        req = urllib.request.Request(base + "/api/review", method="POST",
                                     data=json.dumps({"camId": "XX_Cam", "flag": "nope"}).encode())
        try:
            urllib.request.urlopen(req)
            raise AssertionError("bad flag accepted")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_frames(tmp_path):
    import pandas as pd
    t = pd.to_datetime(["2026-01-05T15:00Z", "2026-01-05T19:00Z", "2026-01-06T19:00Z", "2026-01-06T23:59Z",
                        "2026-03-01T19:00Z"], utc=True)
    man = pd.DataFrame({"camId": "XX_Cam", "filename": [f"f{i}.jpg" for i in range(5)], "time": t,
                        "date_local": [x.date() for x in t], "day_type": ["clear", "clear", "overcast", "overcast", "clear"],
                        "sun_az": [120, 180, 181, 240, 180], "sun_el": [10, 30, 31, -2, 40]})
    mp = tmp_path / "XX_Cam.parquet"
    man.to_parquet(mp)
    r = review_ui.frames(mp, ["2026-01-05", "2026-01-06"], "America/Denver")
    assert [f["filename"] for f in r["frames"]] == ["f1.jpg", "f2.jpg"]      # sun highest per day, epoch days only
    assert r["best"] == 0                                                  # clear day before a higher cloudy sun
    assert r["frames"][0]["full"].endswith("/overlay/XX_Cam/f1.jpg") and r["frames"][0]["local"].startswith("2026-01-05 12:00")
    assert review_ui.frames(tmp_path / "missing.parquet", None, None) == {"frames": [], "best": None}


def test_flow_route(tmp_path):
    out, rpath = _fixture(tmp_path)
    seen = []
    def flow(it):
        seen.append(it["_nwis"])
        return {"downstream": 10.0, "upstream": 190.0, "nearest": [40.1, -105.2], "distance": 5.0, "method": "stub"}
    items = review_ui.collect(out)
    items[0]["_nwis"] = "0123"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), review_ui.make_handler(out.resolve(), rpath, items, flow=flow))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert json.loads(urllib.request.urlopen(base + "/api/flow/XX_Cam").read())["upstream"] == 190.0
        assert json.loads(urllib.request.urlopen(base + "/api/flow/Nope").read()) is None
        assert seen == ["0123"]
        items_json = json.loads(urllib.request.urlopen(base + "/api/items").read())["items"]
        assert all(not k.startswith("_") for k in items_json[0])            # private fields stay on the server
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert review_ui.flow_lookup(None)({"camId": "X"}) is None


def _call(base, path, body=None):
    req = urllib.request.Request(base + path, method="GET" if body is None else "POST",
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_checks_preview_solver_and_aerial(tmp_path, monkeypatch):
    from hivis_orient.config import Settings
    from hivis_orient.geometry.camera import Camera
    out, rpath = _fixture(tmp_path)
    p = out / "XX_Cam" / "epoch0" / "orientation.json"
    d = json.loads(p.read_text())
    cam = Camera.from_hfov(90.0, -10.0, 0.0, 60.0, 720, 540)
    d["camera_model"] = cam.to_dict()
    d["estimate"] |= {"azimuth_sd_deg": 1.0, "elevation_sd_deg": 0.3, "roll_sd_deg": 0.3, "hfov_sd_deg": 0.5}
    p.write_text(json.dumps(d))
    for name, table in (("footprint", "camId,epoch,status,flags,min_cell_m,latitude,longitude,azimuth_deg\n"
                                      "XX_Cam,epoch0,check,horizon | water,,40.1,-105.2,90\n"),
                        ("height", "camId,epoch,note,height_above_water_m\nXX_Cam,epoch0,fitted,7.5\n")):
        (tmp_path / f"out_{name}").mkdir()
        (tmp_path / f"out_{name}" / f"{name}_summary.csv").write_text(table)
    image = tmp_path / "a.jpg"
    image.write_bytes(b"jpeg")
    asked = []
    monkeypatch.setattr(review_ui.imagery, "fetch", lambda kind, *a: asked.append(kind) or image)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), review_ui.make_handler(
        out.resolve(), rpath, review_ui.collect(out), settings=Settings(data_dir=tmp_path / "d")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base, ep = f"http://127.0.0.1:{httpd.server_address[1]}", {"dir": "XX_Cam", "epochDir": "epoch0"}
    try:
        (it,) = json.loads(_call(base, "/api/items")[1])["items"]
        assert it["check"]["flags"] == ["horizon", "water"] and it["check"]["cell"] is None and it["height"] == 7.5
        (s, w), (n, e) = it["aerial"]
        assert s < 40.1 < n and w < -105.2 < e
        assert _call(base, "/aerial/XX_Cam/photo") == (200, b"jpeg") and asked == ["photo"]
        assert _call(base, "/aerial/XX_Cam/secret")[0] == _call(base, "/aerial/Nope/photo")[0] == 404
        r = json.loads(_call(base, "/api/preview", ep | {"lat": "", "lng": "", "azimuth_deg": "", "height_m": ""})[1])
        assert (r["height_m"], r["height_source"]) == (7.5, "fitted") and r["geometry"]["type"] == "Polygon"
        far = json.loads(_call(base, "/api/preview", ep | {"height_m": "3", "azimuth_deg": "270"})[1])
        assert far["height_source"] == "reviewed" and max(x for x, _ in far["geometry"]["coordinates"][0]) < -105.199
        match = {"u": 0.5, "v": 0.5, "lat": 40.1, "lng": -105.199}                  # due east, in the middle
        r = json.loads(_call(base, "/api/solve", ep | {"matches": [match]})[1])
        assert abs(r["azimuth"]["azimuth_deg"] - 90) < 0.5 and r["position"] is None and r["needed"] == 2
        r = json.loads(_call(base, "/api/solve", ep | {"matches": [match], "wrong_parts": "azimuth"})[1])
        assert r["needed"] == 3                                                     # the known azimuth is not trusted
        assert _call(base, "/api/solve", ep | {"matches": [{"u": 0.5}]})[0] == 400
        assert _call(base, "/api/preview", {"dir": "Nope", "epochDir": "epoch0"})[0] == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_aerial_images_fall_back_and_are_cached(tmp_path):
    import io

    import numpy as np
    from PIL import Image
    from hivis_orient.api import imagery
    from hivis_orient.config import AERIAL_SERVICES, Settings

    def jpeg(value):
        b = io.BytesIO()
        Image.fromarray(np.full((40, 40, 3), value, np.uint8)).save(b, "JPEG")
        return b.getvalue()

    class Http:
        urls = []

        def get(self, url, params, timeout):
            self.urls.append(url)
            return type("R", (), {"content": jpeg(0 if url == AERIAL_SERVICES[0] else 120)})
    s = Settings(data_dir=tmp_path)
    f = imagery.fetch("photo", 64.47, -146.93, s, Http())                          # no NAIP there: blank
    assert Http.urls == list(AERIAL_SERVICES) and f.read_bytes() == jpeg(120)
    assert imagery.fetch("photo", 64.47, -146.93, s, Http()) == f and len(Http.urls) == 2
