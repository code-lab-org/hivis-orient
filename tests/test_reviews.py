"""Reviewed orientations: epoch rows before camera rows."""
from hivis_orient import reviews


def test_lookup(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("camId,epoch,azimuth_deg,azimuth_tol_deg,lat,lng,source,date,note\n"
                 "A,,67.5,,,,check,2026-12-23,\n"
                 "A,epoch1,120,10,42.1,-112.4,check,2026-12-23,moved\n")
    reviews.load.cache_clear()
    r0 = reviews.lookup("A", "epoch0", str(p))
    assert r0["azimuth_deg"] == 67.5 and r0["azimuth_tol_deg"] == reviews.DEFAULT_TOL_DEG and r0["lat"] is None
    r1 = reviews.lookup("A", 1, str(p))
    assert r1["azimuth_deg"] == 120 and r1["lat"] == 42.1 and r1["note"] == "moved"
    assert reviews.lookup("B", 0, str(p)) is None
    assert reviews.lookup("A", None, str(p))["azimuth_deg"] == 67.5
    assert reviews.lookup("A", 0, str(tmp_path / "missing.csv")) is None


def test_repository_reviews_parse():
    reviews.load.cache_clear()
    r = reviews.lookup("ID_Portneuf_River_at_Pocatello", "epoch0")
    assert r is not None and 45 <= r["azimuth_deg"] <= 90


def test_upsert_keeps_other_rows_and_columns(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("camId,epoch,azimuth_deg,azimuth_tol_deg,lat,lng,source,date,note\n"
                 "A,,67.5,22.5,,,check,2026-12-23,\"a, b\"\n"
                 "B,,10,5,,,check,2026-12-23,\n")
    rows = reviews.upsert({"camId": "C", "epoch": "epoch1", "flag": "wrong", "note": "flipped"}, p)
    assert [r["camId"] for r in rows] == ["A", "B", "C"] and rows[2]["flag"] == "wrong" and rows[2]["date"]
    rows = reviews.upsert({"camId": "A", "epoch": "", "azimuth_deg": "370", "flag": "ok"}, p)
    assert [r["camId"] for r in rows] == ["A", "B", "C"] and rows[0]["azimuth_deg"] == "10"
    assert reviews.lookup("A", 0, str(p))["flag"] == "ok"
    assert reviews.lookup("C", 1, str(p))["azimuth_deg"] is None
    rows = reviews.upsert({"camId": "B", "epoch": ""}, p, delete=True)
    assert [r["camId"] for r in rows] == ["A", "C"]
    assert reviews.read_rows(p)[0]["note"] == ""                       # replaced row: note cleared
    assert "flag" in p.read_text().splitlines()[0]


def test_upsert_rejects_bad_values(tmp_path):
    import pytest
    p = tmp_path / "r.csv"
    for bad in ({"camId": ""}, {"camId": "A", "flag": "maybe"}, {"camId": "A", "azimuth_deg": "east"},
                {"camId": "A", "position_tol_m": "-5"}, {"camId": "A", "position_tol_m": "nan"}):
        with pytest.raises(ValueError):
            reviews.upsert(bad, p)
    assert not p.exists()


def test_position_tolerance(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("camId,epoch,azimuth_deg,azimuth_tol_deg,lat,lng,source,date,note,flag\n"        # before the column
                 "A,,,,42.1,-112.4,check,2026-12-23,,ok\nB,,,,,,check,2026-12-23,,ok\n")
    tol = lambda cam: reviews.position_tol(reviews.lookup(cam, 0, str(p)))           # noqa: E731
    reviews.load.cache_clear()
    assert (tol("A"), tol("B"), tol("C")) == (reviews.DEFAULT_POSITION_TOL_M, None, None)
    reviews.upsert({"camId": "A", "epoch": "", "lat": "42.1", "lng": "-112.4", "position_tol_m": "25"}, p)
    reviews.upsert({"camId": "C", "epoch": "", "position_tol_m": "60", "flag": "ok"}, p)     # the NIMS position
    assert (tol("A"), tol("B"), tol("C")) == (25, None, 60)


def test_heights_and_what_is_wrong(tmp_path):
    import pytest
    p = tmp_path / "r.csv"
    get = lambda: reviews.lookup("A", 0, str(p))           # noqa: E731
    reviews.upsert({"camId": "A", "epoch": "", "flag": "wrong", "wrong_parts": "position;azimuth", "azimuth_deg": "20",
                    "height_m": "8", "mount": "bridge"}, p)
    assert reviews.uncorrected(get()) == ["position"] and reviews.height(get()) == (8, pytest.approx(2.4))
    assert get()["mount"] == "bridge"
    reviews.upsert({"camId": "A", "epoch": "", "flag": "ok", "wrong_parts": "tilt", "height_m": "8", "height_tol_m": "1"}, p)
    assert reviews.uncorrected(get()) == [] and reviews.height(get()) == (8, 1)
    for bad in ({"wrong_parts": "lens"}, {"mount": "drone"}, {"height_m": "0"}):
        with pytest.raises(ValueError):
            reviews.upsert({"camId": "A"} | bad, p)
