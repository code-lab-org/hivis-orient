"""NIMS file listing: quarter-wise windows instead of one request per sampled day (no network)."""
import numpy as np
import pandas as pd

from hivis_orient.api.nims import NimsClient
from hivis_orient.config import Settings
from hivis_orient.ingest.sampler import sample_camera

CAM = "XX_Test_Cam"


def _name(t: pd.Timestamp) -> str:
    return f"{CAM}___{t.strftime('%Y-%m-%dT%H-%M-%S')}Z.jpg"


class FakeNims(NimsClient):
    """Serves an image every ``every`` minutes (newest first, like the API) and counts calls."""

    def __init__(self, settings, every=15):
        super().__init__(settings)
        self.every, self.calls = every, []

    def list_files(self, cam_id, after=None, before=None, limit=50000, cache=True):
        self.calls.append((after, before))
        t = pd.date_range(pd.Timestamp(after).ceil(f"{self.every}min"), before, freq=f"{self.every}min",
                          inclusive="left")
        return [_name(x) for x in t[::-1][:limit]]


def test_quarter_windows_cover_the_range_and_split_when_full(tmp_path):
    s = Settings(data_dir=tmp_path, output_dir=tmp_path / "out")
    nims = FakeNims(s, every=60)
    start, end = pd.Timestamp("2026-01-10 05:00", tz="UTC"), pd.Timestamp("2026-04-02", tz="UTC")
    files = nims.list_files_range(CAM, start, end)
    assert len(nims.calls) == 2                              # Jan-Mar, Apr (partial)
    assert len(files) == len(set(files)) == int((end - start) / pd.Timedelta(hours=1))
    nims.calls.clear()
    files2 = nims.list_files_range(CAM, start, end, limit=500)   # a quarter of hourly files > 500
    assert sorted(files2) == sorted(files) and len(nims.calls) > 2


class FakeWeather:
    """Clear skies every day."""

    def hourly(self, lat, lon, start, end):
        idx = pd.date_range(pd.Timestamp(start).floor("h"), end, freq="h", tz="UTC")
        n = len(idx)
        return pd.DataFrame({"cloud_cover": np.zeros(n), "cloud_cover_low": np.zeros(n),
                             "shortwave_radiation": np.full(n, 600.0), "direct_radiation": np.full(n, 500.0)},
                            index=idx)


def test_sampling_a_year_needs_about_one_request_per_quarter(tmp_path):
    s = Settings(data_dir=tmp_path, output_dir=tmp_path / "out")
    nims = FakeNims(s, every=15)
    now = pd.Timestamp.now(tz="UTC").floor("D")
    cam = {"camId": CAM, "tz": "America/Chicago", "lat": 41.0, "lng": -96.0,
           "newestImageDT": now.isoformat(), "createdDate": (now - pd.Timedelta(days=800)).isoformat()}
    man = sample_camera(cam, s, nims, FakeWeather())
    assert len(nims.calls) <= 6                               # was one request per sampled day
    days = man["date_local"].nunique()
    assert days >= 20 and len(man) > 20 * days                 # ~2 clear days a month, full days of frames
    assert (man["sun_el"] > s.min_sun_elevation_deg).all()


def test_keyless_requests_are_paced_under_the_hourly_limit():
    s = Settings(waterdata_api_key=None)
    assert 3600 / s.nims_interval < 2000
    assert Settings(waterdata_api_key="k").nims_interval == s.min_interval_api
