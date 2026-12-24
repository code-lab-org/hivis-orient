"""Request pacing shared by the batch workers (no network)."""
import multiprocessing
import time

import pytest

from hivis_orient.api import http
from hivis_orient.api.http import Http, Pacer

HOST = "api.waterdata.usgs.gov"
GAP = 0.05


def _requests(pacer, n, out):
    http.use_pacer(pacer)
    h = Http(min_interval={HOST: GAP})
    for _ in range(n):
        h._throttle(f"https://{HOST}/nims/v0/cameras")
        out.put(time.monotonic())


def test_two_processes_together_keep_the_rate_of_one():
    ctx = multiprocessing.get_context("spawn")
    pacer, out = Pacer(ctx), ctx.Queue()
    ps = [ctx.Process(target=_requests, args=(pacer, 15, out)) for _ in range(2)]
    [p.start() for p in ps]
    t = sorted(out.get(timeout=60) for _ in range(30))
    [p.join(30) for p in ps]
    assert t[-1] - t[0] >= 29 * GAP - 0.03            # each on its own would take half as long


@pytest.fixture
def pacer():
    p = Pacer()
    http.use_pacer(p)
    yield p
    http.use_pacer(None)


def test_instances_share_slots_per_host_and_unknown_hosts_share_one(pacer, monkeypatch):
    slept = []
    monkeypatch.setattr(http.time, "sleep", slept.append)
    a, b = Http(default_interval=10.0), Http(default_interval=10.0)
    a._throttle(f"https://{HOST}/x")
    b._throttle(f"https://{HOST}/y")
    assert len(slept) == 1 and slept[0] == pytest.approx(10, abs=0.5)
    a._throttle("https://elevation.nationalmap.gov/x")          # another host: its own slot
    assert len(slept) == 1
    a._throttle("https://one.example/")
    b._throttle("https://two.example/")
    assert len(slept) == 2


def test_unthrottled_hosts_do_not_use_the_pacer(pacer, monkeypatch):
    monkeypatch.setattr(pacer, "reserve", lambda *a: pytest.fail("reserved"))
    Http(default_interval=0.0)._throttle("https://usgs-nims-images.s3.amazonaws.com/x")


def test_the_nims_and_dem_hosts_are_listed():
    assert HOST in Pacer.HOSTS and "elevation.nationalmap.gov" in Pacer.HOSTS and "" not in Pacer.HOSTS
