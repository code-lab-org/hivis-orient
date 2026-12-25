"""Shared HTTP session with retries, per-host throttling and a JSON disk cache."""
from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..config import (NIMS_BASE, NLDI_BASE, OPEN_METEO_ARCHIVE, THREEDEP_EXPORT, USER_AGENT,
                      USGS_IMAGERY_TILES)

log = logging.getLogger(__name__)


class LoggedRetry(Retry):
    """Retries that say so when a server makes us wait. urllib3 sleeps silently, for as long as the
    server's ``Retry-After`` asks, which can be many minutes for an hourly request limit."""

    host = "server"

    def increment(self, method=None, url=None, response=None, error=None, _pool=None, _stacktrace=None):
        new = super().increment(method, url, response, error, _pool, _stacktrace)
        new.host = getattr(_pool, "host", self.host)
        return new

    def sleep(self, response=None) -> None:
        asked = self.get_retry_after(response) if response is not None and self.respect_retry_after_header else None
        if asked or (response is not None and response.status == 429):
            log.warning("%s: %s (HTTP %d); waiting %.0f s before trying again", self.host,
                        "request limit reached" if response.status == 429 else "asked to wait",
                        response.status, asked or self.get_backoff_time())
        super().sleep(response)


class Pacer:
    """Request slots per host shared by several processes, so that together they keep to the
    rate of one, and a worker can use the slots the others leave idle.

    Pass it to the workers when they start (it holds a lock and shared memory) and install it
    there with :func:`use_pacer`. Hosts not listed share one slot, which can only slow them."""

    HOSTS = tuple(urlparse(u).netloc for u in (NIMS_BASE, NLDI_BASE, OPEN_METEO_ARCHIVE, THREEDEP_EXPORT,
                                               USGS_IMAGERY_TILES))

    def __init__(self, ctx=None):
        ctx = ctx or multiprocessing.get_context()
        self._lock = ctx.Lock()
        self._last = ctx.Array("d", len(self.HOSTS) + 1, lock=False)

    def reserve(self, host: str, interval: float) -> float:
        """Take the host's next slot; returns the seconds to wait for it."""
        i = self.HOSTS.index(host) if host in self.HOSTS else len(self.HOSTS)
        with self._lock:
            now = time.monotonic()       # the same clock in every process of the machine
            self._last[i] = slot = max(now, self._last[i] + interval)
        return slot - now


_pacer: Pacer | None = None


def use_pacer(pacer: Pacer | None) -> None:
    """Pace every :class:`Http` of this process with ``pacer`` (None: each on its own)."""
    global _pacer
    _pacer = pacer


class Http:
    def __init__(self, min_interval: dict[str, float] | None = None, default_interval: float = 0.2):
        self.session = requests.Session()
        retry = LoggedRetry(
            total=5,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=32)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.session.headers["User-Agent"] = USER_AGENT
        self._min_interval = min_interval or {}
        self._default_interval = default_interval
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc
        interval = self._min_interval.get(host, self._default_interval)
        if interval <= 0:
            return
        if _pacer is not None:
            wait = _pacer.reserve(host, interval)
        else:
            with self._lock:
                now = time.monotonic()
                wait = self._last.get(host, 0.0) + interval - now
                self._last[host] = max(now, self._last.get(host, 0.0) + interval)
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str, params: dict | None = None, headers: dict | None = None,
            timeout: float = 60, stream: bool = False) -> requests.Response:
        self._throttle(url)
        r = self.session.get(url, params=params, headers=headers, timeout=timeout, stream=stream)
        r.raise_for_status()
        return r

    def get_json(self, url: str, params: dict | None = None, headers: dict | None = None) -> Any:
        return self.get(url, params=params, headers=headers).json()


class JsonCache:
    """Tiny on-disk cache keyed by request identity."""

    def __init__(self, root: Path):
        self.root = Path(root) / "json"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        h = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.root / h[:2] / f"{h}.json"

    def get_or_fetch(self, key: str, fetch: Callable[[], Any], max_age_s: float | None = None) -> Any:
        p = self._path(key)
        if p.exists() and (max_age_s is None or time.time() - p.stat().st_mtime < max_age_s):
            with open(p, encoding="utf-8") as f:
                return json.load(f)["value"]
        value = fetch()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"key": key, "value": value}, f)
        tmp.replace(p)
        return value
