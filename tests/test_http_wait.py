"""A wait asked for by a server is logged (local server only)."""
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hivis_orient.api.http import Http


@pytest.fixture
def server():
    """A server that gives the replies in ``srv.replies`` (status, headers), then 200 {}."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, headers = self.server.replies.pop(0) if self.server.replies else (200, {})
            self.send_response(status)
            for k, v in ({"Content-Length": "2"} | headers).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("replies, messages, slept", [
    ([(429, {"Retry-After": "1740"})], ["request limit reached (HTTP 429); waiting 1740 s"], [1740]),
    ([(503, {"Retry-After": "30"})], ["asked to wait (HTTP 503); waiting 30 s"], [30]),
    ([(429, {}), (429, {})], ["waiting 0 s", "waiting 2 s"], [2]),         # urllib3's own back-off
    ([(500, {})], [], []),
    ([], [], [])])
def test_waits_are_logged(server, monkeypatch, caplog, replies, messages, slept):
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    server.replies = list(replies)
    assert Http(default_interval=0).get_json(f"http://127.0.0.1:{server.server_port}/x?api_key=secret") == {}
    got = [r.getMessage() for r in caplog.records if r.name == "hivis_orient.api.http"]
    assert len(got) == len(messages) and all(m in g and g.startswith("127.0.0.1: ") for m, g in zip(messages, got))
    assert all("secret" not in g for g in got)
    assert waits == slept
