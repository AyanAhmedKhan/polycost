"""The shared request function, against a real local server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from polycost import _http


class Oops(RuntimeError):
    pass


@pytest.fixture
def server(monkeypatch):
    """Yields ``(url, script, seen)``: queue responses in script, read requests in seen."""
    monkeypatch.setattr(_http.time, "sleep", lambda s: waits.append(s))
    script, seen, waits = [], [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(dict(self.headers))
            status, headers, body = script.pop(0)
            if status is None:
                self.connection.close()
                return
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", script, seen, waits
    httpd.shutdown()
    httpd.server_close()


def ask(url, **kwargs):
    return _http.request_json(url, service="Svc", error=Oops, headers={"X-Key": "SECRET"}, **kwargs)


OK = (200, {}, json.dumps({"n": 1}).encode())


def test_redirects_are_refused_so_keys_stay_put(server):
    url, script, seen, _ = server
    script += [(302, {"Location": url + "/elsewhere"}, b""), OK]
    with pytest.raises(Oops, match="redirect") as info:
        ask(url)
    assert len(seen) == 1
    assert "SECRET" not in str(info.value)


@pytest.mark.parametrize(
    "failure", [(503, {}, b"busy"), (429, {}, b""), (None, {}, b""), (200, {}, b"<html>")]
)
def test_transient_failures_are_retried(server, failure):
    url, script, _, _ = server
    script += [failure, OK]
    assert ask(url) == {"n": 1}


@pytest.mark.parametrize("failure", [(503, {}, b"busy"), (None, {}, b""), (200, {}, b"<html>")])
def test_lasting_failures_use_the_backend_exception(server, failure):
    url, script, _, _ = server
    script += [failure] * 3
    with pytest.raises(Oops):
        ask(url, max_retries=2)


def test_retry_after_is_honoured(server):
    url, script, _, waits = server
    script += [(429, {"Retry-After": "7"}, b""), OK]
    ask(url)
    assert waits == [7.0]


def test_client_errors_are_not_retried(server):
    url, script, seen, _ = server
    script += [(400, {}, b"bad model")]
    with pytest.raises(Oops, match="bad model"):
        ask(url)
    assert len(seen) == 1


def test_an_error_inside_a_200_is_reported(server):
    url, script, _, _ = server
    script += [(200, {}, b'{"error": "model not loaded"}')]
    with pytest.raises(Oops, match="model not loaded"):
        ask(url)


def test_an_error_body_cut_short_is_still_just_an_error(server):
    url, script, _, _ = server
    script += [(503, {"Content-Length": "500"}, b"busy"), OK]
    assert ask(url) == {"n": 1}


@pytest.mark.parametrize("key", ["sk-secret\r\nX: y", "sk-\u2026secret"])
def test_an_unusable_key_fails_at_once_without_showing_it(key):
    with pytest.raises(Oops, match="copy it again") as info:
        _http.request_json("https://example.test", service="Svc", error=Oops, headers={"K": key})
    assert "secret" not in str(info.value)


def test_an_address_without_a_scheme_is_named():
    with pytest.raises(Oops, match="'myhost/api' is not a web address"):
        _http.request_json("myhost/api", service="Svc", error=Oops)


def test_stray_whitespace_around_a_key_is_dropped():
    from polycost import DeepInfraClient, GeminiClient, OllamaClient

    for client in (DeepInfraClient, GeminiClient, OllamaClient):
        assert client(api_key=" key\r\n").api_key == "key"
