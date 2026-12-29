"""One JSON-over-HTTPS request function, shared by every network backend.

Stdlib only. It exists so that three rules hold everywhere at once: redirects
are refused, because urllib would forward the API key to the new host; every
transient failure is retried and every final one is reported as the backend's
own exception; and credentials never appear in an error message.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
_MAX_DELAY = 60.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # urllib then raises the 3xx as an HTTPError


#: Indirection so tests can replace the network.
open_url = urllib.request.build_opener(_NoRedirect).open


def request_json(
    url: str,
    *,
    service: str,
    error: type[Exception],
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    max_retries: int = 4,
    rate_limit_delay: float = 1.0,
    explain: Callable[[int, str], Exception | None] = lambda status, body: None,
) -> Any:
    """GET, or POST ``payload`` as JSON, and return the decoded response.

    Args:
        service: name used in messages.
        error: exception type raised for every failure.
        rate_limit_delay: first wait after a 429, doubled each time, when the
            server sends no ``Retry-After``.
        explain: turns a status and body into a more helpful exception, which
            is raised at once. Return ``None`` for the default handling.
    """
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "polycost", **(headers or {})}

    if not all(value.isascii() and value.isprintable() for value in headers.values()):
        raise error(f"the {service} key contains a character no key has; copy it again")
    try:
        req = urllib.request.Request(url, data=data, headers=headers)
    except ValueError:
        raise error(f"{url!r} is not a web address; it should start with https://") from None

    for attempt in range(max_retries + 1):
        final = attempt == max_retries
        delay = float(2**attempt)
        try:
            with open_url(req, timeout=timeout) as resp:
                decoded = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                raise error(
                    f"{service} answered with a redirect ({exc.code}). polycost does not "
                    "follow redirects, so your credentials are not sent to another host. "
                    "Check the base URL."
                ) from exc
            body = _body(exc)
            helpful = explain(exc.code, body)
            if helpful is not None:
                raise helpful from exc
            if exc.code not in _RETRY_STATUSES or final:
                raise error(f"{service} request failed ({exc.code}): {body}") from exc
            if exc.code == 429:
                delay = _retry_after(exc) or rate_limit_delay * 2**attempt
        except (OSError, http.client.HTTPException) as exc:  # DNS, refused, reset, timeout
            if final:
                reason = getattr(exc, "reason", None) or exc or type(exc).__name__
                raise error(f"could not reach {service}: {reason}") from exc
        except ValueError as exc:
            if final:
                raise error(f"{service} returned something that is not JSON") from exc
        else:
            if isinstance(decoded, dict) and decoded.get("error"):
                raise error(f"{service} reported an error: {str(decoded['error'])[:300]}")
            return decoded
        time.sleep(min(_MAX_DELAY, delay))
    raise AssertionError("unreachable")  # pragma: no cover


def tidy_key(key: str | None) -> str | None:
    """A key without the stray spaces and line ends that copying and .env files add."""
    return (key or "").strip() or None


def _body(exc: urllib.error.HTTPError) -> str:
    try:
        text = exc.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException, KeyError, ValueError):  # no body; early Python 3.10 raises KeyError
        return ""
    try:  # most APIs wrap the useful sentence in {"error": {"message": ...}}
        text = json.loads(text)["error"]["message"]
    except (KeyError, TypeError, ValueError):
        pass
    return str(text)[:300]


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    try:
        return max(0.0, float(exc.headers.get("Retry-After")))
    except (AttributeError, TypeError, ValueError):
        return None
