"""Gemini backend -- exact token counts via the ``countTokens`` endpoint.

Unlike Ollama, Gemini publishes a dedicated counting endpoint, so no inference
is involved and the numbers come straight from the model's real tokenizer.
``GET /v1beta/models`` also reports ``inputTokenLimit`` per model, which means
context windows are read from the API rather than transcribed into a table that
goes stale.

Credentials are read from the environment (``GEMINI_API_KEY``, or
``GOOGLE_API_KEY``) and sent in the ``x-goog-api-key`` header rather than the
``?key=`` query parameter the docs show -- query strings leak into proxy logs,
browser history and shell history; headers do not.

This backend wants a plain AI Studio API key, not a service-account JSON. If
you have a service account, it belongs to Vertex AI, which is a different host
and auth flow.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .counters import CalibratedCounter

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

#: Checked in order; the first one set wins.
API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

DEFAULT_CONTEXT_WINDOW = 32_768


class GeminiError(RuntimeError):
    """A Gemini API request failed."""


class GeminiAuthError(GeminiError):
    """Missing or rejected credentials."""


def _api_key_from_env() -> str | None:
    for var in API_KEY_ENV_VARS:
        value = os.environ.get(var)
        if value:
            return value
    return None


class GeminiClient:
    """Minimal Gemini API client, stdlib only.

    Args:
        api_key: AI Studio API key. Falls back to ``$GEMINI_API_KEY`` then
            ``$GOOGLE_API_KEY``. Never pass a literal key in source you commit.
        base_url: override for a regional or proxied endpoint.
        timeout: per-request timeout in seconds.
        max_retries: retries on 429 and 5xx, with exponential backoff. The free
            tier is as low as 10 requests/minute, so 429s are expected.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key or _api_key_from_env()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def _request(self, path: str, payload: dict | None = None) -> Any:
        if not self.api_key:
            raise GeminiAuthError(
                "No Gemini API key found. Create one at "
                "https://aistudio.google.com/apikey and set GEMINI_API_KEY in "
                "your environment. Do not hard-code it."
            )

        url = f"{self.base_url}{path}"
        headers = {
            "Content-Type": "application/json",
            # Header rather than ?key= so the secret stays out of URLs and logs.
            "x-goog-api-key": self.api_key,
        }
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        last: Exception | None = None

        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:300]
                if exc.code in (401, 403):
                    raise GeminiAuthError(
                        f"Gemini rejected the credentials ({exc.code}). A plain "
                        "AI Studio API key is required -- a service-account JSON "
                        "is for Vertex AI and will not work here. "
                        f"Response: {body}"
                    ) from exc
                if exc.code == 429 and attempt < self.max_retries:
                    # Free tier can be 10 RPM; back off generously.
                    time.sleep(min(60, 5 * 2**attempt))
                    last = exc
                    continue
                if exc.code >= 500 and attempt < self.max_retries:
                    time.sleep(2**attempt)
                    last = exc
                    continue
                raise GeminiError(f"{path} failed ({exc.code}): {body}") from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    last = exc
                    continue
                raise GeminiError(f"could not reach {url}: {exc.reason}") from exc

        raise GeminiError(f"{path} failed after {self.max_retries} retries: {last}")

    # --- discovery --------------------------------------------------------

    def list_models(self, only_counting: bool = True) -> list[dict]:
        """Models visible to this key, with their token limits.

        Args:
            only_counting: keep only models that support ``countTokens``.

        Returns:
            Dicts with ``name`` (bare, no ``models/`` prefix),
            ``input_token_limit`` and ``display_name``.
        """
        out: list[dict] = []
        page_token = None
        while True:
            path = "/models?pageSize=100"
            if page_token:
                path += "&pageToken=" + urllib.parse.quote(page_token)
            payload = self._request(path)
            for m in payload.get("models", []):
                methods = m.get("supportedGenerationMethods") or []
                if only_counting and "countTokens" not in methods:
                    continue
                out.append(
                    {
                        "name": m["name"].removeprefix("models/"),
                        "input_token_limit": m.get("inputTokenLimit"),
                        "display_name": m.get("displayName", ""),
                    }
                )
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return sorted(out, key=lambda m: m["name"])

    # --- token counting ---------------------------------------------------

    def count_tokens(self, model: str, text: str) -> int:
        """Exact token count for ``text`` under ``model``."""
        path = f"/models/{urllib.parse.quote(model)}:countTokens"
        payload = {"contents": [{"parts": [{"text": text}]}]}
        resp = self._request(path, payload)
        total = resp.get("totalTokens")
        if total is None:
            raise GeminiError(f"{model} returned no totalTokens: {resp}")
        return int(total)


class GeminiCounter(CalibratedCounter):
    """Counts tokens for one Gemini model.

    ``countTokens`` wraps text in a ``Content`` envelope that carries a small
    fixed cost, so the inherited calibration still earns its keep.
    """

    def __init__(
        self,
        client: GeminiClient,
        model: str,
        batch: bool = True,
        batch_size: int = 50,
    ) -> None:
        super().__init__(batch=batch, batch_size=batch_size)
        self.client = client
        self.model = model

    def _raw_count(self, text: str) -> int:
        return self.client.count_tokens(self.model, text)


def register_gemini_models(
    models: list[str] | None = None,
    *,
    api_key: str | None = None,
    base_url: str = BASE_URL,
) -> list[str]:
    """Register Gemini models so :func:`polycost.audit` can use them.

    Context windows come from the API's ``inputTokenLimit``, so they are
    authoritative rather than transcribed.

    Args:
        models: bare model names, e.g. ``["gemini-2.5-flash"]``. Defaults to
            every model the key can call ``countTokens`` on.
        api_key: falls back to ``$GEMINI_API_KEY`` / ``$GOOGLE_API_KEY``.

    Returns:
        Registered names, each prefixed ``gemini/``.
    """
    from .pricing import ModelSpec, register_model

    client = GeminiClient(api_key=api_key, base_url=base_url)
    discovered = {m["name"]: m for m in client.list_models()}

    names = models if models is not None else sorted(discovered)
    registered = []
    for model in names:
        info = discovered.get(model, {})
        spec = ModelSpec(
            name=f"gemini/{model}",
            provider="google",
            context_window=info.get("input_token_limit") or DEFAULT_CONTEXT_WINDOW,
            tokenizer_kind="gemini",
            tokenizer_id=model,
            # Gemini pricing is tiered and changes often; leaving it None shows
            # "--" rather than a number we cannot stand behind. Override with
            # ModelSpec.with_price() when you know your rate.
            price_in=None,
            price_out=None,
        )
        register_model(spec)
        registered.append(spec.name)
    return registered


#: Client used when a spec says ``tokenizer_kind="gemini"``. Override to inject
#: a stub in tests or point at a proxy.
_default_client: GeminiClient | None = None


def set_default_client(client: GeminiClient | None) -> None:
    global _default_client
    _default_client = client


def get_default_client() -> GeminiClient:
    global _default_client
    if _default_client is None:
        _default_client = GeminiClient()
    return _default_client


def has_credentials() -> bool:
    """Whether a Gemini key is available, without revealing it."""
    return bool(get_default_client().api_key)
