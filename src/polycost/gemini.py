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

import os
import urllib.parse
from typing import Any

from ._http import request_json, tidy_key
from .counters import CalibratedCounter, Clients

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
        max_retries: retries on 429, 5xx and connection failures. The free
            tier is as low as 10 requests/minute, so 429s are expected.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = tidy_key(api_key or _api_key_from_env())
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

        def explain(status: int, body: str) -> Exception | None:
            if status in (401, 403):
                return GeminiAuthError(
                    f"Gemini rejected the credentials ({status}). A plain "
                    "AI Studio API key is required -- a service-account JSON "
                    "is for Vertex AI and will not work here. "
                    f"Response: {body}"
                )
            return None

        return request_json(
            self.base_url + path,
            service="Gemini",
            error=GeminiError,
            payload=payload,
            # Header rather than ?key= so the secret stays out of URLs and logs.
            headers={"x-goog-api-key": self.api_key},
            timeout=self.timeout,
            max_retries=self.max_retries,
            rate_limit_delay=5.0,  # the free tier can be 10 requests/minute
            explain=explain,
        )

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

    own_client = api_key is not None or base_url != BASE_URL
    client = GeminiClient(api_key=api_key, base_url=base_url) if own_client else _clients.default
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
        if own_client:
            _clients.bind(model, client)
        registered.append(spec.name)
    return registered


_clients: Clients[GeminiClient] = Clients(GeminiClient)


def set_default_client(client: GeminiClient | None) -> None:
    """Use ``client`` for every ``gemini/*`` model. ``None`` resets to the default."""
    _clients.default = client


def get_default_client() -> GeminiClient:
    return _clients.default


def has_credentials() -> bool:
    """Whether a Gemini key is configured, without revealing it."""
    return bool(_clients.peek().api_key)
