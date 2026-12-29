"""Ollama backend -- token counting against Ollama Cloud or a local server.

Ollama has no tokenizer endpoint.  ``/api/tokenize`` has been requested since
2024 and the open PR (ollama/ollama#12030) is still unmerged, so the only way
to learn a token count is to ask the model to evaluate a prompt and read
``prompt_eval_count`` off the response.

That works, and the count comes from the model's real tokenizer, but it costs a
network round trip per measurement, so segments are joined into batches and the
fixed cost of a request is calibrated away. :mod:`polycost.counters` explains
both corrections and how their error was checked.

Ollama's own default is to *truncate* a prompt that does not fit, which would
quietly undercount the longest languages. Requests here ask it to fail instead,
and an oversized batch is split and retried.
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Any

from ._http import request_json, tidy_key
from .counters import BATCH_SEPARATOR, CalibratedCounter, Clients

__all__ = [
    "BATCH_SEPARATOR",
    "CLOUD_BASE_URL",
    "DEFAULT_CONTEXT_WINDOW",
    "LOCAL_BASE_URL",
    "OllamaAuthError",
    "OllamaClient",
    "OllamaCounter",
    "OllamaError",
    "get_default_client",
    "register_cloud_models",
    "set_default_client",
]

CLOUD_BASE_URL = "https://ollama.com"
LOCAL_BASE_URL = "http://localhost:11434"

#: Conservative default when a model does not report its context length.
DEFAULT_CONTEXT_WINDOW = 8192


class OllamaError(RuntimeError):
    """An Ollama request failed."""


class OllamaAuthError(OllamaError):
    """Missing or rejected credentials."""


class OllamaClient:
    """Minimal Ollama HTTP client, stdlib only.

    Args:
        base_url: ``https://ollama.com`` for cloud, ``http://localhost:11434``
            for a local server.
        api_key: Bearer token. For Ollama Cloud this falls back to
            ``$OLLAMA_API_KEY``; that key is never sent to any other server.
        timeout: per-request timeout in seconds.
        max_retries: retries on 429, 5xx and connection failures.
    """

    def __init__(
        self,
        base_url: str = CLOUD_BASE_URL,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = tidy_key(
            api_key or (os.environ.get("OLLAMA_API_KEY") if self.is_cloud else None)
        )
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def is_cloud(self) -> bool:
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        return host == "ollama.com" or host.endswith(".ollama.com")

    # --- transport --------------------------------------------------------

    def _request(self, path: str, payload: dict | None = None) -> Any:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.is_cloud:
            raise OllamaAuthError(
                "Ollama Cloud needs an API key. Create one at "
                "https://ollama.com/settings/keys and set OLLAMA_API_KEY, "
                "or pass api_key= explicitly."
            )

        def explain(status: int, body: str) -> Exception | None:
            if status in (401, 403):
                return OllamaAuthError(
                    f"Ollama rejected the credentials ({status}). "
                    f"Check OLLAMA_API_KEY. Response: {body}"
                )
            return None

        return request_json(
            self.base_url + path,
            service="Ollama",
            error=OllamaError,
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
            explain=explain,
        )

    # --- discovery --------------------------------------------------------

    def list_models(self) -> list[str]:
        """Model ids available at this endpoint."""
        if self.is_cloud:
            # The OpenAI-compatible catalog is readable without a key.
            payload = request_json(
                self.base_url + "/v1/models",
                service="Ollama",
                error=OllamaError,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
            return sorted(m["id"] for m in payload.get("data", []))
        payload = self._request("/api/tags")
        return sorted(m["name"] for m in payload.get("models", []))

    def context_window(self, model: str) -> int | None:
        """Context length reported by ``/api/show``, or None if not exposed."""
        try:
            info = self._request("/api/show", {"model": model})
        except OllamaError:
            return None
        # Ollama nests this under model_info with an architecture-specific key,
        # e.g. "qwen3.context_length"; scan rather than guess the prefix.
        for key, value in (info.get("model_info") or {}).items():
            if key.endswith(".context_length") and isinstance(value, int):
                return value
        caps = info.get("capabilities") or {}
        return caps.get("context_length") if isinstance(caps.get("context_length"), int) else None

    # --- token counting ---------------------------------------------------

    def _prompt_tokens(self, model: str, prompt: str) -> int:
        """Raw ``prompt_eval_count`` for one prompt, uncalibrated."""
        payload = {
            "model": model,
            "prompt": prompt,
            "raw": True,       # no chat template, count only our text
            "stream": False,
            "truncate": False,  # fail rather than count part of the text
            "shift": False,
            # One token, not zero: Ollama drops a zero and may then run on.
            "options": {"num_predict": 1},
        }
        resp = self._request("/api/generate", payload)
        count = resp.get("prompt_eval_count")
        if count is None:
            raise OllamaError(
                f"{model} returned no prompt_eval_count. The endpoint may not "
                "support raw prompt evaluation."
            )
        return int(count)


class OllamaCounter(CalibratedCounter):
    """Counts tokens for one Ollama model.

    All the calibration and batching lives in
    :class:`~polycost.counters.CalibratedCounter`; this only knows how to ask
    Ollama for one raw number.
    """

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        batch: bool = True,
        batch_size: int = 50,
        batch_chars: int = 1_500,  # servers often run with a 4k context
    ) -> None:
        super().__init__(batch=batch, batch_size=batch_size, batch_chars=batch_chars)
        self.client = client
        self.model = model

    def _raw_count(self, text: str) -> int:
        return self.client._prompt_tokens(self.model, text)

    def _too_long(self, exc: Exception) -> bool:
        return isinstance(exc, OllamaError) and "context" in str(exc).lower()


def register_cloud_models(
    models: list[str] | None = None,
    *,
    api_key: str | None = None,
    base_url: str = CLOUD_BASE_URL,
    fetch_context: bool = True,
) -> list[str]:
    """Register Ollama models with polycost so :func:`polycost.audit` can use them.

    Args:
        models: model ids to register. Defaults to the endpoint's full catalog.
        api_key: Bearer token; falls back to ``$OLLAMA_API_KEY``.
        base_url: cloud or a local server.
        fetch_context: query ``/api/show`` for each model's real context length.
            Needs credentials; falls back to :data:`DEFAULT_CONTEXT_WINDOW`.

    Returns:
        The names registered, each prefixed ``ollama/``.

    Example:
        >>> import polycost                                        # doctest: +SKIP
        >>> polycost.register_cloud_models(["qwen3.5:397b"])       # doctest: +SKIP
        ['ollama/qwen3.5:397b']
        >>> polycost.audit(["en", "hi"], ["ollama/qwen3.5:397b"])  # doctest: +SKIP
    """
    from .pricing import ModelSpec, register_model

    own_client = api_key is not None or base_url != CLOUD_BASE_URL
    client = (
        OllamaClient(base_url=base_url, api_key=api_key) if own_client else _clients.default
    )
    names = models if models is not None else client.list_models()

    registered = []
    for model in names:
        window = client.context_window(model) if fetch_context else None
        spec = ModelSpec(
            name=f"ollama/{model}",
            provider="ollama-cloud" if client.is_cloud else "ollama-local",
            context_window=window or DEFAULT_CONTEXT_WINDOW,
            tokenizer_kind="ollama",
            tokenizer_id=model,
            # Ollama Cloud pricing is not published in a machine-readable form;
            # leaving it None shows "--" rather than inventing a number.
            price_in=None,
            price_out=None,
        )
        register_model(spec)
        if own_client:
            _clients.bind(model, client)
        registered.append(spec.name)
    return registered


_clients: Clients[OllamaClient] = Clients(OllamaClient)


def set_default_client(client: OllamaClient | None) -> None:
    """Use ``client`` for every ``ollama/*`` model. ``None`` resets to the default."""
    _clients.default = client


def get_default_client() -> OllamaClient:
    return _clients.default
