"""Ollama backend -- token counting against Ollama Cloud or a local server.

Ollama has no tokenizer endpoint.  ``/api/tokenize`` has been requested since
2024 and the open PR (ollama/ollama#12030) is still unmerged, so the only way
to learn a token count is to ask the model to evaluate a prompt and read
``prompt_eval_count`` off the response.

That works, and the count comes from the model's real tokenizer, but it costs a
network round trip per measurement.  Two things make it practical:

*Calibration.*  Even with ``raw: true`` a model may attach a BOS marker, so a
one-token string does not necessarily report one token.  We measure the empty
prompt once per model and subtract that overhead from every reading.

*Batching.*  Counting 200 segments individually is 200 requests.  Instead we
join them with a separator, send one request, and subtract the separator cost
(also measured once).  What remains is sub-token noise where BPE merges across
a join -- and because the same joining is applied to every language, that noise
very largely cancels in the cross-language ratios polycost actually reports.

Set ``batch=False`` to spend the extra requests and remove even that.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

CLOUD_BASE_URL = "https://ollama.com"
LOCAL_BASE_URL = "http://localhost:11434"

#: Joined between batched segments. A bare newline is one token nearly
#: everywhere, which keeps the correction small.
BATCH_SEPARATOR = "\n"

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
        api_key: Bearer token. Falls back to ``$OLLAMA_API_KEY``. Not needed
            for a local server.
        timeout: per-request timeout in seconds.
        max_retries: retries on 429 and 5xx, with exponential backoff.
    """

    def __init__(
        self,
        base_url: str = CLOUD_BASE_URL,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OLLAMA_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def is_cloud(self) -> bool:
        return "localhost" not in self.base_url and "127.0.0.1" not in self.base_url

    # --- transport --------------------------------------------------------

    def _request(self, path: str, payload: dict | None = None) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.is_cloud:
            raise OllamaAuthError(
                "Ollama Cloud needs an API key. Create one at "
                "https://ollama.com/settings/keys and set OLLAMA_API_KEY, "
                "or pass api_key= explicitly."
            )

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
                    raise OllamaAuthError(
                        f"Ollama rejected the credentials ({exc.code}). "
                        "Check OLLAMA_API_KEY. Response: " + body
                    ) from exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(2**attempt)
                    last = exc
                    continue
                raise OllamaError(f"{path} failed ({exc.code}): {body}") from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    last = exc
                    continue
                raise OllamaError(f"could not reach {url}: {exc.reason}") from exc

        raise OllamaError(f"{path} failed after {self.max_retries} retries: {last}")

    # --- discovery --------------------------------------------------------

    def list_models(self) -> list[str]:
        """Model ids available at this endpoint."""
        if self.is_cloud:
            # The OpenAI-compatible catalog is readable without a key.
            payload = self._request_unauthenticated("/v1/models")
            return sorted(m["id"] for m in payload.get("data", []))
        payload = self._request("/api/tags")
        return sorted(m["name"] for m in payload.get("models", []))

    def _request_unauthenticated(self, path: str) -> Any:
        req = urllib.request.Request(f"{self.base_url}{path}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaError(f"could not list models: {exc}") from exc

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
            "options": {"num_predict": 0},  # evaluate the prompt, generate nothing
        }
        resp = self._request("/api/generate", payload)
        count = resp.get("prompt_eval_count")
        if count is None:
            raise OllamaError(
                f"{model} returned no prompt_eval_count. The endpoint may not "
                "support raw prompt evaluation."
            )
        return int(count)


class OllamaCounter:
    """Counts tokens for one model, calibrating away fixed overhead.

    Callable like every other polycost counter, with an extra
    :meth:`count_total` that batches -- which is what makes a 200-segment
    corpus affordable over the network.
    """

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        batch: bool = True,
        batch_size: int = 50,
    ) -> None:
        self.client = client
        self.model = model
        self.batch = batch
        self.batch_size = batch_size
        self._overhead: int | None = None
        self._separator_cost: int | None = None
        self._cache: dict[str, int] = {}

    def _calibrate(self) -> None:
        """Measure fixed per-request overhead and separator cost, once."""
        if self._overhead is not None:
            return
        try:
            self._overhead = self.client._prompt_tokens(self.model, "")
        except OllamaError:
            # Some backends reject an empty prompt; assume no overhead and
            # accept a possible constant offset rather than failing outright.
            self._overhead = 0
        sep_raw = self.client._prompt_tokens(self.model, BATCH_SEPARATOR)
        self._separator_cost = max(0, sep_raw - self._overhead)

    def __call__(self, text: str) -> int:
        if text in self._cache:
            return self._cache[text]
        self._calibrate()
        assert self._overhead is not None
        n = max(0, self.client._prompt_tokens(self.model, text) - self._overhead)
        self._cache[text] = n
        return n

    def count_total(self, texts: list[str]) -> int:
        """Total tokens across ``texts``.

        Batched by default: one request per ``batch_size`` segments instead of
        one per segment.
        """
        if not texts:
            return 0
        self._calibrate()
        assert self._overhead is not None and self._separator_cost is not None

        if not self.batch:
            return sum(self(t) for t in texts)

        total = 0
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            joined = BATCH_SEPARATOR.join(chunk)
            raw = self.client._prompt_tokens(self.model, joined)
            total += raw - self._overhead - (len(chunk) - 1) * self._separator_cost
        return max(0, total)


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

    client = OllamaClient(base_url=base_url, api_key=api_key)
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
        registered.append(spec.name)
    return registered


#: Client used when a spec says ``tokenizer_kind="ollama"``. Override to point
#: at a local server or to inject a stub in tests.
_default_client: OllamaClient | None = None


def set_default_client(client: OllamaClient | None) -> None:
    global _default_client
    _default_client = client


def get_default_client() -> OllamaClient:
    global _default_client
    if _default_client is None:
        _default_client = OllamaClient()
    return _default_client
