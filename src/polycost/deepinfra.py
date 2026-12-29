"""DeepInfra backend -- exact counts, live prices and context windows.

DeepInfra serves Llama, Qwen, Gemma, DeepSeek, Mistral, gpt-oss and many more
behind an OpenAI-compatible API, and it closes three gaps at once:

*Exact counts without gated downloads.*  ``/completions`` applies no chat
template, so ``usage.prompt_tokens`` is the model's own tokenizer applied to
exactly the text sent.  No Hugging Face login and no weights.  Closed models such
as Claude are resold too; those requests carry a few fixed tokens of wrapping,
which are measured once per model and subtracted.

*Prices.*  The public catalog lists a per-token price for every model, so open
models finally get cost columns, taken live rather than from a table that ages.

*Context windows.*  Same catalog, same call.

Each segment is counted in its own request.  Joining segments with a separator
would need fewer requests, but tokenizers merge punctuation into the separator
(``".\\n"`` is often one token), and how often that happens differs by script,
which would bias the very ratio polycost reports.  Requests run in parallel
instead.

Counting is not free: every request evaluates its prompt and generates one
token.  A 200-segment, four-language audit costs a fraction of a cent on small
models, and ``max_spend`` stops the client if that ever stops being true.
"""

from __future__ import annotations

import difflib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ._http import request_json, tidy_key
from .counters import Clients

__all__ = [
    "BASE_URL",
    "DEFAULT_MAX_SPEND",
    "DeepInfraAuthError",
    "DeepInfraBudgetExceeded",
    "DeepInfraClient",
    "DeepInfraCounter",
    "DeepInfraError",
    "DeepInfraModel",
    "get_default_client",
    "register_deepinfra_models",
    "set_default_client",
]

BASE_URL = "https://api.deepinfra.com/v1/openai"

#: USD a client will spend before it refuses to send more requests.
DEFAULT_MAX_SPEND = 0.50


class DeepInfraError(RuntimeError):
    """A DeepInfra request failed."""


class DeepInfraAuthError(DeepInfraError):
    """Missing or rejected credentials."""


class DeepInfraBudgetExceeded(DeepInfraError):
    """The client reached its ``max_spend`` and stopped."""


@dataclass(frozen=True)
class DeepInfraModel:
    """One text model from the public catalog. Prices are USD per 1M tokens."""

    id: str
    context_window: int
    price_in: float
    price_out: float


class DeepInfraClient:
    """Minimal DeepInfra HTTP client, stdlib only and safe to share across threads.

    Args:
        api_key: falls back to ``$DEEPINFRA_API_KEY``. The catalog needs no key.
        base_url: override for a compatible endpoint.
        timeout: per-request timeout in seconds.
        max_retries: retries on 408, 429, 5xx and connection failures.
        max_spend: USD to spend before refusing further requests, measured from
            the cost DeepInfra reports with each response. Requests already in
            flight still finish, so the total can pass it by a few requests.
            ``None`` removes the limit.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 6,
        max_spend: float | None = DEFAULT_MAX_SPEND,
    ) -> None:
        if max_spend is not None and not max_spend >= 0:  # also catches NaN
            raise ValueError(f"max_spend must be a number of dollars >= 0, got {max_spend}")
        self.api_key = tidy_key(api_key or os.environ.get("DEEPINFRA_API_KEY"))
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_spend = max_spend
        #: USD spent so far, as reported by DeepInfra.
        self.spent = 0.0
        self._lock = threading.Lock()
        self._catalog: dict[str, DeepInfraModel] | None = None

    def __repr__(self) -> str:  # never print the key
        return f"DeepInfraClient(base_url={self.base_url!r}, spent={self.spent:.6f})"

    # --- transport --------------------------------------------------------

    def _request(self, path: str, payload: dict | None = None) -> Any:
        headers = {}
        if payload is not None:
            if not self.api_key:
                raise DeepInfraAuthError(
                    "DeepInfra needs an API key. Create one at "
                    "https://deepinfra.com/dash/api_keys and set DEEPINFRA_API_KEY, "
                    "or pass api_key= explicitly."
                )
            headers["Authorization"] = f"Bearer {self.api_key}"

        def explain(status: int, body: str) -> Exception | None:
            if status in (401, 403):
                return DeepInfraAuthError(
                    f"DeepInfra rejected the credentials ({status}). Check DEEPINFRA_API_KEY."
                )
            if status == 402:
                return DeepInfraError("DeepInfra says the account is out of credit (402).")
            return None

        return request_json(
            self.base_url + path,
            service="DeepInfra",
            error=DeepInfraError,
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
            explain=explain,
        )

    # --- catalog ----------------------------------------------------------

    def catalog(self) -> dict[str, DeepInfraModel]:
        """Every text model DeepInfra prices per token, keyed by id."""
        if self._catalog is None:
            found = {}
            for m in self._request("/models").get("data", []):
                meta = m.get("metadata") or {}
                pricing = meta.get("pricing") or {}
                price_in, price_out = pricing.get("input_tokens"), pricing.get("output_tokens")
                window = meta.get("context_length")
                if price_in is None or price_out is None or not window:
                    continue  # speech, image and embedding models
                found[m["id"]] = DeepInfraModel(
                    m["id"], int(window), round(float(price_in), 6), round(float(price_out), 6)
                )
            self._catalog = found
        return self._catalog

    def model(self, model_id: str) -> DeepInfraModel:
        """Catalog entry for one model, or an error that suggests close names."""
        catalog = self.catalog()
        by_lower = {k.lower(): v for k, v in catalog.items()}
        hit = by_lower.get(model_id.lower())
        if hit:
            return hit
        wanted = model_id.lower()
        close = [v.id for k, v in by_lower.items() if wanted in k][:5] or [
            by_lower[k].id for k in difflib.get_close_matches(wanted, by_lower, n=5, cutoff=0.4)
        ]
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise DeepInfraError(f"DeepInfra has no text model {model_id!r}.{hint}")

    # --- token counting ---------------------------------------------------

    def count_tokens(self, model: str, text: str) -> int:
        """Tokens DeepInfra reports for ``text``, any fixed wrapping included.

        :class:`DeepInfraCounter` removes the wrapping.
        """
        if not text:
            return 0  # the endpoint substitutes a one-token prompt for ""
        with self._lock:
            if self.max_spend is not None and self.spent >= self.max_spend:
                raise DeepInfraBudgetExceeded(
                    f"stopped after spending ${self.spent:.4f} on DeepInfra "
                    f"(limit ${self.max_spend:.2f}). Raise max_spend or lower --limit."
                )
        resp = self._request("/completions", {"model": model, "prompt": text, "max_tokens": 1})
        usage = resp.get("usage") or {}
        with self._lock:
            self.spent += float(usage.get("estimated_cost") or 0.0)
        count = usage.get("prompt_tokens")
        if count is None:
            raise DeepInfraError(f"{model} returned no usage.prompt_tokens")
        return int(count)


class DeepInfraCounter:
    """Counts tokens for one DeepInfra model, one request per segment.

    Args:
        workers: parallel requests. Each takes one to five seconds, so this
            decides how long an audit runs. Busy (429) answers are retried.
    """

    def __init__(self, client: DeepInfraClient, model: str, workers: int = 32) -> None:
        self.client = client
        self.model = model
        self.workers = workers
        self._cache: dict[str, int] = {}
        self._lock = threading.Lock()
        self._wrapping: int | None = None

    def _overhead(self) -> int:
        """Tokens added to every request: 0 for open models, about 10 for Claude."""
        with self._lock:
            if self._wrapping is None:
                self._wrapping = self.client.count_tokens(self.model, "a") - 1
            return self._wrapping

    def __call__(self, text: str) -> int:
        if not text:
            return 0
        if text not in self._cache:
            overhead = self._overhead()
            self._cache[text] = self.client.count_tokens(self.model, text) - overhead
        return self._cache[text]

    def count_total(self, texts: list[str]) -> int:
        """Total tokens across ``texts``."""
        return sum(self.count_each(texts))

    def count_each(self, texts: list[str]) -> list[int]:
        """Tokens in each text. Exact: segments are never joined."""
        todo = [t for t in dict.fromkeys(texts) if t and t not in self._cache]
        if todo:
            with ThreadPoolExecutor(max_workers=min(self.workers, len(todo))) as pool:
                futures = [pool.submit(self, t) for t in todo]
                try:
                    for f in futures:
                        f.result()
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        return [self(t) for t in texts]


def register_deepinfra_models(
    models: list[str] | None = None,
    *,
    api_key: str | None = None,
    client: DeepInfraClient | None = None,
) -> list[str]:
    """Register DeepInfra models so :func:`polycost.audit` can use them.

    Prices and context windows come from DeepInfra's live catalog, which needs
    no key. Counting tokens does.

    Args:
        models: model ids such as ``"Qwen/Qwen3.5-9B"``, in any letter case.
            Defaults to every text model in the catalog.
        api_key: falls back to ``$DEEPINFRA_API_KEY``.
        client: a prepared client, for a custom ``max_spend``.

    Returns:
        The names registered, each prefixed ``deepinfra/``.
    """
    from .pricing import ModelSpec, register_model

    own_client = client is not None or api_key is not None
    if client is None:
        client = DeepInfraClient(api_key=api_key) if own_client else _clients.default

    wanted = list(client.catalog().values()) if models is None else [client.model(m) for m in models]
    names = []
    for m in wanted:
        spec = ModelSpec(
            name=f"deepinfra/{m.id}",
            provider="deepinfra",
            context_window=m.context_window,
            tokenizer_kind="deepinfra",
            tokenizer_id=m.id,
            price_in=m.price_in,
            price_out=m.price_out,
        )
        register_model(spec)
        if own_client:
            _clients.bind(m.id, client)
        names.append(spec.name)
    return names


_clients: Clients[DeepInfraClient] = Clients(DeepInfraClient)


def set_default_client(client: DeepInfraClient | None) -> None:
    """Use ``client`` for every ``deepinfra/*`` model. ``None`` resets to the default."""
    _clients.default = client


def get_default_client() -> DeepInfraClient:
    return _clients.default


def has_credentials() -> bool:
    """Whether a DeepInfra key is configured, without revealing it."""
    return bool(_clients.peek().api_key)
