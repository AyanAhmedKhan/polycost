"""Model registry: tokenizers, context windows and price points.

Prices move constantly and every table like this one is stale the moment it
ships.  Two consequences are baked into the design:

* ``PRICING_SNAPSHOT`` records when these numbers were last checked, and
  :func:`snapshot_age_days` lets callers decide whether to trust them.
* Every price is overridable per call, so nobody is ever stuck on our table.

Prices are USD per 1M tokens.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, replace

#: Date the price points below were last verified against provider pricing pages.
PRICING_SNAPSHOT = _dt.date(2026, 12, 28)


@dataclass(frozen=True)
class ModelSpec:
    """A model's tokenizer, context window and price point.

    ``tokenizer_kind`` is ``None`` for providers that publish no local
    tokenizer.  Those models still get context and price analysis, but their
    token counts have to be measured against a documented proxy tokenizer
    rather than the real thing -- see :attr:`proxy_for_tokenization`.
    """

    name: str
    provider: str
    context_window: int
    tokenizer_kind: str | None = None  # "tiktoken" | "hf" | None
    tokenizer_id: str | None = None
    price_in: float | None = None      # USD per 1M input tokens
    price_out: float | None = None     # USD per 1M output tokens
    #: Set when the provider ships no public tokenizer and we fall back to
    #: another model's tokenizer.  Results carry an ``approximate`` flag.
    proxy_for_tokenization: str | None = None

    @property
    def has_local_tokenizer(self) -> bool:
        return self.tokenizer_kind is not None

    def with_price(
        self, price_in: float | None = None, price_out: float | None = None
    ) -> ModelSpec:
        """Return a copy with overridden pricing."""
        return replace(
            self,
            price_in=self.price_in if price_in is None else price_in,
            price_out=self.price_out if price_out is None else price_out,
        )


# Open-weight tokenizers are exact: we load the real tokenizer from the Hub.
# Hosted models split into those with a public tokenizer (OpenAI, via tiktoken)
# and those without (Anthropic, Google), which are marked approximate.
_MODELS: dict[str, ModelSpec] = {
    # --- OpenAI: exact tokenization via tiktoken ------------------------------
    # Shuts down 2027-01-14, along with gpt-4o-mini.
    "gpt-4o": ModelSpec(
        "gpt-4o", "openai", 128_000, "tiktoken", "o200k_base", 2.50, 10.00
    ),
    "gpt-4o-mini": ModelSpec(
        "gpt-4o-mini", "openai", 128_000, "tiktoken", "o200k_base", 0.15, 0.60
    ),
    # Shut down 2026-10-23; last published price, kept for comparison.
    "gpt-3.5-turbo": ModelSpec(
        "gpt-3.5-turbo", "openai", 16_385, "tiktoken", "cl100k_base", 0.50, 1.50
    ),
    # --- Open weights: exact tokenization via transformers --------------------
    "qwen2.5-7b": ModelSpec(
        "qwen2.5-7b", "open", 131_072, "hf", "Qwen/Qwen2.5-7B"
    ),
    "llama-3.1-8b": ModelSpec(
        "llama-3.1-8b", "open", 131_072, "hf", "meta-llama/Llama-3.1-8B"
    ),
    "gemma-2-9b": ModelSpec(
        "gemma-2-9b", "open", 8_192, "hf", "google/gemma-2-9b"
    ),
    "mistral-7b": ModelSpec(
        "mistral-7b", "open", 32_768, "hf", "mistralai/Mistral-7B-v0.3"
    ),
    # --- No public tokenizer: context and price are exact, counts are proxied -
    # Retired 2026-11-30 except on Amazon Bedrock; last published price.
    "claude-sonnet-4.5": ModelSpec(
        "claude-sonnet-4.5", "anthropic", 200_000, None, None, 3.00, 15.00,
        proxy_for_tokenization="gpt-4o",
    ),
    "claude-haiku-4.5": ModelSpec(
        "claude-haiku-4.5", "anthropic", 200_000, None, None, 1.00, 5.00,
        proxy_for_tokenization="gpt-4o",
    ),
}


def snapshot_age_days(today: _dt.date | None = None) -> int:
    """Days since the price table was last verified."""
    # A calendar date is the right granularity here; tz-aware datetimes would
    # add precision the comparison cannot use.
    return ((today or _dt.date.today()) - PRICING_SNAPSHOT).days


def get_model(name: str) -> ModelSpec:
    """Look up a model by name.

    Raises:
        KeyError: if the name is not registered, listing what is available.
    """
    try:
        return _MODELS[name]
    except KeyError:
        raise KeyError(
            f"unknown model {name!r}. Registered: {', '.join(sorted(_MODELS))}. "
            "Use register_model() to add your own."
        ) from None


def register_model(spec: ModelSpec) -> None:
    """Add or replace a model in the registry."""
    _MODELS[spec.name] = spec


def list_models() -> list[ModelSpec]:
    return [_MODELS[k] for k in sorted(_MODELS)]
