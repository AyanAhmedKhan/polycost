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
import difflib
import math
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
    #: Which measured per-language correction applies to those proxied counts; see
    #: :func:`polycost.tokenizers.proxy_correction`.
    proxy_scale: str | None = None
    #: Prompts above this many tokens are billed at the ``_long`` rates, for the
    #: whole request. ``None`` when the model has one price for every length.
    long_prompt_tokens: int | None = None
    price_in_long: float | None = None
    price_out_long: float | None = None

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise ValueError(f"{self.name}: context_window must be positive")
        for field in ("price_in", "price_out", "price_in_long", "price_out_long"):
            value = getattr(self, field)
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{self.name}: {field} must be a finite number >= 0, got {value}")
        if self.long_prompt_tokens is not None and None in (self.price_in_long, self.price_out_long):
            raise ValueError(f"{self.name}: long_prompt_tokens needs both long-prompt prices")

    @property
    def has_local_tokenizer(self) -> bool:
        return self.tokenizer_kind is not None

    def with_price(
        self, price_in: float | None = None, price_out: float | None = None
    ) -> ModelSpec:
        """Return a copy with overridden pricing.

        Your rate replaces the long-prompt tier too: a negotiated price has no
        reason to follow the list price's surcharge.
        """
        return replace(
            self,
            price_in=self.price_in if price_in is None else price_in,
            price_out=self.price_out if price_out is None else price_out,
            long_prompt_tokens=None,
            price_in_long=None,
            price_out_long=None,
        )

    def prices_for(self, prompt_tokens: float) -> tuple[float | None, float | None]:
        """``(input, output)`` USD per 1M tokens for a prompt of this length."""
        if self.long_prompt_tokens is not None and prompt_tokens > self.long_prompt_tokens:
            return self.price_in_long, self.price_out_long
        return self.price_in, self.price_out


# Open-weight tokenizers are exact: we load the real tokenizer from the Hub.
# Hosted models split into those with a public tokenizer (OpenAI up to GPT-5.6,
# via tiktoken) and those without (GPT-6, Anthropic), which are marked approximate.
# Anthropic counts are corrected by ratios measured in each language.
_MODELS: dict[str, ModelSpec] = {
    # --- OpenAI: exact tokenization via tiktoken ------------------------------
    "gpt-5.6-sol": ModelSpec(
        "gpt-5.6-sol", "openai", 1_050_000, "tiktoken", "o200k_base", 5.00, 30.00,
        long_prompt_tokens=272_000, price_in_long=10.00, price_out_long=45.00,
    ),
    "gpt-5.6-terra": ModelSpec(
        "gpt-5.6-terra", "openai", 1_050_000, "tiktoken", "o200k_base", 2.00, 12.00,
        long_prompt_tokens=272_000, price_in_long=4.00, price_out_long=18.00,
    ),
    "gpt-5.6-luna": ModelSpec(
        "gpt-5.6-luna", "openai", 1_050_000, "tiktoken", "o200k_base", 0.20, 1.20,
        long_prompt_tokens=272_000, price_in_long=0.40, price_out_long=1.80,
    ),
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
    # tiktoken 0.14 maps no GPT-6 model to an encoding, so counts are proxied.
    "gpt-6.3-astra": ModelSpec(
        "gpt-6.3-astra", "openai", 1_050_000, None, None, 8.00, 40.00,
        proxy_for_tokenization="gpt-4o",
        long_prompt_tokens=272_000, price_in_long=16.00, price_out_long=60.00,
    ),
    "gpt-6.2-sol": ModelSpec(
        "gpt-6.2-sol", "openai", 1_050_000, None, None, 2.00, 10.00,
        proxy_for_tokenization="gpt-4o",
        long_prompt_tokens=272_000, price_in_long=4.00, price_out_long=15.00,
    ),
    "gpt-6.1-terra": ModelSpec(
        "gpt-6.1-terra", "openai", 1_050_000, None, None, 1.00, 5.00,
        proxy_for_tokenization="gpt-4o",
        long_prompt_tokens=272_000, price_in_long=2.00, price_out_long=7.50,
    ),
    "gpt-6-luna": ModelSpec(
        "gpt-6-luna", "openai", 1_050_000, None, None, 0.10, 0.50,
        proxy_for_tokenization="gpt-4o",
        long_prompt_tokens=272_000, price_in_long=0.20, price_out_long=0.75,
    ),
    "claude-fable-5.2": ModelSpec(
        "claude-fable-5.2", "anthropic", 1_000_000, None, None, 8.00, 40.00,
        proxy_for_tokenization="gpt-4o", proxy_scale="claude-4.7+",
    ),
    "claude-opus-5.6": ModelSpec(
        "claude-opus-5.6", "anthropic", 1_000_000, None, None, 4.00, 20.00,
        proxy_for_tokenization="gpt-4o", proxy_scale="claude-4.7+",
    ),
    "claude-sonnet-5.6": ModelSpec(
        "claude-sonnet-5.6", "anthropic", 1_000_000, None, None, 2.00, 10.00,
        proxy_for_tokenization="gpt-4o", proxy_scale="claude-4.7+",
    ),
    "claude-haiku-5.5": ModelSpec(
        "claude-haiku-5.5", "anthropic", 1_000_000, None, None, 0.10, 0.50,
        proxy_for_tokenization="gpt-4o", proxy_scale="claude-4.7+",
        long_prompt_tokens=100_000, price_in_long=0.50, price_out_long=2.50,
    ),
    # Retired 2026-11-30 except on Amazon Bedrock; last published price.
    "claude-sonnet-4.5": ModelSpec(
        "claude-sonnet-4.5", "anthropic", 200_000, None, None, 3.00, 15.00,
        proxy_for_tokenization="gpt-4o", proxy_scale="claude-4.6-",
    ),
    "claude-haiku-4.5": ModelSpec(
        "claude-haiku-4.5", "anthropic", 200_000, None, None, 1.00, 5.00,
        proxy_for_tokenization="gpt-4o", proxy_scale="claude-4.6-",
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
        close = [m for m in sorted(_MODELS) if m.startswith(name)] or difflib.get_close_matches(
            name, _MODELS, n=3, cutoff=0.6
        )
        if close:
            hint = f"Did you mean {', '.join(close[:4])}?"
        elif "/" in name:
            hint = f"For a model on DeepInfra, write deepinfra/{name}."
        else:
            hint = f"Registered: {', '.join(sorted(_MODELS))}."
        raise KeyError(
            f"unknown model {name!r}. {hint} `polycost models` lists them all; "
            "register_model() adds your own."
        ) from None


def register_model(spec: ModelSpec) -> None:
    """Add or replace a model in the registry."""
    _MODELS[spec.name] = spec


def is_registered(name: str) -> bool:
    return name in _MODELS


def list_models() -> list[ModelSpec]:
    return [_MODELS[k] for k in sorted(_MODELS)]
