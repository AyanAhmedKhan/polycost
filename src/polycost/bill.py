"""What a month of traffic costs once every language is counted honestly.

The usual estimate takes a request measured in English and multiplies by
traffic.  This one scales each language's share by its own token multiplier,
applies long-prompt pricing where a prompt crosses the threshold, and shows
the gap between the two.
"""

from __future__ import annotations

from dataclasses import dataclass

from .audit import AuditResult
from .corpus import normalize_language

__all__ = ["BillLine", "MonthlyBill", "monthly_bill"]


@dataclass(frozen=True)
class BillLine:
    """One language's share of one model's monthly bill, in USD."""

    language: str
    requests: int
    input_tokens: float
    output_tokens: float
    cost: float
    #: What the same requests would cost if they were in the baseline language.
    cost_as_baseline: float
    #: The prompt is long enough to be billed at the long-prompt rate.
    long_prompt: bool
    #: Prompt plus reply do not fit in the context window.
    overflows: bool


@dataclass(frozen=True)
class MonthlyBill:
    """One model's monthly bill across all languages."""

    model: str
    lines: list[BillLine]
    exact_tokenization: bool

    @property
    def total(self) -> float:
        return sum(line.cost for line in self.lines)

    @property
    def total_as_baseline(self) -> float:
        """The naive estimate: every request priced as if in the baseline language."""
        return sum(line.cost_as_baseline for line in self.lines)


def monthly_bill(
    result: AuditResult,
    requests: dict[str, int],
    *,
    input_tokens: int,
    output_tokens: int,
) -> list[MonthlyBill]:
    """Price a month of traffic for every priced model in an audit.

    Args:
        result: an audit covering every language in ``requests``.
        requests: requests per month by language, e.g. ``{"en": 90_000, "ta": 10_000}``.
        input_tokens: prompt size of a typical request, measured in the
            baseline language. It is scaled by each language's multiplier, so
            leave out parts that stay in the baseline language for everyone.
        output_tokens: reply size, measured the same way.

    Returns:
        Bills sorted from cheapest to most expensive. Models with no price are
        left out. Prompt caching and batch discounts are not modelled.
    """
    if input_tokens < 0 or output_tokens < 0 or input_tokens + output_tokens == 0:
        raise ValueError("input_tokens and output_tokens must be >= 0, and not both zero")
    if not requests or any(n < 0 for n in requests.values()):
        raise ValueError("requests needs at least one language, with counts >= 0")
    measured = result.languages
    tidy: dict[str, int] = {}
    for lang, n in requests.items():
        code = lang if lang in measured else normalize_language(lang)
        tidy[code] = tidy.get(code, 0) + n
    requests = tidy
    missing = [lang for lang in requests if lang not in measured]
    if missing:
        raise ValueError(f"the audit did not measure: {', '.join(missing)}")

    bills = []
    for model in result.models:
        spec = result.specs[model]
        if spec.price_in is None or spec.price_out is None:
            continue

        def cost(n: int, tokens_in: float, tokens_out: float, spec=spec) -> float:
            price_in, price_out = spec.prices_for(tokens_in)
            return n * (tokens_in * price_in + tokens_out * price_out) / 1_000_000

        lines = []
        for lang, n in requests.items():
            multiplier = result.get(model, lang).token_multiplier
            tokens_in, tokens_out = input_tokens * multiplier, output_tokens * multiplier
            lines.append(
                BillLine(
                    language=lang,
                    requests=n,
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    cost=cost(n, tokens_in, tokens_out),
                    cost_as_baseline=cost(n, input_tokens, output_tokens),
                    long_prompt=spec.long_prompt_tokens is not None
                    and tokens_in > spec.long_prompt_tokens,
                    overflows=tokens_in + tokens_out > spec.context_window,
                )
            )
        exact = all(result.get(model, lang).exact_tokenization for lang in requests)
        bills.append(MonthlyBill(model=model, lines=lines, exact_tokenization=exact))
    return sorted(bills, key=lambda b: b.total)
