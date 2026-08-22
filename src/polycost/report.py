"""Human-readable rendering.

The audience for this output is a mixed room: the engineer who will resize the
chunker and the person who signs off on the bill.  So the table leads with
multipliers and dollars rather than raw token counts, and the caveats are
printed rather than buried in a docstring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .audit import AuditResult

# Display names keep the table readable for people who do not think in ISO codes.
LANGUAGE_NAMES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "pt": "Portuguese", "it": "Italian", "nl": "Dutch", "ru": "Russian",
    "uk": "Ukrainian", "pl": "Polish", "tr": "Turkish", "vi": "Vietnamese",
    "id": "Indonesian", "th": "Thai", "ja": "Japanese", "ko": "Korean",
    "zh": "Chinese", "ar": "Arabic", "fa": "Persian", "he": "Hebrew",
    "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
    "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam",
    "pa": "Punjabi", "ur": "Urdu", "or": "Odia", "as": "Assamese",
    "ne": "Nepali", "si": "Sinhala", "sw": "Swahili", "yo": "Yoruba",
    "ha": "Hausa", "am": "Amharic", "zu": "Zulu",
}


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


def _fmt_cost(value: float | None) -> str:
    if value is None:
        return "--"
    if value < 10:
        return f"${value:.3f}"
    return f"${value:.2f}"


def _fmt_count(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:.0f}"


def _model_table(result: AuditResult, model: str) -> list[str]:
    rows = [r for r in result.rows if r.model == model]
    rows.sort(key=lambda r: r.token_multiplier)

    header = (
        f"  {'Language':<12} {'Tokens/seg':>10} {'vs base':>9} "
        f"{'$/1k seg':>9} {'Ctx holds':>10} {'Ctx left':>9}"
    )
    rule = "  " + "-" * (len(header) - 2)
    lines = [f"\n{model}", rule, header, rule]

    for r in rows:
        flag = "  ~" if not r.exact_tokenization else ""
        is_base = r.language == result.baseline
        mult = "baseline" if is_base else f"{r.token_multiplier:.2f}x"
        retention = "--" if is_base else f"{r.context_retention * 100:.0f}%"
        lines.append(
            f"  {language_name(r.language):<12} "
            f"{r.tokens_per_segment:>10.1f} "
            f"{mult:>9} "
            f"{_fmt_cost(r.cost_in_per_1k_segments):>9} "
            f"{_fmt_count(r.effective_context_segments):>10} "
            f"{retention:>9}{flag}"
        )
    return lines


def _findings(result: AuditResult) -> list[str]:
    """The two or three sentences someone actually acts on."""
    out: list[str] = []
    non_base = [r for r in result.rows if r.language != result.baseline]
    if not non_base:
        return out

    worst = max(non_base, key=lambda r: r.token_multiplier)
    out.append(
        f"* {language_name(worst.language)} costs {worst.token_multiplier:.2f}x more than "
        f"{language_name(result.baseline)} on {worst.model} for the same meaning"
        + (
            f" (+{worst.cost_premium_pct:.0f}% spend)."
            if worst.cost_premium_pct is not None
            else "."
        )
    )

    tightest = min(non_base, key=lambda r: r.context_retention)
    lost = (1 - tightest.context_retention) * 100
    if lost >= 5:
        out.append(
            f"* {language_name(tightest.language)} users get {tightest.context_retention * 100:.0f}% "
            f"of the context room {language_name(result.baseline)} users get on "
            f"{tightest.model} -- {lost:.0f}% less. Size chunks and history buffers "
            "against this, not against English."
        )

    if len(result.models) > 1:
        picks = []
        for lang in result.languages:
            if lang == result.baseline:
                continue
            best = result.best_model_for(lang)
            picks.append(f"{language_name(lang)}: {best.model} ({best.token_multiplier:.2f}x)")
        if picks:
            out.append("* Cheapest model per language -- " + "; ".join(picks) + ".")
    return out


def render(result: AuditResult) -> str:
    """Render an audit as a plain-text report."""
    lines = [
        "=" * 66,
        "polycost -- multilingual token, cost and context audit",
        "=" * 66,
        f"corpus     : {result.corpus_source} ({result.segments} parallel segments)",
        f"baseline   : {language_name(result.baseline)}",
        f"models     : {', '.join(result.models)}",
    ]

    if result.illustrative_only:
        lines += [
            "",
            "!! ILLUSTRATIVE ONLY -- measured on a single bundled segment per",
            "!! language. These numbers are a smoke test, not a measurement.",
            "!! For real figures: pip install \"polycost[flores]\"",
        ]

    for model in result.models:
        lines += _model_table(result, model)

    findings = _findings(result)
    if findings:
        lines += ["", "Findings", "-" * 66, *findings]

    lines += [
        "",
        "Reading the table",
        "-" * 66,
        "  Tokens/seg  tokens to express one unit of meaning in this language",
        "  vs base     token multiplier against the baseline language",
        "  $/1k seg    input cost per 1000 segments, at listed prices",
        "  Ctx holds   segments of real content that fit in the context window",
        "  Ctx left    share of the baseline's usable context this language gets",
        "  ~           proxied tokenizer, approximate",
    ]

    if result.warnings:
        lines += ["", "Notes", "-" * 66]
        lines += [f"  - {w}" for w in result.warnings]

    return "\n".join(lines)
