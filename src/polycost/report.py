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
    from .bill import MonthlyBill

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
    "ha": "Hausa", "am": "Amharic", "zu": "Zulu", "zh-TW": "Chinese (TW)",
    "pt-PT": "Portuguese (PT)",
}


#: Width of the rules in the text report.
WIDTH = 84


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


def _fmt_cost(value: float | None) -> str:
    if value is None:
        return "--"
    if 0 < value < 0.01:
        return f"${value:.2g}" if value >= 0.0001 else "<$0.0001"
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
        f"  {'Language':<15} {'Tokens/seg':>10} {'vs base':>14} {'$ in/1k':>9} "
        f"{'$ out/1k':>9} {'Ctx holds':>10} {'Ctx left':>9}"
    )
    rule = "  " + "-" * (len(header) - 2)
    lines = [f"\n{model}", rule, header, rule]

    for r in rows:
        flag = "  ~" if not r.exact_tokenization else ""
        is_base = r.language == result.baseline
        mult = "baseline" if is_base else f"{r.token_multiplier:.2f}x"
        if r.multiplier_margin is not None:
            mult += f" +/-{r.multiplier_margin:.2f}"
        retention = "--" if is_base else f"{r.context_retention * 100:.0f}%"
        lines.append(
            f"  {language_name(r.language):<15} "
            f"{r.tokens_per_segment:>10.1f} "
            f"{mult:>14} "
            f"{_fmt_cost(r.cost_in_per_1k_segments):>9} "
            f"{_fmt_cost(r.cost_out_per_1k_segments):>9} "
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

    base = language_name(result.baseline)

    def about(row) -> str:
        return "about " if not row.exact_tokenization else ""

    worst = max(non_base, key=lambda r: r.token_multiplier)
    if worst.token_multiplier > 1:
        out.append(
            f"* {language_name(worst.language)} takes {about(worst)}{worst.token_multiplier:.2f}x "
            f"as many tokens as {base} on {worst.model} for the same meaning, so the same "
            f"text costs {about(worst)}{(worst.token_multiplier - 1) * 100:.0f}% more."
        )

    tightest = min(non_base, key=lambda r: r.context_retention)
    lost = (1 - tightest.context_retention) * 100
    if lost >= 5:
        out.append(
            f"* {language_name(tightest.language)} users get {about(tightest)}"
            f"{tightest.context_retention * 100:.0f}% of the context room {base} users get on "
            f"{tightest.model}. Size chunks and history buffers against this, not against {base}."
        )

    if len(result.models) > 1:
        cheapest, fairest = [], []
        for lang in result.languages:
            best = result.cheapest_model_for(lang)
            if best is not None:
                cost = _fmt_cost(best.cost_in_per_1k_segments)
                cheapest.append(f"{language_name(lang)}: {best.model} ({about(best)}{cost})")
            penalties = {f"{result.get(m, lang).token_multiplier:.2f}" for m in result.models}
            if len(penalties) > 1:  # also skips the baseline, always 1.00
                fair = result.best_model_for(lang)
                fairest.append(
                    f"{language_name(lang)}: {fair.model} "
                    f"({about(fair)}{fair.token_multiplier:.2f}x)"
                )
        if cheapest:
            out.append("* Lowest input cost per 1k segments -- " + "; ".join(cheapest) + ".")
            unpriced = [m for m in result.models if result.get(m, lang).cost_in_per_1k_segments is None]
            if unpriced:
                out.append(f"  Not ranked, no price known: {', '.join(unpriced)}.")
        if fairest:
            out.append(
                "* Smallest language penalty (not the same as cheapest) -- "
                + "; ".join(fairest)
                + "."
            )
    return out


def render(result: AuditResult) -> str:
    """Render an audit as a plain-text report."""
    lines = [
        "=" * WIDTH,
        "polycost -- multilingual token, cost and context audit",
        "=" * WIDTH,
        f"corpus     : {result.corpus_source} ({result.segments} parallel segments)",
        f"baseline   : {language_name(result.baseline)}",
        f"models     : {', '.join(result.models)}",
    ]

    if result.illustrative_only:
        lines += [
            "",
            "!! ILLUSTRATIVE ONLY -- measured on a single bundled segment per",
            "!! language. These numbers are a smoke test, not a measurement.",
            "!! For real figures use --source udhr (bundled) or --source flores.",
        ]

    for model in result.models:
        lines += _model_table(result, model)

    findings = _findings(result)
    if findings:
        lines += ["", "Findings", "-" * WIDTH, *findings]

    lines += [
        "",
        "Reading the table",
        "-" * WIDTH,
        "  Tokens/seg  tokens to express one unit of meaning in this language",
        "  vs base     token multiplier against the baseline language",
        "              (+/- is the 95% margin of error from this sample of text)",
        "  $ in/1k     cost to send 1000 segments, at listed prices",
        "  $ out/1k    cost to generate 1000 segments, at listed prices",
        "  Ctx holds   segments of real content that fit in the context window",
        "  Ctx left    share of the baseline's usable context this language gets",
        "  ~           proxied tokenizer, approximate",
    ]

    if result.warnings:
        lines += ["", "Notes", "-" * WIDTH]
        lines += [f"  - {w}" for w in result.warnings]

    return "\n".join(lines)


def render_bill(bills: list[MonthlyBill], result: AuditResult) -> str:
    """Render :func:`polycost.monthly_bill` as plain text."""
    base = language_name(result.baseline)
    lines = [
        "=" * WIDTH,
        "polycost -- monthly bill by language",
        "=" * WIDTH,
        f"measured on: {result.corpus_source} ({result.segments} parallel segments)",
    ]
    for bill in bills:
        flag = "" if bill.exact_tokenization else "  ~"
        header = (
            f"  {'Language':<15} {'Requests':>12} {'In tokens':>10} {'Out tokens':>11} "
            f"{'$/month':>12} {'If ' + base:>14}"
        )
        rule = "  " + "-" * (len(header) - 2)
        lines += [f"\n{bill.model}{flag}", rule, header, rule]
        for line in sorted(bill.lines, key=lambda x: -x.cost):
            marks = ("  L" if line.long_prompt else "") + ("  !" if line.overflows else "")
            lines.append(
                f"  {language_name(line.language):<15} {line.requests:>12,} "
                f"{line.input_tokens:>10,.0f} {line.output_tokens:>11,.0f} "
                f"{line.cost:>12,.2f} {line.cost_as_baseline:>14,.2f}{marks}"
            )
        lines += [
            rule,
            f"  {'Total':<15} {sum(x.requests for x in bill.lines):>12,} {'':>22} "
            + f"{bill.total:>12,.2f} {bill.total_as_baseline:>14,.2f}",
        ]
        if bill.total_as_baseline > 0:
            gap = bill.total / bill.total_as_baseline - 1
            word = "higher" if gap >= 0 else "lower"
            lines.append(f"  That is {abs(gap):.0%} {word} than an estimate made in {base} alone.")
    lines += [
        "",
        "Reading the table",
        "-" * WIDTH,
        "  In/Out tokens  size of one typical request after the language's multiplier",
        f"  If {base:<11} the same requests if every user wrote in {base}",
    ]
    if any(x.long_prompt for b in bills for x in b.lines):
        lines.append("  L              prompt is long enough for the model's long-prompt price")
    if any(x.overflows for b in bills for x in b.lines):
        lines.append("  !              prompt and reply do not fit in the context window")
    if any(not b.exact_tokenization for b in bills):
        lines.append("  ~              proxied tokenizer, approximate")
    lines.append("  Prompt caching and batch discounts are not included.")
    if result.warnings:
        lines += ["", "Notes", "-" * WIDTH, *(f"  - {w}" for w in result.warnings)]
    return "\n".join(lines)
