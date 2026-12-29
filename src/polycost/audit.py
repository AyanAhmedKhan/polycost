"""The measurements.

Everything here is anchored on the *parallel segment*: one unit of meaning,
expressed once per language.  That choice matters.  The usual tokenizer metric
is fertility -- tokens per whitespace-delimited word -- which silently breaks
for Japanese, Chinese and Thai, where whitespace does not mark word boundaries.
Comparing tokens per segment is well defined for every writing system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .corpus import (
    FLORES_CODES,
    NO_WHITESPACE_SEGMENTATION,
    ParallelCorpus,
    load_corpus,
    normalize_language,
)
from .pricing import ModelSpec, snapshot_age_days
from .remote import resolve_model
from .tokenizers import count_segments, count_texts, get_counter, proxy_correction


@dataclass(frozen=True)
class LanguageResult:
    """One (model, language) cell of an audit."""

    model: str
    language: str
    segments: int
    tokens_total: int
    chars_total: int

    #: Tokens needed to express one unit of meaning in this language.
    tokens_per_segment: float
    #: Compression: higher means the tokenizer packs this script more densely.
    chars_per_token: float
    #: Tokens relative to the baseline language. 2.0 = twice as many tokens
    #: for the same meaning.
    token_multiplier: float

    #: USD per 1000 segments of input, ``None`` when the model has no price.
    cost_in_per_1k_segments: float | None
    cost_out_per_1k_segments: float | None

    #: How many segments of meaning actually fit in the context window.
    effective_context_segments: float
    #: Fraction of the baseline's usable context this language gets.
    #: 0.4 means Tamil users get 40% of the working room English users get.
    context_retention: float

    #: Token counts came from the model's real tokenizer (True) or a proxy (False).
    exact_tokenization: bool
    #: Whitespace word counts are meaningless for this language.
    whitespace_segmented: bool = True
    #: Half-width of the 95% confidence interval on ``token_multiplier``, or
    #: ``None`` when the backend only reports totals or there is one segment.
    multiplier_margin: float | None = None

    @property
    def latency_multiplier(self) -> float:
        """Rough decode-time multiplier.

        Autoregressive generation is roughly linear in output tokens, so the
        token multiplier is a serviceable first-order estimate. It ignores
        prefill, batching and network time -- treat it as an order of
        magnitude, not a benchmark. It compares languages on one model; it says
        nothing about which model is faster.
        """
        return self.token_multiplier

    @property
    def cost_premium_pct(self) -> float | None:
        """Extra input spend vs the baseline language, as a percentage."""
        if self.cost_in_per_1k_segments is None:
            return None
        return (self.token_multiplier - 1.0) * 100.0


@dataclass
class AuditResult:
    """Full audit across languages and models."""

    rows: list[LanguageResult]
    baseline: str
    corpus_source: str
    segments: int
    illustrative_only: bool = False
    warnings: list[str] = field(default_factory=list)
    #: The spec each model was measured with, prices included.
    specs: dict[str, ModelSpec] = field(default_factory=dict)

    @property
    def languages(self) -> list[str]:
        seen = {r.language: None for r in self.rows}
        return list(seen)

    @property
    def models(self) -> list[str]:
        seen = {r.model: None for r in self.rows}
        return list(seen)

    def get(self, model: str, language: str) -> LanguageResult:
        for code in (language, normalize_language(language)):
            for r in self.rows:
                if r.model == model and r.language == code:
                    return r
        raise KeyError(f"no result for model={model!r} language={language!r}")

    def worst_language(self, model: str | None = None) -> LanguageResult:
        """The language paying the highest token premium."""
        pool = [r for r in self.rows if model is None or r.model == model]
        if not pool:
            raise KeyError(f"no rows for model={model!r}")
        return max(pool, key=lambda r: r.token_multiplier)

    def best_model_for(self, language: str) -> LanguageResult:
        """The model with the smallest language penalty for one language.

        This compares each model with itself in the baseline language, so it is
        about fairness, not price. For price use :meth:`cheapest_model_for`.
        """
        pool = [r for r in self.rows if r.language == language]
        if not pool:
            raise KeyError(f"no rows for language={language!r}")
        return min(pool, key=lambda r: r.token_multiplier)

    def cheapest_model_for(self, language: str) -> LanguageResult | None:
        """The model with the lowest input cost for one language.

        Models without a price cannot be ranked and are ignored; ``None`` when
        no model has one.
        """
        pool = [r for r in self.rows if r.language == language]
        if not pool:
            raise KeyError(f"no rows for language={language!r}")
        priced = [r for r in pool if r.cost_in_per_1k_segments is not None]
        return min(priced, key=lambda r: r.cost_in_per_1k_segments, default=None)

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline,
            "corpus_source": self.corpus_source,
            "segments": self.segments,
            "illustrative_only": self.illustrative_only,
            "warnings": list(self.warnings),
            "rows": [
                {
                    **vars(r),
                    "latency_multiplier": r.latency_multiplier,
                    "cost_premium_pct": r.cost_premium_pct,
                }
                for r in self.rows
            ],
        }

    def to_csv(self) -> str:
        import csv
        import io

        buf = io.StringIO()
        fields = [
            "model", "language", "tokens_per_segment", "token_multiplier",
            "chars_per_token", "cost_in_per_1k_segments", "effective_context_segments",
            "context_retention", "exact_tokenization",
            # Appended after 0.1.3; the columns above keep their order.
            "cost_out_per_1k_segments", "multiplier_margin", "segments",
        ]
        shared = {
            "baseline": self.baseline,
            "corpus_source": self.corpus_source,
            "illustrative_only": self.illustrative_only,
        }
        w = csv.DictWriter(buf, fieldnames=[*fields, *shared], lineterminator="\n")
        w.writeheader()
        for r in self.rows:
            w.writerow({**{f: getattr(r, f) for f in fields}, **shared})
        return buf.getvalue()

    def report(self) -> str:
        from .report import render

        return render(self)

    def __str__(self) -> str:  # so print(result) does the useful thing
        return self.report()


def audit(
    languages: list[str],
    models: list[str | ModelSpec],
    *,
    baseline: str = "en",
    corpus: ParallelCorpus | None = None,
    source: str = "auto",
    **corpus_kwargs,
) -> AuditResult:
    """Measure the token, cost and context cost of each language on each model.

    Args:
        languages: short codes, e.g. ``["en", "hi", "ta", "ja"]``.
        models: registered model names (see :func:`polycost.list_models`),
            ``"deepinfra/<id>"`` and other backend names, or
            :class:`ModelSpec` objects, e.g. ``get_model("gpt-4o").with_price(2, 8)``.
        baseline: the language everything is measured against. Must be in
            ``languages``.
        corpus: a prepared corpus; if omitted one is loaded for you.
        source: ``"auto"``, ``"flores"`` or ``"sample"`` when loading.

    Returns:
        An :class:`AuditResult`. Models that cannot be measured are skipped
        with a warning rather than failing the whole audit.

    Raises:
        KeyError: if a model name is not registered.
        ValueError: if ``baseline`` is not among ``languages``.
        RuntimeError: if no model could be measured at all.
    """
    for name, value in (("languages", languages), ("models", models)):
        if isinstance(value, (str, ModelSpec)):
            raise TypeError(f"{name} must be a list, e.g. [{value if isinstance(value, str) else 'spec'!r}]")
        if not value:
            raise ValueError(f"{name} is empty")
    if corpus is None:  # your own corpus keeps your own labels
        languages, baseline = [normalize_language(c) for c in languages], normalize_language(baseline)
    languages = list(dict.fromkeys(languages))
    if baseline not in languages:
        raise ValueError(
            f"baseline {baseline!r} must be one of languages={languages}. "
            "Add it, or choose another baseline (--baseline on the command line)."
        )
    # Resolve every name first, so a typo fails before anything is measured.
    specs: dict[str, ModelSpec] = {}
    unavailable: list[str] = []
    for m in models:
        try:
            spec = m if isinstance(m, ModelSpec) else resolve_model(m)
        except RuntimeError as exc:  # the backend that knows this model did not answer
            unavailable.append(f"skipped {m}: {exc}")
        else:
            specs[spec.name] = spec

    if corpus is None:
        corpus = load_corpus(languages, source=source, **corpus_kwargs)
    elif corpus_kwargs:
        raise TypeError(f"{', '.join(corpus_kwargs)} cannot be combined with corpus=")
    if not len(corpus):
        raise ValueError("the corpus has no segments")
    for lang in languages:
        corpus.texts(lang)  # a missing language fails here, before any paid request
    notes: list[str] = [*corpus.notes, *unavailable]

    age = snapshot_age_days()
    if age > 90:
        notes.append(
            f"Price table was last verified {age} days ago; re-check provider "
            "pricing or pass your own via ModelSpec.with_price()."
        )
    if not corpus.illustrative_only and len(corpus) < 30:
        notes.append(
            f"only {len(corpus)} segment(s) measured; use at least 30 before relying on the ratios."
        )

    rows: list[LanguageResult] = []
    for spec in specs.values():
        try:
            counter, exact = get_counter(spec)
            measured = _measure_model(spec, counter, exact, corpus, languages, baseline)
        except (RuntimeError, OSError) as exc:  # missing tokenizer, or a remote backend failed
            notes.append(f"skipped {spec.name}: {exc}")
            continue
        if not exact:
            notes.append(_proxy_note(spec, languages))
        rows.extend(measured)

    if not rows:
        reasons = [n for n in notes if n.startswith("skipped ")]
        raise RuntimeError("no model could be measured. " + "; ".join(reasons))

    return AuditResult(
        rows=rows,
        baseline=baseline,
        corpus_source=corpus.source,
        segments=len(corpus),
        illustrative_only=corpus.illustrative_only,
        warnings=notes,
        specs={r.model: specs[r.model] for r in rows},
    )


def _proxy_note(spec: ModelSpec, languages: list[str]) -> str:
    note = (
        f"{spec.name} publishes no local tokenizer; counts are proxied through "
        f"{spec.proxy_for_tokenization} and are approximate."
    )
    if spec.proxy_scale is None:
        return note
    note = (
        f"{spec.name} publishes no local tokenizer; counts are approximate: proxied through "
        f"{spec.proxy_for_tokenization} and corrected by ratios measured in each language. "
        "For real counts use its deepinfra/anthropic/... name."
    )
    unmeasured = [lang for lang in languages if proxy_correction(spec, lang) is None]
    if unmeasured:
        note += f" No ratio was measured for {', '.join(unmeasured)}: expect those to be too low."
    return note


def _measure_model(
    spec: ModelSpec,
    counter,
    exact: bool,
    corpus: ParallelCorpus,
    languages: list[str],
    baseline: str,
) -> list[LanguageResult]:
    n = len(corpus)
    totals: dict[str, int] = {}
    each: dict[str, list[float] | None] = {}
    for lang in languages:
        texts = corpus.texts(lang)
        # Per-segment counts allow an error margin; batching backends only
        # know the total.
        each[lang] = count_segments(counter, texts)
        totals[lang] = sum(each[lang]) if each[lang] is not None else count_texts(counter, texts)
        factor = None if exact else proxy_correction(spec, lang)
        if factor is not None:
            totals[lang] = round(totals[lang] * factor)
            each[lang] = [count * factor for count in each[lang]] if each[lang] is not None else None
        if totals[lang] == 0:
            raise ValueError(f"language {lang!r} has no text in the corpus: zero tokens counted")

    no_whitespace = NO_WHITESPACE_SEGMENTATION | {
        FLORES_CODES[code] for code in NO_WHITESPACE_SEGMENTATION if code in FLORES_CODES
    }
    out = []
    for lang in languages:
        tps = totals[lang] / n
        chars = sum(len(t) for t in corpus.texts(lang))
        multiplier = totals[lang] / totals[baseline]
        out.append(
            LanguageResult(
                model=spec.name,
                language=lang,
                segments=n,
                tokens_total=totals[lang],
                chars_total=chars,
                tokens_per_segment=tps,
                chars_per_token=chars / totals[lang],
                token_multiplier=multiplier,
                cost_in_per_1k_segments=_cost(tps, spec.price_in),
                cost_out_per_1k_segments=_cost(tps, spec.price_out),
                effective_context_segments=spec.context_window / tps,
                context_retention=1.0 / multiplier,
                exact_tokenization=exact,
                whitespace_segmented=lang not in no_whitespace,
                multiplier_margin=None if lang == baseline else _margin(each[lang], each[baseline]),
            )
        )
    return out


def _margin(lang: list[float] | None, base: list[float] | None) -> float | None:
    """95% half-width for the ratio of two paired totals (delta method)."""
    if lang is None or base is None or len(lang) < 2:
        return None
    n = len(lang)
    ratio = sum(lang) / sum(base)
    variance = sum((y - ratio * x) ** 2 for y, x in zip(lang, base, strict=True)) / (n - 1)
    return 1.96 * math.sqrt(variance / n) / (sum(base) / n)


def _cost(tokens_per_segment: float, price_per_million: float | None) -> float | None:
    if price_per_million is None:
        return None
    return tokens_per_segment * 1000 * price_per_million / 1_000_000


def effective_context(
    model: str | ModelSpec,
    languages: list[str],
    *,
    baseline: str = "en",
    corpus: ParallelCorpus | None = None,
    source: str = "auto",
    reserve_tokens: int = 0,
    chunk_tokens: int | None = None,
    **corpus_kwargs,
) -> dict[str, dict]:
    """How much real content the context window holds, per language.

    This is the bug-prevention call.  Teams size RAG chunks, few-shot blocks and
    history buffers in English, then serve users writing Tamil or Japanese in
    the same fixed token budget -- and silently truncate them.  A model with a
    128k window does not give every user 128k of room.

    Args:
        reserve_tokens: tokens already spoken for, such as the system prompt
            and the space kept for the reply.
        chunk_tokens: a chunk size tuned in the baseline language. Adds
            ``chunk_tokens``, the size that holds the same content here.

    Returns:
        ``{language: {...}}`` with ``tokens_per_segment``,
        ``effective_context_segments``, ``context_retention`` (fraction of the
        baseline's usable room), ``shrinkage_pct`` (how much room is lost), and
        the caveats ``exact_tokenization`` and ``illustrative_only``.
    """
    spec = model if isinstance(model, ModelSpec) else resolve_model(model)
    check_room(spec, reserve_tokens, chunk_tokens)  # before any paid request
    result = audit(
        languages, [spec], baseline=baseline, corpus=corpus, source=source, **corpus_kwargs
    )
    table = context_table(result, reserve_tokens=reserve_tokens, chunk_tokens=chunk_tokens)
    if corpus is None:  # answer in the codes the caller used
        table = {lang: table[normalize_language(lang)] for lang in languages}
    return table


def check_room(spec: ModelSpec, reserve_tokens: int, chunk_tokens: int | None) -> None:
    if not 0 <= reserve_tokens < spec.context_window:
        raise ValueError(
            f"reserve_tokens must be between 0 and {spec.context_window - 1} for {spec.name}"
        )
    if chunk_tokens is not None and chunk_tokens < 1:
        raise ValueError("chunk_tokens must be at least 1")


def context_table(
    result: AuditResult, *, reserve_tokens: int = 0, chunk_tokens: int | None = None
) -> dict[str, dict]:
    """:func:`effective_context` for an audit of one model you already have."""
    (spec,) = result.specs.values()
    check_room(spec, reserve_tokens, chunk_tokens)
    room = spec.context_window - reserve_tokens
    table = {}
    for r in result.rows:
        table[r.language] = {
            "tokens_per_segment": r.tokens_per_segment,
            "effective_context_segments": room / r.tokens_per_segment,
            "context_retention": r.context_retention,
            "shrinkage_pct": (1.0 - r.context_retention) * 100.0,
            "exact_tokenization": r.exact_tokenization,
            "illustrative_only": result.illustrative_only,
        }
        if chunk_tokens is not None:
            table[r.language]["chunk_tokens"] = math.ceil(chunk_tokens * r.token_multiplier)
    return table
