"""The measurements.

Everything here is anchored on the *parallel segment*: one unit of meaning,
expressed once per language.  That choice matters.  The usual tokenizer metric
is fertility -- tokens per whitespace-delimited word -- which silently breaks
for Japanese, Chinese and Thai, where whitespace does not mark word boundaries.
Comparing tokens per segment is well defined for every writing system.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import NO_WHITESPACE_SEGMENTATION, ParallelCorpus, load_corpus
from .pricing import ModelSpec, get_model, snapshot_age_days
from .tokenizers import TokenizerUnavailable, count_texts, get_counter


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

    @property
    def latency_multiplier(self) -> float:
        """Rough decode-time multiplier.

        Autoregressive generation is roughly linear in output tokens, so the
        token multiplier is a serviceable first-order estimate. It ignores
        prefill, batching and network time -- treat it as an order of
        magnitude, not a benchmark.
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

    @property
    def languages(self) -> list[str]:
        seen = {r.language: None for r in self.rows}
        return list(seen)

    @property
    def models(self) -> list[str]:
        seen = {r.model: None for r in self.rows}
        return list(seen)

    def get(self, model: str, language: str) -> LanguageResult:
        for r in self.rows:
            if r.model == model and r.language == language:
                return r
        raise KeyError(f"no result for model={model!r} language={language!r}")

    def worst_language(self, model: str | None = None) -> LanguageResult:
        """The language paying the highest token premium."""
        pool = [r for r in self.rows if model is None or r.model == model]
        if not pool:
            raise KeyError(f"no rows for model={model!r}")
        return max(pool, key=lambda r: r.token_multiplier)

    def best_model_for(self, language: str) -> LanguageResult:
        """The model with the lowest token premium for one language."""
        pool = [r for r in self.rows if r.language == language]
        if not pool:
            raise KeyError(f"no rows for language={language!r}")
        return min(pool, key=lambda r: r.token_multiplier)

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
        ]
        w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in self.rows:
            w.writerow({f: getattr(r, f) for f in fields})
        return buf.getvalue()

    def report(self) -> str:
        from .report import render

        return render(self)

    def __str__(self) -> str:  # so print(result) does the useful thing
        return self.report()


def audit(
    languages: list[str],
    models: list[str],
    *,
    baseline: str = "en",
    corpus: ParallelCorpus | None = None,
    source: str = "auto",
    **corpus_kwargs,
) -> AuditResult:
    """Measure the token, cost and context cost of each language on each model.

    Args:
        languages: short codes, e.g. ``["en", "hi", "ta", "ja"]``.
        models: registered model names; see :func:`polycost.list_models`.
        baseline: the language everything is measured against. Must be in
            ``languages``.
        corpus: a prepared corpus; if omitted one is loaded for you.
        source: ``"auto"``, ``"flores"`` or ``"sample"`` when loading.

    Returns:
        An :class:`AuditResult`. Models whose tokenizers cannot be loaded are
        skipped with a warning rather than failing the whole audit.

    Raises:
        ValueError: if ``baseline`` is not among ``languages``.
        RuntimeError: if no model could be measured at all.
    """
    if baseline not in languages:
        raise ValueError(f"baseline {baseline!r} must be one of languages={languages}")

    corpus = corpus or load_corpus(languages, source=source, **corpus_kwargs)
    notes: list[str] = []

    age = snapshot_age_days()
    if age > 90:
        notes.append(
            f"Price table was last verified {age} days ago; re-check provider "
            "pricing or pass your own via ModelSpec.with_price()."
        )

    rows: list[LanguageResult] = []
    for model_name in models:
        spec = get_model(model_name)
        try:
            counter, exact = get_counter(spec)
        except TokenizerUnavailable as exc:
            notes.append(f"skipped {model_name}: {exc}")
            continue
        if not exact:
            notes.append(
                f"{model_name} publishes no local tokenizer; counts are proxied "
                f"through {spec.proxy_for_tokenization} and are approximate."
            )
        rows.extend(_measure_model(spec, counter, exact, corpus, languages, baseline))

    if not rows:
        raise RuntimeError(
            "no model could be measured. Install a tokenizer backend: "
            'pip install "polycost[all]". Details: ' + "; ".join(notes)
        )

    return AuditResult(
        rows=rows,
        baseline=baseline,
        corpus_source=corpus.source,
        segments=len(corpus),
        illustrative_only=corpus.illustrative_only,
        warnings=notes,
    )


def _measure_model(
    spec: ModelSpec,
    counter,
    exact: bool,
    corpus: ParallelCorpus,
    languages: list[str],
    baseline: str,
) -> list[LanguageResult]:
    n = len(corpus)
    raw: dict[str, tuple[int, int]] = {}
    for lang in languages:
        texts = corpus.texts(lang)
        # count_texts batches when the backend supports it, which turns a
        # network-backed audit from one request per segment into a handful.
        raw[lang] = (count_texts(counter, texts), sum(len(t) for t in texts))

    base_tps = raw[baseline][0] / n
    if base_tps == 0:
        raise ValueError(f"baseline language {baseline!r} produced zero tokens")

    out = []
    for lang in languages:
        tokens, chars = raw[lang]
        tps = tokens / n
        multiplier = tps / base_tps
        out.append(
            LanguageResult(
                model=spec.name,
                language=lang,
                segments=n,
                tokens_total=tokens,
                chars_total=chars,
                tokens_per_segment=tps,
                chars_per_token=(chars / tokens) if tokens else 0.0,
                token_multiplier=multiplier,
                cost_in_per_1k_segments=_cost(tps, spec.price_in),
                cost_out_per_1k_segments=_cost(tps, spec.price_out),
                effective_context_segments=spec.context_window / tps,
                context_retention=1.0 / multiplier,
                exact_tokenization=exact,
                whitespace_segmented=lang not in NO_WHITESPACE_SEGMENTATION,
            )
        )
    return out


def _cost(tokens_per_segment: float, price_per_million: float | None) -> float | None:
    if price_per_million is None:
        return None
    return tokens_per_segment * 1000 * price_per_million / 1_000_000


def effective_context(
    model: str,
    languages: list[str],
    *,
    baseline: str = "en",
    corpus: ParallelCorpus | None = None,
    source: str = "auto",
    **corpus_kwargs,
) -> dict[str, dict[str, float]]:
    """How much real content the context window holds, per language.

    This is the bug-prevention call.  Teams size RAG chunks, few-shot blocks and
    history buffers in English, then serve users writing Tamil or Japanese in
    the same fixed token budget -- and silently truncate them.  A model with a
    128k window does not give every user 128k of room.

    Returns:
        ``{language: {...}}`` with ``tokens_per_segment``,
        ``effective_context_segments``, ``context_retention`` (fraction of the
        baseline's usable room) and ``shrinkage_pct`` (how much room is lost).
    """
    result = audit(
        languages, [model], baseline=baseline, corpus=corpus, source=source, **corpus_kwargs
    )
    return {
        r.language: {
            "tokens_per_segment": r.tokens_per_segment,
            "effective_context_segments": r.effective_context_segments,
            "context_retention": r.context_retention,
            "shrinkage_pct": (1.0 - r.context_retention) * 100.0,
        }
        for r in result.rows
    }
