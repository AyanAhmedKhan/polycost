"""Metric arithmetic, verified against a synthetic tokenizer.

Using a fake counter keeps these tests exact and offline: a real tokenizer
would make the expected values depend on a vocabulary we do not control.
"""

from __future__ import annotations

import pytest

from polycost.audit import _cost, _measure_model
from polycost.corpus import ParallelCorpus
from polycost.pricing import ModelSpec


@pytest.fixture
def corpus() -> ParallelCorpus:
    # "xx" is deliberately 3x the length of "x" so multipliers are predictable.
    return ParallelCorpus(
        segments=[
            {"en": "aaaa", "hi": "aaaaaaaaaaaa", "ja": "aaaaaaaa"},
            {"en": "aaaa", "hi": "aaaaaaaaaaaa", "ja": "aaaaaaaa"},
        ],
        source="synthetic",
    )


@pytest.fixture
def spec() -> ModelSpec:
    return ModelSpec(
        name="fake", provider="test", context_window=1000,
        tokenizer_kind="tiktoken", tokenizer_id="fake",
        price_in=2.0, price_out=10.0,
    )


def char_counter(text: str) -> int:
    """One token per character."""
    return len(text)


def measure(spec, corpus, languages=("en", "hi", "ja"), baseline="en"):
    return {
        r.language: r
        for r in _measure_model(spec, char_counter, True, corpus, list(languages), baseline)
    }


def test_baseline_multiplier_is_exactly_one(spec, corpus):
    assert measure(spec, corpus)["en"].token_multiplier == 1.0


def test_multiplier_is_ratio_of_tokens_per_segment(spec, corpus):
    rows = measure(spec, corpus)
    assert rows["hi"].tokens_per_segment == 12.0
    assert rows["en"].tokens_per_segment == 4.0
    assert rows["hi"].token_multiplier == pytest.approx(3.0)
    assert rows["ja"].token_multiplier == pytest.approx(2.0)


def test_context_retention_is_inverse_of_multiplier(spec, corpus):
    for row in measure(spec, corpus).values():
        assert row.context_retention == pytest.approx(1.0 / row.token_multiplier)


def test_effective_context_is_window_over_tokens_per_segment(spec, corpus):
    rows = measure(spec, corpus)
    # 1000-token window / 12 tokens per Hindi segment
    assert rows["hi"].effective_context_segments == pytest.approx(1000 / 12)
    assert rows["en"].effective_context_segments == pytest.approx(250.0)


def test_higher_fertility_language_loses_context_room(spec, corpus):
    rows = measure(spec, corpus)
    assert rows["hi"].effective_context_segments < rows["en"].effective_context_segments
    assert rows["hi"].context_retention == pytest.approx(1 / 3)


def test_cost_scales_with_token_multiplier(spec, corpus):
    rows = measure(spec, corpus)
    ratio = rows["hi"].cost_in_per_1k_segments / rows["en"].cost_in_per_1k_segments
    assert ratio == pytest.approx(rows["hi"].token_multiplier)


def test_cost_premium_pct_matches_multiplier(spec, corpus):
    assert measure(spec, corpus)["hi"].cost_premium_pct == pytest.approx(200.0)


def test_cost_is_none_without_price():
    assert _cost(10.0, None) is None


def test_cost_formula():
    # 50 tokens/segment * 1000 segments * $2/1M tokens = $0.10
    assert _cost(50.0, 2.0) == pytest.approx(0.10)


def test_cost_is_none_for_unpriced_model(corpus):
    unpriced = ModelSpec("open", "test", 1000, "tiktoken", "fake")
    rows = measure(unpriced, corpus)
    assert rows["hi"].cost_in_per_1k_segments is None
    assert rows["hi"].cost_premium_pct is None


def test_chars_per_token(spec, corpus):
    # char_counter emits one token per character, so this is always 1.0
    assert measure(spec, corpus)["hi"].chars_per_token == pytest.approx(1.0)


def test_latency_multiplier_tracks_token_multiplier(spec, corpus):
    row = measure(spec, corpus)["hi"]
    assert row.latency_multiplier == row.token_multiplier


def test_no_whitespace_languages_are_flagged(spec, corpus):
    rows = measure(spec, corpus)
    assert rows["ja"].whitespace_segmented is False
    assert rows["en"].whitespace_segmented is True


def test_zero_token_baseline_rejected(spec):
    empty = ParallelCorpus(segments=[{"en": "", "hi": "aaa"}], source="synthetic")
    with pytest.raises(ValueError, match="zero tokens"):
        _measure_model(spec, char_counter, True, empty, ["en", "hi"], "en")
