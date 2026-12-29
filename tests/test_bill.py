from __future__ import annotations

import sys

import pytest

import polycost
from polycost import ModelSpec, monthly_bill


@pytest.fixture
def result(monkeypatch):
    """Tamil is exactly twice English; one token per character."""
    monkeypatch.setattr(sys.modules["polycost.audit"], "get_counter", lambda spec: (len, True))
    corpus = polycost.from_texts([{"en": "abcd", "ta": "abcdefgh"}] * 40)
    return polycost.audit(
        ["en", "ta"],
        [
            ModelSpec("dear", "t", 10_000, price_in=10, price_out=20),
            ModelSpec("cheap", "t", 10_000, price_in=1, price_out=2, long_prompt_tokens=1500,
                      price_in_long=2, price_out_long=4),
            ModelSpec("unpriced", "t", 10_000),
        ],
        corpus=corpus,
    )


def test_bill_scales_each_language_and_sorts_by_total(result):
    cheap, dear = monthly_bill(result, {"en": 1000, "ta": 500}, input_tokens=500, output_tokens=100)
    assert (cheap.model, dear.model) == ("cheap", "dear")
    # en: 1000 * (500*10 + 100*20) / 1e6 = 7.0; ta: 500 * (1000*10 + 200*20) / 1e6 = 7.0
    assert [line.cost for line in dear.lines] == pytest.approx([7.0, 7.0])
    assert dear.total == pytest.approx(14.0)
    assert dear.total_as_baseline == pytest.approx(10.5)


def test_long_prompts_use_the_higher_rate(result):
    """1000 English tokens stay under the threshold; the same text in Tamil does not."""
    cheap, _ = monthly_bill(result, {"en": 1, "ta": 1}, input_tokens=1000, output_tokens=0)
    en, ta = cheap.lines
    assert (en.long_prompt, ta.long_prompt) == (False, True)
    assert ta.cost == pytest.approx(2000 * 2 / 1e6)


def test_overflow_is_flagged(result):
    cheap, _ = monthly_bill(result, {"ta": 1}, input_tokens=5000, output_tokens=100)
    assert cheap.lines[0].overflows is True


def test_unmeasured_language_is_an_error(result):
    with pytest.raises(ValueError, match="did not measure: hi"):
        monthly_bill(result, {"hi": 1}, input_tokens=1, output_tokens=1)


@pytest.mark.parametrize("kwargs", [
    {"requests": {}, "input_tokens": 1, "output_tokens": 1},
    {"requests": {"en": -1}, "input_tokens": 1, "output_tokens": 1},
    {"requests": {"en": 1}, "input_tokens": 0, "output_tokens": 0},
])
def test_impossible_traffic_is_rejected(result, kwargs):
    with pytest.raises(ValueError):
        monthly_bill(result, kwargs.pop("requests"), **kwargs)


def test_other_spellings_of_a_code_are_added_together(result):
    cheap, _ = monthly_bill(result, {"en": 1, "EN-us": 2}, input_tokens=10, output_tokens=0)
    assert [(line.language, line.requests) for line in cheap.lines] == [("en", 3)]


def test_a_long_prompt_threshold_needs_prices():
    with pytest.raises(ValueError, match="long-prompt prices"):
        ModelSpec("m", "t", 1000, price_in=1, price_out=1, long_prompt_tokens=10)
