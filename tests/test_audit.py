"""End-to-end behaviour: the public API, its guardrails and its output."""

from __future__ import annotations

import json
import sys

import pytest

import polycost
from polycost.pricing import ModelSpec

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

HAS_TIKTOKEN = polycost.available_backends()["tiktoken"]
needs_tiktoken = pytest.mark.skipif(not HAS_TIKTOKEN, reason="tiktoken not installed")

LANGS = ["en", "hi", "ta", "ja"]


@pytest.fixture
def result():
    return polycost.audit(LANGS, ["gpt-4o"], source="sample")


# --- guardrails -----------------------------------------------------------


def test_baseline_must_be_in_languages():
    with pytest.raises(ValueError, match="must be one of"):
        polycost.audit(["hi", "ta"], ["gpt-4o"], baseline="en", source="sample")


def test_unknown_model_lists_alternatives():
    with pytest.raises(KeyError, match="Registered:"):
        polycost.audit(["en"], ["gpt-9000"], source="sample")


def test_unknown_language_in_sample_is_explained():
    with pytest.raises(polycost.CorpusUnavailable, match="bundled sample has no"):
        polycost.audit(["en", "sw"], ["gpt-4o"], source="sample")


def test_sample_corpus_warns_loudly():
    with pytest.warns(UserWarning, match="illustrative"):
        polycost.load_sample(["en", "hi"])


# --- results --------------------------------------------------------------


@needs_tiktoken
def test_audit_covers_every_language(result):
    assert set(result.languages) == set(LANGS)
    assert len(result.rows) == len(LANGS)


@needs_tiktoken
def test_sample_result_is_marked_illustrative(result):
    assert result.illustrative_only is True
    assert "ILLUSTRATIVE ONLY" in result.report()


@needs_tiktoken
def test_indic_scripts_cost_more_than_english(result):
    """A property that must hold for every real tokenizer we support."""
    english = result.get("gpt-4o", "en")
    for lang in ("hi", "ta"):
        assert result.get("gpt-4o", lang).tokens_per_segment > english.tokens_per_segment


@needs_tiktoken
def test_worst_language_is_the_highest_multiplier(result):
    worst = result.worst_language()
    assert worst.token_multiplier == max(r.token_multiplier for r in result.rows)


@needs_tiktoken
def test_best_model_for_picks_lowest_multiplier():
    result = polycost.audit(LANGS, ["gpt-4o", "gpt-3.5-turbo"], source="sample")
    best = result.best_model_for("ta")
    # o200k_base handles Indic scripts far better than cl100k_base.
    assert best.model == "gpt-4o"


@needs_tiktoken
def test_newer_tokenizer_beats_older_on_indic():
    """Regression guard on a documented, reproducible fact."""
    result = polycost.audit(["en", "ta"], ["gpt-4o", "gpt-3.5-turbo"], source="sample")
    assert (
        result.get("gpt-4o", "ta").token_multiplier
        < result.get("gpt-3.5-turbo", "ta").token_multiplier
    )


# --- proxied tokenizers ---------------------------------------------------


@needs_tiktoken
def test_proxied_model_is_flagged_not_silently_reported():
    result = polycost.audit(["en", "hi"], ["claude-sonnet-4.5"], source="sample")
    assert all(r.exact_tokenization is False for r in result.rows)
    assert any("proxied" in w for w in result.warnings)
    assert "~" in result.report()


@needs_tiktoken
def test_unloadable_model_is_skipped_not_fatal():
    """One broken model must not sink an otherwise valid audit."""
    polycost.register_model(
        ModelSpec("broken-test", "test", 1000, "hf", "does-not-exist/nope-xyz")
    )
    result = polycost.audit(["en", "hi"], ["gpt-4o", "broken-test"], source="sample")
    assert result.models == ["gpt-4o"]
    assert any("skipped broken-test" in w for w in result.warnings)


def test_audit_fails_clearly_when_nothing_can_be_measured():
    polycost.register_model(
        ModelSpec("broken-only", "test", 1000, "hf", "does-not-exist/nope-xyz")
    )
    with pytest.raises(RuntimeError, match="no model could be measured"):
        polycost.audit(["en", "hi"], ["broken-only"], source="sample")


# --- effective_context ----------------------------------------------------


@needs_tiktoken
def test_effective_context_reports_shrinkage():
    ctx = polycost.effective_context("gpt-4o", ["en", "hi", "ta"], source="sample")
    assert ctx["en"]["shrinkage_pct"] == pytest.approx(0.0)
    assert ctx["ta"]["shrinkage_pct"] > 0
    assert ctx["ta"]["context_retention"] < 1.0


@needs_tiktoken
def test_shrinkage_and_retention_are_complementary():
    ctx = polycost.effective_context("gpt-4o", ["en", "hi"], source="sample")
    for m in ctx.values():
        assert m["shrinkage_pct"] == pytest.approx((1 - m["context_retention"]) * 100)


# --- serialisation --------------------------------------------------------


@needs_tiktoken
def test_to_dict_is_json_serialisable(result):
    payload = json.dumps(result.to_dict())
    assert json.loads(payload)["baseline"] == "en"


@needs_tiktoken
def test_to_csv_has_one_row_per_result(result):
    lines = result.to_csv().strip().splitlines()
    assert len(lines) == len(result.rows) + 1  # + header
    assert lines[0].startswith("model,language")


@needs_tiktoken
def test_str_renders_the_report(result):
    assert str(result) == result.report()


# --- regressions from the 0.1.3 review ------------------------------------

TWO = [{"en": "Add to cart", "ta": "கூடையில் சேர்"}, {"en": "Pay now", "ta": "இப்போது செலுத்து"}]


@pytest.fixture
def two():
    return polycost.from_texts(TWO)


@needs_tiktoken
def test_a_spec_with_your_price_works_directly(two):
    spec = polycost.get_model("gpt-4o").with_price(100, 200)
    row = polycost.audit(["en", "ta"], [spec], corpus=two).get("gpt-4o", "en")
    assert row.cost_in_per_1k_segments == pytest.approx(row.tokens_per_segment * 0.1)
    assert polycost.get_model("gpt-4o").price_in == 2.50  # the registry is untouched


@needs_tiktoken
def test_cheapest_and_fairest_are_different_questions(two):
    result = polycost.audit(["en", "ta"], ["gpt-5.6-sol", "gpt-3.5-turbo"], corpus=two)
    assert result.best_model_for("ta").model == "gpt-5.6-sol"
    assert result.cheapest_model_for("ta").model == "gpt-3.5-turbo"


@needs_tiktoken
def test_control_tokens_in_text_are_just_text():
    corpus = polycost.from_texts([{"en": "stop at <|endoftext|> please", "ta": "நிறுத்து"}])
    assert polycost.audit(["en", "ta"], ["gpt-4o"], corpus=corpus).rows


@needs_tiktoken
def test_a_failing_backend_does_not_lose_the_others(two, monkeypatch):
    def down(self, *args):
        raise polycost.OllamaError("server is down")

    monkeypatch.setattr(polycost.OllamaClient, "context_window", lambda self, m: 4096)
    monkeypatch.setattr(polycost.OllamaClient, "_prompt_tokens", down)
    result = polycost.audit(["en", "ta"], ["gpt-4o", "ollama/x"], corpus=two)
    assert result.models == ["gpt-4o"]
    assert any("server is down" in w for w in result.warnings)


def test_typos_fail_before_anything_is_measured(two, monkeypatch):
    def fail(spec):
        raise AssertionError("measured too early")

    monkeypatch.setattr(sys.modules["polycost.audit"], "get_counter", fail)
    with pytest.raises(KeyError, match="gpt-9000"):
        polycost.audit(["en", "ta"], ["gpt-4o", "gpt-9000"], corpus=two)


@needs_tiktoken
def test_duplicates_are_measured_once(two):
    result = polycost.audit(["en", "ta", "ta"], ["gpt-4o", "gpt-4o"], corpus=two)
    assert len(result.rows) == 2


def test_an_empty_corpus_is_not_replaced():
    from polycost.corpus import ParallelCorpus

    with pytest.raises(ValueError, match="no segments"):
        polycost.audit(["en"], ["gpt-4o"], corpus=ParallelCorpus([], source="mine"))


@pytest.mark.parametrize("bad", [{"languages": "en", "models": ["gpt-4o"]},
                                 {"languages": ["en"], "models": "gpt-4o"}])
def test_a_bare_string_is_not_a_list(bad):
    with pytest.raises(TypeError, match="must be a list"):
        polycost.audit(**bad)


def test_margin_matches_a_hand_calculation():
    from polycost.audit import _margin

    # ratio 2.0, residuals +1 -1 +1 -1, variance 4/3, mean 2
    assert _margin([5, 3, 5, 3], [2, 2, 2, 2]) == pytest.approx(1.96 * (4 / 3 / 4) ** 0.5 / 2)
    assert _margin([5], [2]) is None


@needs_tiktoken
def test_findings_never_say_x_more(two):
    report = polycost.audit(["en", "ta"], ["gpt-4o"], corpus=two).report()
    assert "as many tokens as English" in report
    assert "x more than" not in report


@pytest.mark.parametrize("price", [float("nan"), float("inf"), -1.0])
def test_impossible_prices_are_rejected(price):
    with pytest.raises(ValueError, match="price_in"):
        ModelSpec("m", "t", 1000, price_in=price)


@needs_tiktoken
def test_results_answer_to_the_code_you_used():
    result = polycost.audit(["EN", "pt-BR"], ["gpt-4o"], source="udhr", limit=5)
    assert result.get("gpt-4o", "pt-BR").language == "pt"
    ctx = polycost.effective_context("gpt-4o", ["en", "pt-BR"], source="udhr", limit=5)
    assert set(ctx) == {"en", "pt-BR"}


@needs_tiktoken
def test_claude_estimates_are_corrected_per_language():
    """Uncorrected, Tamil on Claude looked less than half as expensive as it is."""
    result = polycost.audit(["en", "ta"], ["claude-opus-5.6", "gpt-4o"], source="udhr")
    plain = result.get("gpt-4o", "ta").tokens_per_segment
    claude = result.get("claude-opus-5.6", "ta").tokens_per_segment
    assert claude > 2 * plain
    assert result.get("claude-opus-5.6", "ta").exact_tokenization is False
    assert any("corrected by ratios" in w for w in result.warnings)


@needs_tiktoken
def test_an_unmeasured_language_is_called_out():
    corpus = polycost.from_texts([{"en": "Hello there", "or": "ନମସ୍କାର"}])
    result = polycost.audit(["en", "or"], ["claude-opus-5.6"], corpus=corpus)
    assert any("No ratio was measured for or" in w for w in result.warnings)
