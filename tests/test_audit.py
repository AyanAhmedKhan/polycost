"""End-to-end behaviour: the public API, its guardrails and its output."""

from __future__ import annotations

import json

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
