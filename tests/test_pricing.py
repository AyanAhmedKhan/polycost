"""The built-in model table: consistency, and tokenizers that really apply."""

from __future__ import annotations

import pytest

import polycost
from polycost.pricing import _MODELS

HOSTED = [
    "gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna",
    "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
    "claude-fable-5.2", "claude-opus-5.6", "claude-sonnet-5.6", "claude-haiku-5.5",
]


@pytest.mark.parametrize("name", HOSTED)
def test_current_hosted_models_are_priced(name):
    spec = polycost.get_model(name)
    assert spec.name == name
    assert 0 < spec.price_in < spec.price_out
    assert spec.context_window >= 1_000_000


@pytest.mark.parametrize("name", HOSTED)
def test_counts_are_either_exact_or_declared_as_proxied(name):
    spec = _MODELS[name]
    if spec.has_local_tokenizer:
        assert spec.proxy_for_tokenization is None
    else:
        assert polycost.get_model(spec.proxy_for_tokenization).has_local_tokenizer


@pytest.mark.parametrize("name", [n for n in HOSTED if _MODELS[n].tokenizer_kind == "tiktoken"])
def test_exact_openai_encodings_match_tiktoken(name):
    """Only claim exact counts where tiktoken itself names the encoding."""
    tiktoken = pytest.importorskip("tiktoken")
    assert tiktoken.encoding_name_for_model(name) == _MODELS[name].tokenizer_id


@pytest.mark.parametrize(("typo", "hint"), [
    ("gpt-5.6", "gpt-5.6-sol"), ("gpt4o", "gpt-4o"), ("Qwen/Qwen3.5-9B", "deepinfra/Qwen/Qwen3.5-9B"),
])
def test_model_typos_get_a_suggestion(typo, hint):
    with pytest.raises(KeyError) as info:
        polycost.get_model(typo)
    assert hint in info.value.args[0]
