"""DeepInfra backend. No network: the request method is replaced."""

from __future__ import annotations

import threading

import pytest

import polycost
from polycost import deepinfra
from polycost.deepinfra import (
    DeepInfraAuthError,
    DeepInfraBudgetExceeded,
    DeepInfraClient,
    DeepInfraCounter,
    DeepInfraError,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

CATALOG = {
    "data": [
        {"id": "Qwen/Qwen3.5-9B", "metadata": {
            "context_length": 262144, "pricing": {"input_tokens": 0.1, "output_tokens": 0.15}}},
        {"id": "openai/gpt-oss-20b", "metadata": {
            "context_length": 131072,
            "pricing": {"input_tokens": 0.030000000000000002, "output_tokens": 0.14}}},
        {"id": "some/tts", "metadata": {
            "context_length": None, "pricing": {"input_characters": 1.0}}},
    ]
}


class Stub(DeepInfraClient):
    """One token per character, one cent per request."""

    def __init__(self, **kwargs):
        super().__init__(api_key="stub", **kwargs)
        self.prompts = []
        self._log = threading.Lock()

    def _request(self, path, payload=None):
        if path == "/models":
            return CATALOG
        with self._log:
            self.prompts.append(payload["prompt"])
        assert payload["max_tokens"] == 1
        return {"usage": {"prompt_tokens": len(payload["prompt"]), "estimated_cost": 0.01}}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    yield
    deepinfra.set_default_client(None)


def test_catalog_keeps_only_priced_text_models():
    catalog = Stub().catalog()
    assert set(catalog) == {"Qwen/Qwen3.5-9B", "openai/gpt-oss-20b"}
    assert catalog["openai/gpt-oss-20b"].price_in == 0.03


def test_segments_are_counted_separately_and_once_each():
    client = Stub()
    counter = DeepInfraCounter(client, "m")
    assert counter.count_each(["aa", "bbb", "aa", ""]) == [2, 3, 2, 0]
    # One probe for fixed overhead; then never joined, repeated or empty.
    assert client.prompts[0] == "a"
    assert sorted(client.prompts[1:]) == ["aa", "bbb"]


def test_spending_stops_at_the_limit():
    client = Stub(max_spend=0.05)
    with pytest.raises(DeepInfraBudgetExceeded, match=r"limit \$0\.05"):
        DeepInfraCounter(client, "m", workers=1).count_total([str(i) for i in range(100)])
    assert client.spent == pytest.approx(0.05)


def test_no_key_is_a_clear_error_but_the_catalog_needs_none():
    with pytest.raises(DeepInfraAuthError, match="DEEPINFRA_API_KEY"):
        DeepInfraClient().count_tokens("m", "hi")


def test_unknown_models_get_suggestions():
    with pytest.raises(DeepInfraError, match=r"Qwen/Qwen3\.5-9B"):
        Stub().model("qwen3.5")


def test_the_key_is_not_in_the_repr():
    assert "stub" not in repr(Stub())


def test_audit_accepts_a_deepinfra_name_directly():
    deepinfra.set_default_client(Stub(max_spend=None))
    corpus = polycost.from_texts([{"en": "aaaa", "ta": "aaaaaaaa"}, {"en": "aa", "ta": "aaaa"}])
    result = polycost.audit(["en", "ta"], ["deepinfra/qwen/qwen3.5-9b"], corpus=corpus)
    row = result.get("deepinfra/Qwen/Qwen3.5-9B", "ta")
    assert row.token_multiplier == 2.0
    assert row.exact_tokenization is True
    assert row.multiplier_margin == pytest.approx(0.0)
    assert row.cost_in_per_1k_segments == pytest.approx(6 * 1000 * 0.1 / 1e6)


def test_running_out_of_budget_skips_that_model_only():
    pytest.importorskip("tiktoken")
    deepinfra.set_default_client(Stub(max_spend=0.0))
    result = polycost.audit(
        ["en", "ta"], ["gpt-4o", "deepinfra/Qwen/Qwen3.5-9B"], source="udhr", limit=5
    )
    assert result.models == ["gpt-4o"]
    assert any("skipped deepinfra/Qwen" in w for w in result.warnings)


@pytest.mark.parametrize("limit", [float("nan"), -1.0])
def test_a_meaningless_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="max_spend"):
        DeepInfraClient(max_spend=limit)


@pytest.mark.parametrize("call", [
    lambda c: polycost.audit(["en", "hi"], ["deepinfra/Qwen/Qwen3.5-9B"], corpus=c),
    lambda c: polycost.effective_context(
        "deepinfra/Qwen/Qwen3.5-9B", ["en", "ta"], corpus=c, reserve_tokens=10**9),
])
def test_mistakes_cost_nothing(call):
    client = Stub()
    deepinfra.set_default_client(client)
    with pytest.raises((ValueError, polycost.CorpusUnavailable)):
        call(polycost.from_texts([{"en": "aa", "ta": "bb"}]))
    assert client.prompts == []


def test_the_wrapping_around_closed_models_is_removed():
    """Claude via DeepInfra reports nine tokens for a one-token prompt."""

    class Wrapped(Stub):
        def _request(self, path, payload=None):
            answer = super()._request(path, payload)
            answer["usage"]["prompt_tokens"] += 8
            return answer

    assert DeepInfraCounter(Wrapped(), "anthropic/x").count_each(["a", "hello", ""]) == [1, 5, 0]
