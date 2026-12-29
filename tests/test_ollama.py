"""Ollama backend.

No network here.  A stub client stands in for the server so the calibration
and batching arithmetic can be checked exactly -- which matters, because those
two corrections are the whole reason ``prompt_eval_count`` is usable as a
tokenizer at all.
"""

from __future__ import annotations

import pytest

import polycost
from polycost.corpus import ParallelCorpus
from polycost.ollama import (
    BATCH_SEPARATOR,
    DEFAULT_CONTEXT_WINDOW,
    OllamaAuthError,
    OllamaClient,
    OllamaCounter,
    register_cloud_models,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

#: Fixed per-request cost the stub reports, standing in for a BOS marker.
BOS = 7


class StubClient(OllamaClient):
    """Counts one token per character, plus a constant BOS overhead.

    Because the overhead and separator are both constant, correct calibration
    and batching must recover exact character counts.
    """

    def __init__(self) -> None:
        super().__init__(base_url="http://localhost:11434")
        self.calls: list[str] = []

    def _prompt_tokens(self, model: str, prompt: str) -> int:
        self.calls.append(prompt)
        return BOS + len(prompt)


@pytest.fixture
def client() -> StubClient:
    return StubClient()


# --- calibration ----------------------------------------------------------


def test_calibration_removes_fixed_overhead(client):
    counter = OllamaCounter(client, "stub")
    assert counter("hello") == 5  # not 5 + BOS


def test_separator_cost_is_measured(client):
    counter = OllamaCounter(client, "stub")
    assert counter._calibrate() == (BOS, len(BATCH_SEPARATOR))


def test_calibration_happens_once(client):
    counter = OllamaCounter(client, "stub")
    counter("a")
    counter("b")
    counter("c")
    # 2 calibration probes + 3 measurements, calibrated once
    assert client.calls == ["a", "a" + BATCH_SEPARATOR + "a", "a", "b", "c"]


def test_repeated_text_is_cached(client):
    counter = OllamaCounter(client, "stub")
    counter("same")
    before = len(client.calls)
    counter("same")
    assert len(client.calls) == before


# --- batching -------------------------------------------------------------


def test_batching_is_exact_for_a_character_tokenizer(client):
    """The correction must recover the true total, not merely approximate it."""
    texts = ["alpha", "beta", "gamma delta", "e"]
    counter = OllamaCounter(client, "stub", batch=True)
    assert counter.count_total(texts) == sum(len(t) for t in texts)


def test_batched_and_unbatched_agree(client):
    texts = ["one", "two", "three", "four", "five"]
    batched = OllamaCounter(client, "stub", batch=True).count_total(texts)
    unbatched = OllamaCounter(StubClient(), "stub", batch=False).count_total(texts)
    assert batched == unbatched


def test_batching_collapses_request_count(client):
    texts = [f"segment {i}" for i in range(100)]
    counter = OllamaCounter(client, "stub", batch=True, batch_size=50)
    counter.count_total(texts)
    probes = [c for c in client.calls if c.startswith("segment")]
    assert len(probes) == 2  # 100 segments -> 2 requests, not 100


def test_batch_size_is_respected(client):
    texts = [f"s{i}" for i in range(10)]
    counter = OllamaCounter(client, "stub", batch=True, batch_size=3)
    counter.count_total(texts)
    probes = [c for c in client.calls if c.startswith("s")]
    assert len(probes) == 4  # ceil(10 / 3)


def test_empty_input_costs_nothing(client):
    assert OllamaCounter(client, "stub").count_total([]) == 0
    assert client.calls == []


def test_count_total_never_returns_negative():
    counter = OllamaCounter(StubClient(), "stub", batch=True)
    assert counter.count_total([""]) >= 0


# --- credentials ----------------------------------------------------------


def test_cloud_without_key_is_a_clear_auth_error(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    client = OllamaClient(base_url="https://ollama.com", api_key=None)
    with pytest.raises(OllamaAuthError, match="settings/keys"):
        client._request("/api/generate", {"model": "x", "prompt": "y"})


def test_local_server_needs_no_key(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    assert OllamaClient(base_url="http://localhost:11434").is_cloud is False


def test_api_key_read_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "test-key-123")
    assert OllamaClient().api_key == "test-key-123"


def test_explicit_key_beats_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "from-env")
    assert OllamaClient(api_key="explicit").api_key == "explicit"


# --- registration + end to end -------------------------------------------


def test_register_cloud_models_creates_usable_specs(monkeypatch):
    monkeypatch.setattr(OllamaClient, "list_models", lambda self: ["kimi-k3"])
    monkeypatch.setattr(OllamaClient, "context_window", lambda self, m: 262144)

    names = register_cloud_models(api_key="stub")
    assert names == ["ollama/kimi-k3"]

    spec = polycost.get_model("ollama/kimi-k3")
    assert spec.tokenizer_kind == "ollama"
    assert spec.tokenizer_id == "kimi-k3"
    assert spec.context_window == 262144
    # Ollama Cloud publishes no machine-readable prices; we must not invent any.
    assert spec.price_in is None


def test_missing_context_length_falls_back(monkeypatch):
    monkeypatch.setattr(OllamaClient, "context_window", lambda self, m: None)
    register_cloud_models(["mystery-model"], api_key="stub")
    assert polycost.get_model("ollama/mystery-model").context_window == DEFAULT_CONTEXT_WINDOW


def test_audit_runs_through_the_ollama_backend(monkeypatch):
    """The real payoff: an Ollama model behaves like any other in audit()."""
    monkeypatch.setattr(OllamaClient, "context_window", lambda self, m: 32768)
    register_cloud_models(["gpt-oss:20b"], api_key="stub")
    polycost.set_default_client(StubClient())

    corpus = ParallelCorpus(
        segments=[{"en": "aaaa", "hi": "aaaaaaaaaaaa"}], source="synthetic"
    )
    result = polycost.audit(["en", "hi"], ["ollama/gpt-oss:20b"], corpus=corpus)

    row = result.get("ollama/gpt-oss:20b", "hi")
    assert row.token_multiplier == pytest.approx(3.0)
    assert row.exact_tokenization is True
    assert row.cost_in_per_1k_segments is None  # unpriced, shown as "--"
    polycost.set_default_client(None)


def test_cloud_key_from_the_environment_is_not_sent_elsewhere(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "cloud-secret")
    for url in ("http://192.168.1.20:11434", "http://[::1]:11434", "https://ollama.com.evil.test"):
        client = OllamaClient(base_url=url)
        assert client.is_cloud is False
        assert client.api_key is None


def test_registering_a_local_server_keeps_text_on_it(monkeypatch):
    """The audit used to send the corpus to ollama.com regardless."""
    from polycost import ollama

    monkeypatch.setattr(OllamaClient, "context_window", lambda self, m: 4096)
    register_cloud_models(["local-model"], base_url="http://localhost:11434")
    assert ollama._clients.for_model("local-model").base_url == "http://localhost:11434"
    polycost.set_default_client(None)


def test_prompts_are_never_silently_truncated(monkeypatch):
    sent = {}
    monkeypatch.setattr(
        OllamaClient, "_request",
        lambda self, path, payload=None: sent.update(payload) or {"prompt_eval_count": 3},
    )
    OllamaClient(base_url="http://localhost:11434")._prompt_tokens("m", "hi")
    assert sent["truncate"] is False
    assert sent["options"]["num_predict"] == 1  # zero is dropped by the server


def test_oversized_batches_are_split():
    from polycost.ollama import OllamaError

    class Small(StubClient):
        def _prompt_tokens(self, model, prompt):
            if len(prompt) > 40:
                raise OllamaError("the input length exceeds the context length")
            return super()._prompt_tokens(model, prompt)

    texts = [f"segment number {i}" for i in range(9)]
    assert OllamaCounter(Small(), "m").count_total(texts) == sum(map(len, texts))
