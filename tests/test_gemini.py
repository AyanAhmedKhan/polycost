"""Gemini backend.

No network. A stub replaces the HTTP layer so the request shape, credential
handling and calibration arithmetic can all be asserted directly.
"""

from __future__ import annotations

import pytest

import polycost
from polycost.corpus import ParallelCorpus
from polycost.counters import BATCH_SEPARATOR
from polycost.gemini import (
    GeminiAuthError,
    GeminiClient,
    GeminiCounter,
    register_gemini_models,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

#: Fixed cost of the Content envelope countTokens wraps text in.
ENVELOPE = 4


class StubClient(GeminiClient):
    """One token per character, plus a constant envelope cost."""

    def __init__(self) -> None:
        super().__init__(api_key="stub-key")
        self.counted: list[str] = []

    def count_tokens(self, model: str, text: str) -> int:
        self.counted.append(text)
        return ENVELOPE + len(text)


@pytest.fixture
def client() -> StubClient:
    return StubClient()


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch):
    """Never let a real developer key leak into these tests."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


# --- credentials ----------------------------------------------------------


def test_missing_key_points_at_ai_studio():
    with pytest.raises(GeminiAuthError, match=r"aistudio\.google\.com/apikey"):
        GeminiClient(api_key=None)._request("/models")


def test_key_is_read_from_gemini_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-gemini-var")
    assert GeminiClient().api_key == "from-gemini-var"


def test_google_api_key_is_a_fallback(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "from-google-var")
    assert GeminiClient().api_key == "from-google-var"


def test_gemini_key_wins_over_google_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini")
    assert GeminiClient().api_key == "gemini"


def test_key_travels_in_a_header_never_in_the_url(monkeypatch):
    """Query strings leak into proxy logs and shell history; headers do not."""
    seen = {}

    class FakeResponse:
        def read(self):
            return b'{"totalTokens": 1}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["headers"] = dict(req.header_items())
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    GeminiClient(api_key="super-secret").count_tokens("gemini-2.5-flash", "hi")

    assert "super-secret" not in seen["url"]
    assert "key=" not in seen["url"]
    # header_items() title-cases names
    assert seen["headers"]["X-goog-api-key"] == "super-secret"


def test_rejected_credentials_explain_the_service_account_trap(monkeypatch):
    """A GCP service-account JSON is the most likely wrong credential here."""
    import urllib.error

    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(GeminiAuthError, match="service-account JSON"):
        GeminiClient(api_key="wrong").count_tokens("gemini-2.5-flash", "hi")


def test_has_credentials_does_not_expose_the_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    polycost.gemini.set_default_client(None)
    assert polycost.gemini.has_credentials() is True
    polycost.gemini.set_default_client(None)


# --- request shape --------------------------------------------------------


def test_count_tokens_sends_the_documented_body(monkeypatch):
    seen = {}

    class FakeResponse:
        def read(self):
            return b'{"totalTokens": 42}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = req.data
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    n = GeminiClient(api_key="k").count_tokens("gemini-2.5-flash", "hello")

    assert n == 42
    assert seen["url"].endswith("/models/gemini-2.5-flash:countTokens")
    import json as _json

    assert _json.loads(seen["body"]) == {"contents": [{"parts": [{"text": "hello"}]}]}


# --- calibration and batching --------------------------------------------


def test_envelope_cost_is_calibrated_away(client):
    assert GeminiCounter(client, "gemini-2.5-flash")("hello") == 5


def test_batching_is_exact(client):
    texts = ["alpha", "beta", "gamma delta"]
    counter = GeminiCounter(client, "gemini-2.5-flash", batch=True)
    assert counter.count_total(texts) == sum(len(t) for t in texts)


def test_batching_collapses_request_count(client):
    texts = [f"segment {i}" for i in range(100)]
    GeminiCounter(client, "m", batch=True, batch_size=50).count_total(texts)
    real = [t for t in client.counted if t not in ("", BATCH_SEPARATOR)]
    assert len(real) == 2


def test_batched_matches_unbatched(client):
    texts = ["one", "two", "three"]
    batched = GeminiCounter(client, "m", batch=True).count_total(texts)
    unbatched = GeminiCounter(StubClient(), "m", batch=False).count_total(texts)
    assert batched == unbatched


# --- registration + end to end -------------------------------------------


def test_context_window_comes_from_the_api(monkeypatch):
    monkeypatch.setattr(
        GeminiClient,
        "list_models",
        lambda self, only_counting=True: [
            {"name": "gemini-2.5-flash", "input_token_limit": 1_048_576, "display_name": "F"}
        ],
    )
    names = register_gemini_models(api_key="stub")
    assert names == ["gemini/gemini-2.5-flash"]

    spec = polycost.get_model("gemini/gemini-2.5-flash")
    assert spec.context_window == 1_048_576  # authoritative, not transcribed
    assert spec.tokenizer_kind == "gemini"
    assert spec.price_in is None  # tiered pricing; we do not invent a number


def test_unknown_model_still_registers_with_a_fallback(monkeypatch):
    from polycost.gemini import DEFAULT_CONTEXT_WINDOW

    monkeypatch.setattr(GeminiClient, "list_models", lambda self, only_counting=True: [])
    register_gemini_models(["gemini-experimental"], api_key="stub")
    spec = polycost.get_model("gemini/gemini-experimental")
    assert spec.context_window == DEFAULT_CONTEXT_WINDOW


def test_audit_runs_through_the_gemini_backend(monkeypatch):
    stub = StubClient()
    polycost.gemini.set_default_client(stub)
    monkeypatch.setattr(
        GeminiClient,
        "list_models",
        lambda self, only_counting=True: [
            {"name": "gemini-2.5-flash", "input_token_limit": 1_048_576, "display_name": "F"}
        ],
    )
    register_gemini_models(["gemini-2.5-flash"], api_key="stub")

    corpus = ParallelCorpus(
        segments=[{"en": "aaaa", "ta": "aaaaaaaaaaaa"}], source="synthetic"
    )
    result = polycost.audit(["en", "ta"], ["gemini/gemini-2.5-flash"], corpus=corpus)

    row = result.get("gemini/gemini-2.5-flash", "ta")
    assert row.token_multiplier == pytest.approx(3.0)
    # countTokens is the model's real tokenizer, so this is not a proxy.
    assert row.exact_tokenization is True
    polycost.gemini.set_default_client(None)
