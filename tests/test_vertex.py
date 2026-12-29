"""Vertex AI backend.

No network and no real credentials. The point of these tests is that polycost
never touches the service-account key itself -- google-auth owns it -- and that
the failure modes a first-time user actually hits (wrong role, wrong region,
missing library) produce messages that say what to fix.
"""

from __future__ import annotations

import urllib.error

import pytest

import polycost
from polycost.corpus import ParallelCorpus
from polycost.vertex import (
    DEFAULT_CONTEXT_WINDOW,
    KNOWN_CONTEXT_WINDOWS,
    VertexAuthError,
    VertexClient,
    VertexCounter,
    VertexError,
    register_vertex_models,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

ENVELOPE = 3


class FakeCredentials:
    """Stands in for a google-auth credentials object."""

    def __init__(self, valid: bool = True) -> None:
        self.valid = valid
        self.token = "fake-access-token"
        self.refreshed = 0

    def refresh(self, request):
        self.refreshed += 1
        self.valid = True
        self.token = "refreshed-token"


def make_client(**kwargs) -> VertexClient:
    client = VertexClient(project="test-project", credentials=FakeCredentials(), **kwargs)
    client._auth_request = object()  # skip google-auth transport construction
    return client


class StubClient(VertexClient):
    """One token per character, plus a constant envelope cost."""

    def __init__(self) -> None:
        super().__init__(project="p", credentials=FakeCredentials())
        self._auth_request = object()
        self.counted: list[str] = []

    def count_tokens(self, model: str, text: str) -> int:
        self.counted.append(text)
        return ENVELOPE + len(text)


# --- the credential boundary ---------------------------------------------


def test_polycost_never_reads_the_key_file(monkeypatch, tmp_path):
    """The private key must reach google-auth and nothing else.

    Guarded by making any open() of the key file fail: if polycost tried to
    read it, this test would error rather than pass.
    """
    key_file = tmp_path / "service-account.json"
    key_file.write_text('{"type": "service_account"}', encoding="utf-8")

    real_open = open

    def guarded_open(path, *a, **kw):
        if str(path) == str(key_file):
            raise AssertionError("polycost must not open the service-account file")
        return real_open(path, *a, **kw)

    monkeypatch.setattr("builtins.open", guarded_open)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(key_file))

    client = make_client()
    assert client.project == "test-project"
    assert client._access_token() == "fake-access-token"


def test_token_is_refreshed_when_expired():
    creds = FakeCredentials(valid=False)
    client = VertexClient(project="p", credentials=creds)
    client._auth_request = object()
    assert client._access_token() == "refreshed-token"
    assert creds.refreshed == 1


def test_valid_token_is_not_refreshed():
    creds = FakeCredentials(valid=True)
    client = VertexClient(project="p", credentials=creds)
    client._auth_request = object()
    client._access_token()
    assert creds.refreshed == 0


def test_missing_google_auth_names_the_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *a, **kw):
        if name.startswith("google.auth"):
            raise ImportError("no google.auth")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(VertexAuthError, match=r"polycost\[vertex\]"):
        VertexClient()._ensure_credentials()


# --- endpoint construction ------------------------------------------------


def test_endpoint_matches_the_documented_vertex_shape():
    client = make_client(location="europe-west4")
    url = client._endpoint("gemini-2.5-flash")
    assert url == (
        "https://europe-west4-aiplatform.googleapis.com/v1"
        "/projects/test-project/locations/europe-west4"
        "/publishers/google/models/gemini-2.5-flash:countTokens"
    )


def test_host_template_is_overridable():
    """So a change in Google's host format is a config fix, not a code fix."""
    client = make_client(api_host_template="https://proxy.internal/{location}")
    assert client._endpoint("m").startswith("https://proxy.internal/us-central1/v1/")


# --- error messages a first-time user will hit ---------------------------


def _raise_http(code: str | int):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, int(code), "err", {}, None)

    return fake_urlopen


def test_403_points_at_the_missing_role(monkeypatch):
    monkeypatch.setattr("polycost._http.open_url", _raise_http(403))
    with pytest.raises(VertexAuthError, match=r"roles/aiplatform\.user"):
        make_client().count_tokens("gemini-2.5-flash", "hi")


def test_404_points_at_the_region(monkeypatch):
    """Not every model is served in every region -- the most confusing 404."""
    monkeypatch.setattr("polycost._http.open_url", _raise_http(404))
    with pytest.raises(VertexError, match=r"[Nn]ot every"):
        make_client().count_tokens("gemini-2.5-flash", "hi")


def test_bearer_token_is_sent(monkeypatch):
    seen = {}

    class FakeResponse:
        def read(self):
            return b'{"totalTokens": 11}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen.update(dict(req.header_items()))
        return FakeResponse()

    monkeypatch.setattr("polycost._http.open_url", fake_urlopen)
    n = make_client().count_tokens("gemini-2.5-flash", "hi")
    assert n == 11
    assert seen["Authorization"] == "Bearer fake-access-token"


def test_request_body_shape(monkeypatch):
    import json as _json

    seen = {}

    class FakeResponse:
        def read(self):
            return b'{"totalTokens": 5}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["body"] = req.data
        return FakeResponse()

    monkeypatch.setattr("polycost._http.open_url", fake_urlopen)
    make_client().count_tokens("gemini-2.5-flash", "hello")
    assert _json.loads(seen["body"]) == {
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}]
    }


# --- counting -------------------------------------------------------------


def test_envelope_is_calibrated_away():
    assert VertexCounter(StubClient(), "gemini-2.5-flash")("hello") == 5


def test_batching_is_exact():
    client = StubClient()
    texts = ["alpha", "beta", "gamma delta"]
    assert VertexCounter(client, "m", batch=True).count_total(texts) == sum(
        len(t) for t in texts
    )


def test_batching_collapses_request_count():
    client = StubClient()
    VertexCounter(client, "m", batch=True, batch_size=50).count_total(
        [f"segment {i}" for i in range(100)]
    )
    assert len([t for t in client.counted if t.startswith("segment")]) == 2


# --- registration + end to end -------------------------------------------


def test_known_context_window_is_used():
    register_vertex_models(
        ["gemini-2.5-flash"], project="p", credentials=FakeCredentials()
    )
    spec = polycost.get_model("vertex/gemini-2.5-flash")
    assert spec.context_window == KNOWN_CONTEXT_WINDOWS["gemini-2.5-flash"]
    assert spec.tokenizer_kind == "vertex"
    assert spec.price_in is None  # region-dependent tiers; never invented


def test_explicit_override_beats_the_table():
    register_vertex_models(
        ["gemini-2.5-flash"],
        project="p",
        credentials=FakeCredentials(),
        context_windows={"gemini-2.5-flash": 999},
    )
    assert polycost.get_model("vertex/gemini-2.5-flash").context_window == 999


def test_unknown_model_falls_back():
    register_vertex_models(["some-new-model"], project="p", credentials=FakeCredentials())
    assert polycost.get_model("vertex/some-new-model").context_window == DEFAULT_CONTEXT_WINDOW


def test_audit_runs_through_the_vertex_backend():
    from polycost import vertex

    register_vertex_models(["gemini-2.5-flash"], project="p", credentials=FakeCredentials())
    vertex.set_default_client(StubClient())

    corpus = ParallelCorpus(
        segments=[{"en": "aaaa", "ta": "aaaaaaaaaaaa"}], source="synthetic"
    )
    result = polycost.audit(["en", "ta"], ["vertex/gemini-2.5-flash"], corpus=corpus)

    row = result.get("vertex/gemini-2.5-flash", "ta")
    assert row.token_multiplier == pytest.approx(3.0)
    assert row.exact_tokenization is True
    vertex.set_default_client(None)


def test_expired_token_refreshes_the_same_identity_once(monkeypatch):
    """It used to discard the caller's credentials and fall back to ambient ones."""
    creds, sent = FakeCredentials(), []

    def always_401(req, timeout=None):
        sent.append(req.get_header("Authorization"))
        raise urllib.error.HTTPError(req.full_url, 401, "expired", {}, None)

    monkeypatch.setattr("polycost._http.open_url", always_401)
    client = VertexClient(project="p", credentials=creds)
    client._auth_request = object()
    with pytest.raises(VertexAuthError):
        client.count_tokens("m", "hi")
    assert sent == ["Bearer fake-access-token", "Bearer refreshed-token"]
    assert client._credentials is creds


def test_global_endpoint_has_no_region_prefix():
    assert make_client(location="global")._endpoint("m").startswith(
        "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/"
    )


def test_each_registration_keeps_its_own_project():
    from polycost import vertex

    register_vertex_models(["model-one"], project="first", credentials=FakeCredentials())
    register_vertex_models(["model-two"], project="second", credentials=FakeCredentials())
    assert vertex._clients.for_model("model-one")._project == "first"
    assert vertex._clients.for_model("model-two")._project == "second"
    vertex.set_default_client(None)


def test_the_chosen_project_and_region_reach_the_request(monkeypatch):
    """Naming a vertex/ model used to replace the configured client with a new one."""
    from polycost import vertex

    urls = []

    def capture(self, url, payload):
        urls.append(url)
        return {"totalTokens": 5}

    monkeypatch.setattr(VertexClient, "_post", capture)
    client = VertexClient(project="mine", location="europe-west4", credentials=FakeCredentials())
    client._auth_request = object()
    vertex.set_default_client(client)
    corpus = ParallelCorpus(segments=[{"en": "aaaa", "ta": "bbbb"}], source="synthetic")
    polycost.audit(["en", "ta"], ["vertex/some-fresh-model"], corpus=corpus)
    vertex.set_default_client(None)
    assert urls and all("europe-west4" in u and "/projects/mine/" in u for u in urls)
