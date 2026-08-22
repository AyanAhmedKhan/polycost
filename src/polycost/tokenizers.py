"""Tokenizer loading and token counting.

Two backends, both optional dependencies:

* ``tiktoken`` for OpenAI-family encodings (exact).
* ``transformers`` for open-weight models pulled from the Hugging Face Hub
  (exact, but some repos are gated and need ``huggingface-cli login``).

Loaders are cached, because loading a tokenizer costs far more than counting
with it and an audit counts the same corpus many times over.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from .pricing import ModelSpec, get_model


class TokenizerUnavailable(RuntimeError):
    """A tokenizer could not be loaded.

    Carries an actionable reason: a missing extra, a gated repo, or no network.
    """


@cache
def _load_tiktoken(encoding: str) -> Callable[[str], int]:
    try:
        import tiktoken
    except ImportError as exc:
        raise TokenizerUnavailable(
            "tiktoken is required for OpenAI models. Install: pip install 'polycost[openai]'"
        ) from exc
    enc = tiktoken.get_encoding(encoding)
    return lambda text: len(enc.encode(text))


@cache
def _load_hf(repo_id: str) -> Callable[[str], int]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise TokenizerUnavailable(
            "transformers is required for open-weight models. "
            "Install: pip install 'polycost[hf]'"
        ) from exc
    try:
        tok = AutoTokenizer.from_pretrained(repo_id)
    except Exception as exc:  # gated repo, offline, or bad id
        raise TokenizerUnavailable(
            f"could not load tokenizer {repo_id!r}: {exc}. "
            "Gated repos (Llama, Gemma) need `huggingface-cli login` and access approval."
        ) from exc
    # add_special_tokens=False keeps counts comparable across tokenizer families,
    # which differ in how many BOS/EOS markers they attach.
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def get_counter(model: str | ModelSpec) -> tuple[Callable[[str], int], bool]:
    """Return ``(count_fn, is_exact)`` for a model.

    ``is_exact`` is False when the provider publishes no tokenizer and we fell
    back to the proxy declared on the :class:`~polycost.pricing.ModelSpec`.
    Callers must surface that distinction rather than silently reporting proxy
    counts as measurements.
    """
    spec = get_model(model) if isinstance(model, str) else model

    if spec.has_local_tokenizer:
        return _counter_for(spec), True

    if spec.proxy_for_tokenization is None:
        raise TokenizerUnavailable(
            f"{spec.name} has no local tokenizer and no proxy is configured."
        )
    proxy = get_model(spec.proxy_for_tokenization)
    return _counter_for(proxy), False


def _counter_for(spec: ModelSpec) -> Callable[[str], int]:
    if spec.tokenizer_kind == "tiktoken":
        return _load_tiktoken(spec.tokenizer_id or "o200k_base")
    if spec.tokenizer_kind == "hf":
        assert spec.tokenizer_id is not None
        return _load_hf(spec.tokenizer_id)
    if spec.tokenizer_kind == "ollama":
        assert spec.tokenizer_id is not None
        return _load_ollama(spec.tokenizer_id)
    if spec.tokenizer_kind == "gemini":
        assert spec.tokenizer_id is not None
        return _load_gemini(spec.tokenizer_id)
    if spec.tokenizer_kind == "vertex":
        assert spec.tokenizer_id is not None
        return _load_vertex(spec.tokenizer_id)
    raise TokenizerUnavailable(f"no tokenizer backend for {spec.name!r}")


def _load_ollama(model_id: str):
    """Counter backed by an Ollama server.

    Not cached here: the counter carries its own calibration and result cache,
    and it is cheap to construct.
    """
    from .ollama import OllamaCounter, OllamaError, get_default_client

    try:
        return OllamaCounter(get_default_client(), model_id)
    except OllamaError as exc:
        raise TokenizerUnavailable(f"Ollama backend unavailable for {model_id!r}: {exc}") from exc


def _load_gemini(model_id: str):
    """Counter backed by the Gemini countTokens endpoint."""
    from .gemini import GeminiCounter, GeminiError, get_default_client

    try:
        return GeminiCounter(get_default_client(), model_id)
    except GeminiError as exc:
        raise TokenizerUnavailable(f"Gemini backend unavailable for {model_id!r}: {exc}") from exc


def _load_vertex(model_id: str):
    """Counter backed by Vertex AI countTokens."""
    from .vertex import VertexCounter, VertexError, get_default_client

    try:
        return VertexCounter(get_default_client(), model_id)
    except VertexError as exc:
        raise TokenizerUnavailable(f"Vertex backend unavailable for {model_id!r}: {exc}") from exc


def count_texts(counter: Callable[[str], int], texts: list[str]) -> int:
    """Total tokens across ``texts``, using batching when the counter offers it.

    Network-backed counters expose ``count_total`` so a corpus costs a handful
    of requests instead of one per segment; local tokenizers just sum.
    """
    batched = getattr(counter, "count_total", None)
    if callable(batched):
        return batched(texts)
    return sum(counter(t) for t in texts)


def count_tokens(texts: list[str], model: str | ModelSpec) -> tuple[int, bool]:
    """Total tokens across ``texts``. Returns ``(total, is_exact)``."""
    counter, exact = get_counter(model)
    return count_texts(counter, texts), exact


def available_backends() -> dict[str, bool]:
    """Which tokenizer backends are usable right now.

    ``ollama`` needs no import -- it is stdlib HTTP -- but it does need
    credentials for the cloud endpoint, so it reports readiness rather than
    importability.
    """
    out = {}
    for name, mod in (("tiktoken", "tiktoken"), ("transformers", "transformers")):
        try:
            __import__(mod)
            out[name] = True
        except ImportError:
            out[name] = False

    from .gemini import has_credentials
    from .ollama import get_default_client

    client = get_default_client()
    out["ollama"] = bool(client.api_key) or not client.is_cloud
    out["gemini"] = has_credentials()

    from .vertex import has_credentials as vertex_has_credentials

    out["vertex"] = vertex_has_credentials()
    return out
