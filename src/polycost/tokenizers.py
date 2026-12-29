"""Tokenizer loading and token counting.

Two backends, both optional dependencies:

* ``tiktoken`` for OpenAI-family encodings (exact).
* ``transformers`` for open-weight models pulled from the Hugging Face Hub
  (exact, but some repos are gated and need ``huggingface-cli login``).

Loaders are cached, because loading a tokenizer costs far more than counting
with it and an audit counts the same corpus many times over.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache
from importlib import resources

from .corpus import FLORES_CODES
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
            'tiktoken is required for OpenAI models. Install: pip install "polycost[openai]"'
        ) from exc
    try:
        enc = tiktoken.get_encoding(encoding)
    except Exception as exc:  # first use downloads the vocabulary
        raise TokenizerUnavailable(
            f"could not load the {encoding} vocabulary ({type(exc).__name__}). tiktoken "
            "downloads it on first use, so check your network connection."
        ) from exc
    # Text such as "<|endoftext|>" is content here, not a control token.
    return lambda text: len(enc.encode(text, disallowed_special=()))


@cache
def _load_hf(repo_id: str) -> Callable[[str], int]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise TokenizerUnavailable(
            "transformers is required for open-weight models. "
            'Install: pip install "polycost[hf]"'
        ) from exc
    try:
        tok = AutoTokenizer.from_pretrained(repo_id)
    except Exception as exc:  # gated repo, offline, or bad id
        raise TokenizerUnavailable(
            f"could not load tokenizer {repo_id!r}: {exc}. "
            "Gated repos (Llama, Gemma) need `hf auth login` and access approval."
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
    # Network counters are not cached: each carries its own calibration and
    # result cache, and is cheap to construct.
    if spec.tokenizer_kind in ("ollama", "gemini", "vertex", "deepinfra"):
        assert spec.tokenizer_id is not None
        from . import deepinfra, gemini, ollama, vertex

        backend, counter = {
            "ollama": (ollama, ollama.OllamaCounter),
            "gemini": (gemini, gemini.GeminiCounter),
            "vertex": (vertex, vertex.VertexCounter),
            "deepinfra": (deepinfra, deepinfra.DeepInfraCounter),
        }[spec.tokenizer_kind]
        return counter(backend._clients.for_model(spec.tokenizer_id), spec.tokenizer_id)
    raise TokenizerUnavailable(f"no tokenizer backend for {spec.name!r}")


@cache
def _claude_scale() -> dict[str, dict[str, float]]:
    path = resources.files("polycost.data").joinpath("claude_scale.json")
    return json.loads(path.read_text(encoding="utf-8"))["scale"]


def proxy_correction(spec: ModelSpec, language: str) -> float | None:
    """What to multiply a proxied count by, or ``None`` if never measured.

    Another model's tokenizer is a poor stand-in outside English: Claude needs
    more than twice the tokens GPT-4o does for Tamil. The ratios were measured
    on the bundled text with Claude's own counts (scripts/measure_claude.py).
    """
    if spec.proxy_scale is None:
        return None
    scale = _claude_scale()[spec.proxy_scale]
    if language in scale:
        return scale[language]
    flores = FLORES_CODES.get(language, language)
    return next((f for code, f in scale.items() if FLORES_CODES.get(code) == flores), None)


def count_segments(counter: Callable[[str], int], texts: list[str]) -> list[int] | None:
    """Tokens in each text, or ``None`` when the counter only reports totals."""
    each = getattr(counter, "count_each", None)
    if callable(each):
        return each(texts)
    if callable(getattr(counter, "count_total", None)):
        return None
    return [counter(t) for t in texts]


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
    if isinstance(texts, str):
        raise TypeError("texts must be a list of strings, e.g. [text]")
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

    from . import deepinfra, gemini, ollama, vertex

    client = ollama._clients.peek()
    out["ollama"] = bool(client.api_key) or not client.is_cloud
    out["gemini"] = gemini.has_credentials()
    out["vertex"] = vertex.has_credentials()
    out["deepinfra"] = deepinfra.has_credentials()
    return out
