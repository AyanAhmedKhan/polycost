"""polycost -- cost, context and latency planning for multilingual LLM apps.

Token counters tell you what a string cost *after* you have it.  polycost
answers the questions you have *before*: if we launch in these languages, what
is the bill, how much context does each user actually get, and which model
treats them least badly?

    >>> import polycost                                    # doctest: +SKIP
    >>> result = polycost.audit(                           # doctest: +SKIP
    ...     languages=["en", "hi", "ta", "ja"],
    ...     models=["gpt-4o", "qwen2.5-7b"],
    ... )
    >>> print(result.report())                             # doctest: +SKIP

The one call worth knowing about is :func:`effective_context`, which catches a
whole class of silent bugs: a 128k context window does not give every user
128k of room, and chunkers sized in English truncate everyone else.
"""

from .audit import AuditResult, LanguageResult, audit, effective_context
from .corpus import (
    CorpusUnavailable,
    ParallelCorpus,
    from_texts,
    load_corpus,
    load_flores,
    load_sample,
    register_language,
)
from .gemini import (
    GeminiAuthError,
    GeminiClient,
    GeminiError,
    register_gemini_models,
)
from .ollama import (
    OllamaAuthError,
    OllamaClient,
    OllamaError,
    register_cloud_models,
    set_default_client,
)
from .pricing import (
    PRICING_SNAPSHOT,
    ModelSpec,
    get_model,
    list_models,
    register_model,
    snapshot_age_days,
)
from .tokenizers import TokenizerUnavailable, available_backends, count_tokens
from .vertex import (
    VertexAuthError,
    VertexClient,
    VertexError,
    register_vertex_models,
)

__version__ = "0.1.1"

__all__ = [
    "__version__",
    # core
    "audit",
    "effective_context",
    "AuditResult",
    "LanguageResult",
    # corpora
    "ParallelCorpus",
    "load_corpus",
    "load_flores",
    "load_sample",
    "from_texts",
    "register_language",
    "CorpusUnavailable",
    # models
    "ModelSpec",
    "get_model",
    "list_models",
    "register_model",
    "PRICING_SNAPSHOT",
    "snapshot_age_days",
    # gemini
    "register_gemini_models",
    "GeminiClient",
    "GeminiError",
    "GeminiAuthError",
    # vertex
    "register_vertex_models",
    "VertexClient",
    "VertexError",
    "VertexAuthError",
    # ollama
    "register_cloud_models",
    "OllamaClient",
    "OllamaError",
    "OllamaAuthError",
    "set_default_client",
    # tokenizers
    "count_tokens",
    "available_backends",
    "TokenizerUnavailable",
]
