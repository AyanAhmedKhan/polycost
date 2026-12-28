"""Command line interface.

    polycost audit   --languages en,hi,ta,ja --models gpt-4o,qwen2.5-7b
    polycost context --model gpt-4o --languages en,hi,ta
    polycost models
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

from . import __version__
from .audit import audit, effective_context
from .corpus import CorpusUnavailable
from .developer import DEVELOPER
from .gemini import GeminiClient, GeminiError, register_gemini_models
from .ollama import (
    CLOUD_BASE_URL,
    OllamaClient,
    OllamaError,
    register_cloud_models,
    set_default_client,
)
from .pricing import PRICING_SNAPSHOT, list_models, snapshot_age_days
from .report import language_name
from .vertex import DEFAULT_LOCATION, VertexError, register_vertex_models


def _csv_list(value: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return items


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polycost",
        description="Cost, context and latency planning for multilingual LLM apps.",
    )
    parser.add_argument("--version", action="version", version=f"polycost {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="full token/cost/context audit")
    p_audit.add_argument("--languages", type=_csv_list, required=True,
                         help="comma-separated codes, e.g. en,hi,ta,ja")
    p_audit.add_argument("--models", type=_csv_list, required=True,
                         help="comma-separated model names (see: polycost models)")
    p_audit.add_argument("--baseline", default="en", help="comparison language (default: en)")
    p_audit.add_argument("--source", default="auto", choices=["auto", "flores", "sample"],
                         help="corpus source (default: auto)")
    p_audit.add_argument("--limit", type=int, default=200,
                         help="max parallel segments to measure (default: 200)")
    p_audit.add_argument("--format", default="text", choices=["text", "json", "csv"])
    p_audit.add_argument("--vertex-project", default=None,
                       help="GCP project for vertex/* models "
                            "(default: the credentials' own project)")
    p_audit.add_argument("--vertex-location", default=DEFAULT_LOCATION,
                       help=f"Vertex region (default: {DEFAULT_LOCATION})")
    p_audit.add_argument("--ollama-url", default=CLOUD_BASE_URL,
                         help="Ollama endpoint for ollama/* models "
                              "(default: cloud; use http://localhost:11434 for local)")

    p_ctx = sub.add_parser("context", help="effective context window per language")
    p_ctx.add_argument("--model", required=True)
    p_ctx.add_argument("--languages", type=_csv_list, required=True)
    p_ctx.add_argument("--baseline", default="en")
    p_ctx.add_argument("--source", default="auto", choices=["auto", "flores", "sample"])
    p_ctx.add_argument("--limit", type=int, default=200)
    p_ctx.add_argument("--format", default="text", choices=["text", "json"])
    p_ctx.add_argument("--vertex-project", default=None,
                       help="GCP project for vertex/* models "
                            "(default: the credentials' own project)")
    p_ctx.add_argument("--vertex-location", default=DEFAULT_LOCATION,
                       help=f"Vertex region (default: {DEFAULT_LOCATION})")
    p_ctx.add_argument("--ollama-url", default=CLOUD_BASE_URL,
                       help="Ollama endpoint for ollama/* models")

    p_models = sub.add_parser("models", help="list registered models and price snapshot date")
    p_models.add_argument("--ollama", action="store_true",
                          help="also list models available from an Ollama endpoint")
    p_models.add_argument("--ollama-url", default=CLOUD_BASE_URL)
    p_models.add_argument("--gemini", action="store_true",
                          help="also list Gemini models your API key can count tokens with")

    sub.add_parser("developer", help="about the person who wrote polycost")
    return parser


def _prepare_remote(models: list[str], base_url: str, args=None) -> None:
    """Register any ``ollama/*`` or ``gemini/*`` names so audit() resolves them.

    Lets the user write ``--models gemini/gemini-2.5-flash`` without a separate
    discovery step.
    """
    ollama_models = [m.removeprefix("ollama/") for m in models if m.startswith("ollama/")]
    if ollama_models:
        set_default_client(OllamaClient(base_url=base_url))
        register_cloud_models(ollama_models, base_url=base_url)

    gemini_models = [m.removeprefix("gemini/") for m in models if m.startswith("gemini/")]
    if gemini_models:
        register_gemini_models(gemini_models)

    vertex_models = [m.removeprefix("vertex/") for m in models if m.startswith("vertex/")]
    if vertex_models:
        register_vertex_models(
            vertex_models,
            project=getattr(args, "vertex_project", None),
            location=getattr(args, "vertex_location", DEFAULT_LOCATION),
        )


def _cmd_audit(args) -> int:
    _prepare_remote(args.models, args.ollama_url, args)
    kwargs = {"limit": args.limit} if args.source in ("auto", "flores") else {}
    result = audit(
        args.languages, args.models,
        baseline=args.baseline, source=args.source, **kwargs,
    )
    if args.format == "json":
        print(json.dumps(result.to_dict(), indent=2))
    elif args.format == "csv":
        print(result.to_csv(), end="")
    else:
        print(result.report())
    return 0


def _cmd_context(args) -> int:
    _prepare_remote([args.model], args.ollama_url, args)
    kwargs = {"limit": args.limit} if args.source in ("auto", "flores") else {}
    ctx = effective_context(
        args.model, args.languages,
        baseline=args.baseline, source=args.source, **kwargs,
    )
    if args.format == "json":
        print(json.dumps(ctx, indent=2))
        return 0

    print(f"Effective context on {args.model} (baseline: {language_name(args.baseline)})\n")
    print(f"  {'Language':<12} {'Tokens/seg':>10} {'Segments fit':>13} {'Room lost':>10}")
    print("  " + "-" * 47)
    for lang, m in sorted(ctx.items(), key=lambda kv: -kv[1]["shrinkage_pct"]):
        lost = "--" if lang == args.baseline else f"{m['shrinkage_pct']:.0f}%"
        print(
            f"  {language_name(lang):<12} {m['tokens_per_segment']:>10.1f} "
            f"{m['effective_context_segments']:>13,.0f} {lost:>10}"
        )
    return 0


def _cmd_developer(args) -> int:
    print(DEVELOPER, end="")
    return 0


def _cmd_models(args) -> int:
    if getattr(args, "ollama", False):
        return _list_ollama(args.ollama_url)
    if getattr(args, "gemini", False):
        return _list_gemini()
    age = snapshot_age_days()
    print(f"Price snapshot: {PRICING_SNAPSHOT.isoformat()} ({age} days old)")
    if age > 90:
        print("WARNING: snapshot is stale -- verify prices before trusting cost columns.")
    print()
    print(f"  {'Model':<20} {'Provider':<11} {'Context':>9} {'$in/1M':>8} "
          f"{'$out/1M':>8}  Tokenizer")
    print("  " + "-" * 74)
    for m in list_models():
        tok = m.tokenizer_id or f"proxy: {m.proxy_for_tokenization}"
        pin = f"{m.price_in:.2f}" if m.price_in is not None else "--"
        pout = f"{m.price_out:.2f}" if m.price_out is not None else "--"
        print(
            f"  {m.name:<20} {m.provider:<11} {m.context_window:>9,} "
            f"{pin:>8} {pout:>8}  {tok}"
        )
    return 0


def _list_ollama(base_url: str) -> int:
    client = OllamaClient(base_url=base_url)
    models = client.list_models()
    print(f"{len(models)} models at {base_url}\n")
    for m in models:
        print(f"  ollama/{m}")
    if models:
        print("\nUse any of these directly, e.g.:")
        print(f"  polycost audit --languages en,hi,ta --models ollama/{models[0]}")
    if client.is_cloud and not client.api_key:
        print("\nNote: listing is public, but auditing needs OLLAMA_API_KEY.")
        print("Create one at https://ollama.com/settings/keys")
    return 0


def _list_gemini() -> int:
    client = GeminiClient()
    if not client.api_key:
        print("No Gemini API key found.", file=sys.stderr)
        print("Create one at https://aistudio.google.com/apikey, then:", file=sys.stderr)
        print("  setx GEMINI_API_KEY <your-key>      # Windows, new shells", file=sys.stderr)
        print("  export GEMINI_API_KEY=<your-key>    # bash/zsh", file=sys.stderr)
        return 1

    models = client.list_models()
    print(f"{len(models)} Gemini models support countTokens\n")
    print(f"  {'Model':<40} {'Input limit':>13}")
    print("  " + "-" * 54)
    for m in models:
        limit = f"{m['input_token_limit']:,}" if m["input_token_limit"] else "unknown"
        print(f"  gemini/{m['name']:<33} {limit:>13}")
    if models:
        print("\nUse any of these directly, e.g.:")
        print(f"  polycost audit --languages en,hi,ta --models gemini/{models[0]['name']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = {
        "audit": _cmd_audit,
        "context": _cmd_context,
        "models": _cmd_models,
        "developer": _cmd_developer,
    }[args.command]
    try:
        # Corpus warnings belong in the report, not scattered through stdout.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return handler(args)
    except (
        CorpusUnavailable,
        OllamaError,
        GeminiError,
        VertexError,
        KeyError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
