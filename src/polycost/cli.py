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
from .pricing import PRICING_SNAPSHOT, list_models, snapshot_age_days
from .report import language_name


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

    p_ctx = sub.add_parser("context", help="effective context window per language")
    p_ctx.add_argument("--model", required=True)
    p_ctx.add_argument("--languages", type=_csv_list, required=True)
    p_ctx.add_argument("--baseline", default="en")
    p_ctx.add_argument("--source", default="auto", choices=["auto", "flores", "sample"])
    p_ctx.add_argument("--limit", type=int, default=200)
    p_ctx.add_argument("--format", default="text", choices=["text", "json"])

    sub.add_parser("models", help="list registered models and price snapshot date")
    return parser


def _cmd_audit(args) -> int:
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


def _cmd_models(_args) -> int:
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


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = {"audit": _cmd_audit, "context": _cmd_context, "models": _cmd_models}[args.command]
    try:
        # Corpus warnings belong in the report, not scattered through stdout.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return handler(args)
    except (CorpusUnavailable, KeyError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
