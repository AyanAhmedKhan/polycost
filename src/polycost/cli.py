"""Command line entry point.

    polycost audit   --languages en,hi,ta,ja --models gpt-5.6-sol,gpt-5.6-luna
    polycost bill    --models gpt-5.6-luna --requests en=90000,ta=10000 \\
                     --input-tokens 800 --output-tokens 300
    polycost context --model gpt-5.6-sol --languages en,hi,ta --chunk-tokens 500
    polycost models  --deepinfra
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import warnings

from . import __version__, deepinfra, ollama, vertex
from .audit import AuditResult, audit, check_room, context_table
from .bill import monthly_bill
from .corpus import FLORES_CODES, from_file, load_udhr
from .deepinfra import DEFAULT_MAX_SPEND, DeepInfraClient
from .developer import DEVELOPER
from .gemini import GeminiClient
from .ollama import CLOUD_BASE_URL, OllamaClient
from .pricing import PRICING_SNAPSHOT, list_models, snapshot_age_days
from .remote import resolve_model
from .report import language_name, render_bill
from .vertex import DEFAULT_LOCATION, VertexClient


def _csv_list(value: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return items


def _at_least(minimum: int):
    def parse(value: str) -> int:
        try:
            number = int(value.replace("_", ""))
        except ValueError:
            raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return number

    return parse


def _requests(value: str) -> dict[str, int]:
    out = {}
    for item in _csv_list(value):
        lang, eq, count = item.partition("=")
        if not eq:
            raise argparse.ArgumentTypeError(f"{item!r} should look like en=90000")
        lang = lang.strip()
        out[lang] = out.get(lang, 0) + _at_least(0)(count.strip())
    return out


def _price(value: str) -> tuple[str, float, float]:
    model, _, rates = value.rpartition("=")
    try:
        price_in, price_out = (float(r) for r in rates.split(","))
    except ValueError:
        model = ""
    if not model:
        raise argparse.ArgumentTypeError(f"{value!r} should look like gpt-4o=2.50,10")
    return model, price_in, price_out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polycost",
        description="Cost, context and latency planning for multilingual LLM apps.",
    )
    parser.add_argument("--version", action="version", version=f"polycost {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    measuring = argparse.ArgumentParser(add_help=False)
    measuring.add_argument("--baseline", default="en", help="comparison language (default: en)")
    measuring.add_argument("--source", default="auto", choices=["auto", "udhr", "flores", "sample"],
                           help="text to measure: the bundled udhr, or flores, which needs a "
                                "Hugging Face login (default: flores if available, else udhr)")
    measuring.add_argument("--corpus", metavar="FILE",
                           help="measure your own translations from a .csv, .json or .jsonl file")
    measuring.add_argument("--limit", type=_at_least(1),
                           help="max parallel segments to measure (default: 200 of flores, "
                                "all of anything else)")
    measuring.add_argument("--price", type=_price, action="append", default=[],
                           metavar="MODEL=IN,OUT",
                           help="your own USD price per 1M input,output tokens; repeatable")
    measuring.add_argument("--max-spend", type=float, default=DEFAULT_MAX_SPEND, metavar="USD",
                           help="stop deepinfra/* models after spending this much "
                                "(default: %(default)s)")
    measuring.add_argument("--vertex-project",
                           help="GCP project for vertex/* models "
                                "(default: the credentials' own project)")
    measuring.add_argument("--vertex-location", default=DEFAULT_LOCATION,
                           help="Vertex region (default: %(default)s)")
    measuring.add_argument("--ollama-url", default=CLOUD_BASE_URL,
                           help="Ollama endpoint for ollama/* models "
                                "(default: cloud; use http://localhost:11434 for local)")
    models_help = "comma-separated model names, e.g. gpt-5.6-sol,deepinfra/Qwen/Qwen3.5-9B"

    p = sub.add_parser("audit", parents=[measuring], help="full token/cost/context audit")
    p.add_argument("--languages", type=_csv_list, required=True,
                   help="comma-separated codes, e.g. en,hi,ta,ja (see: polycost languages)")
    p.add_argument("--models", type=_csv_list, required=True, help=models_help)
    p.add_argument("--format", default="text", choices=["text", "json", "csv"])

    p = sub.add_parser("bill", parents=[measuring], help="monthly bill for your traffic")
    p.add_argument("--models", type=_csv_list, required=True, help=models_help)
    p.add_argument("--requests", type=_requests, required=True, metavar="LANG=N,...",
                   help="requests per month by language, e.g. en=90000,ta=10000")
    p.add_argument("--input-tokens", type=_at_least(0), required=True,
                   help="prompt size of a typical request, in baseline-language tokens")
    p.add_argument("--output-tokens", type=_at_least(0), required=True,
                   help="reply size of a typical request, in baseline-language tokens")
    p.add_argument("--format", default="text", choices=["text", "json"])

    p = sub.add_parser("context", parents=[measuring], help="effective context window per language")
    p.add_argument("--model", required=True)
    p.add_argument("--languages", type=_csv_list, required=True)
    p.add_argument("--reserve-tokens", type=_at_least(0), default=0,
                   help="tokens already used by the system prompt and the reply")
    p.add_argument("--chunk-tokens", type=_at_least(1),
                   help="a chunk size tuned in the baseline language, to convert for the others")
    p.add_argument("--format", default="text", choices=["text", "json"])

    p = sub.add_parser("models", help="list registered models and price snapshot date")
    p.add_argument("--deepinfra", action="store_true",
                   help="list open models on DeepInfra with live prices (no key needed)")
    p.add_argument("--ollama", action="store_true",
                   help="list models available from an Ollama endpoint")
    p.add_argument("--ollama-url", default=CLOUD_BASE_URL)
    p.add_argument("--gemini", action="store_true",
                   help="list Gemini models your API key can count tokens with")

    sub.add_parser("languages", help="list language codes and which text covers them")
    sub.add_parser("developer", help="about the person who wrote polycost")
    return parser


def _measure(args, languages: list[str], models: list[str]) -> AuditResult:
    if args.max_spend != DEFAULT_MAX_SPEND:
        deepinfra.set_default_client(DeepInfraClient(max_spend=args.max_spend))
    if args.ollama_url != CLOUD_BASE_URL:
        ollama.set_default_client(OllamaClient(base_url=args.ollama_url))
    if args.vertex_project or args.vertex_location != DEFAULT_LOCATION:
        vertex.set_default_client(
            VertexClient(project=args.vertex_project, location=args.vertex_location)
        )
    prices = {name: rates for name, *rates in args.price}
    for name in prices:
        if name not in models:
            raise ValueError(f"--price names {name}, which is not among the models")
    chosen = [resolve_model(m).with_price(*prices[m]) if m in prices else m for m in models]

    if getattr(args, "reserve_tokens", None):
        check_room(resolve_model(args.model), args.reserve_tokens, args.chunk_tokens)
    if args.corpus:
        corpus = from_file(args.corpus)
        if args.limit:
            corpus = dataclasses.replace(corpus, segments=corpus.segments[: args.limit])
        return audit(languages, chosen, baseline=args.baseline, corpus=corpus)
    limit = {} if args.limit is None else {"limit": args.limit}
    return audit(languages, chosen, baseline=args.baseline, source=args.source, **limit)


def _caveats_to_stderr(result: AuditResult) -> None:
    """Machine-readable output stays clean; its reader still sees the caveats."""
    if result.illustrative_only:
        print("warning: one segment per language; illustrative only", file=sys.stderr)
    for note in result.warnings:
        print(f"note: {note}", file=sys.stderr)


def _cmd_audit(args) -> None:
    result = _measure(args, args.languages, args.models)
    if args.format == "text":
        print(result.report())
        return
    _caveats_to_stderr(result)
    if args.format == "json":
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.to_csv(), end="")


def _cmd_bill(args) -> None:
    languages = list(dict.fromkeys([args.baseline, *args.requests]))
    result = _measure(args, languages, args.models)
    bills = monthly_bill(
        result, args.requests, input_tokens=args.input_tokens, output_tokens=args.output_tokens
    )
    unpriced = [m for m in result.models if m not in {b.model for b in bills}]
    if unpriced:
        result.warnings.append(
            f"no price known for {', '.join(unpriced)}; add --price MODEL=IN,OUT to include it"
        )
    if not bills:
        raise ValueError(result.warnings[-1])
    if args.format == "text":
        print(render_bill(bills, result))
        return
    _caveats_to_stderr(result)
    print(json.dumps(
        [
            {
                **dataclasses.asdict(b),
                "total": b.total,
                "total_as_baseline": b.total_as_baseline,
            }
            for b in bills
        ],
        indent=2,
    ))


def _cmd_context(args) -> None:
    result = _measure(args, args.languages, [args.model])
    table = context_table(
        result, reserve_tokens=args.reserve_tokens, chunk_tokens=args.chunk_tokens
    )
    if args.format == "json":
        _caveats_to_stderr(result)
        print(json.dumps(table, indent=2))
        return

    (model,) = result.models
    print(f"Effective context on {model} (baseline: {language_name(result.baseline)})")
    print(f"measured on {result.corpus_source}, {result.segments} segments")
    if result.illustrative_only:
        print("!! ILLUSTRATIVE ONLY -- one segment per language is a smoke test")
    chunk_header = f" {'Chunk tokens':>13}" if args.chunk_tokens else ""
    print(f"\n  {'Language':<15} {'Tokens/seg':>10} {'Segments fit':>13} {'Room lost':>10}"
          f"{chunk_header}")
    print("  " + "-" * (51 + len(chunk_header)))
    for lang, m in sorted(table.items(), key=lambda kv: -kv[1]["shrinkage_pct"]):
        lost = "--" if lang == result.baseline else f"{m['shrinkage_pct']:.0f}%"
        chunk = f" {m['chunk_tokens']:>13,}" if args.chunk_tokens else ""
        approx = "" if m["exact_tokenization"] else "  ~"
        print(
            f"  {language_name(lang):<15} {m['tokens_per_segment']:>10.1f} "
            f"{m['effective_context_segments']:>13,.0f} {lost:>10}{chunk}{approx}"
        )
    if result.warnings:
        print("\nNotes")
        for note in result.warnings:
            print(f"  - {note}")


def _rate(price: float | None) -> str:
    if price is None:
        return "--"
    return f"{price:.3f}" if 0 < price < 0.1 else f"{price:.2f}"


def _model_rows(rows) -> None:
    rows = list(rows)
    width = max([20, *(len(r[0]) for r in rows)])
    print(f"  {'Model':<{width}} {'Context':>9} {'$in/1M':>8} {'$out/1M':>8}  Tokenizer")
    print("  " + "-" * (width + 42))
    for name, window, price_in, price_out, tokenizer in rows:
        pin = _rate(price_in)
        pout = _rate(price_out)
        print(f"  {name:<{width}} {window:>9,} {pin:>8} {pout:>8}  {tokenizer}")


def _cmd_models(args) -> None:
    if args.deepinfra:
        catalog = deepinfra.get_default_client().catalog().values()
        print(f"{len(catalog)} text models on DeepInfra, live prices\n")
        _model_rows(
            (f"deepinfra/{m.id}", m.context_window, m.price_in, m.price_out, "exact")
            for m in sorted(catalog, key=lambda m: (m.price_in, m.id))
        )
        return
    if args.ollama:
        models = OllamaClient(base_url=args.ollama_url).list_models()
        print(f"{len(models)} models at {args.ollama_url}\n")
        for m in models:
            print(f"  ollama/{m}")
        return
    if args.gemini:
        models = GeminiClient().list_models()
        print(f"{len(models)} Gemini models support countTokens\n")
        for m in models:
            limit = f"{m['input_token_limit']:,}" if m["input_token_limit"] else "--"
            print(f"  gemini/{m['name']:<40} {limit:>12}")
        return
    age = max(0, snapshot_age_days())
    print(f"Price snapshot: {PRICING_SNAPSHOT.isoformat()} ({age} days old)")
    if age > 90:
        print("WARNING: snapshot is stale -- verify prices before trusting cost columns.")
    print()
    _model_rows(
        (m.name, m.context_window, m.price_in, m.price_out,
         m.tokenizer_id or f"approximate, via {m.proxy_for_tokenization}")
        for m in list_models()
    )
    print("\nOpen models with live prices: polycost models --deepinfra")


def _cmd_languages(args) -> None:
    bundled = set(load_udhr().languages)
    print(f"  {'Code':<7} {'Language':<17} {'FLORES code':<12} Bundled text")
    print("  " + "-" * 50)
    for code in sorted({*FLORES_CODES, *bundled}, key=language_name):
        print(f"  {code:<7} {language_name(code):<17} {FLORES_CODES.get(code, '--'):<12} "
              f"{'yes' if code in bundled else 'no'}")
    print("\nWith --source flores, any FLORES-200 code works too, e.g. bho_Deva.")


def _cmd_developer(args) -> None:
    print(DEVELOPER, end="")


_COMMANDS = {
    "audit": _cmd_audit,
    "bill": _cmd_bill,
    "context": _cmd_context,
    "models": _cmd_models,
    "languages": _cmd_languages,
    "developer": _cmd_developer,
}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a console that cannot show a character shows "?"
            stream.reconfigure(errors="replace")
    args = _build_parser().parse_args(argv)
    try:
        # Corpus warnings belong in the report, not scattered through stdout.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _COMMANDS[args.command](args)
        sys.stdout.flush()
    except KeyError as exc:  # str() of a KeyError adds quotes
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 1
    except (BrokenPipeError, OSError) as exc:
        if not isinstance(exc, BrokenPipeError) and exc.errno != 22:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        # The reader, such as `head`, closed the pipe. Windows reports EINVAL.
        sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - silences the exit-time flush
        return 0
    except (ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
