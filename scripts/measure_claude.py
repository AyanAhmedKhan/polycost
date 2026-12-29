"""Rebuild src/polycost/data/claude_scale.json: real Claude counts over the proxy's.

    DEEPINFRA_API_KEY=... python scripts/measure_claude.py      # about $0.50

For each bundled language, the ratio between Claude's own count of the UDHR text
(through DeepInfra) and the o200k_base count polycost uses as a stand-in.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import tiktoken

from polycost import DeepInfraClient, load_udhr
from polycost.deepinfra import DeepInfraCounter

#: One model per Claude tokenizer; every model since 4.7 shares the newer one.
MODELS = {"claude-4.7+": "anthropic/claude-sonnet-5-5", "claude-4.6-": "anthropic/claude-haiku-4-5"}


def main() -> None:
    client = DeepInfraClient(max_spend=0.80)
    corpus = load_udhr()
    proxy = tiktoken.get_encoding("o200k_base")
    scale: dict[str, dict[str, float]] = {}
    for family, model in MODELS.items():
        counter = DeepInfraCounter(client, model)
        scale[family] = {}
        for lang in corpus.languages:
            texts = corpus.texts(lang)
            ratio = counter.count_total(texts) / sum(len(proxy.encode(t)) for t in texts)
            scale[family][lang] = round(ratio, 3)
            print(family, lang, scale[family][lang], f"${client.spent:.3f}", file=sys.stderr, flush=True)
    out = Path(__file__).parents[1] / "src/polycost/data/claude_scale.json"
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    data = {"measured": today, "models": MODELS, "text": "udhr", "scale": scale}
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"spent ${client.spent:.4f}")


if __name__ == "__main__":
    main()
