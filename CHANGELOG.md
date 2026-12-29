# Changelog

## 0.2.0

### Numbers that change

- **Gemini, Vertex and Ollama counts are higher by about one token per
  segment.** Batches were joined with a newline, which most vocabularies merge
  with a full stop, so a real token was subtracted from almost every sentence.
  English lost the largest share, which overstated every other language by about
  2%. Checked against counting each segment alone on seven tokenizers: the
  difference is now zero.
- **"Cheapest model" now means cheapest.** It ranked models by language penalty
  and ignored price. The report now gives both, under their own names.
- **Claude estimates are much higher outside English.** They used GPT-4o's
  tokenizer as it was, which gives less than half of Claude's real count for Hindi
  and Tamil. They are now corrected by ratios measured in 39 language variants, and
  were within 13% of the real count on separate text.
- Without a FLORES-200 login, audits measure the bundled Universal Declaration
  of Human Rights instead of a single sentence.

### Added

- `polycost bill` and `monthly_bill()`: a monthly bill from requests per
  language, including long-prompt prices.
- DeepInfra backend: exact counts, live prices and context windows for open
  models, and for Claude and Gemini, with a spending limit. `polycost models --deepinfra` needs no key.
- Bundled UDHR text in 37 languages, so a fresh install gives real measurements.
- `--corpus` and `from_file()` for your own CSV, JSON or JSONL translations.
- `--price`, and `audit()` accepts `ModelSpec` objects.
- 95% margins of error, and output cost, in the report.
- `context --reserve-tokens` and `--chunk-tokens`; `polycost languages`.
- Codes such as `EN`, `pt-BR` and `zh-TW` are understood.

### Fixed

- API keys are no longer forwarded when a server redirects.
- `OLLAMA_API_KEY` is only ever sent to Ollama Cloud.
- Registering a local Ollama server now keeps your text on that server.
- Ollama prompts that do not fit fail instead of being silently truncated.
- An expired Vertex token refreshes the same identity instead of switching to
  whatever credentials the machine has.
- One failing model no longer discards the results of the others.
- `context` and `--format csv` now show when counts are approximate or come
  from a single sentence, and which models were skipped.
- Text containing `<|endoftext|>` no longer crashes an audit.
- `flores_plus`-style mirrors no longer have their row numbers measured.
- Timeouts, dropped connections, bad limits, blank translations, misspelled
  models and closed pipes give one clear line instead of a traceback.

### Changed for code that uses polycost

- `BATCH_SEPARATOR` is `" \n"`.
- `set_default_client()` also resets clients bound by `register_*` calls, so
  call it after registering.
- `audit()` raises `TypeError` for a bare string where a list is expected.
