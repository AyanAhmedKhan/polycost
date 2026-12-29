# polycost

**Cost, context and latency planning for multilingual LLM applications.**

Token counters tell you what a string cost *after* you have it. polycost answers
the questions you have *before* you ship:

- If we launch in Hindi, Tamil and Japanese, what happens to the bill?
- How much context does each of those users *actually* get?
- Which model treats them least badly?

```bash
pip install "polycost[openai]"
```

## The problem

The same meaning costs a different number of tokens in every language. The gap
reaches 15× between language pairs, and it persists even in tokenizers built
for multilingual use. Three consequences, all of which land in production:

1. **Cost.** Teams budget against English benchmarks, flip on a language flag,
   and pay 1.6× as much for Hindi and 2× for Tamil on GPT-5.6 -- or 7× on models
   with older tokenizers.
2. **Context.** A 128k window does not give every user 128k of room. Size your
   RAG chunks in English and you silently truncate everyone else.
3. **Latency.** Generation is roughly linear in output tokens. A 2s English
   response is ~4s in a high-fertility language.

Existing tools handle neither end. `tokencost` prices tokens but has no language
dimension. Academic tokenizer toolkits compute intrinsic quality metrics for
researchers. Nothing answers the planning question.

## Quick start

```bash
pip install "polycost[openai]"
polycost audit --languages en,hi,ja,ta --models gpt-5.6-sol --source udhr
```

```
====================================================================================
polycost -- multilingual token, cost and context audit
====================================================================================
corpus     : udhr[:46] (46 parallel segments)
baseline   : English
models     : gpt-5.6-sol

gpt-5.6-sol
  ----------------------------------------------------------------------------------
  Language        Tokens/seg        vs base   $ in/1k  $ out/1k  Ctx holds  Ctx left
  ----------------------------------------------------------------------------------
  English               31.2       baseline    $0.156    $0.935      33.7k        --
  Hindi                 49.9  1.60x +/-0.06    $0.250    $1.498      21.0k       62%
  Japanese              59.7  1.92x +/-0.10    $0.299    $1.792      17.6k       52%
  Tamil                 72.9  2.34x +/-0.10    $0.365    $2.188      14.4k       43%

Findings
------------------------------------------------------------------------------------
* Tamil takes 2.34x as many tokens as English on gpt-5.6-sol for the same meaning, so the same text costs 134% more.
* Tamil users get 43% of the context room English users get on gpt-5.6-sol. Size chunks and history buffers against this, not against English.
```

That is real output, minus a key to the columns. It needs no API key and no login: the text it measures, the
Universal Declaration of Human Rights in 37 languages, ships with the package.

The same from Python:

```python
import polycost

result = polycost.audit(["en", "hi", "ja", "ta"], ["gpt-5.6-sol"], source="udhr")
print(result.report())
```

polycost needs Python 3.10 or newer. On older versions pip reports "no matching
distribution found".

### What will a month cost?

Give it your traffic by language and the size of a typical request:

```bash
polycost bill --models gpt-5.6-luna --requests en=90000,hi=50000,ta=10000 --input-tokens 800 --output-tokens 300 --source udhr
```

```
gpt-5.6-luna
  -------------------------------------------------------------------------------
  Language            Requests  In tokens  Out tokens      $/month     If English
  -------------------------------------------------------------------------------
  English               90,000        800         300        46.80          46.80
  Hindi                 50,000      1,282         481        41.68          26.00
  Tamil                 10,000      1,873         702        12.17           5.20
  -------------------------------------------------------------------------------
  Total                150,000                              100.65          78.00
  That is 29% higher than an estimate made in English alone.
```

Sizes are in baseline-language tokens and are scaled for each language, so leave
out parts of the prompt that stay in English for everyone. Long-prompt prices are
applied where a prompt crosses the threshold. Use `--price MODEL=IN,OUT` for your
own rates.

### Will it fit?

A chunk size tuned in English holds much less in other languages, and nothing
errors when it runs out. This converts it:

```bash
polycost context --model gpt-5.6-sol --languages en,hi,ta --chunk-tokens 500 --source udhr
```

```
Effective context on gpt-5.6-sol (baseline: English)
measured on udhr[:46], 46 segments

  Language        Tokens/seg  Segments fit  Room lost  Chunk tokens
  -----------------------------------------------------------------
  Tamil                 72.9        14,396        57%         1,171
  Hindi                 49.9        21,027        38%           802
  English               31.2        33,706         --           500
```

`--reserve-tokens` sets aside room for the system prompt and the reply. In Python
it is `polycost.effective_context(...)`.

### Which text to measure

| `--source` | Text | Needs |
|---|---|---|
| `udhr` | Universal Declaration of Human Rights, 46 segments, 37 languages | nothing |
| `flores` | FLORES-200 news and travel sentences, 200+ languages | `polycost[flores]` and a free Hugging Face login |
| `sample` | one segment per language, a smoke test only | nothing |
| `--corpus FILE` | **your own translations**, the most accurate choice | a `.csv`, `.json` or `.jsonl` file |

The default uses FLORES-200 when it can and the UDHR otherwise, and says which.
The two differ: legal prose is denser, so the UDHR puts Tamil at 2.34x on GPT-5.6
where FLORES-200 says 1.95x. Compare results only when they come from the same text.

For FLORES-200, accept the terms on
[its page](https://huggingface.co/datasets/facebook/flores), then:

```bash
pip install "polycost[openai,flores]"
hf auth login
```

For your own text, a CSV has one column per language. From Excel, save it as
"CSV UTF-8"; plain "CSV" destroys non-Latin text.

```csv
en,hi
Your account is locked.,आपका खाता लॉक है।
Reset your password.,अपना पासवर्ड रीसेट करें।
```

```bash
polycost audit --languages en,hi --models gpt-5.6-sol --corpus copy.csv
```

A JSON file is a list of `{"en": "...", "hi": "..."}` objects, and JSONL is one such
object per line. `polycost languages` lists the codes. `EN`, `pt-BR` and `zh-TW` work too.

## Real counts for open models, Claude and Gemini

[DeepInfra](https://deepinfra.com) serves most open models and resells Claude and
Gemini, and its API reports
how many tokens the model really saw. That gives exact counts, live prices and
context windows with no gated downloads:

```bash
polycost models --deepinfra                       # 90+ models with prices, no key needed
export DEEPINFRA_API_KEY=...                      # from deepinfra.com/dash/api_keys
$env:DEEPINFRA_API_KEY = "..."                    # the same in PowerShell
polycost audit --languages en,hi,ja,ta --models deepinfra/Qwen/Qwen3.5-9B
```

Measured on 100 FLORES-200 segments on 2026-12-29, relative to English on the same
model, for less than one cent in total:

| Model | Hindi | Japanese | Tamil | Context left in Tamil | 1,000 Tamil sentences in |
|---|---|---|---|---|---|
| `google/gemma-4-31B-it` | 1.31x | 1.27x | 1.50x | 67% | $0.0086 |
| `openai/gpt-oss-120b` | 1.58x | 1.70x | 1.99x | 50% | $0.0021 |
| `mistralai/Mistral-Nemo-Instruct-2407` | 1.80x | 1.56x | 2.21x | 45% | $0.0019 |
| `Qwen/Qwen3.5-9B` | 2.01x | 1.23x | 2.58x | 39% | $0.0075 |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 2.78x | 1.49x | 3.05x | 33% | $0.0052 |
| `meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` | 2.52x | 1.56x | 7.36x | 14% | $0.0042 |

Two things here do not show up in an English-only test:

- **The cheapest model depends on the language.** Llama 3.1 8B has the lowest input
  cost of the six in English, Hindi and Japanese. In Tamil it needs 7.36x the tokens,
  and Mistral Nemo costs less than half as much despite the higher list price.
- **Context collapses quietly.** Tamil users of that Llama model get 14% of the room
  English users get. Nothing errors; history just drops off sooner.

The same text on closed models, counted the same way:

| Model | Hindi | Japanese | Tamil | Context left in Tamil |
|---|---|---|---|---|
| `google/gemini-3.7-flash` | 1.31x | 1.27x | 1.50x | 67% |
| `anthropic/claude-opus-5-5` | 2.14x | 1.29x | 2.96x | 34% |
| `anthropic/claude-haiku-4-5` | 3.10x | 1.87x | 4.28x | 23% |

Counting is not free, but it is close: each segment is one small request. polycost
stops after $0.50 (Claude costs the most to count: about 15 cents for the Opus row above) unless you raise `--max-spend`. Counts were checked against
OpenAI's own tokenizer for `gpt-oss-20b`: all 160 segments matched.

## Other backends

### Gemini

Gemini publishes a real `countTokens` endpoint, so counts are exact with no
inference and no calibration guesswork. `GET /v1beta/models` also reports
`inputTokenLimit`, so context windows come from the API rather than a table
that goes stale.

Get a key from [AI Studio](https://aistudio.google.com/apikey) and put it in
your environment -- never in source, never pasted into a chat:

```bash
export GEMINI_API_KEY=...          # bash/zsh
setx GEMINI_API_KEY ...            # Windows, applies to new shells
```

```bash
polycost models --gemini
polycost audit --languages en,hi,ta --models gemini/gemini-2.5-flash
```

The key is sent in the `x-goog-api-key` header rather than the `?key=` query
parameter the docs show, so it stays out of proxy logs and shell history.
`GOOGLE_API_KEY` works as a fallback.

**A service-account JSON will not work here.** Those belong to Vertex AI, which
is a different host and auth flow. This backend wants a plain AI Studio API
key; a 403 says so explicitly.

Gemini pricing is tiered and moves, so cost columns show `--` unless you supply
your own rate with `--price`. Token and context columns are exact.
Free-tier limits can be as low as 10 requests/minute -- batching keeps a full
audit to a few requests per language, and 429s are retried with backoff.

### Vertex AI (Google Cloud credentials)

Same exact `countTokens` capability, reached with a service account instead of
an API key -- the right path if your org issues GCP credentials rather than AI
Studio keys.

```bash
pip install "polycost[vertex]"
setx GOOGLE_APPLICATION_CREDENTIALS "C:\path\to\service-account.json"
```

```bash
polycost audit --languages en,hi,ta --models vertex/gemini-2.5-flash
polycost audit --languages en,hi --models vertex/gemini-2.5-pro --vertex-location europe-west4
```

**polycost never opens the key file.** `google-auth` locates it, signs the JWT,
exchanges it for a short-lived access token and refreshes it. The private key
stays between the file and that library -- nothing in polycost reads, logs or
copies it, and a test enforces that by making any `open()` of the key file fail.

Application Default Credentials work too, so `gcloud auth
application-default login` is a valid alternative -- and the better one where
available, since it leaves no long-lived secret on disk.

The service account needs **Vertex AI User** (`roles/aiplatform.user`) and the
Vertex AI API enabled on the project. A 403 says exactly that; a 404 tells you
the model is not served in your chosen region.

The project id comes from the credentials themselves, so `--vertex-project` is
only needed to override it.

### Ollama Cloud

Frontier open models without gated Hugging Face repos or local weights:

```bash
polycost models --ollama                                    # browse the catalog (no key needed)
export OLLAMA_API_KEY=...                                   # from ollama.com/settings/keys
polycost audit --languages en,hi,ta --models ollama/kimi-k3
```

Point it at a local server instead with `--ollama-url http://localhost:11434`
(no API key required).

**How it counts.** Ollama has no tokenizer endpoint — `/api/tokenize` has been
requested since 2024 and [the PR](https://github.com/ollama/ollama/pull/12030)
is still unmerged. So counts come from `prompt_eval_count` on a one-token
`/api/generate` call, which uses the model's real tokenizer. The fixed cost of a
request is measured once and subtracted, and segments are joined into batches.
Prompts that do not fit are refused rather than silently cut short.

Cloud models carry no price data — Ollama publishes none in machine-readable
form — so cost columns show `--` while token and context columns are exact.

### Command line

```bash
polycost audit --languages en,hi,ta,ja --models gpt-5.6-sol,gpt-5.6-luna
polycost bill --models gpt-5.6-luna --requests en=90000,ta=10000 --input-tokens 800 --output-tokens 300
polycost context --model gpt-5.6-sol --languages en,hi,ta --chunk-tokens 500
polycost models             # add --deepinfra, --ollama or --gemini
polycost languages
polycost developer          # who wrote this
```

`audit`, `bill` and `context` take `--format json`, and `audit` also takes
`--format csv`. Caveats then go to stderr.

## Install options

| Extra | Unlocks |
|---|---|
| `polycost[openai]` | OpenAI-family tokenizers via `tiktoken` (exact) |
| `polycost[hf]` | Open-weight tokenizers via `transformers` (exact) |
| `polycost[flores]` | FLORES-200 parallel corpus (needs a Hugging Face login) |
| `polycost[vertex]` | Vertex AI via Google Cloud credentials (`google-auth`) |
| *(none)* | DeepInfra, Gemini and Ollama — stdlib HTTP, no extra needed |
| `polycost[all]` | everything |

Bare `pip install polycost` has zero dependencies. It includes the UDHR text but no
tokenizer, so it needs one of the network backends.

## Method

Every number is a comparison of **the same meaning** across languages, so
measurement requires a parallel corpus. [FLORES-200](https://github.com/facebookresearch/flores)
is professionally translated (CC-BY-SA 4.0). The bundled UDHR translations are
published by the [UN human rights office](https://www.ohchr.org/en/human-rights/universal-declaration)
and transcribed by the [UDHR in XML](https://github.com/eric-muller/udhr) project.

Metrics are anchored on the **parallel segment**, not the word. The conventional
tokenizer metric is fertility — tokens per whitespace-delimited word — which is
undefined for Japanese, Chinese and Thai, where whitespace does not mark word
boundaries. Tokens per segment is well defined for every writing system.

| Metric | Meaning |
|---|---|
| `tokens_per_segment` | tokens to express one unit of meaning |
| `token_multiplier` | tokens relative to the baseline language |
| `chars_per_token` | compression; higher = denser packing |
| `multiplier_margin` | 95% margin of error on the multiplier, from this sample |
| `cost_in_per_1k_segments` | input spend per 1000 segments, at listed prices |
| `cost_out_per_1k_segments` | output spend per 1000 segments, at listed prices |
| `effective_context_segments` | segments of real content the window holds |
| `context_retention` | share of the baseline's usable context |

## Honest limits

- **Some listed models are retired.** As of 2026-12-28, `gpt-3.5-turbo` is shut
  down, `claude-sonnet-4.5` is retired except on Amazon Bedrock, and `gpt-4o` and
  `gpt-4o-mini` shut down on 2027-01-14. They keep their last published prices
  for comparison.
- **Prices go stale.** The table carries a `PRICING_SNAPSHOT` date and the
  report warns when it is over 90 days old. Override with `--price`, or pass
  `polycost.get_model("gpt-4o").with_price(2, 8)` to `audit()`. DeepInfra prices
  are always live.
- **Not every discount is modelled.** `bill` applies long-prompt prices, but not
  prompt caching or batch discounts. Audit columns use the short-prompt rate.
- **Some models have no public tokenizer.** Built-in Claude and GPT-6 entries are
  estimates, flagged `~` in the report and `exact_tokenization=False` in the data.
  - *Claude* is counted with GPT-4o's tokenizer, then corrected by ratios measured
    in each of 39 language variants with Claude's own counts. On different text
    (FLORES-200, four languages, two models) the result was within 13% of the real
    count; without the correction, Hindi and Tamil came out less than half. For real
    counts, use `deepinfra/anthropic/...`.
  - *GPT-6* is counted with GPT-4o's tokenizer and has not been checked, because
    OpenAI has not said which tokenizer it uses.
- **Latency is a first-order estimate.** It assumes decode time is linear in
  output tokens and ignores prefill, batching and network.
- **Text style matters.** Multipliers from legal, news and product copy differ,
  sometimes by 20%. The margin of error covers the size of the sample, not its
  style. Use your own text when accuracy matters.
- **Gated tokenizers.** The built-in `llama-3.1-8b` and `gemma-2-9b` download from
  Hugging Face and need `hf auth login` and access approval; without it they are
  skipped with a note. `deepinfra/...` models avoid this entirely.
- **Network counts cost requests.** Gemini, Vertex and Ollama are batched to a few
  requests per language. DeepInfra uses one small request per segment.

## Background

- Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425), NeurIPS 2023
- [The Token Tax: Systematic Bias in Multilingual Tokenization](https://arxiv.org/pdf/2509.05486)
- [Tokenizer Tax Across 25 European Languages](https://arxiv.org/pdf/2605.24718)
- [Measuring the Tokenization Premium](https://arxiv.org/html/2608.09046)

## License

Apache-2.0
