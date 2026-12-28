# polycost

**Cost, context and latency planning for multilingual LLM applications.**

Token counters tell you what a string cost *after* you have it. polycost answers
the questions you have *before* you ship:

- If we launch in Hindi, Tamil and Japanese, what happens to the bill?
- How much context does each of those users *actually* get?
- Which model treats them least badly?

```bash
pip install polycost
```

## The problem

The same meaning costs a different number of tokens in every language. The gap
reaches 15× between language pairs, and it persists even in tokenizers built
for multilingual use. Three consequences, all of which land in production:

1. **Cost.** Teams budget against English benchmarks, flip on a language flag,
   and get a bill 3–5× larger than they modelled.
2. **Context.** A 128k window does not give every user 128k of room. Size your
   RAG chunks in English and you silently truncate everyone else.
3. **Latency.** Generation is roughly linear in output tokens. A 2s English
   response is ~4s in a high-fertility language.

Existing tools handle neither end. `tokencost` prices tokens but has no language
dimension. Academic tokenizer toolkits compute intrinsic quality metrics for
researchers. Nothing answers the planning question.

## Usage

```python
import polycost

result = polycost.audit(
    languages=["en", "hi", "ta", "ja"],
    models=["gpt-4o", "qwen2.5-7b"],
)
print(result.report())
```

```
==================================================================
polycost -- multilingual token, cost and context audit
==================================================================
corpus     : flores200:dev[:100] (100 parallel segments)
baseline   : English
models     : vertex/gemini-2.5-flash, gpt-4o, gpt-3.5-turbo

vertex/gemini-2.5-flash
  ----------------------------------------------------------------
  Language     Tokens/seg   vs base  $/1k seg  Ctx holds  Ctx left
  ----------------------------------------------------------------
  English            28.7  baseline        --      36.5k        --
  Japanese           36.5     1.27x        --      28.7k       79%
  Hindi              37.6     1.31x        --      27.9k       76%
  Tamil              43.1     1.50x        --      24.3k       67%

gpt-4o
  ----------------------------------------------------------------
  Language     Tokens/seg   vs base  $/1k seg  Ctx holds  Ctx left
  ----------------------------------------------------------------
  English            28.1  baseline    $0.070       4.6k        --
  Hindi              44.3     1.58x    $0.111       2.9k       63%
  Japanese           47.8     1.70x    $0.119       2.7k       59%
  Tamil              55.9     1.99x    $0.140       2.3k       50%

gpt-3.5-turbo
  ----------------------------------------------------------------
  Language     Tokens/seg   vs base  $/1k seg  Ctx holds  Ctx left
  ----------------------------------------------------------------
  English            28.3  baseline    $0.014        580        --
  Japanese           64.8     2.29x    $0.032        253       44%
  Hindi             131.9     4.67x    $0.066        124       21%
  Tamil             207.9     7.36x    $0.104         79       14%

Findings
------------------------------------------------------------------
* Tamil costs 7.36x more than English on gpt-3.5-turbo for the same meaning (+636% spend).
* Tamil users get 14% of the context room English users get on gpt-3.5-turbo -- 86% less.
  Size chunks and history buffers against this, not against English.
* Cheapest model per language -- Hindi: vertex/gemini-2.5-flash (1.31x);
  Tamil: vertex/gemini-2.5-flash (1.50x); Japanese: vertex/gemini-2.5-flash (1.27x).
```

Real output, measured on 100 FLORES-200 parallel segments. Three things fall
out of it that you cannot get from a token counter:

- **The tokenizer matters more than the price list.** Tamil costs 7.36x on
  `cl100k_base` and 1.50x on Gemini. Same text, same meaning, ~5x difference in
  spend driven purely by tokenizer choice.
- **Context collapses quietly.** Tamil users get 14% of the context room English
  users get on gpt-3.5-turbo. Nothing errors -- history just silently truncates
  sooner for them.
- **The cheapest model is language-dependent.** Gemini wins every non-English
  language here; it would not have shown up in an English-only comparison.



### The call that prevents bugs

```python
ctx = polycost.effective_context("gpt-4o", ["en", "hi", "ta"])
ctx["ta"]["shrinkage_pct"]   # how much context room Tamil users lose
```

Use this to size chunkers, few-shot blocks and history buffers **per language**
instead of once in English.

### Bring your own text

Measuring your real product copy beats measuring news sentences:

```python
corpus = polycost.from_texts([
    {"en": "Your account is locked.", "hi": "आपका खाता लॉक है।"},
    {"en": "Reset your password.",    "hi": "अपना पासवर्ड रीसेट करें।"},
])
result = polycost.audit(["en", "hi"], ["gpt-4o"], corpus=corpus)
```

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
your own rate via `ModelSpec.with_price()`. Token and context columns are exact.
Free-tier limits can be as low as 10 requests/minute -- batching keeps a full
audit to a few requests per language, and 429s are retried with backoff.

### Vertex AI (Google Cloud credentials)

Same exact `countTokens` capability, reached with a service account instead of
an API key -- the right path if your org issues GCP credentials rather than AI
Studio keys.

```bash
pip install "polycost[vertex]"
setx GOOGLE_APPLICATION_CREDENTIALS "C:\path	o\service-account.json"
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

Frontier open models — kimi-k3, deepseek-v4-pro, qwen3.5:397b, gemma4, mistral-large-3
— without gated Hugging Face repos or local weights:

```bash
polycost models --ollama                                    # browse the catalog (no key needed)
export OLLAMA_API_KEY=...                                   # from ollama.com/settings/keys
polycost audit --languages en,hi,ta --models ollama/kimi-k3
```

```python
polycost.register_cloud_models(["qwen3.5:397b", "gemma4:31b"])
polycost.audit(["en", "hi", "ta"], ["ollama/qwen3.5:397b", "ollama/gemma4:31b"])
```

Point it at a local server instead with `--ollama-url http://localhost:11434`
(no API key required).

**How it counts.** Ollama has no tokenizer endpoint — `/api/tokenize` has been
requested since 2024 and [the PR](https://github.com/ollama/ollama/pull/12030)
is still unmerged. So counts come from `prompt_eval_count` on a zero-generation
`/api/generate` call, which uses the model's real tokenizer. Two corrections
make that trustworthy:

- **Calibration** — the empty prompt is measured once per model and its
  overhead (BOS markers and the like) subtracted from every reading.
- **Batching** — segments are joined into one request and the separator cost
  subtracted, turning a 200-segment corpus into ~4 requests instead of 200.

What remains is sub-token noise where BPE merges across a join. Because the
same joining is applied to every language, it very largely cancels in the
cross-language ratios polycost reports. Pass `batch=False` to spend the extra
requests and remove it entirely.

Cloud models carry no price data — Ollama publishes none in machine-readable
form — so cost columns show `--` while token and context columns are exact.

### CLI

```bash
polycost audit --languages en,hi,ta,ja --models gpt-4o,qwen2.5-7b
polycost context --model gpt-4o --languages en,hi,ta
polycost models
polycost models --ollama
polycost developer          # who wrote this
```

`--format json` and `--format csv` are available for piping into dashboards.

## Install options

| Extra | Unlocks |
|---|---|
| `polycost[openai]` | OpenAI-family tokenizers via `tiktoken` (exact) |
| `polycost[hf]` | Open-weight tokenizers via `transformers` (exact) |
| `polycost[flores]` | FLORES-200 parallel corpus — **needed for real numbers** |
| `polycost[vertex]` | Vertex AI via Google Cloud credentials (`google-auth`) |
| *(none)* | Gemini and Ollama — stdlib HTTP, no extra needed |
| `polycost[all]` | everything |

Bare `pip install polycost` has zero dependencies and runs on a bundled
single-segment sample, which is enough to smoke test the install and nothing
more. Any result computed from it is stamped `illustrative_only` and the report
says so in capital letters.

## Method

Every number is a comparison of **the same meaning** across languages, so
measurement requires a parallel corpus. The default is
[FLORES-200](https://github.com/facebookresearch/flores) (professionally
translated, 200+ languages, CC-BY-SA 4.0).

Metrics are anchored on the **parallel segment**, not the word. The conventional
tokenizer metric is fertility — tokens per whitespace-delimited word — which is
undefined for Japanese, Chinese and Thai, where whitespace does not mark word
boundaries. Tokens per segment is well defined for every writing system.

| Metric | Meaning |
|---|---|
| `tokens_per_segment` | tokens to express one unit of meaning |
| `token_multiplier` | tokens relative to the baseline language |
| `chars_per_token` | compression; higher = denser packing |
| `cost_in_per_1k_segments` | input spend per 1000 segments, at listed prices |
| `effective_context_segments` | segments of real content the window holds |
| `context_retention` | share of the baseline's usable context |

## Honest limits

- **Some listed models are retired.** As of 2026-12-28, `gpt-3.5-turbo` is shut
  down, `claude-sonnet-4.5` is retired except on Amazon Bedrock, and `gpt-4o` and
  `gpt-4o-mini` shut down on 2027-01-14. They keep their last published prices
  for comparison.
- **Prices go stale.** The table carries a `PRICING_SNAPSHOT` date and the
  report warns when it is over 90 days old. Override with
  `ModelSpec.with_price()`.
- **Listed prices are the standard rates.** Some models charge more for long
  prompts: GPT-5.6 and GPT-6 above 272,000 input tokens, `claude-haiku-5.5` above
  100,000. Those higher rates are not modelled.
- **Some models have no public tokenizer.** Anthropic and GPT-6 models get exact
  context and price analysis, but token counts are proxied through a documented
  stand-in and flagged `~` in the report and `exact_tokenization=False` in the
  data. Do not quote proxied counts as measurements. Anthropic says its 4.7 and
  later models produce about 30% more tokens than its earlier ones for the same
  text, so expect proxied costs for those to run low. Gemini is *not* in this
  category -- with a key its counts are exact.
- **Latency is a first-order estimate.** It assumes decode time is linear in
  output tokens and ignores prefill, batching and network.
- **FLORES is news-domain text.** Your product copy may tokenize differently.
  Use `from_texts()` when accuracy matters.
- **Gated tokenizers.** Llama and Gemma repos need `huggingface-cli login` and
  access approval; without it those models are skipped with a warning rather
  than failing the audit. The Ollama backend sidesteps this entirely.
- **Ollama counts cost network calls.** Each measurement is a real request to
  a real model. Batching keeps a full audit to a few requests per language,
  but it is not free the way a local tokenizer is.

## Background

- Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425), NeurIPS 2023
- [The Token Tax: Systematic Bias in Multilingual Tokenization](https://arxiv.org/pdf/2509.05486)
- [Tokenizer Tax Across 25 European Languages](https://arxiv.org/pdf/2605.24718)
- [Measuring the Tokenization Premium](https://arxiv.org/html/2608.09046)

## License

Apache-2.0
