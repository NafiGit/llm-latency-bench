# llm-latency-bench

Measure streaming latency honestly on any OpenAI-compatible endpoint:
**TTFT** (time to first token), **TPOT** (time per output token),
inter-token latency, total latency, and whether a **prompt / prefix
cache** is actually hitting, using the `cached_tokens` the server
reports rather than vibes.

No dependencies. Python 3.10+ standard library only.

![Cold vs warm run against the local mock server](assets/mock-run.png)

That screenshot is a run against the bundled mock server, whose delays
are known constants (300 ms first token, 50 ms when the prefix is
cached, 20 ms per token). The measured medians land on those constants,
which is how you know the timestamps mean what they claim. Mock numbers
say nothing about any real model. Point the same command at a real
endpoint to measure that.

## Why this exists

"Latency" for a streaming model is at least three different numbers,
and they fail for different reasons:

- **TTFT** is what the user stares at before anything appears. It
  carries network time, queueing, and prefill of the whole prompt.
  Prompt caching acts here, because a cache hit skips prefill work for
  the shared prefix.
- **TPOT** is how fast text flows once it starts. Prompt caching does
  not change it. If TPOT got worse, look at batching, concurrency and
  decode, not at your prompt.
- **Total latency** mixes both with output length, so it is only
  comparable when output length is controlled.

Tools that report one average "response time" hide which of these
moved. This one reports p50/p90/p95/p99 for each, per group, and keeps
the raw per-run rows in JSON/CSV so you can check the summary yourself.

## Quick start with the mock (no key needed)

```bash
git clone https://github.com/NafiGit/llm-latency-bench
cd llm-latency-bench

# terminal 1: local OpenAI-compatible mock with a simulated prefix cache
python3 -m llm_latency mock --port 8765

# terminal 2: cold vs warm comparison
python3 -m llm_latency bench \
  --base-url http://127.0.0.1:8765/v1 \
  --model mock-model --runs 10 --cache-compare \
  --json results.json --csv results.csv
```

## Measuring a real endpoint

The key comes from the environment and is only sent as the
`Authorization` header. It is never printed or written to output files.

```bash
export LLM_BASE_URL="https://api.openai.com/v1"   # or http://localhost:8000/v1 for vLLM
export LLM_API_KEY="..."                          # your key, from your shell
export LLM_MODEL="your-model-name"

python3 -m llm_latency bench --runs 20 --cache-compare \
  --system-file examples/long-system.txt \
  --prompt "Summarise the deployment checklist." \
  --json results.json --csv results.csv
```

Or install it: `pip install .` gives you the `llm-latency` command.

## How cold vs warm works

- **Warm** runs repeat the identical system prompt and user prompt, so
  the whole prefix is eligible for reuse.
- **Cold** runs prepend a unique nonce to the very first message. Any
  change at the start of a prefix invalidates the cached entry for
  everything after it, so nothing can be reused. Putting the nonce at
  the end of the prompt would leave the shared system prompt cacheable
  and quietly turn a "cold" run warm, which is the single most common
  way cache benchmarks lie.
- Warmup runs (default 1) are discarded so connection setup and server
  warmup do not pollute the first measured run.

Then read the two signals together: warm TTFT should drop **and**
`cached_tokens` should be greater than zero. A warm speedup with zero
cached tokens is probably server warmup, connection reuse or noise.
If the server does not report `cached_tokens` at all, the report says
"not reported" instead of printing a fake zero.

## Definitions used

| Metric | Definition here |
|---|---|
| TTFT | request send to first streamed chunk carrying generated text (content or reasoning). The empty role chunk many servers send first does not stop the clock. |
| first chunk | request send to first SSE chunk of any kind, reported in JSON/CSV so you can see the role-chunk gap. |
| TPOT | `(total - TTFT) / (output_tokens - 1)` using server-reported usage. If the server sends no usage, it falls back to chunk count and labels the basis `chunks`, because a chunk is not always one token. |
| ITL | gaps between consecutive text chunks, pooled across runs. Shows stalls that TPOT averages away. |
| total | request send to last text chunk. Stream-close time is kept separately as `stream_end_s`. |
| percentiles | linear interpolation between closest ranks (numpy's default method). |

These match the definitions in the
[vLLM benchmarking docs](https://docs.vllm.ai/en/v0.32.0/benchmarking/cli/),
which also warn that metric names are not standardised across tools, so
compare measurement points and formulas, not names.

## Pitfalls this tool is built around

1. **Averaging hides the tail.** One queued request in ten is a p95
   problem and a rounding error in the mean. Hence percentiles, and
   enough runs to make p95 mean something (20+ is a better default
   than 5 for anything you will quote).
2. **Uncontrolled output length.** Total latency and even TPOT noise
   scale with how much the model generates. Fix `max_tokens`, use
   temperature 0, and check `completion_tokens` in the output before
   comparing two runs.
3. **Short prompts never cache.** Providers set minimum cacheable
   prefix lengths (OpenAI's prompt caching guide puts the floor at
   1024 tokens for the models it describes; check the current docs for
   yours). A 200-token system prompt will show zero cached tokens no
   matter how often you repeat it. Use a realistically long prefix,
   like `examples/long-system.txt`, when testing cache behaviour.
4. **Static content must come first.** Cache reuse needs an exact
   prefix match. Timestamps, user names or retrieved documents placed
   before your instructions invalidate everything after them. Stable
   instructions and examples first, variable input last. See the
   [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
   and [Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
   for each provider's rules, and
   [vLLM automatic prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)
   if you self-host.
5. **Concurrency changes the answer.** `--concurrency N` is closed
   loop: at most N requests in flight, a new one starts when one
   finishes. That measures latency at that concurrency, not at a
   fixed arrival rate, and queueing will show up in TTFT first.
6. **Reasoning models stream thinking first.** TTFT then means time to
   first reasoning token, not first answer word. This tool counts
   reasoning deltas as generated text, and says so, rather than
   pretending the answer started.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The suite covers percentile math, SSE parsing with a fake clock (exact
TTFT/TPOT/ITL values, role-chunk handling, usage vs chunk TPOT basis),
and end-to-end runs against the mock server, including the cold/warm
cache comparison and JSON/CSV output.

## Limits

- Chat Completions streaming shape only. Anthropic's native Messages
  API has different cache fields (`cache_read_input_tokens`); measure
  it through an OpenAI-compatible gateway or extend `client.py`.
- Client-side timing includes your network. That is the right number
  for user experience and the wrong number for isolating server
  prefill. For server-side breakdowns use your server's metrics, for
  example vLLM's Prometheus histograms described in the
  [vLLM metrics docs](https://docs.vllm.ai/en/latest/design/metrics/).
- Sequential by default. This is a latency tool, not a load generator.

## License

MIT
