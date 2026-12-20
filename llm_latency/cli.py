"""Command line interface.

  llm-latency bench   measure TTFT / TPOT / total latency, optionally
                      comparing a cold (unique prefix every run) group
                      against a warm (identical prefix) group so prompt
                      cache effects show up in the numbers.
  llm-latency mock    run the local mock server for a keyless test run.

Configuration comes from flags or environment variables:
  LLM_BASE_URL   e.g. https://api.openai.com/v1 or http://localhost:8000/v1
  LLM_API_KEY    bearer key (never printed, never written to output files)
  LLM_MODEL      model name as the endpoint expects it
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

from .client import stream_chat
from .stats import summarize

DEFAULT_SYSTEM = (
    "You are a careful assistant. Answer the user request directly and "
    "keep the answer structured. " * 8
)
DEFAULT_PROMPT = "List three things to check before deploying a model server."


def _messages(system, prompt, cold):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    if cold:
        # A unique token at the very start of the first message changes
        # the whole prefix, so a prefix cache cannot reuse anything from
        # earlier runs. Putting the nonce later (say, at the end of the
        # user turn) would leave the shared system prompt cacheable and
        # quietly turn a "cold" run warm.
        messages[0]["content"] = "[run %s] %s" % (
            uuid.uuid4().hex, messages[0]["content"])
    return messages


def run_group(args, label, cold, runs):
    jobs = []
    for _ in range(runs):
        jobs.append(_messages(args.system, args.prompt, cold))

    def one(messages):
        return stream_chat(args.base_url, args.model, messages, label,
                           api_key=args.api_key, max_tokens=args.max_tokens,
                           temperature=args.temperature, timeout=args.timeout)

    if args.concurrency > 1:
        # Closed loop: at most N requests in flight, a new one starts when
        # one finishes. That measures latency under that concurrency, not
        # at a fixed arrival rate. Say so in the report header.
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            return list(pool.map(one, jobs))
    return [one(messages) for messages in jobs]


def group_summary(results):
    ok = [r for r in results if r.ok]
    summary = {
        "runs": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "ttft_s": summarize([r.ttft_s for r in ok]),
        "tpot_s": summarize([r.tpot_s for r in ok]),
        "total_s": summarize([r.total_s for r in ok]),
        "itl_s": summarize([gap for r in ok for gap in r.itl_s]),
        "cached_tokens": summarize([r.cached_tokens for r in ok]),
        "prompt_tokens": summarize([r.prompt_tokens for r in ok]),
        "completion_tokens": summarize([r.completion_tokens for r in ok]),
        "tpot_basis": sorted({r.tpot_basis for r in ok if r.tpot_basis}),
        "cached_tokens_reported": any(r.cached_tokens is not None for r in ok),
    }
    return summary


def _ms(value):
    return "  n/a " if value is None else "%6.1f" % (value * 1000)


def print_report(meta, groups):
    print("endpoint : %s" % meta["base_url"])
    print("model    : %s" % meta["model"])
    print("mode     : %s, concurrency %d, max_tokens %d, temperature %s"
          % (meta["mode"], meta["concurrency"], meta["max_tokens"],
             meta["temperature"]))
    if meta["concurrency"] > 1:
        print("note     : closed-loop load, latency at this concurrency, "
              "not a fixed arrival rate")
    print()
    header = ("%-8s %5s | %-21s | %-21s | %-21s | %s"
              % ("group", "ok", "TTFT ms p50/p95", "TPOT ms p50/p95",
                 "total ms p50/p95", "cached tok p50"))
    print(header)
    print("-" * len(header))
    for label, summary in groups.items():
        cached = summary["cached_tokens"]["p50"]
        cached_text = ("not reported" if not summary["cached_tokens_reported"]
                       else "%.0f" % cached)
        print("%-8s %2d/%-2d | %s / %s        | %s / %s        | %s / %s        | %s"
              % (label, summary["ok"], summary["runs"],
                 _ms(summary["ttft_s"]["p50"]), _ms(summary["ttft_s"]["p95"]),
                 _ms(summary["tpot_s"]["p50"]), _ms(summary["tpot_s"]["p95"]),
                 _ms(summary["total_s"]["p50"]), _ms(summary["total_s"]["p95"]),
                 cached_text))
    print()
    for label, summary in groups.items():
        if summary["tpot_basis"] == ["chunks"]:
            print("%s: TPOT estimated from chunk count, server sent no usage. "
                  "A chunk is not always one token." % label)
    if "cold" in groups and "warm" in groups:
        cold = groups["cold"]["ttft_s"]["p50"]
        warm = groups["warm"]["ttft_s"]["p50"]
        if cold and warm:
            print("median TTFT cold %.1f ms vs warm %.1f ms (%.1f%% lower warm)"
                  % (cold * 1000, warm * 1000, 100 * (cold - warm) / cold))
            print("Read that together with cached_tokens. A warm speedup "
                  "with zero cached tokens is probably server warmup or "
                  "noise, not a prompt cache hit.")


def write_outputs(args, meta, groups, all_results):
    if args.json_out:
        payload = {"meta": meta, "groups": groups,
                   "runs": [r.to_dict() for r in all_results]}
        with open(args.json_out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print("wrote %s" % args.json_out)
    if args.csv_out:
        fields = ["label", "ok", "ttft_s", "first_chunk_s", "total_s",
                  "stream_end_s", "tpot_s", "tpot_basis", "text_chunks",
                  "prompt_tokens", "completion_tokens", "cached_tokens",
                  "finish_reason", "status", "error"]
        with open(args.csv_out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for result in all_results:
                row = result.to_dict()
                writer.writerow({k: row.get(k) for k in fields})
        print("wrote %s" % args.csv_out)


def cmd_bench(args):
    if not args.base_url:
        print("error: set --base-url or LLM_BASE_URL", file=sys.stderr)
        return 2
    if not args.model:
        print("error: set --model or LLM_MODEL", file=sys.stderr)
        return 2
    if args.system_file:
        args.system = open(args.system_file).read()
    if args.prompt_file:
        args.prompt = open(args.prompt_file).read()

    # Warmup runs use the warm prompt so connection setup, TLS and server
    # warmup do not pollute the first measured run. They are discarded.
    for _ in range(args.warmup):
        stream_chat(args.base_url, args.model,
                    _messages(args.system, args.prompt, cold=False),
                    "warmup", api_key=args.api_key,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature, timeout=args.timeout)

    plan = []
    if args.cache_compare:
        plan = [("cold", True), ("warm", False)]
        mode = "cold vs warm cache comparison"
    else:
        plan = [("warm", False)]
        mode = "repeated identical prompt (warm)"
    if args.unique_prompt:
        plan = [("cold", True)]
        mode = "unique prefix every run (cold)"

    groups = {}
    all_results = []
    for label, cold in plan:
        results = run_group(args, label, cold, args.runs)
        all_results.extend(results)
        groups[label] = group_summary(results)
        for result in results:
            if not result.ok:
                print("%s run failed: %s" % (label, result.error),
                      file=sys.stderr)

    meta = {"base_url": args.base_url, "model": args.model, "mode": mode,
            "concurrency": args.concurrency, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "runs_per_group": args.runs,
            "warmup_runs": args.warmup}
    print_report(meta, groups)
    write_outputs(args, meta, groups, all_results)
    return 0 if any(g["ok"] for g in groups.values()) else 1


def cmd_mock(args):
    from .mock_server import serve
    server, _state = serve(host=args.host, port=args.port,
                           first_token_delay=args.first_token_delay,
                           cached_first_token_delay=args.cached_first_token_delay,
                           token_delay=args.token_delay,
                           output_tokens=args.output_tokens)
    print("mock OpenAI-compatible server on http://%s:%d/v1 (model: mock-model)"
          % (args.host, args.port))
    print("Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="llm-latency",
        description="Measure TTFT, TPOT and prompt-cache effects on any "
                    "OpenAI-compatible streaming endpoint.")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("bench", help="run a latency benchmark")
    bench.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL"),
                       help="e.g. https://api.openai.com/v1 (env LLM_BASE_URL)")
    bench.add_argument("--api-key", default=os.environ.get("LLM_API_KEY"),
                       help="bearer key; prefer the LLM_API_KEY env var so "
                            "it stays out of shell history")
    bench.add_argument("--model", default=os.environ.get("LLM_MODEL"),
                       help="model name (env LLM_MODEL)")
    bench.add_argument("--system", default=DEFAULT_SYSTEM)
    bench.add_argument("--system-file", help="read the system prompt from a file")
    bench.add_argument("--prompt", default=DEFAULT_PROMPT)
    bench.add_argument("--prompt-file", help="read the user prompt from a file")
    bench.add_argument("--runs", type=int, default=10,
                       help="measured runs per group (default 10)")
    bench.add_argument("--warmup", type=int, default=1,
                       help="discarded warmup runs (default 1)")
    bench.add_argument("--max-tokens", type=int, default=128)
    bench.add_argument("--temperature", type=float, default=0.0)
    bench.add_argument("--timeout", type=float, default=120.0)
    bench.add_argument("--concurrency", type=int, default=1,
                       help="closed-loop concurrency (default 1, sequential)")
    bench.add_argument("--cache-compare", action="store_true",
                       help="run a cold group (unique prefix each run) and "
                            "a warm group (identical prefix) and compare")
    bench.add_argument("--unique-prompt", action="store_true",
                       help="only cold runs, unique prefix every run")
    bench.add_argument("--json", dest="json_out", help="write full results as JSON")
    bench.add_argument("--csv", dest="csv_out", help="write per-run results as CSV")
    bench.set_defaults(func=cmd_bench)

    mock = sub.add_parser("mock", help="run the local mock streaming server")
    mock.add_argument("--host", default="127.0.0.1")
    mock.add_argument("--port", type=int, default=8765)
    mock.add_argument("--first-token-delay", type=float, default=0.30)
    mock.add_argument("--cached-first-token-delay", type=float, default=0.05)
    mock.add_argument("--token-delay", type=float, default=0.02)
    mock.add_argument("--output-tokens", type=int, default=24)
    mock.set_defaults(func=cmd_mock)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
