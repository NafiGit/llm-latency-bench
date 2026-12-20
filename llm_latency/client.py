"""Streaming client that timestamps an OpenAI-compatible chat completion.

Timing definitions (client side, monotonic clock):
  ttft_s        request send -> first streamed chunk carrying generated
                text (content or reasoning). This is what a user waits
                through before anything appears.
  first_chunk_s request send -> first SSE data chunk of any kind.
                The gap between this and ttft_s is usually the empty
                role chunk many servers send first.
  total_s       request send -> last chunk carrying generated text.
  stream_end_s  request send -> stream fully closed (includes the
                trailing usage chunk and [DONE]).
  itl_s         gaps between consecutive text chunks.
  tpot_s        (total_s - ttft_s) / (output_tokens - 1) when the server
                reports usage; otherwise estimated from chunk count and
                flagged with tpot_basis="chunks". A chunk is not always
                one token, so the chunk estimate is labelled, never
                silently presented as a token measurement.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field


@dataclass
class RunResult:
    label: str
    ok: bool
    ttft_s: float | None = None
    first_chunk_s: float | None = None
    total_s: float | None = None
    stream_end_s: float | None = None
    tpot_s: float | None = None
    tpot_basis: str | None = None  # "usage" or "chunks"
    itl_s: list = field(default_factory=list)
    text_chunks: int = 0
    output_chars: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None  # None means the server did not report it
    finish_reason: str | None = None
    error: str | None = None
    status: int | None = None

    def to_dict(self):
        return asdict(self)


def _delta_text(choice):
    delta = choice.get("delta") or choice.get("message") or {}
    for key in ("content", "reasoning_content", "reasoning"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _extract_usage(payload, result):
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return
    if isinstance(usage.get("prompt_tokens"), int):
        result.prompt_tokens = usage["prompt_tokens"]
    if isinstance(usage.get("completion_tokens"), int):
        result.completion_tokens = usage["completion_tokens"]
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        result.cached_tokens = details["cached_tokens"]
    # Some servers report cache hits under a top-level key instead.
    if result.cached_tokens is None and isinstance(usage.get("cached_tokens"), int):
        result.cached_tokens = usage["cached_tokens"]


def parse_sse_lines(lines, result, clock=time.perf_counter, start=None):
    """Consume SSE lines, filling timing fields on result.

    Split out from the HTTP code so tests can feed synthetic streams with
    a fake clock and assert exact timings.
    """
    if start is None:
        start = clock()
    last_text_at = None
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        now = clock()
        if result.first_chunk_s is None:
            result.first_chunk_s = now - start
        _extract_usage(payload, result)
        for choice in payload.get("choices") or []:
            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]
            text = _delta_text(choice)
            if not text:
                continue
            if result.ttft_s is None:
                result.ttft_s = now - start
            elif last_text_at is not None:
                result.itl_s.append(now - last_text_at)
            last_text_at = now
            result.total_s = now - start
            result.text_chunks += 1
            result.output_chars += len(text)
    result.stream_end_s = clock() - start
    if result.total_s is None:
        result.total_s = result.stream_end_s
    _finish_tpot(result)
    return result


def _finish_tpot(result):
    if result.ttft_s is None or result.total_s is None:
        return
    decode_s = result.total_s - result.ttft_s
    if result.completion_tokens and result.completion_tokens > 1:
        result.tpot_s = decode_s / (result.completion_tokens - 1)
        result.tpot_basis = "usage"
    elif result.text_chunks > 1:
        result.tpot_s = decode_s / (result.text_chunks - 1)
        result.tpot_basis = "chunks"


def stream_chat(base_url, model, messages, label, api_key=None,
                max_tokens=256, temperature=0.0, timeout=120.0,
                include_usage=True, extra_body=None):
    """Run one streamed chat completion and return a RunResult.

    The API key is passed in by the caller (read from the environment in
    the CLI). It is only ever placed in the Authorization header.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    if extra_body:
        body.update(extra_body)

    result = RunResult(label=label, ok=False)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST")

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result.status = response.status
            parse_sse_lines(response, result, start=start)
    except urllib.error.HTTPError as exc:
        result.status = exc.code
        detail = exc.read().decode("utf-8", "replace")[:500]
        # Some OpenAI-compatible servers reject stream_options. Retry once
        # without it rather than failing the whole benchmark.
        if include_usage and exc.code in (400, 422):
            retry = stream_chat(base_url, model, messages, label,
                                api_key=api_key, max_tokens=max_tokens,
                                temperature=temperature, timeout=timeout,
                                include_usage=False, extra_body=extra_body)
            if retry.ok:
                return retry
        result.error = "HTTP %s: %s" % (exc.code, detail)
        return result
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        result.error = "%s: %s" % (type(exc).__name__, exc)
        return result

    if result.ttft_s is None:
        result.error = "stream ended with no generated text chunks"
        return result
    result.ok = True
    return result
