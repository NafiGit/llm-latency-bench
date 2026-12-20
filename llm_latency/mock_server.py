"""A local OpenAI-compatible mock streaming server.

It exists so the benchmark (and its tests) can run end to end with no API
key and no network. It simulates the two effects that matter here:

  * a first-token delay (prefill) followed by per-token decode delays;
  * a prefix cache: when the exact same prompt prefix is seen again, the
    first-token delay drops and usage reports cached_tokens.

The delays are configurable and deliberately visible, so a run against
the mock shows clearly whether TTFT, TPOT and cache reporting are being
measured at all. Numbers from the mock say nothing about any real model.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MockState:
    def __init__(self, first_token_delay=0.30, cached_first_token_delay=0.05,
                 token_delay=0.02, output_tokens=24):
        self.first_token_delay = first_token_delay
        self.cached_first_token_delay = cached_first_token_delay
        self.token_delay = token_delay
        self.output_tokens = output_tokens
        self.seen_prefixes = set()
        self.lock = threading.Lock()
        self.requests = 0


def _prompt_text(messages):
    parts = []
    for message in messages or []:
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test output clean
            pass

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._json(200, {"object": "list",
                                 "data": [{"id": "mock-model", "object": "model"}]})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": {"message": "invalid json"}})
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            if body.get("model") == "mock-error":
                return self._json(500, {"error": {"message": "mock failure"}})

            prompt = _prompt_text(body.get("messages"))
            # Cache key is a hash of the prompt prefix, like a real prefix
            # cache: any change early in the prompt is a different entry.
            prefix_key = hashlib.sha256(prompt[:2000].encode()).hexdigest()
            prompt_tokens = max(1, len(prompt.split()))
            with state.lock:
                state.requests += 1
                cached = prefix_key in state.seen_prefixes
                state.seen_prefixes.add(prefix_key)

            max_tokens = body.get("max_tokens") or state.output_tokens
            n_tokens = min(state.output_tokens, max_tokens)
            delay = (state.cached_first_token_delay if cached
                     else state.first_token_delay)
            cached_tokens = int(prompt_tokens * 0.9) if cached else 0

            if not body.get("stream"):
                time.sleep(delay + state.token_delay * n_tokens)
                return self._json(200, {
                    "id": "chatcmpl-mock", "object": "chat.completion",
                    "model": body.get("model", "mock-model"),
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant",
                                             "content": " ".join(["token"] * n_tokens)}}],
                    "usage": self._usage(prompt_tokens, n_tokens, cached_tokens),
                })

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            # Empty role chunk first, as many real servers send. A correct
            # TTFT measurement must not stop the clock here.
            self._sse({"choices": [{"index": 0, "delta": {"role": "assistant"},
                                    "finish_reason": None}]})
            time.sleep(delay)
            for i in range(n_tokens):
                if i:
                    time.sleep(state.token_delay)
                self._sse({"choices": [{"index": 0,
                                        "delta": {"content": "token "},
                                        "finish_reason": None}]})
            self._sse({"choices": [{"index": 0, "delta": {},
                                    "finish_reason": "stop"}]})
            if (body.get("stream_options") or {}).get("include_usage"):
                self._sse({"choices": [],
                           "usage": self._usage(prompt_tokens, n_tokens,
                                                cached_tokens)})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        @staticmethod
        def _usage(prompt_tokens, completion_tokens, cached_tokens):
            return {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            }

        def _sse(self, payload):
            payload.setdefault("id", "chatcmpl-mock")
            payload.setdefault("object", "chat.completion.chunk")
            payload.setdefault("model", "mock-model")
            self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
            self.wfile.flush()

        def _json(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def serve(host="127.0.0.1", port=8765, **state_kwargs):
    """Start the mock server; returns (server, state). Caller shuts down."""
    state = MockState(**state_kwargs)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state
