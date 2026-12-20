import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm_latency.cli import group_summary, main
from llm_latency.client import RunResult, parse_sse_lines, stream_chat
from llm_latency.mock_server import serve
from llm_latency.stats import percentile, summarize


class TestStats(unittest.TestCase):
    def test_percentile_interpolation(self):
        values = list(range(1, 101))
        self.assertAlmostEqual(percentile(values, 50), 50.5)
        self.assertAlmostEqual(percentile(values, 95), 95.05)
        self.assertAlmostEqual(percentile(values, 0), 1)
        self.assertAlmostEqual(percentile(values, 100), 100)

    def test_percentile_empty_and_single(self):
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([7], 95), 7.0)

    def test_summarize_drops_none(self):
        summary = summarize([1.0, None, 3.0])
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["p50"], 2.0)


class TestSseParsing(unittest.TestCase):
    def test_ttft_skips_empty_role_chunk_and_tpot_uses_usage(self):
        ticks = iter([0.10, 0.50, 0.60, 0.70, 0.72, 0.73])
        lines = [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":100,'
            '"completion_tokens":11,'
            '"prompt_tokens_details":{"cached_tokens":90}}}',
            "data: [DONE]",
        ]
        result = RunResult(label="t", ok=False)
        parse_sse_lines(lines, result, clock=lambda: next(ticks), start=0.0)
        self.assertAlmostEqual(result.first_chunk_s, 0.10)
        self.assertAlmostEqual(result.ttft_s, 0.50)  # not the role chunk
        self.assertAlmostEqual(result.total_s, 0.70)
        self.assertEqual(result.itl_s, [0.60 - 0.50, 0.70 - 0.60])
        # (0.70 - 0.50) / (11 - 1), from reported usage, not chunk count
        self.assertAlmostEqual(result.tpot_s, 0.02)
        self.assertEqual(result.tpot_basis, "usage")
        self.assertEqual(result.cached_tokens, 90)
        self.assertEqual(result.finish_reason, "stop")

    def test_tpot_falls_back_to_chunks_and_says_so(self):
        ticks = iter([0.40, 0.50, 0.55])
        lines = [
            'data: {"choices":[{"delta":{"content":"a"}}]}',
            'data: {"choices":[{"delta":{"content":"b"}}]}',
            "data: [DONE]",
        ]
        result = RunResult(label="t", ok=False)
        parse_sse_lines(lines, result, clock=lambda: next(ticks), start=0.0)
        self.assertAlmostEqual(result.tpot_s, 0.10)
        self.assertEqual(result.tpot_basis, "chunks")
        self.assertIsNone(result.cached_tokens)  # not reported, not zero


class TestAgainstMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.state = serve(port=0, first_token_delay=0.25,
                                      cached_first_token_delay=0.03,
                                      token_delay=0.01, output_tokens=10)
        cls.base = "http://127.0.0.1:%d/v1" % cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def messages(self, text):
        return [{"role": "system", "content": "sys " * 50},
                {"role": "user", "content": text}]

    def test_cold_then_warm_cache_hit(self):
        cold = stream_chat(self.base, "mock-model",
                           self.messages("unique question alpha"), "cold")
        warm = stream_chat(self.base, "mock-model",
                           self.messages("unique question alpha"), "warm")
        self.assertTrue(cold.ok, cold.error)
        self.assertTrue(warm.ok, warm.error)
        self.assertGreaterEqual(cold.ttft_s, 0.25)
        self.assertLess(warm.ttft_s, cold.ttft_s)
        self.assertEqual(cold.cached_tokens, 0)
        self.assertGreater(warm.cached_tokens, 0)
        self.assertEqual(warm.completion_tokens, 10)
        self.assertEqual(warm.tpot_basis, "usage")
        self.assertGreater(warm.tpot_s, 0)

    def test_http_error_is_reported_not_raised(self):
        result = stream_chat(self.base, "mock-error",
                             self.messages("boom"), "cold")
        self.assertFalse(result.ok)
        self.assertEqual(result.status, 500)
        self.assertIn("mock failure", result.error)

    def test_cli_cache_compare_writes_json_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_out = os.path.join(tmp, "out.json")
            csv_out = os.path.join(tmp, "out.csv")
            code = main(["bench", "--base-url", self.base,
                         "--model", "mock-model", "--runs", "3",
                         "--warmup", "1", "--cache-compare",
                         "--json", json_out, "--csv", csv_out])
            self.assertEqual(code, 0)
            with open(json_out) as fh:
                payload = json.load(fh)
            self.assertEqual(set(payload["groups"]), {"cold", "warm"})
            self.assertEqual(payload["groups"]["warm"]["ok"], 3)
            self.assertGreater(
                payload["groups"]["warm"]["cached_tokens"]["p50"], 0)
            self.assertEqual(
                payload["groups"]["cold"]["cached_tokens"]["p50"], 0)
            with open(csv_out) as fh:
                rows = fh.read().strip().splitlines()
            self.assertEqual(len(rows), 1 + 6)  # header + 3 cold + 3 warm

    def test_group_summary_shape(self):
        results = [stream_chat(self.base, "mock-model",
                               self.messages("shape check"), "warm")]
        summary = group_summary(results)
        self.assertEqual(summary["ok"], 1)
        self.assertIsNotNone(summary["ttft_s"]["p50"])
        self.assertTrue(summary["cached_tokens_reported"])


if __name__ == "__main__":
    unittest.main()
