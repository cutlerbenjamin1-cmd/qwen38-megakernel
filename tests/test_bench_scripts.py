"""Tests of the benchmark scripts (bench/*.py, bench/suite/*.py) without a GPU, a model or a server of the engine: the
request parameters they send and the numbers they derive, on canned engine output and stub servers."""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(rel, name):
    """a bench script as a module (its main() not run)"""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel.split("/")))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(spec.origin))  # (the suite's clients import common from their directory)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.dirname(spec.origin))
    return mod


def stub(d, name, src):
    """an executable #! Python script in d"""
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(f"#!{sys.executable}\n{src}")
    os.chmod(p, 0o755)
    return p


# qwen38_mk's decode line for a run of 1023 tokens after the first in 7 s (seed 1000), 511 in 4 s (seed 1001): the rates
# as the CLI rounds them
STUB_THINK_CLI = r'''
import sys
seed = sys.argv[sys.argv.index("--seed") + 1]
n, s = (1023, 7.0) if seed == "1000" else (511, 4.0)
sys.stderr.write("[mk] prompt 40 tok in 0.050 s (800.0 tok/s)\n[mk] decode %d tok in %.3f s = %.2f tok/s | cycles 300, "
                 "accepted 600/900 drafts (66.7%%), 3.41 tok/cycle\n" % (n, s, n / s))
'''


@unittest.skipIf(os.name == "nt", "the stub engines run as #! scripts")
class ThinkBenchTests(unittest.TestCase):
    def test_the_token_weighted_rate_takes_the_measured_decode_time(self) -> None:
        tb = load("bench/think_bench.py", "think_bench")
        with tempfile.TemporaryDirectory() as d:
            tb.MK, tb.TMP = stub(d, "qwen38_mk", STUB_THINK_CLI), d
            res = tb.run_mk(["a prompt"], 2, 1024, 4)
        # a run's tokens count the first one, as llama-server's predicted_n does (1024 and 512); its time is the CLI's
        # decode time (7 s and 4 s), not (decoded + 1) / rate
        self.assertEqual([res[(0, s)]["n"] for s in (0, 1)], [1024, 512])
        self.assertAlmostEqual(tb.tok_weighted(res), 1536 / 11.0, delta=0.005)
        self.assertAlmostEqual(tb.tok_weighted({(0, 0): {"n": 300, "tps": 150.0, "sec": 2.0}}), 150.0)


class StreamStub(BaseHTTPRequestHandler):
    """a streamed chat completion of TOKENS content chunks, DELAY s apart, then the timings chunk (predicted_n)"""
    TOKENS, DELAY = 6, 0.02

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _ in range(self.TOKENS):
            time.sleep(self.DELAY)
            self.wfile.write(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n')
            self.wfile.flush()
        self.wfile.write(b'data: {"choices": [{"delta": {}}], "timings": {"predicted_n": %d}}\n\ndata: [DONE]\n\n' % self.TOKENS)


class ParallelClientTests(unittest.TestCase):
    def test_the_span_rate_divides_all_tokens_by_the_concurrent_span(self) -> None:
        pc = load("bench/suite/parallel_client.py", "parallel_client")
        # (tokens, decode s, first token s, chunk times, end): decoding 10.0-12.0 and 10.5-11.5
        rate, s = pc.span([(100, 2.0, 0.5, [], 12.0), (50, 1.0, 0.7, [], 11.5)])
        self.assertEqual((rate, s), (75.0, 2.0))  # (the total decode, open-jet's sum of the rates: 50 + 50 = 100)

    def test_the_totals_carry_the_span_rate_and_the_summary_shows_it(self) -> None:
        pc = load("bench/suite/parallel_client.py", "parallel_client")
        sm = load("bench/suite/summarize.py", "suite_summarize")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), StreamStub)  # (a port of the system's choosing)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                out = os.path.join(d, "parallel.jsonl")
                argv = ["parallel_client.py", "--url", f"http://127.0.0.1:{srv.server_address[1]}", "--label", "stub",
                        "--out", out, "--n", "2", "--tests", "short", "--gpu", "none"]
                with unittest.mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as printed:
                    pc.main()
                with open(out, encoding="utf-8") as f:
                    recs = [json.loads(ln) for ln in f]
                with unittest.mock.patch.object(sys, "argv", ["summarize.py", out]), \
                        contextlib.redirect_stdout(io.StringIO()) as table:
                    sm.main()
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertIn("over the span", printed.getvalue())
        totals = [r for r in recs if r["test"] == "short_total"]
        self.assertEqual(len(totals), 2)
        for t in totals:
            reqs = [r for r in recs if r["test"] == "short" and r["rep"] == t["rep"]]
            self.assertEqual(len(reqs), 2)
            # the span holds every request's decode; the rate is all their tokens over it
            self.assertGreaterEqual(t["span_s"] + 0.002, max(r["decode_s"] for r in reqs))
            want = sum(r["tokens"] for r in reqs) / t["span_s"]
            self.assertAlmostEqual(t["span_tps"], want, delta=0.01 * want)  # (span_s is rounded to 1 ms)
            self.assertAlmostEqual(t["tps"], sum(r["tps"] for r in reqs), delta=0.2)
        self.assertIn("| short prompts, total decode, 2 at once (tok/s) |", table.getvalue())
        self.assertIn("| short prompts, tokens over the concurrent span, 2 at once (tok/s) |", table.getvalue())


class SuiteQuestionTests(unittest.TestCase):
    def test_each_set_asks_for_its_answer_length(self) -> None:
        C = load("bench/suite/common.py", "suite_common")
        item = {"question": "q", "category": "law", "options": ["a", "b", "c"], "labels": ["A", "B"], "texts": ["x", "y"],
                "problem": "p", "prompt": "def f():\n", "context": "c", "choice_A": "1", "choice_B": "2", "choice_C": "3",
                "choice_D": "4"}
        got = {name: fn(item)[1:] for name, fn in C.QA_SETS}
        # (max_tokens, thinking): MMLU-Pro 4,096, so that a reply gets to its choice (1,024 cuts about a third of them)
        self.assertEqual(got, {"gsm8k": (768, False), "mmlu_pro": (4096, False), "arc_c": (8, False), "math500": (1536, False),
                               "humaneval": (768, False), "niah": (64, False), "longbench_v2": (128, False),
                               "math500_think": (8192, True)})


if __name__ == "__main__":
    unittest.main()
