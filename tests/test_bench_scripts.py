"""Tests of the benchmark scripts (bench/*.py, bench/suite/*.py) without a GPU, a model or a server of the engine: the
request parameters they send and the numbers they derive, on canned engine output and stub servers."""
import contextlib
import ctypes
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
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


# qwen38_mk for bench.py: logs its command line (one JSON line per run to STUB_LOG); a --batch job writes the ids and the
# decode line to <prefix>.out / .err, 1 tok/s for the warm-up job's prefix, 100 for the others
STUB_BENCH_CLI = r'''
import json, os, shlex, sys
argv = sys.argv[1:]
jobs = [shlex.split(ln) for ln in open(argv[argv.index("--batch") + 1], encoding="utf-8")] if "--batch" in argv else []
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps({"argv": argv, "jobs": jobs}) + "\n")
for job in jobs:
    prefix = job[job.index("-o") + 1]
    tps = 1.0 if os.path.basename(prefix) == "warmup" else 100.0
    with open(prefix + ".out", "w") as o, open(prefix + ".err", "w") as e:
        o.write("IN_IDS: 1 2\nIDS: 7 8 9\n")
        e.write("[mk] decode 50 tok in %.3f s = %.2f tok/s | cycles 20, accepted 30/40 drafts (75.0%%), 2.50 tok/cycle\n"
                % (50 / tps, tps))
'''

# llama-server for bench.py: /health, and /completion with 1 tok/s for its first request (the warm-up), 50 for the
# others; logs each request's body (STUB_LOG)
STUB_LLAMA = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port, n = int(sys.argv[sys.argv.index("--port") + 1]), [0]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.send({"status": "ok"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(os.environ["STUB_LOG"], "a") as f:
            f.write(json.dumps({"argv": sys.argv[1:], "body": body}) + "\n")
        n[0] += 1
        self.send({"content": "x", "tokens": [1], "timings": {"predicted_n": 10, "predicted_per_second": 1.0 if n[0] == 1 else 50.0,
                                                              "draft_n": 4, "draft_n_accepted": 2}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@unittest.skipIf(os.name == "nt", "the stub engines run as #! scripts")
class BenchPyTests(unittest.TestCase):
    def run_bench(self, d, *argv):
        bp = load("bench/bench.py", "bench_py")
        bp.MK, bp.LLAMA_SERVER = stub(d, "qwen38_mk", STUB_BENCH_CLI), stub(d, "llama-server", STUB_LLAMA)
        shutil.copy(os.path.join(ROOT, "bench", "prompts.txt"), d)
        bp.HERE = d  # (the prompts, and llama_server.log out of the checkout)
        log = os.path.join(d, "log.jsonl")
        with unittest.mock.patch.dict(os.environ, {"STUB_LOG": log}), \
                unittest.mock.patch.object(sys, "argv", ["bench.py", *argv, "--model", os.path.join(d, "m.gguf")]), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            bp.main()
        with open(log, encoding="utf-8") as f:
            return bp, [json.loads(ln) for ln in f], printed.getvalue()

    def test_the_cli_side_runs_the_q8_cache_in_one_process_after_a_warm_up(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bp, runs, printed = self.run_bench(d, "mk", "--draft-vocab", "dv.bin", "--reps", "2",
                                               "--dump", os.path.join(d, "dump"))
            with open(os.path.join(d, "dump", "mk_p3.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"tokens": [7, 8, 9]})
            ps = bp.prompts()
        self.assertEqual(len(ps), 4)
        self.assertEqual(len(runs), 1, runs)  # (one model load for every prompt)
        argv, jobs = runs[0]["argv"], runs[0]["jobs"]
        self.assertEqual(argv[argv.index("--kv") + 1], "q8")  # (as llama-server's -ctk / -ctv q8_0: up to 7 drafts)
        self.assertEqual(argv[argv.index("-c") + 1], "8192")
        self.assertEqual(argv[argv.index("--draft-vocab") + 1], "dv.bin")
        self.assertEqual([j[j.index("-p") + 1] for j in jobs], [ps[0]] + [p for p in ps for _ in range(2)])
        self.assertEqual(os.path.basename(jobs[0][jobs[0].index("-o") + 1]), "warmup")
        for j in jobs:  # (the depth of llama-server's side by default: 2)
            self.assertEqual((j[j.index("-d") + 1], j[j.index("-n") + 1]), ("2", "512"))
        self.assertIn("mk draft=2 warm-up: 50 tok", printed)
        self.assertIn("mk draft=2: mean 100.00 tok/s", printed)  # (the warm-up not counted)

    def test_a_batch_argument_keeps_quotes_and_backslashes(self) -> None:
        bp = load("bench/bench.py", "bench_py")
        s = 'say "hi" to C:\\dir\\ and \\"q\\" \'x\''
        self.assertEqual(bp.batch_arg(s)[0] + bp.batch_arg(s)[-1], '""')
        # (qwen38_mk's split_line: inside "...", a backslash escapes " and \ only, as POSIX shell quoting does for these)
        self.assertEqual(shlex.split(bp.batch_arg(s)), [s])

    def test_the_server_side_warms_up_once_at_the_same_depth(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as d:
            bp, reqs, printed = self.run_bench(d, "llama", "--port", str(port))
            ps = bp.prompts()
        self.assertEqual([r["body"]["prompt"] for r in reqs], [bp.chat(p) for p in [ps[0]] + ps])
        argv = reqs[0]["argv"]
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "2")
        self.assertEqual((argv[argv.index("-ctk") + 1], argv[argv.index("-c") + 1]), ("q8_0", "8192"))
        self.assertIn("llama spec=2: mean 50.00 tok/s", printed)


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


class ChatStub(BaseHTTPRequestHandler):
    """a chat completion server that keeps the request bodies: 100 tokens in 1 s for a prompt behind code, in 2 s behind the
    story, 60 of 120 drafts accepted; the reply is half code with thinking off, thinking alone with it on"""
    bodies = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.bodies.append(body)
        off = body.get("chat_template_kwargs", {}).get("enable_thinking") is False
        msg = {"content": "ab\n```\ncd\n```"} if off else {"content": "", "reasoning_content": "hm"}
        ms = 2000.0 if body["messages"][0]["content"].startswith("A TOLERABLE WINTER") else 1000.0
        data = json.dumps({"choices": [{"message": msg, "finish_reason": "length"}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 5}},
                           "timings": {"prompt_ms": 1.0, "predicted_n": 100, "predicted_ms": ms, "draft_n": 120,
                                       "draft_n_accepted": 60}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class SpeedClientTests(unittest.TestCase):
    """the code and prose lines of speed_client.py and their rows in summarize.py"""

    def run_client(self, d, mode):
        sc, sm = load("bench/suite/speed_client.py", "speed_client"), load("bench/suite/summarize.py", "suite_summarize")
        os.makedirs(os.path.join(d, "prompts"))
        man = sc.C.load_manifest()
        # (small stand-ins: the built code prompt is a download, and these tests do not depend on the story's text)
        story = "A TOLERABLE WINTER\n\n" + "\n\n".join(f"Paragraph {i} of the story." for i in range(9)) + "\n"
        for name, text, cut in (("pf101k", sc.C.load_prompt(d, "pf38k") + "more code", None), ("prose11k", story, 60),
                                ("prose38k", story, 120), ("prose101k", story, None)):
            fn = "story.txt" if name.startswith("prose") else name + ".txt"
            with open(os.path.join(d, "prompts", fn), "w", encoding="utf-8", newline="") as f:
                f.write(text)
            man["prompts"][name] = {"where": "data", "file": "prompts/" + fn, "cut": cut, "sha256": sc.C.text_sha(text[:cut])}
        ChatStub.bodies = []
        srv = ThreadingHTTPServer(("127.0.0.1", 0), ChatStub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        out = os.path.join(d, "speed.jsonl")
        try:
            with unittest.mock.patch.object(sc.C, "load_manifest", lambda: man), contextlib.redirect_stdout(io.StringIO()), \
                    unittest.mock.patch.object(sys, "argv", ["speed_client.py", "--url", f"http://127.0.0.1:{srv.server_address[1]}",
                                                             "--label", "L", "--out", out, "--data", d, "--gpu", "none", "--mode", mode]):
                sc.main()
        finally:
            srv.shutdown()
            srv.server_close()
        with open(out, encoding="utf-8") as f:
            recs = [json.loads(ln) for ln in f]
        with unittest.mock.patch.object(sys, "argv", ["summarize.py", out, "--col", "L"]), \
                contextlib.redirect_stdout(io.StringIO()) as table:
            sm.main()
        return sc, [r for r in recs if "prompt_tokens" in r], list(ChatStub.bodies), table.getvalue()

    def test_every_depth_has_a_code_line_and_a_prose_line(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sc, recs, bodies, table = self.run_client(d, "all")
        self.assertEqual(len(recs), len(bodies))
        by = {r["test"]: (r, b) for r, b in zip(recs, bodies)}
        lines = [r["test"] for r in recs if r["test"].startswith("line_")]
        want = {f"line_{k}_{dep}_{m}_q{i}" for k in ("code", "prose") for dep, m in
                (("11k", "greedy"), ("38k", "greedy"), ("38k", "sampled"), ("101k", "greedy"), ("101k", "sampled")) for i in range(3)}
        self.assertEqual((len(lines), set(lines)), (30, want))
        for t in lines:
            _, kind, depth, mode, q = t.split("_")
            r, b = by[t]
            self.assertEqual(b["max_tokens"], 512)
            self.assertEqual((b["temperature"], b.get("seed")), (0.0, None) if mode == "greedy" else (1.0, 11))
            self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": False})
            # a line's requests differ behind their document only, and a deeper one begins with the document before it
            text, task = b["messages"][0]["content"], sc.LINES[kind][int(q[1])] + sc.LINE_FORM[kind]
            self.assertTrue(text.endswith("\n\n" + task))
            doc = text[:-len(task) - 2]
            self.assertTrue(by[f"line_{kind}_101k_greedy_q0"][1]["messages"][0]["content"].startswith(doc))
            self.assertEqual(r["tok_per_cycle"], 2.54)  # (99 tokens after the prompt's in 39 cycles)
            self.assertEqual((r["think_share"], r["code_share"]), (0.0, 0.5))
        # the deep code lines run behind the older request that has read their context; nothing runs between the follow-up turn
        # and pf38k, whose read from an empty cache is a row
        names = [r["test"] for r in recs]
        for before, after in (("followup_turn2", "long_pf38k"), ("long_pf38k", "line_code_38k_greedy_q0"),
                              ("long_pf101k", "line_code_101k_greedy_q0"), ("long_pf101k_fresh", "line_code_11k_greedy_q0")):
            self.assertEqual(names[names.index(before) + 1], after)
        self.assertIn("| decode at 101.6k context, code, greedy (tok/s) | 100.0 |", table)
        self.assertIn("| decode at 101.6k context, prose, greedy (tok/s) | 50.0 |", table)
        self.assertIn("| decode at 38k context, prose, sampled (tok/s) | 50.0 |", table)
        self.assertIn("| decode at 38k context, code, greedy | 2.54, 50.0%; 50% |", table)

    def test_the_lines_alone_and_a_file_without_them(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _, recs, _, _ = self.run_client(d, "lines")
        self.assertEqual({r["test"].split("_")[0] for r in recs}, {"warmup", "line"})
        self.assertEqual(sum(r["test"].startswith("line_") for r in recs), 30)
        with tempfile.TemporaryDirectory() as d:
            _, _, _, table = self.run_client(d, "edit")
        self.assertIn("| decode at 38k context, one reply about code (tok/s) | - |", table)
        self.assertNotIn("prose", table)

    def test_the_contexts_of_a_depth_have_the_same_number_of_tokens(self) -> None:
        C = load("bench/suite/common.py", "suite_common")
        man = C.load_manifest()["prompts"]
        if not man["prose101k"]["sha256"]:
            self.skipTest("the story is not in the manifest yet")
        for depth, code in (("11k", 11516), ("38k", 38049), ("101k", 101247)):
            self.assertLess(abs(man[f"prose{depth}"]["tokens"] / code - 1), 0.01, depth)
            C.load_prompt(C.DATA, f"prose{depth}")  # (its hash)
        text = C.load_prompt(C.DATA, "prose101k")
        self.assertTrue(text.isascii())
        paras = [p for p in text.split("\n\n") if len(p) > 60]
        self.assertEqual(len(paras), len(set(paras)))  # (nothing a copy draft could take from an earlier place)


class DocGapTests(unittest.TestCase):
    def test_no_doc_has_a_gap_left(self) -> None:
        """@NAME@ marks a number that a full run fills in: a skip here, so a failure in the CI (MK_TESTS_NO_SKIP=1)"""
        gaps = []
        for rel in ("README.md", "docs/BENCHMARKS.md", "bench/suite/README.md"):
            with open(os.path.join(ROOT, *rel.split("/")), encoding="utf-8") as f:
                gaps += [f"{rel}: {g}" for g in re.findall(r"@[A-Z_]{3,}@", f.read())]
        if gaps:
            self.skipTest("; ".join(gaps))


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


class FakeCopyLib:
    """the C API calls copy_client.Eng.run makes, on a scripted reply: (tokens emitted, T verified) per step, end of
    generation = token 2; mk_stats2: cycles, drafted, accepted, last T, 0, 0, 0, lookup cycles / drafts / accepted"""

    def __init__(self, steps):
        self.steps, self.i, self.st = steps, 0, [0] * 11

    def mk_reset(self, h):
        self.i = 0

    def mk_prefill(self, h, arr, n):
        return 100

    def mk_is_eog(self, h, tok):
        return int(tok == 2)

    def mk_step(self, h, buf, cap):
        toks, T = self.steps[self.i]
        self.i += 1
        for j, t in enumerate(toks):
            buf[j] = t
        acc = len(toks) - 1
        self.st[0] += 1
        self.st[1] += T - 1
        self.st[2] += acc
        self.st[3] = T
        if T > 8:  # (a lookup cycle in this script)
            self.st[7] += 1
            self.st[8] += T - 1
            self.st[9] += acc
        return len(toks)

    def mk_stats2(self, h, out, cap):
        n = min(cap, len(self.st))
        for j in range(n):
            out[j] = self.st[j]
        return n

    def mk_state_digest(self, h, out, cap):  # (self.dg: the words)
        if out:
            for j in range(min(cap, len(self.dg))):
                out[j] = self.dg[j]
        return len(self.dg)


class CopyClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = load("bench/suite/copy_client.py", "copy_client")
        cls.src = cls.cc.C.load_prompt(cls.cc.C.DATA, "pf38k")

    def eng(self, steps):
        e = object.__new__(self.cc.Eng)
        e.L, e.h, e.buf = FakeCopyLib(steps), 1, (ctypes.c_int * 64)()
        return e

    def test_a_request_counts_its_cycles_and_stops_at_the_end_of_generation(self) -> None:
        e = self.eng([([5, 6, 7], 8), ([8] * 15 + [9], 16), ([10, 2, 11], 16), ([12], 1)])
        out, _, dec, cyc, wide, s0, s1 = e.run([1, 2, 3], 1000)
        self.assertEqual(out, [100, 5, 6, 7] + [8] * 15 + [9, 10, 2])  # (the token after the end is not part of the reply)
        self.assertEqual((cyc, wide), (3, 2))
        self.assertEqual([b - a for a, b in zip(s0, s1)][7:10], [2, 30, 17])
        out, *_ = e.run([1, 2, 3], 6)  # (the token limit counts the prefill's token)
        self.assertEqual(out, [100, 5, 6, 7, 8, 8])

    def test_the_workloads_are_what_the_docstring_says(self) -> None:
        w = self.cc.workloads(self.src, self.cc.TESTS)
        self.assertEqual([(t, i) for t, i, _, _ in w], [("verbatim", 0), ("edit", 0), ("edit", 1), ("quote", 0), ("revert", 0)] +
                         [("short", i) for i in range(4)] + [("long", 0)])
        lines = self.src.split("\n")
        verbatim = w[0][2]
        self.assertIn("\n".join(lines[:60]), verbatim)
        self.assertAlmostEqual(len(verbatim) / 2.63, 25000, delta=500)  # (~25k tokens)
        for _, _, text, _ in w[1:3]:  # (the line to insert before occurs once in its file)
            target = text.split("directly before the line `")[1].split("`. Reply")[0]
            body = text.split("```cpp\n")[1].split("\n```")[0].split("\n")
            self.assertEqual([ln.strip() for ln in body].count(target), 1)
            self.assertAlmostEqual(len("\n".join(body)) / 2.63, 1024, delta=60)
        self.assertIn("__device__ void main_control(", w[3][2])
        r = self.cc.line_slice(lines, 1336, 2700)
        m, diff = self.cc.revert_case(r)
        self.assertEqual(sum(ln.startswith("@@") for ln in diff), 3)
        self.assertEqual((len(m), sum(a != b for a, b in zip(r, m)) > 0), (len(r), True))
        self.assertIn("\n".join(m), w[4][2])
        self.assertIn("\n".join(diff), w[4][2])

    def test_the_kv_row_digest_takes_each_slots_rows_before_the_cut(self) -> None:
        e = self.eng([])
        n, slots, heads = 6, 3, 2  # (row hash of slot s, side b, head g, position p: 1000 s + 100 b + 10 g + p)
        rows = [1000 * s + 100 * b + 10 * g + p for s in range(slots) for b in range(2) for g in range(heads) for p in range(n)]
        e.L.dg = [0x4d4b444701, n, 0, 0, n, slots, heads, 16] + rows
        got = e.kv_rows(4)
        self.assertEqual(len(got), slots)
        for s in range(slots):
            want = hashlib.sha256(b"".join(
                (1000 * s + 100 * b + 10 * g + p).to_bytes(8, "little") for b in range(2) for g in range(heads) for p in range(4)))
            self.assertEqual(got[s], want.hexdigest())
        self.assertIsNone(e.kv_rows(7))  # (not committed that far)

    def test_the_table_flags_a_reply_that_differs(self) -> None:
        base = dict(test="verbatim", item=0, rep=0, n=1000, dec_s=2.0, cycles=100, drafted=700, accepted=650, wide=10)
        recs = [dict(base, label="off", cp_cycles=None, cp_drafted=None, cp_accepted=None, ids_sha="a"),
                dict(base, label="on", cp_cycles=80, cp_drafted=1000, cp_accepted=950, ids_sha="a")]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "copy.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write("".join(json.dumps(r) + "\n" for r in recs))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.cc.table([p]), 0)
            self.assertRegex(out.getvalue(), r"on +verbatim +500\.0 +10\.00 +20\.00 +92\.9% +10\.0% +80\.0% +95\.0% +1")
            self.assertIn("every label gave the same ids", out.getvalue())
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(recs[1], label="bad", ids_sha="b")) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.cc.table([p]), 1)
            self.assertIn("DIFFER: verbatim 0 rep 0: bad against off", out.getvalue())
            with open(p, "w", encoding="utf-8") as f:  # (the same ids, another MTP slot row digest)
                f.write("".join(json.dumps(dict(r, kv_sha=["a", "m" + r["label"]])) + "\n" for r in recs))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(self.cc.table([p]), 1)
            self.assertIn("KV ROWS DIFFER: verbatim 0 rep 0: on against off, slots [1]", out.getvalue())


# The benches of `make check` compile engine code they do not hold whole: kvattn_bench.cu the attention kernels cut out of
# qwen38_mk.cu (bench/kvattn_gen.py), wvgemm_bench.cu the dp4a GEMVs (bench/wv_extract.py), attn_bench.cu prefill_attn.cuh
# after its copies of the engine's helpers (bench/attn_copies.py), mmq_bench.cu prefill_gemm.cuh. An engine function that
# such code calls and the bench's compiled text does not define stops `make check` from compiling, which only nvcc would
# show: these checks find it without a compiler.
ENGINE_SRC = ("qwen38_mk.cu", "mk_shared.cuh", "prefill.cuh", "prefill_gemm.cuh", "prefill_attn.cuh", "prefill_row.cuh", "wv.cuh",
              "wv_dev.cuh", "kvrow.cuh", "attn_row.cuh", "mtp_attn.cuh", "sketch.cuh")
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"(?:\.\./)?([\w.]+)"', re.M)
_TPL = r"template\s*<[^;{}()]*?>\s*"
# the engine's device functions: defined or declared at column 0; what a bench defines: any function, or a macro with
# arguments; a call: a name, template arguments maybe, then "("
ENGINE_FN = re.compile(r"^(?:" + _TPL + r")?(?:static\s+)?__device__\b[^;{=]*?\b([A-Za-z_]\w*)\s*\(", re.M)
ANY_FN = re.compile(r"^\s*(?:" + _TPL + r")?(?:(?:static|inline)\s+)*(?:__device__|__host__|__global__)\b[^;{=]*?"
                    r"\b([A-Za-z_]\w*)\s*\(|^\s*#\s*define\s+([A-Za-z_]\w*)\(", re.M)
CALL = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^<>;(){}]*(?:<[^<>;(){}]*>[^<>;(){}]*)*>)?\s*\(")
INT_MACRO = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)[ \t]+(-?\d+)\b", re.M)
PP = re.compile(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b\s*(.*)$")


def read(rel):
    with open(os.path.join(ROOT, *rel.split("/")), encoding="utf-8") as f:
        return f.read()


def code(t):
    """C++ text without comments and string literals"""
    t = re.sub(r"/\*.*?\*/", " ", t, flags=re.S)
    t = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', t)
    return "\n".join(ln.split("//")[0] for ln in t.split("\n"))


def live(t, macros):
    """t without the lines that `#if NAME`, `#if !NAME`, `#ifdef NAME` or `#ifndef NAME` switch off (macros: name -> value;
    a name not there is undefined); under any other condition both branches stay"""
    out, stack = [], []  # stack: [this branch on, the condition known]
    for ln in t.split("\n"):
        m = PP.match(ln.strip())
        if not m:
            if all(on for on, _ in stack):
                out.append(ln)
            continue
        kw, rest = m.group(1), m.group(2).strip()
        if kw in ("if", "ifdef", "ifndef"):
            c = re.fullmatch(r"(!?)\s*([A-Za-z_]\w*)", rest)
            val = None
            if c and c.group(2) != "defined":
                val = bool(macros.get(c.group(2), 0)) if kw == "if" else c.group(2) in macros
                val = val ^ (kw == "ifndef") ^ (c.group(1) == "!")
            stack.append([val is not False, val is not None])
        elif kw == "elif" and stack:
            stack[-1] = [True, False]
        elif kw == "else" and stack and stack[-1][1]:
            stack[-1][0] = not stack[-1][0]
        elif kw == "endif" and stack:
            stack.pop()
    return "\n".join(out)


def make_defines(target):
    """the -D NAME=value flags of the Makefile's recipe for target"""
    m = re.search("^" + re.escape(target) + r":.*\n\t(.*)", read("Makefile"), re.M)
    return {k: int(v) for k, v in re.findall(r"-D(\w+)=(-?\d+)", m.group(1))} if m else {}


def undefined_callees(copied, compiled, defines=None):
    """the engine's device functions that the copied texts call (in the branches the bench builds) and no compiled text
    defines"""
    engine = set()
    for f in ENGINE_SRC:
        engine |= set(ENGINE_FN.findall(code(read(f))))
    macros = {}
    for t in compiled:
        macros.update((k, int(v)) for k, v in INT_MACRO.findall(t))
    macros.update(defines or {})
    calls, have = set(), set()
    for t in copied:
        calls |= set(CALL.findall(live(code(t), macros)))
    for t in compiled:
        have |= {a or b for a, b in ANY_FN.findall(code(t))}
    return sorted(calls & engine - have)


def bench_callees(rel, cut=None, text=None):
    """undefined_callees of a bench as the Makefile builds it (text: another text in its place): it compiles its own text, the
    tree's files that this includes and cut, the engine code generated for it, and calls what the engine's files among these call"""
    own = text or read(rel)
    names = [n for n in dict.fromkeys(INCLUDE.findall(own)) if os.path.isfile(os.path.join(ROOT, n))]
    cuts = [cut] if cut else []
    return undefined_callees(cuts + [read(n) for n in names if n in ENGINE_SRC], cuts + [own] + [read(n) for n in names],
                             make_defines(BUILT_AS.get(rel, rel[:-3])))


BUILT_AS = {"bench/kvattn_bench.cu": "bench/kvattn_tinv"}


def run_script(*argv):
    r = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


class BenchCutTests(unittest.TestCase):
    def kvattn_cut(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "kvattn_new.inc")
            rc, msg = run_script(os.path.join("bench", "kvattn_gen.py"), ".", "WORK", out)
            self.assertEqual(rc, 0, msg)
            with open(out, encoding="utf-8") as f:
                return f.read()

    def test_every_bench_of_make_check_defines_the_engine_functions_it_calls(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "wv_ref.cuh")
            rc, msg = run_script(os.path.join("bench", "wv_extract.py"), "qwen38_mk.cu", out)
            self.assertEqual(rc, 0, msg)
            with open(out, encoding="utf-8") as f:
                ref = f.read()
        rc, msg = run_script(os.path.join("bench", "attn_copies.py"))
        self.assertEqual(rc, 0, msg)  # (attn_bench's copies of the engine's helpers are the engine's text)
        cut = self.kvattn_cut()
        cuts = {"wvgemm_bench": ref, "kvattn_tinv": cut, "kvrow_bench": cut, "mtp_attn_bench": cut, "mmq_bench": None, "attn_bench": None}
        built = re.search(r"^check:(.*)$", read("Makefile"), re.M).group(1).split()
        self.assertEqual(sorted(built), sorted("bench/" + n for n in cuts))
        source = {v: k for k, v in BUILT_AS.items()}
        for name, c in cuts.items():
            with self.subTest(name):
                self.assertEqual(bench_callees(source.get("bench/" + name, f"bench/{name}.cu"), c), [])

    def test_a_callee_the_bench_lacks_is_found(self) -> None:
        rel = "bench/kvattn_bench.cu"
        cut, bench = self.kvattn_cut(), read(rel)
        self.assertIn("attn_combine<", cut)  # (attn_core's idle blocks: the bench stubs it, in both namespaces)

        def without(pattern):
            return "\n".join(ln for ln in bench.split("\n") if not re.search(pattern, ln))
        no_stub = without(r"\bvoid attn_combine\(")
        self.assertEqual(bench_callees(rel, cut, no_stub), ["attn_combine"])
        self.assertIn("kvr_store", bench_callees(rel, cut, without(r'#include "kvrow\.cuh"')))  # (a file of the engine not included)
        # a call that only a switched-off branch makes is no callee (MK_KV_EMU: a debug build's)
        emu = ("__device__ void kvx_t() {\n#if MK_KV_EMU\n    kv_store_emu(0, 0, 0, 0, 0);\n#else\n"
               "    attn_combine<1>(0, 0, 0);\n#endif\n}\n")
        self.assertEqual(bench_callees(rel, emu), [])
        self.assertEqual(bench_callees(rel, emu, no_stub), ["attn_combine"])
        # (a call into qwen38_mk.cu that attn_bench has no copy of)
        self.assertEqual(bench_callees("bench/attn_bench.cu", "__device__ void kvx_t() { attn_combine<1>(0, 0, 0); }\n"), ["attn_combine"])


if __name__ == "__main__":
    unittest.main()
