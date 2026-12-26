"""Tests of scripts/exactness.py without a GPU: stub programs stand in for qwen38_mk and for the Python that runs
server/mk_server.py, and STUB_* variables make them break one claim at a time."""
import collections
import contextlib
import importlib.util
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "exactness.py")

# qwen38_mk: ids and a digest from the prompt (+ STUB_SALT); STUB_BREAK=d<n> / cap<n> / policy <spec> changes them at that
# depth / chunk / draft policy (a job's --policy, else MK_POLICY, as the engine takes it; at depths above 0), win/d<n> at that
# depth with MK_KV_WIN_ALL; every prompt has STUB_PROMPT tokens (1275: the 12 ids pass position 1280); depths above
# 0 report drafts unless STUB_NO_DRAFTS=1; with MK_VERBOSE the prefill chunk line (STUB_BREAK=pfcap: 2048 whatever
# MK_PF_CAP asks; nopfline: none); with MK_SOLO=0 the line that says so (nosololine: none; onekernel: a build without the
# second kernel), STUB_BREAK=slotids / slotdrafts changes the ids / the draft counts there; with MK_HEAD_SK=1 the line of the
# compared rows (sketchrows: one differs; nosketchline: none; smallgpu: the refusal instead), sketchids changes the ids. Both stubs append the MK_* environment they were started with to STUB_ENV_LOG
STUB_ENV = r'''
import os
if os.environ.get("STUB_ENV_LOG"):
    with open(os.environ["STUB_ENV_LOG"], "a") as f:
        f.write(" ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("MK_")) + "\n")
'''
STUB_CLI = STUB_ENV + r'''
import hashlib, os, re, shlex, sys

def run(args, out, err):
    prompt, depth, sampled, dig, policy = "default", "2", False, False, os.environ.get("MK_POLICY", "")
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-p": prompt = args[i + 1]; i += 1
        elif a == "-f": prompt = open(args[i + 1]).read(); i += 1
        elif a == "-d": depth = args[i + 1]; i += 1
        elif a == "--temp": sampled = True; i += 1
        elif a == "--digest": dig = True
        elif a == "--policy": policy = args[i + 1]; i += 1
        elif a in ("-n", "-o", "--top-p", "--top-k", "--seed"): i += 1
        i += 1
    slots = os.environ.get("MK_SOLO") == "0"
    kv = os.environ.get("MK_KV", "").replace("K*=8,V*=8", "")  # (the q8_0 cache by another name)
    brk = os.environ.get("STUB_BREAK", "") in ("d" + depth, "cap" + os.environ.get("MK_PF_CAP", "-"),
                                               "policy " + policy if depth != "0" else "-",  # (a policy only chooses drafts)
                                               "win/d" + depth if os.environ.get("MK_KV_WIN_ALL") else "-",
                                               "slotids" if slots else "-", "sketchids" if os.environ.get("MK_HEAD_SK") == "1" else "-",
                                               kv + "/d" + depth if kv else "-", kv + "/cap" + os.environ.get("MK_PF_CAP", "-") if kv else "-")
    h = hashlib.sha256((os.environ.get("STUB_SALT", "") + kv + prompt + ("s" if sampled else "")).encode()).digest()
    ids = [str(b) for b in h[:12]]
    if brk: ids[5] = "99999"
    out.write("IN_IDS: 1 2 3\nIDS: " + " ".join(ids) + "\n")
    err.write("[mk] prompt %s tok in 0.1 s\n" % os.environ.get("STUB_PROMPT", "1275"))
    drafts = 0 if depth == "0" or os.environ.get("STUB_NO_DRAFTS") else 6
    if slots and os.environ.get("STUB_BREAK") == "slotdrafts": drafts = 8
    err.write("[mk] decode 12 tok in 0.1 s = 1.00 tok/s | cycles 4, accepted %d/%d drafts (50.0%%), 3.00 tok/cycle\n"
              % (drafts // 2, drafts))
    if dig: err.write("[mk] state digest after the prefill: %s (9 words)\n" % (h[12:20].hex() if not brk else "0" * 16))

if os.environ.get("STUB_FAIL"):
    sys.stderr.write("[mk] error: stub failure\n")
    sys.exit(1)
argv = sys.argv[1:]
if os.environ.get("MK_KV_WIN") and os.environ.get("STUB_BREAK") != "nowindow":
    sys.stderr.write("[mk] KV recent window: the last 2561..3200 positions of 32 low-bit sides stay q8\n")
if os.environ.get("MK_VERBOSE", "") not in ("", "0") and os.environ.get("STUB_BREAK") != "nopfline":
    req = max(128, min(2048, int(os.environ.get("MK_PF_CAP") or 2048) // 128 * 128))
    sys.stderr.write("[mk] prefill chunk: %d tokens (MK_PF_CAP %d)\n" % (2048 if os.environ.get("STUB_BREAK") == "pfcap" else req, req))
if os.environ.get("MK_SOLO") == "0" and os.environ.get("STUB_BREAK") not in ("nosololine", "onekernel"):
    sys.stderr.write("[mk] MK_SOLO=0: every decode launch runs the parallel slots' kernel\n")
if os.environ.get("MK_HEAD_SK") == "1" and os.environ.get("STUB_BREAK") == "smallgpu":
    sys.stderr.write("[mk] MK_HEAD_SK ignored: it needs a GPU with at least 82 SMs, this one has 28\\n")
elif os.environ.get("MK_HEAD_SK") == "1" and os.environ.get("STUB_BREAK") != "nosketchline":
    checked = os.environ.get("MK_POLICY") == "msk=2"
    sys.stderr.write("[mk] output sketch: %d rows compared with the full pass, %d differ; 9 launches needed another round, 0 the full pass\\n"
                     % (900 if checked else 0, os.environ.get("STUB_BREAK") == "sketchrows"))
if os.environ.get("STUB_BREAK") == "onekernel":
    sys.stderr.write("[mk] developer build: one model file's weight types, no parallel slots\n")
if "--no-mtp" in argv:
    sys.stderr.write("[mk] MTP layer off (--no-mtp / MK_NO_MTP=1): plain decoding, depth 0\n")
if "--batch" in argv:
    for line in open(argv[argv.index("--batch") + 1]):
        job = shlex.split(line)
        prefix = job[job.index("-o") + 1]
        with open(prefix + ".out", "w") as o, open(prefix + ".err", "w") as e:
            run(job, o, e)
else:
    run(argv, sys.stdout, sys.stderr)
'''

# the server's Python: answers /health and chat requests, reporting reused prompt tokens from a server's second request
# on, except that a server that parks nothing (MK_PARK_MIB=0) or has slots of its own (--agents 2, 3) reuses only the last
# request's first message (STUB_BREAK=sticky: these reuse as the others do); STUB_BREAK=warm changes every reply after a
# server's first but those that reuse nothing, STUB_BREAK=nocache reports no reuse, STUB_BREAK=solo<n>
# changes the replies of a server started with MK_PF_SOLO=n, STUB_BREAK=nolog logs no park or side request; /v1/messages
# and /v1/responses answer with thinking (STUB_BREAK=nothink: without); a request with an image to a server started
# without --mmproj is refused; with --agents and -v the slot prefill chunk line (STUB_BREAK=slotchunk: 0 whatever
# MK_PF_SOLO asks; noslotline: none), with -v the engine's prefill chunk line (STUB_BREAK=nochunkline: none).
# STUB_BREAK=srvd0 changes the replies of a server started with -d 0; its reply lines name drafts unless -d is 0 or
# STUB_NO_DRAFTS=1. With --agents 2 or 3 a chat request takes 0.4 s and GET /slots shows the requests in
# flight as decoding (STUB_BREAK=serial: one at a time; beside: a reply that had another beside it changes)
STUB_SERVER = STUB_ENV + r'''
import contextlib, hashlib, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
served, last = [0], [None]
SLOTS = int(sys.argv[sys.argv.index("--agents") + 1]) if "--agents" in sys.argv else 0
inflight, lock, serial = [0], threading.Lock(), threading.Lock()
if os.environ.get("MK_KV_WIN") and os.environ.get("STUB_BREAK") != "nowindow":
    print("[mk] KV recent window", flush=True)
if "-v" in sys.argv and os.environ.get("STUB_BREAK") != "nochunkline":
    print("[mk] prefill chunk: %s tokens" % (os.environ.get("MK_PF_CAP") or "1280"), flush=True)
drafts = [b for a, b in zip(sys.argv, sys.argv[1:]) if a == "-d"][-1]
if "--agents" in sys.argv and "-v" in sys.argv and os.environ.get("STUB_BREAK") != "noslotline":
    solo = 0 if os.environ.get("STUB_BREAK") == "slotchunk" else int(os.environ.get("MK_PF_SOLO") or 0)
    print("[mk] slot prefill chunk: %d tokens (MK_PF_SOLO %d)" % (solo, solo), flush=True)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == "/slots":
            self.send([{"id": i, "state": "decode" if i < inflight[0] else "idle"} for i in range(SLOTS)])
            return
        self.send({"status": "ok"})
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/tokenize":
            self.send({"tokens": json.loads(body)["content"].split()})
            return
        beside = False
        if SLOTS > 1:
            with serial if os.environ.get("STUB_BREAK") == "serial" else contextlib.nullcontext():
                with lock:
                    inflight[0] += 1
                time.sleep(0.4)
                with lock:
                    beside = inflight[0] > 1
                    inflight[0] -= 1
        served[0] += 1
        d = json.loads(body)
        opening = d.get("system") or d.get("instructions") or (d.get("messages") or d.get("input"))[0]["content"]
        forgets = (SLOTS > 1 or os.environ.get("MK_PARK_MIB") == "0") and os.environ.get("STUB_BREAK") != "sticky"
        fresh = served[0] == 1 or forgets and opening != last[0]
        last[0] = opening
        if served[0] > 1 and os.environ.get("STUB_BREAK") != "nolog":
            print("#2 parked the cached conversation\n#2 side request done", flush=True)
        if drafts != "0" and not os.environ.get("STUB_NO_DRAFTS"):
            print("#1 reply: 7 tok in 0.1 s | 2.33 tok/cycle, 50% of 1,024 drafts accepted | finish stop", flush=True)
        key = os.environ.get("STUB_SALT", "") + os.environ.get("MK_KV", "").replace("K*=8,V*=8", "") + json.dumps(d, sort_keys=True)
        text = hashlib.sha256(key.encode()).hexdigest()[:24]
        if os.environ.get("STUB_BREAK") == "warm" and not fresh: text += "!"
        if os.environ.get("STUB_BREAK") == "solo" + os.environ.get("MK_PF_SOLO", "-"): text += "?"
        if os.environ.get("STUB_BREAK") == "beside" and beside: text += "~"
        if os.environ.get("STUB_BREAK") == "srvd0" and drafts == "0": text += "0"
        cached = 0 if fresh or os.environ.get("STUB_BREAK") == "nocache" else 2000
        think = [] if os.environ.get("STUB_BREAK") == "nothink" else ["t" + text]
        if b"image_url" in body and "--mmproj" not in sys.argv:
            self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/v1/messages":
            self.send({"content": [{"type": "thinking", "thinking": t, "signature": ""} for t in think] + [{"type": "text", "text": text}],
                       "stop_reason": "end_turn", "usage": {"output_tokens": 7, "cache_read_input_tokens": cached}})
            return
        if self.path == "/v1/responses":
            self.send({"status": "completed", "output": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": t}]} for t in think]
                       + [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
                       "usage": {"output_tokens": 7, "input_tokens_details": {"cached_tokens": cached}}})
            return
        self.send({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                   "usage": {"completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": cached}}})

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ExactnessScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if os.name == "nt":
            raise unittest.SkipTest("the stubs run as #! scripts")
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.cli, cls.py, cls.model = (os.path.join(d, n) for n in ("qwen38_mk", "python", "model.gguf"))
        for path, src in ((cls.cli, STUB_CLI), (cls.py, STUB_SERVER)):
            with open(path, "w") as f:
                f.write(f"#!{sys.executable}\n{src}")
            os.chmod(path, 0o755)
        with open(cls.model, "wb") as f:
            f.write(b"GGUF stub")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def run_script(self, out, *args, **env):
        env = {k: v for k, v in os.environ.items() if not k.startswith("STUB_")} | env
        for _ in range(3):  # (free_port's port can be taken before the stub server binds it: then again on another)
            cmd = [sys.executable, SCRIPT, "-m", self.model, "--bin", self.cli, "--python", self.py, "--port", str(free_port()),
                   "--out", os.path.join(self.tmp.name, out), "--timeout", "60", "--long-min", "5", "--deep-tokens", "400",
                   "--full-tokens", "600", "--mmproj", "",  # (no image check unless a test asks: the machine's projector would decide it)
                   *args]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
            text = r.stdout + r.stderr
            if "is in use (--port)" not in text and "Address already in use" not in text:
                break
        return r.returncode, text

    def test_every_check_passes_on_an_exact_build(self) -> None:
        rc, out = self.run_script("pass")
        self.assertEqual(rc, 0, out)
        passes = [ln for ln in out.splitlines() if ln.startswith("PASS ")]
        self.assertEqual(len(passes), len(set(passes)), out)  # (no check twice)
        # depth 2 + the slots' kernel 2 + D, F; mtp 2 + D, F; sketch 2 greedy, sampled, the rows; long q8 2 + D, F; policy 1 + F; chunks 2 per cache; window 1 + 3; server 3 per cache;
        # per cache: park 3 + side 2, resume 3, deep 5; full 1; agents 1 + F; agents2 2 + F; agents3 3 + F; thinking 2
        # (image: skipped, no --mmproj)
        self.assertEqual(collections.Counter(re.match(r"PASS (\w+)", ln)[1] for ln in passes),
                         {"depth": 6, "mtp": 4, "sketch": 4, "long": 4, "policy": 2, "chunks": 6, "window": 4, "server": 9, "park": 15,
                          "resume": 9, "deep": 15, "full": 1, "agents": 2, "agents2": 4, "agents3": 6, "thinking": 2}, out)
        self.assertIn("93 passed, 0 failed", out)
        self.assertIn("SKIP image: no vision projector", out)

    def test_a_depth_that_changes_the_ids_fails(self) -> None:
        rc, out = self.run_script("d4", "--legs", "depth,mtp", STUB_BREAK="d4")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL depth, code prompt: greedy ids identical at 0, 4, 7 drafts", out)
        self.assertIn("d4 vs d0: first difference at output token 5", out)
        self.assertIn("PASS mtp, code prompt", out)

    def test_a_depth_that_made_no_drafts_fails(self) -> None:
        rc, out = self.run_script("nodraft", "--legs", "depth,mtp", STUB_NO_DRAFTS="1")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL depth, "), 4, out)  # (two prompts, and the presets D and F)
        self.assertIn("d4, d7 made no drafts (no MTP layer in the model, or MK_NO_MTP is set), so depth independence is untested", out)
        self.assertEqual(out.count("FAIL mtp, "), 4, out)  # (both of its sides then ran plain decoding: two prompts, D and F)
        self.assertIn("d7 made no drafts", out)

    def test_a_chunk_size_that_changes_the_state_fails(self) -> None:
        rc, out = self.run_script("cap", "--legs", "chunks", STUB_BREAK="cap1280")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL chunks: MK_EXACT state digest", out)
        self.assertIn("chunk 1280: 0000000000000000", out)
        self.assertIn("FAIL chunks D: MK_EXACT state digest", out)  # (STUB_BREAK has no cache in it: every cache's chunks break)
        self.assertIn("FAIL chunks: greedy ids identical", out)
        rc, out = self.run_script("cap640", "--legs", "chunks", "--presets", "q8", STUB_BREAK="cap640")
        self.assertEqual(rc, 1, out)  # (the smallest chunk the engine picks)
        self.assertIn("chunk 640: 0000000000000000", out)

    def test_a_chunk_size_that_did_not_take_effect_fails(self) -> None:
        rc, out = self.run_script("pfcap", "--legs", "chunks", "--presets", "q8", STUB_BREAK="pfcap")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL chunks_q8_1280: the log names a prefill chunk of 2048 tokens, not the 1280 of MK_PF_CAP=1280", out)
        rc, out = self.run_script("nopf", "--legs", "chunks", "--presets", "q8", STUB_BREAK="nopfline")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL chunks_q8_2048: no '[mk] prefill chunk' line in its log (MK_VERBOSE), so MK_PF_CAP=2048 is not "
                      "shown to have taken effect", out)

    def test_a_slot_prefill_chunk_that_did_not_take_effect_fails(self) -> None:
        rc, out = self.run_script("slotc", "--legs", "agents", "--presets", "q8", STUB_BREAK="slotchunk")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents_solo100: the log names a slot prefill chunk of 0 tokens, not the 100 of MK_PF_SOLO=100",
                      out)
        rc, out = self.run_script("slotn", "--legs", "agents", "--presets", "q8", STUB_BREAK="noslotline")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents_solo100: no '[mk] slot prefill chunk' line in its log (MK_VERBOSE), so MK_PF_SOLO=100 "
                      "is not shown to have taken effect", out)

    def test_a_warm_server_that_answers_differently_fails(self) -> None:
        rc, out = self.run_script("warm", "--legs", "server", STUB_BREAK="warm")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL server, "), 3, out)
        self.assertEqual(out.count("FAIL server D, "), 3, out)
        self.assertEqual(out.count("FAIL server F, "), 3, out)

    def test_a_warm_server_that_reused_nothing_fails(self) -> None:
        rc, out = self.run_script("nocache", "--legs", "server", STUB_BREAK="nocache")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL server, "), 3, out)
        self.assertIn("the warm server reused nothing (usage.prompt_tokens_details.cached_tokens 0, needed 1), so warm == fresh proves nothing", out)

    def test_one_reference_server_per_cache_answers_for_every_check(self) -> None:
        log = os.path.join(self.tmp.name, "starts.log")
        rc, out = self.run_script("starts", "--legs", "server,park,resume,thinking", "--presets", "q8,D", STUB_ENV_LOG=log)
        self.assertEqual(rc, 0, out)
        with open(log, encoding="utf-8") as f:
            runs = [set(ln.split()) for ln in f]
        # (per cache: the warm servers of server, park, its side request and resume, and the reference; thinking's on q8_0)
        self.assertEqual(len(runs), 11, out)
        self.assertEqual(sum("MK_PARK_MIB=0" in r for r in runs), 2, out)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "starts", "reference_q8_server_park_resume_thinking.log")))

    def test_a_reference_server_that_reused_a_prompt_fails(self) -> None:
        rc, out = self.run_script("sticky", "--legs", "server", "--presets", "q8", STUB_BREAK="sticky")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL reference_q8_server: the reference server reused 2000 prompt tokens, so its reply is not a fresh server's", out)
        rc, out = self.run_script("sticky2", "--legs", "agents2", "--presets", "q8", STUB_BREAK="sticky")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents2_alone: the reference server reused 2000 prompt tokens", out)

    def test_a_preset_depth_that_changes_the_ids_fails(self) -> None:
        rc, out = self.run_script("presetd", "--legs", "depth", STUB_BREAK="K*=5r,V*=5/d7")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL depth, preset F past its window: greedy ids identical at 0, 4, 7 drafts", out)
        self.assertIn("PASS depth, preset D past its window", out)

    def test_a_preset_that_did_not_take_effect_fails(self) -> None:
        rc, out = self.run_script("nowin", "--legs", "chunks", "--presets", "F", STUB_BREAK="nowindow")
        self.assertEqual(rc, 1, out)
        self.assertIn("the engine reports no KV window: the preset did not take effect", out)
        rc, out = self.run_script("nowin2", "--legs", "server", "--presets", "D", STUB_BREAK="nowindow")
        self.assertEqual(rc, 1, out)
        self.assertIn("the engine reports no KV window: the preset did not take effect", out)

    def test_a_long_run_that_changes_the_ids_fails(self) -> None:
        rc, out = self.run_script("long", "--legs", "long", "--presets", "q8", STUB_BREAK="d7")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL long, q8, "), 2, out)

    def test_the_main_head_on_the_sketch_must_give_the_full_passs_rows(self) -> None:
        legs = ("--legs", "depth,sketch", "--presets", "q8")
        for brk, passed, failed, detail in (("sketchids", 5, 3, "sketch vs d7: first difference at output token 5"), ("sketchrows", 7, 1, "900 rows compared with the full pass, 1 differ"),
                                            ("nosketchline", 7, 1, "the run did not report its comparison"), ("smallgpu", 4, 0, "too small for MK_HEAD_SK=1")):
            rc, out = self.run_script(brk, *legs, STUB_BREAK=brk)
            self.assertEqual(rc, int(failed > 0), out)
            self.assertIn(f"exactness: {passed} passed, {failed} failed", out)
            self.assertIn(detail, out)

    def test_the_slots_kernel_must_give_the_ids_and_drafts_of_the_kernel_for_one_sequence(self) -> None:
        legs = ("--legs", "depth", "--presets", "q8")
        for brk, detail in (("slotids", "slots' kernel vs d7: first difference at output token 5"),
                            ("slotdrafts", "[12, 4, 3, 6] on one sequence's kernel, [12, 4, 4, 8] on the slots'")):
            rc, out = self.run_script(brk, *legs, STUB_BREAK=brk)
            self.assertEqual(rc, 1, out)
            self.assertEqual(out.count("identical on the parallel slots' decode kernel"), 2, out)
            self.assertIn("exactness: 2 passed, 2 failed", out)
            self.assertIn(detail, out)
        rc, out = self.run_script("nosololine", *legs, STUB_BREAK="nosololine")  # (the switch did nothing: equal ids prove nothing)
        self.assertEqual(rc, 1, out)
        self.assertIn("the MK_SOLO=0 run did not report it", out)
        rc, out = self.run_script("onekernel", *legs, STUB_BREAK="onekernel")
        self.assertEqual(rc, 0, out)
        self.assertIn("(this build has one decode kernel: MK_SOLO=0 is not compared)", out)
        self.assertIn("exactness: 2 passed, 0 failed", out)

    def test_a_long_run_that_stopped_early_fails(self) -> None:
        rc, out = self.run_script("short", "--legs", "long", "--presets", "q8", "--long-min", "1000")
        self.assertEqual(rc, 1, out)
        self.assertIn("only 12 tokens at no drafts (--long-min 1000), so a late near-tie is untested", out)

    def test_a_draft_policy_that_changes_the_ids_fails(self) -> None:
        rc, out = self.run_script("pol", "--legs", "long,policy", "--presets", "q8", STUB_BREAK="policy stop=0.9,drop=0.9")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL policy: greedy ids under every draft policy equal no drafts", out)
        self.assertIn("tight gates vs no drafts: first difference at output token 5", out)

    def test_the_default_policy_job_runs_the_defaults_whatever_the_caller_set(self) -> None:
        # (a caller's MK_POLICY that changes the drafted ids reaches no run: the long check and the policy batches' first
        # job run the engine's defaults)
        rc, out = self.run_script("polenv", "--legs", "long,policy", "--presets", "q8,F", MK_POLICY="stop=0.3",
                                  STUB_BREAK="policy stop=0.3")
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS long, q8, essay: greedy ids over 12 tokens identical at no drafts and 7", out)
        self.assertIn("PASS policy: greedy ids under every draft policy equal no drafts", out)
        self.assertIn("PASS policy F past its window: greedy ids under every draft policy equal no drafts", out)
        self.assertIn("(this shell's MK_POLICY not used: every run starts without them", out)

    def test_a_callers_settings_that_change_results_reach_no_run(self) -> None:
        # (a shell left with a debugging or serving setup: every CLI and server run starts without ENV_RESET's variables,
        # takes only what its check sets, and the results are a clean shell's; exactness.json records the shell's MK_*
        # and lists the ones no run takes)
        legs = ("--legs", "depth,mtp,chunks,server,agents", "--presets", "q8")
        self.assertEqual(self.run_script("env_clean", *legs)[0], 0)
        log = os.path.join(self.tmp.name, "env_left.log")
        shell = {"MK_EXACT": "0", "MK_PF_CAP": "512", "MK_PF_SOLO": "64", "MK_AGENTS": "2", "MK_NO_MTP": "1",
                 "MK_CHAT_TEMPLATE_KWARGS": '{"enable_thinking":false}', "MK_SIDE_MAX": "4096", "MK_LOOKUP": "1",
                 "MK_FAULT": "cuda:1", "MK_STORE_LIVE": "1", "MK_TIMEOUT_S": "900"}
        rc, out = self.run_script("env_left", *legs, STUB_ENV_LOG=log, **shell)
        self.assertEqual(rc, 0, out)
        self.assertIn("(this shell's MK_AGENTS, MK_CHAT_TEMPLATE_KWARGS, MK_EXACT, MK_FAULT, MK_LOOKUP, MK_NO_MTP, MK_PF_CAP, "
                      "MK_PF_SOLO, MK_SIDE_MAX, MK_STORE_LIVE not used: ", out)
        with open(log, encoding="utf-8") as f:
            runs = [set(ln.split()) for ln in f]
        self.assertGreater(len(runs), 10)
        self.assertEqual([r for r in runs if any(f"{k}={v}" in r for k, v in shell.items() if k != "MK_TIMEOUT_S")], [])
        self.assertTrue(all("MK_TIMEOUT_S=900" in r for r in runs))  # (not a setting that changes results: it stays)
        self.assertEqual(sum("MK_PF_CAP=1280" in r and "MK_EXACT=1" in r for r in runs), 1)  # (the chunks check's own)
        self.assertEqual(sum("MK_PF_SOLO=100" in r for r in runs), 1)  # (the agents check's own)
        got = []
        for run in ("env_clean", "env_left"):
            with open(os.path.join(self.tmp.name, run, "exactness.json"), encoding="utf-8") as f:
                got.append(json.load(f))
        self.assertEqual(got[0]["results"], got[1]["results"])
        meta = got[1]["meta"]
        self.assertEqual(meta["env_reset"], sorted(exactness().ENV_RESET + ("MK_KV", "MK_KV_WIN")))
        self.assertEqual({k: v for k, v in meta["env"].items() if k in shell}, shell)

    def test_policy_needs_the_long_check(self) -> None:
        rc, out = self.run_script("bad2", "--legs", "policy")
        self.assertEqual(rc, 2, out)
        self.assertIn("policy compares against the long check's ids", out)

    def test_a_park_that_answers_differently_or_never_parked_fails(self) -> None:
        rc, out = self.run_script("parkw", "--legs", "park", "--presets", "q8", STUB_BREAK="warm")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL park, "), 5, out)
        rc, out = self.run_script("parkn", "--legs", "park", "--presets", "q8", STUB_BREAK="nolog")
        self.assertEqual(rc, 1, out)
        self.assertIn("the log shows no park, so nothing was tested", out)
        self.assertIn("the log shows no side request, so nothing was tested", out)

    def test_a_resume_that_reused_nothing_fails(self) -> None:
        rc, out = self.run_script("resn", "--legs", "resume", "--presets", "q8", STUB_BREAK="nocache")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL resume, "), 3, out)

    def test_a_deep_reuse_that_answers_differently_fails(self) -> None:
        rc, out = self.run_script("deep", "--legs", "deep", "--presets", "F", STUB_BREAK="warm")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("FAIL deep F, "), 4, out)
        self.assertIn("edit inside the prompt", out)

    def test_a_deep_first_turn_that_depends_on_the_drafts_fails(self) -> None:
        rc, out = self.run_script("deepd0", "--legs", "deep", "--presets", "D", STUB_BREAK="srvd0")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL deep D: the first turn's greedy reply without drafts equals the drafted one", out)
        self.assertEqual(out.count("PASS deep D, "), 4, out)

    def test_a_deep_first_turn_that_made_no_drafts_fails(self) -> None:
        for out, args, env in (("deepnd", (), {"STUB_NO_DRAFTS": "1"}), ("deepz", ("--depths", "0"), {})):
            rc, out = self.run_script(out, "--legs", "deep", "--presets", "q8", *args, **env)
            self.assertEqual(rc, 1, out)
            self.assertIn("FAIL deep: the first turn's greedy reply without drafts equals the drafted one", out)
            self.assertIn("the warm server's first reply made no drafts", out)
            self.assertEqual(out.count("PASS deep, "), 4, out)

    def test_the_deep_and_full_checks_name_the_chunk_the_engine_picked(self) -> None:
        rc, out = self.run_script("picked", "--legs", "deep,full", "--presets", "q8,F")
        self.assertEqual(rc, 0, out)
        for leg, chunk in (("deep q8", 1280), ("deep F", 1280), ("full F", 1280)):
            self.assertRegex(out, rf"\({leg}: ~\d+ tokens, prefill chunk {chunk}\)")
        rc, out = self.run_script("nochunk", "--legs", "deep", "--presets", "F", STUB_BREAK="nochunkline")
        self.assertEqual(rc, 1, out)
        self.assertIn("names 0 prefill chunks, not one", out)

    def test_full_only_runs_with_preset_f(self) -> None:
        rc, out = self.run_script("fullq", "--legs", "full", "--presets", "q8")
        self.assertEqual(rc, 1, out)  # (nothing was checked)
        self.assertIn("SKIP full: it checks preset F", out)
        self.assertIn("exactness: FAIL, nothing was checked", out)
        rc, out = self.run_script("fullf", "--legs", "full", "--presets", "F", STUB_BREAK="warm")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL full F, follow-up", out)

    def test_a_prompt_fed_in_slot_chunks_that_answers_differently_fails(self) -> None:
        rc, out = self.run_script("solo", "--legs", "agents", STUB_BREAK="solo100")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents: the chunks prompt fed in slot prefill chunks of 100 (MK_PF_SOLO)", out)

    def test_two_requests_at_once_that_answer_differently_from_alone_fail(self) -> None:
        rc, out = self.run_script("ag2", "--legs", "agents2", "--presets", "q8,F")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("PASS agents2"), 4, out)
        rc, out = self.run_script("ag2b", "--legs", "agents2", "--presets", "q8,F", STUB_BREAK="beside")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents2, essay: the greedy reply beside another request (--agents 2) equals the reply alone", out)
        self.assertIn("FAIL agents2 F, essay: ", out)
        with open(os.path.join(self.tmp.name, "ag2", "exactness.json"), encoding="utf-8") as f:
            res = json.load(f)["results"]
        self.assertEqual(sorted(k for k in res if "agents2/" in k),
                         ["F/agents2/chunks prompt", "F/agents2/essay", "agents2/chunks prompt", "agents2/essay"])

    def test_two_requests_that_never_decoded_at_once_fail(self) -> None:
        rc, out = self.run_script("ag2s", "--legs", "agents2", "--presets", "q8", STUB_BREAK="serial")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("GET /slots never showed both requests decoding (at most 1 at once)"), 2, out)

    def test_three_requests_at_once_that_answer_differently_from_alone_fail(self) -> None:
        rc, out = self.run_script("ag3b", "--legs", "agents3", "--presets", "q8,F", STUB_BREAK="beside")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents3, essay: the greedy reply beside two other requests (--agents 3) equals the reply alone", out)
        self.assertIn("FAIL agents3 F, code: ", out)
        rc, out = self.run_script("ag3s", "--legs", "agents3", "--presets", "q8", STUB_BREAK="serial")
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("GET /slots never showed all three requests decoding (at most 1 at once)"), 3, out)

    def test_a_window_of_8_bit_rows_that_changes_the_ids_fails(self) -> None:
        for brk in ("win/d0", "win/d7"):
            rc, out = self.run_script("win" + brk[-1], "--legs", "window", STUB_BREAK=brk)
            self.assertEqual(rc, 1, out)
            self.assertIn("FAIL window: greedy ids with a window of 8-bit rows beside the q8_0 cache equal those without one "
                          "(positions 1275 to 1287)", out)
            self.assertIn("3 passed, 1 failed", out)  # (the warm server's turns)
        rc, out = self.run_script("winin", "--legs", "window", STUB_PROMPT="1281")
        self.assertEqual(rc, 1, out)
        self.assertIn("no multiple of 640 among them, so the window never moved", out)
        rc, out = self.run_script("winoff", "--legs", "window", STUB_BREAK="nowindow")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL window_d0: the engine reports no KV window", out)

    def test_a_callers_kv_settings_do_not_reach_the_q8_checks(self) -> None:
        # a shell that serves preset F (MK_KV, MK_KV_WIN): the q8 checks still run, and record, the q8_0 cache's results
        legs = ("--legs", "depth,mtp,server", "--presets", "q8")
        self.assertEqual(self.run_script("kv_clean", *legs)[0], 0)
        rc, out = self.run_script("kv_left", *legs, MK_KV="K*=5r,V*=5", MK_KV_WIN="2048")
        self.assertEqual(rc, 0, out)
        self.assertIn("(this shell's MK_KV and MK_KV_WIN are not used: each check runs its own preset's cache)", out)
        got = []
        for run in ("kv_clean", "kv_left"):
            with open(os.path.join(self.tmp.name, run, "exactness.json"), encoding="utf-8") as f:
                got.append(json.load(f)["results"])
        self.assertEqual(got[0], got[1])

    def test_a_failing_cli_is_reported_with_its_error(self) -> None:
        rc, out = self.run_script("fail", "--legs", "depth", STUB_FAIL="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL depth_d0: qwen38_mk ended with 1", out)
        self.assertIn("[mk] error: stub failure", out)

    def test_compare_finds_another_build_that_differs(self) -> None:
        self.assertEqual(self.run_script("ref")[0], 0)
        ref = os.path.join(self.tmp.name, "ref")
        rc, out = self.run_script("same", "--compare", ref)
        self.assertEqual(rc, 0, out)
        m = re.search(r"PASS compare: (\d+) of (\d+) results identical", out)
        self.assertTrue(m and m[1] == m[2], out)
        rc, out = self.run_script("other", "--compare", ref, STUB_SALT="x")
        self.assertEqual(rc, 1, out)
        self.assertIn(f"FAIL compare: 0 of {m[2]} results identical", out)

    def test_compare_with_a_reference_of_fewer_legs_misses_none_of_its_results(self) -> None:
        self.assertEqual(self.run_script("sub", "--legs", "depth,mtp")[0], 0)
        ref = os.path.join(self.tmp.name, "sub", "exactness.json")
        rc, out = self.run_script("sup", "--legs", "depth,mtp,long", "--compare", ref)
        self.assertEqual(rc, 0, out)
        self.assertIn("(legs the other run did not run: long)", out)
        self.assertIn("(not compared: long/", out)
        with open(ref, encoding="utf-8") as f:
            d = json.load(f)
        d["results"]["cli/code/d9"] = "IDS: 1 2 3"  # (a result of a leg both ran that this run does not have)
        with open(ref, "w", encoding="utf-8") as f:
            json.dump(d, f)
        rc, out = self.run_script("sup2", "--legs", "depth,mtp,long", "--compare", ref)
        self.assertEqual(rc, 1, out)
        self.assertIn("cli/code/d9 (not in this run)", out)

    def test_a_preset_run_without_the_mtp_layer_that_differs_fails(self) -> None:
        rc, out = self.run_script("mtpf", "--legs", "depth,mtp", "--presets", "q8,F", STUB_BREAK="K*=5r,V*=5/d0")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL mtp, preset F past its window: greedy ids without the MTP layer equal those at 7 drafts", out)
        self.assertIn("PASS mtp, code prompt", out)

    def test_a_draft_policy_that_changes_the_ids_on_preset_f_fails(self) -> None:
        rc, out = self.run_script("polf", "--legs", "long,policy", "--presets", "q8,F", STUB_BREAK="policy stop=0.9,drop=0.9")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL policy F past its window: greedy ids under every draft policy equal no drafts", out)
        self.assertEqual(out.count("tight gates vs no drafts: first difference at output token 5"), 2, out)

    def test_slot_prefill_chunks_on_preset_f_that_answer_differently_fail(self) -> None:
        rc, out = self.run_script("solof", "--legs", "agents", "--presets", "q8,F", STUB_BREAK="solo100")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL agents F: the chunks prompt fed in slot prefill chunks of 100 (MK_PF_SOLO)", out)

    def test_a_thinking_follow_up_that_answers_differently_fails(self) -> None:
        rc, out = self.run_script("think", "--legs", "thinking")
        self.assertEqual(rc, 0, out)
        self.assertIn("2 passed, 0 failed", out)
        rc, out = self.run_script("thinkw", "--legs", "thinking", STUB_BREAK="warm")
        self.assertEqual(rc, 1, out)
        for r in ("messages", "responses"):
            self.assertIn(f"FAIL thinking, {r} follow-up: the warm server's reply (exact reuse) equals a fresh server's", out)

    def test_a_thinking_check_whose_first_turn_did_not_think_fails(self) -> None:
        rc, out = self.run_script("nothink", "--legs", "thinking", STUB_BREAK="nothink")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL thinking, messages: the first turn thought", out)
        self.assertIn("FAIL thinking, responses: the first turn thought", out)
        self.assertNotIn("follow-up", out)

    def test_the_image_check_without_a_vision_projector_or_library_is_skipped(self) -> None:
        rc, out = self.run_script("noimg", "--legs", "image")
        self.assertEqual(rc, 1, out)  # (nothing was checked)
        self.assertIn("SKIP image: no vision projector", out)
        self.assertIn("0 passed, 0 failed", out)
        rc, out = self.run_script("nolib", "--legs", "image", "--mmproj", self.model, "--vision-lib", os.path.join(self.tmp.name, "none.so"))
        self.assertEqual(rc, 1, out)
        self.assertIn("SKIP image: no vision library", out)

    def test_an_image_conversation_that_answers_differently_fails(self) -> None:
        img = ("--legs", "image", "--mmproj", self.model, "--vision-lib", self.model)  # (any files: the stub server ignores them)
        rc, out = self.run_script("img", *img)  # (the stub refuses an image to a server without --mmproj: fresh ones too)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("PASS image, "), 3, out)
        rc, out = self.run_script("imgw", *img, STUB_BREAK="warm")
        self.assertEqual(rc, 1, out)
        for k in ("follow-up", "edit after the image", "another image"):
            self.assertIn(f"FAIL image, {k}: the warm server's reply (exact reuse) equals a fresh server's", out)

    def test_mtp_needs_the_depth_check(self) -> None:
        rc, out = self.run_script("bad", "--legs", "mtp")
        self.assertEqual(rc, 2, out)
        self.assertIn("mtp compares against the depth check's ids", out)

    def test_the_depth_check_needs_two_depths(self) -> None:
        rc, out = self.run_script("onedepth", "--legs", "depth", "--depths", "7")
        self.assertEqual(rc, 2, out)
        self.assertIn("the depth check compares two depths or more", out)
        rc, out = self.run_script("onedepth2", "--legs", "chunks", "--presets", "q8", "--depths", "7")
        self.assertEqual(rc, 0, out)

    def test_compare_with_a_run_that_saved_nothing_is_a_fail(self) -> None:
        # (a reference run that ended before it saved: the checks of this run still run and are counted)
        empty = os.path.join(self.tmp.name, "killed")
        os.makedirs(empty, exist_ok=True)
        rc, out = self.run_script("vs_killed", "--legs", "depth", "--presets", "q8", "--compare", empty)
        self.assertEqual(rc, 1, out)
        self.assertIn(f"FAIL compare: no results to compare with in {os.path.join(empty, 'exactness.json')}", out)
        self.assertIn("exactness: 4 passed, 1 failed", out)
        self.assertNotIn("Traceback", out)


def exactness():
    spec = importlib.util.spec_from_file_location("exactness", SCRIPT)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex


class OptionDocsTests(unittest.TestCase):
    def test_the_configuration_row_names_every_leg_and_option(self) -> None:
        with open(os.path.join(ROOT, "docs", "CONFIGURATION.md"), encoding="utf-8") as f:
            row = next(ln for ln in f if ln.startswith("| `scripts/exactness.py`"))
        m = re.search(r"`--legs LIST` \(default every leg: `([a-z0-9,]+)`\)", row)
        self.assertIsNotNone(m, row)
        self.assertEqual(m[1].split(","), list(exactness().LEGS))
        with open(SCRIPT, encoding="utf-8") as f:
            opts = re.findall(r'add_argument\((?:"(-\w)", )?"(--[\w-]+)"', f.read())
        self.assertGreater(len(opts), 10)
        self.assertEqual([long for short, long in opts if not re.search(f"`{re.escape(short or long)}[ `]", row)], [])  # (or a flag)


class EnvRecordTests(unittest.TestCase):
    """what exactness.json records of the caller's MK_* environment (no stubs: every OS)"""

    def test_paths_under_the_home_folder_are_recorded_with_a_tilde(self) -> None:
        # (the file is shared for --compare: no account name in it)
        ex = exactness()
        for home in ("/home/al", "/home/al/"):
            for value, want in (("/home/al/models/m.gguf", "~/models/m.gguf"), ("/home/al", "~"),
                                ("/home/al/a.jinja:/home/al/b", "~/a.jinja:~/b"), ("x=/home/al/y", "x=~/y"),
                                ("/home/alice/m.gguf", "/home/alice/m.gguf"), ("/home/al.old/m", "/home/al.old/m"),
                                ("/mnt/home/al/m", "/mnt/home/al/m"), ("K*=6,V*=5", "K*=6,V*=5")):
                self.assertEqual(ex.home_as_tilde(value, home), want, (home, value))
        for home in ("/", "", "~", "C:\\"):  # (no home folder to hide)
            self.assertEqual(ex.home_as_tilde("/x/y", home), "/x/y")
        with mock.patch.object(ex, "WIN", True):  # (Windows: either separator, any case)
            for value, want in (("C:\\Users\\Al\\models\\m.gguf", "~\\models\\m.gguf"), ("c:/users/al/m.gguf", "~/m.gguf"),
                                ("G:\\m;C:\\Users\\Al\\m", "G:\\m;~\\m"), ("C:\\Users\\Alan\\m", "C:\\Users\\Alan\\m")):
                self.assertEqual(ex.home_as_tilde(value, "C:\\Users\\Al"), want, value)
        home = os.path.expanduser("~")
        with mock.patch.dict(os.environ, {"MK_MMPROJ": os.path.join(home, "models", "p.gguf"), "MK_VERBOSE": "1",
                                          "MK_EXACT": "0", "MK_KV": "K*=6,V*=5", "MK_API_KEY": "secret"}):
            env = ex.recorded_env()
        self.assertEqual(env["MK_MMPROJ"], os.path.join("~", "models", "p.gguf"))
        self.assertEqual((env["MK_VERBOSE"], env["MK_EXACT"], env["MK_KV"], "MK_API_KEY" in env),
                         ("1", "0", "K*=6,V*=5", False))  # (the shell's, reset or not; never a secret)


class CompareRuleTests(unittest.TestCase):
    """Check.compare on result files written here (no stubs: every OS): which differences between two runs fail"""

    META = {"time": "2026-11-28 12:00:00", "build": "v1-0-gabc1234", "platform": "linux", "model": "m.gguf", "model_bytes": 9,
            "legs": ["depth", "server"], "presets": ["q8"], "depths": [0, 4, 7], "env": {},
            "options": {"long_tokens": 2048, "deep_tokens": 100000, "full_tokens": 258000, "draft_vocab": ""}}
    RESULTS = {"cli/code/d0": "IDS: 1 2 3", "cli/code/d7": "IDS: 1 2 3",
               "server/follow-up": {"content": "a", "reasoning": None, "finish": "stop", "tokens": 7}}

    @classmethod
    def setUpClass(cls) -> None:
        cls.ex = exactness()

    def compare(self, mine, theirs=None, meta=None, their_meta=None, text=None, counts=None, their_counts=None, new_drafts=False):
        """(passed, failed, output) of this run's results mine against a reference file of theirs, or of the text"""
        with tempfile.TemporaryDirectory() as d:
            ref = os.path.join(d, "ref")
            os.makedirs(ref)
            with open(os.path.join(ref, "exactness.json"), "w", encoding="utf-8") as f:
                f.write(text if text is not None else json.dumps({"meta": their_meta or self.META, "results": theirs,
                                                                   **({} if their_counts is None else {"counts": their_counts})}))
            chk = self.ex.Check(types.SimpleNamespace(out=os.path.join(d, "here"), new_drafts=new_drafts))
            chk.rec, chk.counts = dict(mine), dict(counts or {})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                chk.compare(meta or self.META, ref)
            return chk.passed, chk.failed, buf.getvalue()

    def test_the_same_results_pass(self) -> None:
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertIn("PASS compare: 3 of 3 results identical", out)
        self.assertIn("(v1-0-gabc1234, linux, 2026-11-28 12:00:00)", out)
        self.assertNotIn("differ", out)

    def test_a_result_that_differs_fails(self) -> None:
        ok, bad, out = self.compare({**self.RESULTS, "cli/code/d7": "IDS: 1 2 4"}, self.RESULTS)
        self.assertEqual((ok, bad), (0, 1), out)
        self.assertIn("FAIL compare: 2 of 3 results identical", out)
        self.assertIn("differ: cli/code/d7\n", out)

    def test_a_result_the_other_run_has_and_this_one_lacks_fails(self) -> None:
        # (this run's leg ended early: a LegFailed before its results were recorded)
        mine = {k: v for k, v in self.RESULTS.items() if k != "server/follow-up"}
        ok, bad, out = self.compare(mine, self.RESULTS)
        self.assertEqual((ok, bad), (0, 1), out)
        self.assertIn("FAIL compare: 2 of 3 results identical", out)
        self.assertIn("server/follow-up (not in this run)", out)

    def test_a_result_missing_on_either_side_fails(self) -> None:
        for mine, theirs in (({**self.RESULTS, "cli/code/d0": None}, self.RESULTS), (self.RESULTS, {**self.RESULTS, "cli/code/d0": None})):
            ok, bad, out = self.compare(mine, theirs)
            self.assertEqual((ok, bad), (0, 1), out)
            self.assertIn("FAIL compare: 2 of 3 results identical", out)
            self.assertIn("cli/code/d0 (no result here or there)", out)

    def test_a_result_only_this_run_has_is_not_compared(self) -> None:
        # (a newer script's result, under the same legs: the reference has nothing to say about it)
        ok, bad, out = self.compare({**self.RESULTS, "cli/code/d4": "IDS: 1 2 3"}, self.RESULTS)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertIn("PASS compare: 3 of 3 results identical", out)
        self.assertIn("(not compared: cli/code/d4)", out)

    def test_a_reference_of_fewer_legs_compares_in_full_within_them(self) -> None:
        # (a reference that ran fewer legs, or was recorded before a leg was added: every result it has must be here)
        their_meta = {**self.META, "legs": ["depth"]}
        theirs = {"cli/code/d0": "IDS: 1 2 3", "cli/code/d7": "IDS: 1 2 3"}
        ok, bad, out = self.compare(self.RESULTS, theirs, their_meta=their_meta)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertIn("PASS compare: 2 of 2 results identical", out)
        self.assertIn("(not compared: server/follow-up)", out)
        self.assertIn("(legs the other run did not run: server)", out)
        self.assertNotIn("legs / presets / depths differ", out)
        for extra, why in (({"cli/story/d0": "IDS: 5"}, "cli/story/d0 (not in this run)"),
                           ({"cli/code/d0": None}, "cli/code/d0 (no result here or there)"),
                           ({"cli/code/d7": "IDS: 9"}, "differ: cli/code/d7\n")):
            ok, bad, out = self.compare(self.RESULTS, {**theirs, **extra}, their_meta=their_meta)
            self.assertEqual((ok, bad), (0, 1), out)
            self.assertIn(why, out)

    def test_a_reference_with_a_leg_this_run_lacks_compares_the_results_of_both(self) -> None:
        their_meta = {**self.META, "legs": ["depth", "park"]}
        theirs = {"cli/code/d0": "IDS: 1 2 3", "cli/code/d7": "IDS: 1 2 3", "cli/story/d7": None, "park/A back": "x",
                  "park/B back": None}
        mine = {**self.RESULTS, "cli/story/d7": "IDS: 5"}
        ok, bad, out = self.compare(mine, theirs, their_meta=their_meta)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertIn("PASS compare: 2 of 2 results identical", out)
        self.assertIn("(the runs' legs / presets / depths differ: ['depth', 'park'] ['q8'] [0, 4, 7] there; only the results "
                      "of both are compared)", out)
        self.assertIn("(not compared: park/A back, park/B back, server/follow-up, cli/story/d7)", out)
        ok, bad, out = self.compare({**mine, "cli/code/d7": "IDS: 9"}, theirs, their_meta=their_meta)
        self.assertEqual((ok, bad), (0, 1), out)  # (a common result that differs still fails)
        ok, bad, out = self.compare({"server/follow-up": "x"}, theirs, their_meta=their_meta)
        self.assertEqual((ok, bad), (0, 1), out)  # (nothing in common: nothing compared is not a pass)
        self.assertIn("FAIL compare: 0 of 0 results identical", out)

    def test_other_depths_or_presets_compare_the_results_of_both(self) -> None:
        for k, v in (("depths", [0, 7]), ("presets", ["q8", "F"])):
            ok, bad, out = self.compare(self.RESULTS, {**self.RESULTS, "F/server/follow-up": "y"}, their_meta={**self.META, k: v})
            self.assertEqual((ok, bad), (1, 0), out)
            self.assertIn("(the runs' legs / presets / depths differ", out)
            self.assertIn("(not compared: F/server/follow-up)", out)

    def test_another_model_fails(self) -> None:
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, their_meta={**self.META, "model_bytes": 10})
        self.assertEqual((ok, bad), (0, 1), out)
        self.assertIn("ran another model file (m.gguf, 10 bytes)", out)

    def test_a_model_file_is_known_by_its_content_where_both_runs_recorded_it(self) -> None:
        mine = {**self.META, "model_id": "aa"}
        for their_meta, want in (({**mine, "model": "renamed.gguf"}, (1, 0)), ({**mine, "model_id": "bb"}, (0, 1)),
                                 (self.META, (1, 0)), ({**self.META, "model": "renamed.gguf"}, (0, 1))):
            ok, bad, out = self.compare(self.RESULTS, self.RESULTS, meta=mine, their_meta=their_meta)
            self.assertEqual((ok, bad), want, out)

    def test_another_draft_word_list_fails(self) -> None:
        mine = {**self.META, "draft_vocab_sha256": "aa"}
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, meta=mine, their_meta={**mine, "draft_vocab_sha256": "bb"})
        self.assertEqual((ok, bad), (0, 1), out)
        self.assertIn("ran another draft word list (sha256 bb there, aa here)", out)
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, meta=mine)  # (an older run: its name says nothing, so it is said)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertIn("recorded only the name of its draft word list", out)

    def test_draft_counts_that_differ_fail_unless_the_drafts_are_new(self) -> None:
        # (the ids are the same however well the drafts fit, so a build that drafts worse shows only here)
        theirs = {"cli/code/d0": [256, 256, 0, 0], "cli/code/d7": [256, 64, 192, 300]}
        worse = {**theirs, "cli/code/d7": [256, 80, 176, 320]}
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, counts=theirs, their_counts=theirs)
        self.assertEqual((ok, bad), (2, 0), out)
        self.assertIn("PASS compare: draft counts of 1 of 1 drafted runs identical (4.0000 tokens per cycle here, 4.0000 there)", out)
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, counts=worse, their_counts=theirs)
        self.assertEqual((ok, bad), (1, 1), out)
        self.assertIn("FAIL compare: draft counts of 0 of 1 drafted runs identical (3.2000 tokens per cycle here, 4.0000 there)", out)
        self.assertIn("cli/code/d7 [256, 64, 192, 300] there, [256, 80, 176, 320] here", out)
        ok, bad, out = self.compare({**self.RESULTS, "cli/story/sampled": "IDS: 4"}, {**self.RESULTS, "cli/story/sampled": "IDS: 5"},
                                    counts=worse, their_counts=theirs, new_drafts=True)
        self.assertEqual((ok, bad), (1, 0), out)  # (a seeded sampled reply follows the drafts: left out)
        self.assertIn("(compare: draft counts of 0 of 1 drafted runs identical", out)
        self.assertIn("PASS compare: 3 of 3 results identical", out)
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, counts=theirs)  # (an older run has no counts)
        self.assertEqual((ok, bad), (1, 0), out)

    def test_settings_and_options_that_differ_are_named(self) -> None:
        their_meta = {**self.META, "env": {"MK_KV": "K*=6,V*=5"}, "options": {**self.META["options"], "long_tokens": 4096}}
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, their_meta=their_meta)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertIn("(the runs' MK_* settings differ: {'MK_KV': 'K*=6,V*=5'} there, {} here)", out)
        self.assertIn("(the runs' options differ: {'long_tokens': 4096,", out)
        old = {k: v for k, v in self.META.items() if k != "options"}  # (a reference from before the options were recorded)
        ok, bad, out = self.compare(self.RESULTS, self.RESULTS, their_meta=old)
        self.assertEqual((ok, bad), (1, 0), out)
        self.assertNotIn("options differ", out)

    def test_a_reference_that_cannot_be_read_is_a_fail_not_a_traceback(self) -> None:
        no_model = {k: v for k, v in self.META.items() if k not in ("model", "model_bytes")}
        for text, why in ((json.dumps({"meta": no_model, "results": self.RESULTS}), "KeyError: 'model'"),
                          (json.dumps({"meta": self.META})[:40], "JSONDecodeError"),  # (cut short: the run was killed writing it)
                          (json.dumps({"meta": self.META, "results": [1]}), "its results are not an object"),
                          (json.dumps([1, 2]), "TypeError")):
            ok, bad, out = self.compare(self.RESULTS, text=text)
            self.assertEqual((ok, bad), (0, 1), out)
            self.assertIn("FAIL compare: no results to compare with in ", out)
            self.assertIn(why, out)
        with tempfile.TemporaryDirectory() as d:  # (no exactness.json at all)
            chk = self.ex.Check(types.SimpleNamespace(out=os.path.join(d, "here"), new_drafts=False))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                chk.compare(self.META, d)
            self.assertEqual((chk.passed, chk.failed), (0, 1), buf.getvalue())
            self.assertIn("FileNotFoundError", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
