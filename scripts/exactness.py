#!/usr/bin/env python3
"""Checks the README's "Exact output" claims on this build, and with --compare that another build's results are identical."""
import argparse
import base64
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = os.name == "nt"
LEGS = ("depth", "mtp", "sketch", "long", "policy", "chunks", "window", "server", "park", "resume", "deep", "full", "agents", "agents2",
        "agents3", "thinking", "image")
# the KV caches the launchers offer (scripts/serve.sh and serve.bat use F above 176k); a prompt inside the 8-bit window
# never reads a low-bit row.
# E (V at 4 bits, both sides rotated: docs/CONFIGURATION.md's presets) is no launcher's: --presets E runs it. Every run starts
# from q8's settings (empty: the q8_0 cache, no window), so a caller's MK_KV / MK_KV_WIN never reach a q8 check
PRESETS = {"q8": {"MK_KV": "", "MK_KV_WIN": ""}, "D": {"MK_KV": "K*=6,V*=5", "MK_KV_WIN": "2048"},
           "F": {"MK_KV": "K*=5r,V*=5", "MK_KV_WIN": "2048"}, "E": {"MK_KV": "K*=6r,V*=4r", "MK_KV_WIN": "2048"}}
PRESETS_RUN = ("q8", "D", "F")  # (--presets' default)
# the caller's MK_* variables no run takes (a check sets the ones it tests itself): they change a run's output or drafts,
# its prefill, checkpoint or slot path, the server's prompt or reply, or inject a fault. Every run starts without them,
# at the engine's and the server's defaults; exactness.json lists them (meta env_reset)
ENV_RESET = tuple(sorted("""
MK_ATTN_S8 MK_ATT_I8 MK_EMBD_DEVICE MK_EXACT MK_EXACT_SEG MK_EXACT_SPLIT MK_K8 MK_KV_EMU_SPEC MK_KV_WIN_ALL MK_PFX MK_PF_BN
MK_PF_CAP MK_PF_PARTS MK_PF_SLOTS MK_PF_SYNC MK_PF_Y1 MK_PREFILL
MK_COPY_ORACLE MK_DRAFT MK_DRAFT_Q4 MK_DRAFT_SK MK_HEAD_SK MK_LOOKUP MK_MTP MK_MTP_KVC MK_MTP_Q4 MK_MTP_WIN MK_NO_MTP MK_POLICY
MK_AGENTS MK_CK_DEVICE MK_CK_EVERY MK_CK_SLOTS MK_PARK_MIB MK_PAR_RMAX MK_PF_CHUNK MK_PF_MIX MK_PF_SOLO MK_SIDE_MAX
MK_KEEP_CONVERSATIONS MK_KEEP_IDLE_S MK_KEEP_MIB MK_SLOT_CK MK_SLOT_SPILL MK_SOLO MK_STORE_LIVE
MK_CHAT_TEMPLATE_KWARGS MK_CONTENT_SPECIALS MK_IMAGE_ALPHA MK_REASONING_FORMAT MK_STEP_AHEAD MK_THINK_CAP
MK_FAULT MK_TEST_NAN_AT MK_TEST_SLOTS_FAIL_AT
""".split()))
# every MK_POLICY key only chooses drafts, or a form of the kernel with the same bits (docs/CONFIGURATION.md): the first is the defaults, so it comes first in a --batch;
# dq4 last (it sets the draft head for the launches after it, not only its own job)
POLICIES = (("default", ""), ("no gates", "depth=0,drop=0,stop=0,chain=0,h1=0"), ("adaptive depth", "depth=2"),
            ("tight gates", "stop=0.9,drop=0.9"), ("loose gates", "stop=0.05,drop=0.05"),
            ("adaptive depth from 3", "depth=2,dmin=3"), ("4 drafts from position 600", "dctx=600"),
            ("no depth > 5 gates, deepest dropped below 0.9", "g7=0,droplast=0.9"), ("per-draft gates", "stop2=0.6,drop4=0.5"),
            ("own top-1 gates", "chain=0"), ("lookup drafts", "copy=1,cmin=4"),
            ("lookup drafts at 8 rows, 2 MTP drafts after them", "copy=1,cmin=4,cwide=0,ctail=2"),
            ("partial sums kept in L2", "tune=0"), ("draft head on its rows, not their sketch", "dsk=0,dq4=1"), ("lm_head drafts", "dsk=0,dq4=0"))
# the deep pass's keys (a -DMK_MAXD=16 build at --depths above 7), placed before dq4
DEEP_POLICIES = (("16-row pass every cycle", "stop=0,drop=0,droplast=0,tier=0"), ("16-row pass from a chain sum of 1", "tier=1"),
                 ("stop after draft 7 below 0.3", "dstop=0.3"))
ESSAY = "Write a detailed essay of at least 2,000 words on how lighthouses were built, lit and kept, from antiquity to automation."
GREEDY, SAMPLED_REQ = {"temperature": 0}, {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 7}
PROMPTS = {"code": "Write a C++ function that parses a GGUF header.",
           "story": "Tell me a short story about a lighthouse keeper."}
SAMPLED = ["--temp", "1", "--top-p", "0.95", "--top-k", "20", "--seed", "7"]
# MK_PF_CAP values, multiples of 128, that the engine picks from by the free memory (1280 and 640 for a window cache; 512
# and, on a GPU of 100 SMs or more, 1920 are not run); at 640 the checkpoint at a prompt's end is copied straight from the live state
CHUNKS = (2048, 1280, 1024, 768, 640)
SOLO = (100, 0)  # MK_PF_SOLO values: slot prefill chunks of 100 tokens (not a multiple of 32), the whole prompt
# the server checks' system message: with exact reuse a request resumes at a checkpoint (a 64-token grid and each message
# start), so the first turn must span several of them for the follow-up to reuse anything, as an agent's system prompt does
SYSTEM = " ".join([
    "You are a careful assistant for a lighthouse museum.",
    "Answer in plain English, without markdown, headings or lists unless the user asks for one.",
    "Keep answers short: a few lines unless more is requested, and never pad them with filler.",
    "When you are unsure of a fact about lighthouses, keepers or navigation, say so instead of guessing.",
    "Prefer concrete details: the name of a lighthouse, the year it was lit, the range of its light.",
    "When asked for verse, keep the meter simple and the rhymes natural, and do not explain the poem.",
    "Visitors range from children to retired sailors, so avoid jargon or explain it in a few words.",
    "If a request is outside the museum's subject, answer it briefly and politely all the same.",
] * 3)
U1 = "Name three uses of a lighthouse, one line each."
U2 = "Now write a four-line poem about the second one."
U2_EDIT = "Now write a four-line poem about the third one."
U3 = "Which lighthouse is the oldest still in use?"
U4 = "How did a keeper trim a lamp?"
U5 = "Write two lines of verse about fog."
TITLE = "Give a three-word title for a talk on lighthouses."
FORGET = [{"role": "user", "content": "Say hello."}]  # differs from every check's prompt in its first tokens: Check.fresh_reply
THINK_FIRST = 2048  # the thinking check's first turn: max tokens, enough for the thinking to end and the reply to start
IMG_ASK = "Describe this picture in one line."
IMG_EDIT = "Name the colours in this picture, one per line."
IMG_U2 = "Which colour covers more of it?"

DESCRIPTION = """\
Checks the exactness claims of README.md ("Exact output") on this build:
  depth   greedy token ids are identical at every draft depth of --depths (two prompts; the depths above 0 must draft);
          with a preset, on the ~5k-token prompt, past its 8-bit window
  mtp     greedy ids without the MTP layer (--no-mtp, depth 0) equal the drafted ones
  long    the same at no drafts and the deepest over --long-tokens of output: a near-tie can take 1,000 tokens to come up
          (each cache; a run shorter than --long-min fails: it would prove nothing)
  policy  greedy ids under every draft policy of POLICIES equal the long check's without drafts (MK_POLICY empty: the
          first is the engine's defaults whatever the caller set); at --depths above 7 also DEEP_POLICIES
  chunks  with exact reuse (MK_EXACT=1) the state digest and greedy ids after a ~5k-token prompt do not depend on the
          prefill chunk size (MK_PF_CAP, which the engine's MK_VERBOSE line must show it runs; each cache)
  window  with 8 bits on every side and a window beside them (MK_KV='K*=8,V*=8' MK_KV_WIN=640 MK_KV_WIN_ALL=1: the
          ring's rows are the cache's), the ids of the plain q8_0 cache: greedy at no drafts and the deepest, long enough that the window
          moves while it decodes, then a follow-up, an edit and a sampled follow-up on a warm server (q8_0)
  server  with --exact-reuse, a follow-up turn, an edited turn and a sampled follow-up (fixed seed) on a warm server
          equal the same request sent to a fresh server (and the warm server did reuse its cache; each cache)
  park    conversations parked in host memory and brought back, and one kept beside a side request, answer like a fresh
          server (the log must show the park and the side request; each cache)
  resume  new sessions resumed at the pinned system-prompt checkpoint, live and after a park, answer like a fresh server
  deep    the server check at ~--deep-tokens of context, as the launchers run it (120k, their prefill chunk), plus an edit
          inside the prompt and the first turn without drafts (each cache). Long context, not the deep pass: a
          -DMK_MAXD=16 build reaches it at --depths above 7
  full    a follow-up at ~--full-tokens on preset F at 262,144, serve.bat's default up there
  agents  with --agents 1 (MK_EXACT), the chunks prompt fed in slot prefill chunks of 100 tokens (MK_PF_SOLO, which the
          server's -v line must show it runs) gets the greedy reply it gets fed whole (q8_0, and preset F past its window)
  agents2 with --agents 2, a 512-token essay and the chunks prompt sent one after the other, so that the second is
          prefilled between the first's steps and the two then decode in one batched pass (GET /slots must show both
          decoding at once), each get the greedy reply they get alone (q8_0, and preset F past its window)
  agents3 the same with --agents 3 and three requests, all three decoding at once
  thinking with thinking on, a follow-up over /v1/messages (as Claude Code sends one: the reply's thinking and text
          blocks back) and over /v1/responses (as Codex does: its reasoning and message items back) on a warm server
          equals the same request on a fresh server (q8_0; the first turn must have thought)
  image   with --mmproj, an image turn's follow-up, an edit of the text after the image (a resume inside the image
          feeds it again) and the turn with another image (the image-identity cut) on a warm server equal a fresh
          server's (q8_0; without a vision projector or library: SKIP)
mtp and policy also run on the presets past their window (mtp: each, the depth check's prompt; policy: F, the long
check's).
The fresh server of window, server, park, resume, deep, full, thinking and image is a reference server, one per cache, context and
options, which answers their requests after the last check. It parks nothing, and an unrelated request before each of them
makes the engine start over: a request that reused any prompt token there is a FAIL.
Every result goes to <out>/exactness.json. --compare DIR then checks that another build's results (Windows against Linux,
or the previous release) are identical, and the draft counts of its CLI runs with them. Needs the GPU to itself. --presets narrows the caches, --legs the checks; deep and
full take most of the time: the reference server reads the whole prompt again for each request."""


class LegFailed(Exception):
    def __init__(self, what, detail=""):
        super().__init__(what)
        self.what, self.detail = what, detail


def long_prompt(functions=240):
    lines = ["Explain what each of these functions computes.", "", "```python"]
    for i in range(1, functions + 1):
        lines += [f"def step_{i}(x, y):", f"    return (x * {i} + y) % {997 + i}", ""]
    return "\n".join(lines + ["```"])


def quoted(s):
    """one argument of a --batch line: '...' is taken literally there (main refuses an --out with a quote)"""
    assert "'" not in s, s
    return f"'{s}'"


def tail(path, n=8):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:]).rstrip() or "(empty)"
    except OSError:
        return "(no output)"


def first_difference(a, b):
    if a is None or b is None:
        return "no ids"
    x, y = a.split()[1:], b.split()[1:]  # (after "IDS:")
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return f"first difference at output token {i}"
    return "same" if len(x) == len(y) else f"lengths {len(x)} / {len(y)}"


def port_open(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def file_id(path, n=16 << 20):
    """a model file by its content, whatever its name: sha256 of its first and last 16 MiB"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n))
        f.seek(max(n, os.path.getsize(path) - n))
        h.update(f.read(n))
    return h.hexdigest()


def build_info():
    info = os.path.join(HERE, "BUILD_INFO.txt")  # (release packages; PowerShell's utf8 starts it with a BOM)
    if os.path.isfile(info):
        with open(info, encoding="utf-8-sig", errors="replace") as f:
            return f.readline().strip()
    try:
        r = subprocess.run(["git", "-C", HERE, "describe", "--always", "--dirty"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_env():
    """the caller's environment as every run starts from it: without ENV_RESET's variables"""
    return {k: v for k, v in os.environ.items() if k not in ENV_RESET}


def home_as_tilde(value, home=None):
    """value with the home folder written as ~ where a path starts with it (exactness.json is shared for --compare: no
    account name in it); on Windows either separator and any case"""
    home = (os.path.expanduser("~") if home is None else home).rstrip("\\/")
    parts = [p for p in re.split(r"[\\/]", home) if p]
    if home == "~" or not parts or parts == [home] and home.endswith(":"):  # (no home, or a root: nothing to hide)
        return value
    pat = r"[\\/]".join(map(re.escape, re.split(r"[\\/]", home)))
    # (the whole folder: at the value's start or after a list separator, and followed by a separator or the end)
    return re.sub(r"(?<![^\s;:,=\"'])" + pat + r"(?=[\\/;:,\"'\s]|$)", "~", value, flags=re.IGNORECASE if WIN else 0)


def recorded_env():
    """the MK_* environment a result records (the caller's; env_reset beside it names the ones no run takes), sorted,
    paths under the home folder as ~, without any variable whose name marks a secret: one of these words between its _
    (MK_API_KEY, MK_CLIENT_KEY; the rule of gate.sh's MANIFEST and the state-file key)"""
    secret = {"KEY", "TOKEN", "SECRET", "PASS", "PASSWORD", "APIKEY", "PASSWD", "PWD", "AUTH",
              "CREDENTIAL", "CREDENTIALS"}
    return {k: home_as_tilde(v) for k, v in sorted(os.environ.items())
            if k.startswith("MK_") and not secret & set(k.upper().split("_"))}


def user(text):
    return {"role": "user", "content": text}


def assistant(reply):
    return {"role": "assistant", "content": reply["content"] or ""}


def assistant_r(reply):
    """the reply as an assistant turn with its reasoning (what Server.messages / Server.responses send back)"""
    return {"role": "assistant", "content": reply["content"] or "", "reasoning": reply["reasoning"]}


def picture(which):
    """a 384 x 256 RGB PNG as a data: URL (about 96 image tokens: more than a 64-token checkpoint step): A red, its right
    third blue; B black with a yellow square in the middle"""
    w, h = 384, 256

    def px(x, y):
        if which == "A":
            return (40, 60, 220) if x >= 256 else (200, 30, 30)
        return (230, 200, 20) if 128 <= x < 256 and 64 <= y < 192 else (0, 0, 0)

    raw = b"".join(b"\0" + bytes(c for x in range(w) for c in px(x, y)) for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def with_image(url, text):
    return user([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}])


SYS = {"role": "system", "content": SYSTEM}
SYS_LONG = {"role": "system", "content": SYSTEM + "\n\n" + long_prompt()}  # (past a preset's 8-bit window)


def sys_other(i):
    return {"role": "system", "content": f"You work at museum number {i}. {SYSTEM}\n\n{long_prompt(240 + 8 * i)}"}


class Server:
    """server/mk_server.py with exact reuse on --port, more options and environment; stops it (and waits for its exit)
    when the block ends"""

    def __init__(self, chk, name, args=(), env=None, ctx=32768):
        self.chk, self.name, self.args, self.env, self.ctx = chk, name, list(args), env or {}, ctx
        self.url = f"http://127.0.0.1:{chk.a.port}"
        self.log = chk.path(name, "log")
        self.asked = False  # (a request went through Check.fresh_reply)

    def __enter__(self):
        a = self.chk.a
        if port_open(a.port):
            raise LegFailed(f"{self.name}: port {a.port} is in use (--port)")
        cmd = [a.python, os.path.join(HERE, "server", "mk_server.py"), "-m", a.model, "--port", str(a.port), "-c", str(self.ctx),
               "--kv", "q8", "-d", str(max(a.depths)), "--exact-reuse", "-v"] + self.args  # (-v: logged() greps its lines)
        if a.draft_vocab:
            cmd += ["--draft-vocab", a.draft_vocab]
        env = {k: v for k, v in run_env().items() if k != "MK_API_KEY"}  # (its own server: the requests carry no key)
        self.logf = open(self.log, "wb")
        try:
            self.p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=self.logf, stderr=subprocess.STDOUT,
                                      env={**env, "MK_KEEP_WARM_S": "0", **PRESETS["q8"], **self.env})
        except OSError as e:
            self.logf.close()
            raise LegFailed(f"{self.name}: cannot start {a.python} ({e})")
        end = time.monotonic() + a.timeout
        while time.monotonic() < end:
            if self.p.poll() is not None:
                self.logf.close()
                raise LegFailed(f"{self.name}: the server exited with code {self.p.returncode}", tail(self.log))
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        if self.env.get("MK_KV_WIN") and not self.logged(WINDOW_ON):
                            self.stop()
                            raise LegFailed(f"{self.name}: the engine reports no KV window: the preset did not take effect", tail(self.log))
                        return self
            except OSError:  # (refused while it starts; 503 while the model loads)
                pass
            time.sleep(0.5)
        self.stop()
        raise LegFailed(f"{self.name}: not ready after {a.timeout} s", tail(self.log))

    def __exit__(self, *exc):
        self.stop()

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.logf.close()
        # (Windows: a venv's python.exe is a launcher, and its child, the server, is still exiting when the launcher is gone)
        end = time.monotonic() + 120
        while port_open(self.chk.a.port) and time.monotonic() < end:
            time.sleep(0.5)

    def logged(self, pattern):
        """the pattern anywhere in this server's log so far"""
        self.logf.flush()
        with open(self.log, encoding="utf-8", errors="replace") as f:
            return re.search(pattern, f.read()) is not None

    def count(self, text):
        """tokens of the text, by the server's own tokenizer"""
        req = urllib.request.Request(self.url + "/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.chk.a.timeout) as r:
                return len(json.load(r)["tokens"])
        except (OSError, ValueError, KeyError) as e:
            raise LegFailed(f"{self.name}: /tokenize failed ({e})", tail(self.log))

    def fit(self, target):
        """long_prompt of about target tokens: within 3%, else a LegFailed (too short would test the wrong depth)"""
        n = max(8, target // 24)
        for _ in range(6):
            text = long_prompt(n)
            got = self.count(text)
            if abs(got - target) <= target * 0.03:
                return text, got
            n = max(8, n * target // max(got, 1))
        raise LegFailed(f"{self.name}: no prompt within 3% of {target} tokens ({got} with {n} functions)")

    def chat(self, messages, opts):
        body = {"messages": messages, "max_tokens": 128, "stream": False, "chat_template_kwargs": {"enable_thinking": False}, **opts}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.chk.a.timeout) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            raise LegFailed(f"{self.name}: HTTP {e.code}", e.read()[:500].decode(errors="replace"))
        except (OSError, ValueError) as e:
            raise LegFailed(f"{self.name}: the request failed ({e})", tail(self.log))
        c = d["choices"][0]
        usage = d.get("usage") or {}
        reply = {"content": c["message"].get("content"), "reasoning": c["message"].get("reasoning_content"),
                 "finish": c.get("finish_reason"), "tokens": usage.get("completion_tokens")}
        # (the reused prompt tokens are returned apart from the reply: a fresh server's are 0, so they are not compared)
        return reply, (usage.get("prompt_tokens_details") or {}).get("cached_tokens")

    def decoding(self):
        """how many slots decode now, and whether any works (GET /slots of an --agents server; 0, False if it fails)"""
        try:
            with urllib.request.urlopen(self.url + "/slots", timeout=10) as r:
                states = [d.get("state") for d in json.load(r)]
        except (OSError, ValueError, TypeError, AttributeError):
            return 0, False
        return states.count("decode"), any(s in ("prefill", "decode") for s in states)

    def at_once(self, cases):
        """each case's chat() request sent once the one before it is in a slot; their replies, and the most slots GET /slots
        saw decoding at once while they ran"""
        got, errs, most, threads = {}, [], 0, []

        def ask(k, m, o):
            try:
                got[k] = self.chat(m, o)[0]
            except LegFailed as e:
                errs.append(e)
        for k, (m, o) in cases.items():
            t = threading.Thread(target=ask, args=(k, m, o), daemon=True)
            t.start()
            threads.append(t)
            while t.is_alive():  # (the next request once this one works: prefilled or decoding)
                n, busy = self.decoding()
                most = max(most, n)
                if busy:
                    break
                time.sleep(0.05)
        while any(t.is_alive() for t in threads):
            most = max(most, self.decoding()[0])
            time.sleep(0.05)
        if errs:
            raise errs[0]
        return got, most

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.chk.a.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise LegFailed(f"{self.name}: HTTP {e.code}", e.read()[:500].decode(errors="replace"))
        except (OSError, ValueError) as e:
            raise LegFailed(f"{self.name}: the request failed ({e})", tail(self.log))

    def messages(self, messages, opts):
        """chat() over /v1/messages with thinking on, the conversation as Claude Code sends it (the system message as
        system, an assistant turn as its thinking and text blocks); the reply in chat()'s form, and the reused prompt
        tokens (usage.cache_read_input_tokens)"""
        conv, system = [], None
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "assistant":
                blocks = [{"type": "thinking", "thinking": m["reasoning"], "signature": ""}] if m.get("reasoning") else []
                blocks += [{"type": "text", "text": m["content"]}] if m["content"] else []
                conv.append({"role": "assistant", "content": blocks or ""})
            else:
                conv.append({"role": m["role"], "content": m["content"]})
        body = dict(model="mk", messages=conv, max_tokens=opts.get("max_tokens", 128), stream=False,
                    thinking={"type": "enabled", "budget_tokens": THINK_FIRST}, **{k: v for k, v in opts.items() if k != "max_tokens"})
        if system is not None:
            body["system"] = system
        d = self.post("/v1/messages", body)
        blocks, usage = d.get("content") or [], d.get("usage") or {}
        reply = {"content": "".join(b.get("text") or "" for b in blocks if b.get("type") == "text"),
                 "reasoning": "".join(b.get("thinking") or "" for b in blocks if b.get("type") == "thinking") or None,
                 "finish": d.get("stop_reason"), "tokens": usage.get("output_tokens")}
        return reply, usage.get("cache_read_input_tokens")

    def responses(self, messages, opts):
        """chat() over /v1/responses with the chat template's default thinking (on), the conversation as Codex sends it
        (store false; the system message as instructions, an assistant turn as its reasoning and message items); the
        reply in chat()'s form, and the reused prompt tokens (usage.input_tokens_details.cached_tokens)"""
        items, system = [], None
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "assistant":
                if m.get("reasoning"):
                    items.append({"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": m["reasoning"]}]})
                if m["content"]:
                    items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": m["content"]}]})
            else:
                items.append({"type": "message", "role": m["role"], "content": [{"type": "input_text", "text": m["content"]}]})
        body = dict(model="mk", input=items, store=False, stream=False, max_output_tokens=opts.get("max_tokens", 128),
                    **{k: v for k, v in opts.items() if k != "max_tokens"})
        if system is not None:
            body["instructions"] = system
        d = self.post("/v1/responses", body)
        out, usage = d.get("output") or [], d.get("usage") or {}

        def text(kind):  # (the text of the output items of a kind)
            return "".join(p.get("text") or "" for it in out if it.get("type") == kind for p in it.get("content") or [])
        reply = {"content": text("message"), "reasoning": text("reasoning") or None, "finish": d.get("status"),
                 "tokens": usage.get("output_tokens")}
        return reply, (usage.get("input_tokens_details") or {}).get("cached_tokens")


WINDOW_ON = r"KV recent window"  # the engine's load line for a window ring (loader.cu)
# MK_VERBOSE's chunk lines: the engine's at load (the prefill chunk it runs), the --agents server's at start (its slot
# prefill chunk, MK_PF_SOLO)
PF_CHUNK = r"^\[mk\] prefill chunk: (\d+) tokens"
SLOT_CHUNK = r"^\[mk\] slot prefill chunk: (\d+) tokens"


def chunk_took_effect(name, log, pattern, label, setting, want):
    """the log's chunk line names the chunk the check runs at (setting = want), else a LegFailed: a chunk setting that did
    not take effect would make the chunk checks compare a run with itself"""
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            lines = [m.group(0) for m in re.finditer(pattern + r".*$", f.read(), re.M)]
    except OSError:
        lines = []
    got = sorted({int(re.match(pattern, ln).group(1)) for ln in lines})
    if not got:
        raise LegFailed(f"{name}: no '[mk] {label}' line in its log (MK_VERBOSE), so {setting}={want} is not shown to have "
                        "taken effect", tail(log))
    if got != [want]:
        raise LegFailed(f"{name}: the log names a {label} of {' / '.join(map(str, got))} tokens, not the {want} of "
                        f"{setting}={want}", "\n".join(lines))


def picked_chunk(name, log):
    """the prefill chunk the engine's log line names (the launchers leave the choice to the engine)"""
    with open(log, encoding="utf-8", errors="replace") as f:
        got = sorted({int(m.group(1)) for m in re.finditer(PF_CHUNK, f.read(), re.M)})
    if len(got) != 1:
        raise LegFailed(f"{name}: its log names {len(got)} prefill chunks, not one ('[mk] prefill chunk')", tail(log))
    return got[0]


class Check:
    def __init__(self, a):
        self.a = a
        self.out = os.path.abspath(a.out)
        self.rec = {}
        self.counts = {}  # a CLI result's [tokens, cycles, accepted drafts, drafts], by its key in rec
        self.queued = {}  # against_fresh's cases by the reference server they need
        self.passed = self.failed = 0
        os.makedirs(self.out, exist_ok=True)

    def path(self, name, ext):
        return os.path.join(self.out, f"{name}.{ext}")

    def verdict(self, ok, what, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {what}", flush=True)
        if not ok and detail:
            print("     " + detail.replace("\n", "\n     "), flush=True)
        if ok:
            self.passed += 1
        else:
            self.failed += 1

    def cli(self, name, args, env=None):
        """one qwen38_mk process, stdout / stderr to <name>.out / .err"""
        a = self.a
        cmd = [a.bin, "-m", a.model, "--kv", "q8"] + (["--draft-vocab", a.draft_vocab] if a.draft_vocab else []) + args
        with open(self.path(name, "out"), "wb") as o, open(self.path(name, "err"), "wb") as e:
            try:
                # (MK_VERBOSE=1: err_has() greps the load's detail lines, which a caller's MK_VERBOSE=0 would hide)
                rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=o, stderr=e, timeout=a.timeout,
                                    env={**run_env(), "MK_VERBOSE": "1", **PRESETS["q8"], **(env or {})}).returncode
            except subprocess.TimeoutExpired:
                rc = "a timeout"
        if rc != 0:
            raise LegFailed(f"{name}: qwen38_mk ended with {rc}", tail(self.path(name, "err")))
        if env and env.get("MK_KV_WIN") and not self.err_has(name, WINDOW_ON):
            raise LegFailed(f"{name}: the engine reports no KV window: the preset did not take effect", tail(self.path(name, "err")))

    def batch(self, name, jobs, extra=(), n=256, ctx=8192, env=None):
        """jobs [(output name, job arguments)] in one process (one model load)"""
        lines = [" ".join(quoted(x) for x in args + ["-n", str(n), "--ids", "--quiet", "-o", os.path.join(self.out, job)])
                 for job, args in jobs]
        with open(self.path(name, "jobs"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        self.cli(name, ["-c", str(ctx), "--batch", self.path(name, "jobs")] + list(extra), env)

    def tag(self, preset, key):
        """a result's key; q8_0's stay unprefixed, so a reference without preset results still compares"""
        return key if preset == "q8" else f"{preset}/{key}"

    def long_file(self, ask=""):
        prompt = self.path("long_ask" if ask else "chunks_prompt", "txt")
        with open(prompt, "w", encoding="utf-8", newline="\n") as f:
            f.write(long_prompt() + (f"\n\nSkip those functions. {ask}" if ask else ""))
        return prompt

    def ids(self, name):
        try:
            with open(self.path(name, "out"), encoding="utf-8", errors="replace") as f:
                return next((ln.strip() for ln in f if ln.startswith("IDS:")), None)
        except OSError:
            return None

    def ran(self, key, name):
        """records a run's ids as the result key, and its draft counts beside it; the ids"""
        self.rec[key] = self.ids(name)
        m = re.search(r"decode (\d+) tok in .*\| cycles (\d+), accepted (\d+)/(\d+) drafts", tail(self.path(name, "err"), 200))
        if m:
            self.counts[key] = [int(x) for x in m.groups()]
        return self.rec[key]

    def err_match(self, name, pattern):
        m = re.search(pattern, tail(self.path(name, "err"), 200))
        return m.group(1) if m else None

    def err_has(self, name, pattern):
        """the pattern anywhere in <name>.err (the whole file: the engine's load lines are not in its tail)"""
        try:
            with open(self.path(name, "err"), encoding="utf-8", errors="replace") as f:
                return re.search(pattern, f.read()) is not None
        except OSError:
            return False

    def drafted(self, name):
        """True if the job's decode made drafts (its "accepted A/B drafts" line with B > 0)"""
        b = self.err_match(name, r"accepted \d+/(\d+) drafts")
        return b is not None and int(b) > 0

    def same(self, what, got):
        """a verdict on whether the labelled results in got are all present and identical"""
        vals = list(got.values())
        ok = None not in vals and len(set(vals)) == 1
        ref = next(iter(got))
        if all(v is None or v.startswith("IDS:") for v in vals):
            detail = "; ".join(f"{k} vs {ref}: {first_difference(got[ref], v)}" for k, v in got.items() if k != ref)
        else:
            detail = "; ".join(f"{k}: {v}" for k, v in got.items())
        self.verdict(ok, what, detail)

    def depth(self):
        d = self.a.depths
        for n in d:  # (a process per depth, as a user runs it: a --batch engine is built for its deepest job)
            jobs = [(f"depth_{p}_d{n}", ["-p", t, "-d", str(n)]) for p, t in PROMPTS.items()]
            if n == max(d):
                jobs.append(("sampled_story", ["-p", PROMPTS["story"], "-d", str(n)] + SAMPLED))
            self.batch(f"depth_d{n}", jobs)
        for p in PROMPTS:
            got = {f"d{n}": self.ran(f"cli/{p}/d{n}", f"depth_{p}_d{n}") for n in d}
            what = f"depth, {p} prompt: greedy ids identical at {', '.join(map(str, d))} drafts"
            undrafted = [f"d{n}" for n in d if n > 0 and not self.drafted(f"depth_{p}_d{n}")]
            if undrafted:  # (every depth then ran plain decoding: identical ids would prove nothing)
                self.verdict(False, what, f"{', '.join(undrafted)} made no drafts (no MTP layer in the model, or MK_NO_MTP is "
                                          "set), so depth independence is untested")
            else:
                self.same(what, got)
        self.ran("cli/story/sampled", "sampled_story")  # (--compare only: across depths only the distribution is kept)
        self.slots_kernel(max(d))
        for preset in self.a.presets:
            if preset == "q8":
                continue
            got, args = {}, ["-c", "16384", "-f", self.long_file(), "-n", "256", "--ids", "--quiet"]
            for n in d:
                self.cli(f"depth_{preset}_d{n}", args + ["-d", str(n)], PRESETS[preset])
                got[f"d{n}"] = self.ran(f"cli/{preset}/d{n}", f"depth_{preset}_d{n}")
            undrafted = [f"d{n}" for n in d if n > 0 and not self.drafted(f"depth_{preset}_d{n}")]
            what = f"depth, preset {preset} past its window: greedy ids identical at {', '.join(map(str, d))} drafts"
            if undrafted:
                self.verdict(False, what, f"{', '.join(undrafted)} made no drafts, so depth independence is untested")
            else:
                self.same(what, got)

    def slots_kernel(self, top):
        """the depth check's prompts on the parallel slots' decode kernel (MK_SOLO=0): the ids and the drafts of the kernel
        that one sequence runs on"""
        self.batch("depth_slots", [(f"depth_{p}_slots", ["-p", t, "-d", str(top)]) for p, t in PROMPTS.items()], env={"MK_SOLO": "0"})
        if not self.err_has("depth_slots", r"MK_SOLO=0: every decode launch"):
            what = "depth: greedy ids of the parallel slots' decode kernel equal those of the kernel for one sequence"
            if top > 7 or self.err_has("depth_slots", r"\[mk\] developer build"):
                print("     (this build has one decode kernel: MK_SOLO=0 is not compared)", flush=True)
            else:
                self.verdict(False, what, "the MK_SOLO=0 run did not report it, so both ran on the same kernel: nothing is compared")
            return
        for p in PROMPTS:
            key, one = f"cli/{p}/slots", f"cli/{p}/d{top}"
            what = f"depth, {p} prompt: greedy ids and draft counts at {top} drafts identical on the parallel slots' decode kernel"
            self.ran(key, f"depth_{p}_slots")
            if self.counts.get(key) != self.counts.get(one):
                self.verdict(False, what, f"[tokens, cycles, accepted, drafted]: {self.counts.get(one)} on one sequence's kernel, "
                                          f"{self.counts.get(key)} on the slots'")
            else:
                self.same(what, {f"d{top}": self.rec.get(one), "slots' kernel": self.rec[key]})

    def mtp(self):
        top = f"d{max(self.a.depths)}"
        self.batch("nomtp", [(f"nomtp_{p}", ["-p", t, "-d", "0"]) for p, t in PROMPTS.items()], ["--no-mtp"])
        off = self.err_has("nomtp", r"MTP layer off")  # (the engine's load line: --no-mtp took effect)
        for p in PROMPTS:
            got = {"no MTP layer": self.ran(f"cli/{p}/nomtp", f"nomtp_{p}"), top: self.rec.get(f"cli/{p}/{top}")}
            what = f"mtp, {p} prompt: greedy ids without the MTP layer equal those at {top[1:]} drafts"
            if not off:
                self.verdict(False, what, "the --no-mtp run did not report 'MTP layer off', so it ran with the layer: nothing is compared")
            elif not self.drafted(f"depth_{p}_{top}"):  # (the depth check's run, which mtp needs)
                self.verdict(False, what, f"{top} made no drafts (no MTP layer in the model, or MK_NO_MTP is set), so both sides "
                                          "ran plain decoding")
            else:
                self.same(what, got)
        for preset in self.a.presets:  # (the depth check's prompt past the preset's window, its run without drafts)
            if preset == "q8":
                continue
            name = f"nomtp_{preset}"
            self.cli(name, ["-c", "16384", "-f", self.long_file(), "-n", "256", "--ids", "--quiet", "-d", "0", "--no-mtp"], PRESETS[preset])
            got = {"no MTP layer": self.ran(f"cli/{preset}/nomtp", name), top: self.rec.get(f"cli/{preset}/{top}")}
            what = f"mtp, preset {preset} past its window: greedy ids without the MTP layer equal those at {top[1:]} drafts"
            if not self.err_has(name, r"MTP layer off"):
                self.verdict(False, what, "the --no-mtp run did not report 'MTP layer off', so it ran with the layer: nothing is compared")
            elif not self.drafted(f"depth_{preset}_{top}"):
                self.verdict(False, what, f"{top} made no drafts, so both sides ran plain decoding")
            else:
                self.same(what, got)

    def sketch(self):
        """the main head on the sketch of the output layer (MK_HEAD_SK=1), every row beside the full pass (policy msk=2)"""
        top = f"d{max(self.a.depths)}"
        jobs = [(f"sketch_{p}", ["-p", t, "-d", top[1:]]) for p, t in PROMPTS.items()]
        jobs += [("sketch_sampled", ["-p", PROMPTS["story"], "-d", top[1:]] + SAMPLED),
                 ("sketch_top_p", ["-p", PROMPTS["story"], "-d", top[1:], "--temp", "1", "--top-p", "0.95", "--top-k", "0", "--seed", "7"]),
                 ("sketch_top_k", ["-p", PROMPTS["story"], "-d", top[1:], "--temp", "1", "--top-p", "1", "--top-k", "20", "--seed", "7"]),
                 ("sketch_penalty", ["-p", PROMPTS["story"], "-d", top[1:], "--presence-penalty", "0.5", "--frequency-penalty", "0.3"] + SAMPLED)]
        self.batch("sketch", jobs, env={"MK_HEAD_SK": "1", "MK_POLICY": "msk=2"})
        if self.err_has("sketch", r"MK_HEAD_SK ignored"):
            print("     (this GPU is too small for MK_HEAD_SK=1: not compared)", flush=True)
            return
        for p in PROMPTS:
            self.same(f"sketch, {p} prompt: greedy ids of the main head on the sketch (MK_HEAD_SK=1) equal those of the full pass",
                      {top: self.rec.get(f"cli/{p}/{top}"), "sketch": self.ran(f"cli/{p}/sketch", f"sketch_{p}")})
        self.same("sketch, sampled: the reply on the sketch equals the full pass's of the same seed",
                  {top: self.rec.get("cli/story/sampled"), "sketch": self.ran("cli/story/sketch_sampled", "sketch_sampled")})
        what = "sketch: every decoded row keeps the candidates of the full pass, bit for bit (greedy, sampled, top_k off, top_p off, penalties)"
        m = re.search(r"output sketch: (\d+) rows compared with the full pass, (\d+) differ", tail(self.path("sketch", "err"), 200))
        self.verdict(m is not None and int(m[1]) > 0 and int(m[2]) == 0, what, m[0] if m else "the run did not report its comparison")

    def long(self):
        # ("code": past a preset's window, and with an essay to write: asked about the functions, the model stops near 600 tokens)
        top, sources = max(self.a.depths), {"code": ["-f", self.long_file(ESSAY)], "essay": ["-p", ESSAY]}
        for preset in self.a.presets:
            for p, src in sources.items():
                if p == "essay" and preset != "q8":  # (a short prompt: its first ~2k tokens never leave the 8-bit window)
                    continue
                got = {}
                for n in (0, top):
                    name = f"long_{preset}_{p}_d{n}"
                    self.cli(name, ["-c", "16384", *src, "-n", str(self.a.long_tokens), "-d", str(n), "--ids", "--quiet"], PRESETS[preset])
                    got[f"d{n}"] = self.ran(f"long/{preset}/{p}/d{n}", name)
                made = len(got["d0"].split()) - 1 if got["d0"] else 0
                what = f"long, {preset}, {p}: greedy ids over {made} tokens identical at no drafts and {top}"
                if made < self.a.long_min:
                    self.verdict(False, what, f"only {made} tokens at no drafts (--long-min {self.a.long_min}), so a late near-tie is untested")
                elif not self.drafted(f"long_{preset}_{p}_d{top}"):
                    self.verdict(False, what, f"d{top} made no drafts, so both sides ran plain decoding")
                else:
                    self.same(what, got)

    def policy(self):
        # (MK_POLICY empty: the default job, which sets no --policy, runs the engine's defaults whatever the caller set)
        top = max(self.a.depths)
        pols = POLICIES[:-1] + DEEP_POLICIES + POLICIES[-1:] if top > 7 else POLICIES
        jobs = [(f"policy_{i}", ["-p", ESSAY, "-d", str(top)] + (["--policy", spec] if spec else [])) for i, (_, spec) in enumerate(pols)]
        self.batch("policy", jobs, n=self.a.long_tokens, ctx=16384, env={"MK_POLICY": ""})
        got = {"no drafts": self.rec.get("long/q8/essay/d0")}
        for i, (label, _) in enumerate(pols):
            got[label] = self.ran(f"policy/{label}", f"policy_{i}")
        what = "policy: greedy ids under every draft policy equal no drafts"
        if not self.drafted("policy_0"):
            self.verdict(False, what, "the default policy made no drafts, so nothing is compared")
        else:
            self.same(what, got)
        if "F" not in self.a.presets:
            return
        # preset F (the served one) on the long check's prompt past its window, against that check's run without drafts
        src = ["-f", self.long_file(ESSAY), "-d", str(top)]
        jobs = [(f"policy_F_{i}", src + (["--policy", spec] if spec else [])) for i, (_, spec) in enumerate(POLICIES)]
        self.batch("policy_F", jobs, n=self.a.long_tokens, ctx=16384, env={**PRESETS["F"], "MK_POLICY": ""})
        got = {"no drafts": self.rec.get("long/F/code/d0")}
        for i, (label, _) in enumerate(POLICIES):
            got[label] = self.ran(f"F/policy/{label}", f"policy_F_{i}")
        what = "policy F past its window: greedy ids under every draft policy equal no drafts"
        if not self.drafted("policy_F_0"):
            self.verdict(False, what, "the default policy made no drafts, so nothing is compared")
        else:
            self.same(what, got)

    def chunks(self):
        args = ["-c", "16384", "-f", self.long_file(), "-n", "64", "-d", str(max(self.a.depths)), "--digest", "--ids", "--quiet"]
        caps = ", ".join(map(str, CHUNKS))
        for preset in self.a.presets:
            label = "" if preset == "q8" else f" {preset}"
            for cap in CHUNKS:
                name = f"chunks_{preset}_{cap}"
                self.cli(name, args, {"MK_EXACT": "1", "MK_PF_CAP": str(cap), **PRESETS[preset]})
                # (each cap a multiple of 128 and no longer than the presets' window rings: the engine runs it as asked)
                chunk_took_effect(name, self.path(name, "err"), PF_CHUNK, "prefill chunk", "MK_PF_CAP", cap)
                self.rec[self.tag(preset, f"chunks/{cap}/digest")] = self.err_match(name, r"state digest after the prefill: ([0-9a-f]+)")
                self.ran(self.tag(preset, f"chunks/{cap}/ids"), name)
            n = self.err_match(f"chunks_{preset}_{CHUNKS[0]}", r"prompt (\d+) tok") or "?"
            self.same(f"chunks{label}: MK_EXACT state digest after a {n}-token prompt identical at prefill chunks of {caps}",
                      {f"chunk {c}": self.rec[self.tag(preset, f"chunks/{c}/digest")] for c in CHUNKS})
            self.same(f"chunks{label}: greedy ids identical at prefill chunks of {caps}",
                      {f"chunk {c}": self.rec[self.tag(preset, f"chunks/{c}/ids")] for c in CHUNKS})

    def window(self):
        if "q8" not in self.a.presets:
            print("SKIP window: it checks q8_0 (--presets)", flush=True)
            return
        # (MK_KV names the 8 bits the cache has anyway: without it the engine opens no window)
        top, ring = max(self.a.depths), {"MK_KV": "K*=8,V*=8", "MK_KV_WIN": "640", "MK_KV_WIN_ALL": "1"}
        src, got = ["-c", "16384", "-f", self.long_file(ESSAY), "-n", "768", "--ids", "--quiet"], {}
        for label, name, d, env in (("no window", "window_plain", top, None), ("window, no drafts", "window_d0", 0, ring),
                                    (f"window, {top} drafts", f"window_d{top}", top, ring)):
            self.cli(name, src + ["-d", str(d)], env)
            got[label] = self.ran(f"window/{label}", name)
        first = int(self.err_match("window_plain", r"prompt (\d+) tok") or 0)
        last = first + (len(got["no window"].split()) - 1 if got["no window"] else 0)
        what = f"window: greedy ids with a window of 8-bit rows beside the q8_0 cache equal those without one (positions {first} to {last})"
        if first // 640 == last // 640:
            self.verdict(False, what, "no multiple of 640 among them, so the window never moved")
        elif not self.drafted(f"window_d{top}"):
            self.verdict(False, what, f"{top} made no drafts, so the drafted rows of a window are untested")
        else:
            self.same(what, got)
        first = [SYS_LONG, user(U1)]
        with Server(self, "window_warm", env=ring) as s:
            r1, _ = s.chat(first, GREEDY)
            cases, warm, cached = self.turn_cases(first + [assistant(r1)]), {}, {}
            for k, (m, o) in cases.items():
                warm[k], cached[k] = s.chat(m, o)
        self.against_fresh("window", "q8", cases, warm, cached, min_cached=1024)

    def against_fresh(self, leg, preset, cases, warm, cached, env=None, ctx=32768, min_cached=1, args=(), ask=None):
        """each case's warm reply against the same request on a fresh server (args: more server options; ask: the request,
        Server.chat by default): queued for references(), since the GPU holds one server at a time"""
        key = (preset, ctx, tuple(args), tuple(sorted((env or {}).items())))
        self.queued.setdefault(key, []).extend((leg, k, m, o, ask or Server.chat, warm[k], cached[k], min_cached)
                                               for k, (m, o) in cases.items())

    def fresh_reply(self, s, ask, messages, opts):
        """the reply of a server that reuses nothing: FORGET replaces the conversation it holds (MK_PARK_MIB and MK_SIDE_MAX 0,
        so none is kept beside it), no checkpoint precedes the first difference, and the engine resets"""
        if s.asked:
            s.chat(FORGET, {**GREEDY, "max_tokens": 1})
        s.asked = True
        reply, reused = ask(s, messages, opts)
        if reused:
            raise LegFailed(f"{s.name}: the reference server reused {reused} prompt tokens, so its reply is not a fresh server's", tail(s.log))
        return reply

    def references(self):
        """against_fresh's cases: their requests to one reference server per cache, context, options and environment"""
        for (preset, ctx, args, env), cases in self.queued.items():
            label = "" if preset == "q8" else f" {preset}"
            name = f"reference_{preset}_" + "_".join(dict.fromkeys(c[0] for c in cases))
            try:
                with Server(self, name, args, env={**PRESETS[preset], **dict(env), "MK_PARK_MIB": "0", "MK_SIDE_MAX": "0"}, ctx=ctx) as s:
                    for leg, k, m, o, ask, warm, cached, min_cached in cases:
                        fresh = self.rec[self.tag(preset, f"{leg}/{k}")] = self.fresh_reply(s, ask, m, o)
                        what = f"{leg}{label}, {k}: the warm server's reply (exact reuse) equals a fresh server's"
                        if not cached or cached < min_cached:  # (nothing reused: the same reply would prove nothing)
                            self.verdict(False, what, f"the warm server reused nothing (usage.prompt_tokens_details.cached_tokens "
                                                      f"{cached!r}, needed {min_cached}), so warm == fresh proves nothing")
                        else:
                            self.verdict(fresh == warm, what, f"warm:  {warm!r}\nfresh: {fresh!r}")
            except LegFailed as e:
                self.verdict(False, e.what, e.detail)
        self.queued = {}

    def turn_cases(self, hist):
        return {"follow-up": (hist + [user(U2)], GREEDY), "edit": (hist + [user(U2_EDIT)], GREEDY),
                "sampled follow-up": (hist + [user(U2)], SAMPLED_REQ)}

    def server(self):
        for preset in self.a.presets:
            first = [SYS if preset == "q8" else SYS_LONG, user(U1)]
            with Server(self, f"server_{preset}_warm", env=PRESETS[preset]) as s:
                r1, _ = s.chat(first, GREEDY)
                cases, warm, cached = self.turn_cases(first + [assistant(r1)]), {}, {}
                for k, (m, o) in cases.items():
                    warm[k], cached[k] = s.chat(m, o)
            self.rec[self.tag(preset, "server/first turn")] = r1
            self.against_fresh("server", preset, cases, warm, cached)

    def park(self):
        for preset in self.a.presets:
            label = "" if preset == "q8" else f" {preset}"
            first = {k: [sys_other(i), user(U1)] for i, k in enumerate(("A", "B", "C"))}
            with Server(self, f"park_{preset}_warm", env={**PRESETS[preset], "MK_SIDE_MAX": "0"}) as s:
                hist = {k: m + [assistant(s.chat(m, GREEDY)[0])] for k, m in first.items()}
                cases = {"A back": (hist["A"] + [user(U2)], GREEDY), "B back": (hist["B"] + [user(U2)], GREEDY),
                         "C back, sampled": (hist["C"] + [user(U2)], SAMPLED_REQ)}
                warm, cached = {}, {}
                for k, (m, o) in cases.items():
                    warm[k], cached[k] = s.chat(m, o)
                parked = s.logged(r"parked the cached conversation")
            if parked:
                self.against_fresh("park", preset, cases, warm, cached, min_cached=1024)
            else:
                self.verdict(False, f"park{label}: conversations parked and brought back", "the log shows no park, so nothing was tested")
            first = [SYS_LONG, user(U1)]
            with Server(self, f"side_{preset}_warm", env=PRESETS[preset]) as s:
                r1, _ = s.chat(first, GREEDY)
                title = [user(TITLE)]
                side, _ = s.chat(title, GREEDY)
                cases = {"after a side request": (first + [assistant(r1), user(U2)], GREEDY)}
                warm, cached = {}, {}
                for k, (m, o) in cases.items():
                    warm[k], cached[k] = s.chat(m, o)
                beside = s.logged(r"side request done")
            if beside:
                self.against_fresh("park", preset, {**cases, "side request": (title, GREEDY)}, {**warm, "side request": side},
                                   {**cached, "side request": 1024}, min_cached=1024)
            else:
                self.verdict(False, f"park{label}: a side request beside a conversation", "the log shows no side request, so nothing was tested")

    def resume(self):
        for preset in self.a.presets:
            with Server(self, f"resume_{preset}_warm", env={**PRESETS[preset], "MK_SIDE_MAX": "0"}) as s:
                s.chat([SYS_LONG, user(U1)], GREEDY)
                cases, warm, cached = {"new session": ([SYS_LONG, user(U3)], GREEDY)}, {}, {}
                warm["new session"], cached["new session"] = s.chat(*cases["new session"])
                s.chat([sys_other(1), user(U1)], GREEDY)
                for k, c in (("new session after a park", ([SYS_LONG, user(U4)], GREEDY)),
                             ("new session after a park, sampled", ([SYS_LONG, user(U5)], SAMPLED_REQ))):
                    cases[k] = c
                    warm[k], cached[k] = s.chat(*c)
            self.against_fresh("resume", preset, cases, warm, cached, min_cached=1024)

    def deep(self):
        for preset in self.a.presets:
            with Server(self, f"deep_{preset}_warm", env=PRESETS[preset], ctx=120000) as s:
                big, tokens = s.fit(self.a.deep_tokens)
                first = [SYS, user(big)]
                r1, _ = s.chat(first, GREEDY)
                drafted = s.logged(r"% of [\d,]+ drafts accepted")  # (its reply line)
                cases, warm, cached = self.turn_cases(first + [assistant(r1)]), {}, {}
                # the last function but a few, so the divergence sits deep in the prompt
                names = re.findall(r"def (step_\d+)\(", big)
                cases["edit inside the prompt"] = ([SYS, user(big.replace(f"def {names[-4]}(", f"def {names[-4]}b("))], GREEDY)
                for k, (m, o) in cases.items():
                    warm[k], cached[k] = s.chat(m, o)
                s.logf.flush()
                chunk = picked_chunk(s.name, s.log)
            print(f"     (deep {preset}: ~{tokens} tokens, prefill chunk {chunk})", flush=True)
            self.rec[self.tag(preset, "deep/first turn")] = r1
            with Server(self, f"deep_{preset}_d0", ["-d", "0"], env=PRESETS[preset], ctx=120000) as s:
                r0, _ = s.chat(first, GREEDY)
            label = "" if preset == "q8" else f" {preset}"
            what = f"deep{label}: the first turn's greedy reply without drafts equals the drafted one"
            if drafted:
                self.verdict(r0 == r1, what, f"without: {r0!r}\ndrafted: {r1!r}")
            else:
                self.verdict(False, what, "the warm server's first reply made no drafts (no MTP layer in the model, or "
                                          "--depths 0), so both sides ran plain decoding")
            self.against_fresh("deep", preset, cases, warm, cached, None, 120000, tokens // 2)

    def full(self):
        if "F" not in self.a.presets:
            print("SKIP full: it checks preset F (--presets)", flush=True)
            return
        with Server(self, "full_F_warm", env=PRESETS["F"], ctx=262144) as s:
            big, tokens = s.fit(self.a.full_tokens)
            first = [SYS, user(big)]
            r1, _ = s.chat(first, GREEDY)
            cases = {"follow-up": (first + [assistant(r1), user(U2)], GREEDY)}
            warm, cached = {}, {}
            warm["follow-up"], cached["follow-up"] = s.chat(*cases["follow-up"])
            s.logf.flush()
            chunk = picked_chunk(s.name, s.log)
        print(f"     (full F: ~{tokens} tokens, prefill chunk {chunk})", flush=True)
        self.rec["F/full/first turn"] = r1
        self.against_fresh("full", "F", cases, warm, cached, None, 262144, tokens // 2)

    def agents(self):
        msgs = [user(long_prompt())]
        for preset in ["q8", "F"] if "F" in self.a.presets else ["q8"]:  # (F: the agents configuration's cache, past its window)
            got, label, pre = {}, "" if preset == "q8" else f" {preset}", "" if preset == "q8" else f"{preset}_"
            for n in SOLO:
                with Server(self, f"agents_{pre}solo{n}", ["--agents", "1"], {"MK_PF_SOLO": str(n), **PRESETS[preset]}) as s:
                    got[n], _ = s.chat(msgs, {"temperature": 0})
                    s.logf.flush()
                    chunk_took_effect(s.name, s.log, SLOT_CHUNK, "slot prefill chunk", "MK_PF_SOLO", n)
                self.rec[self.tag(preset, f"agents/solo {n}")] = got[n]
            a, b = SOLO
            self.verdict(got[a] == got[b], f"agents{label}: the chunks prompt fed in slot prefill chunks of {a} (MK_PF_SOLO) "
                                           "gets the greedy reply it gets fed whole", f"chunks of {a}: {got[a]!r}\nwhole: {got[b]!r}")

    def agents2(self):
        # the essay decodes 512 tokens: the chunks prompt, sent once it is in its slot, is prefilled between its steps
        # (MK_PF_MIX) and then decodes beside it
        self.beside(2, {"essay": ([user(ESSAY)], {**GREEDY, "max_tokens": 512}), "chunks prompt": ([user(long_prompt())], GREEDY)})

    def agents3(self):
        # (the first two decode long enough to be there still when the third's prompt is read)
        self.beside(3, {"essay": ([user(ESSAY)], {**GREEDY, "max_tokens": 1024}),
                        "code": ([user(PROMPTS["code"])], {**GREEDY, "max_tokens": 1024}), "chunks prompt": ([user(long_prompt())], GREEDY)})

    def beside(self, n, cases):
        """each case's reply on a server with n slots beside the n - 1 others, against its reply there alone"""
        leg, others, all_n = f"agents{n}", {2: "another request", 3: "two other requests"}[n], {2: "both", 3: "all three"}[n]
        for preset in ["q8", "F"] if "F" in self.a.presets else ["q8"]:  # (F: the agents configuration's cache, past its window)
            label, pre = ("", "") if preset == "q8" else (f" {preset}", f"{preset}_")
            with Server(self, f"{leg}_{pre}both", ["--agents", str(n)], PRESETS[preset]) as s:
                beside, most = s.at_once(cases)
            with Server(self, f"{leg}_{pre}alone", ["--agents", str(n)], PRESETS[preset]) as s:
                alone = {k: self.fresh_reply(s, Server.chat, m, o) for k, (m, o) in cases.items()}
            for k in cases:
                self.rec[self.tag(preset, f"{leg}/{k}")] = beside[k]
                what = f"{leg}{label}, {k}: the greedy reply beside {others} (--agents {n}) equals the reply alone"
                if most < n:  # (the pass over n slots never ran, so equal replies would prove nothing)
                    self.verdict(False, what, f"GET /slots never showed {all_n} requests decoding (at most {most} at once)")
                else:
                    self.verdict(beside[k] == alone[k], what, f"beside: {beside[k]!r}\nalone:  {alone[k]!r}")

    def thinking(self):
        if "q8" not in self.a.presets:
            print("SKIP thinking: it checks q8_0 (--presets)", flush=True)
            return
        first = [SYS, user(U1)]
        routes = {"messages": Server.messages, "responses": Server.responses}
        cases, warm, cached = {}, {}, {}
        with Server(self, "thinking_q8_warm") as s:
            for r, ask in routes.items():
                r1, _ = ask(s, first, {**GREEDY, "max_tokens": THINK_FIRST})
                self.rec[f"thinking/{r} first turn"] = r1
                if not r1["reasoning"]:  # (thinking off: the follow-up would test the chat check's path again)
                    self.verdict(False, f"thinking, {r}: the first turn thought", f"no thinking in its reply: {r1!r}")
                    continue
                k = f"{r} follow-up"
                cases[k] = (first + [assistant_r(r1), user(U2)], GREEDY)
                warm[k], cached[k] = ask(s, *cases[k])
        for r, ask in routes.items():
            k = f"{r} follow-up"
            if k in cases:
                self.against_fresh("thinking", "q8", {k: cases[k]}, warm, cached, ask=ask)

    def image(self):
        a = self.a
        if "q8" not in a.presets:
            print("SKIP image: it checks q8_0 (--presets)", flush=True)
            return
        if not a.mmproj or not os.path.isfile(a.mmproj):
            print(f"SKIP image: no vision projector (--mmproj {a.mmproj!r})", flush=True)
            return
        if not os.path.isfile(a.vision_lib):
            print(f"SKIP image: no vision library {a.vision_lib} (make vision; --vision-lib)", flush=True)
            return
        args, ia, ib = ["--mmproj", a.mmproj, "--vision-lib", a.vision_lib], picture("A"), picture("B")
        first = [SYS, with_image(ia, IMG_ASK)]
        with Server(self, "image_q8_warm", args) as s:
            r1, _ = s.chat(first, GREEDY)
            # (in this order on the warm server: the follow-up reuses the image; the edit diverges right after it, so the
            # last checkpoint before the divergence lies inside it, which is then fed again (unless a checkpoint falls in
            # the few tokens between); another image cuts the reuse at its start)
            cases = {"follow-up": (first + [assistant(r1), user(IMG_U2)], GREEDY),
                     "edit after the image": ([SYS, with_image(ia, IMG_EDIT)], GREEDY),
                     "another image": ([SYS, with_image(ib, IMG_ASK)], GREEDY)}
            warm, cached = {}, {}
            for k, (m, o) in cases.items():
                warm[k], cached[k] = s.chat(m, o)
        self.rec["image/first turn"] = r1
        self.against_fresh("image", "q8", cases, warm, cached, args=args)

    def save(self):
        a = self.a
        # (the options besides legs, presets and depths that change results: compare() names them when they differ)
        opts = {"long_tokens": a.long_tokens, "deep_tokens": a.deep_tokens, "full_tokens": a.full_tokens,
                "draft_vocab": os.path.basename(a.draft_vocab)}
        meta = {"options": opts, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "build": build_info(), "bin_sha256": sha256(a.bin),
                "model": os.path.basename(a.model), "model_bytes": os.path.getsize(a.model), "model_id": file_id(a.model),
                "draft_vocab_sha256": sha256(a.draft_vocab) if a.draft_vocab else None, "depths": a.depths,
                "legs": a.legs, "presets": a.presets, "platform": sys.platform,
                "env": recorded_env(), "env_reset": sorted(ENV_RESET + tuple(PRESETS["q8"])),
                "mmproj": [os.path.basename(a.mmproj), os.path.getsize(a.mmproj)] if "image" in a.legs and a.mmproj and os.path.isfile(a.mmproj) else None}
        with open(self.path("exactness", "json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"meta": meta, "results": self.rec, "counts": self.counts}, f, indent=1)
        return meta

    def compare_counts(self, theirs):
        """the runs' draft counts: the ids cannot show a build that drafts worse (--new-drafts: named, not judged)"""
        both = sorted(k for k in set(self.counts) & set(theirs) if self.counts[k][3] or theirs[k][3])
        if not both:
            return
        moved = [k for k in both if self.counts[k] != theirs[k]]

        def rate(c):  # (tokens per cycle over the drafted runs of both)
            return sum(c[k][0] for k in both) / max(1, sum(c[k][1] for k in both))
        what = (f"compare: draft counts of {len(both) - len(moved)} of {len(both)} drafted runs identical "
                f"({rate(self.counts):.4f} tokens per cycle here, {rate(theirs):.4f} there)")
        detail = "[tokens, cycles, accepted, drafted]: " + "; ".join(f"{k} {theirs[k]} there, {self.counts[k]} here" for k in moved[:12])
        if self.a.new_drafts:
            print("     (" + what + ")")
        else:
            self.verdict(not moved, what, detail + (f"; and {len(moved) - 12} more" if len(moved) > 12 else ""))

    def compare(self, meta, other):
        path = os.path.join(other, "exactness.json") if os.path.isdir(other) else other
        try:  # (a run that ended before it saved has no file; a hand-made or older one may lack a field)
            with open(path, encoding="utf-8") as f:
                o = json.load(f)
            om, theirs, their_counts = o["meta"], o["results"], o.get("counts") or {}
            model = (om["model"], om["model_bytes"])
            if not isinstance(theirs, dict) or not isinstance(their_counts, dict):
                raise TypeError("its results are not an object")
        except (OSError, ValueError, LookupError, TypeError) as e:
            self.verdict(False, f"compare: no results to compare with in {path}", f"{type(e).__name__}: {e}")
            return
        # (the same file can have two names; a run that recorded no content id is held to the name)
        known = om.get("model_id") and meta.get("model_id")
        if om["model_bytes"] != meta["model_bytes"] or (om["model_id"] != meta["model_id"] if known else model[0] != meta["model"]):
            self.verdict(False, f"compare: {path} ran another model file ({om['model']}, {om['model_bytes']} bytes)")
            return
        if "draft_vocab_sha256" not in om:
            if meta.get("draft_vocab_sha256"):
                print("     (the other run recorded only the name of its draft word list: "
                      f"{(om.get('options') or {}).get('draft_vocab')!r})")
        elif om["draft_vocab_sha256"] != meta.get("draft_vocab_sha256"):
            self.verdict(False, f"compare: {path} ran another draft word list (sha256 {om['draft_vocab_sha256']} there, "
                                f"{meta.get('draft_vocab_sha256')} here)")
            return
        if self.a.new_drafts:  # (a seeded reply follows the drafts: only its distribution is kept)
            theirs = {k: v for k, v in theirs.items() if "sampled" not in k}
        # the same presets and depths ran, and the other run's legs here too (a reference recorded before a leg was added
        # compares in full): every result of the other run must be here, and none missing (None) on either side; else only
        # the results of both are compared
        full = bool(om.get("legs")) and set(om["legs"]) <= set(meta["legs"]) and all(
            sorted(om.get(k) or []) == sorted(meta[k]) for k in ("presets", "depths"))
        mine = {k: v for k, v in self.rec.items() if not (self.a.new_drafts and "sampled" in k)}
        both = set(mine) & set(theirs)
        none = sorted(k for k in both if self.rec[k] is None or theirs[k] is None)
        common = sorted(k for k in both if self.rec[k] is not None and theirs[k] is not None)
        differ = [k for k in common if self.rec[k] != theirs[k]]
        missing = sorted(set(theirs) - set(mine)) if full else []
        bad = differ + ([f"{k} (no result here or there)" for k in none] if full else []) + [f"{k} (not in this run)" for k in missing]
        self.verdict(bool(common) and not bad,
                     f"compare: {len(common) - len(differ)} of {len(common) + len(missing) + (len(none) if full else 0)} results "
                     f"identical to {path} ({om.get('build')}, {om.get('platform')}, {om.get('time')})", "differ: " + ", ".join(bad))
        self.compare_counts(their_counts)
        if not full:
            print(f"     (the runs' legs / presets / depths differ: {om.get('legs')} {om.get('presets')} {om.get('depths')} there; "
                  "only the results of both are compared)")
        if "options" in om and om["options"] != meta["options"]:
            print(f"     (the runs' options differ: {om['options']} there, {meta['options']} here)")
        only = sorted((set(mine) - set(theirs)) | (set() if full else set(theirs) - set(mine))) + ([] if full else none)
        if only:
            print(f"     (not compared: {', '.join(only)})")
        if full and set(meta["legs"]) - set(om["legs"]):
            print(f"     (legs the other run did not run: {', '.join(x for x in meta['legs'] if x not in om['legs'])})")
        if om.get("env") != meta["env"]:
            print(f"     (the runs' MK_* settings differ: {om.get('env')} there, {meta['env']} here)")
        if om.get("mmproj") and meta["mmproj"] and om["mmproj"] != meta["mmproj"]:
            print(f"     (the runs' vision projectors differ: {om['mmproj']} there, {meta['mmproj']} here)")


def main():
    ap = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    dv = os.path.join(HERE, "draft_vocab_32k.bin")
    ap.add_argument("-m", "--model", default=os.environ.get("MK_MODEL"), help="the GGUF (default: MK_MODEL)")
    ap.add_argument("--bin", default=os.path.join(HERE, "qwen38_mk.exe" if WIN else "qwen38_mk"), help="the CLI")
    ap.add_argument("--draft-vocab", default=dv if os.path.isfile(dv) else "", help="(default: draft_vocab_32k.bin)")
    ap.add_argument("--depths", default="0,4,7", help="draft depths, two or more for the depth check (default 0,4,7)")
    ap.add_argument("--legs", default=",".join(LEGS), help=f"the checks to run (default {','.join(LEGS)})")
    ap.add_argument("--presets", default=",".join(PRESETS_RUN),
                    help=f"the KV caches of the per-cache checks: some of {', '.join(PRESETS)} (default {','.join(PRESETS_RUN)})")
    ap.add_argument("--long-tokens", type=int, default=2048, help="output tokens of the long and policy checks (default 2048)")
    ap.add_argument("--long-min", type=int, default=1000, help="fewest output tokens that count in the long check (default 1000)")
    ap.add_argument("--deep-tokens", type=int, default=100000, help="prompt size of the deep check (default 100000)")
    ap.add_argument("--full-tokens", type=int, default=258000, help="prompt size of the full check (default 258000)")
    ap.add_argument("--out", default="exactness-out", help="output directory (default exactness-out)")
    ap.add_argument("--compare", metavar="DIR", help="another run's output directory (or its exactness.json)")
    ap.add_argument("--new-drafts", action="store_true", help="this build drafts differently from --compare's on purpose: the draft "
                    "counts are named, not judged, and seeded sampled replies are left out")
    ap.add_argument("--port", type=int, default=18190, help="the server checks' port (default 18190)")
    ap.add_argument("--python", default=sys.executable, help="Python for the server, with jinja2 (default: this one)")
    ap.add_argument("--mmproj", default=None, help="the image check's vision projector ('': none; default as scripts/serve.sh: "
                    "MK_MMPROJ, else mmproj-BF16.gguf next to the model or in ~/models, else ~/models/mmproj-Qwen3.8-27B-BF16.gguf)")
    ap.add_argument("--vision-lib", default=os.path.join(HERE, "qwen38vision.dll" if WIN else "libqwen38vision.so"),
                    help="the image check's vision library (default: the build's)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per CLI run, server start or request")
    a = ap.parse_args()
    if not a.model or not os.path.isfile(a.model):
        ap.error(f"no model file {a.model!r} (-m or MK_MODEL)")
    if not os.path.isfile(a.bin):
        ap.error(f"no {a.bin}: build it (make / build.ps1) or pass --bin")
    if "'" in os.path.abspath(a.out):
        ap.error("--out: a path without quotes (the CLI's --batch lines cannot hold one)")
    a.model, a.bin = os.path.abspath(a.model), os.path.abspath(a.bin)
    a.draft_vocab = os.path.abspath(a.draft_vocab) if a.draft_vocab else ""
    if a.mmproj is None:
        a.mmproj = os.environ.get("MK_MMPROJ")
    if a.mmproj is None:
        home = os.path.join(os.path.expanduser("~"), "models")
        a.mmproj = next((f for f in (os.path.join(os.path.dirname(a.model), "mmproj-BF16.gguf"), os.path.join(home, "mmproj-BF16.gguf"),
                                     os.path.join(home, "mmproj-Qwen3.8-27B-BF16.gguf")) if os.path.isfile(f)), "")
    a.mmproj = os.path.abspath(a.mmproj) if a.mmproj else ""
    a.vision_lib = os.path.abspath(a.vision_lib)
    try:
        a.depths = sorted({int(x) for x in a.depths.split(",")})
    except ValueError:
        ap.error("--depths: comma-separated integers")
    a.legs = [x for x in a.legs.split(",") if x]
    if set(a.legs) - set(LEGS):
        ap.error(f"--legs: some of {', '.join(LEGS)}")
    if "depth" in a.legs and len(a.depths) < 2:
        ap.error("--depths: the depth check compares two depths or more")
    if "sketch" in a.legs and "depth" not in a.legs:
        ap.error("--legs: sketch compares with the depth check's runs")
    if "mtp" in a.legs and "depth" not in a.legs:
        ap.error("--legs: mtp compares against the depth check's ids, so it needs depth too")
    if "policy" in a.legs and "long" not in a.legs:
        ap.error("--legs: policy compares against the long check's ids, so it needs long too")
    a.presets = [x for x in a.presets.split(",") if x]
    if set(a.presets) - set(PRESETS) or not a.presets:
        ap.error(f"--presets: some of {', '.join(PRESETS)}")
    if "policy" in a.legs and "q8" not in a.presets:
        ap.error("--legs: policy compares on q8_0, so --presets needs q8")
    if max(a.depths) > 7 and a.presets != ["q8"]:
        ap.error("--depths above 7 (the deep pass) run on the q8_0 cache only: --presets q8")
    a.legs = [x for x in LEGS if x in a.legs]
    chk = Check(a)
    left = [k for k in PRESETS["q8"] if os.environ.get(k)]
    if left:
        print(f"     (this shell's {' and '.join(left)} are not used: each check runs its own preset's cache)", flush=True)
    left = [k for k in ENV_RESET if k in os.environ]
    if left:
        print(f"     (this shell's {', '.join(left)} not used: every run starts without them, at the defaults, and a check "
              "sets those it tests)", flush=True)
    t0 = time.monotonic()
    for leg in a.legs:
        print(f"== {leg} ({time.monotonic() - t0:.0f} s)", flush=True)
        try:
            getattr(chk, leg)()
        except LegFailed as e:
            chk.verdict(False, e.what, e.detail)
    if chk.queued:
        print(f"== references ({time.monotonic() - t0:.0f} s)", flush=True)
        chk.references()
    meta = chk.save()
    if a.compare:
        chk.compare(meta, a.compare)
    print(f"exactness: {chk.passed} passed, {chk.failed} failed in {time.monotonic() - t0:.0f} s "
          f"({meta['build']}; {chk.path('exactness', 'json')})")
    if not chk.passed + chk.failed:
        print("exactness: FAIL, nothing was checked")
        return 1
    return 1 if chk.failed else 0


if __name__ == "__main__":
    sys.exit(main())
