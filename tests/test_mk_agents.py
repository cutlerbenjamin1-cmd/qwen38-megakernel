"""Tests of server/mk_server.py's --agents mode (SlotServer, SlotScheduler) without a GPU, against a fake engine with the
slot API whose replies depend on the prompt and its sampling only, as the real engine's do (a slot decodes as it does
alone), while how many tokens each cycle emits depends on how many slots decode together (as the real depth policy)."""
import collections
import gc
import http.client
import io
import json
import socket
import sys
import threading
import time
import types
import unittest
import unittest.mock
import weakref
import zlib

from server_modules import load as _load_mk_server

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
CALL = "<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hostname\n</parameter>\n</function>\n</tool_call>"
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}]
WORDS = ("alpha", "beta", "gamma", "delta", "kappa", "lambda", "sigma", "omega", "tau", "rho", "zeta", "eta")


def _reply(prompt, temp, seed):
    """the fake model: a reply that depends on the prompt and (sampled) on the seed only"""
    if "use the tool" in prompt.rsplit("<|im_start|>user", 1)[-1]:
        return "Let me look.\n" + CALL
    h = zlib.crc32(prompt.encode()) ^ (0 if temp == 0 else (seed * 2654435761) & 0xffffffff)
    n = 150 if "long" in prompt else 8 + h % 24
    text = " ".join(WORDS[(h >> (i % 20)) % len(WORDS)] + str(i % 7) for i in range(n))
    if "stopme" in prompt:
        text = text[:20] + " STOP " + text[20:]
    return text


class _SlotEngine:
    """MKEngine's slot API without a GPU. A slot's sequence, prompt queue and first token as the engine keeps them;
    each cycle a slot emits 1-3 tokens of its script (more with fewer slots in the cycle), filler after the end of its
    reply; [] once its context is full. Every call is checked to come from one thread at a time."""

    EOG, FILL, BASE = 3_000_000, 3_000_001, 2_000_000
    exact, has_mtp, slots, n_vocab = True, True, True, 0

    def __init__(self, ctx=4096, delay=0.002, prefill_delay=0.0):
        self.ctx, self.delay, self.prefill_delay = ctx, delay, prefill_delay
        self.seqs, self.pend, self.first, self.script, self.plen, self.sp = {}, {}, {}, {}, {}, {}
        self.calls, self.warm, self.threads = [], [], set()
        self.max_batch, self.fail_steps, self.fail_feeds = 0, 0, 0
        self._busy = threading.Lock()
        self.overlap = False

    def _enter(self):
        if not self._busy.acquire(blocking=False):
            self.overlap = True
            self._busy.acquire()
        self.threads.add(threading.current_thread().name)

    # tokenizer and vocabulary (from any thread)
    def tokenize(self, text, special=True, add_special=False):
        return [ord(c) for c in text]

    def piece(self, tok):
        if tok == self.FILL:
            return b" x"
        return chr(tok - self.BASE).encode() if tok >= self.BASE else chr(tok).encode()

    def is_eog(self, tok):
        return tok == self.EOG

    def keep_warm(self, on=True):
        self.warm.append((on, threading.current_thread().name))
        return 0.0

    def slots_open(self, n, ctx):
        self.n = n
        return ctx or self.ctx

    def slot_begin(self, slot, toks, temp, top_p, top_k, min_p, seed):
        self._enter()
        try:
            seq = self.seqs.get(slot, [])
            c = 0
            while c < len(seq) and c < len(toks) and seq[c] == toks[c]:
                c += 1
            reused = min(c, len(toks) - 1)
            self.seqs[slot], self.pend[slot], self.first[slot] = list(toks[:reused]), list(toks[reused:]), None
            self.sp[slot] = (temp, seed)
            self.calls.append(("begin", slot, reused))
            return reused
        finally:
            self._busy.release()

    def _feed(self, slot, budget):
        if budget <= 0:
            self.pend[slot] = []
            self.calls.append(("abandon", slot))
            return 0
        time.sleep(self.prefill_delay)
        chunk, self.pend[slot] = self.pend[slot][:budget], self.pend[slot][budget:]
        self.seqs[slot] += chunk
        self.calls.append(("prefill", slot, len(chunk)))
        if not self.pend[slot]:
            prompt = "".join(chr(t) for t in self.seqs[slot])
            self.script[slot] = [self.BASE + ord(ch) for ch in _reply(prompt, *self.sp[slot])] + [self.EOG]
            self.plen[slot] = len(self.seqs[slot])
            self.first[slot] = self.script[slot][0]
            self.seqs[slot].append(self.first[slot])
        return len(self.pend[slot])

    def slot_prefill(self, slot, budget):
        self._enter()
        try:
            if self.fail_feeds and budget > 0:
                self.fail_feeds -= 1
                raise RuntimeError("prefill: out of memory (test)")
            return self._feed(slot, budget)
        finally:
            self._busy.release()

    def _step(self, slots):
        if self.fail_steps:
            self.fail_steps -= 1
            raise RuntimeError("decode: no finite logit (test)")
        time.sleep(self.delay)
        self.max_batch = max(self.max_batch, len(slots))
        out = []
        for s in slots:
            if self.first[s] is not None:
                out.append([self.first[s]])
                self.first[s] = None
                continue
            if len(self.seqs[s]) + 3 > self.ctx:
                out.append([])
                continue
            pos = len(self.seqs[s]) - self.plen[s]
            k = 1 + (4 - len(slots) + pos) % 3
            sc = self.script[s]
            toks = [sc[i] if i < len(sc) else self.FILL for i in range(pos, pos + k)]
            self.seqs[s] += toks
            out.append(toks)
        self.calls.append(("step", tuple(slots)))
        return out

    def slots_step(self, slots):
        self._enter()
        try:
            return self._step(slots)
        finally:
            self._busy.release()

    def slot_sequence(self, slot):
        self._enter()
        try:
            return list(self.seqs.get(slot, []))
        finally:
            self._busy.release()


class _ChunkedSlotEngine(_SlotEngine):
    """_SlotEngine whose prompt calls run in engine chunks of `cap` tokens, chunk_s seconds each, and, as the engine does,
    stop between two of them once mk_cancel(h, 1) was called (the real Engine.cancel_when over a fake library): the slot
    goes back to its checkpoint before the call (one per slot, before its last completed prompt's last token; none: 0)
    and the prompt's rest is queued again"""

    def __init__(self, mk, cap=64, chunk_s=0.05, **kw):
        super().__init__(**kw)
        self.mk, self.cap, self.chunk_s = mk, cap, chunk_s
        self.flag, self.chunks_run, self.cancelled, self.ck = 0, 0, 0, {}
        self._cancel, self.h = True, None
        self.L = types.SimpleNamespace(mk_cancel=self._mk_cancel)

    def _mk_cancel(self, h, on):
        self.flag = on
        return 0

    def cancel_when(self, gone, every=0.05):
        return self.mk.Engine.cancel_when(self, gone, every)

    def slot_prefill(self, slot, budget):
        self._enter()
        try:
            for c in range(0, min(budget, len(self.pend[slot])), self.cap):
                if c and self.flag:
                    seq = self.seqs[slot]
                    kept = self.ck.get(slot, 0) if self.ck.get(slot, 0) <= len(seq) else 0
                    self.seqs[slot], self.pend[slot] = seq[:kept], seq[kept:] + self.pend[slot]
                    self.cancelled += 1
                    self.calls.append(("cancelled", slot, kept))
                    raise self.mk.PrefillCancelled("test")
                time.sleep(self.chunk_s)
                self.chunks_run += 1
            left = self._feed(slot, budget)
            if budget > 0 and not left:
                self.ck[slot] = self.plen[slot] - 1
            return left
        finally:
            self._busy.release()


class _CkSlotEngine(_SlotEngine):
    """_SlotEngine whose slots go back as MKEngine::slot_begin takes them: a prompt that leaves the slot's sequence resumes
    at a checkpoint (one before the last token of each of its last two prompts, with exact reuse on the 32-token grid),
    else from scratch; only a prompt that goes on from the sequence's end keeps all of it"""

    def __init__(self, exact=True, **kw):
        super().__init__(**kw)
        self.exact, self.cks, self.done, self.start = exact, {}, {}, {}

    def slot_begin(self, slot, toks, temp, top_p, top_k, min_p, seed):
        seq, cks = self.seqs.get(slot, []), self.cks.get(slot, [])
        c = 0
        while c < len(seq) and c < len(toks) and seq[c] == toks[c]:
            c += 1
        if self.exact and slot in self.done and c >= self.done[slot]:
            c = self.done[slot] - 1
        if c < len(seq) or c == len(toks):
            c = max((p for p in cks if p <= min(c, len(toks) - 1)), default=0)
        self.cks[slot] = [p for p in cks if p <= c]
        self.seqs[slot], self.pend[slot], self.first[slot] = list(toks[:c]), list(toks[c:]), None
        self.sp[slot] = (temp, seed)
        self.done.pop(slot, None)
        self.start[slot] = c
        self.calls.append(("begin", slot, c))
        return c

    def _feed(self, slot, budget):
        left = super()._feed(slot, budget)
        if budget > 0 and not left:
            self.done[slot] = self.plen[slot]
            p = self.plen[slot] - 1
            p = p // 32 * 32 if self.exact else p
            if p > self.start[slot] or self.exact and p and p not in self.cks[slot]:
                self.cks[slot] = (self.cks[slot] + [p])[-2:]
        return left


class _ShareSlotEngine(_CkSlotEngine):
    """_CkSlotEngine that starts a prompt from what it shares with another slot, as MKEngine does under MK_EXACT: a
    checkpoint where `share` ends, saved once the feed passes it, and each slot's own ones serve every slot while some
    slot's prompt rows begin the same"""
    slot_share = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.shared, self.share, self.full = [], {}, {}  # (tokens before each shared checkpoint)

    def _rows(self, slot):  # (its prompt's rows: never decoded ones)
        return self.seqs.get(slot, [])[:len(self.full.get(slot, [1])) - 1]

    def slot_match(self, slot, toks):
        toks = list(toks)
        cands = self.shared + [self._rows(s)[:p] for s in self.cks if s != slot for p in self.cks[s]]
        have = [self._rows(s) for s in self.seqs]
        there = [len(c) for c in cands if len(c) < len(toks) and toks[:len(c)] == c and any(r[:len(c)] == c for r in have)]
        return max(there + [self.resume(slot, toks)])

    def resume(self, slot, toks):
        keep = self.seqs, self.cks, self.pend, self.first, self.done, self.start, self.sp, self.calls
        self.seqs, self.cks, self.pend, self.first, self.done, self.start, self.sp = (dict(x) for x in keep[:7])
        self.calls = []
        try:
            return super().slot_begin(slot, toks, 0.0, 1.0, 32, 0.0, 0)
        finally:
            self.seqs, self.cks, self.pend, self.first, self.done, self.start, self.sp, self.calls = keep

    def slot_begin(self, slot, toks, temp, top_p, top_k, min_p, seed, share=0):
        at = self.slot_match(slot, toks)
        if at > self.resume(slot, toks):
            same = 0
            while same < at and self._rows(slot)[same:same + 1] == [toks[same]]:
                same += 1
            self.seqs[slot], self.cks[slot] = list(toks[:at]), [p for p in self.cks.get(slot, []) if p <= same]
            self.done.pop(slot, None)
        self.share[slot], self.full[slot] = share // 32 * 32, list(toks)
        return super().slot_begin(slot, toks, temp, top_p, top_k, min_p, seed)

    def _feed(self, slot, budget):
        a = len(self.seqs[slot])
        left = super()._feed(slot, budget)
        p = self.share[slot]
        if p - self.start[slot] >= 1024 and a < p <= len(self._rows(slot)) and self.full[slot][:p] not in self.shared:
            self.shared.append(self.full[slot][:p])
        return left


class _ShareStopEngine(_ShareSlotEngine):
    """_ShareSlotEngine whose prompt calls run in chunks of 64 tokens and stop between two of them once mk_cancel was called,
    where the slot stays, as under MK_EXACT"""

    def __init__(self, mk, chunk_s=0.002, **kw):
        super().__init__(**kw)
        self.mk, self.chunk_s, self.flag = mk, chunk_s, 0
        self._cancel, self.h = True, None
        self.L = types.SimpleNamespace(mk_cancel=lambda h, on: setattr(self, "flag", on) or 0)

    def cancel_when(self, gone, every=0.01):
        return self.mk.Engine.cancel_when(self, gone, every)

    def slot_prefill(self, slot, budget):
        left = len(self.pend[slot])
        for k in range(0, max(1, min(budget, left)), 64):
            if k and self.flag:
                self.calls.append(("cancelled", slot))
                raise self.mk.PrefillCancelled("test")
            time.sleep(self.chunk_s)
            left = super().slot_prefill(slot, min(budget - k, 64))
        return left


class _StatsSlotEngine(_SlotEngine):
    """with mk_slot_stats: each slot's decode cycles, drafted tokens (3 per cycle) and accepted ones (its tokens but one)"""
    slot_stats_ok = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.st = {}

    def _step(self, slots):
        firsts = {s for s in slots if self.first[s] is not None}  # (a prefill's token: no cycle of its own)
        out = super()._step(slots)
        for s, toks in zip(slots, out):
            if s not in firsts and toks:
                c, d, a = self.st.get(s, (0, 0, 0))
                self.st[s] = (c + 1, d + 3, a + len(toks) - 1)
        return out

    def slot_stats(self, slot):
        return self.st.get(slot, (0, 0, 0))


def _slot_server(mk, eng, n=4, ctx=4096):
    srv = object.__new__(mk.SlotServer)
    srv.local = threading.local()
    srv.eng, srv.im_start, srv.vision = eng, None, None
    srv.template = mk.make_template(TEMPLATE)
    srv.args = types.SimpleNamespace(ctx=ctx, agents=n, ck_every=0, ck_msgs=0, model="test.gguf", lib="libqwen38mk.so",
                                     kv="q8", draft=4, mtp=None, draft_vocab=None, mmproj=None)
    srv.warned, srv.model_id = set(), "test"
    srv.setup_slots(srv.args)
    return srv


class _Http:
    def __init__(self, mk, srv):
        self.httpd = mk.HTTPServer(("127.0.0.1", 0), mk.make_handler(srv))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body, path="/v1/chat/completions", timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data


def _reply_of(path, body, status, data):
    """what a reply says (content, reasoning, tool calls, finish), from any of the routes and stream forms; ids and
    times left out"""
    if status != 200:
        return status, data
    if path == "/v1/messages":
        if body.get("stream"):
            text, stop = [], None
            for ln in data.decode().split("\n"):
                if ln.startswith("data: "):
                    ev = json.loads(ln[6:])
                    d = ev.get("delta") or {}
                    text.append(d.get("text") or d.get("thinking") or d.get("partial_json") or "")
                    if ev.get("type") == "content_block_start" and ev["content_block"]["type"] == "tool_use":
                        text.append("<use " + ev["content_block"]["name"] + ">")
                    stop = d.get("stop_reason") or stop
            return "".join(text), stop
        j = json.loads(data)
        return [{k: v for k, v in b.items() if k != "id"} for b in j["content"]], j["stop_reason"], j["usage"]["output_tokens"]
    if body.get("stream"):
        text, calls, finish = [], [], None
        for ln in data.decode().split("\n"):
            if ln.startswith("data: {"):
                ch = json.loads(ln[6:])
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    text.append((d.get("content") or "") + (d.get("reasoning_content") or ""))
                    for tc in d.get("tool_calls") or []:
                        calls.append((tc.get("function") or {}).get("name") or "")
                        calls.append((tc.get("function") or {}).get("arguments") or "")
                    finish = c.get("finish_reason") or finish
        return "".join(text), "".join(calls), finish
    j = json.loads(data)
    m = j["choices"][0]["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
    return m.get("content"), m.get("reasoning_content"), calls, j["choices"][0]["finish_reason"], j["usage"]["completion_tokens"]


def _chat(text, **kw):
    return {"messages": [{"role": "system", "content": "You are a test."}, {"role": "user", "content": text}],
            "max_tokens": 400, "temperature": 0, **kw}


IM, END, NL, SYSTEM, USER, ASSISTANT = range(900, 906)  # a chat template's tokens, for prompts given as token ids


def _prompt(*msgs):
    """(role, content tokens) messages and the generation prompt, as a chat template renders them"""
    return [t for role, body in msgs for t in (IM, role, NL, *body, END, NL)] + [IM, ASSISTANT, NL]


class CommonPrefixTests(unittest.TestCase):
    """common_prefix (the --agents admission, Server.resume_point) counts what a loop over the tokens counts"""

    def test_the_count_of_a_loop(self) -> None:
        mk = _load_mk_server()

        def loop(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n
        k = mk.PREFIX_CHUNK
        base = [(i * 7919) % 248_320 for i in range(3 * k + 17)]
        for at in (0, 1, k - 1, k, k + 1, 2 * k, 3 * k + 16, None):
            b = list(base)
            if at is not None:
                b[at] += 1
            for a2, b2 in ((base, b), (b, base), (base, b[:k + 3]), (base[:2 * k], b), (base, []), ([], b), (base, b + [5])):
                self.assertEqual(mk.common_prefix(a2, b2), loop(a2, b2), (at, len(a2), len(b2)))
        self.assertEqual(mk.common_prefix((1, 2, 3), [1, 2, 4]), 2)  # (any two sequences, as the loop takes them)


class AgentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def serve(self, eng, n=4, ctx=4096):
        srv = _slot_server(self.mk, eng, n, ctx)
        http_ = _Http(self.mk, srv)
        self.addCleanup(http_.close)
        # (every slot call from the scheduler's thread, failures and disconnects included: one from a request thread
        # would race the scheduler's)
        self.addCleanup(lambda: self.assertLessEqual(eng.threads, {"mk-slots"}))
        return srv, http_

    def run_all(self, http_, reqs):
        """sends (path, body) requests at once; returns their replies (_reply_of) in order"""
        out = [None] * len(reqs)

        def one(i):
            path, body = reqs[i]
            out[i] = _reply_of(path, body, *http_.post(body, path))
        th = [threading.Thread(target=one, args=(i,)) for i in range(len(reqs))]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        return out

    def alone(self, http_, reqs):
        return [self.run_all(http_, [r])[0] for r in reqs]

    def idle(self, srv, timeout=5.0):
        t0 = time.time()
        while srv.sched.counts() != (0, 0) or len(srv.sched.free) != srv.sched.n:
            self.assertLess(time.time() - t0, timeout, "the scheduler did not go idle")
            time.sleep(0.01)

    def test_concurrent_replies_equal_alone(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng)
        reqs = [("/v1/chat/completions", _chat("first question")),
                ("/v1/chat/completions", _chat("second question", temperature=0.7, seed=11)),
                ("/v1/chat/completions", _chat("third question", stream=True)),
                ("/v1/chat/completions", _chat("fourth question", temperature=0.9, seed=5, stream=True))]
        ref = self.alone(http_, reqs)
        self.assertEqual(eng.max_batch, 1)
        for n in (2, 3, 4):
            self.assertEqual(self.run_all(http_, reqs[:n]), ref[:n], f"{n} at once")
        self.assertGreaterEqual(eng.max_batch, 2)
        self.assertEqual(eng.threads, {"mk-slots"})  # (the engine runs on the scheduler's thread only)
        self.assertFalse(eng.overlap)
        self.idle(srv)

    def test_the_console_lines_have_the_shape_of_one_request_at_a_time(self) -> None:
        """each request's prompt line names its slot and what that slot shared with the prompt, as the server without
        --agents names what its one sequence shared; the reply line has the draft acceptance of the request's own
        cycles, counted by the engine per slot"""
        eng = _StatsSlotEngine()
        srv, http_ = self.serve(eng)
        first = _chat("first question")
        again = dict(first, messages=first["messages"] + [{"role": "assistant", "content": "ok"},
                                                          {"role": "user", "content": "more"}])
        err = io.StringIO()
        with unittest.mock.patch.object(sys, "stderr", err), unittest.mock.patch.object(self.mk, "CON", self.mk.Console()):
            for body in (first, again):
                self.assertEqual(http_.post(body)[0], 200)
        lines = [ln.split(" ", 2)[2] for ln in err.getvalue().splitlines() if ln.startswith("[mk-server] ")]
        prompts = [ln for ln in lines if " prompt: " in ln]
        replies = [ln for ln in lines if " reply: " in ln]
        self.assertEqual((len(prompts), len(replies)), (2, 2), lines)
        queue = r"(, after [\d.]+ s in the queue)?"
        self.assertRegex(prompts[0], r"^#\d+ prompt: 0 cached \+ \d+ prefilled in [\d.]+ s( = [\d,]+ tok/s)? \| "
                                     r"nothing cached in slot \d" + queue + "$")
        self.assertRegex(prompts[1], r"^#\d+ prompt: [1-9][\d,]* cached \+ \d+ prefilled .* \| the prompt matches [\d,]+ of "
                                     r"the [\d,]+ cached tok in slot \d: (continued from there|resumed at the checkpoint at "
                                     r"[\d,]+)" + queue + "$")
        for ln in replies:
            self.assertRegex(ln, r"^#\d+ reply: \d+ tok in [\d.]+ s = [\d.]+ tok/s \| [\d.]+ tok/cycle, \d+% of [\d,]+ drafts "
                                 r"accepted \| answer \d+ \| finish stop \| request [\d.]+ s$")
        self.idle(srv)

    def test_anthropic_and_tools_concurrent(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng)
        anth = {"model": "m", "max_tokens": 300, "temperature": 0,
                "messages": [{"role": "user", "content": "hello there"}]}
        reqs = [("/v1/messages", anth),
                ("/v1/messages", dict(anth, stream=True, messages=[{"role": "user", "content": "please use the tool"}],
                                      tools=[{"name": "read_file", "input_schema": {"type": "object"}}])),
                ("/v1/chat/completions", _chat("please use the tool", tools=TOOLS)),
                ("/v1/chat/completions", _chat("please use the tool", tools=TOOLS, stream=True))]
        ref = self.alone(http_, reqs)
        self.assertEqual(ref[2][2], [("read_file", '{"path": "/etc/hostname"}')])
        self.assertEqual(ref[2][3], "tool_calls")
        self.assertEqual(self.run_all(http_, reqs), ref)
        self.idle(srv)

    def test_a_stream_whose_text_is_held_back_keeps_alive_beside_one_that_sends(self) -> None:
        """a call to a function that was not offered goes out at its end: its stream gets keep-alives meanwhile, its
        neighbour's, which sends in every cycle, none"""
        eng = _SlotEngine(delay=0.03)
        _, http_ = self.serve(eng)
        other = [{"type": "function", "function": {**TOOLS[0]["function"], "name": "other"}}]
        bodies, out = [_chat("use the tool", tools=other, stream=True), _chat("a long question", stream=True)], [None, None]

        def one(i):
            out[i] = http_.post(bodies[i])
        with unittest.mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.3):  # (the call: ~50 cycles, 1.5 s)
            th = [threading.Thread(target=one, args=(i,)) for i in range(2)]
            for t in th:
                t.start()
            for t in th:
                t.join(60)
        held, sends = (data.count(b": keep-alive\n\n") for _, data in out)
        self.assertGreaterEqual(held, 2, out[0])
        self.assertEqual(sends, 0, out[1])
        self.assertEqual(_reply_of("/v1/chat/completions", bodies[0], *out[0]),
                         ("Let me look.", 'read_file{"path": "/etc/hostname"}', "tool_calls"))
        self.assertGreaterEqual(eng.max_batch, 2)

    def test_arrival_mid_decode(self) -> None:
        """a request arriving while another decodes: its prompt rides along with the other's cycles (a chunk right before
        each step), both replies as alone"""
        eng = _SlotEngine(delay=0.003)
        srv, http_ = self.serve(eng)
        srv.sched.mix = 64
        a = ("/v1/chat/completions", _chat("a long story", stream=True))
        b = ("/v1/chat/completions", _chat("summarise: " + "lorem ipsum " * 200))
        ref = self.alone(self.serve(_SlotEngine())[1], [a, b])  # (another server: here B's prompt is not cached)
        out = [None, None]
        ta = threading.Thread(target=lambda: out.__setitem__(0, _reply_of(a[0], a[1], *http_.post(a[1]))))
        eng.calls.clear()
        ta.start()
        t0 = time.time()
        while sum(1 for c in eng.calls if c[0] == "step") < 20:  # (A decodes)
            self.assertLess(time.time() - t0, 10)
            time.sleep(0.005)
        out[1] = _reply_of(b[0], b[1], *http_.post(b[1]))
        ta.join(30)
        self.assertEqual(out, ref)
        fed = [i for i, c in enumerate(eng.calls) if c[0] == "prefill" and c[2] == 64]
        self.assertGreater(len(fed), 5)  # (B's ~2,450-token prompt in 64-row chunks beside A's cycles)
        self.assertTrue(all(eng.calls[i + 1][0] == "step" for i in fed))
        self.idle(srv)

    def test_a_failed_chunk_fails_its_own_request_only(self) -> None:
        """a prompt chunk that fails while another request decodes (the engine stepped nothing with it): that request
        gets the error, the decoding one goes on and answers as alone"""
        eng = _SlotEngine(delay=0.003)
        srv, http_ = self.serve(eng)
        srv.sched.mix = 64
        a = ("/v1/chat/completions", _chat("a long story", stream=True))
        ref = self.alone(self.serve(_SlotEngine())[1], [a])
        out = [None]
        ta = threading.Thread(target=lambda: out.__setitem__(0, _reply_of(a[0], a[1], *http_.post(a[1]))))
        eng.calls.clear()
        ta.start()
        t0 = time.time()
        while sum(1 for c in eng.calls if c[0] == "step") < 20:  # (A decodes)
            self.assertLess(time.time() - t0, 10)
            time.sleep(0.005)
        eng.fail_feeds = 1
        self.assertEqual(http_.post(_chat("summarise: " + "lorem ipsum " * 200))[0], 500)
        ta.join(30)
        self.assertEqual(out, ref)
        self.idle(srv)

    def test_prompt_feeding_settings(self) -> None:
        """by default 256 rows per mixed cycle, 512 tokens between cycles, 4,096 per call while none decodes (one slot: the
        whole prompt, as nobody could get in between); MK_PF_MIX=0 MK_PF_CHUNK=0: a prompt
        arriving while another request decodes goes in one engine call"""
        with unittest.mock.patch.dict("os.environ", {"MK_PF_MIX": "", "MK_PF_CHUNK": "", "MK_PF_SOLO": ""}):
            s, one = (self.mk.SlotScheduler(_SlotEngine(), n, 4096) for n in (2, 1))
        self.assertEqual((s.mix, s.chunk, s.solo, one.solo), (256, 512, 4096, 0))
        eng = _SlotEngine(delay=0.003)
        with unittest.mock.patch.dict("os.environ", {"MK_PF_MIX": "0", "MK_PF_CHUNK": "0"}):
            srv, http_ = self.serve(eng)
        self.assertEqual((srv.sched.mix, srv.sched.chunk), (0, 0))
        a = ("/v1/chat/completions", _chat("a long story", stream=True))
        b = _chat("summarise: " + "lorem ipsum " * 200)
        ta = threading.Thread(target=http_.post, args=(a[1],))
        ta.start()
        t0 = time.time()
        while sum(1 for c in eng.calls if c[0] == "step") < 20:
            self.assertLess(time.time() - t0, 10)
            time.sleep(0.005)
        n0 = len(eng.calls)
        self.assertEqual(http_.post(b)[0], 200)
        ta.join(30)
        fed = [c for c in eng.calls[n0:] if c[0] == "prefill"]
        self.assertEqual(fed, [("prefill", fed[0][1], len(srv.render(b)[0]))])  # (one call: the whole prompt)
        with unittest.mock.patch.dict("os.environ", {"MK_PF_MIX": "128", "MK_PF_SOLO": "1024"}):
            s = self.mk.SlotScheduler(_SlotEngine(), 2, 4096)
        self.assertEqual((s.mix, s.chunk, s.solo), (128, 512, 1024))
        self.idle(srv)

    def test_slot_prefill_chunk_line(self) -> None:
        """MK_VERBOSE: one line names the tokens fed per call while no slot decodes (MK_PF_SOLO), in the form of the
        engine's line for MK_PF_CAP (the exactness agents leg requires it); none without MK_VERBOSE"""
        for verbose, solo, want in (
                (True, "100 ", ["[mk] slot prefill chunk: 100 tokens (MK_PF_SOLO 100)"]),
                (True, "", ["[mk] slot prefill chunk: 0 tokens (MK_PF_SOLO 0: the whole prompt in one call)"]),
                (False, "100", [])):
            with unittest.mock.patch.dict("os.environ", {"MK_PF_SOLO": solo}), \
                    unittest.mock.patch.object(self.mk, "VERBOSE", verbose), \
                    unittest.mock.patch.object(self.mk.CON, "line") as line:
                self.mk.SlotScheduler(_SlotEngine(), 1, 4096)
            self.assertEqual([c.args[0] for c in line.call_args_list], want, (verbose, solo))

    def test_follow_up_goes_back_to_its_slot(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng, n=3)
        convs = [_chat(f"conversation {k}: tell me something") for k in range(3)]
        bodies = convs
        replies = self.run_all(http_, [("/v1/chat/completions", c) for c in convs])
        self.idle(srv)
        turn1 = len(srv.render(convs[0])[0])  # (the fake tokenizer: one token per character)
        held = [[ord(ch) for ch in srv.render(c)[0]] for c in convs]
        slot_of = [next(s for s in range(3) if srv.sched.seq[s][:turn1] == h) for h in held]
        self.assertEqual(sorted(slot_of), [0, 1, 2])
        # two rounds of follow-ups, one at a time: the conversation in the highest slot first, then the one in the
        # lowest. Every slot is free at each request, so a scheduler that takes a slot without looking at the prompt
        # (the lowest, the highest, the one freed first or last) sends a follow-up of one round to another one's slot
        for order in (sorted(range(3), key=lambda k: -slot_of[k]), sorted(range(3), key=lambda k: slot_of[k])):
            follow = [dict(b, messages=b["messages"] + [{"role": "assistant", "content": r[0]},
                                                        {"role": "user", "content": "and then?"}])
                      for b, r in zip(bodies, replies)]
            last = [len(srv.render(b)[0]) for b in bodies]
            eng.calls.clear()
            out = [None] * 3
            for k in order:
                out[k] = self.run_all(http_, [("/v1/chat/completions", follow[k])])[0]
            # each follow-up went back to its conversation's slot: it reaches past the last prompt into the reply (the
            # reply's tokens are the fake engine's own ids, never the prompt's), so the slot is first taken back inside
            # the last prompt (exact reuse: never the decoded rows), then the follow-up reuses that: another slot would
            # give only the system message and "conversation "
            begins = [c for c in eng.calls if c[0] == "begin"]
            self.assertEqual(len(begins), 6)
            for k, a, b in zip(order, begins[::2], begins[1::2]):
                self.assertEqual((a[1], b[1], a[2], b[2]), (slot_of[k], slot_of[k], last[k] - 1, last[k] - 1), order)
            # (another server, where nothing is cached: the replies after the reuse are the replies)
            fresh = self.serve(_SlotEngine(), n=3)[1]
            self.assertEqual(out, self.alone(fresh, [("/v1/chat/completions", f) for f in follow]))
            bodies, replies = follow, out
        self.idle(srv)

    def test_conversations_with_one_system_prompt_keep_their_slots(self) -> None:
        """conversations that share a long system prompt, one request at a time: a slot has no checkpoint inside the shared
        part, so a new one takes an empty slot (it would reuse nothing of another's), and each next turn reuses its own"""
        sp, common = (0.0, 1.0, 32, 0.0, 1), list(range(1000, 1600))
        for exact in (True, False):
            for n, convs in ((4, 3), (2, 2), (4, 4)):
                eng = _CkSlotEngine(exact=exact, delay=0.0)
                srv = _slot_server(self.mk, eng, n=n)

                def turn(toks):
                    job = srv.sched.submit(toks, sp, 4)
                    try:
                        reused = job.prompt(lambda: False)[1]
                        while job.step():
                            pass
                        return job.slot, reused
                    finally:
                        job.close()
                        self.idle(srv)
                prompts = [common + list(range(5000 * k, 5000 * k + 400)) for k in range(1, convs + 1)]
                slots = []
                for p in prompts:
                    slot, reused = turn(p)
                    self.assertEqual(reused, 0)
                    slots.append(slot)
                self.assertEqual(len(set(slots)), convs, (exact, n))
                for r in range(1, 4):
                    for k, slot in enumerate(slots):
                        last = len(prompts[k])
                        prompts[k] = prompts[k] + list(range(5000 * k + 500 * r, 5000 * k + 500 * r + 100))
                        self.assertEqual(turn(prompts[k]), (slot, (last - 1) // 32 * 32 if exact else last - 1), (exact, n, r))
                # every slot holds a conversation and none can start this one: the shortest makes room
                if n == convs:
                    short = min(range(n), key=lambda s: srv.sched.held[s])
                    self.assertEqual(turn(common + [7] * 300), (short, 0))
                    # (the checkpoints the choice goes by are the slots')
                    self.assertEqual(srv.sched.cks, [eng.cks[s] for s in range(n)])

    def slots_of_chats(self, n, exact=True, marker=(IM, ASSISTANT)):
        """n slots that go back to checkpoints only (_CkSlotEngine), for prompts of _prompt: turn(tokens) runs a request
        alone and returns (its slot, the tokens it reused)"""
        eng = _CkSlotEngine(exact=exact, delay=0.0, ctx=8192)
        with unittest.mock.patch.object(self.mk.SlotServer, "asst_marker", marker):
            srv = _slot_server(self.mk, eng, n=n, ctx=8192)

        def turn(toks):
            job = srv.sched.submit(toks, (0.0, 1.0, 32, 0.0, 1), 4)
            try:
                reused = job.prompt(lambda: False)[1]
                while job.step():
                    pass
                return job.slot, reused
            finally:
                job.close()
                self.idle(srv)
        turn.sched = srv.sched
        return turn

    @staticmethod
    def body(k, n):
        return list(range(1000 + 100 * k, 1000 + 100 * k + n))

    def agent(self):
        """an agent's conversation: its messages (the first one the system prompt), three tool results, each answered"""
        b = self.body
        return [(SYSTEM, b(0, 600)), (USER, b(10, 100)), (ASSISTANT, b(20, 60)), (USER, b(30, 1500)), (ASSISTANT, b(50, 60)),
                (USER, b(60, 900)), (ASSISTANT, b(80, 60)), (USER, b(90, 60))]

    def run_agent(self, turn, msgs):
        """the conversation's requests so far, one per user message; returns the slot of the last"""
        for n in range(2, len(msgs) + 1, 2):
            slot, _ = turn(_prompt(*msgs[:n]))
        return slot

    def test_a_conversation_with_its_history_edited_stays_in_its_slot(self) -> None:
        """a client changes an earlier message, before the slot's checkpoints: the prompt starts over in any slot, so it
        takes the one with its own old copy, not an empty one and not another conversation's (which would then come back
        and evict it in turn)"""
        b, x = self.body, self.agent()
        more = [(ASSISTANT, b(100, 60)), (USER, b(110, 60))]
        edits = {"a tool result cleared: shorter": x[:3] + [(USER, [7])] + x[4:] + more,
                 "a block dropped, a long result added": x[:3] + [(USER, b(30, 1400))] + x[4:] + more[:1] + [
                     (USER, b(120, 900))],
                 "the first reply without its thinking": x[:2] + [(ASSISTANT, b(20, 60)[40:])] + x[3:] + more}
        for name, x2 in edits.items():
            for n in (2, 4):
                for exact in (True, False):
                    why, turn = (name, n, exact), self.slots_of_chats(n, exact)
                    own = self.run_agent(turn, x)
                    y = [(SYSTEM, b(0, 600)), (USER, b(200, 400))]
                    other, _ = turn(_prompt(*y))
                    self.assertNotEqual(own, other, why)
                    self.assertEqual(turn(_prompt(*x2)), (own, 0), why)
                    for r in range(3):  # (each goes on in its own slot, from its last prompt)
                        for k, (msgs, slot) in enumerate(((y, other), (x2, own))):
                            last = len(_prompt(*msgs)) - 1
                            msgs += [(ASSISTANT, b(210 + 10 * r + 5 * k, 50)), (USER, b(250 + 10 * r + 5 * k, 50))]
                            self.assertEqual(turn(_prompt(*msgs)), (slot, last // 32 * 32 if exact else last), (why, r, k))

    def test_an_edited_conversation_goes_to_the_later_of_two_copies(self) -> None:
        """two slots hold the conversation, one a turn further (its last request sent again beside its next turn): with an
        early message edited both match alike, and the later copy makes room"""
        b, x = self.body, self.agent()
        turn = self.slots_of_chats(2)
        own = self.run_agent(turn, x)
        x2 = x + [(ASSISTANT, b(100, 60)), (USER, b(110, 60))]
        sched = turn.sched
        with sched.cv:  # (both wait before a slot is given out)
            jobs = [sched.submit(_prompt(*m), (0.0, 1.0, 32, 0.0, 1), 4) for m in (x, x2)]
        for job in jobs:
            job.prompt(lambda: False)
            while job.step():
                pass
        self.assertEqual([j.slot for j in jobs], [own, 1 - own])
        x3 = x2[:3] + [(USER, [7])] + x2[4:] + [(ASSISTANT, b(120, 60)), (USER, b(130, 60))]
        self.assertEqual(turn(_prompt(*x3)), (1 - own, 0))

    def test_a_prompt_that_only_shares_a_beginning_takes_an_empty_slot(self) -> None:
        """a prompt that shares the first messages of a slot's conversation without being its continuation takes an empty
        slot, and both go on in theirs: neither evicts the other"""
        b, x = self.body, self.agent()
        others = {"a fork from an early turn": x[:3] + [(USER, b(300, 50))],
                  "a longer fork": x[:3] + [(USER, b(300, 50)), (ASSISTANT, b(310, 60)), (USER, b(320, 3000)),
                                            (ASSISTANT, b(360, 60)), (USER, b(370, 60))],
                  "the same first message, another reply": x[:2] + [(ASSISTANT, b(300, 50)), (USER, b(310, 50))],
                  "the same first message, sent again": x[:2],
                  "another first message": x[:1] + [(USER, b(300, 100))],
                  "its messages quoted under another system prompt": [(SYSTEM, b(300, 50))] + x[1:] + [
                      (ASSISTANT, b(310, 60)), (USER, b(320, 40))]}
        for name, z in others.items():
            for n in (2, 4):
                turn = self.slots_of_chats(n)
                own = self.run_agent(turn, x)
                slot, reused = turn(_prompt(*z))
                self.assertNotEqual(slot, own, (name, n))
                self.assertEqual(reused, 0, (name, n))
                msgs, z = list(x), list(z)
                for r in range(3):
                    for k, (m, at) in enumerate(((msgs, own), (z, slot))):
                        last = len(_prompt(*m)) - 1
                        m += [(ASSISTANT, b(400 + 10 * r + 5 * k, 50)), (USER, b(440 + 10 * r + 5 * k, 50))]
                        self.assertEqual(turn(_prompt(*m)), (at, last // 32 * 32), (name, n, r, k))

    def idle_slots(self, n, *convs):
        """n slots and a clock the test sets: (turn, now, slots), each (messages, seconds) of convs run in turn and idle
        that long now"""
        turn, now = self.slots_of_chats(n), [1000.0]
        turn.sched.clock = lambda: now[0]
        end, slots = 1000.0 + max((s for _, s in convs), default=0), []
        for msgs, idle in convs:
            now[0] = end - idle
            slots.append(turn(_prompt(*msgs))[0])
        self.assertEqual(sorted(slots), list(range(len(convs))))
        now[0] = end
        return turn, now, slots

    def chat_of(self, k, n):
        """a first request of its own under the shared system prompt: n tokens beside that prompt"""
        return [(SYSTEM, self.body(0, 600)), (USER, list(range(5000 + 5000 * k, 5000 + 5000 * k + n)))]

    def test_a_long_conversation_that_waits_outlasts_finished_short_ones(self) -> None:
        """an agent's main conversation waits minutes for its subagents: a new one takes the slot of a finished one, a
        minute old, not the main conversation's"""
        for idle in (60, 600, 1200):  # (4.6 times as long, it lasts until 300 + its seconds are 4.6 times 300 + 60)
            main = self.chat_of(1, 5000)
            turn, now, (own, done) = self.idle_slots(2, (main, idle), (self.chat_of(3, 600), 60))
            self.assertEqual(turn(_prompt(*self.chat_of(4, 600))), (done, 0), idle)
            now[0] += 60
            self.assertEqual(turn(_prompt(*self.chat_of(5, 600))), (done, 0), idle)
            last = len(_prompt(*main)) - 1
            main += [(ASSISTANT, [7] * 40), (USER, [8] * 40)]
            self.assertEqual(turn(_prompt(*main)), (own, last // 32 * 32), idle)

    def test_a_long_conversation_nobody_continues_makes_room_in_the_end(self) -> None:
        """two short conversations in use beside it: the one of them that is due does not evict the other"""
        dead, a = self.chat_of(1, 5000), self.chat_of(3, 600)
        turn, now, (old, slot) = self.idle_slots(2, (dead, 3600), (a, 5))
        self.assertEqual(turn(_prompt(*self.chat_of(4, 600))), (old, 0))
        now[0] += 5
        last = len(_prompt(*a)) - 1
        self.assertEqual(turn(_prompt(*a, (ASSISTANT, [7] * 40), (USER, [8] * 40))), (slot, last // 32 * 32))

    def test_of_conversations_idle_equally_long_the_shorter_makes_room(self) -> None:
        for idle in (0, 60, 7200):
            for sizes in ((900, 400, 700), (400, 900, 700)):
                turn, _, slots = self.idle_slots(3, *((self.chat_of(k + 1, n), idle) for k, n in enumerate(sizes)))
                self.assertEqual(turn(_prompt(*self.chat_of(5, 300))), (slots[sizes.index(400)], 0), (idle, sizes))

    def test_idle_time_counts_only_when_a_conversation_has_to_go(self) -> None:
        """a prompt that could resume at a checkpoint of a conversation idle for hours: an empty slot and the prompt's own
        go before it. Without either, what it saves counts beside what is lost"""
        b = self.body
        head = [(SYSTEM, b(0, 600)), (USER, b(10, 1000))]  # (a request of its own: a checkpoint at its end)
        cut = (len(_prompt(*head)) - 1) // 32 * 32
        parent = head + [(ASSISTANT, b(30, 60)), (USER, b(40, 2500))]
        fork = head + [(ASSISTANT, b(30, 60)), (USER, b(80, 300))]
        turn, now, (at,) = self.idle_slots(2, (head, 0))
        self.assertEqual(turn(_prompt(*parent)), (at, cut))
        now[0] += 7200
        self.assertEqual(turn(_prompt(*fork)), (1 - at, 0))  # (an empty slot)
        # the prompt's own slot, its history edited before its checkpoints
        own = head + [(ASSISTANT, b(100, 60)), (USER, b(110, 500)), (ASSISTANT, b(120, 60)), (USER, b(130, 60))]
        turn, now, (at,) = self.idle_slots(2, (own[:4], 0))
        self.assertEqual(turn(_prompt(*own))[0], at)
        self.assertEqual(turn(_prompt(*head)), (1 - at, 0))
        self.assertEqual(turn(_prompt(*parent)), (1 - at, cut))
        now[0] += 7200
        edited = own[:3] + [(USER, [7])] + own[4:] + [(ASSISTANT, b(140, 60)), (USER, b(150, 60))]
        self.assertEqual(turn(_prompt(*edited)), (at, 0))
        # neither: 1,600 tokens saved for 2,600 lost, or none for 900
        for idle, want in ((0, "short"), (7200, "parent")):
            turn, now, (at,) = self.idle_slots(2, (head, 0))
            self.assertEqual(turn(_prompt(*parent)), (at, cut))
            self.assertEqual(turn(_prompt(*self.chat_of(5, 300))), (1 - at, 0))
            now[0] += idle
            self.assertEqual(turn(_prompt(*fork)), (at, cut) if want == "parent" else (1 - at, 0), idle)

    def test_idle_time_starts_when_a_reply_or_an_abandoned_prompt_ends(self) -> None:
        with unittest.mock.patch.dict("os.environ", {"MK_PF_SOLO": "320"}):
            eng = _CkSlotEngine(delay=0.0, prefill_delay=0.02)
            srv = _slot_server(self.mk, eng, n=1)
        sched, now = srv.sched, [10.0]
        sched.clock = lambda: now[0]
        for left, at in ((False, 20.0), (True, 30.0)):
            job = sched.submit(list(range(1000, 3000)) if left else [5] * 40, (0.0, 1.0, 32, 0.0, 1), 4)
            t0 = time.time()
            while job.state == "queued":
                self.assertLess(time.time() - t0, 10)
                time.sleep(0.001)
            now[0] = at  # (its prompt is being fed)
            if left:
                job.close()
            self.idle(srv)
            self.assertEqual(sched.since, [at])

    def test_without_the_assistant_tokens_the_slot_choice_goes_by_reuse_alone(self) -> None:
        """a vocabulary or template without <|im_start|>assistant: an edited conversation is taken for another one, and the
        shortest makes room"""
        b, x = self.body, self.agent()
        turn = self.slots_of_chats(2, marker=())
        own = self.run_agent(turn, x)
        other, _ = turn(_prompt((SYSTEM, b(0, 600)), (USER, b(200, 400))))
        self.assertNotEqual(own, other)
        x2 = x[:3] + [(USER, [7])] + x[4:] + [(ASSISTANT, b(100, 60)), (USER, b(110, 60))]
        self.assertEqual(turn(_prompt(*x2)), (other, 0))

    def test_the_slot_choice_knows_which_prompts_save_a_checkpoint(self) -> None:
        """a prompt abandoned at a grid point, then sent with up to 32 more tokens: the engine saves the checkpoint at the
        position it goes on from, and the slot choice counts on it"""
        with unittest.mock.patch.dict("os.environ", {"MK_PF_SOLO": "320"}):
            eng = _CkSlotEngine(delay=0.0, prefill_delay=0.02)
            srv = _slot_server(self.mk, eng, n=1)
        sched, sp, prompt = srv.sched, (0.0, 1.0, 32, 0.0, 1), list(range(1000, 3000))
        job = sched.submit(prompt, sp, 4)
        t0 = time.time()
        while job.left == len(prompt):
            self.assertLess(time.time() - t0, 10)
            time.sleep(0.001)
        job.close()
        self.idle(srv)
        kept = sched.held[0]
        self.assertTrue(0 < kept < len(prompt) and kept % 320 == 0, kept)
        for n, cks in ((kept + 20, [kept]), (kept + 100, [kept, (kept + 99) // 32 * 32])):
            job = sched.submit(prompt[:n], sp, 4)
            job.prompt(lambda: False)
            while job.step():
                pass
            job.close()
            self.idle(srv)
            self.assertEqual((sched.cks[0], eng.cks[0]), (cks, cks), n)

    def test_the_first_token_goes_out_when_the_prompt_is_in(self) -> None:
        """a prompt fed beside a decoding slot: its first token goes out right after its last chunk, before the slots' next
        launch, and that launch has its slot in it; a reply of one token frees its slot without one"""
        for mix in ("256", "0"):  # (chunks beside the steps, or calls of their own)
            eng = _SlotEngine(delay=0.002)
            with unittest.mock.patch.dict("os.environ", {"MK_PF_MIX": mix}):
                srv = _slot_server(self.mk, eng, n=2)
            sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
            a = sched.submit([ord(c) for c in "a long story"], sp, 400, 1)
            a.prompt(lambda: False)
            for max_new in (6, 1):
                b = sched.submit(list(range(3000, 3600)), sp, max_new, 2)
                b.prompt(lambda: False)
                while b.step():
                    pass
                i = max(i for i, c in enumerate(eng.calls) if c[:2] == ("prefill", b.slot))
                t0 = time.time()
                while len(eng.calls) < i + 3:
                    self.assertLess(time.time() - t0, 5)
                    time.sleep(0.002)
                self.assertEqual(a.state, "decode")
                self.assertEqual(eng.calls[i + 1:i + 3], [("step", (b.slot,)), ("step", (a.slot, b.slot) if max_new > 1 else
                                                                                (a.slot,))], (mix, max_new))
                b.close()
            a.close()
            self.idle(srv)

    def test_no_reuse_of_decoded_rows_without_exact(self) -> None:
        """MK_EXACT off: the follow-up's prompt goes to the engine at once (slot_begin appends to the decoded rows)"""
        eng = _SlotEngine()
        eng.exact = False
        srv, http_ = self.serve(eng, n=1)
        conv = _chat("one conversation")
        first = self.run_all(http_, [("/v1/chat/completions", conv)])[0]
        follow = dict(conv, messages=conv["messages"] + [{"role": "assistant", "content": first[0]},
                                                         {"role": "user", "content": "more"}])
        eng.calls.clear()
        self.assertEqual(http_.post(follow)[0], 200)
        self.assertEqual(len([c for c in eng.calls if c[0] == "begin"]), 1)
        self.idle(srv)

    def test_more_requests_than_slots(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng, n=2)
        reqs = [("/v1/chat/completions", _chat(f"question number {k}", temperature=0.5, seed=k)) for k in range(5)]
        ref = self.alone(http_, reqs)
        self.assertEqual(self.run_all(http_, reqs), ref)
        self.assertEqual(eng.max_batch, 2)
        self.idle(srv)

    def test_stop_strings_and_max_tokens(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng)
        reqs = [("/v1/chat/completions", _chat("stopme please", stop=["STOP"])),
                ("/v1/chat/completions", _chat("stopme please", stop=["STOP"], stream=True)),
                ("/v1/chat/completions", _chat("a long answer", max_tokens=17)),
                ("/v1/messages", {"model": "m", "max_tokens": 300, "temperature": 0, "stop_sequences": ["STOP"],
                                  "messages": [{"role": "user", "content": "stopme too"}]})]
        ref = self.alone(http_, reqs)
        self.assertEqual(ref[0][3], "stop")
        self.assertNotIn("STOP", ref[0][0])
        self.assertEqual((ref[2][3], ref[2][4]), ("length", 17))
        self.assertEqual(ref[3][1], "stop_sequence")
        self.assertEqual(self.run_all(http_, reqs), ref)
        self.idle(srv)  # (the slots of replies cut by a stop string are free again)

    def test_context_full_and_overflow(self) -> None:
        eng = _SlotEngine(ctx=500)  # (the engine's slot fills up before the server's limit: it emits [] then)
        srv, http_ = self.serve(eng, ctx=600)
        body = _chat("a long answer please " + "x" * 300, max_tokens=-1)
        r = _reply_of("/v1/chat/completions", body, *http_.post(body))
        self.assertEqual(r[3], "length")
        self.assertLess(r[4], 600 - 380 - 16)
        # /v1/messages: the reply the slot's context cut says so, a reply beside it ends as its own did
        anth = {"model": "m", "max_tokens": 4000, "temperature": 0}
        reqs = [("/v1/messages", dict(anth, messages=body["messages"][1:])),
                ("/v1/messages", dict(anth, messages=[{"role": "user", "content": "hello there"}])),
                ("/v1/messages", dict(anth, stream=True, messages=body["messages"][1:]))]
        self.assertEqual([o[1] for o in self.run_all(http_, reqs)],
                         ["model_context_window_exceeded", "end_turn", "model_context_window_exceeded"])
        status, data = http_.post(_chat("y" * 700))
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(data)["error"]["n_ctx"], 600)
        self.idle(srv)

    def test_refused_requests(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng)
        for k in ("presence_penalty", "frequency_penalty"):
            status, data = http_.post(_chat("hi", **{k: 0.5}))
            self.assertEqual(status, 400)
            self.assertIn(f"{k} is not available with --agents", json.loads(data)["error"]["message"])
        img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO"}}
        status, data = http_.post({"messages": [{"role": "user", "content": [{"type": "text", "text": "what?"}, img]}]})
        self.assertEqual(status, 400)
        self.assertIn("image and video input are not available with --agents", json.loads(data)["error"]["message"])
        status, data = http_.post({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}]}]},
            "/v1/messages")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(data)["error"]["type"], "invalid_request_error")
        self.assertEqual(http_.post(_chat("still fine"))[0], 200)
        self.assertEqual(len([c for c in eng.calls if c[0] == "begin"]), 1)  # (refused before the engine)

    def test_disconnect_frees_its_slot(self) -> None:
        eng = _SlotEngine(delay=0.004)
        srv, http_ = self.serve(eng, n=2)
        others = [("/v1/chat/completions", _chat("short one")), ("/v1/chat/completions", _chat("short two", stream=True))]
        ref = self.alone(http_, others)
        body = json.dumps(_chat("a long story", stream=True)).encode()
        s = socket.create_connection(("127.0.0.1", http_.port), timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        got = b""
        while got.count(b"data: ") < 5:
            got += s.recv(65536)
        out = [None]
        th = threading.Thread(target=lambda: out.__setitem__(0, self.run_all(http_, others)))
        th.start()
        time.sleep(0.05)
        s.close()  # (mid-stream, beside the others)
        th.join(30)
        self.assertEqual(out[0], ref)
        self.idle(srv)
        t0 = time.time()
        while srv.counters()["requests_cancelled"] != 1:
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.01)

    def test_close_while_queued_or_prefilling(self) -> None:
        eng = _SlotEngine(prefill_delay=0.01)
        srv = _slot_server(self.mk, eng, n=1)
        sched = srv.sched
        sched.solo = 8
        a = sched.submit(list(range(100, 300)), (0.0, 1.0, 32, 0.0, 1), 50, 1)
        b = sched.submit(list(range(100, 140)), (0.0, 1.0, 32, 0.0, 1), 50, 2)
        t0 = time.time()
        while a.state != "prefill" or a.left > 150:
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.002)
        b.close()  # (queued: dropped)
        a.close()  # (prefilling: abandoned at the next chunk)
        self.assertEqual(b.q.get(timeout=5), [])
        self.assertEqual(a.q.get(timeout=5), [])
        self.idle(srv)
        self.assertIn(("abandon", 0), eng.calls)
        self.assertEqual([c for c in eng.calls if c[0] == "begin"], [("begin", 0, 0)])  # (b never reached the engine)
        self.assertEqual(sched.seq[0], list(range(100, 300))[:200 - a.left])  # (what the slot keeps)

    def test_of_two_waiting_prompts_the_shorter_is_fed_first(self) -> None:
        """one chunk a cycle, to the prompt with the fewest tokens left: a short request does not wait for a long
        prompt's whole feed (under MK_EXACT the order changes no row)"""
        eng = _SlotEngine(prefill_delay=0.002)
        srv = _slot_server(self.mk, eng, n=3)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        sched.solo = 8
        with sched.cv:  # (both admitted in one pass, the long one first)
            b = sched.submit(list(range(100, 300)), sp, 4, 1)
            c = sched.submit(list(range(600, 640)), sp, 4, 2)
        for job in (b, c):
            self.assertIsNotNone(job.prompt(lambda: False))
        feeds = [x[1] for x in eng.calls if x[0] == "prefill"]
        # (c's 40 tokens 8 a cycle while nothing decodes, then b's 200 beside c's decoding: one MK_PF_MIX chunk)
        self.assertEqual(feeds, [c.slot] * 5 + [b.slot])
        self.assertEqual((b.passed, b.left, c.left), (40, 0, 0))
        for job in (b, c):
            job.close()
        self.idle(srv)

    def test_short_prompts_that_wait_are_read_before_the_replies_go_on(self) -> None:
        """four agents send at once: each gets its first token right behind its own prompt, and the replies' cycles come after the
        last one, with every slot in them; also when three arrive while the first is read"""
        for late in (False, True):
            eng = _SlotEngine(prefill_delay=0.03)
            srv = _slot_server(self.mk, eng, n=4)
            sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
            jobs = [sched.submit(list(range(100, 120)), sp, 9, 1)] if late else []
            time.sleep(0.01 if late else 0)
            with sched.cv:
                jobs += [sched.submit(list(range(100 * k, 100 * k + 20)), sp, 9, k) for k in range(len(jobs) + 1, 5)]
            for job in jobs:
                self.assertIsNotNone(job.prompt(lambda: False))
            self.idle(srv)
            calls = [c for c in eng.calls if c[0] != "begin"]
            for k in range(4):
                self.assertEqual(calls[2 * k][0], "prefill")
                self.assertEqual(calls[2 * k + 1], ("step", (calls[2 * k][1],)))
            self.assertEqual(calls[8], ("step", (0, 1, 2, 3)))

    def test_replies_go_on_beside_prompts_without_end(self) -> None:
        """one-token requests that never stop hold a running reply up for one prompt at a time, a long prompt for one chunk"""
        eng = _SlotEngine(ctx=40000, delay=0.0005, prefill_delay=0.001)
        eng.is_eog = lambda tok: False
        srv = _slot_server(self.mk, eng, n=3, ctx=40000)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        a = sched.submit(list(range(100, 140)), sp, 30000, 1)
        self.assertIsNotNone(a.prompt(lambda: False))
        stop = threading.Event()

        def ones(k):
            i = 0
            while not stop.is_set():
                job = sched.submit([5000 + 1000 * k + 30 * (i % 20) + t for t in range(24)], sp, 1, 10 + k)
                job.prompt(lambda: False)
                job.close()
                i += 1
        clients = [threading.Thread(target=ones, args=(k,), daemon=True) for k in range(4)]
        for t in clients:
            t.start()
        time.sleep(0.5)
        stop.set()
        for t in clients:
            t.join(10)
        n0 = len(eng.calls)
        b = sched.submit(list(range(1000, 6000)), sp, 2, 9)
        self.assertIsNotNone(b.prompt(lambda: False))
        self.assertEqual(a.state, "decode")
        a.close()
        b.close()
        self.idle(srv)
        run = most = 0
        for c in eng.calls[:n0]:
            run = 0 if c[0] == "step" and a.slot in c[1] else run + (c[0] == "prefill")
            most = max(most, run)
        self.assertEqual(most, 1)
        kinds = [c[0] for c in eng.calls[n0:] if c[0] == "prefill" or c[0] == "step" and a.slot in c[1]]
        self.assertNotIn(("prefill", "prefill"), list(zip(kinds, kinds[1:], strict=False)))

    def test_a_short_request_gets_in_between_a_long_prompts_pieces(self) -> None:
        """no slot decodes and a long prompt is read: a short one that arrives gets its first token after the call in progress,
        and the long one is read to its end with every token fed once"""
        eng = _SlotEngine(ctx=40000, delay=0.0005, prefill_delay=0.05)
        srv = _slot_server(self.mk, eng, n=2, ctx=40000)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        long = sched.submit(list(range(100, 20100)), sp, 4, 1)
        t0 = time.time()
        while long.left != 20000 - 4096:
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.001)
        short = sched.submit(list(range(30000, 30040)), sp, 4, 2)
        self.assertIsNotNone(short.prompt(lambda: False))
        self.assertGreater(long.left, 4096)
        self.assertIsNotNone(long.prompt(lambda: False))
        fed = [c[2] for c in eng.calls if c[0] == "prefill" and c[1] == long.slot]
        self.assertEqual((fed[:2], sum(fed), max(fed)), ([4096, 4096], 20000, 4096))
        for job in (short, long):
            job.close()
        self.idle(srv)

    def test_a_long_prompt_is_passed_over_for_at_most_its_own_length(self) -> None:
        """short prompts arriving without pause do not starve a long one: once the chunks fed to others while it waited
        add up to what it has left, it is fed to its end"""
        eng = _SlotEngine(delay=0.001, prefill_delay=0.001)
        srv = _slot_server(self.mk, eng, n=4)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        sched.solo = sched.mix = 8  # (8 tokens a chunk, decoding or not)
        stop, served = threading.Event(), [0]

        def shorts(k):  # (one client: a 24-token prompt, its first token, the next)
            i = 0
            while not stop.is_set():
                job = sched.submit([5000 + 1000 * k + 30 * (i % 20) + t for t in range(24)], sp, 2, 10 + k)
                try:
                    job.prompt(lambda: stop.is_set())
                    served[0] += 1
                except self.mk.PrefillCancelled:
                    pass
                finally:
                    job.close()
                i += 1
        clients = [threading.Thread(target=shorts, args=(k,), daemon=True) for k in range(3)]
        for t in clients:
            t.start()
        t0 = time.time()
        while served[0] < 6:
            self.assertLess(time.time() - t0, 10)
            time.sleep(0.005)
        n0 = len(eng.calls)
        b = sched.submit(list(range(100, 300)), sp, 4, 1)
        done = threading.Event()
        threading.Thread(target=lambda: (b.prompt(lambda: False), done.set()), daemon=True).start()
        self.assertTrue(done.wait(20), "the long prompt starved behind the short ones")
        stop.set()
        for t in clients:
            t.join(10)
        calls = eng.calls[n0:]
        last = max(i for i, c in enumerate(calls) if c[:2] == ("prefill", b.slot))
        first = max(i for i in range(last) if calls[i][:2] == ("begin", b.slot))  # (b admitted)
        others = sum(c[2] for c in calls[first:last] if c[0] == "prefill" and c[1] != b.slot)
        self.assertGreater(others, 0)  # (shorter ones went first)
        self.assertLessEqual(others, 200 + 8, calls[:last])  # (its own length, and the chunk that crossed it)
        b.close()
        self.idle(srv)

    def test_a_closed_prompt_behind_another_frees_its_slot_at_once(self) -> None:
        """a prompt whose client left while it waited behind another prompt being fed is abandoned at the next cycle, not
        when the prompt ahead of it is done: a request waiting for a slot gets that one meanwhile"""
        eng = _SlotEngine(prefill_delay=0.01)
        srv = _slot_server(self.mk, eng, n=2)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        sched.solo = 8  # (MK_PF_SOLO: the prompt ahead is fed 8 tokens a cycle, 50 cycles)
        b = sched.submit(list(range(100, 500)), sp, 4, 1)
        c = sched.submit(list(range(600, 640)), sp, 4, 2)
        t0 = time.time()
        while c.state != "prefill":
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.002)
        c.close()
        d = sched.submit(list(range(700, 740)), sp, 4, 3)
        while d.state == "queued":
            self.assertLess(time.time() - t0, 10)
            time.sleep(0.002)
        self.assertGreater(b.left, 100, "the request waited for the prompt ahead to be fed")
        self.assertEqual(c.q.get(timeout=5), [])
        self.assertEqual(d.slot, c.slot)
        self.assertIn(("abandon", c.slot), eng.calls)
        for job in (b, d):
            job.close()
        self.idle(srv)

    def test_a_client_leaving_stops_its_solo_prefill(self) -> None:
        """no slot decodes: a prompt goes to the engine in one call (MK_PF_SOLO=0); its client leaving stops that call at
        the engine's next chunk (mk_cancel from a watcher thread), so a request that waited meanwhile gets a slot at once"""
        eng = _ChunkedSlotEngine(self.mk)
        srv, http_ = self.serve(eng, n=2)
        body = json.dumps(_chat("summarise: " + "lorem ipsum " * 300)).encode()  # (one call of ~57 chunks: ~2.9 s)
        s = socket.create_connection(("127.0.0.1", http_.port), timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        t0 = time.time()
        while eng.chunks_run < 3:
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.005)
        out = [None]
        th = threading.Thread(target=lambda: out.__setitem__(0, http_.post(_chat("short one"))))
        th.start()  # (it waits in the queue: the scheduler is inside the call)
        time.sleep(0.1)
        t1 = time.time()
        s.close()
        th.join(10)
        took = time.time() - t1
        self.assertEqual(out[0][0], 200)
        self.assertEqual(eng.cancelled, 1, "the prefill ran on after its client left")
        self.assertLess(eng.chunks_run, 20)
        self.assertLess(took, 1.5)  # (the request's and the watcher's polls, the chunk in progress, then its own reply)
        self.assertEqual(eng.flag, 0)  # (cleared after the call)
        self.idle(srv)
        t0 = time.time()
        while srv.counters()["requests_cancelled"] != 1:
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.01)

    def test_a_cancelled_prompt_leaves_its_slot_as_the_engine_holds_it(self) -> None:
        """a cancelled call takes the slot back to its checkpoint before the call (here the one inside the conversation's
        last prompt): the scheduler matches the next prompt against that sequence, and the client's retry goes back to
        the slot and reuses all of it"""
        eng = _ChunkedSlotEngine(self.mk)
        srv = _slot_server(self.mk, eng, n=2)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)

        def run(toks, gone=lambda: False):
            job = sched.submit(toks, sp, 4)
            try:
                reused = job.prompt(gone)[1]
                while job.step():
                    pass
                return job, reused
            finally:
                job.close()
        first = list(range(100, 400))
        a = run(first)[0]
        follow = first + list(range(1000, 4000))  # (a new turn of 3,000 tokens: one call of 47 chunks)
        left, err = threading.Event(), []

        def leave():
            try:
                run(follow, left.is_set)
            except self.mk.PrefillCancelled as e:
                err.append(e)
        th = threading.Thread(target=leave)
        n0 = eng.chunks_run
        th.start()
        t0 = time.time()
        while eng.chunks_run < n0 + 3:
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.005)
        left.set()
        th.join(10)
        self.assertEqual(len(err), 1)
        self.idle(srv)
        self.assertIn(("cancelled", a.slot, 299), eng.calls)  # (the checkpoint before the first prompt's last token)
        self.assertEqual((sched.seq[a.slot], sched.held[a.slot]), (follow[:299], 299))
        eng.calls.clear()
        eng.chunk_s = 0.0
        b, reused = run(follow)
        self.assertEqual((b.slot, reused), (a.slot, 299))
        self.assertEqual([c for c in eng.calls if c[0] == "begin"], [("begin", a.slot, 299)])
        self.idle(srv)

    def shared_system(self, eng, n, solo=0, busy=False):
        """n + busy slots of an engine that shares beginnings, and n prompts sent together: one system block of 3,000 tokens,
        then 200 to 260 of their own. (their jobs, (slot, tokens) of each prefill call, the scheduler)"""
        srv = _slot_server(self.mk, eng, n=n + busy, ctx=8192)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        sched.solo = solo
        other = None
        if busy:
            other = sched.submit([ord(c) for c in "a long story"], sp, 4000, 9)
            other.prompt(lambda: False)
        calls = len(eng.calls)
        prompts = [list(range(1000, 4000)) + list(range(10000 * k, 10000 * k + 200 + 20 * k)) for k in range(1, n + 1)]
        with sched.cv:
            jobs = [sched.submit(p, sp, 4, k, None, 3000) for k, p in enumerate(prompts)]
        for job in jobs:
            job.prompt(lambda: False)
        fed = [c[1:] for c in eng.calls[calls:] if c[0] == "prefill"]
        for job in jobs + [other] * busy:
            job.close()
        self.idle(srv)
        return jobs, fed, sched

    def test_agents_started_together_read_their_system_prompt_once(self) -> None:
        """four prompts with one system block sent at once: the first one is read up to its end, the others start there, with
        no slot decoding (one call, or MK_PF_SOLO pieces) and beside one that decodes"""
        S = 3000 // 32 * 32
        for solo, busy in ((0, False), (512, False), (0, True)):
            eng = _ShareSlotEngine(ctx=8192, delay=0.0005)
            jobs, fed, _ = self.shared_system(eng, 4, solo, busy)
            self.assertEqual([j.reused for j in jobs], [0, S, S, S], (solo, busy))
            self.assertEqual(sum(k for _, k in fed), sum(len(j.toks) - j.reused for j in jobs), (solo, busy))
            read = 0  # (nobody else is fed before the first one's feed reaches the checkpoint, where it stops once)
            for s, k in fed:
                if read < S:
                    self.assertEqual(s, jobs[0].slot, (solo, busy))
                    read += k
            self.assertEqual(read, S, (solo, busy))
            replies = [eng.script[j.slot] for j in jobs]
            alone = _ShareSlotEngine(ctx=8192, delay=0.0)
            for j, r in zip(jobs, replies):
                alone.slot_begin(0, j.toks, 0.0, 1.0, 32, 0.0, 1)
                alone.slot_prefill(0, 1 << 30)
                self.assertEqual(alone.script[0], r)

    def shared_turns(self):
        """two slots of an engine that shares beginnings: run(tokens, time, end of the system block) -> (slot, tokens reused)"""
        eng, now = _ShareSlotEngine(ctx=16384, delay=0.0), [0.0]
        srv = _slot_server(self.mk, eng, n=2, ctx=16384)
        srv.sched.clock = lambda: now[0]

        def run(toks, at, share=0):
            now[0] = at
            job = srv.sched.submit(toks, (0.0, 1.0, 32, 0.0, 1), 4, 0, None, share)
            reused = job.prompt(lambda: False)[1]
            job.close()
            self.idle(srv)
            return job.slot, reused
        return run

    def test_a_beginning_that_every_slot_can_copy_does_not_choose_the_slot(self) -> None:
        """a new agent behind a system block of 3,000 tokens, every slot taken by a finished agent behind the same block and by a chat:
        the one that is cheaper to lose makes room, as without copies. A chat shorter than the block is not free, and an agent
        between two of its turns does not go before a chat that nobody has come back to for an hour"""
        system = list(range(1000, 4000))
        for own, idle, chat, chat_idle, goes in ((60, 3600, 500, 5, "agent"), (60, 3600, 1500, 5, "agent"), (60, 3600, 2900, 5, "agent"),
                                                 (60, 5, 2900, 5, "agent"), (2000, 2, 800, 3600, "chat"), (9000, 5, 800, 5, "chat")):
            with self.subTest(own=own, idle=idle, chat=chat, chat_idle=chat_idle):
                run = self.shared_turns()
                first = [(system + list(range(20000, 20000 + own)), 10000.0 - idle, 3000), (list(range(40000, 40000 + chat)), 10000.0 - chat_idle)]
                slots = {len(a[0]): run(*a)[0] for a in sorted(first, key=lambda a: a[1])}
                self.assertEqual(sorted(slots.values()), [0, 1])
                want = slots[3000 + own if goes == "agent" else chat]
                self.assertEqual(run(system + [9000] * 100, 10000.0, 3000), (want, 3000 // 32 * 32))

    def test_a_fork_of_a_long_conversation_leaves_it_its_slot(self) -> None:
        """a prompt that leaves a conversation at an earlier turn starts from that turn's checkpoint in any slot: a chat nobody came back
        to makes room, not the conversation. Its own next turn goes back to its slot although another one is empty"""
        run = self.shared_turns()
        first = list(range(1000, 7600))
        both = first + list(range(20000, 25400))
        slot, _ = run(first, 6000.0)
        self.assertEqual(run(both, 6100.0), (slot, 6592))
        self.assertEqual(run(list(range(40000, 40500)), 6400.0), (1 - slot, 0))
        self.assertEqual(run(both, 9995.0), (slot, 11968))
        self.assertEqual(run(both[:7500] + [9000] * 100, 10000.0), (1 - slot, 6592))
        self.assertEqual(run(both + [9001] * 100, 10001.0), (slot, 11968))

    def test_a_prompt_sent_twice_can_come_back_to_either_slot(self) -> None:
        """the second copy starts at the first one's checkpoint, its own last grid point, and keeps one there: with the first slot on
        another prompt it is not read again, and the slot choice knows"""
        eng, sp, prompt = _ShareSlotEngine(ctx=8192, delay=0.02), (0.0, 1.0, 32, 0.0, 1), list(range(1000, 2000))
        srv = _slot_server(self.mk, eng, n=2, ctx=8192)
        sched = srv.sched
        jobs = []
        for want in (0, 992):  # (slow and long replies: the first one still holds its slot when the second copy comes)
            jobs.append(sched.submit(prompt, sp, 4000))
            self.assertEqual(jobs[-1].prompt(lambda: False)[1], want)
        self.assertNotEqual(jobs[0].slot, jobs[1].slot)
        self.assertEqual((sched.cks, eng.cks), ([[992], [992]], {0: [992], 1: [992]}))
        for job in jobs:
            job.close()
        self.idle(srv)
        for toks, want in ((list(range(5000, 6000)), 0), (prompt, 992)):
            job = sched.submit(toks, sp, 4)
            self.assertEqual(job.prompt(lambda: False)[1], want)
            job.close()
            self.idle(srv)
        self.assertEqual(sched.cks, [eng.cks[s] for s in range(2)])

    def test_no_prompt_waits_for_a_beginning_that_is_not_kept(self) -> None:
        """MK_SLOT_SHARE=0, an engine without mk_slot_match, reuse that is not exact: every prompt is read on its own"""
        class Old(_ShareSlotEngine):
            slot_share = False
        with unittest.mock.patch.dict("os.environ", {"MK_SLOT_SHARE": "0"}):
            sched = self.shared_system(_ShareSlotEngine(ctx=8192, delay=0.0), 2)[2]
            self.assertFalse(sched.shares)
        for eng in (Old(ctx=8192, delay=0.0), _ShareSlotEngine(ctx=8192, delay=0.0, exact=False)):
            jobs, fed, sched = self.shared_system(eng, 2)
            self.assertFalse(sched.shares)
            self.assertEqual(fed[0], (jobs[0].slot, len(jobs[0].toks)))  # (whole: it does not stop for the other one)

    def test_the_prompt_the_others_wait_for_is_closed(self) -> None:
        """its client leaves before the end of the system block: the next one reads it, the third starts there"""
        eng = _ShareSlotEngine(ctx=8192, prefill_delay=0.002)
        srv = _slot_server(self.mk, eng, n=3, ctx=8192)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        sched.solo = 64
        system = list(range(1000, 4000))
        with sched.cv:
            a, b, c = (sched.submit(system + [9000 + k] * 100, sp, 4, k, None, 3000) for k in range(3))
        t0 = time.time()
        while a.left > 2500 or a.state != "prefill":
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.001)
        self.assertEqual((b.left, c.left), (3100, 3100))
        a.close()
        got = [j.prompt(lambda: False)[1] for j in (b, c)]
        self.assertEqual(got, [0, 3000 // 32 * 32])
        for job in (b, c):
            job.close()
        self.idle(srv)

    def test_a_prompt_that_waits_for_the_end_of_one_that_is_closed(self) -> None:
        """it begins as another one's whole prompt; that one's client leaves behind the end of the system block: the waiting one starts there"""
        eng = _ShareSlotEngine(ctx=8192, prefill_delay=0.002)
        srv = _slot_server(self.mk, eng, n=2, ctx=8192)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        sched.solo = 64
        first = list(range(1000, 6000))
        with sched.cv:
            a, b = (sched.submit(t, sp, 4, k, None, 3000) for k, t in enumerate((first, first + [9000] * 100)))
        t0 = time.time()
        while a.left > 1500 or a.state != "prefill":
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.001)
        self.assertEqual(b.left, 5100)
        a.close()
        self.assertEqual(b.prompt(lambda: False)[1], 3000 // 32 * 32)
        b.close()
        self.idle(srv)

    def test_a_finished_job_does_not_keep_the_prompts_it_was_read_beside(self) -> None:
        """each prompt comes while the one before it is being read: in the end only every slot's latest job is left"""
        eng = _ShareSlotEngine(ctx=8192, prefill_delay=0.002)
        srv = _slot_server(self.mk, eng, n=2, ctx=8192)
        sched, compared, alive = srv.sched, [], []
        sched.solo = 64

        def submit(k):
            job = sched.submit(list(range(1000, 4000)) + list(range(10000 * k, 10000 * k + 2000)), (0.0, 1.0, 32, 0.0, 1), 4, k, None, 3000)
            alive.append(weakref.ref(job))
            return job
        job = submit(1)
        for k in range(2, 9):
            t0 = time.time()
            while job.state != "prefill" or job.left == len(job.toks) - job.reused:
                self.assertLess(time.time() - t0, 5)
                time.sleep(0.001)
            after = submit(k)
            while after.state != "prefill" or after.left == len(after.toks) - after.reused and not len(after.same):
                self.assertLess(time.time() - t0, 5)
                time.sleep(0.001)
            compared.append(len(after.same))
            job.close()
            job = after
        job.close()
        self.idle(srv)
        del job, after
        gc.collect()
        self.assertGreater(sum(compared), 0)
        self.assertLessEqual({r() for r in alive} - {None}, set(sched.last))

    def three_agents(self, eng):
        """three prompts behind one system block of 3,000 tokens, sent together: (the jobs, the scheduler, idle())"""
        srv = _slot_server(self.mk, eng, n=3, ctx=8192)
        sched = srv.sched
        with sched.cv:
            jobs = [sched.submit(list(range(1000, 4000)) + [9000 + k] * 100, (0.0, 1.0, 32, 0.0, 1), 4, k, None, 3000) for k in range(3)]
        return jobs, sched, lambda: self.idle(srv)

    def test_the_first_agents_client_leaves_inside_its_call(self) -> None:
        """a disconnect while the engine reads the shared part in one call: the call stops at its next chunk, and the very next call
        reads the second agent's prompt; the third starts from the second one's checkpoint"""
        eng = _ShareStopEngine(self.mk, ctx=8192)
        (a, b, c), sched, idle = self.three_agents(eng)
        t0 = time.time()
        with self.assertRaises(self.mk.PrefillCancelled):  # (as a request's thread asks whether its client is there)
            a.prompt(lambda: len(eng.seqs.get(a.slot) or []) > 500)
        got = [j.prompt(lambda: False)[1] for j in (b, c)]
        self.assertEqual(got, [0, 3000 // 32 * 32])
        self.assertLess(time.time() - t0, 5)
        calls = [x for x in eng.calls if x[0] in ("cancelled", "prefill")]
        at = calls.index(("cancelled", a.slot))
        self.assertLess(sum(x[2] for x in calls[:at]), 2976)  # (inside the shared part)
        self.assertEqual({x[1] for x in calls[at + 1:at + 40]}, {b.slot})
        for job in (b, c):
            job.close()
        idle()

    def test_the_first_agents_prompt_fails(self) -> None:
        """an engine error in the shared part: that request gets it, the others go on by themselves"""
        eng = _ShareSlotEngine(ctx=8192, delay=0.0)
        eng.fail_feeds = 1
        (a, b, c), sched, idle = self.three_agents(eng)
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            a.prompt(lambda: False)
        self.assertEqual([j.prompt(lambda: False)[1] for j in (b, c)], [0, 3000 // 32 * 32])
        for job in (b, c):
            job.close()
        idle()

    def test_a_fault_while_a_request_is_admitted_reaches_it(self) -> None:
        """before it has a slot (the slot choice fails) and with one that is not in use yet (the keep-warm load does not stop): the
        request gets the error, its slot serves the next one"""
        for where in ("choice", "warm"):
            eng = _SlotEngine(delay=0.0)
            srv = _slot_server(self.mk, eng, n=1)
            sched, sp, faults = srv.sched, (0.0, 1.0, 32, 0.0, 1), [MemoryError("no memory (test)")]
            self.idle(srv)
            obj, name = (sched, "score") if where == "choice" else (eng, "keep_warm")
            call = getattr(obj, name)

            def once(*a, call=call, faults=faults):
                if faults and a[0] is not True:
                    raise faults.pop()
                return call(*a)
            setattr(obj, name, once)
            end = time.time() + 3
            with self.assertRaises(MemoryError, msg=where):
                sched.submit([5] * 40, sp, 4).prompt(lambda end=end: time.time() > end)
            job = sched.submit([6] * 40, sp, 4)
            self.assertEqual(job.prompt(lambda end=end: time.time() > end)[1], 0, where)
            job.close()
            self.idle(srv)
            self.assertEqual((sched.free, sched.admit), ([0], {}), where)

    def test_a_start_that_fails_after_the_wait_fails_its_own_request(self) -> None:
        """the second agent's start from the new checkpoint fails: the first and the third are served"""
        eng = _ShareSlotEngine(ctx=8192, delay=0.0)
        begin, begun = eng.slot_begin, collections.Counter()

        def fails(slot, toks, *sp):
            begun[toks[-1]] += 1
            if toks[-1] == 9001 and begun[9001] == 2:
                raise RuntimeError("the copy failed (test)")
            return begin(slot, toks, *sp)
        eng.slot_begin = fails
        (a, b, c), sched, idle = self.three_agents(eng)
        with self.assertRaisesRegex(RuntimeError, "the copy failed"):
            b.prompt(lambda: False)
        self.assertEqual([j.prompt(lambda: False)[1] for j in (a, c)], [0, 3000 // 32 * 32])
        for job in (a, c):
            job.close()
        idle()

    def test_the_source_is_overwritten_between_the_slot_choice_and_the_start(self) -> None:
        """two requests get their slots in one pass: the first one's takes the slot whose rows the second one counted on. The second
        reads its whole prompt, and its reply is the right one"""
        eng = _ShareSlotEngine(ctx=8192, delay=0.0)
        srv = _slot_server(self.mk, eng, n=2, ctx=8192)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)

        def run(toks, share=0):
            job = sched.submit(toks, sp, 4, 0, None, share)
            job.prompt(lambda: False)
            job.close()
            self.idle(srv)
            return job
        system = list(range(1000, 4000))
        source = run(system + [7] * 100, 3000)
        other = run(list(range(20000, 26000)))
        self.assertNotEqual(source.slot, other.slot)
        prompt = system + [8] * 100
        self.assertEqual(eng.slot_match(other.slot, prompt), 3000 // 32 * 32)
        with sched.cv:
            p, q = sched.submit(list(range(30000, 31000)), sp, 4), sched.submit(prompt, sp, 4, 0, None, 3000)
        self.assertEqual([j.prompt(lambda: False)[1] for j in (p, q)], [0, 0])
        self.assertEqual((p.slot, q.slot), (source.slot, other.slot))
        self.assertEqual(eng.seqs[q.slot][:len(prompt)], prompt)
        for job in (p, q):
            job.close()
        self.idle(srv)

    def test_a_prompt_waits_no_longer_than_its_own_feed_takes(self) -> None:
        """a prompt that shares only the first 1,100 of 7,000 tokens with the one being read starts there, not at that one's end;
        and one passed over for as many tokens as it has left goes on by itself"""
        eng = _ShareSlotEngine(ctx=8192, delay=0.0)
        srv = _slot_server(self.mk, eng, n=2, ctx=8192)
        sched, sp = srv.sched, (0.0, 1.0, 32, 0.0, 1)
        long, short = list(range(1000, 8000)), list(range(1000, 2100)) + [5] * 100
        with sched.cv:
            a, b = sched.submit(long, sp, 4, 1, None, 1100), sched.submit(short, sp, 4, 2, None, 1100)
        self.assertEqual([j.prompt(lambda: False)[1] for j in (b, a)], [1088, 0])
        fed = [c[1:] for c in eng.calls if c[0] == "prefill"]
        self.assertEqual(fed[:2], [(a.slot, 1088), (b.slot, 112)])
        for job in (a, b):
            job.close()
        self.idle(srv)
        self.assertIsNone(sched._awaits(0) if sched.filling else None)

    def test_a_beginning_held_by_another_slot_does_not_move_a_conversation(self) -> None:
        """the slot choice with copies: a new agent takes the empty slot and starts from the finished one's system block, and each
        conversation goes on in its own slot, although every slot could start its next turn from a copy"""
        eng = _ShareSlotEngine(ctx=8192, delay=0.0)
        with unittest.mock.patch.object(self.mk.SlotServer, "asst_marker", (IM, ASSISTANT)):
            srv = _slot_server(self.mk, eng, n=4, ctx=8192)
        sp, S = (0.0, 1.0, 32, 0.0, 1), 0

        def turn(msgs):
            toks = _prompt(*msgs)
            job = srv.sched.submit(toks, sp, 4, 0, None, S)
            try:
                reused = job.prompt(lambda: False)[1]
                while job.step():
                    pass
                return job.slot, reused
            finally:
                job.close()
                self.idle(srv)
        system = (SYSTEM, list(range(1000, 4000)))
        S = len(_prompt(system)) - 2  # (_prompt ends with the generation prompt)
        convs = [[system, (USER, list(range(9000 * k, 9000 * k + 300)))] for k in (1, 2, 3)]
        slots = []
        for k, c in enumerate(convs):
            slot, reused = turn(c)
            self.assertEqual(reused, S // 32 * 32 if k else 0)
            slots.append(slot)
        self.assertEqual(len(set(slots)), 3)
        for r in range(3):
            for k, c in enumerate(convs):
                last = len(_prompt(*c)) - 1
                c += [(ASSISTANT, [7 + k] * 40), (USER, [8 + r] * 40)]
                self.assertEqual(turn(c), (slots[k], last // 32 * 32), (r, k))

    def test_a_failed_read_of_the_draft_counters_fails_no_request(self) -> None:
        """the draft counters (mk_slot_stats) are the reply line's only: a read of them that fails, after a cycle or when a
        slot starts decoding, leaves every reply and every slot's bookkeeping as it was"""
        class Eng(_StatsSlotEngine):
            arm = fail = 0

            def _step(self, slots):
                out = super()._step(slots)
                if self.arm and len(slots) == 2:  # (both decode: each slot's counters are read after this cycle)
                    self.arm, self.fail = 0, 1
                return out

            def slot_stats(self, slot):
                if self.fail:
                    self.fail -= 1
                    raise RuntimeError("slot stats: no such slot (test)")
                return super().slot_stats(slot)
        eng = Eng()
        srv, http_ = self.serve(eng, n=2)
        reqs = [("/v1/chat/completions", _chat("a long first question")),
                ("/v1/chat/completions", _chat("a long second question", stream=True))]
        ref = self.alone(http_, reqs)
        err = io.StringIO()
        with unittest.mock.patch.object(sys, "stderr", err):
            eng.arm = 1
            self.assertEqual(self.run_all(http_, reqs), ref)
            self.assertEqual((eng.arm, eng.fail), (0, 0))
            eng.fail = 1  # (the next slot to start decoding)
            self.assertEqual(self.alone(http_, reqs[:1]), ref[:1])
            self.assertEqual(eng.fail, 0)
        self.idle(srv)
        self.assertEqual(err.getvalue().count("draft counters: RuntimeError('slot stats: no such slot (test)')"), 2)
        self.assertNotIn("slot scheduler:", err.getvalue())  # (no fault of the scheduler's own)
        self.assertTrue(all(srv.sched.seq))  # (each slot's sequence still known)

    def test_engine_error_reaches_its_requests(self) -> None:
        eng = _SlotEngine()
        srv, http_ = self.serve(eng)
        eng.fail_steps = 1
        status, data = http_.post(_chat("this one fails"))
        self.assertEqual(status, 500)
        self.assertIn("no finite logit", json.loads(data)["error"]["message"])
        self.assertEqual(http_.post(_chat("this one works"))[0], 200)
        self.idle(srv)

    def test_reporting(self) -> None:
        eng = _SlotEngine(delay=0.004)
        srv, http_ = self.serve(eng, n=3)
        p = json.loads(http_.get("/props")[1])
        self.assertEqual((p["total_slots"], p["default_generation_settings"]["n_ctx"]), (3, 4096))
        self.assertEqual(p["engine"]["agents"]["slots"], 3)
        th = threading.Thread(target=http_.post, args=(_chat("a long story"),))
        th.start()
        t0 = time.time()
        while not any(s["state"] == "decode" for s in json.loads(http_.get("/slots")[1])):
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.005)
        slots = json.loads(http_.get("/slots")[1])
        self.assertEqual(len(slots), 3)
        self.assertEqual(sum(s["is_processing"] for s in slots), 1)
        self.assertIn("llamacpp:requests_processing 1\n", http_.get("/metrics")[1].decode())
        th.join(30)
        self.idle(srv)

    def test_keep_warm_is_the_schedulers(self) -> None:
        """armed when the scheduler goes idle, stopped before its next GPU work; never from a request's thread"""
        eng = _SlotEngine()
        srv, http_ = self.serve(eng)
        def entries(n):
            t0 = time.time()
            while len(eng.warm) < n:
                self.assertLess(time.time() - t0, 5)
                time.sleep(0.005)
        entries(1)
        http_.post(_chat("one"))
        entries(3)
        http_.post(_chat("two"))
        entries(5)
        time.sleep(0.05)
        self.assertEqual([on for on, _ in eng.warm], [True, False, True, False, True])
        self.assertEqual({t for _, t in eng.warm}, {"mk-slots"})


if __name__ == "__main__":
    unittest.main()
