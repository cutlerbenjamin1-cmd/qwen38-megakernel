"""The thinking cap (server/mk_think.py, --think-cap) without a GPU: against an engine whose model is a function of the
sequence and whose cycles commit their first row, as the megakernel's do. A reply is cut at the same token whatever the
cycles hold, the text sent back next turn has the ids the engine holds, and a reply that never reaches its cap is the one
it is without."""
import json
import re
import threading
import types
import unittest

import test_mk_agents as agents
import test_mk_server as base
from server_modules import load as _load_mk_server

QWEN = (base.ROOT / "tests" / "templates" / "qwen38_original.jinja").read_text(encoding="utf-8")
CALL = "<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hostname\n</parameter>\n</function>\n</tool_call>"
SPECIAL = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
# (a toy of Qwen's pre-tokenizer: a run of punctuation takes the line ends behind it, line ends are one token)
TAGS = re.compile("(" + "|".join(map(re.escape, SPECIAL)) + ")")
PIECES = re.compile(r" ?\w+| ?[^\s\w]+\n*|\s*\n+|\s+(?!\S)|\s", re.S)


class Vocab:
    """token ids by their bytes; the tokenizer is PIECES"""

    EOG = 0

    def __init__(self):
        self.bytes, self.ids = [b"<|endoftext|>"], {b"<|endoftext|>": 0}

    def id(self, data):
        if data not in self.ids:
            self.ids[data] = len(self.bytes)
            self.bytes.append(data)
        return self.ids[data]

    def tokenize(self, text, special=True, add_special=False, most=None):
        return [self.id(p.encode()) for part in TAGS.split(text) for p in ([part] if part in SPECIAL else PIECES.findall(part))]

    def piece(self, tok):
        return self.bytes[tok]

    def text(self, toks):
        return b"".join(self.bytes[t] for t in toks).decode()


class Model:
    """the next token after a prompt and the reply so far: `think` (tokens) until the reply holds a </think>, then `answer`,
    then the end"""

    def __init__(self, voc, think, answer="Done: the answer."):
        self.voc = voc
        self.think = think if isinstance(think, list) else voc.tokenize(think)
        self.answer, self.close = voc.tokenize(answer), voc.id(b"</think>")

    def next(self, reply):
        if self.close not in reply:
            return self.think[len(reply)] if len(reply) < len(self.think) else self.voc.EOG
        n = len(reply) - reply.index(self.close) - 2  # (the tag, the blank line)
        return self.voc.id(b"\n\n") if n < 0 else self.answer[n] if n < len(self.answer) else self.voc.EOG


class CapEngine(base._ScriptEngine):
    """the engine's own sequence: a cycle emits sizes(k) tokens and commits one position; only what lies past it can go"""

    feeds, control_ids = True, {}

    def __init__(self, model, sizes=lambda k: 1):
        super().__init__([])
        self.model, self.voc, self.sizes = model, model.voc, sizes
        self.gen0, self.k, self.fed, self.kept = 0, 0, [], 0
        self.tokenize, self.piece = self.voc.tokenize, self.voc.piece

    def is_eog(self, tok):
        return tok == self.voc.EOG

    def _emit(self, n):
        out = []
        for _ in range(n):
            out.append(self.model.next(self.seq[self.gen0:]))
            self.seq.append(out[-1])
        return out

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        base._FakeEngine.prefill(self, toks, ck_at, cks)
        self.seq, self.k = self.seq[:self.dn_c], 0
        self.gen0 = len(self.seq)
        return self._emit(1)[0]

    def step(self):
        self.dn_c = len(self.seq)
        self.k += 1
        return self._emit(self.sizes(self.k))

    def truncate(self, n):
        assert self.dn_c <= n <= len(self.seq), f"truncate to {n}: committed {self.dn_c}, {len(self.seq)} tokens"
        self.seq = self.seq[:n]

    def feed(self, at, toks):
        self.truncate(at)
        self.seq += toks
        self.dn_c = len(self.seq)
        self.fed.append((at - self.gen0, list(toks)))
        return self._emit(1)[0]


class SlotCapEngine(agents._SlotEngine):
    """the slot API over the same model; the lengths of a slot's cycles depend on how many decode"""

    feeds, exact = True, False

    def __init__(self, model, sizes=lambda k: 1):
        super().__init__(ctx=8192, delay=0.0)
        self.model, self.voc, self.sizes, self.dn_c, self.k, self.fed = model, model.voc, sizes, {}, 0, []
        self.tokenize, self.piece = self.voc.tokenize, self.voc.piece

    def is_eog(self, tok):
        return tok == self.voc.EOG

    def _feed(self, slot, budget):
        self.seqs[slot] += self.pend[slot]
        self.pend[slot], self.plen[slot], self.dn_c[slot] = [], len(self.seqs[slot]), len(self.seqs[slot])
        self.first[slot] = self.model.next([])
        self.seqs[slot].append(self.first[slot])
        return 0

    def slot_feed(self, slot, at, toks):
        assert self.first[slot] is None and self.dn_c[slot] <= at <= len(self.seqs[slot])
        self.fed.append((at - self.plen[slot], list(toks)))
        self.seqs[slot] = self.seqs[slot][:at] + toks
        self.dn_c[slot] = len(self.seqs[slot])
        self.first[slot] = self.model.next(self.seqs[slot][self.plen[slot]:])
        self.seqs[slot].append(self.first[slot])

    def _step(self, slots):
        out = []
        self.k += 1
        for s in slots:
            if self.first[s] is not None:
                out.append([self.first[s]])
                self.first[s] = None
                continue
            self.dn_c[s] = len(self.seqs[s])
            toks = []
            for _ in range(self.sizes(self.k)):
                toks.append(self.model.next(self.seqs[s][self.plen[s]:]))
                self.seqs[s].append(toks[-1])
            out.append(toks)
        return out


def lines(n, words=9):
    """n thinking lines of words + 1 tokens each (the last ends in ".\\n")"""
    return "".join(" ".join(f"w{i}x{j}" for j in range(words)) + ".\n" for i in range(n))


class ThinkCapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def serve(self, eng, cap, ctx=8192, slots=0):
        mk = self.mk
        if slots:
            srv = agents._slot_server(mk, eng, n=slots, ctx=ctx)
        else:
            srv = base._chat_server(mk, eng, ctx)
        srv.template, srv.template_src = mk.make_template(QWEN), QWEN
        srv.think_cap = mk.parse_cap(cap)
        http_ = base._Http(mk, srv)
        self.addCleanup(http_.close)
        return srv, http_

    def ask(self, http_, **body):
        """(reasoning, content, tool calls, finish, completion tokens, reasoning tokens) of a chat request"""
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 4000, **body}
        if not body.get("stream"):
            status, data = http_.post(body)
            self.assertEqual(status, 200, data)
            o = json.loads(data)
            c, u = o["choices"][0], o["usage"]
            m = c["message"]
            return (m.get("reasoning_content"), m.get("content"), m.get("tool_calls"), c["finish_reason"],
                    u["completion_tokens"], u["completion_tokens_details"]["reasoning_tokens"])
        _, events = base._sse(http_.raw(base._request(body), until=b"0\r\n\r\n"))
        d = [c for e in events[:-1] for c in json.loads(e)["choices"]]
        return ("".join(c["delta"].get("reasoning_content") or "" for c in d),
                "".join(c["delta"].get("content") or "" for c in d), None, d[-1]["finish_reason"], None, None)

    def test_the_setting_is_read(self) -> None:
        p = self.mk.parse_cap
        self.assertEqual([p(v) for v in ("auto", " AUTO ", "off", "0", "16384", "16,384")], ["auto", "auto", None, None, 16384, 16384])
        for bad in ("", "-1", "1.5", "none", "16k", "\u00b2"):
            with self.assertRaises(ValueError, msg=bad):
                p(bad)

    def test_the_cap_of_a_request(self) -> None:
        f = lambda *a: self.mk.cap_for(*a)[0]  # noqa: E731
        self.assertEqual(f(None, 32768, True, 1000), None)  # (off: a request's budget too)
        self.assertEqual(f("auto", 32768, True), 28672)
        self.assertEqual(f("auto", 200000, True), 175000)  # (the request's own limit: no second ceiling)
        self.assertEqual(f("auto", 200000, False), 65536)
        self.assertEqual(f("auto", 50000, False), 43750)
        self.assertEqual(f("auto", 1023, True), None)
        self.assertEqual(f("auto", 32768, True, 2048), 2048)
        self.assertEqual(f("auto", 32768, True, 31999), 28672)
        self.assertEqual(f("auto", 500, True, 100), 100)
        self.assertEqual(f(16384, 32768, True), 16384)
        self.assertEqual(f(16384, 32768, True, 8000), 8000)
        self.assertEqual(f(16384, 32768, True, 20000), 16384)
        # (a number has the eighth under it, whichever comes first; not auto's ceiling for a request without a limit)
        self.assertEqual([f(16384, n, True) for n in (8192, 18724, 18725, 1024, 1023)], [7168, 16384, 16384, 896, 16384])
        self.assertEqual([f(100000, n, False) for n in (200000, 60000)], [100000, 52500])
        self.assertEqual(f(16384, 8192, True, 5000), 5000)

    def test_the_cut_is_the_same_token_at_each_place_of_a_cycle(self) -> None:
        """the first line end past the cap, wherever its cycle holds it; own sequence and slots"""
        voc = Vocab()
        model = Model(voc, lines(40))
        want, cuts = None, 0
        for slots in (0, 2):
            eng = (SlotCapEngine if slots else CapEngine)(model)
            srv, http_ = self.serve(eng, "95", slots=slots)
            for cuts, (first, size) in enumerate(((f, s) for f in range(1, 9) for s in (1, 5, 8)), 1):
                eng.k, eng.sizes = 0, lambda k, first=first, size=size: first if k == 1 else size
                eng.fed.clear()
                got = self.ask(http_)
                want = want or got
                self.assertEqual(got, want, (first, size, slots))
                # tokens 0 .. 98 stay (10 a line), the line end at 99 comes back joined with the line fed
                (at, fed), = eng.fed
                self.assertEqual((at, voc.text(fed)), (99, "." + "\n" + self.mk.THINK_LINE), (first, size, slots))
                self.assertEqual(srv.counters()["thinking_cut"], cuts)
        text = lines(10) + "\nOK, I should stop here and answer from what I've worked out.\n"
        reasoning, content, calls, finish, n, n_think = want
        self.assertEqual((reasoning.strip(), content, calls, finish), (text.strip(), "Done: the answer.", None, "stop"))
        fed = len(voc.tokenize("." + "\n" + self.mk.THINK_LINE))
        self.assertEqual(n, 99 + fed + len(model.answer) + 1)  # (the fed tokens are generated ones in the usage)
        self.assertEqual(n_think, 99 + fed - 1)  # (all but the blank line after the tag)

    def test_a_stream_gets_the_same_text(self) -> None:
        voc = Vocab()
        for slots in (0, 2):
            model = Model(voc, lines(40))
            _, http_ = self.serve((SlotCapEngine if slots else CapEngine)(model, lambda k: 4), "95", slots=slots)
            a, b = self.ask(http_), self.ask(http_, stream=True)
            self.assertEqual((a[0].strip(), a[1], a[3]), (b[0].strip(), b[1], b[3]))

    def test_a_reply_under_its_cap_is_the_one_without_a_cap(self) -> None:
        """ids, events and engine calls; one that closes its thinking at the cap, one that ends inside it, one that stops at
        max_tokens before the cap"""
        voc = Vocab()
        for think, extra in ((lines(9) + "</think>\n\n", {}), (lines(9), {}), (lines(40), {"max_tokens": 90}),
                             (lines(40), {"stop": ["w5x3"]})):
            got = []
            for cap in ("off", "95"):
                model = Model(voc, think)
                eng = CapEngine(model, lambda k: 5)
                srv, http_ = self.serve(eng, cap)
                got.append((self.ask(http_, **extra), self.ask(http_, stream=True, **extra), eng.seq, eng.calls))
                self.assertEqual((eng.fed, srv.counters()["thinking_cut"]), ([], 0))
            self.assertEqual(got[0], got[1])

    def test_auto_cuts_with_an_eighth_left(self) -> None:
        voc = Vocab()
        model = Model(voc, lines(400))
        # (1,400, then the next line's end; too short a limit: no cut)
        for limit, cut, setting in ((1600, 1409, "auto"), (1000, None, "auto"), (1600, 1409, "16384"), (1000, None, "16384")):
            eng = CapEngine(model, lambda k: 3)
            _, http_ = self.serve(eng, setting)
            got = self.ask(http_, max_tokens=limit)
            self.assertEqual([at for at, _ in eng.fed], [cut] if cut else [])
            self.assertEqual((got[1], got[3]), ("Done: the answer.", "stop") if cut else ("", "length"))

    def test_without_a_line_end_the_cut_waits_for_a_whole_character(self) -> None:
        """128 tokens past the cap; a character whose bytes are split across tokens is not cut inside, and its last token
        stays in place (alone it is no text to tokenize again)"""
        voc = Vocab()
        words = [voc.id(f" w{i}".encode()) for i in range(1000)]
        e = [voc.id(bytes([b])) for b in "\U0001f600".encode()]  # (four tokens, one byte each)
        for at, cut in ((None, 228), (228, 228), (227, 231), (226, 230), (225, 229), (224, 228)):
            think = words[:at] + e + words[at:] if at is not None else words
            eng = CapEngine(Model(voc, think))
            _, http_ = self.serve(eng, "100")
            for size in (1, 8):
                eng.sizes = lambda k, size=size: size
                eng.fed.clear()
                got = self.ask(http_)
                kept, fed = eng.fed[0]
                whole = kept if voc.piece(fed[0]) in SPECIAL or voc.text(fed) == self.mk.THINK_LINE else kept + 1
                self.assertEqual(whole, cut, (at, size))
                self.assertNotIn("\ufffd", got[0])
                self.assertEqual(got[1], "Done: the answer.")

    def test_no_room_no_cut(self) -> None:
        voc = Vocab()
        line = len(voc.tokenize("." + "\n" + self.mk.THINK_LINE))
        for room, cut in ((line + 1, True), (line, False)):  # (99 tokens stay, the line's, one more)
            eng = CapEngine(Model(voc, lines(40)), lambda k: 4)
            _, http_ = self.serve(eng, "95")
            got = self.ask(http_, max_tokens=99 + room)
            self.assertEqual((bool(eng.fed), got[3], got[4]), (cut, "length", 99 + room))

    def test_a_call_inside_the_cut_thought_is_not_returned(self) -> None:
        """the fed tag ends the thinking: a complete call before the cut stays thinking text, the one after it is the reply's"""
        voc = Vocab()
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}}]
        n = len(voc.tokenize(lines(9) + CALL))
        for slots in (0, 2):
            model = Model(voc, lines(9) + CALL + "\n" + lines(20), CALL)
            eng = (SlotCapEngine if slots else CapEngine)(model, lambda k: 6)
            _, http_ = self.serve(eng, str(n), slots=slots)
            reasoning, content, calls, finish, *_ = self.ask(http_, tools=tools)
            self.assertEqual((len(calls), finish, reasoning.count("<tool_call>")), (1, "tool_calls", 1))

    def test_a_stop_string_in_the_fed_text_ends_the_reply(self) -> None:
        voc = Vocab()
        for stop, reason in (("worked out", "stop"), ("the answer", "stop")):
            eng = CapEngine(Model(voc, lines(40)), lambda k: 4)
            _, http_ = self.serve(eng, "95")
            got = self.ask(http_, stop=[stop])
            self.assertEqual(got[3], reason)
            self.assertNotIn(stop, (got[0] or "") + (got[1] or ""))

    def test_the_reply_sent_back_matches_the_sequence_past_the_cut(self) -> None:
        voc = Vocab()
        model = Model(voc, lines(40))
        eng = CapEngine(model, lambda k: 4)
        srv, http_ = self.serve(eng, "95")
        first = [{"role": "user", "content": "go"}]
        r = self.ask(http_, messages=first)
        held = list(eng.seq)
        self.ask(http_, messages=[*first, {"role": "assistant", "content": r[1], "reasoning_content": r[0]},
                                  {"role": "user", "content": "more"}])
        upto = held.index(voc.EOG)
        self.assertEqual(eng.seq[:upto], held[:upto])
        self.assertIn("continued from there", srv.cache_note)

    def test_anthropic_budgets(self) -> None:
        voc = Vocab()
        for cap, budget, want in (("auto", 95, 99), ("off", 95, None), ("50", 95, 59)):
            eng = CapEngine(Model(voc, lines(40)), lambda k: 4)
            srv, http_ = self.serve(eng, cap)
            body = {"model": "m", "max_tokens": 2000, "messages": [{"role": "user", "content": "go"}],
                    "thinking": {"type": "enabled", "budget_tokens": budget}}
            raw = http_.raw(base._request(body).replace(b"/v1/chat/completions", b"/v1/messages"), timeout=5, until=b"}")
            self.assertIn(b" 200 ", raw.split(b"\r\n")[0])
            self.assertEqual([at for at, _ in eng.fed], [] if want is None else [want])
            self.assertEqual("thinking-budget" in srv.warned, want is None)
        for bad in ("many", True, 0, 1.5):
            with self.assertRaises(self.mk.BadRequest):
                self.mk.anthropic_to_chat({"messages": [], "max_tokens": 5, "thinking": {"type": "enabled", "budget_tokens": bad}}, [], True)

    def test_a_chat_request_cannot_set_the_budget(self) -> None:
        eng = CapEngine(Model(Vocab(), lines(40)), lambda k: 4)
        _, http_ = self.serve(eng, "off")
        self.ask(http_, thinking_budget="x")
        self.assertEqual(eng.fed, [])

    def test_a_failed_slot_feed_fails_its_request_only(self) -> None:
        voc = Vocab()
        eng = SlotCapEngine(Model(voc, lines(40)), lambda k: 2)
        real, failed = eng.slot_feed, []

        def feed(slot, at, toks):
            if not failed:
                failed.append(slot)
                raise RuntimeError("feed: out of memory (test)")
            real(slot, at, toks)
        eng.slot_feed = feed
        _, http_ = self.serve(eng, "95", slots=2)
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 4000}
        out = []
        th = [threading.Thread(target=lambda: out.append(http_.post(body))) for _ in range(2)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        self.assertEqual(sorted(s for s, _ in out), [200, 500])

    def test_an_engine_without_the_call_has_no_cap(self) -> None:
        srv = object.__new__(self.mk.Server)
        srv.eng = types.SimpleNamespace(feeds=False)
        srv.setup_think_cap(types.SimpleNamespace(think_cap="auto", lib="x/libqwen38mk.so"))
        self.assertIsNone(srv.think_cap)
        srv.eng.feeds = True
        for cap in ("auto", 16384, None):
            srv.setup_think_cap(types.SimpleNamespace(think_cap=cap, lib="x/libqwen38mk.so"))
            self.assertEqual(srv.think_cap, cap)


if __name__ == "__main__":
    unittest.main()
