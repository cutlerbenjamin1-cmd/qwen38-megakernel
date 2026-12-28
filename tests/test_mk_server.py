"""Tests of server/mk_server.py without a GPU: request parsing, prompt reuse and image handling against fake engines."""
import base64
import contextlib
import errno
import http.client
import io
import json
import os
import random
import re
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from server_modules import load as _load_mk_server

ROOT = Path(__file__).resolve().parent.parent


class MegakernelServerParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _feed_all(self, parser, chunks):
        out = []
        for c in chunks:
            out += parser.feed(c)
        out += parser.feed("", final=True)
        merged = {"reasoning": "", "content": ""}
        for kind, text in out:
            merged[kind] += text
        return merged

    def test_reasoning_and_content_are_split_across_chunk_boundaries(self) -> None:
        parser = self.mk.OutputParser(thinking=True, tools=[])
        text = "Think about it.\n</think>\n\nThe answer is 4."
        merged = self._feed_all(parser, [text[i:i + 3] for i in range(0, len(text), 3)])
        self.assertEqual(merged["reasoning"], "Think about it.\n")
        self.assertEqual(merged["content"], "The answer is 4.")

    def test_tool_call_markup_is_held_back_and_parsed(self) -> None:
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}}}}]
        parser = self.mk.OutputParser(thinking=False, tools=tools)
        text = ("Let me look.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hostname\n</parameter>\n"
                "<parameter=max_lines>\n10\n</parameter>\n</function>\n</tool_call>")
        merged = self._feed_all(parser, [text[i:i + 5] for i in range(0, len(text), 5)])
        self.assertEqual(merged["content"], "Let me look.")
        calls = self.mk.parse_tool_calls(parser.tc.text, tools)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "/etc/hostname", "max_lines": 10})

    def test_string_parameters_are_not_json_decoded(self) -> None:
        tools = [{"type": "function", "function": {"name": "run", "parameters": {
            "type": "object", "properties": {"cmd": {"type": "string"}}}}}]
        calls = self.mk.parse_tool_calls("<tool_call>\n<function=run>\n<parameter=cmd>\n123\n</parameter>\n</function>\n</tool_call>", tools)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"cmd": "123"})

    def test_assistant_tool_call_arguments_are_decoded_for_the_template(self) -> None:
        msgs = self.mk.normalize_messages([{"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]}])
        self.assertEqual(msgs[0]["content"], "")
        self.assertEqual(msgs[0]["tool_calls"][0]["function"]["arguments"], {"a": 1})

    def test_images_are_rejected(self) -> None:
        with self.assertRaises(self.mk.BadRequest):
            self.mk.normalize_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])

    def test_a_soft_switch_is_a_word_of_its_own(self) -> None:
        cases = {"please /think": True, "/think": True, "/no_think": False, "fix it\n/no_think \n": False,
                 "a\t/think": True, "hi /no_think <think></think>": False, "look at src/think": None,
                 "see a/no_think": None, "./think": None, "open http://x/think": None, "src/no_think ": None,
                 "/think.": None, "x</think>/no_think": None}
        for text, want in cases.items():
            self.assertIs(self.mk.soft_switch([{"role": "user", "content": text}]), want, text)
        self.assertIsNone(self.mk.soft_switch([{"role": "system", "content": "rules in docs/no_think"},
                                               {"role": "user", "content": "hi"}]))
        # (the rule as a pattern, on random endings)
        rule = re.compile(r"((?<!\S)/no_think|(?<!\S)/think|<think>\s*</think>)\s*$")
        rng = random.Random(3)
        bits = ["/no_think", "/think", "<think>", "</think>", " ", "\n", "\u00a0", "\u2028", "\x1c", "\x85", "x", "/", "<"]
        for _ in range(30_000):
            text = "".join(rng.choice(bits) for _ in range(rng.randint(0, 6)))
            m = rule.search(text)
            self.assertIs(self.mk.soft_switch([{"role": "user", "content": text}]), None if m is None else m[1] == "/think", repr(text))
        t0 = time.process_time()
        self.assertIsNone(self.mk.soft_switch([{"role": "user", "content": "some words of prose. " * 250_000}]))
        self.assertLess(time.process_time() - t0, 0.05)  # (5M characters: the pattern steps through each)


class _FakeEngine:
    """MKEngine's sequence / checkpoint semantics, without a GPU"""

    exact = False  # (an MK_EXACT engine never appends; see Server.load_prompt)

    def __init__(self):
        self.seq, self.dn_c, self.cks, self.calls = [], 0, [], []

    def sequence(self):
        return list(self.seq)

    def committed(self):
        return self.dn_c

    def checkpoints(self):
        return sorted(self.cks)

    def truncate(self, n):
        self.seq = self.seq[:n]

    def reset(self):
        self.seq, self.dn_c, self.cks = [], 0, []
        self.calls.append(("reset",))

    def rewind_to(self, pos):
        if pos not in self.cks:
            return False
        self.seq, self.dn_c = self.seq[:pos], pos
        self.cks = [c for c in self.cks if c <= pos]
        self.calls.append(("rewind", pos))
        return True

    def prefill(self, toks, ck_at=-1, cks=()):
        if not toks:  # (MKEngine::prefill's "empty prompt": a prefill feeds the token that produces the next one)
            raise RuntimeError("prefill: empty prompt")
        n0 = len(self.seq)
        self.seq += toks
        self.cks += [c for c in [*cks, ck_at] if n0 < c < len(self.seq)]
        self.dn_c = len(self.seq)
        self.calls.append(("prefill", n0, len(toks), ck_at, tuple(cks)))
        self.seq.append(7)  # the first generated token
        return 7

    @contextlib.contextmanager
    def cancel_when(self, gone):  # (Engine.cancel_when; _ChunkedEngine runs the real one)
        yield


class MegakernelPromptReuseTests(unittest.TestCase):
    IM = 1  # <|im_start|>

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _server(self, every=8):
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.im_start = _FakeEngine(), self.IM
        srv.args = mock.Mock(ck_every=every, ck_msgs=1)
        return srv

    def test_checkpoints_at_message_starts_the_generation_prompt_and_every_n_tokens(self) -> None:
        srv = self._server()
        toks = [self.IM, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, self.IM, 5, 5, self.IM, 9, 9]
        self.assertEqual(srv.load_prompt(toks), (7, 0))
        self.assertEqual(srv.eng.calls, [("reset",), ("prefill", 0, len(toks), 15, (8, 12, 15, 16))])

    def test_a_divergence_rewinds_to_the_last_checkpoint_before_it(self) -> None:
        srv = self._server()
        first = [self.IM, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, self.IM, 5, 5, self.IM, 9, 9]
        srv.load_prompt(first)
        srv.eng.dn_c = len(srv.eng.seq) + 5  # decoding went on
        second = first[:14] + [6, 6, self.IM, 9, 9]  # diverges at 14: checkpoints 8, 12 are before it
        self.assertEqual(srv.load_prompt(second), (7, 12))
        self.assertEqual(srv.eng.calls[-2:], [("rewind", 12), ("prefill", 12, len(second) - 12, 16, (16,))])

    def test_an_extension_of_the_sequence_is_appended_without_a_rewind(self) -> None:
        srv = self._server(every=0)
        first = [self.IM, 5, 5, self.IM, 9]
        srv.load_prompt(first)
        second = srv.eng.sequence() + [self.IM, 6, self.IM, 9]
        self.assertEqual(srv.load_prompt(second), (7, len(first) + 1))
        self.assertEqual(srv.eng.calls[-1], ("prefill", len(first) + 1, 4, len(second) - 2, (len(second) - 2,)))

    def test_no_checkpoint_before_the_divergence_means_a_full_prefill(self) -> None:
        srv = self._server(every=0)
        srv.load_prompt([self.IM, 5, 5, self.IM, 9])
        srv.eng.dn_c += 3
        self.assertEqual(srv.load_prompt([self.IM, 6, 6, self.IM, 9]), (7, 0))
        self.assertEqual(srv.eng.calls[-2][0], "reset")

    def test_the_same_prompt_again_feeds_from_a_checkpoint_before_its_end(self) -> None:
        """a client's retry: the engine holds the whole prompt, yet the reply's first token comes from a prefill of at
        least one token (the engine refuses an empty one), here from the generation prompt's checkpoint"""
        for every in (0, 8):
            srv = self._server(every=every)
            toks = [self.IM, 5, 5, 5, 5, 5, 5, 5, 5, 5, self.IM, 9, 9]
            srv.load_prompt(toks)
            self.assertEqual(srv.load_prompt(list(toks)), (7, 10), every)
            self.assertEqual(srv.eng.calls[-2:], [("rewind", 10), ("prefill", 10, 3, 10, ())], every)

    def test_an_exact_engine_resumes_at_a_checkpoint_instead_of_appending(self) -> None:
        """MK_EXACT (--exact-reuse): a follow-up that extends the sequence is not appended to the rows the decode kernels
        wrote (the reply); it resumes at the last checkpoint before them, or without one prefills from 0"""
        first = [self.IM, 5, 5, self.IM, 9]
        for im_start, ck in ((self.IM, 3), (None, 0)):  # (no <|im_start|>: no checkpoint at all)
            srv = self._server(every=0)
            srv.eng.exact, srv.im_start = True, im_start
            srv.load_prompt(first)
            second = srv.eng.sequence() + [self.IM, 6, self.IM, 9]  # (the reply kept: a plain engine appends here)
            self.assertEqual(srv.load_prompt(second), (7, ck), im_start)
            self.assertEqual(srv.eng.calls[-2], ("rewind", ck) if ck else ("reset",), im_start)
            self.assertEqual(srv.eng.calls[-1][1:3], (ck, len(second) - ck), im_start)


class _GridEngine(_FakeEngine):
    """an MK_EXACT engine: checkpoints on the 32-token grid only"""

    exact = True

    def prefill(self, toks, ck_at=-1, cks=()):
        n0 = len(self.seq)
        tok = super().prefill(toks, ck_at, cks)
        self.cks = [c for c in self.cks if c <= n0] + sorted({c // 32 * 32 for c in self.cks if c // 32 * 32 > n0})
        return tok


class LongTextQuestionTests(unittest.TestCase):
    """a long text and a question behind it in one message (Server.ck_positions: CK_TAILS, spread, left)"""

    IM = 1

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MK_CK_SLOTS", None)

    def _server(self, every=4096, slots=None):
        if slots is not None:
            os.environ["MK_CK_SLOTS"] = str(slots)
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.im_start = _GridEngine(), self.IM
        srv.args = mock.Mock(ck_every=every, ck_msgs=1, ck_pin=0)
        return srv

    def _prompt(self, text, question, before=()):
        """(the prompt, its generation prompt's position): question's tokens behind text tokens of a text"""
        toks = [*before, self.IM, 9, *[5] * (text - 2), *question]
        return toks + [self.IM, 9, 9], len(toks)

    def test_another_question_resumes_near_the_text_s_end_and_the_next_one_at_it(self) -> None:
        for every, text in ((4096, 11_520), (4096, 101_588), (2048, 135_001)):
            srv = self._server(every)
            first, gen = self._prompt(text, [6] * 60)
            self.assertEqual(srv.load_prompt(first, first_turn=True), (7, 0))
            second, gen2 = self._prompt(text, [8] * 70)
            self.assertEqual(srv.load_prompt(second, first_turn=True), (7, (gen - 256) // 32 * 32), (every, text))
            for q in (10, 11):  # (where the second one left the first one's text)
                self.assertEqual(srv.load_prompt(self._prompt(text, [q] * 65)[0], first_turn=True), (7, text // 32 * 32), (every, text))
            self.assertEqual(srv.load_prompt(self._prompt(text, [11] * 65)[0], first_turn=True)[1], (text + 65) // 32 * 32)

    def test_a_longer_question_resumes_at_the_far_point_or_where_the_multiples_alone_let_it(self) -> None:
        for text in range(100_000, 104_200, 700):
            for n in (300, 900, 1500, 4000):
                srv = self._server()
                srv.load_prompt(self._prompt(text, [6] * n)[0], first_turn=True)
                want = (text + n - 1024) // 32 * 32 if n < 1000 else text // 4096 * 4096
                self.assertEqual(srv.load_prompt(self._prompt(text, [8] * n)[0], first_turn=True)[1], want, (text, n))

    def test_the_points_fit_the_pool(self) -> None:
        sys_text = [self.IM, 3, *[4] * 9000]
        for slots, every in ((None, 4096), (8, 4096), (10, 4096), (12, 2048), (12, 4096), (16, 1536)):
            for text in (4600, 5000, 9000, 38_000, 101_600, 230_000):
                for before in ((), sys_text):
                    srv = self._server(every, slots)
                    toks, gen = self._prompt(text, [6] * 60, before)
                    cks = srv.ck_positions(toks, 0, gen, True)
                    at = (slots, every, text, len(before))
                    self.assertLessEqual(len(cks), slots or 8, at)  # (with the generation prompt's, a message start)
                    self.assertIn(gen, cks, at)
                    self.assertLessEqual({gen - 256, gen - 1024}, set(cks), at)
                    last = (gen - 1025) // every
                    self.assertLessEqual({k * every for k in (last, last - 1) if k > 0}, set(cks), at)

    def test_spread(self) -> None:
        spread = self.mk.spread
        self.assertEqual(spread(24, 6), [24, 23, 20, 15, 10, 5])
        self.assertEqual(spread(3, 6), [3, 2, 1])
        self.assertEqual((spread(0, 6), spread(24, 2), spread(24, 0), spread(24, -1)), ([], None, None, None))
        for last in range(1, 140):
            for most in range(5, 20):
                ks = spread(last, most)
                self.assertEqual(len(ks), min(last, most), (last, most))
                self.assertEqual(ks, sorted(set(ks), reverse=True))
                self.assertTrue(ks[-1] >= 1 and ks[0] == last and (last == 1 or ks[1] == last - 1), (last, most, ks))

    def test_other_prompts_get_the_multiples_and_the_message_starts(self) -> None:
        toks, gen = self._prompt(20_000, [6] * 60)
        multiples = [4096, 8192, 12288, 16384]
        self.assertEqual(self._server().ck_positions(toks, 0, gen), [*multiples, gen])  # (a later turn)
        self.assertEqual(self._server(slots=4).ck_positions(toks, 0, gen, True), [*multiples, gen])  # (too small a pool)
        self.assertEqual(self._server(every=0).ck_positions(toks, 0, gen, True), [gen])
        self.assertEqual(self._server(every=1024).ck_positions(toks, 0, gen, True), [*range(1024, len(toks) - 1, 1024), gen])
        self.assertEqual(self._server().ck_positions(toks, 16_384, gen, True), [gen])  # (little of the message is read)
        short, g = self._prompt(3000, [6] * 60, [self.IM, *[4] * 8999])
        self.assertEqual(self._server().ck_positions(short, 0, g, True), [4096, 8192, 9000, g])

    def test_a_text_without_messages_ends_at_its_last_token(self) -> None:
        srv = self._server()
        toks = [5] * 20_000
        self.assertIn(20_000 - 1 - 256, srv.ck_positions(toks, 0, -1, True))
        srv.im_start = None
        self.assertIn(20_000 - 1 - 256, srv.ck_positions(toks, 0, -1, True))

    def test_a_follow_up_turn_adds_no_point_where_it_leaves_the_reply(self) -> None:
        srv = self._server(every=0)
        first, gen = self._prompt(1000, [6] * 60)
        srv.load_prompt(first, first_turn=True)
        srv.eng.seq += [7] * 300  # (the reply)
        follow = srv.eng.sequence()[:-20] + [self.IM, 9, 6, self.IM, 9, 9]
        srv.load_prompt(follow)
        starts = [k for k, t in enumerate(follow) if t == self.IM and k > gen]
        self.assertEqual(srv.eng.calls[-1][1::3], (gen // 32 * 32, tuple(k for k in [gen, *starts] if k > gen // 32 * 32)))
        # an edit inside the first message leaves it before the cached reply: a point there, if it saves enough
        for cut, points in ((900, (900,)), (100, ())):
            srv.load_prompt(follow[:cut] + [8] * 50 + [self.IM, 9, 9])
            self.assertEqual([c for c in srv.eng.calls[-1][4] if c <= cut], list(points), cut)


class _FakeSamplingEngine:
    """records what Server.sampling passes to the engine"""

    def __init__(self):
        self.sampling = self.penalty = None

    def set_penalty(self, presence, frequency):
        self.penalty = (presence, frequency)

    def set_sampling(self, temp, top_p, top_k, min_p, seed):
        self.sampling = (temp, top_p, top_k, min_p, seed)


class MegakernelSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _top_k(self, body):
        """(the top_k the engine gets, the warnings given) for a sampled request with these fields"""
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.warned = _FakeSamplingEngine(), set()
        srv.sampling({"temperature": 0.7, "seed": 1, **body})
        return srv.eng.sampling[2], srv.warned

    def test_top_k_absent_is_the_default_without_a_warning(self) -> None:
        for body in ({}, {"top_k": None}):
            self.assertEqual(self._top_k(body), (self.mk.DEF_TOP_K, set()), body)

    def test_top_k_off_is_the_engine_maximum_without_a_warning(self) -> None:
        for body in ({"top_k": 0}, {"top_k": -1}):
            self.assertEqual(self._top_k(body), (self.mk.TOPK_MAX, set()), body)

    def test_top_k_in_range_is_kept(self) -> None:
        self.assertEqual(self._top_k({"top_k": 20}), (20, set()))
        self.assertEqual(self._top_k({"top_k": self.mk.TOPK_MAX}), (self.mk.TOPK_MAX, set()))

    def test_top_k_above_the_maximum_is_clamped_with_a_warning(self) -> None:
        self.assertEqual(self._top_k({"top_k": 64}), (self.mk.TOPK_MAX, {"top_k"}))

    def test_a_seed_absent_or_negative_is_a_random_one_per_request(self) -> None:
        def seed(body):
            srv = object.__new__(self.mk.Server)
            srv.eng, srv.warned = _FakeSamplingEngine(), set()
            srv.sampling({"temperature": 0.7, **body})
            return srv.eng.sampling[4]
        self.assertEqual([seed({"seed": s}) for s in (0, 7, 2 ** 40)], [0, 7, 2 ** 40])
        for body in ({}, {"seed": None}, {"seed": -1}, {"seed": -5}):
            seeds = {seed(body) for _ in range(4)}
            self.assertEqual(len(seeds), 4, body)  # (63 random bits each: a repeat is a fixed seed)
            self.assertTrue(all(0 <= s < 2 ** 63 for s in seeds), body)

    def test_a_seed_past_64_bits_is_the_value_the_engine_gets_on_the_console_too(self) -> None:
        # (ctypes passes a c_ulonglong modulo 2**64: the console line names that seed)
        import ctypes
        srv = object.__new__(self.mk.Server)
        for s in (2 ** 70 + 5, 2 ** 64, 2 ** 64 - 1, 12):
            *_, seed, _, desc = srv.sampling_params({"temperature": 0.7, "seed": s})
            v = ctypes.c_ulonglong(s).value
            self.assertEqual((seed, desc.split(" seed ")[1]), (v, str(v)), s)


class _FakeVisionEngine(_FakeEngine):
    """_FakeEngine with mk_prefill_img's images argument and a character tokenizer"""

    def tokenize(self, text, special=True, add_special=False, most=None):
        return [ord(c) for c in text]

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        self.calls.append(("images", tuple((p, nx, ny) for p, nx, ny, _ in images)))
        return super().prefill(toks, ck_at, cks)

    def keep_warm(self, on=True):
        self.calls.append(("warm",))
        return 120.0


class _FakeImage:
    def __init__(self, key, nx, ny):
        self.key, self.nx, self.ny, self.n = key, nx, ny, nx * ny
        self.encoded = 0
        self.encode_s = None  # (Vision.Image: seconds of its CPU encode, None until encoded)
        self.log = None

    def rows(self):
        self.encoded += 1
        if self.encode_s is None and self.log is not None:
            self.log.append(("encode", self.key))
        self.encode_s = 0.5
        return 0  # (an address)


class MegakernelVisionTests(unittest.TestCase):
    VS, VE, PAD, IM = 1001, 1002, 1003, 1

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _media(self, content):
        media = []
        msgs = self.mk.normalize_messages([{"role": "user", "content": content}], media)
        return msgs[0]["content"], media

    def test_image_parts_are_flattened_as_llama_server_does(self) -> None:
        url = {"url": "data:image/png;base64,iVBORw0KGgo="}
        img = {"type": "image_url", "image_url": url}
        m = self.mk.MEDIA_MARKER
        self.assertEqual(self._media([{"type": "text", "text": "a"}, img, {"type": "text", "text": "b"}])[0], f"a{m}b")
        self.assertEqual(self._media([img, {"type": "text", "text": "b"}])[0], f"{m}b")
        self.assertEqual(self._media([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, img])[0], f"a\nb{m}")
        text, media = self._media([img, img])
        self.assertEqual((text, len(media)), (m + m, 2))
        self.assertEqual(media[0][:4], bytes([0x89, 0x50, 0x4E, 0x47]))  # (the decoded data: URL)
        # a message without images is flattened the same way: its text parts joined by newlines, not run together
        self.assertEqual(self._media([{"type": "text", "text": "a"}])[0], "a")
        self.assertEqual(self._media([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])[0], "a\nb")
        self.assertEqual(self._media([{"type": "text", "text": ""}, {"text": "b"}, {"type": "text", "text": "c"}])[0],
                         "b\nc")
        self.assertEqual(self._media([])[0], "")

    def test_remote_image_urls_are_rejected(self) -> None:
        with self.assertRaises(self.mk.BadRequest):
            self._media([{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}])

    def _server(self, images):
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.im_start = _FakeVisionEngine(), self.IM
        srv.args = mock.Mock(ck_every=0, ck_msgs=1, ctx=4096)
        srv.vis_start, srv.vis_end, srv.img_pad = self.VS, self.VE, self.PAD
        srv.vision = mock.Mock()
        srv.vision.image.side_effect = lambda data, gone=None: images[data]
        return srv

    def test_each_image_becomes_its_rows_between_vision_start_and_end(self) -> None:
        im = _FakeImage("k", 3, 2)
        srv = self._server({b"png": im})
        m = self.mk.MEDIA_MARKER
        toks, images = srv.tokenize_prompt(f"ab{m}c", [b"png"])
        self.assertEqual(toks, [ord("a"), ord("b"), self.VS] + [self.PAD] * 6 + [self.VE, ord("c")])
        self.assertEqual(images, [(3, im)])

    def test_a_different_image_at_the_same_place_is_not_reused(self) -> None:
        """image B in image A's place has A's placeholder ids: the sequence is reused at most up to the image, where a
        checkpoint after the image (the same prompt again) or the append path (a prompt that extends the cached one)
        reuses past it for image A itself"""
        m = self.mk.MEDIA_MARKER
        for follow_up, ck_after in ((f"x{m}yz", True), (f"x{m}yzw", False)):
            for key, past in ((b"A", True), (b"B", False)):
                a, b = _FakeImage("a", 2, 2), _FakeImage("b", 2, 2)
                srv = self._server({b"A": a, b"B": b})
                toks, images = srv.tokenize_prompt(f"x{m}yz", [b"A"])
                srv.load_prompt(toks, images)
                self.assertEqual(srv.eng.calls[-2], ("images", ((2, 2, 2),)))
                pos = images[0][0]
                if ck_after:
                    srv.eng.cks.append(pos + a.n + 1)  # (past the image and its end token)
                toks2, images2 = srv.tokenize_prompt(follow_up, [key])
                self.assertEqual(toks2[:len(toks)], toks)  # (the placeholders are alike)
                _, reused = srv.load_prompt(toks2, images2)
                self.assertEqual(reused > pos, past, (follow_up, key, reused))
                self.assertEqual(b.encoded, 0 if past else 1, (follow_up, key))

    def test_the_same_image_is_reused_and_a_rewind_into_it_feeds_it_again(self) -> None:
        a = _FakeImage("a", 4, 4)
        srv = self._server({b"A": a})
        m = self.mk.MEDIA_MARKER
        toks, images = srv.tokenize_prompt(f"x{m}yz", [b"A"])
        srv.load_prompt(toks, images)
        srv.eng.cks.append(10)  # a checkpoint inside the image (positions 2 .. 17)
        srv.eng.dn_c = len(srv.eng.seq) + 3
        toks2, images2 = srv.tokenize_prompt(f"x{m}yw", [b"A"])
        _, reused = srv.load_prompt(toks2, images2)
        self.assertEqual(reused, 10)
        self.assertEqual(srv.eng.calls[-3:-1], [("rewind", 10), ("images", ((2, 4, 4),))])

    def test_a_stopped_prefill_s_images_are_known_to_the_next_request(self) -> None:
        """a client that left stopped the prefill: an MK_EXACT engine holds the prompt up to there, so the same prompt sent
        again resumes there (inside the second image, which is fed again) and another second image is not taken for it; an
        engine that kept nothing starts over"""
        m = self.mk.MEDIA_MARKER
        for exact, again, reused in ((True, b"B", 30), (True, b"C", 22), (False, b"B", 0)):
            images_by = {k: _FakeImage(k.decode().lower(), 4, 4) for k in (b"A", b"B", b"C")}
            srv = self._server(images_by)
            eng = srv.eng
            eng.exact, srv.live_gen = exact, 7
            toks, images = srv.tokenize_prompt(f"x{m}yz{m}w", [b"A", b"B"])
            self.assertEqual([p for p, _ in images], [2, 22])

            def stopped(toks, ck_at=-1, cks=(), images=()):
                if exact:  # (30 positions were done; the checkpoints on the way and the one there)
                    eng.seq, eng.dn_c, eng.cks = list(toks[:30]), 30, [22, 30]
                raise self.mk.PrefillCancelled("test")
            with mock.patch.object(eng, "prefill", stopped), self.assertRaises(self.mk.PrefillCancelled):
                srv.load_prompt(toks, images)
            self.assertEqual(srv.img_spans, [(2, 16, "a"), (22, 16, "b")] if exact else [])
            self.assertEqual(srv.live_gen, -1 if exact else 7)  # (no generation prompt in what is kept)
            toks2, images2 = srv.tokenize_prompt(f"x{m}yz{m}w", [b"A", again])
            self.assertEqual(srv.load_prompt(toks2, images2)[1], reused, (exact, again))
            fed = [c for c in eng.calls if c[0] == "images"][-1][1]
            self.assertEqual([i[0] for i in fed], [2, 22] if not exact else [22])

    def test_the_gpu_is_kept_warm_across_an_image_encode(self) -> None:
        """the engine stops its keep-warm load at the request's first GPU call; an image encoded on the CPU afterwards
        re-arms it first, so the GPU's clocks are up when the prefill launches (and only then: a cached image does not)"""
        a = _FakeImage("a", 2, 2)
        srv = self._server({b"A": a})
        a.log = srv.eng.calls
        m = self.mk.MEDIA_MARKER
        toks, images = srv.tokenize_prompt(f"x{m}yz", [b"A"])
        srv.load_prompt(toks, images)
        self.assertEqual([c[0] for c in srv.eng.calls], ["reset", "warm", "encode", "images", "prefill"])
        srv.eng.calls.clear()
        srv.eng.reset()  # (the image's rows are needed again; it is encoded already)
        srv.load_prompt(toks, images)
        self.assertEqual([c[0] for c in srv.eng.calls], ["reset", "reset", "images", "prefill"])


# === HTTP harness ===
# The HTTP handler end to end (make_handler on a local port) over a scripted engine: no GPU, no model.

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


class _ScriptEngine(_FakeEngine):
    """generates a fixed text: one token per piece (the first from the prefill, two per decode cycle), then an
    end-of-generation token (eog=False: filler pieces forever); delay: seconds per decode cycle; fail_at: the decode
    cycle that raises, as the engine does on an error"""

    EOG, FILL = 900000, 900001

    def __init__(self, pieces, eog=True, delay=0.0, fail_at=None):
        super().__init__()
        self.pieces, self.eog, self.delay, self.fail_at = [p.encode() for p in pieces], eog, delay, fail_at
        self.i = self.cycles = 0

    def tokenize(self, text, special=True, add_special=False, most=None):  # (one pass: most has nothing to stop)
        return [ord(c) for c in text]

    def set_penalty(self, *a):
        pass

    def set_sampling(self, *a):
        pass

    def keep_warm(self, on=True):
        return 0.0

    def _next(self):
        self.i += 1
        if self.i <= len(self.pieces):
            return 1000 + self.i - 1
        return self.EOG if self.eog else self.FILL

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        super().prefill(toks, ck_at, cks)
        self.i = 0  # (each request replays the script)
        return self._next()

    def step(self):
        self.cycles += 1
        if self.cycles == self.fail_at:
            raise RuntimeError("decode: no finite logit (test)")
        time.sleep(self.delay)
        return [self._next(), self._next()]

    def is_eog(self, tok):
        return tok == self.EOG

    def piece(self, tok):
        return b" x" if tok == self.FILL else self.pieces[tok - 1000]


def _chat_server(mk, eng, ctx=4096):
    srv = object.__new__(mk.Server)
    srv.eng, srv.im_start, srv.vision = eng, None, None
    srv.template = mk.make_template(TEMPLATE)
    srv.args = types.SimpleNamespace(ctx=ctx, ck_every=0, ck_msgs=0, model="test.gguf", lib="libqwen38mk.so", kv="q8",
                                     draft=4, mtp=None, draft_vocab=None, mmproj=None)
    srv.lock, srv.warned, srv.model_id = mk.FifoLock(), set(), "test"
    return srv


class _Http:
    """make_handler(srv) on 127.0.0.1:<free port>"""

    def __init__(self, mk, srv):
        self.httpd = mk.HTTPServer(("127.0.0.1", 0), mk.make_handler(srv))  # (the server's class: lingering close)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body, timeout=20):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def raw(self, data, timeout=3.0, until=None):
        """sends raw bytes; returns what comes back until the server closes, `until` ends the data, or the timeout"""
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as s:
            s.sendall(data)
            out = b""
            try:
                while not (until and out.endswith(until)):
                    b = s.recv(65536)
                    if not b:
                        break
                    out += b
            except (socket.timeout, ConnectionResetError):  # (a reset after the answer: an unread request body)
                pass
            return out


def _request(body, headers=None):
    data = json.dumps(body).encode()
    h = {"Content-Type": "application/json", "Content-Length": str(len(data)), **(headers or {})}
    return (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + b"".join(f"{k}: {v}\r\n".encode() for k, v in h.items())
            + b"\r\n" + data)


def _sse(raw):
    """the data: payloads of a chunked SSE response, decoded strictly (a status line inside the body fails here)"""
    head, _, body = raw.partition(b"\r\n\r\n")
    events, pos = [], 0
    while True:
        eol = body.index(b"\r\n", pos)
        n = int(body[pos:eol], 16)
        if n == 0:
            return head, events
        chunk = body[eol + 2:eol + 2 + n]
        assert body[eol + 2 + n:eol + 4 + n] == b"\r\n"
        events += [ln[6:] for ln in chunk.split(b"\n") if ln.startswith(b"data: ")]
        pos = eol + 4 + n


class _HttpCase(unittest.TestCase):
    VERBOSE = False  # the server's -v (the host cache's bookkeeping lines, which some classes check)

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()
        cls.mk.VERBOSE = cls.VERBOSE

    def serve(self, eng, ctx=4096):
        srv = _chat_server(self.mk, eng, ctx)
        http_ = _Http(self.mk, srv)
        self.addCleanup(http_.close)
        return srv, http_


# === api: tool calls cut by max_tokens ===
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}]
CALL = "<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hostname\n</parameter>\n</function>\n</tool_call>"


class ToolCallCutTests(_HttpCase):
    """a tool call counts only with its closing tags: one cut by max_tokens is text and the reply ends with 'length' (a
    stream started it as it was generated: its arguments never become valid JSON)"""

    def test_only_a_closed_call_is_parsed(self) -> None:
        self.assertEqual(len(self.mk.parse_tool_calls(CALL, TOOLS)), 1)
        for n in range(len(CALL)):
            self.assertEqual(self.mk.parse_tool_calls(CALL[:n], TOOLS), [], CALL[:n])
            self.assertEqual(self.mk.unparsed_tool_call(CALL[:n]), CALL[CALL.find("<tool_call>"):n] if n >= 11 else "")
        self.assertEqual(self.mk.unparsed_tool_call(CALL + "\n" + CALL[:30]), CALL[:30])

    PIECES = (lambda t: [t[i:i + 3] for i in range(0, len(t), 3)])("Let me look.\n\n" + CALL)

    def _reply(self, max_tokens, stream):
        pieces = self.PIECES
        _, http_ = self.serve(_ScriptEngine(pieces))
        body = {"messages": [{"role": "user", "content": "hostname?"}], "tools": TOOLS, "max_tokens": max_tokens,
                "stream": stream}
        if not stream:
            status, data = http_.post(body)
            self.assertEqual(status, 200)
            o = json.loads(data)
            c = o["choices"][0]
            return pieces, c["finish_reason"], c["message"].get("content"), c["message"].get("tool_calls") or []
        _, events = _sse(http_.raw(_request(body), until=b"0\r\n\r\n"))
        self.assertEqual(events[-1], b"[DONE]")
        deltas = [c for e in events[:-1] for c in json.loads(e)["choices"]]
        content = "".join(d["delta"].get("content") or "" for d in deltas)
        calls = {}  # (accumulated by index, as the SDKs do)
        for tc in [tc for d in deltas for tc in d["delta"].get("tool_calls") or []]:
            c = calls.setdefault(tc["index"], {"id": tc.get("id"), "function": {"name": "", "arguments": ""}})
            for k in ("name", "arguments"):
                c["function"][k] += tc["function"].get(k) or ""
        calls = [calls[i] for i in sorted(calls)]
        return pieces, [d["finish_reason"] for d in deltas if d["finish_reason"]][-1], content, calls

    def test_a_complete_call_is_a_tool_call(self) -> None:
        for stream in (False, True):
            _, finish, content, calls = self._reply(500, stream)
            self.assertEqual((finish, content, len(calls)), ("tool_calls", "Let me look.", 1), stream)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "/etc/hostname"})

    def test_a_call_cut_by_max_tokens_is_text_and_length(self) -> None:
        n = len(self.PIECES)
        for cut in (1, 2, 4, 12):  # inside </tool_call>, </function>, the parameter
            for stream in (False, True):
                pieces, finish, content, calls = self._reply(n - cut, stream)
                if not stream:
                    self.assertEqual((finish, calls), ("length", []), cut)
                    self.assertEqual(content, "".join(pieces[:n - cut]), cut)  # (all of the generated text)
                    continue
                self.assertEqual((finish, content, len(calls)), ("length", "Let me look.", 1), cut)
                self.assertEqual(calls[0]["function"]["name"], "read_file")
                with self.assertRaises(ValueError):  # (never valid JSON: a client cannot run it)
                    json.loads(calls[0]["function"]["arguments"])

    def test_complete_calls_with_a_started_call_left_incomplete_are_length(self) -> None:
        """complete calls and a call that was started (its function name written) and never completed, however the reply
        ended (the end of generation inside it, a stop string, a new <tool_call> before its closing tags): length, so a
        client that runs the complete calls sees the reply is cut (Anthropic max_tokens, Responses incomplete); a
        broken call without complete ones, a <tool_call> that names no function, or a call parallel_tool_calls false
        drops anyway keep their finish"""
        stopped = CALL.replace("/etc/hostname", "/etc/STOPHERE")
        cases = [(CALL + "\n" + CALL[:40], {}, "length", 1),  # (the end of generation inside its first parameter)
                 (CALL[:CALL.index("</function>")] + CALL, {}, "length", 1),  # (a new call before the closing tags)
                 (CALL + "\n" + stopped, {"stop": ["STOPHERE"]}, "length", 1),
                 (CALL + "\n" + CALL[:40], {"parallel_tool_calls": False}, "tool_calls", 1),
                 (CALL + "\n<tool_call>\n", {}, "tool_calls", 1),
                 (CALL + "\n" + CALL, {}, "tool_calls", 2),
                 ("Let me look.\n\n" + CALL[:40], {}, "stop", 0)]
        for text, extra, want, n_calls in cases:
            pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
            _, http_ = self.serve(_ScriptEngine(pieces))
            body = {"messages": [{"role": "user", "content": "hostname?"}], "tools": TOOLS, "max_tokens": 500, **extra}
            status, data = http_.post(body)
            c = json.loads(data)["choices"][0]
            self.assertEqual((c["finish_reason"], len(c["message"].get("tool_calls") or [])), (want, n_calls), text)
            _, events = _sse(http_.raw(_request({**body, "stream": True}), until=b"0\r\n\r\n"))
            finish = [ch["finish_reason"] for e in events[:-1] for ch in json.loads(e)["choices"] if ch["finish_reason"]]
            self.assertEqual(finish, [want], text)
            # Anthropic: the length path's max_tokens
            anth = {"model": "m", "max_tokens": 500, "messages": body["messages"],
                    "tools": [{"name": "read_file", "input_schema": TOOLS[0]["function"]["parameters"]}],
                    **({"stop_sequences": extra["stop"]} if "stop" in extra else {}),
                    **({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}} if extra.get("parallel_tool_calls")
                       is False else {})}
            reason = {"length": "max_tokens", "tool_calls": "tool_use", "stop": "end_turn"}[want]
            c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
            c.request("POST", "/v1/messages", json.dumps(anth), {"Content-Type": "application/json"})
            self.assertEqual(json.loads(c.getresponse().read())["stop_reason"], reason, text)
            c.close()
            raw = http_.raw(_request({**anth, "stream": True}).replace(b"/v1/chat/completions", b"/v1/messages"),
                            until=b"0\r\n\r\n")
            self.assertEqual([d["delta"]["stop_reason"] for n, d in _sse_events(raw)[1] if n == "message_delta"], [reason],
                             text)


# === srv: image ownership, MK_MAX_IMAGES ===
class _FakeVisionLib:
    """libqwen38vision's C API over Python objects; using a freed image is recorded (the real library crashes)"""

    def __init__(self):
        self.live, self.freed, self.misuse, self.next = {}, [], [], 1

    def mkv_image_load(self, ctx, data, n):
        if data.startswith(b"bad"):
            return None
        h, self.next = self.next, self.next + 1
        self.live[h] = data
        return h

    def mkv_last_error(self):
        return b"cannot decode the image"

    def mkv_image_grid(self, h, nx, ny):
        nx._obj.value, ny._obj.value = 2, 2
        return 4

    def mkv_image_encode(self, ctx, h):
        if h not in self.live:
            self.misuse.append(("encode", h))
            return -1
        return 0

    def mkv_image_encode_ms(self, h):
        return 1.0

    def mkv_image_rows(self, h):
        if h not in self.live:
            self.misuse.append(("rows", h))
        return 4096 + 16 * (h or 0)

    def mkv_image_free(self, h):
        self.freed.append(self.live.pop(h))


class ImagePinTests(_HttpCase):
    """a request owns every image it references until it is done; at most MK_MAX_IMAGES images per request"""

    def serve_vision(self, cache=8):
        eng = _ScriptEngine(["ok"])
        srv, http_ = self.serve(eng)
        lib = _FakeVisionLib()
        v = object.__new__(self.mk.Vision)
        v.L, v.ctx, v.cache, v.cache_max = lib, 1, {}, cache
        srv.vision, srv.vis_start, srv.vis_end, srv.img_pad = v, 1001, 1002, 1003
        self.srv = srv
        return v, lib, http_

    def _images(self, datas):
        parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(d).decode()}}
                 for d in datas]
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "what?"}] + parts}], "max_tokens": 4}

    def test_more_images_than_the_cache_in_one_request(self) -> None:
        v, lib, http_ = self.serve_vision(cache=8)
        datas = [b"img%d" % i for i in range(9)]
        status, data = http_.post(self._images(datas))
        self.assertEqual((status, lib.misuse, lib.freed), (200, [], [b"img0"]), data[:300])  # (freed after the request)
        self.assertEqual(len(v.cache), 8)
        self.assertTrue(all(im.pins == 0 for im in v.cache.values()))
        status, _ = http_.post(self._images(datas))  # again: 8 cached, the first decoded again
        self.assertEqual((status, lib.misuse, len(v.cache)), (200, [], 8))

    def test_the_same_image_twice_in_a_request(self) -> None:
        v, lib, http_ = self.serve_vision(cache=1)
        status, _ = http_.post(self._images([b"a", b"b", b"a"]))
        self.assertEqual((status, lib.misuse, lib.freed, list(v.cache)), (200, [], [b"b"], list(v.cache)))
        self.assertEqual(len(v.cache), 1)

    def test_a_repeated_image_counts_as_one_encode(self) -> None:
        # (its time counted once for each place it has in the prompt came to more than the whole prefill took, and the
        # prompt line read "prefilled in 0.00 s")
        v, lib, http_ = self.serve_vision()
        lib.mkv_image_encode = lambda ctx, h: time.sleep(0.05) or 0
        lib.mkv_image_encode_ms = lambda h: 50.0
        prefill = self.srv.eng.prefill
        self.srv.eng.prefill = lambda *a, **kw: (time.sleep(0.05), prefill(*a, **kw))[1]
        err, notes = io.StringIO(), []
        con = self.mk.Console()
        con.event = lambda kind, rid, **kw: notes.append(kw["note"]) if kind == "encode" else None
        with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", con):
            self.assertEqual(http_.post(self._images([b"a", b"b"] + [b"a"] * 6))[0], 200)
        line = next(ln for ln in err.getvalue().splitlines() if " prompt: " in ln)
        self.assertIn("| images: 8 (2x2 tok grids), 2 encoded on the CPU in 0.10 s", line)
        self.assertGreaterEqual(float(re.search(r"prefilled in ([\d.]+) s", line)[1]), 0.05, line)
        self.assertEqual([n.split(" on ")[0] for n in notes], ["encoding image 1 / 2", "encoding image 2 / 2"])

    def test_a_failed_request_releases_its_images(self) -> None:
        v, lib, http_ = self.serve_vision(cache=2)
        status, data = http_.post(self._images([b"a", b"b", b"c", b"bad"]))
        self.assertEqual(status, 400)
        self.assertIn(b"cannot decode the image", data)
        self.assertEqual((len(v.cache), lib.freed, lib.misuse), (2, [b"a"], []))
        self.assertTrue(all(im.pins == 0 for im in v.cache.values()))

    def test_a_client_that_leaves_gets_no_more_images_decoded(self) -> None:
        v, lib, http_ = self.serve_vision()
        self.assertEqual(http_.post(self._images([b"seen"]))[0], 200)  # (in the cache now: no decode)
        loaded, load, calls = [], lib.mkv_image_load, len(self.srv.eng.calls)
        lib.mkv_image_load = lambda ctx, data, n: loaded.append(data) or load(ctx, data, n)
        asked = []

        def gone():  # (the client leaves once two images are decoded)
            asked.append(len(loaded))
            return len(loaded) == 2
        with self.assertRaises(self.mk.ClientGone):
            self.srv.generate(self._images([b"a", b"seen", b"b", b"c", b"d"]), lambda kind, text: True, gone)
        self.assertEqual((loaded, asked), ([b"a", b"b"], [0, 1, 2]))  # (asked before each decode, not for the cached)
        self.assertEqual((lib.misuse, sorted(im.pins for im in v.cache.values())), ([], [0, 0, 0]))  # (all released)
        self.assertEqual(self.srv.eng.calls[calls:], [])  # (no prefill)
        self.assertEqual(http_.post(self._images([b"a", b"seen", b"b", b"c", b"d"]))[0], 200)  # (a client that stays)
        self.assertEqual(loaded, [b"a", b"b", b"c", b"d"])

    def test_too_many_images_is_a_400(self) -> None:
        v, lib, http_ = self.serve_vision()
        with mock.patch.object(self.mk, "MAX_IMAGES", 4):
            status, data = http_.post(self._images([b"i%d" % i for i in range(5)]))
            self.assertEqual(status, 400)
            self.assertIn(b"MK_MAX_IMAGES", data)
            self.assertEqual(lib.live, {})  # (refused before decoding any)
            self.assertEqual(http_.post(self._images([b"i%d" % i for i in range(4)]))[0], 200)


# === srv: engine errors in a stream ===
class StreamErrorTests(_HttpCase):
    """an engine error after the stream started is an SSE error event and [DONE], not a second status line"""

    def test_an_error_mid_stream_is_an_event(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["a"] * 40, fail_at=3))
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 30, "stream": True}
        raw = http_.raw(_request(body), until=b"0\r\n\r\n")
        self.assertEqual(raw.count(b"HTTP/1.1 "), 1, raw[-400:])
        head, events = _sse(raw)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(events[-1], b"[DONE]")
        err = json.loads(events[-2])["error"]
        self.assertEqual((err["type"], err["code"]), ("server_error", 500))
        self.assertIn("no finite logit", err["message"])
        self.assertTrue(any(json.loads(e)["choices"][0]["delta"].get("content") for e in events[1:-2]))  # (text first)
        srv.eng.fail_at = None
        self.assertEqual(http_.post({**body, "stream": False})[0], 200)  # (keeps serving)

    def test_an_error_before_the_stream_starts_is_a_status(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["a"] * 40, fail_at=1))
        status, data = http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 30})
        self.assertEqual((status, json.loads(data)["error"]["type"]), (500, "server_error"))


class RenderOnceTests(_HttpCase):
    """a request's prompt is rendered once, streamed or not, on every generation route, and a template error in a
    streamed request is still a 400 status before the stream starts"""

    HI = [{"role": "user", "content": "hi"}]
    ROUTES = (("/v1/chat/completions", {"messages": HI, "max_tokens": 4}),
              ("/v1/messages", {"messages": HI, "max_tokens": 4}),
              ("/v1/responses", {"input": "hi", "max_output_tokens": 4}))

    def _post(self, http_, path, body):
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, r.getheader("Content-Type"), r.read()
        c.close()
        return out

    def test_one_render_per_request(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        renders, render = [], srv.render
        srv.render = lambda body: renders.append(1) or render(body)
        for path, body in self.ROUTES:
            for stream in (False, True):
                renders.clear()
                status, ctype, data = self._post(http_, path, {**body, "stream": stream})
                self.assertEqual(status, 200, (path, stream, data[:200]))
                self.assertEqual(len(renders), 1, (path, stream))

    def test_a_template_error_in_a_stream_is_a_400(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        srv.template = self.mk.make_template(
            TEMPLATE + "{% if messages[-1].content == 'boom' %}{{ raise_exception('the template refuses boom') }}{% endif %}")
        boom = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "boom"}]},
                "/v1/messages": {"messages": [{"role": "user", "content": "boom"}]}, "/v1/responses": {"input": "boom"}}
        for path, body in self.ROUTES:
            status, ctype, data = self._post(http_, path, {**body, **boom[path], "stream": True})
            self.assertEqual((status, ctype), (400, "application/json"), (path, data[:200]))
            self.assertIn("the template refuses boom", json.loads(data)["error"]["message"], path)
            self.assertEqual(self._post(http_, path, {**body, "stream": True})[0], 200, path)  # (keeps serving)


# === srv: client disconnects ===
class DisconnectTests(_HttpCase):
    """a client that closes its connection stops the generation at the next engine cycle"""

    def _abandon(self, eng, body, ctx=1024):
        srv, http_ = self.serve(eng, ctx)
        s = socket.create_connection(("127.0.0.1", http_.port))
        s.sendall(_request(body))
        t0 = time.time()
        while eng.cycles < 5 and time.time() - t0 < 5:
            time.sleep(0.01)
        s.close()
        time.sleep(0.3)
        c1 = eng.cycles
        time.sleep(0.3)
        self.assertEqual(eng.cycles, c1, "still generating after the client left")
        t = time.time()
        status, _ = http_.post({"messages": [{"role": "user", "content": "next"}], "max_tokens": 4})
        self.assertEqual(status, 200)  # (the engine is free again)
        self.assertLess(time.time() - t, 2.0)

    def test_non_streaming(self) -> None:
        self._abandon(_ScriptEngine(["a"], eog=False, delay=0.01),
                      {"messages": [{"role": "user", "content": "long"}], "max_tokens": 100000})

    def test_streaming_while_a_tool_call_is_held_back(self) -> None:
        self._abandon(_ScriptEngine(["<tool_call>\n<function=read_file>\n<parameter=path>\n"], eog=False, delay=0.01),
                      {"messages": [{"role": "user", "content": "long"}], "tools": TOOLS, "max_tokens": 100000,
                       "stream": True})


# === srv: request body limits ===
class BodyLimitTests(_HttpCase):
    """Content-Length: required, numeric, at most MK_MAX_BODY_MB; a refused body is not read and the connection closes"""

    HEAD = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"

    def _status(self, raw):
        line = raw.split(b"\r\n", 1)[0]
        return int(line.split()[1]) if line.startswith(b"HTTP/1.1 ") else None

    def test_bad_lengths(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        body = b'{"messages": [{"role": "user", "content": "hi"}]}'
        for cl, want in ((b"abc", 400), (b"-5", 400), (b"1e3", 400), (b" 12x", 400), (b"99999999999999999999999", 413)):
            raw = http_.raw(self.HEAD + b"Content-Length: " + cl + b"\r\n\r\n" + body)
            self.assertEqual(self._status(raw), want, (cl, raw[:200]))
            self.assertIn(b"Connection: close", raw)
        raw = http_.raw(self.HEAD + b"\r\n" + body)  # no Content-Length
        self.assertEqual(self._status(raw), 411, raw[:200])
        raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\n\r\n" % (len(body), body), until=b"}")
        self.assertEqual(self._status(raw), 200, raw[:200])  # (chunked bodies: tests/test_server_api.py)
        raw = http_.raw(self.HEAD + b"Content-Length: 5\r\nContent-Length: 6\r\n\r\n" + body)
        self.assertEqual(self._status(raw), 400, raw[:200])
        self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})[0], 200)

    def test_an_oversized_body_is_refused_unread(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        with mock.patch.object(self.mk, "MAX_BODY_MB", 1):
            t = time.time()
            raw = http_.raw(self.HEAD + b"Content-Length: %d\r\n\r\n" % (2 << 20))  # (the body never comes)
            self.assertEqual(self._status(raw), 413, raw[:200])
            self.assertIn(b"MK_MAX_BODY_MB", raw)
            self.assertLess(time.time() - t, 2.0)
            raw = http_.raw(self.HEAD + b"Content-Length: %d\r\nExpect: 100-continue\r\n\r\n" % (2 << 20))
            self.assertEqual(self._status(raw), 413, raw[:200])  # (no 100 Continue first)
            body = json.dumps({"messages": [{"role": "user", "content": "x" * 1000}], "max_tokens": 2}).encode()
            raw = http_.raw(self.HEAD + b"Content-Length: %d\r\n\r\n" % len(body) + body, until=b"}")
            self.assertEqual(self._status(raw), 200, raw[:200])


# === srv: disconnect during a long prefill ===
class _ChunkedEngine(_ScriptEngine):
    """_ScriptEngine whose prefill takes n_chunks chunks of chunk_s seconds and, as the engine does, stops between two
    of them once mk_cancel(h, 1) was called (the real Engine.cancel_when over a fake library): nothing of the prefill is
    kept and PrefillCancelled is raised"""

    def __init__(self, mk, pieces, n_chunks=20, chunk_s=0.1, **kw):
        super().__init__(pieces, **kw)
        self.mk, self.n_chunks, self.chunk_s = mk, n_chunks, chunk_s
        self.flag, self.chunks_run, self.cancelled = 0, 0, 0
        self._cancel, self.h = True, None
        self.L = types.SimpleNamespace(mk_cancel=self._mk_cancel)

    def _mk_cancel(self, h, on):
        self.flag = on
        return 0

    def cancel_when(self, gone, every=0.05):
        return self.mk.Engine.cancel_when(self, gone, every)

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        for c in range(self.n_chunks):
            if c and self.flag:
                self.cancelled += 1
                self.calls.append(("cancelled", len(self.seq), c))
                raise self.mk.PrefillCancelled("test")
            time.sleep(self.chunk_s)
            self.chunks_run += 1
        return super().prefill(toks, ck_at, cks, images)


class PrefillDisconnectTests(_HttpCase):
    """a client that leaves during a long prefill stops it at the next chunk; nothing of it is kept"""

    def _abandon(self, stream):
        eng = _ChunkedEngine(self.mk, ["a", "b"])
        srv, http_ = self.serve(eng)
        body = {"messages": [{"role": "user", "content": "long prompt"}], "max_tokens": 8, "stream": stream}
        s = socket.create_connection(("127.0.0.1", http_.port))
        s.sendall(_request(body))
        time.sleep(0.35)  # (3-4 chunks of 20 in)
        s.close()
        t0 = time.time()
        while not eng.cancelled and time.time() - t0 < 3:
            time.sleep(0.01)
        self.assertEqual(eng.cancelled, 1, "the prefill ran on after the client left")
        self.assertLess(time.time() - t0, 0.5)  # (watcher 50 ms + the chunk in progress)
        self.assertLess(eng.chunks_run, 10)
        self.assertEqual(eng.sequence(), [])  # (nothing of it kept)
        eng.n_chunks = 1
        t = time.time()
        status, data = http_.post({**body, "stream": False})
        self.assertEqual(status, 200, data[:300])
        self.assertLess(time.time() - t, 1.0)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "ab")
        prefills = [c for c in eng.calls if c[0] == "prefill"]
        self.assertEqual(prefills[-1][1], 0)  # (the next prompt from position 0: no reuse of the abandoned one)
        self.assertEqual(eng.flag, 0)  # (cleared after the call)

    def test_non_streaming(self) -> None:
        self._abandon(False)

    def test_streaming(self) -> None:
        self._abandon(True)

    def test_a_client_that_stays_is_not_cancelled(self) -> None:
        eng = _ChunkedEngine(self.mk, ["a", "b"], n_chunks=6, chunk_s=0.05)
        srv, http_ = self.serve(eng)
        status, data = http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        self.assertEqual((status, eng.cancelled, eng.chunks_run, eng.flag), (200, 0, 6, 0), data[:300])


# === srv: a 4xx while the client is still uploading ===
class LingerTests(_HttpCase):
    """after an early 4xx the server half-closes and drains the rest of the upload (bounded) instead of closing with
    unread data, which resets the connection: the client, sending its whole body first as http.client does, then reads
    the answer"""

    HEAD = BodyLimitTests.HEAD

    def _upload(self, http_, declared, send, rate=None):
        """declares `declared` bytes, sends `send` of them (MiB/s rate or as fast as possible), then reads the answer;
        returns (status line or None, error)"""
        with socket.create_connection(("127.0.0.1", http_.port), timeout=10) as s:
            s.sendall(self.HEAD + b"Content-Length: %d\r\n\r\n" % declared)
            time.sleep(0.2)  # (the 4xx is out before the body starts)
            chunk, t0 = b"x" * (1 << 20), time.time()
            try:
                for i in range(send >> 20):
                    s.sendall(chunk)
                    if rate:
                        time.sleep(max(0.0, t0 + (i + 1) / rate - time.time()))
                s.shutdown(socket.SHUT_WR)
                raw = b""
                while True:
                    b = s.recv(65536)
                    if not b:
                        break
                    raw += b
            except OSError as e:  # (a reset: the answer is lost)
                return None, repr(e)
            return raw.split(b"\r\n", 1)[0], None

    def test_the_413_survives_the_upload(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        with mock.patch.object(self.mk, "MAX_BODY_MB", 1):
            line, err = self._upload(http_, 64 << 20, 64 << 20)
            self.assertEqual(((line or b"")[:12], err), (b"HTTP/1.1 413", None))
            line, err = self._upload(http_, 24 << 20, 24 << 20, rate=40)  # (slowly: 0.6 s)
            self.assertEqual(((line or b"")[:12], err), (b"HTTP/1.1 413", None))
        self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})[0], 200)

    def test_the_drain_is_bounded(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        with mock.patch.object(self.mk, "MAX_BODY_MB", 1), mock.patch.object(self.mk, "LINGER_BYTES", 4 << 20):
            t = time.time()
            line, err = self._upload(http_, 256 << 20, 256 << 20)
            self.assertIsNone(line)  # (reset after LINGER_BYTES, 4 MiB: past the drain's bound the client gets a reset)
            self.assertLess(time.time() - t, 5.0)
        with mock.patch.object(self.mk, "MAX_BODY_MB", 1), mock.patch.object(self.mk, "LINGER_S", 0.5):
            t = time.time()
            line, err = self._upload(http_, 256 << 20, 256 << 20, rate=8)  # (would take 32 s)
            self.assertIsNone(line)
            self.assertLess(time.time() - t, 3.0)


# === api: stop strings ===
class StopStringTests(_HttpCase):
    """`stop`: the reply ends before the first stop string (matched on the raw generated text, across tokens), the rest
    of the engine cycle's tokens dropped; a stream never sends a stop string's first characters"""

    def _cut(self, text, stops):
        at = [(text.find(s), k) for k, s in enumerate(stops) if s and text.find(s) >= 0]
        if not at:
            return text, None
        i, k = min(at)
        return text[:i], stops[k]

    def test_matcher_equals_the_cut_text_for_any_chunking(self) -> None:
        import random as rnd
        r = rnd.Random(5)
        for _ in range(3000):
            text = "".join(r.choice("ab c\n") for _ in range(r.randint(0, 30)))
            stops = ["".join(r.choice("ab c\n") for _ in range(r.randint(1, 4))) for _ in range(r.randint(1, 3))]
            m, out, i = self.mk.StopMatcher(stops), "", 0
            while i < len(text):
                n = r.randint(1, 5)
                out += m.feed(text[i:i + n])
                i += n
                if m.word is not None:
                    break
            out += m.feed("", final=True)
            want, word = self._cut(text, stops)
            if len(stops) == 1 or word is None:
                self.assertEqual((out, m.word), (want, word), (text, stops))
            else:  # (as llama-server: the first stop string to COMPLETE wins, so with overlapping ones, e.g. "bcc" and
                # "c" on "bcc", the cut depends on the token boundaries; it is always at an occurrence, none before it)
                self.assertTrue(text.startswith(out) and text.startswith(m.word, len(out)), (text, stops, out))
                self.assertFalse(any(s in out for s in stops), (text, stops, out))

    def test_stop_values(self) -> None:
        self.assertEqual(self.mk.stop_strings(None), [])
        self.assertEqual(self.mk.stop_strings("x"), ["x"])
        self.assertEqual(self.mk.stop_strings(["a", "", "b"]), ["a", "b"])
        for bad in (5, ["a", 1], {"a": 1}, ["x"] * 65, ["x" * 1025]):
            with self.assertRaises(self.mk.BadRequest):
                self.mk.stop_strings(bad)

    PIECES = ["Hello", " wor", "ld", ". The", " END", " is", " near", "."]

    def _reply(self, stop, stream, pieces=None, template=None, max_tokens=50):
        eng = _ScriptEngine(pieces or self.PIECES)
        srv, http_ = self.serve(eng)
        if template:
            srv.template = self.mk.make_template(template)
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens, "stream": stream}
        if stop is not None:
            body["stop"] = stop
        if not stream:
            status, data = http_.post(body)
            self.assertEqual(status, 200, data[:300])
            o = json.loads(data)
            m = o["choices"][0]["message"]
            return (m.get("content") or "", m.get("reasoning_content") or "", o["choices"][0]["finish_reason"],
                    o["usage"]["completion_tokens"], srv)
        _, events = _sse(http_.raw(_request({**body, "stream_options": {"include_usage": True}}), until=b"0\r\n\r\n"))
        self.assertEqual(events[-1], b"[DONE]")
        objs = [json.loads(e) for e in events[:-1]]
        deltas = [c for o in objs for c in o["choices"]]
        content = "".join(d["delta"].get("content") or "" for d in deltas)
        reasoning = "".join(d["delta"].get("reasoning_content") or "" for d in deltas)
        for s in ([stop] if isinstance(stop, str) else stop or []):
            for d in deltas:  # (no delta carries a stop string's start that was then cut)
                self.assertNotIn(s, d["delta"].get("content") or "")
        finish = [d["finish_reason"] for d in deltas if d["finish_reason"]][-1]
        return content, reasoning, finish, objs[-1]["usage"]["completion_tokens"], srv

    def test_the_reply_is_the_no_stop_reply_cut_at_the_first_occurrence(self) -> None:
        full = "".join(self.PIECES)
        for stream in (False, True):
            base = self._reply(None, stream)
            self.assertEqual(base[:3], (full, "", "stop"))
            for stop in ("END", ["near", " wor"], "ld. T", ["o"], "Hello", "zzz", ["is n", "ear"]):
                content, _, finish, n, srv = self._reply(stop, stream)
                want, word = self._cut(full, [stop] if isinstance(stop, str) else stop)
                self.assertEqual(content, want.rstrip(), (stop, stream))  # (the end of a reply is trimmed)
                self.assertEqual(finish, "stop", (stop, stream))
                self.assertEqual(srv.stop_word, word, (stop, stream))
                if word is not None:  # (tokens up to the one that completed the stop string)
                    k = next(i for i in range(1, len(self.PIECES) + 1) if word in "".join(self.PIECES[:i])
                             and "".join(self.PIECES[:i]).find(word) == len(want))
                    self.assertEqual(n, k, (stop, stream))

    def test_a_stop_in_a_cycle_drops_the_cycles_later_tokens(self) -> None:
        # _ScriptEngine: token 1 from the prefill, then two per cycle (2-3, 4-5, ...): ". The" is token 4, " END" 5
        for stream in (False, True):
            content, _, finish, n, srv = self._reply("The", stream)  # (token 4: token 5 of the same cycle dropped)
            self.assertEqual((content, finish, n, srv.eng.cycles), ("Hello world.", "stop", 4, 2), stream)
            content, _, finish, n, srv = self._reply(" EN", stream)  # (completed inside token 5)
            self.assertEqual((content, finish, n, srv.eng.cycles), ("Hello world. The", "stop", 5, 2), stream)

    def test_max_tokens_releases_held_text(self) -> None:
        for stream in (False, True):
            content, _, finish, n, _ = self._reply("ld!", stream, max_tokens=3)  # ("ld" held, then the end)
            self.assertEqual((content, finish, n), ("Hello world", "length", 3))

    def test_stop_applies_to_the_reasoning_too(self) -> None:
        think = TEMPLATE.replace("assistant\n{% endif %}", "assistant\n<think>\n{% endif %}")
        pieces = ["Let me", " think", " hard.", "</think>", "\n\nAnswer", ": 4"]
        for stream in (False, True):
            content, reasoning, finish, _, _ = self._reply(None, stream, pieces, think)
            self.assertEqual((content, reasoning.strip(), finish), ("Answer: 4", "Let me think hard.", "stop"))
            content, reasoning, finish, _, _ = self._reply("hard", stream, pieces, think)
            self.assertEqual((content, reasoning.strip(), finish), ("", "Let me think", "stop"))
            content, reasoning, finish, _, _ = self._reply(": ", stream, pieces, think)
            self.assertEqual((content, reasoning.strip(), finish), ("Answer", "Let me think hard.", "stop"))

    def test_a_stop_inside_a_tool_call_leaves_text(self) -> None:
        pieces = ToolCallCutTests.PIECES
        _, http_ = self.serve(_ScriptEngine(pieces))
        body = {"messages": [{"role": "user", "content": "hostname?"}], "tools": TOOLS, "max_tokens": 500}
        o = json.loads(http_.post({**body, "stop": "hostname\n"})[1])
        c = o["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"].get("tool_calls")), ("stop", None))
        self.assertTrue(c["message"]["content"].endswith("/etc/"), c["message"]["content"])
        o = json.loads(http_.post({**body, "stop": "</tool_call>\n"})[1])  # (never matches: the call is whole)
        self.assertEqual(o["choices"][0]["finish_reason"], "tool_calls")

    def test_bad_stop_is_a_400(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        for stream in (False, True):
            status, data = http_.post({"messages": [{"role": "user", "content": "hi"}], "stop": [1], "stream": stream})
            self.assertEqual(status, 400, data[:200])
            self.assertIn(b"stop must be", data)


# === api: control tokens in replies ===
class ControlTokenTests(_HttpCase):
    """a control token the model generates that does not end the reply (<|im_start|>, <|vision_pad|>, ...) has no text
    in the reply (content, reasoning, tool-call arguments; streamed and not), as llama-server's without --special; it
    still counts as a generated token, stop strings still match its text, the console names it"""

    def test_hidden_text_is_matched_and_never_sent(self) -> None:
        import random as rnd
        r = rnd.Random(7)
        for _ in range(3000):
            toks = [("".join(r.choice("ab<|>") for _ in range(r.randint(1, 4))), r.random() < 0.3)
                    for _ in range(r.randint(0, 10))]
            stops = ["".join(r.choice("ab<|>") for _ in range(r.randint(1, 4))) for _ in range(r.randint(0, 2))]
            raw, mask = "".join(t for t, _ in toks), [h for t, h in toks for _ in t]
            plain, hid = self.mk.StopMatcher(stops), self.mk.StopMatcher(stops)
            want = got = ""
            for t, h in toks:
                want += plain.feed(t)
                got += hid.feed(t, hidden=h)
                if plain.word is not None:
                    break
            want += plain.feed("", final=True)
            got += hid.feed("", final=True)
            self.assertTrue(raw.startswith(want))
            self.assertEqual((got, hid.word), ("".join(c for c, h in zip(want, mask) if not h), plain.word),
                             (toks, stops))

    def test_the_ids_are_read_at_load(self) -> None:
        eng = _GgufEngine("")
        eng.controls = lambda: {"<|im_start|>": 5, "<|vision_pad|>": 9}  # (Engine.controls: the vocabulary's)
        args = types.SimpleNamespace(lib="libqwen38mk.so", model="test.gguf", ctx=4096, draft=4, draft_vocab=None, kv="q8",
                                     no_mtp=False, mtp=None, mmproj=None, ck_every=0, ck_msgs=0, chat_template_src=None)
        with mock.patch.object(self.mk, "Engine", lambda *a: eng):
            self.assertEqual(self.mk.Server(args).control_ids, {5, 9})

    THINK = TEMPLATE.replace("assistant\n{% endif %}", "assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}")

    def _reply(self, pieces, ctl, stream, **body):
        eng = _ScriptEngine([])
        eng.pieces = [p if isinstance(p, bytes) else p.encode() for p in pieces]
        srv, http_ = self.serve(eng)
        srv.template = self.mk.make_template(self.THINK)
        srv.control_ids = frozenset(1000 + i for i in ctl)
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50, "stream": stream, **body}
        lines = []
        with mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
            if not stream:
                status, data = http_.post(body)
                self.assertEqual(status, 200, data[:300])
                o = json.loads(data)
                c = o["choices"][0]
                return c["message"], c["finish_reason"], o["usage"]["completion_tokens"], lines
            _, events = _sse(http_.raw(_request({**body, "stream_options": {"include_usage": True}}), until=b"0\r\n\r\n"))
        objs = [json.loads(e) for e in events[:-1]]
        deltas = [c for o in objs for c in o["choices"]]
        msg = {k: "".join(d["delta"].get(k) or "" for d in deltas) for k in ("content", "reasoning_content")}
        args = "".join(tc["function"].get("arguments") or "" for d in deltas for tc in d["delta"].get("tool_calls") or [])
        if args:
            msg["tool_calls"] = [{"function": {"arguments": args}}]
        return (msg, [d["finish_reason"] for d in deltas if d["finish_reason"]][-1], objs[-1]["usage"]["completion_tokens"],
                lines)

    def test_left_out_of_the_reply(self) -> None:
        for stream in (False, True):
            msg, finish, n, lines = self._reply(["Hello", "<|im_start|>", " wor", "<|vision_pad|>", "ld"], (1, 3), stream)
            self.assertEqual((msg["content"], finish, n), ("Hello world", "stop", 6), stream)  # (both counted, and the end)
            self.assertEqual([ln.split(" ", 1)[1] for ln in lines if "control token" in ln], [
                "left 2 control tokens the model generated out of the reply's text: <|im_start|>, <|vision_pad|>"])
            # (a character whose bytes span tokens, a control token between them: the character is whole)
            msg, _, _, _ = self._reply([b"ok \xe2\x82", "<|im_start|>", b"\xac"], (1,), stream)
            self.assertEqual(msg["content"], "ok " + chr(0x20AC), stream)
            # thinking and a tool call's string argument
            msg, finish, _, _ = self._reply(["Hm", "<|im_start|>", "m.</think>", "\n\n<tool_call>\n<function=read_file>\n"
                                              "<parameter=path>\n/etc/", "<|box_start|>", "hostname\n</parameter>\n"
                                              "</function>\n</tool_call>"], (1, 4), stream, tools=TOOLS,
                                             chat_template_kwargs={"enable_thinking": True})
            self.assertEqual((msg["reasoning_content"], finish), ("Hmm.", "tool_calls"), stream)
            self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"path": "/etc/hostname"}, stream)

    def test_stop_strings_still_match_its_text(self) -> None:
        pieces = ["Hello", " x", "<|im_start|>", "user", " more"]
        for stream in (False, True):
            msg, finish, n, _ = self._reply(pieces, (2,), stream, stop=["<|im_start|>"])
            self.assertEqual((msg["content"], finish, n), ("Hello x", "stop", 3), stream)
            msg, finish, _, _ = self._reply(pieces, (2,), stream, stop=["x<|im_start|>u"])
            self.assertEqual((msg["content"], finish), ("Hello", "stop"), stream)  # (the reply's end trimmed, as always)
            msg, finish, _, _ = self._reply(pieces, (2,), stream, stop=["<|im_start|>assistant"])  # (held, then not)
            self.assertEqual((msg["content"], finish), ("Hello xuser more", "stop"), stream)


# === api: reporting ===
class ReportingTests(_HttpCase):
    """/health, /props, /v1/models, /slots, /metrics in llama-server's shapes (plus the engine block)"""

    def _get(self, http_, path):
        c = http_.httpd.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", c, timeout=10)
        conn.request("GET", path)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data, r

    def test_props_models_slots(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        self.assertEqual(self._get(http_, "/health")[:2], (200, b'{"status": "ok"}'))
        status, data, _ = self._get(http_, "/props")
        p = json.loads(data)
        self.assertEqual(status, 200)
        self.assertEqual((p["total_slots"], p["model_alias"], p["default_generation_settings"]["n_ctx"]), (1, "test", 4096))
        self.assertEqual(p["modalities"], {"vision": False, "video": False, "audio": False})
        self.assertEqual(p["default_generation_settings"]["params"]["temperature"], self.mk.DEF_TEMP)
        self.assertEqual((p["build_info"], p["engine"]["busy"], p["engine"]["kv"]), ("unknown", False, "q8"))
        srv.video_ok = True  # (set by the video track when its decoder works)
        srv.eng.build = {"commit": "abc1234", "flags": "-DMK_SPEC_LOG=1", "cuda": "12.8"}
        p = json.loads(self._get(http_, "/props")[1])
        self.assertEqual((p["modalities"]["video"], p["build_info"]), (True, "abc1234 -DMK_SPEC_LOG=1"))
        self.assertEqual(p["engine"]["build"]["cuda"], "12.8")
        m = json.loads(self._get(http_, "/v1/models")[1])
        self.assertEqual((m["data"][0]["id"], m["data"][0]["meta"]["n_ctx"], m["models"][0]["name"]), ("test", 4096, "test"))
        self.assertEqual(json.loads(self._get(http_, "/slots")[1])[0]["is_processing"], False)
        self.assertEqual(self._get(http_, "/slots?fail_on_no_slot=1")[0], 200)
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("POST", "/props", b"{}", {"Content-Type": "application/json"})
        self.assertEqual(c.getresponse().status, 501)

    def test_props_shows_the_servers_own_settings_and_file_names(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        srv.args.model, srv.args.mtp = "/home/someone/models/test.gguf", r"C:\Users\someone\mtp.gguf"
        env = {"MK_KV": "q8", "MK_MODEL": "/home/someone/models/test.gguf", "MK_MMPROJ": r"C:\Users\someone\mm.gguf",
               "MK_FFMPEG": "/opt/someone/bin/", "MK_STATE_WARM_MS": "0", "MK_API_KEY": "k3y-k3y",
               "MK_HF_TOKEN": "hf_t0ken", "MK_OTHER_TOOL_DIR": "/home/someone/x", "MK_HOST": "192.168.1.20",
               "MK_ALLOW_HOSTS": "desk.lan,nas.lan", "MK_CORS_ORIGINS": "http://desk.lan:3000"}
        with mock.patch.dict(os.environ, env):
            data = self._get(http_, "/props")[1]
        p = json.loads(data)
        self.assertEqual({k: v for k, v in p["engine"]["env"].items() if k in env},
                         {"MK_KV": "q8", "MK_MODEL": "test.gguf", "MK_MMPROJ": "mm.gguf", "MK_FFMPEG": "bin",
                          "MK_STATE_WARM_MS": "0", "MK_API_KEY": "(set)", "MK_HOST": "192.168.1.20",
                          "MK_ALLOW_HOSTS": "(set)", "MK_CORS_ORIGINS": "(set)"})
        self.assertEqual((p["model_path"], p["engine"]["mtp_file"]), ("test.gguf", "mtp.gguf"))
        for secret in (b"someone", b"hf_t0ken", b"k3y-k3y", b"MK_OTHER_TOOL_DIR", b"desk.lan", b"nas.lan"):
            self.assertNotIn(secret, data)

    def test_the_props_environment_list_has_every_variable_the_sources_read(self) -> None:
        # (the server's literals, the engine's and vision library's getenv calls, env_num.h reads and tables, the launchers'
        # variables)
        names = set()
        for p in (ROOT / "server").glob("*.py"):
            names |= set(re.findall(r"[\"'](MK_[A-Z0-9_]*[A-Z0-9])[\"']", p.read_text(encoding="utf-8")))
        for p in [*ROOT.glob("*.cu"), *ROOT.glob("*.cpp"), *ROOT.glob("*.h"), *ROOT.glob("*.cuh"), *(ROOT / "vision").glob("*.*")]:
            names |= set(re.findall(r'(?:getenv\s*\(\s*|mkenv::\w+\s*\(\s*|\{\s*)"(MK_[A-Z0-9_]*[A-Z0-9])"',
                                    p.read_text(encoding="utf-8", errors="replace")))
        for p in (ROOT / "scripts").glob("serve.*"):
            names |= set(re.findall(r"\bMK_[A-Z0-9_]*[A-Z0-9]\b", p.read_text(encoding="utf-8", errors="replace")))
        self.assertGreater(len(names), 100)
        self.assertEqual(sorted(names - self.mk.ENV_SHOWN), [])
        self.assertLessEqual(self.mk.ENV_PATHS, self.mk.ENV_SHOWN)
        # and the converse: every name the list shows is named by a source or a launcher (one no file names is a dead
        # entry; a former variable the engine warns about is named in its list)
        named = set()
        for p in [*ROOT.glob("*.cu"), *ROOT.glob("*.cpp"), *ROOT.glob("*.h"), *ROOT.glob("*.cuh"), *(ROOT / "vision").glob("*.*"),
                  *(ROOT / "scripts").glob("serve.*"), *[q for q in (ROOT / "server").glob("*.py") if q.name != "mk_srv_info.py"]]:
            named |= set(re.findall(r"\bMK_[A-Z0-9_]*[A-Z0-9]\b", p.read_text(encoding="utf-8", errors="replace")))
        self.assertEqual(sorted(self.mk.ENV_SHOWN - named), [])

    def test_busy_slot_and_metrics(self) -> None:
        eng = _ScriptEngine(["a"] * 30, delay=0.05)
        srv, http_ = self.serve(eng)
        t = threading.Thread(target=http_.post, args=({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},))
        t.start()
        t0 = time.time()
        while not srv.busy() and time.time() - t0 < 5:
            time.sleep(0.01)
        self.assertTrue(json.loads(self._get(http_, "/slots")[1])[0]["is_processing"])
        self.assertEqual(self._get(http_, "/slots?fail_on_no_slot=1")[0], 503)
        t.join()
        http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stop": 5})  # (a 400)
        status, data, r = self._get(http_, "/metrics")
        self.assertEqual(status, 200)
        self.assertTrue(r.getheader("Content-Type").startswith("text/plain"))
        vals = dict(ln.split(" ", 1) for ln in data.decode().splitlines() if ln and not ln.startswith("#"))
        self.assertEqual(vals["llamacpp:tokens_predicted_total"], "20")
        self.assertEqual((vals["megakernel:requests_total"], vals["megakernel:requests_bad_total"]), ("2", "1"))
        self.assertEqual(vals["llamacpp:requests_processing"], "0")
        self.assertIn("# TYPE llamacpp:prompt_tokens_total counter", data.decode())

    def test_loading_answers_503_until_the_swap(self) -> None:
        httpd = self.mk.HTTPServer(("127.0.0.1", 0), self.mk.make_loading_handler())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/health")
        r = c.getresponse()
        self.assertEqual((r.status, json.loads(r.read())["error"]["message"]), (503, "Loading model"))
        raw = _Http.raw(types.SimpleNamespace(port=port), _request({"messages": []}))
        self.assertTrue(raw.startswith(b"HTTP/1.1 503"), raw[:100])
        httpd.RequestHandlerClass = self.mk.make_handler(_chat_server(self.mk, _ScriptEngine(["ok"])))
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/health")
        self.assertEqual(c.getresponse().status, 200)


# === api: request parameters ===
class RequestParamTests(_HttpCase):
    """fields the server cannot honour are a 400 (never ignored silently); what it can do alone, it does"""

    MSG = [{"role": "user", "content": "hi"}]

    def test_unsupported_fields_are_a_400(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        for extra, field in (({"n": 2}, "n:"), ({"logprobs": True}, "logprobs"), ({"top_logprobs": 3}, "logprobs"),
                             ({"logit_bias": {"5": 10}}, "logit_bias"),
                             ({"response_format": {"type": "json_object"}}, "response_format"),
                             ({"response_format": {"type": "json_schema", "json_schema": {}}}, "response_format"),
                             ({"grammar": "root ::= x"}, "grammar"), ({"json_schema": {"type": "object"}}, "json_schema"),
                             ({"tool_choice": "required"}, "tool_choice"),
                             ({"tool_choice": {"type": "function", "function": {"name": "f"}}}, "tool_choice"),
                             ({"functions": [{"name": "f"}]}, "functions"), ({"ignore_eos": True}, "ignore_eos"),
                             ({"mirostat": 2}, "mirostat"), ({"typical_p": 0.9}, "typical_p"), ({"xtc_probability": 0.5}, "xtc"),
                             ({"dry_multiplier": 0.8}, "dry_multiplier"), ({"n_probs": 5}, "n_probs"),
                             ({"temperature": "hot"}, "must be numbers"), ({"max_tokens": "many"}, "max_tokens"),
                             ({"messages": "hi"}, "messages"), ({"add_generation_prompt": False}, "add_generation_prompt")):
            for stream in (False, True):
                status, data = http_.post({"messages": self.MSG, "stream": stream, **extra})
                self.assertEqual(status, 400, (extra, stream, data[:200]))
                self.assertIn(field, json.loads(data)["error"]["message"], extra)
        for raw in (b"[1, 2]", b"\"x\"", b"{bad"):
            c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
            c.request("POST", "/v1/chat/completions", raw, {"Content-Type": "application/json"})
            self.assertEqual(c.getresponse().status, 400, raw)

    def test_harmless_and_neutral_fields_are_accepted(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        webui = {"n": 1, "response_format": {"type": "text"}, "tool_choice": "auto", "parallel_tool_calls": True,
                 "user": "u", "metadata": {"a": "b"}, "store": False, "samplers": "edkypmxt", "typ_p": 1, "typical_p": 1.0,
                 "xtc_probability": 0, "dry_multiplier": 0, "mirostat": 0, "top_n_sigma": -1, "dynatemp_range": 0,
                 "cache_prompt": True, "logprobs": False, "top_logprobs": None, "logit_bias": {}, "timings_per_token": False}
        status, data = http_.post({"messages": self.MSG, **webui})
        self.assertEqual(status, 200, data[:300])

    def test_tool_choice_none_returns_calls_as_text(self) -> None:
        _, http_ = self.serve(_ScriptEngine(ToolCallCutTests.PIECES))
        body = {"messages": self.MSG, "tools": TOOLS, "max_tokens": 500}
        c = json.loads(http_.post(body)[1])["choices"][0]
        self.assertEqual((c["finish_reason"], len(c["message"]["tool_calls"])), ("tool_calls", 1))
        c = json.loads(http_.post({**body, "tool_choice": "none"})[1])["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"].get("tool_calls")), ("stop", None))
        self.assertEqual(c["message"]["content"], "Let me look.\n\n" + CALL)

    def test_parallel_tool_calls_false_keeps_the_first_call(self) -> None:
        two = "Two.\n\n" + CALL + "\n" + CALL.replace("hostname", "hosts")
        _, http_ = self.serve(_ScriptEngine([two[i:i + 4] for i in range(0, len(two), 4)]))
        body = {"messages": self.MSG, "tools": TOOLS, "max_tokens": 500}
        self.assertEqual(len(json.loads(http_.post(body)[1])["choices"][0]["message"]["tool_calls"]), 2)
        calls = json.loads(http_.post({**body, "parallel_tool_calls": False})[1])["choices"][0]["message"]["tool_calls"]
        self.assertEqual([json.loads(c["function"]["arguments"])["path"] for c in calls], ["/etc/hostname"])

    def test_top_level_reasoning_effort(self) -> None:
        srv = _chat_server(self.mk, _ScriptEngine(["ok"]))
        srv.template = self.mk.make_template("{{ reasoning_effort|default('-') }}|{{ enable_thinking|default('-') }}")
        r = lambda body: srv.render({"messages": self.MSG, **body})[0]  # noqa: E731
        self.assertEqual(r({}), "-|-")
        self.assertEqual(r({"reasoning_effort": "none"}), "-|False")
        self.assertEqual(r({"reasoning_effort": "minimal"}), "low|-")
        self.assertEqual(r({"reasoning_effort": "high"}), "high|-")
        # (the top-level level wins over chat_template_kwargs', as in llama-server v1.0.0; none leaves their thinking)
        self.assertEqual(r({"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "medium"}}), "high|-")
        self.assertEqual(r({"reasoning_effort": "minimal", "chat_template_kwargs": {"reasoning_effort": "medium"}}),
                         "low|-")
        self.assertEqual(r({"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}}), "-|True")
        srv.args.chat_template_kwargs = {"reasoning_effort": "medium"}  # (the server's default: under both)
        self.assertEqual(r({"reasoning_effort": "low"}), "low|-")
        self.assertEqual(r({"chat_template_kwargs": {"reasoning_effort": "xhigh"}}), "xhigh|-")
        # (Anthropic's output_config.effort is the top-level field of its chat request: it wins too)
        anth = {"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled"},
                "output_config": {"effort": "low"}, "chat_template_kwargs": {"reasoning_effort": "medium"}}
        self.assertEqual(srv.render(self.mk.anthropic_to_chat(anth))[0], "low|True")


# === api: Anthropic Messages ===
def _sse_events(raw):
    """(event name, data object) of a chunked Anthropic SSE response"""
    head, payloads = b"", []
    head, _, body = raw.partition(b"\r\n\r\n")
    text, pos = b"", 0
    while True:
        eol = body.index(b"\r\n", pos)
        n = int(body[pos:eol], 16)
        if n == 0:
            break
        text += body[eol + 2:eol + 2 + n]
        pos = eol + 4 + n
    for ev in text.decode().split("\n\n"):
        if ev.strip():
            lines = dict(ln.split(": ", 1) for ln in ev.split("\n"))
            payloads.append((lines["event"], json.loads(lines["data"])))
    return head, payloads


class AnthropicTests(_HttpCase):
    """POST /v1/messages (+ stream) and /v1/messages/count_tokens over the chat path"""

    def test_request_translation(self) -> None:
        a2c = self.mk.anthropic_to_chat
        body = {"model": "claude-x", "max_tokens": 100, "stop_sequences": ["END"], "temperature": 0.2, "top_k": 5,
                "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=a5145;You are X."},
                           {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
                "tools": [{"name": "read_file", "description": "reads", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": ""},
                                                      {"type": "text", "text": "Let me look."},
                                                      {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                                                       "input": {"path": "/x"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                  "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                                                 {"type": "text", "text": "and?"}]},
                    {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                         "data": "iVBO"}}]}]}
        c = a2c(body)
        m = c["messages"]
        self.assertEqual(m[0], {"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1; cch=fffff;You are X."
                                                                "\n\nBe brief."})
        self.assertEqual(m[1], {"role": "user", "content": "hi"})
        self.assertEqual((m[2]["content"], m[2]["reasoning_content"], m[2]["tool_calls"][0]["function"]),
                         ("Let me look.", "hmm", {"name": "read_file", "arguments": '{"path": "/x"}'}))
        self.assertEqual(m[3], {"role": "tool", "tool_call_id": "toolu_1", "content": "a\nb"})  # (results first)
        self.assertEqual(m[4], {"role": "user", "content": "and?"})
        self.assertEqual(m[5]["content"], [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO"}}])
        self.assertEqual((c["max_tokens"], c["stop"], c["temperature"], c["top_k"], c["tool_choice"],
                          c["parallel_tool_calls"], c["chat_template_kwargs"]),
                         (100, ["END"], 0.2, 5, "auto", False, {"enable_thinking": True}))
        self.assertEqual(c["tools"][0]["function"], {"name": "read_file", "description": "reads",
                                                     "parameters": {"type": "object"}})
        self.assertEqual(a2c({"messages": []})["chat_template_kwargs"], {"enable_thinking": False})  # (absent: off)
        self.assertEqual(a2c({"messages": [], "thinking": {"type": "disabled"}})["chat_template_kwargs"],
                         {"enable_thinking": False})
        self.assertEqual(a2c({"messages": [], "chat_template_kwargs": {"enable_thinking": True}})["chat_template_kwargs"],
                         {"enable_thinking": True})
        for bad in ({"messages": "x"}, {"messages": [{"role": "tool", "content": "x"}]},
                    {"messages": [{"role": "user", "content": ["text"]}]}, {"messages": [], "tools": [{"type": "bash"}]},
                    {"messages": [], "tool_choice": {"type": "any"}}, {"messages": [], "thinking": {"type": "on"}},
                    {"messages": [], "stop_sequences": "x" * 2000}):
            with self.assertRaises(self.mk.BadRequest, msg=str(bad)):
                a2c(bad)

    def _msg(self, eng, body, template=None):
        srv, http_ = self.serve(eng)
        if template:
            srv.template = self.mk.make_template(template)
        if body.get("stream"):
            raw = http_.raw(_request(body).replace(b"/v1/chat/completions", b"/v1/messages"), until=b"0\r\n\r\n")
            return int(raw.split()[1]), _sse_events(raw)[1]
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
        c.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json", "x-api-key": "k",
                                                              "anthropic-version": "2023-06-01"})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    THINK = TEMPLATE.replace("assistant\n{% endif %}",
                             "assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}")

    def test_non_streaming_replies(self) -> None:
        base = {"model": "claude-x", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}
        status, o = self._msg(_ScriptEngine(["Hello", " there", "."]), base)
        self.assertEqual(status, 200, o)
        self.assertEqual((o["type"], o["role"], o["model"], o["content"], o["stop_reason"], o["stop_sequence"]),
                         ("message", "assistant", "claude-x", [{"type": "text", "text": "Hello there."}], "end_turn", None))
        self.assertEqual(o["usage"]["output_tokens"], 4)  # (3 pieces + the end of generation)
        self.assertEqual((o["usage"]["cache_read_input_tokens"], o["usage"]["input_tokens"] > 0), (0, True))
        _, o = self._msg(_ScriptEngine(["a"] * 20, eog=False), {**base, "max_tokens": 5})
        self.assertEqual((o["stop_reason"], o["usage"]["output_tokens"]), ("max_tokens", 5))
        _, o = self._msg(_ScriptEngine(["Hello", " there", "."]), {**base, "stop_sequences": ["ere"]})
        self.assertEqual((o["content"][0]["text"], o["stop_reason"], o["stop_sequence"]), ("Hello th", "stop_sequence", "ere"))
        _, o = self._msg(_ScriptEngine(ToolCallCutTests.PIECES),
                         {**base, "tools": [{"name": "read_file", "input_schema": TOOLS[0]["function"]["parameters"]}]})
        self.assertEqual(o["stop_reason"], "tool_use")
        self.assertEqual(o["content"][0], {"type": "text", "text": "Let me look."})
        tu = o["content"][1]
        self.assertEqual((tu["type"], tu["name"], tu["input"], tu["id"][:6]), ("tool_use", "read_file", {"path": "/etc/hostname"}, "toolu_"))
        _, o = self._msg(_ScriptEngine(["Hmm", ".</think>", "\n\nFour"]), {**base, "thinking": {"type": "enabled", "budget_tokens": 1024}},
                         self.THINK)
        self.assertEqual(o["content"], [{"type": "thinking", "thinking": "Hmm.", "signature": self.mk.thinking_signature("Hmm.")},
                                        {"type": "text", "text": "Four"}])

    def test_stop_sequence_only_with_its_stop_reason(self) -> None:
        base = {"model": "claude-x", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"name": "read_file", "input_schema": TOOLS[0]["function"]["parameters"]}], "stop_sequences": ["DONE"]}
        cases = {"tool_use": ToolCallCutTests.PIECES + ["\nDO", "NE later"],
                 "max_tokens": ToolCallCutTests.PIECES + ["\n", CALL[:CALL.index("/etc")], "DONE"]}
        for want, pieces in cases.items():
            _, o = self._msg(_ScriptEngine(pieces), base)
            self.assertEqual((o["stop_reason"], o["stop_sequence"]), (want, None))
            _, ev = self._msg(_ScriptEngine(pieces), {**base, "stream": True})
            d = [d["delta"] for n, d in ev if n == "message_delta"][0]
            self.assertEqual((d["stop_reason"], d["stop_sequence"]), (want, None))

    def test_a_thinking_budget_goes_to_the_thinking_cap(self) -> None:  # (enforced: tests/test_think_cap.py)
        def budget(thinking):
            notes = []
            chat = self.mk.anthropic_to_chat({"max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                                              "thinking": thinking}, notes)
            self.assertEqual(notes, [])
            return chat.get("thinking_budget")
        self.assertEqual(budget({"type": "enabled", "budget_tokens": 1024}), 1024)
        self.assertEqual(budget({"type": "adaptive", "budget_tokens": 1024}), 1024)
        self.assertIsNone(budget({"type": "enabled"}))
        self.assertIsNone(budget({"type": "disabled", "budget_tokens": 1024}))
        self.assertIsNone(budget(None))

    def test_streaming_events(self) -> None:
        base = {"model": "claude-x", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}], "stream": True}
        _, ev = self._msg(_ScriptEngine(["\n", "Hmm", ".\n", "</think>", "\n\nLet me look.\n\n"]
                                        + [CALL[i:i + 3] for i in range(0, len(CALL), 3)]),
                          {**base, "thinking": {"type": "enabled", "budget_tokens": 1024},
                           "tools": [{"name": "read_file", "input_schema": TOOLS[0]["function"]["parameters"]}]}, self.THINK)
        names = [n for n, _ in ev]
        self.assertEqual(names[:3], ["message_start", "ping", "content_block_start"])
        self.assertEqual(names[-2:], ["message_delta", "message_stop"])
        starts = [d["content_block"]["type"] for n, d in ev if n == "content_block_start"]
        self.assertEqual(starts, ["thinking", "text", "tool_use"])
        self.assertEqual(names.count("content_block_stop"), 3)
        idx = [d["index"] for n, d in ev if n.startswith("content_block")]
        self.assertEqual(sorted(set(idx)), [0, 1, 2])
        think = "".join(d["delta"]["thinking"] for n, d in ev if n == "content_block_delta" and d["delta"]["type"] == "thinking_delta")
        text = "".join(d["delta"]["text"] for n, d in ev if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
        js = "".join(d["delta"]["partial_json"] for n, d in ev if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta")
        self.assertEqual((think, text, json.loads(js)), ("Hmm.", "Let me look.", {"path": "/etc/hostname"}))  # (trimmed)
        md = ev[-2][1]
        self.assertEqual((md["delta"]["stop_reason"], md["usage"]["output_tokens"] > 0), ("tool_use", True))
        self.assertEqual(ev[0][1]["message"]["usage"]["output_tokens"], 0)

    def test_errors_and_count_tokens(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))

        def post(path, body):
            c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
            c.request("POST", path, json.dumps(body) if not isinstance(body, bytes) else body)
            r = c.getresponse()
            return r.status, json.loads(r.read())
        for body in ({"messages": "x"}, {"max_tokens": 5, "messages": [], "tool_choice": {"type": "any"}},
                     {"max_tokens": "x", "messages": []}, b"[1]"):
            for stream in (False, True):
                if isinstance(body, dict):
                    body = {**body, "stream": stream}
                status, o = post("/v1/messages", body)
                self.assertEqual((status, o["type"], o["error"]["type"]), (400, "error", "invalid_request_error"), body)
        msgs = {"system": "Be brief.", "messages": [{"role": "user", "content": "How many tokens?"}]}
        status, o = post("/v1/messages/count_tokens", msgs)
        want = len(srv.render(self.mk.anthropic_to_chat(msgs))[0])  # (a character tokenizer)
        self.assertEqual((status, o), (200, {"input_tokens": want}))
        status, o = post("/v1/messages/batches", {})
        self.assertEqual((status, o["type"]), (404, "error"))


# === api: routes without generation, unsupported routes ===
class ExtraRouteTests(_HttpCase):
    def _post(self, http_, path, body):
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("POST", path, json.dumps(body))
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def test_tokenize_detokenize_template_input_tokens(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        srv.eng.n_vocab = 200
        srv.eng.piece = lambda t: bytes([t]) if t < 128 else b"\xff"
        self.assertEqual(self._post(http_, "/tokenize", {"content": "hi"}), (200, {"tokens": [104, 105]}))
        self.assertEqual(self._post(http_, "/tokenize", {"content": ["h", 5, 300], "with_pieces": True})[1]["tokens"],
                         [{"id": 104, "piece": "h"}, {"id": 5, "piece": "\x05"}, {"id": 300, "piece": ""}])
        self.assertEqual(self._post(http_, "/tokenize", {"content": [150], "with_pieces": True})[1]["tokens"],
                         [{"id": 150, "piece": [255]}])
        self.assertEqual(self._post(http_, "/detokenize", {"tokens": [104, 105]}), (200, {"content": "hi"}))
        self.assertEqual(self._post(http_, "/detokenize", {"tokens": [104, 999]})[0], 400)
        body = {"messages": [{"role": "user", "content": "hi"}]}
        prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(self._post(http_, "/apply-template", body), (200, {"prompt": prompt}))
        self.assertEqual(self._post(http_, "/v1/chat/completions/input_tokens", body),
                         (200, {"input_tokens": len(prompt), "object": "response.input_tokens"}))
        srv.eng.n_vocab = 0  # (a library without mk_n_vocab)
        self.assertEqual(self._post(http_, "/detokenize", {"tokens": [104]})[0], 400)

    def test_malformed_fields_are_400(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        hi = [{"role": "user", "content": "hi"}]
        for path, body in (("/v1/chat/completions", {"messages": [1]}), ("/apply-template", {"messages": [None]}),
                           ("/v1/chat/completions/input_tokens", {"messages": [1]}),
                           ("/v1/chat/completions", {"messages": hi, "repetition_penalty": "x"}),
                           ("/v1/chat/completions", {"messages": hi, "max_tokens": 0}),
                           ("/v1/chat/completions", {"messages": hi, "max_tokens": 0, "stream": True}),
                           ("/v1/messages", {"messages": hi, "max_tokens": 0, "stream": True})):
            self.assertEqual(self._post(http_, path, body)[0], 400, (path, body))

    def test_http10_stream_is_not_chunked(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        b = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        with socket.create_connection(("127.0.0.1", http_.port), timeout=10) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n"
                      b"Content-Length: %d\r\n\r\n" % len(b) + b)
            data = b""
            while True:  # (the body ends when the server closes the connection)
                d = s.recv(65536)
                if not d:
                    break
                data += d
        head, _, body = data.partition(b"\r\n\r\n")
        self.assertNotIn(b"transfer-encoding", head.lower())
        self.assertIn(b"connection: close", head.lower())
        self.assertTrue(body.startswith(b"data: {") and body.endswith(b"data: [DONE]\n\n"), body[-80:])

    def test_unsupported_routes_are_501_unknown_404(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        for path in ("/v1/completions", "/completion", "/v1/embeddings", "/infill", "/v1/rerank", "/v1/responses/compact",
                     "/slots/0?action=save"):
            status, o = self._post(http_, path, {})
            self.assertEqual(status, 501, path)
            self.assertIn(path.split("?")[0], o["error"]["message"])
        self.assertEqual(self._post(http_, "/nope", {})[0], 404)


# === api: --chat-template-file / --chat-template ===
# tests/templates: the chat templates of real GGUFs (tokenizer.chat_template, exact bytes): qwen38_unsloth.jinja =
# unsloth's Qwen3.8-27B GGUFs (developer role, merged system messages, tool-only turns), qwen38_original.jinja = Qwen's
# original, as a fine-tune's GGUF ships it (Swift-1.5-Qwen3.8-27B)
TEMPLATES = ROOT / "tests" / "templates"


class _GgufEngine(_ScriptEngine):
    """what Server.__init__ needs of mk.Engine (patched in): the GGUF's chat template, control tokens (none), a warm-up,
    stats"""

    has_mtp = True

    def __init__(self, gguf_template):
        super().__init__(["ok"])
        self.gguf_template = gguf_template

    def chat_template(self):
        return self.gguf_template

    def controls(self):
        return {}

    def stats(self):
        return (0, 0, 0)


class ReplyReserveTests(_HttpCase):
    """the room a reply leaves at the context's end follows the library's build: the engine steps while n + MAXD + 2 <
    ctx, so a -DMK_MAXD=16 library needs 19 (with less, a reply to the end of the context is a 500 "context full")"""

    def test_the_reserve_of_the_build(self) -> None:
        rr = self.mk.reply_reserve
        self.assertEqual([rr(None), rr({"raw": "x"}), rr({"flags": "unknown"}), rr({"flags": "-DMK_SPEC_LOG=1"}),
                          rr({"flags": "-DMK_MAXD=8"}), rr({"flags": "-DMK_MAXD=16 -DMK_ATT_I8=1"})], [16, 16, 16, 16, 16, 19])
        # the compiler's spellings of the definition: -D NAME=VALUE, hex and octal values, the last definition counts;
        # build info that is not JSON (MKFLAGS with a quote) is searched as text; a value that is not an integer is none
        self.assertEqual([rr({"flags": "-D MK_MAXD=16"}), rr({"flags": "-DMK_MAXD=0x10"}), rr({"flags": "-DMK_MAXD=020"}),
                          rr({"flags": "-DMK_MAXD=16 -DMK_MAXD=8"}), rr({"flags": "-DMK_MAXD=8 -DMK_MAXD=16"}),
                          rr({"raw": '{"commit": "x", "flags": "-DMK_MAXD=16 -DMK_TAG="a""}'}),
                          rr({"flags": "-DMK_MAXD=16x"}), rr({"flags": "-DMK_MAXD=1.5"}), rr({"flags": "-DMK_MAXD_X=16"})],
                         [19, 19, 19, 16, 19, 19, 16, 16, 16])
        CO = self.mk.ContextOverflow
        self.addCleanup(setattr, CO, "RESERVE", CO.RESERVE)
        args = types.SimpleNamespace(lib="libqwen38mk.so", model="test.gguf", ctx=4096, draft=4, draft_vocab=None, kv="q8",
                                     no_mtp=False, mtp=None, mmproj=None, ck_every=0, ck_msgs=0, chat_template_src=None)
        for reserve, want in ((None, 16), (16, 16), (19, 19)):
            eng = _GgufEngine("")
            if reserve is not None:
                eng.reserve = reserve
            with mock.patch.object(self.mk, "Engine", lambda *a: eng):
                self.mk.Server(args)
            self.assertEqual(CO.RESERVE, want)
        self.assertEqual(CO(4078, 4096).anthropic, "prompt is too long: 4078 tokens > 4076 maximum")


class _PassEngine(_ScriptEngine):
    """_ScriptEngine whose tokenize is mk.Engine.tokenize over a library that gives one id per UTF-8 byte (its first
    pass the count when the buffer is short, as llama_tokenize), its calls in passes (the byte length of each)"""

    def __init__(self, mk, pieces):
        super().__init__(pieces)
        self.mk, self.passes, self.h, self.tok_flags = mk, [], 1, False

        def mk_tokenize(h, b, nb, out, cap):
            self.passes.append(nb)
            if cap < nb:
                return -nb
            out[:nb] = b
            return nb
        self.L = types.SimpleNamespace(mk_tokenize=mk_tokenize)

    def tokenize(self, text, special=True, add_special=False, **kw):  # (kw: most, hold)
        return self.mk.Engine.tokenize(self, text, special, add_special, **kw)


class PromptPastContextTests(_HttpCase):
    """a generation request whose prompt cannot fit the context is refused before its text is tokenized when its UTF-8
    bytes say so (more than ctx times the vocabulary's longest token piece), and after the tokenizer's first pass when
    that already counts more than ctx tokens (no second pass, no token list), as the same 400; the count routes count
    it whole, and a prompt that fits is tokenized. (The first pass holds 1 Mi ids: the contexts here are
    larger, so a prompt that fits can take two passes.)"""

    BIG = (1 << 20) + 4096

    def post(self, http_, path, content, **extra):
        """(status, JSON reply) of a request with one user message"""
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=60)
        c.request("POST", path, json.dumps({"messages": [{"role": "user", "content": content}], **extra}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, json.loads(r.read())
        c.close()
        return out

    def test_the_first_pass_count_ends_a_prompt_past_the_context(self) -> None:
        eng, big = _PassEngine(self.mk, ["ok"]), self.BIG
        srv, http_ = self.serve(eng, ctx=big)
        over = len(srv.render({"messages": [{"role": "user", "content": ""}]})[0])
        past = "x" * (big + 1 - over)  # (a prompt of ctx + 1 tokens: one id a byte)
        for stream in (False, True):
            eng.passes.clear()
            status, o = self.post(http_, "/v1/chat/completions", past, stream=stream)
            self.assertEqual((status, o), (400, {"error": {
                "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": big + 1, "n_ctx": big,
                "message": f"request ({big + 1} tokens) exceeds the available context size ({big} tokens), try "
                           "increasing it"}}))
            self.assertEqual(eng.passes, [big + 1])  # (the first pass, which counts: not a second for the ids)
        eng.passes.clear()
        status, o = self.post(http_, "/v1/messages", past, max_tokens=5)
        n_a = len(srv.render(self.mk.anthropic_to_chat({"messages": [{"role": "user", "content": past}]}))[0])
        self.assertEqual((status, o["error"]["message"], eng.passes),
                         (400, f"prompt is too long: {n_a} tokens > {big - 17} maximum", [n_a]))
        # the count routes count it whole (two passes); a prompt that fits is prefilled, and one in the reply's room at
        # the context's end is refused after its two passes
        eng.passes.clear()
        status, o = self.post(http_, "/v1/chat/completions/input_tokens", past)
        self.assertEqual((status, o["input_tokens"], eng.passes), (200, big + 1, [big + 1] * 2))
        eng.passes.clear()
        status, o = self.post(http_, "/v1/chat/completions", "x" * (big - 17 - over), max_tokens=2)
        self.assertEqual((status, eng.passes), (200, [big - 17] * 2), o)
        self.assertEqual([c[2] for c in eng.calls if c[0] == "prefill"], [big - 17])
        eng.passes.clear()
        status, o = self.post(http_, "/v1/chat/completions", "x" * (big - over))
        self.assertEqual((status, o["error"]["n_prompt_tokens"], eng.passes), (400, big, [big] * 2))

    def test_a_text_of_more_bytes_than_the_context_can_hold_is_not_tokenized(self) -> None:
        eng = _PassEngine(self.mk, ["ok"])
        srv, http_ = self.serve(eng, ctx=100)
        srv.token_bytes = 4  # (the vocabulary's longest token piece: 4 bytes; 400 bytes cannot fit 100 tokens)
        over = len(srv.render({"messages": [{"role": "user", "content": ""}]})[0])
        for content in ("x" * (401 - over), "é" * 200):  # (401 bytes of text; 200 characters, over 400 bytes)
            n_bytes = len(srv.render({"messages": [{"role": "user", "content": content}]})[0].encode())
            eng.passes.clear()
            status, o = self.post(http_, "/v1/chat/completions", content)
            self.assertEqual((status, o["error"]["type"], o["error"]["n_prompt_tokens"], eng.passes),
                             (400, "exceed_context_size_error", -(-n_bytes // 4), []))
            self.assertIn("(at least ", o["error"]["message"])
            status, o = self.post(http_, "/v1/chat/completions/input_tokens", content)  # (counted)
            self.assertEqual((status, o["input_tokens"]), (200, n_bytes))
        eng.passes.clear()
        status, o = self.post(http_, "/v1/chat/completions", "x" * (400 - over))  # (400 bytes: tokenized, then refused)
        self.assertEqual((status, o["error"]["n_prompt_tokens"], len(eng.passes)), (400, 400, 1))

    def test_a_piece_past_the_context_after_an_image(self) -> None:
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.args = _PassEngine(self.mk, []), types.SimpleNamespace(ctx=100)
        srv.vis_start, srv.vis_end, srv.img_pad = 1001, 1002, 1003
        srv.vision = mock.Mock()
        srv.vision.image.side_effect = lambda data, gone=None: _FakeImage("k", 2, 2)
        m, n = self.mk.MEDIA_MARKER, self.BIG
        with self.assertRaises(self.mk.ContextOverflow) as cm:  # (counted to the piece: the text, the image, the piece)
            srv.tokenize_prompt(f"ab{m}" + "x" * n, [b"png"])
        want = f"request (at least {2 + 6 + n} tokens) exceeds the available context size (100 tokens), try increasing it"
        self.assertEqual((cm.exception.n_prompt, str(cm.exception)), (2 + 6 + n, want))
        srv.vision.release.assert_called_once()
        self.assertEqual(srv.eng.passes, [2, n])
        self.assertEqual(len(srv.tokenize_prompt(f"ab{m}" + "x" * n, [b"png"], count=True)[0]), 2 + 6 + n)
        # the text bound leaves the media markers out (each image is tokens of its own) and decodes no image
        srv.token_bytes = 1
        srv.vision.image.reset_mock()
        self.assertEqual(len(srv.tokenize_prompt("x" * 40 + m + "y" * 30, [b"png"])[0]), 40 + 6 + 30)
        with self.assertRaises(self.mk.ContextOverflow) as cm:
            srv.tokenize_prompt("x" * 71 + m + "y" * 30, [b"png"])
        self.assertEqual(cm.exception.n_prompt, 101)
        srv.vision.image.assert_called_once()

    def test_the_longest_piece_is_read_at_load(self) -> None:
        lengths = {0: 3, 1: 128, 2: 300, 3: None, 4: 12}  # (300: longer than the first buffer; None: the library's error)

        def mk_piece(h, tok, buf, cap):
            n = lengths[tok]
            return -2 ** 31 if n is None else -n if n > cap else n
        eng = object.__new__(self.mk.Engine)
        eng.h, eng.n_vocab, eng._pieces, eng.tok_flags, eng._controls, eng._longest = 1, len(lengths), {}, False, None, None
        eng.L = types.SimpleNamespace(mk_piece=mk_piece, mk_is_eog=lambda h, tok: 0)
        self.assertEqual((eng.longest_piece(), eng._pieces), (300, {}))  # (no piece kept)

        class Gguf(_GgufEngine):
            def longest_piece(self):
                return 256
        args = types.SimpleNamespace(lib="libqwen38mk.so", model="test.gguf", ctx=100, draft=4, draft_vocab=None, kv="q8",
                                     no_mtp=False, mtp=None, mmproj=None, ck_every=0, ck_msgs=0, chat_template_src=None)
        for eng, want in ((Gguf(TEMPLATE), 256), (_GgufEngine(TEMPLATE), 0)):
            with mock.patch.object(self.mk, "Engine", lambda *a: eng):
                self.assertEqual(self.mk.Server(args).token_bytes, want)


class EngineMarshalTests(unittest.TestCase):
    """token arrays cross ctypes through array('i'): the C ints ctypes' own constructor makes, read back as the same list;
    Engine's calls pass and return them so (a fake library in place of libqwen38mk)"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def test_one_walk_of_the_vocabulary_gives_the_longest_piece_the_controls_and_the_end_tokens(self) -> None:
        # (one mk_piece, one mk_is_eog and one mk_token_attr call per id, in one pass, then none again)
        import ctypes
        pieces = {0: b"a", 1: b"<|c1|>", 2: b"x" * 300, 3: b"<unk>", 4: b"", 5: b"<|c1|>"}
        attrs = {1: 8, 3: 4 | 1, 4: 8, 5: 8, 6: -1}  # (control, unknown, control without text, a second <|c1|>, error)
        calls = []

        def mk_piece(h, tok, buf, cap):
            calls.append(("piece", tok))
            p = pieces.get(tok, b"ab")
            if len(p) > cap:
                return -len(p)
            ctypes.memmove(buf, p, len(p))
            return len(p)

        def mk_token_attr(h, tok):
            calls.append(("attr", tok))
            return attrs.get(tok, 2)

        def mk_is_eog(h, tok):
            calls.append(("eog", tok))
            return int(tok in (1, 6))

        class Lib(ctypes.CDLL):  # (a loaded library: the walk takes its exports by name, without argtypes)
            def __init__(self):
                self.mk_piece, self.mk_token_attr, self.mk_is_eog, self.raw = mk_piece, mk_token_attr, mk_is_eog, []

            def __getitem__(self, name):
                f = {"mk_piece": mk_piece, "mk_token_attr": mk_token_attr, "mk_is_eog": mk_is_eog}[name]

                def call(h, *a):
                    self.raw.append((name, type(h).__name__, h.value, *a[:1], *a[2:]))
                    return f(h, *a)
                return call

        want = (300, {"<|c1|>": 1, "<unk>": 3})
        # (each id's piece, end flag and attribute, then piece() of a control token: its text)
        walk = [c for t in range(8) for c in [("piece", t), ("eog", t), ("attr", t)] + ([("piece", t)] if t in (1, 3, 4, 5) else [])]
        for lib in (types.SimpleNamespace(mk_piece=mk_piece, mk_token_attr=mk_token_attr, mk_is_eog=mk_is_eog), Lib()):
            calls.clear()
            eng = object.__new__(self.mk.Engine)
            eng.L, eng.h, eng.n_vocab, eng.tok_flags, eng._pieces = lib, 77, 8, True, {}
            eng._controls = eng._longest = eng._eog = None
            self.assertEqual((eng.longest_piece(), eng.controls()), want)
            self.assertEqual(calls, walk)
            self.assertEqual(eng._pieces, {1: b"<|c1|>", 3: b"<unk>", 4: b"", 5: b"<|c1|>"})
            self.assertEqual((eng.longest_piece(), eng.controls(), calls), (*want, walk))  # (read once)
            self.assertEqual(([t for t in range(9) if eng.is_eog(t)], calls), ([1, 6], walk))  # (no call for a token)
            eng.n_vocab = 0  # (a library that does not tell its vocabulary's size: asked for each token)
            self.assertEqual((eng.is_eog(6), eng.is_eog(2), calls[len(walk):]), (True, False, [("eog", 6), ("eog", 2)]))
            del calls[len(walk):]
        self.assertEqual(lib.raw[:3], [("mk_piece", "c_void_p", 77, 0, 256), ("mk_is_eog", "c_void_p", 77, 0),
                                       ("mk_token_attr", "c_void_p", 77, 0)])
        self.assertEqual(len(lib.raw), 24)
        eng = object.__new__(self.mk.Engine)  # (a library without token attributes: no controls, the same longest)
        eng.L, eng.h, eng.n_vocab, eng.tok_flags, eng._pieces = Lib(), 77, 8, False, {}
        eng._controls = eng._longest = eng._eog = None
        self.assertEqual((eng.controls(), eng.longest_piece(), eng._pieces), ({}, 300, {}))

    def test_c_ints_and_ints(self) -> None:
        import ctypes
        import gc
        mk = self.mk
        for vals in ([], [0], [5, -1, 2 ** 31 - 1, -2 ** 31], list(range(100_000)), [248_319] * 3):
            a = mk.c_ints(vals)
            self.assertEqual(bytes(a), bytes((ctypes.c_int * len(vals))(*vals)), vals[:4])
            self.assertEqual((mk.ints(a, len(vals)), mk.ints(a, len(vals) // 2)), (vals, vals[:len(vals) // 2]))
            self.assertTrue(all(type(v) is int for v in mk.ints(a, len(vals))))
        for bad in ([2 ** 31], [-2 ** 31 - 1]):  # (ctypes' constructor would wrap them)
            with self.assertRaises(OverflowError):
                mk.c_ints(bad)
        a = mk.c_ints(list(range(1000)))
        gc.collect()
        self.assertEqual(list(a), list(range(1000)))  # (the ctypes array keeps its buffer alive)

    def test_a_piece_the_library_failed_to_give_is_asked_again(self) -> None:
        calls = []

        def mk_piece(h, tok, buf, cap):
            calls.append(tok)
            if len(calls) == 1:
                return -2 ** 31  # (an error: INT_MIN)
            buf.value = b"ok"
            return 2
        eng = object.__new__(self.mk.Engine)
        eng.h, eng._pieces, eng.L = 1, {}, types.SimpleNamespace(mk_piece=mk_piece)
        self.assertEqual([eng.piece(5), eng.piece(5), eng.piece(5)], [b"", b"ok", b"ok"])
        self.assertEqual(calls, [5, 5])  # (the error was not kept; the piece is)

    def test_a_text_past_2_gib_is_refused_before_the_tokenizer(self) -> None:
        class HugeBytes(bytes):
            def __len__(self):
                return 2 ** 31

        class Huge(str):  # (its UTF-8 is 2 GiB: an int length would wrap)
            def encode(self, *a):
                return HugeBytes()
        eng = object.__new__(self.mk.Engine)
        eng.h, eng.tok_flags = 1, False
        eng.L = types.SimpleNamespace(mk_tokenize=mock.Mock(side_effect=AssertionError("the library was called")))
        with self.assertRaises(self.mk.BadRequest) as cm:
            eng.tokenize(Huge("x"))
        self.assertIn("at most 2 GiB", str(cm.exception))

    def test_the_engine_passes_and_reads_token_arrays(self) -> None:
        seen, held = [], list(range(7, 70_007))

        def mk_sequence(h, out, n):
            if out is not None:
                for i in range(min(n, len(held))):
                    out[i] = held[i]
            return len(held)

        def mk_prefill_ck(h, arr, n, ck_at):
            seen.append(("prefill", list(arr[:n]), ck_at))
            return 42

        def mk_slot_begin2(h, slot, arr, n, *sp):
            seen.append(("slot_begin", slot, list(arr[:n])))
            return 3

        def mk_slot_sequence(h, slot, out, n):
            return mk_sequence(h, out, n)

        def mk_tokenize(h, b, nb, out, cap):
            ids = list(b)
            if cap < len(ids):
                return -len(ids)
            for i, v in enumerate(ids):
                out[i] = v
            return len(ids)

        eng = object.__new__(self.mk.Engine)
        eng.h, eng.pool, eng.tok_flags = 1, False, False
        eng.L = types.SimpleNamespace(mk_sequence=mk_sequence, mk_prefill_ck=mk_prefill_ck, mk_slot_begin2=mk_slot_begin2,
                                      mk_slot_sequence=mk_slot_sequence, mk_tokenize=mk_tokenize)
        self.assertEqual((eng.sequence(), eng.slot_sequence(2)), (held, held))
        held[:] = []
        self.assertEqual(eng.sequence(), [])
        toks = list(range(248_000, 248_320)) * 100
        self.assertEqual((eng.prefill(toks, 5), eng.slot_begin(1, toks, 0.0, 1.0, 20, 0.0, 0)), (42, 3))
        self.assertEqual(seen, [("prefill", toks, 5), ("slot_begin", 1, toks)])
        text = "tokens " * 5000
        self.assertEqual(eng.tokenize(text), list(text.encode()))


class ChatTemplateOptionTests(_HttpCase):
    UNSLOTH = (TEMPLATES / "qwen38_unsloth.jinja").read_bytes().decode()
    ORIGINAL = (TEMPLATES / "qwen38_original.jinja").read_bytes().decode()
    CALL = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}

    def _tmpdir(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        return t.name

    def _file(self, text, crlf=False, bom=False):
        p = Path(self._tmpdir()) / "t.jinja"
        p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + (text.replace("\n", "\r\n") if crlf else text).encode())
        return str(p)

    def _server(self, gguf_template, kind=None, value=None):
        """Server(args) as main builds it (mk.Engine replaced), the template option read by chat_template_source"""
        args = types.SimpleNamespace(lib="libqwen38mk.so", model="test.gguf", ctx=4096, draft=4, draft_vocab=None, kv="q8",
                                     no_mtp=False, mtp=None, mmproj=None, ck_every=0, ck_msgs=0, chat_template_src=None)
        if kind:
            args.chat_template_src = self.mk.chat_template_source(kind, value)
        with mock.patch.object(self.mk, "Engine", lambda *a: _GgufEngine(gguf_template)):
            srv = self.mk.Server(args)
        http_ = _Http(self.mk, srv)
        self.addCleanup(http_.close)
        return srv, http_

    def _post(self, http_, path, body):
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def _props(self, http_):
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
        c.request("GET", "/props")
        return json.loads(c.getresponse().read())

    def _prompt_of_last_prefill(self, eng):
        n = [c for c in eng.calls if c[0] == "prefill"][-1][2]
        return "".join(chr(t) for t in eng.seq[:n])  # (a character tokenizer; one request per server here)

    def test_the_file_replaces_the_gguf_template_everywhere(self) -> None:
        mine = ("{% for m in messages %}[{{ m.role }}]{{ m.content }}\n{% endfor %}"
                "{% if add_generation_prompt %}[assistant]{% endif %}")
        path = self._file(mine, crlf=True, bom=True)  # (a file saved on Windows: CRLF line ends and a BOM)
        srv, http_ = self._server(TEMPLATE, "file", path)
        self.assertEqual(srv.template_src, mine)
        self.assertEqual(self._props(http_)["chat_template"], mine)
        body = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
                "max_tokens": 5}
        prompt = "[system]Be brief.\n[user]hi\n[assistant]"
        self.assertEqual(self._post(http_, "/apply-template", body), (200, {"prompt": prompt}))
        self.assertEqual(self._post(http_, "/v1/chat/completions/input_tokens", body)[1]["input_tokens"], len(prompt))
        anth = {"model": "m", "system": "Be brief.", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}
        self.assertEqual(self._post(http_, "/v1/messages/count_tokens", anth), (200, {"input_tokens": len(prompt)}))
        status, o = self._post(http_, "/v1/chat/completions", body)
        self.assertEqual((status, o["choices"][0]["message"]["content"]), (200, "ok"))
        self.assertEqual(self._prompt_of_last_prefill(srv.eng), prompt)
        srv2, http2 = self._server(TEMPLATE, "file", path)
        status, o = self._post(http2, "/v1/messages", anth)
        self.assertEqual((status, o["content"]), (200, [{"type": "text", "text": "ok"}]))
        self.assertEqual(self._prompt_of_last_prefill(srv2.eng), prompt)
        # without the option: the GGUF's
        srv3, http3 = self._server(TEMPLATE)
        self.assertEqual((srv3.template_src, self._props(http3)["chat_template"]), (TEMPLATE, TEMPLATE))
        self.assertEqual(self._post(http3, "/apply-template", body)[1]["prompt"],
                         "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

    def test_requests_the_original_template_refuses_render_under_unsloths(self) -> None:
        """a fine-tune shipping Qwen's original template: 400s for a second system message and a turn with no user query;
        a request's reasoning_effort high, which that template refuses, is taken as xhigh, its highest (its
        chat_template_kwargs' high is the template's 400); with --chat-template-file of unsloth's template the same
        requests render. A developer message is a system message under either (llama-server's mapping for templates
        without <|channel|>)"""
        user = {"role": "user", "content": "hi"}
        dev = {"messages": [{"role": "developer", "content": "Be brief."}, user]}
        bodies = {
            "System message must be at the beginning": {"messages": [{"role": "system", "content": "a"},
                                                                      {"role": "system", "content": "b"}, user]},
            "No user query found": {"messages": [{"role": "system", "content": "s"},
                                                 {"role": "assistant", "content": "", "tool_calls": [self.CALL]},
                                                 {"role": "tool", "tool_call_id": "c1", "content": "host"}],
                                    "tools": TOOLS},
        }
        high = {"messages": [user], "reasoning_effort": "high"}
        srv, http_ = self._server(self.ORIGINAL)
        for why, body in bodies.items():
            status, o = self._post(http_, "/v1/chat/completions", {**body, "max_tokens": 5})
            self.assertEqual(status, 400, why)
            self.assertIn(why, o["error"]["message"])
        status, o = self._post(http_, "/apply-template", high)
        self.assertEqual(status, 200, o)
        self.assertIn("Reasoning effort is set to xhigh", o["prompt"])
        self.assertEqual(o, self._post(http_, "/apply-template", {**high, "reasoning_effort": "xhigh"})[1])
        self.assertEqual(srv.effort_high, "xhigh")
        self.assertEqual(self._post(http_, "/v1/chat/completions", {**high, "max_tokens": 5})[0], 200)
        resp = {"model": "m", "input": "hi", "reasoning": {"effort": "high"}, "max_output_tokens": 5}
        self.assertEqual(self._post(http_, "/v1/responses", resp)[0], 200)
        status, o = self._post(http_, "/apply-template", {"messages": [user],
                                                           "chat_template_kwargs": {"reasoning_effort": "high"}})
        self.assertEqual(status, 400, o)
        self.assertIn("Unexpected reasoning effort high", o["error"]["message"])
        bodies["reasoning_effort high"] = high
        status, o = self._post(http_, "/v1/chat/completions", {**dev, "max_tokens": 5})
        self.assertEqual(status, 200, o)
        as_system = {"messages": [{"role": "system", "content": "Be brief."}, user]}
        self.assertEqual(self._post(http_, "/apply-template", dev)[1]["prompt"],
                         self._post(http_, "/apply-template", as_system)[1]["prompt"])
        srv, http_ = self._server(self.ORIGINAL, "file", str(TEMPLATES / "qwen38_unsloth.jinja"))
        self.assertEqual(self._props(http_)["chat_template"], self.UNSLOTH)
        for why, body in bodies.items():
            status, o = self._post(http_, "/apply-template", body)
            self.assertEqual(status, 200, why)
            self.assertTrue(o["prompt"].endswith("<|im_start|>assistant\n<think>\n"), why)
        p = self._post(http_, "/apply-template", dev)[1]["prompt"]
        self.assertTrue(p.startswith("<|im_start|>system\n") and "Be brief.<|im_end|>" in p, p)  # (developer = system)
        p = self._post(http_, "/apply-template", high)[1]["prompt"]
        self.assertIn("Reasoning effort is set to xhigh", p)  # (unsloth's template maps high to xhigh)
        self.assertEqual(srv.effort_high, "high")  # (so the server hands it high)
        status, o = self._post(http_, "/v1/chat/completions", {**bodies["No user query found"], "max_tokens": 5})
        self.assertEqual(status, 200, o)
        _, http_ = self._server("{% for m in messages %}{{ m.content }}{% endfor %}[{{ reasoning_effort }}]")
        self.assertEqual(self._post(http_, "/apply-template", high)[1]["prompt"], "hi[high]")  # (a template with high)
        # (a template with GPT-OSS's channels has a developer role of its own: the message keeps it, as in llama-server)
        _, http_ = self._server("{# <|channel|> #}{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}")
        self.assertEqual(self._post(http_, "/apply-template", dev)[1]["prompt"], "<|developer|>Be brief.<|user|>hi")

    def test_a_template_that_fails_on_the_requests_data_is_a_400(self) -> None:
        # (the template's own Python error, e.g. a value it concatenates of another type: the request's fault, not a 500)
        _, http_ = self._server("{% if tools %}{{ tools[0] + 1 }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}")
        status, o = self._post(http_, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                                "tools": TOOLS, "max_tokens": 5})
        self.assertEqual(status, 400, o)
        self.assertIn("chat template: TypeError", o["error"]["message"])

    def test_preserve_thinking_and_a_null_effort(self) -> None:
        """preserve_thinking is true, false or null (another value: a 400, a startup error), and a null of it or of
        reasoning_effort is the key left out: the earlier turns' thinking stays, the effort is the default under it"""
        srv, http_ = self._server(self.UNSLOTH)
        turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "earlier"},
                 {"role": "user", "content": "c"}]
        anth = [turns[0], {"role": "assistant", "content": [{"type": "thinking", "thinking": "earlier", "signature": ""},
                                                            {"type": "text", "text": "b"}]}, turns[2]]
        for v in ("false", "true", 0, 1, 0.5, [], {}):
            kw = {"chat_template_kwargs": {"preserve_thinking": v}}
            for path, body in (("/v1/chat/completions", {"messages": turns, **kw}), ("/apply-template", {"messages": turns, **kw}),
                               ("/v1/chat/completions/input_tokens", {"messages": turns, **kw}),
                               ("/v1/messages", {"max_tokens": 5, "messages": anth, **kw}), ("/v1/responses", {"input": "hi", **kw})):
                status, o = self._post(http_, path, body)
                self.assertEqual(status, 400, (path, v, o))
                self.assertIn("chat_template_kwargs.preserve_thinking must be true, false or null, not a", o["error"]["message"])

        def prompt(**body):
            status, o = self._post(http_, "/apply-template", {"messages": turns, **body})
            self.assertEqual(status, 200, o)
            return o["prompt"]
        absent = prompt()
        self.assertIn("<think>\nearlier\n</think>", absent)
        self.assertNotIn("earlier", prompt(chat_template_kwargs={"preserve_thinking": False}))
        for kw in ({"preserve_thinking": None}, {"reasoning_effort": None}, {"preserve_thinking": None, "reasoning_effort": None,
                                                                             "enable_thinking": None}, {"preserve_thinking": True}):
            self.assertEqual(prompt(chat_template_kwargs=kw), absent, kw)
        self.assertEqual(prompt(chat_template_kwargs={"reasoning_effort": None}, reasoning_effort="low"), prompt(reasoning_effort="low"))
        srv.args.chat_template_kwargs = {"preserve_thinking": False, "reasoning_effort": "low"}  # (--chat-template-kwargs)
        self.assertEqual(prompt(chat_template_kwargs={"preserve_thinking": None, "reasoning_effort": None}), prompt())
        for v in ('"false"', "0"):
            code, err, _ = self._main("--chat-template-kwargs", '{"preserve_thinking": %s}' % v)
            self.assertEqual(code, 2, v)
            self.assertIn("--chat-template-kwargs: preserve_thinking must be true, false or null, not a", err)
        with mock.patch.object(self.mk, "log") as log:
            self.assertEqual(self._main("--chat-template-kwargs", '{"preserve_thinking": null, "reasoning_effort": null}')[0], None)
        self.assertIn(mock.call("chat template kwargs: {} (under each request's)"), log.call_args_list)

    def test_enable_thinking_is_true_false_or_null(self) -> None:
        """chat_template_kwargs' enable_thinking of another type ("false", 0, ...: Qwen3.8's template would think without
        the effort's instruction) is a 400 naming the field on every route that renders, and in --chat-template-kwargs /
        MK_CHAT_TEMPLATE_KWARGS a startup error; null is the key left out, so what lies under it decides"""
        srv, http_ = self._server(self.UNSLOTH)
        user = [{"role": "user", "content": "hi"}]
        for v in ("false", "true", 0, 1, 0.5, [], {}):
            kw = {"chat_template_kwargs": {"enable_thinking": v}}
            for path, body in (("/v1/chat/completions", {"messages": user, "max_tokens": 5, **kw}),
                               ("/apply-template", {"messages": user, **kw}),
                               ("/v1/chat/completions/input_tokens", {"messages": user, **kw}),
                               ("/v1/messages", {"model": "m", "max_tokens": 5, "messages": user, **kw}),
                               ("/v1/messages/count_tokens", {"model": "m", "messages": user, **kw}),
                               ("/v1/responses", {"model": "m", "input": "hi", **kw})):
                status, o = self._post(http_, path, body)
                self.assertEqual(status, 400, (path, v, o))
                self.assertIn("chat_template_kwargs.enable_thinking must be true, false or null, not a",
                              o["error"]["message"], (path, v))
        def prompt(kw):
            return self._post(http_, "/apply-template", {"messages": user, "chat_template_kwargs": kw})
        for v, think in ((True, True), (False, False)):
            status, o = prompt({"enable_thinking": v})
            self.assertEqual((status, o["prompt"].endswith("<think>\n")), (200, think), v)
        absent = prompt({})
        self.assertEqual(prompt({"enable_thinking": None}), absent)  # (not the template's own reading of null)
        self.assertIn("Reasoning effort is set to", absent[1]["prompt"])
        status, o = self._post(http_, "/v1/chat/completions", {"messages": user, "max_tokens": 5,
                                                                "chat_template_kwargs": {"enable_thinking": None}})
        self.assertEqual(status, 200, o)
        null = {"chat_template_kwargs": {"enable_thinking": None}}
        off = prompt({"enable_thinking": False})[1]["prompt"]
        no_think = [{"role": "user", "content": "hi /no_think"}]
        for body in ({"messages": user, "reasoning_effort": "none", **null}, {"messages": no_think, **null}):
            status, o = self._post(http_, "/apply-template", body)
            self.assertEqual((status, o["prompt"].endswith("<think>\n")), (200, False), body)
        srv.args.chat_template_kwargs = {"enable_thinking": False}  # (as main leaves --chat-template-kwargs)
        self.assertEqual(self._post(http_, "/apply-template", {"messages": user, **null}), (200, {"prompt": off}))
        srv.args.chat_template_kwargs = None
        def count(body):
            return self._post(http_, "/v1/messages/count_tokens", {"model": "m", "messages": user, **body})
        on = {"thinking": {"type": "enabled"}}
        self.assertEqual(count({**on, **null}), count(on))  # (Anthropic's thinking decides, with its effort line)
        self.assertEqual(count(null), count({}))
        self.assertNotEqual(count(on), count({}))
        for v in ('"false"', "0", "[]"):
            code, err, _ = self._main("--chat-template-kwargs", '{"enable_thinking": %s}' % v)
            self.assertEqual(code, 2, v)
            self.assertIn("--chat-template-kwargs: enable_thinking must be true, false or null, not a", err)
            with mock.patch.dict(os.environ, {"MK_CHAT_TEMPLATE_KWARGS": '{"enable_thinking": %s}' % v}):
                self.assertEqual(self._main()[0], 2, v)
        for v, used in (("false", '{"enable_thinking": false}'), ("null", "{}")):
            with mock.patch.object(self.mk, "log") as log:
                self.assertEqual(self._main("--chat-template-kwargs", '{"enable_thinking": %s}' % v)[0], None, v)
            self.assertIn(mock.call(f"chat template kwargs: {used} (under each request's)"), log.call_args_list)

    def test_the_gguf_template_as_a_file_renders_byte_identical_prompts(self) -> None:
        """the GGUF's own template given as a file (written with CRLF line ends, as an extraction on Windows writes it):
        every prompt is byte-identical to the one rendered from the GGUF"""
        gguf, _ = self._server(self.UNSLOTH)
        filed, http_ = self._server(self.UNSLOTH, "file", self._file(self.UNSLOTH, crlf=True))
        self.assertEqual((filed.template_src, self._props(http_)["chat_template"]), (self.UNSLOTH, self.UNSLOTH))
        user, sys_ = {"role": "user", "content": "What is 2+2?"}, {"role": "system", "content": "Be brief."}
        turn = [sys_, user, {"role": "assistant", "content": "4", "reasoning_content": "Add them."},
                {"role": "user", "content": "And 3+3?"}]
        tool_turn = [user, {"role": "assistant", "content": "Let me look.", "tool_calls": [self.CALL]},
                     {"role": "tool", "tool_call_id": "c1", "content": "box"}]
        bodies = [{"messages": [user]}, {"messages": turn},
                  {"messages": turn, "chat_template_kwargs": {"preserve_thinking": False}},
                  {"messages": [sys_, user], "chat_template_kwargs": {"enable_thinking": False}},
                  {"messages": tool_turn, "tools": TOOLS}]
        bodies += [{"messages": turn, "reasoning_effort": e} for e in ("none", "minimal", "low", "medium", "high", "xhigh")]
        bodies.append(self.mk.anthropic_to_chat({"system": "Be brief.", "max_tokens": 5,
                                                 "thinking": {"type": "enabled", "budget_tokens": 64},
                                                 "messages": [{"role": "user", "content": "hi"}]}))
        for body in bodies:
            self.assertEqual(filed.render(body), gguf.render(body), body)

    def test_a_gguf_without_a_template_gets_chatml_and_chatml_is_built_in(self) -> None:
        srv, http_ = self._server("")
        self.assertEqual(srv.template_src, self.mk.CHATML_TEMPLATE)
        chatml, hi = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self._post(http_, "/apply-template", hi)[1]["prompt"], chatml)
        srv, http_ = self._server(self.UNSLOTH, "inline", "chatml")
        self.assertEqual(self._props(http_)["chat_template"], self.mk.CHATML_TEMPLATE)
        self.assertEqual(self._post(http_, "/apply-template", hi)[1]["prompt"], chatml)
        srv, _ = self._server(self.UNSLOTH, "inline", TEMPLATE)  # (Jinja source inline)
        self.assertEqual(srv.template_src, TEMPLATE)

    def _main(self, *argv):
        """mk.main() with these options up to the point where it opens the port (HTTPServer stops it there); returns
        (exit code or None if it got there, stderr, the chat_template_source calls)"""
        class Reached(Exception):
            pass
        err = io.StringIO()
        spy = mock.Mock(wraps=self.mk.chat_template_source)
        with mock.patch.object(sys, "argv", ["mk_server.py", "-m", "test.gguf", *argv]), \
                mock.patch.object(self.mk, "HTTPServer", side_effect=Reached), \
                mock.patch.object(self.mk, "chat_template_source", spy), contextlib.redirect_stderr(err):
            try:
                self.mk.main()
            except SystemExit as e:
                return e.code, err.getvalue(), spy.call_args_list
            except Reached:
                return None, err.getvalue(), spy.call_args_list
        self.fail("main() returned")

    def test_startup_errors_name_the_problem_before_the_port_opens(self) -> None:
        d = Path(self._tmpdir())
        (d / "syntax.jinja").write_text("{% for m in messages %}{{ m.content }}", encoding="utf-8")
        (d / "raises.jinja").write_text("{{ raise_exception('no system messages here') }}", encoding="utf-8")
        (d / "latin1.jinja").write_bytes("{{ messages }} caf\xe9".encode("latin-1"))
        (d / "ok.jinja").write_text(TEMPLATE, encoding="utf-8")
        cases = [(("--chat-template-file", str(d / "missing.jinja")), "--chat-template-file: cannot read"),
                 (("--chat-template-file", str(d / "syntax.jinja")), "does not compile"),
                 (("--chat-template-file", str(d / "raises.jinja")), "no system messages here"),
                 (("--chat-template-file", str(d / "latin1.jinja")), "is not UTF-8"),
                 (("--chat-template", "llama3"), "the only built-in name is chatml"),
                 (("--chat-template", "{{ nope("), "--chat-template: the template does not compile"),
                 (("--chat-template", "chatml", "--chat-template-file", str(d / "syntax.jinja")), "does not compile")]
        for argv, want in cases:
            code, err, _ = self._main(*argv)
            self.assertEqual(code, 2, argv)
            self.assertIn(want, err, argv)
        # the last of the two options wins (one setting, as in llama-server)
        code, err, calls = self._main("--chat-template-file", str(d / "syntax.jinja"), "--chat-template", "chatml")
        self.assertEqual((code, [c.args for c in calls]), (None, [("inline", "chatml")]), err)
        code, err, calls = self._main("--chat-template", "llama3", "--chat-template-file", str(d / "ok.jinja"))
        self.assertEqual((code, [c.args for c in calls]), (None, [("file", str(d / "ok.jinja"))]), err)
        self.assertIn("chat template: " + str(d / "ok.jinja"), err)
        self.assertEqual(self._main()[0:3:2], (None, []))  # (no option: the GGUF's, nothing read)

    def test_a_jinja2_with_known_sandbox_escapes_is_a_warning_not_a_refusal(self) -> None:
        import jinja2
        for v, ok in (("3.1.5", False), ("3.1.2", False), ("3.0.3", False), ("2.11.3", False), ("", False),
                      ("3.1.6", True), ("3.1.6+dfsg", True), ("3.1.10", True), ("3.2", True), ("4.0.0rc1", True)):
            with mock.patch.object(jinja2, "__version__", v):
                self.assertEqual(self.mk.jinja2_too_old() is None, ok, v)
        with mock.patch.object(jinja2, "__version__", "3.1.5"):
            self.assertIn("CVE-2024-56326", self.mk.jinja2_too_old())
            self.assertIn("pip install -U", self.mk.jinja2_too_old())
            self.assertEqual(self._main("--chat-template", "chatml")[0], None)  # (it starts)
            self.assertIn("Hi", self.mk.make_template(TEMPLATE).render(messages=[{"role": "user", "content": "Hi"}]))

    def test_lookup_puts_copy_1_ahead_of_mk_policy(self) -> None:
        """--lookup / MK_LOOKUP=1: the engine reads MK_POLICY at construction; copy=1 goes first, so the user's own keys
        (ctail, cmin, even copy=0) still apply; without it MK_POLICY is left as it was"""
        clean = {k: v for k, v in os.environ.items() if k not in ("MK_POLICY", "MK_LOOKUP")}
        for env, argv, want in (({}, (), None), ({}, ("--lookup",), "copy=1"),
                                ({"MK_POLICY": "ctail=2"}, ("--lookup",), "copy=1,ctail=2"),
                                ({"MK_LOOKUP": "1", "MK_POLICY": "dq4=0"}, (), "copy=1,dq4=0"),
                                ({"MK_LOOKUP": "0", "MK_POLICY": "ctail=2"}, (), "ctail=2")):
            with mock.patch.dict(os.environ, {**clean, **env}, clear=True):
                code, err, _ = self._main(*argv)
                self.assertEqual((code, os.environ.get("MK_POLICY")), (None, want), (env, argv, err))
                self.assertEqual("lookup drafts on" in err, want is not None and "copy=1" in want, (env, argv))

    def test_a_context_of_0_without_agents_is_refused_before_the_port_opens(self) -> None:
        clean = {k: v for k, v in os.environ.items() if k not in ("MK_AGENTS", "MK_CK_SLOTS", "MK_PF_CAP", "MK_EXACT")}
        with mock.patch.dict(os.environ, clean, clear=True):  # (main() sets --agents' variables)
            for argv in (("-c", "0"), ("-c", "-5"), ("--ctx", "0")):
                code, err, _ = self._main(*argv)
                self.assertEqual(code, 2, argv)
                self.assertIn("--ctx: expected positions > 0", err)
            self.assertEqual(self._main("-c", "4096")[0], None)
            self.assertEqual(self._main("--agents", "2", "-c", "0")[0], None)  # (the slots' "most that fit")

    def _started(self, *argv, env=None):
        """stderr of mk.main() with these options (--plain) through its startup lines, its HTTPServer and Server fakes:
        serving ends at once (a Ctrl+C)"""
        class Httpd:
            def __init__(self, *a):
                self.RequestHandlerClass = None

            def serve_forever(self):
                raise KeyboardInterrupt

            def shutdown(self):
                pass

            def server_close(self):
                pass
        keys = ("MK_TIMEOUT_S", "MK_REQUEST_TIMEOUT_S", "MK_CORS_ORIGINS", "MK_API_KEY", "MK_ALLOW_HOSTS", "MK_AGENTS")
        clean = {k: v for k, v in os.environ.items() if k not in keys}
        err = io.StringIO()
        with mock.patch.dict(os.environ, {**clean, **(env or {})}, clear=True), \
                mock.patch.object(sys, "argv", ["mk_server.py", "-m", "test.gguf", "--plain", *argv]), \
                mock.patch.object(self.mk, "HTTPServer", Httpd), mock.patch.object(self.mk, "Server", mock.Mock()), \
                mock.patch.object(self.mk, "SlotServer", mock.Mock()), \
                mock.patch.object(self.mk.GatedHandler, "timeout", self.mk.GatedHandler.timeout), \
                mock.patch.object(self.mk, "REQUEST_TIMEOUT_S", self.mk.REQUEST_TIMEOUT_S), contextlib.redirect_stderr(err):
            self.mk.main()  # (main() sets the two limits: put back for the other tests)
        return err.getvalue()

    def test_stall_limits_off_and_a_null_cors_origin_are_startup_warnings(self) -> None:
        quiet = self._started()
        self.assertNotIn("warning:", quiet)
        out = self._started("--cors-origin", "null", env={"MK_TIMEOUT_S": "0", "MK_REQUEST_TIMEOUT_S": "0"})
        for line in ("warning: --cors-origin null: sandboxed iframes and data: / file: pages of any site may call the server",
                     "warning: MK_TIMEOUT_S=0: a connection that sends and takes nothing is never closed",
                     "warning: MK_REQUEST_TIMEOUT_S=0: a request may take any time to arrive"):
            self.assertIn(line, out)
        self.assertNotIn("warning: --cors-origin", self._started("--cors-origin", "http://localhost:3000"))

    def test_a_malformed_gguf_header_is_unreadable_not_a_traceback(self) -> None:
        import struct
        d = Path(self._tmpdir())
        head = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        files = {"key past memory": head + struct.pack("<Q", 2 ** 62),
                 "arrays nested 5000 deep": head + struct.pack("<Q", 1) + b"a" + struct.pack("<I", 9)
                 + struct.pack("<IQ", 9, 1) * 5000 + struct.pack("<IQ", 0, 1) + b"\0",
                 "a string past any offset": head + struct.pack("<Q", 1) + b"a" + struct.pack("<IQ", 8, 2 ** 64 - 1)}
        for name, data in files.items():
            p = d / "bad.gguf"
            p.write_bytes(data)
            self.assertEqual(self.mk.gguf_text_limits(str(p)), (None, None), name)

    def test_the_pool_has_ten_slots_and_with_agents_one_for_the_engines_own_sequence(self) -> None:
        # (its 1024 positions run the warm-up only; each slot has a pool of its own, MK_SLOT_CK)
        keys = ("MK_CK_SLOTS", "MK_PF_CAP", "MK_EXACT")
        clean = {k: v for k, v in os.environ.items() if k not in keys}
        for argv, preset, want in ((("--agents", "2"), None, "1"), (("--parallel", "2"), None, "1"),
                                   (("--agents", "2"), "4", "4"), ((), None, "10"), ((), "12", "12")):
            with mock.patch.dict(os.environ, {**clean, **({"MK_CK_SLOTS": preset} if preset else {})}, clear=True):
                code, err, _ = self._main(*argv)
                self.assertEqual((code, os.environ.get("MK_CK_SLOTS")), (None, want), (argv, preset, err))
                # (MK_AGENTS: the engine's load lines leave out its own warm-up sequence's KV cache)
                self.assertEqual(os.environ.get("MK_AGENTS"), "2" if argv else None, argv)
        with mock.patch.dict(os.environ, {**clean, "MK_AGENTS": "4"}, clear=True):  # (a shell's, overruled by the option)
            self.assertIsNone(self._main("--agents", "0")[0])
            self.assertNotIn("MK_AGENTS", os.environ)

    def test_v_turns_the_details_on_for_the_server_and_the_engine(self) -> None:
        clean = {k: v for k, v in os.environ.items() if k not in ("MK_VERBOSE", "MK_AGENTS")}
        for argv, env, want in (((), {}, (None, False)), (("-v",), {}, ("1", True)), (("--verbose",), {}, ("1", True)),
                                ((), {"MK_VERBOSE": "1"}, ("1", True)), ((), {"MK_VERBOSE": "0"}, ("0", False))):
            with mock.patch.dict(os.environ, {**clean, **env}, clear=True), mock.patch.object(self.mk, "VERBOSE", False):
                code, err, _ = self._main(*argv)
                self.assertEqual((code, os.environ.get("MK_VERBOSE"), self.mk.VERBOSE), (None, *want), (argv, env, err))

    def test_sampling_options_are_the_defaults_under_each_requests_own(self) -> None:
        lim = self.mk.mk_limits
        names = ("DEF_TEMP", "DEF_TOP_P", "DEF_TOP_K", "DEF_MIN_P")
        preset = tuple(getattr(lim, k) for k in names)

        def sampled(body):
            srv = object.__new__(self.mk.Server)
            srv.eng, srv.warned = _FakeSamplingEngine(), set()
            srv.sampling({"seed": 1, **body})
            return srv.eng.sampling[:4]
        with mock.patch.multiple(lim, **dict(zip(names, preset))):  # (main() rebinds them: put back for the other tests)
            for argv, want in ((("--temp", "-0.1"), "--temp"), (("--temp", "nan"), "--temp"), (("--temp", "inf"), "--temp"),
                               (("--top-p", "0"), "--top-p"), (("--top-p", "1.5"), "--top-p"), (("--top-p", "nan"), "--top-p"),
                               (("--top-k", str(self.mk.TOPK_MAX + 1)), "--top-k"), (("--min-p", "-0.1"), "--min-p"),
                               (("--min-p", "1.5"), "--min-p"), (("--min-p", "nan"), "--min-p")):
                code, err, _ = self._main(*argv)
                self.assertEqual(code, 2, argv)
                self.assertIn(want + ": ", err, argv)
                self.assertEqual(tuple(getattr(lim, k) for k in names), preset, argv)
            code, err, _ = self._main()
            self.assertEqual((code, tuple(getattr(lim, k) for k in names)), (None, preset), err)
            self.assertNotIn("sampling defaults", err)
            code, err, _ = self._main("--temp", "0.6", "--top-p", "0.8", "--top-k", "0", "--min-p", "0.05")
            self.assertIsNone(code, err)
            self.assertIn("sampling defaults: temp 0.6 top_p 0.8 top_k 0 min_p 0.05", err)
            self.assertEqual(sampled({}), (0.6, 0.8, self.mk.TOPK_MAX, 0.05))  # (top_k 0: off, the engine's maximum)
            self.assertEqual(sampled({"temperature": 0.2, "top_k": 5}), (0.2, 0.8, 5, 0.05))
            r = self.mk.response_object("r", 0, {}, "m", "completed", [])
            self.assertEqual((r["temperature"], r["top_p"]), (0.6, 0.8))
            code, err, _ = self._main("--temp", "0")
            self.assertIsNone(code, err)
            self.assertEqual(sampled({})[0], 0.0)  # (greedy unless the request sends a temperature)
            self.assertEqual(sampled({"temperature": 0.7})[0], 0.7)
        self.assertEqual(tuple(getattr(lim, k) for k in names), preset)


# === con: the console (log lines with request numbers, the live status line) ===
class _Tty(io.StringIO):
    def isatty(self):
        return True


def _screen(out):
    """what a terminal shows after `out`: a carriage return goes back to the start of the row, a newline starts one"""
    rows, col = [[]], 0
    for ch in out:
        if ch == "\r":
            col = 0
        elif ch == "\n":
            rows.append([])
            col = 0
        else:
            row = rows[-1]
            if col < len(row):
                row[col] = ch
            else:
                row.append(ch)
            col += 1
    return ["".join(r).rstrip() for r in rows]


class ConsoleTests(unittest.TestCase):
    IM = 1

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _run(self, stream, steps, columns=120):
        con = self.mk.Console()
        with mock.patch.object(sys, "stderr", stream), \
                mock.patch.object(self.mk.shutil, "get_terminal_size", return_value=types.SimpleNamespace(columns=columns)):
            for kind, text in steps:
                (con.line if kind == "line" else con.status)(text)
        return stream.getvalue()

    def test_off_a_terminal_only_the_log_lines_are_written(self) -> None:
        out = self._run(io.StringIO(), [("status", "#1 prefill"), ("line", "a"), ("status", "#1 decoding"), ("line", "b"),
                                        ("status", "")])
        self.assertEqual(out, "a\nb\n")

    def test_on_a_terminal_the_status_line_is_rewritten_in_place_under_the_log_lines(self) -> None:
        steps = [("status", "#1 prefill 10 / 100 tok"), ("status", "#1 prefill 50 / 100 tok"), ("line", "[mk-server] #1 prompt"),
                 ("status", "#1 decoding")]
        out = self._run(_Tty(), steps)
        self.assertEqual(_screen(out), ["[mk-server] #1 prompt", "#1 decoding"])  # (the shorter text padded over)
        self.assertNotIn("\x1b", out)  # (no escape sequences: any console)
        out = self._run(_Tty(), steps + [("line", "[mk-server] #1 reply"), ("status", "")])
        self.assertEqual(_screen(out), ["[mk-server] #1 prompt", "[mk-server] #1 reply", ""])

    def test_the_status_line_is_cut_to_the_terminal_width(self) -> None:
        text = "#1 prefill 123,456 / 200,000 tok (61%), 1,600 tok/s"
        out = self._run(_Tty(), [("status", text)], columns=30)
        self.assertEqual(_screen(out), [text[:29].rstrip()])  # (a full row would wrap, and \r returns to its last row only)
        self.assertLessEqual(max(len(seg) for seg in out.split("\r")), 29)

    def _server(self, every):
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.im_start = _FakeEngine(), self.IM
        srv.args = mock.Mock(ck_every=every, ck_msgs=1)
        return srv

    def test_the_prompt_line_says_how_the_cache_was_used(self) -> None:
        IM = self.IM
        first = [IM, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, IM, 5, 5, IM, 9, 9]
        srv = self._server(8)
        srv.load_prompt(first)
        self.assertEqual(srv.cache_note, "nothing cached")
        srv.load_prompt(srv.eng.sequence() + [IM, 6, IM, 9])
        self.assertEqual(srv.cache_note, "the prompt matches 19 of the 19 cached tok: continued from there")
        srv = self._server(8)
        srv.load_prompt(first)
        srv.eng.dn_c = len(srv.eng.seq) + 5  # (decoding went on: no append)
        srv.load_prompt(first[:14] + [6, 6, IM, 9, 9])
        self.assertEqual(srv.cache_note, "the prompt matches 14 of the 19 cached tok: resumed at the checkpoint at 12")
        srv = self._server(0)
        srv.load_prompt([IM, 5, 5, IM, 9])
        srv.eng.dn_c += 3
        srv.load_prompt([IM, 6, 6, IM, 9])
        # (a template's opening in common: not a miss)
        self.assertEqual(srv.cache_note, "nothing reused: the prompt matches 1 of the 6 cached tok")
        srv = self._server(0)
        srv.load_prompt([IM] + [5] * 300 + [IM, 9])
        srv.eng.dn_c += 3
        srv.load_prompt([IM] + [5] * 280 + [6] * 20 + [IM, 9])
        # (MISS_MIN tokens or more in common, none reused: the miss is named)
        self.assertEqual(srv.cache_note, "CACHE MISS: the prompt matches 281 of the 304 cached tok, no checkpoint before that")

    def test_progress_texts(self) -> None:
        srv = object.__new__(self.mk.Server)
        srv.rid = 3
        self.assertEqual(srv.prefill_text(100, (40, 100), 2.0), "#3 prefill 40 / 100 tok (40%), 20 tok/s, ~3.00 s left | 2.00 s")
        self.assertEqual(srv.prefill_text(100, (0, 100), 0.3), "#3 prefill 0 / 100 tok (0%) | 0.30 s")
        for prog in (None, (0, 0)):  # (a library without mk_prefill_progress; a prefill without a batched part)
            self.assertEqual(srv.prefill_text(100, prog, 1.5), "#3 prefill 100 tok | 1.50 s")
        self.assertEqual(srv.decode_text(120, {"thinking": 100, "answer": 19, "tool call": 0}, 40, 119, 1.2),
                         "#3 decoding 120 tok, 100.0 tok/s, 3.0 tok/cycle | thinking 100, answer 19 | 1.20 s")
        self.assertEqual([self.mk.secs(s) for s in (0.4, 12.34, 125)], ["0.40 s", "12.3 s", "2 min 05 s"])

    def test_the_engine_reads_the_librarys_progress_counters(self) -> None:
        eng = object.__new__(self.mk.Engine)
        eng.h, eng._progress = None, True

        def prog(h, done, total):  # (ctypes.byref arguments: ._obj is the c_int)
            done._obj.value, total._obj.value = 5, 9
        eng.L = types.SimpleNamespace(mk_prefill_progress=prog)
        self.assertEqual(eng.prefill_progress(), (5, 9))
        eng._progress = False  # (a library without mk_prefill_progress)
        self.assertIsNone(eng.prefill_progress())

    def test_a_reset_connection_is_not_reported_other_errors_are(self) -> None:
        httpd = object.__new__(self.mk.HTTPServer)

        def report(exc):
            err = io.StringIO()
            with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
                try:
                    raise exc
                except Exception:
                    httpd.handle_error(None, ("127.0.0.1", 5))
            return err.getvalue()
        for e in (ConnectionResetError(10054, "reset"), ConnectionAbortedError(), BrokenPipeError(),
                  OSError(errno.EHOSTUNREACH, "No route to host")):  # (what a keepalive's failure reads as on a LAN)
            self.assertEqual(report(e), "", e)
        out = report(ValueError("boom"))
        self.assertIn("error on the connection from ('127.0.0.1', 5)", out)
        self.assertIn("ValueError: boom", out)


class FailingLogTests(_HttpCase):
    """a log write that fails (a full disk, the reader of a pipe gone, a closed stream) loses its line only"""

    class Broken(io.StringIO):
        def __init__(self, exc, tty):
            super().__init__()
            self.exc, self.tty, self.tries = exc, tty, 0

        def isatty(self):
            return self.tty

        def write(self, s):
            self.tries += 1
            raise self.exc

    def test_requests_are_answered_and_connections_accepted(self) -> None:
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        for exc in (BrokenPipeError(32, "Broken pipe"), OSError(28, "No space left on device"), OSError(22, "Invalid argument"),
                    ValueError("I/O operation on closed file")):
            for tty in (False, True):
                err = self.Broken(exc, tty)
                srv, http_ = self.serve(_ScriptEngine(["ok"]))
                with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
                    for _ in range(2):
                        status, data = http_.post(body)
                        self.assertEqual((status, json.loads(data)["choices"][0]["message"]["content"]), (200, "ok"), exc)
                    self.assertTrue(http_.raw(_request({**body, "stream": True}), until=b"0\r\n\r\n").endswith(b"0\r\n\r\n"))
                    self.assertEqual(http_.post({"messages": 5})[0], 400)
                    # past MK_MAX_CONNECTIONS, and a connection without a thread: the accept loop logs and goes on
                    full = types.SimpleNamespace(acquire=lambda blocking: False, release=lambda: None)
                    slots, http_.httpd.slots = http_.httpd.slots, full
                    self.assertIn(b" 503 ", http_.raw(b"").split(b"\r\n")[0])  # (answered as it is accepted)
                    http_.httpd.slots = slots
                    with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
                        with self.assertRaises((ConnectionError, http.client.HTTPException)):
                            http_.post(body)
                    self.assertEqual(http_.post(body)[0], 200, exc)
                self.assertGreater(err.tries, 5)
                self.assertEqual(srv.counters()["requests_failed"], 0)


class ConsoleHttpTests(_HttpCase):
    def _log(self, fn, stream=None):
        err = io.StringIO() if stream is None else stream
        with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
            fn()
        return err.getvalue()

    def test_each_request_logs_what_it_is_its_prompt_and_its_reply(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["a", "b"]))
        msgs = [{"role": "user", "content": "hi"}]

        def run():
            self.assertEqual(http_.post({"messages": msgs, "model": "m1", "max_tokens": 8})[0], 200)
            more = msgs + [{"role": "assistant", "content": "ab"}, {"role": "user", "content": "more"}]
            self.assertEqual(http_.post({"messages": more, "stream": True})[0], 200)
            self.assertEqual(http_.post({"messages": msgs, "top_k": "x"})[0], 400)
        lines = [ln.split(" ", 2)[2] for ln in self._log(run).splitlines() if ln.startswith("[mk-server] ")]
        self.assertEqual(len(lines), 7, lines)
        n = int(lines[0].split()[0][1:])
        samp = "temp 1 top_p 0.95 top_k 20 min_p 0"
        want = [rf"#{n} chat 'm1': \d+ tok, 1 message \| no thinking, max_tokens 8 \| {samp}",
                rf"#{n} prompt: 0 cached \+ \d+ prefilled in [\d.]+ s( = [\d,]+ tok/s)? \| nothing cached",
                rf"#{n} reply: 3 tok in [\d.]+ s = [\d.]+ tok/s \| 2.00 tok/cycle \| answer 2 \| finish stop \| request [\d.]+ s",
                rf"#{n + 1} chat stream: \d+ tok, 3 messages \| no thinking \| {samp}",
                rf"#{n + 1} prompt: (\d+) cached \+ \d+ prefilled .* \| the prompt matches \1 of the \d+ cached tok: "
                r"continued from there",
                rf"#{n + 1} reply: 3 tok in .* \| finish stop \| request [\d.]+ s",
                rf"#{n + 2} 400: temperature, top_p, top_k, min_p and seed must be numbers"]
        for w, ln in zip(want, lines):
            self.assertRegex(ln, "^" + w + "$")

    def test_draft_counts_are_per_reply_across_an_engine_reset(self) -> None:
        """MKEngine::reset (a full re-prefill) zeroes the engine's counters: the reply line and /metrics count each reply's
        decode cycles anyway"""
        class Eng(_ScriptEngine):
            st = (0, 0, 0)

            def stats(self):
                return self.st

            def reset(self):
                super().reset()
                self.st = (0, 0, 0)

            def step(self):
                c, d, a = self.st
                self.st = (c + 1, d + 3, a + 1)  # (3 drafts per cycle, 1 accepted)
                return super().step()
        srv, http_ = self.serve(Eng(["a", "b", "c", "d", "e"]))

        def run():
            for content in ("hi", "other"):  # (the second prompt diverges early: no checkpoint, the engine is reset)
                code, reply = http_.post({"messages": [{"role": "user", "content": content}]})
                self.assertEqual(code, 200)
                timings = json.loads(reply)["timings"]
                self.assertEqual([timings[k] for k in ("draft_n", "draft_n_accepted")], [9, 3])  # (llama-server's fields)
        out = self._log(run)
        replies = [ln for ln in out.splitlines() if " reply: " in ln]
        self.assertEqual(len(replies), 2, out)
        for ln in replies:
            self.assertIn("| 2.00 tok/cycle, 33% of 9 drafts accepted |", ln)
        self.assertIn("nothing reused", out)
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("GET", "/metrics")
        vals = dict(ln.split(" ", 1) for ln in c.getresponse().read().decode().splitlines() if ln and not ln.startswith("#"))
        self.assertEqual([vals[f"megakernel:{k}"] for k in ("decode_cycles_total", "draft_tokens_total",
                                                            "draft_tokens_accepted_total")], ["6", "18", "6"])

    def test_a_terminal_shows_a_live_status_line_and_it_is_gone_after_the_request(self) -> None:
        class Eng(_ChunkedEngine):
            def prefill_progress(self):
                return self.chunks_run * 1000, self.n_chunks * 1000
        eng = Eng(self.mk, list("abcdefghij"), n_chunks=6, chunk_s=0.1, delay=0.1)
        srv, http_ = self.serve(eng)

        def run():
            self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}]})[0], 200)
            t = time.time()
            while srv.busy() and time.time() - t < 3:  # (the status line is cleared after the reply is sent)
                time.sleep(0.01)
        out = self._log(run, _Tty())
        self.assertRegex(out, r"\r#\d+ prefill [1-5],000 / 6,000 tok \(\d+%\), [\d,]+ tok/s, ~[\d.]+ s left \| [\d.]+ s")
        self.assertRegex(out, r"\r#\d+ decoding \d+ tok, [\d.]+ tok/s, 2.0 tok/cycle \| answer \d+ \| [\d.]+ s")
        screen = _screen(out)
        self.assertEqual(screen[-1], "", screen)  # (the status line is gone)
        self.assertEqual([r.split()[2].startswith("#") for r in screen[:-1]], [True] * 3, screen)
        self.assertTrue(all(r.startswith("[mk-server] ") for r in screen[:-1]), screen)


class _StoreEngine(_ScriptEngine):
    """the host store's semantics (MKEngine::side_begin / park): snapshots of the sequence, its committed position and its
    newest checkpoints within a byte budget (PT bytes per token, STATE of recurrent state, CK per checkpoint)"""

    store = True
    PT, STATE, CK = 1000, 1000, 500

    def __init__(self, pieces, **kw):
        super().__init__(pieces, **kw)
        self.budget, self.entries, self.next_id, self.kept, self.side_ok, self.ops = 0, {}, 1, None, True, []

    def store_budget(self, nbytes):
        self.budget = nbytes

    def store_reserve(self, nbytes):
        pass

    def store_info(self):
        used = sum(e[3] for e in self.entries.values())
        return {"budget": self.budget, "allocated": used, "used": used, "parked": len(self.entries), "last_bytes": 0,
                "last_ms": 0.0, "side_ms": 0.0, "kv_token_bytes": self.PT}

    def kv_sizes(self):
        return self.PT, 0, self.STATE, self.CK

    def park_need(self, k):
        return len(self.seq) * self.PT + self.STATE + min(k, len(self.cks)) * self.CK

    def park(self, k):
        n = self.park_need(k)
        if self.store_info()["used"] + n > self.budget:
            return None
        pid, self.next_id = self.next_id, self.next_id + 1
        self.entries[pid] = (list(self.seq), self.dn_c, sorted(self.cks)[-k:] if k else [], n)
        self.ops.append(("park", pid, len(self.seq)))
        return pid

    def unpark(self, pid):
        seq, dn_c, cks, _ = self.entries.pop(pid)
        self.seq, self.dn_c, self.cks = list(seq), dn_c, list(cks)
        self.ops.append(("unpark", pid, len(seq)))

    def park_drop(self, pid):
        self.entries.pop(pid)
        self.ops.append(("drop", pid))

    def side_begin(self):
        self.kept = (list(self.seq), self.dn_c, list(self.cks))
        self.seq, self.dn_c, self.cks = [], 0, []
        self.ops.append(("side_begin", len(self.kept[0])))
        return True

    def side_active(self):
        return self.kept is not None

    def side_drop(self):
        self.kept, self.seq, self.dn_c, self.cks = None, [], 0, []
        self.ops.append(("side_drop",))

    def side_end(self):
        (seq, dn_c, cks), self.kept = self.kept, None
        self.ops.append(("side_end",))
        if not self.side_ok:  # (the store ran full: the engine is reset)
            self.seq, self.dn_c, self.cks = [], 0, []
            return False
        self.seq, self.dn_c, self.cks = seq, dn_c, cks
        return True


class HostCacheTests(_HttpCase):
    """side requests (--side-max) and parked conversations (--park-mib) over the store's semantics"""
    VERBOSE = True  # (they check the bookkeeping lines)

    LONG = "a long document. " * 40  # (~690 prompt tokens with the test tokenizer: one per character)

    def serve_store(self, eng, side_max=200, park_mib=0, park_min=50, park_cks=2):
        srv, http_ = self.serve(eng)
        srv.args.side_max, srv.args.park_mib, srv.args.park_min, srv.args.park_cks = side_max, park_mib, park_min, park_cks
        with mock.patch.object(sys, "stderr", io.StringIO()):
            srv.setup_store(srv.args)
        srv.lock = self.mk.FifoLock()
        return srv, http_

    def chat(self, http_, msgs, **kw):
        status, data = http_.post({"messages": msgs, **kw})
        self.assertEqual(status, 200, data)
        return json.loads(data)

    def metrics(self, http_):
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("GET", "/metrics")
        text = c.getresponse().read().decode()
        c.close()
        return dict(ln.split(" ", 1) for ln in text.splitlines() if ln and not ln.startswith("#"))

    def quiet(self, fn):
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
            fn()
        return err.getvalue()

    def test_a_short_first_turn_prompt_runs_as_a_side_request_and_the_long_sequence_stays(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng)
        a1 = [{"role": "user", "content": self.LONG}]
        out = {}

        def run():
            out["r"] = self.chat(http_, a1)
            kept = list(eng.seq)
            self.chat(http_, [{"role": "user", "content": "a title please"}], max_tokens=4)
            self.assertEqual(eng.seq, kept)  # (the long sequence is back)
            a2 = a1 + [{"role": "assistant", "content": out["r"]["choices"][0]["message"]["content"]},
                       {"role": "user", "content": "more"}]
            out["r2"] = self.chat(http_, a2)
        log = self.quiet(run)
        self.assertEqual([o[0] for o in eng.ops], ["side_begin", "side_end"], log)
        self.assertGreaterEqual(out["r2"]["usage"]["prompt_tokens_details"]["cached_tokens"], len(self.LONG), log)
        self.assertIn("side request: the cached", log)
        self.assertIn("side request done: the cached", log)
        m = self.metrics(http_)
        self.assertEqual((m["megakernel:side_requests_total"], m["megakernel:side_requests_dropped_total"]), ("1", "0"))

    def test_no_side_request_when_off_after_an_assistant_reply_or_for_a_short_cached_sequence(self) -> None:
        for side_max, msgs in ((0, [{"role": "user", "content": "hi"}]),
                               (200, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"},
                                      {"role": "user", "content": "more"}])):
            eng = _StoreEngine(["a", "b"])
            srv, http_ = self.serve_store(eng, side_max=side_max)
            self.quiet(lambda: (self.chat(http_, [{"role": "user", "content": self.LONG}]), self.chat(http_, msgs)))
            self.assertEqual(eng.ops, [], side_max)
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng)
        self.quiet(lambda: (self.chat(http_, [{"role": "user", "content": "a short one"}]),
                            self.chat(http_, [{"role": "user", "content": "other"}])))
        self.assertEqual(eng.ops, [])  # (what it would discard is less than twice its own length)

    def test_a_side_request_that_fails_or_overflows_the_store_still_ends_it(self) -> None:
        eng = _StoreEngine(["a", "b", "c", "d"], fail_at=1)
        srv, http_ = self.serve_store(eng)
        a1 = [{"role": "user", "content": self.LONG}]

        def run():
            eng.fail_at = None
            self.chat(http_, a1)
            kept = list(eng.seq)
            eng.fail_at, eng.cycles = 1, 0  # (the side request's first decode cycle fails)
            self.assertEqual(http_.post({"messages": [{"role": "user", "content": "x"}]})[0], 500)
            self.assertEqual(eng.seq, kept)  # (the engine's state stayed consistent: the sequence comes back)
            eng.fail_at, eng.side_ok = None, False
            self.chat(http_, [{"role": "user", "content": "y"}])
            self.assertEqual(eng.seq, [])  # (the store ran full during it: dropped, reset)
        log = self.quiet(run)
        self.assertEqual([o[0] for o in eng.ops], ["side_begin", "side_end"] * 2, log)
        self.assertIn("were dropped", log)
        self.assertEqual(self.metrics(http_)["megakernel:side_requests_dropped_total"], "1")

    def test_conversations_are_parked_and_come_back_at_request_boundaries(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng, side_max=0, park_mib=4)
        a1 = [{"role": "user", "content": self.LONG}]
        b1 = [{"role": "user", "content": self.LONG.upper()}]
        out = {}

        def run():
            ra = self.chat(http_, a1)
            kept_a = list(eng.seq)
            self.chat(http_, b1)  # (another conversation: A is parked first)
            kept_b = list(eng.seq)
            a2 = a1 + [{"role": "assistant", "content": ra["choices"][0]["message"]["content"]}, {"role": "user", "content": "more"}]
            out["a2"] = self.chat(http_, a2)  # (B is parked, A comes back and continues)
            out["kept"] = (kept_a, kept_b)
        log = self.quiet(run)
        kept_a, kept_b = out["kept"]
        self.assertEqual(eng.ops, [("park", 1, len(kept_a)), ("park", 2, len(kept_b)), ("unpark", 1, len(kept_a))], log)
        self.assertEqual(out["a2"]["usage"]["prompt_tokens_details"]["cached_tokens"], len(kept_a) - 1, log)
        self.assertIn("parked the cached conversation (a new conversation)", log)
        self.assertIn("restored the parked conversation of", log)
        self.assertRegex(log, r"prompt: [\d,]+ cached \+ \d+ prefilled .* \| parked [\d,]+ tok in [\d.]+ s; restored "
                              r"[\d,]+ tok in [\d.]+ s; the prompt matches")
        m = self.metrics(http_)
        self.assertEqual([m[f"megakernel:{k}"] for k in ("parks_total", "park_restores_total", "parked_conversations")],
                         ["2", "1", "1"])
        info = srv.engine_info()["host_cache"]
        self.assertEqual((info["parked"], info["parked_tokens"], info["park_mib"]), (1, [len(kept_b)], 4))

    def test_with_parking_on_a_side_request_has_no_tools_or_a_bounded_reply(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng, park_mib=4)

        def run():
            self.chat(http_, [{"role": "user", "content": self.LONG}])
            self.chat(http_, [{"role": "user", "content": "a title please"}], max_tokens=8)  # (side request)
            self.chat(http_, [{"role": "user", "content": "a title, uncapped"}])  # (no tools: a side request too)
            self.chat(http_, [{"role": "user", "content": "a new task"}], tools=TOOLS)  # (tools: the cached one parks)
        log = self.quiet(run)
        self.assertEqual([o[0] for o in eng.ops], ["side_begin", "side_end"] * 2 + ["park"], log)

    def test_the_conversation_coming_back_is_never_evicted_to_park_the_cached_one(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng, side_max=0, park_mib=1)  # (one ~0.7 MB entry fits)
        a1 = [{"role": "user", "content": "A" + self.LONG}]

        def run():
            ra = self.chat(http_, a1)
            self.chat(http_, [{"role": "user", "content": "B" + self.LONG}])  # (A parked)
            a2 = a1 + [{"role": "assistant", "content": ra["choices"][0]["message"]["content"]}, {"role": "user", "content": "more"}]
            self.chat(http_, a2)  # (B does not fit next to A: B is not parked, A comes back)
        log = self.quiet(run)
        self.assertEqual([o[:2] for o in eng.ops], [("park", 1), ("unpark", 1)], log)
        self.assertIn("not parked", log)

    def test_the_least_recently_parked_conversation_is_evicted_for_room(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng, side_max=0, park_mib=1)  # (one ~0.7 MB entry fits)

        def run():
            for c in ("A", "B", "C"):
                self.chat(http_, [{"role": "user", "content": c + self.LONG}])
        log = self.quiet(run)
        self.assertEqual([o[:2] for o in eng.ops], [("park", 1), ("drop", 1), ("park", 2)], log)
        self.assertIn("evicted the parked conversation of", log)
        self.assertEqual(self.metrics(http_)["megakernel:park_evictions_total"], "1")

    def _parked(self, srv, eng, *sizes):
        """parked conversations of these many tokens, least recently parked first"""
        for i, n in enumerate(sizes):
            eng.entries[100 + i] = ([5] * n, n, [], n * eng.PT)
            srv.parked[100 + i] = self.mk.Parked(100 + i, [5] * n, [], n, [], -1, n * eng.PT)

    def test_a_conversation_that_cannot_fit_evicts_nothing(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, _ = self.serve_store(eng, side_max=0, park_mib=1)
        srv.rid, srv.cache_s = 1, 0.0
        self._parked(srv, eng, 200, 200, 200)
        eng.seq, eng.dn_c, eng.cks = [6] * 500, 500, [100, 400]
        # (one entry is coming back and stays: evicting the two others leaves 848,576 bytes, 501,500 needed: they go)
        log = self.quiet(lambda: self.assertIsNotNone(srv.park_live(eng.seq, "test", keep=100)))
        self.assertEqual([o[:2] for o in eng.ops], [("drop", 101), ("park", 1)], log)
        eng.ops.clear()
        eng.seq = [7] * 900
        log = self.quiet(lambda: self.assertIsNone(srv.park_live(eng.seq, "test", keep=1)))
        self.assertEqual((eng.ops, sorted(srv.parked)), ([], [1, 100, 102]), log)  # (not even all others would make the room)
        self.assertIn("not parked: no room in the host store", log)
        eng.seq = [7] * 1100
        log = self.quiet(lambda: self.assertIsNone(srv.park_live(eng.seq, "test")))
        self.assertEqual(eng.ops, [], log)
        self.assertIn("of host memory (--park-mib 1)", log)
        srv.args.park_mib = 4  # (the host gave the store less than its budget: the option is not what is short)
        log = self.quiet(lambda: self.assertIsNone(srv.park_live(eng.seq, "test")))
        self.assertIn("of host memory (the store holds 1 MiB of --park-mib 4: the host had no more page-locked memory)", log)

    def test_a_conversation_that_fits_with_fewer_checkpoints_is_parked_with_those(self) -> None:
        eng = _StoreEngine(["a", "b"])
        eng.CK = 100000
        srv, _ = self.serve_store(eng, side_max=0, park_mib=1, park_cks=3)
        srv.rid, srv.cache_s = 1, 0.0
        eng.seq, eng.dn_c, eng.cks = [6] * 800, 800, [100, 400, 700]  # (801,000 bytes and 100,000 a checkpoint: two fit)
        log = self.quiet(lambda: self.assertIsNotNone(srv.park_live(eng.seq, "test")))
        self.assertEqual((srv.parked[1].cks, eng.entries[1][2], srv.parked[1].nbytes), ([400, 700], [400, 700], 1001000), log)

    def test_a_long_first_message_is_parked_with_a_point_before_its_question(self) -> None:
        # the newest two alone are the generation prompt's and the one 256 before it, both behind the start of a longer question
        for n, want in ((60, 100_000 + 60 - 256), (400, 100_000 + 400 - 1024), (3000, 98_304)):
            for raw in (False, True):
                eng = _StoreEngine(["a"])
                srv, _ = self.serve_store(eng, side_max=0, park_mib=4000, park_min=1024)
                srv.rid, srv.im_start, srv.args.ck_every, srv.args.ck_pin = 1, 1, 4096, 0

                def prompt(text, q, n=n, raw=raw):
                    return [text] * 100_000 + [q] * n + ([] if raw else [srv.im_start, 9, 9])
                log = self.quiet(lambda: [srv.load_prompt(prompt(5, 6), first_turn=True), srv.load_prompt(prompt(4, 6), first_turn=True)])
                self.assertEqual([o[0] for o in eng.ops], ["park"], log)
                self.assertEqual(len(srv.parked[1].cks), 4, log)
                log = self.quiet(lambda: self.assertEqual(srv.load_prompt(prompt(5, 8), first_turn=True)[1], want - raw * (n < 1000), (n, raw)))
                self.assertIn("unpark", [o[0] for o in eng.ops], log)

    def test_a_later_turn_is_parked_with_the_newest_checkpoints_alone(self) -> None:
        eng = _StoreEngine(["a"])
        srv, _ = self.serve_store(eng, side_max=0, park_mib=4000)
        srv.live_gen = 9000
        for cks, want in (([4096, 7976, 8744, 9000], 4), ([4096, 7976, 8744, 8800, 9000], 2), ([4096, 8192, 9000], 2), ([9000], 2), ([], 2)):
            eng.cks = cks
            self.assertEqual(srv.park_count(), want, cks)
        srv.args.park_cks = 0
        self.assertEqual(srv.park_count(), 0)

    def test_a_host_that_gives_the_store_less_memory_than_its_budget(self) -> None:
        """page-locked memory runs out below --park-mib: the engine then reports what its store holds as the budget, and the
        park (or side request) that found out is tried again with room made within that"""
        for what in ("park", "side"):
            eng = _StoreEngine(["a", "b"])
            srv, _ = self.serve_store(eng, side_max=200, park_mib=4)
            srv.rid, srv.cache_s = 1, 0.0
            self._parked(srv, eng, 300, 300)
            eng.seq, eng.dn_c, eng.cks = [6] * 500, 500, [400]
            real = (eng.park, eng.side_begin)

            def short(call, *a, eng=eng):  # (the store holds 1 MB, whatever its budget says)
                if eng.store_info()["used"] + 500000 > 1000000:
                    eng.budget = 1000000
                    eng.ops.append(("short",))
                    return None if a else False
                return call(*a)
            eng.park, eng.side_begin = lambda k: short(real[0], k), lambda: short(real[1])
            if what == "park":
                log = self.quiet(lambda: self.assertIsNotNone(srv.park_live(eng.seq, "test")))
                self.assertEqual([o[0] for o in eng.ops], ["short", "drop", "park"], log)
            else:
                log = self.quiet(lambda: srv.side_start(eng.seq, 50, 8))
                self.assertEqual([o[0] for o in eng.ops], ["short", "drop", "side_begin"], log)
                self.assertIsNotNone(srv.side)

    def test_a_side_request_finds_the_store_short_before_the_kept_sequence_is_moved(self) -> None:
        """side_begin takes one chunk of the store and the copies the rest as the reply grows: the memory for them is
        allocated first, and a host without it shows while a parked conversation can still make room"""
        for grow in (False, True):
            eng = _StoreEngine(["a"] * 40)
            srv, _ = self.serve_store(eng, side_max=200, park_mib=4)
            srv.rid, srv.cache_s = 1, 0.0
            self._parked(srv, eng, 300, 300)
            eng.seq, eng.dn_c, eng.cks = [6] * 500, 500, [400]
            most = [10**9 if grow else 700000]  # (the bytes the host gives)

            def reserve(n, eng=eng, most=most):
                if eng.store_info()["used"] + n > most[0]:
                    eng.budget = min(eng.budget, most[0])
                    eng.ops.append(("short",))
            eng.store_reserve = reserve
            with mock.patch.object(self.mk, "SIDE_REPLY_ROOM", 16), mock.patch.object(self.mk, "SIDE_ROWS", 8):
                log = self.quiet(lambda: srv.side_start(eng.seq, 50, -1))
                if grow:
                    self.assertEqual([o[0] for o in eng.ops], ["side_begin"], log)
                    most[0] = 610000
                    srv.side_n = srv.side_rows  # (the reply has reached the rows room was made for)
                    self.quiet(srv.side_step)
                    self.assertEqual([o[0] for o in eng.ops], ["side_begin", "short", "drop"])
                else:
                    self.assertEqual([o[0] for o in eng.ops], ["short", "drop", "side_begin"], log)

    def test_the_environment_can_turn_the_host_cache_off(self) -> None:
        import os
        with mock.patch.dict(os.environ, {"MK_SIDE_MAX": "0", "MK_MAX_BODY_MB": "0"}):
            self.assertEqual(self.mk.env_int("MK_SIDE_MAX", 8192, 0), 0)
            with self.assertRaises(SystemExit):  # (the other settings stay positive)
                self.mk.env_int("MK_MAX_BODY_MB", 128)

    def test_the_engine_lock_serves_waiting_requests_in_arrival_order(self) -> None:
        lock, order, started = self.mk.FifoLock(), [], []
        lock.acquire()

        def worker(i):
            started.append(i)
            with lock:
                order.append(i)
        ths = []
        for i in range(6):
            th = threading.Thread(target=worker, args=(i,))
            th.start()
            ths.append(th)
            while len(started) <= i:  # (each waits before the next arrives)
                time.sleep(0.001)
            time.sleep(0.02)
        self.assertTrue(lock.locked())
        lock.release()
        for th in ths:
            th.join(5)
        self.assertEqual(order, list(range(6)))
        self.assertFalse(lock.locked())

    def test_a_waiter_whose_client_left_gives_its_turn_up(self) -> None:
        """FifoLock.turn(gone): a waiter whose gone() turns True leaves the line at once (False), the others keep their
        order; one that leaves when its turn has come, or with an error from gone(), stalls no one"""
        lock, order, gone, got = self.mk.FifoLock(), [], {}, {}
        self.addCleanup(setattr, self.mk.FifoLock, "POLL_S", self.mk.FifoLock.POLL_S)
        self.mk.FifoLock.POLL_S = 0.01
        lock.acquire()

        def worker(i):
            def left():
                if gone.get(i) == "raise":
                    raise OSError("test")
                return gone.get(i, False)
            try:
                with lock.turn(left) as ok:
                    got[i] = ok
                    if ok:
                        order.append(i)
            except OSError:
                got[i] = "raised"
        ths = []
        for i in range(6):
            ths.append(threading.Thread(target=worker, args=(i,)))
            ths[-1].start()
            time.sleep(0.02)  # (each waits before the next arrives)
        gone[1], gone[3], gone[4] = True, True, "raise"
        for i in (1, 3, 4):
            ths[i].join(5)
        self.assertEqual((got, order, lock.locked()), ({1: False, 3: False, 4: "raised"}, [], True))
        lock.release()
        for th in ths:
            th.join(5)
        self.assertEqual((order, got[0], got[2], got[5]), ([0, 2, 5], True, True, True))
        self.assertEqual(lock._left, set())
        self.assertTrue(lock.acquire(lambda: True))  # (free: taken at once, gone() not asked)
        lock.release()
        self.assertFalse(lock.locked())


class _GatedEngine(_ScriptEngine):
    """_ScriptEngine whose decode cycles wait for `go` (a request that holds the engine as long as a test wants)"""

    def __init__(self, pieces):
        super().__init__(pieces)
        self.go, self.stepping = threading.Event(), threading.Event()

    def step(self):
        self.stepping.set()
        self.go.wait(10)
        return super().step()


class WaitingRequestTests(_HttpCase):
    """a request waiting for the engine whose client leaves is dropped while it waits: its body's charge on
    MK_MAX_INFLIGHT_MB goes, it is counted as cancelled, the requests behind it are served in their order"""

    def test_a_waiting_request_whose_client_left_is_dropped(self) -> None:
        self.addCleanup(setattr, self.mk.FifoLock, "POLL_S", self.mk.FifoLock.POLL_S)
        self.mk.FifoLock.POLL_S = 0.02
        eng = _GatedEngine(["a"] * 10)
        srv, http_ = self.serve(eng)
        renders, render = [], srv.render
        srv.render = lambda body: renders.append(body["messages"][0]["content"][:1]) or render(body)
        first = {"messages": [{"role": "user", "content": "A"}], "max_tokens": 4}
        out = {}
        ta = threading.Thread(target=lambda: out.setdefault("a", http_.post(first)))
        ta.start()
        self.assertTrue(eng.stepping.wait(5))  # (A holds the engine)
        used = http_.httpd.bodies.used
        big = _request({"messages": [{"role": "user", "content": "B" + "x" * 200_000}], "max_tokens": 4})
        with socket.create_connection(("127.0.0.1", http_.port), timeout=5) as s:
            s.sendall(big)
            t0 = time.time()
            while http_.httpd.bodies.used < used + 200_000:  # (B's body is in, B waits for the engine)
                self.assertLess(time.time() - t0, 5)
                time.sleep(0.005)
        t0 = time.time()  # (B's client closed its connection)
        while http_.httpd.bodies.used != used or srv.counters().get("requests_cancelled") != 1:
            self.assertLess(time.time() - t0, 5, "the waiting request kept its body after its client left")
            time.sleep(0.005)
        self.assertTrue(srv.lock.locked())  # (while A still runs)
        eng.go.set()
        ta.join(10)
        self.assertEqual(out["a"][0], 200)
        self.assertEqual(http_.post({"messages": [{"role": "user", "content": "C"}], "max_tokens": 4})[0], 200)
        self.assertEqual(renders, ["A", "C"])  # (B never ran)


class QuietHostCacheTests(_HttpCase):
    """without -v the host cache's bookkeeping lines stay off the console: what it did for a request, and what that
    took, is on the request's prompt line"""
    LONG = HostCacheTests.LONG
    serve_store, chat, quiet = HostCacheTests.serve_store, HostCacheTests.chat, HostCacheTests.quiet

    def test_parks_and_restores_show_on_the_prompt_line_only(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng, side_max=0, park_mib=4)
        a1 = [{"role": "user", "content": self.LONG}]

        def run():
            ra = self.chat(http_, a1)
            self.chat(http_, [{"role": "user", "content": self.LONG.upper()}])
            self.chat(http_, a1 + [{"role": "assistant", "content": ra["choices"][0]["message"]["content"]},
                                   {"role": "user", "content": "more"}])
        log = self.quiet(run)
        self.assertEqual([o[0] for o in eng.ops], ["park", "park", "unpark"], log)
        for line in ("parked the cached conversation", "restored the parked conversation"):
            self.assertNotIn(line, log)
        self.assertRegex(log, r"prompt: 0 cached \+ \d+ prefilled .* \| parked [\d,]+ tok in [\d.]+ s; nothing reused")
        self.assertRegex(log, r"\| parked [\d,]+ tok in [\d.]+ s; restored [\d,]+ tok in [\d.]+ s; the prompt matches")

    def test_an_eviction_shows_on_the_prompt_line_of_the_request_that_needed_the_room(self) -> None:
        eng = _StoreEngine(["a", "b"])
        srv, http_ = self.serve_store(eng, side_max=0, park_mib=1)  # (one ~0.7 MB entry fits)
        log = self.quiet(lambda: [self.chat(http_, [{"role": "user", "content": c + self.LONG}]) for c in "ABC"])
        self.assertEqual([o[:2] for o in eng.ops], [("park", 1), ("drop", 1), ("park", 2)], log)
        self.assertNotIn("evicted the parked conversation", log)
        self.assertRegex(log, r"#\d+ prompt: .* \| evicted [\d,]+ tok; parked [\d,]+ tok in [\d.]+ s; nothing reused")


if __name__ == "__main__":
    unittest.main()
