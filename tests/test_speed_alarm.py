"""What watches the card (server/mk_speed.py) without one: the timed cycles of a reply, the rule for slow replies and its
fit against measured cycles, the warning on short VRAM, and the server's part in both."""
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import test_mk_server as base
from server_modules import load as _load_mk_server

# measured cycles on an RTX 3090 (thousand tokens of context, drafts, ms): fixed launch widths on preset F, then served
# replies on q8_0 and F
MEASURED = [(97, 2, 26.4), (97, 4, 28.2), (97, 7, 32.3), (135, 2, 28.1), (135, 4, 30.0), (135, 7, 34.8), (0.5, 2, 22.0),
            (0.5, 4, 23.3), (0.5, 7, 25.3), (0.6, 5.6, 24.6), (42.8, 3.2, 25.3), (106, 3.2, 28.4), (261, 4.9, 38.4)]


class SpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def alarm(self, pct=10):
        return self.mk.SpeedAlarm(self.mk.CYCLE_FIT["NVIDIA GeForce RTX 3090"], pct)

    def test_the_fit_is_what_was_measured(self) -> None:
        a = self.alarm()
        for ctx, drafts, ms in MEASURED:
            self.assertAlmostEqual(ms / a.expected(1000 * ctx, drafts), 1.0, delta=0.035, msg=(ctx, drafts))

    def test_two_slow_replies_in_a_row_are_told_once(self) -> None:
        a = self.alarm()
        want = a.expected(100_000, 4)
        slow, fine = 1.12 * want, 1.08 * want
        told = [a.judge(ms, 100_000, 4) for ms in (slow, fine, slow, slow, 14 * want, slow, fine, slow, slow)]
        self.assertEqual([i for i, t in enumerate(told) if t], [3, 8])
        self.assertFalse(any(self.alarm(25).judge(slow, 100_000, 4) for _ in range(3)))

    def clock(self, cycles, skip=0):
        """a CycleClock over (seconds of a step call, seconds of the server behind it)"""
        c, t = self.mk.CycleClock(skip), 0.0
        for step, host in cycles:
            c.add(t, t + step)
            t += step + host
        return c

    def test_the_time_of_a_cycle(self) -> None:
        n = [(0.028, 0.0005)] * 150
        self.assertAlmostEqual(self.clock(n).ms(), 28.5, places=6)
        self.assertIsNone(self.clock(n[:100]).ms())  # (99 of them have an end before them)
        self.assertAlmostEqual(self.clock(n + [(3600.0, 0.0005)] + n).ms(), 28.5, places=6)  # (the PC slept)
        self.assertAlmostEqual(self.clock(n + [(0.028, 0.5)] * 40 + n).ms(), 28.5, places=1)  # (a client that did not read)
        self.assertIsNone(self.clock([(0.028, 0.02)] * 300).ms())  # (nor ever)
        self.assertAlmostEqual(self.clock([(0.4, 0.0005)] * 120).ms(), 400.5, places=6)  # (every cycle slow: not a pause)
        self.assertAlmostEqual(self.clock([(0.05, 0.0005)] * 100 + n, 100).ms(), 28.5, places=1)  # (clocks coming up)

    def server(self, **eng):
        srv = object.__new__(self.mk.Server)
        srv.eng, srv.rid = types.SimpleNamespace(keep_warm=lambda: 0.0, **eng), 7
        return srv

    def said(self, fn):
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
            fn()
        return err.getvalue()

    def test_short_vram_is_told_once_until_there_is_room(self) -> None:
        free = [800, 255, 100, 300, 200, 384, 90, None]
        srv = self.server(vram_free=lambda: free.pop(0))
        with mock.patch.object(self.mk, "shares_vram", lambda: True):
            out = [self.said(srv.request_done) for _ in range(8)]
        self.assertEqual([i for i, t in enumerate(out) if "of VRAM are free" in t], [1, 6])
        self.assertIn("only 255 MiB", out[1])
        srv = self.server(vram_free=lambda: 10)
        with mock.patch.object(self.mk, "shares_vram", lambda: False):  # (Linux: another program gets no memory instead)
            self.assertEqual((self.said(srv.request_done), srv.vram_free), ("", 10))
        self.assertEqual(self.said(self.server().request_done), "")  # (a library that cannot tell)

    def test_slow_replies_are_told_with_the_free_memory(self) -> None:
        srv = self.server(vram_free=lambda: 1234)
        srv.speed = self.alarm()

        def reply(ms):
            srv.timed = self.clock([(ms / 1e3, 0.0)] * 150), 97_000, 4.0
            return self.said(srv.request_done)
        out = [reply(ms) for ms in (28.2, 45.0, 45.0, 45.0, 28.2)]
        self.assertEqual([i for i, t in enumerate(out) if t], [2])
        self.assertIn("45.0 ms per engine cycle, 28.7 expected here (+57%, 1,234 MiB of VRAM are free)", out[2])
        self.assertIsNone(srv.timed)

    def test_only_a_card_and_setup_with_a_fit_is_judged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            small, large = os.path.join(d, "a.gguf"), os.path.join(d, "b.gguf")
            for p in (small, large):
                open(p, "wb").close()
            size = lambda p: 17_659_000_000 if p == small else 20_000_000_000  # noqa: E731

            def alarm(name="NVIDIA GeForce RTX 3090", maxd=8, model=small, kv="q8", pct="10", sched=None):
                srv = self.server(gpu_name=lambda: name, build={"maxd": maxd})
                srv.sched = sched
                with mock.patch.object(self.mk.os.path, "getsize", size), mock.patch.dict(os.environ, {"MK_SLOW_PCT": pct}):
                    return srv.speed_alarm(types.SimpleNamespace(model=model, kv=kv))
            self.assertAlmostEqual(alarm().limit, 1.1)
            self.assertAlmostEqual(alarm(pct="25").limit, 1.25)
            for kw in ({"name": "NVIDIA GeForce RTX 4090"}, {"name": "NVIDIA GeForce RTX 3090 Ti"}, {"name": None}, {"maxd": 16},
                       {"model": large}, {"kv": "auto"}, {"pct": "0"}, {"sched": object()}, {"model": small + "x", "name": "x"}):
                self.assertIsNone(alarm(**kw), kw)

    def test_a_reply_is_timed_and_judged_after_it_is_out(self) -> None:
        """through the server: a reply of 150 cycles of 1 ms is judged in request_done, on its context and drafts"""
        eng = base._ScriptEngine(["a"] * 298, delay=0.001)
        eng.n = 0
        eng.stats = lambda: (eng.cycles, 3 * eng.cycles, eng.cycles)
        srv = base._chat_server(self.mk, eng)
        srv.speed, seen = self.alarm(), []
        srv.speed.judge = lambda *a: seen.append(a)
        http_ = base._Http(self.mk, srv)
        self.addCleanup(http_.close)
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 1000}
        self.said(lambda: http_.post(body))
        with srv.lock:
            self.assertEqual(len(seen), 0)  # (without keep-warm the first 100 cycles do not count)
        srv.warm_s = 120.0
        self.said(lambda: http_.post(body))
        with srv.lock:
            (ms, ctx, drafts), = seen
        self.assertTrue(1.0 <= ms < 10.0, ms)
        self.assertEqual((ctx, drafts), (len("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n") + 149.5, 3.0))


if __name__ == "__main__":
    unittest.main()
