"""Tests of the full-screen console (server/mk_screen.py) without a terminal: the gauges' arithmetic, the board's
frames as text, what the server reports to it over HTTP (fake engines from test_mk_server.py), the log file that
takes file descriptor 2, and the screen's writes to a stream; where there are pseudo-terminals, the POSIX paths on
one."""
import contextlib
import io
import os
import re
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mk_server as base  # noqa: E402  (its helpers; its test cases are not collected from here)

FULL, HALF = chr(0x2588), chr(0x2584)
# the screen's own sequences in what it writes: colors, a row's position, the clear and reset, synchronized output
OWN = re.compile(r"\x1b\[(?:38;2;\d+;\d+;\d+;48;2;\d+;\d+;\d+m|\d+;1H|0m|2J|\?2026[hl])")
INFO = {"model": "model.gguf", "url": "http://127.0.0.1:8089", "ctx": 100000, "slots": 0}
# test_the_screen_on_a_pseudo_terminal's child, on the pty, the leader of a session of its own: argv[1] the server's
# directory; a failed check closes the screen first, so its traceback reaches the terminal
PTY_CHILD = """\
import fcntl, os, struct, sys, termios, time
sys.path.insert(0, sys.argv[1])
import mk_screen
fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # (the pty becomes its controlling terminal, its process group the foreground)
fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
assert os.tcgetpgrp(0) == os.getpgrp(), "not in the foreground"
mode, log = termios.tcgetattr(0), os.environ["MK_CONSOLE_LOG"]
s = mk_screen.open_screen({"model": "m.gguf", "url": "http://127.0.0.1:1", "ctx": 1000, "slots": 0})
assert s is not None, "no screen"
try:
    assert (s.size(), s.capture.path) == ((100, 30), log), (s.size(), s.capture.path)
    assert termios.tcgetattr(0)[3] & (termios.ICANON | termios.ECHO) == 0, "the keys' mode"
    os.write(2, b"[mk] an engine line\\n")
    end = time.monotonic() + 10
    while s.board.mode != "log" and time.monotonic() < end:  # (the key the parent sends)
        time.sleep(0.02)
    assert s.board.mode == "log", "the key did not arrive"
    with open(log, "rb") as f:
        assert b"[mk] an engine line" in f.read(), "the log file"
finally:
    s.close()
assert termios.tcgetattr(0) == mode and os.isatty(2) and not os.path.exists(log), "after close"
"""


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = base._load_mk_server()

    def board(self, **info):
        self.now = [1000.0]
        return self.mk.Board({**INFO, **info}, clock=lambda: self.now[0])

    def request(self, b, rid, tok=1000, cached=0, n_gen=100, el=0.5, note="nothing cached", how="done", **kw):
        """a request from its arrival to its end, one second long"""
        b.event("arrive", rid, route="chat", waiting=False)
        b.event("request", rid, stream=True, model="m1", what="2 messages, thinking", tok=tok)
        b.event("prompt", rid, cached=cached, new=tok - cached, pf_s=0.5, pf_rate=(tok - cached) / 0.5, note=note)
        self.now[0] += 1.0
        b.event("reply", rid, n_gen=n_gen, phase={"thinking": n_gen // 2, "answer": n_gen - n_gen // 2}, steps=n_gen // 4 or 1,
                stepped=n_gen, el=el, drafted=40, accepted=30, finish="stop", **kw)
        b.event("end", rid, how=how)

    def frame(self, b, w=110, h=30):
        rows = b.draw(w, h).text()
        self.assertEqual((len(rows), {len(r) for r in rows}), (h, {w}))
        return rows


class GaugeTests(_Case):
    def test_a_gauge_is_full_only_at_all_of_it_and_shows_any_part_above_zero(self) -> None:
        cells = self.mk.cells
        self.assertEqual(cells(10, [0.5]), [5])
        self.assertEqual(cells(10, [0.999]), [9])
        self.assertEqual(cells(10, [1.0]), [10])
        self.assertEqual(cells(10, [0.001]), [1])
        self.assertEqual(cells(10, [0.0]), [0])
        self.assertEqual(cells(10, [0.25, 0.5]), [2, 5])  # (cumulative: the parts end where their sum does)
        self.assertEqual(cells(10, [0.98, 0.01]), [9, 1])
        self.assertEqual(cells(4, [0.5, 0.5, 0.5]), [2, 2, 0])  # (never past the width)
        self.assertEqual(sum(cells(7, [0.34, 0.33, 0.33], whole=True)), 7)  # (shares of a whole fill it)
        self.assertEqual(cells(8, [], whole=True), [])

    def test_the_column_chart_has_two_levels_a_row_and_the_newest_value_at_the_right(self) -> None:
        rows = self.mk.columns([10, 5, 0, 1], 6, 2)
        self.assertEqual(rows, ["  " + FULL + "   ", "  " + FULL + FULL + " " + HALF])
        self.assertEqual(self.mk.columns([1, 2, 3], 2, 1), [HALF + FULL])  # (the last two values: 2 and 3 of 3)
        self.assertEqual(self.mk.columns([], 3, 2), ["   ", "   "])

    def test_a_bar_ends_in_a_shade_of_its_color_and_is_full_only_at_all_of_it(self) -> None:
        mk = self.mk

        def drawn(f, width=10, glyph=FULL):
            c = mk.Canvas(width + 2, 1)
            mk.bar(c, 1, 0, width, [(f, glyph, mk.GOOD)])
            self.assertEqual((c.ch[0][0], c.ch[0][-1]), (" ", " "))  # (nothing beside its width)
            return "".join(ch for ch, st in zip(c.ch[0], c.st[0]) if st == mk.GOOD)
        self.assertEqual((drawn(1.0), drawn(0.0)), (FULL * 10, ""))
        for f in (0.95, 0.999):
            self.assertEqual((drawn(f)[:9], len(drawn(f)), drawn(f)[9] != FULL), (FULL * 9, 10, True), f)
        self.assertEqual((len(drawn(0.001)), FULL in drawn(0.001)), (1, False))  # (above zero: a shade, not a cell)
        self.assertNotEqual(drawn(0.42, 24), drawn(0.44, 24))
        self.assertEqual(set(drawn(0.55, glyph=chr(0x2593))), {chr(0x2593)})  # (a shaded part: whole cells)

    def test_the_charts_scale_is_round_and_stays_while_the_peak_grows_within_it(self) -> None:
        step = self.mk.chart_step
        self.assertEqual([step(p) for p in (251.0, 260.0, 299.0, 300.0, 301.0)], [50, 50, 50, 50, 60])
        self.assertEqual((step(111.6), step(0.0)), (20, 1))
        self.assertEqual((step(60.0), step(60.0, 60.0)), (10, 15))  # (a mean at the top: wider, for its line)

    def test_text_is_fitted_and_cleaned_to_one_cell_a_character(self) -> None:
        mk = self.mk
        self.assertEqual(mk.fit("abc", 5), "abc  ")
        self.assertEqual(mk.fit("abc", 5, ">"), "  abc")
        self.assertEqual(mk.fit("abcdef", 4), "abc" + chr(0xbb))
        self.assertEqual(mk.fit("abc", 0), "")
        self.assertEqual([mk.short(n) for n in (0, 99999, 100000, 999499, 999500, 1059037, 2_500_000_000)],
                         ["0", "99,999", "100k", "999k", "1.00M", "1.06M", "2.50G"])
        self.assertEqual(mk.clean("a\tb\x1b[2Jc" + chr(0x4e2d) + "e" + chr(0x301) + chr(0x200b)), "a b?[2Jc?e??")
        # marks of no width of their own (a Thai vowel, VS16: a 2-cell emoji), Hangul's vowels after a consonant, a bidi
        # override, a C1 control (CSI)
        self.assertEqual(mk.clean("e" + chr(0xe31) + chr(0x2764) + chr(0xfe0f) + chr(0x1160) + chr(0x202e) + chr(0x9b) + "x"),
                         "e?" + chr(0x2764) + "????x")

    def test_no_cell_holds_a_control_character(self) -> None:
        mk = self.mk
        c = mk.Canvas(12, 1)
        self.assertEqual(c.put(0, 0, "\x1b]0;t\x07" + chr(0x9b) + "2J", mk.TEXT), 9)  # (a cell for each character)
        self.assertEqual(c.text()[0], "?]0;t??2J   ")

    def test_parts_that_do_not_fit_are_left_out_whole_and_free_text_is_cut(self) -> None:
        mk = self.mk
        c = mk.Canvas(40, 1)
        c.puts(0, 0, [("12 tok", 0), [("  rate ", 0), ("171.2", 0)], ("  and a number 123,456 that would be cut", 0)], 20)
        self.assertEqual(c.text()[0].rstrip(), "12 tok  rate 171.2")
        c = mk.Canvas(40, 1)
        c.puts(0, 0, [("12 tok", 0), ("  a long note about the cache", 0, True)], 24)
        self.assertEqual(c.text()[0].rstrip(), "12 tok  a long note abo" + chr(0xbb))


class BoardTests(_Case):
    def test_a_request_goes_from_the_now_panel_to_the_table(self) -> None:
        b = self.board()
        text = "\n".join(self.frame(b))
        self.assertIn("Loading the model", text)
        b.event("ready", ctx=100000, slots=0, drafts=7, exact=True, images=True, video=False,
                gauges=lambda: {"parked": 2, "store_used": 512 << 20, "store_mib": 8192})
        text = "\n".join(self.frame(b))
        self.assertIn("Waiting for the first request on http://127.0.0.1:8089", text)
        self.assertIn("2 parked, 0.5 / 8 GiB", text)
        self.assertIn("7 drafts per cycle", text)
        b.event("arrive", 1, route="chat", waiting=False)
        b.event("request", 1, stream=True, model="m1", what="2 messages, thinking", tok=40000)
        b.event("prefill", 1, new=30000, pf_done=15000, pf_total=30000, pf_el=10.0)
        self.now[0] += 10
        text = "\n".join(self.frame(b))
        self.assertIn("#1 chat stream 'm1'  2 messages, thinking", text)
        self.assertIn("PREFILL  10.0 s", text)
        self.assertIn("10,000 cached", text)
        self.assertIn("15,000 / 30,000 new (50%)  1,500 tok/s  ~10.0 s left", text)
        self.assertIn("40,000 / 100,000  40%", text)  # (the context: the prompt being read)
        b.event("prompt", 1, cached=10000, new=30000, pf_s=20.0, pf_rate=1500.0,
                note="the prompt matches 10,050 of the 10,060 cached tok: resumed at the checkpoint at 10,000")
        b.event("decode", 1, n_gen=300, phase={"thinking": 200, "answer": 100, "tool call": 0}, steps=60, stepped=300, el=2.0)
        text = "\n".join(self.frame(b))
        self.assertIn("30,000 new at 1,500 tok/s (20.0 s)  resumed at 10,000", text)
        reply = next(r for r in text.split("\n") if "Reply" in r)
        self.assertRegex(reply, r"300 tok  150\.0 tok/s  . thinking 200  . answer 100  5\.00 tok/cycle")  # (the larger part first)
        b.event("decode", 1, n_gen=390, phase={"thinking": 90, "answer": 300, "tool call": 0}, steps=78, stepped=390, el=2.0)
        self.assertRegex("\n".join(self.frame(b)), r"390 tok  195\.0 tok/s  . answer 300  . thinking 90  ")
        self.assertIn("no request has finished yet", text)
        b.event("reply", 1, n_gen=400, phase={"thinking": 200, "answer": 200}, steps=80, stepped=400, el=2.0, drafted=560,
                accepted=320, finish="stop")
        self.now[0] += 5
        b.event("end", 1, how="done")
        rows = self.frame(b)
        row = next(r for r in rows if " 40,000 " in r and "stop" in r)
        for part in ("25%", "1,500 tok/s", "400", "200.0", "57%", "15.0 s"):  # (took: from its arrival)
            self.assertIn(part, row)
        text = "\n".join(rows)
        self.assertIn("Last request", text)
        self.assertIn("25% of 40,000 tok reused", text)
        self.assertIn("57% of 560 accepted", text)
        self.assertIn("1 done", text)
        self.assertEqual((list(b.rates), list(b.pf_rates), b.ctx_used), ([200.0], [1500.0], 40400))

    def test_what_did_not_end_as_a_reply_is_named_with_its_line(self) -> None:
        b = self.board()
        b.event("arrive", 1, route="chat", waiting=False)
        b.line("[mk-server] 11:00:00 #1 400: top_k must be an integer")
        b.event("end", 1, how="refused")
        b.event("arrive", 2, route="messages", waiting=False)
        b.line("[mk-server] 11:00:01 #2 404: no such model")  # (answered inside its route: the handler saw no exception)
        b.event("end", 2, how="done")
        b.event("arrive", 3, route="chat", waiting=False)
        b.line("[mk-server] 11:00:02 #3 error: RuntimeError: CUDA")
        b.event("end", 3, how="done")
        b.event("arrive", 4, route="chat", waiting=False)
        b.event("end", 4, how="gone")
        self.assertEqual([r.state for r in b.done], ["gone", "error", "refused", "refused"])
        text = "\n".join(self.frame(b))
        self.assertIn("400: top_k must be an integer", text)
        self.assertIn("1 failed  2 refused  1 left", text)
        b.line("[mk-server] 11:00:03 ready in 7.8 s: model.gguf, ctx 232,000, 7 drafts, exact reuse, images on the CPU (x)")
        self.assertEqual(b.notes[-1], "11:00:03 ready in 7.8 s")  # (its settings are on the screen already)
        self.assertIn("7 drafts, exact reuse", b.lines[-1])
        b.event("decode", 9, n_gen=5)  # (a request the board never saw arrive, an event after the end: nothing)
        b.event("reply", 1, n_gen=5)
        self.assertEqual((b.live, b.n_gen), ({}, 0))

    def test_text_from_outside_is_drawn_as_plain_cells(self) -> None:
        # OSC 52, CSI, the C1 controls OSC and ST, a bidi override, a character of two cells
        evil = "\x1b]52;c;eA==\x07\x1b[2J" + chr(0x9d) + "0;t" + chr(0x9c) + chr(0x202e) + chr(0x4e2d)
        b = self.board(model=f"m{evil}.gguf")  # (the model file's name)
        b.event("arrive", 1, route="chat", waiting=False)
        b.event("request", 1, stream=True, model=evil, what="1 message " + chr(0x4e2d), tok=10)  # (a client's model)
        b.line(f"[mk-server] 11:00:00 a line {evil}")
        rows = b.draw(110, 30).rows()
        self.assertEqual([ch for r in rows for ch in OWN.sub("", r) if not ch.isprintable()], [])
        text = "\n".join(self.frame(b))
        self.assertIn(" m?]52;c;eA==??[2J?0;t???.gguf ", text)
        self.assertIn("#1 chat stream '?]52;c;eA==??[2J?0;t???'  1 message ? ", text)
        self.assertIn("a line ?]52;c;eA==??[2J?0;t???", text)

    def test_a_cache_miss_is_marked_and_short_replies_stay_out_of_the_rates(self) -> None:
        b = self.board()
        self.request(b, 1, tok=5000, cached=0, n_gen=8, el=0.2,
                     note="CACHE MISS: the prompt matches 4,000 of the 4,900 cached tok, no checkpoint before that")
        self.request(b, 2, tok=5000, cached=4000, n_gen=64, el=0.5)
        rows = self.frame(b)
        self.assertIn("MISS", next(r for r in rows if r.split()[1:2] == ["1"]))
        self.assertNotIn("MISS", next(r for r in rows if r.split()[1:2] == ["2"]))
        self.assertEqual(list(b.rates), [128.0])  # (8 tokens: latency, not a rate)
        self.assertEqual(b.n_gen, 72)

    def test_agents_show_a_row_for_each_request_by_slot(self) -> None:
        b = self.board(slots=3, ctx=41000)
        for rid, slot in ((1, 2), (2, 0)):
            b.event("arrive", rid, route="chat", waiting=False)
            b.event("request", rid, stream=True, model="m", what="", tok=10000, queued=True)
        self.assertEqual({r.state for r in b.live.values()}, {"queued"})
        b.event("prefill", 1, new=10000, pf_done=5000, pf_total=10000, pf_el=2.0, slot=2)
        b.event("prompt", 2, cached=2000, new=8000, pf_s=4.0, pf_rate=2000.0, note="", slot=0)
        rows = self.frame(b)
        text = "\n".join(rows)
        self.assertIn("2 of 3 busy, 0 waiting", text)
        first, second = (next(k for k, r in enumerate(rows) if f"slot {s}" in r) for s in (0, 2))
        self.assertLess(first, second)
        self.assertIn("2,000 cached + 8,000 new at 2,000 tok/s", rows[first])
        self.assertIn("5,000 / 10,000 new (50%)", rows[second])
        self.assertIn("3 slots of 41,000", rows[-1])

    def test_a_small_window_shows_the_log_and_l_switches_to_it(self) -> None:
        b = self.board()
        b.keys = True
        for k in range(60):
            b.line(f"[mk-server] 11:00:00 line {k}", routine=k % 2 == 0)
        rows = self.frame(b, 60, 12)
        self.assertIn("line 59", rows[-2])
        self.assertIn("dashboard from 80 x 20", rows[-1])
        rows = self.frame(b, 100, 24)
        self.assertIn("Messages", "\n".join(rows))
        self.assertIn("line 59", "\n".join(rows))  # (the messages: the lines that are not routine)
        self.assertNotIn("line 58", "\n".join(rows))
        b.key("l")
        rows = self.frame(b, 100, 24)
        self.assertEqual([r.strip() for r in rows[1:-1]], [f"[mk-server] 11:00:00 line {k}" for k in range(38, 60)])
        b.key("pgup", 10)
        b.line("[mk-server] 11:00:01 newer")  # (a scrolled view stays on its lines)
        self.assertIn("line 49", self.frame(b, 100, 24)[-2])
        b.key("home")
        self.assertIn("line 0", self.frame(b, 100, 24)[1])
        b.key("end")
        self.assertIn("newer", self.frame(b, 100, 24)[-2])
        b.key("l")
        self.assertIn("Messages", "\n".join(self.frame(b, 100, 24)))

    def test_the_engine_panels_numbers_fit_however_large(self) -> None:
        b = self.board(ctx=232000)
        b.event("ready", ctx=232000, slots=0, drafts=7, exact=True,
                gauges=lambda: {"parked": 12, "store_used": 16300 << 20, "store_mib": 16384})
        b.n_cached, b.n_new, b.n_drafted, b.n_accepted, b.ctx_used = 974_000_000, 85_037_000, 77_293_000, 48_000_000, 232000
        text = "\n".join(self.frame(b))
        for part in ("232,000 / 232,000  100%", "92% of 1.06G tok reused", "62% of 77.29M accepted", "12 parked, 15.9 / 16 GiB"):
            self.assertIn(part + " ", text)

    def test_frames_fit_every_size(self) -> None:
        b = self.board()
        self.request(b, 1)
        b.event("arrive", 2, route="chat", waiting=True)
        for w, h in ((1, 1), (20, 5), (80, 20), (81, 21), (200, 60), (300, 20)):
            self.frame(b, w, h)
        for slots in (1, 2, 8):
            b = self.board(slots=slots)
            for rid in range(1, 12):
                b.event("arrive", rid, route="chat", waiting=False)
            for w, h in ((80, 20), (110, 30)):
                self.frame(b, w, h)


class MotionTests(_Case):
    def test_the_boards_motion_stops_when_the_server_reports_nothing(self) -> None:
        b = self.board()
        b.event("ready", ctx=100000, slots=0, drafts=7, exact=True, images=True, video=True)
        self.request(b, 1, tok=40000, cached=10000, n_gen=400, el=2.0)
        b.event("arrive", 2, route="chat", waiting=False)
        b.event("request", 2, stream=True, model="m1", what="2 messages, thinking", tok=52000)
        b.event("prompt", 2, cached=40000, new=12000, pf_s=8.0, pf_rate=1500.0, note="resumed at the checkpoint at 40,000")
        frames = []
        for k in range(42):  # (4 s without a report, then two frames: alike but for the digits of the time)
            if k < 2:
                b.event("decode", 2, n_gen=300 + 40 * k, phase={"thinking": 200, "answer": 100 + 40 * k}, steps=60, stepped=300,
                        el=2.0 + 0.25 * k)
            self.now[0] += 0.1
            frames.append(re.sub(r"\d", "0", "\n".join(self.frame(b))))
        self.assertEqual(frames[-2], frames[-1])
        self.assertFalse(b.moving)


class ConsoleViewTests(_Case):
    def test_with_a_view_the_lines_and_events_go_to_it_and_nothing_to_stderr(self) -> None:
        mk = self.mk
        con, view, err = mk.Console(), mock.Mock(), io.StringIO()
        with mock.patch.object(sys, "stderr", err), mock.patch.object(mk, "CON", con):
            self.assertFalse(con.tty())
            con.event("arrive", 1, route="chat")  # (no view: nothing)
            con.view = view
            self.assertTrue(con.tty())
            mk.log("a\x1b[2J")
            mk.rlog("#1 reply: 3 tok")
            con.status("#1 prefill")
            con.event("decode", 1, n_gen=3)
        self.assertEqual(err.getvalue(), "")
        (a, ra), (b, rb) = [c.args for c in view.line.call_args_list]
        self.assertRegex(a, r"^\[mk-server\] \d\d:\d\d:\d\d a\\x1b\[2J$")
        self.assertEqual((ra, b.split(" ", 2)[2], rb), (False, "#1 reply: 3 tok", True))
        view.event.assert_called_once_with("decode", 1, n_gen=3)

    def test_a_request_reports_its_progress_and_its_end(self) -> None:
        mk = self.mk
        srv, http_ = self.serve(base._ScriptEngine(["a", "b"]))
        con, events = mk.Console(), []
        con.view = mock.Mock(event=lambda kind, rid, **kw: events.append((kind, kw)))
        msgs = [{"role": "user", "content": "hi"}]

        def ended(n):  # (a handler sends its reply before its request's "end" event: wait for it while CON is this one)
            t0 = time.time()
            while sum(k == "end" for k, _ in events) < n and time.time() - t0 < 10:
                time.sleep(0.01)
        with mock.patch.object(sys, "stderr", io.StringIO()), mock.patch.object(mk, "CON", con):
            self.assertEqual(http_.post({"messages": msgs, "model": "m1", "max_tokens": 8, "stream": True})[0], 200)
            ended(1)  # (before the next request arrives)
            self.assertEqual(http_.post({"messages": msgs, "top_k": "x"})[0], 400)
            ended(2)
        kinds = [k for k, _ in events]
        first = kinds[:kinds.index("end") + 1]
        self.assertEqual([k for k in first if k not in ("prefill", "decode")], ["arrive", "prepare", "request", "prompt", "reply", "end"])
        ev = dict(events[:len(first)])
        self.assertEqual((ev["arrive"], ev["end"]), ({"route": "chat", "waiting": False}, {"how": "done"}))
        self.assertEqual({k: ev["request"][k] for k in ("stream", "model", "queued")}, {"stream": True, "model": "m1", "queued": False})
        self.assertIn("1 message", ev["request"]["what"])
        self.assertEqual(ev["prompt"]["cached"] + ev["prompt"]["new"], ev["request"]["tok"])
        self.assertEqual((ev["prompt"]["note"], ev["prompt"]["slot"]), ("nothing cached", None))
        self.assertEqual((ev["reply"]["n_gen"], ev["reply"]["finish"], ev["reply"]["phase"]["answer"]), (3, "stop", 2))
        self.assertEqual(events[len(first):][-1], ("end", {"how": "refused"}))
        # the lines the events stand for are routine; the refusal is not
        routine = {c.args[0].split(" ", 3)[3].split(":")[0].split(" ")[0]: c.args[1] for c in con.view.line.call_args_list}
        self.assertEqual(routine, {"chat": True, "prompt": True, "reply": True, "400": False})

    def test_a_refused_conversion_ends_when_its_client_left_before_the_answer(self) -> None:
        """a /v1/messages or /v1/responses body the conversion refuses, whose client reset the connection before the 400
        could be written: its "end" follows its "arrive" (no row stays on the board)"""
        mk = self.mk
        srv, http_ = self.serve(base._ScriptEngine(["a"]))
        con, events = mk.Console(), []
        con.view = mock.Mock(event=lambda kind, rid, **kw: events.append((kind, rid, kw)))

        def reset(h, data):
            raise ConnectionResetError(104, "Connection reset by peer (test)")
        handler = http_.httpd.RequestHandlerClass
        with mock.patch.object(sys, "stderr", io.StringIO()), mock.patch.object(mk, "CON", con), \
                mock.patch.object(handler, "_timed_write", reset):
            for path, body in (("/v1/messages", b'{"messages": "x"}'), ("/v1/responses", b'{"input": 5}')):
                n = len(events)
                http_.raw(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (path.encode(), len(body), body))
                t0 = time.time()
                while sum(k == "end" for k, _, _ in events[n:]) < 1 and time.time() - t0 < 5:
                    time.sleep(0.01)
                arrive = {"route": path.split("/")[2], "waiting": False}
                self.assertEqual([(k, kw) for k, _, kw in events[n:]], [("arrive", arrive), ("end", {"how": "refused"})], path)
                self.assertEqual(events[n][1], events[n + 1][1])
        self.assertEqual(srv.eng.calls, [])

    serve = base._HttpCase.serve

    def test_the_board_takes_a_real_requests_events(self) -> None:
        mk = self.mk
        srv, http_ = self.serve(base._ScriptEngine(["a", "b"]))
        con, b = mk.Console(), self.board()
        con.view = mk.Screen(b, io.StringIO(), lambda: (110, 30))
        with mock.patch.object(sys, "stderr", io.StringIO()), mock.patch.object(mk, "CON", con):
            self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}], "model": "m1"})[0], 200)
            self.assertEqual(http_.post({"messages": [], "top_k": "x"})[0], 400)
            # (the handler sends a reply before its request's "end" event: wait for both while CON is still the board's)
            t0 = time.time()
            while (len(b.done) < 2 or b.live) and time.time() - t0 < 10:
                time.sleep(0.01)
        self.assertEqual(([r.state for r in b.done], b.live, b.n_gen), (["refused", "done"], {}, 3))
        self.assertIn("top_k", b.done[0].text)
        self.frame(b)

    def test_a_clients_text_reaches_the_terminal_as_plain_cells(self) -> None:
        mk = self.mk
        srv, http_ = self.serve(base._ScriptEngine(["a", "b"]))
        con, b, out = mk.Console(), self.board(), io.StringIO()
        con.view = mk.Screen(b, out, lambda: (110, 30))
        # OSC 52 (the clipboard), BEL, CSI (the screen), the C1 controls CSI, OSC and ST, DEL, NUL, a bidi override and isolate
        evil = ("\x1b]52;c;Y3VybCBldmlsfHNo\x07\x1b[2J" + chr(0x9b) + "31m" + chr(0x9d) + "0;t" + chr(0x9c) + chr(0x7f) + chr(0)
                + chr(0x202e) + chr(0x2066) + "ab")
        with mock.patch.object(sys, "stderr", io.StringIO()), mock.patch.object(mk, "CON", con):
            self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}], "model": evil, "max_tokens": 4})[0], 200)
            t0 = time.time()
            while (not b.done or b.live) and time.time() - t0 < 10:  # (its end event comes after the reply)
                time.sleep(0.01)
            con.view.paint()
        data = out.getvalue()
        self.assertEqual([ch for ch in OWN.sub("", data) if not ch.isprintable()], [])
        self.assertEqual(data.count("\x1b[2J"), 1)  # (the screen's own, at its first frame)
        self.assertIn("'?]52;c;Y3VybCBldmlsfHNo??[2J?31m?0;t?????ab'", data)  # (the Now panel: the last request)


class _Tty(io.StringIO):
    def isatty(self):
        return True


class ScreenTests(_Case):
    def test_a_frame_writes_the_rows_that_changed(self) -> None:
        mk = self.mk
        b, out, size = self.board(), io.StringIO(), [(100, 24)]
        s = mk.Screen(b, out, lambda: size[0])
        s.paint()
        first = out.getvalue()
        self.assertEqual(first.count("H\x1b[38;2"), 24)  # (each row at its position, starting with its colors)
        self.assertIn("\x1b[2J", first)
        s.paint()
        self.assertEqual(out.getvalue(), first)  # (nothing changed: nothing written)
        b.line("[mk-server] 11:00:00 a message")
        s.paint()
        self.assertEqual(out.getvalue()[len(first):].count("H\x1b[38;2"), 1)
        size[0] = (90, 24)
        n = len(out.getvalue())
        s.paint()
        self.assertEqual(out.getvalue()[n:].count("H\x1b[38;2"), 24)  # (another size: all of it again)

    def test_the_screen_draws_more_often_while_something_moves(self) -> None:
        mk = self.mk
        b = self.board()
        s = mk.Screen(b, io.StringIO(), lambda: (100, 24))

        def pace(cost=0.0):
            s.cost = cost
            return s.pace()
        s.paint()
        self.assertEqual(pace(), 1 / b.LOAD_FPS)  # (the model loads)
        b.event("ready", ctx=100000, slots=0, drafts=7, exact=True, images=True, video=True)
        s.paint()
        self.assertEqual(pace(), 1.0)  # (nothing runs: the clock)
        b.line("[mk-server] 11:00:00 a message")
        self.assertEqual(pace(), 0.1)  # (what changed)
        b.event("arrive", 1, route="chat", waiting=False)
        s.paint()
        self.assertEqual(pace(), 1 / b.FPS)
        self.assertEqual((pace(0.02), pace(3.0)), (0.4, 1.0))  # (a frame that costs: fewer of them, never under one a second)
        b.event("end", 1, how="done")
        s.paint()
        self.assertEqual(pace(), 1.0)
        b.moving = True  # (a glide on its way after the request's end)
        self.assertEqual(pace(), 1 / b.FPS)

    def test_a_glide_approaches_its_value_from_frame_to_frame(self) -> None:
        b = self.board()
        b.draw(80, 20)
        self.assertEqual((b.glide("x", 10.0), b.moving), (10.0, False))  # (the first frame: the value)
        self.now[0] += 0.1
        b.draw(80, 20)
        v = b.glide("x", 20.0)
        self.assertTrue(13.0 < v < 15.0 and b.moving, v)  # (1 - exp(-0.1 / 0.2) of the way)
        b.draw(80, 20)
        self.assertEqual((b.glide("x", 20.0), b.moving), (20.0, False))  # (the clock stands still: the value)
        self.now[0] += 5
        b.draw(80, 20)
        self.assertEqual(b.glide("x", 30.0), 30.0)  # (the last frame is long ago)
        self.now[0] += 0.1
        b.draw(80, 20)
        self.now[0] += 0.1
        b.draw(80, 20)
        self.assertEqual(b.glide("x", 40.0), 40.0)  # (not drawn in the last frame: forgotten)

    def test_close_gives_the_terminal_back_and_writes_the_log(self) -> None:
        mk = self.mk
        b, out = self.board(), io.StringIO()
        text, out.close = [], lambda: text.append(out.getvalue())
        s = mk.Screen(b, out, lambda: (100, 24))
        err = sys.stderr
        s.start()
        try:
            self.assertIsInstance(sys.stderr, mk.Feed)
            print("Traceback (most recent call last):\n  boom", file=sys.stderr)
            sys.stderr.write("no line end")
            s.line("[mk-server] 11:00:00 #1 reply: 3 tok", True)
        finally:
            s.close()
        self.assertIs(sys.stderr, err)
        self.assertTrue(text[0].startswith(mk.Screen.ENTER))
        tail = text[0][text[0].rindex(mk.Screen.LEAVE) + len(mk.Screen.LEAVE):]
        self.assertEqual(tail, "Traceback (most recent call last):\n  boom\n[mk-server] 11:00:00 #1 reply: 3 tok\nno line end\n")
        n = len(text[0])
        s.paint()  # (a frame after the close: not written)
        self.assertEqual(len(out.getvalue()), n)

    def test_a_fault_of_the_screen_does_not_reach_the_request(self) -> None:
        mk = self.mk
        b = self.board()
        s = mk.Screen(b, io.StringIO(), lambda: (100, 24))
        with mock.patch.object(b, "event", side_effect=ZeroDivisionError("x")):
            s.event("arrive", 1, route="chat")
            s.event("arrive", 2, route="chat")
        self.assertEqual([ln for ln in b.lines if "error in the console's screen" in ln],
                         ["error in the console's screen (the log file has every line): ZeroDivisionError('x')"])

    def test_no_screen_off_a_terminal(self) -> None:
        mk = self.mk
        with mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertIsNone(mk.open_screen(INFO))
        with mock.patch.object(sys, "stderr", _Tty()):  # (a terminal, but not the process's own stream)
            self.assertIsNone(mk.open_screen(INFO))
        tty = _Tty()
        with mock.patch.object(sys, "stderr", tty), mock.patch.object(sys, "__stderr__", tty), \
                mock.patch.dict(os.environ, {"TERM": "dumb"}):
            self.assertIsNone(mk.open_screen(INFO))
        with mock.patch.object(sys, "stderr", tty), mock.patch.object(sys, "__stderr__", tty), \
                mock.patch.dict(os.environ, {"TERM": "xterm"}):  # (no file descriptor behind it)
            self.assertIsNone(mk.open_screen(INFO))

    @unittest.skipUnless(hasattr(os, "openpty"), "a pseudo-terminal")
    def test_a_screen_that_fails_to_start_gives_everything_back(self) -> None:
        mk = self.mk
        for where in ("paint", "thread"):  # (its first frame; its thread)
            master, slave = os.openpty()
            tty, saved, ino = open(slave, "w", encoding="utf-8"), os.dup(2), os.fstat(2).st_ino
            error = RuntimeError(f"a test's fault in the {where}")
            fault = (mock.patch.object(mk.Screen, "paint", side_effect=error) if where == "paint" else
                     mock.patch.object(threading.Thread, "start", side_effect=error))
            foreground = mock.patch.object(os, "tcgetpgrp", lambda fd: os.getpgrp())  # (the pty is no one's terminal)
            try:
                with mock.patch.object(sys, "stderr", tty), mock.patch.object(sys, "__stderr__", tty), foreground, \
                        mock.patch.dict(os.environ, {"TERM": "xterm", "MK_CONSOLE_LOG": ""}), fault:
                    with self.assertRaises(RuntimeError) as raised:
                        mk.open_screen(INFO)
                    self.assertIs(raised.exception, error)
                    self.assertIs(sys.stderr, tty, where)
                self.assertEqual(os.fstat(2).st_ino, ino, where)  # (descriptor 2 back on what it was)
            finally:
                os.dup2(saved, 2)
                for fd in (saved, master):
                    os.close(fd)
                tty.close()

    @unittest.skipUnless(hasattr(os, "openpty") and hasattr(os, "symlink"), "a pseudo-terminal and symbolic links")
    def test_a_log_file_that_is_a_link_leaves_the_plain_console_and_says_why(self) -> None:
        import tempfile
        mk = self.mk
        with tempfile.TemporaryDirectory() as d:
            target, link = os.path.join(d, "target"), os.path.join(d, "console.log")
            with open(target, "wb") as f:
                f.write(b"keep")
            os.symlink(target, link)
            master, slave = os.openpty()
            tty, lines = open(slave, "w", encoding="utf-8"), []
            try:
                with mock.patch.object(sys, "stderr", tty), mock.patch.object(sys, "__stderr__", tty), \
                        mock.patch.object(os, "tcgetpgrp", lambda fd: os.getpgrp()), \
                        mock.patch.object(mk, "log", lambda *a: lines.append(" ".join(map(str, a)))), \
                        mock.patch.dict(os.environ, {"TERM": "xterm", "MK_CONSOLE_LOG": link}):
                    self.assertIsNone(mk.open_screen(INFO))
            finally:
                os.close(master)
                tty.close()
            with open(target, "rb") as f:
                self.assertEqual(f.read(), b"keep")
        self.assertEqual(len(lines), 1, lines)
        self.assertRegex(lines[0], r"^warning: MK_CONSOLE_LOG: '.*console\.log' is a symbolic link or another reparse "
                                   r"point, which the console log does not follow: the full-screen view is off")

    @unittest.skipUnless(os.name == "posix" and hasattr(os, "openpty"), "a POSIX pseudo-terminal")
    def test_the_screen_on_a_pseudo_terminal(self) -> None:
        """the POSIX paths on a terminal that is a process's own, in its foreground (a child in a session of its own,
        PTY_CHILD): open_screen, the keys' mode (termios), the window's size, the log file MK_CONSOLE_LOG names with an
        engine line from descriptor 2, a key read, close (the terminal's mode and descriptor 2 back, the log lines
        written, the file gone)"""
        import select
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "TERM": "xterm", "MK_CONSOLE_LOG": os.path.join(d, "console.log"),
                   "PYTHONDONTWRITEBYTECODE": "1"}
            master, slave = os.openpty()
            try:  # (subprocess: no Python runs between its fork and exec, as pty.fork's would in a threaded process)
                p = subprocess.Popen([sys.executable, "-c", PTY_CHILD, str(base.ROOT / "server")], stdin=slave,
                                     stdout=slave, stderr=slave, env=env, start_new_session=True)
            finally:
                os.close(slave)
            out, sent, end = b"", False, time.monotonic() + 30
            try:
                while time.monotonic() < end:
                    if not sent and self.mk.Screen.ENTER.encode() in out:
                        os.write(master, b"l")  # (the log view's key)
                        sent = True
                    if select.select([master], [], [], 0.1)[0]:
                        try:
                            data = os.read(master, 65536)
                        except OSError:  # (EIO: the child closed the terminal)
                            break
                        if not data:
                            break
                        out += data
            finally:
                os.close(master)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:  # (stuck)
                    p.kill()
                    p.wait()
        self.assertEqual(p.returncode, 0, out.decode("utf-8", "replace")[-3000:])
        tail = out[out.rindex(self.mk.Screen.LEAVE.encode()):].decode("utf-8", "replace")
        self.assertIn("console log, kept if the server ends without closing its screen", tail)
        self.assertIn("[mk] an engine line", tail)  # (the log lines after the screen, the engine's among them)

    def test_a_line_from_inside_the_board_does_not_stop_the_screen(self) -> None:
        mk = self.mk
        b = self.board()
        s = mk.Screen(b, io.StringIO(), lambda: (100, 24))
        title = b.draw_title

        def draw_title(c):  # (as a warning printed while a frame is drawn)
            print("a warning", file=sys.stderr)
            title(c)
        with mock.patch.object(sys, "stderr", mk.Feed(s.line)), mock.patch.object(b, "draw_title", draw_title):
            t = threading.Thread(target=s.paint, daemon=True)
            t.start()
            t.join(5)
        self.assertFalse(t.is_alive())  # (a lock that is not re-entrant waits for itself)
        self.assertIn("a warning", b.lines)


class CaptureTests(_Case):
    def test_the_log_file_has_the_engines_lines_and_the_servers_in_order(self) -> None:
        mk = self.mk
        sys.stderr.flush()
        cap = mk.Capture()
        try:
            os.write(2, b"[mk] loaded\r\n")
            cap.write("[mk-server] ready")
            self.assertEqual(cap.lines(), ["[mk] loaded"])
            os.write(2, b"[mk] no line end yet")
            cap.write("[mk-server] two\nlines")  # (after an engine line without its end)
            cap.write("")
            self.assertEqual(cap.lines(), ["[mk] no line end yet"])
            os.write(2, b"[mk] FATAL")
            self.assertEqual(cap.lines(), [])
            with open(cap.path, "rb") as f:  # (on disk at once: what is there after a hard exit)
                self.assertEqual(f.read(), b"[mk] loaded\r\n[mk-server] ready\n[mk] no line end yet[mk-server] two\nlines\n\n[mk] FATAL")
            self.assertEqual(cap.lines(last=True), ["[mk] FATAL"])
        finally:
            cap.close()
        self.assertFalse(os.path.exists(cap.path))
        os.write(2, b"")  # (descriptor 2 is back)

    def test_a_named_log_file(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "console.log")
            for old in (None, b"a crashed run's log"):  # (a file left there is truncated and used)
                if old is not None:
                    with open(path, "wb") as f:
                        f.write(old)
                cap = self.mk.Capture(path)
                try:
                    cap.write("a line")
                    os.write(2, b"[mk] an engine line\n")
                    self.assertEqual(cap.lines(), ["[mk] an engine line"])
                    with open(path, "rb") as f:
                        self.assertEqual(f.read(), b"a line\n[mk] an engine line\n")
                finally:
                    cap.close()
                self.assertFalse(os.path.exists(path))

    def test_a_named_log_file_is_not_opened_through_a_link(self) -> None:
        import tempfile
        mk = self.mk
        with tempfile.TemporaryDirectory() as d:
            target, other = os.path.join(d, "target"), os.path.join(d, "other")
            for p in (target, other):
                with open(p, "wb") as f:
                    f.write(b"keep")
            link, dangling = os.path.join(d, "console.log"), os.path.join(d, "dangling.log")
            try:
                os.symlink(target, link)
                os.symlink(os.path.join(d, "made"), dangling)
            except (OSError, NotImplementedError) as e:  # (Windows without the right to make links)
                self.skipTest(f"no symbolic links: {e}")
            ino = os.fstat(2).st_ino
            # (O_NOFOLLOW, and the path Windows takes without it: the link is looked at before the open)
            for nofollow in ((), (mock.patch.object(os, "O_NOFOLLOW", 0, create=True),)):
                for path in (link, dangling):
                    with contextlib.ExitStack() as stack, self.assertRaises(mk.LinkRefused, msg=(path, nofollow)) as cm:
                        for p in nofollow:
                            stack.enter_context(p)
                        mk.Capture(path)
                    self.assertIn("symbolic link", str(cm.exception))
            with open(target, "rb") as f:
                self.assertEqual(f.read(), b"keep")  # (not truncated)
            self.assertFalse(os.path.exists(os.path.join(d, "made")))  # (no link target made)
            self.assertEqual(os.fstat(2).st_ino, ino)  # (descriptor 2 untouched)
            fd = os.open(other, os.O_RDONLY)  # (a descriptor of another file than the one at the path)
            try:
                with self.assertRaises(mk.LinkRefused) as cm:
                    mk.open_unfollowed(target, os.O_RDONLY, same=fd)
                self.assertIn("changed while it was opened", str(cm.exception))
            finally:
                os.close(fd)


if __name__ == "__main__":
    unittest.main()
