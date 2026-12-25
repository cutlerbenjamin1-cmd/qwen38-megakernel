"""Step ahead (mk_step_ahead, MK_STEP_AHEAD) without a GPU. The C side: capi.cpp's calls and MKEngine::step, cut out of the
sources, over an engine whose cycles are numbers: which cycles are launched, whose error is whose, what counts, and that
every call that needs an idle GPU or reads the sequence ends the running cycle first. The server's side: the same replies,
events and counts with and without it, however a reply ends."""
import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mk_server as base  # noqa: E402
import test_think_cap as cap  # noqa: E402
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
END = 999  # (the token that ends a reply)

TU = EXPORT + r"""
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKCancelled : std::runtime_error { using std::runtime_error::runtime_error; };
struct llama_model;
struct llama_vocab;
static bool llama_vocab_is_eog(const llama_vocab *, int t) { return t == @END@; }
static int warm = 0; // (the keep-warm load: 1 armed)
struct Warmer {
    double pause() { return warm = 0, 0.0; }
    void arm();
    bool on() { return true; }
    double seconds() const { return 5.0; }
};
namespace mkslots {
static int & per() { static int v = INT_MAX; return v; }
}
@OPS@
@FEED@
constexpr int MAXT = 8;
struct Ctl { int n_acc = 0, n_out = 0; };
struct MKStats {
    long long cycles = 0, drafted = 0, accepted = 0, wide = 0, cp_cycles = 0, cp_drafted = 0, cp_accepted = 0;
    int last_T = 0, last_nd = 0, last_acc = 0;
};
struct MKEngine {
    // cycle k emits 1 + k % 4 tokens (100 k + i; the end token at end_at) into seq; the numbered launch or end that fails
    struct Impl {
        std::vector<int> seq;
        Ctl hctl;
        struct { bool on = false; int T = 0, nd = 0; } run;
        int cp_k = 0, nd_avail = 3, k = 0, busy = 0, room = 1000;
        int fail_start = -1, fail_end = -1, end_at = -1;
        void own_live() {}
        void idle(const char * what) {
            if (busy) printf("%s while a cycle runs\n", what), fflush(stdout), std::abort();
        }
        void step_start() {
            idle("a launch");
            if ((int) seq.size() >= room) throw std::runtime_error("context full");
            if (k == fail_start) throw MKCudaError("the launch");
            busy = 1, run.T = 1 + k % 4;
        }
        void step_run_on() { run.on = true; }
        int step_end(std::vector<int> & out) {
            run.on = false, busy = 0;
            const int c = k++;
            if (c == fail_end) throw MKCudaError("the cycle");
            hctl.n_out = run.T, hctl.n_acc = run.T - 1;
            for (int i = 0; i < run.T; i++) seq.push_back(c * 100 + i == end_at ? @END@ : c * 100 + i), out.push_back(seq.back());
            return run.T;
        }
    } impl;
    Impl * p_ = &impl;
    MKStats stats;
    int resets = 0;
    int n_draft() const { return 7; }
    int step(std::vector<int> & out);
    const std::vector<int> & sequence() const { return p_->seq; }
    int committed() const { return (int) p_->seq.size(); }
    long long park_need(int) { return 77; }
    bool side_active() const { return false; }
    void side_drop() {}
    void reset() { p_->busy = 0, p_->seq.clear(), stats = MKStats{}, resets++; }
    void truncate(int len) { p_->idle("a truncate"), p_->seq.resize(len); }
    int prefill(const std::vector<int> & t) { return p_->idle("a prefill"), p_->seq.insert(p_->seq.end(), t.begin(), t.end()), 5; }
    int slot_prefill(int, int) { return p_->idle("a slot's prefill"), 0; }
    void cancel(bool) {}
};
@STEP@
static MKEngine E;
void Warmer::arm() { E.p_->idle("the keep-warm load"), warm = 1; }
@ERR@
@GUARDED@
template <class R, class F> R caught(R fail, F f) {
    try {
        return f();
    } catch (...) {
        set_err();
        return fail;
    }
}
@CALLS@
static Warmer W;
static Handle H;
EXPORT void mkt_open(int fail_start, int fail_end, int end_at, int room) {
    E = MKEngine{};
    E.p_ = &E.impl;
    E.impl.fail_start = fail_start, E.impl.fail_end = fail_end, E.impl.end_at = end_at, E.impl.room = room;
    H = Handle{};
    H.eng = &E, H.warm = &W;
}
EXPORT int mkt_step(int * out, int cap, int left) { return left < 0 ? mk_step(&H, out, cap) : mk_step_ahead(&H, out, cap, left); }
EXPORT int mkt_finish() { return mk_step_finish(&H); }
EXPORT int mkt_sequence(int * out, int cap) { return mk_sequence(&H, out, cap); }
EXPORT int mkt_committed() { return mk_committed(&H); }
EXPORT int mkt_park_need() { return (int) mk_park_need(&H, 1); }
EXPORT int mkt_keep_warm(int on) { return (int) mk_keep_warm(&H, on); }
EXPORT int mkt_truncate(int n) { return mk_truncate(&H, n); }
EXPORT int mkt_prefill(const int * t, int n) { return mk_prefill(&H, t, n); }
EXPORT int mkt_slot_prefill() { return mk_slot_prefill(&H, 0, 9); }
EXPORT const char * mkt_err() { return g_err.c_str(); }
// 0 a cycle is launched and not taken, 1 the cycles launched, 2 the engine's resets, 3 cycles counted, 4 drafted, 5 accepted, 6 warm
EXPORT int mkt_get(int what) {
    const int v[] = {E.impl.busy, E.impl.k + E.impl.busy, E.resets, (int) E.stats.cycles, (int) E.stats.drafted, (int) E.stats.accepted, warm};
    return v[what];
}
"""


def _between(src, a, b):
    i = src.index(a)
    return src[i:src.index(b, i)]


def _tu():
    capi, eng = ((ROOT / f).read_text(encoding="utf-8") for f in ("capi.cpp", "engine.cu"))
    names = ("int mk_slot_prefill(", "int mk_prefill(", "int mk_step_ahead(", "int mk_step(", "int mk_step_finish(", "int mk_truncate(",
             "int mk_sequence(", "int mk_committed(", "long long mk_park_need(", "double mk_keep_warm(")
    calls = []
    for n in names:
        body = _between(capi, "\n" + n, "\n}\n") + "\n}\n"
        first = body[1:body.index("\n", 1)]
        calls.append(first + "\n" if first.endswith("}") else body)  # (a one-line function)
    parts = {"@OPS@": _between(eng, "\nnamespace mkstep {\n", "\n\nint MKEngine::step("),
             "@FEED@": _between(eng, "\nnamespace mkfeed {\n", "\n\nint MKEngine::prefill("),
             "@STEP@": _between(eng, "\nint MKEngine::step(", "\n}\n") + "\n}\n",
             "@ERR@": _between(capi, "\nthread_local std::string g_err;", "\n// libllama's log during mk_new's"),
             "@GUARDED@": _between(capi, "\nstruct Handle {\n", "\n// f()'s result; an exception"),
             "@CALLS@": "\n".join(calls), "@END@": str(END)}
    t = TU
    for k, v in parts.items():
        t = t.replace(k, v)
    return t


class CallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-ahead-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        Path(cls.dir, "ahead.cpp").write_text(_tu(), encoding="utf-8")
        lib = Path(cls.dir, "ahead.dll" if os.name == "nt" else "ahead.so")
        r = subprocess.run(cmd("ahead.cpp", lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.L.mkt_err.restype = ctypes.c_char_p
        cls.addClassCleanup(lambda: unload(cls.L))

    def open(self, fail_start=-1, fail_end=-1, end_at=-1, room=1000):
        self.L.mkt_open(fail_start, fail_end, end_at, room)

    def step(self, left=100, cap=16):
        """the tokens, or the error's text"""
        out = (ctypes.c_int * 16)()
        n = self.L.mkt_step(out, cap, left)
        return self.L.mkt_err().decode() if n < 0 else list(out[:n])

    def seq(self):
        out = (ctypes.c_int * 100)()
        n = self.L.mkt_sequence(out, 100)
        return self.L.mkt_err().decode() if n < 0 else list(out[:n])

    def get(self):
        """(a cycle runs, cycles launched, resets, counters)"""
        v = [self.L.mkt_get(i) for i in range(7)]
        return v[0], v[1], v[2], v[3:6]

    PLAIN = [[0], [100, 101], [200, 201, 202], [300, 301, 302, 303], [400]]

    def test_the_tokens_and_counts_are_mk_steps(self) -> None:
        for lefts in ([-1] * 5, [100] * 5, [100, -1, 100, 0, 100]):  # (mk_step in between takes the cycle that runs)
            self.open()
            for k, left in enumerate(lefts):
                self.assertEqual(self.step(left), self.PLAIN[k])
                n = sum(map(len, self.PLAIN[:k + 1]))
                self.assertEqual(self.get(), (int(left > 0), k + 1 + int(left > 0), 0, [k + 1, n - k - 1, n - k - 1]))

    def test_no_launch_past_the_reply(self) -> None:
        for left, ahead in ((5, 1), (4, 1), (3, 0), (1, 0), (0, 0), (-1, 0)):  # (cycle 2 has three tokens)
            self.open()
            self.step(-1), self.step(-1)
            self.assertEqual(self.step(left), self.PLAIN[2])
            self.assertEqual(self.get()[0], ahead, left)
        self.open(end_at=201)  # (the end token, wherever it stands in the cycle)
        self.step(), self.step()
        self.assertEqual(self.step(), [200, END, 202])
        self.assertEqual(self.get()[0], 0)

    def test_the_running_cycle_ends_before_anything_else(self) -> None:
        """its tokens join the sequence, counted nowhere; the stand-in engine aborts on work beside a running cycle"""
        L, three = self.L, sum(self.PLAIN[:3], [])
        t = (ctypes.c_int * 2)(7, 8)
        for call, want, seq in ((L.mkt_finish, 0, three), (L.mkt_committed, 6, three), (L.mkt_park_need, 77, three),
                                (lambda: L.mkt_keep_warm(1), 5, three), (lambda: L.mkt_truncate(4), 0, three[:4]),
                                (lambda: L.mkt_prefill(t, 2), 5, three + [7, 8]), (L.mkt_slot_prefill, 0, three), (self.seq, three, three)):
            self.open()
            self.step(), self.step()
            self.assertEqual(self.get(), (1, 3, 0, [2, 1, 1]))
            self.assertEqual(call(), want)
            self.assertEqual(self.get(), (0, 3, 0, [2, 1, 1]))
            self.assertEqual(self.seq(), seq)
            self.assertEqual(L.mkt_finish(), 0)  # (nothing runs: nothing happens)
            self.assertEqual(self.step(-1), self.PLAIN[3])
        self.open()
        self.step()
        self.assertEqual((L.mkt_keep_warm(0), self.get()[0]), (5, 1))  # (any thread may stop the load: no engine work there)

    def test_an_error_of_the_cycle_ahead_is_the_next_calls(self) -> None:
        L = self.L
        t = (ctypes.c_int * 1)(7)
        for kw, text in (({"fail_start": 2}, "the launch"), ({"fail_end": 2}, "the cycle")):
            for call in (self.step, L.mkt_finish, self.seq, L.mkt_committed, L.mkt_park_need, lambda: L.mkt_prefill(t, 1),
                         L.mkt_slot_prefill, lambda: L.mkt_truncate(3)):
                self.open(**kw)
                self.assertEqual([self.step(), self.step()], self.PLAIN[:2])  # (their caller gets them)
                self.assertEqual(self.get()[2], 0)
                r = call()
                self.assertIn(r, (-1, text))
                self.assertEqual(L.mkt_err().decode(), text)
                self.assertGreaterEqual(self.get()[2], 1)
                self.assertEqual((self.get()[0], self.seq()), (0, []))  # (once: the sequence is reset, the next prompt works)
                self.assertEqual(L.mkt_prefill(t, 1), 5)
            self.open(**kw)
            self.step(), self.step()
            self.assertEqual((L.mkt_keep_warm(1), L.mkt_get(6), self.seq()), (5, 1, []))

    def test_a_launch_that_cannot_be_made_is_met_again(self) -> None:
        self.open(room=3)
        self.assertEqual([self.step(), self.step()], self.PLAIN[:2])
        self.assertEqual(self.get(), (0, 2, 0, [2, 1, 1]))
        self.assertEqual(self.step(), "context full")
        self.assertEqual((self.get()[2], self.seq()), (0, [0, 100, 101]))

    def test_a_small_buffer_is_refused_before_anything(self) -> None:
        self.open()
        self.step()
        self.assertIn("the buffer holds 7", self.step(cap=7))
        self.assertEqual((self.get()[:3], self.step()), ((1, 2, 0), self.PLAIN[1]))


class AheadEngine(cap.CapEngine):
    """CapEngine with the C calls' behaviour: a cycle launched ahead moves the sequence at once, only a step hands its tokens
    out, another call that needs an idle GPU ends it (`drained`: which)"""

    steps_ahead = True

    def __init__(self, model, sizes=lambda k: 1, fail=None):
        super().__init__(model, sizes)
        self.run, self.drained, self.launched, self.fail, self.warm = None, [], 0, fail, 0
        self.n = [0, 0, 0]

    def _launch(self):
        self.launched += 1
        self.run = "decode: a CUDA error (test)" if self.launched == self.fail else super().step()

    def _take(self):
        out, self.run = self.run, None
        if isinstance(out, str):
            self.seq, self.dn_c = [], 0
            raise RuntimeError(out)
        return out

    def step_ahead(self, left):
        if self.run is None:
            self._launch()
        out = self._take()
        self.n = [self.n[0] + 1, self.n[1] + 7, self.n[2] + len(out) - 1]
        if len(out) < left and self.voc.EOG not in out:
            self._launch()
        return out

    def step(self):
        return self.step_ahead(0)

    def step_finish(self):
        if self.run is not None:
            self._take()

    def stats(self):
        return tuple(self.n)

    def _idle(self, what):
        if self.run is not None:
            self.drained.append(what)
            self._take()

    def keep_warm(self, on=True):
        self._idle("keep_warm")
        self.warm += 1
        return 0.0

    def sequence(self):
        self._idle("sequence")
        return super().sequence()

    def truncate(self, n):
        self._idle("truncate")
        super().truncate(n)

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        self._idle("prefill")
        return super().prefill(toks, ck_at, cks)


class ServerTests(unittest.TestCase):
    setUpClass = classmethod(cap.ThinkCapTests.setUpClass.__func__)
    ask = cap.ThinkCapTests.ask

    def serve(self, eng, setting, ahead):
        srv, http_ = cap.ThinkCapTests.serve(self, eng, setting)
        srv.ahead = ahead
        return srv, http_

    def pair(self, think, setting="off"):
        """a server without step ahead and one with it, for same"""
        out = []
        for ahead in (False, True):
            eng = AheadEngine(cap.Model(cap.Vocab(), think))
            out.append((eng, *self.serve(eng, setting, ahead)))
        return out

    def same(self, pair, sizes, launches=None, **body):
        """the reply (streamed and not), counters and the next request's reply with step ahead and without"""
        got, runs = [], []
        for eng, srv, http_ in pair:
            srv.__dict__.pop("metrics", None)
            eng.sizes, eng.launched, eng.warm, eng.n = sizes, 0, 0, [0, 0, 0]
            eng.fed.clear()
            r = [self.ask(http_, **body), self.ask(http_, stream=True, **body)]
            with srv.lock:  # (request_done of the last one is over)
                runs.append(eng.launched)
                c = srv.counters()
            r += [list(eng.fed), eng.n, [c[k] for k in ("decode_cycles", "draft_tokens", "draft_tokens_accepted", "thinking_cut")]]
            r.append(self.ask(http_, messages=[{"role": "user", "content": "another"}]))
            with srv.lock:
                self.assertEqual((eng.drained, eng.run, eng.warm), ([], None, 3), body)
            got.append(r)
        self.assertEqual(got[0], got[1], body)
        if launches is not None:  # (cycles past the replies' ends)
            self.assertEqual(runs[1] - runs[0], launches, body)
        return got[0]

    def test_replies_are_the_same_however_they_end(self) -> None:
        pair = self.pair(cap.lines(5) + "</think>\n\n")
        for size in (1, 3, 8):
            sizes = lambda k, size=size: size  # noqa: E731
            self.same(pair, sizes, launches=0)  # (by itself: the last cycle holds the end token)
            for limit in (1, 2, 30, 31, 32, 33, 34, 35, 36, 37):
                self.same(pair, sizes, launches=0, max_tokens=limit)
            self.same(pair, sizes, launches=2, stop=["w2x5"])  # (one cycle more has run in each of the two)

    def test_the_cap_at_each_place_of_a_cycle(self) -> None:
        """nothing is launched before the tokens that may be cut are looked at: the truncate finds the cycle's own tokens"""
        want, pair = None, self.pair(cap.lines(40), "95")
        for first in range(1, 9):
            for size in (1, 5, 8):
                r = self.same(pair, lambda k, first=first, size=size: first if k == 1 else size, launches=0)
                self.assertEqual(r[4][3], 2)
                want = want or r[0]
                self.assertEqual(r[0], want)

    def test_a_client_that_leaves(self) -> None:
        for size in (1, 5):
            eng = AheadEngine(cap.Model(cap.Vocab(), cap.lines(4000)), lambda k, size=size: size)
            real = eng._launch
            eng._launch = lambda real=real: (time.sleep(0.002), real())
            srv, http_ = self.serve(eng, "off", True)
            with socket.create_connection(("127.0.0.1", http_.port), timeout=5) as s:
                s.sendall(base._request({"messages": [{"role": "user", "content": "go"}], "stream": True, "max_tokens": 6000}))
                s.recv(4096)
            t0 = time.monotonic()
            while (srv.counters()["requests_cancelled"] < 1 or not eng.warm) and time.monotonic() - t0 < 10:
                time.sleep(0.01)
            with srv.lock:
                self.assertEqual((eng.run, eng.drained, eng.warm), (None, [], 1))
            self.assertEqual(self.ask(http_, max_tokens=20)[3], "length")

    def test_a_failed_cycle(self) -> None:
        """inside a reply: that request's error, as without step ahead; behind the end of one: its own reply is whole, the
        failure is logged, the next request is served"""
        think = cap.lines(5) + "</think>\n\n"
        for ahead in (False, True):
            eng = AheadEngine(cap.Model(cap.Vocab(), think), lambda k: 3, fail=5)
            _, http_ = self.serve(eng, "off", ahead)
            status, data = http_.post({"messages": [{"role": "user", "content": "go"}], "max_tokens": 4000})
            self.assertEqual((status, b"a CUDA error (test)" in data), (500, True))
            self.assertEqual(self.ask(http_)[3], "stop")
        eng = AheadEngine(cap.Model(cap.Vocab(), think), lambda k: 3)
        _, http_ = self.serve(eng, "off", True)
        whole = self.ask(http_, stop=["w2x5"])
        n = eng.launched
        eng = AheadEngine(cap.Model(cap.Vocab(), think), lambda k: 3, fail=n)
        srv, http_ = self.serve(eng, "off", True)
        self.assertEqual(self.ask(http_, stop=["w2x5"]), whole)
        self.assertEqual(self.ask(http_)[3], "stop")
        with srv.lock:
            self.assertEqual((srv.counters()["requests_failed"], eng.warm), (0, 2))

    def test_a_follow_up_reads_the_sequence_once(self) -> None:
        eng = base._StoreEngine(["a", "b"])
        case = types.SimpleNamespace(mk=self.mk, serve=lambda eng: base._HttpCase.serve(self, eng))
        srv, http_ = base.HostCacheTests.serve_store(case, eng, side_max=0, park_mib=4)
        reads, real = [], eng.sequence
        eng.sequence = lambda: reads.append(1) or real()
        msgs = [{"role": "user", "content": "x" * 2000}]
        http_.post({"messages": msgs, "max_tokens": 4})
        reads.clear()
        http_.post({"messages": msgs + [{"role": "assistant", "content": "ab"}, {"role": "user", "content": "more"}], "max_tokens": 4})
        self.assertEqual(len(reads), 1)


if __name__ == "__main__":
    unittest.main()
