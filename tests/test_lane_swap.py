"""A parallel slot's swaps in and out of the engine's members without a GPU: lanes.cu's set_cview, lane_in, lane_out,
lane_out_nothrow, lane_dead, lane_ok, MKEngine::slots_step and slot_sequence, the MK_LANE_OUT guard and engine_impl.h's
lanes_call and seq_view, cut out of the sources into a small library (a C++ compiler on PATH) around a fake Impl that
counts the copies of cView, the hs_quiesce calls and the swaps, and records each solo step's views.

Every kernel but the megakernel reads its buffer view from cView: whenever a call's lane_in asked for the view (and
after every lane_out) cView is the live sequence's. A slot's lone step launches the megakernel alone, which takes the
view from its Launch (seq_view), so it copies no cView. hs_quiesce runs on every swap-in; on a swap-out unless only
lone steps (stream-0 work) or calls without device work ran since the swap-in."""
import ctypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NSEQ = 4

TU = EXPORT + r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif
constexpr int MAXD = 8, NSEQ = @NSEQ@;
constexpr int view_full(int k) { return 1 + NSEQ + k; }
struct MKCudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct MKStats { long long cycles = 0, drafted = 0, accepted = 0; };
struct Ctl { int n = 0, n_acc = 0; };
static int dev_view = 0, copies = 0, fail_copy = 0; // (cView on the device, its copies; fail_copy: the next one fails)
#define CK(x) do { if ((x) != 0) throw MKCudaError("a failed copy"); } while (0)
namespace mkl {
static int set_cView(const void * v, size_t) {
    if (fail_copy) {
        fail_copy = 0;
        return 1;
    }
    dev_view = *static_cast<const int *>(v);
    copies++;
    return 0;
}
}
struct Rec { int live, live_view, view, dev; };
struct MKEngine {
    struct Impl {
        struct Lane {
            int ctx = 100;
            Ctl hctl{};
            std::vector<int> seq{1};
            std::vector<int> pend;
            int first = -1;
            bool dead = false;
            std::string dead_why;
            MKStats stats;
        };
        std::vector<Lane> lanes;
        int ctx = 100;
        Ctl hctl{};
        std::vector<int> seq{1};
        int live = -1;
        int live_view = 0;
        bool lane_quiet = false;
@SEQVIEW@
        int quiesces = 0, swaps = 0, batched = 0, fail_step = 0;
        std::vector<Rec> steps;
        void hs_quiesce() { quiesces++; }
        void lane_swap(Lane & l) {
            std::swap(ctx, l.ctx);
            std::swap(hctl, l.hctl);
            std::swap(seq, l.seq);
            swaps++;
        }
        void set_cview(int v);
        void lane_in(int k, bool view = true);
        void lane_out();
        void lane_out_nothrow() noexcept;
        void lane_dead(int k, const std::string & why);
        Lane & lane_ok(int k);
        void lane_fed(int) const {}
        void slots_ok(const std::vector<int> & slots) {
            for (int s : slots) lane_ok(s);
        }
@CALL@
        // step_live: one launch of the megakernel on the live sequence, which reads Launch::view = seq_view()
        int step_live(std::vector<int> & out) {
            steps.push_back({live, live_view, seq_view(), dev_view});
            if (fail_step) {
                fail_step = 0;
                throw MKCudaError("a failed step");
            }
            out.push_back(7);
            hctl.n++;
            return 1;
        }
        std::vector<std::vector<int>> lanes_step(const std::vector<int> & ks) {
            lane_out();
            batched++;
            return std::vector<std::vector<int>>(ks.size());
        }
    };
    Impl * p_;
    std::vector<std::vector<int>> slots_step(const std::vector<int> & slots);
    std::vector<int> slot_sequence(int slot);
};
using Impl = MKEngine::Impl;
@CVIEW@
@IN@
@OUT@
@NOTHROW@
@DEAD@
@OK@
@GUARD@
@STEP@
@SEQ@
static Impl I;
static MKEngine E{&I};
template <class F> static int run(F f) {
    try {
        f();
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}
EXPORT void mkt_open(int n) { // (n lanes, the own sequence live, cView 0)
    I = Impl{};
    I.lanes.resize(n);
    dev_view = copies = fail_copy = 0;
}
EXPORT int mkt_lane_in(int k, int view) { return run([&] { I.lane_in(k, view != 0); }); }
EXPORT int mkt_lane_out() { return run([&] { I.lane_out(); }); }
EXPORT int mkt_step(int k) { return run([&] { E.slots_step({k}); }); }
EXPORT int mkt_step2(int a, int b) { return run([&] { E.slots_step({a, b}); }); }
EXPORT int mkt_seq(int k) { return run([&] { E.slot_sequence(k); }); }
EXPORT void mkt_fail(int copy, int step) {
    fail_copy = copy;
    I.fail_step = step;
}
EXPORT int mkt_dead(int k) { return I.lanes[k].dead ? 1 : 0; }
// 0 live, 1 live_view, 2 cView on the device, 3 its copies, 4 hs_quiesce calls, 5 swaps, 6 steps, 7 seq_view(), 8 batched
EXPORT int mkt_get(int what) {
    const int v[] = {I.live, I.live_view, dev_view, copies, I.quiesces, I.swaps, (int) I.steps.size(), I.seq_view(), I.batched};
    return v[what];
}
// step i: 0 live, 1 live_view, 2 its Launch::view, 3 cView on the device
EXPORT int mkt_rec(int i, int what) {
    const Rec & r = I.steps[i];
    const int v[] = {r.live, r.live_view, r.view, r.dev};
    return v[what];
}
'''


def _src(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = _src(path)
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lane_swap.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _macro(path, head):
    """the #define starting with `head`, through its last continued line"""
    lines = _src(path).splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(head):
            j = i
            while lines[j].rstrip().endswith("\\"):
                j += 1
            return "\n".join(lines[i:j + 1])
    raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lane_swap.py")


def _line(path, pattern):
    m = re.search(pattern, _src(path), re.M)
    if not m:
        raise LookupError(f"{path}: {pattern!r} not found: the source changed, update tests/test_lane_swap.py")
    return m.group(0)


def tu():
    cuts = {
        "@SEQVIEW@": _line("engine_impl.h", r"^ *int seq_view\(\) const \{.*\}$"),
        "@CALL@": _cut("engine_impl.h", "    template <class F> void lanes_call("),
        "@CVIEW@": _cut("lanes.cu", "void MKEngine::Impl::set_cview("),
        "@IN@": _cut("lanes.cu", "void MKEngine::Impl::lane_in("),
        "@OUT@": _cut("lanes.cu", "void MKEngine::Impl::lane_out() {"),
        "@NOTHROW@": _cut("lanes.cu", "void MKEngine::Impl::lane_out_nothrow() noexcept {"),
        "@DEAD@": _cut("lanes.cu", "void MKEngine::Impl::lane_dead("),
        "@OK@": _cut("lanes.cu", "auto MKEngine::Impl::lane_ok("),
        "@GUARD@": _macro("lanes.cu", "#define MK_LANE_OUT()"),
        "@STEP@": _cut("lanes.cu", "std::vector<std::vector<int>> MKEngine::slots_step("),
        "@SEQ@": _cut("lanes.cu", "std::vector<int> MKEngine::slot_sequence("),
    }
    t = TU.replace("@NSEQ@", str(NSEQ))
    for k, v in cuts.items():
        t = t.replace(k, v)
    return t


def view_full(k):
    return 1 + NSEQ + k


class LaneSwap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-laneswap-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "laneswap.cpp")
            src.write_text(tu(), encoding="utf-8")
            lib = Path(cls.dir, "laneswap.dll" if os.name == "nt" else "laneswap.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def get(self, what):
        return self.L.mkt_get(("live", "live_view", "dev", "copies", "quiesces", "swaps", "steps", "seq_view",
                               "batched").index(what))

    def rec(self, i):
        return {k: self.L.mkt_rec(i, j) for j, k in enumerate(("live", "live_view", "view", "dev"))}

    def assert_current(self):
        """cView (on the device and as the host tracks it) is the live sequence's view"""
        self.assertEqual(self.get("dev"), self.get("seq_view"))
        self.assertEqual(self.get("live_view"), self.get("dev"))

    def test_a_lone_step_copies_no_view(self):
        self.L.mkt_open(2)
        for i in range(3):
            self.assertEqual(self.L.mkt_step(0), 0)
            r = self.rec(i)
            self.assertEqual((r["live"], r["view"]), (0, view_full(0)), "the step's launch is not on the slot's view")
        self.assertEqual(self.get("copies"), 0, "a lone step copied cView")
        self.assertEqual(self.get("live"), -1)  # (the slot call put the own sequence back)
        self.assert_current()

    def test_a_slot_sequence_copies_no_view(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_seq(1), 0)
        self.assertEqual(self.get("copies"), 0)
        self.assert_current()

    def test_a_call_that_asks_for_the_view_gets_it(self):
        self.L.mkt_open(3)
        self.assertEqual(self.L.mkt_lane_in(1, 0), 0)  # (a lone step's lane_in: cView stays 0)
        self.assertEqual((self.get("live"), self.get("dev"), self.get("seq_view")), (1, 0, view_full(1)))
        self.assertEqual(self.L.mkt_lane_in(1, 1), 0)  # (the same lane, now for a prefill: its view)
        self.assert_current()
        self.assertEqual(self.get("copies"), 1)
        self.assertEqual(self.L.mkt_lane_in(1, 1), 0)  # (current: no copy)
        self.assertEqual(self.get("copies"), 1)
        self.assertEqual(self.L.mkt_lane_in(2, 1), 0)  # (another lane: out (view 0), in (its view))
        self.assert_current()
        self.assertEqual(self.get("copies"), 3)
        self.assertEqual(self.L.mkt_lane_out(), 0)
        self.assert_current()

    def test_a_failed_view_copy_is_retried(self):
        self.L.mkt_open(2)
        self.L.mkt_fail(1, 0)
        self.assertEqual(self.L.mkt_lane_in(0, 1), 1)  # (the copy failed: cView still 0, and the host knows it)
        self.assertEqual(self.get("live_view"), self.get("dev"))
        self.assertEqual(self.L.mkt_lane_in(0, 1), 0)
        self.assert_current()

    def test_lone_steps_quiesce_on_the_way_in_only(self):
        self.L.mkt_open(2)
        for i in range(3):
            self.assertEqual(self.L.mkt_step(0), 0)
            self.assertEqual(self.get("quiesces"), i + 1, "a lone step's swap-out ran hs_quiesce")
        self.assertEqual(self.L.mkt_seq(1), 0)  # (no device work either)
        self.assertEqual(self.get("quiesces"), 4)

    def test_a_failed_step_goes_out_through_hs_quiesce(self):
        self.L.mkt_open(2)
        self.L.mkt_fail(0, 1)
        self.assertEqual(self.L.mkt_step(0), 1)
        self.assertEqual(self.get("quiesces"), 2)
        self.assertEqual((self.L.mkt_dead(0), self.get("live")), (1, -1))

    def test_a_call_that_may_queue_copies_quiesces_on_the_way_out(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_lane_in(0, 0), 0)  # (a lone step's swap-in, then a prefill on the same lane)
        self.assertEqual(self.L.mkt_lane_in(0, 1), 0)
        self.assertEqual(self.L.mkt_lane_out(), 0)
        self.assertEqual(self.get("quiesces"), 2)
        self.assertEqual(self.L.mkt_lane_in(1, 1), 0)
        self.assertEqual(self.L.mkt_lane_in(0, 0), 0)  # (lane 1 out: it may have queued copies)
        self.assertEqual(self.get("quiesces"), 5)

    def test_random_calls_keep_the_view_current(self):
        # every lane_in that asks for the view, every lane_out and every slot call's end leave cView the live sequence's;
        # every solo step runs on the live slot's view
        rng = random.Random(11)
        for _ in range(20):
            self.L.mkt_open(NSEQ)
            for _ in range(60):
                op, k = rng.randrange(6), rng.randrange(NSEQ)
                n0 = self.get("steps")
                if op == 0:
                    self.assertEqual(self.L.mkt_lane_in(k, 1), 0)
                    self.assert_current()
                elif op == 1:
                    self.assertEqual(self.L.mkt_lane_in(k, 0), 0)
                    self.assertEqual(self.get("live"), k)
                elif op == 2:
                    self.assertEqual(self.L.mkt_lane_out(), 0)
                    self.assert_current()
                elif op == 3:
                    self.assertEqual(self.L.mkt_step(k), 0)
                    r = self.rec(n0)
                    self.assertEqual((r["live"], r["view"]), (k, view_full(k)))
                elif op == 4:
                    self.assertEqual(self.L.mkt_step2(k, (k + 1) % NSEQ), 0)
                    self.assertEqual(self.get("steps"), n0)  # (a batched launch: not a solo step)
                else:
                    self.assertEqual(self.L.mkt_seq(k), 0)
                self.assertIn(self.get("dev"), (0, self.get("seq_view")))


if __name__ == "__main__":
    unittest.main()
