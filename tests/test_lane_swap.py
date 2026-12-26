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
@OWN@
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
        void sticky_check() noexcept {} // (the device works: tests/test_step_errors.py)
        Lane & lane_ok(int k);
        void lane_fed(int) const {}
        void slots_fit(const std::vector<int> &, int, int, int) const {} // (tests/test_slot_buffers.py)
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
            lane_out_nothrow();
            batched++;
            return std::vector<std::vector<int>>(ks.size());
        }
    };
    Impl * p_;
    std::vector<std::vector<int>> slots_step(const std::vector<int> & slots, int per = MAXD);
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
EXPORT void mkt_open(int n) { // (n lanes, the own sequence live, cView 0; the own sequence: 3 tokens at n 50)
    I = Impl{};
    I.lanes.resize(n);
    I.seq.assign(3, 9);
    I.hctl.n = 50;
    for (int k = 0; k < n; k++) I.lanes[k].seq.assign(10 + k, 1);
    dev_view = copies = fail_copy = 0;
}
// a call on the own sequence: one that runs it on the GPU (own_live), or a host-only one (OwnPeek, own_seq)
EXPORT void mkt_own() { I.own_live(); }
EXPORT int mkt_peek_n() {
    const Impl::OwnPeek own(I);
    return I.hctl.n;
}
EXPORT int mkt_own_seq_len() { return (int) I.own_seq().size(); }
EXPORT void mkt_depth(int d) { I.slot_depth = d; }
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
// 0 live, 1 live_view, 2 cView on the device, 3 its copies, 4 hs_quiesce calls, 5 swaps, 6 steps, 7 seq_view(), 8 batched,
// 9 the members' hctl.n, 10 their seq's length
EXPORT int mkt_get(int what) {
    const int v[] = {I.live, I.live_view, dev_view, copies, I.quiesces, I.swaps, (int) I.steps.size(), I.seq_view(), I.batched,
                     I.hctl.n, (int) I.seq.size()};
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
        "@OWN@": _line("engine_impl.h", r"^    int slot_depth = 0;\n(?:.*\n)*?    \};$"),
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
                               "batched", "n", "seq_len").index(what))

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
        self.L.mkt_own()  # (a call on the own sequence puts the slot away)
        self.assertEqual(self.get("live"), -1)
        self.assertEqual(self.get("copies"), 0)
        self.assert_current()

    def test_a_slot_sequence_copies_no_view(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_seq(1), 0)
        self.L.mkt_own()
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

    def test_a_slot_stays_live_between_its_lone_steps(self):
        self.L.mkt_open(2)
        for _ in range(3):
            self.assertEqual(self.L.mkt_step(0), 0)
            self.assertEqual((self.get("live"), self.get("quiesces"), self.get("swaps")), (0, 1, 1))
        self.assertEqual(self.L.mkt_seq(1), 0)  # (slot 0 out without hs_quiesce: lone steps only; slot 1 in with one)
        self.assertEqual((self.get("live"), self.get("quiesces")), (1, 2))
        self.L.mkt_own()  # (slot 1 out: a call without device work ran on it)
        self.assertEqual((self.get("live"), self.get("quiesces"), self.get("n"), self.get("seq_len")), (-1, 2, 50, 3))
        self.assert_current()

    def test_an_own_call_puts_a_slot_that_may_have_queued_copies_away_through_hs_quiesce(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_lane_in(0, 1), 0)  # (as slot_prefill leaves it: copies may be in flight)
        self.L.mkt_own()
        self.assertEqual((self.get("live"), self.get("quiesces")), (-1, 2))
        self.assert_current()

    def test_host_only_own_calls_leave_the_slot_live(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_step(0), 0)  # (slot 0 live, at n 1)
        q, s = self.get("quiesces"), self.get("swaps")
        self.assertEqual((self.L.mkt_peek_n(), self.L.mkt_own_seq_len()), (50, 3))  # (the own sequence's values)
        self.assertEqual((self.get("live"), self.get("n"), self.get("seq_len")), (0, 1, 10))  # (slot 0 still in place)
        self.assertEqual((self.get("quiesces"), self.get("swaps") - s, self.get("copies")), (q, 2, 0))

    def test_inside_a_slot_call_its_slot_stays_live(self):
        # (a slot call's public calls on its slot: prefill, truncate, reset, set_sampling, ...)
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_step(0), 0)
        self.L.mkt_depth(1)
        self.L.mkt_own()
        self.assertEqual((self.get("live"), self.L.mkt_peek_n(), self.L.mkt_own_seq_len()), (0, 1, 10))
        self.L.mkt_depth(0)

    def test_a_step_of_another_slot_puts_the_last_one_away(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_step(0), 0)
        self.assertEqual(self.L.mkt_step(1), 0)
        self.assertEqual((self.get("live"), self.get("quiesces"), self.get("swaps")), (1, 2, 3))
        self.assertEqual(self.L.mkt_step2(0, 1), 0)  # (a batched step: every slot out first)
        self.assertEqual((self.get("live"), self.get("quiesces")), (-1, 2))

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


# MKEngine's public calls that need no put-away of a slot the last slot call left live, each with its reason; every other
# one begins with Impl::own_live (it runs the own sequence on the GPU) or reads / sets the own sequence in place
# (OwnPeek, own_seq: host only, as the C API runs them without pausing the keep-warm load)
OWN_EXEMPT = {
    "MKEngine": "the constructor (no slots yet)",
    "~MKEngine": "~Impl puts a live slot away itself",
    "set_policy": "the policy and the draft head's weights are the engine's, not a sequence's",
    "cancel": "a host flag, callable from any thread",
    "prefill_progress": "host counters, callable from any thread",
    "checkpoint_pos": "reads checkpoints(), which reads the own sequence in place",
    "n_vocab": "static", "n_embd": "static", "maxd": "static", "warm_launch": "static",
    "exact": "a setting of the engine", "has_mtp": "a setting of the engine",
    "store_budget": "the host store (no sequence)", "store_reserve": "the host store (no sequence)",
    "store_info": "the host store's counters",
    "kv_sizes": "byte sizes of the formats, the same for every sequence",
    "keep_desc": "the GPU, the formats and sizes, the same for every sequence",
    "side_begin": "refused while slots are open",
    "side_end": "needs a side request: slots are never open then",
    "side_end_park": "needs a side request: slots are never open then",
    "side_unpark": "needs a side request: slots are never open then",
    "side_drop": "needs a side request: slots are never open then (and its reset() puts away)",
    "side_active": "a host flag",
    "park_drop": "a host store entry only",
    "slots_open": "a slot call (no slot is open before it)",
    "slot_begin": "a slot call", "slot_prefill": "a slot call", "slots_step": "a slot call",
    "slots_step_mixed": "a slot call", "slot_sequence": "a slot call", "slot_stats": "a slot's host counters",
    "slot_digest": "a slot call", "slot_match": "reads every sequence where the swap left it (seq_ref)",
}
OWN_FIRST = ("p_->own_live();", "const Impl::OwnPeek own(*p_);", "return p_->own_seq();")


def engine_calls():
    """[(file, line, name, first statement)] of every MKEngine member function defined in the engine's host files"""
    out = []
    for f in ("engine.cu", "host_store.cu", "lanes.cu", "state_files.cu", "ck_pool.cu", "prefill_host.cu", "loader.cu"):
        src = _src(f)
        for m in re.finditer(r"^[^\s#/].*?\bMKEngine::(~?\w+)\(", src, re.M):
            if m.group(0).rstrip("(").endswith("Impl::" + m.group(1)) or "MKEngine::Impl::" in m.group(0):
                continue
            depth, k = 0, m.end() - 1
            while True:  # (the parameter list)
                depth += {"(": 1, ")": -1}.get(src[k], 0)
                if depth == 0:
                    break
                k += 1
            j = src.index("{", k)
            if ";" in src[k:j]:  # (a declaration, not a definition)
                continue
            body = src[j + 1:]
            first = re.sub(r"\s+", " ", body[:body.index(";") + 1]).strip()
            out.append((f, src.count("\n", 0, m.start()) + 1, m.group(1), first))
    return out


class OwnEntryPoints(unittest.TestCase):
    def test_every_own_sequence_call_puts_a_live_slot_away_or_reads_in_place(self):
        calls = engine_calls()
        names = {c[2] for c in calls}
        for n in ("prefill", "step", "reset", "truncate", "sequence", "park_need", "slots_step", "store_info"):
            self.assertIn(n, names)  # (the scan finds the definitions)
        bad = [f"{f}:{ln} {n}: {first!r}" for f, ln, n, first in calls if n not in OWN_EXEMPT and first not in OWN_FIRST]
        self.assertEqual(bad, [], "a call on the own sequence that does not begin with own_live / OwnPeek / own_seq (or "
                                  "add it to OWN_EXEMPT with the reason it needs neither)")
        self.assertEqual(sorted(set(OWN_EXEMPT) - names - {"MKEngine", "~MKEngine"}), [])


if __name__ == "__main__":
    unittest.main()
