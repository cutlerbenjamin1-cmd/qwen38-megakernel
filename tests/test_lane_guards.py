"""The parallel slots' entry guards without a GPU: lanes.cu's lane_fed (a stepped slot whose prompt is not fully fed is
refused, as step_live refuses the own sequence) and engine_impl.h's rope_own_check (images on the engine's own sequence are
refused while the slots read its RoPE table), cut out of the sources into a small library (a C++ compiler on PATH) around
the Impl members they read; and that the calls that need them check before anything changes."""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
struct Ctl { int n = 0, dn_c = 0; };
struct float2 { float x, y; };
struct Bufs { const float2 * rope = nullptr; };
struct MKEngine { struct Impl {
    struct Lane { Bufs hb{}; std::vector<int> seq; Ctl hctl{}; std::vector<int> pend; };
    std::vector<Lane> lanes;
    int live = -1;
    Bufs hb{};
    Ctl hctl{};
    std::vector<int> seq;
@ROPE@
    void lane_fed(int k) const;
}; };
@FED@
static MKEngine::Impl I;
static float2 own_rope[1], lane_rope[1];
static std::string msg;
template <class F> static int run(F f) {
    try {
        f();
        return 0;
    } catch (const std::runtime_error & e) {
        msg = e.what();
        return 1;
    }
}
EXPORT void mkt_open(int n, int shared) { // (n lanes, each empty; the own sequence empty and live)
    I = MKEngine::Impl{};
    I.hb.rope = own_rope;
    I.lanes.resize(n);
    for (auto & l : I.lanes) l.hb.rope = shared ? own_rope : lane_rope;
}
// lane k's state (-1: the own sequence) as it is held now: the Impl's members for the live one
EXPORT void mkt_set(int k, int n, int dn_c, int seq_len, int pend) {
    const bool on = k == I.live;
    Ctl & c = on ? I.hctl : I.lanes[k].hctl;
    std::vector<int> & s = on ? I.seq : I.lanes[k].seq;
    c.n = n;
    c.dn_c = dn_c;
    s.assign(seq_len, 7);
    if (k >= 0) I.lanes[k].pend.assign(pend, 7);
}
EXPORT void mkt_swap(int k) { // (lane_swap's part of these members: lane k live, or back out with k = -1)
    if (I.live >= 0) {
        auto & l = I.lanes[I.live];
        std::swap(I.hb, l.hb), std::swap(I.hctl, l.hctl), std::swap(I.seq, l.seq);
    }
    I.live = k;
    if (k >= 0) {
        auto & l = I.lanes[k];
        std::swap(I.hb, l.hb), std::swap(I.hctl, l.hctl), std::swap(I.seq, l.seq);
    }
}
EXPORT int mkt_fed(int k) { return run([&] { I.lane_fed(k); }); }
EXPORT int mkt_rope() { return run([&] { I.rope_own_check(); }); }
EXPORT const char * mkt_msg() { return msg.c_str(); }
'''


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lane_guards.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _tu():
    return (TU.replace("@ROPE@", _cut("engine_impl.h", "    void rope_own_check() const {"))
            .replace("@FED@", _cut("lanes.cu", "void MKEngine::Impl::lane_fed(int k) const {")))


class LaneGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-laneguards-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "laneguards.cpp")
            src.write_text(_tu(), encoding="utf-8")
            lib = Path(cls.dir, "laneguards.dll" if os.name == "nt" else "laneguards.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_msg.restype = ctypes.c_char_p
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def refused(self, k):
        if self.L.mkt_fed(k) != 1:
            return False
        self.assertIn(f"slot {k}: its prompt is not fully prefilled", self.L.mkt_msg().decode())
        return True

    def test_fed_slot_steps(self):
        # after a prefill or a step: the sequence ends one past the device's position, everything before it committed
        self.L.mkt_open(2, 0)
        self.L.mkt_set(0, 40, 40, 41, 0)
        self.L.mkt_set(1, 40, 37, 41, 0)  # (accepted drafts not folded into the recurrent state yet)
        self.assertEqual(self.L.mkt_fed(0), 0)
        self.assertEqual(self.L.mkt_fed(1), 0)

    def test_pending_prompt_refused(self):
        # after slot_begin, or between slot_prefill chunks: prompt tokens queued (whatever the sequence)
        self.L.mkt_open(2, 0)
        self.L.mkt_set(0, 40, 40, 41, 1)
        self.assertTrue(self.refused(0))
        self.L.mkt_set(1, 0, 0, 0, 30)  # (a fresh slot_begin: nothing reused)
        self.assertTrue(self.refused(1))

    def test_unfed_state_refused(self):
        # nothing pending but the device not at the sequence's last token: a fresh slot, an abandoned prompt (rows-only
        # chunk: n == the sequence's length), a rewind / truncate (dn_c past n)
        self.L.mkt_open(1, 0)
        for n, dn_c, ln in ((0, 0, 0), (64, 64, 64), (40, 40, 40), (40, 41, 41), (40, 40, 45)):
            self.L.mkt_set(0, n, dn_c, ln, 0)
            self.assertTrue(self.refused(0), (n, dn_c, ln))

    def test_live_lane_reads_the_impl(self):
        # the live lane's state is in the Impl's members, its Lane holds the own sequence's
        self.L.mkt_open(2, 0)
        self.L.mkt_set(1, 40, 40, 41, 0)
        self.L.mkt_swap(1)
        self.assertEqual(self.L.mkt_fed(1), 0)
        self.L.mkt_set(1, 40, 40, 40, 0)
        self.assertTrue(self.refused(1))
        self.L.mkt_swap(-1)
        self.assertTrue(self.refused(1))

    def test_rope_shared_only(self):
        self.L.mkt_open(0, 0)
        self.assertEqual(self.L.mkt_rope(), 0)  # (no slots)
        self.L.mkt_open(2, 0)
        self.assertEqual(self.L.mkt_rope(), 0)  # (the slots' own table: longer than the engine's)
        self.L.mkt_open(2, 1)
        self.assertEqual(self.L.mkt_rope(), 1)
        self.assertIn("RoPE table", self.L.mkt_msg().decode())
        self.L.mkt_swap(0)  # (also while a lane is live: the pointers swap together)
        self.assertEqual(self.L.mkt_rope(), 1)
        self.L.mkt_swap(-1)


class GuardsAtEntry(unittest.TestCase):
    """the calls check before they change anything (source order: the check, then the first change)"""

    def order(self, path, head, first, then):
        body = _cut(path, head)
        i, j = body.find(first), body.find(then)
        self.assertGreaterEqual(i, 0, f"{path}: {head!r} has no {first!r}")
        self.assertGreaterEqual(j, 0, f"{path}: {head!r} has no {then!r}")
        self.assertLess(i, j, f"{path}: {head!r}: {first!r} after {then!r}")

    def test_slots_step(self):
        self.order("lanes.cu", "std::vector<std::vector<int>> MKEngine::slots_step(", "I.lane_fed(", "I.lanes_call(")

    def test_slots_step_mixed(self):
        self.order("lanes.cu", "std::vector<std::vector<int>> MKEngine::slots_step_mixed(", "p_->lane_fed(", "slot_prefill(")

    def test_prefill_images(self):
        head = "int MKEngine::prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact,\n"
        self.order("engine.cu", head, "p_->rope_own_check();", "p_->emb_reserve(")
        self.order("engine.cu", head, "p_->rope_own_check();", "p_->pf_dirty = true;")

    def test_score_logits_images(self):
        head = ("void MKEngine::score_logits(const std::vector<int> & tokens, int mk_from, int first, const LogitSink & sink,\n"
                "                            const std::vector<MKImage> & images) {")
        self.order("engine.cu", head, "p_->rope_own_check();", "reset();")

    def test_unpark_images(self):
        self.order("host_store.cu", "bool MKEngine::unpark(int id) {", "I.rope_own_check();", "reset();")


if __name__ == "__main__":
    unittest.main()
