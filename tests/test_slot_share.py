"""The shared beginnings of parallel slots without a GPU: lanes.cu's choice of a checkpoint and of the rows' source (seq_ref,
slot_resume, share_pick), where a prompt saves shared checkpoints (share_plan, share_place) and how the pool's places join a
slot's checkpoints for a prefill (ShareLend), and what a start from a shared one that fails part way leaves (share_take), cut
out of the source around the Impl members they use. The bits are checked on
the GPU: scripts/capi_checks.py, cases slots_share_*."""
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

TU = EXPORT + r'''
#include <algorithm>
#include <climits>
#include <cstdio>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
struct Ctl { int n = 0, dn_c = 0, mtp_valid = 0; };
struct Bufs { int kvn = 0, kvwin = 2048; };
constexpr int ATT_BUCKET = 640;
struct MKEngine { struct Impl {
    struct CkSlot { int mem = -1; int pos = -1; bool ring_ok = true, pin = false; Ctl ctl{}; }; // (mem: the block's number)
    struct Span { int pos; };
    struct Lane {
        std::vector<int> seq, prompt;
        std::vector<CkSlot> ck;
        std::vector<Span> spans;
        Bufs hb{};
        Ctl hctl{};
        int lend_end = 0;
        bool dead = false;
        int save[2] = {0, 0};
    };
@SHARE@
@SEQREF@
@PICK@
    std::vector<ShareCk> shares;
    unsigned share_clock = 0;
@MIN@
    std::vector<Lane> lanes;
    int live = -1;
    std::vector<int> seq, pin_req;
    unsigned pin_stamp = 0, pin_clock = 0;
    std::vector<CkSlot> ck;
    std::vector<Span> spans;
    Bufs hb{};
    Ctl hctl{};
    int lend_end = 0;
    size_t ring_bytes_ck = 0;
    bool exact = true;
    void lend_fed(int n0, int end, bool batched);
    bool kv_ringed = false;
    int last_window() const { return 16384; }
@OWNROWS@
    int ck_find(int pos) const {
        for (int i = 0; i < (int) ck.size(); i++)
            if (ck[i].pos == pos && pos >= 0) return i;
        return -1;
    }
    SeqRef seq_ref(int k) const;
    int slot_resume(int k, const std::vector<int> & toks) const;
    SharePick share_pick(int k, const std::vector<int> & toks) const;
    void share_plan(int k, int from, int len, int most);
    int share_place(const std::vector<int> & lent) const;
@LEND@
    // share_take's calls: the fail_at-th from now on throws, as a CUDA error or for want of memory
    int fail_at = 0, fail_how = 0, calls = 0;
    void call() {
        if (++calls != fail_at) return;
        if (fail_how) throw std::bad_alloc();
        throw std::runtime_error("CUDA error");
    }
    struct { bool there = true; void clear() { there = false; } } cix;
    int ck_rs_slot = -1, kv_top = 0;
    bool memlog = false;
    void ck_wait_restore() { call(); }
    void ck_guard_state() { call(); }
    void stg_drain() { call(); }
    void ring_snap_guard() { call(); }
    void kv_copy(const Bufs &, int, int) { call(); }
    void ck_restore(int si) {
        ck_rs_slot = si;
        call();
        seq.resize(ck.at(si).pos);
        for (auto & o : ck)
            if (o.pos > ck[si].pos) o.pos = -1;
    }
    void ck_issue_restore() {
        if (ck_rs_slot < 0 || ck_rs_slot >= (int) ck.size()) abort();
        call();
        ck_rs_slot = -1;
        call();
    }
    void dv_rebuild(int, const std::vector<Span> &) { call(); }
    void lane_dead(int k, const std::string &) { lanes[k].dead = true; }
    void share_take(const SharePick & p, const std::vector<int> & toks);
}; };
@CODE@
static MKEngine::Impl I;
using P = MKEngine::Impl;
static std::vector<int> V(const int * p, int n) { return std::vector<int>(p, p + n); }
EXPORT void mkt_open(int n, int nck, int pool, int kvn, int rings) {
    I = P();
    I.lanes.resize(n);
    int b = 0;
    for (auto & l : I.lanes) {
        l.ck.resize(nck);
        for (auto & c : l.ck) c.mem = b++;
        l.hb.kvn = kvn;
    }
    I.shares.resize(pool);
    for (auto & s : I.shares) s.s.mem = b++;
    I.hb.kvn = kvn;
    I.ring_bytes_ck = rings;
}
static void swap_live() { // (lane_swap)
    if (I.live < 0) return;
    P::Lane & l = I.lanes[I.live];
    std::swap(I.seq, l.seq), std::swap(I.ck, l.ck), std::swap(I.spans, l.spans), std::swap(I.hb, l.hb), std::swap(I.hctl, l.hctl);
    std::swap(I.lend_end, l.lend_end);
}
EXPORT void mkt_live(int k) { swap_live(); I.live = k; swap_live(); }
// sequence k (-1: the engine's own; not the live one) holds seq[0, n), its prompt's length np, state at dn_c
EXPORT void mkt_seq(int k, const int * s, int n, int np, int dn_c) {
    if (k < 0) I.seq = V(s, n), I.lend_end = np, I.hctl.dn_c = dn_c;
    else I.lanes[k].seq = V(s, n), I.lanes[k].prompt = V(s, np), I.lanes[k].hctl.dn_c = dn_c;
}
EXPORT void mkt_ck(int k, int i, int pos, int ring_ok) {
    auto & c = k < 0 ? I.ck : I.lanes[k].ck;
    if ((int) c.size() <= i) c.resize(i + 1);
    c[i].pos = pos, c[i].ring_ok = ring_ok;
}
// the own sequence's next prefill, positions n0 .. end - 1: the rows of it that slots may copy then
EXPORT int mkt_fed(int n0, int end, int batched) {
    I.seq.resize(end, 7);
    I.lend_fed(n0, end, batched != 0);
    return I.seq_ref(-1).rows;
}
EXPORT void mkt_flags(int k, int dead, int kvn_own, int span, int ringed) {
    if (k >= 0) I.lanes[k].dead = dead;
    I.hb.kvn = kvn_own;
    I.kv_ringed = ringed;
    I.spans.clear();
    if (span >= 0) I.spans.push_back({span});
}
EXPORT void mkt_share(int e, const int * toks, int n, int named, int used) {
    I.shares[e].s.pos = n > 0 ? n : -1, I.shares[e].toks = V(toks, std::max(n, 0)), I.shares[e].named = named, I.shares[e].used = used;
}
EXPORT int mkt_resume(int k, const int * t, int n) { return I.slot_resume(k, V(t, n)); }
EXPORT void mkt_pick(int k, const int * t, int n, int * out) {
    const auto r = I.share_pick(k, V(t, n));
    out[0] = r.pos, out[1] = r.e, out[2] = r.src, out[3] = r.own, out[4] = r.most;
}
// slot k starts from what share_pick finds, the fail_at-th call inside throws: the calls made, or -1 when it threw; out: the
// restore still to be issued, the slot is dead
EXPORT int mkt_take(int k, const int * t, int n, int fail_at, int how, int * out) {
    mkt_live(k);
    const auto r = I.share_pick(k, V(t, n));
    I.calls = 0, I.fail_at = fail_at, I.fail_how = how;
    int made = -1;
    try {
        I.share_take(r, V(t, n));
        made = I.calls;
    } catch (const std::exception &) {
    }
    out[0] = I.ck_rs_slot, out[1] = I.lanes[k].dead;
    mkt_live(-1);
    return made;
}
EXPORT void mkt_plan(int k, const int * t, int n, int from, int len, int most, int * out) {
    I.lanes[k].prompt = V(t, n);
    I.share_plan(k, from, len, most);
    out[0] = I.lanes[k].save[0], out[1] = I.lanes[k].save[1];
}
EXPORT int mkt_place(const int * lent, int n) { return I.share_place(V(lent, n)); }
// a prefill of rows a .. b - 1 of slot k's prompt that saves the first `saved` of the lent positions and the slot's own `end`
// (< 0: none) in the free places, in the order ck_assign hands them out: the positions lent
EXPORT int mkt_lend(int k, int a, int b, int saved, int end, int * at) {
    mkt_live(k);
    int n = 0;
    {
        P::ShareLend L(I, I.lanes[k].prompt, I.lanes[k].save, a, b);
        std::vector<int> want(L.at.begin(), L.at.begin() + std::min((int) L.at.size(), saved));
        if (I.pin_req != L.at) return -1;
        I.pin_req.clear();
        if (end >= 0 && I.ck_find(end) < 0) want.push_back(end);
        for (int w : want)
            for (auto & c : I.ck)
                if (c.pos < 0) {
                    c.pos = w;
                    break;
                }
        for (int p : L.at) at[n++] = p;
    }
    mkt_live(-1);
    return n;
}
// (pos, block) of every checkpoint of slot k / of the pool (then named, used): their count
EXPORT int mkt_slot(int k, int * out) {
    int n = 0;
    for (auto & c : I.lanes[k].ck) out[n++] = c.pos, out[n++] = c.mem;
    return n / 2;
}
EXPORT int mkt_pool(int * out, int * len) {
    int n = 0;
    for (auto & e : I.shares) {
        *len++ = (int) e.toks.size();
        out[n++] = e.s.pos, out[n++] = e.s.mem, out[n++] = e.named, out[n++] = e.s.ctl.dn_c;
    }
    return n / 4;
}
'''


def _cut(src, head):
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{head!r} not found: the source changed, update tests/test_slot_share.py")
    j, depth = src.index("{", i + len(head)), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{head!r}: no closing brace")


def _tu():
    lanes = (ROOT / "lanes.cu").read_text(encoding="utf-8")
    impl = (ROOT / "engine_impl.h").read_text(encoding="utf-8")
    least = re.findall(r"^    static constexpr int SHARE_MIN = \d+;$", impl, re.M)
    if len(least) != 1:
        raise LookupError("engine_impl.h: SHARE_MIN's line not found: update tests/test_slot_share.py")
    code = [_cut(lanes, h) for h in ("auto MKEngine::Impl::seq_ref(", "void MKEngine::Impl::lend_fed(", "int MKEngine::Impl::slot_resume(", "auto MKEngine::Impl::share_pick(",
                                     "void MKEngine::Impl::share_plan(", "int MKEngine::Impl::share_place(",
                                     "MKEngine::Impl::ShareLend::~ShareLend()", "void MKEngine::Impl::share_take(")]
    # (the constructor's first brace is behind its initialiser list)
    code.append(_cut(lanes, "MKEngine::Impl::ShareLend::ShareLend(Impl & i, const std::vector<int> & prompt, const int (&save)[2], int a, int b) : I(i) "))
    return (TU.replace("@SHARE@", _cut(impl, "    struct ShareCk ") + ";").replace("@SEQREF@", _cut(impl, "    struct SeqRef ") + ";")
            .replace("@PICK@", _cut(impl, "    struct SharePick ") + ";").replace("@LEND@", _cut(impl, "    struct ShareLend ") + ";")
            .replace("@OWNROWS@", _cut(impl, "    int own_rows_from(")).replace("@MIN@", least[0]).replace("@CODE@", "\n".join(code)))


def _build(d):
    """the cut-out code as a shared library (None: no usable compiler on PATH)"""
    cmd = compiler(d)
    if cmd is None:
        return None
    src, lib = Path(d, "share.cpp"), Path(d, "share.dll" if os.name == "nt" else "share.so")
    src.write_text(_tu(), encoding="utf-8")
    r = subprocess.run(cmd(src.name, lib.name), cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
    return ctypes.CDLL(str(lib))


def _i(v):
    return (ctypes.c_int * max(1, len(v)))(*v)


SYS = list(range(100, 3300))  # 3,200 tokens that prompts share
S = 3200


class SlotShare(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-share-")
        try:
            cls.L = _build(cls.dir)
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise
        if cls.L is None:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise unittest.SkipTest(NO_CXX)

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    # ---- the library's calls ----
    def open(self, n=3, nck=2, pool=2, kvn=100000, rings=0):
        self.L.mkt_open(n, nck, pool, kvn, rings)

    def holds(self, k, prompt, reply=(), cks=(), fed=None):
        """sequence k read `prompt` (its first `fed` tokens) and decoded `reply`"""
        seq = list(prompt[:fed]) + list(reply)
        self.L.mkt_seq(k, _i(seq), len(seq), len(prompt), len(seq) - (1 if reply else 0))
        if fed is not None:  # (slot_begin keeps the whole prompt)
            self.L.mkt_plan(k, _i(prompt), len(prompt), 0, 0, 0, _i([0, 0]))
        for i, p in enumerate(cks):
            self.L.mkt_ck(k, i, p, 1)

    def share(self, e, toks, named=True, used=1):
        self.L.mkt_share(e, _i(toks), len(toks), named, used)

    def pick(self, k, toks):
        """(position, place in the pool or -1, the rows' sequence, the slot's own rows, the most a sequence holds)"""
        out = _i([0] * 5)
        self.L.mkt_pick(k, _i(toks), len(toks), out)
        return tuple(out)

    def resume(self, k, toks):
        return self.L.mkt_resume(k, _i(toks), len(toks))

    def plan(self, k, toks, at, length, most):
        out = _i([0, 0])
        self.L.mkt_plan(k, _i(toks), len(toks), at, length, most, out)
        return tuple(out)

    def lend(self, k, a, b, saved=2, end=-1):
        out = _i([0, 0])
        n = self.L.mkt_lend(k, a, b, saved, end, out)
        self.assertGreaterEqual(n, 0)
        return list(out)[:n]

    def slot(self, k):
        out = _i([0] * 40)
        n = self.L.mkt_slot(k, out)
        return [(out[2 * i], out[2 * i + 1]) for i in range(n)]

    def pool(self):
        out, ln = _i([0] * 40), _i([0] * 10)
        n = self.L.mkt_pool(out, ln)
        return [(out[4 * i], out[4 * i + 1], bool(out[4 * i + 2]), out[4 * i + 3], ln[i]) for i in range(n)]

    # ---- where a prompt starts ----
    def test_a_shared_checkpoint_needs_its_rows_somewhere(self):
        self.open()
        self.share(1, SYS)
        prompt = SYS + [7] * 50
        self.assertEqual(self.pick(1, prompt)[0], 0)  # (the state alone is no use)
        self.holds(0, SYS + [5] * 80, [9] * 30)
        self.assertEqual(self.pick(1, prompt), (S, 1, 0, 0, S))
        self.assertEqual(self.pick(0, prompt), (S, 1, 0, S, S))  # (slot 0's own rows: no copy)
        self.L.mkt_flags(0, 1, 100000, -1, 0)
        self.assertEqual(self.pick(1, prompt)[0], 0)  # (a failed slot's rows are undefined)

    def test_the_checkpoint_lies_inside_the_common_part(self):
        self.open()
        self.holds(0, SYS + [5] * 80)
        self.share(0, SYS)
        self.share(1, SYS[:2016], used=9)
        self.assertEqual(self.pick(1, SYS[:S - 1] + [7] * 50)[:2], (2016, 1))  # (one token short of the deeper one)
        self.assertEqual(self.pick(1, SYS[:S] + [7])[:2], (S, 0))
        self.assertEqual(self.pick(1, SYS)[:2], (2016, 1))  # (the prompt's last token is always fed)
        self.share(1, SYS[:2015] + [1], used=9)
        self.assertEqual(self.pick(1, SYS[:S - 1] + [7] * 50)[0], 0)  # (another text of that length)

    def test_decoded_rows_are_never_taken(self):
        """a prompt that quotes another slot's reply shares its prompt's rows only: up to the row before the prompt's last"""
        self.open()
        self.holds(0, SYS + [5] * 80, [9] * 400, cks=[3264])
        self.share(0, SYS + [5] * 80 + [9] * 80)
        more = SYS + [5] * 80 + [9] * 400 + [6] * 20
        self.assertEqual(self.pick(1, more), (3264, -1, 0, 0, S + 79))
        self.assertEqual(self.resume(0, more), 3264)  # (as in the slot itself)

    def test_a_prompt_still_being_read_gives_what_is_in(self):
        self.open()
        self.share(0, SYS)
        self.holds(0, SYS + [5] * 80, fed=S - 32)
        self.assertEqual(self.pick(1, SYS + [7] * 50)[0], 0)
        self.holds(0, SYS + [5] * 80, fed=S)
        self.assertEqual(self.pick(1, SYS + [7] * 50)[0], S)

    def test_with_a_live_slot_every_sequence_is_found_in_its_place(self):
        prompt = SYS + [7] * 50
        for live in (-1, 0, 1, 2):
            self.open()
            self.holds(-1, [3] * 40, cks=[32])
            self.holds(0, SYS + [5] * 80, cks=[S])
            self.holds(1, [4] * 900, cks=[896])
            self.L.mkt_live(live)
            self.assertEqual(self.pick(2, prompt), (S, -1, 0, 0, S), live)
            self.assertEqual(self.pick(1, prompt), (S, -1, 0, 0, S), live)
            self.assertEqual((self.resume(0, prompt), self.resume(1, prompt)), (S, 0), live)

    def test_the_own_sequence_as_the_source(self):
        prompt = SYS + [7] * 50
        for flags, kvn, want in (((100000, -1, 0), 100000, S), ((1280, -1, 0), 100000, 0), ((100000, 1500, 0), 100000, 0), ((100000, S, 0), 100000, S),
                                 ((100000, -1, 1), S - 2560, S), ((100000, -1, 1), S - 2592, 0), ((S - 2592, -1, 1), S - 2592, S), ((100000, -1, 0), S - 2592, S)):
            # (as it is; its main buffers end earlier; it holds an image; with window rings a slot of a shorter context takes no row
            # of its own last partition, unless the own context is as short)
            self.open(kvn=kvn)
            self.holds(-1, SYS + [5] * 80, cks=[S])
            self.L.mkt_flags(-1, 0, *flags)
            for live in (-1, 1):
                self.L.mkt_live(live)
                self.assertEqual(self.pick(1, prompt)[0], want, (flags, live))

    def test_the_own_sequence_never_lends_a_decoded_row(self):
        """(positions a prefill feeds, batched or by the megakernel; the rows lent then)"""
        for feeds in (((0, 100, 1, 99), (128, 300, 1, 99), (160, 400, 1, 99), (64, 200, 1, 199)),  # behind a reply, on the grid; a checkpoint of
                      # that second prompt has decoded rows before it; one of the first prompt has none
                      ((0, 100, 1, 99), (101, 102, 1, 99)),  # one token behind a reply
                      ((0, 96, 1, 95), (96, 97, 1, 95), (96, 300, 1, 95)),  # right behind the prompt: its last row is the megakernel's
                      ((0, 100, 1, 99), (64, 65, 1, 64), (64, 200, 1, 199)),
                      ((0, 100, 1, 99), (50, 300, 1, 50), (32, 300, 1, 299)),  # off the grid
                      ((0, 100, 0, 0), (0, 100, 1, 99), (64, 200, 0, 64))):  # MK_PREFILL=mk, a feed
            self.open()
            for n0, end, batched, want in feeds:
                self.assertEqual(self.L.mkt_fed(n0, end, batched), want, (feeds, n0, end))
        body = (ROOT / "engine.cu").read_text(encoding="utf-8")
        body = body[body.index("const bool batched = !feeds && "):]
        at = [body.index(x) for x in ("p_->pf_dirty = true;", "p_->lend_fed(n0, end, batched);", "p_->pf_run(")]
        self.assertEqual(at, sorted(at))

    def test_a_conversation_that_comes_back_brings_its_prompts_end(self):
        # (seq_ref lends the own sequence's rows up to lend_end - 1: another conversation's would lend rows that decode wrote)
        impl, store = ((ROOT / f).read_text(encoding="utf-8") for f in ("engine_impl.h", "host_store.cu"))
        fields = re.findall(r"(\w+)(?: = [^,;]+|\{\})?[,;]", re.sub(r"//.*|std::vector<\w+>|^.*\{\n", "", _cut(impl, "    struct Book {"), flags=re.M))
        self.assertIn("lend_end", fields)
        self.assertEqual(len(fields), 12, fields)
        for head, form in (("auto MKEngine::Impl::book_get() const -> Book {", r"k\.%s = "), ("void MKEngine::Impl::book_set(const Book & k) {", r"k\.%s\b")):
            body = _cut(store, head)
            self.assertEqual([f for f in fields if not re.search(form % f, body)], [], head)
        self.assertIn("I.resp0 = I.lend_end = P + 1;", _cut((ROOT / "state_files.cu").read_text(encoding="utf-8"), "void MKEngine::keep_put("))

    def test_a_checkpoint_without_its_window_rings_is_not_taken(self):
        self.open(rings=1)
        self.holds(0, SYS + [5] * 80, cks=[S])
        self.L.mkt_ck(0, 0, S, 0)
        self.assertEqual(self.pick(1, SYS + [7] * 50)[0], 0)
        self.L.mkt_ck(0, 0, S, 1)
        self.assertEqual(self.pick(1, SYS + [7] * 50)[0], S)

    def test_no_pool_shares_nothing(self):
        self.open(pool=0)
        self.holds(0, SYS + [5] * 80, cks=[S])
        self.assertEqual(self.pick(1, SYS + [7] * 50), (0, -1, -1, 0, 0))
        self.assertEqual(self.plan(1, SYS + [7] * 50, 0, S, S), (0, 0))

    def test_resume_in_the_slots_own_sequence(self):
        self.open()
        p, r = list(range(2000)), [9] * 100
        self.assertEqual(self.resume(0, p), 0)
        self.holds(0, p, r, cks=[1984, 960])
        self.assertEqual(self.resume(0, p + r + [5] * 40), 1984)  # (never behind the prompt's last row)
        self.assertEqual(self.resume(0, p), 1984)
        self.assertEqual(self.resume(0, p[:1500] + [5]), 960)
        self.assertEqual(self.resume(0, p[:900] + [5]), 0)
        self.holds(0, p, fed=1024)
        self.assertEqual(self.resume(0, p), 1024)  # (an unfinished prompt goes on from its end)

    # ---- a start from a shared checkpoint ----
    def test_a_start_that_fails_part_way(self):
        """from the pool's checkpoint and from another slot's own, with every call inside failing in turn: no block has two owners or
        none, no restore is left for a place that is gone, and the slot is dead, so that nobody reads or copies its rows"""
        prompt, blocks = SYS + [7] * 50, list(range(8))
        for own in (False, True):
            for how in (0, 1):
                k = 1
                while True:
                    self.open()
                    self.holds(0, SYS + [5] * 80, cks=[S if own else 3264])
                    self.holds(1, SYS[:500] + [8] * 900, cks=[1376, 480])
                    self.share(0, SYS[:2016] if own else SYS)
                    self.assertEqual(self.pick(1, prompt), (S, -1 if own else 0, 0, 500, S))
                    out = _i([0, 0])
                    made = self.L.mkt_take(1, _i(prompt), len(prompt), k, how, out)
                    self.assertEqual(sorted([m for s in range(3) for _, m in self.slot(s)] + [e[1] for e in self.pool()]), blocks, (own, how, k))
                    self.assertEqual((len(self.slot(1)), out[0]), (2, -1), (own, how, k))
                    self.assertEqual(out[1], made < 0, (own, how, k))
                    if made >= 0:
                        break
                    self.assertEqual(self.pick(2, SYS[:500] + [8] * 900 + [1])[0], 0)  # (its old sequence)
                    k += 1
                self.assertEqual((made, k), (9, 10))
                self.assertEqual(sorted(q for q, _ in self.slot(1)), [-1, 480])
                self.assertEqual(self.pick(2, prompt)[0], S)

    # ---- where a prompt saves ----
    def test_the_positions_a_prompt_saves(self):
        self.open()
        p = list(range(20000))
        self.assertEqual(self.plan(0, p, 0, 12010, 0), (12000, 0))  # (the 32-token grid)
        self.assertEqual(self.plan(0, p, 0, 12000, 15000), (12000, 14976))
        self.assertEqual(self.plan(0, p, 0, 12000, 8000), (12000, 8000))
        self.assertEqual(self.plan(0, p, 0, 12000, 12500), (12000, 0))  # (one of two that lie close together: the first)
        self.assertEqual(self.plan(0, p, 0, 12000, 11500), (0, 11488))
        self.assertEqual(self.plan(0, p, 11500, 12000, 11500), (0, 0))  # (the slot starts right before it)
        self.assertEqual(self.plan(0, p, 0, 1000, 1000), (0, 0))
        self.assertEqual(self.plan(0, p, 0, 19990, 19999), (0, 0))  # (the prompt's own checkpoint is there)
        self.assertEqual(self.plan(0, p, 0, 10 ** 9, -5), (0, 0))
        self.share(0, p[:12000])
        self.assertEqual(self.plan(0, p, 0, 12000, 15000), (0, 14976))  # (held already)
        self.assertEqual(self.plan(0, p, 0, 12000, 12500), (0, 0))

    def test_the_place_for_the_next_one(self):
        self.open(pool=3)
        self.assertEqual(self.L.mkt_place(_i([]), 0), 0)
        for e, (named, used) in enumerate(((True, 1), (False, 2), (True, 3))):
            self.share(e, SYS[:1024 + 32 * e], named, used)
        self.assertEqual(self.L.mkt_place(_i([]), 0), 0)  # (the longest unused)
        self.share(0, SYS[:1024], True, 9)
        self.assertEqual(self.L.mkt_place(_i([]), 0), 1)
        self.assertEqual(self.L.mkt_place(_i([1]), 1), 2)
        self.assertEqual(self.L.mkt_place(_i([1, 2]), 2), 0)  # (nothing else is left)
        self.assertEqual(self.L.mkt_place(_i([0, 1, 2]), 3), -1)
        self.open(pool=2)  # (prompts that part at a new point each time never push out the system prompt)
        self.share(0, SYS, True, 1)
        self.share(1, SYS[:2016], False, 5)
        self.assertEqual(self.L.mkt_place(_i([]), 0), 1)

    # ---- the pool's places in a prefill ----
    def test_a_saved_checkpoint_goes_to_the_pool_and_the_slot_keeps_its_own(self):
        self.open()
        p = SYS + [5] * 80
        self.plan(0, p, 0, S, 0)
        self.assertEqual(self.lend(0, 0, 1024), [])  # (not in this chunk)
        self.assertEqual(self.lend(0, 1024, len(p) - 1, end=3264), [S])
        self.assertEqual(sorted(q for q, _ in self.slot(0)), [-1, 3264])
        held = [e for e in self.pool() if e[0] >= 0]
        self.assertEqual([(q, named, dn, n) for q, _, named, dn, n in held], [(S, True, S, S)])

    def test_a_call_that_stops_before_the_position_leaves_the_place_free(self):
        self.open()
        self.plan(0, SYS + [5] * 80, 0, S, 0)
        self.assertEqual(self.lend(0, 0, S, saved=0), [S])
        self.assertEqual([e[0] for e in self.pool()], [-1, -1])
        self.assertEqual([q for q, _ in self.slot(0)], [-1, -1])

    def test_no_block_is_lost_or_held_twice(self):
        """random prefills of two slots with one or two positions, saved or not: every block stays in one place, a slot keeps
        its number of places, and what the pool holds is what was saved"""
        rnd = random.Random(5)
        self.open(n=2, nck=2, pool=2)
        text = list(range(9000))
        for _ in range(2000):
            k, n = rnd.randrange(2), rnd.randrange(2100, 9000)
            save = self.plan(k, text[:n], 0, rnd.randrange(0, 9000), rnd.randrange(0, 9000))
            a = rnd.randrange(0, 2000)
            before = [e for e in self.pool() if e[0] >= 0]
            for i in range(2):  # (the slot's own: any two of the prompt's grid points)
                self.L.mkt_ck(k, i, rnd.choice([-1, 32 * rnd.randrange(1, n // 32)]), 1)
            mine = {q for q, _ in self.slot(k)}
            saved = rnd.randrange(3)
            at = self.lend(k, a, n - 1, saved)
            self.assertEqual(at, [p for p in save if a < p <= n - 1 and p not in mine])
            blocks = [m for s in (0, 1) for _, m in self.slot(s)] + [e[1] for e in self.pool()]
            self.assertEqual(sorted(blocks), list(range(6)))
            self.assertEqual([len(self.slot(s)) for s in (0, 1)], [2, 2])
            pool = [e for e in self.pool() if e[0] >= 0]
            free = 2 - len(mine - {-1}) + len(at)
            for p in at[:min(saved, free)]:
                self.assertIn(p, [e[0] for e in pool])
            self.assertTrue(all(e[4] == e[0] == e[3] or e in before for e in pool), pool)
            self.assertTrue({q for q, _ in self.slot(k)} - {-1} <= mine)


if __name__ == "__main__":
    unittest.main()
