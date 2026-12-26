"""Per-slot draft vocabularies without a GPU: engine.cu's dv_ functions, lanes.cu's dv_lane_reply and
host_store.cu's dv_set, cut out of the sources into a small library (a C++ compiler on PATH) around host arrays that stand in for the device copies and
for cW's draft list (its id pointer and row count). Each sequence (the engine's own, two slots) keeps its own list on its
own device copy; a slot's row-count word follows its list; cW is pointed at the live sequence's list only by dv_point, and a
list's row count reaches cW only while cW reads that list. The engine's own list without slots takes the same copies as
before (ids into its buffer, the count to cW). The asynchronous copies read their pinned source as late as the device may:
when the host next waits for it. A launch must find its own list then. A sequence with more words than the list holds
keeps those used last (the reference below), the same ones however it was built, and one that fits all of its words, in
the order of their first use."""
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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
constexpr int DV_EXTRA = 16, VOCAB = 1000, BASE = 10, CAP = BASE + DV_EXTRA, TOPK_MAX = 3;
struct float2 { float x, y; };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToDevice = 3 };
#define CK(x) do { if ((x) != 0) throw std::runtime_error("a failed copy"); } while (0)
struct Mat { int N, type; };
struct ModelW { Mat head, head_d; const int * draft_ids; };
static ModelW cWdev; // the device's constant copy of hw
static std::string ops; // (one letter per device operation: i ids, w a count word, c cW's count, p cW's pointer)
static int bufs[3][1 + CAP]; // [0] the engine's own list (its count word unused), [1 + k] slot k: the count word, then the ids
static char tag(const void * d) {
    for (int b = 0; b < 3; b++)
        if (d == &bufs[b][0]) return 'w';
    return 'i';
}
// the stream's work the host has not waited for: asynchronous copies, and launches (d null) that must read the list `want`
struct Late { void * d; const void * s; size_t n; std::vector<int> want; };
static std::vector<Late> late;
static int bad = 0; // (launches that read another list)
static void host_wait() {
    for (const Late & c : late) {
        if (c.d) memcpy(c.d, c.s, c.n);
        else bad += cWdev.head_d.N != (int) c.want.size() || memcmp(cWdev.draft_ids, c.want.data(), c.want.size() * sizeof(int));
    }
    late.clear();
}
static int cudaMemcpy(void * d, const void * s, size_t n, int) { ops += tag(d); host_wait(); memcpy(d, s, n); return 0; }
static int cudaMemcpyAsync(void * d, const void * s, size_t n, int, int) { ops += tag(d); late.push_back({d, s, n, {}}); return 0; }
static int fail_at = 0; // (the write to cW from now on that fails: 0 none)
static int one_cW(const void * s, size_t n, size_t off) { // (the module that drafts: engine.cu's members of these names)
    if (fail_at > 0 && --fail_at == 0) return 1;
    ops += off == offsetof(ModelW, draft_ids) ? 'p' : 'c';
    host_wait();
    memcpy(reinterpret_cast<char *>(&cWdev) + off, s, n);
    return 0;
}
static int one_cW_async(const void * s, size_t n, size_t off) {
    if (fail_at > 0 && --fail_at == 0) return 1;
    ops += 'c';
    late.push_back({reinterpret_cast<char *>(&cWdev) + off, s, n, {}});
    return 0;
}
struct MKEngine { struct Impl {
    struct Span {
        int pos, nx, ny;
        int n() const { return nx * ny; }
    };
    static constexpr int DV_WORDS = DV_EXTRA - 1, DV_FREE = 4;
    struct DvWord { int at, id; };
    struct Lane {
        std::vector<int> seq;
        std::vector<Span> spans;
        std::vector<DvWord> dv_wait;
        std::vector<int> dv_fed;
        std::vector<int> dv_ids;
        std::vector<uint8_t> dv_in;
        int * dv_dev = nullptr, * dv_nw = nullptr, * dv_pin = nullptr;
    };
    ModelW hw{};
    std::vector<int> seq;
    std::vector<Span> spans;
    struct { int newest = 1, feed = 2; } pol;
    bool dv_told = false;
    std::vector<DvWord> dv_wait;
    std::vector<int> dv_fed;
    std::vector<int> dv_ids;
    std::vector<uint8_t> dv_in;
    int dv_base = BASE;
    int * dv_pin = nullptr;
    int * dv_dev = nullptr;
    int * dv_nw = nullptr;
    Lane lanes[2];
    int live = -1;
    bool dv_add(const int * toks, size_t n);
    void dv_reply(const int * toks, size_t n, const float2 * cand, int T);
    void dv_reset();
    void dv_rebuild(int n, const std::vector<Span> & sp, bool full = false);
    void dv_point();
    void dv_truncate(size_t n);
    void dv_set(const std::vector<int> & ids);
    void dv_lane_reply(Lane & l, const int * toks, size_t n, const float2 * cand, int T);
    void lane_dv_swap(Lane & l) { // (lane_swap's draft-vocabulary lines)
        std::swap(seq, l.seq);
        std::swap(spans, l.spans);
@SWAP@
    }
}; };
@FUNCS@
static MKEngine::Impl I;
static int pins[3][CAP + 1];
// a fresh engine with the base list BASE ids (100 + i); slots: copies of it as slots_open makes them; pinned: dv_pin or not
EXPORT void mkt_setup(int pinned) {
    I = MKEngine::Impl{};
    late.clear();
    bad = 0;
    memset(bufs, 0, sizeof bufs);
    I.dv_in.assign(VOCAB, 0);
    for (int i = 0; i < BASE; i++) {
        I.dv_ids.push_back(100 + i);
        I.dv_in[100 + i] = 1;
        bufs[0][i] = 100 + i;
    }
    I.dv_dev = bufs[0];
    I.dv_pin = pinned ? pins[0] : nullptr;
    I.hw.head_d.N = BASE;
    I.hw.draft_ids = bufs[0];
    cWdev = I.hw;
    for (int k = 0; k < 2; k++) {
        auto & l = I.lanes[k];
        l.dv_nw = &bufs[1 + k][0];
        l.dv_dev = &bufs[1 + k][1];
        l.dv_ids.assign(I.dv_ids.begin(), I.dv_ids.begin() + BASE);
        l.dv_in.assign(VOCAB, 0);
        for (int t : l.dv_ids) l.dv_in[t] = 1;
        memcpy(l.dv_dev, bufs[0], BASE * sizeof(int));
        *l.dv_nw = BASE;
        l.dv_pin = pinned ? pins[1 + k] : nullptr;
    }
    ops.clear();
}
EXPORT void mkt_live(int k) { // (lane_in / lane_out's swap: k = -1 the engine's own sequence)
    if (I.live >= 0) I.lane_dv_swap(I.lanes[I.live]);
    I.live = k;
    if (k >= 0) I.lane_dv_swap(I.lanes[k]);
}
// a solo launch of the live sequence; launches so far that did not read their sequence's list
EXPORT void mkt_launch() { I.dv_point(), late.push_back({nullptr, nullptr, 0, I.dv_ids}); }
EXPORT int mkt_bad() { return host_wait(), bad; }
// (wait_device after a launch comes before every add but dv_rebuild's)
EXPORT void mkt_add_only(const int * t, int n) { I.dv_add(t, (size_t) n); }
// a decode step's tokens: of the live sequence, of slot k in a batched launch; w: the words of its T rows, TOPK_MAX each
static std::vector<float2> rows(const int * w, int T) {
    std::vector<float2> c((size_t) T * TOPK_MAX);
    for (size_t i = 0; i < c.size(); i++) memcpy(&c[i].y, w + i, 4);
    return c;
}
EXPORT void mkt_step(const int * t, int n, const int * w, int T) {
    const std::vector<float2> c = rows(w, T);
    host_wait(), I.seq.insert(I.seq.end(), t, t + n);
    I.dv_reply(t, (size_t) n, T ? c.data() : nullptr, T);
}
EXPORT void mkt_lane_step(int k, const int * t, int n, const int * w, int T) {
    const std::vector<float2> c = rows(w, T);
    host_wait(), I.lanes[k].seq.insert(I.lanes[k].seq.end(), t, t + n);
    I.dv_lane_reply(I.lanes[k], t, (size_t) n, T ? c.data() : nullptr, T);
}
EXPORT void mkt_feed(int n) { I.pol.feed = n; }
// a prefill that leaves the sequence t, with an image over positions ip .. ip + in - 1 (in 0: none)
EXPORT void mkt_prefill(const int * t, int n, int ip, int in) {
    I.seq.assign(t, t + n), I.spans.clear();
    if (in) I.spans.push_back({ip, in, 1});
    I.dv_rebuild(n, I.spans);
}
EXPORT void mkt_rebuild(const int * t, int n) { mkt_prefill(t, n, 0, 0); }
EXPORT void mkt_newest(int on) { I.pol.newest = on; }
EXPORT void mkt_set(const int * t, int n) { I.dv_set(std::vector<int>(t, t + n)); }
EXPORT void mkt_point() { I.dv_point(); }
template <class F> static int failing(int k, F f) { // (f's k-th write to cW fails; 1: it threw)
    fail_at = k;
    try {
        f();
    } catch (const std::runtime_error &) {
        return 1;
    }
    return fail_at = 0;
}
EXPORT int mkt_point_failing(int k) { return failing(k, [] { I.dv_point(); }); }
// what 0: dv_add, 1: dv_set of t (its second count: dv_truncate's comes first), 2: dv_truncate to n ids; the count's copy to cW fails
EXPORT int mkt_count_failing(int what, const int * t, int n) {
    host_wait();
    return failing(what == 1 ? 2 : 1, [&] {
        if (what == 0) I.dv_add(t, (size_t) n);
        else if (what == 1) I.dv_set(std::vector<int>(t, t + n));
        else I.dv_truncate((size_t) n);
    });
}
EXPORT void mkt_trunc(int n) { I.dv_truncate((size_t) n); }
// whether token t is marked as in the live list (dv_in)
EXPORT int mkt_in(int t) { return I.dv_in[t]; }
EXPORT const char * mkt_ops() { return ops.c_str(); }
EXPORT void mkt_ops_clear() { ops.clear(); }
// cW's list: which buffer (0 own, 1 / 2 slot 0 / 1, -1 other) and its count; the host mirror must equal it
EXPORT int mkt_cw_buf() {
    host_wait();
    if (I.hw.draft_ids != cWdev.draft_ids || I.hw.head_d.N != cWdev.head_d.N) return -2;
    for (int b = 0; b < 3; b++)
        if (cWdev.draft_ids == (b ? &bufs[b][1] : bufs[0])) return b;
    return -1;
}
EXPORT int mkt_cw_n() { return host_wait(), cWdev.head_d.N; }
// buffer b's ids (n of them) into out; its count word
EXPORT void mkt_buf(int b, int * out, int n) { host_wait(), memcpy(out, b ? &bufs[b][1] : bufs[0], n * sizeof(int)); }
EXPORT int mkt_word(int b) { return host_wait(), bufs[b][0]; }
// sequence s's host list (s = -1 own, 0 / 1 slot), wherever it is now; its size
EXPORT int mkt_list(int s, int * out) {
    const std::vector<int> & v = (s == I.live) ? I.dv_ids : s < 0 ? I.lanes[I.live].dv_ids : I.lanes[s].dv_ids;
    memcpy(out, v.data(), v.size() * sizeof(int));
    return (int) v.size();
}
'''


def _cut(path, head):
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lane_dv.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _swap_lines():
    """lane_swap's draft-vocabulary swaps, as written there"""
    body = _cut("lanes.cu", "void MKEngine::Impl::lane_swap(Lane & l) {")
    lines = re.findall(r"std::swap\((dv_\w+), l\.\1\);", body)
    if sorted(lines) != sorted(["dv_ids", "dv_in", "dv_wait", "dv_fed", "dv_dev", "dv_nw", "dv_pin"]):
        raise LookupError(f"lanes.cu lane_swap: the draft-vocabulary swaps are {lines}")
    return "\n".join(f"        std::swap({m}, l.{m});" for m in lines)


ENGINE = ("bool MKEngine::Impl::dv_add(const int * toks, size_t n) {",
          "void MKEngine::Impl::dv_reply(const int * toks, size_t n, const float2 * cand, int T) {",
          "void MKEngine::Impl::dv_point() {", "void MKEngine::Impl::dv_reset() {", "static bool dv_pick(std::vector<int> & text, ",
          "void MKEngine::Impl::dv_rebuild(int n, const std::vector<Span> & sp, bool full) {",
          "void MKEngine::Impl::dv_truncate(size_t n) {")


def ints(*v):
    return (ctypes.c_int * max(1, len(v)))(*v), len(v)


class LaneDraftVocab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-lanedv-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            tu = (TU.replace("@SWAP@", _swap_lines())
                  .replace("@FUNCS@", "\n".join([_cut("engine.cu", h) for h in ENGINE] +
                                               [_cut("host_store.cu", "void MKEngine::Impl::dv_set(const std::vector<int> & ids) {"),
                                                _cut("lanes.cu", "void MKEngine::Impl::dv_lane_reply(Lane & l, const int * toks, size_t n, const float2 * cand, int T) {")])))
            src = Path(cls.dir, "lanedv.cpp")
            src.write_text(tu, encoding="utf-8")
            lib = Path(cls.dir, "lanedv.dll" if os.name == "nt" else "lanedv.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_ops.restype = ctypes.c_char_p
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    BASE = list(range(100, 110))

    def buf(self, b, n):
        out = (ctypes.c_int * n)()
        self.L.mkt_buf(b, out, n)
        return list(out)

    def lst(self, s):
        out = (ctypes.c_int * 64)()
        n = self.L.mkt_list(s, out)
        return list(out)[:n]

    def add(self, *t, rows=()):
        self.L.mkt_step(*ints(*t), ints(*sum(rows, ()))[0], len(rows))

    def lane_add(self, k, *t, rows=()):
        self.L.mkt_lane_step(k, *ints(*t), ints(*sum(rows, ()))[0], len(rows))

    def ops(self):
        o = self.L.mkt_ops().decode()
        self.L.mkt_ops_clear()
        return o

    def check(self):
        """every list's device copy holds its host list, every slot's count word its size; cW's count is its list's"""
        for s, b in ((-1, 0), (0, 1), (1, 2)):
            v = self.lst(s)
            self.assertEqual(self.buf(b, len(v)), v, f"sequence {s}")
            self.assertEqual(v[:10], self.BASE)
            if b:
                self.assertEqual(self.L.mkt_word(b), len(v), f"slot {s}'s count word")
        b = self.L.mkt_cw_buf()
        self.assertGreaterEqual(b, 0, "cW's mirror differs from cW, or points at no list")
        return b

    def run_both(self, f):
        for pinned in (1, 0):
            with self.subTest(pinned=pinned):
                self.L.mkt_setup(pinned)
                f(pinned)

    def test_own_list_alone_as_before(self):
        def f(pinned):
            self.add(200, 201, 100)
            self.assertEqual(self.lst(-1), self.BASE + [200, 201])
            self.assertEqual(self.ops(), "ic")  # (the ids into its buffer, the count to cW: no count word)
            self.add(300)  # (odd: padded with a duplicate)
            self.assertEqual(self.lst(-1), self.BASE + [200, 201, 300, 300])
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.L.mkt_cw_n(), 14)
            self.L.mkt_trunc(10)
            self.assertEqual(self.ops(), "icc")
            self.assertEqual(self.L.mkt_cw_n(), 10)
            self.L.mkt_point()
            self.assertEqual(self.ops(), "")  # (cW is its list already)
        self.run_both(f)

    def test_a_failed_copy_of_the_list_s_address_or_count_is_made_again(self):
        def f(pinned):
            for k in (1, 2):
                for live, n in ((0, 14), (-1, 12)):  # (the next launch: the same slot's, or the own sequence's)
                    self.L.mkt_setup(pinned)
                    self.add(200, 201)
                    self.lane_add(0, 300, 301, 302)
                    self.L.mkt_live(0)
                    self.assertEqual(self.L.mkt_point_failing(k), 1)
                    self.L.mkt_live(live)
                    self.L.mkt_point()
                    self.assertEqual((self.check(), self.L.mkt_cw_n()), (live + 1, n), f"copy {k}")
        self.run_both(f)

    def test_a_failed_copy_of_a_changed_list_s_count_is_made_again(self):
        def f(pinned):
            for what, t, n, want in ((0, (202, 203), 2, [200, 201, 202, 203]), (2, (), 10, []),
                                     (1, (*self.BASE, 300, 301), 12, [300, 301])):
                self.L.mkt_setup(pinned)
                self.add(200, 201)
                self.assertEqual(self.L.mkt_count_failing(what, ints(*t)[0], n), 1)
                self.L.mkt_launch()
                self.assertEqual(self.lst(-1), self.BASE + want)
                self.assertEqual((self.check(), self.L.mkt_cw_n(), self.L.mkt_bad()), (0, 10 + len(want), 0), f"case {what}")
        self.run_both(f)

    def test_each_slot_its_own_list(self):
        def f(pinned):
            self.add(200, 201)  # (the engine's own sequence's conversation)
            self.ops()
            self.L.mkt_live(0)
            self.L.mkt_point()  # (slot 0's solo launch)
            self.assertEqual(self.ops(), "pc")
            self.assertEqual(self.check(), 1)
            self.add(300, 301)
            self.assertEqual(self.ops(), "icw" if pinned else "iwc")
            self.assertEqual(self.L.mkt_cw_n(), 12)
            self.L.mkt_live(-1)
            self.lane_add(1, 400, 401, 402, 403)  # (a batched launch's tokens of slot 1: cW reads slot 0's)
            self.assertEqual(self.ops(), "iw")
            self.assertEqual(self.check(), 1)
            self.assertEqual(self.lst(-1), self.BASE + [200, 201])
            self.assertEqual(self.lst(0), self.BASE + [300, 301])
            self.assertEqual(self.lst(1), self.BASE + [400, 401, 402, 403])
            self.lane_add(0, 300, 500)  # (slot 0's list is cW's: its count goes there too)
            self.assertEqual(self.lst(0), self.BASE + [300, 301, 500, 500])
            self.assertEqual(self.check(), 1)
            self.assertEqual(self.L.mkt_cw_n(), 14)
            self.L.mkt_point()  # (the engine's own sequence launches)
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.L.mkt_cw_n(), 12)
        self.run_both(f)

    def test_the_pad_takes_the_next_new_id(self):
        def f(pinned):
            self.add(300)  # (odd: padded with a duplicate)
            self.assertEqual(self.lst(-1), self.BASE + [300, 300])
            self.ops()
            self.add(301, 302)  # (the pad's slot takes 301, then 302 and a new pad)
            self.assertEqual(self.lst(-1), self.BASE + [300, 301, 302, 302])
            self.assertEqual(self.ops(), "ic")  # (one copy of the ids from the pad's slot, the count)
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.L.mkt_cw_n(), 14)
            self.add(300, 301, 302)  # (nothing new: the pad stays)
            self.assertEqual(self.lst(-1), self.BASE + [300, 301, 302, 302])
            self.assertEqual(self.ops(), "")
            self.add(303)  # (the pad's slot, an even count: no pad)
            self.assertEqual(self.lst(-1), self.BASE + [300, 301, 302, 303])
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.L.mkt_cw_n(), 14)
            self.lane_add(1, 400)  # (a slot's list: the same rule)
            self.lane_add(1, 401)
            self.assertEqual(self.lst(1), self.BASE + [400, 401])
            self.assertEqual(self.check(), 0)
        self.run_both(f)

    def test_a_launch_reads_the_list_of_its_time(self):
        def f(pinned):
            self.add(200, 201, 202)
            self.L.mkt_launch()
            self.add(203)  # (the pad's slot: staged again only after the launch's wait)
            self.L.mkt_launch()
            self.L.mkt_rebuild(*ints(300, 301))  # (no wait but the one of the truncate's copy)
            self.L.mkt_launch()
            self.assertEqual(self.lst(-1), self.BASE + [300, 301])
            self.L.mkt_live(0)
            self.L.mkt_rebuild(*ints(400, 401, 402))  # (cW reads the own list: the count word's copy waits)
            self.L.mkt_launch()
            self.L.mkt_rebuild(*ints(500))
            self.L.mkt_launch()
            self.L.mkt_live(-1)
            self.L.mkt_rebuild(*ints(600, 601, 602))  # (cW reads the slot's: no copy to make, dv_point's waits)
            self.L.mkt_launch()
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.L.mkt_bad(), 0)
        self.run_both(f)

    def test_an_add_right_after_a_launch_would_change_its_list(self):
        for pinned in (1, 0):  # (what the wait before each add is for; the synchronous copies have their own)
            self.L.mkt_setup(pinned)
            self.add(200, 201)
            self.L.mkt_launch()
            self.L.mkt_add_only(*ints(202, 203))
            self.assertEqual(self.L.mkt_bad(), pinned)

    def test_a_restored_list_has_whole_pairs(self):
        def f(pinned):
            self.L.mkt_set(*ints(*self.BASE, 200, 201, 202))  # (a list without its pad)
            self.assertEqual(self.lst(-1), self.BASE + [200, 201, 202, 202])
            self.assertEqual(self.check(), 0)
            self.assertEqual(self.L.mkt_cw_n(), 14)
            v = self.BASE + [300, 301, 302, 302]  # (as book_get copies it)
            self.L.mkt_set(*ints(*v))
            self.assertEqual(self.lst(-1), v)
            self.assertEqual(self.check(), 0)
            self.assertEqual([self.L.mkt_in(t) for t in (200, 300, 302)], [0, 1, 1])
        self.run_both(f)

    WORDS, KEEP = 15, 11  # (DV_WORDS and what a list picked past it holds: DV_FREE rows less)

    def want(self, text):
        """the list a prefill of text builds"""
        first = [t for t in dict.fromkeys(text) if t not in self.BASE]
        if len(first) <= self.WORDS:
            return self.BASE + first
        last = {t: i for i, t in enumerate(text) if t not in self.BASE}
        return self.BASE + sorted(last, key=last.get)[-self.KEEP:]

    def listed(self, s):
        v = self.lst(s)
        self.assertEqual(len(v) % 2, 0)
        return v[:-1] if v[-1] == v[-2] else v

    def test_a_full_list_keeps_the_words_used_last(self):
        def f(pinned):
            rng = random.Random(5)
            full = 0
            for case in range(300):
                words = [rng.randrange(95, 95 + rng.choice((12, 24, 60))) for _ in range(rng.randrange(1, 80))]
                self.L.mkt_rebuild(*ints(*words))
                self.assertEqual(self.listed(-1), self.want(words))
                have, k = self.listed(-1), rng.randrange(-1, 2)
                if k >= 0:  # (the same on a slot, by batched launches)
                    self.L.mkt_live(k)
                    self.L.mkt_rebuild(*ints(*words))
                    self.L.mkt_live(-1)
                for _ in range(rng.randrange(12)):  # (a reply)
                    out = [rng.randrange(95, 160) for _ in range(rng.randrange(1, 9))]
                    words += out
                    new = [t for t in dict.fromkeys(out) if t not in have]
                    if len(have) - 10 + len(new) <= self.WORDS:
                        have = have + new
                    else:  # (no room: the list of the text so far, with rows to spare)
                        last = {t: i for i, t in enumerate(words) if t not in self.BASE}
                        have, full = self.BASE + sorted(last, key=last.get)[-self.KEEP:], full + 1
                    if k >= 0:
                        self.lane_add(k, *out)
                    else:
                        self.add(*out)
                    self.assertEqual(self.listed(k), have)
                    self.assertLessEqual(set(out), set(have))
                self.L.mkt_launch()
                self.check()
                # the next prompt, or a rewind: the list of its text, whatever the reply left
                self.L.mkt_live(k)
                words = words[:rng.randrange(1, len(words) + 1)]
                self.L.mkt_rebuild(*ints(*words))
                self.assertEqual(self.listed(k), self.want(words))
                self.L.mkt_live(-1)
            self.assertGreater(full, 100)
            self.assertEqual(self.L.mkt_bad(), 0)
        self.run_both(f)

    def test_a_rows_words_wait_until_its_drafts_are_past(self):
        """the launch at n drafts from n + 2 on: a row that depends on the draft at position p is listed from n >= p - 1"""
        def rows(p, T):  # (row i of a launch at p: its words 500 + p + i, 600 + p + i; a third that is not among the best 2)
            return [(500 + p + i, 600 + p + i, 700) for i in range(T)]

        def f(pinned):
            for k in (-1, 1):
                step = self.add if k < 0 else lambda *t, **kw: self.lane_add(k, *t, **kw)
                self.L.mkt_setup(pinned)
                self.L.mkt_live(k)
                self.L.mkt_rebuild(*ints(100, 101))  # (its last token at position 1: the first launch begins there)
                self.L.mkt_live(-1)
                step(200, rows=rows(1, 5))  # (no draft accepted: the next launch begins at 2, so the rows up to position 3)
                self.assertEqual(self.listed(k), self.BASE + [200, 501, 601, 502, 602, 503, 603])
                step(103, rows=[(100, 101, 102)] * 5)  # (at 2, the next at 3: position 4)
                self.assertEqual(self.listed(k)[17:], [504, 604])
                step(103, 103)  # (a greedy launch, or none of its own rows: the waiting ones go on)
                self.assertEqual(self.listed(k)[19:], [505, 605])
                self.check()
                self.L.mkt_live(k)
                self.L.mkt_rebuild(*ints(100, 101, 200, 103))  # (the next prompt: the text's words alone)
                self.L.mkt_live(-1)
                self.assertEqual(self.listed(k), self.BASE + [200])
                step(103, rows=rows(3, 5))
                self.L.mkt_live(k)
                self.L.mkt_rebuild(*ints(100, 101, 200))  # (a rewind drops the waiting words too)
                self.L.mkt_live(-1)
                step(103, 103, 103, 103)
                self.assertEqual(self.listed(k), self.BASE + [200])
        self.run_both(f)

    def test_feed_off_and_ids_no_list_holds(self):
        def f(pinned):
            self.add(200, rows=[(-1, -1, -1), (300, -1, -1)])  # (an unfilled list)
            self.assertEqual(self.listed(-1), self.BASE + [200, 300])
            self.L.mkt_feed(0)
            self.add(201, rows=[(301, 302, 303)] * 3)
            self.assertEqual(self.listed(-1), self.BASE + [200, 300, 201])
        self.run_both(f)

    def test_a_reply_that_fills_the_list_keeps_its_newest_fed_words(self):
        def f(pinned):
            text = [200 + i for i in range(9)]
            self.L.mkt_rebuild(*ints(*text))
            self.add(100, rows=[(300, 301, 0), (302, 303, 0)])
            self.assertEqual(self.listed(-1), self.BASE + text + [300, 301, 302, 303])
            self.add(209, rows=[(304, 305, 0)])  # (16 words for 15 rows: 9 of the text's, the last DV_FREE / 2 fed)
            self.assertEqual(self.listed(-1), self.BASE + text[1:] + [209, 304, 305])
            self.assertEqual(self.check(), 0)
        self.run_both(f)

    def test_images_hold_no_words(self):
        def f(pinned):
            for n in (10, 40):  # (a list that fits, and one that does not)
                words = [200 + i for i in range(n)]
                toks = words[:7] + [900 + i for i in range(6)] + words[7:]
                self.L.mkt_prefill(*ints(*toks), 7, 6)
                self.assertEqual(self.listed(-1), self.want(words))
        self.run_both(f)

    def test_newest_off_keeps_the_first_words(self):
        def f(pinned):
            self.L.mkt_newest(0)
            words = [200 + i for i in range(12)]
            self.L.mkt_rebuild(*ints(*words))
            self.add(300, 301, 302, 303, 304)
            self.add(200, 305)
            self.assertEqual(self.listed(-1), self.BASE + words + [300, 301, 302])
            self.L.mkt_rebuild(*ints(*words, 300, 301, 302, 303, 304, 200, 305))
            self.assertEqual(self.listed(-1), self.BASE + words + [300, 301, 302])
            self.assertEqual(self.check(), 0)
        self.run_both(f)

    def test_truncate_a_slot_cw_does_not_read(self):
        def f(pinned):
            self.lane_add(1, 400, 401)
            self.L.mkt_live(1)  # (slot_begin of slot 1: a rewind before its launch re-points cW)
            self.ops()
            self.L.mkt_trunc(10)
            self.assertEqual(self.ops(), "w")  # (its count word only: cW reads the engine's own list)
            self.assertEqual(self.check(), 0)
            self.L.mkt_point()
            self.assertEqual(self.check(), 2)
            self.assertEqual(self.L.mkt_cw_n(), 10)
        self.run_both(f)


if __name__ == "__main__":
    unittest.main()
