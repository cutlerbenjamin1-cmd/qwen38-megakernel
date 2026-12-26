"""The draft head's list of context blocks (mtp_attn.cuh; policy mtp1, dlist, dlfrom) without a GPU: engine.cu's set_tune, the
kernel's tile count, its split into chunks and the first tile behind the list, cut out of the sources into a small library (a C++
compiler on PATH). Whatever the policy says, a list names tiles that exist, a chunk of it fits the kernel's table, and a cache or
a setting that the one-row attention does not serve switches it off."""
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def read(f):
    return (ROOT / f).read_text(encoding="utf-8")


def cut(src, head):
    """the function whose text starts with head, at column 0"""
    a = src.index("\n" + head) + 1
    if src[a:src.index("\n", a)].endswith("}"):
        return src[a:src.index("\n", a) + 1]
    return src[a:src.index("\n}\n", a) + 3]


def const(name):
    """the declaration that defines the constant name, from mk_shared.cuh"""
    return re.search(r"^constexpr int (?:\w+ = [^;]*, )?" + name + r" = [^;]*;", read("mk_shared.cuh"), re.M).group(0)


TU = "#include <cstring>\n" + EXPORT + r"""
#include <algorithm>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <vector>
using std::max;
using std::min;
#define __device__
#define __forceinline__ inline
#define MK_KV_EMU 0
#define CK(x) (x)
@CONST@
enum { MS_LI, MS_ND, MS_P, MS_N };
static int s_mtp[MS_N];
enum { LNF_DRAFT = 2 };
struct ModelW { const void * w; int L[1]; int tune, mix8, mix5, mtp1, dl_n, dl_from, lnf, sk_draft, sk_main; };
struct Bufs { int kvq8, att_i8, mtp_win, ctx; };
static ModelW cW;
static int ups;
namespace mkl { static int set_cW(const void * s, size_t n, size_t o) { return ups++, memcpy((char *) &cW + o, s, n), 0; } }
struct MKEngine { struct Impl {
    struct Policy { int tune = 0, mix8 = INT_MAX, mix5 = INT_MAX, mtp1 = 0, dlist = 0, dlfrom = 12288, lnf = 0, loud = 1; };
    ModelW hw{};
    Bufs hb{1, 0, 0, 0};
    struct Lane { Bufs hb; };
    std::vector<Lane> lanes; // (the parallel slots)
@REC@
    int sk_on(const Policy &) const { return 0; } // (the sketches: none here)
    int sk_main_on(const Policy &) const { return 0; }
    bool sk_lanes_on(const Policy &) const { return false; }
    void sk_report() {}
    bool set_loud(bool) { return false; } // (no loud channel: nothing to switch)
    void set_tune(const Policy & p);
}; };
@CUT@
static MKEngine::Impl I;
EXPORT void mkt_set(int kvq8, int att_i8, int win, int ctx, int mtp1, int dlist, int dlfrom, int * out) {
    I.hb = {kvq8, att_i8, win, ctx};
    MKEngine::Impl::Policy p;
    p.mtp1 = mtp1, p.dlist = dlist, p.dlfrom = dlfrom;
    I.set_tune(p);
    out[0] = cW.mtp1, out[1] = cW.dl_n, out[2] = cW.dl_from, out[3] = ups;
}
EXPORT void mkt_slots(int n, int ctx) { I.lanes.assign(n, {Bufs{1, 0, 0, ctx}}); }
// Bufs::da_rec's floats for a context of `rows` rows, and those that a recording pass at position P writes
EXPORT long long mkt_rec(int rows, int P, long long * writes) {
    *writes = (long long) ma_tiles(0, 0, P + 1) * NH;
    return (long long) MKEngine::Impl::da_rec_n(rows);
}
// a launch whose last catch-up row is at position P: the list's end (0: no list), and over its draft steps the most tiles read,
// the most chunks per kv head and the most tiles of a chunk
EXPORT int mkt_plan(int P, int nd, int lane, int * out) {
    s_mtp[MS_P] = P, s_mtp[MS_ND] = nd, s_mtp[MS_LI] = lane;
    const int t0 = mtp_list_t0(), np = t0 ? cW.dl_n : 0;
    out[0] = out[1] = out[2] = 0;
    for (int i = 1; i < 8; i++) {
        const int nt = ma_tiles(np, t0, P + i + 1);
        int nch, cs;
        attn_dims(nt * ATP, nch, cs);
        out[0] = max(out[0], nt), out[1] = max(out[1], nch), out[2] = max(out[2], cs / ATP);
    }
    return t0;
}
"""


class DraftList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cmd = compiler(cls.tmp.name)
        if cmd is None:
            cls.tmp.cleanup()
            raise unittest.SkipTest(NO_CXX)
        mk, ma = read("qwen38_mk.cu"), read("mtp_attn.cuh")
        text = "".join([cut(mk, "__device__ __forceinline__ void attn_dims(int L_ctx"), cut(ma, "__device__ __forceinline__ int ma_tiles("),
                        cut(mk, "__device__ __forceinline__ bool mtp_one_row()"), cut(mk, "__device__ __forceinline__ int mtp_list_t0()"),
                        cut(read("engine.cu"), "void MKEngine::Impl::set_tune(")])
        src = Path(cls.tmp.name, "dl.cpp")
        src.write_text(TU.replace("@CONST@", "\n".join(const(n) for n in ("ATP", "ATT_NCH", "ATT_BUCKET", "MA_NEW", "NH")))
                       .replace("@REC@", re.search(r"^    static size_t da_rec_n\(int rows\) .*$", read("engine_impl.h"), re.M).group(0))
                       .replace("@CUT@", text), encoding="utf-8")
        lib = Path(cls.tmp.name, "dl" + (".dll" if os.name == "nt" else ".so"))
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.tmp.name, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        cls.L = ctypes.CDLL(str(lib))

    @classmethod
    def tearDownClass(cls):
        unload(cls.L)
        cls.tmp.cleanup()

    def set(self, kvq8=1, att_i8=0, win=0, ctx=232016, mtp1=1, dlist=266, dlfrom=0):
        o = (ctypes.c_int * 4)()
        self.L.mkt_set(kvq8, att_i8, win, ctx, mtp1, dlist, dlfrom, o)
        return tuple(o)

    def plan(self, P, nd=7, lane=-1):
        o = (ctypes.c_int * 3)()
        return self.L.mkt_plan(P, nd, lane, o), *o

    def test_what_switches_the_one_row_passes_and_the_list_off(self):
        self.assertEqual(self.set()[:3], (1, 266, 266 * 32 + 1024))
        self.assertEqual(self.set(dlfrom=20000)[:3], (1, 266, 20000))
        self.assertEqual(self.set(dlist=0, dlfrom=5000)[:3], (1, 0, 5000))
        self.assertEqual(self.set(mtp1=0)[:2], (0, 0))
        for off in ({"kvq8": 0}, {"att_i8": 1}, {"win": 4096}):
            self.assertEqual(self.set(**off)[:2], (0, 0), off)
        self.assertEqual(self.set(ctx=16384 * 32 + 1)[:2], (1, 0))  # (the score table's end)
        n = self.set()[3]
        self.assertEqual(self.set()[3], n)  # (nothing changed: no upload)

    def test_slots_longer_than_the_score_table_switch_the_list_off(self):
        """a slot alone in a launch drafts by the list, over its own context"""
        for ctx, n in ((20000, 266), (16384 * 32, 266), (16384 * 32 + 64, 0)):
            self.L.mkt_slots(2, ctx)
            self.assertEqual(self.set(ctx=1088)[1], n, ctx)
        self.L.mkt_slots(0, 0)
        self.assertEqual(self.set(ctx=1088)[1], 266)

    def test_the_record_holds_every_tile_of_its_context(self):
        self.L.mkt_rec.restype = ctypes.c_longlong
        w = ctypes.c_longlong()
        for rows in (1088, 12288, 20032, 232064, 1 << 20):
            for P in (0, 31, 32, rows - 33, rows - 1):
                have = self.L.mkt_rec(rows, P, ctypes.byref(w))
                self.assertGreaterEqual(w.value, 24)
                self.assertLessEqual(w.value, have, (rows, P))
        s = read("lanes.cu")
        s = s[s.index("int MKEngine::Impl::slots_open("):]
        # (several slots: one each, with scores and a list, since a batched launch uses them all; one: its own when it is longer than
        # the engine's context. Counted before they are allocated)
        self.assertIn("kv_rows(c) > hb.ctx ? da_rec_n(kv_rows(c)) * sizeof(float) + 16 : 0", s[:s.index("auto slots_need") + 700])
        self.assertIn("(size_t) n * (da_rec_n(kv_rows(c)) * sizeof(float) + MA_TILES * sizeof(short) + MA_PICK * sizeof(int) + 3 * 16)", s)
        self.assertIn("if (n > 1 || kv_rows(lctx) > hb.ctx) b.da_rec = dalloc<float>(da_rec_n(kv_rows(lctx)));", s)
        self.assertIn("b.da_sc = dalloc<unsigned short>(MA_TILES);", s)
        self.assertIn("b.da_ls = dalloc<int>(MA_PICK);", s)
        self.assertLess(s.index("l.hb = hb;"), s.index("b.da_rec = dalloc<float>"))

    def test_no_list_below_its_context_for_one_draft_or_in_a_slot(self):
        self.set(dlfrom=12000)
        self.assertEqual([self.plan(P)[0] > 0 for P in (100, 11998, 11999, 50000)], [False, False, True, True])
        self.assertEqual(self.plan(50000, nd=1)[0], 0)
        self.assertEqual(self.plan(50000, lane=0)[0], 0)

    def test_a_list_names_tiles_that_exist_and_its_chunks_fit(self):
        chunk = int(re.search(r"MA_CHUNK = (\d+)", read("mk_shared.cuh")).group(1))
        for n in (1, 40, 266, 606):
            frm = self.set(dlist=n)[2]
            for P in list(range(frm - 1, frm + 700)) + list(range(99990, 100070)) + [231990]:
                t0, nt, nch, tiles = self.plan(P)
                self.assertGreaterEqual(t0, n, P)
                self.assertGreaterEqual(P + 1 - 32 * t0, 1024)
                self.assertLessEqual(nt, n + 34, P)
                self.assertLessEqual(nch, 20)
                self.assertLessEqual(tiles, chunk)
                if n == 266:
                    self.assertEqual((nch, tiles), (20, 15))  # (80 items of 15 tiles: every block has the same work)

    def test_the_policy_key_and_the_docs_name_the_longest_list(self):
        pick = 20 * 32 - 1024 // 32 - 2
        self.assertIn("MA_PICK = ATT_NCH * MA_CHUNK - MA_NEW / ATP - 2;", read("mk_shared.cuh"))
        self.assertIn(f'pol.dlist = pol_int(k, v, 0, MA_PICK, "an integer from 0 to {pick}")', read("engine.cu"))
        self.assertIn(f"(0-{pick}; ", read("docs/CONFIGURATION.md"))


if __name__ == "__main__":
    unittest.main()
