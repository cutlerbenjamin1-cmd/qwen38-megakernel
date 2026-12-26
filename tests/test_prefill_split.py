"""How the batched prefill deals its work, without a GPU: prefill_host.cu's ex_plan, pf_nb and pf_parts and engine_impl.h's ex_part,
ex_cap and pf_part_run, cut out of the sources into a small library (a C++ compiler on PATH).

Attention (MK_EXACT): every split item's units cover each of its key segments once, and no two partial sums share memory or lie
outside the buffers that are idle then (MK_PF_SLOTS): never on the k / v rows that a ring slot's later pieces still read.
GEMMs (MK_PF_PARTS): the launches of one GEMM cover its rows once, read no input row that one launch would not, and are
pf_nb's one launch where they must be."""
import ctypes
import itertools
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
#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <utility>
#include <vector>
@CONST@
typedef unsigned short __half;
typedef int cudaStream_t;
namespace pf { struct Out { float * y; int ldy; int mode; __half * yh; }; }
template <class T> static T * dalloc(size_t) { return reinterpret_cast<T *>((uintptr_t) 1 << 40); } // (addresses only)
struct MKEngine { struct Impl {
    struct { int cap; __half * xh, * xh2, * dq; float * y1; } hp{};
    size_t y1_floats = 0;
    int a2_slots = 0, ex_segt = 128, nsm = 82;
    bool ex_split = true;
    void alloc(int cap) {
        hp.cap = cap;
@ALLOC@
    }
    bool pf_slots = true;
@PART@
@CAP@
    @PLAN_T@
    std::map<std::tuple<int, int, size_t, size_t, bool>, ExPlan> ex_memo;
    ExPlan ex_plan(int T, int n0, std::pair<size_t, size_t> cap, bool late = false);
    int pf_bn_force = 0;
    int pf_nb(int ntok, int nrt) const;
    @PFPART@
    int pf_part_lvl = 2;
    bool pf_beside = false;
    int pf_parts(int ntok, int nrt, bool whole, PfPart (&part)[2]) const;
@RUN@
}; };
@FUNCS@
static MKEngine::Impl I;
// the plan of T queries at n0 with `cap` chunk rows: out = {nfull, S, h, nA, slots of the first and the second buffer}
EXPORT void mkt_plan(int nsm, int cap, int fused, int slots, int pieces, int T, int n0, int late, int * out) {
    I.a2_slots = nsm, I.pf_slots = slots != 0;
    I.alloc(cap);
    I.hp.y1 = reinterpret_cast<float *>((uintptr_t) 2 << 40);
    I.y1_floats = (size_t) cap * (fused ? VD : FF);
    const auto c = I.ex_cap(pieces);
    const auto p = I.ex_plan(T, n0, c, late != 0);
    const int v[] = {p.nfull, p.S, p.h, p.nA, (int) c.first, (int) c.second};
    std::copy(v, v + 6, out);
}
// ex_part's buffers and the idle memory at that time, as (address, bytes): first, second, the block xh2 | xh | dq, y1, and the
// first byte of y1 behind the k / v rows
EXPORT void mkt_mem(int pieces, long long * out) {
    const auto p = I.ex_part(pieces);
    const size_t cap = I.hp.cap;
    const long long v[] = {(long long) (uintptr_t) p.first, (long long) (uintptr_t) p.second, (long long) (uintptr_t) I.hp.xh2,
                           (long long) ((uintptr_t) (I.hp.dq + cap * QKV) - (uintptr_t) I.hp.xh2), (long long) (uintptr_t) I.hp.y1,
                           (long long) I.y1_floats * 4, (long long) (uintptr_t) (I.hp.y1 + cap * 2 * KVD), (long long) (uintptr_t) I.hp.xh,
                           (long long) (uintptr_t) I.hp.dq};
    std::copy(v, v + 9, out);
}
// the launches of a GEMM of ntok rows, as (first row, rows, NB, output row): how many
EXPORT int mkt_gemm(int nsm, int ntok, int nrt, int lvl, int beside, int st, int bn, int glu, int * out) {
    I.nsm = nsm, I.pf_part_lvl = lvl, I.pf_beside = beside != 0, I.pf_bn_force = bn;
    static float y[4];
    static __half yh[4];
    const pf::Out O{glu ? nullptr : y, 5120, 1, glu ? yh : nullptr};
    int n = 0;
    I.pf_part_run(ntok, nrt, O, st, [&](const MKEngine::Impl::PfPart & p, int t0, const pf::Out & o) {
        const long long d = glu ? o.yh - yh : o.y - y;
        const int v[] = {t0, p.rows, p.nb, (o.y != nullptr) == !glu && o.mode == 1 && d % 5120 == 0 ? (int) (d / 5120) : -1};
        std::copy(v, v + 4, out + 4 * n++);
    });
    return n;
}
EXPORT int mkt_nb(int nsm, int ntok, int nrt) { return I.nsm = nsm, I.pf_bn_force = 0, I.pf_nb(ntok, nrt); }
'''


def _src(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _cut(path, head):
    src = _src(path)
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_prefill_split.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _line(path, pattern):
    m = re.findall(pattern, _src(path), re.M)
    if len(m) != 1:
        raise LookupError(f"{path}: {pattern!r}: {len(m)} matches: update tests/test_prefill_split.py")
    return m[0]


SH, IMPL, HOST = "mk_shared.cuh", "engine_impl.h", "prefill_host.cu"
HD, A2_Q, A2_K, NKV, KVD, AB = 256, 16, 32, 4, 1024, 640
PART = 6 * A2_Q * HD + 2 * 6 * A2_Q
NRT = (8, 40, 48, 80, 96, 272, 1940)  # the row tiles of the model's matrices


def _tu():
    parts = {
        "@CONST@": "\n".join([_line(SH, r"^constexpr int D = .*;$"), _line(SH, r"^constexpr int QKV = .*;$"),
                              f"constexpr int HD = {HD}, NKV = {NKV};", _line(SH, r"^constexpr int A2_Q = 16, .*;$").replace("A2_LD = HD + 8, ", ""),
                              _line(SH, r"^constexpr int A2_PART = .*$")]),
        "@ALLOC@": "\n".join(_line(HOST, rf"^        hp\.{b} = .*;$") for b in ("xh2", "xh", "dq")),
        "@PART@": _cut(IMPL, "    std::pair<float *, float *> ex_part(bool pieces) {"),
        "@CAP@": _cut(IMPL, "    std::pair<size_t, size_t> ex_cap(bool pieces) const {"),
        "@PLAN_T@": _line(IMPL, r"^    (struct ExPlan \{.*\};)$"),
        "@PFPART@": _line(IMPL, r"^    (struct PfPart \{.*\};)$"),
        "@RUN@": _cut(IMPL, "    template <class F> void pf_part_run("),
        "@FUNCS@": "\n".join(_cut(HOST, h) for h in ("auto MKEngine::Impl::ex_plan(", "int MKEngine::Impl::pf_nb(", "int MKEngine::Impl::pf_parts(")),
    }
    t = TU
    for k, v in parts.items():
        t = t.replace(k, v)
    return t


class PrefillSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="mk-pfsplit-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(cls.dir, "pfsplit.cpp"), Path(cls.dir, "pfsplit.dll" if os.name == "nt" else "pfsplit.so")
        src.write_text(_tu(), encoding="utf-8")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)

    def plan(self, nsm, cap, fused, slots, pieces, T, n0, late=0):
        out = (ctypes.c_int * 6)()
        self.L.mkt_plan(nsm, cap, fused, slots, pieces, T, n0, late, out)
        mem = (ctypes.c_longlong * 9)()
        self.L.mkt_mem(pieces, mem)
        return list(out), list(mem)

    def check_plan(self, nsm, cap, fused, slots, pieces, T, n0, late=0):
        (nfull, S, h, nA, c0, c1), (p0, p1, blk, blk_n, y1, y1_n, y1_free, xh, dq) = self.plan(nsm, cap, fused, slots, pieces, T, n0, late)
        nq = (T + A2_Q - 1) // A2_Q
        N = nq * NKV
        ns = N - nfull
        self.assertTrue(0 < nfull <= N or ns == N)
        self.assertEqual((xh - blk, dq - xh), (2 * cap * 17408, 2 * cap * 10240))
        if ns == 0:
            return 0
        for i in range(nfull, N):  # (item i's units: segments 0 .. h - 1, then one each)
            t0 = i % nq * A2_Q
            segs = -(-((n0 + t0 + min(A2_Q, T - t0) - 1) // A2_K + 1) // 128)
            self.assertGreaterEqual(h + S - 1, segs)
        self.assertGreaterEqual(h, 1)
        self.assertLessEqual(nA * S, c0)
        self.assertLessEqual((ns - nA) * S, c1)
        used = [(p0, p0 + nA * S * PART * 4)] + ([(p1, p1 + (ns - nA) * S * PART * 4)] if ns > nA else [])
        idle = [(blk, blk + blk_n), (y1_free if pieces else y1, y1 + y1_n)]
        for a, b in used:
            self.assertTrue(any(x <= a and b <= y for x, y in idle), f"slots {a:#x} .. {b:#x} outside the idle buffers")
            self.assertEqual(a % 16, 0)
        if len(used) == 2:
            self.assertTrue(used[0][1] <= used[1][0] or used[1][1] <= used[0][0], "the two buffers overlap")
        return ns * S

    def test_partial_sums_stay_in_idle_memory(self):
        rng = random.Random(3)
        most = {0: 0, 1: 0}
        for _ in range(1500):
            cap = rng.choice((128, 512, 640, 1024, 1280, 1920, 2048))
            pieces, fused, nsm = rng.randrange(2), rng.randrange(4) > 0, rng.choice((41, 82, 82, 128))
            n0 = rng.randrange(0, 262144 // 32) * 32
            T = rng.randrange(1, cap + 1)
            if pieces:  # (a piece ends at the next multiple of ATT_BUCKET)
                T = min(T, AB - n0 % AB)
            for slots in (0, 1):
                k = self.check_plan(nsm, cap, fused, slots, pieces, T, n0)
                most[slots] = max(most[slots], k)
                # (MK_PF_HEAD's last attention layer: slots cost bus time there, so its plan never takes more of them)
                self.assertLessEqual(self.check_plan(nsm, cap, fused, slots, pieces, T, n0, late=1), k)
        self.assertGreater(most[1], most[0])

    def test_a_ring_slots_plan_is_not_cut_short_by_its_room(self):
        """a 480-row piece at 187,040 (a follow-up on preset F at chunk 1280) wants more partial slots than xh2 and xh hold"""
        old, new = (self.plan(82, 1280, 1, slots, 1, 480, 187040)[0] for slots in (0, 1))
        self.assertEqual((old[4] + old[5], new[4] + new[5]), (713, 1190))
        self.assertGreater((120 - new[0]) * new[1], 713)
        self.assertGreater(old[2], new[2])  # (the head unit, whose segments one SM reads alone)

    def gemm(self, ntok, nrt, nsm=82, lvl=2, beside=0, st=0, bn=0, glu=0):
        out = (ctypes.c_int * 64)()
        n = self.L.mkt_gemm(nsm, ntok, nrt, lvl, beside, st, bn, glu, out)
        return [tuple(out[4 * i:4 * i + 4]) for i in range(n)]

    def test_a_gemms_launches_cover_its_rows_once(self):
        two = 0
        for nsm, nrt in itertools.product((41, 82, 128), NRT):
            for ntok in [*range(1, 700, 7), 128, 256, 288, 384, 400, 512, 544, 1000, 1024, 1249, 1280, 2047, 2048]:
                p = self.gemm(ntok, nrt, nsm, glu=ntok % 2)
                self.assertIn(len(p), (1, 2))
                row = 0
                for t0, rows, nb, out in p:
                    self.assertEqual((t0, out), (row, row))
                    self.assertIn(nb, (32, 64, 128))
                    self.assertGreater(rows, 0)
                    self.assertLessEqual(t0 + -(-rows // nb) * nb, -(-ntok // 128) * 128)  # (the input rows it reads)
                    row += rows
                self.assertEqual(row, ntok)
                if len(p) == 2:
                    self.assertEqual((p[0][1] % 128, p[0][2]), (0, 128))
                    two += 1
        self.assertGreater(two, 100)

    def test_when_a_gemm_stays_whole(self):
        for ntok, nrt in itertools.product((96, 288, 400, 544, 1280), NRT):
            nb = self.L.mkt_nb(82, ntok, nrt)
            for kw in ({"lvl": 0}, {"lvl": 1, "beside": 1}, {"st": 1}, {"st": 1, "beside": 1}):
                self.assertEqual(self.gemm(ntok, nrt, **kw), [(0, ntok, nb, 0)], kw)
            self.assertEqual(self.gemm(ntok, nrt, bn=64), [(0, ntok, 64, 0)])
            self.assertEqual(self.gemm(ntok, nrt, lvl=1), self.gemm(ntok, nrt, beside=1))

    def test_the_last_tile_of_a_few_rows_is_a_launch_of_its_own(self):
        for nrt in (40, 272):  # (ffn_down, attention / delta-net out; the fused gate / up)
            for ntok in (288, 544):
                self.assertEqual(self.gemm(ntok, nrt), [(0, ntok - 32, 128, 0), (ntok - 32, 32, 32, ntok - 32)])
            for ntok in (256, 1024, 1280):  # (whole tiles)
                self.assertEqual(self.gemm(ntok, nrt), [(0, ntok, 128, 0)])


if __name__ == "__main__":
    unittest.main()
