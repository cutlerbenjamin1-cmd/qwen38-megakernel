"""qwen38_mk.cu's sample_targets, the per-token rule of sampled decode (single-thread device code), with urand, cand_probs,
cand_draw and dq_prob cut out of the source into a small host library (a C++ compiler on PATH; the CUDA intrinsics it
uses are plain functions here). Sampled drafts: a row whose only candidate is the draft d has p(d) = 1, so the draft is
accepted with probability min(1, p(d) / q'(d)) = 1; a q'(d) summed from duplicate entries can round above 1 and fail the
test u q'(d) < p(d) for the largest u. The row then accepts d all the same and the next row is verified, as when the
test passes: every row up to the first one that keeps a token other than its draft gets its own token (main_control
reads them all)."""
import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <cstdint>
#include <cstring>
#include <math.h>
#define __device__
#define __forceinline__ inline
struct float2 { float x, y; };
static inline float2 make_float2(float x, float y) { return float2{x, y}; }
static inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
static inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
static inline int min(int a, int b) { return a < b ? a : b; }
@SHARED@
struct Launch { int mode = 0, top_k = 0; float temp = 1.f, top_p = 1.f, min_p = 0.f; unsigned long long seed = 0; };
struct Ctl { int n = 0, dsmp = 0, tok[16] = {}; };
static struct { const Ctl * ctl; int err[1]; } cB;
@URAND@
@CAND_PROBS@
@CAND_DRAW@
@DQ_PROB@
@SAMPLE_TARGETS@
EXPORT int mkt_sample(int top_k, float temp, unsigned long long seed, int n, const int * tok, int T, const float * cand,
                      const float * dq, int * tg) {
    Ctl c;
    c.n = n, c.dsmp = 1;
    for (int i = 0; i < T; i++) c.tok[i] = tok[i];
    cB.ctl = &c, cB.err[0] = 0;
    Launch P;
    P.mode = MODE_DECODE, P.top_k = top_k, P.temp = temp, P.seed = seed;
    sample_targets(P, T, T, tg, reinterpret_cast<const float2 *>(cand), reinterpret_cast<const float2 *>(dq));
    return cB.err[0];
}
// the first seed from `from` on whose acceptance uniform at counter ctr fails u q < 1 (in the device's float arithmetic)
EXPORT long long mkt_seed_failing(unsigned long long ctr, float q, long long from, long long n) {
    for (long long s = from; s < from + n; s++)
        if (!(urand((unsigned long long) s, ctr) * q < 1.f)) return s;
    return -1;
}
'''


def _close(src, i):
    """the index after the brace that closes the one at src[i], skipping comments and literals"""
    depth = 0
    while i < len(src):
        if src.startswith("//", i):
            i = src.index("\n", i)
        elif src.startswith("/*", i):
            i = src.index("*/", i) + 2
        elif src[i] in "\"'":
            j = i + 1
            while src[j] != src[i]:
                j += 2 if src[j] == "\\" else 1
            i = j + 1
        else:
            depth += (src[i] == "{") - (src[i] == "}")
            i += 1
            if depth == 0:
                return i
    raise LookupError("no closing brace")


def _fn(src, name):
    """the definition of name: its first line (a declarator at column 0) through its closing brace"""
    m = re.search(r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(", src, re.M)
    if not m:
        raise LookupError(f"qwen38_mk.cu: {name} not found: the source changed, update tests/test_sample_targets.py")
    return src[m.start():_close(src, src.index("{", m.end()))]


def _line(src, head):
    hit = [ln for ln in src.splitlines() if ln.startswith(head)]
    if len(hit) != 1:
        raise LookupError(f"mk_shared.cuh: {len(hit)} lines start with {head!r}: update tests/test_sample_targets.py")
    return hit[0]


def _tu():
    mk = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
    shared = (ROOT / "mk_shared.cuh").read_text(encoding="utf-8")
    tu = TU.replace("@SHARED@", "\n".join(_line(shared, h) for h in ("enum { MODE_PREFILL ", "constexpr int TOPK_MAX ")))
    for name in ("urand", "cand_probs", "cand_draw", "dq_prob", "sample_targets"):
        tu = tu.replace("@" + name.upper() + "@", _fn(mk, name))
    return tu


def _build(d):
    """the cut-out code as a shared library (None: no usable compiler on PATH)"""
    cmd = compiler(d)
    if cmd is None:
        return None
    src = Path(d, "smp.cpp")
    src.write_text(_tu(), encoding="utf-8")
    lib = Path(d, "smp.dll" if os.name == "nt" else "smp.so")
    r = subprocess.run(cmd(src.name, lib.name), cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
    L = ctypes.CDLL(str(lib))
    L.mkt_sample.restype = ctypes.c_int
    L.mkt_sample.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                             ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                             ctypes.POINTER(ctypes.c_int)]
    L.mkt_seed_failing.restype = ctypes.c_longlong
    L.mkt_seed_failing.argtypes = [ctypes.c_ulonglong, ctypes.c_float, ctypes.c_longlong, ctypes.c_longlong]
    return L


TOPK = 32
NONE = (float("-inf"), -1)  # (an unfilled candidate)
UNSET = -7  # (tg entries sample_targets did not write)


def _cands(rows):
    """[[(logit, id), ...] per row] -> the rows' candidate lists, TOPK float2 each (the id as the float's bits)"""
    b = b"".join(struct.pack("<fi", x, i) for r in rows for x, i in list(r) + [NONE] * (TOPK - len(r)))
    return (ctypes.c_float * (len(b) // 4)).from_buffer_copy(b)


def _dq(rows):
    """[[(prob, id), ...] per row] -> the drafts' proposal lists, terminated by (0, -1)"""
    return _cands([list(r) + [(0.0, -1)] for r in rows])


class SampledDraftRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-smp-")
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

    def sample(self, seed, n, tok, cand, dq):
        T = len(tok)
        tg = (ctypes.c_int * T)(*[UNSET] * T)
        err = self.L.mkt_sample(0, 1.0, seed, n, (ctypes.c_int * T)(*tok), T, _cands(cand), _dq(dq), tg)
        return list(tg), err

    def test_a_sole_candidate_equal_to_the_draft_is_accepted_when_rounding_fails_the_test(self) -> None:
        n, d1, d2 = 100, 7, 11
        tok = [5, d1, d2]
        cand = [[(0.0, d1)], [(1.0, d2), (0.5, 3)], [(2.0, 4), (1.0, 9)]]  # row 0: d1 alone, p(d1) = 1
        q_hi = 1.0 + 2.0 ** -23  # q'(d1) of two entries, one ulp above 1
        seed = self.L.mkt_seed_failing(2 * n, q_hi, 1, 1 << 30)
        self.assertGreaterEqual(seed, 0, "no seed whose acceptance uniform fails u q' < 1 (urand changed?)")
        # the same rows with q'(d1) = 1 exactly, which the test accepts: the reference
        want, err0 = self.sample(seed, n, tok, cand, [[(1.0, d1)], [(0.6, d2), (0.4, 3)]])
        self.assertEqual(err0, 0)
        self.assertEqual(want[0], d1)
        self.assertNotIn(UNSET, want)
        got, err = self.sample(seed, n, tok, cand, [[(1.0, d1), (2.0 ** -23, d1)], [(0.6, d2), (0.4, 3)]])
        self.assertEqual(err, 0)
        self.assertEqual(got, want, "row 0 accepts d1 and row 1 is verified as when the test passes")

    def test_a_rejected_row_keeps_another_token_and_ends_the_rows(self) -> None:
        # row 0: d1 drafted with q'(d1) = 1 but p(d1) = 0.5 (two equal logits): rejected for some seed, then the residual
        # draw keeps the other token and row 1 is not read
        n, d1 = 40, 7
        tok = [5, d1, 11]
        cand = [[(0.0, d1), (0.0, 3)], [(1.0, 11)], [(0.0, 4)]]
        seed = self.L.mkt_seed_failing(2 * n, 2.0, 1, 1 << 20)  # (u 1.0 * 2 >= 1: u >= 0.5, the test u q' < p fails)
        self.assertGreaterEqual(seed, 0)
        got, err = self.sample(seed, n, tok, cand, [[(1.0, d1)], [(1.0, 11)]])
        self.assertEqual((got, err), ([3, UNSET, UNSET], 0))


if __name__ == "__main__":
    unittest.main()
