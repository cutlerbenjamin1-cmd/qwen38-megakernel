"""The 1-bit sketch of output.weight without a GPU: sketch.cu's rotations and value order, cut out of the source into a small
library (a C++ compiler on PATH). The rotations are the same numbers on every system (the drafts of a reply, so a reference's
draft counts, depend on them), orthogonal, and their estimates have the error the bound assumes; the table's input order is the
activation buffers' (q32_store)."""
import ctypes
import math
import os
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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
@RNG@;
@HAAR@
@POS@
EXPORT void mkt_haar(uint64_t seed, double * q) { haar256(seed, q); }
EXPORT int mkt_pos(int j) { return unit_pos(j); }
EXPORT double mkt_ln(double x) { return Rng::ln(x); }
EXPORT void mkt_normals(uint64_t seed, int n, double * m) { // moments 1 .. 4
    Rng g{seed};
    for (int k = 0; k < 4; k++) m[k] = 0.0;
    for (int i = 0; i < n; i++) {
        const double x = g.normal();
        double p = 1.0;
        for (int k = 0; k < 4; k++) m[k] += (p *= x) / n;
    }
}
// an upper bound of the spectral norm of the rounding errors of a rotation to fp16 (table entries: ggml_fp32_to_fp16 of the fp32
// value): the 32nd root of the trace of (F^T F)^16, at most 256^(1/32) = 1.19 times the norm
EXPORT double mkt_round_norm(const double * q) {
    std::vector<double> m(65536), t(65536);
    for (int i = 0; i < 65536; i++) {
        const double x = (float) q[i];
        int e = 0;
        std::frexp(x, &e); // |x| in [2^(e - 1), 2^e): 11 bits of it, none below 2^-24
        const double u = std::ldexp(1.0, std::max(e - 11, -24));
        m[i] = std::nearbyint(x / u) * u - q[i];
    }
    double lg = 0.0; // (m is kept at a largest entry of 1: its scale's log2, over the power)
    double pw = 1.0;
    for (int s = 0; s < 5; s++) {
        std::fill(t.begin(), t.end(), 0.0);
        for (int i = 0; i < 256; i++)
            for (int k = 0; k < 256; k++) {
                const double a = s == 0 ? m[k * 256 + i] : m[i * 256 + k];
                for (int j = 0; j < 256; j++) t[i * 256 + j] += a * m[k * 256 + j];
            }
        double mx = 0.0;
        for (double x : t) mx = std::max(mx, std::fabs(x));
        for (int i = 0; i < 65536; i++) m[i] = t[i] / mx;
        pw *= 2.0;
        lg += std::log2(mx) / pw;
    }
    double tr = 0.0;
    for (int i = 0; i < 256; i++) tr += m[i * 257];
    return std::exp2(lg + std::log2(tr) / pw);
}
EXPORT uint64_t mkt_print(const double * q) { // of the values as the tables start from them (fp32)
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < 65536; i++) {
        const float f = (float) q[i];
        uint32_t u;
        memcpy(&u, &f, 4);
        h = (h ^ u) * 0x100000001b3ull;
    }
    return h;
}
// draws rotations, each with nw rows w (uneven ones: the bound is per row) and one h: the estimate's error over its own sigma
EXPORT void mkt_errors(int draws, int nw, double * out) {
    std::vector<double> R(65536), w(256), h(256), y(256), z(256);
    Rng g{99};
    double s1 = 0, s2 = 0, mx = 0;
    for (int d = 0; d < draws; d++) {
        haar256(1000 + d, R.data());
        for (int i = 0; i < 256; i++) h[i] = g.normal() * (i % 37 == 0 ? 8.0 : 1.0);
        std::fill(z.begin(), z.end(), 0.0);
        for (int i = 0; i < 256; i++)
            for (int o = 0; o < 256; o++) z[o] += h[i] * R[i * 256 + o];
        double h2 = 0;
        for (double x : h) h2 += x * x;
        for (int r = 0; r < nw; r++) {
            for (int i = 0; i < 256; i++) w[i] = g.normal() * (i == r ? 12.0 : 1.0);
            std::fill(y.begin(), y.end(), 0.0);
            for (int i = 0; i < 256; i++)
                for (int o = 0; o < 256; o++) y[o] += w[i] * R[i * 256 + o];
            double t = 0, n2 = 0, l1 = 0, e = 0;
            for (int i = 0; i < 256; i++) t += w[i] * h[i], n2 += y[i] * y[i], l1 += std::fabs(y[i]), e += y[i] >= 0 ? z[i] : -z[i];
            const double v = (t - n2 / l1 * e) / std::sqrt(n2 * (256 * n2 / (l1 * l1) - 1) * h2 / 255);
            s1 += v, s2 += v * v, mx = std::max(mx, std::fabs(v));
        }
    }
    const double n = (double) draws * nw;
    out[0] = s1 / n, out[1] = std::sqrt(s2 / n), out[2] = mx;
}
'''


def _cut(head):
    """the definition starting at the line `head` begins in sketch.cu, through its body's closing brace"""
    src = (ROOT / "sketch.cu").read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"sketch.cu: {head!r} not found: the source changed, update tests/test_sketch.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"sketch.cu: {head!r}: no closing brace")


class Sketch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-sketch-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "sketch.cpp")
            src.write_text(TU.replace("@RNG@", _cut("struct Rng {")).replace("@HAAR@", _cut("void haar256(uint64_t seed, double * q) {"))
                           .replace("@POS@", _cut("int unit_pos(int j) {")), encoding="utf-8")
            lib = Path(cls.dir, "sketch.dll" if os.name == "nt" else "sketch.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, errors="replace", timeout=300)
            if r.returncode:
                raise RuntimeError(f"the cut sketch.cu does not compile:\n{r.stdout}\n{r.stderr}")
            cls.lib = ctypes.CDLL(str(lib))
            cls.lib.mkt_haar.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
            cls.lib.mkt_print.argtypes, cls.lib.mkt_print.restype = [ctypes.c_void_p], ctypes.c_uint64
            cls.lib.mkt_round_norm.argtypes, cls.lib.mkt_round_norm.restype = [ctypes.c_void_p], ctypes.c_double
            cls.lib.mkt_ln.argtypes, cls.lib.mkt_ln.restype = [ctypes.c_double], ctypes.c_double
            cls.lib.mkt_normals.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p]
            cls.lib.mkt_errors.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.lib)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def haar(self, seed):
        q = (ctypes.c_double * 65536)()
        self.lib.mkt_haar(seed, q)
        return q

    def test_the_rotation_is_orthogonal_and_the_same_on_every_system(self):
        q = self.haar(20261225 * 1000003)
        for i in range(0, 256, 23):
            for j in range(256):
                s = math.fsum(q[256 * i + k] * q[256 * j + k] for k in range(256))
                self.assertLess(abs(s - (i == j)), 1e-12)
        self.assertEqual(f"{self.lib.mkt_print(q):016x}", "46aee747adb3bb3a")

    def test_the_tables_rounding_stays_below_the_bounds_allowance(self):
        src = (ROOT / "mk_shared.cuh").read_text(encoding="utf-8")
        err = float(re.search(r"SK_RERR = ([0-9.e-]+)f", src).group(1))
        self.assertIn("haar256(20261225ull * 1000003ull + (uint64_t) b,", (ROOT / "sketch.cu").read_text(encoding="utf-8"))
        n = [self.lib.mkt_round_norm(self.haar(20261225 * 1000003 + b)) for b in range(20)]
        self.assertLess(max(n), err)
        self.assertGreater(min(n), err / 3)  # (a bound far below the allowance: the wrong thing was measured)

    def test_the_normals(self):
        m = (ctypes.c_double * 4)()
        n = 400000
        self.lib.mkt_normals(7, n, m)
        for got, want, var in zip(m, (0, 1, 0, 3), (1, 2, 15, 96)):
            self.assertLess(abs(got - want), 5 * math.sqrt(var / n))
        for x in (1e-300, 1e-9, 0.1, 0.5, 0.7071067, 0.7071068, 0.999999):
            self.assertAlmostEqual(self.lib.mkt_ln(x) / math.log(x), 1.0, places=9)

    def test_the_estimate_is_unbiased_with_the_bounds_sigma(self):
        o = (ctypes.c_double * 3)()
        self.lib.mkt_errors(60, 64, o)
        self.assertLess(abs(o[0]), 0.1)
        self.assertTrue(0.9 < o[1] < 1.08, o[1])
        self.assertLess(o[2], 6.0)

    def test_the_tables_inputs_are_in_the_activation_buffers_order(self):
        src = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")  # (value 32 j + lane of a row, q32_store)
        self.assertTrue(re.search(r"const int b = j >> 3, p = \(j >> 1\) & 3, part = j & 1, hh = lane >> 4, byte = lane & 15;\s+"
                                  r"const int gi = t \* q\.U \+ 8 \* b \+ 2 \* p \+ hh;\s+\(part \? q\.xb : q\.xa\)\[gi \* 16 \+ byte\]", src))
        for e in range(256):
            j, lane = e >> 5, e & 31
            p, part, hh, byte = (j >> 1) & 3, j & 1, lane >> 4, lane & 15
            self.assertEqual(self.lib.mkt_pos(e), 128 * part + 16 * (2 * p + hh) + byte)


if __name__ == "__main__":
    unittest.main()
