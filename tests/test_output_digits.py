"""The output layer's second int8 digit without a GPU: digit2, pos256 and dot16 cut out of qwen38_mk.cu into a small library (a C++ compiler on PATH).
The digit holds what q32_store's rounding left over and never leaves int8's range, a row in both digits is as good as the row itself, and the screen's
distance (sk_dist: the word's norm times the norm of the second digit's part of the row) covers what the second digit does to a logit."""
import ctypes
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
#define __device__
#define __forceinline__ inline
struct int4 { int x, y, z, w; };
static float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
static float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }
static int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; i++) c += (int) (int8_t) (a >> (8 * i)) * (int) (int8_t) (b >> (8 * i));
    return c;
}
@D2@
@DIGIT@
@POSS@
@POS@
@DOT@
// d as fp16 keeps it (rounded to nearest even, subnormal below 2^-14)
static float half(float d) {
    int e = 0;
    std::frexp(d, &e);
    const double u = std::ldexp(1.0, std::max(e - 11, -24));
    return (float) (std::nearbyint(d / u) * u);
}
// a 32-block in q32_store's arithmetic, then its second digit. o: the largest |p|, the largest error of the row in both digits over the step, of q alone
EXPORT void mkt_block(const float * v, double * o, int * q, int * p, float * step) {
    float am = 0.f;
    for (int i = 0; i < 32; i++) am = std::max(am, std::fabs(v[i]));
    const float d = am / 127.0f, h = half(d);
    o[0] = o[1] = o[2] = 0;
    for (int i = 0; i < 32; i++) {
        q[i] = am == 0.0f ? 0 : (int) roundf(v[i] / d);
        p[i] = digit2(v[i], q[i], h);
        o[0] = std::max(o[0], (double) std::abs(p[i]));
        if (h > 0) {
            o[1] = std::max(o[1], std::fabs((double) v[i] - (double) q[i] * h - (double) p[i] * h / D2) / h);
            o[2] = std::max(o[2], std::fabs((double) v[i] - (double) q[i] * h) / h);
        }
    }
    *step = h;
}
EXPORT void mkt_pos(int b, int k, int * o) { const Pos256 s = pos256(b, k); o[0] = s.u, o[1] = s.part, o[2] = s.byte, o[3] = s.e; }
EXPORT int mkt_dot(const int8_t * w, const int8_t * q, const int8_t * p) { // the integer rows2 casts to float
    int a[4];
    int4 x, y;
    memcpy(a, w, 16), memcpy(&x, q, 16), memcpy(&y, p, 16);
    return dot16(a, y, D2 * dot16(a, x, 0));
}
EXPORT int mkt_d2() { return D2; }
'''


def _cut(head):
    """the definition whose line begins with `head`, through its body's closing brace"""
    src = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"qwen38_mk.cu: {head!r} not found: the source changed, update tests/test_output_digits.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{head!r}: no closing brace")


class OutputDigits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-digits-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            tu = TU
            for name, head in (("@DIGIT@", "__device__ __forceinline__ int digit2("), ("@POSS@", "struct Pos256 {"),
                               ("@POS@", "__device__ __forceinline__ Pos256 pos256("), ("@DOT@", "__device__ __forceinline__ int dot16(")):
                tu = tu.replace(name, _cut(head) + (";" if name == "@POSS@" else ""))
            tu = tu.replace("@D2@", re.search(r"^constexpr int D2 = \d+;", (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8"), re.M).group(0))
            Path(cls.dir, "digits.cpp").write_text(tu, encoding="utf-8")
            lib = Path(cls.dir, "digits.dll" if os.name == "nt" else "digits.so")
            r = subprocess.run(cmd("digits.cpp", lib.name), cwd=cls.dir, capture_output=True, text=True, errors="replace", timeout=300)
            if r.returncode:
                raise RuntimeError(f"the cut qwen38_mk.cu does not compile:\n{r.stdout}\n{r.stderr}")
            cls.lib = ctypes.CDLL(str(lib))
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.lib)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def block(self, v):
        o, q, p, h = (ctypes.c_double * 3)(), (ctypes.c_int * 32)(), (ctypes.c_int * 32)(), ctypes.c_float()
        self.lib.mkt_block((ctypes.c_float * 32)(*v), o, q, p, ctypes.byref(h))
        return list(o), list(q), list(p), h.value

    def test_no_sum_or_product_of_the_digits_is_left_to_ptxas(self):
        """last_digits and sk_rotate must write the same digits, and scripts/ptx_rounding.py leaves sk_rotate out"""
        for head, known in (("__device__ __forceinline__ int digit2(", r"-\(float\) q|-127\.f"),
                            ("__device__ __forceinline__ int digits_at(", r"\(size_t\) t \* U_D \+ ps\.u|\+ gu \* 16 \+ ps\.byte|(?:char|short) \*>|\+ gu\) \+ ps\.part|cB\.x \+ \(size_t\) t \* D \+ ps\.e")):
            body = _cut(head).split("{", 1)[1]
            self.assertIn("__fmul_rn(", body)
            self.assertEqual(re.findall(r".{0,20}[*+-].{0,20}", re.sub(known, "", body).replace("*d", "d")), [], head)  # (known: signs, indices)

    def test_the_second_digit_fits_int8_and_leaves_a_256th_of_a_step(self):
        import random
        r = random.Random(3)
        d2, worst = self.lib.mkt_d2(), 0
        for k in range(20000):
            s = 2.0 ** r.uniform(-6, 12)
            v = [r.gauss(0, s) * (40 if i == k % 32 and k % 3 == 0 else 1) for i in range(32)]
            o, _, _, h = self.block(v)
            self.assertGreater(h, 0)
            self.assertLessEqual(o[0], 0.5625 * d2)
            self.assertLessEqual(o[1], 0.5 / d2 + 1e-4)
            worst = max(worst, o[2])
        self.assertGreater(worst, 0.5)  # (the step's own rounding is part of what is left over)

    def test_blocks_at_and_below_the_smallest_step(self):
        for v in ([0.0] * 32, [1e-9] * 32, [1e-42] * 32, [127 * 2.0 ** -24 * 0.4] * 32):  # (the step is 0 in fp16)
            _, _, p, h = self.block(v)
            self.assertEqual((p, h), ([0] * 32, 0.0))
        for e in range(-24, -13):  # (steps with few bits: the digit may be cut off, but it is a digit)
            for f in (1.0, 1.3, 1.7):
                _, _, p, h = self.block([127 * 2.0 ** e * f * x / 31 for x in range(32)])
                self.assertGreater(h, 0)
                self.assertLessEqual(max(map(abs, p)), 127)

    def test_the_place_of_a_value_is_q32_stores(self):
        """q32_store: element i of the row's natural 32-block j goes to byte i & 15 of unit 8 (j >> 3) + 2 ((j >> 1) & 3) + (i >> 4), half j & 1"""
        o = (ctypes.c_int * 4)()
        seen = set()
        for b in range(20):
            for k in range(256):
                self.lib.mkt_pos(b, k, o)
                u, part, byte, e = o
                j, i = e >> 5, e & 31
                self.assertEqual((u, part, byte), (8 * (j >> 3) + 2 * ((j >> 1) & 3) + (i >> 4), j & 1, i & 15))
                self.assertEqual(k, 128 * part + 16 * (u & 7) + byte)
                seen.add(e)
        self.assertEqual(len(seen), 5120)

    def test_the_distance_covers_the_second_digit_and_the_sum_is_exact(self):
        import math
        import random
        r = random.Random(9)
        d2 = self.lib.mkt_d2()
        near = 0.0
        for k in range(300):
            v = [r.gauss(0, 1) * (30 if i == 7 else 1) for i in range(32)]
            _, q, p, h = self.block(v)
            for _ in range(20):
                w = [r.randrange(-32, 32) for _ in range(32)]
                if _ == 0:  # (the worst word for this row: along the second digit)
                    w = [max(-32, min(31, round(0.44 * x))) for x in p]
                got = 0
                for a in (0, 16):
                    s = self.lib.mkt_dot((ctypes.c_int8 * 16)(*w[a:a + 16]), (ctypes.c_int8 * 16)(*q[a:a + 16]), (ctypes.c_int8 * 16)(*p[a:a + 16]))
                    self.assertEqual(s, sum(x * (d2 * y + z) for x, y, z in zip(w[a:a + 16], q[a:a + 16], p[a:a + 16])))
                    self.assertLess(abs(s), 1 << 24)
                    got += s
                move = got * h / d2 - h * sum(x * y for x, y in zip(w, q))
                dist = math.sqrt(sum(x * x for x in w)) * h / d2 * math.sqrt(sum(x * x for x in p))
                self.assertLessEqual(abs(move), dist * 1.0001)
                near = max(near, abs(move) / dist)
        self.assertGreater(near, 0.95)  # (a word along the digit reaches the distance: a smaller one would lose it)
        self.assertLess(16 * 32 * (d2 * 127 + 0.5625 * d2), 1 << 24)  # (Q6_K's codes: the cast to float is exact)

    def test_codes_become_signed_without_a_borrow(self):
        src = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"\(int\) \(\(\([ac] \| 0x80808080u\) - 0x20202020u\) \^ 0x80808080u\);", src)), 2)
        for c in range(64):
            for n in (0, 31, 32, 63):
                w = c | n << 8 | c << 16 | n << 24
                s = (((w | 0x80808080) - 0x20202020) ^ 0x80808080) & 0xffffffff
                self.assertEqual([((s >> 8 * i & 255) ^ 128) - 128 for i in range(4)], [c - 32, n - 32, c - 32, n - 32])


if __name__ == "__main__":
    unittest.main()
