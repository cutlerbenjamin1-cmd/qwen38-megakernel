"""The row format of low-bit K / V (kvrow.cuh) without a GPU: its writer and the helpers of its readers, the file itself compiled as C++
(a compiler on PATH) with 32 threads as a warp's lanes, against the layout read from its description here. Every stored value must lie
within half a step of the value written (a step is the row's scale times the group's ratio), <v, stored v> = <v, v> up to the scale's
fp16 rounding, 8-bit rows likewise; kvr_load and the operand words of both products (kvr_k_words, kvr_v_words) must give the stored
integers exactly, in the order the kernels multiply them; rows of zeros and rows with one large value must keep a finite scale. The
kernels themselves: bench/kvrow_bench and bench/attn_bench (make check, a GPU)."""
import ctypes
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#define __device__
#define __forceinline__ inline
constexpr int HD = 256, KVQ_ROW = 256 + 16;
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float4 { float x, y, z, w; };
static uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
struct __half { uint16_t u; };
struct Tid { int x; };
static thread_local Tid threadIdx;
template <class T, class S> static T bits_as(S s) { T t; static_assert(sizeof t == sizeof s, ""); memcpy(&t, &s, sizeof t); return t; }
static float __uint_as_float(unsigned u) { return bits_as<float>(u); }
static unsigned __float_as_uint(float f) { return bits_as<unsigned>(f); }
static int __float_as_int(float f) { return bits_as<int>(f); }
static float __int_as_float(int i) { return bits_as<float>(i); }
static __half __ushort_as_half(unsigned short u) { return {u}; }
static unsigned short __half_as_ushort(__half h) { return h.u; }
static float __half2float(__half h) {
    const int e = (h.u >> 10) & 31, m = h.u & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
    return h.u >> 15 ? -v : v;
}
static __half __float2half_rn(float f) {
    const uint16_t s = std::signbit(f) ? 0x8000 : 0;
    const double a = std::fabs((double) f);
    if (a >= 65520.0) return {(uint16_t) (s | 0x7c00)};
    int e = 0;
    std::frexp(a, &e);
    const double step = std::ldexp(1.0, std::max(e - 11, -24));
    const double r = std::nearbyint(a / step) * step;
    if (r < 0x1p-14) return {(uint16_t) (s | (int) (r * 0x1p24))};
    std::frexp(r, &e);
    return {(uint16_t) (s | ((e + 14) << 10) | ((int) std::ldexp(r, 11 - e) & 1023))};
}
static float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
static float __fmul_rn(float a, float b) { return a * b; }
static float fmaxf_(float a, float b) { return std::fmax(a, b); }
static unsigned __byte_perm(unsigned a, unsigned b, unsigned s) {
    const uint64_t v = (uint64_t) b << 32 | a;
    unsigned r = 0;
    for (int i = 0; i < 4; i++) r |= (unsigned) ((v >> (8 * ((s >> (4 * i)) & 7))) & 255) << (8 * i);
    return r;
}
static unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) { s &= 31; return s ? hi << s | lo >> (32 - s) : hi; }
// a warp in lockstep: every shuffle is a store, a barrier, the partner's load, a barrier
static std::atomic<unsigned> arrived{0}, phase{0};
static uint32_t slot[32];
static void barrier() {
    const unsigned p = phase.load();
    if (arrived.fetch_add(1) == 31) arrived.store(0), phase.fetch_add(1);
    else while (phase.load() == p) std::this_thread::yield();
}
template <class T> static T __shfl_xor_sync(unsigned, T v, int o) {
    slot[threadIdx.x] = bits_as<uint32_t>(v);
    barrier();
    const T r = bits_as<T>(slot[threadIdx.x ^ o]);
    barrier();
    return r;
}
static float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
static float wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = std::fmax(v, __shfl_xor_sync(~0u, v, o)); return v; }
@CUT@
template <class F> static void warp(F && f) {
    std::vector<std::thread> t;
    for (int l = 0; l < 32; l++) t.emplace_back([&, l] { threadIdx.x = l; f(l); });
    for (auto & x : t) x.join();
}
// n rows: values [n][256] -> codes [n][256] (HD bits / 8 used), 16 B [n], the 8-bit copies, and all of it loaded back
EXPORT void mkt_store(int n, int w, int bits, const float * v, int8_t * q, __half * m, int8_t * rq, __half * rm, float * back, float * rback) {
    warp([&](int l) {
        for (int r = 0; r < n; r++) {
            float x[8], y[8];
            memcpy(x, v + 256 * r + 8 * l, 32);
            kvr_store(w, q + 256 * r, m + 8 * r, rq + 256 * r, rm + 8 * r, x, bits);
            barrier();
            kvr_load(w, q + 256 * r, m + 8 * r, y, bits);
            memcpy(back + 256 * r + 8 * l, y, 32);
            kvr_load(w, rq + 256 * r, rm + 8 * r, y, 8);
            memcpy(rback + 256 * r + 8 * l, y, 32);
        }
    });
}
template <int B> static void words(const uint8_t * st, const uint8_t * vm, unsigned * k, unsigned * v) {
    for (int p = 0; p < 32; p++)
        for (int t = 0; t < 4; t++) {
            float e[4][4];
            kvr_k_words<B>(st + p * KVQ_ROW, t, e);
            for (int i = 0; i < 16; i++) k[(p * 4 + t) * 16 + i] = __float_as_uint(e[i >> 2][i & 3]);
        }
    for (int wn = 0; wn < 8; wn++)
        for (int l = 0; l < 32; l++) {
            unsigned b[2][4];
            kvr_v_words<B>(st, vm, wn, l >> 2, l & 3, b);
            memcpy(v + (wn * 32 + l) * 8, b, 32);
        }
}
EXPORT void mkt_words(int bits, const uint8_t * st, const uint8_t * vm, unsigned * k, unsigned * v) {
    if (bits == 5) words<5>(st, vm, k, v);
    else if (bits == 6) words<6>(st, vm, k, v);
    else words<8>(st, vm, k, v);
}
EXPORT float mkt_half(float f) { return __half2float(__float2half_rn(f)); }
"""


def cut():
    s = (ROOT / "kvrow.cuh").read_text(encoding="utf-8")
    for op, c in (("rcp", "1.f / s"), ("lg2", "std::log2(s)"), ("ex2", "std::exp2(x)")):
        s, n = re.subn(r'asm\("%s\.approx\.ftz\.f32 .*?\);' % op, "r = " + c + ";", s)
        assert n == 1, op
    assert "asm" not in s
    return s.replace("#pragma unroll\n", "\n")


def half(u):
    return struct.unpack("<e", struct.pack("<H", u))[0]


def decode(w, bits, codes, meta):
    """(the integers r (n - h) of a stored row, its ratios, its scale), from the layout's description"""
    m = struct.unpack("<4I", meta)
    s = half(m[0] >> 24 | (m[1] >> 24) << 8)
    if bits == 8:
        return [c - 128 if w == 0 else (c ^ 128) - 128 for c in codes], [1] * 32, s
    hb = bits - 4
    planes = struct.unpack("<%dI" % (8 * hb), codes[128:128 + 32 * hb])
    q, rs = [], []
    for c in range(32):
        r = 1 + (m[c // 8] >> 3 * (c % 8) & 7)
        rs.append(r)
        for k in range(8):
            g, v = 2 * c + k // 4, k % 4
            lo = codes[4 * c + v] >> (4 if k > 3 else 0) & 15
            hi = planes[g // (8 // hb)] >> (8 * v + hb * (g % (8 // hb))) & (1 << hb) - 1
            q.append(r * ((lo | hi << 4) - (1 << bits - 1)))
    return q, rs, s


class KvRow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-kvrow-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cmd = compiler(cls.tmp.name)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(cls.tmp.name, "kvrow.cpp"), Path(cls.tmp.name, "kvrow" + (".dll" if os.name == "nt" else ".so"))
        src.write_text(TU.replace("@CUT@", cut()), encoding="utf-8")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.tmp.name, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.L = ctypes.CDLL(str(lib))
        cls.L.mkt_half.restype, cls.L.mkt_half.argtypes = ctypes.c_float, [ctypes.c_float]
        cls.addClassCleanup(unload, cls.L)
        rng = random.Random(3)
        cls.rows = [[rng.gauss(0, 1) * 2 ** rng.uniform(-4, 6) for _ in range(256)] for _ in range(20)]
        cls.rows += [[s * rng.gauss(0, 1) for _ in range(256)] for s in (2 ** rng.uniform(-4, 6) for _ in range(6))]
        cls.rows.append([0.0] * 256)
        cls.rows.append([1.0 if i == 77 else 0.0 for i in range(256)])
        cls.rows.append([-100.0 if i == 3 else rng.gauss(0, 0.01) for i in range(256)])
        cls.rows += [[rng.gauss(0, 1) for _ in range(256)] for _ in range(32 - len(cls.rows))]

    def store(self, w, bits):
        n = len(self.rows)
        v = (ctypes.c_float * (256 * n))(*(x for r in self.rows for x in r))
        q, m, rq, rm = ((ctypes.c_uint8 * k)() for k in (256 * n, 16 * n, 256 * n, 16 * n))
        back, rback = (ctypes.c_float * (256 * n))(), (ctypes.c_float * (256 * n))()
        self.L.mkt_store(n, w, bits, v, q, m, rq, rm, back, rback)
        cut_ = lambda a, k: [bytes(a[k * i:k * i + k]) for i in range(n)]  # noqa: E731
        return [list(v[256 * i:256 * i + 256]) for i in range(n)], cut_(q, 256), cut_(m, 16), cut_(rq, 256), cut_(rm, 16), back, rback

    def test_stored_values_are_within_half_a_step_and_load_back(self):
        for w in (0, 1):
            for bits in (5, 6, 8):
                v, q, m, rq, rm, back, rback = self.store(w, bits)
                for (codes, meta, b), out in (((q, m, bits), back), ((rq, rm, 8), rback)):
                    for i, row in enumerate(v):
                        with self.subTest(side="KV"[w], bits=b, ring=codes is rq, row=i):
                            x, r, s = decode(w, b, codes[i], meta[i])
                            self.assertTrue(math.isfinite(s) and s != 0, s)
                            self.assertTrue(w == 0 or s > 0, "V's scale has a logarithm")
                            self.assertTrue(all(-128 <= k <= 127 for k in x))
                            top = max(map(abs, row))
                            for k in range(256):
                                # (the scale is refit after the codes are chosen: by well under 1%)
                                tol = abs(s) * r[k // 8] * 0.5 + 0.012 * abs(row[k]) + 2e-3 * top
                                self.assertLessEqual(abs(x[k] * s - row[k]), tol, k)
                                self.assertEqual(out[256 * i + k], x[k] * s)
                            if b != 8 and top:
                                vv, vq = sum(a * a for a in row), sum(a * c * s for a, c in zip(row, x))
                                self.assertAlmostEqual(vq / vv, 1.0, delta=6e-4)

    def test_the_kernels_operand_words_are_the_stored_integers(self):
        for bits in (5, 6, 8):
            for w in (0, 1):
                _, q, m, *_ = self.store(w, bits)
                x = [decode(w, bits, q[p], m[p])[0] for p in range(32)]
                st = b"".join(q[p] + m[p] for p in range(32))
                k, y = (ctypes.c_uint * (32 * 4 * 16))(), (ctypes.c_uint * (8 * 32 * 8))()
                self.L.mkt_words(bits, st, b"".join(m), k, y)
                for p in range(32 if w == 0 else 0):  # K: k-step kb of lane tig = group 8 tig + kb, + 128
                    for t in range(4):
                        for kb in range(8):
                            got = struct.pack("<2I", *k[(p * 4 + t) * 16 + 2 * kb:(p * 4 + t) * 16 + 2 * kb + 2])
                            self.assertEqual([c - 128 for c in got], x[p][8 * (8 * t + kb):8 * (8 * t + kb) + 8], (bits, p, t, kb))
                for wn in range(8 if w == 1 else 0):  # V: signed, one dim and four positions per word
                    for lane in range(32):
                        g8, t = lane >> 2, lane & 3
                        for h in range(2):
                            for j in range(4):
                                got = struct.unpack("<4b", struct.pack("<I", y[(wn * 32 + lane) * 8 + 4 * h + j]))
                                d = 32 * wn + 4 * g8 + j
                                self.assertEqual(list(got), [x[16 * h + 2 * t + i][d] for i in (0, 1, 8, 9)], (bits, wn, lane, h, j))

    def test_the_harness_rounds_as_fp16_does(self):
        rng = random.Random(1)
        for _ in range(2000):
            f = struct.unpack("<f", struct.pack("<f", rng.gauss(0, 1) * 2 ** rng.uniform(-24, 12)))[0]
            self.assertEqual(self.L.mkt_half(f), half(struct.unpack("<H", struct.pack("<e", f))[0]), f)


if __name__ == "__main__":
    unittest.main()
