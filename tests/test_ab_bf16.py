"""F32 ssm_alpha / ssm_beta stored as bf16 without a GPU: load_checks.h's ab_bf16_rows (the loader's test and packing) and
qwen38_mk.cu's ab_bf16_w (the kernels' weights from the packed rows: bf16 widened, times attn_norm, one rounded product),
cut out of the sources into a small library (a C++ compiler on PATH). Rows whose every value is bf16-exact pack to their
high halves, and the kernels' weights equal the fp32 rows the loader folds otherwise (alpha * attn_norm), bit for bit;
one value with a low bit set keeps the folded rows."""
import ctypes
import os
import random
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
#include "load_checks.h"
#define __device__
#define __forceinline__ inline
struct int2 { int x, y; };
struct float4 { float x, y, z, w; };
static inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float __fmul_rn(float a, float b) { return a * b; }
@W@
EXPORT int mkt_rows(const float * a, const float * b, size_t n, uint16_t * out) { return mkload::ab_bf16_rows(a, b, n, out); }
// the kernels' four weights from the packed values h[0..3] (two 32-bit words, as ldw2 loads them) and attn_norm fn[0..3]
EXPORT void mkt_w(const uint16_t * h, const float * fn, float * w) {
    int2 hw;
    uint32_t lo = h[0] | (uint32_t) h[1] << 16, hi = h[2] | (uint32_t) h[3] << 16;
    std::memcpy(&hw.x, &lo, 4);
    std::memcpy(&hw.y, &hi, 4);
    const float4 r = ab_bf16_w(hw, float4{fn[0], fn[1], fn[2], fn[3]});
    w[0] = r.x, w[1] = r.y, w[2] = r.z, w[3] = r.w;
}
// the loader's folded weight (loader.cu: fa * fn)
EXPORT float mkt_fold(float a, float fn) { return a * fn; }
'''


def _fn(src, name):
    """the definition of name in src: its first line (a declarator at column 0) through its closing brace"""
    m = re.search(r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(", src, re.M)
    if not m:
        raise LookupError(f"qwen38_mk.cu: {name} not found: the source changed, update tests/test_ab_bf16.py")
    i, depth = src.index("{", m.end()), 0
    for k in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[m.start():k + 1]
    raise LookupError(f"qwen38_mk.cu: {name}: no closing brace")


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


class AlphaBetaBf16(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-abbf16-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            mk = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
            src = Path(cls.dir, "abbf16.cpp")
            src.write_text(TU.replace("@W@", _fn(mk, "ab_bf16_w")), encoding="utf-8")
            lib = Path(cls.dir, "abbf16.dll" if os.name == "nt" else "abbf16.so")
            line = cmd(src.name, lib.name)
            line[1:1] = ["/I" + str(ROOT)] if os.path.basename(line[0]).lower().startswith("cl") else ["-I" + str(ROOT)]
            r = subprocess.run(line, cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(line)} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            fp, hp = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint16)
            cls.L.mkt_rows.argtypes = [fp, fp, ctypes.c_size_t, hp]
            cls.L.mkt_rows.restype = ctypes.c_int
            cls.L.mkt_w.argtypes = [hp, fp, fp]
            cls.L.mkt_fold.argtypes = [ctypes.c_float, ctypes.c_float]
            cls.L.mkt_fold.restype = ctypes.c_float
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def rows(self, a, b):
        n = len(a)
        out = (ctypes.c_uint16 * (2 * n))()
        ok = self.L.mkt_rows((ctypes.c_float * n)(*a), (ctypes.c_float * n)(*b), n, out)
        return bool(ok), list(out)

    def test_bf16_rows_give_the_folded_weights(self):
        rnd = random.Random(7)
        # bf16 bit patterns: normals of both signs and wide exponents, subnormals, zeros, the largest finite
        hs = [rnd.getrandbits(16) & 0x7fff | rnd.choice((0, 0x8000)) for _ in range(4000)]
        hs = [h for h in hs if (h & 0x7f80) != 0x7f80]  # (finite: as the checkpoint's)
        hs += [0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x7f7f, 0xff7f, 0x3f80, 0xbf80]
        hs = hs[:len(hs) // 8 * 8]
        a = [_f32(h << 16) for h in hs[:len(hs) // 2]]
        b = [_f32(h << 16) for h in hs[len(hs) // 2:]]
        ok, packed = self.rows(a, b)
        self.assertTrue(ok)
        self.assertEqual(packed, hs)
        # attn_norm: fp32 values with all 24 mantissa bits in use (the products round)
        fn = [_f32(rnd.getrandbits(23) | (rnd.randrange(100, 140) << 23)) for _ in range(len(hs))]
        w = (ctypes.c_float * 4)()
        for i in range(0, len(hs), 4):
            self.L.mkt_w((ctypes.c_uint16 * 4)(*packed[i:i + 4]), (ctypes.c_float * 4)(*fn[i:i + 4]), w)
            for j in range(4):
                v = (a + b)[i + j]
                self.assertEqual(_bits(w[j]), _bits(self.L.mkt_fold(v, fn[i + j])), (i + j, hex(hs[i + j]), fn[i + j]))

    def test_one_inexact_value_keeps_the_folded_rows(self):
        a = [_f32(0x3f80 << 16)] * 8
        b = [_f32(0xbf00 << 16)] * 8
        for which, at in (("a", 0), ("a", 7), ("b", 0), ("b", 7)):
            x, y = list(a), list(b)
            (x if which == "a" else y)[at] = _f32(_bits((x if which == "a" else y)[at]) | 1)  # (one mantissa bit below bf16)
            self.assertFalse(self.rows(x, y)[0], (which, at))
        self.assertTrue(self.rows(a, b)[0])


if __name__ == "__main__":
    unittest.main()
