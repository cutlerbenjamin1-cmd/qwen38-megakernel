"""The host RoPE table without a GPU: loader.cu's rope_table (the frequencies once, the rows on the loader's threads), cut
out of the source into a small library (a C++ compiler on PATH), must give bit for bit the table of the per-element
expression it replaces (std::pow per element, one thread), at the engine's largest context and at small ones."""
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
#include <thread>
#include <vector>
struct float2 { float x, y; };
static float2 make_float2(float x, float y) { return {x, y}; }
constexpr float ROPE_BASE = @BASE@;
// (the loader's parallel_rows: rows on several threads, each row's work independent)
template <class F> static void parallel_rows(int64_t n, F f) {
    const int nt = 8;
    std::vector<std::thread> th;
    for (int k = 0; k < nt; k++)
        th.emplace_back([&, k] {
            for (int64_t r = k; r < n; r += nt) f(r);
        });
    for (auto & t : th) t.join();
}
struct MKEngine { struct Impl {
    static std::vector<float2> rope_table(int rows);
}; };
@TABLE@
// the per-element expression rope_table replaces (loader.cu dev_bufs and lanes.cu slots_open, one thread)
static std::vector<float2> per_element(int rows) {
    std::vector<float2> rt((size_t) rows * 32);
    for (int p = 0; p < rows; p++)
        for (int i = 0; i < 32; i++) {
            const double th = (double) p * std::pow((double) ROPE_BASE, -2.0 * i / 64.0);
            rt[(size_t) p * 32 + i] = make_float2((float) std::cos(th), (float) std::sin(th));
        }
    return rt;
}
// -1: equal bit for bit, else the first differing float's index
EXPORT long long mkt_cmp(int rows) {
    const std::vector<float2> a = MKEngine::Impl::rope_table(rows), b = per_element(rows);
    if (a.size() != b.size()) return -2;
    const float * x = &a[0].x, * y = &b[0].x;
    for (size_t k = 0; k < a.size() * 2; k++)
        if (std::memcmp(x + k, y + k, sizeof(float)) != 0) return (long long) k;
    return -1;
}
'''


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_rope_table.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def tu():
    """the harness's source (also built by hand with other compilers and flags: see the docstring)"""
    m = re.search(r"constexpr float ROPE_BASE = ([0-9.e+]+f);", (ROOT / "mk_shared.cuh").read_text(encoding="utf-8"))
    if not m:
        raise LookupError("mk_shared.cuh: ROPE_BASE not found: update tests/test_rope_table.py")
    return TU.replace("@BASE@", m.group(1)).replace("@TABLE@", _cut("loader.cu", "std::vector<float2> MKEngine::Impl::rope_table(int rows) {"))


class RopeTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-rope-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "rope.cpp")
            src.write_text(tu(), encoding="utf-8")
            lib = Path(cls.dir, "rope.dll" if os.name == "nt" else "rope.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_cmp.restype = ctypes.c_longlong
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_bit_identical(self):
        # small tables, a slot's (4096 + KV_PAD), the model's context length + KV_PAD (262,144 + 16: the largest -c)
        for rows in (1, 7, 33, 4112, 262160):
            self.assertEqual(self.L.mkt_cmp(rows), -1, f"{rows} rows: the tables differ")


if __name__ == "__main__":
    unittest.main()
