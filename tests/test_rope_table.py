"""The host RoPE table without a GPU: loader.cu's rope_table (the frequencies once, the rows on the loader's threads), cut
out of the source into a small library (a C++ compiler on PATH), must give bit for bit the table of the per-element
expression it replaces (std::pow per element, one thread), at the engine's largest context and at small ones. engine.cu's
rope_sync and spans_cut (the device table is host memory here): after any change of the image spans every row holds the
angles of its M-RoPE position, computed here position by position, and a failed copy is made good by the next change."""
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
#include <stdexcept>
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
static int copies = 0, fail_at = 0; // (rope_sync's copies so far; the one that fails, from 1: 0 none)
enum { cudaMemcpyHostToDevice = 1 };
static int cudaMemcpy(void * d, const void * s, size_t n, int) {
    if (++copies == fail_at) return 1;
    memcpy(d, s, n);
    return 0;
}
#define CK(x) do { if ((x) != 0) throw std::runtime_error("copy failed"); } while (0)
struct MKEngine { struct Impl {
@SPAN@
    std::vector<Span> spans, rope_spans;
    std::vector<float2> rope_base;
    struct { int ctx = 0; const float2 * rope = nullptr; } hb;
    static std::vector<float2> rope_table(int rows);
    void rope_sync();
    void spans_cut(int len);
}; };
@TABLE@
@SYNC@
@CUT@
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
static MKEngine::Impl I;
static std::vector<float2> dev, base; // (the device's table; the plain one)
// an engine of `rows` positions without images; mkt_row: its device table's row p (from_base: the plain table's)
EXPORT void mkt_open(int rows) {
    I = MKEngine::Impl{};
    I.hb.ctx = rows;
    dev = base = MKEngine::Impl::rope_table(rows);
    I.hb.rope = dev.data();
}
EXPORT int mkt_base() { return (int) (I.rope_base.size() / 32); } // (the rows of the engine's host table)
EXPORT const void * mkt_row(int p, int from_base) { return (from_base ? base.data() : dev.data()) + (size_t) p * 32; }
// the image spans v (pos, nx, ny each), then rope_sync; its copy number `fail` fails (0: none). Returns its copies, -1: it threw
EXPORT int mkt_sync(const int * v, int n, int fail) {
    I.spans.clear();
    for (int i = 0; i < n; i++) I.spans.push_back({v[3 * i], v[3 * i + 1], v[3 * i + 2]});
    copies = 0, fail_at = fail;
    try {
        I.rope_sync();
    } catch (const std::runtime_error &) {
        fail_at = 0;
        return -1;
    }
    return copies;
}
EXPORT int mkt_cut(int len) { // (reset, rewind, truncate; returns the spans left)
    I.spans_cut(len);
    return (int) I.spans.size();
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
    span = re.search(r"^( *)struct Span \{\n.*?^\1\};", (ROOT / "engine_impl.h").read_text(encoding="utf-8"), re.M | re.S)
    if span is None:
        raise LookupError("engine_impl.h: no struct Span: update tests/test_rope_table.py")
    return (TU.replace("@BASE@", m.group(1)).replace("@SPAN@", span.group(0))
            .replace("@TABLE@", _cut("loader.cu", "std::vector<float2> MKEngine::Impl::rope_table(int rows) {"))
            .replace("@SYNC@", _cut("engine.cu", "void MKEngine::Impl::rope_sync() {"))
            .replace("@CUT@", _cut("engine.cu", "void MKEngine::Impl::spans_cut(int len) {")))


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
            cls.L.mkt_row.restype = ctypes.c_void_p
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

    # ---- rope_sync: a table of ROWS rows, the images as (pos, nx, ny) ----
    ROWS = 400
    # one image; two with text between; two without; one of a single row; one running past the table's end
    ONE, TWO, NEXT, FLAT, PAST = [(37, 6, 9)], [(37, 6, 9), (120, 12, 5)], [(37, 6, 9), (91, 3, 4)], [(5, 17, 1)], [(330, 9, 13)]

    def open(self):
        self.L.mkt_open(self.ROWS)
        self.base = [self.row(p, 1) for p in range(self.ROWS)]

    def row(self, p, base=0):
        """row p: its 32 (cos, sin) pairs, 8 bytes each"""
        b = ctypes.string_at(self.L.mkt_row(p, base), 256)
        return [b[8 * i:8 * i + 8] for i in range(32)]

    def sync(self, spans, fail=0):
        v = [x for s in spans for x in s]
        return self.L.mkt_sync((ctypes.c_int * max(1, len(v)))(*v), len(spans), fail)

    @staticmethod
    def positions(spans, rows):
        """the (t, h, w) of every row: text counts on by one; an image's raster row q of nx columns has t = the position
        after the text before it, h = t + q // nx, w = t + q % nx, and the text after it goes on at t + max(nx, ny)"""
        out, r, at = [], 0, {s[0]: s for s in spans}
        while len(out) < rows:
            s = at.get(len(out))
            if s is None:
                out.append((r, r, r))
                r += 1
                continue
            out += [(r, r + y, r + x) for y in range(s[2]) for x in range(s[1])]
            r += max(s[1], s[2])
        return out[:rows]

    def check(self, spans, what):
        for p, thw in enumerate(self.positions(spans, self.ROWS)):
            want = [self.base[thw[i % 3]][i] for i in range(32)]
            self.assertEqual(self.row(p), want, f"{what}: row {p} (position {thw})")

    def test_image_rows(self):
        self.open()
        self.check([], "no image")
        for spans in (self.ONE, self.TWO, self.NEXT, self.FLAT, self.PAST, self.TWO, self.ONE, []):
            self.assertGreaterEqual(self.sync(spans), 1)
            self.check(spans, str(spans))
        self.assertEqual(self.sync([]), 0)  # (the same spans: nothing to copy)
        self.sync(self.TWO)
        for n, left in ((200, 2), (121, 2), (120, 1), (38, 1), (37, 0)):  # (an image cut by the length stays)
            self.assertEqual(self.L.mkt_cut(n), left)
            self.check(self.TWO[:left], f"cut to {n}")

    def test_the_host_table_is_made_by_the_first_image(self):
        self.open()
        self.assertEqual((self.sync([]), self.L.mkt_cut(0), self.L.mkt_base()), (0, 0, 0))  # (text: none)
        self.sync(self.TWO)
        self.assertEqual(self.L.mkt_base(), self.ROWS)
        self.sync([])
        self.assertEqual(self.L.mkt_base(), self.ROWS)  # (kept: the next image needs it)

    def test_a_failed_copy_is_made_good(self):
        for old in ([], self.ONE, self.TWO):
            for new in (self.ONE, self.TWO, self.NEXT, self.PAST):
                self.open()
                self.sync(old)
                n = self.sync(new)  # (the copies the change takes)
                for k in range(1, n + 1):
                    for after in ([], new, old, self.FLAT):
                        self.open()
                        self.sync(old)
                        self.assertEqual(self.sync(new, fail=k), -1)
                        self.sync(after)
                        self.check(after, f"{old} -> {new}, copy {k} failed, then {after}")


if __name__ == "__main__":
    unittest.main()
