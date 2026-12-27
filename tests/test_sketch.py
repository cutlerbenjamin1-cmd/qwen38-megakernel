"""The 1-bit sketch of output.weight without a GPU: sketch.cu's rotations and value order and sketch.cuh's thresholds, cut out of
the sources into a small library (a C++ compiler on PATH). The rotations are the same numbers on every system (the drafts of a reply, so a reference's
draft counts, depend on them), orthogonal, and their estimates have the error the bound assumes; the draft head's directions hold the
rows' energy; the table's input order is the activation buffers' (q32_store)."""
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
#include <utility>
#include <vector>
@RNG@;
@ORTHO@
@HAAR@
@MATMUL@
@SUB@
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
// rows [rows][n] with a falling spectrum in random directions: how far subspace256's directions are from orthonormal, the share of the
// rows' energy they hold and the share the best 256 directions (the spectrum's largest) hold
EXPORT void mkt_subspace(int rows, int n, double * out, uint64_t * print) {
    Rng g{5};
    std::vector<double> b((size_t) n * n), p;
    for (double & x : b) x = g.normal();
    for (int k = 0; k < n; k++) // (orthonormal rows)
        for (int q = 0; q <= k; q++) {
            double s = 0;
            for (int i = 0; i < n; i++) s += b[k * n + i] * b[q * n + i];
            for (int i = 0; i < n; i++) b[k * n + i] = q < k ? b[k * n + i] - s * b[q * n + i] : b[k * n + i] / std::sqrt(s);
        }
    std::vector<float> x((size_t) rows * n, 0.f);
    double best = 0, all = 0, held = 0, off = 0;
    for (int r = 0; r < rows; r++) {
        std::vector<double> t(n, 0.0);
        for (int k = 0; k < n; k++) {
            const double c = g.normal() / (1.0 + 0.02 * k);
            all += c * c, best += k < 256 ? c * c : 0.0;
            for (int i = 0; i < n; i++) t[i] += c * b[k * n + i];
        }
        for (int i = 0; i < n; i++) x[(size_t) r * n + i] = (float) t[i];
    }
    subspace256(x.data(), rows, n, 11, p);
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < 256; o++) {
            double s = 0;
            for (int i = 0; i < n; i++) s += x[(size_t) r * n + i] * p[(size_t) i * 256 + o];
            held += s * s;
        }
    for (int o = 0; o < 256; o += 5)
        for (int q = 0; q < 256; q++) {
            double s = 0;
            for (int i = 0; i < n; i++) s += p[(size_t) i * 256 + o] * p[(size_t) i * 256 + q];
            off = std::max(off, std::fabs(s - (o == q)));
        }
    out[0] = off, out[1] = held / all, out[2] = best / all;
    uint64_t h = 0xcbf29ce484222325ull;
    for (double v : p) {
        const float f = (float) v;
        uint32_t u;
        memcpy(&u, &f, 4);
        h = (h ^ u) * 0x100000001b3ull;
    }
    *print = h;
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

// the main head's table beside the KV cache and the prefill chunk (engine_impl.h, loader.cu)
constexpr int SK_NT = 15520, SK_TILE = 11136, SKM_BYTES = 80 << 10, SK_ROTN = 1356800 + 2560;
struct Fit {
    @FITS@
};
EXPORT int mkt_fits(long long left, long long margin) { return Fit::sk_fits(left, margin); }
EXPORT long long mkt_main_bytes() { return (long long) Fit::SK_MAIN_B; }
typedef unsigned short __half;
enum { cudaSuccess, cudaErrorMemoryAllocation = 2 };
struct NoMemory {};
static int no_mem = 0, held = 0, last_err = 0; // (the next allocation fails; buffers held; the runtime's last error)
static int cudaMalloc(uint8_t ** p, size_t n) {
    if (no_mem) return *p = nullptr, last_err = cudaErrorMemoryAllocation;
    return *p = new uint8_t[n], held++, cudaSuccess;
}
static int cudaMemset(void *, int, size_t) { return cudaSuccess; }
static int cudaGetLastError() { const int e = last_err; return last_err = 0, e; }
#define CK(x) do { if ((x) != 0) throw NoMemory(); } while (0)
struct MKEngine { struct Impl {
    static constexpr size_t SK_MAIN_B = Fit::SK_MAIN_B;
    uint8_t * sk_mem = nullptr;
    struct { uint8_t * sk = nullptr; const __half * sk_rot = nullptr; } hw;
    struct { uint8_t * skm = nullptr; } hb;
    bool sk_main_alloc(bool must);
}; };
@ALLOC@
#undef CK
// the table's allocation, with memory for it or without: 0 made, 1 gone without it, 2 threw; + 10 for a pointer or an error left behind by a failure
EXPORT int mkt_alloc(int must, int fail) {
    MKEngine::Impl I;
    no_mem = fail, held = last_err = 0;
    int r = 2;
    try {
        r = I.sk_main_alloc(must) ? 0 : 1;
    } catch (const NoMemory &) {
    }
    if (r == 1 && (I.sk_mem || I.hw.sk || I.hw.sk_rot || I.hb.skm || last_err || held)) r += 10;
    if (r == 0 && !(I.sk_mem && I.hw.sk == I.sk_mem && I.hb.skm > I.hw.sk && held == 1)) r += 10;
    delete[] I.sk_mem;
    return r;
}

// the thresholds against the sampler's own rule
#define __device__
#define __noinline__
#define __forceinline__ inline
struct float2 { float x, y; };
struct Launch { int top_k; float temp, top_p, min_p; };
constexpr int TOPK_MAX = 32;
constexpr float SKM_SL = @SL@f, SKM_SLACK = 0.3f, SKM_SCR = @SCR@f;
constexpr int SKM_FEED = 8;
using std::min;
#define __expf mkt_expf // (glibc has the names)
#define __logf mkt_logf
static float mkt_expf(float x) { return expf(x); }
static float mkt_logf(float x) { return logf(x); }
static float __fadd_rn(float a, float b) { return a + b; }
@THETA@
@CLOSED@
@PROBS@
// n rows' logits, and what the first digit alone gives for them: within ds of them, one in 8 at the very edge. What a first pass screens: the best one
// and each other row with probability kn (percent). Runs the rounds as sk_head_round does, a row's logit handed over where its screened value lies
// within fac ds of the threshold, against the sampler on all rows (top_k < 0: greedy).
// ret: rounds, 100: the full pass, or below 0: another kept count, kept row or probability
EXPORT int mkt_rounds(unsigned seed, int n, int shape, int kn, int top_k, float top_p, float min_p, float temp, float ds, float fac, int * scored) {
    Rng g{seed * 1000003ull + 17};
    std::vector<float> all(n), scr(n);
    const float w = shape == 0 ? 1.5f : shape == 1 ? 6.f : 0.3f;
    for (float & x : all) x = (float) (20.0 + w * g.normal());
    if (shape == 1)
        for (int i = 0; i < n / 4; i++) all[g.next() % n] = all[g.next() % n]; // (ties)
    std::sort(all.begin(), all.end(), [](float a, float b) { return a > b; });
    for (int i = 0; i < n; i++) {
        const uint64_t r = g.next();
        const float x = r % 8 ? 0.02f * (float) g.normal() : (r >> 8 & 1 ? 1.f : -1.f) * ds;
        scr[i] = all[i] + 0.9999f * std::max(-ds, std::min(ds, x));
    }
    const bool greedy = top_k < 0;
    Launch P{top_k, temp, top_p, min_p};
    const int K = greedy ? 1 : top_k > 0 ? min(top_k, TOPK_MAX) : TOPK_MAX;
    std::vector<uint8_t> known(n, 0);
    known[0] = g.next() % 8 != 0; // (now and then the best row is missed too)
    for (int i = 1; i < n; i++) known[i] = (int) (g.next() % 100) < kn;
    known[g.next() % n] = 1;
    float2 c[TOPK_MAX], r[TOPK_MAX];
    float v[TOPK_MAX], e[TOPK_MAX], p[TOPK_MAX], q[TOPK_MAX];
    std::vector<std::pair<float, int>> first; // (screened value, row)
    for (int i = 0; i < n; i++)
        if (known[i]) first.push_back({scr[i], i});
    std::sort(first.begin(), first.end(), [](auto & a, auto & b) { return a.first > b.first; });
    if (first.size() > TOPK_MAX) first.resize(TOPK_MAX);
    for (int m = 0; m < TOPK_MAX; m++) v[m] = m < (int) first.size() ? first[m].first : -INFINITY;
    float th = greedy ? v[0] - ds : min(skm_theta(v, e, K, top_p, min_p), v[SKM_FEED - 1] - SKM_SCR);
    std::fill(known.begin(), known.end(), 0);
    int rounds = 0;
    *scored = 0;
    for (;;) {
        if (!(th > 0.5f)) return 100; // (SKM_LOW)
        rounds++;
        for (int i = 0; i < n; i++)
            if (scr[i] >= th - fac * ds) *scored += 1, known[i] |= all[i] >= th;
        int m = 0;
        for (int i = 0; i < n && m < TOPK_MAX; i++)
            if (known[i]) c[m].x = v[m] = all[i], c[m++].y = (float) i;
        if (!m) return 100;
        const int m0 = m;
        for (; m < TOPK_MAX; m++) c[m].x = v[m] = -INFINITY, c[m].y = -1.f;
        if (greedy || (v[SKM_FEED - 1] >= th && skm_closed(v, e, th, K, top_p, min_p))) break;
        if (rounds > 4) return 100; // (SKM_ROUNDS)
        const float d = v[SKM_FEED - 1] >= th ? SKM_SCR : ds;
        std::vector<float> w(v, v + m0);
        for (auto & f : first)
            if (!known[f.second]) w.push_back(std::min(f.first, th));
        std::sort(w.begin(), w.end(), [](float a, float b) { return a > b; });
        w.resize(TOPK_MAX, -INFINITY);
        th = min(skm_theta(w.data(), e, K, top_p, min_p), th - d);
    }
    for (int i = 0; i < TOPK_MAX; i++) r[i].x = all[i], r[i].y = (float) i;
    if (greedy) return c[0].y == r[0].y ? rounds : -1;
    const int a = cand_probs(c, P, p), b = cand_probs(r, P, q);
    if (a != b) return -1;
    for (int j = 0; j < a; j++)
        if (c[j].y != r[j].y || p[j] != q[j]) return -1;
    for (int j = 0; j < 8; j++)
        if (c[j].y != r[j].y) return -3;
    return rounds;
}
'''


def _cut(head, path="sketch.cu"):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_sketch.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


class Sketch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-sketch-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "sketch.cpp")
            tu = TU
            for name, head, path in (("@RNG@", "struct Rng {", "sketch.cu"), ("@HAAR@", "void haar256(uint64_t seed, double * q) {", "sketch.cu"),
                                     ("@ORTHO@", "void ortho256(", "sketch.cu"),
                                     ("@MATMUL@", "void matmul256(", "sketch.cu"), ("@SUB@", "void subspace256(", "sketch.cu"),
                                     ("@POS@", "int unit_pos(int j) {", "sketch.cu"), ("@ALLOC@", "bool MKEngine::Impl::sk_main_alloc(bool must) {", "loader.cu"),
                                     ("@THETA@", "__device__ __noinline__ float skm_theta(", "sketch.cuh"),
                                     ("@CLOSED@", "__device__ __noinline__ bool skm_closed(", "sketch.cuh"),
                                     ("@PROBS@", "__device__ int cand_probs(const float2 * c, const Launch & P, float (&p)[TOPK_MAX]) {", "qwen38_mk.cu")):
                tu = tu.replace(name, _cut(head, path))
            impl = (ROOT / "engine_impl.h").read_text(encoding="utf-8")
            tu = tu.replace("@FITS@", "\n".join(re.search(p, impl).group(0) for p in (r"static constexpr size_t SK_MAIN_B = .*;", r"static bool sk_fits\(.*")))
            cuh = (ROOT / "sketch.cuh").read_text(encoding="utf-8")
            tu = tu.replace("@SL@", re.search(r"SKM_SL = ([0-9.e-]+)f;", cuh).group(1)).replace("@SCR@", re.search(r"SKM_SCR = ([0-9.e-]+)f;", cuh).group(1))
            for one, slots in (("vl[SKM_FEED - 1] - SKM_SCR) : v - ms[SKMS_D + t];", "vl[SKM_FEED - 1] - SKM_SCR);"),
                               ("[SKMS_OK + t] = n > SKM_CAP || !(v > -INFINITY) ? 2 : !smp", "[SKBS_OK + t] = n > SKM_CAP || !(v > -INFINITY) ? 2 : K == 0"),
                               ("(vl[SKM_FEED - 1] >= th && skm_closed(vl, ", "(vl[SKM_FEED - 1] >= h && skm_closed(vl, "),
                               ("d = vl[SKM_FEED - 1] >= ms[SKMS_TH + t] ? SKM_SCR : ms[SKMS_D + t];", "d = skb_vl(t)[SKM_FEED - 1] >= t0 ? SKM_SCR : ms[SKBS_D + t];"),
                               ("P.min_p), ms[SKMS_TH + t] - d);", "ms[SKBS_Q + t]), t0 - d);"), ("    sv = fminf(sv, th);\n", "skm_below(bv, bk, t0, b.x, "),
                               ("lo = ms[SKMS_TH + t] - ds, hi = ms[SKMS_PV + t] + ds;", "lo = ms[SKBS_TH + ht] - ms[SKBS_D + ht], hi = ms[SKBS_PV + ht] + ms[SKBS_D + ht];")):
                if one not in cuh or slots not in cuh:
                    raise LookupError(f"sketch.cuh: a round's rule changed ({one!r}, {slots!r}): update mkt_rounds")
            src.write_text(tu, encoding="utf-8")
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
            cls.lib.mkt_subspace.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
            cls.lib.mkt_fits.argtypes = [ctypes.c_longlong] * 2
            cls.lib.mkt_main_bytes.restype = ctypes.c_longlong
            cls.lib.mkt_errors.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            cls.lib.mkt_rounds.argtypes = [ctypes.c_uint] + [ctypes.c_int] * 4 + [ctypes.c_float] * 5 + [ctypes.POINTER(ctypes.c_int)]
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

    def test_the_draft_heads_directions_hold_the_rows_and_are_the_same_on_every_system(self):
        o, h = (ctypes.c_double * 3)(), ctypes.c_uint64()
        self.lib.mkt_subspace(700, 512, o, ctypes.byref(h))
        self.assertLess(o[0], 1e-12)
        self.assertGreater(o[1], 0.97 * o[2])
        self.assertEqual(f"{h.value:016x}", "1d95f029da20c291")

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

    def rounds(self, fac, seeds, sets):
        n, more, full, bad = 0, 0, 0, 0
        scored = ctypes.c_int()
        for shape in range(3):
            for kn in (0, 5, 50, 95):
                for top_k, top_p, min_p in sets:
                    for seed in range(seeds):
                        r = self.lib.mkt_rounds(seed, 300, shape, kn, top_k, top_p, min_p, 0.7, 0.9, fac, ctypes.byref(scored))
                        n, more, full, bad = n + 1, more + (1 < r < 100), full + (r == 100 and kn > 0), bad + (r < 0)
        return n, more, full, bad

    SETS = ((20, 0.95, 0), (0, 0.95, 0), (5, 0.8, 0), (1, 0.95, 0), (20, 1, 0), (0, 1, 0), (0, 1, 0.05), (20, 0.95, 0.1), (40, 0.5, 0), (20, 0.999, 0), (32, 0.9999, 0.001), (-1, 1, 0))

    def test_the_thresholds_settle_what_the_sampler_keeps(self):
        self.assertIn("SKM_ROUNDS = 4;", (ROOT / "sketch.cuh").read_text(encoding="utf-8"))
        n, more, full, bad = self.rounds(1.0, 40, self.SETS)
        self.assertEqual(bad, 0)
        self.assertGreater(more, 10)  # (the further rounds were tried)
        self.assertLess(more, n // 2)
        self.assertLess(full, n // 50)

    def test_a_screen_that_is_too_narrow_loses_words(self):
        self.assertGreater(self.rounds(0.0, 10, self.SETS)[3], 10)

    def test_the_main_heads_table_takes_only_what_the_cache_and_the_chunk_leave(self):
        need, margin = self.lib.mkt_main_bytes(), 384 << 20
        self.assertEqual(need >> 20, 167)
        self.assertEqual([self.lib.mkt_fits(margin + need + d, margin) for d in (-1, 0, 1 << 30)], [0, 1, 1])
        self.assertEqual(self.lib.mkt_fits(margin, margin), 0)
        # the check picks the chunk and refuses a cache that does not fit before it looks at the table; nothing of the table is
        # allocated before that unless MK_HEAD_SK=1
        src = (ROOT / "loader.cu").read_text(encoding="utf-8")
        at = [src.find(x) for x in ("head_auto = !want_sk && nsm >= SKM_GRID;", "if (head_sk) sk_main_alloc(true);", "pf_cap_def = pf_cap_fit(", "if (left < margin) {",
                                    "const bool sk_room = head_auto && sk_fits(left, margin);", "if (sk_room && sk_main_alloc(false)) {", "const size_t ab0 = alloc_bytes;", "mkl::set_cBs(&hb, sizeof")]
        self.assertGreaterEqual(min(at[2:]), 0, at)
        self.assertEqual(at[2:], sorted(at[2:]), at)
        self.assertGreaterEqual(min(at), 0, at)
        # asked for it is an error without memory, else the load goes on without the table
        self.assertEqual([self.lib.mkt_alloc(must, fail) for must, fail in ((0, 0), (1, 0), (0, 1), (1, 1))], [0, 0, 1, 2])
        # slots: the table goes before the slots' own checks read the free memory
        src = (ROOT / "lanes.cu").read_text(encoding="utf-8")
        at = [src.find(x) for x in ("auto slots_need = [&](int c) {", "if (head_auto && sk_mem && lctx > 0) {", "sk_main_drop();", "const size_t free_b = free_mem(), reserve = slot_reserve(nvml);",
                                    "if (lctx <= 0) {\n", "const size_t need = slots_need(lctx);")]
        self.assertGreaterEqual(min(at), 0, at)
        self.assertEqual(at, sorted(at), at)

    def test_every_greedy_choice_compares_the_scaled_logits(self):
        """two row sums a rounding step apart can be one logit after the norm scale: a pass that compared the sums would take the larger one,
        another one the lower id, and a greedy reply would hang on the launch's width or on MK_HEAD_SK (bench: the slots_sketch case of
        scripts/capi_checks.py)"""
        src = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
        head = src[src.index("template <int TL, bool TOPK = false, bool FULL = false"):]
        head = head[:head.index("\n}\n")]
        self.assertEqual(re.findall(r"if \(a\[[01]\]\[\w+\] > bv", head), [])
        self.assertEqual(len(re.findall(r"if \(v[01] > bv\[\w+\]\)", head)), 4)  # (the main head, the slots' draft heads: two words each)
        self.assertIn("m[LV ? LM_LVB + warp : LM_BEST] = b;", head)

    def test_a_batched_row_is_rounded_by_its_own_position(self):
        """sk_rotate's random numbers hang on the row's position: from shared memory that nobody wrote, two runs of one launch would score other rows"""
        src = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
        f = src[src.index("__device__ __noinline__ void main_lm_lanes("):]
        f = f[:f.index("\n}\n")]
        self.assertNotIn("s_mlw", f)
        self.assertLess(f.index("s_pos[t] = "), f.index("__syncthreads();"))
        self.assertLess(f.index("__syncthreads();"), f.index("sk_rotate<"))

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
