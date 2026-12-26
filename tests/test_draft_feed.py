"""The draft vocabulary's model-fed words without a GPU (Policy::feed): engine.cu's dv_ functions, cut out of the sources
into a small library (a C++ compiler on PATH).

The toy engine drafts and verifies as the device does (qwen38_mk.cu: draft_sample, sample_targets, main_control): drafts
sampled from the draft list alone, min(1, p / q) and the residual, one random number per position and purpose, however often
the position is drafted. Its target and drafter are small tables, so the law of the emitted tokens is known: with dv_reply's
rule about when a row's words may join the list the replies follow it; let in one position earlier, they do not."""
import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402
from test_lane_dv import ENGINE, _cut  # noqa: E402

V, OUT = 6, 3  # the toy's vocabulary (VOCAB), the tokens of a reply that are counted
REPLIES = 300000
RULE = "w.at > next + 1"  # (dv_reply: these words go on waiting)

TU = EXPORT + r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
constexpr int DV_EXTRA = 64, VOCAB = 6, TOPK_MAX = 6, BASE = 2;
struct float2 { float x, y; };
struct Mat { int N; };
struct ModelW { Mat head_d; const int * draft_ids; };
enum { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
#define CK(x) (void) (x)
static int cudaMemcpy(void * d, const void * s, size_t n, int) { return memcpy(d, s, n), 0; }
static int cudaMemcpyAsync(void * d, const void * s, size_t n, int, int) { return memcpy(d, s, n), 0; }
static ModelW cWdev;
namespace mkl {
static int set_cW(const void * s, size_t n, size_t off) { return memcpy(reinterpret_cast<char *>(&cWdev) + off, s, n), 0; }
static int set_cW_async(const void * s, size_t n, size_t off, int, int) { return set_cW(s, n, off); }
}
struct MKEngine { struct Impl {
    struct Span {
        int pos, nx, ny;
        int n() const { return nx * ny; }
    };
    static constexpr int DV_WORDS = DV_EXTRA - 1, DV_FREE = 8;
    ModelW hw{};
    std::vector<int> seq;
    std::vector<Span> spans;
    struct { int newest = 1, feed = 1; } pol;
    bool dv_told = true;
    struct DvWord { int at, id; };
    std::vector<DvWord> dv_wait;
    std::vector<int> dv_fed;
    std::vector<int> dv_ids;
    std::vector<uint8_t> dv_in;
    int dv_base = BASE;
    int * dv_pin = nullptr, * dv_dev = nullptr, * dv_nw = nullptr;
    bool dv_add(const int * toks, size_t n);
    void dv_reply(const int * toks, size_t n, const float2 * cand, int T);
    void dv_reset();
    void dv_rebuild(int n, const std::vector<Span> & sp, bool full = false);
    void dv_point();
    void dv_truncate(size_t n);
}; };
@FUNCS@
static MKEngine::Impl I;
static int DEV[BASE + DV_EXTRA], PIN[BASE + DV_EXTRA + 1];
static void setup(int feed) {
    I = MKEngine::Impl{};
    I.pol.feed = feed;
    I.dv_dev = DEV, I.dv_pin = PIN;
    I.dv_in.assign(VOCAB, 0);
    for (int i = 0; i < BASE; i++) I.dv_ids.push_back(i), I.dv_in[i] = 1, DEV[i] = i;
    I.hw.draft_ids = DEV, I.hw.head_d.N = BASE;
    cWdev = I.hw;
}
static uint64_t rs;
static double rnd() { // (splitmix64)
    uint64_t z = (rs += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (double) ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}
static int draw(const double * p, double s, double u) {
    int last = 0;
    u *= s;
    for (int x = 0; x < VOCAB; x++)
        if (p[x] > 0) {
            last = x, u -= p[x];
            if (u < 0) break;
        }
    return last;
}
// `replies` replies of OUT tokens and more after the prompt (0, 1), K drafts a launch, feed words a row; pt / qt: target and drafter
// [a][b][x] after the tokens a, b. cnt: how often each reply came; returns the words fed
EXPORT long long mkt_run(const double * pt, const double * qt, long long replies, int K, int feed, uint64_t seed, long long * cnt) {
    constexpr int OUT = 3, NP = OUT + 24;
    rs = seed;
    long long fed = 0;
    setup(feed);
    for (long long r = 0; r < replies; r++) {
        double ud[NP], ua[NP], ur[NP]; // (by position: a draft's, an acceptance's, a residual's or bonus token's)
        for (int i = 0; i < NP; i++) ud[i] = rnd(), ua[i] = rnd(), ur[i] = rnd();
        I.seq = {0, 1};
        I.dv_rebuild(2, I.spans);
        int n = 1, d[16]; // (the sequence's last token at n, as Ctl::n)
        double Q[16][VOCAB];
        const auto chain = [&] { // the launch's drafts for n + 1 .., from the list as the device has it
            int a = I.seq[n - 1], b = I.seq[n];
            for (int k = 0; k < K; k++) {
                double s = 0;
                bool in[VOCAB] = {};
                for (int j = 0; j < cWdev.head_d.N; j++) in[cWdev.draft_ids[j]] = true;
                for (int x = 0; x < VOCAB; x++) s += Q[k][x] = in[x] ? qt[(a * VOCAB + b) * VOCAB + x] : 0;
                for (int x = 0; x < VOCAB; x++) Q[k][x] /= s;
                d[k] = draw(Q[k], 1, ud[n + 1 + k]);
                a = b, b = d[k];
            }
        };
        chain(); // (the prefill's)
        while ((int) I.seq.size() < 2 + OUT) {
            float2 cand[17 * VOCAB];
            const double * P[17];
            int a = I.seq[n - 1], b = I.seq[n];
            for (int i = 0; i <= K; i++) {
                P[i] = pt + (a * VOCAB + b) * VOCAB;
                int o[VOCAB];
                for (int x = 0; x < VOCAB; x++) o[x] = x;
                std::sort(o, o + VOCAB, [&](int x, int y) { return P[i][x] > P[i][y]; });
                for (int x = 0; x < VOCAB; x++) cand[i * TOPK_MAX + x].x = (float) P[i][o[x]], memcpy(&cand[i * TOPK_MAX + x].y, &o[x], 4);
                if (i < K) a = b, b = d[i];
            }
            int out[17], acc = 0;
            for (; acc < K; acc++) {
                const int x = d[acc];
                if (!(ua[n + 1 + acc] * Q[acc][x] < P[acc][x])) break;
                out[acc] = x;
            }
            if (acc < K) {
                double res[VOCAB], s = 0;
                for (int x = 0; x < VOCAB; x++) s += res[x] = std::max(P[acc][x] - Q[acc][x], 0.0);
                out[acc] = draw(res, s, ur[n + 1 + acc]);
            } else {
                out[acc] = draw(P[K], 1, ur[n + 1 + K]);
            }
            n += acc + 1;
            I.seq.insert(I.seq.end(), out, out + acc + 1);
            chain(); // (at the launch's end, before the host sees any of it)
            I.dv_reply(out, (size_t) acc + 1, cand, K + 1);
        }
        fed += (long long) I.dv_fed.size();
        int h = 0;
        for (int i = 0; i < OUT; i++) h = h * VOCAB + I.seq[2 + i];
        cnt[h]++;
    }
    return fed;
}
"""


def tables(seed):
    """random target and drafter: [a][b][x], the chance of token x after the tokens a, b"""
    rng = random.Random(seed)

    def row():
        g = [rng.gammavariate(0.15, 1) for _ in range(V)]
        return [x / sum(g) for x in g]
    p = [row() for _ in range(V * V)]
    return p, [row() for _ in range(V * V)]


def law(p):
    """the chance of every reply of OUT tokens after (0, 1), in the order of mkt_run's counts"""
    out = [(1.0, 0, 1)]
    for _ in range(OUT):
        out = [(q * p[a * V + b][x], b, x) for q, a, b in out for x in range(V)]
    return [q for q, _, _ in out]


class DraftFeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="mk-feed-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        cls.cmd = compiler(cls.dir)
        if cls.cmd is None:
            raise unittest.SkipTest(NO_CXX)

    def lib(self, name, rule=RULE):
        funcs = "\n".join(_cut("engine.cu", h) for h in ENGINE)
        self.assertEqual(funcs.count(RULE), 1, "dv_reply's rule changed: update tests/test_draft_feed.py")
        src, lib = Path(self.dir, name + ".cpp"), Path(self.dir, name + (".dll" if os.name == "nt" else ".so"))
        src.write_text(TU.replace("@FUNCS@", funcs.replace(RULE, rule)), encoding="utf-8")
        cmd = type(self).cmd(src.name, lib.name)
        r = subprocess.run(cmd, cwd=self.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout}{r.stderr}")
        L = ctypes.CDLL(str(lib))
        self.addCleanup(unload, L)
        L.mkt_run.restype = ctypes.c_longlong
        L.mkt_run.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2 + [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                                                      ctypes.POINTER(ctypes.c_longlong)]
        return L

    def z(self, L, seed, drafts, feed):
        """(how many standard deviations the replies' chi-square lies above its mean, the words fed per reply)"""
        p, q = tables(seed)
        flat = [(ctypes.c_double * V ** 3)(*sum(t, [])) for t in (p, q)]
        cnt = (ctypes.c_longlong * V ** OUT)()
        fed = L.mkt_run(*flat, REPLIES, drafts, feed, 100 + seed, cnt)
        x2, df, few = 0.0, -1, [0, 0.0]  # (few: the replies too rare for a cell of their own)
        for c, e in zip(cnt, law(p)):
            e *= REPLIES
            if e > 5:
                x2, df = x2 + (c - e) ** 2 / e, df + 1
            else:
                few = [few[0] + c, few[1] + e]
        if few[1] > 5:
            x2, df = x2 + (few[0] - few[1]) ** 2 / few[1], df + 1
        return (x2 - df) / math.sqrt(2 * df), fed / REPLIES

    def test_fed_replies_follow_the_target(self):
        L = self.lib("rule")
        for seed in (1, 2, 3):
            for drafts, feed in ((4, 0), (4, 2), (7, 1)):
                with self.subTest(seed=seed, drafts=drafts, feed=feed):
                    z, fed = self.z(L, seed, drafts, feed)
                    self.assertLess(abs(z), 5)
                    self.assertEqual(fed > 1, feed > 0)

    def test_one_position_earlier_biases_them(self):
        L = self.lib("early", RULE.replace("+ 1", "+ 2"))
        for drafts, feed in ((4, 2), (7, 1)):
            self.assertGreater(self.z(L, 1, drafts, feed)[0], 20)


if __name__ == "__main__":
    unittest.main()
