"""The two verify rules of sampled drafts without a GPU: qwen38_mk.cu's sampling functions (draft_sample, sample_targets,
sample_block), cut out of the source into a small library (a C++ compiler on PATH).

A toy engine drafts and verifies with them, launch by launch. Its target and drafter are small tables, so the law of the
emitted tokens is known, and every rule has to follow it: the block rule with its gate, with rows cut short at a partition
edge, with a proposal that shows what came of rejected rows, and with the rules taking turns inside a reply. Without the
launch's salt the block rule does not follow it (the control). scripts/spec_cycles.py holds a second copy of both rules in
Python, for the cycles of a real run."""
import ctypes
import math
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402
from test_lane_dv import ROOT, _cut  # noqa: E402

import spec_cycles  # noqa: E402

V, OUT = 6, 3  # the toy's vocabulary, the tokens of a reply that are counted
TOPK_MAX = 32
SALT = "((unsigned long long) n + 1) * 0xD6E8FEB86659FD93ull"
FUNCS = ("__device__ __forceinline__ float urand(", "__device__ __forceinline__ unsigned long long launch_salt(",
         "__device__ int cand_probs(", "__device__ int cand_draw(", "__device__ __forceinline__ float dq_prob(",
         "__device__ __forceinline__ int draft_sample(", "__device__ __forceinline__ int draft_reuse_row(",
         "__device__ __noinline__ int draft_reuse_ol(", "__device__ __forceinline__ void sample_targets(",
         "__device__ __forceinline__ void sample_block(", "__device__ __noinline__ void sample_targets_ol(")

TU = EXPORT + r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#define __device__
#define __forceinline__ inline
#define __noinline__
using std::min;
using std::max;
struct float2 { float x, y; };
constexpr int TOPK_MAX = @TOPK@, MAXD = 8, V = 6, REUSE_CONF = 4 * TOPK_MAX - 1;
static float2 make_float2(float x, float y) { return {x, y}; }
static int __float_as_int(float x) { int i; memcpy(&i, &x, 4); return i; }
static float __int_as_float(int x) { float f; memcpy(&f, &x, 4); return f; }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fmul_rn(float a, float b) { return a * b; }
static float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
enum { MODE_PREFILL = 0, MODE_DECODE = 1 };
struct Launch { int mode, top_k; float temp, top_p, min_p; unsigned long long seed; };
struct Ctl { int n, tok[MAXD], dsmp; };
static struct { Ctl * ctl; int err[2]; float2 * cand; } cB;
@WEIGHTS@
@FUNCS@
static Ctl C;
static float2 DQ[MAXD * TOPK_MAX], CAND[MAXD * TOPK_MAX];
static void row(float2 * c, const double * p) { // a row's candidates, best first, the rest unfilled
    int o[V];
    for (int x = 0; x < V; x++) o[x] = x;
    std::sort(o, o + V, [&](int x, int y) { return p[x] > p[y]; });
    for (int j = 0; j < TOPK_MAX; j++)
        c[j] = j < V && p[o[j]] > 0 ? make_float2((float) std::log(p[o[j]]), __int_as_float(o[j])) : make_float2(-INFINITY, __int_as_float(-1));
}
// one call of the rule: the rows' and proposals' lists as they come; tg gets T tokens. Returns err[0]
EXPORT int mkt_rule(int blk, int top_k, float temp, float top_p, float min_p, unsigned long long seed, int n, int T, const int * tok,
                    const float2 * cand, const float2 * dq, int * tg) {
    cB.ctl = &C;
    cB.err[0] = 0;
    C.n = n, C.dsmp = 1 + blk;
    for (int i = 0; i < T; i++) C.tok[i] = tok[i], tg[i] = -7;
    sample_targets_ol(MODE_DECODE, top_k, temp, top_p, min_p, seed, T, T, tg, cand, dq);
    return cB.err[0];
}
// the draft from the draft head's list c mixed with the old row `old` at weight w; dq as draft_reuse_ol leaves it
EXPORT int mkt_reuse(int top_k, float temp, float top_p, float min_p, unsigned long long seed, const float2 * c, const float2 * old, float w,
                     float2 * dq) {
    float2 sm[4 * TOPK_MAX];
    memcpy(sm, c, TOPK_MAX * sizeof(float2));
    memcpy(CAND, old, TOPK_MAX * sizeof(float2));
    cB.cand = CAND;
    return draft_reuse_ol(top_k, temp, top_p, min_p, seed, sm, 0, w, 0.f, 0.5f, dq, 1);
}
// `replies` replies of 3 tokens and more after the prompt (0, 1), K drafts a launch. pt / qt: target and drafter [a][b][x]
// after the tokens a, b. rule: 0 per token, 1 block, 2 alternating launch by launch (a slot alone and beside others: a launch
// makes its drafts, and the next one verifies them, by its own rule's keys). gate: the running confidence after draft 2 below
// which the chain stops (chain2: of the drafted words instead of the best ones). edge: rows of one launch end at multiples of
// it. reuse: rows behind a rejection mixed into the next chain's proposals (made: those). cnt: how often each reply came
EXPORT long long mkt_run(const double * pt, const double * qt, long long replies, int K, int rule, double gate, int chain2, int edge,
                         int reuse, unsigned long long seed0, long long * cnt, long long * made) {
    constexpr int OUT = 3;
    cB.ctl = &C;
    cB.cand = CAND;
    cB.err[0] = 0;
    made[1] = 0;
    long long launches = 0, drafts = 0;
    unsigned long long s = seed0;
    for (long long r = 0; r < replies; r++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const unsigned long long seed = s ^ (s >> 29);
        int seq[64] = {0, 1};
        int len = 2, k_made = 0, l = 0;
        int old_T = 0, acc = 0, t[2 * MAXD]; // (the last launch's rows, its accepted drafts; the new tokens, then its own)
        Launch P{MODE_DECODE, 0, 1.f, 1.f, 0.f, seed};
        const auto chain = [&](int blk) { // the drafts of the launch that starts at the sequence's last token
            C.n = len - 1, C.tok[0] = seq[len - 1], C.dsmp = 1 + blk;
            int a = seq[len - 2], b = seq[len - 1];
            double ch = 1;
            for (k_made = 0; k_made < K;) {
                const double * q = qt + (a * V + b) * V;
                const unsigned long long pos = len + k_made;
                float2 c[4 * TOPK_MAX], * const dq = DQ + k_made * TOPK_MAX;
                row(c, q);
                float conf = (float) *std::max_element(q, q + V), w = 0;
                for (int i = 0; i < MAXD; i++) t[i] = C.tok[i];
                const int j = reuse && old_T > acc + 1 ? draft_reuse_row(k_made, acc, old_T, t, conf, w) : -1;
                int d = w > 0 ? draft_reuse_ol(0, 1.f, 1.f, 0.f, P.seed, c, j, w, 0.f, conf, dq, pos) : -1;
                if (d >= 0) made[1]++, conf = c[REUSE_CONF].x;
                else d = draft_sample(P, c, dq, pos);
                C.tok[1 + k_made++] = d;
                ch *= chain2 ? dq_prob(dq, d) : conf;
                if (k_made == 2 && ch < gate) break;
                a = b, b = d;
            }
        };
        const auto keyed = [&](int blk) { P.seed = blk ? seed ^ launch_salt(len - 1) : seed; };
        int blk = rule == 1;
        keyed(blk);
        chain(blk);
        while (len < 2 + OUT) {
            launches++, l++, drafts += k_made;
            int T = 1 + k_made;
            if (edge) T = min(T, edge - (len - 1) % edge);
            int a = seq[len - 2], b = seq[len - 1];
            for (int i = 0; i < T; i++) {
                row(CAND + i * TOPK_MAX, pt + (a * V + b) * V);
                if (i + 1 < T) a = b, b = C.tok[i + 1];
            }
            int tg[MAXD];
            sample_targets_ol(MODE_DECODE, 0, 1.f, 1.f, 0.f, seed, T, T, tg, CAND, DQ);
            acc = 0;
            while (acc < T - 1 && tg[acc] == C.tok[acc + 1]) acc++;
            for (int i = 0; i <= acc; i++) seq[len++] = tg[i];
            old_T = T;
            for (int i = 0; i < T; i++) t[MAXD + i] = C.tok[i];
            if (rule == 2) blk = l & 1;
            keyed(blk);
            chain(blk);
        }
        int h = 0;
        for (int i = 0; i < OUT; i++) h = h * V + seq[2 + i];
        cnt[h]++;
    }
    made[0] = drafts;
    return cB.err[0] ? -1 : launches;
}
"""


def tables(seed, alpha=0.08, mix=0.3):
    """random target and drafter: [a][b][x], the chance of token x after the tokens a, b"""
    rng = random.Random(seed)

    def row():
        g = [rng.gammavariate(alpha, 1) + 1e-6 for _ in range(V)]
        return [x / sum(g) for x in g]
    p = [row() for _ in range(V * V)]
    return p, [[(1 - mix) * x + mix * y for x, y in zip(r, row())] for r in p]


def law(p):
    """the chance of every reply of OUT tokens after (0, 1), in the order of mkt_run's counts"""
    out = [(1.0, 0, 1)]
    for _ in range(OUT):
        out = [(q * p[a * V + b][x], b, x) for q, a, b in out for x in range(V)]
    return [q for q, _, _ in out]


def build(d, salt=SALT, name="rules", flags=(), topk=TOPK_MAX):
    """the library in directory d; None: no compiler. salt: launch_salt's value (a control). topk: the words a list holds"""
    cmd = compiler(d)
    if cmd is None:
        return None
    funcs = "\n".join(_cut("qwen38_mk.cu", h) for h in FUNCS)
    if funcs.count(SALT) != 1:
        raise LookupError("launch_salt changed: update tests/test_spec_block.py")
    src, lib = Path(d, name + ".cpp"), Path(d, name + (".dll" if os.name == "nt" else ".so"))
    w = re.search(r"^constexpr unsigned long long REUSE_W = .*$", Path(ROOT, "qwen38_mk.cu").read_text(encoding="utf-8"), re.M)
    src.write_text(TU.replace("@TOPK@", str(topk)).replace("@WEIGHTS@", w.group(0)).replace("@FUNCS@", funcs.replace(SALT, salt)), encoding="utf-8")
    line = cmd(src.name, lib.name) + list(flags)
    r = subprocess.run(line, cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{' '.join(line)} failed:\n{r.stdout}{r.stderr}")
    L = ctypes.CDLL(str(lib))
    c_int, c_float, c_ull, c_ll, pd = ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong, ctypes.c_longlong, ctypes.POINTER(ctypes.c_double)
    L.mkt_run.restype = c_ll
    L.mkt_run.argtypes = [pd, pd, c_ll, c_int, c_int, ctypes.c_double, c_int, c_int, c_int, c_ull, ctypes.POINTER(c_ll),
                          ctypes.POINTER(c_ll)]
    L.mkt_rule.argtypes = [c_int, c_int, c_float, c_float, c_float, c_ull, c_int, c_int, ctypes.POINTER(c_int), ctypes.c_char_p,
                           ctypes.c_char_p, ctypes.POINTER(c_int)]
    L.mkt_reuse.argtypes = [c_int, c_float, c_float, c_float, c_ull, ctypes.c_char_p, ctypes.c_char_p, c_float, ctypes.c_char_p]
    return L


def run(L, seed, replies, drafts, rule, gate=0.0, chain2=0, edge=0, reuse=0, start=0, keep=V, **kw):
    """(how many standard deviations the replies' chi-square lies above its mean, launches per reply, drafts per launch, drafts from a
    mix with a rejected row per launch). keep: the target's words per row, its best ones, as top_k leaves them"""
    p, q = tables(seed, **kw)
    if keep < V:
        p = [[x if x >= sorted(r)[-keep] else 0.0 for x in r] for r in p]
        p = [[x / sum(r) for x in r] for r in p]
    flat = [(ctypes.c_double * V ** 3)(*sum(t, [])) for t in (p, q)]
    cnt, made = (ctypes.c_longlong * V ** OUT)(), (ctypes.c_longlong * 2)()
    n = L.mkt_run(*flat, replies, drafts, rule, gate, chain2, edge, reuse, 1000003 * seed + start, cnt, made)
    if n < 0:
        raise RuntimeError("a row without a distribution")
    return z_of(cnt, law(p), replies), n / replies, made[0] / n, made[1] / n


def z_of(cnt, probs, replies):
    x2, df, few = 0.0, -1, [0, 0.0]  # (few: the replies too rare for a cell of their own)
    for c, e in zip(cnt, probs):
        e *= replies
        if e > 5:
            x2, df = x2 + (c - e) ** 2 / e, df + 1
        else:
            few = [few[0] + c, few[1] + e]
    if few[1] > 5:
        x2, df = x2 + (few[0] - few[1]) ** 2 / few[1], df + 1
    return (x2 - df) / math.sqrt(2 * df)


REPLIES = 400000
# (drafts, gate, chain2, edge, reuse)
SHAPES = ((4, 0.0, 0, 0, 0), (7, 0.4, 0, 0, 0), (7, 0.25, 1, 0, 0), (5, 0.0, 0, 4, 0), (4, 0.0, 0, 0, 1), (7, 0.4, 0, 5, 1))


class SpecBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="mk-block-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        cls.L = build(cls.dir)
        if cls.L is None:
            raise unittest.SkipTest(NO_CXX)
        cls.addClassCleanup(unload, cls.L)

    def test_the_block_rule_follows_the_target(self):
        for seed in (1, 2):
            for shape in SHAPES:
                with self.subTest(seed=seed, shape=shape):
                    z, _, made, mixed = run(self.L, seed, REPLIES, shape[0], 1, *shape[1:])
                    self.assertLess(abs(z), 5)
                    self.assertEqual(2.2 < made < 6.8, shape[1] > 0 or shape[0] < 7)  # (the gate stops some chains, not all)
                    self.assertEqual(mixed > 0.02, shape[4] == 1)

    def test_a_full_draft_list_follows_the_target(self):
        """lists of 3 words: the draft head's own fill them, so an old row's words often have no room"""
        L = build(self.dir, name="three", topk=3)
        self.addCleanup(unload, L)
        for seed in (4, 5, 6):
            z, _, _, mixed = run(L, seed, REPLIES, 4, 1, reuse=1, keep=3, alpha=2.0, mix=1.0)
            self.assertLess(abs(z), 5, seed)
            self.assertGreater(mixed, 0.02)

    def test_a_mix_is_a_distribution_or_none(self):
        """32 words of the draft head's and an old row whose best word is none of them: no mix at weight 1, the rest of it below"""
        head = [(x, -0.01 * x) for x in range(TOPK_MAX)]
        for top_k, temp, min_p in ((0, 0.7, 0.05), (32, 1.0, 0.0), (64, 1.5, 0.0)):
            for old, w, ok in (([(40, 5.0), (3, 4.0)], 1.0, False), ([(40, 5.0), (3, 4.0)], 0.9, True), ([(3, 5.0), (40, 4.0)], 1.0, True),
                               ([(3, 5.0)], 1.0, True)):
                dq = ctypes.create_string_buffer(b"\x55" * 8 * TOPK_MAX, 8 * TOPK_MAX)
                d = self.L.mkt_reuse(top_k, temp, 1.0, min_p, 7, spec_cycles.pack(head), spec_cycles.pack(old), w, dq)
                q = spec_cycles.unpack(dq.raw, end=True)
                with self.subTest(top_k=top_k, old=old, w=w):
                    if ok:
                        self.assertAlmostEqual(sum(x for _, x in q), 1.0, places=5)
                        self.assertGreater(dict(q)[d], 0)
                    else:
                        self.assertEqual((d, dq.raw), (-1, b"\x55" * 8 * TOPK_MAX))

    def test_a_policy_switched_inside_a_reply_follows_the_target(self):
        for drafts, gate in ((4, 0.0), (7, 0.35)):
            with self.subTest(drafts=drafts):
                self.assertLess(abs(run(self.L, 4, REPLIES, drafts, 2, gate)[0]), 5)

    def test_the_token_rule_follows_the_target(self):
        for shape in SHAPES[:4]:  # (its drafts keep their numbers: a proposal may not show rejected rows at their own position)
            with self.subTest(shape=shape):
                self.assertLess(abs(run(self.L, 3, REPLIES, shape[0], 0, *shape[1:])[0]), 5)

    def test_the_block_rule_needs_fewer_launches(self):
        block, token = (sum(run(self.L, seed, 100000, 7, rule)[1] for seed in (1, 2, 3, 4)) for rule in (1, 0))
        self.assertLess(block, 0.99 * token)

    def test_numbers_by_position_alone_bias_the_block_rule(self):
        L = build(self.dir, salt="0ull * (unsigned long long) n", name="nosalt")
        self.addCleanup(unload, L)
        self.assertGreater(max(run(L, seed, 4 * REPLIES, 4, 1)[0] for seed in (1, 2, 3)), 8)

    def test_a_row_without_a_distribution_fails_the_launch(self):
        bad = struct.pack("ff", math.inf, 0.0) * TOPK_MAX
        rows = [spec_cycles.pack([(1, 0.0), (2, -1.0)]), spec_cycles.pack([(1, 0.0), (3, -0.5)]), spec_cycles.pack([(4, 0.0)])]
        dq = spec_cycles.pack([(1, 1.0)], end=True) * 2
        tok = (ctypes.c_int * 3)(0, 1, 1)
        for blk in (0, 1):
            for at in (0, 1, 2):
                tg = (ctypes.c_int * 3)()
                seed = next(s for s in range(1000) if self.accepts(blk, s, rows, dq, tok) == 2)
                cand = b"".join(bad if i == at else r for i, r in enumerate(rows))
                self.assertEqual(self.L.mkt_rule(blk, 0, 1.0, 1.0, 0.0, seed, 100, 3, tok, cand, dq, tg), 1, (blk, at))
                self.assertGreaterEqual(min(tg), 0)

    def accepts(self, blk, seed, rows, dq, tok):
        tg = (ctypes.c_int * 3)()
        self.assertEqual(self.L.mkt_rule(blk, 0, 1.0, 1.0, 0.0, seed, 100, 3, tok, b"".join(rows), dq, tg), 0)
        return 0 if tg[0] != tok[1] else 1 if tg[1] != tok[2] else 2

    def test_the_python_copy_agrees(self):
        rng = random.Random(5)
        for case in range(3000):
            T = rng.randint(2, 8)
            smp = dict(top_k=rng.choice((0, 3, 20)), temp=rng.choice((0.6, 1.0, 1.3)), top_p=rng.choice((0.8, 0.95, 1.0)),
                       min_p=rng.choice((0.0, 0.05)))
            seed, n = rng.getrandbits(64), rng.randrange(200000)
            rows, props, tok = [], [], [rng.randrange(50)]
            for i in range(T):
                ids = rng.sample(range(50), rng.randint(1, 12))
                z = sorted((rng.gauss(0, 3) for _ in ids), reverse=True)
                rows.append(list(zip(ids, z)))
                if i + 1 < T:  # (a proposal near the row's target, over some of its words and some others)
                    jd = ids[:max(1, len(ids) - rng.randint(0, 3))] + rng.sample(range(50, 60), rng.randint(0, 2))
                    w = [math.exp((dict(rows[i]).get(x, -2.0) + rng.gauss(0, 0.7))) for x in jd]
                    q = [(x, a / sum(w)) for x, a in zip(jd, w)]
                    props.append(q)
                    tok.append(rng.choices([x for x, _ in q], [a for _, a in q])[0])
            if case % 10 == 0:  # (a proposal of NaN: its draft is rejected, and the row's word outside it is drawn)
                k = rng.randrange(T - 1)
                props[k] = [(x, math.nan) for x, _ in props[k] if x != rows[k][0][0]] or [(60, math.nan)]
                tok[k + 1] = props[k][-1][0]
            cand, dq = b"".join(map(spec_cycles.pack, rows)), b"".join(spec_cycles.pack(q, end=True) for q in props)
            for blk in (0, 1):
                tg = (ctypes.c_int * T)()
                self.assertEqual(self.L.mkt_rule(blk, smp["top_k"], smp["temp"], smp["top_p"], smp["min_p"], seed, n, T,
                                                 (ctypes.c_int * T)(*tok), cand, dq, tg), 0)
                a = next((i for i in range(T - 1) if tg[i] != tok[i + 1]), T - 1)
                p = [spec_cycles.probs(r, **smp) for r in rows]
                got = (spec_cycles.block_ref if blk else spec_cycles.token_ref)(p, props, tok[1:], seed, n)
                self.assertEqual((a, tg[a]), got, (case, blk))

    def test_a_proposal_that_is_no_distribution_fails_the_cycle(self):
        words = [[(1, 0.6), (2, 0.4)], [(3, 0.5), (4, 0.3), (5, 0.2)]]
        smp = spec_cycles.sampler(1.0, 0, 1.0, 0.0)

        def cycle(props, conf=(0.6, 0.5)):
            d = spec_cycles.draft_ref(words, 11, 100, True)
            prev = dict(props=[spec_cycles.pack(q, end=True) for q in props], n=100, tok=[9] + d, nd=2, drawn=2, conf=conf)
            rows = [[(x, math.log(a)) for x, a in q] for q in words + [[(6, 1.0)]]]
            cur = dict(T=3, n=103, acc=2, tok=[6], rows=[spec_cycles.pack(r) for r in rows])
            return spec_cycles.check(prev, cur, 11, smp)
        self.assertIsNone(cycle(words))
        for bad, say in (([(3, math.nan)] * 3, "3 NaN"), ([(3, 1.2), (4, -0.2)], "1 negative"), ([(3, 0.5), (4, 0.3)], "sum 0.8"), ([], "sum 0")):
            with self.subTest(bad=bad):
                self.assertRegex(cycle([words[0], bad]) or "", "draft 2's proposal: no distribution: .*" + say)
        self.assertRegex(cycle(words, (0.6, 0.0)) or "", "draft 2's proposal: confidence 0")


if __name__ == "__main__":
    unittest.main()
