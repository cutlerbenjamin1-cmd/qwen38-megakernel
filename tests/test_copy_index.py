"""Lookup (copy) drafts without a GPU: copy_index.h's rules on tests/copy_ref.py, its pure-Python replica (test vectors,
brute force, the index's independence of how the sequence was cut and grown), then the header itself, built alone as a
small library with the first C++17 compiler on PATH (tests/cxx_probe.py; none: a skip), against the replica on random
sequences, cuts, image spans, backoff steps and oracle files.

MK_COPY_INDEX_DIR: the directory whose copy_index.h is tested (default: this tree's)."""
import ctypes
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy_ref as R  # noqa: E402
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def built(seq, spans=(), g=4, cap=1024):
    x = R.CopyIndex()
    x.sync(seq, list(spans), g, cap)
    return x


def state(x):
    return x.g, x.mask, list(x.tok), list(x.prev), list(x.head), x.lvl


class CopyRefTests(unittest.TestCase):
    def test_the_newest_earlier_occurrence_is_copied_and_runs_on_into_the_sequences_end(self) -> None:
        a = [10, 11, 12, 13]
        seq = [1] + a + [20, 21] + [2] + a + [30, 31, 32] + [3] + a  # (a occurs at 1-4, 8-11 and at the end)
        x = built(seq)
        self.assertEqual(x.find(4), 11)  # (the newest: 8-11, not 1-4)
        k, cont, d = x.plan(4, 7)
        self.assertEqual((k, d), (7, [30, 31, 32, 3] + a[:3]))  # (past the sequence's end: the drafts themselves)
        self.assertTrue(cont)
        self.assertEqual(x.find(5), -1)  # ([3] + a never occurred before)

    def test_a_longer_required_match_walks_to_an_older_occurrence(self) -> None:
        seq = [5, 6, 7, 8, 9, 40, 41] + [1, 6, 7, 8, 9, 50, 51] + [5, 6, 7, 8, 9]
        x = built(seq)
        self.assertEqual(x.find(4), 11)  # (6 7 8 9 at 8-11, followed by 50)
        self.assertEqual(x.find(5), 4)  # (5 6 7 8 9 only at 0-4, followed by 40)
        self.assertEqual(x.plan(5, 3)[2], [40, 41, 1])
        self.assertEqual(x.find(3), -1)  # (shorter than the gram the index holds)

    def test_a_match_overlapping_its_own_suffix_repeats_with_its_period(self) -> None:
        x = built([7] * 6)
        self.assertEqual(x.find(4), 4)
        self.assertEqual(x.plan(4, 15)[:2], (15, True))
        self.assertEqual(x.plan(4, 15)[2], [7] * 15)
        x = built([0] + [1, 2, 3] * 3)  # (period 3: 3 1 2 3 last at 3-6)
        self.assertEqual(x.find(4), 6)
        self.assertEqual(x.plan(4, 7)[2], [1, 2, 3, 1, 2, 3, 1])

    def test_image_rows_end_a_match_and_its_drafts(self) -> None:
        seq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]
        self.assertEqual(built(seq).plan(4, 7)[2], [5, 6, 7, 8, 9, 1, 2])
        x = built(seq, [(6, 2)])  # (positions 6-7 hold image rows)
        k, cont, d = x.plan(4, 7)
        self.assertEqual((k, cont, d), (2, False, [5, 6]))
        x = built(seq, [(1, 1)])  # (inside the earlier occurrence: no gram there)
        self.assertEqual(x.find(4), -1)
        x = built(seq, [(10, 1)])  # (inside the sequence's own last tokens)
        self.assertEqual(x.find(4), -1)
        x = built(seq + [7] * 9, [(14, 2)])  # (an image row among the last L tokens: no match at L, one at a shorter L)
        self.assertGreaterEqual(x.find(4), 0)
        self.assertEqual(x.find(8), -1)

    def test_cont_says_whether_the_source_fills_another_cycle(self) -> None:
        seq = list(range(100, 140)) + [0] + list(range(100, 104))  # (the source runs on for 36 tokens, then the suffix)
        x = built(seq)
        self.assertEqual(x.plan(4, 15)[:2], (15, True))
        x = built(seq, [(30, 2)])  # (image rows 26 tokens after the match: 15 drafts, but not 15 more)
        self.assertEqual(x.plan(4, 15)[:2], (15, False))
        x = built(seq, [(10, 2)])  # (6 tokens after it: 6 drafts)
        self.assertEqual(x.plan(4, 15)[:2], (6, False))

    def test_brute_force_agrees_on_random_sequences(self) -> None:
        rng = random.Random(1)
        for trial in range(400):
            V, n, g = rng.choice((2, 3, 4)), rng.randint(1, 160), rng.choice((4, 5, 6))
            seq = [rng.randrange(V) for _ in range(n)]
            spans = []
            if rng.random() < 0.3 and n > 10:
                p = rng.randrange(n - 5)
                spans = [(p, rng.randint(1, 4))]
            x = built(seq, spans, g)
            tok = [-1 if any(a <= p < a + r for a, r in spans) else t for p, t in enumerate(seq)]
            for L in (g, g + 1, 2 * g, 3 * g):
                self.assertEqual(x.find(L), R.brute_find(tok, L), (trial, L))

    def test_the_index_depends_on_the_tokens_only(self) -> None:
        """grown, cut and grown again with other tokens (truncate, rewind), it equals the index built from scratch: a cut
        keeps the image spans that start before it (spans_cut), a span the cut ends inside included"""
        rng = random.Random(2)
        for trial in range(150):
            g, V = rng.choice((4, 6, 12)), rng.choice((2, 3, 50))
            x, seq, spans = R.CopyIndex(), [], []
            x.lvl = 3
            for _ in range(rng.randint(1, 12)):
                if seq and rng.random() < 0.4:
                    n = rng.randint(0, len(seq))
                    del seq[n:]
                    spans = [s for s in spans if s[0] < n]
                    x.cut(n)
                else:
                    if rng.random() < 0.2 and (not spans or spans[-1][0] + spans[-1][1] <= len(seq)):
                        spans.append((len(seq) + rng.randint(0, 3), rng.randint(1, 3)))
                    seq += [rng.randrange(V) for _ in range(rng.randint(1, 40))]
                    x.sync(seq, spans, g, 1024)
            x.sync(seq, spans, g, 1024)
            self.assertEqual(state(x)[:5], state(built(seq, spans, g))[:5], trial)
            self.assertEqual(x.lvl, 3)  # (a cut keeps the backoff)
        x.clear()
        self.assertEqual((x.size(), x.g, x.lvl), (0, 0, 0))
        x.sync(seq, spans, g, 1024)
        self.assertEqual(state(x), state(built(seq, spans, g)))

    def test_a_sequence_replaced_without_a_cut_is_rebuilt(self) -> None:
        x = built([1, 2, 3, 4, 5, 6, 7, 8])
        x.sync([1, 2, 3, 4, 5, 6, 7, 9, 1, 2], [], 4, 1024)  # (a missed invalidation: the last indexed token differs)
        self.assertEqual(state(x), state(built([1, 2, 3, 4, 5, 6, 7, 9, 1, 2])))
        x.sync([1, 2], [], 4, 1024)  # (shorter)
        self.assertEqual(state(x), state(built([1, 2])))
        x.sync([1, 2, 3, 4, 5], [], 6, 1024)  # (another gram length)
        self.assertEqual(state(x), state(built([1, 2, 3, 4, 5], g=6)))

    def test_the_table_is_sized_from_the_capacity(self) -> None:
        self.assertEqual(len(built([1], cap=10).head), 1024)
        self.assertEqual(len(built([1], cap=262144).head), 262144)
        self.assertEqual(len(built([1], cap=262145).head), 524288)

    def test_the_probe_cap_bounds_a_lookup(self) -> None:
        """a gram repeated more often than MAX_PROBES, never followed by the longer required match: the walk stops"""
        base = [1, 2, 3, 4]
        old = [9] + base  # (the only occurrence of 9 1 2 3 4, oldest)
        seq = old + [7] + sum(([5] + base + [6] for _ in range(R.MAX_PROBES + 10)), []) + [9] + base
        x = built(seq)
        self.assertEqual(R.brute_find(seq, 5), 4)
        self.assertEqual(x.find(5), -1)  # (older than MAX_PROBES entries)
        seq = old + [7] + sum(([5] + base + [6] for _ in range(R.MAX_PROBES - 10)), []) + [9] + base
        self.assertEqual(built(seq).find(5), 4)

    def test_the_backoff_ladder(self) -> None:
        x = R.CopyIndex()
        steps = []
        for _ in range(4):  # (three misses take 12 to 24 to 36, the fourth stays at cmax)
            steps.append(x.need(12, 36))
            x.backoff(15, 2, 12, 4, 36)
        steps.append(x.need(12, 36))
        self.assertEqual(steps, [12, 24, 36, 36, 36])
        x.backoff(15, 8, 12, 4, 36)  # (between cmiss and all: no change)
        self.assertEqual(x.need(12, 36), 36)
        x.backoff(7, 7, 12, 4, 36)  # (all accepted: a level down)
        self.assertEqual(x.need(12, 36), 24)
        x.backoff(2, 2, 12, 4, 36)  # (all of a short source accepted counts as all, not as a miss)
        x.backoff(2, 2, 12, 4, 36)
        self.assertEqual((x.need(12, 36), x.lvl), (12, 0))
        x.backoff(15, 0, 4, 4, 36)
        x.backoff(15, 0, 4, 4, 36)
        x.backoff(15, 0, 4, 4, 36)
        self.assertEqual([x.need(4, 36), x.need(4, 20), x.need(12, 12), x.need(12, 8)], [32, 20, 12, 12])
        x.backoff(15, 3, 4, 0, 36)  # (cmiss 0: never a miss)
        self.assertEqual(x.need(4, 36), 32)

    def test_a_reused_prefix_proposes_what_a_fresh_prompt_does(self) -> None:
        # a reply that missed twice raised the level; back at the prompt's checkpoint the next prompt's drafts are those of
        # the same prompt sent fresh only from level 0, which MKEngine::prefill sets once its prompt is fed
        prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        warm = built(prompt + [9, 1, 2, 3, 4, 5])
        warm.backoff(7, 0, 4, 4, 36)
        warm.backoff(7, 1, 4, 4, 36)
        warm.cut(len(prompt))
        turn = prompt + [20, 21, 1, 2, 3, 4]
        warm.sync(turn, [], 4, 1024)
        fresh = built(turn)
        self.assertEqual(fresh.plan(fresh.need(4, 36), 3), (3, True, [5, 6, 7]))
        self.assertEqual(warm.plan(warm.need(4, 36), 3), (0, False, []))  # (a match of 16 tokens asked for)
        warm.lvl = 0
        self.assertEqual(state(warm), state(fresh))
        src = (ROOT / "engine.cu").read_text(encoding="utf-8")
        i = src.index("\nint MKEngine::prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact,\n")
        body = src[i:src.index("\n}\n", i)]
        fed, lvl, end = (body.find(s) for s in ("p_->launch(MODE_PREFILL,", "\n    p_->cix.lvl = 0;", "\n    seq.push_back(c.out[0]);"))
        self.assertTrue(0 < fed < lvl < end, "MKEngine::prefill does not reset the lookup backoff after its last launch")
        self.assertEqual(len(re.findall(r"\blvl\s*=[^=]", src)), 1)

    def test_the_oracle_follows_the_sequence_it_is_a_prefix_of(self) -> None:
        seqs = R.oracle_load("1 2 3 4 5 6 7 8 9\n1 2 3 7 7 7\r\n\n4,4,4,4,4,4,4,4,4,4,4,4\n", 100)
        self.assertEqual(seqs, [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 7, 7, 7], [4] * 12])
        x = R.CopyIndex()
        self.assertEqual(x.oracle(seqs, [1, 2, 3], 4), (4, False, [4, 5, 6, 7]))  # (2 left after 4: not 4 more)
        self.assertEqual((x.orc, x.orc_ok), (0, 3))
        self.assertEqual(x.oracle(seqs, [1, 2, 3, 7], 4), (2, False, [7, 7]))  # (the second one now)
        self.assertEqual(x.oracle(seqs, [4, 4], 3), (3, True, [4, 4, 4]))
        self.assertEqual(x.oracle(seqs, [4] * 12, 3), (0, False, []))  # (nothing after it)
        self.assertEqual((x.orc, x.orc_ok), (-1, 0))
        x.oracle(seqs, [1, 2, 3, 4], 4)
        x.cut(2)
        self.assertEqual(x.orc_ok, 2)
        self.assertEqual(x.oracle(seqs, [1, 2, 3, 7, 7], 4), (1, False, [7]))
        for bad in ("1 2 x", "1 248320", "1234567890", "\n \n", ""):
            with self.assertRaises(ValueError, msg=repr(bad)):
                R.oracle_load(bad, 248320)


DRIVER = EXPORT + r"""
#include "copy_index.h"
#include <cstdio>
#include <cstring>

struct Span { // (Impl::Span's members sync reads)
    int pos, rows;
    int n() const { return rows; }
};
static CopyIndex X;
static std::vector<std::vector<int>> O;

EXPORT void mkt_reset() { X = CopyIndex(); }
EXPORT void mkt_clear() { X.clear(); }
EXPORT void mkt_cut(int len) { X.cut(len); }
EXPORT void mkt_sync(const int * seq, int n, const int * sp, int ns, int g, int cap) {
    std::vector<Span> v;
    for (int i = 0; i < ns; i++) v.push_back({sp[2 * i], sp[2 * i + 1]});
    X.sync(std::vector<int>(seq, seq + n), v, g, cap);
}
EXPORT int mkt_find(int L) { return X.find(L); }
EXPORT int mkt_plan(int L, int kmax, int * d, int * cont) {
    const CopyPlan p = X.plan(L, kmax, d);
    *cont = p.cont;
    return p.k;
}
EXPORT int mkt_need(int cmin, int cmax) { return X.need(cmin, cmax); }
EXPORT void mkt_backoff(int k, int a, int cmin, int cmiss, int cmax) { X.backoff(k, a, cmin, cmiss, cmax); }
// g, mask, size, buckets, lvl, orc, orc_ok; then the arrays when the buffers are given
EXPORT void mkt_state(int * hdr, int * tok, int * prev, int * head) {
    const int h[7] = {X.g, (int) X.mask, X.size(), (int) X.head.size(), X.lvl, X.orc, X.orc_ok};
    memcpy(hdr, h, sizeof h);
    if (tok) std::copy(X.tok.begin(), X.tok.end(), tok);
    if (prev) std::copy(X.prev.begin(), X.prev.end(), prev);
    if (head) std::copy(X.head.begin(), X.head.end(), head);
}
EXPORT int mkt_oracle_load(const char * path, int vocab, char * err, int cap) {
    try {
        O = copy_oracle_load(path, vocab);
        return (int) O.size();
    } catch (const std::exception & e) {
        snprintf(err, (size_t) cap, "%s", e.what());
        return -1;
    }
}
EXPORT int mkt_oracle(const int * seq, int n, int kmax, int * d, int * cont) {
    const CopyPlan p = X.oracle(O, std::vector<int>(seq, seq + n), kmax, d);
    *cont = p.cont;
    return p.k;
}
"""


class CopyIndexCxxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        inc = Path(os.environ.get("MK_COPY_INDEX_DIR", str(ROOT)))
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-copy-index-")
        cls.addClassCleanup(cls.tmp.cleanup)
        d = cls.tmp.name
        if not (inc / "copy_index.h").is_file():
            raise AssertionError(f"no copy_index.h in {inc}")
        cmd = compiler(d)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(d, "copyidx.cpp"), Path(d, "copyidx.dll" if os.name == "nt" else "copyidx.so")
        src.write_text(DRIVER, encoding="utf-8")
        line = cmd(src.name, lib.name)
        line = line[:1] + [("/I" if line[0].lower().endswith("cl.exe") else "-I") + str(inc)] + line[1:]
        r = subprocess.run(line, cwd=d, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(f"{' '.join(line)} failed:\n{r.stdout}{r.stderr}")
        L = cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, L)
        ip, i32 = ctypes.POINTER(ctypes.c_int), ctypes.c_int
        L.mkt_cut.argtypes = [i32]
        L.mkt_sync.argtypes = [ip, i32, ip, i32, i32, i32]
        L.mkt_find.argtypes = [i32]
        L.mkt_plan.argtypes = [i32, i32, ip, ip]
        L.mkt_need.argtypes = [i32, i32]
        L.mkt_backoff.argtypes = [i32, i32, i32, i32, i32]
        L.mkt_state.argtypes = [ip, ip, ip, ip]
        L.mkt_oracle_load.argtypes = [ctypes.c_char_p, i32, ctypes.c_char_p, i32]
        L.mkt_oracle.argtypes = [ip, i32, i32, ip, ip]

    @staticmethod
    def arr(v):
        return (ctypes.c_int * max(len(v), 1))(*v)

    def sync(self, seq, spans, g, cap):
        sp = [x for s in spans for x in s]
        self.L.mkt_sync(self.arr(seq), len(seq), self.arr(sp), len(spans), g, cap)

    def plan(self, L, kmax):
        d, cont = (ctypes.c_int * 64)(), ctypes.c_int()
        k = self.L.mkt_plan(L, kmax, d, ctypes.byref(cont))
        return k, bool(cont.value), list(d[:k])

    def state(self):
        hdr = (ctypes.c_int * 7)()
        self.L.mkt_state(hdr, None, None, None)
        n, nb = hdr[2], hdr[3]
        tok, prev, head = (ctypes.c_int * max(n, 1))(), (ctypes.c_int * max(n, 1))(), (ctypes.c_int * max(nb, 1))()
        self.L.mkt_state(hdr, tok, prev, head)
        return hdr[0], hdr[1], list(tok[:n]), list(prev[:n]), list(head[:nb]), hdr[4]

    def test_the_header_is_the_replica(self) -> None:
        rng = random.Random(5)
        for trial in range(120):
            g, V, cap = rng.choice((4, 6, 12)), rng.choice((2, 3, 7, 248320)), rng.choice((100, 1024, 5000))
            x, seq, spans = R.CopyIndex(), [], []
            self.L.mkt_reset()  # (a fresh index, as x: clear keeps the table, which the next sync rebuilds)
            for step in range(rng.randint(1, 25)):
                r = rng.random()
                if seq and r < 0.25:
                    n = rng.randint(0, len(seq))
                    del seq[n:]
                    spans = [s for s in spans if s[0] < n]
                    x.cut(n)
                    self.L.mkt_cut(n)
                elif r < 0.3:
                    x.clear()
                    self.L.mkt_clear()
                else:
                    if rng.random() < 0.2 and (not spans or spans[-1][0] + spans[-1][1] <= len(seq)):
                        spans.append((len(seq) + rng.randint(0, 3), rng.randint(1, 3)))
                    seq += [rng.randrange(V) for _ in range(rng.randint(1, 30))]
                    gw = g if rng.random() < 0.9 else rng.choice((4, 5))
                    x.sync(seq, spans, gw, cap)
                    self.sync(seq, spans, gw, cap)
                    for _ in range(3):
                        cmin, cmax, cmiss = x.g, rng.choice((x.g, 24, 36, 256)), rng.randint(0, 5)
                        L, kmax = x.need(cmin, cmax), rng.choice((0, 4, 7, 15))
                        self.assertEqual(self.L.mkt_need(cmin, cmax), L)
                        want = x.plan(L, kmax)
                        self.assertEqual(self.plan(L, kmax), want, (trial, step))
                        self.assertEqual(self.L.mkt_find(L), x.find(L))
                        k, a = want[0], rng.randint(0, max(want[0], 1))
                        x.backoff(k, a, cmin, cmiss, cmax)
                        self.L.mkt_backoff(k, a, cmin, cmiss, cmax)
                self.assertEqual(self.state(), (x.g, x.mask, x.tok, x.prev, x.head, x.lvl), (trial, step))

    def test_the_probe_cap_is_the_replicas(self) -> None:
        base = [1, 2, 3, 4]
        for reps in (R.MAX_PROBES - 1, R.MAX_PROBES, R.MAX_PROBES + 1):
            seq = [9] + base + [7] + sum(([5] + base + [6] for _ in range(reps)), []) + [9] + base
            self.L.mkt_clear()
            self.sync(seq, [], 4, 1024)
            self.assertEqual(self.L.mkt_find(5), built(seq).find(5), reps)

    def test_the_oracle_file(self) -> None:
        err = ctypes.create_string_buffer(512)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "oracle.txt")
            p.write_bytes(b"1 2 3 4 5 6 7 8 9\n1 2 3 7 7 7\r\n\n4,4,4,4,4,4,4,4,4,4,4,4\n")
            self.assertEqual(self.L.mkt_oracle_load(str(p).encode(), 100, err, len(err)), 3)
            seqs = R.oracle_load(p.read_text(encoding="utf-8"), 100)
            x = R.CopyIndex()
            self.L.mkt_clear()
            for seq, kmax in (([1, 2, 3], 4), ([1, 2, 3, 7], 4), ([4, 4], 3), ([4] * 12, 3), ([1, 2, 3, 4], 15), ([9], 4)):
                d_, cont = (ctypes.c_int * 64)(), ctypes.c_int()
                k = self.L.mkt_oracle(self.arr(seq), len(seq), kmax, d_, ctypes.byref(cont))
                self.assertEqual((k, bool(cont.value), list(d_[:k])), x.oracle(seqs, seq, kmax), seq)
            for bad, what in ((b"1 2 x", "found byte 120"), (b"1 248320", "token id 248320 out of range"),
                              (b"1234567890", "token id 1234567890 out of range"), (b"\n \n", "no token sequence")):
                p.write_bytes(bad)
                self.assertEqual(self.L.mkt_oracle_load(str(p).encode(), 248320, err, len(err)), -1, bad)
                self.assertIn(what, err.value.decode(), bad)
            self.assertEqual(self.L.mkt_oracle_load(str(Path(d, "missing")).encode(), 100, err, len(err)), -1)
            self.assertIn("MK_COPY_ORACLE: cannot open", err.value.decode())


if __name__ == "__main__":
    unittest.main()
