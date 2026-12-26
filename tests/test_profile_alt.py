"""The comparison of MK_PROFILE_ALT's arms without a GPU: engine.cu's alt_print, cut out of the source into a small library (a C++
compiler on PATH), over launches made up here: a clock that drifts by several percent, launches of 3 to 8 rows, noise, and arms
whose difference is known. The differences it prints must be the known ones, within the standard errors it prints."""
import ctypes
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

SRC = (Path(__file__).resolve().parent.parent / "engine.cu").read_text(encoding="utf-8")
PHASES = ("embed", "attn_core", "ffn_down", "lm_head", "mtp_eh", "mtp_lm_head", "mtp_rot", "lm_rot", "lm_sketch")

TU = EXPORT + r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
constexpr int PH_LMHEAD = 3, PH_MTP_LMHEAD = 5, PH_MTP_ROT = 6, PH_LM_ROT = 7, PH_LM_SK = 8, PH_COUNT = 9, MAXD = 8;
static const char * const kPhName[PH_COUNT] = {"embed", "attn_core", "ffn_down", "lm_head", "mtp_eh", "mtp_lm_head", "mtp_rot", "lm_rot", "lm_sketch"};
static FILE * out;
struct MKEngine { struct Impl {
    struct ProfArm { std::string name; };
    std::vector<ProfArm> alt;
    struct ProfLaunch { int T, arm; std::vector<float> ms; };
    std::vector<ProfLaunch> alt_seq;
    void alt_print() const;
}; };
#undef stderr
#define stderr out
@CUT@
EXPORT int mkt_alt(const char * path, int arms, int n, const int * T, const int * arm, const float * ms) {
    MKEngine::Impl I;
    I.alt.push_back({"served"});
    for (int a = 1; a < arms; a++) I.alt.push_back({"arm" + std::to_string(a)});
    for (int i = 0; i < n; i++) I.alt_seq.push_back({T[i], arm[i], std::vector<float>(ms + PH_COUNT * i, ms + PH_COUNT * (i + 1))});
    if (!(out = fopen(path, "w"))) return 1;
    I.alt_print();
    return fclose(out);
}
"""


def cut():
    a = SRC.index("void MKEngine::Impl::alt_print() const {")
    return SRC[a:SRC.index("void MKEngine::Impl::prof_collect(", a)]


class ProfileArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-alt-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cmd = compiler(cls.tmp.name)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(cls.tmp.name, "alt.cpp"), Path(cls.tmp.name, "alt" + (".dll" if os.name == "nt" else ".so"))
        src.write_text(TU.replace("@CUT@", cut()), encoding="utf-8")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.tmp.name, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)

    def table(self, effects, n, drift, seed, noise=0.002):
        """effects[arm][phase]: its relative change, ("ms", x): its time instead; the tables as {rows or 0: {phase: [(difference, standard error) per arm]}}"""
        rng, rng2 = random.Random(seed), random.Random(-1 - seed)  # (the second one: the heads on the sketch)
        base = {"embed": 0.004, "attn_core": 0.3, "ffn_down": 13.0, "lm_head": 1.2, "mtp_eh": 0.15, "mtp_lm_head": 0.5, "mtp_rot": 0.0, "lm_rot": 0.0, "lm_sketch": 0.0}
        T, arm, ms, order = [], [], [], []
        for i in range(n):
            if not order:
                order = rng.sample(range(len(effects)), len(effects))
            a, t = order.pop(), rng.choice((3, 4, 5, 8))
            clock = 1 + drift * math.sin(i / 90) + (drift if i > n // 2 else 0)
            T.append(t)
            arm.append(a)
            for p in PHASES:
                e = effects[a].get(p, 0)
                ms.append((e[1] if isinstance(e, tuple) else base[p] * (1 + e)) * (1 + t / 100) * clock * (1 + (rng if p in PHASES[:5] else rng2).gauss(0, noise)))
        out = Path(self.tmp.name, "out.txt")
        rc = self.L.mkt_alt(str(out).encode(), len(effects), n, (ctypes.c_int * n)(*T), (ctypes.c_int * n)(*arm),
                            (ctypes.c_float * len(ms))(*ms))
        self.assertEqual(rc, 0)
        got, cur = {}, None
        for ln in out.read_text().splitlines():
            if m := re.match(r"\[mk-alt\] (?:T=(\d+)|all rows)", ln):
                cur = got.setdefault(int(m[1] or 0), {})
            elif not ln.startswith("  phase"):
                cur[ln[2:18].strip()] = [(float(a), float(b)) for a, b in re.findall(r"([+-][\d.]+) \+-\s*([\d.]+)", ln[18:])]
        return got

    def test_a_small_difference_is_found_under_a_drifting_clock(self):
        effects = ({}, {"ffn_down": 0.001}, {"attn_core": -0.02})
        got = self.table(effects, 6000, 0.04, 1)
        self.assertEqual(sorted(got), [0, 3, 4, 5, 8])
        for arm, phase, want in ((1, "ffn_down", 0.1), (2, "attn_core", -2.0), (1, "attn_core", 0.0), (2, "ffn_down", 0.0)):
            d, se = got[0][phase][arm - 1]
            self.assertLess(se, 0.02)
            self.assertLess(abs(d - want), 4 * se, (arm, phase, d, se))
        d, se = got[5]["ffn_down"][0]  # (13.65 ms at 5 rows: 0.1% are 13.7 us)
        self.assertLess(abs(d - 13.7), 4 * se)
        self.assertLess(se, 5)

    def test_a_head_on_the_sketch_compares_by_all_its_phases(self):
        sk = {"lm_head": ("ms", 0.05), "lm_rot": ("ms", 0.01), "lm_sketch": ("ms", 0.24), "mtp_lm_head": ("ms", 0.15), "mtp_rot": ("ms", 0.05)}
        got = self.table(({}, sk), 3000, 0.04, 2)
        for phase, want in (("main pass", -0.9 / 14.504), ("lm_head", -0.75), ("mtp_lm_head", -0.6)):
            d, _ = got[5][phase][0]
            whole = {"main pass": 14.504, "lm_head": 1.2, "mtp_lm_head": 0.5}[phase]
            self.assertLess(abs(d / (1e3 * whole * 1.05) - want), 0.004 + 0.05 * abs(want), (phase, d))

    def test_differences_below_the_noise_of_a_launch_are_not_shrunk(self):
        # (a launch in its own window is its own median now and then: such zeros would shrink 0.10% to 0.06%)
        for want in (0.05, 0.10, -0.45, -2.0):
            got = [self.table(({}, {"ffn_down": want / 100}), 1000, 0.04, seed)[0]["ffn_down"][0][0] for seed in range(16)]
            mean = sum(got) / len(got)
            err = math.sqrt(sum((x - mean) ** 2 for x in got) / (len(got) - 1) / len(got))
            self.assertLess(abs(mean - want), 3.5 * err, (want, mean, err))
            self.assertLess(err, 0.01)

    def test_the_printed_error_covers_equal_arms(self):
        far = total = 0
        for seed in range(30):
            for phase, arms in self.table(({}, {}, {}), 400, 0.04, seed)[0].items():
                for d, se in arms:
                    far += abs(d) > 2 * se
                    total += 1
        self.assertLess(far / total, 0.10)  # (5% of normal errors lie beyond two of them)

    def test_too_few_launches_print_no_difference(self):
        self.assertEqual(self.table(({}, {}), 10, 0.0, 3), {})


if __name__ == "__main__":
    unittest.main()
