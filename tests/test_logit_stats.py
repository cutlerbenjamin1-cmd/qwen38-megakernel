"""logit_stats.h (the CLI's --kld / --ref-out, tools/llama_ref): make_rec's top-token ordering and the report's percentiles
are strict weak orderings with NaN in the data (a NaN logit below every number, a NaN statistic above), and give the
results of the plain comparisons on rows without NaN. A small driver built with the C++ compiler on PATH (CI: c++), with
the address and undefined-behaviour sanitizers where the compiler has them.

MK_LOGIT_STATS_DIR: the directory whose logit_stats.h is tested (default: this tree's)."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DRIVER = r"""
#include "logit_stats.h"
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <tuple>

static int fails = 0;
static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}

// the top REF_K ids by (number before NaN, descending value, lower id), sorted by a total key
static std::vector<int> want_top(const std::vector<float> & l) {
    std::vector<std::tuple<int, float, int>> k;
    for (int i = 0; i < (int) l.size(); i++) k.emplace_back(std::isnan(l[i]) ? 1 : 0, std::isnan(l[i]) ? 0.f : -l[i], i);
    std::sort(k.begin(), k.end());
    std::vector<int> v;
    for (int i = 0; i < ls::REF_K; i++) v.push_back(std::get<2>(k[i]));
    return v;
}

// make_rec's ordering with the plain comparisons (rows without NaN)
static std::vector<int> plain_top(const std::vector<float> & l) {
    std::vector<int> idx(l.size());
    std::iota(idx.begin(), idx.end(), 0);
    const float * p = l.data();
    const auto above = [p](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); };
    std::nth_element(idx.begin(), idx.begin() + ls::REF_K, idx.end(), above);
    std::sort(idx.begin(), idx.begin() + ls::REF_K, above);
    idx.resize(ls::REF_K);
    return idx;
}

static std::vector<int> rec_top(const std::vector<float> & l) {
    ls::Rec r;
    ls::make_rec(l.data(), (int) l.size(), 0, r);
    return std::vector<int>(r.id, r.id + ls::REF_K);
}

int main() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    std::mt19937 rng(1234);
    const int nv = 4096;
    bool finite_same = true, finite_want = true;
    for (int t = 0; t < 200; t++) { // (values on a coarse grid: many ties; +-inf, -0 and +0 in some rows)
        std::vector<float> l(nv);
        for (float & x : l) x = (float) (int) (rng() % 64) * 0.25f - 8.f;
        if (t % 3 == 0) l[rng() % nv] = inf, l[rng() % nv] = -inf, l[rng() % nv] = -0.f, l[rng() % nv] = 0.f;
        const std::vector<int> got = rec_top(l);
        finite_same &= got == plain_top(l);
        finite_want &= got == want_top(l);
    }
    check(finite_same, "rows without NaN: make_rec's top ids are the plain comparisons' (200 rows with ties, +-inf, +-0)");
    check(finite_want, "rows without NaN: descending logits, the lower id first on ties");
    bool nan_ok = true, nan_valid = true;
    for (int t = 0; t < 200; t++) { // (NaN spread through the row: 1 to 3,900 of them, also inside the top values)
        std::vector<float> l(nv);
        for (float & x : l) x = (float) (int) (rng() % 64) * 0.25f - 8.f;
        const int nn = t < 100 ? 1 + t * 4 : 3900;
        for (int k = 0; k < nn; k++) l[rng() % nv] = nan;
        const std::vector<int> got = rec_top(l);
        std::set<int> u(got.begin(), got.end());
        nan_valid &= (int) u.size() == ls::REF_K && *u.begin() >= 0 && *u.rbegin() < nv;
        nan_ok &= got == want_top(l);
    }
    check(nan_valid, "rows with NaN: make_rec's ids are distinct and inside the vocabulary");
    check(nan_ok, "rows with NaN: the numbers first in descending order, then the NaN positions by id");
    bool pct_finite = true, pct_nan = true;
    for (int t = 0; t < 200; t++) {
        std::vector<float> v(1000);
        for (float & x : v) x = (float) (rng() % 500) * 0.01f;
        std::vector<float> s = v;
        std::sort(s.begin(), s.end());
        std::vector<float> a = v;
        pct_finite &= ls::pct(a, 0.5) == s[500] && ls::pct(a, 0.99) == s[990];
        for (int k = 0; k < 40; k++) v[rng() % v.size()] = nan; // (NaN statistics: above every number)
        std::vector<float> f;
        for (float x : v)
            if (!std::isnan(x)) f.push_back(x);
        std::sort(f.begin(), f.end());
        a = v;
        const float p50 = ls::pct(a, 0.5);
        a = v;
        const float p99 = ls::pct(a, 0.99);
        const size_t k99 = 990;
        pct_nan &= p50 == f[500] && (k99 < f.size() ? p99 == f[k99] : std::isnan(p99));
        a = v;
        pct_nan &= std::isnan(ls::pct(a, 1.0)); // (the largest: what the report's max takes too)
    }
    check(pct_finite, "pct without NaN: the order statistics of the sorted values");
    check(pct_nan, "pct with NaN: NaN above every number (the largest NaN, the percentiles of the numbers below it)");
    return fails ? 1 : 0;
}
"""


def _compilers():
    names = ("cl", "g++", "clang++") if os.name == "nt" else ("c++", "g++", "clang++")
    return [(n, shutil.which(n)) for n in names if shutil.which(n)]


class LogitStatsOrderTests(unittest.TestCase):
    def test_orderings_with_nan(self):
        found = _compilers()
        if not found:
            self.skipTest("no C++ compiler on PATH (c++ / g++ / clang++; Windows: cl, g++, clang++)")
        inc = Path(os.environ.get("MK_LOGIT_STATS_DIR", str(ROOT)))
        self.assertTrue((inc / "logit_stats.h").is_file(), inc)
        name, exe = found[0]
        with tempfile.TemporaryDirectory(prefix="mk-logit-stats-") as d:
            Path(d, "drv.cpp").write_text(DRIVER, encoding="utf-8")
            prog = Path(d, "drv.exe" if os.name == "nt" else "drv")
            if name == "cl":
                tries = [[exe, "/nologo", "/O1", "/EHsc", "/std:c++17", f"/I{inc}", "drv.cpp", f"/Fe{prog.name}"]]
            else:
                base = [exe, "-O1", "-std=c++17", "-pthread", f"-I{inc}", "drv.cpp", "-o", prog.name]
                if os.name == "nt":  # (MinGW: its runtime linked in, so that the program runs without it on PATH)
                    base.append("-static")
                tries = [base + ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"], base]
            r = None
            for cmd in tries:  # (the sanitizers where the compiler and its runtime have them)
                r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=300)
                if r.returncode == 0:
                    break
            self.assertEqual(r.returncode, 0, f"{' '.join(tries[-1])} failed:\n{r.stdout}{r.stderr}")
            env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
            run = subprocess.run([str(prog)], cwd=d, capture_output=True, text=True, timeout=300, env=env)
            out = run.stdout + run.stderr
            self.assertIn("PASS", out, out)
            self.assertNotIn("FAIL", out, out)
            self.assertEqual(run.returncode, 0, out)


if __name__ == "__main__":
    unittest.main()
