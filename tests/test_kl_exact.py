"""scripts/kl_exact.py without a GPU: a stand-in for qwen38_mk, built here on logit_stats.h itself, scores a small made-up
vocabulary with noise that depends on the path and the cache, so the reference files, the reports and the KL of each row
are the real format and the real code; the replies are written by the test."""
import contextlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cxx_probe  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NV = 300

# --kld IN --ref-out OUT --score-path P: a row's logits are the same on every path but for noise: none by prefill on fp16,
# FAKE_NOISE (1) times 0.05 by decode, 0.01 more on q8, 0.02 on a cache with a window. FAKE_LIE: a report of ten times the KL
CLI = r'''
#include "logit_stats.h"
#include <cstdlib>
#include <map>
#include <random>
int main(int argc, char ** argv) {
    std::map<std::string, std::string> o;
    for (int i = 1; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1];
    const char *win = getenv("MK_KV_WIN"), *noise = getenv("FAKE_NOISE");
    const bool low = win && *win;
    const double eps = (o["--score-path"] == "mixed" ? 0.05 * (noise ? atof(noise) : 1.0) : 0.0) + (low ? 0.02 : o["--kv"] == "q8" ? 0.01 : 0.0);
    if (low && !getenv("FAKE_NO_WINDOW")) fprintf(stderr, "[mk] KV recent window: the last 1409..2048 positions\n");
    ls::Session ses(o["--kld"], o["--ref-out"], {}, 300);
    for (int s = 0; s < (int) ses.seqs().size(); s++) {
        const int n = (int) ses.seqs()[s].tok.size();
        std::vector<float> l((size_t) n * 300);
        for (int i = 0; i < n; i++) {
            std::mt19937 base(1000 * s + i), other(7 + 1000 * s + i);
            for (int k = 0; k < 300; k++) {
                const double b = base() % 1000 * 0.012, e = (other() % 2000 * 0.001 - 1.0) * eps;
                l[(size_t) i * 300 + k] = (float) (b + e);
            }
        }
        ses.rows(s, 0, n, l.data());
    }
    if (getenv("FAKE_LIE")) { printf("KL(ref || this)    mean 0.5  median 0\n"); return 0; }
    ses.report([](int id) { return std::to_string(id); });
    return 0;
}
'''


def load():
    with mock.patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
        spec = importlib.util.spec_from_file_location("kl_exact_under_test", ROOT / "scripts" / "kl_exact.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    return m


class KlExactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        d = cls.dir = cls.tmp.name
        cxx = cxx_probe.compiler(d)
        if cxx is None:
            raise unittest.SkipTest(cxx_probe.NO_CXX)
        stats = (ROOT / "logit_stats.h").read_text(encoding="utf-8")
        if os.name == "nt" and "/nologo" not in cxx("cli.cpp", "cli.exe"):
            # (MinGW frees a thread's thread_local storage before it runs the destructors in it: the heap is corrupt)
            stats, n = re.subn(r"\bstatic thread_local (std::vector<int> idx;)", r"\1", stats)
            assert n == 1
        Path(d, "logit_stats.h").write_text(stats, encoding="utf-8")
        Path(d, "cli.cpp").write_text(CLI, encoding="utf-8")
        cls.bin = os.path.join(d, "cli.exe" if os.name == "nt" else "cli")
        r = subprocess.run(cxx("cli.cpp", cls.bin, shared=False), cwd=d, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.model = os.path.join(d, "model.gguf")
        Path(cls.model).write_bytes(b"GGUF")
        cls.m = load()

    def run_script(self, out, *args, **env):
        """(what it returned or why it ended, its output) with the engine's part, the replies, written here"""
        real = subprocess.run

        def run(cmd, **kw):
            if "--seqs" not in cmd:
                return real(cmd, **kw)
            seqs = [{"name": t[0], "prompt": [(7 * k + i) % NV for i in range(20 + k)], "reply": [(3 * k + 5 * i) % NV for i in range(70)]}
                    for k, t in enumerate(self.m.TEXTS)]
            with open(cmd[cmd.index("--seqs") + 1], "w", encoding="utf-8") as f:
                json.dump({"n_vocab": NV, "seqs": seqs}, f)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        argv = ["kl_exact.py", "-m", self.model, "--bin", self.bin, "--lib", self.bin, "--out", os.path.join(self.dir, out), *args]
        text = io.StringIO()
        with (mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, env), mock.patch.object(self.m.subprocess, "run", run),
              contextlib.redirect_stdout(text), contextlib.redirect_stderr(text)):
            try:
                rc = self.m.main()
            except SystemExit as e:
                rc = e.code
        return rc, text.getvalue()

    def result(self, out):
        with open(os.path.join(self.dir, out, "kl.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_each_path_is_scored_on_every_reply_row_against_prefill_on_fp16(self) -> None:
        rc, out = self.run_script("a")
        self.assertEqual(rc, 0, out)
        r = self.result("a")
        self.assertEqual(list(r["kl"]), ["decode:q8", "decode:D", "decode:F", "prefill:q8", "prefill:D", "prefill:F"])
        self.assertEqual(r["reference"], "prefill:f16")
        self.assertEqual([len(s) for s in r["kl"]["decode:q8"]], [70] * len(self.m.TEXTS))
        mean = {k: self.m.mean(v) for k, v in r["kl"].items()}
        self.assertEqual(mean["decode:D"], mean["decode:F"])
        self.assertTrue(0 < mean["prefill:q8"] < mean["prefill:F"] < mean["decode:q8"] < mean["decode:F"], mean)
        self.assertIn("| path | short prompts, 420 rows | behind 4k to 38k tokens, 280 rows | top token agrees |", out)

    def test_a_rows_kl_is_the_engines_own_over_the_full_vocabulary(self) -> None:
        # (300 tokens, lists of 256: the 44 least likely ones are the bucket; a list missing one of the reference's bounds it)
        rec = lambda ids, lps, tail: (-1.0, tail, *ids, *lps)  # noqa: E731
        z = sum(math.exp(-0.05 * i) for i in range(NV))
        p = [math.exp(-0.05 * i) / z for i in range(NV)]
        q = [math.exp(-0.05 * (i ^ 1)) / z for i in range(NV)]  # (neighbours swapped)
        order = sorted(range(NV), key=lambda i: -q[i])[:256]
        a = rec(range(256), [math.log(x) for x in p[:256]], 1 - sum(p[:256]))
        b = rec(order, [math.log(q[i]) for i in order], 1 - sum(q[i] for i in order))
        want = sum(x * math.log(x / y) for x, y in zip(p[:256], q)) + sum(p[256:]) * math.log(sum(p[256:]) / sum(q[256:]))
        self.assertAlmostEqual(self.m.row_kl(a, b), want, 9)
        self.assertAlmostEqual(self.m.row_kl(a, a), 0.0, 12)

    def test_two_builds_are_compared_row_by_row_on_one_text(self) -> None:
        self.assertEqual(self.run_script("old", "--runs", "decode:q8")[0], 0)
        old = os.path.join(self.dir, "old")
        rc, out = self.run_script("same", "--runs", "decode:q8,decode:F", "--ref", old)
        self.assertEqual(rc, 0, out)
        same = out[out.index("against "):]
        self.assertEqual(same.count("+0.000000 [+0.000000, +0.000000]"), 4, out)  # (the reference path itself, and decode)
        self.assertIn("| decode:F | not in it |", same)
        rc, out = self.run_script("worse", "--runs", "decode:q8", "--ref", old, FAKE_NOISE="1.2")
        self.assertEqual(rc, 0, out)
        line = next(ln for ln in out[out.index("against "):].splitlines() if ln.startswith("| decode:q8"))
        self.assertNotIn("-", line.replace("| decode:q8 |", ""), line)  # (both intervals above 0)

    def test_what_makes_a_run_worthless_ends_it(self) -> None:
        rc, out = self.run_script("lie", FAKE_LIE="1")
        self.assertRegex(str(rc), r"FAIL decode:q8: mean KL \S+ from its records, 0\.5 in its report")
        rc, out = self.run_script("nowin", "--runs", "decode:F", FAKE_NO_WINDOW="1")
        self.assertIn("FAIL decode:F: exit 0, and no KV window in its log", str(rc))
        self.assertEqual(self.run_script("bad", "--runs", "mixed:q8")[0], 2)

    def test_a_reference_run_without_a_reference_is_refused(self) -> None:
        os.makedirs(os.path.join(self.dir, "nothing"), exist_ok=True)
        rc, out = self.run_script("orphan", "--ref", os.path.join(self.dir, "nothing"))
        self.assertEqual(rc, 2, out)
        self.assertIn("no exact.ref there", out)

    def test_the_configuration_row_names_every_option(self) -> None:
        row = next(ln for ln in (ROOT / "docs" / "CONFIGURATION.md").read_text(encoding="utf-8").splitlines() if ln.startswith("| `scripts/kl_exact.py`"))
        opts = re.findall(r'add_argument\("(-\w|--[\w-]+)"(?!.*SUPPRESS)', (ROOT / "scripts" / "kl_exact.py").read_text(encoding="utf-8"))
        self.assertGreater(len(opts), 7)
        self.assertEqual([o for o in opts if f"`{o} " not in row], [])

    def test_the_texts_come_from_the_repository_and_fit_their_groups(self) -> None:
        names = [t[0] for t in self.m.TEXTS]
        self.assertEqual(len(names), len(set(names)))
        for _, member in self.m.GROUPS:
            self.assertGreaterEqual(sum(map(member, self.m.TEXTS)), 4)
        text = self.m.user_text(11000, "What?")
        self.assertTrue(text.endswith("\n\nWhat?") and 10000 < len(text) <= 11007)


if __name__ == "__main__":
    unittest.main()
