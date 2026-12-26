"""The loud residual channel that decode keeps out of its int8 rounding (loader.cu: loud_channel, LayerW::dattn / dpost / hmix / hffn),
without a GPU: the rule that names the channel from the file's norms, cut out of the source, on made-up norms; and the split's arithmetic
against the plain rounding on a row with one loud channel. Every writer of decode's activations has to take the split's norms and every reader
in the wv layout has to add the column."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOADER = (ROOT / "loader.cu").read_text(encoding="utf-8")
KERNEL, WV = (re.sub(r"//.*", "", (ROOT / f).read_text(encoding="utf-8")) for f in ("qwen38_mk.cu", "wv.cuh"))
D, NL = 512, 8

TU = EXPORT + r"""
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
constexpr int D = @D@, NL = @NL@;
struct Tensor { const float * data; };
namespace mkload { static size_t f32_count(const Tensor &, const std::string &, size_t n) { return n; } }
static std::vector<Tensor> T;
static std::string blk(int i, const char *) { return std::to_string(i); }
struct MKEngine { struct Impl {
    const Tensor & tget(const std::string & n) { return T[(size_t) std::stoi(n)]; }
    int loud_channel();
}; };
@RULE@
EXPORT int probe(const float * v) {
    T.clear();
    for (int i = 0; i < NL; i++) T.push_back({v + i * D});
    return MKEngine::Impl{}.loud_channel();
}
""".replace("@D@", str(D)).replace("@NL@", str(NL))


def fn(text, head):
    i = text.index(head)
    return text[i:text.index("\n}\n", i) + 3]


class Channel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rule = LOADER[LOADER.index("constexpr double LOUD_MIN"):]
        rule = rule[:rule.index("\n}\n") + 3]
        cls.dir = tempfile.TemporaryDirectory()
        cxx = compiler(cls.dir.name)
        if not cxx:
            cls.dir.cleanup()
            raise unittest.SkipTest(NO_CXX)
        out = "loud" + (".dll" if os.name == "nt" else ".so")
        Path(cls.dir.name, "loud.cpp").write_text(TU.replace("@RULE@", rule), encoding="utf-8")
        r = subprocess.run(cxx("loud.cpp", out), cwd=cls.dir.name, capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.lib = ctypes.CDLL(str(Path(cls.dir.name, out)))

    @classmethod
    def tearDownClass(cls):
        unload(cls.lib)
        cls.dir.cleanup()

    def norms(self, seed, low):
        rng = random.Random(seed)
        v = [[(1 + i) * rng.uniform(.6, 1.4) * rng.choice((-1, 1)) for _ in range(D)] for i in range(NL)]
        for c, f in low.items():
            for i in range(NL):
                v[i][c] = (1 + i) * f * rng.uniform(.9, 1.1)
        return (ctypes.c_float * (NL * D))(*[x for r in v for x in r])

    def test_the_lowest_norm_weight_names_the_channel(self):
        for seed in range(20):
            c = random.Random(seed).randrange(D)
            self.assertEqual(self.lib.probe(self.norms(seed, {c: 1 / 7.7, (c + 5) % D: 1 / 2.4})), c)

    def test_a_file_without_a_loud_channel_is_not_split(self):
        for seed in range(20):
            self.assertEqual(self.lib.probe(self.norms(seed, {7: 1 / 2.4})), -1)

    def test_not_a_number_is_no_channel(self):
        v = self.norms(1, {})
        for i in range(NL):
            v[i * D + 3] = math.nan
        self.assertEqual(self.lib.probe(v), -1)


class Split(unittest.TestCase):
    def test_the_split_repairs_the_neighbours(self):
        """one 32-block with a channel 50 times above the others: the product's error with the channel in the block and outside it"""
        rng = random.Random(3)
        err = [0.0, 0.0]
        for _ in range(200):
            x = [rng.gauss(0, 1) for _ in range(32)]
            w = [rng.gauss(0, 1) for _ in range(32)]
            x[11] = 50.0
            exact = sum(a * b for a, b in zip(x, w))
            for k in (0, 1):
                y = [0.0 if k and i == 11 else a for i, a in enumerate(x)]
                d = max(map(abs, y)) / 127
                got = sum(round(a / d) * d * b for a, b in zip(y, w)) + (x[11] * w[11] if k else 0)
                err[k] += (got - exact) ** 2
        self.assertLess(err[1], err[0] / 100)


class Sources(unittest.TestCase):
    def test_every_writer_of_the_main_pass_takes_the_split_norms(self):
        """an original norm at one of them would put the channel's codes in and the column on top. (alpha / beta read x itself; the MTP block's
        passes are not split)"""
        for m in re.finditer(r"^.*(?:attn_norm|post_norm).*$", KERNEL, re.M):
            line = m.group(0)
            self.assertTrue("W.attn_norm + k" in line or "cW.eh" in line or "cB.xm" in line or "cW.L[NL]" in line or "mdry_resid" in line
                            or "cB.qa, W.attn_norm, 1" in line or "cB.qa, cB.x, true, W.attn_norm" in line, line.strip())

    def test_every_reader_adds_the_column(self):
        for head in ("void dn_proj_wv(", "void dn_proj_ck(", "void ffn_gu_wv(", "void ffn_gu_ck("):
            f = fn(WV, head)
            col = "W.hmix" if "dn_" in head else "W.hffn"
            self.assertIn(f"hot_rows<T>({col});", f)
            self.assertLess(f.index("hot_rows<T>("), f.index("wv_fill<" if "_wv" in head else "rs_rows" if "dn_" in head else "ffn_gu_ck_sums<"))
            self.assertGreaterEqual(f.count("hot_add(") + len(re.findall(r"wv_store\w*<T>\([^;]*, col\);", f)), 2)  # (both matrices)


if __name__ == "__main__":
    unittest.main()
