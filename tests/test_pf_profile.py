"""MK_PF_PROFILE's report without a GPU: prefill_host.cu's pf_report and engine_impl.h's PfEv, cut out of the sources into
a small library (a C++ compiler on PATH) around fake events that hold their times. The median-based column takes the
median per launch times the launches over each row count of a label on its own (a prompt's last chunk, MK_EXACT's ring
pieces), so a label whose launches differ in size is not read as one population; the header says the profile's launch
order. The lines keep the form the profile tools parse (notes' profcmp.py: the header's totals, each row's label and
median-based ms)."""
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
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>
struct Ev { float ms; };
typedef Ev * cudaEvent_t;
static int cudaDeviceSynchronize() { return 0; }
static int cudaEventElapsedTime(float * ms, cudaEvent_t, cudaEvent_t b) {
    *ms = b->ms;
    return 0;
}
static int cudaEventDestroy(cudaEvent_t) { return 0; }
#define CK(x) (x)
static FILE * g_out = nullptr;
#undef stderr
#define stderr g_out
struct MKEngine { struct Impl {
@PFEV@
    std::vector<PfEv> pf_ev;
    bool pf_prof = true;
    std::map<std::string, double> pf_iso;
    void pf_report();
}; };
@REPORT@
static MKEngine::Impl I;
static std::vector<Ev> evs(4096);
static size_t nev = 0;
static std::vector<std::string> names;
EXPORT void mkt_clear() {
    I.pf_ev.clear();
    nev = 0;
    names.clear();
    names.reserve(64);
}
// one launch of label cat (its rows, its time in ms)
EXPORT void mkt_ev(const char * cat, int rows, float ms) {
    auto it = std::find(names.begin(), names.end(), std::string(cat));
    if (it == names.end()) it = names.insert(names.end(), cat);
    evs[nev].ms = ms;
    I.pf_ev.push_back({it->c_str(), &evs[nev], &evs[nev], rows});
    nev++;
}
EXPORT int mkt_report(const char * path) {
    g_out = fopen(path, "w");
    if (!g_out) return 1;
    I.pf_report();
    fclose(g_out);
    return 0;
}
'''

# the parsers' patterns (notes\r1205pf\profcmp.py); other tools take the token after "sum" in a row
ROW = re.compile(r"^\s+(\S+)\s+median-based\s+([0-9.]+) ms")
TOT = re.compile(r"^\[mk-prefill-profile\] ([0-9.]+) ms in kernels \(median-based ([0-9.]+) ms\)")


def after(line, name):
    """the token after each `name` token of the line"""
    t = line.split()
    return [t[i + 1] if i + 1 < len(t) else None for i, w in enumerate(t) if w == name]


def _cut(path, head):
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_pf_profile.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def tu():
    m = re.search(r"^ *struct PfEv \{[^}]*\};$", (ROOT / "engine_impl.h").read_text(encoding="utf-8"), re.M)
    if not m:
        raise LookupError("engine_impl.h: struct PfEv not found: update tests/test_pf_profile.py")
    return TU.replace("@PFEV@", m.group(0)).replace("@REPORT@", _cut("prefill_host.cu", "void MKEngine::Impl::pf_report() {"))


class PfProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-pfprof-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "pfprof.cpp")
            src.write_text(tu(), encoding="utf-8")
            lib = Path(cls.dir, "pfprof.dll" if os.name == "nt" else "pfprof.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_ev.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_float]
            cls.L.mkt_report.argtypes = [ctypes.c_char_p]
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def report(self, evs):
        """{label: (median-based ms, the row's text)}, (header total, header median-based, header text)"""
        self.L.mkt_clear()
        for cat, rows, ms in evs:
            self.L.mkt_ev(cat.encode(), rows, ms)
        path = os.path.join(self.dir, "out.txt")
        self.assertEqual(self.L.mkt_report(path.encode()), 0)
        lines = Path(path).read_text().splitlines()
        head = TOT.match(lines[0])
        self.assertIsNotNone(head, lines[0])
        rows = {}
        for ln in lines[1:]:
            m = ROW.match(ln)
            self.assertIsNotNone(m, ln)
            rows[m.group(1)] = (float(m.group(2)), ln)
            # "sum" twice, as before: the sum's value after the first, the line's end after the second ("of the sum")
            self.assertEqual(len(after(ln, "sum")), 2, ln)
            self.assertIsNone(after(ln, "sum")[1], ln)
        return rows, (float(head.group(1)), float(head.group(2)), lines[0])

    def sum_of(self, row):
        return float(after(row[1], "sum")[0])

    def test_one_size_is_the_median_times_the_launches(self):
        rows, head = self.report([("gemm", 1024, t) for t in (1.0, 1.0, 1.0, 9.0)])
        self.assertEqual(rows["gemm"][0], 4.0)  # (the 9 ms launch: another GPU user's time slice)
        self.assertEqual(self.sum_of(rows["gemm"]), 12.0)
        self.assertNotIn("sizes", rows["gemm"][1])
        self.assertEqual(head[:2], (12.0, 4.0))
        self.assertIn("profile order (side streams off); median-based: median x launches per label and row count", head[2])

    def test_each_size_is_its_own_population(self):
        # MK_EXACT's ring pieces: 640-row and 384-row launches of one label, 2 ms and 1 ms each; one population would
        # read 6 x 2 ms = 12 ms, not 9
        evs = [("attn", 640, 2.0)] * 3 + [("attn", 384, 1.0)] * 3 + [("attn_out", 1024, 0.5)] * 2 + [("attn_out", 1, 0.3)]
        rows, head = self.report(evs)
        self.assertEqual(rows["attn"][0], 9.0)
        self.assertEqual(self.sum_of(rows["attn"]), 9.0)
        self.assertIn(" x6 (2 sizes) ", rows["attn"][1])
        self.assertEqual(rows["attn_out"][0], 1.3)  # (2 x 0.5 + 1 x 0.3, printed to one decimal)
        self.assertEqual(head[:2], (10.3, 10.3))
        self.assertEqual(list(rows), ["attn", "attn_out"])  # (by sum)


if __name__ == "__main__":
    unittest.main()
