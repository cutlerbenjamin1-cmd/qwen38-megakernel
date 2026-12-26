"""A batched launch's draft gates without a GPU: lanes.cu's lanes_gates (with engine_impl.h's Policy and its defaults), cut
out of the sources into a small library (a C++ compiler on PATH). Two lanes decode with no gates (their slots take the
8-row pass whether gated or not) but for deeper drafts (lwide: g7's); from Policy::lgate lanes on they take the policy's stop /
drop gates and droplast on the deepest draft, unless the rows are dealt (ldeal); and lanes_step sets them from the lanes it
was asked for, before the sampled-chain rule clears the drop gates."""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAXD = 8

TU = EXPORT + r'''
#include <algorithm>
#include <array>
#include <climits>
constexpr int MAXD = @MAXD@, MAXT = 8, RMAX = 16;
enum { TUNE_FDISC = 1, TUNE_ADISC = 2, TUNE_ALL = 7, LNF_BLOCK = 32, LNF_ALL = 63 }; // (Policy's default names them)
struct Launch { float gate_drop[MAXD - 1], gate_stop[MAXD - 1]; };
struct MKEngine { struct Impl {
@POL@ pol;
    bool par_wide = true;
    void lanes_gates(Launch & L, int nl, int top) const;
    static void gates_deep(Launch & L);
    int lanes_tcap(int nl) const;
}; };
@GATES@
static MKEngine::Impl I;
EXPORT void mkt_pol_default() { I.pol = decltype(I.pol){}; }
EXPORT void mkt_pol(float stop, float drop, float droplast) {
    for (float & x : I.pol.gate_stop) x = stop;
    for (float & x : I.pol.gate_drop) x = drop;
    I.pol.drop_last = droplast;
}
EXPORT void mkt_rows(int lgate, int ldeal, int lwide) { I.pol.lgate = lgate, I.pol.ldeal = ldeal, I.pol.lwide = lwide; }
EXPORT void mkt_g7(int on) { I.pol.g7 = on; }
EXPORT void mkt_gates(int nl, int top, float * drop, float * stop) {
    Launch L;
    for (int k = 0; k < MAXD - 1; k++) L.gate_drop[k] = L.gate_stop[k] = -1.f; // (each one must be written)
    I.lanes_gates(L, nl, top);
    for (int k = 0; k < MAXD - 1; k++) {
        drop[k] = L.gate_drop[k];
        stop[k] = L.gate_stop[k];
    }
}
'''


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lane_gates.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _tu():
    return (TU.replace("@MAXD@", str(MAXD))
            .replace("@POL@", _cut("engine_impl.h", "    struct Policy {"))
            .replace("@GATES@", "\n".join(_cut("lanes.cu", h) for h in (
                "void MKEngine::Impl::lanes_gates(Launch & L, int nl, int top) const {", "void MKEngine::Impl::gates_deep(Launch & L) {",
                "int MKEngine::Impl::lanes_tcap(int nl) const {"))))


class LaneGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-lanegates-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "lanegates.cpp")
            src.write_text(_tu(), encoding="utf-8")
            lib = Path(cls.dir, "lanegates.dll" if os.name == "nt" else "lanegates.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_pol.argtypes = [ctypes.c_float] * 3
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def setUp(self):
        self.L.mkt_pol_default()

    def gates(self, nl, top):
        drop, stop = (ctypes.c_float * (MAXD - 1))(), (ctypes.c_float * (MAXD - 1))()
        self.L.mkt_gates(nl, top, drop, stop)
        return [round(x, 6) for x in drop], [round(x, 6) for x in stop]

    def test_two_lanes_no_gates(self):
        off = [0.0] * (MAXD - 1)
        for top in range(0, 4):  # (two lanes draft up to 3 each)
            with self.subTest(top=top):
                self.assertEqual(self.gates(2, top), (off, off))
        self.L.mkt_pol(0.3, 0.2, 0.5)  # (an explicit MK_POLICY's gates: off too)
        self.assertEqual(self.gates(2, 3), (off, off))

    def test_two_lanes_with_deep_drafts(self):
        self.L.mkt_rows(4, 0, 1)
        g7 = ([0, 0, 0, 0, 0.3, 0, 0], [0, 0.25, 0.25, 0.25, 0.3, 0.3, 0.4])
        self.assertEqual(self.gates(2, 7), g7)
        self.assertEqual(self.gates(2, 3), ([0.0] * 7, [0.0] * 7))  # (a depth of 3: as without lwide)
        self.assertEqual(self.gates(2, 4), ([0, 0, 0, 0.4, 0, 0, 0], [0.0] + [0.4] * 6))  # (as a slot alone at that depth)
        self.L.mkt_pol(0.3, 0.2, 0.5)
        self.L.mkt_g7(0)  # (as an explicit MK_POLICY leaves it)
        self.assertEqual(self.gates(2, 7), ([0.2] * 6 + [0.5], [0.3] * 7))

    def test_from_which_number_of_lanes_on(self):
        off, on = ([0.0] * 7, [0.0] * 7), ([0, 0, 0.4, 0, 0, 0, 0], [0.0] + [0.4] * 6)
        self.assertEqual((self.gates(3, 4), self.gates(4, 4)), (off, off))  # (the default: four slots' rows are dealt)
        for lgate, want in ((3, (on, on)), (4, (off, on)), (5, (off, off))):
            self.L.mkt_rows(lgate, 0, 0)
            self.assertEqual((self.gates(3, 3), self.gates(4, 3)), want, lgate)
        self.L.mkt_rows(3, 1, 0)  # (four slots' rows are dealt: every draft is made; three have rows for all of theirs)
        self.assertEqual((self.gates(3, 3), self.gates(4, 4)), (on, off))

    def test_more_lanes_the_policy(self):
        self.L.mkt_rows(3, 0, 0)
        stop = [0.0] + [0.4] * (MAXD - 2)  # (the defaults: stop from draft 2 on, droplast 0.4 on the deepest)
        for nl in (3, 4):
            for top in (1, 2, 4):
                with self.subTest(nl=nl, top=top):
                    drop = [0.0] * (MAXD - 1)
                    drop[top - 1] = 0.4
                    self.assertEqual(self.gates(nl, top), (drop, stop))
        self.assertEqual(self.gates(3, 0), ([0.0] * (MAXD - 1), stop))  # (no draft: no droplast)

    def test_more_lanes_explicit_policy(self):
        self.L.mkt_rows(3, 0, 0)
        self.L.mkt_pol(0.3, 0.2, 0.5)
        drop = [0.2] * (MAXD - 1)
        drop[2] = 0.5  # (droplast above the drop gate on the deepest draft)
        self.assertEqual(self.gates(3, 3), (drop, [0.3] * (MAXD - 1)))
        self.L.mkt_pol(0.3, 0.6, 0.5)
        self.assertEqual(self.gates(4, 3), ([0.6] * (MAXD - 1), [0.3] * (MAXD - 1)))  # (the larger of the two)

    def test_lanes_step_sets_them(self):
        body = _cut("lanes.cu", "std::vector<std::vector<int>> MKEngine::Impl::lanes_step(const std::vector<int> & ks) {")
        steps = ["const int nl = (int) ks.size();", "const int tcap = lanes_tcap(nl);", "L.ndraft = top;",
                 "lanes_gates(L, nl, top);", "if (L.gate_chain == 2 && L.spec_smp)", "cudaLaunchCooperativeKernel("]
        at = [body.find(s) for s in steps]
        for s, i in zip(steps, at):
            self.assertGreaterEqual(i, 0, f"lanes_step has no {s!r}")
        self.assertEqual(at, sorted(at), "lanes_step: the gates are set out of order")
        self.assertEqual(body.count("gate_stop["), 0, "lanes_step: a gate written outside lanes_gates")


if __name__ == "__main__":
    unittest.main()
