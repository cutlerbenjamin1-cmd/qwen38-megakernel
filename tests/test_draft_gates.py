"""The draft steps' confidence gates without a GPU: the gate statements of qwen38_mk.cu's mtp_pass and mtp_pass_b control
sections (the drafts this launch keeps, nd_prod, and whether drafting stops, nd_stop) and engine.cu's deep-pass tier test
(MK_MAXD 16 builds), cut out of the sources into a small library (a C++ compiler on PATH). Every confidence f decides as
f < gate does; a NaN one (a non-finite MTP state) drops its draft and stops drafting, and the deep pass is not chosen on
a NaN expected-draft sum."""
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
MAXT, MAXD = 8, 16

TU = EXPORT + r'''
constexpr int MAXT = @MAXT@, MAXD = @MAXD@;
// mtp_pass: draft k + 1's gates (s_mtpg's gd, gs)
EXPORT void mkt_gate(float f, float gd, float gs, int k, int * out) {
    int prod = -1, stop = -1;
@SOLO@
    out[0] = prod;
    out[1] = stop;
}
// mtp_pass_b: a lane's, the launch's gates
struct Gates { float gate_drop[MAXT - 1], gate_stop[MAXT - 1]; };
struct Words { int nd_prod, nd_stop; };
EXPORT void mkt_gate_b(float f, float gd, float gs, int k, int * out) {
    Gates P{};
    P.gate_drop[k] = gd;
    P.gate_stop[k] = gs;
    Words w{-1, -1};
    Words * c = &w;
@BATCHED@
    out[0] = c->nd_prod;
    out[1] = c->nd_stop;
}
// engine.cu: a MAXD-row launch drops to MAXT rows when the expected drafts e from draft MAXT on fall short of the tier
EXPORT int mkt_tier(float e, float tier) {
    struct { float tier; } pol{tier};
    int T = MAXD;
@TIER@
    return T;
}
'''


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_draft_gates.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _stmt(text, pattern, where):
    """the one statement (a line of its own) in text that matches pattern"""
    hit = re.findall(r"^\s*(" + pattern + r")", text, re.M)
    if len(hit) != 1:
        raise LookupError(f"{where}: {len(hit)} statements match {pattern!r}: update tests/test_draft_gates.py")
    return "    " + hit[0]


def _tu():
    solo = _cut("qwen38_mk.cu", "__device__ __noinline__ void mtp_pass(int row0,")
    batched = _cut("qwen38_mk.cu", "__device__ __noinline__ void mtp_pass_b(")
    engine = (ROOT / "engine.cu").read_text(encoding="utf-8")
    return (TU.replace("@MAXT@", str(MAXT)).replace("@MAXD@", str(MAXD))
            .replace("@SOLO@", _stmt(solo, r"prod = .*;", "mtp_pass") + "\n" + _stmt(solo, r"stop = .*;", "mtp_pass"))
            .replace("@BATCHED@", _stmt(batched, r"c->nd_prod = .*;", "mtp_pass_b") + "\n" +
                     _stmt(batched, r"c->nd_stop = .*;", "mtp_pass_b"))
            .replace("@TIER@", _stmt(engine, r"if \(.*pol\.tier\)+ T = MAXT;", "engine.cu")))


class DraftGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-draftgates-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "draftgates.cpp")
            src.write_text(_tu(), encoding="utf-8")
            lib = Path(cls.dir, "draftgates.dll" if os.name == "nt" else "draftgates.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            for fn in (cls.L.mkt_gate, cls.L.mkt_gate_b):
                fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            cls.L.mkt_tier.argtypes = [ctypes.c_float, ctypes.c_float]
            cls.L.mkt_tier.restype = ctypes.c_int
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def gate(self, fn, f, gd, gs, k):
        out = (ctypes.c_int * 2)()
        fn(f, gd, gs, k, out)
        return out[0], bool(out[1])

    def test_finite_confidence_decides_as_less_than(self):
        for fn in (self.L.mkt_gate, self.L.mkt_gate_b):
            for k in (0, 3, MAXT - 2):
                for f in (0.0, 1e-30, 0.1, 0.25, 0.5, 0.75, 1.0, math.inf):
                    for gd in (0.0, 0.25, 0.5):
                        for gs in (0.0, 0.25, 0.75):
                            # (float32 values: the library's arguments)
                            f32, gd32, gs32 = (ctypes.c_float(x).value for x in (f, gd, gs))
                            want = (k if f32 < gd32 else k + 1, f32 < gs32 or f32 < gd32)
                            self.assertEqual(self.gate(fn, f, gd, gs, k), want, (fn.__name__, k, f, gd, gs))

    def test_nan_confidence_drops_the_draft_and_stops(self):
        for fn in (self.L.mkt_gate, self.L.mkt_gate_b):
            for k in (0, 2, MAXT - 2):
                for gd, gs in ((0.0, 0.0), (0.3, 0.0), (0.0, 0.6), (0.3, 0.6)):  # (gates off: all 0)
                    self.assertEqual(self.gate(fn, math.nan, gd, gs, k), (k, True), (fn.__name__, k, gd, gs))

    def test_tier(self):
        for e, tier in ((0.0, 0.5), (0.49, 0.5), (0.5, 0.5), (2.0, 0.5), (math.inf, 0.5)):
            want = MAXT if ctypes.c_float(e).value < ctypes.c_float(tier).value else MAXD
            self.assertEqual(self.L.mkt_tier(e, tier), want, (e, tier))
        self.assertEqual(self.L.mkt_tier(math.nan, 0.5), MAXT)  # (a NaN draft confidence: no deep pass)


if __name__ == "__main__":
    unittest.main()
