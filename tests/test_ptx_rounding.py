"""scripts/ptx_rounding.py: a product and a sum that ptxas may fuse are found in PTX written here, whatever lies between them, and
one rounding modifier on either ends it. With nvcc (no GPU): the engine's helpers, cut out of qwen38_mk.cu, compile to PTX
without such a pair, and the same sums written with * and + do not. In a built tree: the objects' own PTX has none either."""
import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ptx_rounding  # noqa: E402

FN = "_ZN43_INTERNAL_8afccbad_12_qwen38_mk_cu_f2ddb01945_GLOBAL__N__8afccbad_12_qwen38_mk_cu_f2ddb019%sEv"


def ptx(body, name="7rows_xyILi8EE"):
    return f".version 9.0\n.func helper ;\n.func {FN % name}\n(\n.param .b64 p0\n)\n{{\n.reg .f32 %f<9>;\n{body}\n}}\n"


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = ptx_rounding.main(list(argv))
    return rc, out.getvalue() + err.getvalue()


def nvcc():
    return shutil.which("nvcc") or next((p for p in ("/usr/local/cuda/bin/nvcc",) if os.path.isfile(p)), None)


OBJS = [ROOT / "qwen38_mk.o", ROOT / "qwen38_slots.o"]


def built():
    """whether this tree holds kernel objects of its sources"""
    srcs = [p for g in ("qwen38_*.cu", "*.cuh") for p in ROOT.glob(g)]
    return all(o.is_file() and o.stat().st_mtime >= max(p.stat().st_mtime for p in srcs) for o in OBJS)


class PtxRoundingTests(unittest.TestCase):
    def check(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.ptx")
            Path(p).write_text(text, encoding="utf-8")
            return run(p)

    def test_a_pair_without_a_modifier_is_found(self) -> None:
        for mul, add in (("mul.f32", "add.f32"), ("mul.f32", "sub.f32"), ("mul.f16x2", "add.f16x2"), ("mul.f64", "add.f64"),
                         ("mul.ftz.f32", "add.ftz.f32")):
            rc, out = self.check(ptx(f"{mul} \t%f3, %f1, %f2;\n{add} \t%f5, %f4, %f3;"))
            self.assertEqual(rc, 1, out)
            self.assertIn(f"rows_xy: 1 x {add}", out)

    def test_one_modifier_on_either_is_enough(self) -> None:
        for mul, add in (("mul.rn.f32", "add.f32"), ("mul.f32", "add.rn.f32"), ("mul.f32", "fma.rn.f32")):
            rc, out = self.check(ptx(f"{mul} \t%f3, %f1, %f2;\n{add} \t%f5, %f4, %f3;"))
            self.assertEqual(rc, 0, out)
        rc, out = self.check(ptx("mul.f32 \t%f3, %f1, %f2;\nadd.f32 \t%f5, %f4, %f1;"))  # (another value)
        self.assertEqual(rc, 0, out)

    def test_a_product_is_followed_through_copies_branches_and_predicates(self) -> None:
        between = ("neg.f32 \t%f6, %f3;", "mov.f32 \t%f7, %f3;\nmov.f32 \t%f6, %f7;", "selp.f32 \t%f6, %f1, %f3, %p1;",
                   "@%p1 mov.f32 \t%f6, %f3;\nbra.uni \t$L__BB0_2;\n$L__BB0_1:\nmov.f32 \t%f6, %f1;\n$L__BB0_2:")
        for b in between:
            rc, out = self.check(ptx(f"mul.f32 \t%f3, %f1, %f2;\n{b}\n@!%p2 add.f32 \t%f5, %f6, %f4;"))
            self.assertEqual(rc, 1, b)
        # (a loop: the product is defined after the add in the text)
        self.assertEqual(self.check(ptx("$L__BB0_1:\nadd.f32 \t%f5, %f6, %f4;\nmul.f32 \t%f6, %f1, %f2;\nbra.uni \t$L__BB0_1;"))[0], 1)

    def test_only_the_named_functions_may_have_one(self) -> None:
        pair = "mul.f32 \t%f3, %f1, %f2;\nadd.f32 \t%f5, %f4, %f3;"
        for name in ptx_rounding.NO_ROWS:
            text = ptx(pair, f"{len(name)}{name}ILi8EE")
            self.assertEqual(self.check(text)[0], 0, name)
            self.assertEqual(self.check(text + ptx(pair))[0], 1, name)

    def test_the_source_line_is_given(self) -> None:
        body = "{\n.local .align 4 .b8 \t__local_depot0[4];\n}\n.loc\t2 77 9\nmul.f32 \t%f3, %f1, %f2;\n.loc\t2 78 13\nadd.f32 \t%f5, %f4, %f3;"
        rc, out = self.check(ptx(body) + '\t.file\t2 "/x/y/wv.cuh"\n')
        self.assertEqual(rc, 1)
        self.assertIn("1 x add.f32 at wv.cuh:78", out)

    def test_a_file_without_ptx_is_no_pass(self) -> None:
        self.assertEqual(self.check(".version 9.0\n")[0], 2)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run(os.path.join(d, "none.ptx"))[0], 2)

    # (defined only where it can run: the CI has no nvcc, and a skip fails there; on Windows nvcc needs cl)
    if nvcc() and (os.name != "nt" or shutil.which("cl")):
        def test_the_engines_helpers_leave_no_pair(self) -> None:
            src = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")
            fns = "\n".join(re.search(r"^__device__ __forceinline__ \w+ " + n + r"\((?:[^\n]*\}|.*?^\})$", src, re.M | re.S).group(0)
                            for n in ("fma2", "fms2", "wsum", "fwht256"))
            kernel = """
__global__ void KERNEL(const float * x, float * y) {
    float v[8];
    for (int k = 0; k < 8; k++) v[k] = x[k] * x[k + 8];
    if (x[40] > 0.f)
        for (int k = 0; k < 8; k++) v[k] = SUB(v[k], x[k + 16], x[k + 24], x[k + 32]);
    const float a = x[41] * x[42], b = x[43] * x[44];
    y[8] = a, y[9] = b, y[10] = ADD(x[41], x[42], x[43], x[44]), y[11] = SUB(x[41], x[42], x[43], x[44]);
    y[12] = SUM(a);
    TURN(v);
    for (int k = 0; k < 8; k++) y[k] = v[k];
}
"""
            plain = """
#define P_ADD(a, b, c, d) ((a) * (b) + (c) * (d))
#define P_SUB(a, b, c, d) ((a) * (b) - (c) * (d))
__device__ __forceinline__ float p_sum(float v) { return v + __shfl_xor_sync(0xffffffffu, v, 1); }
__device__ __forceinline__ void p_turn(float (&v)[8]) { const float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
"""

            def variant(name, add, sub, total, turn):
                k = kernel
                for a, b in (("KERNEL", name), ("ADD(", add + "("), ("SUB(", sub + "("), ("SUM(", total + "("), ("TURN(", turn + "(")):
                    k = k.replace(a, b)
                return k

            with tempfile.TemporaryDirectory() as d:
                Path(d, "t.cu").write_text(fns + plain + variant("spelt", "fma2", "fms2", "wsum", "fwht256")
                                           + variant("plain", "P_ADD", "P_SUB", "p_sum", "p_turn"), encoding="utf-8")
                r = subprocess.run([nvcc(), "-O3", "-std=c++17", "-arch=sm_86", "-ptx", "t.cu", "-o", "t.ptx"], cwd=d, capture_output=True,
                                   text=True, timeout=300)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                found, n = ptx_rounding.check(os.path.join(d, "t.ptx"))
            self.assertEqual(n, 2)
            self.assertEqual(sorted(found), ["plain"], found)
            self.assertGreaterEqual(sum(found["plain"].values()), 4, found)

    if built():
        def test_the_built_kernels_leave_no_pair(self) -> None:
            rc, out = run(*map(str, OBJS))
            self.assertIn(rc, (0, 2), out)  # (2: a release or developer build, whose objects hold no PTX)


if __name__ == "__main__":
    unittest.main()
