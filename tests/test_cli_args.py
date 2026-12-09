"""The CLI's numeric option values without a GPU: main.cu's int_arg, num_arg and seed_arg, cut out of the source into a
small program (a C++ compiler on PATH): the whole value must parse (spaces aside), else a message and exit code 1."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import NO_CXX, compiler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = r'''
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
@INT@
@NUM@
@SEED@
// argv: kind (int / num / seed), value; prints the parsed value
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const std::string k = argv[1], v = argv[2];
    if (k == "int") printf("%d\n", int_arg("--top-k", v, INT_MIN, INT_MAX));
    else if (k == "num") printf("%.9g\n", (double) (float) num_arg("--temp", v));
    else if (k == "seed") printf("%llu\n", seed_arg("--seed", v));
    else return 2;
    return 0;
}
'''


def _cut(head):
    """main.cu's definition starting at the line `head` begins, through its body's closing brace"""
    src = (ROOT / "main.cu").read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"main.cu: {head!r} not found: the source changed, update tests/test_cli_args.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"main.cu: {head!r}: no closing brace")


class CliArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-cliargs-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            tu = (TU.replace("@INT@", _cut("static int int_arg("))
                  .replace("@NUM@", _cut("static double num_arg("))
                  .replace("@SEED@", _cut("static unsigned long long seed_arg(")))
            src = Path(cls.dir, "cliargs.cpp")
            src.write_text(tu, encoding="utf-8")
            cls.exe = Path(cls.dir, "cliargs.exe" if os.name == "nt" else "cliargs")
            build = cmd(src.name, cls.exe.name, shared=False)
            r = subprocess.run(build, cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(build)} failed:\n{r.stdout}{r.stderr}")
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.dir, ignore_errors=True)

    def run_arg(self, kind, value):
        r = subprocess.run([str(self.exe), kind, value], capture_output=True, text=True, timeout=30)
        return r.returncode, r.stdout.strip(), r.stderr.strip()

    def ok(self, kind, value, want):
        rc, out, err = self.run_arg(kind, value)
        self.assertEqual((rc, out), (0, want), f"{kind} {value!r}: {err}")

    def refused(self, kind, value):
        rc, out, err = self.run_arg(kind, value)
        self.assertEqual(rc, 1, f"{kind} {value!r} accepted as {out!r}")
        self.assertIn("got '" + value + "'", err)

    def test_numbers(self):
        for v, want in (("0.6", "0.600000024"), (" 0.95 ", "0.949999988"), ("0", "0"), ("1e-3", "0.00100000005"), ("-1.5", "-1.5")):
            self.ok("num", v, want)
        for v in ("abc", "0.6x", "", " ", "inf", "nan", "1e999", "0,6"):  # (atof read these as 0, 0.6, 0, 0, inf, nan, inf, 0)
            self.refused("num", v)

    def test_top_k(self):
        for v, want in (("20", "20"), (" 5 ", "5"), ("-1", "-1")):  # (the engine refuses a top_k it cannot use)
            self.ok("int", v, want)
        for v in ("5x", "abc", "", " ", "2.5", "99999999999"):  # (atoi read these as 5, 0, 0, 0, 2, a wrapped value)
            self.refused("int", v)

    def test_seed(self):
        for v, want in (("1", "1"), ("18446744073709551615", "18446744073709551615"), ("-1", "18446744073709551615"), (" 7", "7")):
            self.ok("seed", v, want)
        for v in ("12x", "abc", "", " ", "18446744073709551616", "1.5"):
            self.refused("seed", v)


if __name__ == "__main__":
    unittest.main()
