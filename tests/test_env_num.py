"""env_num.h, the engine's reader of its numeric MK_* settings, built as a small library with the first C++17 compiler on
PATH (tests/cxx_probe.py; none: a skip). An integer is an optional sign and decimal digits, a number a whole strtod parse
that is finite, both with blanks around them; empty or blank is the default; anything else is refused with a message
that names the variable and its value. Every value it takes is the number atoi / atof gives for it.

MK_ENV_NUM_DIR: the directory whose env_num.h is tested (default: this tree's)."""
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
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

DRIVER = EXPORT + r"""
#include "env_num.h"
#include <cstdio>
#include <cstring>

static int put_err(const std::exception & e, char * err, int cap) {
    snprintf(err, (size_t) cap, "%s", e.what());
    return 2;
}
// 0: a value (out), 1: none (empty or blank), 2: refused (err)
EXPORT int mkt_int(const char * name, const char * s, long long lo, long long hi, long long * out, char * err, int cap) {
    try {
        const auto v = mkenv::parse_int(name, s, lo, hi);
        if (!v) return 1;
        *out = *v;
        return 0;
    } catch (const std::exception & e) {
        return put_err(e, err, cap);
    }
}
EXPORT int mkt_num(const char * name, const char * s, const char * what, double * out, char * err, int cap) {
    try {
        const auto v = what ? mkenv::parse_num(name, s, what) : mkenv::parse_num(name, s);
        if (!v) return 1;
        *out = *v;
        return 0;
    } catch (const std::exception & e) {
        return put_err(e, err, cap);
    }
}
// the environment readers, with the variable set (value) or unset (nullptr) by this library's own C runtime (Windows: an
// empty value removes the variable, which reads as the same default)
static void put_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
EXPORT int mkt_env_int(const char * name, const char * value, int def, int * out, char * err, int cap) {
    put_env(name, value);
    try {
        *out = mkenv::env_int(name, def);
        return 0;
    } catch (const std::exception & e) {
        return put_err(e, err, cap);
    }
}
EXPORT int mkt_env_ll(const char * name, const char * value, long long def, long long * out, char * err, int cap) {
    put_env(name, value);
    try {
        *out = mkenv::env_ll(name, def);
        return 0;
    } catch (const std::exception & e) {
        return put_err(e, err, cap);
    }
}
EXPORT int mkt_env_num(const char * name, const char * value, double def, double * out, char * err, int cap) {
    put_env(name, value);
    try {
        *out = mkenv::env_num(name, def);
        return 0;
    } catch (const std::exception & e) {
        return put_err(e, err, cap);
    }
}
EXPORT int mkt_atoi(const char * s) { return atoi(s); }
EXPORT double mkt_atof(const char * s) { return atof(s); }
"""

INT_MIN, INT_MAX = -2 ** 31, 2 ** 31 - 1
LL_MIN, LL_MAX = -2 ** 63, 2 ** 63 - 1


class EnvNumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        inc = Path(os.environ.get("MK_ENV_NUM_DIR", str(ROOT)))
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-env-num-")
        cls.addClassCleanup(cls.tmp.cleanup)
        d = cls.tmp.name
        if not (inc / "env_num.h").is_file():
            raise AssertionError(f"no env_num.h in {inc}")
        cmd = compiler(d)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(d, "envnum.cpp"), Path(d, "envnum.dll" if os.name == "nt" else "envnum.so")
        src.write_text(DRIVER, encoding="utf-8")
        line = cmd(src.name, lib.name)
        line = line[:1] + [("/I" if line[0].lower().endswith("cl.exe") else "-I") + str(inc)] + line[1:]
        r = subprocess.run(line, cwd=d, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(f"{' '.join(line)} failed:\n{r.stdout}{r.stderr}")
        L = cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, L)
        c, cp, ll, i32, f64 = ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_double
        L.mkt_int.argtypes = [c, cp, ll, ll, ctypes.POINTER(ll), cp, i32]
        L.mkt_num.argtypes = [c, cp, cp, ctypes.POINTER(f64), cp, i32]
        L.mkt_env_int.argtypes = [c, cp, i32, ctypes.POINTER(i32), cp, i32]
        L.mkt_env_ll.argtypes = [c, cp, ll, ctypes.POINTER(ll), cp, i32]
        L.mkt_env_num.argtypes = [c, cp, f64, ctypes.POINTER(f64), cp, i32]
        L.mkt_atof.restype = f64
        L.mkt_atof.argtypes = [cp]
        L.mkt_atoi.argtypes = [cp]

    def int_(self, s, lo=INT_MIN, hi=INT_MAX, name="MK_X"):
        """(value or None, the refusal's message or None)"""
        out, err = ctypes.c_longlong(), ctypes.create_string_buffer(512)
        r = self.L.mkt_int(name.encode(), s.encode(), lo, hi, ctypes.byref(out), err, len(err))
        return (out.value if r == 0 else None), (err.value.decode() if r == 2 else None)

    def num(self, s, what=None, name="MK_X"):
        out, err = ctypes.c_double(), ctypes.create_string_buffer(512)
        r = self.L.mkt_num(name.encode(), s.encode(), what.encode() if what else None, ctypes.byref(out), err, len(err))
        return (out.value if r == 0 else None), (err.value.decode() if r == 2 else None)

    def test_integers(self) -> None:
        for s, want in (("60", 60), (" 60 ", 60), ("\t60\r\n", 60), ("60 ", 60), ("+5", 5), ("-3", -3), ("007", 7),
                        ("0", 0), ("-0", 0), (str(INT_MAX), INT_MAX), (str(INT_MIN), INT_MIN)):
            self.assertEqual(self.int_(s), (want, None), repr(s))
        for s in ("", " ", "\t \r\n"):
            self.assertEqual(self.int_(s), (None, None), repr(s))  # (the default, as unset)
        for s in ("O60", "abc", "2048x", "x2048", "1.5", "1e3", "- 5", "+", "-", "--1", "0x10", "60 1", "6 0", "١٢",
                  "1_000", "1,000", "inf"):
            v, err = self.int_(s)
            self.assertIsNone(v, repr(s))
            self.assertEqual(err, f"MK_X={s}: expected an integer", repr(s))

    def test_integer_ranges(self) -> None:
        for s in (str(INT_MAX + 1), str(INT_MIN - 1), "3000000000", "99999999999999999999999"):
            self.assertEqual(self.int_(s), (None, f"MK_X={s}: expected an integer from {INT_MIN} to {INT_MAX}"), s)
        self.assertEqual(self.int_("3000000000", LL_MIN, LL_MAX), (3000000000, None))
        self.assertEqual(self.int_("99999999999999999999", LL_MIN, LL_MAX),
                         (None, f"MK_X=99999999999999999999: expected an integer from {LL_MIN} to {LL_MAX}"))
        self.assertEqual(self.int_("65537", 0, 65536, "MK_L2_DN"), (None, "MK_L2_DN=65537: expected an integer from 0 to 65536"))

    def test_numbers(self) -> None:
        for s, want in (("0.25", 0.25), (" 60 ", 60.0), ("60\r\n", 60.0), ("1e3", 1000.0), ("-5", -5.0), (".5", 0.5),
                        ("5.", 5.0), ("+2.5E-1", 0.25), ("0", 0.0), ("0x10", 16.0), ("1e308", 1e308)):
            self.assertEqual(self.num(s), (want, None), repr(s))
        for s in ("", "  "):
            self.assertEqual(self.num(s), (None, None), repr(s))
        for s in ("inf", "-inf", "nan", "NaN", "1e999", "O60", "60s", "1,5", "1.5.2", "--1", "e5", ". 5", "60 1"):
            self.assertEqual(self.num(s), (None, f"MK_X={s}: expected a finite number"), repr(s))
        self.assertEqual(self.num("nan", "seconds (0: plain waits)", "MK_WATCHDOG"), (None, "MK_WATCHDOG=nan: seconds (0: plain waits)"))

    def test_every_value_taken_is_what_atoi_and_atof_read(self) -> None:
        rng = random.Random(7)
        pads = ["", " ", "  ", "\t", "\r\n", " \t"]
        for _ in range(3000):
            digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 9)))
            s = rng.choice(pads) + rng.choice(["", "+", "-"]) + digits + rng.choice(pads)
            v, err = self.int_(s)
            self.assertIsNone(err, repr(s))
            self.assertEqual(v, self.L.mkt_atoi(s.encode()), repr(s))
            f = rng.choice(pads) + rng.choice(["", "+", "-"]) + digits + rng.choice(["", ".", "." + digits[:3], "e-2", "E+3"]) + \
                rng.choice(pads)
            v, err = self.num(f)
            self.assertIsNone(err, repr(f))
            self.assertEqual(v, self.L.mkt_atof(f.encode()), repr(f))

    def test_the_environment(self) -> None:
        name = b"MK_TEST_ENV_NUM"
        out, ll, d, err = ctypes.c_int(), ctypes.c_longlong(), ctypes.c_double(), ctypes.create_string_buffer(512)
        for value, want in ((None, 9), (b"", 9), (b"  ", 9), (b" 7 ", 7), (b"-2", -2)):
            self.assertEqual(self.L.mkt_env_int(name, value, 9, ctypes.byref(out), err, len(err)), 0, value)
            self.assertEqual(out.value, want, value)
        self.assertEqual(self.L.mkt_env_int(name, b"7x", 9, ctypes.byref(out), err, len(err)), 2)
        self.assertEqual(err.value.decode(), "MK_TEST_ENV_NUM=7x: expected an integer")
        self.assertEqual(self.L.mkt_env_ll(name, b"6000000000", 1, ctypes.byref(ll), err, len(err)), 0)
        self.assertEqual(ll.value, 6000000000)
        self.assertEqual(self.L.mkt_env_ll(name, None, 1536, ctypes.byref(ll), err, len(err)), 0)
        self.assertEqual(ll.value, 1536)
        for value, want in ((None, 60.0), (b"", 60.0), (b"0.25 ", 0.25), (b"0", 0.0)):
            self.assertEqual(self.L.mkt_env_num(name, value, 60.0, ctypes.byref(d), err, len(err)), 0, value)
            self.assertEqual(d.value, want, value)
        self.assertEqual(self.L.mkt_env_num(name, b"O60", 60.0, ctypes.byref(d), err, len(err)), 2)
        self.assertEqual(err.value.decode(), "MK_TEST_ENV_NUM=O60: expected a finite number")
        self.L.mkt_env_int(name, None, 0, ctypes.byref(out), err, len(err))


# the on / off debug switches without a value (CONFIGURATION.md, measurement, test and debug switches)
DEBUG_SWITCHES = ("MK_MEMLOG", "MK_PROFILE", "MK_PROFILE_SEQ", "MK_POISON_LOG", "MK_PF_PROFILE", "MK_WDIGEST", "MK_LOADLOG")


class DebugSwitchTests(unittest.TestCase):
    """the engine reads its debug switches through env_num.h, so "0", empty or blank is off (as unset) and a value that
    is not an integer is refused, where a bare getenv() turned MK_PROFILE=0 on. Sources only (no build)."""

    def test_every_debug_switch_is_read_through_env_int(self) -> None:
        srcs = {p.name: p.read_text(encoding="utf-8", errors="replace")
                for g in ("*.cu", "*.cuh", "*.h", "*.cpp") for p in sorted(ROOT.glob(g))}
        self.assertIn("engine_impl.h", srcs)
        for n in DEBUG_SWITCHES:
            bare = [f"{f}:{i}" for f, t in srcs.items() for i, ln in enumerate(t.splitlines(), 1)
                    if re.search(r'getenv\s*\(\s*"%s"' % n, ln)]
            self.assertEqual(bare, [], f"{n}: read with getenv (set means on, even 0)")
            reads = [f for f, t in srcs.items() if re.search(r'mkenv::env_int\s*\(\s*"%s"\s*,\s*0\s*\)' % n, t)]
            self.assertTrue(reads, f"{n}: no mkenv::env_int(\"{n}\", 0) read")


if __name__ == "__main__":
    unittest.main()
