"""A typing error in MK_KV, MK_KV_WIN, MK_POLICY, MK_PF_CAP or a prefill switch is refused before the weights load. load_checks.h's readers of
the first two, built as a small library (a C++ compiler on PATH), against a model of their grammar in Python; the order of
the load's steps, and of the policy's reading ahead of them, in the sources."""
import ctypes
import os
import random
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
SLOTS = 17

TU = EXPORT + r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "load_checks.h"
// out[side * slots + slot] = bits, + 100 when rotated; 0, or -1 with the message in err
EXPORT int mkt_kv(const char * spec, int slots, int * out, char * err, int cap) {
    try {
        const mkload::KvSpec r = mkload::parse_kv(spec, slots);
        for (int w = 0; w < 2; w++)
            for (int s = 0; s < slots; s++) out[w * slots + s] = r.bits[w][s] + 100 * r.rot[w][s];
        return 0;
    } catch (const std::exception & e) {
        snprintf(err, (size_t) cap, "%s", e.what());
        return -1;
    }
}
EXPORT int mkt_win(const char * win, int want_kv, char * err, int cap) {
    try {
        return mkload::parse_kv_win(win, want_kv != 0);
    } catch (const std::exception & e) {
        snprintf(err, (size_t) cap, "%s", e.what());
        return -1;
    }
}
'''


def model(spec):
    """MK_KV's grammar once more: [bits + 100 rotated] of K's slots, then V's; None: refused"""
    out = [8] * (2 * SLOTS)
    for item in spec.strip(" \t\r\n\v\f").split(","):
        if not item:
            continue
        m = re.fullmatch(r"([KV*])(\*|[0-9]*)=([4-8])(r?)", item)
        if not m or (m[2] not in ("", "*") and int(m[2]) >= SLOTS):
            return None
        for w in range(2):
            if m[1] == "*" or m[1] == "KV"[w]:
                for s in range(SLOTS) if m[2] in ("", "*") else [int(m[2])]:
                    out[w * SLOTS + s] = int(m[3]) + 100 * bool(m[4])
    return out


class KvSettingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-kvset-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(cls.dir, "kvset.cpp"), Path(cls.dir, "kvset.dll" if os.name == "nt" else "kvset.so")
        src.write_text(TU, encoding="utf-8")
        line = cmd(src.name, lib.name)
        line[1:1] = [("/I" if os.path.basename(line[0]).lower().startswith("cl") else "-I") + str(ROOT)]
        r = subprocess.run(line, cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(f"{' '.join(line)} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)

    def kv(self, spec):
        out, err = (ctypes.c_int * (2 * SLOTS))(), ctypes.create_string_buffer(512)
        r = self.L.mkt_kv(spec.encode(), SLOTS, out, err, len(err))
        return list(out) if r == 0 else None, err.value.decode()

    def win(self, value, want_kv=True):
        err = ctypes.create_string_buffer(512)
        r = self.L.mkt_win(None if value is None else value.encode(), int(want_kv), err, len(err))
        return r if r >= 0 else None, err.value.decode()

    def test_the_presets(self) -> None:
        for spec, k, v in (("K*=6,V*=5", 6, 5), ("K*=5r,V*=5", 105, 5), ("K*=5r,V*=5 ", 105, 5), ("", 8, 8), ("*=4r", 104, 104),
                           (",,V=6,", 8, 6)):
            self.assertEqual(self.kv(spec), ([k] * SLOTS + [v] * SLOTS, ""), spec)
        got = self.kv("K*=6,K16=8,V3=4r")[0]  # (a later item wins)
        self.assertEqual((got[:SLOTS], got[SLOTS:]), ([6] * 16 + [8], [8] * 3 + [104] + [8] * 13))

    def test_a_typing_error_names_its_item(self) -> None:
        for spec, message in (("garbage", "MK_KV: bad item garbage"), ("K*:6", "MK_KV: bad item K*:6"), ("k*=6", "MK_KV: bad item k*=6"),
                              ("K*=6,V*=9", "MK_KV: expected 4..8 or 4r..8r in V*=9"), ("K*=6x", "MK_KV: expected 4..8 or 4r..8r in K*=6x"),
                              ("K*=", "MK_KV: expected 4..8 or 4r..8r in K*="), ("K17=6", "MK_KV: bad slot in K17=6 (0..16 or *)"),
                              ("K 3=6", "MK_KV: bad slot in K 3=6"), ("K-1=6", "MK_KV: bad slot in K-1=6")):
            got, err = self.kv(spec)
            self.assertIsNone(got, spec)
            self.assertTrue(err.startswith(message), (spec, err))

    def test_random_text_reads_as_the_grammar_says(self) -> None:
        rnd, taken = random.Random(5), 0
        for _ in range(20000):
            if rnd.random() < 0.5:
                spec = "".join(rnd.choice("KV*=,r 0123456789x-") for _ in range(rnd.randrange(12)))
            else:
                spec = ",".join(rnd.choice("KV*") + rnd.choice(("*", "", str(rnd.randrange(20)))) + "=" + rnd.choice("345678899")
                                + rnd.choice(("", "", "r", "rr")) for _ in range(rnd.randrange(1, 4)))
            want = model(spec)
            taken += want is not None
            self.assertEqual(self.kv(spec)[0], want, repr(spec))
        self.assertGreater(taken, 3000)

    def test_the_window(self) -> None:
        for value, want in ((None, 0), ("", 0), ("2048", 2048), (" 2048 ", 2048), ("0", 0), ("-1", 0), (str(1 << 30), 1 << 30)):
            self.assertEqual(self.win(value), (want, ""), value)
            self.assertEqual(self.win(value, want_kv=False), (0, ""), value)
        for want_kv in (True, False):
            self.assertEqual(self.win("2o48", want_kv), (None, "MK_KV_WIN=2o48: expected an integer"))
        over = str((1 << 30) + 1)
        self.assertEqual(self.win(over), (None, f"MK_KV_WIN={over}: at most {1 << 30} positions"))
        self.assertEqual(self.win(over, want_kv=False), (0, ""))  # (ignored with a notice, as every window without MK_KV)


class OrderTests(unittest.TestCase):
    def order(self, name, *texts):
        src = (ROOT / name).read_text(encoding="utf-8")
        at = []
        for t in texts:
            self.assertEqual(src.count(t), 1, f"{name}: {t}")
            at.append(src.index(t))
        self.assertEqual(at, sorted(at), f"{name}: {texts}")

    def test_the_settings_are_read_before_the_weights(self) -> None:
        # (the first read-ahead thread, the CUDA context, the first upload)
        for t in ("mkload::parse_kv(", "mkload::parse_kv_win(", 'mkenv::opt_int("MK_PF_CAP");', "    pf_switches();\n"):
            self.order("loader.cu", t, "pfx.reset(new Prefetch(file, nio, (size_t) 3 << 30));", 'lc.scope("CUDA context")',
                       "upl.start(cuda_dev);")

    def test_the_policy_is_read_before_the_engine_is_built(self) -> None:
        self.order("engine.cu", "Impl::policy_parse(pol, dq4);", "p_ = new Impl(path, ", "if (pol) set_policy(pol);")


if __name__ == "__main__":
    unittest.main()
