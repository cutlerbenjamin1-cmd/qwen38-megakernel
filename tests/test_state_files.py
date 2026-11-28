"""The secret rule of the four places that record the MK_* environment, without a GPU: state_files.cu's secret_name (the
state-file key, cut out of the source into a small library: a C++ compiler on PATH), scripts/gate.sh's MANIFEST env loop
(bash), and recorded_env of scripts/exactness.py and scripts/l2_sweep.py. A variable with KEY, TOKEN, SECRET, PASS or
PASSWORD as one of the _-separated words of its name is never recorded, every other MK_* variable is, and no variable the
engine reads has such a name (the state-file key keeps every setting that can change a prefill)."""
import ctypes
import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
# name -> is it a secret's
NAMES = {"MK_API_KEY": True, "MK_CLIENT_KEY": True, "MK_HF_TOKEN": True, "MK_DB_PASSWORD": True, "MK_PASS": True,
         "MK_Db_Secret": True, "MK_KEY": True, "MK_IMAGE_MAX_TOKENS": False, "MK_VIDEO_MAX_TOKENS": False,
         "MK_KEEP_WARM_S": False, "MK_MONKEY": False, "MK_KEYS": False, "MK_KV": False, "MK_PF_CAP": False}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cut(src, head):
    """the function starting at the line that begins with head, through its closing brace"""
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{head!r} not found: the source changed, update tests/test_state_files.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{head!r}: no closing brace")


def _engine_names():
    """every MK_* name in the engine's C / C++ / CUDA sources (what it reads, and the state-file key's skip prefixes)"""
    files = [p for p in ROOT.iterdir() if p.suffix in (".cu", ".cuh", ".cpp", ".h")] + list((ROOT / "vision").glob("*.[ch]*"))
    return {m for p in files for m in re.findall(r'"(MK_[A-Za-z0-9_]*)', p.read_text(encoding="utf-8", errors="replace"))}


def _secret_lib(d):
    """state_files.cu's secret_name as a shared library (None: no compiler on PATH)"""
    fn = _cut((ROOT / "state_files.cu").read_text(encoding="utf-8"), "static bool secret_name(const char * e) {")
    src = Path(d, "secret.cpp")
    src.write_text("#include <cctype>\n#include <string>\n" + fn + "\n#ifdef _WIN32\n__declspec(dllexport)\n#endif\n"
                   'extern "C" int mkt_secret(const char * e) { return secret_name(e); }\n', encoding="utf-8")
    lib = Path(d, "secret.dll" if os.name == "nt" else "secret.so")
    for cxx in ("cl", "g++", "clang++") if os.name == "nt" else ("c++", "g++", "clang++"):
        exe = shutil.which(cxx)
        if not exe:
            continue
        if cxx == "cl":
            cmd = [exe, "/nologo", "/EHsc", "/LD", src.name, "/Fe" + lib.name]
        else:
            cmd = [exe, "-O1", "-std=c++14", "-shared", src.name, "-o", lib.name] + (["-static"] if os.name == "nt" else ["-fPIC"])
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout}{r.stderr}")
        L = ctypes.CDLL(str(lib))
        L.mkt_secret.argtypes = [ctypes.c_char_p]
        L.mkt_secret.restype = ctypes.c_int
        return L
    return None


class StateFileKey(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-state-")
        try:
            cls.lib = _secret_lib(cls.dir)
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise
        if cls.lib is None:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise unittest.SkipTest("no C++ compiler on PATH (c++ / g++ / clang++; Windows: cl, g++, clang++)")

    @classmethod
    def tearDownClass(cls) -> None:
        import _ctypes
        (_ctypes.FreeLibrary if os.name == "nt" else _ctypes.dlclose)(cls.lib._handle)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def secret(self, entry):
        return bool(self.lib.mkt_secret(entry.encode()))

    def test_a_secret_name_is_left_out_of_the_key(self):
        for name, want in NAMES.items():
            self.assertEqual(self.secret(f"{name}=x"), want, name)
            self.assertEqual(self.secret(name), want, name)  # (an entry without a value)
        self.assertFalse(self.secret("MK_KV=KEY_TOKEN_SECRET"))  # (the value is not looked at)
        self.assertFalse(self.secret("MK_KV==KEY"))

    def test_no_variable_the_engine_reads_is_left_out(self):
        hit = sorted(n for n in _engine_names() if self.secret(n + "=1"))
        self.assertEqual(hit, [], "engine variables the state-file key would leave out")


class Recorders(unittest.TestCase):
    def env(self):
        return {**{n: "v-" + n for n in NAMES}, "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CAPI_NO_X": "1"}

    def kept(self, got):
        return {n for n in NAMES if n in got}

    def test_exactness_and_l2_sweep_record_no_secret(self):
        want = {n for n, s in NAMES.items() if not s}
        for name in ("exactness", "l2_sweep"):
            m = _script(name)
            with mock.patch.dict(os.environ, self.env(), clear=True):
                got = m.recorded_env()
            self.assertEqual(self.kept(got), want, name)
            self.assertEqual(list(got), sorted(got), name)
            self.assertTrue(all(k.startswith("MK_") for k in got), name)
            self.assertEqual(got["MK_KV"], "v-MK_KV")

    @unittest.skipIf(os.name == "nt", "gate.sh runs in bash (Linux / WSL)")
    def test_the_gate_manifest_records_no_secret(self):
        src = (ROOT / "scripts" / "gate.sh").read_text(encoding="utf-8")
        m = re.search(r"^secret=.*?^done$", src, re.S | re.M)
        self.assertIsNotNone(m, "gate.sh's MANIFEST env loop not found: update tests/test_state_files.py")
        r = subprocess.run(["bash", "-c", m.group(0) + '\nprintf "%s" "$mkenv"'], capture_output=True, text=True,
                           env=self.env(), timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = dict(e.split("=", 1) for e in r.stdout.split())
        self.assertEqual(self.kept(got), {n for n, s in NAMES.items() if not s})
        self.assertEqual(got["CAPI_NO_X"], "1")
        self.assertNotIn("MK_API_KEY", r.stdout)
        self.assertNotIn("v-MK_CLIENT_KEY", r.stdout)


if __name__ == "__main__":
    unittest.main()
