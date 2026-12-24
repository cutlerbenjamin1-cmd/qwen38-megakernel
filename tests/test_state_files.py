"""State files and the MK_* environment records, without a GPU.
- The secret rule of the four places that record the MK_* environment: state_files.cu's secret_name (the state-file key,
  cut out of the source into a small library: a C++ compiler on PATH), scripts/gate.sh's MANIFEST env loop (bash), and
  recorded_env of scripts/exactness.py and scripts/l2_sweep.py. A variable with KEY, TOKEN, SECRET, PASS, PASSWORD, APIKEY,
  PASSWD, PWD, AUTH, CREDENTIAL or CREDENTIALS as one of the _-separated words of its name is never recorded, every
  other MK_* variable is, and no variable the engine reads has such a name (the state-file key keeps every setting that
  can change a prefill).
- state_files.cu's st_save / st_load, cut out of the source with memcpy for the CUDA copies (POSIX): a saved file restores
  every region byte for byte; a flipped byte or a zeroed piece of the payload fails its checksum before anything reaches
  the "device"; a short file or another key is a miss; files are the owner's (0600, a new directory 0700); a stale temp
  name that links elsewhere is replaced, not written through; in a side request st_load first saves every window ring
  slot."""
import ctypes
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# name -> is it a secret's
NAMES = {"MK_API_KEY": True, "MK_CLIENT_KEY": True, "MK_HF_TOKEN": True, "MK_DB_PASSWORD": True, "MK_PASS": True,
         "MK_Db_Secret": True, "MK_KEY": True, "MK_IMAGE_MAX_TOKENS": False, "MK_VIDEO_MAX_TOKENS": False,
         "MK_KEEP_WARM_S": False, "MK_MONKEY": False, "MK_KEYS": False, "MK_KV": False, "MK_PF_CAP": False,
         "MK_APIKEY": True, "MK_DB_PASSWD": True, "MK_PWD": True, "MK_AUTH": True, "MK_CREDENTIAL": True,
         "MK_CREDENTIALS": True, "MK_AUTHOR": False}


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
    """state_files.cu's secret_name as a shared library (None: no usable compiler on PATH)"""
    cmd = compiler(d)
    if cmd is None:
        return None
    fn = _cut((ROOT / "state_files.cu").read_text(encoding="utf-8"), "static bool secret_name(const char * e) {")
    src = Path(d, "secret.cpp")
    src.write_text(EXPORT + "#include <cctype>\n#include <string>\n" + fn +
                   '\nEXPORT int mkt_secret(const char * e) { return secret_name(e); }\n', encoding="utf-8")
    lib = Path(d, "secret.dll" if os.name == "nt" else "secret.so")
    r = subprocess.run(cmd(src.name, lib.name), cwd=d, capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
    L = ctypes.CDLL(str(lib))
    L.mkt_secret.argtypes = [ctypes.c_char_p]
    L.mkt_secret.restype = ctypes.c_int
    return L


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
            raise unittest.SkipTest(NO_CXX)

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.lib)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def secret(self, entry):
        return bool(self.lib.mkt_secret(entry.encode()))

    def test_a_secret_name_is_left_out_of_the_key(self):
        for name, want in NAMES.items():
            self.assertEqual(self.secret(f"{name}=x"), want, name)
            self.assertEqual(self.secret(name), want, name)  # (an entry without a value)
        self.assertFalse(self.secret("MK_KV=KEY_TOKEN_SECRET"))  # (the value is not looked at)
        self.assertFalse(self.secret("MK_KV==KEY"))

    def test_words_without_a_separator_mark_a_secret_too(self):
        for w in ("APIKEY", "PASSWD", "PWD", "AUTH", "CREDENTIAL", "CREDENTIALS"):
            for name in (f"MK_{w}", f"MK_X_{w}", f"MK_{w}_FILE", f"MK_X_{w.lower()}"):
                self.assertTrue(self.secret(name + "=x"), name)
        for name in ("MK_AUTHOR", "MK_APIKEYS", "MK_CWD", "MK_PWDS"):  # (whole words only)
            self.assertFalse(self.secret(name + "=x"), name)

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


# the harness around state_files.cu's st_save / st_load (@WDHASH@, @PIECE@, @SAVE@, @LOAD@: cut from the sources)
RT_TU = r'''
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>
enum { cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice };
static int cudaMemcpy(void * d, const void * s, size_t n, int) { memcpy(d, s, n); return 0; }
static int cudaDeviceSynchronize() { return 0; }
static int cudaGetLastError() { return 0; }
#define CK(x) (void) (x)
namespace mkl { static void st_warm(int, unsigned long long) {} }
using lclk = std::chrono::steady_clock;
static double lsec(lclk::time_point t) { return std::chrono::duration<double>(lclk::now() - t).count(); }
@ENVNUM@
@WDHASH@
@PIECE@
struct MKEngine { struct Impl {
    std::string st_dir;
    double st_s = 0;
    int kv_top = 0, nsm = 1;
    std::vector<std::vector<char>> dev; // (the "device" regions)
    std::vector<std::pair<char *, size_t>> st_regions(int) {
        std::vector<std::pair<char *, size_t>> r;
        for (auto & v : dev) r.push_back({v.data(), v.size()});
        return r;
    }
    int sw_rings = -1; // (the last sw_need's rings_all)
    void sw_need(int, bool rings_all = false) { sw_rings = rings_all; }
    int noted_lo = -1, noted_hi = -1; // (the last kv_note's rows)
    void kv_note(int a, int b) { noted_lo = a, noted_hi = b; }
    double wd_long() const { return 0.0; } // (the watchdog's waits: nothing runs on a device here)
    void wait_all(const char *, double) {}
    void st_save(const std::string & path, const std::string & key, int hend);
    bool st_load(const std::string & path, const std::string & key, int hend);
}; };
@SAVE@
@LOAD@
static bool zero(const MKEngine::Impl & I) {
    for (auto & v : I.dev)
        for (char c : v)
            if (c) return false;
    return true;
}
int main(int, char ** argv) {
    MKEngine::Impl I;
    I.st_dir = argv[1];
    const std::string path = I.st_dir + "/x.mks", key = "mkstate test";
    // regions below, at and above a checksum piece, across the save's 64 MiB buffer, and a short tail
    for (size_t n : {(size_t) 1000, ST_PIECE, ST_PIECE + 3, ((size_t) 64 << 20) + 17, (size_t) 8}) {
        std::vector<char> v(n);
        for (size_t i = 0; i < n; i++) v[i] = (char) ((i * 2654435761u >> 11) ^ n);
        I.dev.push_back(v);
    }
    const auto ref = I.dev;
    auto clear = [&] { for (auto & v : I.dev) std::fill(v.begin(), v.end(), 0); };
    auto save = [&] { I.dev = ref; I.st_save(path, key, 7); };
    auto poke = [&](long off, int whence, size_t zeros) { // (flip one byte, or zero some)
        FILE * f = fopen(path.c_str(), "r+b");
        fseek(f, off, whence);
        if (zeros) {
            std::vector<char> z(zeros);
            fwrite(z.data(), 1, zeros, f);
        } else {
            const int c = fgetc(f);
            fseek(f, -1, SEEK_CUR);
            fputc(c ^ 1, f);
        }
        fclose(f);
    };
    save();
    struct stat st{}, sd{};
    stat(path.c_str(), &st);
    stat(argv[1], &sd);
    printf("mode %o %o\n", (unsigned) (st.st_mode & 0777), (unsigned) (sd.st_mode & 0777));
    clear();
    bool got = I.st_load(path, key, 7);
    printf("restored %d %d\n", got, I.dev == ref);
    printf("side_rings %d\n", I.sw_rings);
    printf("noted %d %d\n", I.noted_lo, I.noted_hi);
    clear();
    poke(-(long) (ST_PIECE + 100), SEEK_END, 0);
    got = I.st_load(path, key, 7);
    printf("flipped %d %d\n", got, zero(I));
    save();
    clear();
    poke(1 << 18, SEEK_SET, ST_PIECE);
    got = I.st_load(path, key, 7);
    printf("zeroed %d %d\n", got, zero(I));
    save();
    printf("short %d\n", truncate(path.c_str(), st.st_size - 8) == 0 && I.st_load(path, key, 7));
    save();
    printf("other_key %d\n", I.st_load(path, key + "x", 7));
    const std::string tmp = path + ".tmp" + std::to_string(getpid()), victim = I.st_dir + "/victim";
    FILE * f = fopen(victim.c_str(), "w");
    fputs("keep", f);
    fclose(f);
    const int linked = symlink(victim.c_str(), tmp.c_str()) == 0;
    save();
    char vb[8] = {};
    f = fopen(victim.c_str(), "r");
    const size_t vn = fread(vb, 1, 7, f);
    fclose(f);
    got = I.st_load(path, key, 7);
    printf("linked_tmp %d %.*s %d\n", linked, (int) vn, vb, got);
}
'''


def _roundtrip_tu():
    src = (ROOT / "state_files.cu").read_text(encoding="utf-8")
    piece = re.search(r"^static const size_t ST_PIECE = .*$", src, re.M)
    if piece is None:
        raise LookupError("state_files.cu: no ST_PIECE line: the source changed, update tests/test_state_files.py")
    wd = _cut("\n" + (ROOT / "loader.cuh").read_text(encoding="utf-8"), "inline unsigned long long wd_hash(")
    return (RT_TU.replace("@ENVNUM@", (ROOT / "env_num.h").read_text(encoding="utf-8")).replace("@WDHASH@", wd)
            .replace("@PIECE@", piece.group(0))
            .replace("@SAVE@", _cut(src, "void MKEngine::Impl::st_save(")).replace("@LOAD@", _cut(src, "bool MKEngine::Impl::st_load(")))


@unittest.skipIf(os.name == "nt", "the harness uses POSIX files (mmap, modes, symlinks); the Windows branch is main's check")
class StateFileRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-state-rt-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, exe = Path(cls.dir, "rt.cpp"), Path(cls.dir, "rt")
        src.write_text(_roundtrip_tu(), encoding="utf-8")
        r = subprocess.run(cmd(src, exe, shared=False), capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src, exe, shared=False))} failed:\n{r.stdout}{r.stderr}")
        r = subprocess.run([str(exe), str(Path(cls.dir, "states"))], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"the harness failed ({r.returncode}):\n{r.stdout}{r.stderr}")
        cls.out, cls.log = dict(ln.split(" ", 1) for ln in r.stdout.splitlines()), r.stderr

    def test_a_saved_state_restores_byte_for_byte(self):
        self.assertEqual(self.out["restored"], "1 1", self.log)
        self.assertIn("state file restored", self.log)

    def test_a_side_request_keeps_every_ring_slot(self):
        # st_regions restores every MK_KV_WIN ring slot, so the kept sequence's must all be saved first (rings_all)
        self.assertEqual(self.out["side_rings"], "1", self.log)

    def test_a_load_notes_the_rows_it_writes(self):
        # (a parked conversation's or the shadow's rows there differ from the device's then: park / unpark copy them)
        self.assertEqual(self.out["noted"], "0 7", self.log)

    def test_a_damaged_payload_is_a_miss_before_any_copy(self):
        self.assertEqual(self.out["flipped"], "0 1", self.log)  # (refused, every region still zero)
        self.assertEqual(self.out["zeroed"], "0 1", self.log)
        self.assertEqual(self.log.count("is damaged: its checksum does not match (rewriting it)"), 2, self.log)

    def test_a_short_file_or_another_key_is_a_miss(self):
        self.assertEqual(self.out["short"], "0", self.log)
        self.assertEqual(self.out["other_key"], "0", self.log)

    def test_files_are_the_owners(self):
        self.assertEqual(self.out["mode"], "600 700", self.log)

    def test_a_stale_temp_link_is_not_written_through(self):
        self.assertEqual(self.out["linked_tmp"], "1 keep 1", self.log)


if __name__ == "__main__":
    unittest.main()
