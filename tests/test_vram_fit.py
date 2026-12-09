"""The presence / frequency penalty's counts and the KV fit check without a GPU. A penalised request at a -c at the fit's
edge: the load's own statement for the counts (loader.cu) and engine.cu's set_penalty, cut out of the sources into a small
library (a C++ compiler on PATH) whose device allocations fail once the KV cache has taken the memory (a driver without
the CUDA sysmem fallback, Linux): the request allocates nothing, so it succeeds. And the fit check counts the scoring
launches' logits buffer, the one the first scoring launch allocates (logits_alloc), before reading the free memory."""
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
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
constexpr int VOCAB = 1000;
struct Bufs { float * logits; unsigned short * pcnt; };
#define CK(x) (x)
namespace mkl { inline int set_cBs(const void *, size_t, size_t) { return 0; } }
static bool full = false; // (the KV cache has taken the device memory: every later allocation fails)
static int allocs = 0;
struct MKEngine { struct Impl {
    static constexpr int DA_INIT0 = 2;
    Bufs hb{};
    int live_view = 0;
    float pen_pres = 0.f, pen_freq = 0.f;
    template <class T> T * dalloc(size_t n, int = 1) {
        if (full) throw std::runtime_error("out of memory");
        allocs++;
        return new T[n]();
    }
    void mem_mark(const char *) {}
    void load() { // (the load's statement, before the fit check sizes the cache)
@PCNT@
    }
    void set_penalty(float pres, float freq);
}; };
@PEN@
static MKEngine::Impl I;
static std::string msg;
EXPORT int mkt_request(float pres, float freq) { // load, the cache takes the rest, a request with these penalties
    I = MKEngine::Impl{};
    full = false;
    allocs = 0;
    I.load();
    full = true;
    try {
        I.set_penalty(pres, freq);
    } catch (const std::exception & e) {
        msg = e.what();
        return -1;
    }
    return (pres == 0.f && freq == 0.f) || I.hb.pcnt ? 0 : 1;
}
EXPORT int mkt_allocs() { return allocs; }
EXPORT const char * mkt_msg() { return msg.c_str(); }
'''


def _src(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = _src(path)
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_vram_fit.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _pcnt_line():
    """the load's one assignment of hb.pcnt (loader.cu)"""
    found = re.findall(r"^[ \t]*hb\.pcnt = [^;]*;", _src("loader.cu"), re.M)
    if len(found) != 1:
        raise LookupError(f"loader.cu: {len(found)} assignments of hb.pcnt: update tests/test_vram_fit.py")
    return found[0]


def _tu():
    return (TU.replace("@PCNT@", _pcnt_line())
            .replace("@PEN@", _cut("engine.cu", "void MKEngine::Impl::set_penalty(float pres, float freq) {")))


class PenaltyCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-vramfit-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "vramfit.cpp")
            src.write_text(_tu(), encoding="utf-8")
            lib = Path(cls.dir, "vramfit.dll" if os.name == "nt" else "vramfit.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_request.argtypes = [ctypes.c_float, ctypes.c_float]
            cls.L.mkt_msg.restype = ctypes.c_char_p
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_penalised_request_on_a_full_device(self):
        for pres, freq in ((0.5, 0.2), (0.0, 1.0), (1.5, 0.0)):
            with self.subTest(pres=pres, freq=freq):
                rc = self.L.mkt_request(pres, freq)
                self.assertEqual(rc, 0, f"set_penalty({pres}, {freq}) on a full device: {self.L.mkt_msg().decode()}")
                self.assertEqual(self.L.mkt_allocs(), 1, "the counts: one allocation, at load")

    def test_no_penalty(self):
        self.assertEqual(self.L.mkt_request(0.0, 0.0), 0)


class FitCheck(unittest.TestCase):
    def test_counts_before_the_free_memory_is_read(self):
        src = _src("loader.cu")
        i, j = src.find(_pcnt_line()), src.find("CK(cudaMemGetInfo(&fr, &tt));")
        self.assertGreaterEqual(j, 0, "loader.cu: the KV fit check's cudaMemGetInfo not found")
        self.assertLess(i, j, "loader.cu: the penalty counts are allocated after the KV fit check reads the free memory")

    def test_fit_counts_the_logits(self):
        post = re.search(r"const size_t post = ([^;]*);", _src("loader.cu"))
        self.assertIsNotNone(post, "loader.cu: the fit check's post not found")
        self.assertIn("LOGITS_BYTES", post.group(1))
        m = re.search(r"static constexpr size_t LOGITS_BYTES = ([^;]*);", _src("engine_impl.h"))
        self.assertIsNotNone(m, "engine_impl.h: LOGITS_BYTES not found")
        self.assertEqual(m.group(1), "(size_t) MAXT * VOCAB * sizeof(float)")
        # (the counted bytes are logits_alloc's buffer)
        self.assertIn("hb.logits = dalloc<float>((size_t) MAXT * VOCAB);", _cut("engine.cu", "void MKEngine::Impl::logits_alloc() {"))


if __name__ == "__main__":
    unittest.main()
