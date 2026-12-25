"""The presence / frequency penalty's counts and the KV fit check without a GPU. A penalised request at a -c at the fit's
edge: the load's own statement for the counts (loader.cu) and engine.cu's set_penalty, cut out of the sources into a small
library (a C++ compiler on PATH) whose device allocations fail once the KV cache has taken the memory (a driver without
the CUDA sysmem fallback, Linux): the request allocates nothing, so it succeeds. And the fit check counts the scoring
launches' logits buffer, the one the first scoring launch allocates (logits_alloc), before reading the free memory.
The prefill chunk the fit check picks without MK_PF_CAP (engine_impl.h's pf_cap_fit, prefill_host.cu's pf_cap_req and
pf_cap_eff, cut out the same way): 2048 when it fits (with MK_EXACT on a cache without rings: and leaves 1 GiB more), else
1024, 768 or 512; for an MK_EXACT ring cache above 96k 1280 (1920 from 100 SMs on), 1024, 640 or 512; MK_PF_CAP as set
whatever fits, and the ring clamp after either. A refusal names a context that the engine and the launchers then load
(load_checks.h's ctx_hint). The load's MK_KV_WIN rings
(loader.cu, cut out the same way): a window whose every side has 8 bits makes none and is no window."""
import ctypes
import itertools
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


CAP_TU = EXPORT + r'''
#include <algorithm>
#include <cstdlib>
@ENV@
struct MKEngine { struct Impl {
    int pf_cap_req() const;
    int pf_cap_eff(bool ring_ck, int kvrc) const;
@DEF@
@FIT@
}; };
@REQ@
@EFF@
static std::string asked; // (fits' calls: "chunk", "chunk+" for one that must leave another GiB)
EXPORT int mkt_setenv(const char * name, const char * value) { // (the library's own environment: a static runtime has one)
#ifdef _WIN32
    return _putenv_s(name, value ? value : "");
#else
    return value ? setenv(name, value, 1) : unsetenv(name);
#endif
}
EXPORT const char * mkt_asked() { return asked.c_str(); }
// the fit check's steps (loader.cu): pf_cap_def from pf_cap_fit, where the margin leaves scratch for `room` tokens (a GiB:
// 4,200 tokens' scratch), then the chunk pf_init allocates for (pf_cap_eff); -1: an error (an MK_PF_CAP that is no number)
EXPORT int mkt_chunk(int ctx, int ex, int rings, int nsm, int room, int kvrc) {
    asked.clear();
    try {
        MKEngine::Impl I;
        I.pf_cap_def = MKEngine::Impl::pf_cap_fit(mkenv::opt_int("MK_PF_CAP").has_value(), ctx, ex != 0, rings != 0, nsm,
                                                  [&](int c, long long more) {
                                                      asked += (asked.empty() ? "" : " ") + std::to_string(c) + (more ? "+" : "");
                                                      return c + (more == 1ll << 30 ? 4200 : more ? 1 << 30 : 0) <= room;
                                                  });
        return I.pf_cap_eff(ex && rings, kvrc);
    } catch (const std::exception &) {
        return -1;
    }
}
@HINT@
static std::string hint;
EXPORT const char * mkt_hint(long long ctx, const char * kv, const char * win) { return (hint = ctx_hint(ctx, kv, win)).c_str(); }
EXPORT const char * mkt_drafts(int sms, int few, int drafts) { return (hint = draft_hint(sms, few, drafts)).c_str(); }
'''


def _cap_tu():
    defs = re.findall(r"^[ \t]*int pf_cap_def = [^;]*;", _src("engine_impl.h"), re.M)
    if len(defs) != 1:
        raise LookupError(f"engine_impl.h: {len(defs)} declarations of pf_cap_def: update tests/test_vram_fit.py")
    return (CAP_TU.replace("@ENV@", _src("env_num.h").replace("#pragma once", ""))
            .replace("@DEF@", defs[0])
            .replace("@HINT@", _cut("load_checks.h", "inline std::string ctx_hint(") + "\n" + _cut("load_checks.h", "inline std::string draft_hint("))
            .replace("@FIT@", _cut("engine_impl.h", "    template <class Fits> static int pf_cap_fit("))
            .replace("@REQ@", _cut("prefill_host.cu", "int MKEngine::Impl::pf_cap_req() const {"))
            .replace("@EFF@", _cut("prefill_host.cu", "int MKEngine::Impl::pf_cap_eff(bool ring_ck, int kvrc) const {")))


F262K = dict(ctx=262144, ex=1, rings=1, nsm=82, kvrc=3232)  # (preset F / D at the full context: window 2048, 3232 ring rows)


class PfCapChoice(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-pfcap-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "pfcap.cpp")
            src.write_text(_cap_tu(), encoding="utf-8")
            lib = Path(cls.dir, "pfcap.dll" if os.name == "nt" else "pfcap.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_setenv.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            cls.L.mkt_hint.argtypes = [ctypes.c_longlong, ctypes.c_char_p, ctypes.c_char_p]
            for f in (cls.L.mkt_asked, cls.L.mkt_hint, cls.L.mkt_drafts):
                f.restype = ctypes.c_char_p
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def chunk(self, cap=None, room=2048, **kw):
        """(the chunk, the chunks fits was asked about) with MK_PF_CAP = cap (None: unset) and scratch room for `room`"""
        a = {**F262K, **kw}
        self.assertEqual(self.L.mkt_setenv(b"MK_PF_CAP", None if cap is None else cap.encode()), 0)
        try:
            c = self.L.mkt_chunk(a["ctx"], a["ex"], a["rings"], a["nsm"], room, a["kvrc"])
            return c, self.L.mkt_asked().decode()
        finally:
            self.L.mkt_setenv(b"MK_PF_CAP", None)

    def test_a_ring_cache_above_96k(self):
        for room in (2048, 1280):
            self.assertEqual(self.chunk(room=room), (1280, "1280"), room)
        self.assertEqual(self.chunk(ctx=96001), (1280, "1280"))
        self.assertEqual(self.chunk(cap=""), (1280, "1280"))  # (empty: unset, as the launchers and env_num.h read it)
        self.assertEqual(self.chunk(room=1279), (1024, "1280 1024"))
        self.assertEqual(self.chunk(room=1024), (1024, "1280 1024"))
        self.assertEqual(self.chunk(room=1023), (640, "1280 1024 640"))
        self.assertEqual(self.chunk(room=640), (640, "1280 1024 640"))
        self.assertEqual(self.chunk(room=639), (512, "1280 1024 640"))
        self.assertEqual(self.chunk(room=0), (512, "1280 1024 640"))  # (nothing fits: the check refuses at 512)

    def test_a_ring_cache_above_96k_on_a_wider_gpu(self):
        self.assertEqual(self.chunk(nsm=99), (1280, "1280"))
        for nsm in (100, 128):
            self.assertEqual(self.chunk(nsm=nsm), (1920, "1920"))
            self.assertEqual(self.chunk(nsm=nsm, room=1919), (1024, "1920 1024"))
            self.assertEqual(self.chunk(nsm=nsm, room=700), (640, "1920 1024 640"))
        self.assertEqual(self.chunk(nsm=128, kvrc=1312), (1280, "1920"))  # (the ring clamp)

    def test_a_cache_without_rings(self):
        for ctx in (4096, 96000, 120000, 176000, 262144):
            for nsm in (82, 128):
                kw = dict(ctx=ctx, rings=0, nsm=nsm)
                self.assertEqual(self.chunk(room=6248, **kw), (2048, "2048+"), kw)
                self.assertEqual(self.chunk(room=6247, **kw), (1024, "2048+ 1024"), kw)  # (it fits, but takes the last free GiB)
                self.assertEqual(self.chunk(room=1023, **kw), (768, "2048+ 1024 768"), kw)
                self.assertEqual(self.chunk(room=767, **kw), (512, "2048+ 1024 768"), kw)
                self.assertEqual(self.chunk(room=0, **kw), (512, "2048+ 1024 768"), kw)

    def test_2048_whenever_it_fits_elsewhere(self):
        # (MK_EXACT off, whose rows depend on the chunk; a ring cache of up to 96k positions, which has the room)
        for kw in (dict(ex=0), dict(ex=0, rings=0), dict(ex=0, ctx=4096), dict(ctx=96000), dict(ctx=4096)):
            self.assertEqual(self.chunk(room=2048, **kw), (2048, "2048"), kw)
            self.assertEqual(self.chunk(room=2047, **kw), (1024, "2048 1024"), kw)
            self.assertEqual(self.chunk(room=0, **kw), (512, "2048 1024 768"), kw)

    def test_the_smallest_chunk_is_the_same_everywhere(self):
        """a refusal's context is computed beside the chunk that did not fit: the one any smaller context can fall back to"""
        for ctx, ex, rings, nsm in itertools.product((4096, 96000, 96001, 262144), (0, 1), (0, 1), (82, 128)):
            self.assertEqual(self.chunk(room=0, ctx=ctx, ex=ex, rings=rings, nsm=nsm)[0], 512)

    def test_the_advice_names_the_launchers_argument(self):
        sh = "scripts\\serve.bat" if os.name == "nt" else "scripts/serve.sh"
        hint = lambda *a: self.L.mkt_hint(*a).decode()  # noqa: E731
        self.assertEqual(hint(88064, b"", b""), f"-c 88064 fits (with the launcher: {sh} 8080 88064)")
        self.assertEqual(hint(210944, b"K*=5r,V*=5", b"2048"), f"-c 210944 fits (with the launcher: {sh} 8080 210944)")
        self.assertEqual(hint(160768, b"K*=5r,V*=5", b"2048"),  # (where the launchers would take q8_0, which needs more)
                         f"-c 160768 fits (with the launcher: {sh} 8080 160768, with MK_KV=K*=5r,V*=5 and MK_KV_WIN=2048 set)")
        self.assertEqual(hint(160768, b"V*=5", b""), f"-c 160768 fits (with the launcher: {sh} 8080 160768, with MK_KV=V*=5 set)")
        self.assertEqual(hint(0, b"", b""), "no context fits next to the weights")
        self.assertEqual(self.L.mkt_drafts(72, 50, 4).decode(),
                         ". With up to 4 drafts it runs on this GPU: -d 4, or MK_DRAFT=4 for the launchers")
        self.assertEqual(self.L.mkt_drafts(46, 50, 4).decode(), "; with up to 4 drafts it needs 50")
        for name in ("serve.sh", "serve.bat"):  # (from where on they pick a preset themselves)
            self.assertRegex(_src(f"scripts/{name}"), r"(-gt|GTR) 176000\b")

    def test_an_explicit_cap_keeps_its_meaning(self):
        for cap, want in (("1024", 1024), ("2048", 2048), ("640", 640), ("1300", 1280), ("64", 128), ("4096", 2048)):
            for room in (2048, 0):
                self.assertEqual(self.chunk(cap=cap, room=room), (want, ""), (cap, room))
        self.assertEqual(self.chunk(cap="abc"), (-1, ""))  # (env_num.h's error, as before)

    def test_the_ring_clamp_applies_after(self):
        # a window of up to 640 positions: rings of 1312 rows, which an MK_EXACT chunk must not pass (pf_cap_eff)
        self.assertEqual(self.chunk(cap="2048", kvrc=1312), (1280, ""))
        self.assertEqual(self.chunk(ctx=32768, kvrc=1312), (1280, "2048"))  # (the default 2048, clamped as before)
        self.assertEqual(self.chunk(kvrc=1312), (1280, "1280"))
        self.assertEqual(self.chunk(cap="2048", kvrc=1312, ex=0), (2048, ""))


RING_TU = EXPORT + r'''
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
typedef short __half;
constexpr int N_ATT_SLOTS = 17, NKV = 4, HD = 256, MAXD = 8, ATP = 32, ATT_BUCKET = 640;
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
namespace mkenv { static int all = 0; static int env_int(const char *, int) { return all; } }
static std::string OUT;
static bool mk_verbose() { return false; }
#define fprintf(f, ...) (OUT = "said", std::fprintf(f, __VA_ARGS__))
static size_t bytes = 0;
template <class T> static T * dalloc(size_t n) {
    static T x;
    bytes += n * sizeof(T);
    return &x;
}
static struct { int kvwin, kvrc, kvb[2][N_ATT_SLOTS]; int8_t * kvrp[2][N_ATT_SLOTS]; __half * kvrs[2][N_ATT_SLOTS]; } hb;
// the rings of a cache of these bits per side (kb: K, vb: V; slot5: K's bits of slot 5) with MK_KV_WIN = kv_win; out: kvwin,
// kvrc, the sides with a ring, whether the load said something, the bytes counted and taken
EXPORT void mkt_rings(int kv_win, int kb, int vb, int slot5, int win_all, long long * out) {
    hb = {};
    bytes = 0;
    OUT.clear();
    mkenv::all = win_all;
    for (int s = 0; s < N_ATT_SLOTS; s++) hb.kvb[0][s] = s == 5 ? slot5 : kb, hb.kvb[1][s] = vb;
    const int kv_slots = N_ATT_SLOTS;
    size_t ring_bytes = 0;
    const auto kv_oom = [&](const MKCudaError & e, const char *) { return e; };
@RINGS@
    long long n = 0;
    for (int w = 0; w < 2; w++)
        for (int s = 0; s < N_ATT_SLOTS; s++) n += hb.kvrp[w][s] != nullptr;
    out[0] = hb.kvwin, out[1] = hb.kvrc, out[2] = n, out[3] = !OUT.empty(), out[4] = (long long) ring_bytes, out[5] = (long long) bytes;
}
'''


class WindowRings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-rings-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "rings.cpp")
        src.write_text(RING_TU.replace("@RINGS@", _cut("loader.cu", "        if (kv_win > 0) {\n            hb.kvwin = kv_win;")),
                       encoding="utf-8")
        lib = Path(cls.dir, "rings.dll" if os.name == "nt" else "rings.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)

    def rings(self, win, kb, vb, slot5=None, win_all=0):
        out = (ctypes.c_longlong * 6)()
        self.L.mkt_rings(win, kb, vb, kb if slot5 is None else slot5, win_all, out)
        self.assertEqual(out[4], out[5], "the rings' bytes as counted and as allocated")
        return list(out[:4])

    def test_a_window_without_a_low_bit_side_is_no_window(self):
        self.assertEqual(self.rings(2048, 8, 8), [0, 0, 0, 1])  # (and the load says that it ignores MK_KV_WIN)

    def test_a_low_bit_side_has_its_ring(self):
        self.assertEqual(self.rings(2048, 5, 5), [2048, 3232, 34, 0])
        self.assertEqual(self.rings(640, 8, 5), [640, 1312, 17, 0])
        self.assertEqual(self.rings(2048, 8, 8, slot5=4), [2048, 3232, 1, 0])
        self.assertEqual(self.rings(2048, 8, 8, win_all=1), [2048, 3232, 34, 0])  # (MK_KV_WIN_ALL: the q8 sides too)
        self.assertEqual(self.rings(0, 5, 5), [0, 0, 0, 0])


class FitCheck(unittest.TestCase):
    def test_counts_before_the_free_memory_is_read(self):
        src = _src("loader.cu")
        i, j = src.find(_pcnt_line()), src.find("CK(cudaMemGetInfo(&fr, &tt));")
        self.assertGreaterEqual(j, 0, "loader.cu: the KV fit check's cudaMemGetInfo not found")
        self.assertLess(i, j, "loader.cu: the penalty counts are allocated after the KV fit check reads the free memory")

    def test_the_chunk_is_picked_from_the_free_memory(self):
        # (the free memory read, then pf_cap_def from pf_cap_fit by what leaves the margin, then the chunk pf_init takes,
        # whose scratch the check counts)
        src = _src("loader.cu")
        at = [src.find(s) for s in (
            "CK(cudaMemGetInfo(&fr, &tt));",
            "pf_cap_def = pf_cap_fit(cap_set, ctx, ex, ring_b > 0, nsm,",
            "[&](int c, long long more) { return avail - (long long) (fit_b + post_at(c)) >= margin + more; });",
            "const int chunk = pf_cap_eff(ex && ring_b > 0, (int) rc);",
            "const size_t post = post_at(chunk);",
            "const long long left = avail - (long long) (fit_b + post);")]
        self.assertTrue(all(i >= 0 for i in at), f"loader.cu: a step of the fit check's chunk not found: {at}")
        self.assertEqual(at, sorted(at), "loader.cu: the fit check's chunk steps are out of order")

    def test_fit_counts_the_logits(self):
        post = re.search(r"const auto post_at = \[&\]\(int c\) \{\s*return ([^;]*);", _src("loader.cu"))
        self.assertIsNotNone(post, "loader.cu: the fit check's post_at not found")
        self.assertIn("LOGITS_BYTES", post.group(1))
        self.assertIn("pf_scratch_bytes(c, ex)", post.group(1))
        m = re.search(r"static constexpr size_t LOGITS_BYTES = ([^;]*);", _src("engine_impl.h"))
        self.assertIsNotNone(m, "engine_impl.h: LOGITS_BYTES not found")
        self.assertEqual(m.group(1), "(size_t) MAXT * VOCAB * sizeof(float)")
        # (the counted bytes are logits_alloc's buffer)
        self.assertIn("hb.logits = dalloc<float>((size_t) MAXT * VOCAB);", _cut("engine.cu", "void MKEngine::Impl::logits_alloc() {"))


if __name__ == "__main__":
    unittest.main()
