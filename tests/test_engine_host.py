"""Engine host paths that only an error, a side request or a non-default setting reaches, cut out of the sources into a
small library (a C++ compiler on PATH) with recording stubs for the CUDA calls: ck_pool.cu's ck_alloc (the checkpoint
slots' memory kind, MK_CK_DEVICE / MK_CK_SLOTS through env_num.h) and ck_issue_restore up to its first copy, host_store.cu's
sw_need (the side request's copies of the kept sequence) and its store of pinned chunks (blob_put / blob_get, a put the
budget stops, chunks returned and trimmed), engine.cu's reset (after a prefill cut short), emb_reserve (no page-locked
memory for the image rows) and logits_alloc, prefill_host.cu's MK_ATTN_S8 reader; and what a CUDA call that fails between
an allocation and its use leaves behind."""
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
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
// the environment the cut code reads (env_num.h's getenv): this table (mkt_env)
static std::map<std::string, std::string> ENV;
static const char * mkt_getenv(const char * n) {
    const auto i = ENV.find(n);
    return i == ENV.end() ? nullptr : i->second.c_str();
}
#define getenv mkt_getenv
@ENVNUM@
#undef getenv
// the calls the cut code makes, in order (mkt_log)
static std::string LOG;
static void note(const std::string & s) { LOG += s + " "; }
typedef int cudaError_t;
typedef void * cudaEvent_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaHostAllocDefault = 0, cudaHostAllocMapped = 2, cudaEventDisableTiming = 2,
       cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
#define CK(x) do { if ((x) != cudaSuccess) throw std::runtime_error("a CUDA call failed"); } while (0)
static int host_left = INT_MAX; // (pinned allocations that succeed before one fails)
static int host_live = 0;       // (pinned blocks not freed)
static int ok_left = INT_MAX;   // (calls of fails() that succeed before one fails: one, then they work again)
static cudaError_t fails() { return ok_left-- == 0 ? cudaErrorMemoryAllocation : cudaSuccess; }
static cudaError_t mk_host_alloc(void ** p, size_t n, unsigned) {
    if (host_left-- <= 0) return cudaErrorMemoryAllocation;
    *p = calloc(1, n);
    host_live++;
    return cudaSuccess;
}
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static cudaError_t cudaHostGetDevicePointer(void ** d, void * h, unsigned) {
    if (const cudaError_t e = fails()) return e;
    *d = h;
    return cudaSuccess;
}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t * e, unsigned) {
    if (const cudaError_t f = fails()) return f;
    *e = nullptr;
    return cudaSuccess;
}
static cudaError_t cudaMemset(void *, int, size_t) {
    note("memset");
    return cudaSuccess;
}
static cudaError_t cudaMemcpy(void *, const void *, size_t, int) {
    note("memcpy");
    return cudaSuccess;
}
// ("device" memory is host memory here: an async copy is a memcpy, noted with its direction and size)
static cudaError_t cudaMemcpyAsync(void * d, const void * s, size_t n, int kind, int) {
    memcpy(d, s, n);
    note((kind == cudaMemcpyDeviceToHost ? "d2h " : "h2d ") + std::to_string(n));
    return cudaSuccess;
}
static cudaError_t mk_host_free(void * p) noexcept {
    if (p) host_live--;
    free(p);
    return cudaSuccess;
}
struct PBufs { int cap = 128; float * emb = nullptr; };
namespace mkl {
static cudaError_t set_cP(const void *, size_t) {
    note("set_cP");
    return fails();
}
static float * kernel_logits = nullptr; // (cB's copy of hb.logits)
static cudaError_t set_cBs(const void * p, size_t n, size_t) {
    if (const cudaError_t e = fails()) return e;
    memcpy(&kernel_logits, p, n);
    return cudaSuccess;
}
}
constexpr int MAXD = 8, MAXT = 8, VOCAB = 32, D = 64, H_RING = 16, NVH = 2;
struct Bufs { int kvwin = 0, kvrc = 0; float *dstate = nullptr, *h_hist = nullptr; struct Ctl * ctl = nullptr; int * cnt = nullptr; float * logits = nullptr; };
struct Ctl { int n, tok[MAXD]; };
struct MKEngine { struct Impl {
    struct CkSlot {
        void * mem = nullptr;
        bool dmem = false;
        float *dstate = nullptr, *conv = nullptr, *hhist = nullptr;
        float * hdev = nullptr;
        cudaEvent_t ev = nullptr;
        bool ring_ok = false;
    };
@BLOB@
    size_t hs_chunk = 64, hs_budget = 0, hs_alloc = 0;
@CAP@
    std::vector<char *> hs_free;
    void shadow_drop() {} // (no shadow here: tests/test_park_copies.py)
    char * hs_take();
    char * hs_new();
    void hs_release(Blob & b);
    void hs_trim();
    bool blob_put(Blob & b, const void * src, size_t n, bool host);
    void blob_get(const Blob & b);
    static constexpr size_t CK_NS = 64, CK_NC = 16, CK_NH = 8;
    static constexpr int SW_BLK = 1024;
    std::vector<CkSlot> ck;
    int ck_rs_slot = -1, ck_rs_src = -1, kv_top = 0, attn_s8 = 1;
    bool sw_on = false, sw_broken = false, memlog = false, stale_replay = false, stale_pcnt = false, put_ok = true;
    bool keep_live = true, live_void = false;
    int sw_hi = 0, sw_rhi = 0, sw_top = 0;
    double sw_ms_out = 0;
    Blob sw_blob;
    Bufs hb;
    int live_view = 0;
    void mem_mark(const char *) {}
    void logits_alloc();
    Ctl hctl{};
    template <class T> T * dalloc(size_t n, int = 1) {
        note("dalloc");
        return static_cast<T *>(calloc(n, sizeof(T)));
    }
    double wd_long() const { return 0.0; }
    void wait_all(const char *, double) {}
    void wait_device(const char *, double) {}
    bool kv_put(Blob &, int a, int b) {
        note("kv_put " + std::to_string(a) + " " + std::to_string(b));
        return put_ok;
    }
    bool ring_put(Blob &, int a, int b) {
        note("ring_put " + std::to_string(a) + " " + std::to_string(b));
        return put_ok;
    }
    void ck_wait_restore() { note("ck_wait_restore"); }
    void ck_guard_state() { note("ck_guard_state"); }
    void stg_drain() { note("stg_drain"); }
    void ring_snap_guard() { note("ring_snap_guard"); }
    size_t ck_block_bytes() const { return (CK_NS + CK_NC + CK_NH) * 4; }
    PBufs hp{};
    float * emb_host = nullptr;
    size_t emb_cap = 0;
    void pf_init() {}
    void emb_reserve();
    void * ck_first = nullptr;
    bool ck_pin_first();
    void ck_alloc();
    void ck_issue_restore();
    void sw_need(int X, bool rings_all = false);
    void reset();
    void s8_read();
}; };
@FIRST@
@ALLOC@
@RESTORE@
@RESET@
@EMB@
@LOGITS@
@STORE@
void MKEngine::Impl::s8_read() {
@S8@
}
static MKEngine::Impl I;
EXPORT void mkt_env(const char * name, const char * value) {
    if (value) ENV[name] = value;
    else ENV.erase(name);
}
EXPORT void mkt_log(char * out, int cap) {
    snprintf(out, (size_t) cap, "%s", LOG.c_str());
    LOG.clear();
}
// ck_alloc with `host` pinned allocations succeeding: the slot count (-1: refused, the message in err)
EXPORT int mkt_ck_alloc(int host, char * err, int cap) {
    I = MKEngine::Impl{};
    host_left = host;
    try {
        I.ck_alloc();
    } catch (const std::exception & e) {
        snprintf(err, (size_t) cap, "%s", e.what());
        return -1;
    }
    for (const auto & s : I.ck) // (a slot's parts lie in its block, and kernels address its h ring in it or mapped)
        if (s.dstate != s.mem || s.conv != s.dstate + I.CK_NS || s.hhist != s.conv + I.CK_NC || s.hdev != s.hhist) return -2;
    return (int) I.ck.size();
}
EXPORT int mkt_ck_dmem(int i) { return I.ck[i].dmem; }
// the load's order: the first block ahead of the KV fit check (its answer: 1 pinned, 0 the check counts a device slot), then
// ck_alloc; `host` pinned allocations succeed before the fit check, `later` after it. Returns the answer * 100 + the slots
EXPORT int mkt_ck_load(int host, int later) {
    I = MKEngine::Impl{};
    host_left = host;
    const bool pinned = I.ck_pin_first();
    const void * first = I.ck_first;
    host_left = later;
    I.ck_alloc();
    if (I.ck_first || (pinned && I.ck[0].mem != first)) return -1; // (ck_alloc takes that block)
    return pinned * 100 + (int) I.ck.size();
}
// a side request's state: the kept sequence's top row, the window ring's slots (0: no ring), rows / slots saved so far
EXPORT void mkt_side(int on, int top, int kvrc, int hi, int rhi) {
    I = MKEngine::Impl{};
    I.sw_on = on, I.sw_top = top, I.hb.kvwin = kvrc > 0, I.hb.kvrc = kvrc, I.sw_hi = hi, I.sw_rhi = rhi;
    LOG.clear();
}
EXPORT void mkt_sw_need(int X, int rings_all) { I.sw_need(X, rings_all != 0); }
EXPORT int mkt_saved(int ring) { return ring ? I.sw_rhi : I.sw_hi; }
// a restore from a slot holding the rings (MK_EXACT + MK_KV_WIN) or not; the slot it then reads from (ck_rs_src)
EXPORT int mkt_restore(int ring_ok) {
    I.ck.assign(1, {});
    I.ck[0].ring_ok = ring_ok != 0;
    I.ck_rs_slot = 0;
    I.ck_issue_restore();
    return I.ck_rs_src * 10 + (I.ck_rs_slot + 1);
}
EXPORT void mkt_reset() {
    I.kv_top = 77;
    I.ck_rs_slot = 3;
    I.live_void = true;
    I.reset();
}
EXPORT int mkt_after_reset() { return I.kv_top == 0 && I.ck_rs_slot == -1 && !I.live_void; }
EXPORT void mkt_keep_live(int on) { I.keep_live = on != 0; }
EXPORT void mkt_emb_open() {
    I = MKEngine::Impl{};
    LOG.clear();
}
// an image prompt's buffer with `host` pinned allocations left: its floats (-1: refused, the message in err)
EXPORT int mkt_emb(int host, char * err, int cap) {
    host_left = host;
    try {
        I.emb_reserve();
    } catch (const std::exception & e) {
        snprintf(err, (size_t) cap, "%s", e.what());
        return -1;
    }
    return (int) I.emb_cap;
}
// an image prompt's buffer (emb_reserve) or a scoring launch's (logits_alloc) with the CUDA call after `ok` others failing:
// whether the call threw, + 2 when the engine then takes the buffer for ready; the next call works
EXPORT int mkt_emb_fail(int ok) {
    I = MKEngine::Impl{};
    ok_left = ok;
    int r = 0;
    try {
        I.emb_reserve();
    } catch (const std::exception &) {
        r = 1 + 2 * (I.emb_cap != 0);
    }
    ok_left = INT_MAX;
    I.emb_reserve();
    return I.emb_cap == (size_t) 2 * 128 * 64 && I.hp.emb == I.emb_host ? r : -1;
}
EXPORT int mkt_logits_fail(int ok) {
    I = MKEngine::Impl{};
    mkl::kernel_logits = nullptr;
    ok_left = ok;
    int r = 0;
    try {
        I.logits_alloc();
    } catch (const std::exception &) {
        r = 1 + 2 * (I.hb.logits != nullptr);
    }
    ok_left = INT_MAX;
    I.logits_alloc();
    return I.hb.logits && I.hb.logits == mkl::kernel_logits ? r : -1;
}
// ck_alloc with the CUDA call after `ok` others failing: the pinned blocks no slot of the pool holds, which ck_free would
// not free (-1: nothing failed)
EXPORT int mkt_ck_fail(int ok) {
    I = MKEngine::Impl{};
    host_left = INT_MAX;
    const int before = host_live;
    ok_left = ok;
    bool threw = false;
    try {
        I.ck_alloc();
    } catch (const std::exception &) {
        threw = true;
    }
    ok_left = INT_MAX;
    int held = 0;
    for (const auto & s : I.ck) held += s.mem != nullptr && !s.dmem;
    return threw ? host_live - before - held : -1;
}
// a host store of chunks of `chunk` bytes, `budget` of them at most, and an empty blob
static MKEngine::Impl::Blob B;
EXPORT void mkt_store(int chunk, int budget) {
    I = MKEngine::Impl{};
    I.hs_chunk = (size_t) chunk, I.hs_budget = (size_t) chunk * budget;
    host_left = INT_MAX;
    B = MKEngine::Impl::Blob{};
    LOG.clear();
}
EXPORT int mkt_put(const void * src, int n, int host) { return I.blob_put(B, src, (size_t) n, host != 0); }
EXPORT void mkt_get() { I.blob_get(B); }
EXPORT void mkt_release() { I.hs_release(B); }
EXPORT void mkt_budget(int chunks) {
    I.hs_budget = I.hs_chunk * chunks;
    I.hs_trim();
}
// chunks and items of the blob, its bytes, the store's allocated bytes and free chunks
EXPORT void mkt_blob(long long * out) {
    out[0] = (long long) B.chunks.size(), out[1] = (long long) B.items.size(), out[2] = (long long) B.used;
    out[3] = (long long) I.hs_alloc, out[4] = (long long) I.hs_free.size();
}
// prefill_host.cu's MK_ATTN_S8 reader: the value taken (-1: refused, the message in err)
EXPORT int mkt_s8(char * err, int cap) {
    I = MKEngine::Impl{};
    try {
        I.s8_read();
    } catch (const std::exception & e) {
        snprintf(err, (size_t) cap, "%s", e.what());
        return -1;
    }
    return I.attn_s8;
}
'''


def _cut(src, head, what, upto=None):
    """head's definition in src through its closing brace; upto: only through the first line after head that starts with
    it, then a closing brace (the function's beginning)"""
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{what}: {head!r} not found: the source changed, update tests/test_engine_host.py")
    if upto is not None:
        j = src.find("\n" + upto, i + 1)
        if j < 0:
            raise LookupError(f"{what}: no line {upto!r} in {head!r}: the source changed, update tests/test_engine_host.py")
        return src[i + 1:src.index("\n", j + 1)] + "\n}"
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{what}: {head!r}: no closing brace")


def _tu():
    pool = (ROOT / "ck_pool.cu").read_text(encoding="utf-8")
    store = (ROOT / "host_store.cu").read_text(encoding="utf-8")
    eng = (ROOT / "engine.cu").read_text(encoding="utf-8")
    pre = (ROOT / "prefill_host.cu").read_text(encoding="utf-8")
    impl = (ROOT / "engine_impl.h").read_text(encoding="utf-8")
    blob = re.search(r"^( *)struct Blob \{\n.*?^\1\};", impl, re.M | re.S)
    if blob is None:
        raise LookupError("engine_impl.h: no struct Blob: the source changed, update tests/test_engine_host.py")
    store = "\n".join(_cut(store, head, "host_store.cu") for head in (
        "char * MKEngine::Impl::hs_take() {", "char * MKEngine::Impl::hs_new() {", "void MKEngine::Impl::hs_release(Blob & b) {",
        "void MKEngine::Impl::hs_trim() {", "bool MKEngine::Impl::blob_put(Blob & b, const void * src, size_t n, bool host) {",
        "void MKEngine::Impl::blob_get(const Blob & b) {", "void MKEngine::Impl::sw_need(int X, bool rings_all) {"))
    alloc = _cut(pool, "void MKEngine::Impl::ck_alloc() {", "ck_pool.cu", upto="    pin_max = ")
    alloc = alloc[:alloc.rindex("\n    pin_max = ")] + "\n}"  # (the slots: the loop and what comes before it)
    return (TU.replace("@ENVNUM@", (ROOT / "env_num.h").read_text(encoding="utf-8"))
            .replace("@BLOB@", blob.group(0))
            .replace("@CAP@", "\n".join(re.findall(r"^ *[^/\n]*\b(?:hs_most =|HS_AGAIN\{|hs_again\{|hs_short\(\) const|hs_cap\(\) const).*$",
                                                   impl, re.M)))
            .replace("@FIRST@", _cut(pool, "bool MKEngine::Impl::ck_pin_first() {", "ck_pool.cu"))
            .replace("@ALLOC@", alloc)
            .replace("@RESTORE@", _cut(pool, "void MKEngine::Impl::ck_issue_restore() {", "ck_pool.cu", upto="    ring_snap_guard();"))
            .replace("@STORE@", store)
            .replace("@RESET@", _cut(eng, "void MKEngine::Impl::reset() {", "engine.cu"))
            .replace("@EMB@", _cut(eng, "void MKEngine::Impl::emb_reserve() {", "engine.cu"))
            .replace("@LOGITS@", _cut(eng, "void MKEngine::Impl::logits_alloc() {", "engine.cu"))
            .replace("@S8@", _cut(pre, '    if (const auto e = mkenv::opt_int("MK_ATTN_S8")) {', "prefill_host.cu")))


class EngineHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-host-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "host.cpp")
        src.write_text(_tu(), encoding="utf-8")
        lib = Path(cls.dir, "host.dll" if os.name == "nt" else "host.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)
        cls.L.mkt_env.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        cls.L.mkt_ck_alloc.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        cls.L.mkt_s8.argtypes = [ctypes.c_char_p, ctypes.c_int]
        cls.L.mkt_emb.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]

    def env(self, **kw):
        for k, v in kw.items():
            self.L.mkt_env(k.encode(), None if v is None else v.encode())

    def log(self):
        buf = ctypes.create_string_buffer(4096)
        self.L.mkt_log(buf, len(buf))
        return buf.value.decode().split()

    def alloc(self, host=1 << 30, **env):
        self.env(MK_CK_DEVICE=None, MK_CK_SLOTS=None, MK_EXACT=None)
        self.env(**env)
        err = ctypes.create_string_buffer(512)
        n = self.L.mkt_ck_alloc(host, err, len(err))
        self.assertNotEqual(n, -2, "a slot's parts are not laid out in its block")
        kinds = [self.L.mkt_ck_dmem(i) for i in range(max(n, 0))]
        return n, kinds, err.value.decode()

    # ---- ck_alloc ----
    def test_host_checkpoints_by_default_and_their_count(self):
        self.assertEqual(self.alloc()[:2], (8, [0] * 8))
        self.assertEqual(self.alloc(MK_CK_SLOTS="3")[:2], (3, [0] * 3))
        self.assertEqual(self.alloc(MK_CK_SLOTS="0", MK_CK_DEVICE="0")[:2], (1, [0]))  # (at least one)
        self.assertNotIn("dalloc", self.log())

    def test_a_device_checkpoint_is_marked_so_a_restore_copies_device_to_device(self):
        # MK_CK_DEVICE, blanks around it taken as env_num.h takes every MK_* number; ck_issue_restore picks the copy kind
        # from dmem
        for v in ("1", " 1 ", "2"):
            self.assertEqual(self.alloc(MK_CK_DEVICE=v)[:2], (1, [1]), v)
        self.assertIn("dalloc", self.log())
        # no pinned memory at all: one checkpoint in device memory, marked as such
        self.assertEqual(self.alloc(host=0)[:2], (1, [1]))
        # pinned memory for two: those two, on the host
        self.assertEqual(self.alloc(host=2)[:2], (2, [0, 0]))

    def test_the_fit_check_knows_a_device_checkpoint_before_it_is_made(self):
        self.env(MK_CK_DEVICE=None, MK_CK_SLOTS="3", MK_EXACT=None)
        big = 1 << 30
        for host, later, want, dmem in ((big, big, 103, 0), (1, 0, 101, 0), (0, 0, 1, 1), (0, big, 3, 0)):
            self.assertEqual(self.L.mkt_ck_load(host, later), want, (host, later))
            self.assertEqual(self.L.mkt_ck_dmem(0), dmem)
        src = (ROOT / "loader.cu").read_text(encoding="utf-8")
        at = [src.index(s) for s in ("const bool ckd = mkenv::env_int(\"MK_CK_DEVICE\", 0) != 0 || !ck_pin_first();",
                                     "(ckd ? ck_block_bytes() + 16 : 0)", "CK(cudaMemGetInfo(&fr, &tt));", "\n        ck_alloc();")]
        self.assertEqual(at, sorted(at))

    def test_a_cuda_call_that_fails_leaves_no_block_outside_the_pool(self):
        # (a load that stops there frees the pool's slots: a caller that goes on would else lose 174 MiB of locked memory)
        self.env(MK_CK_DEVICE=None, MK_CK_SLOTS="3", MK_EXACT=None)
        self.assertEqual([self.L.mkt_ck_fail(ok) for ok in range(7)], [0] * 6 + [-1])  # (two calls a slot)

    def test_a_malformed_setting_stops_the_load(self):
        for v in ("1x", "yes", "0.5"):
            n, _, err = self.alloc(MK_CK_DEVICE=v)
            self.assertEqual(n, -1, v)
            self.assertIn("MK_CK_DEVICE=" + v, err)

    def test_mk_attn_s8_takes_0_or_1_and_stops_the_load_on_another_value(self):
        # docs/CONFIGURATION.md: "Another value stops the load"; blanks around a value are taken, unset is the default
        err = ctypes.create_string_buffer(512)
        for v, want in ((None, 1), ("0", 0), (" 1 ", 1), ("", 1), ("2", -1), ("1x", -1), ("-1", -1)):
            self.env(MK_ATTN_S8=v)
            self.assertEqual(self.L.mkt_s8(err, len(err)), want, repr(v))
        self.env(MK_ATTN_S8=None)
        self.assertIn("MK_ATTN_S8", err.value.decode())

    # ---- sw_need, ck_issue_restore (a side request keeps the sequence it interrupts) ----
    def test_the_side_request_copies_the_rows_a_writer_reaches(self):
        self.L.mkt_side(1, 5000, 0, 0, 0)
        self.L.mkt_sw_need(100, 0)  # (rows < 100 + MAXD, rounded up to the copy step)
        self.assertEqual(self.log(), ["kv_put", "0", "1024", "ring_put", "0", "0"])
        self.L.mkt_sw_need(900, 0)  # (already saved)
        self.assertEqual(self.log(), [])
        self.L.mkt_sw_need(4999, 0)  # (no further than the kept sequence)
        self.assertEqual(self.log(), ["kv_put", "1024", "5000", "ring_put", "0", "0"])
        self.L.mkt_side(0, 5000, 0, 0, 0)  # (no side request)
        self.L.mkt_sw_need(100, 1)
        self.assertEqual(self.log(), [])

    def test_a_writer_of_ring_slots_only_saves_no_rows(self):
        # sw_need(0, true): every window ring slot, and no row of the kept sequence
        self.L.mkt_side(1, 5000, 2048, 0, 0)
        self.L.mkt_sw_need(0, 1)
        self.assertEqual(self.log(), ["kv_put", "0", "0", "ring_put", "0", "2048"])
        self.assertEqual((self.L.mkt_saved(0), self.L.mkt_saved(1)), (0, 2048))

    def test_a_restore_inside_a_side_request_saves_the_rings_it_overwrites(self):
        # a checkpoint holding the window rings (MK_EXACT + MK_KV_WIN) writes every ring slot when restored
        self.L.mkt_side(1, 5000, 2048, 0, 0)
        self.assertEqual(self.L.mkt_restore(1), 0 * 10 + 0)  # (the restore reads slot 0; none is left to issue)
        self.assertEqual(self.log(), ["kv_put", "0", "0", "ring_put", "0", "2048", "ring_snap_guard"])
        self.L.mkt_side(1, 5000, 2048, 0, 0)
        self.L.mkt_restore(0)  # (a slot without rings: nothing to save)
        self.assertEqual(self.log(), ["ring_snap_guard"])

    def test_a_kept_sequence_without_its_live_state_saves_no_ring_slot(self):
        # (MK_STORE_LIVE=0: it comes back at a checkpoint, which holds the rings)
        self.L.mkt_side(1, 5000, 2048, 0, 0)
        self.L.mkt_keep_live(0)
        self.L.mkt_sw_need(100, 0)
        self.assertEqual(self.log(), ["kv_put", "0", "1024", "ring_put", "0", "0"])
        self.assertEqual(self.L.mkt_restore(1), 0)
        self.assertEqual(self.log(), ["ring_snap_guard"])
        self.assertEqual((self.L.mkt_saved(0), self.L.mkt_saved(1)), (1024, 0))

    # ---- emb_reserve ----
    def test_no_page_locked_memory_for_the_image_rows_is_a_refusal(self):
        # (a failed device call would make the C API reset the sequence; nothing of it has changed here)
        err = ctypes.create_string_buffer(512)
        self.L.mkt_emb_open()
        self.assertEqual(self.L.mkt_emb(0, err, len(err)), -1)
        self.assertIn("no page-locked host memory for the image rows", err.value.decode())
        self.assertEqual(self.log(), [])
        self.assertEqual(self.L.mkt_emb(1, err, len(err)), 2 * 128 * 64)  # (the next image prompt asks again)
        self.assertEqual(self.log(), ["set_cP"])
        self.assertEqual(self.L.mkt_emb(0, err, len(err)), 2 * 128 * 64)  # (kept)

    def test_a_buffer_the_kernels_do_not_know_is_not_ready(self):
        # (the call after the allocation fails: the engine asks again, not a kernel through a null or freed address)
        self.assertEqual([self.L.mkt_emb_fail(ok) for ok in range(3)], [1, 1, 0])  # (the device address, cP's copy)
        self.assertEqual([self.L.mkt_logits_fail(ok) for ok in range(2)], [1, 0])  # (cB's copy)

    # ---- the host store ----
    def blob(self):
        out = (ctypes.c_longlong * 5)()
        self.L.mkt_blob(out)
        return dict(zip(("chunks", "items", "used", "alloc", "free"), list(out)))

    def test_a_blob_gives_back_every_item_across_chunk_boundaries(self):
        # device and host items of sizes around the 64-byte chunk, put in order and read back after their sources changed
        self.L.mkt_store(64, 100)
        sizes, hosts = (10, 100, 64, 1, 200, 63, 65), (0, 1, 0, 1, 0, 0, 1)
        bufs = [(ctypes.c_ubyte * n)(*[(7 * i + n) & 0xff for i in range(n)]) for n in sizes]
        want = [bytes(b) for b in bufs]
        for b, n, h in zip(bufs, sizes, hosts):
            self.assertEqual(self.L.mkt_put(b, n, h), 1)
        st = self.blob()
        self.assertEqual((st["items"], st["used"], st["chunks"]), (7, sum(sizes), -(-sum(sizes) // 64)))
        self.assertEqual(sum(int(x) for x in self.log()[1::2]), sum(n for n, h in zip(sizes, hosts) if not h))  # (d2h bytes)
        for b in bufs:
            ctypes.memset(b, 0, len(b))
        self.L.mkt_get()
        self.assertEqual([bytes(b) for b in bufs], want)
        # (the device items come back by async copies on stream 0, one per chunk piece)
        calls = self.log()
        self.assertEqual(set(calls[0::2]), {"h2d"})
        self.assertEqual(sum(int(x) for x in calls[1::2]), sum(n for n, h in zip(sizes, hosts) if not h))

    def test_a_put_the_budget_stops_keeps_its_chunks_with_the_blob(self):
        # 3 chunks of 64 bytes: a 100-byte item fits, the second stops in the third chunk; its partial item and the chunks
        # stay with the blob (sw_ck_take rolls the item back; hs_release returns the chunks)
        self.L.mkt_store(64, 3)
        a, b = (ctypes.c_ubyte * 100)(), (ctypes.c_ubyte * 100)()
        self.assertEqual(self.L.mkt_put(a, 100, 1), 1)
        self.assertEqual(self.L.mkt_put(b, 100, 1), 0)
        self.assertEqual(self.blob(), {"chunks": 3, "items": 2, "used": 192, "alloc": 192, "free": 0})
        self.L.mkt_release()
        self.assertEqual(self.blob(), {"chunks": 0, "items": 0, "used": 0, "alloc": 192, "free": 3})
        self.assertEqual(self.L.mkt_put(a, 100, 1), 1)  # (the free chunks first: nothing allocated)
        self.assertEqual(self.blob()["alloc"], 192)
        self.L.mkt_release()
        self.L.mkt_budget(1)  # (a budget cut frees the chunks above it)
        self.assertEqual(self.blob()["alloc"], 64)

    # ---- reset ----
    def test_reset_waits_for_a_failed_prefills_copies_before_it_clears_the_state(self):
        # a prefill cut short by an error leaves staged checkpoint copies and ring snapshots running on ck_sv, which a
        # later end save's scratch copies and a state file's load do not wait for; an issued restore still writes the state
        self.L.mkt_reset()
        calls = self.log()
        self.assertTrue(self.L.mkt_after_reset())
        for c in ("ck_wait_restore", "stg_drain", "ring_snap_guard"):
            self.assertIn(c, calls)
        self.assertLess(calls.index("ck_wait_restore"), calls.index("memset"), calls)


if __name__ == "__main__":
    unittest.main()
