"""Engine host paths that only an error, a side request or a non-default setting reaches, cut out of the sources into a
small library (a C++ compiler on PATH) with recording stubs for the CUDA calls: ck_pool.cu's ck_alloc (the checkpoint
slots' memory kind, MK_CK_DEVICE / MK_CK_SLOTS through env_num.h) and ck_issue_restore up to its first copy, host_store.cu's
sw_need (the side request's copies of the kept sequence), engine.cu's reset (after a prefill cut short) and prefill_host.cu's
MK_ATTN_S8 reader."""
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
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaHostAllocMapped = 2, cudaEventDisableTiming = 2, cudaMemcpyHostToDevice = 1 };
#define CK(x) (void) (x)
static int host_left = INT_MAX; // (pinned allocations that succeed before one fails)
static cudaError_t mk_host_alloc(void ** p, size_t n, unsigned) {
    if (host_left-- <= 0) return cudaErrorMemoryAllocation;
    *p = calloc(1, n);
    return cudaSuccess;
}
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static cudaError_t cudaHostGetDevicePointer(void ** d, void * h, unsigned) {
    *d = h;
    return cudaSuccess;
}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t * e, unsigned) {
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
constexpr int MAXD = 8, D = 64, H_RING = 16, NVH = 2;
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
    struct Blob { size_t used = 0; };
    static constexpr size_t CK_NS = 64, CK_NC = 16, CK_NH = 8;
    static constexpr int SW_BLK = 1024;
    std::vector<CkSlot> ck;
    int ck_rs_slot = -1, ck_rs_src = -1, kv_top = 0, attn_s8 = 1;
    bool sw_on = false, sw_broken = false, memlog = false, stale_replay = false, stale_pcnt = false, put_ok = true;
    int sw_hi = 0, sw_rhi = 0, sw_top = 0;
    double sw_ms_out = 0;
    Blob sw_blob;
    struct { int kvwin = 0, kvrc = 0; float *dstate = nullptr, *h_hist = nullptr; Ctl * ctl = nullptr; int * cnt = nullptr; } hb;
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
    void ck_alloc();
    void ck_issue_restore();
    void sw_need(int X, bool rings_all = false);
    void reset();
    void s8_read();
}; };
@ALLOC@
@RESTORE@
@SWNEED@
@RESET@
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
    I.reset();
}
EXPORT int mkt_after_reset() { return I.kv_top == 0 && I.ck_rs_slot == -1; }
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
    alloc = _cut(pool, "void MKEngine::Impl::ck_alloc() {", "ck_pool.cu", upto="    pin_max = ")
    alloc = alloc[:alloc.rindex("\n    pin_max = ")] + "\n}"  # (the slots: the loop and what comes before it)
    return (TU.replace("@ENVNUM@", (ROOT / "env_num.h").read_text(encoding="utf-8"))
            .replace("@ALLOC@", alloc)
            .replace("@RESTORE@", _cut(pool, "void MKEngine::Impl::ck_issue_restore() {", "ck_pool.cu", upto="    ring_snap_guard();"))
            .replace("@SWNEED@", _cut(store, "void MKEngine::Impl::sw_need(int X, bool rings_all) {", "host_store.cu"))
            .replace("@RESET@", _cut(eng, "void MKEngine::Impl::reset() {", "engine.cu"))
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
