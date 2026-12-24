"""The watchdog without a GPU: engine.cu's wait_event, loader.cuh's Uploader::wait_done and capi.cpp's keep-warm Warmer, cut
out of the sources into a small library (a C++ compiler on PATH) with watchdog.h, on a virtual clock and a GPU whose work
takes a given time. A device that never finishes ends the process with code 3 soon after the limit; a healthy one never
does, wherever in the wait the process is stopped (the GPU goes on) or the PC sleeps (the GPU stands still too)."""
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
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
typedef long long ll;
static std::map<std::string, std::string> ENV; // (what env_num.h's getenv reads: mkt_limit)
static const char * mkt_getenv(const char * n) {
    const auto i = ENV.find(n);
    return i == ENV.end() ? nullptr : i->second.c_str();
}
// the clock the cut code reads, in virtual nanoseconds: the stubs below and its sleeps move it, nothing else
static std::atomic<ll> NOW{0};
struct Exit { int code; };  // (thrown for the process's end)
struct Unbounded {};        // (thrown when a wait passed END: it has no limit)
static ll END = LLONG_MAX;
static std::string OUT; // (the messages)
namespace std {
namespace chrono {
struct mkt_clock {
    typedef nanoseconds duration;
    typedef duration::rep rep;
    typedef duration::period period;
    typedef chrono::time_point<mkt_clock> time_point;
    static constexpr bool is_steady = true;
    static time_point now() { return time_point(duration(NOW.load())); }
};
}
namespace this_thread {
template <class D> void mkt_sleep(const D & d) { NOW += chrono::duration_cast<chrono::nanoseconds>(d).count(); }
}
[[noreturn]] inline void mkt_exit(int code) { throw Exit{code}; }
}
using std::mkt_exit;
static void mk_win_sleep_us(unsigned us) { NOW += us * 1000LL; }
static int mkt_printf(FILE *, const char * f, ...) {
    char b[1024];
    va_list a;
    va_start(a, f);
    vsnprintf(b, sizeof b, f, a);
    va_end(a);
    OUT += b;
    return 0;
}
// ---- the GPU: work queued at T0 ends once it ran for NEED (< 0: never) ----
typedef int cudaError_t;
typedef int * cudaEvent_t;
typedef int * cudaStream_t;
enum { cudaSuccess = 0, cudaErrorNotReady = 600, cudaHostAllocMapped = 2, cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2,
       cudaEventBlockingSync = 1 };
static thread_local int last_err = 0;
static std::atomic<ll> T0{0}, NEED{0}, ASLEEP{0}, POLLS{0};
static ll COST = 1000;                    // one poll takes this long
static ll STOP_AT = 0, STOP_NS = 0;       // after poll STOP_AT was answered (from 1; 0: none) the process does not run for STOP_NS
static int SLEEP = 0;                     // ... and neither does the GPU
static bool gpu_done() { return NEED >= 0 && NOW - T0 - ASLEEP >= NEED; }
static void stop_now() {
    NOW += STOP_NS;
    if (SLEEP) ASLEEP += STOP_NS;
}
static cudaError_t cudaEventQuery(cudaEvent_t) {
    NOW += COST;
    if (NOW > END) throw Unbounded{};
    const bool done = gpu_done();
    if (++POLLS == STOP_AT) stop_now();
    if (done) return cudaSuccess;
    return last_err = cudaErrorNotReady;
}
static cudaError_t cudaEventSynchronize(cudaEvent_t) {
    if (NEED < 0) throw Unbounded{};
    NOW = std::max(NOW.load(), T0 + ASLEEP + NEED);
    return cudaSuccess;
}
static cudaError_t cudaPeekAtLastError() { return last_err; }
static cudaError_t cudaGetLastError() {
    const int e = last_err;
    last_err = 0;
    return e;
}
static const char * cudaGetErrorString(cudaError_t) { return "error"; }
#define CK(x) (void) (x)
[[noreturn]] static void mk_cuda_fail(cudaError_t, const char *, const char *, int) { throw std::runtime_error("cuda"); }
#define getenv mkt_getenv
@ENVNUM@
#undef getenv
#define steady_clock mkt_clock
#define sleep_for mkt_sleep
#define _Exit mkt_exit
#define _exit mkt_exit
#define fprintf mkt_printf
#define fflush(f) (void) (f)
@WATCHDOG@
// ---- engine.cu ----
struct MKEngine { struct Impl {
    double wd_spin_s = 0.25;
    int wd_T = 0, wd_mode = 0;
    long launches_seen = 0;
    struct { int n = 0, dn_c = 0; } hctl;
    void wait_event(cudaEvent_t ev, const char * what, double limit);
};
    static std::atomic<int> launches;
    static int warm_launch(void *, const unsigned *, double ms, int, int, int) { // (the kernel ends by itself after ms)
        launches++;
        T0 = NOW.load(), NEED = (ll) (ms * 1e6), ASLEEP = 0;
        return cudaGetLastError();
    }
};
std::atomic<int> MKEngine::launches{0};
@WAIT@
// ---- loader.cuh: the upload worker's copy ends as the GPU's work does; it reports it in the loader's next wait ----
typedef std::chrono::steady_clock lclk;
static double lsec(lclk::time_point t0) { return std::chrono::duration<double>(lclk::now() - t0).count(); }
struct Uploader {
    std::mutex mu;
    uint64_t queued = 1, done = 0;
    double wd_s = 0;
    struct Cv {
        Uploader & u;
        template <class L, class P> void wait(L &, P pred) {
            while (!pred()) {
                if (NEED < 0) throw Unbounded{};
                NOW += 1000000;
                if (gpu_done()) u.done = 1;
            }
        }
        template <class L, class D> void wait_for(L &, const D & d) {
            if (gpu_done()) u.done = 1;
            else NOW += std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
            if (++POLLS == STOP_AT) stop_now();
        }
    } cvd{*this};
@UPLOAD@
};
// ---- capi.cpp ----
static cudaError_t mk_host_alloc(void ** p, size_t n, unsigned) {
    *p = calloc(1, n);
    return cudaSuccess;
}
static void mk_host_free(void * p) { free(p); }
static cudaError_t cudaHostGetDevicePointer(void ** d, void * h, unsigned) {
    *d = h;
    return cudaSuccess;
}
static cudaError_t cudaGetDevice(int * d) { return *d = 0; }
static cudaError_t cudaSetDevice(int) { return cudaSuccess; }
static cudaError_t cudaStreamCreateWithFlags(cudaStream_t * s, unsigned) {
    *s = nullptr;
    return cudaSuccess;
}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t * e, unsigned) {
    *e = nullptr;
    return cudaSuccess;
}
static cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
static void cudaEventDestroy(cudaEvent_t) {}
static void cudaStreamDestroy(cudaStream_t) {}
template <class F> static void exc_what(F f) { f("exception"); }
@WARM@
#undef steady_clock
#undef sleep_for

static void gpu(double need, double cost, int stop_at, double stop, int asleep, double end) {
    NOW = T0 = 1000000000LL, ASLEEP = 0, POLLS = 0;
    NEED = need < 0 ? -1 : (ll) (need * 1e9);
    COST = (ll) (cost * 1e9), STOP_AT = stop_at, STOP_NS = (ll) (stop * 1e9), SLEEP = asleep;
    END = end > 0 ? NOW + (ll) (end * 1e9) : LLONG_MAX;
    OUT.clear();
    last_err = 0;
}
// one wait for work of `need` seconds (< 0: it never ends) under `limit`, polls of `cost` seconds; after its poll number
// stop_at the process is stopped for `stop` seconds (asleep: the GPU too). which: 0 wait_event, 1 wait_done, 2 the warm
// thread's wait, 3 pause. Returns 0: the wait returned, 3: the process's exit code, -1: no end in sight; out: the seconds
// it took, its polls
EXPORT int mkt_wait(int which, double limit, double need, double cost, int stop_at, double stop, int asleep, double end, double * out) {
    gpu(need, cost, stop_at, stop, asleep, end);
    const ll t = NOW;
    int r = 0;
    try {
        if (which == 0) {
            MKEngine::Impl().wait_event(nullptr, "a test", limit);
        } else if (which == 1) {
            Uploader u;
            u.wd_s = limit;
            std::unique_lock<std::mutex> l(u.mu);
            u.wait_done(l, [&] { return u.done >= 1; });
        } else {
            unsigned word = 0;
            Warmer w(1.0, WarmLoad{}, limit);
            struct Clear { Warmer & w; ~Clear() { w.inflight_ = false, w.stop_h_ = nullptr; } } clear{w};
            w.inflight_ = true;
            w.stop_h_ = &word;
            if (which == 2) w.wait_kernel(nullptr, 0.0, 50.0);
            else w.pause();
            if (which == 3 && word != 1) r = -2;
        }
    } catch (const Exit & e) {
        r = e.code;
    } catch (const Unbounded &) {
        r = -1;
    }
    out[0] = (double) (NOW - t) * 1e-9;
    out[1] = (double) POLLS;
    return r;
}
EXPORT const char * mkt_out() { return OUT.c_str(); }
EXPORT int mkt_last_error() { return last_err; }
// a window of the keep-warm load: the kernels it launched, the seconds until it was over, polls; 0: the load is off
EXPORT int mkt_window(double seconds, double limit, double * out) {
    gpu(0, 1e-6, 0, 0, 0, 0);
    MKEngine::launches = 0;
    const ll t = NOW;
    Warmer w(seconds, WarmLoad{}, limit);
    w.arm();
    for (int k = 0; k < 10000; k++) { // (the thread's own time is virtual: it is over at once)
        {
            std::lock_guard<std::mutex> lk(w.m_);
            if (!w.armed_) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    out[0] = MKEngine::launches, out[1] = (double) (NOW - t) * 1e-9, out[2] = (double) POLLS;
    return w.on();
}
// mk_new's limit for the load with MK_WATCHDOG = value (null: unset)
EXPORT double mkt_limit(const char * value) {
    if (value) ENV["MK_WATCHDOG"] = value;
    else ENV.erase("MK_WATCHDOG");
    return mkwd::limit_long(mkwd::limit_env());
}
'''
EVENT, UPLOAD, WARM, PAUSE = range(4)


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_watchdog.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _header(name):
    """the header's text without its includes of other headers of the tree"""
    return re.sub(r'(?m)^#(include "|pragma once).*$', "", (ROOT / name).read_text(encoding="utf-8"))


def _tu():
    warm = _cut("capi.cpp", "class Warmer {").replace("  private:", "  public:")
    return (TU.replace("@ENVNUM@", _header("env_num.h")).replace("@WATCHDOG@", _header("watchdog.h"))
            .replace("@WAIT@", _cut("engine.cu", "void MKEngine::Impl::wait_event("))
            .replace("@UPLOAD@", _cut("loader.cuh", "    template <class P> void wait_done("))
            .replace("@WARM@", _cut("capi.cpp", "struct WarmLoad {") + ";\n" + warm + ";"))


class Watchdog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-wd-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "wd.cpp")
        src.write_text(_tu(), encoding="utf-8")
        lib = Path(cls.dir, "wd.dll" if os.name == "nt" else "wd.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)
        d = ctypes.c_double
        cls.L.mkt_wait.argtypes = [ctypes.c_int, d, d, d, ctypes.c_int, d, ctypes.c_int, d, ctypes.POINTER(d)]
        cls.L.mkt_window.argtypes = [d, d, ctypes.POINTER(d)]
        cls.L.mkt_out.restype = ctypes.c_char_p
        cls.L.mkt_limit.restype = d
        cls.L.mkt_limit.argtypes = [ctypes.c_char_p]

    def wait(self, which, limit, need, cost=1e-6, stop_at=0, stop=0.0, asleep=0, end=0.0):
        """(what ended the wait, its seconds, its polls)"""
        out = (ctypes.c_double * 2)()
        r = self.L.mkt_wait(which, limit, need, cost, stop_at, stop, asleep, end, out)
        return r, out[0], int(out[1])

    def test_a_device_that_never_finishes_ends_the_process(self):
        for which, name in ((EVENT, "a test"), (UPLOAD, "the weight upload"), (WARM, "a keep-warm kernel"), (PAUSE, "a keep-warm kernel")):
            for limit in (60.0, 120.0, 300.0):
                with self.subTest(which=which, limit=limit):
                    r, s, _ = self.wait(which, limit, -1, cost=1e-5)
                    self.assertEqual(r, 3)
                    self.assertGreater(s, limit)
                    self.assertLess(s, limit + 1.0)
                    msg = self.L.mkt_out().decode()
                    self.assertRegex(msg, r"^\[mk\] watchdog: ")
                    self.assertIn(name, msg)
                    self.assertIn(f"within {limit:g} s", msg)
                    self.assertTrue(msg.endswith("The device or its driver is stuck: exiting with code 3.\n"), msg)
        r, s, _ = self.wait(EVENT, 0.5, -1)
        self.assertEqual(r, 3)
        self.assertLess(s, 0.7)

    def test_work_that_ends_in_time_is_waited_for(self):
        for which in (EVENT, UPLOAD, WARM, PAUSE):
            for need in (0.0, 0.03, 1.9, 59.0):
                r, s, _ = self.wait(which, 60.0, need, cost=1e-5)
                self.assertEqual(r, 0, (which, need))
                self.assertGreaterEqual(s, need)
                self.assertLess(s, need + 0.26)

    def test_a_stopped_process_or_a_sleeping_pc_is_not_a_stuck_gpu(self):
        for which, limit in ((EVENT, 60.0), (EVENT, 120.0), (EVENT, 0.5), (UPLOAD, 120.0), (WARM, 120.0), (PAUSE, 120.0)):
            for need in (0.03, 0.12):
                _, _, polls = self.wait(which, limit, need, cost=1e-4)
                for asleep in (0, 1):  # (stopped: the GPU finished meanwhile; asleep: it still has its work to do)
                    for k in sorted({*range(1, min(polls, 12) + 1), *range(1, polls + 1, max(1, polls // 40)), polls}):
                        for stop in (0.9, 200.0, 8 * 3600.0):
                            r, s, _ = self.wait(which, limit, need, 1e-4, k, stop, asleep)
                            self.assertEqual(r, 0, f"wait {which}, limit {limit}, {need} s of work, stopped {stop} s after poll "
                                                   f"{k} (asleep {asleep}): exit after {s} s")

    def test_mk_watchdog_0_waits_without_a_limit(self):
        for which in (EVENT, UPLOAD, WARM, PAUSE):
            self.assertEqual(self.wait(which, 0.0, -1, cost=1.0, end=50000.0)[0], -1, which)
            self.assertEqual(self.wait(which, 0.0, 400.0, cost=1e-3)[0], 0, which)

    def test_the_load_s_limit_is_the_engine_s_for_long_waits(self):
        for value, want in ((None, 120.0), (b"", 120.0), (b"30", 120.0), (b"500", 500.0), (b"0", 0.0), (b"-1", 0.0)):
            self.assertEqual(self.L.mkt_limit(value), want, value)
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"new Warmer\((.*)\);", src), ["sec, load, mkwd::limit_long(mkwd::limit_env())"])

    def test_the_keep_warm_load_stays_continuous(self):
        # (one 50 ms kernel after the other for 10 s; a query that found one running does not turn the load off)
        out = (ctypes.c_double * 3)()
        for limit in (120.0, 0.0):
            self.assertEqual(self.L.mkt_window(10.0, limit, out), 1)
            kernels, s, polls = int(out[0]), out[1], int(out[2])
            self.assertGreaterEqual(kernels, 199, f"limit {limit}")
            self.assertLess(s, 10.1)
            self.assertLess(polls, 25 * kernels)

    def test_a_pause_leaves_no_error_behind(self):
        self.assertEqual(self.wait(PAUSE, 120.0, 0.001)[0], 0)
        self.assertEqual(self.L.mkt_last_error(), 0)


if __name__ == "__main__":
    unittest.main()
