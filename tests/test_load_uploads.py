"""The weight uploads' order without a GPU: loader.cuh's Uploader (its worker thread) and loader.cu's hset, lead, put and
wv_place, cut out of the sources into a small library (a C++ compiler on PATH) around a device that is host memory and copies
only when it is told to. A matrix whose bytes come straight from the file waits for no host buffer set, at most UPL_LEAD bytes
of such uploads are queued, a re-layout on the host takes a set when the caller has none, and every matrix ends with its
bytes whatever the device does meanwhile."""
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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
typedef int cudaError_t;
typedef void * cudaStream_t;
typedef uint16_t __half;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaStreamNonBlocking = 1 };
#define CK(x) (void) (x)
// the device: a copy reads its source when the stream is synchronised, and the synchronisation waits for the gate
static std::mutex GM;
static std::condition_variable GC;
static long GATE = -1; // (the jobs that may still finish: -1 all)
static std::vector<std::function<void()>> STREAM;
static int cudaMemcpyAsync(void * d, const void * s, size_t n, int, cudaStream_t) { return STREAM.push_back([=] { memcpy(d, s, n); }), 0; }
static int cudaMemcpy(void * d, const void * s, size_t n, int) { return memcpy(d, s, n), 0; }
static int cudaStreamSynchronize(cudaStream_t st) {
    if (!st) return 0;
    std::unique_lock<std::mutex> l(GM);
    GC.wait(l, [] { return GATE != 0; });
    if (GATE > 0) GATE--;
    for (auto & f : STREAM) f();
    return STREAM.clear(), 0;
}
static int cudaStreamCreateWithFlags(cudaStream_t * s, int) { return *s = &GM, 0; }
static int cudaStreamDestroy(cudaStream_t) { return 0; }
static int cudaSetDevice(int) { return 0; }
static int cudaGetLastError() { return 0; }
static int cudaMalloc(uint8_t ** p, size_t n) { return *p = static_cast<uint8_t *>(malloc(n)), 0; }
static int cudaMalloc(void ** p, size_t n) { return *p = malloc(n), 0; }
[[noreturn]] static void mk_cuda_fail(cudaError_t, const char * what, const char *, int) { throw std::runtime_error(what); }
using lclk = std::chrono::steady_clock;
static double lsec(lclk::time_point t) { return std::chrono::duration<double>(lclk::now() - t).count(); }
struct LoadClock {
    struct Scope { ~Scope() {} };
    Scope scope(const char *) { return {}; }
};
@ENVNUM@
@WATCHDOG@
@HBUF@
@UPLOADER@
// the loader's waits (hset, lead): with GATED the device finishes no job but those that a wait asks for
static bool GATED = false;
static uint64_t GIVEN = 0; // (the jobs it may finish)
struct GatedUploader : Uploader {
    void wait(uint64_t seq) {
        if (GATED) {
            std::lock_guard<std::mutex> l(GM);
            if (seq > GIVEN) GATE += (long) (seq - GIVEN), GIVEN = seq;
            GC.notify_all();
        }
        Uploader::wait(seq);
    }
};
struct Mat { int type = 0, K = 0, N = 0, rb = 0, fm = 0; const uint8_t * w = nullptr; const __half * d = nullptr; };
struct WvProbe { std::vector<uint32_t> tab; const uint32_t * dtab = nullptr; int G = 0, seg = 0; };
constexpr int T_Q6K = 1;
static bool DEV = true; // (the device path takes the matrix)
static bool wv_dev_ok(int, int, int, int, size_t, const std::map<int, WvProbe> &) { return DEV; }
static bool wv_fm(int) { return false; }
static uint8_t relaid(uint8_t b) { return (uint8_t) (b * 7 + 3); } // (the re-layout: each byte changed)
namespace mkl {
static int wv_dev_launch(int, int N, int, int rb, const uint8_t * sw, const uint8_t * sm, size_t mn, uint8_t * dw, uint8_t * dm, cudaStream_t,
                         const uint32_t *, int, int, int) {
    STREAM.push_back([=] {
        for (size_t i = 0; i < (size_t) N * rb; i++) dw[i] = relaid(sw[i]);
        for (size_t i = 0; i < mn; i++) dm[i] = relaid(sm[i]);
    });
    return 0;
}
}
struct Impl {
    LoadClock lc;
@HSET@
    HSet hs[2];
    int hs_i = 0;
    GatedUploader upl;
    int sets = 0; // (hset's calls)
    HSet & hset_();
    HSet & hset() { return sets++, hset_(); }
@LEAD@
    std::deque<std::pair<uint64_t, size_t>> lead_q;
    size_t lead_n = 0;
    void lead(uint64_t seq, size_t n);
    void put(void * d, const void * s, size_t n, HSet * S = nullptr);
    std::vector<std::unique_ptr<uint8_t[]>> bufs;
    template <class T> T * dalloc(size_t n, bool) {
        bufs.emplace_back(new uint8_t[n * sizeof(T)]);
        return reinterpret_cast<T *>(bufs.back().get());
    }
    template <class T> T * dput(const void * s, size_t n, HSet * S = nullptr) {
        T * d = dalloc<T>(n, false);
        put(d, s, n * sizeof(T), S);
        return d;
    }
    size_t wbytes = 0;
    int wv_n = 0, wv_dev_n = 0;
    std::map<int, WvProbe> wv_probes;
    uint8_t * stg_d = nullptr;
    size_t stg_cap = 0;
    uint64_t relay_seq = 0;
    std::vector<void *> wv_tabs;
    size_t wv_relay(Mat & m, const uint8_t * w, const uint8_t * meta, size_t mn, uint8_t * o, uint8_t * om) {
        for (size_t i = 0; i < (size_t) m.N * m.rb; i++) o[i] = relaid(w[i]);
        for (size_t i = 0; i < mn; i++) om[i] = relaid(meta[i]);
        return 0;
    }
    void wv_place(Mat & m, const uint8_t * w, size_t wn, const uint8_t * meta, size_t meta_n, HSet * S);
};
@FUNCS@

// the file: every matrix k is N rows of rb bytes from it; built: from a buffer set (else straight from the file)
static Impl * I = nullptr;
static std::vector<uint8_t> FILE_BYTES;
static std::vector<Mat> MATS;
static std::vector<size_t> AT;
static std::vector<std::pair<uint64_t, size_t>> DIRECT; // (every upload straight from the file: its number, its bytes)
static size_t MOST = 0; // (the most bytes of them queued and not done)
static size_t queued_bytes() {
    std::lock_guard<std::mutex> l(I->upl.mu);
    size_t n = 0;
    for (const auto & q : DIRECT) n += q.first > I->upl.done ? q.second : 0;
    return n;
}
EXPORT void mkt_open(int dev) {
    I = new Impl;
    DEV = dev != 0;
    GATE = -1, GATED = false, GIVEN = 0, MOST = 0;
    MATS.clear(), AT.clear(), DIRECT.clear();
    MATS.reserve(10000);
    FILE_BYTES.resize(1 << 20);
    for (size_t i = 0; i < FILE_BYTES.size(); i++) FILE_BYTES[i] = (uint8_t) (i * 2654435761u >> 13);
    I->upl.start(0);
}
EXPORT void mkt_gate(int jobs) { // (the device finishes that many more jobs; -1: all)
    std::lock_guard<std::mutex> l(GM);
    GATE = jobs;
    GC.notify_all();
}
EXPORT void mkt_gate_waits() { // (right after mkt_open)
    std::lock_guard<std::mutex> l(GM);
    GATE = 0, GATED = true;
}
EXPORT void mkt_mat(int k, int rows, int built) {
    constexpr int RB = 64;
    const size_t at = (size_t) k * 977 % (FILE_BYTES.size() - (size_t) rows * RB), n = (size_t) rows * RB;
    Mat m;
    m.N = rows, m.rb = RB;
    if (built) {
        Impl::HSet & S = I->hset();
        uint8_t * q = S.q.get(n);
        memcpy(q, FILE_BYTES.data() + at, n);
        I->wv_place(m, q, n, nullptr, 0, &S);
    } else {
        I->wv_place(m, FILE_BYTES.data() + at, n, nullptr, 0, nullptr);
        if (DEV) DIRECT.push_back({I->relay_seq, n}); // (else a re-layout on the host, from a set)
        MOST = std::max(MOST, queued_bytes());
    }
    MATS.push_back(m), AT.push_back(at);
}
EXPORT long long mkt_most() { return (long long) MOST; }
EXPORT long long mkt_lead() { return (long long) Impl::UPL_LEAD; }
EXPORT int mkt_sets() { return I->sets; }
EXPORT int mkt_close() { // every upload done: the matrices whose bytes are wrong
    I->upl.finish();
    int bad = 0;
    for (size_t i = 0; i < MATS.size(); i++)
        for (size_t j = 0; j < (size_t) MATS[i].N * MATS[i].rb; j++)
            if (MATS[i].w[j] != relaid(FILE_BYTES[AT[i] + j])) {
                bad++;
                break;
            }
    free(I->stg_d);
    delete I;
    return I = nullptr, bad;
}
'''


def _cut(path, head):
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_load_uploads.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


LEAD = 1 << 16  # (UPL_LEAD here: 1,024 rows)


def _tu():
    lead = re.findall(r"^    static constexpr size_t UPL_LEAD = .*;$", (ROOT / "engine_impl.h").read_text(encoding="utf-8"), re.M)
    if len(lead) != 1:
        raise LookupError("engine_impl.h: UPL_LEAD's line not found: update tests/test_load_uploads.py")
    funcs = [_cut("loader.cu", h) for h in ("auto MKEngine::Impl::hset() -> HSet & {", "void MKEngine::Impl::lead(uint64_t seq, size_t n) {",
                                            "void MKEngine::Impl::put(void * d, const void * s, size_t n, HSet * S) {",
                                            "void MKEngine::Impl::wv_place(")]
    funcs[0] = funcs[0].replace("hset()", "hset_()")
    parts = {
        "@ENVNUM@": (ROOT / "env_num.h").read_text(encoding="utf-8").replace("#pragma once", ""),
        "@WATCHDOG@": re.sub(r"(?m)^#(pragma once|include).*$", "", (ROOT / "watchdog.h").read_text(encoding="utf-8")),
        "@HBUF@": _cut("loader.cuh", "struct HBuf {") + ";",
        "@UPLOADER@": _cut("loader.cuh", "struct Uploader {") + ";",
        "@HSET@": _cut("engine_impl.h", "    struct HSet {") + ";",
        "@LEAD@": f"    static constexpr size_t UPL_LEAD = {LEAD};",
        "@FUNCS@": "\n".join(funcs).replace("MKEngine::Impl::", "Impl::"),
    }
    t = TU
    for k, v in parts.items():
        t = t.replace(k, v)
    return t


class LoadUploads(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-uploads-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "uploads.cpp")
        src.write_text(_tu(), encoding="utf-8")
        lib = Path(cls.dir, "uploads.dll" if os.name == "nt" else "uploads.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)
        cls.L.mkt_most.restype = cls.L.mkt_lead.restype = ctypes.c_longlong

    def test_a_matrix_from_the_file_waits_for_no_buffer_set(self):
        self.L.mkt_open(1)
        self.L.mkt_gate(0)  # (the device finishes nothing: a wait for a set another upload reads would never return)
        for k in range(2):
            self.L.mkt_mat(k, 100, 1)
        for k in range(2, 11):
            self.L.mkt_mat(k, 100, 0)  # (9 x 6,400 bytes: inside the lead)
        self.assertEqual(self.L.mkt_sets(), 2)
        self.L.mkt_gate(-1)
        self.assertEqual(self.L.mkt_close(), 0)

    def test_the_lead_is_bounded(self):
        self.assertEqual(self.L.mkt_lead(), LEAD)
        # (the device finishes only what the loader waits for, so what is queued is what the lead allows: 10 matrices of
        # 6,400 bytes, one of its own size, none of a matrix larger than it, which waits for itself)
        for rows, most in ((100, 64000), (1024, LEAD), (3000, 0)):
            self.L.mkt_open(1)
            self.L.mkt_gate_waits()
            for k in range(300):
                self.L.mkt_mat(k, rows, k % 7 == 3)
            got = self.L.mkt_most()
            self.L.mkt_gate(-1)  # (before anything can fail here: the upload thread waits for the device)
            self.assertEqual((got, self.L.mkt_close()), (most, 0), rows)

    def test_a_re_layout_on_the_host_takes_a_set(self):
        self.L.mkt_open(0)
        for k in range(50):
            self.L.mkt_mat(k, 200, k % 2)
        self.assertEqual(self.L.mkt_sets(), 50)
        self.assertEqual(self.L.mkt_close(), 0)

    def test_the_loader_gives_file_bytes_no_set(self):
        body = _cut("loader.cu", "Mat MKEngine::Impl::up_mat(")
        i = body.index("if (t.type == gguf::Q4_K || t.type == gguf::Q5_K) {")
        branch = body[i:body.index("} else if", i)]
        self.assertNotIn("hset(", branch)
        self.assertLess(branch.index("keep(t);"), branch.index("wv_place(m, t.data, t.nbytes, nullptr, 0, nullptr);"))


if __name__ == "__main__":
    unittest.main()
