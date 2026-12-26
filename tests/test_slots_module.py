"""The two device modules without a GPU: qwen38_mk.cu's copies to its symbols (namespace mkl) and mk_cycle's guard, cut out of the
source into small libraries (a C++ compiler on PATH) around stand-ins for the CUDA calls. The slots' module (qwen38_slots.cu) has
symbols of its own: from slots_load on they must hold what the first module's hold, whatever was written before and after. A launch
of the other module's kind must set the error word and run nothing, and launch_failed must name it."""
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
SRC = (ROOT / "qwen38_mk.cu").read_text(encoding="utf-8")

COPIES = EXPORT + r"""
#include <cstddef>
#include <cstring>
#include <vector>
#define MK_DEV 0
#define MK_L2_TUNE 1
typedef int cudaError_t, cudaStream_t;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1 };
enum { cudaSuccess = 0, cudaFuncAttributeMaxDynamicSharedMemorySize = 1, cudaLimitStackSize = 2, SM_TOTAL = 4096 };
struct cudaFuncAttributes { int localSizeBytes; };
static int fail_at = 0, calls = 0; // (the fail_at-th CUDA call from now fails)
static cudaError_t call() { return ++calls == fail_at; }
static int frame = 0, attr = 0;
static size_t limit = 0;
static cudaError_t cudaFuncGetAttributes(cudaFuncAttributes * f, const void *) { return f->localSizeBytes = frame, call(); }
static cudaError_t cudaFuncSetAttribute(const void *, int, int v) { return attr = v, call(); }
static cudaError_t cudaDeviceSetLimit(int, size_t v) { const cudaError_t e = call(); if (!e) limit = v; return e; }
template <class S> cudaError_t cudaMemcpyToSymbol(S & s, const void * src, size_t n, size_t off, cudaMemcpyKind = cudaMemcpyHostToDevice) {
    const cudaError_t e = call();
    if (!e) memcpy(reinterpret_cast<char *>(&s) + off, src, n);
    return e;
}
template <class S> cudaError_t cudaMemcpyToSymbolAsync(S & s, const void * src, size_t n, size_t off, cudaMemcpyKind, cudaStream_t) {
    return cudaMemcpyToSymbol(s, src, n, off);
}
template <class S> cudaError_t cudaMemcpyFromSymbol(void * d, const S & s, size_t n, size_t off = 0) { return memcpy(d, reinterpret_cast<const char *>(&s) + off, n), call(); }
struct Syms { char w[64], bs[96], deal[24], grid[32], l2[16]; };
static Syms A, B; // the first module's symbols, the slots' module's
static char (&cW)[64] = A.w, (&cBs)[96] = A.bs, (&cDeal)[24] = A.deal, (&g_iq3s_grid)[32] = A.grid, (&cL2)[16] = A.l2;
static void mk_cycle() {}
static unsigned long long sig = 7;
static unsigned long long mk_abi_sig() { return 7; }
namespace mks {
enum Sym { S_CW, S_CBS, S_DEAL, S_GRID, S_L2 };
static unsigned long long abi_sig() { return sig; }
static const void * const k_mk_cycle = &B;
static cudaError_t put(Sym s, const void * src, size_t n, size_t off, bool, cudaMemcpyKind, cudaStream_t) {
    char * const d = s == S_CW ? B.w : s == S_CBS ? B.bs : s == S_DEAL ? B.deal : s == S_GRID ? B.grid : B.l2;
    const cudaError_t e = call();
    if (!e) memcpy(d + off, src, n);
    return e;
}
}
@CUT@
}
EXPORT void mkt_new(int f) { memset(&A, 1, sizeof A), memset(&B, 2, sizeof B), frame = f, limit = 0, fail_at = calls = 0, mkl::slots_unload(); }
EXPORT int mkt_load(int stack, int fail, int * out) {
    size_t s = (size_t) stack;
    calls = 0, fail_at = fail;
    const int e = mkl::slots_load(s);
    fail_at = 0;
    return out[0] = (int) s, out[1] = (int) limit, out[2] = attr, out[3] = calls, e;
}
EXPORT void mkt_unload() { mkl::slots_unload(); }
EXPORT int mkt_set(int sym, int async, int off, int n, int v) {
    char b[96];
    memset(b, v, sizeof b);
    switch (sym) {
        case 0: return async ? mkl::set_cW_async(b, n, off, cudaMemcpyHostToDevice, 0) : mkl::set_cW(b, n, off);
        case 1: return async ? mkl::set_cBs_async(b, n, off, cudaMemcpyHostToDevice, 0) : mkl::set_cBs(b, n, off);
        case 2: return mkl::set_g_iq3s_grid(b, n, off);
        case 3: return mkl::set_cL2(b, n, off);
    }
    return mkl::set_slot_view_async(b, n, off, 0);
}
EXPORT int mkt_same() { return memcmp(&A, &B, sizeof A) == 0; }
EXPORT int mkt_byte(int module, int off) { return (module ? B : A).bs[off]; }
EXPORT int mkt_sig(int theirs) { sig = (unsigned long long) theirs; return (int) mkl::abi_sig(); }
"""

GUARD = EXPORT + r"""
#include <stdexcept>
#include <string>
#define MK_SLOTS_TU @TU@
@ERRS@
struct Launch { int nl; };
static int err[2], ran;
static struct { int * err; } cB = {err};
static struct { int x; } blockIdx, threadIdx;
static void entry(const Launch P) {
@GUARD@
    ran++;
}
EXPORT int mkt_guard(int nl, int * word) { // 2 blocks of 2 threads: how many of them went on
    err[0] = ran = 0;
    for (blockIdx.x = 0; blockIdx.x < 2; blockIdx.x++)
        for (threadIdx.x = 0; threadIdx.x < 2; threadIdx.x++) entry(Launch{nl});
    return *word = err[0], ran;
}
"""

SIZES = (64, 96, 32, 16)  # cW, cBs, the grid, cL2 as above


def between(a, b):
    i = SRC.index(a)
    return SRC[i:SRC.index(b, i)]


class SlotsModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-slots-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.cmd = staticmethod(compiler(cls.tmp.name))
        if cls.cmd is None:
            raise unittest.SkipTest(NO_CXX)
        copies = between("namespace mkl {\n\n#if MK_DEV\n", "// wv.cuh's WvDeal table") + \
            between("cudaError_t set_g_iq3s_grid(const void * src, size_t count, size_t offset) {", "#if MK_DEV\ncudaError_t set_cView")
        cls.L = cls.build("copies", COPIES.replace("@CUT@", copies.replace("extern const void", "const void")))
        shared = (ROOT / "mk_shared.cuh").read_text(encoding="utf-8")
        errs = re.search(r"^enum \{ ERR_LOGIT = .*$", shared, re.M)[0]
        guard = between("    if (MK_SLOTS_TU ? ", "    uint8_t * const sm = smem;")
        cls.G = {tu: cls.build(f"guard{tu}", GUARD.replace("@TU@", str(tu)).replace("@ERRS@", errs).replace("@GUARD@", guard)) for tu in (0, 1)}

    @classmethod
    def build(cls, name, text):
        src, lib = Path(cls.tmp.name, name + ".cpp"), Path(cls.tmp.name, name + (".dll" if os.name == "nt" else ".so"))
        src.write_text(text, encoding="utf-8")
        r = subprocess.run(cls.cmd(src.name, lib.name), cwd=cls.tmp.name, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, L)
        return L

    def load(self, stack=640, fail=0):
        out = (ctypes.c_int * 4)()
        e = self.L.mkt_load(stack, fail, out)
        return e, list(out)

    def test_from_the_load_on_both_modules_hold_the_same(self):
        rng = random.Random(3)
        self.L.mkt_new(880)
        loaded = False
        for i in range(4000):
            op = rng.random()
            if op < 0.02:
                loaded = not loaded
                if loaded:
                    self.assertEqual(self.load()[0], 0)
                else:
                    self.L.mkt_unload()
            else:
                s = rng.randrange(4)
                n = rng.randint(1, SIZES[s])
                self.assertEqual(self.L.mkt_set(s, rng.randrange(2), rng.randint(0, SIZES[s] - n), n, rng.randrange(100)), 0)
            if loaded:
                self.assertTrue(self.L.mkt_same(), i)
        self.L.mkt_unload()
        self.L.mkt_set(0, 0, 0, 64, 101)
        self.assertFalse(self.L.mkt_same())  # (without slots the second module gets no copy)

    def test_a_view_of_the_batched_launches_goes_to_their_module_alone(self):
        self.L.mkt_new(880)
        self.load()
        self.assertEqual(self.L.mkt_set(4, 1, 32, 8, 99), 0)
        self.assertEqual([self.L.mkt_byte(m, 35) for m in (0, 1)], [1, 99])
        lanes = (ROOT / "lanes.cu").read_text(encoding="utf-8")
        once = lanes[lanes.index("void MKEngine::Impl::set_view_once("):]
        self.assertRegex(once[:once.index("\n}\n")], r"view == view_hi\(\) \? mkl::set_cBs_async\([^:]*: mkl::set_slot_view_async\(")
        # (what set_view_once writes: the deep pass's view, and the two views per slot that no launch of one sequence takes)
        self.assertEqual(set(re.findall(r"set_view_once\((view_\w+)\(", lanes)), {"view_hi", "view_main", "view_mtp"})
        self.assertIn("int seq_view() const { return live >= 0 ? view_full(live) : 0; }", (ROOT / "engine_impl.h").read_text(encoding="utf-8"))

    def test_the_stack_limit_only_grows(self):
        for have, frame, want in ((640, 880, 880), (1024, 880, 1024), (880, 880, 880)):
            self.L.mkt_new(frame)
            e, (stack, limit, smem, _) = self.load(have)
            self.assertEqual((e, stack, limit, smem), (0, want, frame if frame > have else 0, 4096))

    def test_a_load_that_fails_is_reported_and_mirrors_nothing(self):
        self.L.mkt_new(880)
        n = self.load()[1][3]
        self.assertGreaterEqual(n, 13)  # attributes, limit, five symbols read and written
        for k in range(1, n + 1):
            self.L.mkt_new(880)
            e, (stack, limit, _, _) = self.load(640, k)
            self.assertEqual(e, 1, k)
            self.assertEqual(stack, max(limit, 640), k)  # (the limit as the driver has it)
            self.L.mkt_set(0, 0, 0, 64, 77)
            self.assertFalse(self.L.mkt_same(), k)
            self.assertEqual(self.load()[0], 0)
            self.assertTrue(self.L.mkt_same(), k)

    def test_an_object_of_other_settings_is_refused(self):
        self.assertEqual([self.L.mkt_sig(s) for s in (7, 8)], [7, 0])
        self.assertIn("if (mkl::abi_sig() != mk_abi_sig())", (ROOT / "engine.cu").read_text(encoding="utf-8"))

    def test_a_launch_of_the_other_kind_sets_the_error_word_and_runs_nothing(self):
        for tu, own in ((0, {0}), (1, {2, 3, 4})):
            for nl in range(5):
                w = ctypes.c_int(-1)
                ran = self.G[tu].mkt_guard(nl, ctypes.byref(w))
                self.assertEqual((ran, w.value), (4, 0) if nl in own else (0, 2), (tu, nl))
        body = between("__global__ void __launch_bounds__(NT, 1) mk_cycle(", "\n}\n")
        self.assertLess(body.index("ERR_KERNEL"), body.index("cB.bar"))  # (before the first barrier word is read)

    def test_the_module_is_loaded_for_two_and_more_slots_and_dropped_with_the_engine(self):
        lanes = (ROOT / "lanes.cu").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^.*slots_load\(.*?;", lanes, re.M), ["    if (n > 1) CK(mkl::slots_load(stack_res));"])
        s = (ROOT / "engine.cu").read_text(encoding="utf-8")
        a = s.index("void MKEngine::Impl::release() noexcept {")
        f = s[a:s.index("\n}\n", a)]
        self.assertIn("    if (lanes.size() > 1) mkl::slots_unload();", f)  # (release also runs for a load that failed, which has no lanes)
        self.assertNotIn("lanes.clear", f)

    def test_two_slots_have_no_mtp_window(self):
        # (their kernel has the shared MTP passes alone, whose rows start at each slot's own position)
        s = (ROOT / "lanes.cu").read_text(encoding="utf-8")
        s = s[s.index("int MKEngine::Impl::slots_open("):]
        a, b, c = (s.index(t) for t in ("l.hb = hb;", "if (n > 1) b.mtp_win = 0;", "b.kc = dalloc<int8_t>("))
        self.assertTrue(a < b < c)
        self.assertIn("L.mtpb = !MK_KV_EMU;", s)
        self.assertEqual(s.count("mtp_win"), 2)  # (that line and the message)

    def test_the_host_names_it(self):
        s = (ROOT / "engine.cu").read_text(encoding="utf-8")
        a = s.index("void MKEngine::Impl::launch_failed() {")
        f = s[a:s.index("\n}\n", a)]
        self.assertRegex(f, r"if \(bad == ERR_KERNEL\) throw MKCudaError\(")
        self.assertLess(f.index("ERR_KERNEL"), f.index("no finite logit"))

    def test_each_kind_of_launch_goes_to_its_kernel(self):
        got = {}
        for name in ("engine.cu", "lanes.cu"):
            s = (ROOT / name).read_text(encoding="utf-8")
            for m in re.finditer(r"cudaLaunchCooperativeKernel\((\w+::\w+)", s):
                fn = list(re.finditer(r"^[^\s#/}].*?\bMKEngine::(?:Impl::)?(~?\w+)\(", s[:m.start()], re.M))[-1]
                got.setdefault(fn[1], set()).add(m[1])
        self.assertEqual(got, {f: {"mkl::k_mk_cycle"} for f in ("launch_start", "bench", "gsync_bench_host")} | {"lanes_step": {"mks::k_mk_cycle"}})
        s = (ROOT / "engine.cu").read_text(encoding="utf-8")
        self.assertNotIn("L.nl", s)  # (launch_start and the benches leave it 0)
        step = (ROOT / "lanes.cu").read_text(encoding="utf-8")
        step = step[step.index("MKEngine::Impl::lanes_step("):]
        a, b, c = (step.index(t) for t in ("if (L.nl == 0) return out;", "if (L.nl == 1) {", "mks::k_mk_cycle"))
        self.assertTrue(a < b < c)  # (one slot steps as one sequence)


if __name__ == "__main__":
    unittest.main()
