"""Which decode kernel a launch of one sequence gets, and what that kernel reads, without a GPU: engine.cu's one_cycle, one_kernel
and one_cW* cut out of the source into a small library (a C++ compiler on PATH) around stand-ins for the two device modules
(mk_launch.h's mkl and mks) that keep the bytes written to them. qwen38_solo.cu's module holds one buffer set: before every
launch it must be the live sequence's, whatever happened to the slots since the last one (opened, live, put away, dead, closed)
and whatever buffer was allocated late, with no upload when nothing changed."""
import ctypes
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "engine.cu").read_text(encoding="utf-8")

TU = EXPORT + r"""
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>
#define MK_SOLO_MOD @MOD@
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1 };
struct Bufs { const void * kc, * pcnt; int ctx; };
struct ModelW { int weight, draft_ids, N; };
#define CK(x) do { if ((x) != 0) throw std::runtime_error("a failed call"); } while (0)
static int fail = 0, ups = 0; // (the next upload to mks fails; buffer sets uploaded to mks)
struct Module { Bufs cB{}; ModelW cW{}; };
static Module L, S;
#define MODULE(NS, M)                                                                                                     \
    namespace NS {                                                                                                        \
    static const void * const k_mk_cycle = &M;                                                                            \
    static cudaError_t set_cW(const void * s, size_t n, size_t o) { return memcpy((char *) &M.cW + o, s, n), 0; }         \
    static cudaError_t set_cW_async(const void * s, size_t n, size_t o, int, int) { return set_cW(s, n, o); }             \
    static cudaError_t get_cW(void * d, size_t n, size_t o) { return memcpy(d, (char *) &M.cW + o, n), 0; }               \
    static cudaError_t set_cBs_async(const void * s, size_t n, size_t o, int, int) {                                      \
        if (fail) return fail--, 1;                                                                                       \
        return ups++, memcpy((char *) &M.cB + o, s, n), 0;                                                                \
    }                                                                                                                     \
    }
MODULE(mkl, L)
#if MK_SOLO_MOD
MODULE(mks, S)
#endif
struct MKEngine { struct Impl {
    bool solo = false, one_ok = false;
    Bufs hb{}, one_cb{};
    struct Arm { bool main = false; };
    std::vector<Arm> alt;
    int alt_i = -1;
@BOTH@
    const void * one_cycle() const;
    const void * one_kernel();
    cudaError_t one_cW(const void * src, size_t n, size_t off);
    cudaError_t one_cW_async(const void * src, size_t n, size_t off);
    cudaError_t one_cW_get(void * dst, size_t n, size_t off) const;
}; };
@CUT@
static MKEngine::Impl I;
EXPORT void mkt_new(int solo) { I = MKEngine::Impl{}; I.solo = solo != 0; L = S = Module{}; fail = ups = 0; }
EXPORT void mkt_hb(size_t kc, size_t pcnt, int ctx) { // (lane_swap, a late allocation: the live sequence's set)
    memset(&I.hb, 0, sizeof I.hb);
    I.hb.kc = (void *) kc, I.hb.pcnt = (void *) pcnt, I.hb.ctx = ctx;
}
EXPORT void mkt_fail() { fail = 1; }
EXPORT void mkt_alt(int n, int main, int i) { I.alt.assign((size_t) n, {}); if (main >= 0) I.alt[main].main = true; I.alt_i = i; }
// a launch: 1 qwen38_solo.cu's kernel, 0 qwen38_mk.cu's, -1 refused; ok: the set it reads is hb's
EXPORT int mkt_launch(int * ok, int * uploads) {
    try {
        const void * k = I.one_kernel();
        *ok = k == &S ? memcmp(&S.cB, &I.hb, sizeof(Bufs)) == 0 : 1, *uploads = ups;
        return k == &S;
    } catch (const std::runtime_error &) {
        return *uploads = ups, -1;
    }
}
EXPORT void mkt_rows(int n, int async) { async ? I.one_cW_async(&n, 4, offsetof(ModelW, N)) : I.one_cW(&n, 4, offsetof(ModelW, N)); }
EXPORT void mkt_read(int * got, int * main_n, int * solo_n) { I.one_cW_get(got, 4, offsetof(ModelW, N)); *main_n = L.cW.N, *solo_n = S.cW.N; }
"""


def cut():
    a = SRC.index("const void * MKEngine::Impl::one_cycle() const {")
    return SRC[a:SRC.index("void MKEngine::Impl::cycle_load(", a)]


def both():
    h = (ROOT / "engine_impl.h").read_text(encoding="utf-8")
    a = h.index("#if MK_SOLO_MOD\n#define MK_BOTH(")
    return h[a:h.index("#endif", a) + 6]


class SoloModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-solo-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cmd = compiler(cls.tmp.name)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        cls.libs = {}
        for mod in (1, 0):
            src, lib = Path(cls.tmp.name, f"solo{mod}.cpp"), Path(cls.tmp.name, f"solo{mod}" + (".dll" if os.name == "nt" else ".so"))
            src.write_text(TU.replace("@MOD@", str(mod)).replace("@CUT@", cut()).replace("@BOTH@", both()), encoding="utf-8")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.tmp.name, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            L = cls.libs[mod] = ctypes.CDLL(str(lib))
            L.mkt_hb.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
            cls.addClassCleanup(unload, L)

    def launch(self, L):
        ok, ups = ctypes.c_int(-1), ctypes.c_int(-1)
        return L.mkt_launch(ctypes.byref(ok), ctypes.byref(ups)), ok.value, ups.value

    def rows(self, L):
        v = [ctypes.c_int() for _ in range(3)]
        L.mkt_read(*map(ctypes.byref, v))
        return tuple(x.value for x in v)

    def test_every_launch_reads_the_live_sequence_and_uploads_only_a_change(self):
        L, rng = self.libs[1], random.Random(5)
        L.mkt_new(1)
        own, slots = [0x1000, 0, 32768], {}
        live, last, n = None, None, 0
        for _ in range(3000):
            op = rng.choice(("open", "close", "live", "away", "dead", "pcnt", "step", "step", "step"))
            if op == "open" and not slots:
                slots = {k: [0x10000 * (k + 1) + rng.randrange(1 << 12), 0, rng.choice((4096, 8192))] for k in range(rng.randint(1, 4))}
            elif op == "close":
                slots, live = {}, None
            elif op == "live" and slots:
                live = rng.choice(sorted(slots))
            elif op == "away":
                live = None
            elif op == "dead" and live is not None:  # (the slot's buffers stay, the own sequence is back)
                live = None
            elif op == "pcnt":  # (the penalty counts allocated at the first penalised request)
                own[1] = own[1] or 0x7000
            cur = tuple(own if live is None else slots[live])
            L.mkt_hb(*cur)
            if op == "step":
                n += cur != last
                last = cur
                self.assertEqual(self.launch(L), (1, 1, n))
        self.assertGreater(n, 100)

    def test_a_failed_upload_refuses_the_launch_and_is_made_again(self):
        L = self.libs[1]
        L.mkt_new(1)
        L.mkt_hb(1, 2, 3)
        self.assertEqual(self.launch(L), (1, 1, 1))
        L.mkt_hb(4, 5, 6)
        L.mkt_fail()
        self.assertEqual((self.launch(L)[0], self.launch(L)), (-1, (1, 1, 2)))
        # back to the first set after a failure: what the module holds is unknown, so it is uploaded too
        L.mkt_hb(7, 8, 9)
        L.mkt_fail()
        self.launch(L)
        L.mkt_hb(4, 5, 6)
        self.assertEqual(self.launch(L), (1, 1, 3))

    def test_the_draft_rows_go_to_the_module_that_drafts(self):
        L = self.libs[1]
        for solo, async_ in ((1, 0), (1, 1), (0, 0), (0, 1)):
            L.mkt_new(solo)
            L.mkt_rows(33280, async_)
            self.assertEqual(self.rows(L), (33280, 0, 33280) if solo else (33280, 33280, 0), (solo, async_))

    def test_mk_solo_0_and_a_build_without_the_module_run_the_first_kernel(self):
        for L, solo in ((self.libs[1], 0), (self.libs[0], 0)):
            L.mkt_new(solo)
            L.mkt_hb(1, 2, 3)
            self.assertEqual(self.launch(L), (0, 1, 0))

    def test_an_arm_of_the_first_kernel_finds_the_draft_rows_too(self):
        L = self.libs[1]
        L.mkt_new(1)
        L.mkt_alt(3, 1, -1)
        L.mkt_rows(40000, 1)
        self.assertEqual(self.rows(L), (40000, 40000, 40000))
        got = []
        for i in (-1, 0, 1, 2):
            L.mkt_alt(3, 1, i)
            got.append(self.launch(L)[0])
        self.assertEqual(got, [1, 1, 0, 1])


if __name__ == "__main__":
    unittest.main()
