"""card_mem.h without a GPU: the free bytes of the card at a PCI address from the driver's NVML library, here a stand-in that is found the way the
real one is (Linux: by the loader's path; Windows: through compat_win32.cpp's lookup, also a stand-in). Without the library, a function of it, the
device or its memory the caller is told so and keeps CUDA's number. The smaller of the two is what slots_open and mk_device_mem take, on the card
the thread runs on, and slots leave more of CUDA's number free where a Windows desktop shares the card."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

NVML = r'''
#include <cstdlib>
#include <cstring>
static int opened = 0;
static int what() { const char * e = getenv("MKT_NVML"); return e ? atoi(e) : 0; } // 1 .. 4: that call fails, 5: no such function, 6: odd numbers
FN int nvmlInit_v2() { return what() == 1 ? 9 : (opened++, 0); }
FN int nvmlShutdown() { return opened--, 0; }
FN int nvmlDeviceGetHandleByPciBusId_v2(const char * pci, void ** dev) {
    if (what() == 2 || strcmp(pci, "0000:2B:00.0")) return 6;
    return *dev = &opened, 0;
}
#ifndef NO_INFO
FN int nvmlDeviceGetMemoryInfo(void * dev, unsigned long long * m) {
    if (what() == 3 || dev != &opened || opened != 1) return 4;
    m[0] = 24576, m[1] = what() == 6 ? 99999 : 558, m[2] = 24018;
    return 0;
}
#endif
FN int mkt_opened() { return opened; }
'''
PROBE = EXPORT + r'''
@NVML@
#define __CUDA_RUNTIME_H__
#include <cstddef>
#include <cstring>
typedef int cudaError_t;
enum { cudaSuccess = 0 };
static int last_error = 0, no_pci = 0;
static cudaError_t cudaMemGetInfo(size_t * f, size_t * t) { return *f = 1000, *t = 24576, 0; }
static cudaError_t cudaGetDevice(int * d) { return *d = 1, 0; }
static cudaError_t cudaDeviceGetPCIBusId(char * s, int n, int d) { return no_pci || d != 1 ? last_error = 101 : (strncpy(s, "0000:2B:00.0", (size_t) n), 0); }
static cudaError_t cudaGetLastError() { const int e = last_error; return last_error = 0, e; }
#include "card_mem.h"
#ifdef _WIN32
void * mk_win_driver_fn(const char * dll, const char * name) {
    if (what() == 5 || strcmp(dll, "nvml.dll")) return nullptr;
    if (!strcmp(name, "nvmlInit_v2")) return (void *) nvmlInit_v2;
    if (!strcmp(name, "nvmlShutdown")) return (void *) nvmlShutdown;
    if (!strcmp(name, "nvmlDeviceGetHandleByPciBusId_v2")) return (void *) nvmlDeviceGetHandleByPciBusId_v2;
    return !strcmp(name, "nvmlDeviceGetMemoryInfo") ? (void *) nvmlDeviceGetMemoryInfo : nullptr;
}
#endif
EXPORT long long mkt_free(const char * pci) {
    size_t v = 7;
    return mkmem::card_free(pci, v) ? (long long) v : v == 7 ? -1 : -2; // (-2: it said no and changed the number)
}
// device_free's bytes, negative where NVML did not answer; no_pci_: the card's address is unknown
EXPORT long long mkt_device(int no_pci_) {
    size_t f = 0, t = 0;
    bool nvml = false;
    no_pci = no_pci_;
    if (mkmem::device_free(f, t, nvml) || t != 24576 || last_error) return 0;
    return nvml ? (long long) f : -(long long) f;
}
EXPORT int mkt_reserve(int nvml, int desktop) { return mkmem::slot_reserve_mib(nvml != 0, desktop != 0); }
EXPORT int mkt_desktop(const char * dxg) { return mkmem::with_desktop(dxg); }
'''
ASK = """import ctypes, sys
L = ctypes.CDLL(sys.argv[1])
L.mkt_free.restype = L.mkt_device.restype = ctypes.c_longlong
print(L.mkt_free(sys.argv[2].encode()), L.mkt_free(sys.argv[2].encode()), L.mkt_device(0), L.mkt_device(1))
print(*[L.mkt_reserve(n, d) for n in (0, 1) for d in (0, 1)], L.mkt_desktop(sys.argv[1].encode()), L.mkt_desktop(b"/nowhere"))"""


class CardMem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-cardmem-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        nt = os.name == "nt"
        shutil.copy(ROOT / "card_mem.h", cls.dir)
        jobs = [("probe.cpp", "probe.dll" if nt else "probe.so", PROBE.replace("@NVML@", "#define FN static\n" + NVML if nt else ""))]
        if not nt:
            for d, extra in (("whole", ""), ("part", "#define NO_INFO\n")):
                os.mkdir(os.path.join(cls.dir, d))
                jobs.append((d + ".cpp", d + "/libnvidia-ml.so.1", extra + '#define FN extern "C"\n' + NVML))
        for src, lib, text in jobs:
            Path(cls.dir, src).write_text(text, encoding="utf-8")
            r = subprocess.run(cmd(src, lib), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src, lib))} failed:\n{r.stdout}{r.stderr}")
        cls.lib = os.path.join(cls.dir, jobs[0][1])

    def ask(self, how=0, pci="0000:2B:00.0", d="whole"):
        """card_free's answer, asked twice, in a process of its own: bytes, or -1 where it does not know. Behind it, self.device has
        device_free's with and without the card's address, self.rest the reserves and the probe for a desktop"""
        env = {**os.environ, "MKT_NVML": str(how), "LD_LIBRARY_PATH": os.path.join(self.dir, d)}
        r = subprocess.run([sys.executable, "-c", ASK, self.lib, pci], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        (a, b, *self.device), self.rest = ([int(x) for x in ln.split()] for ln in r.stdout.splitlines())
        self.assertEqual(a, b)
        return a

    def test_the_cards_free_bytes(self):
        self.assertEqual(self.ask(), 558)

    def test_what_it_cannot_say_leaves_cudas_number(self):
        self.assertEqual([self.ask(how) for how in (1, 2, 3, 6)], [-1] * 4)
        self.assertEqual(self.ask(pci="0000:01:00.0"), -1)  # (another card)
        self.assertEqual(self.ask(5) if os.name == "nt" else self.ask(d="part"), -1)  # (an older library without one of the functions)

    def test_the_smaller_number_counts(self):
        self.ask()
        self.assertEqual(self.device, [558, -1000])  # (no PCI address: CUDA's, and its error is cleared)
        self.ask(3)
        self.assertEqual(self.device, [-1000, -1000])

    def test_what_slots_leave_free(self):
        self.ask()
        self.assertEqual(self.rest[:4], [768, 1280, 768, 768])  # (without NVML, with it: a card alone, one with a Windows desktop on it)
        self.assertEqual(self.rest[4:], [1, 1] if os.name == "nt" else [1, 0])

    def test_who_takes_it(self):
        lanes, capi = ((ROOT / f).read_text(encoding="utf-8") for f in ("lanes.cu", "capi.cpp"))
        for src, head in ((lanes, "int MKEngine::Impl::slots_open("), (capi, "int mk_device_mem(")):
            body = src[src.index(head):]
            body = body[:body.index("\n}\n")]
            self.assertEqual((len(re.findall(r"mkmem::device_free\(", body)), body.count("cudaMemGetInfo")), (1, 0), head)
        self.assertIn('env_ll("MK_SLOT_RESERVE_MIB", mkmem::slot_reserve_mib(nvml, mkmem::with_desktop()), 0, 1 << 24)', lanes)


if __name__ == "__main__":
    unittest.main()
