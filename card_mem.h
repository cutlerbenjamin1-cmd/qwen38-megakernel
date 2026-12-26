// A GPU's memory that nothing occupies, as nvidia-smi shows it, from the driver's NVML library (looked up when it is asked for: neither the
// build nor the start depends on it). On Windows and WSL2 cudaMemGetInfo answers what the system would let this process have, and that
// counts memory which the desktop is using, because the system could move it out
#pragma once

#include <algorithm>
#include <cstddef>

#ifdef _WIN32
void * mk_win_driver_fn(const char * dll, const char * name); // compat_win32.cpp: a function of a DLL in System32, or null
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace mkmem {

// The free bytes of the GPU at a PCI address (cudaDeviceGetPCIBusId's text). False: no NVML here, or it does not know the device or its
// memory (a partition of a GPU, a container without the library), and CUDA's number is all there is
inline bool card_free(const char * pci, size_t & free_b) {
    struct Memory { unsigned long long total, free, used; } m{}; // (nvmlMemory_t)
    struct Nvml { // (opened once and kept: opening it takes as long as asking)
        int (*find)(const char *, void **) = nullptr;
        int (*info)(void *, Memory *) = nullptr;
        bool on = false;
        Nvml() {
#ifdef _WIN32
            const auto fn = [](const char * name) { return mk_win_driver_fn("nvml.dll", name); };
#else
            void * const lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!lib) return;
            const auto fn = [lib](const char * name) { return dlsym(lib, name); };
#endif
            const auto init = reinterpret_cast<int (*)()>(fn("nvmlInit_v2"));
            find = reinterpret_cast<int (*)(const char *, void **)>(fn("nvmlDeviceGetHandleByPciBusId_v2"));
            info = reinterpret_cast<int (*)(void *, Memory *)>(fn("nvmlDeviceGetMemoryInfo"));
            on = init && find && info && init() == 0;
        }
    };
    static const Nvml nv;
    void * dev = nullptr;
    if (!nv.on || nv.find(pci, &dev) != 0 || nv.info(dev, &m) != 0 || m.total == 0 || m.free > m.total) return false;
    free_b = (size_t) m.free;
    return true;
}

#ifdef __CUDA_RUNTIME_H__ // (its includer has the runtime's header)
// The current device's free bytes, CUDA's number or the card's where that is smaller, and its size. nvml: the card's was there
inline cudaError_t device_free(size_t & free_b, size_t & total_b, bool & nvml) {
    nvml = false;
    const cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) return e;
    int dev = 0;
    char pci[32];
    size_t card_b = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetPCIBusId(pci, sizeof pci, dev) == cudaSuccess) nvml = card_free(pci, card_b);
    else cudaGetLastError();
    if (nvml) free_b = std::min(free_b, card_b);
    return cudaSuccess;
}
#endif

// a Windows desktop may share the card (dxg: WSL2's GPU device)
inline bool with_desktop(const char * dxg = "/dev/dxg") {
#ifdef _WIN32
    return (void) dxg, true;
#else
    return access(dxg, F_OK) == 0;
#endif
}

// The MiB that parallel slots leave free by default: 768 that nothing occupies. By CUDA's number alone it takes 1,280 beside a Windows
// desktop, of whose memory that number counts about 450 as free
inline int slot_reserve_mib(bool nvml, bool desktop) { return nvml || !desktop ? 768 : 1280; }

} // namespace mkmem
