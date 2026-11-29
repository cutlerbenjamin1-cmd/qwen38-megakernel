// Page-locked (pinned) host memory of the engine library: every cudaHostAlloc / cudaFreeHost of the engine and of its C
// API goes through mk_host_alloc / mk_host_free, which keep the bytes the process holds (mk_host_pinned: mk_stats2, for
// the server's /props and its startup lines). The sizes are those asked for (the driver's own rounding is not counted).
#pragma once

#include <cstddef>
#include <mutex>
#include <unordered_map>

#include <cuda_runtime.h>

namespace mk_pin {
struct Book {
    std::mutex m;
    std::unordered_map<void *, size_t> size; // the live allocations
    size_t total = 0;
};
// one for the whole library (an inline function's static), never destroyed: a free while the process exits still finds it
inline Book & book() {
    static Book * b = new Book;
    return *b;
}
} // namespace mk_pin

// cudaHostAlloc, counted
inline cudaError_t mk_host_alloc(void ** p, size_t bytes, unsigned flags) {
    const cudaError_t e = cudaHostAlloc(p, bytes, flags);
    if (e != cudaSuccess) return e;
    try {
        mk_pin::Book & b = mk_pin::book();
        std::lock_guard<std::mutex> lk(b.m);
        b.size[*p] = bytes;
        b.total += bytes;
    } catch (...) { // (no room to note it: given back, as an allocation that failed)
        cudaFreeHost(*p);
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    return cudaSuccess;
}
// (any pointer type, as cuda_runtime.h's cudaHostAlloc template)
template <class T> cudaError_t mk_host_alloc(T ** p, size_t bytes, unsigned flags) {
    void * v = nullptr;
    const cudaError_t e = mk_host_alloc(&v, bytes, flags);
    *p = static_cast<T *>(v);
    return e;
}

// cudaFreeHost, counted (a pointer that was not counted is freed all the same)
inline cudaError_t mk_host_free(void * p) noexcept {
    if (p) {
        try {
            mk_pin::Book & b = mk_pin::book();
            std::lock_guard<std::mutex> lk(b.m);
            const auto it = b.size.find(p);
            if (it != b.size.end()) {
                b.total -= it->second;
                b.size.erase(it);
            }
        } catch (...) { // (the lock failed: the total keeps it)
        }
    }
    return cudaFreeHost(p);
}

// the page-locked bytes the process holds through mk_host_alloc now
inline size_t mk_host_pinned() noexcept {
    try {
        mk_pin::Book & b = mk_pin::book();
        std::lock_guard<std::mutex> lk(b.m);
        return b.total;
    } catch (...) {
        return 0;
    }
}
