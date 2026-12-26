// Win32 side of compat_win32.h (Windows build only).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <io.h>

#include "card_mem.h"
#include "compat_win32.h"

void * mk_win_mmap_ro(int fd, size_t len, long long off) {
    const HANDLE fh = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (fh == INVALID_HANDLE_VALUE || len == 0) return MAP_FAILED;
    const HANDLE m = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) return MAP_FAILED;
    void * p = MapViewOfFile(m, FILE_MAP_READ, static_cast<DWORD>(static_cast<unsigned long long>(off) >> 32),
                             static_cast<DWORD>(off), len);
    CloseHandle(m); // (the view keeps the mapping alive)
    return p ? p : MAP_FAILED;
}

int mk_win_munmap(void * p) { return UnmapViewOfFile(p) ? 0 : -1; }

// Takes the pages of [p, p + n) out of the process's working set; they stay in the system's file cache and the mapping
// stays valid. VirtualUnlock on pages that are not locked fails with ERROR_NOT_LOCKED and does just that. In pieces: the
// call holds the address space, and every other thread's allocation and page fault waits for it (5 ms per 16 MiB at most,
// 1.6 s for a whole model file at once).
void mk_win_release_pages(const void * p, size_t n) {
    constexpr size_t PIECE = (size_t) 16 << 20;
    char * b = const_cast<char *>(static_cast<const char *>(p));
    for (size_t o = 0; o < n; o += PIECE) VirtualUnlock(b + o, n - o < PIECE ? n - o : PIECE);
}

bool mk_win_module_path(const void * addr, char * out, size_t cap) {
    HMODULE hm = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            static_cast<LPCSTR>(addr), &hm))
        return false;
    const DWORD n = GetModuleFileNameA(hm, out, static_cast<DWORD>(cap));
    return n > 0 && n < cap;
}

void * mk_win_driver_fn(const char * dll, const char * name) {
    // (System32 alone: a DLL of that name beside the program or in its folder is not the driver's. It stays loaded)
    const HMODULE h = LoadLibraryExA(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return h ? reinterpret_cast<void *>(GetProcAddress(h, name)) : nullptr;
}

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
// Sleep(n) and sleep_for end at a timer tick: 15.6 ms by default, and Windows 11 ignores a raised timer resolution for
// minimized windows (the server's console). A high-resolution waitable timer (Windows 10 1803+) wakes within about half a
// millisecond; without one (older Windows), yield the rest of the time slice instead.
void mk_win_sleep_us(unsigned us) {
    struct Timer { // (one per thread, closed when the thread ends: the server runs a thread per connection)
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        ~Timer() {
            if (h) CloseHandle(h);
        }
    };
    static thread_local Timer t;
    if (t.h) {
        LARGE_INTEGER due;
        due.QuadPart = -10LL * static_cast<long long>(us); // relative, in 100 ns units
        if (SetWaitableTimer(t.h, &due, 0, nullptr, nullptr, FALSE) && WaitForSingleObject(t.h, INFINITE) == WAIT_OBJECT_0) return;
    }
    SwitchToThread();
}
#endif // _WIN32
