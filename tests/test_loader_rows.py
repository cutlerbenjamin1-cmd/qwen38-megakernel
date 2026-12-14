"""The loader's row loop without a GPU: loader.cuh's RowPool and parallel_rows, cut out of the source into a small library
(a C++ compiler on PATH). Every row runs exactly once; a call with max_threads (the background re-quantisation's) runs
its rows on at most that many threads of its own and never on the pool, also while another thread's job holds the pool
(the load's repacks), and a plain call takes the pool (its caller runs rows too)."""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
@POOL@
@ROWS@
// n rows of ~50 us each through parallel_rows(n, f, max_threads); hold: another thread's plain call holds the pool's job
// for the whole call (its rows wait for a release). Returns -1 if a row ran other than once, else the number of distinct
// threads that ran rows; *caller: whether the calling thread ran any
EXPORT int mkt_rows(long long n, int max_threads, int hold, int * caller) {
    std::mutex mu;
    std::condition_variable cv;
    bool started = false, release = false;
    std::thread holder;
    if (hold) {
        holder = std::thread([&] {
            parallel_rows(64, [&](int64_t) {
                std::unique_lock<std::mutex> l(mu);
                started = true;
                cv.notify_all();
                cv.wait(l, [&] { return release; });
            });
        });
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&] { return started; });
    }
    std::vector<std::atomic<int>> runs((size_t) n);
    std::mutex tm;
    std::set<std::thread::id> ids;
    const std::thread::id me = std::this_thread::get_id();
    parallel_rows(n, [&](int64_t r) {
        runs[(size_t) r]++;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        std::lock_guard<std::mutex> l(tm);
        ids.insert(std::this_thread::get_id());
    }, max_threads);
    if (hold) {
        {
            std::lock_guard<std::mutex> l(mu);
            release = true;
        }
        cv.notify_all();
        holder.join();
    }
    for (auto & x : runs)
        if (x.load() != 1) return -1;
    *caller = ids.count(me) ? 1 : 0;
    return (int) ids.size();
}
EXPORT int mkt_hw() { return (int) std::max(1u, std::thread::hardware_concurrency()); }
'''


def _cut(path, head, tail=""):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace (and tail)"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_loader_rows.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1] + tail
    raise LookupError(f"{path}: {head!r}: no closing brace")


def tu():
    return TU.replace("@POOL@", _cut("loader.cuh", "class RowPool {", ";")).replace(
        "@ROWS@", _cut("loader.cuh", "template <class F>\nvoid parallel_rows("))


class LoaderRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-rows-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            src = Path(cls.dir, "rows.cpp")
            src.write_text(tu(), encoding="utf-8")
            lib = Path(cls.dir, "rows.dll" if os.name == "nt" else "rows.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_rows.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        # (the library stays loaded: unloading it would join the pool's threads in its static destructor, which on
        # Windows runs under the loader lock the exiting threads need)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def rows(self, n, max_threads, hold):
        caller = ctypes.c_int(-1)
        nth = self.L.mkt_rows(n, max_threads, hold, ctypes.byref(caller))
        self.assertGreater(nth, 0, f"n {n}, max_threads {max_threads}, hold {hold}: a row ran other than once")
        return nth, caller.value

    def test_a_capped_call_runs_on_its_own_threads_only(self) -> None:
        want = min(4, self.L.mkt_hw())
        for hold in (0, 1):  # (the pool free, and busy with another thread's job)
            nth, caller = self.rows(400, 4, hold)
            self.assertEqual(nth, want, f"hold {hold}: {nth} threads ran rows, want {want}")
            self.assertEqual(caller, 0, f"hold {hold}: the calling thread ran rows (the pool's form)")
        nth, caller = self.rows(3, 4, 0)  # (fewer rows than threads)
        self.assertLessEqual(nth, 3)

    def test_a_plain_call_takes_the_free_pool(self) -> None:
        if self.L.mkt_hw() < 2:
            self.skipTest("one hardware thread: no pool")
        nth, caller = self.rows(400, 0, 0)
        self.assertEqual(caller, 1, "the calling thread ran no rows: the pool was not used")
        self.assertGreaterEqual(nth, 1)


if __name__ == "__main__":
    unittest.main()
