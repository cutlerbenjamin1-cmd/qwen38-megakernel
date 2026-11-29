"""scripts/capi_checks.py's host-side helpers, without a GPU: the devoom cases' commit guard waits about its deadline (its
message says how long it waited), and make_sparse makes the model_values case's model-sized copy a sparse file."""
import ctypes
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("capi_checks_under_test", ROOT / "scripts" / "capi_checks.py")
    m = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = ["capi_checks.py", "lib", "model", "dv"]  # (its library, model and draft vocabulary: not opened here)
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = argv
    return m


class FakeTime:
    """monotonic() advances by `read` per commit reading (powershell's start-up, up to its timeout) and by sleep()'s time"""

    def __init__(self, read):
        self.t, self.read, self.readings = 1000.0, read, 0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


class CommitGateTests(unittest.TestCase):
    def setUp(self):
        self.m = load()
        self.env = {k: os.environ.pop(k) for k in ("CAPI_COMMIT_MIN_GB", "CAPI_DEVOOM") if k in os.environ}

    def tearDown(self):
        os.environ.update(self.env)

    def gate(self, read_s, values, wait_s=120.0):
        ft = FakeTime(read_s)
        it = iter(values)

        def reading():
            ft.readings += 1
            ft.t += ft.read
            return next(it, values[-1])
        self.m.time, self.m.win_commit_free_gb = ft, reading
        return self.m.commit_gate("slots_devoom", wait_s), ft

    def test_other_cases_and_no_reading_pass(self):
        self.assertIsNone(self.m.commit_gate("penalty"))
        why, ft = self.gate(1.0, [None])
        self.assertIsNone(why)
        self.assertEqual(ft.readings, 1)

    def test_enough_commit_after_a_while(self):
        why, ft = self.gate(1.0, [10.0, 10.0, 50.0])
        self.assertIsNone(why)
        self.assertEqual(ft.readings, 3)

    def test_deadline_with_slow_readings(self):
        # 7 s per reading + 5 s between them: the deadline after 11 readings (127 s), not 25 (300 s)
        why, ft = self.gate(7.0, [10.0])
        self.assertIsNotNone(why)
        self.assertLessEqual(ft.readings, 11, why)
        self.assertLess(ft.t - 1000.0, 120.0 + 7.0 + 5.0 + 1e-9, why)
        self.assertIn("after 127 s", why)
        self.assertIn("10.0 GB < 45.0 GB", why)

    def test_deadline_with_fast_readings(self):
        why, ft = self.gate(1.0, [10.0])
        self.assertIn("after 121 s", why)  # (6 s per round: the 21st reading, at 121 s, is the last)
        self.assertEqual(ft.readings, 21)


def allocated(path):
    """bytes the file takes on disk (Windows: GetCompressedFileSizeW, a sparse file's allocated clusters; else st_blocks)"""
    if os.name != "nt":
        return os.stat(path).st_blocks * 512
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCompressedFileSizeW.restype = ctypes.c_ulong
    k32.GetCompressedFileSizeW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
    hi = ctypes.c_ulong()
    ctypes.set_last_error(0)
    lo = k32.GetCompressedFileSizeW(path, ctypes.byref(hi))
    if lo == 0xFFFFFFFF and ctypes.get_last_error():
        raise OSError(ctypes.get_last_error(), f"GetCompressedFileSizeW({path})")
    return (hi.value << 32) | lo


class SparseCopyTests(unittest.TestCase):
    def test_make_sparse_and_extend(self):
        # (Windows: Python's truncate, the CRT's _chsize_s, writes the zeros, so even a sparse file takes 36 MB to all of its
        # 1 GiB depending on timing; extend() moves the end with SetEndOfFile, which takes no clusters)
        m = load()
        for k in range(4):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "copy")
                with open(path, "wb") as f:
                    ok = m.make_sparse(f)
                    if not ok:
                        self.skipTest(f"the temporary folder's file system has no sparse files ({d})")
                    f.write(b"GGUF" + bytes(60))
                    m.extend(f, 1 << 30)
                    f.write(b"tail")  # (the file position is the new end)
                self.assertEqual(os.path.getsize(path), (1 << 30) + 4)
                with open(path, "rb") as f:
                    self.assertEqual(f.read(4), b"GGUF")
                    f.seek(1 << 30)
                    self.assertEqual(f.read(), b"tail")
                self.assertLess(allocated(path), 16 << 20, f"run {k}: the 1 GiB copy took its clusters on disk")


if __name__ == "__main__":
    unittest.main()
