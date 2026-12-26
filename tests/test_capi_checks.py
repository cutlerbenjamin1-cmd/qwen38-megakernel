"""scripts/capi_checks.py's host-side helpers, without a GPU: the devoom cases' commit guard waits about its deadline (its
message says how long it waited), make_sparse makes the model_values case's model-sized copy a sparse file, row_digests
reads a state digest's rows, and the prompt_pieces case finds a tokenizer whose pieces are not the whole text's. And every
export of the C API has a call in the script."""
import contextlib
import ctypes
import importlib.util
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server_modules  # noqa: E402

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


class CoverageTests(unittest.TestCase):
    def test_every_export_is_called_by_a_check(self):
        # (an export nothing calls can break without a gate seeing it: a new one needs a case)
        header = re.sub(r"/\*.*?\*/", "", (ROOT / "qwen38_mk_c.h").read_text(encoding="utf-8"), flags=re.S)
        exports = set(re.findall(r"\b(mk_\w+)\s*\(", header))
        self.assertGreater(len(exports), 60)
        script = (ROOT / "scripts" / "capi_checks.py").read_text(encoding="utf-8")
        called = set(re.findall(r"\bL\.(mk_\w+)\b(?!\.(?:argtypes|restype))", script))
        self.assertEqual(sorted(exports - called), [])

    def test_every_case_is_listed_and_exists(self):
        m = load()
        self.assertEqual(sorted(m.CASES), sorted(n[5:] for n in vars(m) if n.startswith("case_")))


class RowDigestTests(unittest.TestCase):
    def test_the_cache_and_the_ring_are_read_by_layer_side_head_and_position(self):
        # (rings of 640 + 32 rows: full, with the drafts' rows over its oldest 32; not full yet; none)
        slots, heads = 3, 2
        for n, rows, ring0, live in ((700, 672, 28, 60), (650, 672, 0, 10), (600, 672, 0, 0), (5, 0, 5, 5)):
            head = [0x4D4B444701, n, 0, rows, ring0, slots, heads, 4]
            cache = [(s, w, g, p) for s in range(slots) for w in range(2) for g in range(heads) for p in range(n)]
            ring = [(s, w, g, p) for s in range(slots) for w in range(2) for g in range(heads) for p in range(ring0, n)]
            (c, r), first = load().row_digests(head + cache + ring + ["state"] * 9)
            self.assertEqual(first, (0, live))
            self.assertEqual(c[2, 1, 0], [(2, 1, 0, p) for p in range(n)])
            self.assertEqual(r[1, 0, 1], [(1, 0, 1, p) for p in range(live, n)])
            self.assertEqual((len(c), len(r)), (slots * 2 * heads,) * 2)


class PromptPieceTests(unittest.TestCase):
    CONTROLS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

    def run_pieces(self, after=lambda out: out):
        """the prompt_pieces case on a tokenizer of one id per character, its ids of a text with control tokens changed by
        after"""
        if importlib.util.find_spec("jinja2") is None:
            self.skipTest("needs jinja2")
        controls = {t: i for i, t in enumerate(self.CONTROLS)}

        class Engine:
            def controls(self):
                return controls

            def tokenize(self, text, special=True, **kw):
                parts = re.split("(" + "|".join(map(re.escape, controls)) + ")", text) if special else [text]
                return after([i for p in parts for i in ([controls[p]] if p in controls and special else [9 + ord(c) for c in p])])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = load().pieces_of_prompts(Engine(), server_modules.load())
        return ok, out.getvalue()

    def test_pieces_that_are_the_whole_texts_ids_pass(self):
        ok, out = self.run_pieces()
        self.assertTrue(ok, out)
        self.assertEqual(out.count("the same ids"), 10, out)  # (five conversations, two templates)

    def test_a_tokenizer_that_joins_across_a_control_token_fails(self):
        # (the line break after <|im_end|> gets another id there than at the start of a piece)
        def join(out):
            return [7 if i and out[i - 1] == 1 and t == 9 + 10 else t for i, t in enumerate(out)]
        ok, out = self.run_pieces(join)
        self.assertFalse(ok, out)
        self.assertRegex(out, r"FAIL qwen38_unsloth\.jinja, tools: .* in pieces and whole: 2 messages, thinking True: token \d+ of")


if __name__ == "__main__":
    unittest.main()
