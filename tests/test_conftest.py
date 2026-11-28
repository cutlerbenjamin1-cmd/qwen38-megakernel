"""tests/conftest.py's MK_TESTS_NO_SKIP: pytest run on small test files next to a copy of it"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "test_skips_a_test.py": "import unittest\n\nclass T(unittest.TestCase):\n    def test_it(self):\n"
                            "        self.skipTest('no frobnicator')\n\n    def test_runs(self):\n        pass\n",
    "test_skips_its_module.py": "import pytest\n\npytest.skip('no widget library', allow_module_level=True)\n\n"
                                "def test_never():\n    pass\n",
    "test_expects_a_failure.py": "import unittest\n\nclass T(unittest.TestCase):\n    @unittest.expectedFailure\n"
                                 "    def test_known(self):\n        self.assertEqual(1, 2)\n",
}


class NoSkipTests(unittest.TestCase):
    def pytest(self, name, no_skip):
        with tempfile.TemporaryDirectory() as d:
            shutil.copyfile(HERE / "conftest.py", Path(d, "conftest.py"))
            Path(d, name).write_text(FILES[name], encoding="utf-8")
            env = {**os.environ, "MK_TESTS_NO_SKIP": no_skip, "PYTHONDONTWRITEBYTECODE": "1"}
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", name], cwd=d,
                               capture_output=True, text=True, timeout=120, env=env)
            return r.returncode, r.stdout + r.stderr

    def test_a_skipped_test_fails_with_its_reason(self) -> None:
        rc, out = self.pytest("test_skips_a_test.py", "1")
        self.assertEqual(rc, 1, out)
        self.assertIn("skipped, and no test may skip here (MK_TESTS_NO_SKIP=1): Skipped: no frobnicator", out)
        self.assertIn("1 failed, 1 passed", out)
        rc, out = self.pytest("test_skips_a_test.py", "0")
        self.assertEqual(rc, 0, out)
        self.assertIn("1 passed, 1 skipped", out)

    def test_a_module_skipped_as_it_is_collected_fails(self) -> None:
        rc, out = self.pytest("test_skips_its_module.py", "1")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("skipped as it was collected, and nothing may skip here (MK_TESTS_NO_SKIP=1): Skipped: no widget "
                      "library", out)
        self.assertIn("error during collection", out)  # (the session stops there: the job is red)
        rc, out = self.pytest("test_skips_its_module.py", "0")
        self.assertIn(rc, (0, 5), out)  # (5: pytest's code for a run in which no test ran)
        self.assertIn("1 skipped", out)

    def test_an_expected_failure_is_not_a_skip(self) -> None:
        rc, out = self.pytest("test_expects_a_failure.py", "1")
        self.assertEqual(rc, 0, out)
        self.assertIn("1 xfailed", out)


if __name__ == "__main__":
    unittest.main()
