"""pytest hooks of the suite. MK_TESTS_NO_SKIP=1 (the CI, where everything the tests use is installed: ffmpeg, numpy, a
C++ compiler, the SDKs, a POSIX shell for the stubs): a test that skips fails with its reason, so a check that stops
running (a dependency gone from the runner, a new skip condition) turns the job red instead of passing unseen."""
import os

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if rep.skipped and not hasattr(rep, "wasxfail") and os.environ.get("MK_TESTS_NO_SKIP", "0") not in ("", "0"):
        why = rep.longrepr[2] if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
        rep.outcome = "failed"
        rep.longrepr = f"skipped, and no test may skip here (MK_TESTS_NO_SKIP=1): {why}"
