"""pytest hooks of the suite. MK_TESTS_NO_SKIP=1 (the CI, where everything the tests use is installed: ffmpeg, numpy, a
C++ compiler, the SDKs, a POSIX shell for the stubs): a test that skips fails with its reason, and so does a module
that skips as it is collected (pytest.skip(..., allow_module_level=True), pytest.importorskip), so a check that stops
running (a dependency gone from the runner, a new skip condition) turns the job red instead of passing unseen."""
import os

import pytest


def _no_skip():
    return os.environ.get("MK_TESTS_NO_SKIP", "0") not in ("", "0")


def _why(rep):
    return rep.longrepr[2] if isinstance(rep.longrepr, tuple) else str(rep.longrepr)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if rep.skipped and not hasattr(rep, "wasxfail") and _no_skip():
        why = _why(rep)
        rep.outcome = "failed"
        rep.longrepr = f"skipped, and no test may skip here (MK_TESTS_NO_SKIP=1): {why}"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    rep = (yield).get_result()
    if rep.skipped and _no_skip():
        why = _why(rep)
        rep.outcome = "failed"
        rep.longrepr = f"skipped as it was collected, and nothing may skip here (MK_TESTS_NO_SKIP=1): {why}"
