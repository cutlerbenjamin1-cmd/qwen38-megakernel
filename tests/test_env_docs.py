"""docs/CONFIGURATION.md against the MK_* names of the code, both ways: every name the code reads is in it, every
variable its tables list is read, and no doc names an MK_* the code does not have. Sources only (no build, no engine).

What counts as read: the engine's and vision library's getenv("MK_...") calls, env_num.h's readers of the numeric ones
(mkenv::env_int("MK_...", ...) and the like) and the name tables it loops getenv over (loader.cu's former variables and
L2 budgets; the state-file key's skip list holds prefixes, not reads), every quoted
MK_* literal of the Python (server, scripts, bench, tools) and every MK_* word of the launchers' commands. The test
suite's own switches (quoted MK_* literals of tests/conftest.py: not settings of the build, launchers, server or engine,
so not CONFIGURATION.md's) exist too, and the CI workflows may name only variables something reads."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = r"MK_[A-Z0-9_]*[A-Z0-9]"
CONF = ROOT / "docs" / "CONFIGURATION.md"
# the sections of CONFIGURATION.md whose tables list environment variables (the rest: -D flags, CLI options, tools,
# names that are not settings); their variable column is named one of ENV_COLUMNS
ENV_SECTIONS = ("Launchers: scripts/serve.sh and scripts/serve.bat", "Server options", "Engine environment variables",
                "Measurement, test and debug switches")
ENV_COLUMNS = ("Variable", "Env", "Former variable")

# deliberate exceptions, each with its reason
READ_UNDOCUMENTED = {
    "MK_RC": "scripts/serve.bat's own variable: the server's exit code, checked after the server ends (not a setting)",
}
DOCUMENTED_NOT_IN_CODE = {
    "MK_CLIENT_KEY": "the variable the client tools of docs/CLIENTS.md read their copy of the key from (CONFIGURATION.md: "
                     "Not settings); nothing here reads it",
}


def _text(p):
    return p.read_text(encoding="utf-8", errors="replace")


def _files(*globs):
    return sorted({p for g in globs for p in ROOT.glob(g) if p.is_file()})


C_FILES = _files("*.cu", "*.cuh", "*.cpp", "*.h", "vision/*.cpp", "vision/*.h", "tools/*.cpp", "bench/*.cu", "bench/*.cuh",
                 "bench/*.cpp", "bench/*.h")
PY_FILES = _files("server/*.py", "scripts/*.py", "bench/*.py", "bench/suite/*.py", "tools/*.py", "vision/*.py")
LAUNCHERS = _files("scripts/serve.sh", "scripts/serve.bat")
BUILD_FILES = _files("Makefile", "build.ps1", "scripts/*.sh", "scripts/*.ps1", "scripts/*.bat")
DOCS = _files("README.md", "docs/*.md")
SUITE_FILES = _files("tests/conftest.py")  # (the other test files' MK_* literals are fixtures: fake names included)
CI_FILES = _files(".github/workflows/*.yml")


def read_names():
    """{name: where it is read}"""
    got = {}
    for p in C_FILES:
        t, f = _text(p), p.relative_to(ROOT).as_posix()
        for m in re.finditer(r'(?:getenv|mkenv::\w+)\s*\(\s*"(' + NAME + ')"', t):
            got.setdefault(m[1], f"{f} (getenv)")
        for m in re.finditer(r"for \(const char \* \w+ : \{(.*?)\}\)", t, re.S):  # (a list of names getenv'd in a loop)
            for n in re.findall(r'"(' + NAME + ')"', m[1]):
                got.setdefault(n, f"{f} (a name list)")
        for m in re.finditer(r'\{\s*"(' + NAME + r')",\s*&', t):  # (a table of names and the values they set)
            got.setdefault(m[1], f"{f} (a name table)")
    for p in PY_FILES:
        for n in re.findall(r"[\"'](" + NAME + r")[\"']", _text(p)):
            got.setdefault(n, p.relative_to(ROOT).as_posix())
    for p in LAUNCHERS:  # (their comment lines left out: a variable a header still lists is not read)
        code = "\n".join(ln for ln in _text(p).splitlines() if not re.match(r"\s*(#|@?rem\b|::)", ln, re.I))
        for n in re.findall(r"\b(" + NAME + r")\b", code):
            got.setdefault(n, p.relative_to(ROOT).as_posix())
    return got


def suite_names():
    """{name: file} of the test suite's own switches"""
    return {n: p.relative_to(ROOT).as_posix() for p in SUITE_FILES for n in re.findall(r"[\"'](" + NAME + r")[\"']", _text(p))}


def code_words():
    """every MK_* word of the code and the build files (macros, -D flags, messages included)"""
    return {n for p in C_FILES + PY_FILES + LAUNCHERS + BUILD_FILES for n in re.findall(r"\b(" + NAME + r")\b", _text(p))}


def conf_names():
    """(every MK_* name of CONFIGURATION.md, {name: line} of its environment tables' variable columns)"""
    every, env, h2, cols = set(), {}, "", None
    for i, ln in enumerate(_text(CONF).splitlines(), 1):
        every |= set(re.findall(r"\b(" + NAME + r")\b", ln))
        if ln.startswith("## "):
            h2 = ln[3:].strip()
        if not ln.startswith("|"):
            cols = None
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cols is None:  # (a table's header row)
            cols = cells
        elif h2 in ENV_SECTIONS and not set(ln) <= set("|-: "):
            for col, cell in zip(cols, cells):
                if col in ENV_COLUMNS:
                    for n in re.findall(r"\b(" + NAME + r")\b", cell):
                        env.setdefault(n, i)
    return every, env


class ConfigurationDocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.read, cls.code, cls.suite = read_names(), code_words(), suite_names()
        cls.every, cls.env = conf_names()

    def test_the_sources_are_found(self) -> None:
        # (a moved file or a changed pattern would make the checks below pass on nothing)
        self.assertGreater(len(self.read), 100)
        self.assertGreater(len(self.env), 100)
        for n, where in (("MK_KV", "loader.cu"), ("MK_L2_DN", "loader.cu"), ("MK_K1", "loader.cu"),
                         ("MK_MAX_CONNECTIONS", "server/"), ("MK_DRAFT", "scripts/serve.")):
            self.assertIn(where, self.read.get(n, ""), n)
        self.assertNotIn("MK_STATE", self.read)  # (state_files.cu's skip list: prefixes)
        # (an engine variable, the server options' Env column, a launcher's, a former one, a test switch)
        for n in ("MK_KV", "MK_AGENTS", "MK_PYTHON", "MK_K1", "MK_PROFILE"):
            self.assertIn(n, self.env)
        self.assertIn("MK_TESTS_NO_SKIP", self.suite)
        self.assertTrue(CI_FILES)

    def test_every_name_the_code_reads_is_documented(self) -> None:
        missing = {n: w for n, w in self.read.items() if n not in self.every and n not in READ_UNDOCUMENTED}
        self.assertEqual(missing, {}, "read by the code, but not in docs/CONFIGURATION.md (add it to its table there, or "
                         "to READ_UNDOCUMENTED here with the reason it is not a setting)")

    def test_every_documented_variable_is_read(self) -> None:
        dead = {n: f"CONFIGURATION.md:{i}" for n, i in self.env.items() if n not in self.read}
        self.assertEqual(dead, {}, "listed as an environment variable in docs/CONFIGURATION.md, but nothing reads it (remove "
                         "the row, or move it to the former variables if the engine still warns about it)")

    def test_no_doc_names_an_mk_name_the_code_does_not_have(self) -> None:
        stale = {}
        for p in DOCS:
            for i, ln in enumerate(_text(p).splitlines(), 1):
                for n in re.findall(r"\b(" + NAME + r")\b", ln):
                    if n not in self.code and n not in self.suite and n not in DOCUMENTED_NOT_IN_CODE:
                        stale.setdefault(n, f"{p.relative_to(ROOT).as_posix()}:{i}")
        self.assertEqual(stale, {}, "named in the docs, but in no source, script, build file or tests/conftest.py")

    def test_the_ci_sets_only_names_something_reads(self) -> None:
        unread = {n: p.relative_to(ROOT).as_posix() for p in CI_FILES for n in re.findall(r"\b(" + NAME + r")\b", _text(p))
                  if n not in self.read and n not in self.suite}
        self.assertEqual(unread, {}, "named in a CI workflow, but read by neither the code nor tests/conftest.py")


if __name__ == "__main__":
    unittest.main()
