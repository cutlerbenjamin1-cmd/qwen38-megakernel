"""The former compile-time flags: docs/CONFIGURATION.md's "Former flags" table, mk_shared.cuh's #error chain and the
sources agree. Each name the table lists stops the build with an #error that names it, the chain stops no other name,
no source still tests or defines one (an #ifndef default would make the -D a silent no-op below the #error) and no
build file passes one. Sources only (no build, no engine)."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONF = ROOT / "docs" / "CONFIGURATION.md"
SHARED = ROOT / "mk_shared.cuh"
NAME = r"[A-Z][A-Z0-9_]*[A-Z0-9]"


def _text(p):
    return p.read_text(encoding="utf-8", errors="replace")


def _files(*globs):
    return sorted({p for g in globs for p in ROOT.glob(g) if p.is_file()})


C_FILES = _files("*.cu", "*.cuh", "*.cpp", "*.h", "vision/*.cpp", "vision/*.h", "tools/*.cpp", "bench/*.cu", "bench/*.cuh",
                 "bench/*.cpp", "bench/*.h")
BUILD_FILES = _files("Makefile", "build.ps1", "scripts/*.sh", "scripts/*.ps1", "scripts/*.bat", "scripts/*.py", "bench/*.py",
                     "bench/suite/*.py", ".github/workflows/*.yml")
# deliberate exceptions, each with its reason
DEFINES_THEM = {
    "bench/kvattn_bench.cu": "defines the served values (after mk_shared.cuh's check) for kvattn_old.inc, a base revision's "
                             "decode attention that still tests them",
}


def table_rows(section):
    """{line: first cell} of the table under CONFIGURATION.md's '### <section>' heading"""
    rows, inside = {}, False
    for i, ln in enumerate(_text(CONF).splitlines(), 1):
        if ln.startswith("#"):
            inside = ln.strip() == "### " + section
            continue
        if inside and ln.startswith("|") and not set(ln) <= set("|-: "):
            rows[i] = ln.strip().strip("|").split("|")[0].strip()
    rows.pop(min(rows), None)  # (the header row)
    return rows


def table_names(section):
    """{name: CONFIGURATION.md line} of the backquoted names in the first column of a section's table"""
    return {n: i for i, cell in table_rows(section).items() for n in re.findall(r"`(" + NAME + r")`", cell)}


def error_chain():
    """({name: its #error text}, {mk_shared.cuh line numbers of the chain}): every #if / #elif of mk_shared.cuh whose
    only body is an #error saying the names it tests are built in"""
    lines, got, where = _text(SHARED).splitlines(), {}, set()
    for i, ln in enumerate(lines[:-1]):
        m = re.match(r"\s*#\s*(?:el)?if\s+(.*)$", ln)
        e = re.match(r"\s*#\s*error\s+(.*)$", lines[i + 1])
        if m and e and re.search(r"\b(is|are) built in\b", e[1]):
            for n in re.findall(r"defined\s*\(\s*(" + NAME + r")\s*\)", m[1]):
                got[n] = e[1]
            where |= {i + 1, i + 2}
    return got, where


class FormerFlagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.former = table_names("Former flags")
        cls.engine = table_names("Engine -D flags")
        cls.chain, cls.chain_lines = error_chain()

    def test_the_sources_are_found(self) -> None:
        # (a moved heading or a changed pattern would make the checks below pass on nothing)
        self.assertGreater(len(self.former), 30)
        self.assertGreater(len(self.engine), 10)
        for n in ("MK_WV", "MK_PF_FRAG_G", "A9_MX", "MK_MTP_KVC"):
            self.assertIn(n, self.former)
            self.assertIn(n, self.chain)
        self.assertIn("MK_MAXD", self.engine)

    def test_the_table_and_the_error_chain_list_the_same_names(self) -> None:
        self.assertEqual({n: f"CONFIGURATION.md:{i}" for n, i in self.former.items() if n not in self.chain}, {},
                         "a former flag of CONFIGURATION.md that mk_shared.cuh's #error chain does not stop")
        self.assertEqual(sorted(set(self.chain) - set(self.former)), [],
                         "stopped by mk_shared.cuh's #error chain, but not in CONFIGURATION.md's Former flags table")

    def test_each_error_names_its_flag(self) -> None:
        unnamed = {n: e for n, e in self.chain.items() if n not in e and "the -D" not in e}
        self.assertEqual(unnamed, {}, "an #error that does not name the -D it stops")

    def test_no_former_flag_is_also_an_engine_flag(self) -> None:
        both = {n: f"CONFIGURATION.md:{self.engine[n]}" for n in self.former if n in self.engine}
        self.assertEqual(both, {}, "listed as a former flag and as an Engine -D flag")

    def test_no_source_tests_or_defines_a_former_flag(self) -> None:
        names = "|".join(sorted(self.former, key=len, reverse=True))
        pat = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif|define|undef)\b.*\b(" + names + r")\b")
        found = {}
        for p in C_FILES:
            if p.relative_to(ROOT).as_posix() in DEFINES_THEM:
                continue
            for i, ln in enumerate(_text(p).splitlines(), 1):
                if p == SHARED and i in self.chain_lines:
                    continue
                m = pat.match(ln)
                if m:
                    found.setdefault(m[1], f"{p.relative_to(ROOT).as_posix()}:{i}")
        self.assertEqual(found, {}, "a former flag tested or defined outside mk_shared.cuh's #error chain")

    def test_no_build_file_passes_a_former_flag(self) -> None:
        names = "|".join(sorted(self.former, key=len, reverse=True))
        pat = re.compile(r"-D\s*(" + names + r")\b")
        found = {m[1]: p.relative_to(ROOT).as_posix() for p in BUILD_FILES for m in pat.finditer(_text(p))}
        self.assertEqual(found, {}, "a build file or script passes a -D the build refuses")


if __name__ == "__main__":
    unittest.main()
