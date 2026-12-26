"""The engine's C API without the library. qwen38_mk_c.h, the public header, declares every extern "C" function capi.cpp
defines, each with the same signature (both parsed here; and, with a compiler on PATH, the header compiled as C and
together with stubs of capi.cpp's definitions, which a changed signature fails). The ctypes declarations of the server
(server/mk_engine.py), scripts/capi_checks.py and bench/slots_bench.py match the header: the same return type, the same
number of arguments and the same C type in each place (an int where the C side has a long long, a missing argument or a
pointer where it takes a value would be memory the C side misreads). mk_engine.py's API_VERSION is the header's, and a
library of another version is refused. The page-locked host memory book (host_pin.h) counts what it allocates and
frees, and every pinned allocation of the library goes through it. An exception ends inside the call it came from, with
mk_last_error's text, also when there is no memory for that text. A cancel ends with the prefill call it was for, also when
the C API refuses that call's arguments, and a slot step's buffer size reaches the engine for that call only. A null array
is refused before anything runs."""
import ast
import ctypes
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402
from server_modules import SERVER, load as _load_mk_server  # noqa: E402

ROOT = SERVER.parent
HEADER = ROOT / "qwen38_mk_c.h"
DEF_RE = re.compile(r"^([A-Za-z_][\w \t\*]*?)\s*\b(mk_\w+)\s*\(([^)]*)\)\s*\{", re.M)
DECL_RE = re.compile(r"^([A-Za-z_][\w \t\*]*?)\s*\b(mk_\w+)\s*\(([^)]*)\)\s*;", re.M)
P = ctypes.POINTER
# the C types of the signatures and the ctypes each may be declared with (char * buffers: c_char_p, as the server passes
# create_string_buffer; pointers to pointers: an array of addresses)
C_TYPES = {
    "void": (None,), "void *": (ctypes.c_void_p,), "const char *": (ctypes.c_char_p,), "char *": (ctypes.c_char_p,),
    "int": (ctypes.c_int,), "int *": (P(ctypes.c_int),), "const int *": (P(ctypes.c_int),),
    "float": (ctypes.c_float,), "float *": (P(ctypes.c_float),), "double": (ctypes.c_double,),
    "long *": (P(ctypes.c_long),), "long long": (ctypes.c_longlong,), "long long *": (P(ctypes.c_longlong),),
    "unsigned long long": (ctypes.c_ulonglong,), "unsigned long long *": (P(ctypes.c_ulonglong),),
    "const float * const *": (P(ctypes.c_void_p), P(P(ctypes.c_float))),
}
# argument types ctypes gets wrong without argtypes (a Python int is passed as a C int, a float as a double)
NEEDS_ARGTYPES = {"float", "double", "long long", "unsigned long long"}


def _signatures(src, pattern):
    out = {}
    for ret, name, args in pattern.findall(src):
        types_ = []
        for a in (x.strip() for x in args.split(",")):
            if not a or a == "void":
                continue
            m = re.match(r"(.*?)\s*\b\w+$", a)  # (the type: all but the argument's name)
            types_.append(" ".join(m.group(1).replace("*", " * ").split()))
        out[name] = (" ".join(ret.replace("*", " * ").split()), types_)
    return out


def c_definitions():
    """{name: (return type, [argument types])} of the extern "C" functions defined in capi.cpp"""
    src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
    return _signatures(src[src.index('extern "C" {'):], DEF_RE)


def c_signatures():
    """{name: (return type, [argument types])} of the functions qwen38_mk_c.h declares"""
    src = re.sub(r"/\*.*?\*/", " ", HEADER.read_text(encoding="utf-8"), flags=re.S)
    return _signatures(src, DECL_RE)


def header_version():
    return int(re.search(r"^#define QWEN38_MK_API_VERSION (\d+)$", HEADER.read_text(encoding="utf-8"), re.M).group(1))


class _Fn:
    """a C function of the fake library: what Engine sets on it, and a plausible result when Engine calls it"""

    RESULTS = {"mk_new": 1, "mk_new_mtp": 1, "mk_has_mtp": 1, "mk_exact": 0, "mk_n_vocab": 16, "mk_last_error": b"",
               "mk_build_info": b'{"commit": "test", "flags": ""}'}

    def __init__(self, name, lib):
        self.name, self.lib, self.restype, self.argtypes = name, lib, "unset", "unset"

    def __call__(self, *a):
        self.lib.calls.append(self.name)
        if self.name == "mk_api_version":
            return self.lib.version
        if self.name == "mk_stats2":  # (out[i] = 10 + i, up to cap)
            n = min(a[2], len(self.lib.stats2))
            for i in range(n):
                a[1][i] = self.lib.stats2[i]
            return n
        return self.lib.results.get(self.name, self.RESULTS.get(self.name, 0))


class _Lib:
    def __init__(self, names, version=None, results=None):
        self.calls, self.stats2, self.results = [], [10 + i for i in range(7)], results or {}
        self.version = header_version() if version is None else version
        self.fns = {n: _Fn(n, self) for n in names}

    def __getattr__(self, name):
        if name.startswith("mk_") and name in self.fns:
            return self.fns[name]
        raise AttributeError(name)


def _engine(mk, lib, mtp=None):
    # (PyDLL: the engine's second handle of the library, for the calls that keep the interpreter's lock)
    with mock.patch.object(ctypes, "CDLL", lambda path: lib), mock.patch.object(ctypes, "PyDLL", lambda path: lib):
        return mk.Engine("libqwen38mk.so", "model.gguf", 4096, 4, None, -1, mtp)


class HeaderTests(unittest.TestCase):
    def test_the_header_declares_every_export_of_capi(self) -> None:
        sigs, defs = c_signatures(), c_definitions()
        self.assertGreater(len(defs), 60)  # (the parsers found the C API)
        self.assertEqual(sorted(set(defs) - set(sigs)), [], "defined in capi.cpp, not declared in qwen38_mk_c.h")
        self.assertEqual(sorted(set(sigs) - set(defs)), [], "declared in qwen38_mk_c.h, not defined in capi.cpp")
        for name, sig in defs.items():
            self.assertEqual(sigs[name], sig, name)
        for t in {t for r, a in sigs.values() for t in [r, *a]}:
            self.assertIn(t, C_TYPES, f"a C type this test does not map: {t!r}")

    def test_the_parsers_read_a_multi_line_signature(self) -> None:
        for sigs in (c_signatures(), c_definitions()):
            self.assertEqual(sigs["mk_slot_begin2"], ("int", ["void *", "int", "const int *", "int", "float", "float",
                                                              "int", "float", "unsigned long long", "int", "int"]))
            self.assertEqual(sigs["mk_prefill_img"][1][-2:], ["const float * const *", "int"])
            self.assertEqual(sigs["mk_last_error"], ("const char *", []))
            self.assertEqual(sigs["mk_stats2"], ("int", ["void *", "long long *", "int"]))

    def test_the_versions_agree(self) -> None:
        mk = _load_mk_server()
        self.assertEqual(mk.API_VERSION, header_version())
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        self.assertRegex(src, r"\nint mk_api_version\(\) \{ return QWEN38_MK_API_VERSION; \}\n")
        self.assertIn('#include "qwen38_mk_c.h"', src)

    def test_the_header_is_c(self) -> None:
        cc = next(((n, shutil.which(n)) for n in ((("cl",) if os.name == "nt" else ()) + ("cc", "gcc", "clang"))
                   if shutil.which(n)), None)
        if cc is None:
            self.skipTest("no C compiler on PATH (cc, gcc, clang; Windows: cl)")
        with tempfile.TemporaryDirectory(prefix="mk-capi-c-") as d:
            shutil.copy(HEADER, d)
            Path(d, "t.c").write_text('#include "qwen38_mk_c.h"\n'
                                      "int main(void) { return QWEN38_MK_API_VERSION > 0 ? 0 : 1; }\n", encoding="utf-8")
            cmd = ([cc[1], "/nologo", "/Zs", "/TC", "/W4", "/WX", "t.c"] if cc[0] == "cl" else
                   [cc[1], "-std=c99", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "t.c"])
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_capi_s_definitions_compile_against_the_header(self) -> None:
        """capi.cpp's definitions with empty bodies, after the header: they compile, and one whose argument type differs
        from its declaration does not (the check capi.cpp's own build makes)"""
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        defs = DEF_RE.findall(src[src.index('extern "C" {'):])

        def tu(change=None):
            out = ['#include "qwen38_mk_c.h"', 'extern "C" {']
            for ret, name, args in defs:
                if name == change:
                    args = re.sub(r"\bint (\w+)$", r"long long \1", args.strip())
                body = "" if ret.strip() == "void" else "return {};"
                out.append(f"{ret.strip()} {name}({args}) {{ {body} }}")
            return "\n".join(out + ["}", ""])

        self.assertNotEqual(tu("mk_step"), tu())
        with tempfile.TemporaryDirectory(prefix="mk-capi-stub-") as d:
            cmd = compiler(d)
            if cmd is None:
                self.skipTest(NO_CXX)
            shutil.copy(HEADER, d)
            for change, ok in ((None, True), ("mk_step", False)):
                Path(d, "stub.cpp").write_text(tu(change), encoding="utf-8")
                lib = "stub.dll" if os.name == "nt" else "stub.so"
                r = subprocess.run(cmd("stub.cpp", lib), cwd=d, capture_output=True, text=True, timeout=300)
                self.assertEqual(r.returncode == 0, ok, f"{change}: {r.stdout}{r.stderr}")


class EngineSignatureTests(unittest.TestCase):
    def test_the_declarations_match_the_header(self) -> None:
        sigs = c_signatures()
        mk = _load_mk_server()
        for mtp in (None, "draft.gguf"):  # (mk_new, or mk_new_mtp with --mtp)
            lib = _Lib(sigs)
            _engine(mk, lib, mtp)
            declared = {n: f for n, f in lib.fns.items() if f.argtypes != "unset" or f.restype != "unset"}
            self.assertGreater(len(declared), 50)
            self.assertIn("mk_stats2", declared)
            for name, f in declared.items():
                ret, args = sigs[name]
                self.assertIn(f.restype, C_TYPES[ret], f"{name}: returns {ret}")
                self.assertIsInstance(f.argtypes, list, f"{name}: no argtypes")
                self.assertEqual(len(f.argtypes), len(args), f"{name}: {len(args)} arguments in qwen38_mk_c.h")
                for i, (have, want) in enumerate(zip(f.argtypes, args)):
                    self.assertIn(have, C_TYPES[want], f"{name}: argument {i + 1} is {want}")

    def test_the_bench_s_declarations_match_the_header(self) -> None:
        sigs = c_signatures()
        spec = importlib.util.spec_from_file_location("slots_bench_under_test", ROOT / "bench" / "slots_bench.py")
        sb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sb)
        lib = _Lib(sigs, results={"mk_new2": 1})
        with mock.patch.object(ctypes, "CDLL", lambda path: lib):
            sb.Eng("libqwen38mk.so", "model.gguf", 4, None)
        declared = {n: f for n, f in lib.fns.items() if f.argtypes != "unset" or f.restype != "unset"}
        self.assertIn("mk_slots_step_mixed", declared)
        for name, f in declared.items():
            ret, args = sigs[name]
            self.assertIn(f.restype, C_TYPES[ret], f"{name}: returns {ret}")
            self.assertEqual([t in C_TYPES[w] for t, w in zip(f.argtypes, args)], [True] * len(args), name)
            self.assertEqual(len(f.argtypes), len(args), name)

    def test_the_gpu_checks_declarations_match_the_header(self) -> None:
        """scripts/capi_checks.py sets its declarations in place (L.mk_x.argtypes = [...]): each matches, a function it
        calls whose result is not an int has its restype, and one whose arguments ctypes cannot pass unaided (float,
        double, long long) has its argtypes"""
        sigs, path = c_signatures(), ROOT / "scripts" / "capi_checks.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        ns = {"ctypes": ctypes}
        for node in ast.walk(tree):  # (the file's names for ctypes types: vp, ip = ctypes.c_void_p, ...)
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                t, v = node.targets[0], node.value
                for n, e in (zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]):
                    if isinstance(n, ast.Name) and isinstance(e, (ast.Attribute, ast.Call)) and "ctypes." in ast.unparse(e):
                        try:  # (only expressions of ctypes and those names: a type, kept)
                            val = eval(compile(ast.Expression(e), str(path), "eval"), {"__builtins__": {}}, ns)  # noqa: S307
                        except Exception:
                            continue
                        if isinstance(val, type):
                            ns[n.id] = val
        decl, called = {}, set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("mk_"):
                called.add(node.func.attr)
            if not isinstance(node, ast.Assign):
                continue
            for tgt in node.targets:
                pairs = (zip(tgt.elts, node.value.elts) if isinstance(tgt, ast.Tuple) and isinstance(node.value, ast.Tuple)
                         else [(tgt, node.value)])
                for t, v in pairs:
                    if (isinstance(t, ast.Attribute) and t.attr in ("restype", "argtypes") and isinstance(t.value, ast.Attribute)
                            and t.value.attr.startswith("mk_")):
                        val = eval(compile(ast.Expression(v), str(path), "eval"), ns)  # noqa: S307 (the repo's own file)
                        decl.setdefault(t.value.attr, {}).setdefault(t.attr, []).append(val)
        self.assertGreater(len(decl), 20)
        for name, d in decl.items():
            self.assertIn(name, sigs, f"{name}: not in qwen38_mk_c.h")
            ret, args = sigs[name]
            for r in d.get("restype", []):
                self.assertIn(r, C_TYPES[ret], f"{name}: returns {ret}")
            for a in d.get("argtypes", []):
                self.assertEqual(len(a), len(args), f"{name}: {len(args)} arguments in qwen38_mk_c.h")
                for i, (have, want) in enumerate(zip(a, args)):
                    self.assertIn(have, C_TYPES[want], f"{name}: argument {i + 1} is {want}")
        for name in called:
            self.assertIn(name, sigs, f"{name}: not in qwen38_mk_c.h")
            ret, args = sigs[name]
            if ret not in ("int", "void"):
                self.assertIn("restype", decl.get(name, {}), f"{name} returns {ret}: no restype")
            if NEEDS_ARGTYPES & set(args):
                self.assertIn("argtypes", decl.get(name, {}), f"{name} takes {args}: no argtypes")


class VersionAndStatsTests(unittest.TestCase):
    def test_a_library_of_another_version_is_refused_before_the_load(self) -> None:
        mk, sigs = _load_mk_server(), c_signatures()
        lib = _Lib(sigs, version=header_version() + 1)
        with self.assertRaises(RuntimeError) as cm:
            _engine(mk, lib)
        self.assertIn(f"C API version {header_version() + 1}", str(cm.exception))
        self.assertIn(f"needs version {header_version()}", str(cm.exception))
        self.assertEqual(lib.calls, ["mk_api_version"])  # (nothing loaded)
        lib = _Lib(sigs)
        _engine(mk, lib)
        self.assertEqual(lib.calls[:2], ["mk_api_version", "mk_new"])
        # a library before mk_api_version (and mk_stats2): loaded, with what its exports offer
        old = _Lib({n: s for n, s in sigs.items() if n not in ("mk_api_version", "mk_stats2")})
        e = _engine(mk, old)
        self.assertNotIn("mk_api_version", old.calls)
        self.assertEqual((e.stats(), e.pinned_bytes(), e.pinned_mib()), ((0, 0, 0), None, None))

    def test_stats_and_pinned_memory_come_from_mk_stats2(self) -> None:
        mk, sigs = _load_mk_server(), c_signatures()
        lib = _Lib(sigs)
        lib.stats2 = [2 ** 33, 2 ** 34 + 1, 2 ** 32 + 5, 8, 7, 3, 3 * 2 ** 30 + 2 ** 19]  # (past 32 bits: long on Windows)
        e = _engine(mk, lib)
        lib.calls.clear()
        self.assertEqual(e.stats(), (2 ** 33, 2 ** 34 + 1, 2 ** 32 + 5))
        self.assertEqual(e.pinned_bytes(), 3 * 2 ** 30 + 2 ** 19)
        self.assertEqual(e.pinned_mib(), 3072.5)
        self.assertNotIn("mk_stats", lib.calls)
        lib.stats2 = []  # (mk_stats2 fails: stats from mk_stats, no pinned total)
        self.assertEqual((e.stats(), e.pinned_bytes()), ((0, 0, 0), None))
        self.assertIn("mk_stats", lib.calls)

    def test_props_and_the_startup_lines_show_the_pinned_memory(self) -> None:
        import test_mk_server as base
        mk = _load_mk_server()

        class Eng(base._GgufEngine):
            def __init__(self, mib):
                super().__init__("")
                self.mib = mib

            def pinned_mib(self):
                return self.mib

        args = types.SimpleNamespace(lib="libqwen38mk.so", model="test.gguf", ctx=4096, draft=4, draft_vocab=None, kv="q8",
                                     no_mtp=False, mtp=None, mmproj=None, ck_every=0, ck_msgs=0, chat_template_src=None)
        CO = mk.ContextOverflow
        self.addCleanup(setattr, CO, "RESERVE", CO.RESERVE)
        for mib, lines in ((2176.4, ["pinned host memory: 2,176.4 MiB"]), (None, [])):
            eng, err = Eng(mib), io.StringIO()
            with mock.patch.object(mk, "Engine", lambda *a: eng), mock.patch.object(sys, "stderr", err), \
                    mock.patch.object(mk, "CON", mk.Console()):
                srv = mk.Server(args)
            self.assertEqual(re.findall(r"pinned host memory: [^\n]*", err.getvalue()), lines, err.getvalue())
            self.assertEqual(srv.engine_info()["pinned_host_mib"], mib)
        srv.eng.mib = 4000.0  # (/props reads it now)
        self.assertEqual(srv.engine_info()["pinned_host_mib"], 4000.0)


class ReplyReserveMaxdTests(unittest.TestCase):
    """the reply reserve follows mk_build_info's maxd (the library's own MAXD) before its flags, which only a library
    without the field is read by"""

    def test_the_build_s_maxd_comes_first(self) -> None:
        rr = _load_mk_server().reply_reserve
        self.assertEqual([rr({"commit": "x", "flags": "", "maxd": 16}), rr({"flags": "unknown", "maxd": 16}),
                          rr({"flags": "-DMK_MAXD=16", "maxd": 8}), rr({"flags": "", "maxd": 8})], [19, 19, 16, 16])
        # a field that is no positive integer is not one: the flags decide
        self.assertEqual([rr({"flags": "-DMK_MAXD=16", "maxd": m}) for m in ("8", True, 0, -1, 8.0, None)], [19] * 6)
        self.assertEqual([rr({"flags": "", "maxd": m}) for m in ("16", True, 1.5)], [16] * 3)
        # build info that is not JSON (MKFLAGS with a quote): the field after the flags, else the flags
        raw = '{"commit": "x", "flags": "-DMK_TAG="a" -DMK_MAXD=8", "cuda": "13.2", "maxd": %s}'
        self.assertEqual([rr({"raw": raw % 16}), rr({"raw": raw % 8}), rr({"raw": raw.replace(', "maxd": %s', "")})],
                         [19, 16, 16])


# ---- host_pin.h: the page-locked host memory book, around a fake CUDA runtime (malloc / free) ----
FAKE_CUDA = r'''
#include <atomic>
#include <cstdlib>
#include <thread>
#include <vector>
enum cudaError { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
typedef enum cudaError cudaError_t;
static std::atomic<int> g_fail{0}; // the next cudaHostAlloc fails
static std::atomic<int> g_live{0}; // blocks the fake runtime holds
static cudaError_t cudaHostAlloc(void ** p, size_t n, unsigned) {
    if (g_fail.exchange(0)) return cudaErrorMemoryAllocation;
    *p = std::malloc(n ? n : 1);
    g_live++;
    return cudaSuccess;
}
static cudaError_t cudaFreeHost(void * p) {
    if (p) {
        std::free(p);
        g_live--;
    }
    return cudaSuccess;
}
'''
PIN_TESTS = r'''
EXPORT void * mkt_alloc(unsigned long long n) {
    void * p = nullptr;
    return mk_host_alloc(&p, (size_t) n, 0) == cudaSuccess ? p : nullptr;
}
EXPORT int mkt_alloc_typed(unsigned long long n, void ** out) { // (the template: float **)
    float * p = reinterpret_cast<float *>(out);
    const cudaError_t e = mk_host_alloc(&p, (size_t) n, 0);
    *out = p;
    return (int) e;
}
EXPORT void * mkt_raw(unsigned long long n) { // (not through the book)
    void * p = nullptr;
    return cudaHostAlloc(&p, (size_t) n, 0) == cudaSuccess ? p : nullptr;
}
EXPORT int mkt_free(void * p) { return (int) mk_host_free(p); }
EXPORT unsigned long long mkt_pinned() { return (unsigned long long) mk_host_pinned(); }
EXPORT int mkt_live() { return g_live.load(); }
EXPORT void mkt_fail_next() { g_fail = 1; }
EXPORT unsigned long long mkt_threads(int n, int iters) { // n threads allocating and freeing at once
    std::vector<std::thread> th;
    for (int t = 0; t < n; t++)
        th.emplace_back([=] {
            std::vector<void *> held;
            for (int i = 0; i < iters; i++) {
                void * p = nullptr;
                if (mk_host_alloc(&p, (size_t) (16 + (i * 7 + t) % 512), 0) == cudaSuccess) held.push_back(p);
                if (i % 3 == 2 && !held.empty()) {
                    mk_host_free(held.back());
                    held.pop_back();
                }
            }
            for (void * p : held) mk_host_free(p);
        });
    for (auto & x : th) x.join();
    return (unsigned long long) mk_host_pinned();
}
'''


class HostPinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-hostpin-")
        cls.L = None
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            pin = (ROOT / "host_pin.h").read_text(encoding="utf-8")
            if "#include <cuda_runtime.h>\n" not in pin:
                raise LookupError("host_pin.h no longer includes <cuda_runtime.h>: update tests/test_engine_capi.py")
            src = Path(cls.dir, "hostpin.cpp")
            src.write_text(EXPORT + FAKE_CUDA + pin.replace("#pragma once\n", "").replace("#include <cuda_runtime.h>\n", "")
                           + PIN_TESTS, encoding="utf-8")
            lib = Path(cls.dir, "hostpin.dll" if os.name == "nt" else "hostpin.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            L = cls.L = ctypes.CDLL(str(lib))
            ull, vp = ctypes.c_ulonglong, ctypes.c_void_p
            L.mkt_alloc.restype, L.mkt_alloc.argtypes = vp, [ull]
            L.mkt_alloc_typed.restype, L.mkt_alloc_typed.argtypes = ctypes.c_int, [ull, P(vp)]
            L.mkt_raw.restype, L.mkt_raw.argtypes = vp, [ull]
            L.mkt_free.restype, L.mkt_free.argtypes = ctypes.c_int, [vp]
            L.mkt_pinned.restype = L.mkt_threads.restype = ull
            L.mkt_threads.argtypes = [ctypes.c_int, ctypes.c_int]
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.L is not None:
            unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_the_book_counts_what_it_allocates_and_frees(self) -> None:
        L = self.L
        self.assertEqual((L.mkt_pinned(), L.mkt_live()), (0, 0))
        a = L.mkt_alloc(1000)
        t, t2 = ctypes.c_void_p(), ctypes.c_void_p()
        self.assertEqual(L.mkt_alloc_typed(24, ctypes.byref(t)), 0)  # (cuda_runtime.h's template form: a float **)
        self.assertTrue(a and t.value)
        self.assertEqual((L.mkt_pinned(), L.mkt_live()), (1024, 2))
        L.mkt_fail_next()  # (a failed allocation: nothing counted, a null pointer)
        self.assertIsNone(L.mkt_alloc(5000))
        L.mkt_fail_next()
        self.assertEqual(L.mkt_alloc_typed(7, ctypes.byref(t2)), 2)
        self.assertIsNone(t2.value)
        self.assertEqual((L.mkt_pinned(), L.mkt_live()), (1024, 2))
        raw = L.mkt_raw(64)  # (a pointer the book did not count: freed, the total unchanged)
        self.assertEqual((L.mkt_free(raw), L.mkt_pinned(), L.mkt_live()), (0, 1024, 2))
        self.assertEqual((L.mkt_free(None), L.mkt_pinned()), (0, 1024))
        self.assertEqual((L.mkt_free(a), L.mkt_pinned(), L.mkt_live()), (0, 24, 1))
        self.assertEqual((L.mkt_free(t.value), L.mkt_pinned(), L.mkt_live()), (0, 0, 0))

    def test_threads_at_once(self) -> None:
        base = self.L.mkt_pinned()
        self.assertEqual(self.L.mkt_threads(8, 3000), base)


class PinnedCallsTests(unittest.TestCase):
    def test_every_pinned_allocation_of_the_library_goes_through_the_book(self) -> None:
        """the engine's and the C API's sources call mk_host_alloc / mk_host_free, never the runtime's own page-locked
        allocators (whose bytes would be missing from mk_stats2's total)"""
        direct = re.compile(r"\b(cudaHostAlloc|cudaMallocHost|cudaHostRegister|cudaFreeHost|cudaHostUnregister)\s*\(")
        hits, seen = [], 0
        for p in sorted(ROOT.iterdir()):
            if p.suffix in (".cu", ".cpp", ".h", ".cuh") and p.name != "host_pin.h":
                for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    seen += "mk_host_alloc(" in line
                    if direct.search(line.split("//")[0]):
                        hits.append(f"{p.name}:{i}: {line.strip()}")
        self.assertEqual(hits, [])
        self.assertGreater(seen, 8)  # (the allocations are there, through the book)


# capi.cpp's own error helpers (@ERR@) and caught(), with an operator new that can fail
ERR_TU = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
static bool NO_MEM = false;
void * operator new(size_t n) {
    void * p = NO_MEM ? nullptr : malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void * p) noexcept { free(p); }
void operator delete(void * p, size_t) noexcept { free(p); }
@ERR@
@CAUGHT@
struct Odd {};
// a call that ends in an exception with a text of n bytes (n < 0: not a std::exception), without memory from then on
static int call(int n, bool no_mem) {
    const std::string text(n < 0 ? 0 : n, 'x');
    int r = 0;
    try {
        r = caught(-1, [&]() -> int {
            if (n < 0) throw Odd{};
            const std::runtime_error e(text);
            NO_MEM = no_mem;
            throw e;
        });
    } catch (...) {
        r = 99; // (it would end the caller's process)
    }
    NO_MEM = false;
    return r;
}
int main() {
    for (int n : {100, -1, 3}) {
        const int r = call(n, false);
        printf("%d %zu %s\n", r, strlen(g_err.c_str()), g_err.substr(0, 20).c_str());
    }
    g_err = std::string();
    g_err.shrink_to_fit();
    const int r = call(4000, true);
    printf("%d %s\n", r, g_err.substr(0, 20).c_str());
}
'''


class ErrorTextTests(unittest.TestCase):
    def test_no_memory_for_the_error_s_text(self) -> None:
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        a = src.index("\nnamespace {\n") + len("\nnamespace {\n")
        b = src.index("\n// libllama's log during mk_new's", a)
        c = src.index("\ntemplate <class R, class F> R caught(")
        caught = src[c:src.index("\n}\n", c) + 3]
        with tempfile.TemporaryDirectory(prefix="mk-capi-err-") as d:
            cmd = compiler(d)
            if cmd is None:
                self.skipTest(NO_CXX)
            t, exe = Path(d, "err.cpp"), Path(d, "err.exe")
            t.write_text(ERR_TU.replace("@ERR@", src[a:b]).replace("@CAUGHT@", caught), encoding="utf-8")
            r = subprocess.run(cmd(t, exe, shared=False), cwd=d, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.stdout.splitlines(),
                         ["-1 100 " + "x" * 20, "-1 17 unknown exception", "-1 3 xxx", "-1 out of memory"], r.stderr)


# capi.cpp's prefill calls (@CALLS@) over an engine whose own prefills clear the cancel flag, as MKEngine's do
CANCEL_TU = r'''
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKCancelled : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKImage { int pos, nx, ny; const float * embd; };
struct llama_model;
struct llama_vocab;
struct Warmer { double pause() { return 0.0; } };
static int flag = 0, ran = 0, held = 0; // (the cancel flag; the engine's calls; the buffer the last slot step saw)
namespace mkslots {
static int & per() {
    static int v = INT_MAX;
    return v;
}
}
namespace mkstep {
enum { STEP, START, DRAIN };
static int & op() {
    static int v = STEP;
    return v;
}
}
namespace mkfeed {
static const std::vector<int> *& toks() {
    static const std::vector<int> * v = nullptr;
    return v;
}
static int & len() {
    static int v = 0;
    return v;
}
}
struct MKEngine {
    int step(std::vector<int> &) { return 0; } // (step ahead: tests/test_step_ahead.py)
    int cut = 0; // (truncate's length)
    void truncate(int len) { cut = len; }
    int slot_prefill(int, int budget) { return mkfeed::toks() ? 100 * mkfeed::len() + (int) mkfeed::toks()->size() - budget : -7; }
    int done() { return ran++, flag = 0, 5; }
    int prefill(const std::vector<int> &, int = -1) { return done(); }
    int prefill(const std::vector<int> &, const std::vector<int> &, int) { return done(); }
    int prefill(const std::vector<int> &, const std::vector<int> &, int, const std::vector<MKImage> &) { return done(); }
    // (the chunk, which clears the flag; another thread sets it again, for the next chunk; the step fails)
    std::vector<std::vector<int>> slots_step_mixed(int, int, const std::vector<int> &, int & remain) {
        remain = 3, done(), flag = 1, held = mkslots::per();
        throw std::runtime_error("the step");
    }
    std::vector<std::vector<int>> slots_step(const std::vector<int> & s) {
        held = mkslots::per();
        return std::vector<std::vector<int>>(s.size(), std::vector<int>(2, 7)); // (two tokens each, whatever the buffer)
    }
    void cancel(bool on) { flag = on; }
    bool side_active() const { return false; }
    void side_drop() {}
    void reset() {}
};
@ERR@
@GUARDED@
@CALLS@
static void show(int r) { // (the call's result, the flag after it, the engine's calls)
    printf("%d %d %d\n", r, flag, ran);
    flag = 1, ran = 0;
}
int main() {
    MKEngine e;
    Handle h;
    h.eng = &e;
    int t[2] = {1, 2}, out[8], counts[1], remain = 0;
    flag = 1;
    show(mk_prefill(&h, nullptr, 2));
    show(mk_prefill_ck(&h, nullptr, 2, 1));
    show(mk_prefill_cks(&h, t, 2, nullptr, 3, -1));
    show(mk_prefill_img(&h, t, 2, nullptr, 0, -1, nullptr, nullptr, nullptr, nullptr, 1));
    show(mk_slots_step_mixed(&h, 0, 4, nullptr, 1, out, 8, counts, &remain));
    show(mk_prefill(&h, t, 2));
    show(mk_slots_step_mixed(&h, 0, 4, t, 1, out, 8, counts, &remain));
    // a feed: its tokens reach the engine for that call only, behind a truncate; none is refused
    int r = mk_feed(&h, 9, t, 2);
    printf("%d %d %d\n", r, e.cut, mkfeed::toks() == nullptr);
    r = mk_slot_feed(&h, 0, 9, t, 2);
    printf("%d %d %d\n", r, mk_feed(&h, 8, t, 0), mk_slot_feed(&h, 0, 8, nullptr, 2));
    printf("%d %d\n", e.cut, mkfeed::toks() == nullptr);
    flag = 1, ran = 0;
    // the engine sees each slot step's buffer, and only during that call; slots_out holds what the engine let through
    printf("%d %d\n", held, mkslots::per() == INT_MAX);
    for (int per : {5, 1}) {
        const int r = mk_slots_step(&h, t, 1, out, per, counts);
        printf("%d %d %d\n", r, held, mkslots::per() == INT_MAX);
    }
}
'''


class CancelFlagTests(unittest.TestCase):
    def test_a_cancel_ends_with_a_refused_prefill_and_a_slot_step_s_buffer_reaches_the_engine(self) -> None:
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        a = src.index("\nnamespace {\n") + len("\nnamespace {\n")
        err = src[a:src.index("\n// libllama's log during mk_new's", a)]
        a = src.index("\nstruct Handle {\n")
        guarded = src[a:src.index("\n// f()'s result; an exception", a)]
        calls = []
        for head in ("static void slots_out(", "int mk_slots_step(", "int mk_slots_step_mixed(", "int mk_prefill(",
                     "int mk_prefill_ck(", "int mk_prefill_cks(", "int mk_prefill_img(", "int mk_feed(", "int mk_slot_feed("):
            a = src.index("\n" + head)
            calls.append(src[a:src.index("\n}\n", a) + 3])
        tu = CANCEL_TU.replace("@ERR@", err).replace("@GUARDED@", guarded).replace("@CALLS@", "".join(calls))
        with tempfile.TemporaryDirectory(prefix="mk-capi-cancel-") as d:
            cmd = compiler(d)
            if cmd is None:
                self.skipTest(NO_CXX)
            t, exe = Path(d, "cancel.cpp"), Path(d, "cancel.exe")
            t.write_text(tu, encoding="utf-8")
            r = subprocess.run(cmd(t, exe, shared=False), cwd=d, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        # (null arrays: refused, the engine not called, no flag left for the next prompt; then a prefill that runs, and a
        # mixed step that fails after its chunk: the flag set meanwhile stays)
        self.assertEqual(r.stdout.splitlines(), ["-1 0 0"] * 5 + ["5 0 1", "-1 1 1", "5 9 1", "900 -1 -1", "9 1", "8 1", "0 5 1", "-1 1 1"], r.stderr)


# the calls that fill a caller's arrays (@CALLS@), each with a null one, over an engine that counts its runs
NULL_TU = r'''
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKCancelled : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKStats { long long cycles = 5, drafted = 6, accepted = 7; };
struct llama_model;
struct llama_vocab;
struct Warmer { double pause() { return 0.0; } };
static int ran = 0; // (the engine's and libllama's calls)
namespace mkslots {
static int & per() {
    static int v = INT_MAX;
    return v;
}
}
namespace mkstep {
enum { STEP, START, DRAIN };
static int & op() {
    static int v = STEP;
    return v;
}
}
namespace mkfeed {
static const std::vector<int> *& toks() {
    static const std::vector<int> * v = nullptr;
    return v;
}
static int & len() {
    static int v = 0;
    return v;
}
}
struct MKEngine {
    MKStats stats;
    MKStats slot_stats(int) const { return stats; }
    int n_draft() const { return 7; }
    void step(std::vector<int> & v) { ran++, v = {11, 12}; }
    std::vector<std::vector<int>> slots_step_mixed(int, int, const std::vector<int> & s, int & remain) { return remain = 3, slots_step(s); }
    std::vector<std::vector<int>> slots_step(const std::vector<int> & s) {
        ran++;
        return std::vector<std::vector<int>>(s.size(), std::vector<int>(2, 7));
    }
    void cancel(bool) {}
    bool side_active() const { return false; }
    void side_drop() {}
    void reset() {}
};
// (libllama: three tokens for any text, three bytes for any token; a buffer too small: -3)
static bool llama_vocab_is_eog(const llama_vocab *, int) { return false; }
static int llama_tokenize(const llama_vocab *, const char * text, int len, int * out, int cap, bool, bool) {
    ran += len > 0 && text[0];
    if (cap < 3) return -3;
    for (int i = 0; i < 3; i++) out[i] = 100 + i;
    return 3;
}
static int llama_token_to_piece(const llama_vocab *, int, char * buf, int cap, int, bool) {
    ran++;
    if (cap < 3) return -3;
    memcpy(buf, "abc", 3);
    return 3;
}
@ERR@
@GUARDED@
@CALLS@
static void show(const char * what, int r) {
    printf("%s %d %d %s\n", what, r == INT_MIN ? -99 : r, ran, g_err.c_str());
    ran = 0, g_err = "";
}
int main() {
    MKEngine e;
    Handle h;
    h.eng = &e;
    int s[1] = {0}, out[16], counts[1], remain = 0;
    char buf[8];
    show("step", mk_step(&h, nullptr, 16));
    show("slots out", mk_slots_step(&h, s, 1, nullptr, 8, counts));
    show("slots counts", mk_slots_step(&h, s, 1, out, 8, nullptr));
    show("mixed out", mk_slots_step_mixed(&h, 0, 4, s, 1, nullptr, 8, counts, &remain));
    show("mixed counts", mk_slots_step_mixed(&h, 0, 4, s, 1, out, 8, nullptr, &remain));
    show("tokens", mk_tokenize(&h, "x", 1, nullptr, 4));
    show("text", mk_tokenize(&h, nullptr, 1, out, 4));
    show("tokens2", mk_tokenize2(&h, "x", 1, nullptr, 4, 0, 1));
    show("piece", mk_piece(&h, 1, nullptr, 8));
    // allowed: no slots (a chunk alone), no buffer (the length), a counter that is not wanted
    show("a chunk alone", mk_slots_step_mixed(&h, 0, 4, nullptr, 0, nullptr, 0, nullptr, nullptr));
    show("tokens of 0", mk_tokenize(&h, "x", 1, nullptr, 0));
    show("piece of 0", mk_piece(&h, 1, nullptr, 0));
    long c = 0, d = 0, a = 0;
    show("slot stats", mk_slot_stats(&h, 0, &c, nullptr, &a));
    printf("%ld %ld\n", c, a);
    show("slot stats", mk_slot_stats(&h, 0, &c, &d, &a));
    printf("%ld %ld %ld\n", c, d, a);
    c = a = 0;
    mk_stats(&h, nullptr, &c, nullptr);
    mk_stats(&h, nullptr, nullptr, &a);
    printf("%ld %ld\n", c, a);
    // and with every array
    show("step", mk_step(&h, out, 16));
    show("slots", mk_slots_step(&h, s, 1, out, 8, counts));
    show("tokens", mk_tokenize(&h, "x", 1, out, 4));
    show("piece", mk_piece(&h, 1, buf, 8));
}
'''


class NullArrayTests(unittest.TestCase):
    def test_a_null_array_is_refused_before_anything_runs(self) -> None:
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        a = src.index("\nnamespace {\n") + len("\nnamespace {\n")
        err = src[a:src.index("\n// libllama's log during mk_new's", a)]
        a = src.index("\nstruct Handle {\n")
        guarded = src[a:src.index('\n}\n\nextern "C" {', a)]
        calls = []
        for head in ("static void slots_out(", "int mk_slots_step(", "int mk_slots_step_mixed(", "int mk_slot_stats(", "int mk_tokenize(",
                     "int mk_tokenize2(", "int mk_piece(", "int mk_step_ahead(", "int mk_step(",
                     "void mk_stats("):
            a = src.index("\n" + head)
            calls.append(src[a:src.index("\n}\n", a) + 3])
        tu = NULL_TU.replace("@ERR@", err).replace("@GUARDED@", guarded).replace("@CALLS@", "".join(calls))
        with tempfile.TemporaryDirectory(prefix="mk-capi-null-") as d:
            cmd = compiler(d)
            if cmd is None:
                self.skipTest(NO_CXX)
            t, exe = Path(d, "null.cpp"), Path(d, "null.exe")
            t.write_text(tu, encoding="utf-8")
            r = subprocess.run(cmd(t, exe, shared=False), cwd=d, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        # (the result, the calls that ran, the message; -99: INT_MIN)
        self.assertEqual([ln.rstrip() for ln in r.stdout.splitlines()], [
            "step -1 0 a null array for the step's tokens", "slots out -1 0 a null array for the slots' tokens",
            "slots counts -1 0 a null array for the slots' counts", "mixed out -1 0 a null array for the slots' tokens",
            "mixed counts -1 0 a null array for the slots' counts", "tokens -99 0 a null array for the tokens",
            "text -99 0 a null array for the text", "tokens2 -99 0 a null array for the tokens",
            "piece -99 0 a null array for the token's bytes", "a chunk alone 0 1", "tokens of 0 -3 1", "piece of 0 -3 1",
            "slot stats -1 0 a null array for a slot's counter", "0 0", "slot stats 0 0", "5 6 7", "6 7", "step 2 1", "slots 0 1", "tokens 3 1", "piece 3 1"], r.stderr)

    def test_a_null_model_path_is_refused_before_the_vocabulary_s_thread(self) -> None:
        # (that thread would end the process: nothing catches there)
        src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
        a = src.index("void * mk_new_mtp(")
        body = src[a:src.index("\n}\n", a)]
        self.assertLess(body.index("if (!model) throw"), body.index("std::thread(load_vocab)"))


class _Recorder:
    """the C API as recorded calls: each mk_* function returns ret[name] (a value, or a function of the call's arguments
    that may fill its out arrays), 0 when unset"""

    def __init__(self, **ret):
        self.ret, self.calls = ret, []

    def __getattr__(self, name):
        if not name.startswith("mk_"):
            raise AttributeError(name)

        def call(*args):
            self.calls.append((name, args))
            r = self.ret.get(name, 0)
            return r(*args) if callable(r) else r
        return call


class EngineReturnCodes(unittest.TestCase):
    """mk_engine.Engine's methods against the return codes qwen38_mk_c.h documents, on a recorded C API: the rest of the
    suite runs the server on fake Engine classes, so these bodies otherwise run only on a GPU"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def eng(self, pool=True, **ret):
        e = object.__new__(self.mk.Engine)
        e.L, e.h, e.pool = _Recorder(mk_last_error=b"engine said no", **ret), 7, pool
        return e

    def test_side_requests(self) -> None:
        # mk_side_begin: 0 started, 1 no room (nothing changed), -1 error
        self.assertEqual([self.eng(mk_side_begin=r).side_begin() for r in (0, 1)], [True, False])
        # mk_side_end: 1 the kept sequence is back, 0 dropped (the store ran full), -1 error
        self.assertEqual([self.eng(mk_side_end=r).side_end() for r in (1, 0)], [True, False])
        # mk_side_unpark: 0, 1 (no room: nothing changed), -1 (no such entry)
        self.assertEqual([self.eng(mk_side_unpark=r).side_unpark(3) for r in (0, 1)], [True, False])
        self.assertEqual([self.eng(mk_side_active=r).side_active() for r in (1, 0)], [True, False])

        def end_park(pid):
            def f(h, max_cks, ref):
                ref._obj.value = pid
                return 1
            return f
        self.assertEqual(self.eng(mk_side_end_park=end_park(5)).side_end_park(2), (True, 5))
        self.assertEqual(self.eng(mk_side_end_park=end_park(0)).side_end_park(2), (True, None))  # (0: not parked)
        for call in ("side_begin", "side_end", "side_unpark"):
            with self.assertRaisesRegex(RuntimeError, "^side request: engine said no$"):
                getattr(self.eng(**{"mk_" + call: -1}), call)(*((3,) if call == "side_unpark" else ()))

    def test_park(self) -> None:
        # mk_park: its id (> 0), 0 (empty sequence), -3 (no room in the store), -1 error
        self.assertEqual([self.eng(mk_park=r).park(2) for r in (9, 0, -3)], [9, None, None])
        with self.assertRaisesRegex(RuntimeError, "^park: engine said no$"):
            self.eng(mk_park=-1).park(2)
        with self.assertRaisesRegex(RuntimeError, "^restore: "):
            self.eng(mk_unpark=-1).unpark(9)

    def test_prefill_and_step(self) -> None:
        e = self.eng(mk_prefill_cks=4321, mk_prefill_ck=1234)
        self.assertEqual(e.prefill([1, 2, 3], ck_at=2, cks=(64, 128)), 4321)  # (with the pool: the checkpoint list)
        self.assertEqual(e.prefill([1, 2, 3]), 1234)
        self.assertEqual([c[0] for c in e.L.calls], ["mk_prefill_cks", "mk_prefill_ck"])
        self.assertEqual(e.L.calls[0][1][2:], (3, e.L.calls[0][1][3], 2, 2))  # (n, the positions, their count, ck_at)
        self.assertEqual(list(e.L.calls[0][1][3]), [64, 128])
        with self.assertRaises(self.mk.PrefillCancelled):  # (-2: mk_cancel stopped it)
            self.eng(mk_prefill_ck=-2).prefill([1])
        with self.assertRaisesRegex(RuntimeError, "^prefill: engine said no$"):
            self.eng(mk_prefill_ck=-1).prefill([1])

        def step(h, out, cap):
            self.assertEqual(cap, 16)  # (1 + up to 15 drafts: the deep build's most)
            out[0], out[1], out[2] = 11, 12, 13
            return 3
        self.assertEqual(self.eng(mk_step=step).step(), [11, 12, 13])
        with self.assertRaisesRegex(RuntimeError, "^decode: "):
            self.eng(mk_step=-1).step()

    def test_checkpoints(self) -> None:
        # mk_rewind_to: 0, or -1 (none there); without the pool, the one checkpoint and mk_rewind_to_checkpoint
        self.assertEqual([self.eng(mk_rewind_to=r).rewind_to(64) for r in (0, -1)], [True, False])
        self.assertTrue(self.eng(pool=False, mk_checkpoint_pos=64).rewind_to(64))
        self.assertFalse(self.eng(pool=False, mk_checkpoint_pos=64).rewind_to(128))
        self.assertFalse(self.eng(pool=False, mk_checkpoint_pos=64, mk_rewind_to_checkpoint=-1).rewind_to(64))
        self.assertEqual(self.eng(pool=False, mk_checkpoint_pos=-1).checkpoints(), [])

        def cks(h, out, cap):
            if out is not None:
                out[0], out[1] = 64, 128
            return 2
        self.assertEqual(self.eng(mk_checkpoints=cks).checkpoints(), [64, 128])

    def test_store_info_keys(self) -> None:
        # out[0..9]: budget, allocated, used, parked entries, the last side_end / park / unpark's bytes and microseconds,
        # the side request's copy-out microseconds, bytes per KV token, the last side_end_park's bytes and microseconds
        def info(h, out, cap):
            self.assertEqual(cap, 10)
            for i in range(10):
                out[i] = 1000 * (i + 1)
            return 10
        self.assertEqual(self.eng(mk_store_info=info).store_info(), {
            "budget": 1000, "allocated": 2000, "used": 3000, "parked": 4000, "last_bytes": 5000, "last_ms": 6.0,
            "side_ms": 7.0, "kv_token_bytes": 8000, "side_park_bytes": 9000, "side_park_ms": 10.0})

    def test_slots(self) -> None:
        # mk_slot_prefill: how many remain (0: ready), -1 error, -2 mk_cancel stopped it
        self.assertEqual(self.eng(mk_slot_prefill=37).slot_prefill(1, 256), 37)
        with self.assertRaises(self.mk.PrefillCancelled):
            self.eng(mk_slot_prefill=-2).slot_prefill(1, 256)

        def step(h, sa, n, out, per, cnt):  # (slot 0: two tokens, slot 2: none, its context is full)
            self.assertEqual((list(sa), n, per), ([0, 2], 2, 16))
            out[0], out[1], cnt[0], cnt[1] = 5, 6, 2, 0
            return 0
        self.assertEqual(self.eng(mk_slots_step=step).slots_step([0, 2]), [[5, 6], []])
        with self.assertRaisesRegex(RuntimeError, "^decode: "):
            self.eng(mk_slots_step=-1).slots_step([0])


if __name__ == "__main__":
    unittest.main()
