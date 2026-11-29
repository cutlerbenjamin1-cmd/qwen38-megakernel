"""The server's ctypes declarations of the engine's C API (server/mk_engine.py) against the C definitions in capi.cpp,
without the library: every function Engine declares exists there with the same return type, the same number of
arguments and the same C type in each place (an int where the C side has a long long, a missing argument or a
pointer where it takes a value would be memory the C side misreads)."""
import ctypes
import re
import unittest
from unittest import mock

from server_modules import SERVER, load as _load_mk_server

ROOT = SERVER.parent
DEF_RE = re.compile(r"^([A-Za-z_][\w \t\*]*?)\s*\b(mk_\w+)\s*\(([^)]*)\)\s*\{", re.M)
P = ctypes.POINTER
# the C types of capi.cpp's signatures and the ctypes each may be declared with (char * buffers: c_char_p, as the
# server passes create_string_buffer; pointers to pointers: an array of addresses)
C_TYPES = {
    "void": (None,), "void *": (ctypes.c_void_p,), "const char *": (ctypes.c_char_p,), "char *": (ctypes.c_char_p,),
    "int": (ctypes.c_int,), "int *": (P(ctypes.c_int),), "const int *": (P(ctypes.c_int),),
    "float": (ctypes.c_float,), "float *": (P(ctypes.c_float),), "double": (ctypes.c_double,),
    "long *": (P(ctypes.c_long),), "long long": (ctypes.c_longlong,), "long long *": (P(ctypes.c_longlong),),
    "unsigned long long": (ctypes.c_ulonglong,), "unsigned long long *": (P(ctypes.c_ulonglong),),
    "const float * const *": (P(ctypes.c_void_p), P(P(ctypes.c_float))),
}


def c_signatures():
    """{name: (return type, [argument types])} of the extern "C" functions defined in capi.cpp"""
    src = (ROOT / "capi.cpp").read_text(encoding="utf-8")
    body = src[src.index('extern "C" {'):]
    out = {}
    for ret, name, args in DEF_RE.findall(body):
        types = []
        for a in (x.strip() for x in args.split(",")):
            if not a or a == "void":
                continue
            m = re.match(r"(.*?)\s*\b\w+$", a)  # (the type: all but the argument's name)
            types.append(" ".join(m.group(1).replace("*", " * ").split()))
        out[name] = (" ".join(ret.replace("*", " * ").split()), types)
    return out


class _Fn:
    """a C function of the fake library: what Engine sets on it, and a plausible result when Engine calls it"""

    RESULTS = {"mk_new": 1, "mk_new_mtp": 1, "mk_has_mtp": 1, "mk_exact": 0, "mk_n_vocab": 16, "mk_last_error": b"",
               "mk_build_info": b'{"commit": "test", "flags": ""}'}

    def __init__(self, name):
        self.name, self.restype, self.argtypes = name, "unset", "unset"

    def __call__(self, *a):
        return self.RESULTS.get(self.name, 0)


class _Lib:
    def __init__(self, names):
        self.fns = {n: _Fn(n) for n in names}

    def __getattr__(self, name):
        if name.startswith("mk_") and name in self.fns:
            return self.fns[name]
        raise AttributeError(name)


class EngineSignatureTests(unittest.TestCase):
    def test_the_declarations_match_capi(self) -> None:
        sigs = c_signatures()
        self.assertGreater(len(sigs), 60)  # (the parser found the C API)
        for t in {t for r, a in sigs.values() for t in [r, *a]}:
            self.assertIn(t, C_TYPES, f"a C type this test does not map: {t!r}")
        mk = _load_mk_server()
        for mtp in (None, "draft.gguf"):  # (mk_new, or mk_new_mtp with --mtp)
            lib = _Lib(sigs)
            with mock.patch.object(ctypes, "CDLL", lambda path: lib):
                mk.Engine("libqwen38mk.so", "model.gguf", 4096, 4, None, -1, mtp)
            declared = {n: f for n, f in lib.fns.items() if f.argtypes != "unset" or f.restype != "unset"}
            self.assertGreater(len(declared), 50)
            for name, f in declared.items():
                ret, args = sigs[name]
                self.assertIn(f.restype, C_TYPES[ret], f"{name}: returns {ret}")
                self.assertIsInstance(f.argtypes, list, f"{name}: no argtypes")
                self.assertEqual(len(f.argtypes), len(args), f"{name}: {len(args)} arguments in capi.cpp")
                for i, (have, want) in enumerate(zip(f.argtypes, args)):
                    self.assertIn(have, C_TYPES[want], f"{name}: argument {i + 1} is {want}")

    def test_the_parser_reads_a_multi_line_signature(self) -> None:
        sigs = c_signatures()
        self.assertEqual(sigs["mk_slot_begin2"], ("int", ["void *", "int", "const int *", "int", "float", "float", "int",
                                                          "float", "unsigned long long", "int", "int"]))
        self.assertEqual(sigs["mk_prefill_img"][1][-2:], ["const float * const *", "int"])
        self.assertEqual(sigs["mk_last_error"], ("const char *", []))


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


if __name__ == "__main__":
    unittest.main()
