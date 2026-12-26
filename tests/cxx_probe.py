"""The C++ compiler the CPU harnesses build engine code cut from the sources with (tests/test_state_files.py,
tests/test_ck_pool.py): the first on PATH (cl first on Windows, then g++, clang++; elsewhere c++, g++, clang++) that
builds PROBE, a C++17 shared library in the harnesses' form, and loads it. None works (an old MinGW without C++17, say):
the harnesses skip with NO_CXX; a compiler that works and then fails on a harness is a test failure."""
import ctypes
import os
import shutil
import subprocess
from pathlib import Path

# the harnesses' exported functions: extern "C", and on Windows __declspec(dllexport) after it
EXPORT = '#ifdef _WIN32\n#define EXPORT extern "C" __declspec(dllexport)\n#else\n#define EXPORT extern "C"\n#endif\n'
PROBE = EXPORT + r'''
#include <optional>
#include <string>
EXPORT int mkt_probe(int x) {
    const std::optional<std::string> s = std::string("ok");
    if constexpr (sizeof(int) >= 4) return x + (int) s->size();
    return x;
}
'''
NO_CXX = "no C++17 compiler on PATH that builds a loadable library (c++ / g++ / clang++; Windows: cl, g++, clang++)"


def unload(L):
    import _ctypes
    (_ctypes.FreeLibrary if os.name == "nt" else _ctypes.dlclose)(L._handle)


def compiler(d):
    """the first compiler that builds and loads PROBE in directory d, as a function (source, output, shared=True) -> its
    command line (run it in d for relative names); None: none does"""
    for cxx in ("cl", "g++", "clang++") if os.name == "nt" else ("c++", "g++", "clang++"):
        exe = shutil.which(cxx)
        if not exe:
            continue

        def cmd(src, out, shared=True, cxx=cxx, exe=exe):
            if cxx == "cl":
                return [exe, "/nologo", "/O1", "/EHsc", "/std:c++17"] + (["/LD"] if shared else []) + [str(src), "/Fe" + str(out)]
            # (MinGW: its runtime linked in, so that the output runs without it on PATH and a harness's operator new is the
            # one std::string calls)
            link = (["-static"] if os.name == "nt" else ["-fPIC"] if shared else []) + (["-shared"] if shared else [])
            return [exe, "-O1", "-std=c++17", "-pthread"] + link + [str(src), "-o", str(out)]

        src, lib = Path(d, f"probe_{cxx}.cpp"), Path(d, f"probe_{cxx}" + (".dll" if os.name == "nt" else ".so"))
        src.write_text(PROBE, encoding="utf-8")
        try:
            r = subprocess.run(cmd(src.name, lib.name), cwd=d, capture_output=True, text=True, timeout=120)
            if r.returncode == 0:
                L = ctypes.CDLL(str(lib))
                ok = L.mkt_probe(1) == 3
                unload(L)
                if ok:
                    return cmd
        except (OSError, AttributeError, subprocess.SubprocessError):  # (no such program, or a library that does not load)
            pass
    return None
