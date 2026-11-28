"""The engine's eight weight layouts (Q4_K, Q5_K, Q6_K, Q8_0, Q3_K, IQ3_S, IQ4_XS, IQ4_NL) on the CPU, without a GPU or a
model file. ggml's dequantization (ggml-quants.c, ported below as integer, scale and min per element) against
- the loader's repacks and wv_relayout, run as the real host code: loader.cu's repack functions and its Q6_K / Q8_0 row
  loops and wv_host.cuh, cut out of the sources into a small library (a C++ compiler on PATH) loaded with ctypes;
- numpy transcriptions of the device code that reads them: qwen38_mk.cu's rows_* (the dp4a GEMVs, on the repacked rows),
  wv.cuh's wv_load2 / WV<>::load / scales / frag / wsc and q6f_load / q6f_frag / q6f_fa (the tensor-core path, on the
  wv layout), and the unit sizes of wv_ubytes / dn_commit / unit_bytes.
Every element's integer, scale and min must be ggml's bit for bit and read exactly once, and one flipped bit anywhere in a
layout must change an element. The activation side (ActivationLayoutTests, numpy only, and the GEMV check): q32_store /
q16_store's units hold each element where rows_* reads its weight, with the half2 scales and short2 sums of the meta
(and one d per unit pair, which fill_xs16 relies on); accR over rows_*' units and those units is the dense product; the
token_embd dequantisers give ggml's values bit for bit; dn_core's state addressing and dn_sidx (prefill's) are one
permutation. The transcriptions follow the device code as of FINGERPRINTS (a changed function there fails
test_the_transcribed_device_code_is_unchanged until its model here is checked). QuantLayoutTests skips without numpy or a
compiler, ActivationLayoutTests without numpy; the fingerprint checks need neither."""
import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # (the server does not need it)
    np = None

ROOT = Path(__file__).resolve().parent.parent
N, K = 32, 1024  # 2 tiles of 16 rows, 4 super-blocks (Q6_K / Q3_K / IQ3_S / IQ4_XS rows need an even count)
NB = K // 256
TYPES = ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q3_K", "IQ3_S", "IQ4_XS", "IQ4_NL")
ENUM = {"Q4_K": "T_Q4K", "Q5_K": "T_Q5K", "Q6_K": "T_Q6K", "Q8_0": "T_Q8_0", "Q3_K": "T_Q3K", "IQ3_S": "T_IQ3S",
        "IQ4_XS": "T_IQ4X", "IQ4_NL": "T_IQ4NL"}
BLOCK = {"Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_0": (32, 34), "Q3_K": (256, 110),
         "IQ3_S": (256, 110), "IQ4_XS": (256, 136), "IQ4_NL": (32, 18)}  # (weights, bytes) per GGUF block
F16_AT = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "Q8_0": (0,), "Q3_K": (108,), "IQ3_S": (0,), "IQ4_XS": (0,),
          "IQ4_NL": (0,)}  # (byte offsets of a block's fp16 scales)

# ggml-common.h (llama.cpp, MIT): kvalues_iq4nl and iq3s_grid
KV = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
IQ3S_GRID = (
    "01010101 01010103 01010105 0101010b 0101010f 01010301 01010303 01010305"
    "01010309 0101030d 01010501 01010503 0101050b 01010707 01010901 01010905"
    "0101090b 0101090f 01010b03 01010b07 01010d01 01010d05 01010f03 01010f09"
    "01010f0f 01030101 01030103 01030105 01030109 01030301 01030303 0103030b"
    "01030501 01030507 0103050f 01030703 0103070b 01030909 01030d03 01030d0b"
    "01030f05 01050101 01050103 0105010b 0105010f 01050301 01050307 0105030d"
    "01050503 0105050b 01050701 01050709 01050905 0105090b 0105090f 01050b03"
    "01050b07 01050f01 01050f07 01070107 01070303 0107030b 01070501 01070505"
    "01070703 01070707 0107070d 01070909 01070b01 01070b05 01070d0f 01070f03"
    "01070f0b 01090101 01090307 0109030f 01090503 01090509 01090705 01090901"
    "01090907 01090b03 01090f01 010b0105 010b0109 010b0501 010b0505 010b050d"
    "010b0707 010b0903 010b090b 010b090f 010b0d0d 010b0f07 010d010d 010d0303"
    "010d0307 010d0703 010d0b05 010d0f03 010f0101 010f0105 010f0109 010f0501"
    "010f0505 010f050d 010f0707 010f0b01 010f0b09 03010101 03010103 03010105"
    "03010109 03010301 03010303 03010307 0301030b 0301030f 03010501 03010505"
    "03010703 03010709 0301070d 03010b09 03010b0d 03010d03 03010f05 03030101"
    "03030103 03030107 0303010d 03030301 03030309 03030503 03030701 03030707"
    "03030903 03030b01 03030b05 03030f01 03030f0d 03050101 03050305 0305030b"
    "0305030f 03050501 03050509 03050705 03050901 03050907 03050b0b 03050d01"
    "03050f05 03070103 03070109 0307010f 03070301 03070307 03070503 0307050f"
    "03070701 03070709 03070903 03070d05 03070f01 03090107 0309010b 03090305"
    "03090309 03090703 03090707 03090905 0309090d 03090b01 03090b09 030b0103"
    "030b0301 030b0307 030b0503 030b0701 030b0705 030b0b03 030d0501 030d0509"
    "030d050f 030d0909 030d090d 030f0103 030f0107 030f0301 030f0305 030f0503"
    "030f070b 030f0903 030f0d05 030f0f01 05010101 05010103 05010107 0501010b"
    "0501010f 05010301 05010305 05010309 0501030d 05010503 05010507 0501050f"
    "05010701 05010705 05010903 05010907 0501090b 05010b01 05010b05 05010d0f"
    "05010f01 05010f07 05010f0b 05030101 05030105 05030301 05030307 0503030f"
    "05030505 0503050b 05030703 05030709 05030905 05030b03 05050103 05050109"
    "0505010f 05050503 05050507 05050701 0505070f 05050903 05050b07 05050b0f"
    "05050f03 05050f09 05070101 05070105 0507010b 05070303 05070505 05070509"
    "05070703 05070707 05070905 05070b01 05070d0d 05090103 0509010f 05090501"
    "05090507 05090705 0509070b 05090903 05090f05 05090f0b 050b0109 050b0303"
    "050b0505 050b070f 050b0901 050b0b07 050b0f01 050d0101 050d0105 050d010f"
    "050d0503 050d0b0b 050d0d03 050f010b 050f0303 050f050d 050f0701 050f0907"
    "050f0b01 07010105 07010303 07010307 0701030b 0701030f 07010505 07010703"
    "07010707 0701070b 07010905 07010909 0701090f 07010b03 07010d07 07010f03"
    "07030103 07030107 0703010b 07030309 07030503 07030507 07030901 07030d01"
    "07030f05 07030f0d 07050101 07050305 07050501 07050705 07050709 07050b01"
    "07070103 07070301 07070309 07070503 07070507 0707050f 07070701 07070903"
    "07070907 0707090f 07070b0b 07070f07 07090107 07090303 0709030d 07090505"
    "07090703 07090b05 07090d01 07090d09 070b0103 070b0301 070b0305 070b050b"
    "070b0705 070b0909 070b0b0d 070b0f07 070d030d 070d0903 070f0103 070f0107"
    "070f0501 070f0505 070f070b 09010101 09010109 09010305 09010501 09010509"
    "0901050f 09010705 09010903 09010b01 09010f01 09030105 0903010f 09030303"
    "09030307 09030505 09030701 0903070b 09030907 09030b03 09030b0b 09050103"
    "09050107 09050301 0905030b 09050503 09050707 09050901 09050b0f 09050d05"
    "09050f01 09070109 09070303 09070307 09070501 09070505 09070703 0907070b"
    "09090101 09090105 09090509 0909070f 09090901 09090f03 090b010b 090b010f"
    "090b0503 090b0d05 090d0307 090d0709 090d0d01 090f0301 090f030b 090f0701"
    "090f0907 090f0b03 0b010105 0b010301 0b010309 0b010505 0b010901 0b010909"
    "0b01090f 0b010b05 0b010d0d 0b010f09 0b030103 0b030107 0b03010b 0b030305"
    "0b030503 0b030705 0b030f05 0b050101 0b050303 0b050507 0b050701 0b05070d"
    "0b050b07 0b070105 0b07010f 0b070301 0b07050f 0b070909 0b070b03 0b070d0b"
    "0b070f07 0b090103 0b090109 0b090501 0b090705 0b09090d 0b0b0305 0b0b050d"
    "0b0b0b03 0b0b0b07 0b0d0905 0b0f0105 0b0f0109 0b0f0505 0d010303 0d010307"
    "0d01030b 0d010703 0d010707 0d010d01 0d030101 0d030501 0d03050f 0d030d09"
    "0d050305 0d050709 0d050905 0d050b0b 0d050d05 0d050f01 0d070101 0d070309"
    "0d070503 0d070901 0d09050b 0d090907 0d090d05 0d0b0101 0d0b0107 0d0b0709"
    "0d0b0d01 0d0d010b 0d0d0901 0d0f0303 0d0f0307 0f010101 0f010109 0f01010f"
    "0f010501 0f010505 0f01070d 0f010901 0f010b09 0f010d05 0f030105 0f030303"
    "0f030509 0f030907 0f03090b 0f050103 0f050109 0f050301 0f05030d 0f050503"
    "0f050701 0f050b03 0f070105 0f070705 0f07070b 0f070b07 0f090103 0f09010b"
    "0f090307 0f090501 0f090b01 0f0b0505 0f0b0905 0f0d0105 0f0d0703 0f0f0101")

# the device functions the models below transcribe (MIRRORED), normalised: no comments, #pragma lines or whitespace runs
FINGERPRINTS = {
    "q4k_scales": "4bcae213e3339b53", "rows_q4k": "bb7aecb74591a8e6", "rows_q5k": "93f7cebcf8c61d36",
    "rows_q6k": "93e8b7cd491e3f3e", "rows_q80": "b9b334ec792c611e", "iq4_lut": "91b53f9c374fb4e6",
    "rows_iq4x": "1ab89286b71c5150", "rows_iq4nl": "823a23785cd5eb65", "rows_q3k": "f437f7e8cbb94a66",
    "rows_iq3s": "10f07079e4ba248a", "rows_t": "4794b3a362cb54d1", "unit_bytes": "c7ba55123a2ab9ea",
    "mrows": "632687b0a2cdd398", "dn_commit": "11c8fb4959542ea7", "mag23": "e847aea0cedb3bb9", "wv_unit": "29e57296e986e3ba",
    "wv_tblk": "f6f77f6e4a2d2ef7", "wv_tmeta": "3250eb8a2babc1bb", "wv_tpair": "0e8bcbc3c0f6f8dd",
    "q6f_load": "ce22910ad9dbfcfb", "q6f_frag": "e64d24a97095000e", "q6f_fa": "4d0925b985cad888",
    "wv_load2": "d7b48195404d1ceb", "wv_sb": "afd55e08e1e9bc9c", "wv_q6f_acc": "873240a66a3abff2",
    "wv_ubytes": "eb345a74066b5628", "WV<T_Q4K>": "7b8e60c7e9a41d91", "WV<T_Q5K>": "3638c9496dc5d8a7",
    "WV<T_IQ4X>": "3cd48b3d45c0554e", "WV<T_IQ4NL>": "48af74305d67c8cd", "WV<T_Q8_0>": "2fd1b982ae92171a",
    "WV<T_Q3K>": "1b0a9d57543428fa", "WV<T_IQ3S>": "6896a2d749a68a3c", "wv_dev_launch": "11201e418ba2d512",
    "wv_fm_dev": "5d0c30d3824e8531", "wv_tm_dev": "d74a54a1c752fb3c", "wv_q6f_dev": "13abfa3a69c7c51c",
    "q32_store": "96b64cc96331199f", "q32_store_n": "2c8358e1b00364bb", "dn_q32_store": "6ac32fe556cc1561",
    "q16_store": "3801e1fc985564b7", "accR": "496915114e32bde8", "accR<SXH>": "589e722257d6b0a7", "accR0": "3af71c2a678eab43",
    "fill_xs16": "ac0926c0dc30f0ce", "dequant_q4k": "204db46346d858ec", "dequant_q6k_e": "97098e2feb71258e",
    "dequant_q80_e": "26a0541e4cbccaa2", "dn_sidx": "1b885f451734f146",
}


# ---- the sources ---------------------------------------------------------------------------------------------------
def _close(src, i):
    """the index after the bracket that closes src[i] ("(" or "{"), past comments and literals"""
    o, c, depth = src[i], {"(": ")", "{": "}"}[src[i]], 0
    while True:
        if src.startswith("//", i):
            i = src.index("\n", i)
        elif src.startswith("/*", i):
            i = src.index("*/", i) + 2
        elif src[i] in "\"'":
            j = i + 1
            while src[j] != src[i]:
                j += 2 if src[j] == "\\" else 1
            i = j + 1
        else:
            depth += (src[i] == o) - (src[i] == c)
            i += 1
            if depth == 0:
                return i


def _cut(src, head, what):
    """the definition whose first line matches head (a regex ending in "(" or "{") through its closing brace"""
    m = re.search(head, src, re.M)
    if not m:
        raise LookupError(f"{what} not found: the source changed, update tests/test_quant_layouts.py")
    i = m.end() - 1
    j = src.index("{", _close(src, i) if src[i] == "(" else i)
    return src[m.start():_close(src, j)]


def _fn(src, name):
    return _cut(src, r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(", name)


def _loop(src, scope):
    """the per-row lambda of the loader's parallel_rows call after lc.scope(scope) (the Q6_K / Q8_0 repacks)"""
    i = src.find('lc.scope("%s")' % scope)
    j = src.find("parallel_rows(N, ", i)
    if i < 0 or j < 0:
        raise LookupError(f"loader.cu: the {scope} loop not found: the source changed, update tests/test_quant_layouts.py")
    k = j + len("parallel_rows")
    return src[k + len("(N, "):_close(src, k) - 1]


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


# mk_shared.cuh's lines the host code and the models need (each must occur once)
SHARED = ("enum { T_F32 ", "constexpr int D ", "constexpr int QKV ", "constexpr int DN_PF_ITEM ", "constexpr int Q6_BLK ",
          "constexpr int Q3_BLK ", "constexpr int IQ3S_META ", "__host__ __device__ constexpr bool wv_fm(",
          "constexpr int Q6F_UNIT ", "constexpr int WV_S ")


def _lines(src, heads, what):
    out = []
    for h in heads:
        hit = [ln for ln in src.splitlines() if ln.startswith(h)]
        if len(hit) != 1:
            raise LookupError(f"{what}: {len(hit)} lines start with {h!r}: update tests/test_quant_layouts.py")
        out.append(hit[0])
    return out


def _consts(lines):
    return {k: int(v, 0) for ln in lines for k, v in re.findall(r"\b(\w+) = (0x[0-9A-Fa-f]+|\d+)u?\b", ln)}


C = _consts(_lines(_read("mk_shared.cuh"), SHARED, "mk_shared.cuh")
            + _lines(_read("qwen38_mk.cu"), ("constexpr int M4 ", "constexpr unsigned IQ4_T0 "), "qwen38_mk.cu")
            + _lines(_read("wv.cuh"), ("constexpr int WV_MAGIC ",), "wv.cuh"))
TID = {t: C[ENUM[t]] for t in TYPES}

TU_HEAD = r"""// tests/test_quant_layouts.py: the loader's repacks and wv_relayout (mk_shared.cuh, wv_host.cuh, loader.cu)
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _WIN32
#define MKT extern "C" __declspec(dllexport)
#else
#define MKT extern "C" __attribute__((visibility("default")))
#endif
namespace gguf { enum : uint32_t { Q3_K = 11, IQ3_S = 21 }; } // (gguf.h's type ids)
static float ggml_fp16_to_fp32(uint16_t h) { // (IEEE half -> float, exact)
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    uint32_t b = (uint32_t) (h & 0x8000) << 16;
    if (e == 0x1f) b |= 0x7f800000u | (m << 13);
    else if (e) b |= ((e + 112) << 23) | (m << 13);
    else if (m) {
        int k = 0;
        uint32_t mm = m;
        while (!(mm & 0x400)) { mm <<= 1; k++; }
        b |= ((uint32_t) (113 - k) << 23) | ((mm & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &b, 4);
    return f;
}
namespace mk {
template <typename F> void parallel_rows(int64_t n, F f) { for (int64_t i = 0; i < n; i++) f(i); }
"""
TU_TAIL = r"""
} // namespace mk
using namespace mk;
MKT size_t mkt_wv_relayout(int type, int N, int K, int rb, const uint8_t * w, const uint8_t * meta, size_t meta_n, uint8_t * out,
                           uint8_t * out_meta) {
    return wv_relayout(type, N, K, rb, w, meta, meta_n, out, out_meta);
}
MKT void mkt_repack_q6k(const uint8_t * src, uint8_t * qd, uint8_t * md, int N, int nb) {
    struct { int rb; } m = {nb * Q6_BLK};
    parallel_rows(N, @Q6K@);
}
MKT void mkt_repack_q80(const uint8_t * src, uint8_t * qd, uint8_t * md, int N, int K) {
    const int nb32 = K / 32;
    parallel_rows(N, @Q80@);
}
MKT void mkt_repack_iq4xs(const uint8_t * src, uint8_t * dst, size_t n) { repack_iq4xs(src, dst, n); }
MKT void mkt_repack_iq4nl(const uint8_t * src, uint8_t * dst, size_t n) { repack_iq4nl(src, dst, n); }
MKT int mkt_repack_q3k(const uint8_t * src, uint8_t * q, uint8_t * meta, int nb, const float * y) {
    return repack_q3k(src, q, meta, nb, y);
}
MKT int mkt_repack_iq3s(const uint8_t * src, uint8_t * q, uint8_t * meta, int nb, const float * y, const uint32_t * grid) {
    return repack_iq3s(src, q, meta, nb, y, std::vector<uint32_t>(grid, grid + 512));
}
MKT void mkt_reencode_q6k(uint32_t type, const uint8_t * src, const float * f, uint8_t * out, int64_t K) {
    reencode_q6k(type, src, f, out, K);
}
MKT void mkt_reencode_iq4nl_q80(const uint8_t * src, uint8_t * out, int64_t K) { reencode_iq4nl_q80(src, out, K); }
MKT int mkt_wv_dev_ok(int type, int N, int K, int rb, size_t meta_n) {
    std::map<int, WvProbe> probes;
    return wv_dev_ok(type, N, K, rb, meta_n, probes);
}
MKT int mkt_wv_probe(int type, uint32_t * tab, int cap, int * G, int * seg) {
    WvProbe p;
    if (!wv_probe(type, p)) return -1;
    *G = p.G;
    *seg = p.seg;
    if ((int) p.tab.size() <= cap) memcpy(tab, p.tab.data(), p.tab.size() * 4);
    return (int) p.tab.size();
}
"""


def _tu():
    loader = _read("loader.cu")
    shared = [ln.replace("__host__ __device__ ", "") for ln in _lines(_read("mk_shared.cuh"), SHARED, "mk_shared.cuh")]
    funcs = [_fn(loader, n) for n in ("put_q6k", "reencode_q6k", "reencode_iq4nl_q80", "repack_iq4xs", "repack_iq4nl",
                                      "q3k_scales", "repack_q3k", "repack_iq3s")]
    tail = TU_TAIL.replace("@Q6K@", _loop(loader, "repack Q6_K two-stream")).replace("@Q80@", _loop(loader, "repack Q8_0"))
    return "\n".join([TU_HEAD] + shared + [_read("wv_host.cuh").replace("#pragma once", "")] + funcs + [tail])


def _build(d):
    """the host code as a shared library (None: no compiler on PATH)"""
    src = Path(d, "layouts.cpp")
    src.write_text(_tu(), encoding="utf-8")
    lib = Path(d, "layouts.dll" if os.name == "nt" else "layouts.so")
    for cxx in ("cl", "g++", "clang++") if os.name == "nt" else ("c++", "g++", "clang++"):
        exe = shutil.which(cxx)
        if not exe:
            continue
        if cxx == "cl":
            cmd = [exe, "/nologo", "/O1", "/EHsc", "/LD", src.name, "/Fe" + lib.name]
        else:  # (MinGW: its runtime linked in, libwinpthread too, so that the DLL loads without them on PATH)
            cmd = [exe, "-O1", "-std=c++14", "-shared", src.name, "-o", lib.name]
            cmd += ["-static"] if os.name == "nt" else ["-fPIC"]
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout}{r.stderr}")
        L = ctypes.CDLL(str(lib))
        vp, i32, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
        L.mkt_wv_relayout.restype = sz
        L.mkt_wv_relayout.argtypes = [i32, i32, i32, i32, vp, vp, sz, vp, vp]
        L.mkt_repack_q6k.argtypes = L.mkt_repack_q80.argtypes = [vp, vp, vp, i32, i32]
        L.mkt_repack_iq4xs.argtypes = L.mkt_repack_iq4nl.argtypes = [vp, vp, sz]
        L.mkt_repack_q3k.argtypes = [vp, vp, vp, i32, vp]
        L.mkt_repack_iq3s.argtypes = [vp, vp, vp, i32, vp, vp]
        L.mkt_reencode_q6k.argtypes = [ctypes.c_uint32, vp, vp, vp, ctypes.c_int64]
        L.mkt_reencode_iq4nl_q80.argtypes = [vp, vp, ctypes.c_int64]
        L.mkt_wv_dev_ok.argtypes = [i32, i32, i32, i32, sz]
        L.mkt_wv_probe.argtypes = [i32, vp, i32, vp, vp]
        return L
    return None


def _norm(code):
    code = re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", code), flags=re.S)
    code = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("#pragma"))
    return re.sub(r"\s+", " ", code).strip()


# (file, regex of the definition's first line): the code the numpy models transcribe
MIRRORED = {name: ("qwen38_mk.cu", r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(") for name in (
    "q4k_scales", "rows_q4k", "rows_q5k", "rows_q6k", "rows_q80", "iq4_lut", "rows_iq4x", "rows_iq4nl", "rows_q3k",
    "rows_iq3s", "rows_t", "unit_bytes", "mrows", "dn_commit", "wv_dev_launch")}  # (rows_t: the type dispatch, ROWS_T)
MIRRORED.update({name: ("wv_dev.cuh", r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(") for name in ("wv_fm_dev", "wv_tm_dev", "wv_q6f_dev")})
MIRRORED.update({name: ("wv.cuh", r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(") for name in (
    "mag23", "wv_unit", "wv_tblk", "wv_tmeta", "wv_tpair", "q6f_load", "q6f_frag", "q6f_fa", "wv_load2", "wv_sb",
    "wv_q6f_acc", "wv_ubytes")})
MIRRORED.update({f"WV<{t}>": ("wv.cuh", r"^template <> struct WV<" + t + r"> \{")
                 for t in ("T_Q4K", "T_Q5K", "T_IQ4X", "T_IQ4NL", "T_Q8_0", "T_Q3K", "T_IQ3S")})
# the activation side (act_units, accr, dequant_embd, dn_sidx; fill_xs16 and accR on SXH: the d its unit pairs share)
MIRRORED.update({name: ("qwen38_mk.cu", r"^(?:[\w:<>]+[ *&]+)+" + name + r"\(") for name in (
    "q32_store", "q32_store_n", "dn_q32_store", "q16_store", "accR", "accR0", "fill_xs16", "dequant_q4k", "dequant_q6k_e",
    "dequant_q80_e", "dn_sidx")})
MIRRORED["accR<SXH>"] = ("qwen38_mk.cu", r"^(?:[\w:<>]+[ *&]+)+accR\((?=const SXH)")


def fingerprints():
    return {name: hashlib.sha256(_norm(_cut(_read(f), head, name)).encode()).hexdigest()[:16]
            for name, (f, head) in MIRRORED.items()}


if np is not None:
    GRID = np.array([int(x, 16) for x in re.findall(r"[0-9a-f]{8}", IQ3S_GRID)], np.uint32)
    KVA = np.array(KV, np.int32)
    F32 = np.float32
    M4, WV_MAGIC, WV_FMAGIC = C["M4"], C["WV_MAGIC"], F32(12582912.0)
    IQ4_T = tuple(np.uint32(C[f"IQ4_T{i}"]) for i in range(4))
    Q6_BLK, Q6_META, Q3_BLK, IQ3S_META = C["Q6_BLK"], C["Q6_META"], C["Q3_BLK"], C["IQ3S_META"]
    Q6F_UNIT, Q6F_D, Q6F_LO, Q6F_HI = C["Q6F_UNIT"], C["Q6F_D"], C["Q6F_LO"], C["Q6F_HI"]


# ---- bits --------------------------------------------------------------------------------------------------------------
def U32(x):
    return (np.asarray(x, np.int64) & 0xffffffff).astype(np.uint32)


def f16(h):
    """fp16 bits -> float32 (exact)"""
    return (np.asarray(h, np.int64) & 0xffff).astype(np.uint16).view(np.float16).astype(F32)


def fbits(i):  # __int_as_float
    return U32(i).view(F32)


def i8(x):  # (int8_t) of the low byte
    return (np.asarray(x, np.int64) & 0xff).astype(np.uint8).view(np.int8).astype(np.int64)


def fmaf(a, b, c):
    # (exact for the operands below: the f64 product of two floats is exact, and so is the sum, before the one rounding)
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(F32)


def le16(b):
    return b[..., 0].astype(np.uint32) | (b[..., 1].astype(np.uint32) << 8)


def le32(b):
    return le16(b[..., 0:2]) | (le16(b[..., 2:4]) << 16)


def sbytes(w):
    """the 4 bytes of int8x4 words as int8 values (..., 4)"""
    return i8(U32(w)[..., None] >> (8 * np.arange(4, dtype=np.uint32)))


def ld(buf, off, n):
    """ldw1 / ldw2 / ldw4 (n = 1, 2, 4): n little-endian 32-bit words at byte offset off, which must be 4 n-aligned"""
    off = np.asarray(off, np.int64)
    if (off % (4 * n)).any():
        raise AssertionError(f"a {4 * n}-byte load at a misaligned offset")
    idx = off[..., None] + 4 * np.arange(n)
    return le32(np.stack([buf[idx + i] for i in range(4)], axis=-1))


def byte_perm(x, y, s):
    """__byte_perm(x, y, s): byte n of the result = byte (s >> 4 n) & 7 of the 8 bytes {y : x}"""
    xy = (np.asarray(y, np.uint64) << np.uint64(32)) | np.asarray(x, np.uint64)
    s = np.asarray(s, np.uint64)
    r = np.zeros(np.broadcast(xy, s).shape, np.uint64)
    for n in range(4):
        sel = (s >> np.uint64(4 * n)) & np.uint64(7)
        r |= ((xy >> (np.uint64(8) * sel)) & np.uint64(0xff)) << np.uint64(8 * n)
    return r.astype(np.uint32)


def iq4_lut(q):  # qwen38_mk.cu
    t0, t1, t2, t3 = IQ4_T
    q = U32(q)
    sel = np.uint32(0x32103210) | ((q & np.uint32(0x88888888)) >> np.uint32(1))
    a = byte_perm(byte_perm(t0, t1, q), byte_perm(t2, t3, q), sel)
    b = byte_perm(byte_perm(t0, t1, q >> np.uint32(16)), byte_perm(t2, t3, q >> np.uint32(16)), sel >> np.uint32(16))
    return byte_perm(a, b, 0x6420), byte_perm(a, b, 0x7531)


def mag23(w, k):  # wv.cuh: float(byte k of w) + 2^23
    return fbits(byte_perm(w, 0x4b000000, 0x7540 | k))


# ---- ggml --------------------------------------------------------------------------------------------------------------
def gguf_rows(t, rng):
    """N rows of random GGUF blocks of type t; the fp16 scales normal numbers of either sign"""
    qk, bs = BLOCK[t]
    raw = rng.integers(0, 256, (N, K // qk, bs), dtype=np.uint8)
    for o in F16_AT[t]:
        h = rng.integers(0x0400, 0x7c00, (N, K // qk)) | (rng.integers(0, 2, (N, K // qk)) << 15)
        raw[..., o], raw[..., o + 1] = h & 0xff, h >> 8
    return raw.reshape(N, -1)


def ggml(t, raw):
    """ggml-quants.c's dequantize_row_<t> per element: (q, scale, min), the value scale q - min (for Q4_K / Q5_K
    d1 * q - m1, scale q for the others)"""
    q, s, m = np.zeros((N, K), np.int32), np.zeros((N, K), F32), np.zeros((N, K), F32)
    qk, bs = BLOCK[t]
    b = raw.reshape(N, K // qk, bs)
    Q, S, M = (a.reshape(N, K // qk, qk) for a in (q, s, m))
    if t == "Q8_0":
        Q[:] = b[..., 2:].view(np.int8)
        S[:] = f16(le16(b[..., 0:2]))[..., None]
    elif t == "IQ4_NL":
        Q[..., :16], Q[..., 16:] = KVA[b[..., 2:18] & 0xf], KVA[b[..., 2:18] >> 4]
        S[:] = f16(le16(b[..., 0:2]))[..., None]
    elif t in ("Q4_K", "Q5_K"):
        d, dmin, sc = f16(le16(b[..., 0:2])), f16(le16(b[..., 2:4])), b[..., 4:16]
        qh, ql = (b[..., 16:48], b[..., 48:176]) if t == "Q5_K" else (None, b[..., 16:144])
        for j in range(8):  # get_scale_min_k4(j); sub-block j = the low (even j) or high nibbles of qs[32 (j / 2) ..]
            if j < 4:
                scj, mj = sc[..., j] & 63, sc[..., j + 4] & 63
            else:
                scj = (sc[..., j + 4] & 0xF) | ((sc[..., j - 4] >> 6) << 4)
                mj = (sc[..., j + 4] >> 4) | ((sc[..., j] >> 6) << 4)
            qq = ql[..., 32 * (j // 2):32 * (j // 2) + 32]
            v = ((qq >> 4) if j & 1 else (qq & 0xF)).astype(np.int32)
            if qh is not None:  # (u1 / u2: bit j of qh[l])
                v += 16 * ((qh & (1 << j)) != 0)
            Q[..., 32 * j:32 * j + 32] = v
            S[..., 32 * j:32 * j + 32] = (d * scj.astype(F32))[..., None]
            M[..., 32 * j:32 * j + 32] = (dmin * mj.astype(F32))[..., None]
    elif t == "Q6_K":
        ql, qh, sc, d = b[..., 0:128], b[..., 128:192], b[..., 192:208].view(np.int8), f16(le16(b[..., 208:210]))
        lv = np.arange(32)
        for n in range(2):
            L, H, SC = ql[..., 64 * n:64 * n + 64], qh[..., 32 * n:32 * n + 32], sc[..., 8 * n:8 * n + 8]
            for a, (lo, sh, nib) in enumerate(((0, 0, False), (32, 2, False), (0, 4, True), (32, 6, True))):  # q1 .. q4
                v = ((L[..., lo:lo + 32] >> 4) if nib else (L[..., lo:lo + 32] & 0xF)) | (((H >> sh) & 3) << 4)
                Q[..., 128 * n + 32 * a + lv] = v.astype(np.int32) - 32
                S[..., 128 * n + 32 * a + lv] = d[..., None] * SC[..., lv // 16 + 2 * a].astype(F32)
    elif t == "Q3_K":
        hm, qs, d = b[..., 0:32], b[..., 32:96], f16(le16(b[..., 108:110]))
        a0, a1, tmp = (le32(b[..., 96 + 4 * i:100 + 4 * i]) for i in range(3))
        m1, m2 = 0x03030303, 0x0f0f0f0f
        aux = ((a0 & m2) | (((tmp >> 0) & m1) << 4), (a1 & m2) | (((tmp >> 2) & m1) << 4),
               ((a0 >> 4) & m2) | (((tmp >> 4) & m1) << 4), ((a1 >> 4) & m2) | (((tmp >> 6) & m1) << 4))
        scales = np.concatenate([sbytes(x) for x in aux], axis=-1)
        lv = np.arange(16)
        for n in range(2):
            qn = qs[..., 32 * n:32 * n + 32]
            for j in range(4):
                for half in range(2):
                    e = 128 * n + 32 * j + 16 * half + lv
                    v = (qn[..., 16 * half + lv] >> (2 * j)) & 3
                    hb = (hm[..., 16 * half + lv] & (1 << (4 * n + j))) != 0
                    Q[..., e] = v.astype(np.int32) - np.where(hb, 0, 4)
                    S[..., e] = (d * (scales[..., 8 * n + 2 * j + half] - 32).astype(F32))[..., None]
    elif t == "IQ3_S":
        d, qs, qh, signs, scl = (f16(le16(b[..., 0:2])), b[..., 2:66], b[..., 66:74].astype(np.int32), b[..., 74:106],
                                 b[..., 106:110])
        for ib in range(8):
            db = d * (1 + 2 * ((scl[..., ib // 2] >> (4 * (ib & 1))) & 0xf)).astype(F32)
            for l in range(4):
                for g2 in range(2):  # grid1: weights 8 l .. + 3, grid2: 8 l + 4 .. + 7
                    idx = qs[..., 8 * ib + 2 * l + g2].astype(np.int32) | ((qh[..., ib] << (8 - 2 * l - g2)) & 256)
                    sg = (signs[..., 4 * ib + l, None].astype(np.int32) >> (np.arange(4) + 4 * g2)) & 1
                    e = 32 * ib + 8 * l + 4 * g2 + np.arange(4)
                    Q[..., e] = np.where(sg != 0, -sbytes(GRID[idx]), sbytes(GRID[idx]))
                    S[..., e] = db[..., None]
    elif t == "IQ4_XS":
        d, sh, sl, qs = f16(le16(b[..., 0:2])), le16(b[..., 2:4]), b[..., 4:8], b[..., 8:136]
        for ib in range(8):
            ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 0xf).astype(np.int32) | (((sh >> (2 * ib)) & 3).astype(np.int32) << 4)
            q16 = qs[..., 16 * ib:16 * ib + 16]
            Q[..., 32 * ib:32 * ib + 16], Q[..., 32 * ib + 16:32 * ib + 32] = KVA[q16 & 0xf], KVA[q16 >> 4]
            S[..., 32 * ib:32 * ib + 32] = (d * (ls - 32).astype(F32))[..., None]
    return q, s, m


def values(qsm):
    q, s, m = qsm
    return s * q.astype(F32) - m


# ---- the device readers --------------------------------------------------------------------------------------------------
class Out:
    """per element of the N x K matrix as a reader sees it: integer q, scale s, min m, and how often it was read"""

    def __init__(self):
        self.q, self.s, self.m = np.zeros((N, K), np.int32), np.zeros((N, K), F32), np.zeros((N, K), F32)
        self.hit = np.zeros((N, K), np.int32)

    def put(self, row, e, w, s, m=0.0, off=0):
        """the 4 bytes of the int8x4 words w (less off: the offset types' 32) are elements e .. e + 3 of rows row"""
        w = U32(w)
        R = np.broadcast_to(row, w.shape)[..., None]
        E = np.broadcast_to(e, w.shape)[..., None] + np.arange(4)
        self.q[R, E] = sbytes(w) - off
        self.s[R, E] = np.broadcast_to(np.asarray(s, F32), w.shape)[..., None]
        self.m[R, E] = np.broadcast_to(np.asarray(m, F32), w.shape)[..., None]
        np.add.at(self.hit, (np.broadcast_to(R, E.shape), E), 1)


# rows_* (dp4a, the repacked rows): lane unit u = (super-block b, 64-group p, half hh); A word j byte m is element
# 256 b + 64 p + 16 hh + 4 j + m, B's element + 32 (the q32 activation units, mk_shared.cuh); value fA q - gA (B: fB, gB)
if np is not None:
    UU = np.arange(8 * NB)
    UB, UP, UH, U7 = UU >> 3, (UU >> 1) & 3, UU & 1, UU & 7
    ROWS = np.arange(N)[:, None]


def dp_put(A, B, fA, gA, fB, gB, offset=False):
    out = Out()
    out.units = (A, B, fA, gA, fB, gB)  # (what accR / accR0 get per lane unit: ACT_GEMV)
    if offset:  # (Q6_K / Q3_K / IQ3_S: fed q + 32 with gA = 32 fA: the value fA q)
        gA = gB = 0.0
    for j in range(4):
        e = 256 * UB + 64 * UP + 16 * UH + 4 * j
        out.put(ROWS, e, A[j], fA, gA, 32 if offset else 0)
        out.put(ROWS, e + 32, B[j], fB, gB, 32 if offset else 0)
    return out


def q4k_scales(h, p):
    dx, dy = f16(h[..., 0] & 0xffff), f16(h[..., 0] >> 16)
    sh = (p & 1) * 16
    y, z, w = h[..., 1] >> sh, h[..., 2] >> sh, h[..., 3] >> sh
    lo = p < 2
    sc0 = np.where(lo, y & 63, (w & 0xF) | ((y >> 2) & 0x30))
    sc1 = np.where(lo, (y >> 8) & 63, ((w >> 8) & 0xF) | ((y >> 10) & 0x30))
    m0 = np.where(lo, z & 63, ((w >> 4) & 0xF) | ((z >> 2) & 0x30))
    m1 = np.where(lo, (z >> 8) & 63, ((w >> 12) & 0xF) | ((z >> 10) & 0x30))
    return dx * sc0.astype(F32), dy * m0.astype(F32), dx * sc1.astype(F32), dy * m1.astype(F32)  # fA, gA, fB, gB


def rows_q45k(t, w, _):
    BS = 144 if t == "Q4_K" else 176
    blk = ROWS * (NB * BS) + UB * BS
    h = ld(w, blk, 4)
    fA, gA, fB, gB = q4k_scales(h, UP)
    if t == "Q4_K":
        q = ld(w, blk + 16 + 32 * UP + 16 * UH, 4)
        A = [q[..., j] & M4 for j in range(4)]
        B = [(q[..., j] >> 4) & M4 for j in range(4)]
    else:
        qh, q = ld(w, blk + 16 + 16 * UH, 4), ld(w, blk + 48 + 32 * UP + 16 * UH, 4)
        s0, s1 = 2 * UP, 2 * UP + 1
        A = [(q[..., j] & M4) | (((qh[..., j] >> s0) & 0x01010101) << 4) for j in range(4)]
        B = [((q[..., j] >> 4) & M4) | (((qh[..., j] >> s1) & 0x01010101) << 4) for j in range(4)]
    return dp_put(A, B, fA, gA, fB, gB)


def rows_q6k(t, w, md):
    blk = ROWS * (NB * Q6_BLK) + UB * Q6_BLK
    mp = ROWS * (NB * Q6_META) + (UB >> 1) * (2 * Q6_META)
    q, hb = ld(w, blk + 32 * UP + 16 * UH, 4), ld(w, blk + 128 + 8 * U7, 2)
    sc4, dd = ld(md, mp + 16 * (UB & 1) + 4 * UP, 1)[..., 0], ld(md, mp + 32, 1)[..., 0]
    d = f16(dd >> (16 * (UB & 1)))
    fA, fB = d * i8(sc4 >> (8 * UH)).astype(F32), d * i8(sc4 >> (16 + 8 * UH)).astype(F32)
    hx, hy = hb[..., 0], hb[..., 1]
    A = [(q[..., j] & M4) | (((hx >> (2 * j)) & 0x03030303) << 4) for j in range(4)]
    B = [((q[..., j] >> 4) & M4) | (((hy >> (2 * j)) & 0x03030303) << 4) for j in range(4)]
    return dp_put(A, B, fA, F32(32) * fA, fB, F32(32) * fB, offset=True)


def rows_q80(t, w, md):
    a, bq = ld(w, ROWS * K + 32 * UU, 4), ld(w, ROWS * K + 32 * UU + 16, 4)
    dd = ld(md, ROWS * (K // 32 * 2) + 4 * (UU >> 1), 1)[..., 0]
    return dp_put([a[..., j] for j in range(4)], [bq[..., j] for j in range(4)], f16(dd), 0.0, f16(dd >> 16), 0.0)


def rows_iq4x(t, w, _):
    pr = ROWS * (NB * 136) + (UB >> 1) * 272
    h, q = ld(w, pr + 8 * (UB & 1), 2), ld(w, pr + 16 + 128 * (UB & 1) + 32 * UP + 16 * UH, 4)
    d = f16(h[..., 0])
    sl, sh = (h[..., 1] >> (8 * UP)) & 0xff, (h[..., 0] >> (16 + 4 * UP)) & 0xf
    fA = d * (((sl & 0xf) | ((sh & 3) << 4)).astype(np.int64) - 32).astype(F32)
    fB = d * (((sl >> 4) | ((sh >> 2) << 4)).astype(np.int64) - 32).astype(F32)
    lut = [iq4_lut(q[..., j]) for j in range(4)]
    return dp_put([x[0] for x in lut], [x[1] for x in lut], fA, 0.0, fB, 0.0)


def rows_iq4nl(t, w, _):
    blk = ROWS * (NB * 144) + UB * 144
    dd, q = ld(w, blk + 4 * UP, 1)[..., 0], ld(w, blk + 16 + 32 * UP + 16 * UH, 4)
    lut = [iq4_lut(q[..., j]) for j in range(4)]
    return dp_put([x[0] for x in lut], [x[1] for x in lut], f16(dd), 0.0, f16(dd >> 16), 0.0)


def rows_q3k(t, w, md):
    blk = ROWS * (NB * Q3_BLK) + UB * Q3_BLK
    mp = ROWS * (NB * Q6_META) + (UB >> 1) * (2 * Q6_META)
    lo, hi = ld(w, blk + 8 * U7, 2), ld(w, blk + 64 + 4 * U7, 1)[..., 0]
    sc4, dd = ld(md, mp + 16 * (UB & 1) + 4 * UP, 1)[..., 0], ld(md, mp + 32, 1)[..., 0]
    d = f16(dd >> (16 * (UB & 1)))
    fA, fB = d * i8(sc4 >> (8 * UH)).astype(F32), d * i8(sc4 >> (16 + 8 * UH)).astype(F32)
    x, y, h = lo[..., 0], lo[..., 1], hi
    A = [U32((((x >> (2 * j)) & 0x03030303) | (((h >> j) & 0x01010101) << 2)) + 0x1c1c1c1c) for j in range(4)]
    B = [U32((((y >> (2 * j)) & 0x03030303) | (((h >> (4 + j)) & 0x01010101) << 2)) + 0x1c1c1c1c) for j in range(4)]
    return dp_put(A, B, fA, F32(32) * fA, fB, F32(32) * fB, offset=True)


def rows_iq3s(t, w, md):
    blk = ROWS * (NB * Q3_BLK) + UB * Q3_BLK
    mp = ROWS * (NB * IQ3S_META) + UB * IQ3S_META
    qs, sg = ld(w, blk + 8 * U7, 2), ld(w, blk + 64 + 4 * U7, 1)[..., 0]
    qh, sd = ld(md, mp + 4 * (U7 >> 2), 1)[..., 0], ld(md, mp + 8, 2)
    d = f16(sd[..., 1])
    sc = sd[..., 0] >> (8 * UP)
    fA, fB = d * (1 + 2 * (sc & 0xf)).astype(F32), d * (1 + 2 * ((sc >> 4) & 0xf)).astype(F32)
    h, x, y, sv = qh >> (8 * (U7 & 3)), qs[..., 0], qs[..., 1], sg
    A, B = [], []
    for c in range(4):
        ga = GRID[((x >> (8 * c)) & 0xff) | (((h >> c) & 1) << 8)]
        gb = GRID[((y >> (8 * c)) & 0xff) | (((h >> (4 + c)) & 1) << 8)]
        ma, mb = ((sv >> c) & 0x01010101) * 0xff, ((sv >> (4 + c)) & 0x01010101) * 0xff
        A.append(U32(0x20202020 + (ga ^ ma) - ma))
        B.append(U32(0x20202020 + (gb ^ mb) - mb))
    return dp_put(A, B, fA, F32(32) * fA, fB, F32(32) * fB, offset=True)


ROWS_T = {"Q4_K": rows_q45k, "Q5_K": rows_q45k, "Q6_K": rows_q6k, "Q8_0": rows_q80, "Q3_K": rows_q3k, "IQ3_S": rows_iq3s,
          "IQ4_XS": rows_iq4x, "IQ4_NL": rows_iq4nl}


# ---- the activation side -------------------------------------------------------------------------------------------
# q32_store / q16_store (q32_store_n and dn_q32_store store as q32_store does): unit u = 8 b + 2 p + hh of a row holds
# elements 256 b + 64 p + 16 hh + [0, 16) in xa and the same + 32 in xb, the elements rows_* pairs with its A / B words;
# its uint2 meta the half2 (dA, dB) and the short2 int sums (sum A, sum B) of those 16 values
def roundf(x):  # half away from zero (x: float32 values, exact in float64)
    x = np.asarray(x, np.float64)
    return np.trunc(x + np.copysign(0.5, x)).astype(np.int64)


def quantise(v):
    """one warp's amax / 127 scale (float32) and roundf(v / d) of its values (last axis), 0 for an all-zero group"""
    v = np.asarray(v, F32)
    amax = np.abs(v).max(axis=-1, keepdims=True)
    d = (amax / F32(127.0)).astype(F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(amax == 0, 0, roundf((v / d).astype(F32)))
    return d[..., 0], q


def act_units(x, per16=False):
    """q32_store of every 32-block j of the rows x (T, K) (per16: q16_store of every 16-chunk c) -> xa, xb (T, U, 16)
    int8, meta (T, U, 4) as dA, dB (fp16 bits), sum A, sum B, and the element each unit byte holds (T, U, 2, 16)"""
    T, KK = x.shape
    U = KK // 32
    xa, xb = np.zeros((T, U, 16), np.int8), np.zeros((T, U, 16), np.int8)
    meta, elem = np.zeros((T, U, 4), np.int64), np.full((T, U, 2, 16), -1, np.int64)
    hit = np.zeros((T, U, 2, 16), np.int64)
    G = 16 if per16 else 32
    e = np.arange(KK).reshape(KK // G, G)  # (group, lane): element 32 j + lane (q16_store: 16 c + byte)
    d, q = quantise(x[:, e])  # (T, group), (T, group, lane)
    lane = np.arange(G)
    if per16:  # q16_store: b = c >> 4, p = (c >> 2) & 3, part = (c >> 1) & 1, hh = c & 1
        c = np.arange(KK // 16)[:, None]
        b, p, part, hh, byte = c >> 4, (c >> 2) & 3, (c >> 1) & 1, c & 1, lane[None, :] & 15
    else:  # q32_store: b = j >> 3, p = (j >> 1) & 3, part = j & 1, hh = lane >> 4
        j = np.arange(KK // 32)[:, None]
        b, p, part, hh, byte = j >> 3, (j >> 1) & 3, j & 1, lane[None, :] >> 4, lane[None, :] & 15
    gi = np.broadcast_to(8 * b + 2 * p + hh, e.shape)
    part, byte = np.broadcast_to(part, e.shape), np.broadcast_to(byte, e.shape)
    for t in range(T):
        for P_, buf in ((0, xa), (1, xb)):
            m = part == P_
            buf[t, gi[m], byte[m]] = q[t][m]
        elem[t, gi, part, byte] = e
        np.add.at(hit[t], (gi, part, byte), 1)
        # the meta, written by byte 0: the scale, and the 16-lane sum (q32_store: per half hh of the block)
        s16 = q[t].reshape(KK // 16, 16).sum(axis=-1).reshape(e.shape[0], G // 16)
        first = byte == 0
        meta[t, gi[first], part[first]] = np.broadcast_to(d[t][:, None], e.shape)[first].astype(np.float16).view(np.uint16)
        meta[t, gi[first], 2 + part[first]] = s16[np.nonzero(first)[0], lane[np.nonzero(first)[1]] // 16]
    assert (hit == 1).all(), "a unit byte written twice or never"
    return xa, xb, meta, elem


def act_values(xa, xb, meta):
    """the activation the units stand for: dA q (xa) and dB q (xb), float64 (T, U, 2, 16)"""
    d = f16(meta[..., :2]).astype(np.float64)
    return np.stack([xa, xb], axis=2).astype(np.float64) * d[..., None]


def accr(units, xa, xb, meta):
    """accR (accR0: gA = gB = 0) over all units of the rows: acc[row, token] = sum over u of fA (dA sa) + fB (dB sb) -
    gA dA sumA - gB dB sumB, with sa / sb the __dp4a sums of the unit's A / B words and the activation bytes (float64:
    the identity, not the device's float order)"""
    A, B, fA, gA, fB, gB = units
    wa, wb = (np.concatenate([sbytes(w) for w in W], axis=-1) for W in (A, B))  # (rows, U, 16): byte 4 j + m
    sa = np.einsum("ruk,tuk->rtu", wa, xa.astype(np.int64))
    sb = np.einsum("ruk,tuk->rtu", wb, xb.astype(np.int64))
    dA, dB = (f16(meta[..., i]).astype(np.float64)[None] for i in (0, 1))
    qa, qb = (((meta[..., i] + 0x8000) % 0x10000 - 0x8000).astype(np.float64)[None] for i in (2, 3))  # (short)
    f = [np.broadcast_to(np.asarray(v, np.float64), wa.shape[:2])[:, None, :] for v in (fA, gA, fB, gB)]
    return (f[0] * (dA * sa) + f[2] * (dB * sb) - f[1] * (dA * qa) - f[3] * (dB * qb)).sum(axis=-1)


def dequant_embd(t, raw):
    """dequant_q4k / dequant_q6k_e / dequant_q80_e (token_embd of type t) of every element of the rows, float32 in the
    device code's order of operations"""
    e = np.arange(K)
    if t == "Q4_K":
        w = e & 255
        sb, l, blk = w >> 5, w & 31, (e >> 8) * 144
        d, dmin = f16(le16(raw[:, blk[:, None] + np.arange(2)])), f16(le16(raw[:, blk[:, None] + 2 + np.arange(2)]))
        sc = lambda i: raw[:, blk + 4 + i].astype(np.int64)  # noqa: E731  (scales byte i of the element's block)
        lo = sb < 4
        s = np.where(lo, sc(sb) & 63, (sc(sb + 4) & 0xF) | ((sc(np.maximum(sb - 4, 0)) >> 6) << 4))
        m = np.where(lo, sc(sb + 4) & 63, (sc(sb + 4) >> 4) | ((sc(sb) >> 6) << 4))
        qb = raw[:, blk + 16 + 32 * (sb >> 1) + l].astype(np.int64)
        qv = np.where(sb & 1, qb >> 4, qb & 0xF)
        return d * s.astype(F32) * qv.astype(F32) - dmin * m.astype(F32)
    if t == "Q6_K":
        w = e & 255
        n, r, blk = w >> 7, w & 127, (e >> 8) * 210
        qq, l = r >> 5, r & 31
        ql = raw[:, blk + 64 * n + l + (qq & 1) * 32].astype(np.int64)
        qh = raw[:, blk + 128 + 32 * n + l].astype(np.int64)
        q = (np.where(qq & 2, ql >> 4, ql & 0xF) | (((qh >> (2 * qq)) & 3) << 4)) - 32
        sc = i8(raw[:, blk + 192 + 8 * n + (l >> 4) + 2 * qq])
        d = f16(le16(raw[:, blk[:, None] + 208 + np.arange(2)]))
        return d * sc.astype(F32) * q.astype(F32)
    blk = (e >> 5) * 34  # Q8_0
    return i8(raw[:, blk + 2 + (e & 31)]).astype(F32) * f16(le16(raw[:, blk[:, None] + np.arange(2)]))


def dn_sidx(col, row):  # qwen38_mk.cu: float index of DeltaNet state element (col, row) in its head's block
    return ((((col >> 3) * 256 + ((row >> 2) & 7) * 32 + (col & 7) * 4 + (row >> 5)) << 2) + (row & 3))


def dn_core_floats(nw):
    """dn_core's state of one head: lane (warp, lane) of nw warps loads / commits S[i] (i < 8, float4) at Sg + 32 (i & 3) +
    4 (i >> 2), Sg = warp 256 + 128 hf + 8 (lane >> 3) + r; S[4 c + i'] = column c0 + c, rows 32 r + 16 hf + 4 i' .. + 3
    (hf = lane & 1, r = (lane >> 1) & 3, c0 = 8 warp + 2 (lane >> 3)) -> (col, row, float index) of every float"""
    warp, lane, i, k = np.meshgrid(np.arange(nw), np.arange(32), np.arange(8), np.arange(4), indexing="ij")
    hf, r, c0 = lane & 1, (lane >> 1) & 3, 8 * warp + 2 * (lane >> 3)
    f4 = warp * 256 + 128 * hf + 8 * (lane >> 3) + r + 32 * (i & 3) + 4 * (i >> 2)
    return c0 + (i >> 2), 32 * r + 16 * hf + 4 * (i & 3) + k, 4 * f4 + k


# dn_core's lines the model above transcribes (dn_core itself changes often: these lines, not a fingerprint of it)
DN_CORE_LINES = ("const int hf = lane & 1, r = (lane >> 1) & 3, c0 = 8 * warp + 2 * (lane >> 3);",
                 "float4 * const Sg = reinterpret_cast<float4 *>(cB.dstate + ((size_t) dl * NVH + h) * 128 * 128) + "
                 "warp * 256 + 128 * hf + 8 * (lane >> 3) + r;",
                 "for (int i = 0; i < 8; i++) S[i] = __ldcg(Sg + 32 * (i & 3) + 4 * (i >> 2));")
# the unit index, rounding and meta stores the three q32 writers share (q32_store, q32_store_n, dn_q32_store)
Q32_SHARED = ("const int b = j >> 3, p = (j >> 1) & 3, part = j & 1, hh = lane >> 4, byte = lane & 15;",
              "* q.U + 8 * b + 2 * p + hh", "/ 127.0f;", "== 0.0f ? 0 : (int) roundf(v",
              "reinterpret_cast<__half *>(q.meta + gi)[part] = __float2half_rn(",
              "reinterpret_cast<short *>(q.meta + gi)[2 + part] = (short) qs")


# wv (tensor-core MMAs, the wv layout): thread (g, tq) of the warp's 16-row tile holds rows g (r0) and g + 8 (r1); frag(k)
# / frag2(k) of sub-block k give elements 32 k + 8 tq .. + 3 (w0) and + 4 .. + 7 (w1) (the K permutation: MMA k-slot
# 4 tq + i <-> element 8 tq + i, 16 + 4 tq + i <-> 8 tq + 4 + i, as wv_sb pairs a[0] / a[2] with the activation bytes
# 32 (k >> 1) + 8 tq of xa / xb); value fA q - gA, the offset types fA (q' - 32) with fA = wsc2(k, tq >> 1)
if np is not None:
    TL, SB, G, TQ = np.meshgrid(np.arange(N // 16), np.arange(NB), np.arange(8), np.arange(4), indexing="ij")


def tblk(row, BS):
    return ((TL * NB + SB) * 16 + row) * BS


def tmeta(row, MB):
    return ((TL * NB + SB) * 16 + row) * MB


def tpair(row):
    return ((TL * (NB // 2) + (SB >> 1)) * 16 + row) * (2 * Q6_META)


def wv_load2_fm(t, w):
    BS = {"Q4_K": 144, "Q5_K": 176, "IQ4_XS": 136}[t]
    u, l = (TL * NB + SB) * 16 * BS, 4 * G + TQ
    r0, r1 = {"q": []}, {"q": []}
    if t == "IQ4_XS":
        h = ld(w, u + 16 * G, 4)
        r0["h"], r1["h"], qo = h[..., 0:2], h[..., 2:4], 128
    else:
        r0["h"], r1["h"], qo = ld(w, u + 32 * G, 4), ld(w, u + 32 * G + 16, 4), 256
    if t == "Q5_K":
        v = ld(w, u + 256 + 16 * l, 4)
        r0["qh"], r1["qh"], qo = v[..., 0:2], v[..., 2:4], 768
    for p in range(4):
        v = ld(w, u + qo + 512 * p + 16 * l, 4)
        r0["q"].append(v[..., 0:2])
        r1["q"].append(v[..., 2:4])
    return r0, r1


class WvQ4K:
    MIN = 1

    @staticmethod
    def scales(r):
        x, y, z, w = (r["h"][..., i] for i in range(4))
        d, dm = f16(x), f16(x >> 16)
        return {"s0": y & 0x3f3f3f3f, "m0": z & 0x3f3f3f3f, "s1": (w & 0x0f0f0f0f) | ((y >> 2) & 0x30303030),
                "m1": ((w >> 4) & 0x0f0f0f0f) | ((z >> 2) & 0x30303030), "d": d, "nd": F32(-8388608.0) * d, "dm": dm,
                "ndm": F32(-8388608.0) * dm}

    @staticmethod
    def wsc(s, k):
        return (fmaf(s["d"], mag23(s["s0"] if k < 4 else s["s1"], k & 3), s["nd"]),
                fmaf(s["dm"], mag23(s["m0"] if k < 4 else s["m1"], k & 3), s["ndm"]))

    @staticmethod
    def frag(r, k):
        q = r["q"][k >> 1]
        return [(q[..., i] >> (4 * (k & 1))) & M4 for i in (0, 1)]


class WvQ5K(WvQ4K):
    @staticmethod
    def frag(r, k):
        q, qh = r["q"][k >> 1], r["qh"]
        return [((q[..., i] >> (4 * (k & 1))) & M4) | (((qh[..., i] >> k) & 0x01010101) << 4) for i in (0, 1)]


class WvIQ4X:
    MIN = 0

    @staticmethod
    def scales(r):
        d = f16(r["h"][..., 0])
        return {"d": d, "nd": -WV_FMAGIC * d, "sh": r["h"][..., 0] >> 16, "sl": r["h"][..., 1]}

    @staticmethod
    def wsc(s, k):
        ls = ((s["sl"] >> (4 * k)) & 0xf) | (((s["sh"] >> (2 * k)) & 3) << 4)
        return fmaf(s["d"], fbits(WV_MAGIC - 32 + ls.astype(np.int64)), s["nd"]), 0.0

    @staticmethod
    def frag(r, k):
        return [iq4_lut(r["q"][k >> 1][..., i])[k & 1] for i in (0, 1)]


class WvIQ4NL(WvIQ4X):
    @staticmethod
    def load(w, mt, row):
        blk = tblk(row, 144)
        return {"h": ld(w, blk, 4), "q": [ld(w, blk + 16 + 32 * p + 8 * TQ, 2) for p in range(4)]}

    @staticmethod
    def scales(r):
        return {"h": r["h"]}

    @staticmethod
    def wsc(s, k):
        return f16(s["h"][..., k >> 1] >> (16 * (k & 1))), 0.0


class WvQ80:
    MIN = 0

    @staticmethod
    def load(w, mt, row):
        rp, odd = tblk(row, 256), (TQ & 1).astype(bool)
        q = [None] * 8
        for kk in range(4):
            v = ld(w, rp + 32 * (2 * kk + (TQ >> 1)) + 16 * (TQ & 1), 4)
            # __shfl_xor_sync(.., 1): each lane gets its pair partner's (tq ^ 1) value
            s0 = np.where(odd, v[..., 0], v[..., 2])[:, :, :, [1, 0, 3, 2]]
            s1 = np.where(odd, v[..., 1], v[..., 3])[:, :, :, [1, 0, 3, 2]]
            q[2 * kk] = np.where(odd[..., None], np.stack([s0, s1], -1), v[..., 0:2])
            q[2 * kk + 1] = np.where(odd[..., None], v[..., 2:4], np.stack([s0, s1], -1))
        return {"d": ld(mt, tmeta(row, 16), 4), "q": q}

    @staticmethod
    def scales(r):
        return {"h": r["d"]}

    wsc = WvIQ4NL.wsc

    @staticmethod
    def frag(r, k):
        return [r["q"][k][..., 0], r["q"][k][..., 1]]


class WvQ3K:
    MIN = 2

    @staticmethod
    def load(w, mt, row):
        blk, mp, u = tblk(row, Q3_BLK), tpair(row), [2 * p + (TQ >> 1) for p in range(4)]
        return {"sc": [ld(mt, mp + 16 * (SB & 1) + 4 * k, 1)[..., 0] for k in range(4)],
                "dd": ld(mt, mp + 32, 1)[..., 0] >> (16 * (SB & 1)),
                "lo": [ld(w, blk + 8 * u[p], 2) for p in range(4)], "hi": [ld(w, blk + 64 + 4 * u[p], 1)[..., 0] for p in range(4)]}

    @staticmethod
    def scales(r):
        d = f16(r["dd"])
        return {"sc": r["sc"], "d": d, "nd": -WV_FMAGIC * d}

    @staticmethod
    def wsc2(s, k, h):  # (WV<T_Q6K>::wsc2)
        c0 = 4 * (k >> 1) + 2 * (k & 1)
        v = i8((s["sc"][c0 >> 2] >> (8 * h)) >> (8 * (c0 & 3)))
        return fmaf(s["d"], fbits(WV_MAGIC + v), s["nd"])

    @staticmethod
    def frag2(r, k, tq):
        x, hh = r["lo"][k >> 1][..., k & 1], r["hi"][k >> 1]
        j0, hs = 2 * (tq & 1), 4 * (k & 1)
        return [U32((((x >> (2 * j0 + 2 * i)) & 0x03030303) | (((hh >> (j0 + i + hs)) & 0x01010101) << 2)) + 0x1c1c1c1c)
                for i in (0, 1)]


class WvIQ3S:
    MIN = 2

    @staticmethod
    def load(w, mt, row):
        blk, mp, u = tblk(row, Q3_BLK), tmeta(row, IQ3S_META), [2 * p + (TQ >> 1) for p in range(4)]
        return {"qh": ld(mt, mp, 2), "sd": ld(mt, mp + 8, 2), "ix": [ld(w, blk + 8 * u[p], 2) for p in range(4)],
                "sg": [ld(w, blk + 64 + 4 * u[p], 1)[..., 0] for p in range(4)]}

    @staticmethod
    def scales(r):
        d = f16(r["sd"][..., 1])
        return {"sc": r["sd"][..., 0], "d": d, "nd": -WV_FMAGIC * d}

    @staticmethod
    def wsc2(s, k, h):
        v = 1 + 2 * ((s["sc"] >> (4 * k)) & 0xf)
        return fmaf(s["d"], fbits(WV_MAGIC + v.astype(np.int64)), s["nd"])

    @staticmethod
    def frag2(r, k, tq):
        p, part = k >> 1, k & 1
        u = 2 * p + (tq >> 1)
        qhw = np.where(u < 4, r["qh"][..., 0], r["qh"][..., 1]) >> (8 * (u & 3))
        x, sv, c0, hs = r["ix"][p][..., part], r["sg"][p], 2 * (tq & 1), 4 * part
        out = []
        for i in (0, 1):
            c = c0 + i
            g = GRID[((x >> (8 * c)) & 0xff) | (((qhw >> (c + hs)) & 1) << 8)]
            mk = ((sv >> (c + hs)) & 0x01010101) * 0xff
            out.append(U32(0x20202020 + (g ^ mk) - mk))
        return out


WV = {"Q4_K": WvQ4K, "Q5_K": WvQ5K, "IQ4_XS": WvIQ4X, "IQ4_NL": WvIQ4NL, "Q8_0": WvQ80, "Q3_K": WvQ3K, "IQ3_S": WvIQ3S}


def wv_tile(t, w, mt):
    """wv_sb over every (tile, super-block) of the matrix (wv_tile<TYPE>; Q6_K: wv_q6f)"""
    if t == "Q6_K":
        return wv_q6f(w)
    W, out = WV[t], Out()
    r = wv_load2_fm(t, w) if t in ("Q4_K", "Q5_K", "IQ4_XS") else (W.load(w, mt, G), W.load(w, mt, G + 8))
    for rr in (0, 1):
        s = W.scales(r[rr])
        for k in range(8):
            if W.MIN == 2:
                (w0, w1), fA, gA = W.frag2(r[rr], k, TQ), W.wsc2(s, k, TQ >> 1), 0.0
            else:
                (w0, w1), (fA, gA) = W.frag(r[rr], k), W.wsc(s, k)
            e = 256 * SB + 32 * k + 8 * TQ
            out.put(16 * TL + G + 8 * rr, e, w0, fA, gA, 32 if W.MIN == 2 else 0)
            out.put(16 * TL + G + 8 * rr, e + 4, w1, fA, gA, 32 if W.MIN == 2 else 0)
    return out


def wv_q6f(w):
    """q6f_load / q6f_frag / q6f_fa as wv_q6f_acc uses them (both MMA forms): row g + 8 rr, sub-block k, chunk c: elements
    32 k + 16 c + 4 tq .. + 3, fed q + 32, scale d sc[2 k + c]"""
    u, l = (TL * NB + SB) * Q6F_UNIT, 4 * G + TQ
    sc = [ld(w, u + 32 * G, 4), ld(w, u + 32 * G + 16, 4)]
    dd = ld(w, u + Q6F_D + 4 * G, 1)[..., 0]
    q, hi = ([], []), ([], [])
    for p in range(4):
        v, h = ld(w, u + Q6F_LO + 512 * p + 16 * l, 4), ld(w, u + Q6F_HI + 256 * p + 8 * l, 2)
        for rr in (0, 1):
            q[rr].append(v[..., 2 * rr:2 * rr + 2])
            hi[rr].append(h[..., rr])
    out = Out()
    for rr in (0, 1):
        d = f16(dd >> (16 * rr))
        nd = -WV_FMAGIC * d
        for k in range(8):
            p, part = k >> 1, k & 1
            for c in (0, 1):
                base, H = q[rr][p][..., c], hi[rr][p]
                lo = ((base >> 4) if part else base) & 0x0f0f0f0f
                hp = ((H >> 2) if part else H) if c == 0 else U32((H << 2) if part else (H << 4))
                cn = 2 * k + c
                fA = fmaf(d, fbits(WV_MAGIC + i8(sc[rr][..., cn >> 2] >> (8 * (cn & 3)))), nd)
                out.put(16 * TL + G + 8 * rr, 256 * SB + 32 * k + 16 * c + 4 * TQ, lo | (hp & 0x30303030), fA, 0.0, 32)
    return out


def wv_dev(t, w, meta, rb, probe):
    """wv_dev_launch's kernels (wv_dev.cuh, the default MK_LOAD_GPURL=1 path): the wv layout from the repacked rows; probe:
    wv_probe's gather table (FM types) as (tab, G, seg)"""
    nb = K // 256
    if t == "Q6_K":  # wv_q6f_dev: one item per (tile, super-block, row of the tile)
        out, mrow = np.zeros(w.size + meta.size, np.uint8), nb * Q6_META
        it = np.arange(N // 16 * nb * 16)
        rr, q = it % 16, it // 16
        sb, tile = q % nb, q // nb
        r, g, half = tile * 16 + rr, rr & 7, rr >> 3
        u, blk, mp = (tile * nb + sb) * Q6F_UNIT, r * rb + sb * Q6_BLK, r * mrow + (sb >> 1) * 2 * Q6_META
        for k in range(16):
            out[u + 32 * g + 16 * half + k] = meta[mp + 16 * (sb & 1) + k]
        for k in range(2):
            out[u + Q6F_D + 4 * g + 2 * half + k] = meta[mp + 32 + 2 * (sb & 1) + k]
        for tq in range(4):
            l = 4 * g + tq
            for p in range(4):
                for k in range(4):
                    out[u + Q6F_LO + 512 * p + 16 * l + 8 * half + k] = w[blk + 32 * p + 4 * tq + k]
                    out[u + Q6F_LO + 512 * p + 16 * l + 8 * half + 4 + k] = w[blk + 32 * p + 16 + 4 * tq + k]
                for mm in range(4):
                    hq = blk + 128 + 8 * (2 * p) + mm
                    h00, h10, h01, h11 = ((w[hq + o].astype(np.int64) >> (2 * tq)) & 3 for o in (0, 4, 8, 12))
                    out[u + Q6F_HI + 256 * p + 8 * l + 4 * half + mm] = (h00 << 4) | (h10 << 6) | h01 | (h11 << 2)
        return out, None
    if t in ("Q4_K", "Q5_K", "IQ4_XS"):  # wv_fm_dev: 8-byte words through the table
        tab, G_, seg = probe
        W, ngrp, rbw, segw = len(tab), nb // G_, rb // 8, seg // 8
        i = np.arange(N // 16 * ngrp * W)
        gi = i // W
        j, tile = i - gi * W, gi // ngrp
        grp, tt = gi - tile * ngrp, tab[j].astype(np.int64)
        return w.view(np.uint64)[(tile * 16 + (tt >> 24)) * rbw + grp * segw + (tt & 0xffffff)].view(np.uint8), None

    def tm_dev(src, rowbw, bsw, nbk, total):  # wv_tm_dev: 4-byte words
        i = np.arange(total)
        q = i // bsw
        j, rr, q = i - q * bsw, q % 16, q // 16
        return src.view(np.uint32)[(q // nbk * 16 + rr) * rowbw + (q % nbk) * bsw + j].view(np.uint8)
    BS = 256 if t == "Q8_0" else 176 if t == "Q5_K" else Q3_BLK if t in ("Q3_K", "IQ3_S") else 144
    MB = 2 * Q6_META if t == "Q3_K" else 16
    out = tm_dev(w, rb // 4, BS // 4, rb // BS, N * rb // 4)
    if meta is None:
        return out, None
    mrow = meta.size // N
    return out, tm_dev(meta, mrow // 4, MB // 4, mrow // MB, meta.size // 4)


def wv_ubytes(t):  # wv.cuh (dn_commit's ub: the same expression)
    return Q6F_UNIT if t == C["T_Q6K"] else 16 * (176 if t == C["T_Q5K"] else 136 if t == C["T_IQ4X"] else 256 if t == C["T_Q8_0"]
                                                  else Q3_BLK if t in (C["T_Q3K"], C["T_IQ3S"]) else 144)


def unit_bytes(t, u0):  # qwen38_mk.cu: the row offset of unit u0 (a multiple of 32) of the repacked rows
    return ((u0 >> 3) * 144 if t in (C["T_Q4K"], C["T_IQ4NL"]) else (u0 >> 3) * 136 if t == C["T_IQ4X"]
            else (u0 >> 3) * 176 if t == C["T_Q5K"] else (u0 >> 3) * Q6_BLK if t == C["T_Q6K"]
            else (u0 >> 3) * Q3_BLK if t in (C["T_Q3K"], C["T_IQ3S"]) else 32 * u0)


def meta_halves(t, u0):  # mrows: the meta / scale stream offset (halves) of unit u0
    return ((u0 >> 3) * (Q6_META // 2) if t in (C["T_Q6K"], C["T_Q3K"]) else (u0 >> 3) * (IQ3S_META // 2)
            if t == C["T_IQ3S"] else u0)


def differ(out, want):
    """elements whose integer, scale or min differ (as numbers: a zero scale is +0 on the wv path, where fmaf(d, 2^23,
    -2^23 d) gives +0, and d * 0 in ggml is -0 for a negative d)"""
    q, s, m = want
    return (out.q != q) | (out.s != s) | (out.m != m)


def _ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data


@unittest.skipIf(np is None, "numpy is not installed")
class QuantLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-layouts-")
        try:
            cls.lib = _build(cls.dir)
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise
        if cls.lib is None:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise unittest.SkipTest("no C++ compiler on PATH (c++ / g++ / clang++; Windows: cl, g++, clang++)")

    @classmethod
    def tearDownClass(cls) -> None:
        import _ctypes
        (_ctypes.FreeLibrary if os.name == "nt" else _ctypes.dlclose)(cls.lib._handle)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def relayout(self, t, w, meta, rb):
        mn = 0 if meta is None else meta.size
        got = []
        for fill in (0x00, 0xff):  # (wv_host.cuh: every output byte is written; two fills give one result)
            out = np.full(w.size + (mn if t == "Q6_K" else 0), fill, np.uint8)
            om = np.full(max(mn, 1), fill, np.uint8)
            left = self.lib.mkt_wv_relayout(TID[t], N, K, rb, _ptr(w), _ptr(meta) if mn else None, mn, _ptr(out), _ptr(om))
            got.append((out, om[:mn], left))
        self.assertTrue(np.array_equal(got[0][0], got[1][0]) and (not got[0][2] or np.array_equal(got[0][1], got[1][1])),
                        f"{t}: wv_relayout left output bytes unwritten")
        self.assertEqual(got[0][2], 0 if t == "Q6_K" else mn, f"{t}: wv_relayout's meta bytes left")
        return got[0][0], got[0][1] if got[0][2] else None

    def layouts(self, t, raw):
        """GGUF rows -> the loader's repacked rows and meta (the dp4a readers' input) and their wv layout and meta"""
        L, meta = self.lib, None
        if t in ("Q4_K", "Q5_K"):
            pre, rb = raw.ravel().copy(), raw.shape[1]
        elif t == "Q6_K":
            pre, meta, rb = np.zeros(N * NB * Q6_BLK, np.uint8), np.zeros(N * NB * Q6_META, np.uint8), NB * Q6_BLK
            L.mkt_repack_q6k(_ptr(raw), _ptr(pre), _ptr(meta), N, NB)
        elif t == "Q8_0":
            pre, meta, rb = np.zeros(N * K, np.uint8), np.zeros(N * K // 32 * 2, np.uint8), K
            L.mkt_repack_q80(_ptr(raw), _ptr(pre), _ptr(meta), N, K)
        elif t in ("IQ4_XS", "IQ4_NL"):
            rb = NB * (136 if t == "IQ4_XS" else 144)
            pre = np.zeros(N * rb, np.uint8)
            (L.mkt_repack_iq4xs if t == "IQ4_XS" else L.mkt_repack_iq4nl)(_ptr(raw), _ptr(pre), N * NB)
        else:  # Q3_K / IQ3_S, with the loader's self-check against ggml's dequantization of the rows
            pre, rb = np.zeros(N * NB * Q3_BLK, np.uint8), NB * Q3_BLK
            meta = np.zeros(N * NB * (Q6_META if t == "Q3_K" else IQ3S_META), np.uint8)
            y = values(ggml(t, raw))
            moved = y.copy()
            moved.flat[77] = np.nextafter(moved.flat[77], F32(np.inf))
            for yy, ok in ((y, 1), (moved, 0)):
                r = (L.mkt_repack_q3k(_ptr(raw), _ptr(pre), _ptr(meta), N * NB, _ptr(yy)) if t == "Q3_K" else
                     L.mkt_repack_iq3s(_ptr(raw), _ptr(pre), _ptr(meta), N * NB, _ptr(yy), _ptr(GRID)))
                self.assertEqual(r, ok, f"{t}: the repack's self-check gave {r} for {'the right' if ok else 'a changed'} row")
        wv, wmeta = self.relayout(t, pre, meta, rb)
        return pre, meta, wv, wmeta

    def assertSame(self, out, want, what):
        self.assertTrue((out.hit == 1).all(), f"{what}: elements read {out.hit.min()} .. {out.hit.max()} times (1)")
        q, s, m = want
        bad = differ(out, want)
        if bad.any():
            r, e = np.argwhere(bad)[0]
            self.fail(f"{what}: {bad.sum()} of {bad.size} elements differ from ggml's, first row {r} element {e}: q {out.q[r, e]} "
                      f"(ggml {q[r, e]}), scale {out.s[r, e]!r} ({s[r, e]!r}), min {out.m[r, e]!r} ({m[r, e]!r})")

    def test_repacks_wv_relayout_and_the_device_readers_against_ggml(self) -> None:
        rng = np.random.default_rng(20261127)
        for t in TYPES:
            with self.subTest(type=t):
                for _ in range(2):
                    raw = gguf_rows(t, rng)
                    want = ggml(t, raw)
                    pre, meta, wv, wmeta = self.layouts(t, raw)
                    self.assertSame(ROWS_T[t](t, pre, meta), want, f"{t}: rows_* on the repacked rows")
                    self.assertSame(wv_tile(t, wv, wmeta), want, f"{t}: wv on the wv layout")

    def test_the_dp4a_gemvs_give_the_dense_product(self) -> None:
        # rows_*' lane units (A / B words, fA gA fB gB) with q32_store's and q16_store's activation units in accR's
        # expression: the product of ggml's weights with the values the activation units stand for, for every type
        rng = np.random.default_rng(29)
        x = rng.standard_normal((3, K)).astype(F32) * (F32(4.0) ** rng.integers(-3, 4, (3, K // 32))).repeat(32, axis=1)
        x[1, 64:96] = 0  # (an all-zero 32-block: d = 0, every q 0)
        for t in TYPES:
            with self.subTest(type=t):
                raw = gguf_rows(t, rng)
                q, s, m = ggml(t, raw)
                w = s.astype(np.float64) * q - m.astype(np.float64)  # (the values exactly, not rounded to float32)
                pre, meta, _, _ = self.layouts(t, raw)
                units = ROWS_T[t](t, pre, meta).units
                for per16 in (False, True):
                    xa, xb, xm, elem = act_units(x, per16)
                    xv = np.zeros((3, K))
                    for i in range(3):
                        xv[i, elem[i].ravel()] = act_values(xa, xb, xm)[i].ravel()
                    got, want = accr(units, xa, xb, xm), w @ xv.T
                    bound = 1e-12 * (np.abs(w) @ np.abs(xv).T)
                    bad = np.abs(got - want) > bound
                    self.assertFalse(bad.any(), f"{t}, {'q16' if per16 else 'q32'}_store activations: accR's sums differ "
                                     f"from the dense product at {np.argwhere(bad)[:3].tolist()} (row, token)")

    def test_one_flipped_bit_in_any_layout_shows(self) -> None:
        rng = np.random.default_rng(5)
        for t in TYPES:
            raw = gguf_rows(t, rng)
            want = ggml(t, raw)
            pre, meta, wv, wmeta = self.layouts(t, raw)
            rows, wvl = (lambda: ROWS_T[t](t, pre, meta)), (lambda: wv_tile(t, wv, wmeta))
            for what, buf, read in (("rows", pre, rows), ("rows meta", meta, rows), ("wv", wv, wvl), ("wv meta", wmeta, wvl)):
                if buf is None:
                    continue
                pos = np.arange(buf.size)
                if t == "IQ3_S" and what.endswith("meta"):
                    pos = pos[pos % IQ3S_META < 14]  # (bytes 14 and 15 of each block's meta: padding)
                for p in rng.choice(pos, 2, replace=False):
                    bit = np.uint8(1 << int(rng.integers(8)))
                    buf[p] ^= bit
                    try:
                        self.assertTrue(differ(read(), want).any(), f"{t} {what}: bit {int(bit)} of byte {p} flipped, nothing changed")
                    finally:
                        buf[p] ^= bit

    def test_unit_sizes_and_offsets(self) -> None:
        rng = np.random.default_rng(3)
        for t in TYPES:
            T = TID[t]
            pre, meta, wv, wmeta = self.layouts(t, gguf_rows(t, rng))
            unit = wv.size // (N // 16 * NB)
            self.assertEqual(wv_ubytes(T), unit, f"{t}: wv_ubytes / dn_commit's ub vs wv_relayout's units")
            for u0 in (0, 32, 64):  # (mrows: unit_bytes and the meta offset of a K slice at unit u0 = 4 super-blocks)
                self.assertEqual(unit_bytes(T, u0), (u0 >> 3) * (pre.size // N // NB), f"{t}: unit_bytes({u0})")
                if meta is not None:
                    self.assertEqual(2 * meta_halves(T, u0), (u0 >> 3) * (meta.size // N // NB), f"{t}: mrows' meta offset")
            # dn_commit's resid_sout prefetch: the first L lines of each (tile, split-K chunk) item's second unit, inside
            # the item's own units (ssm_out: K = 6144; the others of the wv shapes too)
            ub = wv_ubytes(T)
            L = min((ub + 127) >> 7, (C["DN_PF_ITEM"] - ub) >> 7)
            for k in (C["D"], C["VD"], C["FF"]):
                nsb = k >> 8
                ch = nsb // C["WV_S"]
                if ch < 2 or L <= 0:
                    continue
                for it in range(2 * C["WV_S"]):
                    tile, kc = it // C["WV_S"], it % C["WV_S"]
                    lo, hi = (tile * nsb + ch * kc) * ub, (tile * nsb + ch * kc + ch) * ub
                    first = (tile * nsb + ch * kc + 1) * ub
                    self.assertTrue(lo < first and first + 128 * (L - 1) < hi, f"{t} K {k}: item {it}'s prefetch leaves its units")

    def test_the_device_relayout_gives_the_host_relayouts_bytes(self) -> None:
        # the served path (MK_LOAD_GPURL=1): wv_dev_ok accepts these shapes, the kernels give wv_relayout's bytes
        rng = np.random.default_rng(17)
        for t in TYPES:
            raw = gguf_rows(t, rng)
            pre, meta, wv, wmeta = self.layouts(t, raw)
            rb, mn = pre.size // N, 0 if meta is None else meta.size
            self.assertEqual(self.lib.mkt_wv_dev_ok(TID[t], N, K, rb, mn), 1, f"{t}: wv_dev_ok refuses the shape")
            probe = None
            if t in ("Q4_K", "Q5_K", "IQ4_XS"):
                tab, G_, seg = np.zeros(4096, np.uint32), ctypes.c_int(), ctypes.c_int()
                n = self.lib.mkt_wv_probe(TID[t], _ptr(tab), tab.size, ctypes.byref(G_), ctypes.byref(seg))
                self.assertTrue(0 < n <= tab.size, f"{t}: wv_probe gave {n}")
                probe = (tab[:n], G_.value, seg.value)
            out, om = wv_dev(t, pre, meta, rb, probe)
            self.assertTrue(np.array_equal(out, wv), f"{t}: the device re-layout's bytes differ from wv_relayout's")
            self.assertTrue((om is None and wmeta is None) or np.array_equal(om, wmeta), f"{t}: the device re-layout's meta differs")

    def test_reencodes_keep_every_value(self) -> None:
        # loader.cu's opt-in re-encodes (MK_IQ4NL_Q8: IQ4_NL as Q8_0; Q3_K / IQ3_S as Q6_K) give ggml the same values
        rng = np.random.default_rng(11)
        for src, dst in (("IQ4_NL", "Q8_0"), ("Q3_K", "Q6_K"), ("IQ3_S", "Q6_K")):
            raw = gguf_rows(src, rng)
            y = np.ascontiguousarray(values(ggml(src, raw)))
            out = np.zeros((N, K // BLOCK[dst][0] * BLOCK[dst][1]), np.uint8)
            for r in range(N):
                if dst == "Q8_0":
                    self.lib.mkt_reencode_iq4nl_q80(_ptr(raw[r]), _ptr(out[r]), K)
                else:
                    self.lib.mkt_reencode_q6k(TID[src], _ptr(raw[r]), _ptr(y[r]), _ptr(out[r]), K)
            self.assertTrue(np.array_equal(values(ggml(dst, out)), y), f"{src} -> {dst}: values changed")


@unittest.skipIf(np is None, "numpy is not installed")
class ActivationLayoutTests(unittest.TestCase):
    """the activation side of the dp4a GEMVs (q32_store / q16_store's units, their meta), the token_embd dequantisers and
    the DeltaNet state layout; numpy only"""

    def test_the_units_hold_the_elements_rows_reads(self) -> None:
        # (rows_* / dp_put: A word j byte m of unit u = (b, p, hh) is element 256 b + 64 p + 16 hh + 4 j + m, B's + 32)
        x = np.random.default_rng(1).standard_normal((2, K)).astype(F32)
        u = np.arange(K // 32)[:, None, None]
        part, byte = np.arange(2)[None, :, None], np.arange(16)[None, None, :]
        want = 256 * (u >> 3) + 64 * ((u >> 1) & 3) + 32 * part + 16 * (u & 1) + byte
        for per16 in (False, True):
            elem = act_units(x, per16)[3]  # (every unit byte written once: act_units checks it)
            self.assertTrue((elem == want[None]).all(), "q16_store" if per16 else "q32_store")

    def test_the_meta_holds_the_scales_and_sums(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.standard_normal((2, K)).astype(F32) * (F32(2.0) ** rng.integers(-8, 8, (2, K // 16))).repeat(16, axis=1)
        for per16 in (False, True):
            xa, xb, meta, elem = act_units(x, per16)
            G = 16 if per16 else 32
            for i in range(2):
                for P_, buf in ((0, xa), (1, xb)):
                    e0 = elem[i, :, P_, 0]  # (the first element of each unit's half)
                    d, q = quantise(x[i, (e0 // G * G)[:, None] + np.arange(G)])
                    self.assertTrue(np.array_equal(meta[i, :, P_], d.astype(np.float16).view(np.uint16)), "the scales")
                    self.assertTrue(np.array_equal(meta[i, :, 2 + P_], buf[i].astype(np.int64).sum(axis=-1)), "the sums")
            if not per16:  # (fill_xs16 keeps the half2 of unit 2m for 2m + 1: q32_store gives the pair one block's d)
                self.assertTrue(np.array_equal(meta[:, 0::2, :2], meta[:, 1::2, :2]), "q32_store: units 2m, 2m + 1 share d")

    def test_rounding_and_the_scale(self) -> None:
        x = np.zeros((1, K), F32)
        x[0, :8] = [127.0, 2.5, -2.5, 0.5, -0.5, 126.5, -127.0, 1.49999988]  # (d = 127 / 127 = 1: v / d = v)
        xa, xb, meta, _ = act_units(x)
        self.assertEqual(xa[0, 0, :8].tolist(), [127, 3, -3, 1, -1, 127, -127, 1])  # (roundf: half away from zero)
        self.assertEqual((f16(meta[0, 0, 0]), int(meta[0, 0, 2])), (1.0, 128))
        # (block 1, unit 0's B half: all zero, so d = 0 and every q 0)
        self.assertEqual((f16(meta[0, 0, 1]), int(meta[0, 0, 3]), xb[0, 0].any()), (0.0, 0, False))

    def test_the_token_embd_dequantisers_are_ggmls(self) -> None:
        # (ENGINE.md: token_embd dequantised the way ggml does; Q6_K / Q8_0 run only on files outside the served pair)
        rng = np.random.default_rng(4)
        for t in ("Q4_K", "Q6_K", "Q8_0"):
            raw = gguf_rows(t, rng)
            got, want = dequant_embd(t, raw), values(ggml(t, raw))
            self.assertTrue(np.array_equal(got, want), f"{t}: {(got != want).sum()} elements differ from ggml's")

    def test_the_deltanet_state_layout(self) -> None:
        col, row = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
        idx = dn_sidx(col, row)
        self.assertTrue(np.array_equal(np.sort(idx.ravel()), np.arange(128 * 128)), "dn_sidx: not a permutation")
        nw = _consts(_lines(_read("mk_shared.cuh"), ("constexpr int NT ",), "mk_shared.cuh"))["NT"] // 32
        c, r, f = dn_core_floats(nw)
        self.assertTrue(np.array_equal(np.sort(f.ravel()), np.arange(128 * 128)), "dn_core: a state float twice or never")
        self.assertTrue(np.array_equal(f, dn_sidx(c, r)), "dn_core's lanes and dn_sidx (prefill's pk_dn_scan) disagree")


class DeviceCodeFingerprintTests(unittest.TestCase):
    """the device functions the models transcribe (MIRRORED) are the code they were written from; sources only (no numpy,
    no compiler: it runs where QuantLayoutTests skips)"""

    def test_the_lines_the_activation_models_follow(self) -> None:
        src = _read("qwen38_mk.cu")
        core = _norm(_fn(src, "dn_core"))
        for ln in DN_CORE_LINES:
            self.assertIn(ln, core, "dn_core's state addressing changed: check dn_core_floats against it")
        self.assertIn("Sg + 32 * (i & 3) + 4 * (i >> 2)", _norm(_fn(src, "dn_commit")), "dn_commit's stores")
        for name in ("q32_store", "q32_store_n", "dn_q32_store"):
            body = _norm(_fn(src, name))
            for piece in Q32_SHARED:
                self.assertIn(piece, body, f"{name} no longer stores as q32_store does (act_units models the three)")
        prefill = _read("prefill.cuh")  # (pk_dn_scan reads and writes the state through dn_sidx itself)
        self.assertGreaterEqual(prefill.count("dn_sidx("), 16)

    def test_the_transcribed_device_code_is_unchanged(self) -> None:
        self.maxDiff = None
        now = fingerprints()
        changed = {k: v for k, v in now.items() if FINGERPRINTS.get(k) != v}
        self.assertEqual(changed, {}, "these device functions changed since the models in tests/test_quant_layouts.py were "
                         "written from them: check each model against the new code, then put these in FINGERPRINTS")


if __name__ == "__main__":
    unittest.main()
