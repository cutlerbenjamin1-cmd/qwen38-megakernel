"""Every weight type the loader takes has a decode kernel, in every role and at every row count, without a GPU: the loader's own rules
(requant_type, dp4a_need, wv_need) and the kernels' type switches are cut out of the source into a small library (a C++ compiler on
PATH), where each kernel instance is a stand-in that notes its type. A switch whose last case reads "any other type" would run a type
it has no kernel for as another one: here that is a failure. ACCEPTED is the promise to the model files: it only grows."""
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ACCEPTED = {"Q4_0": 2, "Q8_0": 8, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20, "IQ3_S": 21, "IQ4_XS": 23}
OFFSET = {11, 21}  # Q3_K, IQ3_S: in the wv layout as ffn_down only

TU = EXPORT + r"""
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#define __device__
#define __forceinline__ inline
#define MK_DEV 0
@TYPES@
namespace gguf { enum GType : uint32_t { @GTYPES@ }; }
struct Mat { int type, fm; };
struct LayerW { Mat fg, fu; };
struct QBuf {};
struct WvXS { int ld; };
struct Out {};
template <int T> struct LaneT { float v[T]; };
template <int T, bool X16> struct WvCfg { static constexpr int NG = 1; };
template <int NG> struct WvAcc { float v[NG][4]; };
template <int T, bool X16> struct WvSt { WvAcc<WvCfg<T, X16>::NG> a; };
static std::vector<int> hit; // the types of the instances that ran
template <int T, int IT, int TYPE, int XP = 0, class O> void gemv_pairs(const Mat, int, int, O) { hit.push_back(TYPE); }
template <int T, int IT, int TYPE> void resid32(const Mat &, const QBuf &, float *, bool, const float *, uint8_t *) { hit.push_back(TYPE); }
template <int T, int TYPE, int XP = 0> LaneT<T> rows16(const Mat, int) { return hit.push_back(TYPE), LaneT<T>{}; }
template <int TYPE> LaneT<8> rows16_x8(const Mat &, int, int) { return hit.push_back(TYPE), LaneT<8>{}; }
template <int TYPE, int T, bool X16> WvAcc<WvCfg<T, X16>::NG> wv_tile(const Mat, int, int, int, int) { return hit.push_back(TYPE), WvAcc<WvCfg<T, X16>::NG>{}; }
template <int TYPE, int T, bool X16> WvAcc<WvCfg<T, X16>::NG> wv_tile_st(const Mat, int, int, int, int, WvAcc<WvCfg<T, X16>::NG> a) { return hit.push_back(TYPE), a; }
template <int T> WvSt<T, false> wv_tile_st6(const Mat, int, int, int, int, WvSt<T, false> st) { return hit.push_back(T_Q6K), st; }
template <int TYPE, int T, int K> void wv_ck_x16(const Mat &, const QBuf &, int, int, bool, const float *, int) { hit.push_back(TYPE); }
template <int T> void ffn_gu_q4k(const LayerW &, uint8_t *) { hit.push_back(T_Q4K), hit.push_back(T_Q4K); }
template <int T> LaneT<T> rows16_any(const Mat & m, int j);
template <int T> void ffn_gu_any(const LayerW & W, uint8_t *) { rows16_any<T>(W.fg, 0), rows16_any<T>(W.fu, 0); }
@SWITCHES@
static const std::string tname(int t) { return std::to_string(t); }
@REQUANT@
// what a file's type is after the load; false: refused
static bool loaded(int file, bool mtp, bool fd, Mat & m) {
    m.type = mtp && requant_type((uint32_t) file) ? (int) gguf::Q4_K : file == gguf::Q4_0 ? (int) gguf::Q8_0 : file;
    m.fm = !mtp && (fd || (m.type != T_Q3K && m.type != T_IQ3S));
@NEEDS@
    try {
        dp4a_need("m", m, mtp);
        wv_need("m", m, fd, mtp);
    } catch (const std::runtime_error &) { return false; }
    return true;
}
EXPORT int mkt_load(int file, int mtp, int fd, int * type, int * fm) {
    Mat m{};
    const bool ok = loaded(file, mtp, fd, m);
    return *type = m.type, *fm = m.fm, ok;
}
template <int T, bool X16> static void tiles(const Mat & m) {
    if constexpr (T <= 8) wv_tile_any<T, X16>(m, 0, 0, 0, WvXS{16});
    else if constexpr (X16) wv_ck_x16_any<T, 2>(m, QBuf{}, 0, 0, true, nullptr, 0);
    if constexpr (T > 8) {
        WvSt<T, X16> st{};
        hit.clear();
        if (m.type != T_Q6K) wv_tile_any_st<T, X16, false>(m, 0, 0, 0, 0, st), hit.clear();
        wv_tile_any_st<T, X16, true>(m, 0, 0, 0, 0, st);
    }
}
enum { TILES, TILES_FD, PAIRS, OUT, GU, PAIRS_ALONE, GU_ALONE, MTP_PAIRS, MTP_EH, MTP_OUT, MTP_FD, MTP_GU };
template <int T> static void run(int role, const Mat & m, const Mat & n) {
    switch (role) {
        case TILES: tiles<T, false>(m); return;
        case TILES_FD: tiles<T, true>(m); return;
        default: break;
    }
    if constexpr (T <= 8) switch (role) {
        case PAIRS: gemv_pairs_dp<T, 5>(m, 0, 0, Out{}); return;
        case OUT: resid_dp<T, 6>(m, QBuf{}, nullptr, true, nullptr, nullptr); return;
        case GU: rows16_dp<T>(m, 0); return;
        default: break;
    }
    if constexpr (T > 8) if (role == GU) rows16_dp_x8(m, 0, 0);
    if constexpr (T <= 5) switch (role) {
        case PAIRS_ALONE: case MTP_PAIRS: gemv_pairs_any<T, 5>(m, 0, 0, Out{}); return;
        case GU_ALONE: case MTP_GU: ffn_gu<T>(LayerW{m, n}, nullptr); return;
        case MTP_EH: resid_mtp<T, 10>(m, QBuf{}, nullptr, true, nullptr, nullptr); return;
        case MTP_OUT: resid_mtp<T, 6>(m, QBuf{}, nullptr, true, nullptr, nullptr); return;
        case MTP_FD: resid_mtp<T, 17>(m, QBuf{}, nullptr, true, nullptr, nullptr); return;
        default: break;
    }
}
// the types of the kernels that role's switch runs for matrices of types a (and b: the gate's up) at T rows: how many, out
EXPORT int mkt_run(int role, int T, int a, int b, int * out) {
    const Mat m{a, 0}, n{b, 0};
    hit.clear();
    switch (T) {
        case 1: run<1>(role, m, n); break;
        case 2: run<2>(role, m, n); break;
        case 3: run<3>(role, m, n); break;
        case 4: run<4>(role, m, n); break;
        case 5: run<5>(role, m, n); break;
        case 8: run<8>(role, m, n); break;
        case 16: run<16>(role, m, n); break;
    }
    for (size_t i = 0; i < hit.size() && i < 4; i++) out[i] = hit[i];
    return (int) hit.size();
}
"""
TILES, TILES_FD, PAIRS, OUT, GU, PAIRS_ALONE, GU_ALONE, MTP_PAIRS, MTP_EH, MTP_OUT, MTP_FD, MTP_GU = range(12)
SMALL, SOLO, ALL = (1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 8), (1, 2, 3, 4, 5, 8, 16)
SWITCHES = {"qwen38_mk.cu": ("gemv_pairs_any", "resid_mtp", "rows16_any", "ffn_gu"),
            "wv.cuh": ("wv_tile_any", "gemv_pairs_dp", "rows16_dp", "resid_dp", "wv_tile_any_st", "rows16_dp_x8", "wv_ck_x16_any")}


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def cut(s, name):
    """the function's definition, its template line with it"""
    m = re.search(r"^(?:template <[^\n]*>\n)?__device__ __forceinline__ [^\n]*\b" + name + r"\([^\n]*\{\n.*?^\}\n", s, re.M | re.S)
    assert m, name
    return m[0]


class WeightTypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-types-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cmd = compiler(cls.tmp.name)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        loader, impl = text("loader.cu"), text("engine_impl.h")
        needs = loader[loader.index("    auto wv_need = [&]("):loader.index("    {\n#if MK_DEV\n        const auto dev_need")]
        a = loader.index("        auto dp4a_need = [&](")
        needs += loader[a:loader.index("        for (int i = 0;", a)]
        requant = re.search(r"    static bool requant_type\(uint32_t t\) \{.*?\n    \}\n", impl, re.S)[0]
        src = TU.replace("@TYPES@", re.search(r"^enum \{ T_F32 = .*$", text("mk_shared.cuh"), re.M)[0]) \
            .replace("@GTYPES@", re.search(r"enum GType : uint32_t \{\n(.*?)\n\};", text("gguf.h"), re.S)[1]) \
            .replace("@SWITCHES@", "".join(cut(text(f), n) for f, names in SWITCHES.items() for n in names)) \
            .replace("@REQUANT@", requant).replace("@NEEDS@", needs)
        cpp, lib = Path(cls.tmp.name, "types.cpp"), Path(cls.tmp.name, "types" + (".dll" if os.name == "nt" else ".so"))
        cpp.write_text(src, encoding="utf-8")
        r = subprocess.run(cmd(cpp.name, lib.name), cwd=cls.tmp.name, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)

    def load(self, file, mtp=False, fd=False):
        t, fm = ctypes.c_int(), ctypes.c_int()
        ok = self.L.mkt_load(file, int(mtp), int(fd), ctypes.byref(t), ctypes.byref(fm))
        return bool(ok), t.value, bool(fm.value)

    def types(self, role, T, a, b=0):
        out = (ctypes.c_int * 4)()
        return list(out[:self.L.mkt_run(role, T, a, b, out)])

    def test_the_loader_takes_these_types_in_every_matrix(self):
        s = text("loader.cu")
        m = re.search(r"auto needq = \[&\]\(const std::string & name, int got\) \{\n\s*need\(name, got, \{([^}]*)\}\);", s)
        t = dict(re.findall(r"(T_\w+) = (\d+)", re.search(r"^enum \{ T_F32 = .*$", text("mk_shared.cuh"), re.M)[0]))
        self.assertEqual({int(t[n.strip()]) for n in m[1].split(",")} | {2}, set(ACCEPTED.values()))  # (Q4_0 is Q8_0 or Q4_K by then)
        for role in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv", "attn_gate", "ssm_out", "ffn_gate", "ffn_up", "ffn_down"):
            self.assertIn(f'needq(blk(i, "{role}.weight"), ', s)  # (the MTP block's too: the same loop)
        for file in ACCEPTED.values():
            for mtp, fd in ((False, False), (False, True), (True, False), (True, True)):
                self.assertTrue(self.load(file, mtp, fd)[0], (file, mtp, fd))

    def test_the_layout_rule_here_is_the_loaders(self):
        s = text("loader.cu")
        s = s[s.index("Mat MKEngine::Impl::up_mat("):s.index("size_t MKEngine::Impl::wv_relay(")]
        self.assertEqual((s.count("if (wv_lay) wv_place("), s.count("if (wv_lay && wv_fd) wv_place("), s.count("wv_place(")), (5, 1, 6))
        off = s[s.index("t.type == gguf::Q3_K || t.type == gguf::IQ3_S"):]
        self.assertLess(off.index("if (wv_lay && wv_fd) wv_place("), off.index("} else if ("))
        self.assertIn('if (!mtp && !L.fd.fm) throw', text("loader.cu"))

    def test_main_layer_matrices(self):
        for name, file in ACCEPTED.items():
            _, t, fm = self.load(file)
            self.assertEqual(fm, t not in OFFSET)
            for T in ALL if fm else SOLO:
                for role in (TILES,) if fm else (PAIRS, OUT, GU):
                    self.assertEqual(self.types(role, T, t), [t], (name, role, T))
            if not fm:
                self.assertEqual(self.types(GU, 16, t), [t], name)
                for T in SMALL:  # (a phase with no matrix in the wv layout)
                    self.assertEqual(self.types(PAIRS_ALONE, T, t), [t], (name, T))
                    for u in OFFSET:
                        self.assertEqual(self.types(GU_ALONE, T, t, u), [t, u], (name, u, T))
            _, t, fm = self.load(file, fd=True)
            self.assertTrue(fm)
            for T in ALL:
                self.assertEqual(self.types(TILES_FD, T, t), [t], (name, T))

    def test_mtp_block_matrices(self):
        kept = {file: self.load(file, mtp=True)[1] for file in ACCEPTED.values()}
        self.assertEqual({f for f, t in kept.items() if t == f}, {ACCEPTED["Q4_K"], ACCEPTED["IQ4_XS"]})
        self.assertEqual({t for f, t in kept.items() if t != f}, {ACCEPTED["Q4_K"]})
        for a in set(kept.values()):
            for R in SMALL:
                for role in (MTP_PAIRS, MTP_EH, MTP_OUT, MTP_FD):
                    self.assertEqual(self.types(role, R, a), [a], (role, R))
                for b in set(kept.values()):
                    self.assertEqual(self.types(MTP_GU, R, a, b), [a, b], R)

    def test_no_kernel_picks_a_type_outside_these_switches(self):
        call = r"\b(gemv_pairs|rows16|rows16_x8|resid32|wv_tile|wv_tile_st|wv_ck_x16)<[^;{]*?\bT_\w+[^;{]*?>\("
        rest = []
        for f in ("qwen38_mk.cu", "wv.cuh", "mtp_attn.cuh", "sketch.cuh"):
            s = text(f)
            for n in SWITCHES.get(f, ()):
                s = s.replace(cut(s, n), "")
            rest += [ln.strip() for ln in s.split("\n") if re.search(call, ln) and not ln.lstrip().startswith("//")]
        # (the MTP block's dry pass, a hint: another type has none)
        self.assertEqual(rest, ["if (W.type == T_Q4K) resid32<R, IT, T_Q4K>(W, in, mdry_null<float>(), add, wnext, smem);"])


if __name__ == "__main__":
    unittest.main()
