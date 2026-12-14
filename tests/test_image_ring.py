"""A prompt's image rows staged per prefill chunk, without a GPU: prefill_host.cu's emb_stage, cut out of the source into a
small library (a C++ compiler on PATH), driven chunk by chunk as pf_run drives it (ring half = chunk index & 1). Every
image token's row in the fixed ring (2 x the chunk's rows) holds the bytes the whole-prompt staging held for it, text
tokens keep -1, a chunk writes only its own half and only its own tokens' rows: for images inside one chunk, across chunk
borders, several images, a prompt resumed inside an image, chunk sizes from 1 row up. pf_run, prefill and score_logits
use it as described (the source's own lines, checked by order)."""
import ctypes
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <cstddef>
#include <cstring>
#include <vector>
constexpr int D = 16; // (row floats; 5120 in the engine)
struct MKEngine { struct Impl {
    float * emb_host = nullptr;
    std::vector<const float *> emb_src;
    struct { int cap = 0; } hp;
    void emb_stage(const int * er, int T, int half, int * ix);
}; };
@STAGE@
static MKEngine::Impl I;
// one prefill's image rows over a ring of 2 x cap rows: src (rows x D floats, the images' rows end to end, `breaks` marks a
// row that starts another image: not contiguous with the row before), erow (n tokens: a row index or -1); per chunk c the
// ring's rows after staging it are compared with the rows the whole-prompt staging gives (src[erow[t]]) through ix, and
// the other half must be as it was. Returns 0, or 1 + the chunk that failed (what in *why)
EXPORT int mkt_run(const float * src, int rows, const char * breaks, const int * erow, int n, int cap, int * why) {
    std::vector<std::vector<float>> img; // (each image's rows in a buffer of its own, as the callers' MKImage rows)
    I.emb_src.assign(rows, nullptr);
    for (int r = 0; r < rows; r++) {
        if (r == 0 || breaks[r]) img.emplace_back();
        img.back().insert(img.back().end(), src + (size_t) r * D, src + (size_t) (r + 1) * D);
    }
    for (int r = 0, k = -1, at = 0; r < rows; r++) {
        if (r == 0 || breaks[r]) k++, at = 0;
        I.emb_src[r] = img[k].data() + (size_t) at++ * D;
    }
    std::vector<float> ring((size_t) 2 * cap * D + D, -7.f); // (+ a guard row past the ring)
    I.emb_host = ring.data();
    I.hp.cap = cap;
    std::vector<int> eix((size_t) 2 * cap);
    for (int c0 = 0, ci = 0; c0 < n; c0 += cap, ci++) {
        const int T = n - c0 < cap ? n - c0 : cap, half = ci & 1;
        const std::vector<float> before = ring;
        int * ix = eix.data() + (size_t) half * cap;
        I.emb_stage(erow + c0, T, half, ix);
        for (int t = 0; t < T; t++) {
            const int r = erow[c0 + t];
            if (r < 0) {
                if (ix[t] != -1) return *why = 1, ci + 1;
                continue;
            }
            if (ix[t] != half * cap + t) return *why = 2, ci + 1;
            if (memcmp(&ring[(size_t) ix[t] * D], src + (size_t) r * D, D * sizeof(float))) return *why = 3, ci + 1;
        }
        for (size_t i = 0; i < ring.size(); i++) { // (nothing else written: the other half, rows of no image token, the guard)
            const size_t row = i / D, t = row - (size_t) half * cap;
            const bool mine = row / cap == (size_t) half && row < (size_t) 2 * cap && t < (size_t) T && erow[c0 + t] >= 0;
            if (!mine && ring[i] != before[i]) return *why = 4, ci + 1;
        }
    }
    return 0;
}
'''


def _cut(src, head, what):
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{what}: {head!r} not found: the source changed, update tests/test_image_ring.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{what}: {head!r}: no closing brace")


def _src(name):
    return (ROOT / name).read_text(encoding="utf-8")


class ImageRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-ering-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "ering.cpp")
        src.write_text(TU.replace("@STAGE@", _cut(_src("prefill_host.cu"), "void MKEngine::Impl::emb_stage(", "prefill_host.cu")),
                       encoding="utf-8")
        lib = Path(cls.dir, "ering.dll" if os.name == "nt" else "ering.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)

    def run_prompt(self, n, images, n0=0, cap=8, seed=1):
        """a batched part of n tokens from position n0 with images [(pos, rows)] (rows from max(pos, n0) are fed, as
        prefill's erow; rows before n0 belong to a span the prompt resumed inside), chunked by cap"""
        rnd = random.Random(seed)
        erow, breaks, r = [-1] * n, [], 0
        for pos, cnt in images:
            a = max(pos, n0)
            for q in range(pos + cnt - a):
                erow[a - n0 + q] = r + q
                breaks.append(1 if q == 0 else 0)
            r += pos + cnt - a
        D = 16
        src = (ctypes.c_float * max(1, r * D))(*[rnd.uniform(-1, 1) for _ in range(r * D)])
        why = ctypes.c_int(0)
        got = self.L.mkt_run(src, r, (ctypes.c_byte * max(1, r))(*breaks), (ctypes.c_int * n)(*erow), n, cap, ctypes.byref(why))
        self.assertEqual((got, why.value), (0, 0), f"images {images} n {n} n0 {n0} cap {cap}: chunk {got - 1}, check {why.value}")

    def test_an_image_inside_one_chunk(self):
        self.run_prompt(30, [(9, 5)], cap=16)

    def test_images_across_chunk_borders(self):
        self.run_prompt(40, [(3, 20), (25, 7)], cap=8)  # (the first spans three chunks, both halves twice)
        self.run_prompt(64, [(0, 63)], cap=8)  # (every chunk but the last's last token)

    def test_images_back_to_back_are_two_copies(self):
        self.run_prompt(30, [(2, 6), (8, 6), (14, 6)], cap=16)  # (adjacent spans, separate buffers)

    def test_a_prompt_resumed_inside_an_image(self):
        self.run_prompt(30, [(0, 12), (20, 4)], n0=5, cap=8)  # (rows 5 .. 11 of the first image fed again)

    def test_random_layouts_and_chunk_sizes(self):
        rnd = random.Random(7)
        for case in range(300):
            cap, n = rnd.choice((1, 2, 3, 8, 16, 128)), rnd.randint(1, 300)
            images, pos = [], rnd.randint(0, 5)
            while pos < n - 1 and rnd.random() < 0.8:
                cnt = rnd.randint(1, min(80, n - 1 - pos))
                images.append((pos, cnt))
                pos += cnt + rnd.randint(0, 12)
            self.run_prompt(n, images, cap=cap, seed=case)

    def test_the_engine_stages_per_chunk_and_never_whole_prompts(self):
        # pf_run: each chunk's rows into half (chunk index & 1) before its index upload, which sends the ring's indices
        pre = _cut(_src("prefill_host.cu"), "void MKEngine::Impl::pf_run(", "prefill_host.cu")
        order = ["const bool img = erow && std::any_of(erow + c0, erow + c0 + T",
                 "int * const ix = img ? eix.data() + (size_t) (ci & 1) * cap : nullptr;",
                 "if (img) emb_stage(erow + c0, T, ci & 1, ix);",
                 "if (img) CK(cudaMemcpyAsync(hp.erow, ix, T * sizeof(int), cudaMemcpyHostToDevice, 0));",
                 "if (img) CK(cudaMemcpy(hp.erow, ix, T * sizeof(int), cudaMemcpyHostToDevice));",
                 "if (ci > 0) wait_event(pf_cev[(ci - 1) & 1]"]  # (chunk ci - 1 finished before ci + 1 reuses its half)
        at = [pre.find(s) for s in order]
        self.assertTrue(all(i >= 0 for i in at) and at == sorted(at), dict(zip(order, at)))
        self.assertNotIn("erow + c0, T * sizeof(int)", pre)  # (the prompt's own indices never reach the device)
        # prefill / score_logits hand the rows over as pointers (emb_src), for the call only; emb_host is the ring
        eng = _src("engine.cu")
        for head in ("int MKEngine::prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact,\n",
                     "void MKEngine::score_logits(const std::vector<int> & tokens, int mk_from, int first, const LogitSink & sink,\n"):
            body = _cut(eng, head, "engine.cu")
            self.assertNotIn("emb_host", body)
            self.assertIn("p_->emb_reserve();", body)
            self.assertIn("~EmbClear() { p->emb_src.clear(); }", body)
        res = _cut(eng, "void MKEngine::Impl::emb_reserve() {", "engine.cu")
        self.assertIn("const size_t floats = (size_t) 2 * hp.cap * D;", res)


if __name__ == "__main__":
    unittest.main()
