"""The batched launch's view uploads without a GPU: lanes.cu's set_view_once (an upload of the bytes the device's view
holds already is skipped) and rows_view (a view with its row buffers from row r0, padding bytes copied), cut out of the
source into a small library (a C++ compiler on PATH) around a Bufs with padding and a recording upload."""
import ctypes
import os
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
constexpr int D = 8, VD = 4, NVH = 2, QG = 4, KVD = 2, TOPK_MAX = 3, NVIEW = 6;
struct float2 { float x, y; };
struct QBuf { signed char *xa, *xb; unsigned * meta; float * ssq; int U; }; // (4 bytes of padding after U)
struct Bufs {
    float *x, *xm;
    QBuf qn, qo, qa, qe;
    float *z, *ab, *qbuf, *kbuf, *vbuf;
    int kvq8; // (4 bytes of padding after it)
    float2 * cand;
    float * logits;
};
enum { cudaMemcpyHostToDevice = 1 };
#define CK(x) (x)
static std::vector<std::vector<unsigned char>> sent; // the uploads: view, then the bytes
namespace mkl {
static int set_cBs_async(const void * src, size_t n, size_t off, int, int) {
    std::vector<unsigned char> b(1 + n);
    b[0] = (unsigned char) (off / sizeof(Bufs));
    memcpy(b.data() + 1, src, n);
    sent.push_back(b);
    return 0;
}
static int set_slot_view_async(const void * src, size_t n, size_t off, int) { return set_cBs_async(src, n, off, cudaMemcpyHostToDevice, 0); }
}
static int view_hi() { return NVIEW; }
struct MKEngine { struct Impl {
    Bufs cbs_last[NVIEW];
    bool cbs_ok[NVIEW] = {};
    void set_view_once(int view, const Bufs & v);
    static Bufs rows_view(const Bufs & b, int r0);
}; };
@ONCE@
@ROWS@
static MKEngine::Impl I;
static Bufs src[2];
EXPORT void mkt_src(int k, int junk) { // (lane k's buffers; its padding bytes `junk`)
    memset(&src[k], junk, sizeof(Bufs));
    char * base = reinterpret_cast<char *>(0x100000) + k * 0x10000;
    src[k].x = src[k].xm = reinterpret_cast<float *>(base);
    for (QBuf * q : {&src[k].qn, &src[k].qo, &src[k].qa, &src[k].qe}) {
        q->xa = q->xb = reinterpret_cast<signed char *>(base + 0x1000);
        q->meta = reinterpret_cast<unsigned *>(base + 0x2000);
        q->ssq = reinterpret_cast<float *>(base + 0x3000);
        q->U = 5;
    }
    src[k].z = src[k].ab = src[k].qbuf = src[k].kbuf = src[k].vbuf = reinterpret_cast<float *>(base + 0x4000);
    src[k].kvq8 = 1;
    src[k].cand = reinterpret_cast<float2 *>(base + 0x5000);
    src[k].logits = nullptr;
}
EXPORT void mkt_logits(int k, long long p) { src[k].logits = reinterpret_cast<float *>(p); }
EXPORT void mkt_put(int view, int k, int r0) { I.set_view_once(view, MKEngine::Impl::rows_view(src[k], r0)); }
EXPORT void mkt_drop(int view) { I.cbs_ok[view] = false; }
EXPORT int mkt_sent() { return (int) sent.size(); }
EXPORT int mkt_view(int i) { return sent[i][0]; }
// does upload i hold rows_view(src[k], r0), padding aside? (the fields the device reads)
EXPORT int mkt_holds(int i, int k, int r0) {
    const Bufs w = MKEngine::Impl::rows_view(src[k], r0);
    Bufs u;
    memcpy(&u, sent[i].data() + 1, sizeof(Bufs));
    return u.x == w.x && u.xm == w.xm && u.qn.xa == w.qn.xa && u.qe.ssq == w.qe.ssq && u.qa.U == w.qa.U && u.z == w.z &&
           u.ab == w.ab && u.qbuf == w.qbuf && u.kbuf == w.kbuf && u.vbuf == w.vbuf && u.kvq8 == w.kvq8 && u.cand == w.cand &&
           u.logits == w.logits;
}
'''


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lane_views.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


class LaneViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-laneviews-")
        try:
            cmd = compiler(cls.dir)
            if cmd is None:
                raise unittest.SkipTest(NO_CXX)
            tu = (TU.replace("@ONCE@", _cut("lanes.cu", "void MKEngine::Impl::set_view_once(int view, const Bufs & v) {"))
                  .replace("@ROWS@", _cut("lanes.cu", "Bufs MKEngine::Impl::rows_view(const Bufs & b, int r0) {")))
            src = Path(cls.dir, "laneviews.cpp")
            src.write_text(tu, encoding="utf-8")
            lib = Path(cls.dir, "laneviews.dll" if os.name == "nt" else "laneviews.so")
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            cls.L = ctypes.CDLL(str(lib))
            cls.L.mkt_logits.argtypes = [ctypes.c_int, ctypes.c_longlong]
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    def setUp(self):
        for v in range(6):
            self.L.mkt_drop(v)
        self.L.mkt_src(0, 0xAB)
        self.L.mkt_src(1, 0x5C)

    def put(self, view, k, r0):
        """set_view_once; True when it uploaded (and the upload holds the view)"""
        n = self.L.mkt_sent()
        self.L.mkt_put(view, k, r0)
        if self.L.mkt_sent() == n:
            return False
        self.assertEqual(self.L.mkt_sent(), n + 1)
        self.assertEqual(self.L.mkt_view(n), view)
        self.assertTrue(self.L.mkt_holds(n, k, r0))
        return True

    def test_same_bytes_once(self):
        # two lanes, launch after launch: the first lane's main view (r0 0) and both MTP views never change
        self.assertTrue(self.put(1, 0, 0))
        self.assertTrue(self.put(2, 1, 3))
        self.assertTrue(self.put(4, 0, 0))
        self.assertTrue(self.put(5, 1, 1))
        for _ in range(3):
            self.assertFalse(self.put(1, 0, 0))
            self.assertFalse(self.put(4, 0, 0))
            self.assertFalse(self.put(5, 1, 1))
        self.assertFalse(self.put(2, 1, 3))

    def test_changed_view_uploads(self):
        self.assertTrue(self.put(2, 1, 3))
        self.assertTrue(self.put(2, 1, 4))  # (the second lane's rows start after the first lane's slot: its T changed)
        self.assertTrue(self.put(2, 1, 3))  # (only the last upload is kept)
        self.assertTrue(self.put(2, 0, 3))  # (another lane's buffers in that view)
        self.assertFalse(self.put(2, 0, 3))
        self.L.mkt_logits(0, 0x777000)  # (a writer of the lane's buffers, e.g. its logits allocated while it was live)
        self.assertTrue(self.put(2, 0, 3))

    def test_dropped_view_uploads(self):
        # slots_open writes the view itself: its next upload is never skipped
        self.assertTrue(self.put(3, 0, 0))
        self.L.mkt_drop(3)
        self.assertTrue(self.put(3, 0, 0))
        self.assertFalse(self.put(3, 0, 0))

    def test_padding_compares_equal(self):
        # the source's padding bytes (0xAB / 0x5C here) reach every view built from it, so equal views compare equal
        self.L.mkt_src(0, 0xFF)
        self.assertTrue(self.put(1, 0, 2))
        self.assertFalse(self.put(1, 0, 2))


if __name__ == "__main__":
    unittest.main()
