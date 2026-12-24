"""The image decoder's limits (vision/decode_limits.h) without stb_image or llama.cpp: the header built alone as a small
library with the first C++17 compiler on PATH (tests/cxx_probe.py; none: a skip). A JPEG's scans counted as stb_image
reads its markers (metadata, data after EOI and entropy-coded bytes not counted), a progressive one without its EOI
found and no other, a GIF's LZW string steps as
stb_image's decoder walks them (a valid stream: its frame's pixels, once each), and the allocator's budget (blocks
counted while a Budget is in scope, refusals past it, blocks of other scopes left alone). vision/mkv_test.cpp checks the
same limits through stb_image itself."""
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

DRIVER = EXPORT + r"""
#include "decode_limits.h"

EXPORT long long mkt_jpeg_scans(const unsigned char * p, size_t n, long long most) { return decode_limits::jpeg_scans(p, n, most); }
EXPORT int mkt_jpeg_twice(const unsigned char * p, size_t n) {
    bool twice = false;
    decode_limits::jpeg_scans(p, n, 1000, &twice);
    return twice;
}
EXPORT int mkt_jpeg_cut(const unsigned char * p, size_t n) {
    bool twice = false, cut = false;
    decode_limits::jpeg_scans(p, n, 1000, &twice, &cut);
    return cut;
}
EXPORT long long mkt_max_jpeg_scans() { return decode_limits::MAX_JPEG_SCANS; }
EXPORT long long mkt_gif_steps(const unsigned char * p, size_t n, long long * px) { return decode_limits::gif_lzw_steps(p, n, px); }
EXPORT long long mkt_gif_limit(long long px) { return decode_limits::gif_steps_limit(px); }
EXPORT size_t mkt_budget_bytes(long long px, size_t len) { return decode_limits::budget_bytes(px, len); }
EXPORT void * mkt_budget_new(size_t most) { return new decode_limits::Budget(most); }
EXPORT void mkt_budget_delete(void * b) { delete static_cast<decode_limits::Budget *>(b); }
// live, peak, hit
EXPORT void mkt_budget_state(void * b, size_t * out) {
    const auto * x = static_cast<decode_limits::Budget *>(b);
    out[0] = x->live, out[1] = x->peak, out[2] = x->hit;
}
EXPORT void * mkt_alloc(size_t n) { return decode_limits::alloc(n); }
EXPORT void * mkt_grow(void * p, size_t n) { return decode_limits::grow(p, n); }
EXPORT void mkt_release(void * p) { decode_limits::release(p); }
"""


def seg(marker, body=b""):
    return b"\xff" + bytes([marker]) + struct.pack(">H", len(body) + 2) + body


def jpeg(scans, between=b"", after=b"", app=b""):
    """a progressive JPEG's markers (1 component): APP1 (app), DQT, SOF2, DHT, then scans SOS headers, each followed by
    between (its entropy-coded data), EOI, then after"""
    head = b"\xff\xd8" + (seg(0xE1, app) if app else b"") + seg(0xDB, b"\x00" + bytes(64))
    head += seg(0xC2, struct.pack(">BHHB", 8, 64, 64, 1) + b"\x01\x11\x00")
    head += seg(0xC4, b"\x00" + bytes([1] + [0] * 15) + b"\x00")
    return head + (seg(0xDA, b"\x01\x01\x00\x00\x00\x00") + between) * scans + b"\xff\xd9" + after


class Lzw:
    """GIF LZW codes as stb_image's decoder reads them: its code width grows when the table it builds (one entry a code
    after the first since a clear) reaches a power of two"""

    def __init__(self, min_size=2):
        self.min, self.bits, self.n, self.out = min_size, 0, 0, bytearray()
        self.size, self.avail, self.first = min_size + 1, (1 << min_size) + 2, True

    def put(self, code):
        self.bits |= code << self.n
        self.n += self.size
        while self.n >= 8:
            self.out.append(self.bits & 255)
            self.bits >>= 8
            self.n -= 8
        clear = 1 << self.min
        if code == clear:
            self.size, self.avail, self.first = self.min + 1, clear + 2, True
            return
        if not self.first:
            self.avail += 1
        self.first = False
        if self.avail & ((1 << self.size) - 1) == 0 and self.avail <= 0xFFF:
            self.size += 1

    def data(self):
        return bytes(self.out) + (bytes([self.bits & 255]) if self.n else b"")


def encode(pixels, min_size=2):
    """a valid LZW stream of the pixels (a GIF encoder's: strings from a table, cleared before it is full)"""
    z, clear = Lzw(min_size), 1 << min_size
    table, nxt, w = {}, clear + 2, ()
    z.put(clear)
    for k in pixels:
        if w + (k,) in table or not w:
            w += (k,)
            continue
        z.put(table[w] if len(w) > 1 else w[0])
        if nxt < 4095:
            table[w + (k,)], nxt = nxt, nxt + 1
        else:
            z.put(clear)
            table, nxt = {}, clear + 2
        w = (k,)
    z.put(table[w] if len(w) > 1 else w[0])
    z.put(clear + 1)
    return z.data()


def bomb(cycles=1, min_size=2):
    """after each clear code, every code the string the decoder makes next, then the longest one until its table is
    full: each code costs its whole string"""
    z, clear = Lzw(min_size), 1 << min_size
    for _ in range(cycles):
        z.put(clear)
        z.put(0)
        while z.avail < 8192:
            z.put(min(z.avail, 4095))
    z.put(clear + 1)
    return z.data()


def gif(w, h, lzw, frame=None, ext=b"", gct=True, lct=False, min_size=2):
    """GIF89a of a w x h screen, 4 colours (global and / or local table), ext before the frame (x, y, fw, fh)"""
    x, y, fw, fh = frame or (0, 0, w, h)
    b = b"GIF89a" + struct.pack("<HHBBB", w, h, 0x81 if gct else 0, 0, 0) + (bytes(12) if gct else b"")
    b += ext + b"\x2c" + struct.pack("<HHHHB", x, y, fw, fh, 0x81 if lct else 0) + (bytes(12) if lct else b"")
    b += bytes([min_size]) + b"".join(bytes([len(lzw[i:i + 255])]) + lzw[i:i + 255] for i in range(0, len(lzw), 255))
    return b + b"\x00\x3b"


class DecodeLimitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        inc = ROOT / "vision"
        cls.tmp = tempfile.TemporaryDirectory(prefix="mk-decode-limits-")
        cls.addClassCleanup(cls.tmp.cleanup)
        d = cls.tmp.name
        if not (inc / "decode_limits.h").is_file():
            raise AssertionError(f"no decode_limits.h in {inc}")
        cmd = compiler(d)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(d, "limits.cpp"), Path(d, "limits.dll" if os.name == "nt" else "limits.so")
        src.write_text(DRIVER, encoding="utf-8")
        line = cmd(src.name, lib.name)
        line = line[:1] + [("/I" if line[0].lower().endswith("cl.exe") else "-I") + str(inc)] + line[1:]
        r = subprocess.run(line, cwd=d, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError(f"{' '.join(line)} failed:\n{r.stdout}{r.stderr}")
        L = cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, L)
        sz, ll, vp, cp = ctypes.c_size_t, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_char_p
        for name, res, args in (("mkt_jpeg_scans", ll, [cp, sz, ll]), ("mkt_max_jpeg_scans", ll, []),
                                ("mkt_jpeg_twice", ctypes.c_int, [cp, sz]), ("mkt_jpeg_cut", ctypes.c_int, [cp, sz]),
                                ("mkt_gif_steps", ll, [cp, sz, ctypes.POINTER(ll)]), ("mkt_gif_limit", ll, [ll]),
                                ("mkt_budget_bytes", sz, [ll, sz]), ("mkt_budget_new", vp, [sz]),
                                ("mkt_budget_delete", None, [vp]), ("mkt_budget_state", None, [vp, ctypes.POINTER(sz)]),
                                ("mkt_alloc", vp, [sz]), ("mkt_grow", vp, [vp, sz]), ("mkt_release", None, [vp])):
            f = getattr(L, name)
            f.restype, f.argtypes = res, args

    def scans(self, b, most=1 << 40):
        return self.L.mkt_jpeg_scans(b, len(b), most)

    def steps(self, b):
        px = ctypes.c_longlong()
        return self.L.mkt_gif_steps(b, len(b), ctypes.byref(px)), px.value

    def state(self, b):
        out = (ctypes.c_size_t * 3)()
        self.L.mkt_budget_state(b, out)
        return tuple(out)

    def test_a_jpeg_counts_its_scans_up_to_its_eoi(self) -> None:
        self.assertEqual(self.L.mkt_max_jpeg_scans(), 40)
        self.assertEqual([self.scans(jpeg(n)) for n in (0, 1, 10, 18, 101)], [0, 1, 10, 18, 101])
        self.assertEqual(self.scans(jpeg(100000), 100), 101)  # (counting stops past most)
        # entropy-coded data: stuffed FF 00, fill bytes, RSTn, other bytes, between the scans
        data = b"\x12\xff\x00\x34\xff\xd0\x56\xff\xff\xd7\xff\x01\x78" * 50
        self.assertEqual(self.scans(jpeg(12, between=data)), 12)
        self.assertEqual(self.scans(jpeg(3, between=b"\xff\xff\xff")), 3)  # (fill bytes before the next marker)
        # metadata holding marker bytes, and a second image or other data after the EOI: not counted
        thumb = jpeg(10)
        self.assertEqual(self.scans(jpeg(10, app=b"Exif\x00\x00" + thumb + b"\xff\xda\xff\xd9" * 40)), 10)
        self.assertEqual(self.scans(jpeg(10, after=jpeg(10) + b"\xff\xda\x00\x08" * 500)), 10)
        self.assertEqual(self.scans(jpeg(2) + jpeg(200)), 2)

    def test_a_jpeg_codes_each_coefficient_anew_once(self) -> None:
        def twice(sof, *scans):
            """scans: (component ids, Ss, Se, Ah, Al)"""
            b = b"\xff\xd8" + seg(sof, struct.pack(">BHHB", 8, 64, 64, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00")
            for ids, ss, se, ah, al in scans:
                b += seg(0xDA, bytes([len(ids)]) + b"".join(bytes([i, 0]) for i in ids) + bytes([ss, se, ah << 4 | al]))
            return bool(self.L.mkt_jpeg_twice(b + b"\xff\xd9", len(b) + 2))

        every = (1, 2, 3)
        # libjpeg's script for a colour image (jcparam.c, jpeg_simple_progression)
        libjpeg = [(every, 0, 0, 0, 1), ((1,), 1, 5, 0, 2), ((3,), 1, 63, 0, 1), ((2,), 1, 63, 0, 1), ((1,), 6, 63, 0, 2),
                   ((1,), 1, 63, 2, 1), (every, 0, 0, 1, 0), ((3,), 1, 63, 1, 0), ((2,), 1, 63, 1, 0), ((1,), 1, 63, 1, 0)]
        self.assertFalse(twice(0xC2, *libjpeg))
        for again in (libjpeg[0], libjpeg[2], ((1,), 5, 6, 0, 0), ((2,), 63, 63, 0, 0)):
            self.assertTrue(twice(0xC2, *libjpeg, again), again)
        for sof in (0xC0, 0xC1):  # (not progressive: a component has one scan, whatever its last three bytes say)
            self.assertFalse(twice(sof, (every, 0, 63, 0, 0)))
            self.assertFalse(twice(sof, ((1,), 0, 63, 0, 0), ((2,), 0, 63, 0, 0), ((3,), 0, 63, 0, 0)))
            self.assertTrue(twice(sof, (every, 0, 63, 0, 0), ((2,), 0, 63, 0, 0)))
            self.assertTrue(twice(sof, ((1,), 0, 0, 0, 0), ((1,), 1, 63, 1, 0)))

    def test_a_jpeg_count_ends_where_stb_image_stops(self) -> None:
        good = jpeg(5)
        cut = good.index(b"\xff\xda") + 2
        self.assertEqual(self.scans(good[:cut] + b"\x00\x01" + good[cut + 2:]), 0)  # (a segment of length 1)
        self.assertEqual(self.scans(good[:cut]), 0)  # (no length)
        self.assertEqual(self.scans(good[:cut + 1]), 0)
        self.assertEqual(self.scans(b"\xff"), 0)
        self.assertEqual(self.scans(b"\xff\xd8\xff\xda\xff"), 0)
        self.assertEqual(self.scans(good[:-2]), 5)  # (no EOI: up to the end)
        self.assertEqual(self.scans(good[:-15]), 4)  # (the last scan's header cut short)
        # (an upper bound: a scan stb_image never reaches, here one before the frame header, still counts)
        self.assertEqual(self.scans(b"\xff\xd8\xff\xda\x00\x08" + good[2:]), 6)
        for one in (jpeg(1), self.baseline(jpeg(1))):  # (a second picture behind one without its EOI)
            two = one[:-2] + one
            self.assertEqual((self.scans(two), self.L.mkt_jpeg_twice(two, len(two))), (1, 0))

    @staticmethod
    def baseline(b):
        return b.replace(b"\xff\xc2", b"\xff\xc0")

    def test_a_progressive_jpeg_without_its_end_is_cut(self) -> None:
        def cut(b):
            return self.L.mkt_jpeg_cut(b, len(b))
        data = b"\x12\xff\x00\x34\xff\xd0\x56"
        whole = jpeg(3, between=data)
        # complete: also with fill bytes before the EOI, a restart marker or junk between the last scan and it, anything after
        # it, and a cut JPEG (a thumbnail) in its metadata
        for b in (whole, whole[:-2] + b"\xff\xff\xff\xd9", whole[:-2] + b"\xff\xd7\xff\xd9", whole[:-2] + b"junk\xff\x00\xff\xd9",
                  whole + b"junk", whole + whole[:-2], jpeg(3, app=b"Exif\x00\x00" + jpeg(1)[:-2])):
            self.assertEqual(cut(b), 0, b[-12:])
        # cut anywhere from the frame header on: only the last two bytes gone, or one, inside a scan, a table or a header; with
        # junk after the last scan; an EOI only in its thumbnail; a second picture (whose EOI is not the first one's)
        start = whole.index(b"\xff\xc2") + 4
        for n in range(start, len(whole)):
            self.assertEqual(cut(whole[:n]), 1, n)
        for b in (whole[:-2] + b"junk", whole[:-2] + b"\xff\x00\xd9", whole[:-1] + b"\x00", whole[:-2] + whole,
                  jpeg(2, app=b"Exif\x00\x00" + jpeg(1))[:-2]):
            self.assertEqual(cut(b), 1, b[-12:])
        # a baseline one never is (stb_image has its pixels), also when bytes behind its scan look like a progressive header
        one = self.baseline(jpeg(1, between=data))
        for b in (one, one[:-2], one[:-9], one[:-2] + seg(0xC2, bytes(9)) + b"junk"):
            self.assertEqual(cut(b), 0, b[-12:])

    def test_a_valid_gif_frame_costs_its_pixels(self) -> None:
        for w, h in ((1, 1), (37, 23), (200, 150), (5, 400)):
            px = [((x * 7 + y * 3) ^ (x * y)) & 3 for y in range(h) for x in range(w)]
            self.assertEqual(self.steps(gif(w, h, encode(px))), (w * h, w * h), (w, h))
        flat = encode([1] * 90000)  # (long strings: a few hundred codes)
        self.assertLess(len(flat), 1000)
        self.assertEqual(self.steps(gif(300, 300, flat)), (90000, 90000))
        # a frame inside the screen, a local colour table, extensions before it (a graphic control extension of 4 bytes
        # or another length, a comment), 8-bit codes
        px = [i % 4 for i in range(40 * 30)]
        ext = (b"\x21\xf9\x04\x01\x00\x00\x02\x00" + b"\x21\xfe\x05hello\x03abc\x00" + b"\x21\xf9\x02\x00\x00")
        self.assertEqual(self.steps(gif(100, 80, encode(px), (10, 20, 40, 30), ext, gct=False, lct=True)), (1200, 1200))
        px = [i % 256 for i in range(64 * 64)]
        self.assertEqual(self.steps(gif(64, 64, encode(px, 8), min_size=8)), (4096, 4096))

    def test_a_gif_whose_codes_cost_more_than_its_frame_is_over_the_limit(self) -> None:
        self.assertEqual(self.L.mkt_gif_limit(256), 512 + (1 << 20))
        b = gif(16, 16, bomb(1))
        steps, px = self.steps(b)
        self.assertEqual(px, 256)
        self.assertGreater(steps, self.L.mkt_gif_limit(256))  # (counting stops past it: one cycle is ~25M steps)
        self.assertLess(len(b), 12000)

    def test_gifs_stb_image_does_not_decode_cost_nothing(self) -> None:
        px = encode([0, 1, 2, 3] * 4)
        self.assertEqual(self.steps(gif(4, 4, px, (2, 0, 4, 4))), (0, 0))  # (the frame past the screen)
        self.assertEqual(self.steps(gif(4, 4, px, gct=False)), (0, 0))  # (no colour table)
        self.assertEqual(self.steps(gif(4, 4, px, min_size=13))[0], 0)  # (a code size over 12)
        self.assertEqual(self.steps(b"GIF89a" + bytes(20)), (0, 0))
        self.assertEqual(self.steps(b"GIF87b"), (0, 0))
        no_clear = Lzw()
        for c in (1, 2, 3, 5):
            no_clear.put(c)
        self.assertEqual(self.steps(gif(4, 4, no_clear.data()))[0], 0)

    def test_the_memory_budget_follows_the_header(self) -> None:
        mib = 1 << 20
        self.assertEqual(self.L.mkt_budget_bytes(4096, 1000), 32 * 4096 + 2000 + 16 * mib)
        self.assertEqual(self.L.mkt_budget_bytes(100_000_000, 3 << 20), 3_200_000_000 + (6 << 20) + 16 * mib)
        self.assertEqual(self.L.mkt_budget_bytes(-5, 0), 16 * mib)
        self.assertEqual(self.L.mkt_budget_bytes(1 << 62, 10), ctypes.c_size_t(-1).value)  # (saturates)

    def test_a_block_starts_zeroed(self) -> None:
        for n in (64, 1000, 5000):  # (sizes the heap hands out again at once)
            p = self.L.mkt_alloc(n)
            ctypes.memset(p, 0xAA, n)
            self.L.mkt_release(p)
            p = self.L.mkt_alloc(n)
            self.assertEqual(ctypes.string_at(p, n), bytes(n))
            self.L.mkt_release(p)

    def test_a_budget_counts_its_blocks_and_refuses_past_it(self) -> None:
        L = self.L
        outside = L.mkt_alloc(1000)  # (no budget in scope: not counted anywhere)
        b = L.mkt_budget_new(10000)
        try:
            p = L.mkt_alloc(4000)
            self.assertTrue(p and p % 16 == 0)
            self.assertEqual(self.state(b), (4000, 4000, 0))
            q = L.mkt_grow(p, 9000)  # (realloc: 9000 in all)
            self.assertTrue(q)
            self.assertEqual(self.state(b)[:2], (9000, 9000))
            self.assertIsNone(L.mkt_alloc(1001))  # (past the budget: refused, hit)
            self.assertEqual(self.state(b), (9000, 9000, 1))
            self.assertIsNone(L.mkt_grow(q, 10001))  # (refused: the block stays as it was)
            ctypes.memset(q, 7, 9000)
            r = L.mkt_alloc(1000)
            self.assertTrue(r)
            self.assertEqual(self.state(b)[:2], (10000, 10000))
            L.mkt_release(q)
            self.assertEqual(self.state(b)[:2], (1000, 10000))
            outside = L.mkt_grow(outside, 2000)  # (a block from outside: counted from now on)
            self.assertEqual(self.state(b)[0], 3000)
            L.mkt_release(outside)
            L.mkt_release(r)
            self.assertEqual(self.state(b)[0], 0)
            kept = L.mkt_alloc(500)
        finally:
            L.mkt_budget_delete(b)
        b2 = L.mkt_budget_new(100)
        try:
            L.mkt_release(kept)  # (counted in a budget no longer in scope: this one is left alone)
            self.assertEqual(self.state(b2), (0, 0, 0))
            self.assertIsNone(L.mkt_alloc(101))
            self.assertIsNone(L.mkt_alloc(ctypes.c_size_t(-1).value))
        finally:
            L.mkt_budget_delete(b2)
        big = L.mkt_alloc(50 << 20)  # (none in scope: any size)
        self.assertTrue(big)
        L.mkt_release(big)
        L.mkt_release(None)


if __name__ == "__main__":
    unittest.main()
