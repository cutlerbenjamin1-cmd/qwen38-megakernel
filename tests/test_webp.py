"""WebP pictures (server/mk_media.py: webp_size, webp_png, Vision.image) without a GPU or the vision library: the size from
the file's header, what is refused before ffmpeg starts (none there, over the pixel limit, a strip, an animation, cut off,
sizes that do not agree), ffmpeg's command line, the picture's bytes going by their content and not by the type the client
gives, and with the real ffmpeg, when one is installed, the pixels of two pictures and what damaged files do."""
import base64
import random
import shutil
import struct
import subprocess
import time
import types
import unittest
import zlib
from unittest import mock

from test_mk_server import _load_mk_server  # (tests/ is on sys.path)

RED_LOSSLESS = base64.b64decode("UklGRhwAAABXRUJQVlA4TA8AAAAvB8ABAAcQ9Y/+ByKi/wEA")  # (8 x 8, (254, 0, 0))
RED_LOSSY = base64.b64decode("UklGRjwAAABXRUJQVlA4IDAAAADQAQCdASoIAAgAAgA0JaACdLoB+AADsAD+8Oj3/yC5YXXI1/8gP+QH/ID/+PIAAAA=")


def chunk(kind, data):
    return kind + struct.pack("<I", len(data)) + data + b"\0" * (len(data) & 1)


def riff(*chunks):
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def vp8(w, h):
    return chunk(b"VP8 ", b"\0\0\0\x9d\x01\x2a" + struct.pack("<HH", w, h) + b"\0" * 6)


def vp8l(w, h):
    return chunk(b"VP8L", b"\x2f" + struct.pack("<I", (w - 1) | (h - 1) << 14) + b"\0" * 5)


def vp8x(w, h, flags=0):
    return chunk(b"VP8X", bytes([flags, 0, 0, 0]) + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little"))


class WebpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def refused(self, data, text, exe="ffmpeg"):
        """webp_png refuses data with a message holding text, and starts no process"""
        with mock.patch.object(self.mk.subprocess, "run", side_effect=AssertionError("ffmpeg was started")):
            with self.assertRaises(self.mk.BadRequest) as cm:
                self.mk.webp_png(data, exe)
        self.assertIn(text, str(cm.exception))

    def test_the_size_of_each_kind(self) -> None:
        size = self.mk.webp_size
        self.assertEqual((size(RED_LOSSLESS), size(RED_LOSSY)), ((8, 8), (8, 8)))
        for w, h in ((1, 1), (320, 200), (16383, 2), (5, 16383)):
            self.assertEqual((size(riff(vp8(w, h))), size(riff(vp8l(w, h)))), ((w, h), (w, h)))
            alpha = riff(vp8x(w, h, 0x10), chunk(b"ALPH", b"\0" * 7), vp8(w, h))
            self.assertEqual(size(riff(vp8x(w, h), chunk(b"ICCP", b"x" * 9), vp8l(w, h))), (w, h))
            self.assertEqual(size(alpha), (w, h))
        # (VP8's upper two bits of a side are a scale, not size)
        self.assertEqual(size(riff(vp8(0x4000 | 640, 0xc000 | 480))), (640, 480))

    def test_what_is_refused_before_ffmpeg(self) -> None:
        mk = self.mk
        for kind in (b"VP8X", b"VP8L", b"VP8 "):  # (a chunk header that is the file's last 8 bytes)
            self.refused(riff(kind + struct.pack("<I", 10)), "no picture in it")
        self.refused(RED_LOSSY, "WebP is not supported here (it needs ffmpeg on the server): send PNG or JPEG", exe=None)
        self.refused(riff(vp8l(16384, 16384)), "over the limit of 100000000 pixels (MK_IMAGE_MAX_PIXELS)")
        self.refused(riff(vp8x(1 << 24, 1 << 24), vp8l(8, 8)), "sizes do not agree")
        self.refused(riff(vp8x(8, 8), vp8l(16384, 16384)), "sizes do not agree")  # (a small canvas over a large picture)
        self.refused(riff(vp8(2010, 10)), "aspect ratio over the limit of 200")
        self.refused(riff(vp8(0, 10)), "sizes do not agree")
        self.refused(riff(vp8x(8, 8, 2), chunk(b"ANIM", b"\0" * 6)), "an animated WebP is not supported")
        self.refused(RED_LOSSLESS[:-1], "cut off")
        for data in (riff(), riff(vp8x(8, 8)), riff(chunk(b"VP8L", b"\0" * 10)), riff(chunk(b"VP8 ", b"\0" * 10)),
                     riff(chunk(b"JUNK", b"x" * 40)), b"RIFF\0\0\0\0WEBP"):
            self.refused(data, "no picture in it")
        with mock.patch.object(mk.mk_limits, "IMAGE_MAX_PIXELS", 63):
            self.refused(RED_LOSSY, "image of 8 x 8 pixels: over the limit of 63 pixels")
        t0 = time.monotonic()  # (16 MB of empty chunks: 2 million of them)
        self.refused(riff(chunk(b"JUNK", b"") * (2 << 20)), "no picture in it")
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_ffmpeg_gets_one_demuxer_one_decoder_and_pipes_only(self) -> None:
        mk = self.mk
        with mock.patch.object(mk.subprocess, "run", return_value=types.SimpleNamespace(returncode=0, stdout=b"PNG", stderr=b"")) as run:
            self.assertEqual(mk.webp_png(RED_LOSSY, "/opt/ffmpeg"), b"PNG")
        cmd, kw = run.call_args[0][0], run.call_args[1]
        self.assertEqual((cmd[0], kw["input"], kw["timeout"]), ("/opt/ffmpeg", RED_LOSSY, mk.WEBP_DECODE_S))
        at = cmd.index("-i")
        for opt, value in (("-protocol_whitelist", "pipe"), ("-format_whitelist", "webp_pipe"), ("-codec_whitelist", "webp"),
                           ("-f", "webp_pipe"), ("-threads", "4"), ("-max_pixels", str(100_000_000 + (1 << 23)))):
            self.assertEqual(cmd[cmd.index(opt) + 1], value)
            self.assertLess(cmd.index(opt), at)  # (input options)
        self.assertEqual((cmd[at + 1], cmd[-1]), ("pipe:0", "pipe:1"))

    def test_an_ffmpeg_that_fails_is_a_400(self) -> None:
        mk = self.mk
        bad = types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"first\nInvalid data found when processing input\n")
        for effect, text in ((lambda *a, **k: bad, "cannot decode the WebP picture (Invalid data found when processing input)"),
                             (FileNotFoundError(2, "No such file or directory", "/home/me/ffmpeg"), "cannot run ffmpeg for the WebP picture (No such"),
                             (subprocess.TimeoutExpired("ffmpeg", 60), "took over 60 s")):
            with mock.patch.object(mk.subprocess, "run", side_effect=effect), self.assertRaises(mk.BadRequest) as cm:
                mk.webp_png(RED_LOSSY, "/home/me/ffmpeg")
            self.assertIn(text, str(cm.exception))
            self.assertNotIn("/home/me", str(cm.exception))

    def test_a_picture_goes_by_its_bytes(self) -> None:
        # (a data: URL's type is the client's word: a WebP called PNG is decoded as WebP, a PNG called WebP as PNG)
        mk = self.mk
        got = []

        class Lib:
            def mkv_image_load(self, ctx, data, n):
                got.append(data)
                return 1

            def mkv_image_grid(self, h, nx, ny):
                return 9
        v = object.__new__(mk.Vision)
        v.L, v.ctx, v.cache, v.webp_exe = Lib(), 1, {}, "ffmpeg"
        png = b"\x89PNG\r\n\x1a\n" + b"x" * 20
        with mock.patch.object(mk, "webp_png", return_value=b"DECODED") as webp:
            for data, kind in ((RED_LOSSY, "png"), (RED_LOSSY, "webp"), (png, "webp")):
                url = f"data:image/{kind};base64," + base64.b64encode(data).decode()
                self.assertEqual(v.image(mk.image_bytes(url)).n, 9)
        webp.assert_called_once_with(RED_LOSSY, "ffmpeg")  # (the second time: from the cache, by the file's own bytes)
        self.assertEqual(got, [b"DECODED", png])

    @unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg on PATH")
    def test_the_real_ffmpeg(self) -> None:
        exe = shutil.which("ffmpeg")
        for data, want in ((RED_LOSSLESS, (254, 0, 0, 255)), (RED_LOSSY, (254, 0, 1, 255))):
            png = self.mk.webp_png(data, exe)
            self.assertEqual(struct.unpack(">II", png[16:24]) + tuple(png[24:26]), (8, 8, 8, 6))  # (8-bit RGBA)
            at = png.index(b"IDAT")
            raw = zlib.decompress(png[at + 4:at + 4 + struct.unpack(">I", png[at - 4:at])[0]])
            self.assertEqual(tuple(raw[1:5]), want)
        # damaged files: decoded, or a 400
        rnd = random.Random(3)
        for i in range(40):
            data = bytearray(rnd.choice((RED_LOSSLESS, RED_LOSSY)))
            for _ in range(1 + rnd.randrange(3)):
                data[rnd.randrange(12, len(data))] = rnd.randrange(256)
            try:
                self.assertTrue(self.mk.webp_png(bytes(data), exe).startswith(b"\x89PNG"))
            except self.mk.BadRequest:
                pass


if __name__ == "__main__":
    unittest.main()
