"""Tests of server/mk_server.py's video input without a GPU: content parts, Qwen3-VL's frame layout and timestamps,
the PPM frame stream, the ffmpeg decoder (a fake process; the real ffmpeg when one is installed), the frame budget,
caching / pinning of a video's frame pairs, and requests end to end over a scripted engine and a fake vision library."""
import argparse
import base64
import contextlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from test_mk_server import _FakeVisionLib, _HttpCase, _load_mk_server, _ScriptEngine  # (tests/ is on sys.path)


def _ppm(w, h, fill=0):
    return b"P6\n%d %d\n255\n" % (w, h) + bytes([fill]) * (w * h * 3)


def _hf_times(n, fps, merge=2):
    """Hugging Face's Qwen3VLProcessor._calculate_timestamps for frames 0 .. n - 1 at fps (its frame indices padded with
    the last to a multiple of the temporal patch, each pair's time the mean of its two frames')"""
    idx = list(range(n))
    idx += [idx[-1]] * (-len(idx) % merge)
    ts = [i / fps for i in idx]
    return [(ts[i] + ts[i + merge - 1]) / 2 for i in range(0, len(ts), merge)]


class VideoLayoutTests(unittest.TestCase):
    """video_parts / video_timestamp: Qwen3-VL's layout (Hugging Face's Qwen3VLProcessor; llama.cpp's mtmd since #31619)"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _layout(self, n, fps=2.0, sizes=None):
        frames = [((sizes or {}).get(i, (64, 48)) + (i,)) for i in range(n)]
        out = []
        for kind, x in self.mk.video_parts(iter(frames), fps):
            out.append(x if kind == "text" else tuple(f[2] for f in x if f is not None))
        return out

    def test_frame_pairs_each_after_its_time(self) -> None:
        self.assertEqual(self._layout(1), ["<0.0 seconds>", (0,)])
        self.assertEqual(self._layout(2), ["<0.2 seconds>", (0, 1)])  # (0.25: Python's and printf's %.1f, half to even)
        self.assertEqual(self._layout(5), ["<0.2 seconds>", (0, 1), "<1.2 seconds>", (2, 3), "<2.0 seconds>", (4,)])
        self.assertEqual(self._layout(4, fps=4.0), ["<0.1 seconds>", (0, 1), "<0.6 seconds>", (2, 3)])
        self.assertEqual(self._layout(3, fps=0.1), ["<5.0 seconds>", (0, 1), "<20.0 seconds>", (2,)])
        self.assertNotIn("Video:", self._layout(7))

    def test_the_times_are_hugging_faces(self) -> None:
        for fps in (0.5, 1.0, 2.0, 3.0, 4.0, 7.5, 30.0):
            for n in range(1, 41):
                texts = [x for x in self._layout(n, fps) if isinstance(x, str)]
                self.assertEqual(texts, [f"<{t:.1f} seconds>" for t in _hf_times(n, fps)], (fps, n))

    def test_frames_of_different_sizes_do_not_merge(self) -> None:
        self.assertEqual(self._layout(5, sizes={2: (32, 32)}),
                         ["<0.2 seconds>", (0, 1), "<1.0 seconds>", (2,), "<1.8 seconds>", (3, 4)])


class VideoPartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def test_input_video_and_video_url_parts(self) -> None:
        mk, b64 = self.mk, base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode()
        for part in ({"type": "input_video", "input_video": {"data": b64}},
                     {"type": "input_video", "input_video": {"url": "data:video/mp4;base64," + b64}},
                     {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b64}}):
            media = []
            msgs = mk.normalize_messages([{"role": "user", "content": [{"type": "text", "text": "what?"}, part]}], media)
            self.assertEqual(msgs[0]["content"], "what?" + mk.MEDIA_MARKER)
            self.assertIsInstance(media[0], mk.VideoBytes)
            self.assertEqual(bytes(media[0])[4:8], b"ftyp")

    def test_bad_video_parts_are_400(self) -> None:
        mk = self.mk
        for part, msg in (({"type": "input_video", "input_video": {"url": "https://example.com/a.mp4"}}, "https://"),
                          ({"type": "video_url", "video_url": {"url": "file:///etc/passwd"}}, "file://"),
                          ({"type": "input_video", "input_video": {}}, "expected base64"),
                          ({"type": "video_url", "video_url": {"url": "data:video/mp4,AAAA"}}, "base64 data: URL")):
            with self.assertRaises(mk.BadRequest) as cm:
                mk.normalize_messages([{"role": "user", "content": [part]}], [])
            self.assertIn(msg, str(cm.exception))
        with self.assertRaises(mk.BadRequest) as cm:  # (a server without --mmproj)
            mk.normalize_messages([{"role": "user", "content": [{"type": "input_video", "input_video": {"data": "AAAA"}}]}])
        self.assertIn("video input is not supported", str(cm.exception))


class _FakeProc:
    """subprocess.Popen of a fake ffmpeg: stdout / stderr from bytes"""

    def __init__(self, out, err=b"", code=0):
        self.stdout, self.stderr, self.returncode, self.killed = io.BufferedReader(io.BytesIO(out)), io.BytesIO(err), code, False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return self.returncode


class _HangingProc(_FakeProc):
    """a fake ffmpeg that writes one frame, then nothing until it is killed (its stdout ends then)"""

    def __init__(self):
        r, self.w = os.pipe()
        os.write(self.w, _ppm(2, 2))
        super().__init__(b"", code=None)
        self.stdout = os.fdopen(r, "rb")

    def kill(self):
        self.killed, self.returncode = True, -9
        if self.w is not None:
            os.close(self.w)
            self.w = None


class VideoDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def test_ppm_stream(self) -> None:
        mk = self.mk
        f = io.BytesIO(_ppm(4, 2, 7) + b"P6\n# comment\n3 1\n255\n" + bytes(range(9)))
        self.assertEqual(mk.read_ppm(f), (4, 2, bytes([7]) * 24))
        self.assertEqual(mk.read_ppm(f), (3, 1, bytes(range(9))))
        self.assertIsNone(mk.read_ppm(f))
        for bad in (b"P5\n1 1\n255\n\x00", b"P6\n2 2\n65535\n" + bytes(24), _ppm(2, 2)[:-1]):
            with self.assertRaises(ValueError):
                mk.read_ppm(io.BytesIO(bad))

    def _frames(self, proc, max_frames=10):
        dec = self.mk.VideoDecoder("ffmpeg")
        with mock.patch.object(self.mk.subprocess, "Popen", return_value=proc) as popen:
            out = list(dec.frames(b"video", 4.0, max_frames))
        return out, popen.call_args[0][0]

    def test_a_decode_that_fails_after_some_frames_is_on_the_console(self) -> None:
        for proc, want in ((_FakeProc(_ppm(2, 2) * 3, b"x\ninput: Invalid data found\n", 69), 1),
                           (_FakeProc(_ppm(2, 2) * 3, b"noise\n", 0), 0)):
            with mock.patch.object(self.mk, "log") as log:
                out, _ = self._frames(proc)
            self.assertEqual((len(out), log.call_count), (3, want))
        with mock.patch.object(self.mk, "log") as log:
            self._frames(_FakeProc(_ppm(2, 2), b"input: Invalid data found\n", 69))
        self.assertEqual(log.call_args[0][0], "warning: ffmpeg failed on a request's video after 1 frame (exit 69: input: Invalid "
                                              "data found): the prompt has those frames only")
        # one the server ended itself (it lingers after its output's end) says nothing about the video
        proc = _FakeProc(_ppm(2, 2))
        proc.returncode, proc.wait = None, mock.Mock(side_effect=[self.mk.subprocess.TimeoutExpired("ffmpeg", 5), None])
        proc.kill = lambda: setattr(proc, "returncode", -9)
        with mock.patch.object(self.mk, "log") as log:
            self.assertEqual((len(self._frames(proc)[0]), log.call_count, proc.returncode), (1, 0, -9))

    def test_frames_through_ffmpegs_fps_filter_as_a_ppm_stream(self) -> None:
        out, cmd = self._frames(_FakeProc(_ppm(4, 2, 1) + _ppm(4, 2, 2)))
        self.assertEqual([(w, h, d[0]) for w, h, d in out], [(4, 2, 1), (4, 2, 2)])
        self.assertEqual(cmd[cmd.index("-vf") + 1], "fps=4.000000")  # (llama.cpp's filter)
        self.assertIn("ppm", cmd)
        self.assertEqual(cmd[cmd.index("-protocol_whitelist") + 1], "file")  # (no URLs from inside a "video")
        self.assertLess(cmd.index("-protocol_whitelist"), cmd.index("-i"))
        # the demuxers: media containers only, no manifest / playlist / concat list / image sequence / filter graph
        # (they open other files and URLs)
        formats = cmd[cmd.index("-format_whitelist") + 1]
        self.assertEqual(formats, "mov,mp4,matroska,webm,avi,mpegts,mpeg,ogg,flv,gif")
        for name in ("hls", "applehttp", "dash", "concat", "image2", "lavfi", "sdp", "rtsp", "rtp", "sap", "ffmetadata"):
            self.assertNotIn(name, formats.split(","))
        self.assertLess(cmd.index("-format_whitelist"), cmd.index("-i"))
        # the decoders: what clients send (AV1 by the software decoders ffmpeg builds pick for it, not the native av1,
        # which decodes only with a hardware accelerator), an input option
        self.assertEqual(cmd[cmd.index("-codec_whitelist") + 1], "h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,"
                                                                 "mpeg2video,mjpeg,gif,theora")
        self.assertNotIn("av1", self.mk.VideoDecoder.CODECS.split(","))
        self.assertLess(cmd.index("-codec_whitelist"), cmd.index("-i"))
        # (the decoder's threads: one a core, each with a frame of its own, without the option)
        self.assertEqual((cmd[cmd.index("-threads") + 1], cmd.index("-threads") < cmd.index("-i")), ("4", True))
        dec = self.mk.VideoDecoder("ffmpeg", "h264,prores")  # (--video-codecs: the list replaced)
        with mock.patch.object(self.mk.subprocess, "Popen", return_value=_FakeProc(_ppm(4, 2))) as popen:
            list(dec.frames(b"video", 4.0, 10))
        cmd = popen.call_args[0][0]
        self.assertEqual(cmd[cmd.index("-codec_whitelist") + 1], "h264,prores")

    def test_a_decoder_off_the_list_is_a_400_naming_it(self) -> None:
        # (ffmpeg 6.1's stderr for an FFV1 + AAC Matroska clip under the default list: the probing refuses both
        # decoders, then opening the video's fails; exit code 234)
        wl = b"'h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,mpeg2video,mjpeg,gif,theora'"
        err61 = (b"[ffv1 @ 0x5e0a2dc82ac0] Codec (ffv1) not on whitelist " + wl + b"\n"
                 b"[aac @ 0x5e0a2dc833c0] Codec (aac) not on whitelist " + wl + b"\n    Last message repeated 1 times\n"
                 b"[ffv1 @ 0x5e0a2dca3c00] Codec (ffv1) not on whitelist " + wl + b"\n"
                 b"[vist#0:0/ffv1 @ 0x5e0a2dc9dcc0] Error while opening decoder: Invalid argument\n"
                 b"[vost#0:0/ppm @ 0x5e0a2dca16c0] Error initializing a simple filtergraph\n"
                 b"Error opening output file pipe:1.\nError opening output files: Invalid argument\n")
        # (ffmpeg 7.1's (imageio-ffmpeg on Windows, no libdav1d) for AV1 under a list of the native av1 only)
        err71 = (b"[libaom-av1 @ 00000000028f7400] Codec (libaom-av1) not on whitelist 'h264,av1'\r\n"
                 b"[vist#0:0/av1 @ 00000000028e6040] [dec:libaom-av1 @ 00000000028e9c40] Error while opening decoder: "
                 b"Invalid argument\r\nError opening output file pipe:1.\r\nError opening output files: Invalid argument\r\n")
        for err, dec, want in ((err61, self.mk.VideoDecoder("ffmpeg"),
                                "video: the ffv1 decoder is not on the server's list (--video-codecs: h264, hevc, vp8, "
                                "vp9, libdav1d, libaom-av1, mpeg4, mpeg1video, mpeg2video, mjpeg, gif, theora)"),
                               (err71, self.mk.VideoDecoder("ffmpeg", "h264,av1"),
                                "video: the libaom-av1 decoder is not on the server's list (--video-codecs: h264, av1)")):
            with mock.patch.object(self.mk.subprocess, "Popen", return_value=_FakeProc(b"", err, 234)), \
                    self.assertRaises(self.mk.BadRequest) as cm:
                list(dec.frames(b"video", 4.0, 10))
            self.assertEqual(str(cm.exception), want)
        # an audio decoder the probing refused does not matter: the frames are decoded (H.264 + AAC), and a clip that
        # gives none for another reason is not blamed on it
        aac = b"[aac @ 0x62328f4e97c0] Codec (aac) not on whitelist " + wl + b"\n    Last message repeated 1 times\n"
        out, _ = self._frames(_FakeProc(_ppm(4, 2) * 2, aac))
        self.assertEqual(len(out), 2)
        with self.assertRaises(self.mk.BadRequest) as cm:
            self._frames(_FakeProc(b"", aac + b"[h264 @ 0x1] no frame!\n", 1))
        self.assertEqual(str(cm.exception), "video: no frames decoded ([h264 @ 0x1] no frame!)")

    def test_the_decoder_list_option(self) -> None:
        vc = self.mk.video_codecs
        self.assertEqual(vc(self.mk.VideoDecoder.CODECS), self.mk.VideoDecoder.CODECS)
        self.assertEqual(vc(" h264, prores ,,libaom-av1 "), "h264,prores,libaom-av1")
        for bad, msg in (("", "expected ffmpeg decoder names"), (" , ", "expected ffmpeg decoder names"),
                         ("h264,H265", "not an ffmpeg decoder name: 'H265'"), ("h264 hevc", "'h264 hevc'"),
                         ("h264;rm -rf", "'h264;rm -rf'"), ("*", "'*'")):
            with self.assertRaises(ValueError) as cm:
                vc(bad)
            self.assertIn(msg, str(cm.exception), bad)

    def test_a_container_off_the_whitelist_is_a_400_naming_it(self) -> None:
        # (ffmpeg 6.1's stderr for a concat list under -format_whitelist; exit code 234)
        err = (b"[concat @ 0x56244f5c2000] Format not on whitelist 'mov,mp4,matroska,webm,avi,mpegts,mpeg,ogg,flv,gif'\n"
               b"[in#0 @ 0x56244f5c1f00] Error opening input: Invalid argument\nError opening input file input.\n")
        with self.assertRaises(self.mk.BadRequest) as cm:
            self._frames(_FakeProc(b"", err, 234))
        self.assertEqual(str(cm.exception), "video: concat input is refused (the containers read: mov, mp4, matroska, "
                                            "webm, avi, mpegts, mpeg, ogg, flv, gif)")

    def test_too_many_frames_no_frames_and_bad_streams_are_400(self) -> None:
        mk = self.mk
        with self.assertRaises(mk.BadRequest) as cm:
            self._frames(_FakeProc(_ppm(2, 2) * 3), max_frames=2)
        self.assertIn("more than 2 frames", str(cm.exception))
        with self.assertRaises(mk.BadRequest) as cm:
            self._frames(_FakeProc(b"", b"[in] moov atom not found\ninput: Invalid data\n", 1))
        self.assertIn("no frames decoded (input: Invalid data)", str(cm.exception))
        with self.assertRaises(mk.BadRequest) as cm:
            self._frames(_FakeProc(b"garbage!"))
        self.assertIn("bad frame stream", str(cm.exception))

    def test_a_decode_over_the_time_limit_is_killed_and_a_400(self) -> None:
        mk, proc, out, cmds = self.mk, _HangingProc(), {}, []

        def run():
            try:
                with mock.patch.object(mk.subprocess, "Popen", side_effect=lambda cmd, **kw: cmds.append(cmd) or proc):
                    out["frames"] = list(mk.VideoDecoder("ffmpeg").frames(b"video", 4.0, 10, timeout=0.2))
            except mk.BadRequest as e:
                out["error"] = str(e)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(10)
        if th.is_alive():
            proc.kill()  # (lets it end)
            self.fail("the decode's time limit did not stop ffmpeg")
        self.assertEqual((out, proc.killed), ({"error": "video: decoding took over 0.2 s"}, True))
        self.assertFalse(os.path.exists(os.path.dirname(cmds[0][cmds[0].index("-i") + 1])))  # (the clip's copy is gone)

    def test_a_decode_that_ends_as_its_time_limit_fires_is_no_timeout(self) -> None:
        class FiresAtOnce:  # (the timer fires as ffmpeg ends: its kill finds the process gone, whose exit code stays 0)
            def __init__(self, interval, fn):
                self.fn = fn

            def start(self):
                self.fn()

            def cancel(self):
                pass
        proc = _FakeProc(_ppm(4, 2, 1) + _ppm(4, 2, 2))
        with mock.patch("threading.Timer", FiresAtOnce):
            out, _ = self._frames(proc)
        self.assertEqual(([(w, h, d[0]) for w, h, d in out], proc.killed), ([(4, 2, 1), (4, 2, 2)], True))

    def test_ffmpegs_errors_name_no_server_path(self) -> None:
        mk = self.mk

        def popen(cmd, **kw):  # (ffmpeg <= 6.0 ends a failed open with the input's path)
            return _FakeProc(b"", (cmd[cmd.index("-i") + 1] + ": Invalid data found when processing input\n").encode(), 1)
        with mock.patch.object(mk.subprocess, "Popen", side_effect=popen), self.assertRaises(mk.BadRequest) as cm:
            list(mk.VideoDecoder("ffmpeg").frames(b"video", 4.0, 10))
        self.assertEqual(str(cm.exception), "video: no frames decoded (input: Invalid data found when processing input)")
        exe = os.path.join("/home", "someone", "bin", "ffmpeg")
        denied = PermissionError(13, "Permission denied", exe)
        with mock.patch.object(mk.subprocess, "Popen", side_effect=denied), self.assertRaises(mk.BadRequest) as cm:
            list(mk.VideoDecoder(exe).frames(b"video", 4.0, 10))
        self.assertEqual(str(cm.exception), "video: cannot run ffmpeg (Permission denied)")

    def test_ffmpeg_discovery(self) -> None:
        mk = self.mk
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
            open(exe, "wb").close()
            self.assertEqual(mk.find_ffmpeg(exe), exe)
            self.assertEqual(mk.find_ffmpeg(d), exe)  # (a directory)
            with mock.patch.dict(os.environ, {"MK_FFMPEG": d}):
                self.assertEqual(mk.find_ffmpeg(), exe)
            self.assertIsNone(mk.find_ffmpeg(os.path.join(d, "missing")))
        with mock.patch.dict(os.environ, {"MK_FFMPEG": "", "PATH": ""}), mock.patch.dict("sys.modules", {"imageio_ffmpeg": None}):
            self.assertIsNone(mk.find_ffmpeg())  # (nothing installed: video input off)

    def test_ffmpeg_on_path_only_from_absolute_directories(self) -> None:
        # a planted ffmpeg.bat (then an ffmpeg.exe / ffmpeg too) in the directory the server starts from, empty / "." /
        # relative PATH entries naming it, and ffmpeg.bat / .cmd in a PATH directory before the real one: only the real
        # one is taken
        mk, name = self.mk, "ffmpeg.exe" if os.name == "nt" else "ffmpeg"

        def plant(d, f):
            Path(d, f).write_text("@echo planted\n")
            os.chmod(os.path.join(d, f), 0o755)
        with tempfile.TemporaryDirectory() as top:
            cwd, bats, real = (os.path.join(top, n) for n in ("cwd", "bats", "bin"))
            for d in (cwd, bats, real):
                os.makedirs(d)
            for d, f in ((bats, "ffmpeg.bat"), (bats, "ffmpeg.cmd"), (real, name)):
                plant(d, f)
            old = os.getcwd()
            os.chdir(cwd)
            try:
                with mock.patch.dict(os.environ, {"MK_FFMPEG": ""}), mock.patch.dict("sys.modules", {"imageio_ffmpeg": None}):
                    os.environ.pop("NoDefaultCurrentDirectoryInExePath", None)  # (unset, as on a default Windows)
                    for f in ("ffmpeg.bat", name):
                        plant(cwd, f)
                        os.environ["PATH"] = os.pathsep.join(["", ".", os.path.join("..", "cwd"), bats, real])
                        self.assertEqual(mk.find_ffmpeg(), os.path.join(real, name))
                    os.environ["PATH"] = os.pathsep.join(["", ".", os.path.join("..", "cwd"), bats])
                    self.assertIsNone(mk.find_ffmpeg())
            finally:
                os.chdir(old)

    @unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg on PATH")
    def test_a_real_clip(self) -> None:
        mk = self.mk

        def clip(codec):
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "c.mkv")
                subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=2",
                                "-c:v", codec, p], check=True, timeout=60)
                return open(p, "rb").read()
        dec = mk.VideoDecoder(shutil.which("ffmpeg"))
        self.assertIn("ffmpeg", dec.check())
        frames = list(dec.frames(clip("mpeg4"), 4.0, 100))
        self.assertEqual([(w, h, len(b)) for w, h, b in frames], [(64, 48, 64 * 48 * 3)] * 8)
        with self.assertRaises(mk.BadRequest):
            list(dec.frames(b"not a video at all", 4.0, 100))
        # FFV1 (a lossless archival codec: no client sends it) is off the list, and decodes once it is on it
        ffv1 = clip("ffv1")
        with self.assertRaises(mk.BadRequest) as cm:
            list(dec.frames(ffv1, 4.0, 100))
        self.assertTrue(str(cm.exception).startswith("video: the ffv1 decoder is not on the server's list (--video-codecs: "
                                                     "h264, hevc, "), str(cm.exception))
        self.assertEqual(len(list(mk.VideoDecoder(dec.exe, dec.CODECS + ",ffv1").frames(ffv1, 4.0, 100))), 8)

    @unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg on PATH")
    def test_the_listed_decoders_decode_the_rest_are_refused(self) -> None:
        # a clip of each codec on the list that this ffmpeg can encode, some with audio (the probing's refusal of the
        # audio decoder does not matter), and codecs off it; AV1 decodes with whichever decoder the build picks
        mk, ff = self.mk, shutil.which("ffmpeg")
        dec = mk.VideoDecoder(ff)
        listed = [("h264", "mp4", ("-c:v", "libx264", "-pix_fmt", "yuv420p")),
                  ("hevc", "mp4", ("-c:v", "libx265", "-pix_fmt", "yuv420p", "-x265-params", "log-level=error")),
                  ("vp8", "webm", ("-c:v", "libvpx")), ("vp9", "webm", ("-c:v", "libvpx-vp9")),
                  ("av1", "webm", ("-c:v", "libaom-av1", "-cpu-used", "8", "-pix_fmt", "yuv420p")),
                  ("av1", "mkv", ("-c:v", "libsvtav1", "-pix_fmt", "yuv420p")),
                  ("mpeg4", "avi", ("-c:v", "mpeg4")), ("mpeg1video", "mpg", ("-c:v", "mpeg1video", "-r", "25")),
                  ("mpeg2video", "ts", ("-c:v", "mpeg2video", "-r", "25")), ("mjpeg", "avi", ("-c:v", "mjpeg")),
                  ("gif", "gif", ("-c:v", "gif")), ("theora", "ogv", ("-c:v", "libtheora")),
                  ("mpeg4 + aac", "mp4", ("-c:v", "mpeg4", "-c:a", "aac")),
                  ("mpeg2video + mp2", "ts", ("-c:v", "mpeg2video", "-r", "25", "-c:a", "mp2"))]
        refused = [("ffv1", "mkv", ("-c:v", "ffv1")), ("png", "mov", ("-c:v", "png")), ("flv", "flv", ("-c:v", "flv")),
                   ("rawvideo", "avi", ("-c:v", "rawvideo", "-pix_fmt", "yuv420p"))]
        made = []
        with tempfile.TemporaryDirectory() as d:
            for i, (name, ext, args) in enumerate(listed + refused):
                p = os.path.join(d, f"{i}.{ext}")
                audio = ("-f", "lavfi", "-i", "sine=frequency=440:duration=1") if "-c:a" in args else ()
                r = subprocess.run([ff, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=4:duration=1",
                                    *audio, *args, p], capture_output=True, timeout=120)
                if r.returncode != 0:  # (this ffmpeg has no encoder for it)
                    continue
                made.append(name)
                data = open(p, "rb").read()
                if (name, ext, args) in listed:
                    frames = list(dec.frames(data, 4.0, 100))
                    self.assertEqual({(w, h) for w, h, _ in frames}, {(64, 48)}, name)
                    self.assertGreaterEqual(len(frames), 2, name)
                else:
                    with self.assertRaises(mk.BadRequest, msg=name) as cm:
                        list(dec.frames(data, 4.0, 100))
                    self.assertIn(f"video: the {name} decoder is not on the server's list", str(cm.exception))
        # (ffmpeg's own encoders: in every build)
        self.assertLessEqual({"mpeg4", "mpeg1video", "mpeg2video", "mjpeg", "gif", "mpeg4 + aac", "mpeg2video + mp2",
                              "ffv1", "png", "flv", "rawvideo"}, set(made))

    @unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg on PATH")
    def test_manifests_and_playlists_are_refused_media_containers_decode(self) -> None:
        mk, ff, hits = self.mk, shutil.which("ffmpeg"), []

        class Listener(http.server.BaseHTTPRequestHandler):  # (records what ffmpeg asks for)
            def do_GET(self):
                hits.append(self.path)
                self.send_error(404)

            def log_message(self, *a):
                pass
        lis = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Listener)
        threading.Thread(target=lis.serve_forever, daemon=True).start()
        self.addCleanup(lis.server_close)
        self.addCleanup(lis.shutdown)
        dec = mk.VideoDecoder(ff)
        with tempfile.TemporaryDirectory() as d:
            def clip(name, *args):  # (1 s; None: this ffmpeg has no encoder for it)
                p = os.path.join(d, name)
                src = f"testsrc=size=64x48:rate={25 if name.endswith('.mpg') else 4}:duration=1"  # (MPEG-1: no 4 fps)
                r = subprocess.run([ff, "-loglevel", "error", "-f", "lavfi", "-i", src, *args, p], capture_output=True,
                                   timeout=60)
                return open(p, "rb").read() if r.returncode == 0 else None

            def mpd(base):  # (a DASH manifest of one representation: the whole file at BaseURL)
                return ('<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" '
                        'mediaPresentationDuration="PT1S" minBufferTime="PT1S" '
                        'profiles="urn:mpeg:dash:profile:isoff-on-demand:2011"><Period>'
                        '<AdaptationSet mimeType="video/mp4"><Representation id="1" bandwidth="100000" width="64" '
                        f'height="48" codecs="mp4v.20.9"><BaseURL>{base}</BaseURL></Representation></AdaptationSet>'
                        '</Period></MPD>').encode()
            self.assertIsNotNone(clip("local.mp4", "-c:v", "mpeg4"))
            local = Path(d, "local.mp4").as_uri()
            url = f"http://127.0.0.1:{lis.server_address[1]}/probe.mp4"
            hls = f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{url}\n#EXT-X-ENDLIST\n".encode()
            for name, data in (("dash, a local file", mpd(local)), ("dash, a URL", mpd(url)), ("hls", hls),
                               ("concat", f"ffconcat version 1.0\nfile '{local}'\n".encode())):
                with self.assertRaises(mk.BadRequest, msg=name) as cm:
                    list(dec.frames(data, 4.0, 100))
                if name.startswith("dash"):
                    self.assertIn("video: dash input is refused (the containers read: mov, mp4, ", str(cm.exception))
            self.assertEqual(hits, [])  # (no request reached the listener)
            # the containers read, each with a codec on the decoder list (webm, ogg and flv need libvpx / libtheora /
            # libx264 in this ffmpeg)
            codecs = {"mp4": "mpeg4", "mov": "mpeg4", "mkv": "mpeg4", "webm": "libvpx", "avi": "mjpeg",
                      "ts": "mpeg2video", "mpg": "mpeg1video", "ogv": "libtheora", "flv": "libx264", "gif": "gif"}
            made, decoded = set(), set()
            for ext, codec in codecs.items():
                data = clip("c." + ext, "-c:v", codec)
                if data is not None:
                    made.add(ext)
                    frames = list(dec.frames(data, 4.0, 100))
                    self.assertEqual({(w, h) for w, h, _ in frames}, {(64, 48)}, ext)
                    self.assertIn(len(frames), (4, 5), ext)
                    decoded.add(ext)
            self.assertEqual(decoded, made)
            self.assertLessEqual({"mp4", "mov", "mkv", "avi", "ts", "mpg", "gif"}, decoded)


class MediaOptionTests(unittest.TestCase):
    """--video-codecs / MK_VIDEO_CODECS and the media caches' budgets at startup: checked before the port opens; an
    option wins over its variable"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _main(self, *argv, env="", **envs):
        """mk.main() up to the point where it opens the port, MK_VIDEO_CODECS=env and the other variables envs:
        (exit code, or None if it got there; stderr; the decoder list it took; the options it parsed)"""
        class Reached(Exception):
            pass
        err, took, parse, parsed, parse_args = io.StringIO(), [], self.mk.video_codecs, [], argparse.ArgumentParser.parse_args
        envs = {"MK_VIDEO_CODECS": env, "MK_IMAGE_CACHE_MB": "", "MK_VIDEO_CACHE_MB": "", **envs}
        with mock.patch.object(sys, "argv", ["mk_server.py", "-m", "test.gguf", *argv]), \
                mock.patch.object(self.mk, "HTTPServer", side_effect=Reached), \
                mock.patch.object(self.mk, "video_codecs", lambda s: took.append(parse(s)) or took[-1]), \
                mock.patch.object(argparse.ArgumentParser, "parse_args",
                                  lambda ap, *a, **k: parsed.append(parse_args(ap, *a, **k)) or parsed[-1]), \
                mock.patch.dict(os.environ, envs), contextlib.redirect_stderr(err):
            try:
                self.mk.main()
            except SystemExit as e:
                return e.code, err.getvalue(), took, parsed[-1] if parsed else None
            except Reached:
                return None, err.getvalue(), took, parsed[-1]
        self.fail("main() returned")

    def test_the_cache_budgets(self) -> None:
        mb = (lambda a: (a.image_cache_mb, a.video_cache_mb))
        code, err, _, args = self._main()
        self.assertEqual((code, mb(args)), (None, (2048, 5120)), err)
        code, err, _, args = self._main(MK_IMAGE_CACHE_MB="512", MK_VIDEO_CACHE_MB="0")
        self.assertEqual((code, mb(args)), (None, (512, 0)), err)
        code, err, _, args = self._main("--image-cache-mb", "64", "--video-cache-mb", "8192", MK_IMAGE_CACHE_MB="512")
        self.assertEqual((code, mb(args)), (None, (64, 8192)), err)
        for argv in (("--image-cache-mb", "-1"), ("--video-cache-mb", "-5")):
            code, err, _, _ = self._main(*argv)
            self.assertEqual(code, 2, argv)
            self.assertIn(f"{argv[0]}: expected a number >= 0", err)
        code, err, _, _ = self._main(MK_VIDEO_CACHE_MB="4 GB")
        self.assertIn("MK_VIDEO_CACHE_MB: expected an integer >= 0", str(code))

    def test_the_list_is_replaced_by_the_option_or_the_variable(self) -> None:
        default = self.mk.VideoDecoder.CODECS
        code, err, took, args = self._main("--mmproj", "mm.gguf")
        self.assertEqual((code, took, args.video_codecs), (None, [default], default), err)
        self.assertNotIn("video decoders:", err)
        code, err, took, args = self._main("--mmproj", "mm.gguf", "--video-codecs", f"{default}, prores")
        self.assertEqual((code, took, args.video_codecs), (None, [default + ",prores"], default + ",prores"), err)
        self.assertIn(f"video decoders: {default.replace(',', ', ')}, prores (--video-codecs, instead of the default list)",
                      err)
        self.assertEqual(self._main(env="h264,vp9")[:3:2], (None, ["h264,vp9"]))
        self.assertEqual(self._main("--video-codecs", "hevc", env="h264,vp9")[:3:2], (None, ["hevc"]))
        for argv, env in ((("--video-codecs", "H264"), ""), ((), "h264;vp9"), (("--video-codecs", ","), "")):
            code, err, _, _ = self._main(*argv, env=env)
            self.assertEqual(code, 2, (argv, env))
            self.assertIn("--video-codecs (MK_VIDEO_CODECS): ", err)


class MediaCacheBudgetTests(unittest.TestCase):
    """--image-cache-mb / --video-cache-mb: past its budget a cache frees its least recently used entries that no request
    holds, as past its count; an entry counts its rows once encoded, else its resized frames (Image.held), and the
    entries requests hold count too but stay"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _vision(self, lib, backend="vit_cpu", cache=8, cache_kib=0, videos=2, video_kib=0):
        v = object.__new__(self.mk.Vision)
        v.L, v.ctx, v.cache, v.cache_max, v.n_embd, v.backend = lib, 1, {}, cache, 1024, backend
        v.frames_ok, v.videos, v.video_cache_max = True, {}, videos
        v.cache_bytes, v.video_cache_bytes = cache_kib << 10, video_kib << 10
        return v

    def _use(self, v, data, encode=True):  # (a request of one image)
        im = v.image(data)
        if encode:
            im.rows()
        v.release([im])
        return im

    def test_images_past_the_budget(self) -> None:
        # (the fake library's images: 4 tokens; rows of 1024 floats: 16 KiB encoded, 12 KiB of resized pixels before)
        lib = _FakeVisionLib()
        v = self._vision(lib, cache_kib=40)
        a = self._use(v, b"a")
        self.assertEqual(a.held(), 4 * 1024 * 4)
        self._use(v, b"b")
        self.assertEqual((len(v.cache), lib.freed), (2, []))  # (32 KiB)
        self._use(v, b"c")
        self.assertEqual((sorted(lib.live.values()), lib.freed), ([b"b", b"c"], [b"a"]))  # (48 KiB: the oldest freed)
        self._use(v, b"b")  # (b used again: now c is the oldest)
        self._use(v, b"d")
        self.assertEqual((sorted(lib.live.values()), lib.freed), ([b"b", b"d"], [b"a", b"c"]))
        # not encoded (a prompt whose image was already in the cached prefix): its resized pixels, 3 bytes a pixel
        lib = _FakeVisionLib()
        v = self._vision(lib, cache_kib=40)
        for d in (b"a", b"b", b"c"):
            self.assertEqual(self._use(v, d, encode=False).held(), 4 * 32 * 32 * 3)
        self.assertEqual((len(v.cache), lib.freed), (3, []))  # (36 KiB)
        # the mtmd backend keeps them as fp32 beside the rows
        v = self._vision(_FakeVisionLib(), backend="libmtmd")
        im = v.image(b"a")
        self.assertEqual(im.held(), 4 * 32 * 32 * 3 * 4)
        im.rows()
        self.assertEqual(im.held(), 4 * 32 * 32 * 3 * 4 + 4 * 1024 * 4)

    def test_images_a_request_holds_count_and_stay(self) -> None:
        lib = _FakeVisionLib()
        v = self._vision(lib, cache_kib=40)
        held = v.image(b"held")
        held.rows()  # (16 KiB, pinned)
        self._use(v, b"a")
        self._use(v, b"b")  # (48 KiB: a, the oldest unpinned, goes)
        self.assertEqual((sorted(lib.live.values()), lib.freed), ([b"b", b"held"], [b"a"]))
        v.release([held])  # (32 KiB: all stay)
        self.assertEqual(len(v.cache), 2)
        lib = _FakeVisionLib()
        v = self._vision(lib, cache_kib=8)  # (a budget below one image)
        held = v.image(b"held")
        held.rows()
        self._use(v, b"a")
        self.assertEqual((sorted(lib.live.values()), lib.freed), ([b"held"], [b"a"]))
        v.release([held])
        self.assertEqual((v.cache, lib.live, lib.misuse), ({}, {}, []))

    def test_the_counts_still_apply_and_0_is_no_byte_limit(self) -> None:
        lib = _FakeVisionLib()
        v = self._vision(lib, cache=2, cache_kib=1 << 20)
        for d in (b"a", b"b", b"c"):
            self._use(v, d)
        self.assertEqual((sorted(lib.live.values()), lib.freed), ([b"b", b"c"], [b"a"]))
        lib = _FakeVisionLib()
        v = self._vision(lib, cache=8, cache_kib=0)
        for i in range(8):
            self._use(v, b"%d" % i)
        self.assertEqual((len(v.cache), lib.freed), (8, []))

    def test_videos_past_the_budget(self) -> None:
        # (the fake library's frames and pairs: 2 tokens; a clip of 5 frames: two pairs and a lone last frame)
        lib, dec = _FakeVideoLib(), _FakeDecoder(5, self.mk.BadRequest)
        v = self._vision(lib, videos=2, video_kib=50)
        a = v.video(b"clip a", dec, 4.0, 0, 100)
        self.assertEqual([im.held() for im in a.images], [2 * 3072 * 2, 2 * 3072 * 2, 2 * 3072])  # (resized frames)
        for im in a.images:
            im.rows()
        self.assertEqual([im.held() for im in a.images], [2 * 1024 * 4] * 3)  # (24 KiB of rows)
        v.release(a.images)
        b = v.video(b"clip b", dec, 4.0, 0, 100)  # (30 KiB not encoded: 54 KiB in all)
        self.assertEqual((len(v.videos), lib.live != {}), (2, True))
        v.release(b.images)
        self.assertEqual(list(v.videos), [b.key])  # (a freed)
        self.assertEqual((len(lib.live), lib.misuse), (3, []))
        # a clip a request holds counts and stays: past the budget the idle one goes, though it is the older one
        c = v.video(b"clip c", dec, 4.0, 0, 100)
        v.release([])  # (another request ends: b and c, 60 KiB)
        self.assertEqual(list(v.videos), [c.key])
        v.video_cache_bytes = 20 << 10  # (below one clip: c stays while it is held, then goes)
        v.release([])
        self.assertEqual(list(v.videos), [c.key])
        v.release(c.images)
        self.assertEqual((v.videos, lib.live, lib.misuse), ({}, {}, []))

    def test_the_options_reach_the_caches(self) -> None:
        mk = self.mk

        class Fn:  # (a ctypes function: restype and argtypes can be set)
            def __init__(self, f):
                self.f = f

            def __call__(self, *a):
                return self.f(*a)

        class CDLL:
            def __init__(self, path):
                self.fns = {"mkv_params_default": mk.Vision.Params, "mkv_new": lambda *a: 1, "mkv_n_embd": lambda c: 5120,
                            "mkv_n_threads": lambda c: 4, "mkv_backend": lambda c: 2}

            def __getattr__(self, name):
                f = Fn(self.fns.get(name, lambda *a: 0))
                setattr(self, name, f)
                return f
        with mock.patch.object(mk.ctypes, "CDLL", CDLL):
            v = mk.Vision("lib", "mm.gguf", "model.gguf")
            self.assertEqual((v.cache_max, v.cache_bytes, v.video_cache_max, v.video_cache_bytes),
                             (8, 2048 << 20, 2, 5120 << 20))  # (the server's defaults)
            v = mk.Vision("lib", "mm.gguf", "model.gguf", video_cache=3, cache_mb=0, video_cache_mb=100)
            self.assertEqual((v.cache_bytes, v.video_cache_max, v.video_cache_bytes), (0, 3, 100 << 20))
        # the default video budget is one clip as long as the model's whole context (262,144 tokens of 5120-float rows)
        self.assertEqual(262144 * 5120 * 4, 5120 << 20)


class VisionBindingTests(unittest.TestCase):
    """mk_media.Vision over a fake library: the startup warm-up frees its image (also when its encode fails), and an
    error text that is not UTF-8 (a path in another locale) still reaches the client"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def _vision(self, lib):
        v = object.__new__(self.mk.Vision)
        v.L, v.ctx, v.cache, v.cache_max = lib, 1, {}, 8
        return v

    def test_the_warm_up_frees_its_image(self) -> None:
        lib = _FakeVisionLib()
        self._vision(lib).warm_up()
        self.assertEqual((lib.live, len(lib.freed), lib.freed[0][:4]), ({}, 1, b"\x89PNG"))

        class EncodeFails(_FakeVisionLib):
            def mkv_image_encode(self, ctx, h):
                return -1
        lib = EncodeFails()
        with self.assertRaises(RuntimeError) as cm:
            self._vision(lib).warm_up()
        self.assertEqual((str(cm.exception), lib.live, len(lib.freed)), ("vision warm-up: cannot decode the image", {}, 1))

    def test_an_error_text_that_is_not_utf8_is_a_400(self) -> None:
        class Latin1(_FakeVisionLib):
            def mkv_last_error(self):
                return b"cannot read /tmp/caf\xe9.png"
        with self.assertRaises(self.mk.BadRequest) as cm:
            self._vision(Latin1()).image(b"bad image")
        self.assertEqual(str(cm.exception), "image: cannot read /tmp/caf\ufffd.png")


class _VideoEngine(_ScriptEngine):
    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        self.calls.append(("images", tuple((p, nx, ny) for p, nx, ny, _ in images)))
        self.last_toks = list(toks)
        return super().prefill(toks, ck_at, cks)


class _FakeVideoLib(_FakeVisionLib):
    """+ mkv_frames_load: every frame / pair a 2 x 1 grid; the frames it got are recorded"""

    def __init__(self):
        super().__init__()
        self.loaded = []

    def mkv_frames_load(self, ctx, a, b, w, h, max_tokens):
        self.loaded.append((a[:1], b[:1] if b else None, w, h, max_tokens))
        return self.mkv_image_load(ctx, a + (b or b""), 0)

    def mkv_image_grid(self, h, nx, ny):
        nx._obj.value, ny._obj.value = 2, 1
        return 2


class _FakeDecoder:
    def __init__(self, n, bad_request):
        self.n, self.calls, self.bad = n, 0, bad_request

    def frames(self, data, fps, max_frames):
        self.calls += 1
        for i in range(self.n):
            if i + 1 > max_frames:
                raise self.bad(f"video of more than {max_frames} frames")
            yield 64, 48, bytes([i]) * 4


class VideoRequestTests(_HttpCase):
    """input_video end to end: token layout, image positions, caching, limits, and the 400s without a decoder"""

    def serve_video(self, n_frames=5, decoder=True):
        eng = _VideoEngine(["ok"])
        srv, http_ = self.serve(eng)
        lib = _FakeVideoLib()
        v = object.__new__(self.mk.Vision)
        v.L, v.ctx, v.cache, v.cache_max = lib, 1, {}, 8
        v.frames_ok, v.videos, v.video_cache_max = True, {}, 1
        srv.vision, srv.vis_start, srv.vis_end, srv.img_pad = v, 1001, 1002, 1003
        srv.args.video_fps, srv.args.video_max_tokens = 4.0, 0
        if decoder:
            srv.decoder, srv.video_ok = _FakeDecoder(n_frames, self.mk.BadRequest), True
        return srv, eng, v, lib, http_

    def _req(self, data=b"clip"):
        part = {"type": "input_video", "input_video": {"data": base64.b64encode(data).decode()}}
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "Q"}, part]}], "max_tokens": 2}

    def test_a_video_is_laid_out_as_qwen3_vl_does(self) -> None:
        srv, eng, v, lib, http_ = self.serve_video(n_frames=5)
        status, data = http_.post(self._req())
        self.assertEqual(status, 200, data[:300])
        # <0.1 seconds> [F0 F1] <0.6 seconds> [F2 F3] <1.0 seconds> [F4] at 4 fps: each text on its own, each pair /
        # frame as an image of 2 x 1
        pre = [ord(c) for c in "<|im_start|>user\nQ"]
        t0, t1, t2 = ([ord(c) for c in f"<{s} seconds>"] for s in ("0.1", "0.6", "1.0"))
        img = [1001, 1003, 1003, 1002]
        prompt = pre + t0 + img + t1 + img + t2 + img
        toks = eng.last_toks
        self.assertEqual(toks[:len(prompt)], prompt)
        self.assertEqual([(a[0], b[0] if b else None) for a, b, *_ in lib.loaded], [(0, 1), (2, 3), (4, None)])
        p0 = len(pre) + len(t0) + 1
        p1 = p0 + 3 + len(t1) + 1
        p2 = p1 + 3 + len(t2) + 1
        self.assertEqual([c for c in eng.calls if c[0] == "images"][-1], ("images", ((p0, 2, 1), (p1, 2, 1), (p2, 2, 1))))
        # the same video again: decoded once (cached), its images released after each request
        self.assertEqual(http_.post(self._req())[0], 200)
        self.assertEqual((srv.decoder.calls, len(lib.loaded)), (1, 3))
        self.assertTrue(all(im.pins == 0 for vid in v.videos.values() for im in vid.images))
        # another video: the cache keeps one, the first one's images are freed
        self.assertEqual(http_.post(self._req(b"clip2"))[0], 200)
        self.assertEqual((len(v.videos), len(lib.freed), lib.misuse), (1, 3, []))

    def test_a_client_that_leaves_stops_the_decode_between_frame_pairs(self) -> None:
        srv, eng, v, lib, http_ = self.serve_video(n_frames=9)
        read = []
        frames = srv.decoder.frames

        def counted(*a):
            for fr in frames(*a):
                read.append(fr[2][:1])
                yield fr
        srv.decoder.frames = counted
        asked = []

        def gone():
            asked.append(len(lib.loaded))
            return len(lib.loaded) == 2  # (after the second pair)
        with self.assertRaises(self.mk.ClientGone):
            srv.generate(self._req(), lambda kind, text: True, gone)
        self.assertEqual((asked, len(read)), ([1, 2], 4))  # (asked after each pair: the decode stopped at frame 4 of 9)
        self.assertEqual((lib.live, lib.misuse, v.videos), ({}, [], {}))  # (its frames freed, nothing cached)
        self.assertEqual(eng.calls, [])  # (no prefill)
        # the same video from a client that stays: decoded in full
        status, _ = http_.post(self._req())
        self.assertEqual((status, len(lib.loaded)), (200, 2 + 5))

    def test_frame_budget_is_a_400(self) -> None:
        srv, eng, v, lib, http_ = self.serve_video(n_frames=5)
        with mock.patch.object(self.mk, "MAX_VIDEO_FRAMES", 4):
            status, data = http_.post(self._req())
        self.assertEqual(status, 400)
        self.assertIn(b"more than 4 frames", data)
        self.assertEqual((lib.live, lib.misuse), ({}, []))  # (the frames loaded before the limit are freed)

    def _counted(self, srv):  # (the frames the decoder gives)
        read, frames = [], srv.decoder.frames

        def counted(*a):
            for fr in frames(*a):
                read.append(fr[2][:1])
                yield fr
        srv.decoder.frames = counted
        return read

    def test_a_video_that_cannot_fit_stops_decoding_at_the_pair_that_overflows(self) -> None:
        srv, eng, v, lib, http_ = self.serve_video(n_frames=200)
        srv.args.ctx = 64  # (a pair here: 2 image tokens, start / end and a 13-token time text)
        read = self._counted(srv)
        status, data = http_.post(self._req())
        self.assertEqual(status, 400, data[:300])
        self.assertRegex(json.loads(data)["error"]["message"],
                         r"^request \(at least \d+ tokens\) exceeds the available context size \(64 tokens\)")
        # the decode stopped at the first pair whose image tokens alone leave no room: with the tokens before the clip
        # (n0) and 2 per pair, pair k = ceil((64 - 16 - n0) / 2); nothing of it is kept or cached, nothing prefilled
        n0 = len("<|im_start|>user\nQ")  # (the fake tokenizer: a token a character)
        pairs = -(-(64 - 16 - n0) // 2)
        self.assertEqual((len(read), len(lib.loaded)), (2 * pairs, pairs))
        self.assertEqual((v.videos, lib.live, lib.misuse, eng.calls), ({}, {}, [], []))

    def test_a_video_that_just_fits_is_decoded_in_full(self) -> None:
        srv, eng, v, lib, http_ = self.serve_video(n_frames=40)
        self.assertEqual(http_.post(self._req())[0], 200)
        n = len(eng.last_toks)  # (the whole prompt: the generation prompt after the clip too)
        for ctx, status in ((n + 17, 200), (n + 16, 400)):  # (the reply's RESERVE of 16, and one token)
            srv, eng, v, lib, http_ = self.serve_video(n_frames=40)
            srv.args.ctx = ctx
            read = self._counted(srv)
            self.assertEqual((http_.post(self._req())[0], len(read)), (status, 40), ctx)

    def test_no_decoder_is_a_400_that_names_ffmpeg(self) -> None:
        srv, eng, v, lib, http_ = self.serve_video(decoder=False)
        status, data = http_.post(self._req())
        self.assertEqual(status, 400)
        self.assertIn(b"ffmpeg", json.loads(data)["error"]["message"].encode())
        self.assertFalse(srv.video_ok)


if __name__ == "__main__":
    unittest.main()
