"""Image and video input: the vision encoder's binding, content parts, ffmpeg frame decoding."""
import base64
import binascii
import ctypes
import hashlib
import os
import re
import struct
import subprocess
import tempfile
import threading
import zlib

import mk_limits
from mk_errors import BadRequest, ClientGone
from mk_limits import VIDEO_DECODE_S, WEBP_DECODE_S
from mk_log import log, one_line, plural


class Vision:
    """ctypes binding of vision/mk_vision.h (libqwen38vision.so): the CPU image encoder (llama.cpp's libmtmd), plus a
    cache of decoded / encoded images by content hash, so a conversation re-sending its images encodes each once.
    A request pins its images (image() .. release()): the cache never frees an image a request still holds, so it can
    hold more than --image-cache images, or --image-cache-mb of them, while a request runs."""

    class Image:
        def __init__(self, vision, handle, key, frames=1):
            self.v, self.h, self.key = vision, handle, key
            nx, ny = ctypes.c_int(), ctypes.c_int()
            self.n = vision.L.mkv_image_grid(handle, ctypes.byref(nx), ctypes.byref(ny))
            self.nx, self.ny = nx.value, ny.value
            self.frames = frames  # (2: a video's frame pair)
            self.encode_s = None
            self.pins = 0  # requests holding it (Vision.image / Vision.release)

        def held(self):
            """the host memory it holds, as the cache budgets count it: its rows once encoded (n x n_embd fp32), else its
            resized frames (32 x 32 RGB8 pixels a token, each frame: the cpu backend frees them at the encode; the mtmd
            backend keeps them, as fp32, beside the rows)"""
            rows = self.n * self.v.n_embd * 4 if self.encode_s is not None else 0
            px = self.n * 32 * 32 * 3 * self.frames
            return rows + px * 4 if self.v.backend == "libmtmd" else rows or px

        def rows(self):
            """address of the [n][n_embd] fp32 rows, encoding on the first call"""
            L = self.v.L
            if not self.h:
                raise RuntimeError("image encode: the image was freed")
            if self.encode_s is None:
                if L.mkv_image_encode(self.v.ctx, self.h) != 0:
                    raise RuntimeError(f"image encode: {L.mkv_last_error().decode(errors='replace')}")
                self.encode_s = L.mkv_image_encode_ms(self.h) / 1e3
            return L.mkv_image_rows(self.h)

        def free(self):
            if self.h:
                self.v.L.mkv_image_free(self.h)
                self.h = None

    class Video:
        """a decoded video in Qwen3-VL's layout (video_parts): parts [str | Image], each Image one frame or a frame pair
        (Qwen-VL's temporal patch of 2: one grid of tokens); owned by Vision.videos (its images are pinned like images)"""

        def __init__(self, key, parts, n_frames):
            self.key, self.parts, self.n_frames = key, parts, n_frames
            self.images = [p for p in parts if not isinstance(p, str)]

        def free(self):
            for im in self.images:
                im.free()

    class Params(ctypes.Structure):
        _fields_ = [("n_threads", ctypes.c_int), ("min_tokens", ctypes.c_int), ("max_tokens", ctypes.c_int),
                    ("flash_attn", ctypes.c_int), ("verbose", ctypes.c_int), ("backend", ctypes.c_int)]

    BACKENDS = {"auto": 0, "mtmd": 1, "cpu": 2}
    frames_ok = False  # the library has video frames (mkv_frames_load)
    webp_exe = None    # the ffmpeg that decodes WebP pictures (Server.setup_video; None: they are refused)
    videos = None      # key -> Video, least recently used first (__init__)
    video_cache_max = 0
    cache_bytes = video_cache_bytes = 0  # --image-cache-mb / --video-cache-mb in bytes (0: no limit but the counts)

    def __init__(self, lib, mmproj, model, threads=0, min_tokens=0, max_tokens=0, cache=8, backend="auto", video_cache=2,
                 cache_mb=2048, video_cache_mb=5120):
        L = self.L = ctypes.CDLL(lib)
        vp, cp = ctypes.c_void_p, ctypes.c_char_p
        for name, res, args in (
                ("mkv_params_default", Vision.Params, []), ("mkv_new", vp, [cp, cp, Vision.Params]),
                ("mkv_free", None, [vp]), ("mkv_last_error", cp, []), ("mkv_n_embd", ctypes.c_int, [vp]),
                ("mkv_n_threads", ctypes.c_int, [vp]), ("mkv_backend", ctypes.c_int, [vp]),
                ("mkv_image_load", vp, [vp, cp, ctypes.c_size_t]),
                ("mkv_image_grid", ctypes.c_int, [vp, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]),
                ("mkv_image_encode", ctypes.c_int, [vp, vp]), ("mkv_image_rows", vp, [vp]),
                ("mkv_image_encode_ms", ctypes.c_double, [vp]), ("mkv_image_free", None, [vp])):
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        # video frames (libraries before it: images only)
        self.frames_ok = hasattr(L, "mkv_frames_load")
        if self.frames_ok:
            L.mkv_frames_load.restype = vp
            L.mkv_frames_load.argtypes = [vp, cp, cp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        p = L.mkv_params_default()
        p.n_threads, p.min_tokens, p.max_tokens, p.backend = threads, min_tokens, max_tokens, Vision.BACKENDS[backend]
        self.ctx = L.mkv_new(mmproj.encode(), model.encode(), p)
        if not self.ctx:
            raise RuntimeError(f"vision: {L.mkv_last_error().decode(errors='replace')}")
        self.n_embd = L.mkv_n_embd(self.ctx)
        self.n_threads = L.mkv_n_threads(self.ctx)
        self.backend = {1: "libmtmd", 2: "vit_cpu"}.get(L.mkv_backend(self.ctx), "?")
        self.cache = {}  # key -> Image, least recently used first
        self.cache_max = max(1, cache)
        self.videos = {}  # key -> Video, least recently used first
        self.video_cache_max = max(0, video_cache)
        self.cache_bytes, self.video_cache_bytes = max(0, cache_mb) << 20, max(0, video_cache_mb) << 20

    def image(self, data, gone=None):
        """the Image of these file bytes (decoded and preprocessed; encoded lazily by rows()), pinned: the caller
        releases it (release) when its request is done. gone (() -> bool: the client left) is asked before a decode,
        and stops it with ClientGone"""
        key = hashlib.sha256(data).hexdigest()
        im = self.cache.pop(key, None)
        if im is None:
            if gone is not None and gone():
                raise ClientGone()
            if data[:4] == b"RIFF" and data[8:12] == b"WEBP":  # (whatever type the client calls it)
                data = webp_png(data, self.webp_exe)
            h = self.L.mkv_image_load(self.ctx, data, len(data))
            if not h:
                raise BadRequest(f"image: {self.L.mkv_last_error().decode(errors='replace')}")
            im = Vision.Image(self, h, key)
        self.cache[key] = im
        im.pins += 1
        return im

    def video(self, data, decoder, fps, max_tokens, max_frames, gone=None, room=None):
        """the Video of these file bytes (decoded by decoder (VideoDecoder) at fps, frames resized to at most max_tokens
        tokens (0: the image limit); its images are preprocessed, encoded lazily by rows()), pinned like image(). A
        video of more than max_frames frames is refused (BadRequest) while it decodes; gone (() -> bool: the client
        left) is asked after every frame pair, and stops the decode with ClientGone; room (n -> None) is called after
        every frame pair with the image tokens of the pairs so far, and an exception from it (ContextOverflow: the
        prompt cannot fit) stops the decode too. A decode that stops is not cached."""
        key = f"{hashlib.sha256(data).hexdigest()}/{fps!r}/{max_tokens}"
        v = self.videos.pop(key, None)
        if v is not None and v.n_frames > max_frames:
            self.videos[key] = v
            raise BadRequest(f"video of {v.n_frames} frames at {fps:g} fps: over the {max_frames} frames left for this "
                             f"request (MK_MAX_VIDEO_FRAMES {mk_limits.MAX_VIDEO_FRAMES})")
        if v is None:
            parts, n, tokens = [], 0, 0
            frames = decoder.frames(data, fps, max_frames)
            try:
                for kind, x in video_parts(frames, fps):
                    if kind == "text":
                        parts.append(x)
                        continue
                    (w, h, a), b = x[0], x[1]
                    n += 2 if b else 1
                    hd = self.L.mkv_frames_load(self.ctx, a, b[2] if b else None, w, h, max_tokens)
                    if not hd:
                        raise BadRequest(f"video frame: {self.L.mkv_last_error().decode(errors='replace')}")
                    parts.append(Vision.Image(self, hd, f"{key}/{len(parts)}", 2 if b else 1))
                    tokens += parts[-1].n
                    if gone is not None and gone():
                        raise ClientGone()
                    if room is not None:
                        room(tokens)
            except BaseException:
                for im in parts:
                    if not isinstance(im, str):
                        im.free()
                raise
            finally:
                if hasattr(frames, "close"):  # (ffmpeg stopped now, also when the decode stops early)
                    frames.close()
            v = Vision.Video(key, parts, n)
        self.videos[key] = v
        for im in v.images:
            im.pins += 1
        return v

    def release(self, images):
        """unpins the images of a request (image() / video() once per pin), then frees the least recently used unpinned
        images while the cache holds more than --image-cache of them or more than --image-cache-mb (Image.held; the
        pinned ones count too), and the videos likewise (--video-cache, --video-cache-mb)"""
        for im in images:
            im.pins -= 1
        Vision.trim(self.cache, self.cache_max, self.cache_bytes, lambda im: im.pins <= 0, Vision.Image.held)
        Vision.trim(self.videos or {}, self.video_cache_max, self.video_cache_bytes,
                    lambda v: all(im.pins <= 0 for im in v.images), lambda v: sum(im.held() for im in v.images))

    @staticmethod
    def trim(entries, most, budget, idle, held):
        """frees idle entries of entries (key -> entry, least recently used first), the oldest first, while there are
        more than most or, with a budget (bytes; 0: none), they hold more than it in all (held(entry))"""
        extra = len(entries) - most
        over = sum(held(e) for e in entries.values()) - budget if budget else 0
        for key in [k for k, e in entries.items() if idle(e)]:
            if extra <= 0 and over <= 0:
                break
            e = entries.pop(key)
            extra, over = extra - 1, over - (held(e) if budget else 0)
            e.free()

    def warm_up(self):
        """one encode of a 64 x 64 grey PNG (not cached): the first encode after the engine's load pays ~0.5 s once
        (every weight streamed in again, the workers' scratch), here at startup instead of in the first image request"""
        w = h = 64
        raw = b"".join(bytes([0]) + bytes([128, 128, 128]) * w for _ in range(h))

        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        png = (bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
        hd = self.L.mkv_image_load(self.ctx, png, len(png))
        if not hd or self.L.mkv_image_encode(self.ctx, hd) != 0:
            err = self.L.mkv_last_error().decode(errors="replace")
            if hd:
                self.L.mkv_image_free(hd)
            raise RuntimeError(f"vision warm-up: {err}")
        self.L.mkv_image_free(hd)


def image_bytes(url):
    """the file bytes of an OpenAI image_url (a data: URL, as llama-server takes them by default)"""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise BadRequest("image_url: only data: URLs (base64) are supported")
    head, sep, payload = url.partition(",")
    if not sep or ";base64" not in head:
        raise BadRequest("image_url: expected a base64 data: URL")
    try:
        return base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as e:
        raise BadRequest(f"image_url: bad base64 ({e})")


def webp_size(data):
    """(width, height) of a WebP file (RIFF .... WEBP) from its headers. ValueError: animated, cut off, or not one a
    decoder should see (no picture, or one whose size is not its canvas's)"""
    def u(at, n):
        return int.from_bytes(data[at:at + n], "little")
    if u(4, 4) + 8 > len(data):
        raise ValueError("the WebP file is cut off (an incomplete download or upload?)")
    at, canvas = 12, None
    for _ in range(64):  # (chunks before the picture: a few in a valid file, 16 million in a crafted one)
        if at + 8 > len(data):
            break
        kind, n, p = data[at:at + 4], u(at + 4, 4), at + 8
        if kind == b"VP8X" and n >= 10 and p < len(data):
            if data[p] & 2:
                raise ValueError("an animated WebP is not supported: send one frame of it as PNG or JPEG, or all of it as a GIF "
                                 "or MP4 video")
            canvas = u(p + 4, 3) + 1, u(p + 7, 3) + 1
        elif kind == b"VP8 " and n >= 10 and data[p + 3:p + 6] == b"\x9d\x01\x2a" or kind == b"VP8L" and n >= 5 and data[p:p + 1] == b"\x2f":
            size = (u(p + 6, 2) & 0x3fff, u(p + 8, 2) & 0x3fff) if kind == b"VP8 " else (
                (u(p + 1, 4) & 0x3fff) + 1, (u(p + 1, 4) >> 14 & 0x3fff) + 1)
            if canvas not in (None, size) or not min(size):
                raise ValueError("the WebP file's sizes do not agree (corrupt data)")
            return size
        elif kind in (b"VP8 ", b"VP8L"):
            break
        at = p + n + (n & 1)
    raise ValueError("cannot decode the WebP file: no picture in it")


def webp_png(data, exe, timeout=None):
    """a WebP picture as the bytes of an RGBA PNG, which the vision library then checks, puts on white and resizes as any
    other: stb_image has no WebP decoder, so ffmpeg (exe) decodes it, as it does the videos. Refused (BadRequest) from the
    header, before ffmpeg starts: a picture over MK_IMAGE_MAX_PIXELS or the library's aspect ratio of 200, an animation"""
    if exe is None:
        raise BadRequest("image: WebP is not supported here (it needs ffmpeg on the server): send PNG or JPEG")
    timeout = WEBP_DECODE_S if timeout is None else timeout
    try:
        w, h = webp_size(data)
    except ValueError as e:
        raise BadRequest(f"image: {e}")
    if w * h > mk_limits.IMAGE_MAX_PIXELS:
        raise BadRequest(f"image of {w} x {h} pixels: over the limit of {mk_limits.IMAGE_MAX_PIXELS} pixels (MK_IMAGE_MAX_PIXELS)")
    if max(w, h) > 200 * min(w, h):
        raise BadRequest(f"image of {w} x {h} pixels: aspect ratio over the limit of 200")
    # (one demuxer, one decoder, pipes only: nothing in the file makes ffmpeg open another file. The scaler's flags: the
    # colours at full resolution and the same on every CPU)
    cmd = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-format_whitelist", "webp_pipe",
           "-codec_whitelist", "webp", "-threads", VideoDecoder.THREADS,
           "-max_pixels", str(min(mk_limits.IMAGE_MAX_PIXELS + VideoDecoder.MAX_PIXELS_SLACK, 2 ** 31 - 1)),
           "-f", "webp_pipe", "-i", "pipe:0", "-frames:v", "1",
           "-vf", "scale=flags=bicubic+accurate_rnd+full_chroma_int+bitexact,format=rgba",
           "-f", "image2pipe", "-c:v", "png", "-compression_level", "1", "pipe:1"]
    try:
        r = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as e:  # (its reason only: str(e) names the server's ffmpeg path)
        raise BadRequest(f"image: cannot run ffmpeg for the WebP picture ({e.strerror or type(e).__name__})")
    except subprocess.TimeoutExpired:
        raise BadRequest(f"image: decoding the WebP picture took over {timeout} s")
    if r.returncode != 0 or not r.stdout:
        msg = r.stderr.decode(errors="replace").strip().splitlines()
        raise BadRequest("image: cannot decode the WebP picture" + (f" ({msg[-1][:300]})" if msg else ""))
    return r.stdout


# ---------------------------------------------------------------------------------------------
# video: frames from ffmpeg, laid out as llama.cpp's mtmd does (mtmd-helper.cpp video helpers + mtmd_tokenize)


class VideoBytes(bytes):
    """the file bytes of a video content part (normalize_messages' media list holds images as plain bytes)"""


VIDEO_PARTS = ("input_video", "video_url")  # llama-server's / vLLM's content part types


def video_bytes(part):
    """the file bytes of a video content part: llama-server's {"type": "input_video", "input_video": {"data": base64}}
    (or {"url": ...}), or {"type": "video_url", "video_url": {"url": ...}}; raw base64 or a base64 data: URL (no remote
    or file URLs)"""
    t = part.get("type")
    v = part.get(t)
    s = (v.get("data") or v.get("url")) if isinstance(v, dict) else v
    if not isinstance(s, str) or not s:
        raise BadRequest(f"{t}: expected base64 data")
    if s.startswith("data:"):
        head, sep, s = s.partition(",")
        if not sep or ";base64" not in head:
            raise BadRequest(f"{t}: expected a base64 data: URL")
    elif re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*://", s):
        raise BadRequest(f"{t}: only base64 data (or a base64 data: URL) is supported, not {s.split(':')[0]}:// URLs")
    try:
        data = base64.b64decode(s, validate=False)
    except (binascii.Error, ValueError) as e:
        raise BadRequest(f"{t}: bad base64 ({e})")
    if not data:
        raise BadRequest(f"{t}: empty video")
    return VideoBytes(data)


def video_timestamp(k0, k1, fps):
    """the text before a frame pair (frames k0 and k1 at k / fps; a lone frame: k1 = k0): its time, the mean of the two
    frames' (Qwen3VLProcessor._calculate_timestamps, llama.cpp's mtmd-helper since #31619)"""
    return f"<{(k0 / fps + k1 / fps) / 2:.1f} seconds>"


def video_parts(frames, fps):
    """a video's parts in Qwen3-VL's layout (Hugging Face's Qwen3VLProcessor; llama.cpp's mtmd for qwen3vl_merger since
    #31619): consecutive frames in pairs, each pair ("frames", (a, b)) one grid of tokens after its time as a text
    ("text", "<0.2 seconds>"); an odd last frame, or one whose neighbour has another size, alone ("frames", (a, None))
    after its own time (as the processor's pair of the frame and its copy). No text around the whole video.
    frames: (width, height, rgb bytes) in order, frame k at k / fps seconds."""
    pend = None
    for k, fr in enumerate(frames):
        if pend is None:
            pend = (k, fr)
            continue
        k0, a = pend
        if a[:2] == fr[:2]:
            yield "text", video_timestamp(k0, k, fps)
            yield "frames", (a, fr)
            pend = None
        else:  # (frames of different sizes do not merge)
            yield "text", video_timestamp(k0, k0, fps)
            yield "frames", (a, None)
            pend = (k, fr)
    if pend is not None:
        yield "text", video_timestamp(pend[0], pend[0], fps)
        yield "frames", (pend[1], None)


class FrameTooLarge(ValueError):
    pass


def read_ppm(f, max_pixels=None):
    """the next binary PPM (P6, maxval 255) of a stream: (width, height, rgb bytes), None at its end; a frame of more
    than max_pixels pixels is refused from its header (FrameTooLarge), before its data is read"""
    def token():
        t = b""
        while True:
            c = f.read(1)
            if not c:
                return t or None
            if c == b"#" and not t:  # (a comment line)
                while c and c not in b"\r\n":
                    c = f.read(1)
                continue
            if c.isspace():
                if t:
                    return t
                continue
            t += c
            if len(t) > 16:
                raise ValueError("bad PPM header")
    magic = token()
    if magic is None:
        return None
    w, h, mx = token(), token(), token()
    if magic != b"P6" or not (w and h and mx) or not (w.isdigit() and h.isdigit()) or mx != b"255":
        raise ValueError("bad PPM header")
    w, h = int(w), int(h)
    if not (0 < w <= 65535 and 0 < h <= 65535):
        raise ValueError(f"bad PPM size {w} x {h}")
    if max_pixels and w * h > max_pixels:
        raise FrameTooLarge(f"frame of {w} x {h} pixels: over the limit of {max_pixels} pixels (MK_IMAGE_MAX_PIXELS)")
    data = f.read(w * h * 3)
    if len(data) != w * h * 3:
        raise ValueError("truncated frame")
    return w, h, data


def find_ffmpeg(explicit=None):
    """the ffmpeg executable for video input: explicit (--ffmpeg) or MK_FFMPEG (a file, or a directory with it), else
    ffmpeg (Windows: ffmpeg.exe) in an absolute PATH directory, else the imageio-ffmpeg package's bundled binary (pip
    install imageio-ffmpeg); None: none found. (Not shutil.which: on Windows it tries the current directory first and
    any PATHEXT extension, so an ffmpeg.bat in the folder the server starts from would run; an empty or relative PATH
    entry is the current directory on Linux too.)"""
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    p = explicit or os.environ.get("MK_FFMPEG")
    if p:
        p = os.path.join(p, exe) if os.path.isdir(p) else p
        return p if os.path.isfile(p) else None
    for d in os.environ.get("PATH", "").split(os.pathsep):
        d = d.strip('"') if os.name == "nt" else d
        if os.path.isabs(d) and (os.name != "nt" or os.path.splitdrive(d)[0]):  # (Windows: "\x" is on the current drive)
            p = os.path.join(d, exe)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
    try:
        import imageio_ffmpeg  # optional
        p = imageio_ffmpeg.get_ffmpeg_exe()
        return p if p and os.path.isfile(p) else None
    except Exception:  # (not installed, or no binary for this platform)
        return None


def video_codecs(s):
    """the decoder list of --video-codecs / MK_VIDEO_CODECS: ffmpeg decoder names (`ffmpeg -decoders`), comma-separated,
    spaces around them dropped; ValueError for none, or a name that is no ffmpeg decoder's (they are lower case)"""
    names = [c.strip() for c in s.split(",") if c.strip()]
    bad = [c for c in names if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", c)]
    if bad or not names:
        raise ValueError(f"not an ffmpeg decoder name: {bad[0][:40]!r} (`ffmpeg -decoders` lists them)" if bad else
                         "expected ffmpeg decoder names, comma-separated")
    return ",".join(names)


class VideoDecoder:
    """video file bytes -> RGB24 frames through an ffmpeg executable, sampled by ffmpeg's fps filter as llama.cpp's
    mtmd-helper does (`-vf fps=F`, rgb24), but read as a PPM stream (each frame carries its size: no ffprobe needed).
    Frames over MK_IMAGE_MAX_PIXELS are refused as images are: read_ppm checks each frame's header before reading it,
    and ffmpeg's decoder gets `-max_pixels` (its default is INT_MAX pixels: a crafted clip of 40,000 x 40,000 frames
    would be decoded, 4.8 GB of rgb24 each) with MAX_PIXELS_SLACK more, as decoders check their row-aligned size
    (1100 x 1000 counts as 1152 x 1000), so that every frame within the limit decodes."""
    MAX_PIXELS_SLACK = 1 << 23  # (a 64-column and 64-row alignment of frames up to 65535 x 65535)
    THREADS = "4"  # (the decoder's: by default one a core, and with H.264 / HEVC each holds a frame of its own)
    # the demuxers ffmpeg may use (-format_whitelist; "mov,mp4,m4a,..." matches by any of its names): media containers
    # that read nothing but the file (mov's external tracks, enable_drefs, are off by default). Not DASH / HLS /
    # concat: a manifest or playlist opens other files and URLs (ffmpeg 6's dash outside -protocol_whitelist too)
    FORMATS = "mov,mp4,matroska,webm,avi,mpegts,mpeg,ogg,flv,gif"
    # the decoders ffmpeg may open for the file (-codec_whitelist, an input option: it binds every decoder opened for
    # it, those its probing of the audio and subtitle streams would open too; audio is not decoded): what phones,
    # browsers, screen recorders and GIFs give. A decoder parses the client's bytes in a process with the server's
    # rights, and ffmpeg has ~300 for video, most of them for rare formats, where many of its memory-safety bugs have
    # been found; so the rest are refused (--video-codecs / MK_VIDEO_CODECS replace the list:
    # docs/SERVER.md#video-decoders). ffmpeg checks the decoder it picks, by its own name: AV1 decodes with libdav1d or
    # libaom-av1, whichever the build has (not its native av1: that one decodes only with a hardware accelerator, which
    # the server does not ask for, so it would be parsing code for nothing)
    CODECS = "h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,mpeg2video,mjpeg,gif,theora"

    def __init__(self, exe, codecs=None):
        self.exe = exe
        self.codecs = codecs or self.CODECS
        self.version = ""

    def check(self, timeout=20):
        """runs `ffmpeg -version`; the first line of its output (RuntimeError if it does not run)"""
        try:
            r = subprocess.run([self.exe, "-hide_banner", "-version"], stdin=subprocess.DEVNULL, capture_output=True,
                               timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"{self.exe}: {e}")
        if r.returncode != 0:
            raise RuntimeError(f"{self.exe} -version: exit {r.returncode}")
        self.version = (r.stdout.decode(errors="replace").splitlines() or ["?"])[0]
        return self.version

    def frames(self, data, fps, max_frames, timeout=None):
        """yields (width, height, rgb bytes) per frame; BadRequest for a video ffmpeg cannot decode, one of more than
        max_frames frames (when the next frame arrives) or a decode over `timeout` seconds. One that ffmpeg gives up on
        after some frames is that much shorter, with a console line"""
        timeout = VIDEO_DECODE_S if timeout is None else timeout
        with tempfile.TemporaryDirectory(prefix="mkvideo") as d:
            # (FORMATS only: a "video" that is a manifest, a playlist or a concat list cannot make ffmpeg open other
            # files or URLs; the file protocol only and a name without an extension stay as a second layer)
            path = os.path.join(d, "input")
            with open(path, "wb") as f:
                f.write(data)
            cmd = [self.exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
                   "-format_whitelist", self.FORMATS, "-codec_whitelist", self.codecs, "-threads", self.THREADS,
                   "-max_pixels", str(min(mk_limits.IMAGE_MAX_PIXELS + self.MAX_PIXELS_SLACK, 2 ** 31 - 1)), "-i", path,
                   "-an", "-sn", "-vf", f"fps={fps:.6f}", "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "pipe:1"]
            try:
                p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as e:  # (its reason only: str(e) names the server's ffmpeg path)
                raise BadRequest(f"video: cannot run ffmpeg ({e.strerror or type(e).__name__})")
            err = bytearray()

            def drain():  # (stderr in a thread: a chatty ffmpeg must not block on a full pipe)
                for line in p.stderr:
                    err.extend(line)
                    del err[:-4096]
            th = threading.Thread(target=drain, name="mk-ffmpeg-stderr", daemon=True)
            th.start()
            killed = threading.Event()

            def kill():
                killed.set()
                p.kill()
            timer = threading.Timer(timeout, kill)
            timer.start()
            n, ended, cut = 0, False, False
            try:
                while True:
                    try:
                        fr = read_ppm(p.stdout, mk_limits.IMAGE_MAX_PIXELS)
                    except FrameTooLarge as e:
                        raise BadRequest(f"video: {e}")
                    except ValueError as e:
                        if killed.is_set():
                            break
                        raise BadRequest(f"video: bad frame stream from ffmpeg ({e})")
                    if fr is None:
                        ended = True
                        break
                    n += 1
                    if n > max_frames:
                        raise BadRequest(f"video of more than {max_frames} frames at {fps:g} fps (MK_MAX_VIDEO_FRAMES "
                                         f"{mk_limits.MAX_VIDEO_FRAMES} per request)")
                    yield fr
            finally:
                timer.cancel()
                if ended:  # (its output is all here: it exits by itself, with a code that says how the decode went)
                    try:
                        p.wait(5)
                    except subprocess.TimeoutExpired:
                        pass
                if p.poll() is None:
                    cut = True
                    p.kill()
                p.stdout.close()
                p.wait()
                th.join(5)
                if not th.is_alive():
                    p.stderr.close()
            if killed.is_set() and p.returncode != 0:  # (exit code 0: ffmpeg had ended as the timer fired)
                raise BadRequest(f"video: decoding took over {timeout} s")
            big = re.search(r"Picture size (\d+)x(\d+) exceeds specified max pixel count", err.decode(errors="replace"))
            if big:  # (-max_pixels: ffmpeg did not decode a frame, also after others of a smaller size)
                raise BadRequest(f"video: frames of about {big[1]} x {big[2]} pixels: over the limit of {mk_limits.IMAGE_MAX_PIXELS} "
                                 f"pixels (MK_IMAGE_MAX_PIXELS)")
            fmt = re.search(r"\[([\w,]+) @ \w+\] Format not on whitelist", err.decode(errors="replace"))
            if fmt and n == 0:  # (-format_whitelist: a manifest, a playlist, another container)
                raise BadRequest(f"video: {fmt[1][:40]} input is refused (the containers read: "
                                 f"{self.FORMATS.replace(',', ', ')})")
            # (-codec_whitelist: the video stream's decoder is the last one refused, when ffmpeg could not open it; the
            # refusals before it are the probing's, of audio decoders, which do not stop a decode)
            off = re.findall(r"Codec \(([\w.-]+)\) not on whitelist", err.decode(errors="replace"))
            if off and n == 0 and b"Error while opening decoder" in err:
                raise BadRequest(f"video: the {off[-1][:40]} decoder is not on the server's list (--video-codecs: "
                                 f"{self.codecs.replace(',', ', ')})")
            if n == 0:  # (ffmpeg's last line; the temporary file as "input": ffmpeg <= 6.0 names it in full)
                msg = err.decode(errors="replace").replace(path, "input").replace(d, ".").strip().splitlines()
                raise BadRequest("video: no frames decoded" + (f" ({msg[-1][:300]})" if msg else ""))
            if p.returncode != 0 and not cut:
                msg = err.decode(errors="replace").replace(path, "input").strip().splitlines()
                log(f"warning: ffmpeg failed on a request's video after {plural(n, 'frame')} (exit {p.returncode}"
                    f"{': ' + one_line(msg[-1], 300) if msg else ''}): the prompt has those frames only")
