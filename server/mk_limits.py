"""Request limits and defaults. main() rebinds MAX_BODY_MB, MAX_INFLIGHT_MB, MAX_CONNECTIONS, REQUEST_TIMEOUT_S,
MAX_IMAGES, MAX_VIDEO_FRAMES, IMAGE_MAX_PIXELS, IMAGE_WEBP, REASONING_MAX_BYTES and the sampling defaults (DEF_TEMP, DEF_TOP_P,
DEF_TOP_K, DEF_MIN_P), so those are read as mk_limits.NAME, never imported by name."""
import os
import sys

TOPK_MAX = 32
# sampling defaults (a request's absent / null fields; --temp / --top-p / --top-k / --min-p): Unsloth's thinking-mode
# preset for Qwen3.8
DEF_TEMP, DEF_TOP_P, DEF_TOP_K, DEF_MIN_P = 1.0, 0.95, 20, 0.0
# request limits; main() reads them from the environment
MAX_BODY_MB = 128  # MK_MAX_BODY_MB: request body (several screenshots as base64 data: URLs fit)
# MK_MAX_INFLIGHT_MB: request bodies in memory at once, all connections (at least MK_MAX_BODY_MB; unset: this or
# 2 x MK_MAX_BODY_MB, the larger)
MAX_INFLIGHT_MB = 256
MAX_CONNECTIONS = 256  # MK_MAX_CONNECTIONS: open connections (each holds a thread)
REQUEST_TIMEOUT_S = 300  # MK_REQUEST_TIMEOUT_S: a request's headers and body arrive within this long of its first byte
# a request's header section, all of its lines: past it a 431 before the gate (Host, Origin, API key) has seen it.
# Python's parser bounds only each line (64 KiB) and their number (100): 6.4 MB a connection. llama-server's
# cpp-httplib takes 8 KiB a line; clients send a few hundred bytes (SDKs, curl) to a few KB (a browser's cookies)
HEADER_MAX_BYTES = 64 << 10
# console lines of refused requests (the gate's, the size and framing limits', unknown routes, a route's 400: anyone who
# reaches the port can cause them, a looping client a thousand a second): this many in a window of this many seconds,
# then a count
REFUSAL_LINES, REFUSAL_WINDOW_S = 20, 60
FLT_MAX = 3.4028234663852886e38  # (the engine takes sampling values as fp32)
WARN_KEYS, WARN_KEY_LEN, WARN_TEXT_LEN = 256, 128, 2000  # warn_once: its keys and texts can come from a request
MAX_IMAGES = 32  # MK_MAX_IMAGES: images per request
MAX_STOP, MAX_STOP_LEN = 64, 1024  # stop strings per request, characters per stop string
# levels of arrays / objects in JSON the server parses (request bodies, tool-call arguments): deeper is not JSON to it.
# Python's json stops where the version and the thread's stack let it (under 1,000 on 3.10 / 3.11, ~10,000 on 3.12 /
# 3.13, on 3.14 as deep as the stack holds: ~65,000 with 8 MB), so the server checks its own limit, below all of them
JSON_DEPTH = 512
MAX_VIDEO_FRAMES = 256  # MK_MAX_VIDEO_FRAMES: video frames per request (all of its videos; 128 s at 2 fps)
IMAGE_MAX_PIXELS = 100_000_000  # MK_IMAGE_MAX_PIXELS (the vision library's too): larger video frames are not decoded
IMAGE_WEBP = 1  # MK_IMAGE_WEBP: 0 refuses WebP pictures also where there is an ffmpeg to decode them
VIDEO_DECODE_S = 300  # a video's ffmpeg decode is stopped after this many seconds (400)
WEBP_DECODE_S = 60  # a WebP picture's (a 100-megapixel one takes a few)
TIMEOUT_S = 600  # MK_TIMEOUT_S: a read or write stalled this long closes the connection (llama-server's --timeout)
# TCP keepalive on each connection: probes after this long without traffic, this far apart, this many unanswered end it.
# A client whose machine is gone (powered off, off the network) sends no close, and would keep its place in the queue or
# the engine; one that only sleeps loses a reply that is not streamed, hence minutes
KEEPALIVE_IDLE_S, KEEPALIVE_EVERY_S, KEEPALIVE_PROBES = 600, 30, 4
# a reply whose writes have waited this long in all for its client to read, streamed or not: the client is gone
# (MK_TIMEOUT_S would hold the engine, and every request waiting for it, that long per write)
STREAM_WRITE_S = 60
# lingering close (HTTPServer.shutdown_request): what a client still sends after the server's last answer is read and
# dropped for at most LINGER_S seconds / LINGER_BYTES bytes, LINGER_IDLE_S seconds without data (nginx's defaults)
LINGER_S, LINGER_IDLE_S, LINGER_BYTES = 30.0, 5.0, 1 << 30


# bytes all of a request's encrypted_content may inflate to: the model's full context x its longest token (set in main)
REASONING_MAX_BYTES = 262144 * 256


def env_int(name, default, minimum=1):
    """an integer setting >= minimum from the environment (default when unset or empty)"""
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    if not v.isdecimal() or int(v) < minimum:
        sys.exit(f"{name}: expected {'a positive integer' if minimum == 1 else f'an integer >= {minimum}'}, not {v!r}")
    return int(v)
