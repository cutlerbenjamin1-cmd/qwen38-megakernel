#!/usr/bin/env bash
# Serve Qwen3.8-27B through the megakernel's OpenAI-compatible server (Linux / WSL2).
# Usage: scripts/serve.sh [port] [ctx] [more options of server/mk_server.py, e.g. --think-cap 16384]
# Defaults: port 8080, 120,000 tokens of context, q8_0 KV cache, 7 MTP drafts, exact reuse on, images on when the mmproj
# file and libqwen38vision.so exist. Settings (environment):
#   MK_MODEL            the GGUF (default ~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf; Q4_K_M runs on the same engine). Keep it
#                       on a Linux filesystem under WSL2: /mnt/c or /mnt/g paths load several times slower.
#   MK_MMPROJ           the vision projector (default: mmproj-BF16.gguf, unsloth's file name, next to the model or in
#                       ~/models, else ~/models/mmproj-Qwen3.8-27B-BF16.gguf; MK_MMPROJ= turns images off)
#   MK_IMAGE_MAX_TOKENS tokens per image (default: the mmproj's, 4096); fewer tokens encode faster
#   MK_IMAGE_CACHE_MB   host memory for the images kept between turns (default 2048: images on, up to 32 of them,
#                       20 KB a token once encoded, ~40 MB for a 1080p screenshot, 80 MB at 4096 tokens)
#   MK_VIDEO_FPS        video input (input_video parts, with the mmproj; needs ffmpeg: on PATH, MK_FFMPEG, or
#                       pip install imageio-ffmpeg): frames sampled per second (default 2, Qwen3-VL's)
#   MK_VIDEO_MAX_TOKENS tokens per video frame pair (default: the image limit); fewer fit longer clips
#   MK_FFMPEG           the ffmpeg executable (or its directory) for video input and WebP pictures
#   MK_HOST             listen address (default 127.0.0.1; 0.0.0.0 for other machines on the LAN: set MK_API_KEY too)
#   MK_ALLOW_HOSTS      host names clients use besides localhost, IP addresses and MK_HOST (comma-separated; * = any):
#                       requests for other names get a 403 (DNS rebinding)
#   MK_CORS_ORIGINS     web origins whose pages may call the server (comma-separated, e.g. http://localhost:5173):
#                       requests from pages of other origins get a 403
#   MK_API_KEY          require this key on every request but a GET or HEAD of /health (/v1/health) and an OPTIONS (CORS
#                       preflight); clients send it as their API key; default none
#   MK_DRAFT            MTP drafts per cycle (default 7)
#   MK_LOOKUP=1         lookup (copy) drafts, the server's --lookup (default off): faster replies that copy their prompt
#                       (a file returned with an edit, quoted lines); see docs/EXPERIMENTAL.md#lookup-drafts
#   MK_EXACT_REUSE=0    turn exact reuse off: a reused prompt then appends the previous reply instead of re-prefilling it
#                       (faster follow-up turns, but not bit-identical to the same request sent fresh)
#   MK_SIDE_MAX         side requests: a first-turn prompt of at most this many tokens (default 8192; 0 = off) that would
#                       discard a much longer cached conversation runs without evicting it (the KV rows it overwrites are
#                       kept in host memory and come back after its reply; with parking on: one without tools, such as
#                       a client's title or summary request, or with max_tokens <= 1024, and any later request without
#                       tools beside an agent's conversation; its own conversation is parked too, so its next turn
#                       continues beside the cached one)
#   MK_PARK_MIB         host memory for parked conversations (default 8192 MiB, allocated on first use; 0 = off): a request
#                       for another conversation parks the cached one, and it comes back bit for bit with its next request
#   MK_KEEP_CONVERSATIONS=1   save the conversations to disk while the server is idle and go on with them after a restart
#                       (default off; a folder instead of 1: there). They hold your conversations' token ids, unencrypted
#                       (docs/SERVER.md). MK_KEEP_IDLE_S: after this many idle seconds (60); MK_KEEP_MIB: at most (32768)
#   MK_CK_EVERY         a DeltaNet checkpoint every N prompt tokens (default 4096; 0 = off): denser ones re-read less
#                       after an edit of a long prompt (the pool holds MK_CK_SLOTS of them, default 8)
#   MK_PF_CAP           prefill chunk tokens (default: the engine picks by the memory left beside the cache: 2048 when a
#                       GiB stays free, else 1024, ~0.26 GB less VRAM and prefill ~0.2-0.45% slower, 768 or 512; above
#                       96k context with an MK_KV_WIN window 1280, or 1920 on a GPU of 100 SMs or more, else 1024, 640 or
#                       512. With MK_EXACT_REUSE=0, where replies depend on it: 1024 above 96k)
#   MK_KV, MK_KV_WIN    low-bit KV cache, preset D: MK_KV='K*=6,V*=5' MK_KV_WIN=2048 (6-bit K, 5-bit V, the recent window
#                       at 8 bits: ~1.1 GB less VRAM at 120k; near-lossless, see README; the other presets:
#                       docs/CONFIGURATION.md). Above 176k context, unless set: preset F (MK_KV='K*=5r,V*=5' MK_KV_WIN=2048),
#                       which fits the full 262,144 tokens on 24 GB (q8_0 fits ~181k beside a 0.65 GB desktop)
#   MK_KEEP_WARM_S      seconds the engine keeps the GPU's clocks up after each request (default 120, 0 = off)
#   MK_WATCHDOG_SPIN=0  the engine's waits for the GPU sleep instead of spinning: frees the CPU core they hold at 100%
#                       while it generates (6-8% of one core instead, decode ~0.2% slower; docs/CONFIGURATION.md)
#   MK_DRAFT_Q4=0       the draft head reads lm_head instead of its Q4_K copy (saves 90 MiB; the copy is on by default)
#   MK_MTP              the MTP draft layer from a separate GGUF of the same model (e.g. an mtp-*.gguf), for a model
#                       file without one or instead of the file's own
#   MK_NO_MTP=1         no MTP layer: plain decoding, depth 0 (also automatic for a model file without one)
#   MK_CHAT_TEMPLATE_FILE  a Jinja chat template file used instead of the GGUF's (--chat-template-file, as llama-server)
#   MK_CHAT_TEMPLATE_KWARGS  defaults under every request's chat_template_kwargs, e.g. '{"enable_thinking": false}'
#   MK_TEMP, MK_TOP_P, MK_TOP_K, MK_MIN_P
#                       sampling of a request that sends none (the server's --temp / --top-p / --top-k / --min-p; defaults
#                       1.0 / 0.95 / 20 / 0); values a request sends win
#   MK_THINK_CAP        cut a reply's thinking after this many tokens and let it answer (the server's --think-cap): a
#                       number, auto (default) or off; a number and auto also cut when an eighth of its max_tokens is left
#   MK_CONTENT_SPECIALS special-token text (<|im_end|>, ...) inside messages: text (default: tokenized as text, so content
#                       cannot forge turns) or parse (as the special tokens, as llama-server does)
#   MK_REASONING_FORMAT auto (default) or deepseek (the thinking as reasoning_content), none (left in the content),
#                       deepseek-legacy
#   MK_MAX_BODY_MB, MK_MAX_IMAGES, MK_IMAGE_MAX_PIXELS, MK_MAX_VIDEO_FRAMES
#                       request limits: body size (default 128 MB), images per request (32), pixels per image
#                       (100,000,000; checked before decoding), video frames per request (256)
#   MK_MAX_INFLIGHT_MB, MK_MAX_CONNECTIONS
#                       request bodies in memory at once (default 256 MB), open connections (256): past them a 503
#   MK_TIMEOUT_S        seconds a connection may make no progress before it closes (default 600, 0 = never)
#   MK_REQUEST_TIMEOUT_S seconds a request may take to arrive before its connection closes (default 300, 0 = no limit)
#   MK_PYTHON           Python with jinja2 (default: .venv/bin/python in the folder above scripts/ if it exists, else
#                       python3)
#   MK_VERBOSE=1        the console's details too: the engine's load steps, the host cache's parks and evictions (-v)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8080}"
CTX="${2:-120000}"
MODEL="${MK_MODEL:-$HOME/models/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
PY="${MK_PYTHON:-}"
if [ -z "$PY" ]; then
    PY=python3
    [ ! -x "$HERE/.venv/bin/python" ] || PY="$HERE/.venv/bin/python"
fi
case "$PORT$CTX${MK_DRAFT:-7}" in
    *[!0-9]*) echo "the port, the context and MK_DRAFT must be whole numbers: \"$PORT\" \"$CTX\" \"${MK_DRAFT:-7}\"" >&2; exit 2 ;;
esac
[ -f "$HERE/libqwen38mk.so" ] || { echo "missing $HERE/libqwen38mk.so: run make (see README)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL (set MK_MODEL)" >&2; exit 1; }
# above 176k, q8_0's KV cache does not fit a 24 GB card beside a desktop (the engine refuses a cache that does not fit):
# preset F unless MK_KV is set
KVS=
if [ "$CTX" -gt 176000 ] && [ -z "${MK_KV:-}" ]; then
    export MK_KV='K*=5r,V*=5' MK_KV_WIN="${MK_KV_WIN:-2048}"
    KVS=" (preset F)"
fi
# without exact reuse a prompt's rows depend on the prefill chunk: 1024 above 96k. With it the engine picks the chunk by
# the memory left beside the cache
if [ "$CTX" -gt 96000 ] && [ "${MK_EXACT_REUSE:-1}" = 0 ]; then export MK_PF_CAP="${MK_PF_CAP:-1024}"; fi
PFC="${MK_PF_CAP:-by the free memory}"
XR=(--exact-reuse) XS=on
[ "${MK_EXACT_REUSE:-1}" = 0 ] && XR=() XS=off
CT=()
[ -n "${MK_CHAT_TEMPLATE_FILE:-}" ] && CT=(--chat-template-file "$MK_CHAT_TEMPLATE_FILE")
SA=(${MK_TEMP:+--temp "$MK_TEMP"} ${MK_TOP_P:+--top-p "$MK_TOP_P"} ${MK_TOP_K:+--top-k "$MK_TOP_K"}
    ${MK_MIN_P:+--min-p "$MK_MIN_P"} ${MK_THINK_CAP:+--think-cap "$MK_THINK_CAP"})
if [ -n "${MK_MMPROJ+x}" ]; then MMPROJ="$MK_MMPROJ"
else
    MMPROJ=
    for f in "$(dirname "$MODEL")/mmproj-BF16.gguf" "$HOME/models/mmproj-BF16.gguf" "$HOME/models/mmproj-Qwen3.8-27B-BF16.gguf"; do
        if [ -f "$f" ]; then MMPROJ="$f"; break; fi
    done
fi
VA=() VS=off
if [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ] && [ -f "$HERE/libqwen38vision.so" ]; then
    # (--image-cache 32: every image a request may carry stays decoded and encoded between turns, within --image-cache-mb)
    VA=(--mmproj "$MMPROJ" --image-cache 32 ${MK_IMAGE_MAX_TOKENS:+--image-max-tokens "$MK_IMAGE_MAX_TOKENS"}
        ${MK_VIDEO_FPS:+--video-fps "$MK_VIDEO_FPS"} ${MK_VIDEO_MAX_TOKENS:+--video-max-tokens "$MK_VIDEO_MAX_TOKENS"})
    VS="on the CPU ($(basename "$MMPROJ"))"
fi
echo "megakernel: $MODEL, ctx $CTX, KV q8_0${MK_KV:+ + MK_KV=$MK_KV (window ${MK_KV_WIN:-off})}$KVS, ${MK_DRAFT:-7} MTP drafts," \
     "prefill chunk $PFC, exact reuse $XS, images $VS${MK_CHAT_TEMPLATE_FILE:+, chat template $MK_CHAT_TEMPLATE_FILE}," \
     "http://${MK_HOST:-127.0.0.1}:$PORT"
exec "$PY" "$HERE/server/mk_server.py" -m "$MODEL" --host "${MK_HOST:-127.0.0.1}" --port "$PORT" -c "$CTX" --kv q8 \
    -d "${MK_DRAFT:-7}" "${XR[@]}" "${VA[@]}" "${CT[@]}" "${SA[@]}" "${@:3}"
