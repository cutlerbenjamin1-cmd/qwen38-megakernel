# The server

`server/mk_server.py` puts the engine behind an HTTP server that speaks three APIs: OpenAI chat completions, the
Anthropic Messages API and the OpenAI Responses API, plus llama-server's own endpoints. Coding agents, chat UIs and the
official SDKs talk to it as they would to llama-server or a hosted model; [CLIENTS.md](CLIENTS.md) has tested settings
for 11 of them. It serves one model, runs one request at a time (or up to four at once with
[`--agents`](#several-agents-at-once---agents)), and keeps whole conversations cached between requests: on the GPU, and
in host memory when several conversations take turns.

**The cache never changes an answer.** With exact reuse on (the launchers' default), a reply served from the cache is,
bit for bit, the reply the same request gets on a freshly started server. That holds for a follow-up turn, an edited
conversation, a new session that resumes after the client's system prompt, a conversation brought back from host memory,
and a conversation kept aside while a client's title request ran. [The conversation cache](#the-conversation-cache)
explains how, what it costs and how it was checked.

Every option is listed with its default in [CONFIGURATION.md](CONFIGURATION.md); this page says what the options do.

- [Running it](#running-it)
- [The conversation cache](#the-conversation-cache)
- [Several agents at once: `--agents`](#several-agents-at-once---agents)
- [APIs and endpoints](#apis-and-endpoints)
- [Request features](#request-features): streaming, tools, thinking, stop strings, sampling, templates, images, video
- [Keep-warm](#keep-warm)
- [Monitoring](#monitoring): the console, `/metrics`, `/props`, `/slots`
- [Errors, cancels and disconnects](#errors-cancels-and-disconnects)
- [Security](#security): Host / Origin checks, CORS, special tokens in content
- [Limits](#limits)
- [Engine calls behind the server](#engine-calls-behind-the-server)
- [Windows](#windows)

## Running it

The launchers start the server with the recommended settings:

```sh
scripts/serve.sh                     # Linux / WSL2: http://127.0.0.1:8080, 120,000-token context
scripts/serve.sh 8080 64000          # port, context
scripts/serve.sh 8080 262144         # the model's full context on 24 GB (preset F above 176k)
MK_HOST=0.0.0.0 MK_API_KEY=change-me scripts/serve.sh   # reachable from other machines on the LAN, with a key of yours
```

```bat
set MK_MODEL=D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf
:: native Windows, the same defaults and settings
scripts\serve.bat
```

`MK_MODEL` names the GGUF; the settings each launcher reads are listed at its top and in
[CONFIGURATION.md](CONFIGURATION.md). The server itself can also be started directly; its own defaults are more
conservative than the launchers':

```sh
python3 server/mk_server.py -m Qwen3.8-27B-UD-Q4_K_XL.gguf -c 120000 --kv q8 -d 7 --exact-reuse --mmproj mmproj-BF16.gguf
```

| setting | launchers (`serve.sh`, `serve.bat`) | `mk_server.py` alone |
|---|---|---|
| port | 8080 (first argument) | 18080 (`--port`) |
| context | 120,000 tokens (second argument) | 32,768 (`-c`) |
| KV cache | q8_0 up to 176k context, preset F above unless `MK_KV` is set; a low-bit preset with `MK_KV` / `MK_KV_WIN` | `--kv auto`: fp16 when it fits, else q8_0 |
| MTP drafts per cycle | 7 (`MK_DRAFT`) | 4 (`-d`) |
| exact reuse | on (`MK_EXACT_REUSE=0` turns it off) | off (`--exact-reuse` turns it on) |
| prefill chunk | the engine's pick (`MK_PF_CAP`): 2,048 tokens, above 96k with a window preset 1,280 (1,920 on a GPU of 100 SMs or more). Without exact reuse 1,024 above 96k | the engine's pick; without exact reuse, smaller when the scratch does not fit beside the cache |
| images | on when the mmproj file and the vision library are found | `--mmproj FILE` |
| listen address | 127.0.0.1 (`MK_HOST`) | 127.0.0.1 (`--host`) |

Side requests, parking, checkpoints and keep-warm use the server's defaults in both cases.

The port opens before the model loads: until the load is done every request gets llama-server's 503 `Loading model`, in
the error shape of its API (`/health` answers 200 `{"status": "ok"}` once ready), and a port that is already taken fails
at once instead of after the load. With the model on a local disk the server is ready in about 12 s under WSL2 (model on
ext4) and about 7 s natively on Windows (NVMe). Under WSL2, keep the GGUF on the Linux filesystem: files on `/mnt/c`
load several times slower. Before it answers requests, the server runs one prefill and one decode cycle, so a context
too large for the card fails at startup rather than on the first request: the engine refuses a KV cache that does not
fit, naming the `-c` that fits (with `MK_VRAM_OVERCOMMIT=1` it loads anyway, with a warning, and on a driver with the
CUDA sysmem fallback, Windows and WSL2, runs slowly: [ENGINE.md](ENGINE.md#kv-cache)). A startup line gives the
page-locked (pinned) host memory the engine holds once loaded (`pinned host memory: N MiB`: the token table, the
`MK_CK_SLOTS` checkpoints of ~0.17 GB each and, with exact reuse, a copy of the output layer's rows that a prefill's
scratch covers, 282 MiB at a chunk of 1,280 and 450 at 2,048) and, with the host cache on, how much more it can pin as
it fills; `/props` has the current total. There is no overall cap: those settings bound it.

Ctrl+C (SIGINT) ends the server with exit code 0 and SIGTERM with 143, during the load, a prefill or a decode alike:
the port closes, the console is given back and the process ends without waiting for the engine call in flight (a call
into the engine cannot be interrupted). A server started in the background by a script (without job control) inherits
an ignored SIGINT, as every background job of such a shell does, and keeps ignoring it: SIGTERM stops it.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write quicksort in C."}], "max_tokens": 512}'
```

### Options at a glance

Defaults in brackets; each is described in full in [CONFIGURATION.md](CONFIGURATION.md), and the sections below say
what they do.

| topic | options (environment twin) |
|---|---|
| several agents at once | `--agents N` [0] (`MK_AGENTS`), `--parallel N` / `-np N`: [several agents at once](#several-agents-at-once---agents) |
| model and engine | `-m` / `--model` (required), `-c` / `--ctx` [32768], `-d` / `--draft` [4], `--kv auto\|f16\|q8` [auto], `--draft-vocab` [draft_vocab_32k.bin], `--mtp FILE` (`MK_MTP`), `--no-mtp` (`MK_NO_MTP=1`), `--lookup` (`MK_LOOKUP=1`: [lookup drafts](EXPERIMENTAL.md#lookup-drafts)), `--lib` |
| network | `--host` [127.0.0.1], `--port` [18080], `--allow-host NAME` (`MK_ALLOW_HOSTS`), `--cors-origin ORIGIN` (`MK_CORS_ORIGINS`), `--api-key KEY` (`MK_API_KEY`): [Security](#security) |
| conversation cache | `--exact-reuse` (`MK_EXACT=1`), `--ck-every` [4096], `--ck-msgs` [1], `--ck-pin` [1], `--side-max` [8192] (`MK_SIDE_MAX`), `--park-mib` [9344] (`MK_PARK_MIB`), `--park-min` [1024], `--park-cks` [2], `--keep-conversations [DIR]` [off] (`MK_KEEP_CONVERSATIONS`), `--keep-idle` [60] (`MK_KEEP_IDLE_S`), `--keep-mib` [32768] (`MK_KEEP_MIB`): [the conversation cache](#the-conversation-cache) |
| templates and output | `--chat-template-file PATH`, `--chat-template TEMPLATE`, `--chat-template-kwargs JSON` (`MK_CHAT_TEMPLATE_KWARGS`), `--reasoning-format` [auto] (`MK_REASONING_FORMAT`), `--think-cap` [auto] (`MK_THINK_CAP`: [the thinking cap](#the-thinking-cap)), `--content-specials` [text] (`MK_CONTENT_SPECIALS`) |
| sampling defaults | `--temp` [1.0], `--top-p` [0.95], `--top-k` [20; <= 0: off], `--min-p` [0]: for requests that leave the field out; [sampling](#sampling) |
| images and video | `--mmproj FILE`, `--vision-lib`, `--vision-backend` [auto], `--vision-threads` [0: every logical CPU but two], `--image-min-tokens` / `--image-max-tokens` [0: the mmproj's], `--image-cache` [8], `--image-cache-mb` [2048] (`MK_IMAGE_CACHE_MB`), `--video-fps` [2], `--video-max-tokens` [0: the image limit], `--video-cache` [2], `--video-cache-mb` [5120] (`MK_VIDEO_CACHE_MB`), `--video-codecs` [[the decoder list](#video-decoders)] (`MK_VIDEO_CODECS`), `--ffmpeg` (`MK_FFMPEG`) |
| engine environment | `MK_CK_SLOTS` [10; 1 with `--agents`], `MK_KEEP_WARM_S` [120], `MK_WATCHDOG_SPIN` [0.25; 0 frees the CPU core the engine's GPU waits hold: [configuration](CONFIGURATION.md#keep-warm-and-watchdog)], `MK_STORE_CHUNK_MIB` [32], `MK_TIMEOUT_S` [600], `MK_REQUEST_TIMEOUT_S` [300], `MK_MAX_BODY_MB` [128], `MK_MAX_INFLIGHT_MB` [256 or 2 x `MK_MAX_BODY_MB`, the larger], `MK_MAX_CONNECTIONS` [256], `MK_MAX_IMAGES` [32], `MK_IMAGE_MAX_PIXELS` [100000000], `MK_MAX_VIDEO_FRAMES` [256] |

## The conversation cache

A coding agent re-sends its whole conversation with every request: system prompt, tool definitions, every earlier turn
and tool result. Reading all of that again each time would cost seconds to minutes per turn, so the server keeps what
the engine has already processed and prefills only what is new. It does that across follow-up turns, edits, new
sessions of the same client, several conversations that take turns, and the small requests clients send on the side
(titles, tags, commit messages). None of it changes a reply.

### Exact, and how it is checked

With exact reuse on, the server never builds on rows that the decode kernels wrote (their arithmetic order differs from
the batched prefill's). It restores the last checkpoint at or before the point where the new prompt differs from the
cached conversation and prefills from there; the prefill computes rows that do not depend on where its chunks start
(attention over absolute key segments, checkpoints on the absolute 32-token grid of the recurrent scan), so the result
is the state a prefill of the whole prompt from position 0 would produce. Everything else in this section
moves that state around (to host memory and back) without touching its bits.

| situation | reply is identical, bit for bit, to | checked by |
|---|---|---|
| follow-up turn; edited message or system prompt | the same request on a fresh server | `scripts/exactness.py` (q8_0, D, F: at 32k, and at ~100k with the launchers' settings, F also at ~255k) and the state digest of `scripts/capi_checks.py` (every K / V row, window-ring row and DeltaNet / conv state, bitwise against a fresh prefill) |
| new session resumed at a pinned checkpoint | the same request on a fresh server (greedy, and temperature 1.0 with fixed seeds) | `scripts/exactness.py`, q8_0, D and F: a new session after a live and after a parked conversation; by hand, after a 63k-token one |
| parked conversation brought back | each conversation alone on a fresh server | `scripts/exactness.py`, q8_0, D and F: three conversations, greedy and sampled; the state digest; by hand on each release (not in the scripts), 8 interleaved requests |
| side request, and the conversation kept beside it | each of them alone on a fresh server | `scripts/exactness.py`, q8_0, D and F; the state digest; by hand on each release (not in the scripts), 5 side-request scenarios and 40 titles beside two conversations |
| a prefill stopped because the client left | a server that never saw that request | by hand on each release (not in the scripts): the requests after a stopped prefill |

Sampled replies are identical too when the request sets a `seed`: every prompt builds the draft vocabulary the MTP head
uses from its text alone, as a fresh prefill does. Without a `seed`, each request draws a random one.
`scripts/exactness.py` runs on Linux and on the native Windows build (`scripts/gate.sh` on Linux / WSL2), and the two
builds give the same replies (two runs compared with `--compare`: [BENCHMARKS.md](BENCHMARKS.md#windows-and-linux)).

What is not exact, and against what:
- **Exact reuse off** (`MK_EXACT_REUSE=0` in the launchers, no `--exact-reuse` on the server): a follow-up appends to
  the cached rows instead of re-prefilling the previous reply, and those rows came from the decode kernels, whose
  arithmetic order differs from the prefill's. Replies are then not bit-identical to the same request sent fresh.
  Parking and side requests still restore the engine's state bit for bit. With a preset's window (`MK_KV_WIN`), a
  rewind to a checkpoint also refills the window rows it cannot restore from the low-bit main cache, so they keep the
  low-bit precision until they leave the window (with exact reuse, each checkpoint keeps the rings).
- **Low-bit KV presets** (`MK_KV`) are near-lossless against the q8_0 cache, not identical to it; each preset is exact
  with itself. Their accuracy is in [BENCHMARKS.md](BENCHMARKS.md).
- **llama.cpp** gives different bits (different arithmetic order); the distance is measured in
  [BENCHMARKS.md](BENCHMARKS.md).

Why it matters: an agent's run can be replayed request by request; a reply never depends on what the server happened
to have cached; and an answer you want to debug comes back the same when you send the request again (greedy, or with
the same seed).

### How a request finds its cache

The engine's cached sequence is every prompt token and every generated token of the conversation it last served. When
a request arrives, the server:

1. Compares the prompt's tokens with that sequence. With exact reuse it rewinds to the last checkpoint at or before the
   first difference and prefills the rest (`resumed at the checkpoint at P`). Without exact reuse it continues right
   after the last matching token when it can (`continued from there`), and from a checkpoint otherwise.
2. Looks at the parked conversations: one that this prompt continues better, by at least `--park-min` tokens [1024], is
   brought back and the current one parked ([parking](#several-conversations-parking)).
3. Runs a client's one-shot request (a title, tags, a commit message, a summary) as a
   [side request](#one-shot-requests-side-requests) beside the cached conversation.
4. Parks the cached conversation first when the request would throw away at least `--park-min` tokens of it without
   continuing it.
5. Prefills from position 0 when nothing matches (`nothing reused` on the console, or `CACHE MISS` when the prompt
   shared 256 tokens or more with the cached sequence, with how much of it the prompt matched).

Requests run one at a time, in arrival order, and the server switches conversations only between replies (a reply in
progress is never paused). An image counts as part of the match: the reused prefix ends at the first image that is not
the same image at the same place.

### Follow-ups and edits

A follow-up turn re-sends the conversation plus the model's last reply. With exact reuse, the prompt resumes at the
checkpoint saved at the previous generation prompt, and the previous reply is prefilled again as part of the prompt:
that re-prefill is what exactness costs. An edit to an earlier message, or to the end of the system prompt, resumes at
the last checkpoint before the edit.

Prompt processing time of each request (WSL2 server, 120,000-token context, 7 drafts, exact reuse on; the
[2026-11-06 full run](BENCHMARKS.md#2026-11-06-3ed5ce5) in BENCHMARKS.md):

| request | q8_0 KV | preset D | preset F |
|---|---|---|---|
| follow-up turn of an 11.8k-token chat | 169 ms | 177 ms | 178 ms |
| edit an earlier message of an 11.7k-token chat | 69 ms | 70 ms | 71 ms |
| edit the end of a 9.1k-token system prompt | 82 ms | 93 ms | 93 ms |
| for scale: the 11.6k-token prompt from scratch | 5.77 s | 5.86 s | 5.85 s |

What exactness costs against appending (exact reuse off; 11.6k-token chat, 7 drafts): a follow-up turn took 167 ms
against 78 ms, a follow-up that keeps the previous turn's thinking 469 against 86 ms, and edits the same either way.
The longer the previous reply, the more the follow-up re-prefills.

### Checkpoints

The model's 48 recurrent layers (Gated DeltaNet) carry a state that cannot be rewound by dropping rows, so the engine
saves checkpoints of it during the batched prefill (with exact reuse, of the low-bit window rings too) into a pool of 10
slots in pinned host memory (`MK_CK_SLOTS`). It saves one at the generation prompt (the next turn re-renders the reply
from there), one at the start of each message (`--ck-msgs 1`) and one every `--ck-every` [4096] prompt tokens, on the
absolute 32-token grid of the recurrent scan. When the pool is full it keeps up to four dense near the end of the
conversation (a regenerated or edited last turn resumes close by) and spreads the others evenly over the rest, so a
prompt that changes deep in a long conversation (a client that drops old images, or rewrites its history to compact it)
resumes within about E / (slots - 3) tokens of the change, E the conversation's length: ~26k in a 180k-token
conversation with 10 slots, ~20k with `MK_CK_SLOTS=12`; inside a long first message (below) up to about 40k. A new
session resumes after the system prompt through pinning (below). A checkpoint holds 174 MiB with the q8_0 cache and 288
MiB with preset D (`-v` prints the size at startup).

A long text and a question in one message have no message start between them. In a conversation's first turn, a last
message of more than 4,096 tokens therefore gets checkpoints 256 and 1,024 tokens before its end as well, so another
question behind the same text reads about 300 or 1,050 tokens again (a question of up to about 250 or 1,000 tokens)
instead of up to 4,096 and itself: behind 101.6k tokens a short question took 181 ms on average
([BENCHMARKS.md](BENCHMARKS.md#against-llamacpp-2026-12-28)). The server then offers the pool fewer of the `--ck-every`
points: the last two, and wider gaps before them, so that a longer question resumes where it did without the two. Where
a prompt leaves the cached one, it gets a checkpoint too (if that saves 128 tokens or more), so the third question
behind the text reads little more than itself. A pool too small for all that, or `--ck-every` of 1,024 or less, keeps
the plain `--ck-every` points. A conversation in its first turn is parked with the two points as well: 348 MiB more with
the q8_0 cache, 576 MiB with the presets D and F. The prompt that takes its place waits for that copy: 0.12 to 0.14 s
longer than without the two points, and once 0.4 to 0.7 s, when the store takes new page-locked memory for them. With a
`--park-mib` too small for them, a second long conversation is not kept.

### New sessions: pinned prefix checkpoints

Every new session of a coding agent starts with the same system prompt and tool definitions, often 8-12k tokens. The
server pins the checkpoint at the end of a prompt's system message (where the tools end too: the chat template renders
them inside it), so the pool never evicts it, and parks it with its conversation. A new session of the same client, an
agent's next task or another subagent of the same kind, then resumes after the system prompt instead of reading it
again (`--ck-pin 1`, the default).

When a client's system prompt ends with per-session text (a date, the working directory, a session id), a new session
leaves the cached conversation inside the system message. The server then also pins that point, and the client's later
sessions resume there. At most two pins per conversation, inside the pool (no memory of their own; with `MK_CK_SLOTS`
under 8 one, under 4 none); prompts without a system message, or with one under 1,024 tokens, pin nothing. A parked
conversation that a new session restores only for its system prompt is parked again at once, so it is not lost.

Measured with the clients' captured first requests (WSL2, preset D, 131,072-token context). The new session arrives
after a 52-55k-token conversation of the same client that is either still live or parked; times are the client's wall
time and include parking the long conversation, ~2.5-3.5 s of which was the first allocation of host memory:

| client (prompt of the new session) | without pins: cached / time | with pins: cached / time |
|---|---|---|
| Claude Code, default settings (11,850 tokens), live | 0 / 10.1 s | 8,288 / 5.9 s |
| Claude Code, default settings, parked | 0 / 8.7 s | 8,288 / 4.0 s |
| Claude Code, cache-friendly settings (11,809), live | 0 / 10.0 s | 9,024 / 5.1 s |
| Claude Code, cache-friendly settings, parked | 0 / 8.3 s | 9,024 / 3.3 s |
| Codex CLI, `/v1/responses` (8,847), live | 0 / 8.0 s | 8,672 / 3.4 s |
| Codex CLI, parked | 32 / 6.6 s | 8,672 / 2.0 s |
| Crush, another directory (11,168), live | 0 / 9.3 s | 10,304 / 4.1 s |
| Crush, parked | 32 / 7.7 s | 10,304 / 2.1 s |

Replies are those of the same request on a fresh server. Claude Code's default settings and Crush resume at the learned
second pin (Claude Code's per-session billing header; Crush's working directory); Claude Code's cache-friendly
settings are in [CLIENTS.md](CLIENTS.md#claude-code). The cost: a pin occupies one slot of the pool, and a parked
conversation with a pin carries one more checkpoint (+174 MiB with q8_0, +288 MiB with preset D).

### Several conversations: parking

When a request belongs to another conversation, the cached one is copied to pinned host memory first (parked): its KV
rows, window rings, recurrent state, token sequence, image positions, draft vocabulary, its newest `--park-cks` [2]
checkpoints and its pinned ones. The engine keeps it too, so a shared system prompt is still reused. A later request
that continues a parked conversation better than the cached one, by at least `--park-min` tokens, parks the cached one
and brings the parked one back: the engine is then bit for bit as it was when the conversation was parked, and its
replies are the ones it would have given had it never left.

"Another conversation" means a request that would throw away at least `--park-min` tokens of the cached one, does not
continue its last turn, and differs from it before its first reply. A request that repeats the cached conversation up to
its first assistant message and differs only later is that same conversation with its history edited (a client moving
or dropping a block, clearing old tool results, a chat message edited): it is served from the engine's state, and no
copy is parked that would never be continued (`not parked: the request continues the cached conversation with its
history edited` on the console with `-v`).

Parked conversations share a host-memory budget, `--park-mib` [9344 MiB]. Memory is allocated on first use and kept
for reuse until the server exits. When the budget is full, the least recently parked conversation is evicted (it is
prefilled again if it comes back), but two kinds go first, least recently parked first among them:
- side conversations (below), at most 4 of which are kept;
- conversations a client is unlikely to continue: one it has just summarised to compact it, and the conversation of the
  summary request itself (`low priority: <why>` on the park line, `-v`). A request without tools that replaces a
  conversation with tools is taken for such a summary unless it answers in fewer than 256 tokens (thinking aside): after
  such a short answer (a client's title or tags request that quotes the whole chat), the replaced conversation keeps
  normal priority (`keeps normal priority` on the console with `-v`). One that comes back anyway is a normal
  conversation again.

A conversation parked with low priority would be the first to go, so it only takes the room that side conversations and
other low-priority ones leave: when that is not enough it is not parked (`not parked: ... have low priority` on the
console) and nothing is evicted for it. The one exception is the conversation a request without tools has just
replaced: its low priority waits for that request's answer, so it is parked like any conversation.

What a parked conversation costs: its rows (36,992 bytes per token with the q8_0 cache, 26,112 with preset D), the
recurrent state (174 MiB; with exact reuse none, since the conversation resumes at a checkpoint: `MK_STORE_LIVE`) and
its checkpoints (174 or 288 MiB each). A 38k-token conversation with the q8_0 cache and two checkpoints takes 1.9 GB
(1.8 GB with exact reuse).

Park and restore against reading the conversation again (WSL2, q8_0 cache, memory already allocated):

| conversation | park | restore | prefill it again |
|---|---|---|---|
| 12k tokens | 31 ms | 29 ms | 7.4 s |
| 38k tokens (1.9 GB) | 62 ms | 65 ms | 23.9 s |
| 101.6k tokens (4.3 GB) | 151 ms | 152 ms | 78.7 s |
| 120k tokens (4.99 GB) | 177 ms | 178 ms | 98.4 s |

Preset D's window rings add a little (38k: 63 ms to park, 74-92 ms to restore). The copies run at ~26 GB/s, but the
first park of a large conversation is slower, because its page-locked memory is allocated then; after that it is reused.
Under WSL2, where this table was measured, that runs at ~1 GB/s (5.7 s for the first 120k-token park); native Windows
allocates 3.4 GiB in 0.26 to 0.44 s.

The table is the full copy. Switches back and forth copy less: a restore copies only the KV rows the conversations
between wrote over the parked one (a short sub-agent's rows, say), and parking a conversation that was restored copies
only the rows written since it came back (its host copy is kept while it is the cached one, and freed first when the
budget needs the room). A checkpoint moves only when its slot in the pool was rewritten meanwhile; without exact reuse
the window rings and the recurrent state are copied every time. The `MiB copied` on the park / restore lines (`-v`)
counts what moved.

In practice: with OpenCode 2.0.32 on native Windows (230,000-token context, preset D), two coding sessions running at
the same time finished in 110 s with ~72k prompt tokens prefilled, against 242 s and ~232k tokens with the store off.

### One-shot requests: side requests

Clients send small requests next to the real conversation: a title for the session, tags, follow-up suggestions, a
commit message, a session name, a summary. Served the normal way, each would push the long conversation out of the
engine and the next real turn would wait for it to come back. The server runs them beside it instead (side requests):

- **Which requests:** a prompt of at most `--side-max` [8192] tokens with no earlier assistant reply in it that would
  otherwise throw away at least twice its length (and at least `--park-min` tokens) of the cached conversation. With
  parking on, it must also be a one-shot: a request without tools, whatever its `max_tokens`, or one that asks for at
  most 1,024 tokens. Every tested agent client sends its one-shots without tools and every new session's first turn
  with tools, so a new agent session is parked like any conversation and finds its own next turns cached. With parking
  on, any later request without tools (a chat without tools, a summary that quotes the conversation as messages) runs
  beside a conversation whose last request had tools in the same way.
- **What happens:** the engine keeps the cached sequence aside and runs the request from position 0, as a reset engine
  would (its reply is the one a fresh server gives). Only what the side request would overwrite is copied to host
  memory: the KV rows just before a launch would overwrite them, 1,024 rows at a time (without exact reuse the recurrent
  state at once and the window-ring rows too); the cached sequence's checkpoints are hidden, and a slot the side request
  needs is copied out first.
  After the reply, also after a disconnect or an error, everything is copied back and the cached conversation is bit
  for bit as before.
- **Cost:** ~10-20 ms each way under WSL2 for a 2.7k-8k-token side prompt, whatever the length of the cached
  conversation.
- **Room:** before it starts, the server makes room in the host store (other side conversations go first) for the rows
  of its prompt and of up to 1,024 tokens of its reply, and for 1,024 more each time a longer reply reaches them. If the
  store still runs out, or the engine fails, the cached sequence is dropped and the next prompt is prefilled in full
  (logged; never a corrupt cache).
- **Side conversations:** with parking on, the side request's own conversation is parked after its reply, with one
  checkpoint (its generation prompt). A later request that continues it and would be a side request but for its earlier
  turns runs as a side request again, resumed from there, while the long conversation stays on the GPU: a chat without
  tools keeps its prefix cached beside an agent's conversation. At most 4 side conversations are kept (the oldest goes
  first; most are titles, never continued), they are evicted before the other parked conversations, and parking one
  never evicts anything else. Steady state for titles (WSL2, q8_0): kept aside in 10-15 ms, back in 10 ms,
  its own ~400-token conversation parked (363 MiB) in 15-21 ms. Continuing a 1.5k-token side conversation beside a
  9k-token one took 27-34 ms with q8_0 (425 MB copied) and 86 ms with preset D (new host memory included), and parking
  it again with the long conversation's rows back 35-41 ms (q8_0) and 70 ms (preset D).
- **With parking off** (`--park-mib 0`), side requests still work, with a 1 GiB store: every first turn of at most
  `--side-max` tokens that would throw away a much longer conversation runs beside it, and its own conversation is not
  kept.

A side request starts from position 0: it does not reuse the cached conversation's prefix, even when it shares the
system prompt. A side request without tools that quotes at least `--park-min` tokens and answers in at least 256 (a
summary; titles, tags, follow-ups and commit messages answer in tens) marks the conversation beside it as summarised: if
the next request replaces that conversation instead of continuing it, it is parked with low priority. A request without
tools too long to run beside a conversation with tools replaces it: the replaced conversation is parked with low
priority, and gets normal priority back if that request answers in fewer than 256 tokens.

### Sizing the host store

Parked conversations, side requests and the checkpoint pool live in page-locked host memory, which the OS cannot swap
out. Three server options size it:

- `--park-mib` [9344]: the budget. On the replayed client traffic ([below](#measured-on-real-client-traffic)), both
  mixed sequences filled 8 GiB. A conversation is parked with fewer checkpoints when only that fits, and evicts nothing
  when it cannot fit at all. If the machine runs out of page-locked memory below the budget (a warning on the console),
  the store works with what it has and tries for more again after 5 minutes.
- `--park-cks` [2]: checkpoints kept per parked conversation besides its pins and the two near the end of a long first
  message (while the conversation has no later turn). With exact reuse any checkpoint gives the same bits, so fewer only
  cost re-prefill after an edit. With 1, less is copied (47.9 instead of 62.0 GiB over the two mixed sequences), but a
  parked conversation cannot resume before its last turn: 7% more tokens were prefilled (measured without pinned
  checkpoints).
- `--park-min` [1024]: conversations shorter than this are not parked, and a parked conversation comes back only when
  the prompt reuses this many more tokens of it than of the cached one. It also bounds side requests from below (a side
  request must save at least this much).

`--park-min 4096` against the default (native Windows, 230,000-token context, preset D, 8 GiB store; two replayed
mixed-client sequences, 201 requests, fixed seeds):

| `--park-min` | parks | GiB copied | real conversations evicted | restores | cache misses | tokens prefilled | prefill time |
|---|---|---|---|---|---|---|---|
| 1024 (server default) | 68 | 106.5 | 15 | 25 | 17 | 706,771 | 489 s |
| 4096 | 51 | 81.4 | 8 | 19 | 18 | 709,651 | 489 s |

4096 halved the evictions of real conversations at the same prefill time; five requests cached 1.0-3.3k tokens less (a
small parked conversation was not brought back for them) and one 6.0k more. The server's default is 1024, and the
launchers do not change it. Do not raise it to 8192: side requests are tied to it, so titles beside a 5-6k-token
conversation stop being side requests and that conversation is not parked either (on the same sequences: 2.6 times the
cache misses and 15% more tokens prefilled).

### After a restart: saved conversations

The cache lives in the server's memory, so a restart empties it and the next turn of a long conversation reads all of it
again. With `--keep-conversations` (launchers: `MK_KEEP_CONVERSATIONS=1`; off by default) the server also saves its
conversations to disk and goes on with them after a restart: the follow-up resumes at the checkpoint where the server
that was stopped would have resumed it, reads only what comes after it, and with exact reuse answers bit for bit the
same.

- **When it saves:** after `--keep-idle` [60] seconds without a request, the conversation in the engine and the parked
  ones that changed since their last save. Not when the server ends: a closed console window leaves a program only
  seconds. A server stopped earlier than that goes on from the save before, or reads the conversation again. A request
  that comes during a save is served at once (the save holds the engine for one 64 MiB copy at a time, or one
  checkpoint, never while it writes to the disk), and the next save goes on where this one stopped.
- **What it writes:** what a follow-up reads, no more: the token ids, the KV rows up to the newest checkpoint, and that
  checkpoint. Rows before a checkpoint do not change while a conversation goes on, so the first save of a conversation
  writes all of it and every later one adds the new rows and one checkpoint. Per token that is 36,992 bytes with the
  q8_0 cache, 26,112 with preset D and 23,936 with preset F; a checkpoint is 174 MiB with the q8_0 cache and 288 MiB
  with D or F and exact reuse. A turn that added 2,000 tokens costs 245 MiB (q8_0) or 334 MiB (F), and nothing at all
  when the next one follows within the idle time. A longer `--keep-idle` writes less. Each save logs the bytes it wrote
  and the sum since the start; `/props` (`engine.saved_conversations`) and `/metrics` have them too.
- **What it takes** (RTX 3090 under WSL2, preset F, exact reuse, one run): a conversation of 24,256 tokens was saved in
  3.2 s (842 MiB) and loaded in 1.2 s. Its follow-up had its first token 2.3 s after the request on the restarted
  server, and 12.4 s after it on a server that read the whole prompt.
- **What it leaves out:** conversations under 4,096 tokens (read again in about 2 seconds), side requests' own ones, the
  ones parked with low priority, and a conversation with an image whose identity the server does not know. An image is
  saved as its place and the hash of its file; the encoder's output is in the KV rows, so it is not encoded again.
- **Room:** at most `--keep-mib` [32768] MiB. The oldest conversations are deleted first, never a newer one for an older
  one, and a save leaves 2 GiB of the disk free. A write that fails (a full disk, no rights) is one warning on the
  console, and serving goes on.
- **When it loads:** when a prompt continues a saved conversation better than what is in memory. So nothing is read at
  the start but the list, and a conversation that left the host store comes back from disk as well. The one in the
  engine is parked first.
- **Which files count:** those of the same model file (size, time and both ends of it), GPU kernels, GPU, cache format,
  exact-reuse setting and MTP file; with images also the same projector, vision library, image limits and
  `MK_IMAGE_ALPHA`. The context size and the prefill chunk may change, and so may the rest of the build: an update of
  the server that leaves the kernels alone keeps the files. Others are ignored with one line at the start, and go when
  the folder is full.
- **Safety of the files:** each is written once, flushed, and named by a manifest that is replaced as a whole, so a
  crash or a power cut leaves the last complete save. A length and a digest are checked before a byte of a file is used,
  and every number in a manifest before the engine sees it; a damaged conversation is deleted with one line and read
  again. One server uses a folder at a time: a second one on the same folder says so and saves nothing.
- **Privacy:** the files hold the token ids of your conversations, which anyone with the model file can turn back into
  text, and state computed from them. They are not encrypted. On Linux the folder and its files are readable by you
  only; on Windows a folder the server makes is yours and the administrators' (Python 3.12.4 or newer) or has its parent
  folder's rights, and the default one is in `%LOCALAPPDATA%`, which other users cannot read and OneDrive does not sync.
  The server warns about a folder inside OneDrive, Dropbox and the like. To delete them, stop the server and delete the
  folder, or one conversation's `mk-...` folder in it.
- **Without exact reuse** a follow-up after a restart resumes at the last checkpoint and reads the last reply again,
  where a running server may append to it: the same conversation, with replies that can differ in the way they do
  between any two ways of reuse.
- **With `--agents`** the option is ignored: the slots' conversations are not saved.

```text
saved conversations: 1 to go on with (tokens: 101,312), 2,601 MiB in /home/me/.cache/qwen38-megakernel/conversations; saved after 60 s without a request, at most 32,768 MiB
```

### What the console shows

Each generation request logs three lines: what it asks for, its prompt, and its reply. The prompt line says how the
cache was used, with the parks, restores and evictions it needed and the time they took; with `-v` each also logs a line
of its own, as does each side request, with tokens, bytes and copy time. From a run with several clients (native
Windows, preset D; the first two and the fifth lines only with `-v`):

```text
#24 parked the cached conversation (another conversation came back): 12,022 tok, 1,165 MiB copied in 118 ms
#24 restored the parked conversation of 14,031 tok: 1,215 MiB copied in 39 ms | 4 parked, 5,504 MiB in use
#24 prompt: 13,888 cached + 158 prefilled in 0.18 s = 863 tok/s | parked 12,022 tok in 0.12 s; restored 14,031 tok in 0.04 s; the prompt matches 14,029 of the 14,031 cached tok: resumed at the checkpoint at 13,888
#26 prompt: 9,056 cached + 2,765 prefilled in 1.88 s = 1,471 tok/s | the prompt matches 9,126 of the 12,053 cached tok: resumed at the checkpoint at 9,056
#11 side request done: the cached 12,987 tok are back (236 MiB: kept in 90 ms, back in 12 ms)
#20 prompt: 0 cached + 11,894 prefilled in 6.83 s = 1,741 tok/s | CACHE MISS: the prompt matches 8,355 of the 40,669 cached tok, no checkpoint before that
```

(Each line starts with `[mk-server] HH:MM:SS`.) `/props` (`engine.host_cache`) lists the parked conversations and their
sizes, and `/metrics` counts parks, restores, evictions and side requests: see [Monitoring](#monitoring).

### Measured on real client traffic

The requests captured from the client test runs ([CLIENTS.md](CLIENTS.md)), replayed against the server without and
with the cache rules above for one-shots, edited histories, compaction leftovers and pinned checkpoints (native
Windows, 230,000-token context, preset D, 8 GiB store; the server generates its own replies, so reply lengths differ
from the live runs):

| replay | without these rules | with them |
|---|---|---|
| 9 single-client sequences: prefill time | 885 s | 800 s |
| 9 single-client sequences: tokens prefilled | 1,267k | 1,150k |
| agent clients' new-session first turns (50 requests): prefill time | 173 s | 120 s |
| Claude Code + Open WebUI interleaved: tokens prefilled / cache misses / real evictions | 508k / 28 / 20 | 489k / 10 / 13 |
| DeepSeek Harness + Aider interleaved: tokens prefilled / cache misses / real evictions | 266k / 32 / 19 | 218k / 7 / 2 |

No request got a 4xx or 5xx. The cost side: a parked conversation with a pin is 288 MiB larger, so the 8 GiB store held
fewer of them (Claude Code's sequence: 4 conversations instead of 6, and two requests cached 4-6k tokens less).

### Turning parts off

| option | effect |
|---|---|
| `MK_EXACT_REUSE=0` (launchers) / no `--exact-reuse` | follow-ups append instead of re-prefilling the last reply: faster, not bit-identical to fresh |
| `--ck-pin 0` | no pinned checkpoints (new sessions re-read the system prompt once the pool has thinned it out) |
| `--park-mib 0` (`MK_PARK_MIB`) | no parking; side requests keep a 1 GiB store |
| `--side-max 0` (`MK_SIDE_MAX`) | no side requests |
| no `--keep-conversations` (the default) | nothing of a conversation is written to disk |
| `--side-max 0 --park-mib 0` | the whole host cache off: what a from-scratch benchmark needs (`cache_prompt: false` is accepted and ignored) |
| `--ck-every 0`, `--ck-msgs 0` | fewer checkpoints: more re-prefill after an edit |

An engine library built before a feature existed turns it off by itself, with a console line that says to rebuild.

## Several agents at once: `--agents`

`--agents N` (env `MK_AGENTS`) serves up to N requests at once: several coding agents, or one agent's subagents, on one
GPU. Each request runs in a parallel slot of the engine, a conversation with its own KV cache and recurrent state, and
every slot that is decoding runs in the same engine cycle: one batched launch for all of them. Each agent gets fewer
tokens per second than it would alone, all of them together far more. The engine has 4 slots (N = 1..4). Two or more
slots need a GPU with at least 80 SMs at any number of drafts (the batched passes run 8 rows); the engine refuses fewer
at startup, and 1 slot runs wherever the server does.

```sh
python3 server/mk_server.py -m Qwen3.8-27B-UD-Q4_K_XL.gguf -d 7 --agents 4   # 4 slots, the most context that fits
python3 server/mk_server.py -m Qwen3.8-27B-UD-Q4_K_XL.gguf -d 7 -np 4 -c 16384   # 4 slots of 16,384 positions
MK_AGENTS=4 scripts/serve.sh 8080 0                                        # the launcher: context 0, the most that fits
```

`--parallel N` (`-np N`, llama-server's and open-jet's option) is `--agents N` with `-c` defaulting to 32,768 per slot.
Here `-c` is each slot's context, where llama-server (without `--kv-unified`) splits its `-c` across the slots: its
`-c 131072 -np 4` is `-c 32768 -np 4` here.

- **Context:** with `--agents`, `-c` is each slot's context, and its default is 0: the most that fits next to
  `MK_SLOT_RESERVE_MIB` (768) of memory that nothing on the card occupies, as `nvidia-smi` shows it. On an RTX 3090 (24
  GB) with 0.6 GiB of it the desktop's (WSL2):

  | model | KV cache | `--agents 2` | `--agents 3` | `--agents 4` |
  |---|---|---|---|---|
  | Q4_K_M | q8_0 | 2 x 86,400 | 3 x 55,680 | 4 x 40,320 |
  | Q4_K_M | preset F | 2 x 129,280 | 3 x 82,560 | 4 x 58,880 |
  | UD-Q4_K_XL | q8_0 | 2 x 79,360 | 3 x 51,200 | 4 x 36,480 |
  | UD-Q4_K_XL | preset F | 2 x 118,400 | 3 x 74,880 | 4 x 53,760 |

  A `-c` that would leave less than `MK_SLOT_RESERVE_MIB` free is refused at startup (the error names the numbers;
  `MK_SLOT_SPILL=1` skips the check, and a Windows / WSL2 driver's sysmem fallback, where it is on, then puts the rest
  in system memory: [ENGINE.md](ENGINE.md#kv-cache)). A prompt that does not fit its slot gets the usual 400. The KV
  cache is q8_0 (`--kv f16` is refused at startup); the presets (`MK_KV`, `MK_KV_WIN`) apply to every slot.
- **The same replies:** a greedy reply is the one the request gets when it runs alone on the server, bit for bit,
  whatever runs beside it, its follow-up turns included. Each slot decodes as it decodes
  alone, and `--agents` turns on `MK_EXACT` (unless it is set), so a prompt never reuses the rows a slot decoded, which
  are not a fresh prompt's bits (decode rounds its inputs to int8, prefill keeps them in fp16): a follow-up that reaches
  into its last reply resumes at a checkpoint inside its last prompt, as with
  [exact reuse](#exact-and-how-it-is-checked) (the engine's `slot_begin` goes back there itself under `MK_EXACT`,
  `qwen38_mk.h`). A prompt that arrives while other slots decode is
  fed in chunks beside their cycles; with `MK_EXACT` its rows are those of the same prompt fed in one go (the engine
  computes every chunk but the prompt's last with the batched prefill kernels and ends it on their 32-token scan grid,
  so its rows do not depend on where the prompt is cut; a last chunk of 32 tokens or fewer joins the one before, so
  the prompt keeps its checkpoint). How many drafts a cycle verified does not change the rows it writes
  (`scripts/capi_checks.py` compares those of a 400-token reply at 0, 4 and 7 drafts, and a slot's alone, beside one
  and beside three others, on q8_0 and on preset F).
  Sampled replies (temperature above 0 with a `seed`) are reproducible alone, and beside other
  requests keep their distribution but not their tokens: speculative sampling's tokens depend on the draft schedule,
  and a slot's drafts depend on how many slots share the cycle (an engine limitation). Tested with Q4_K_M across
  OpenAI chat and Anthropic Messages, streamed or not, with and without tools, 2 to 4 at once, an 8k-token prompt
  arriving while three others decode, follow-up turns, a client that disconnects mid-stream, stop strings and
  `max_tokens`: every greedy comparison was identical (45 of 45, also with UD-Q4_K_XL), every sampled reply alone was
  reproducible, and 13 of the 15 sampled replies decoded beside others differed. A 1.6k-token prompt decoded to the
  end of a 2,048-position slot beside three others gave the greedy reply it gets alone, and long prompts (3.8k-5.7k
  tokens) fed in 256-token chunks between other slots' cycles gave the replies of the same prompts fed whole, with q8_0
  and preset D', on Q4_K_M and UD-Q4_K_XL.
- **Scheduling:** requests wait for a free slot in arrival order. A request takes the free slot that can reuse the most
  of its prompt, less what that discards of the slot's last prompt. A slot can reuse a prompt up to one of its
  checkpoints, which lie at the ends of its last prompts, so a conversation's next turn goes back to its own slot, and a
  new conversation takes an empty slot before it evicts another one. A new conversation that begins like another slot's
  (the same system prompt and tools, or a fork) does not read that part again: the engine copies the cache rows on the
  GPU and takes the state from a checkpoint it saved there (`MK_SLOT_SHARE`). Agents that start at the same moment wait
  until the first one has read the shared part. A conversation whose client changed its earlier history (a tool result
  cleared, a block moved) keeps its slot too, though it may start over there: the prompt still holds the slot's last
  message and a reply to it. When every free slot holds another conversation, the one that is cheapest to lose makes
  room: the tokens it would have to read again, times 300 / (300 + the seconds since its last reply). After five minutes
  a conversation counts half, after an hour a thirteenth: one five times as long as another that finished a minute ago
  outlasts it for up to 25 minutes of waiting. An agent's main conversation that waits for its subagents is safe only
  while another slot is free and empty or cheaper to lose, so give `--agents` a slot for it, one for each subagent that
  runs at once, and one more for clients' short requests (titles). While slots decode, a waiting prompt is fed 256 rows
  per cycle, right before their step (`MK_PF_MIX`; 0: `MK_PF_CHUNK` [512] tokens between the cycles, 0 = the whole
  prompt), so they keep decoding, slower, while a long prompt is read. Prompts that one such chunk completes are read
  one after the other, at most one per slot, before the replies go on: the last of several agents that send at once
  starts sooner, and a running reply pauses once for all of them; with no slot decoding, a prompt is fed 4,096 tokens
  per call (`MK_PF_SOLO`; one slot: whole). When several wait, the one with the fewest tokens left goes first (a short
  request does not wait for a long prompt's whole feed), unless one was passed over for as many tokens as it has left:
  that one goes on to its end, so no prompt waits longer than its own feed takes. The order changes no output (each
  slot's rows do not depend on what runs beside it). A stop string, `max_tokens`, `t_max_predict_ms` or a client that
  disconnects takes a request out of the next cycle; a client that leaves while its request waits is dropped from the
  queue, and one that leaves while its prompt is fed stops it at the next chunk: the next cycle's, or, for a prompt fed
  in a call of its own (no slot decoding), the engine's next 1,024-token chunk inside the call (`mk_cancel`). The slot
  keeps what was fed, so the same prompt sent again goes on from there. A request that arrives while a long prompt is
  read alone waits for the call in progress, about 2 s, not for the prompt's end.
- **Refused or off:** image and video input and the presence / frequency penalties get a 400 that names `--agents` (slot
  prompts are token ids; slots sample with temperature, top_p, top_k, min_p and seed), and `--mmproj` is ignored. The
  single-conversation cache features are off: side requests, parked and saved conversations, pinned checkpoints and the
  `--ck-*` checkpoints (each slot keeps `MK_SLOT_CK` [2] checkpoints of its own, and all of them share `MK_SLOT_SHARE`
  [2] at the ends of system prompts). The keep-warm window starts when every slot is idle. Prefill chunks are 1,024
  tokens (`MK_PF_CAP`, unless set).
- **Monitoring:** each request logs the three lines of a request without `--agents`; its prompt line names its slot and
  what that slot shared with the prompt (`the prompt matches 9,126 of the 12,053 cached tok in slot 2: resumed at the
  checkpoint at 9,056, after 1.30 s in the queue`, or `the first 12,032 tok copied from another slot`), its reply line
  the draft acceptance of its own cycles (an engine library before `mk_slot_stats`: tok/cycle only). There is no status
  line. `GET /slots` lists every slot with its state (`idle`, `prefill`, `decode`), its request, prompt, cached and
  decoded tokens and the prompt tokens left (`?fail_on_no_slot=1`: 503 when a new request would wait). `/props` has
  `total_slots` N and an `agents` block in `engine`; in `/metrics`, `requests_processing` counts the requests in slots,
  `requests_deferred` those waiting for one, `decode_cycles` the engine cycles of all slots together, and the draft
  counters each slot's drafts.

### Speed with several agents

Four agents at once (Q4_K_M, `--agents 4 -d 7 --kv q8`, RTX 3090) decode 517 tok/s in total on short coding prompts, 447
tok/s with ~23k tokens of code as context for each and 298 with as much prose; one agent alone ran 245 tok/s on short
prompts, which depends on how many sampled drafts it accepts. Exact mode (`MK_EXACT=1`, the `--agents` default) costs
nothing measurable, and open-jet's own server running the same engine library measures the same within run-to-run noise.
Numbers and method: [BENCHMARKS.md](BENCHMARKS.md#parallel-agents).

A prompt that arrives while others decode is fed beside their cycles (`MK_PF_MIX`), so they keep going: a ~20k-token
prompt got its first token after 12.9 s while the other request decoded at 15.7 tok/s. Feeding it whole instead
(`MK_PF_MIX=0 MK_PF_CHUNK=0`) gets the first token about 30% sooner, but the other request all but stops meanwhile (0.6
tok/s).

## APIs and endpoints

| route | what |
|---|---|
| `POST /v1/chat/completions` (also `/chat/completions`) | OpenAI chat completions, streamed or not |
| `POST /v1/messages` | Anthropic Messages API, streamed or not |
| `POST /v1/responses` (also `/responses`) | OpenAI Responses API, stateless, streamed or not |
| `POST /v1/messages/count_tokens`, `/v1/responses/input_tokens`, `/v1/chat/completions/input_tokens` | the prompt's token count (`input_tokens`), without generating; a request its generation route refuses before rendering (unsupported fields, wrong types) is a 400 here too (sampling values and `max_tokens` are checked when generating) |
| `POST /tokenize`, `/detokenize`, `/apply-template` | llama-server's: token ids, text, the rendered prompt |
| `GET /health` (also `/v1/health`) | 503 `Loading model` until the model is loaded, then 200 `{"status": "ok"}`; a `HEAD` of it (or of any GET route) the same without the body |
| `GET /v1/models` (also `/models`) | the one model, with llama-server's `meta` (`n_ctx`, file size, `n_embd`); with an `anthropic-version` header, in the shape of Anthropic's Models API |
| `GET /props` | llama-server's fields plus an `engine` block ([Monitoring](#monitoring)) |
| `GET /slots` | one slot, `is_processing` (`?fail_on_no_slot=1`: 503 while busy); with `--agents`, every slot and its state |
| `GET /metrics` | Prometheus text, always on |

The model is the GGUF the server loaded; its id in `/v1/models` is the file name (`GET /v1/models/<id>` answers
Anthropic's clients only; the OpenAI SDK's `models.retrieve` is a 404). The `model` field of a request is
not checked (it shows on the console), so a client may send any name. API keys are checked only when the server has one
(`--api-key`, [Security](#security)); without it, clients that insist on a key can send any value.

llama-server's other routes (`/completion`, `/v1/completions`, `/v1/embeddings`, `/infill`, `/v1/rerank`, audio,
LoRA adapters, `POST /slots` for slot save / restore, `POST /props`) and OpenAI's `/v1/responses/compact` answer 501
naming the route, so a client sees "not supported" rather than a bare 404; any other path is a 404.

### OpenAI chat completions

The reference route: the other two APIs are translated into a chat request and generated by the same code, so they
share the cache, side requests and parking, and a greedy reply through `/v1/messages` is the same as through
`/v1/chat/completions`. Prompts are rendered with the chat template stored in the GGUF (jinja2), with
OpenAI `tools`, `chat_template_kwargs` and the controls in [Request features](#request-features). The reasoning comes
back as `reasoning_content` (streamed too), Qwen's XML tool calls as structured `tool_calls`. `max_tokens`,
`max_completion_tokens` and llama-server's `n_predict` all set the reply's limit; without one, the reply runs to its end
or to the context's. A `developer` message (OpenAI's newer name for a system message) is a `system` message for every
template without GPT-OSS's `<|channel|>`, as llama-server maps it. `usage` reports
`completion_tokens_details.reasoning_tokens`. A reply cut by its limit inside a character whose bytes span tokens ends
before that character.

### Anthropic Messages API

`POST /v1/messages` (streamed or not) and `POST /v1/messages/count_tokens`, as Claude Code and the Anthropic SDKs use
them; the request is translated to a chat request, as llama-server does.

- **`system`**: a string or text blocks, joined by blank lines. Claude Code's per-request billing header `cch=` value is
  normalized as in llama-server, so its long system prompt is reused.
- **Messages** of the roles `user`, `assistant` and `system`. Claude Code 2.1 sends its environment as a system message
  after the first user message; with a template that takes a system message only at the start (Qwen's), it is rendered
  as a user message in its place, where llama-server answers the template's 400. A request that ends with an assistant
  message (Anthropic's prefill) gets it rendered as a finished turn, and the reply is a new turn, not its continuation
  (a one-time console warning).
- **Content blocks:** `text`, `image` (base64), `thinking` (the turn's reasoning), `tool_use`, `tool_result` (tool
  messages, placed before the rest of their user message), `document` with a plain-text or content source (title,
  context and text, as text), `search_result` (title, source and text, as text). A `tool_result`'s `tool_reference`
  (a client's tool search) names its tool: every tool of the request is offered from the start, `defer_loading` or not.
  Other blocks (PDF documents, server tool blocks, ...) are skipped, as llama-server does, with a one-time console
  warning per kind.
- **`tools`**: each becomes a function with its `input_schema`; Anthropic's typed tools too (`bash_*`, `text_editor_*`,
  `web_search_*`, ...: as in llama-server, a call to one comes back as a `tool_use` block for the client to run).
  `tool_choice` auto / none (any / tool: 400, they need constrained sampling), `disable_parallel_tool_use`.
- **Generation:** `max_tokens` [4096, as llama-server], `temperature` / `top_p` / `top_k`, `stop_sequences` (matched
  outside the thinking only, as Anthropic's API does; the chat route's `stop` matches in the reasoning too, as
  llama-server). `max_tokens` 0 processes the prompt for the cache and returns an empty reply (Anthropic's cache
  pre-warming; a 400 with `stream`, `thinking` `enabled` or an output format). The next request with the same system
  prompt and tools resumes at their end; a longer conversation that was cached is parked meanwhile (one that
  `--park-mib` has no room for stays, and the pre-warm then leaves nothing to resume).
- **Thinking:** `thinking` `enabled` or `adaptive` turns it on; `disabled`, `between_tools` or absent turns it off
  (absent: as Claude 4.8 and earlier; later Claude models think by default); `chat_template_kwargs` win. So
  `--chat-template-kwargs '{"enable_thinking": ...}'` and Qwen's soft switches do not reach `/v1/messages`
  ([Thinking](#thinking)). `budget_tokens`, a whole number above 0 (else a 400), lowers [the thinking
  cap](#the-thinking-cap) for the request; with `--think-cap off` it is not enforced (the console warns once). The
  thinking's text is always sent, also with `display` `omitted` (Claude Code asks for that). Earlier turns' thinking
  blocks that a client sends back (Claude Code does) stay in the prompt: Qwen3.8's template keeps them unless
  `preserve_thinking` is false (`--chat-template-kwargs '{"preserve_thinking": false}'` drops those before the last user
  message).
- **Effort:** `output_config.effort` (Claude Code's `/effort`) sets the template's reasoning effort while thinking is
  on: `low` and `medium` as named, `high` (what Claude Code sends by default), `xhigh` and `max` as `xhigh`, the
  template's default, so a default session's prompt is the one it gets without the field. It wins over a
  `chat_template_kwargs` `reasoning_effort`, as the chat route's top-level `reasoning_effort` does. A level set by a
  message inside the conversation (that message's `output_config`, a beta) is ignored with a one-time console warning:
  the template states the effort at the start of the prompt, so another level would process all of it again.
- **Message threads** (a beta; the SDKs' thread helper and tool runner use them): the server stores no conversations. A
  request that creates a thread is answered as any other; one that continues a thread, which holds only the new
  messages, is Anthropic's 404 `thread_not_found`, on which the SDKs send the whole conversation again. That 404 is
  routine, one for each later turn: it has no console line, and `/metrics` counts it as a request, not as a bad one.
- **Fields the server does not act on:** `output_format`, `output_config`'s format, `context_management` and
  `container` are accepted with a one-time console warning (clients send some of them on every request): a
  structured-output request gets plain text here, where `response_format` on the chat route is a 400.
- **Replies:** content blocks `thinking` (with a signature nothing checks: clients take a block without one as unsigned
  and do not send it back as thinking), `text` and `tool_use` (parsed `input`);
  `stop_reason` `end_turn`, `max_tokens`, `model_context_window_exceeded` (the reply reached the end of the context
  before its `max_tokens`, as Anthropic's API reports it; the OpenAI routes say "length" for both), `stop_sequence`
  (with `stop_sequence`) or `tool_use`; `usage` with `input_tokens` (prefilled), `cache_read_input_tokens` (reused from
  the cache), `output_tokens` and `output_tokens_details.thinking_tokens`.
- **Streams:** `message_start` and `ping` when the prefill starts (with images to encode, when they start encoding),
  `ping` again whenever nothing went out for 10 s ([Streaming](#streaming-and-tool-calls)),
  `content_block_start` / `content_block_delta` (`thinking_delta`, then `signature_delta` at the block's end,
  `text_delta`, and `input_json_delta` pieces of each tool call's input as it is generated) / `content_block_stop`,
  `message_delta`, `message_stop`; an error after the start is an `error` event.
- **Errors** in Anthropic's shape: `{"type": "error", "error": {"type": "invalid_request_error", ...}, "request_id":
  ...}`, on `/v1/messages` and on `GET /v1/models` with an `anthropic-version` header, the 503 while the model loads
  included. Every answer to these requests has its id in the `request-id` header. The one exception is the 503 past
  `MK_MAX_CONNECTIONS`: it goes out before the request is read, in llama-server's shape and without an id.
- **`GET /v1/models`** and `/v1/models/<id>` with an `anthropic-version` header (the Anthropic SDKs send it): the one
  model as Anthropic's Models API describes it, with `max_input_tokens` (the context) and `capabilities`. The list is
  empty for the page after or before that model (`after_id`, `before_id`) and for `lifecycle[]` values without `active`.

### OpenAI Responses API

`POST /v1/responses` (streamed or not) and `POST /v1/responses/input_tokens`, as Codex CLI uses them. The server is
stateless: no response is stored, so a client sends the whole conversation every time (`store: false`, as Codex does),
and `previous_response_id`, `conversation`, `background`, stored `prompt`s and `item_reference` items are a 400. The
request is translated to a chat request and generated by the same code, with the same reuse, side requests and parking
(console lines `#N responses ...`).

- **`input`**: a string (one user message) or items: messages (roles `user`, `assistant`, `system`, and `developer`,
  read as system; parts `input_text`, `output_text`, `refusal`, `input_image` with a base64 `data:` URL; `input_file`
  and `file_id` images: 400), `reasoning` (its `reasoning_text` content, else this server's `encrypted_content`, else
  its summary: the turn's reasoning), `function_call` / `custom_tool_call` and their outputs (an output may hold images,
  as Codex's `view_image` returns). `instructions` and the leading system / developer messages become one system message
  (their trimmed texts joined by newlines, as Qwen's templates merge them); a later one is rendered as a user message
  in its place. The items of one assistant turn (reasoning, text, calls) become one assistant message, so the turn
  renders as it was generated and turn N's prompt is the start of turn N+1's: Codex's turns and `codex exec resume`
  follow-ups reuse the whole conversation. Other item types (`web_search_call`, ...) are skipped with a one-time console
  warning.
- **`tools`**: `function`; `namespace` (its functions under their plain names; a call to one gets its `namespace` back);
  `custom` (free-form input: offered as a function with one string parameter `input`, and the call comes back as a
  `custom_tool_call`). Tools the server would have to run itself (`web_search`, `file_search`, `mcp`, ...) are not
  offered to the model (console warning; Codex always sends `web_search`). `tool_choice` auto / none (`required`, a
  named or an allowed tool: 400), `parallel_tool_calls`.
- **Generation:** `max_output_tokens`, `temperature` / `top_p` (and the chat request's `top_k`, `min_p`, `seed`,
  penalties, `chat_template_kwargs`), `reasoning.effort` (as `reasoning_effort` below), `text.format` text only (JSON
  schema / object: 400), `include` (`message.output_text.logprobs` and `top_logprobs`: 400). `store`, `metadata`,
  `prompt_cache_key`, `user`, `safety_identifier`, `service_tier`, `truncation` and `max_tool_calls` are accepted;
  `text.verbosity` and reasoning summaries are not generated (console warning).
- **Replies:** a `response` object whose `output` holds `reasoning` (the thinking, trimmed, as `reasoning_text` content;
  `summary` empty; with `include: ["reasoning.encrypted_content"]` also `encrypted_content`, the same text compressed:
  not secret, it brings the reasoning back from clients that return only that), `message` (`output_text`) and
  `function_call` / `custom_tool_call` items; `status` completed, or incomplete with `incomplete_details.reason`
  max_output_tokens; `usage` with `input_tokens` (the whole prompt), `input_tokens_details.cached_tokens` (reused),
  `output_tokens` and `output_tokens_details.reasoning_tokens`. All of a request's `encrypted_content` together may
  inflate to at most what the model's full context could hold (its GGUF context length times its longest token, read as
  at most 1,048,576 tokens of 1 KiB), else a 400 (a damaged one counts what it inflated before failing, then its summary
  is used); what it inflates to counts toward `MK_MAX_INFLIGHT_MB` with the body (past it a 503 with `Retry-After`,
  unless no other request holds any).
- **Streams:** `response.created` and `response.in_progress` when the prefill starts (a refused request gets its HTTP
  status instead; with images or video to encode, when they start encoding), `response.in_progress` again whenever
  nothing went out for 10 s ([Streaming](#streaming-and-tool-calls)), then per output item
  `response.output_item.added`, `response.content_part.added`, its deltas (`response.reasoning_text.delta`,
  `response.output_text.delta`, `response.function_call_arguments.delta` as the call is generated; a custom tool's
  input whole at its end), the done events and `response.output_item.done`, and last
  `response.completed` (or `response.incomplete`) with the usage; every event has its `sequence_number`. An error after
  the start is `response.failed` (code `server_error`; `invalid_prompt` for a request found invalid then).
- **Errors** in OpenAI's shape: `{"error": {"message": ..., "type": "invalid_request_error", "param": null, "code":
  null}}`.

### Token counts and llama-server's tools

These do not generate and do not wait for a running request (except to encode images): `POST /tokenize` (`content`: a
string, or strings and ids; `with_pieces`, `parse_special` [true] and `add_special` [false, the first string only], as
in llama-server), `/detokenize`, `/apply-template` (the rendered prompt), and the three token-count routes, which render
the prompt exactly as a generation request would (template, tools, images as their tokens) and return
`input_tokens`. Each count logs a console line without a request number (tokens, messages, tools, ms).

## Request features

### Streaming and tool calls

Streams follow each API's event format (above). A stream opens (status 200, its headers and first event) when the
prompt's images start encoding or its prefill begins, not at the first token: on `/v1/chat/completions` with the
`{"role": "assistant", "content": null}` chunk, on `/v1/messages` with `message_start` and a `ping`, on `/v1/responses`
with `response.created` and `response.in_progress`. A stream that has sent nothing for 10 s gets a keep-alive, while the
prompt is processed (image encodes, a long prefill) and while generated text is held back (a call to a function that was
not offered, a value that goes out whole at its end: below): an SSE comment line (`: keep-alive`) on chat (with
`return_progress` the prefill's `prompt_progress` chunks come instead), a `ping` event on `/v1/messages`,
`response.in_progress` on `/v1/responses` (with the output items so far); clients and proxies with a read timeout drop a
silent stream (Codex after 300 s). The other events are those of a stream without them. What is refused before the
opening (bad parameters, a prompt longer than the context, the 503s) is an HTTP error with its status; a failure after
it is the stream's last event ([errors](#errors-cancels-and-disconnects)). A request waiting for the engine (with
`--agents`, for a free slot) sends nothing until its prompt starts.

Tool calls are parsed as the model writes them:

- The calls start at the first `<tool_call>` whose `<function=NAME>` names an offered function (whitespace allowed
  between), or any other function when the call is complete (below): the client gets the call and can
  answer that there is no such tool. Any other `<tool_call>` before that, one quoted in prose or a call to another
  function left open, is `content` like the text around it. A stream holds a call to another function back until its
  closing tags, a new `<tool_call>` or the reply's end decides which it is.
- A `<tool_call>` may hold several `<function=NAME>`...`</function>`: each is a call of its own, to an offered function
  or not. A call is complete at `</function>` and `</tool_call>`, or at `</function>` and the next call's
  `<function=NAME>` (whitespace allowed between). A stream holds such a next call back until it is complete when its
  function was not offered.
- A parameter's value ends at a `</parameter>` that more of its call follows: the end of the call, or any
  `<parameter=NAME>`, whitespace allowed between. NAME need not be in the function's schema: a parameter the model makes
  up is an argument of its own, which the client can refuse, and the one before it stays as written. Any other
  `</parameter>` is the value's text, so a file that holds the tag arrives whole. The format has no escape: a value that
  holds `</parameter>` right before one of those still ends there. Of several `</parameter>` in a row there, the first
  ends the value and the others are dropped: the console names the argument, as a value that really ends in the tag
  loses it. A new call's head (`<tool_call>` and the `<function=NAME>` of an offered function) after a `</parameter>`,
  or after one of the closing tags behind it, ends the value too, and leaves its call open. A parameter given twice
  keeps its last value. The console also names each returned argument that still holds a closing tag right before a
  `<parameter=` or `<function=`, without its text: a call the model wrote wrong, or a text that quotes one.
- A call counts only when it is complete: one cut by `max_tokens` or a stop string, or left open at the end of the
  reply, is returned as text at the end of `content`. Complete calls before it are still returned; `finish_reason` is
  "length" after `max_tokens`, and also when the reply has complete calls and a call that was started (its function name
  written) and never completed, however the reply ended (the end of generation or a stop string inside it, or a new
  `<tool_call>` before its closing tags), so a client that runs the complete calls sees that the reply is cut (Anthropic
  `max_tokens`, Responses `incomplete`); else "tool_calls" after complete calls and "stop" without them.
- A parameter's value is typed by the JSON types its schema allows, as llama.cpp's qwen3-coder parser types it
  (`type`, a type list, `anyOf` / `oneOf`, `allOf`, `enum`, `const`, a `$ref` into the tool's `parameters`; a parameter
  without a schema, or one llama.cpp cannot read: any type): only a string, the text (an `Optional[str]` value `1234`
  stays `"1234"`); no string, JSON (the text when it is not JSON); a string or others, JSON only when the whole value
  is one of the others (an object, an array, a number, `true` / `false`, `null`; so `null` becomes null where the
  schema allows it), else the text. `NaN`, `Infinity` and a number past a float's range (`1e400`) are not JSON: text.
- Streams send each call as it is generated, as OpenAI and llama-server do: a `delta.tool_calls` entry with `index`,
  `id`, `type` and `function.name` (`arguments` "") once the function name is complete, then entries with `index` and
  pieces of `function.arguments`. A string value goes out as it is generated (JSON-escaped), other values whole at
  their end, decoded as in the non-streamed reply (a value that may be a string or another type: at its end, unless
  its first character already rules the others out); the closing brace comes when the call is complete. The pieces
  of a complete call add up to the non-streamed reply's `arguments` byte for byte (a parameter the model gives twice:
  both values are sent, and a JSON parser keeps the last, as the reply does).
- A call the stream started that is then cut (`max_tokens`, a stop string) or left open keeps arguments that are not
  valid JSON, its markup is not repeated as `content`, and `finish_reason` is "length" / "stop" as without streaming.
  A client should check `finish_reason` / `stop_reason` before it runs a call: an SDK that parses partial JSON
  (Anthropic's stream accumulator) shows such a call as a `tool_use` block with the input parsed so far (`{}`), where
  the non-streamed reply has the markup as text; the OpenAI SDK's `stream()` helper raises `LengthFinishReasonError` on
  "length", as it does against OpenAI.
- Text the model writes after a complete call (between calls or after the last) is not returned: a reply with calls
  carries the calls (Qwen3.8's template tells the model not to write there). The console logs how many characters were
  dropped.
- A call the model writes inside its thinking is a draft: it stays reasoning text and is not returned as a call. One
  exception, on all three APIs: the model ends its reply without a `</think>`, right after complete calls to offered
  functions (one or several in a row, with only whitespace between and after them). All of those are returned after the
  reasoning (in a stream too, where their markup has already gone out as reasoning), with the `finish_reason` of any
  tool call; the first of them only with `parallel_tool_calls: false`. A reply that `max_tokens`, `t_max_predict_ms` or
  a stop string ends there has no such calls, and the row of returned calls starts behind one whose text holds the head
  of another call to an offered function (a quoted call cannot be told from a draft left open). The console logs what
  was returned, and how many complete calls right before were not.
- `parallel_tool_calls: false`: no call is started after the first complete one. `tool_choice: "none"`: the tools stay
  in the prompt and calls come back as text, as in llama-server.

### Thinking

Qwen3.8 thinks before it answers unless told not to. The controls, strongest first:

| control | effect |
|---|---|
| `chat_template_kwargs`: `enable_thinking`, `reasoning_effort`, `preserve_thinking` | handed to the template as given (a top-level `reasoning_effort` level replaces theirs: below); `null` counts as left out, so the controls below decide (llama-server hands it to the template, which reads an `enable_thinking` of `null` as thinking on without the effort's instruction, a `preserve_thinking` of `null` as `false`, and refuses a `reasoning_effort` of `null`); `enable_thinking` and `preserve_thinking` are `true` or `false`: another value, such as `"false"` or `0`, is a 400 naming the field (llama-server refuses a string `enable_thinking`, and the template would read either like `null`) |
| Anthropic `thinking` | `enabled` / `adaptive`: on; `disabled`, `between_tools` or absent: off |
| `reasoning_effort` (OpenAI's top-level field; Responses `reasoning.effort`) | a level wins over `chat_template_kwargs`' `reasoning_effort`, as in llama-server v1.0.0; `none` turns thinking off (unless `chat_template_kwargs` turn it on), as in llama-server; `minimal` = `low`; `max` / `ultra` (Codex's) = `xhigh`, with a console note; `high` = `xhigh` under a template that refuses `high` and takes `xhigh` (Qwen's original template; checked once at load), with a console note; others (`low`, `medium`, `high`, `xhigh`) go to the template, which may refuse one ([Chat template](#chat-template)) |
| Qwen3's soft switches | a last user message (else a leading system message) that ends in `/no_think` or an empty `<think></think>`, or a trailing assistant message that is one, turns thinking off for that request; `/think` turns it on. `/think` and `/no_think` count as a word of their own, at the text's start or after whitespace (`please /think` switches; a path or URL ending in `src/think`, `./no_think` or `http://x/think` does not), with only whitespace after them. The prompt keeps the text as sent. Qwen3.8's template ignores them; the server applies them. A switch changes the start of the rendered prompt (the effort line), so that request re-reads the whole conversation |
| `--chat-template-kwargs '{"enable_thinking": false}'` (`MK_CHAT_TEMPLATE_KWARGS`) | server-wide defaults under every request's own, for clients that cannot send `chat_template_kwargs` (keys: `enable_thinking`, `preserve_thinking`, `reasoning_effort`; others, and an `enable_thinking` or `preserve_thinking` that is not `true` / `false` / `null`, are refused at startup; `null` counts as left out) |
| nothing | the template's default: Unsloth's Qwen3.8 template thinks, at `xhigh`, its highest effort (it knows `low`, `medium` and `xhigh`, and reads `high` as `xhigh`) |

Where the thinking goes: `--reasoning-format` / a request's `reasoning_format` (llama-server's option, `auto` by
default). `auto` and `deepseek` return it as `reasoning_content` (streamed too); `none` leaves it in `content` as
generated (with the `<think>` the prompt opened it with, then `</think>` and the answer); `deepseek-legacy` does both (a
stream sends it in `content` only, as llama-server). `/v1/messages` replies keep their thinking blocks.

### The thinking cap

Thinking and answer share the reply's `max_tokens`, and now and then a thought does not end: the reply then stops at its
limit without an answer or a tool call, and the client gets nothing for minutes of work. `--think-cap` (`MK_THINK_CAP`)
ends such a thought and lets the model act on what it has:

| `--think-cap` | a reply's thinking is cut |
|---|---|
| `auto` (the default) | when an eighth of the reply's limit is left: with `max_tokens` 32768, after 28,672 tokens. A request without a `max_tokens` has the rest of the context as its limit, and its thinking is cut after 65,536 tokens at most. A limit under 1,024 tokens: never |
| a number, such as `16384` | after that many tokens, or when an eighth of the reply's limit is left (a limit of at least 1,024), whichever comes first: a request with a smaller limit does not end inside its thinking either |
| `off` (or `0`) | never |

A request that carries a thinking budget of its own (`thinking.budget_tokens` on `/v1/messages`) is cut at the smaller
of the two. The console's start lines name the cap in force, and so does `/props` (`engine.think_cap`).

At the first line's end past the cap (after 128 tokens without one, wherever a character ends) the server feeds the line
`OK, I should stop here and answer from what I've worked out.` and `</think>`, and the model goes on with its answer or
its tool call. The line is part of the reasoning the client gets, and its tokens count in the usage, as they are in the
context. A greedy reply is cut at the same token at every draft depth. A reply whose thinking ends before the cap is the
one it is without a cap, token for token. Where the line would leave no room for an answer nothing is cut. It works the
same with `--agents`. A `presence_penalty` or `frequency_penalty` holds from the first token after the cut, and
counts the line's tokens as the reply's.

Which number: of 1,890 replies of a coding agent with `max_tokens` 32768, 8 think until the limit and return nothing.
Cut at 16,384 or 8,192 tokens, each of them goes on with its tool call; 16,384 also cuts 6 replies that would end by
themselves, 8,192 cuts 24. Hard questions can need 17,000 to 30,000 tokens of thinking, so the default waits for the
reply's own limit.

### Stop strings

`stop` (a string or a list; at most 64 strings of at most 1,024 characters; empty ones are dropped). As in
llama-server they are matched on the whole generated text, reasoning and tool-call markup included (`stop_sequences`
on `/v1/messages`: from the end of the reasoning on): the reply ends before the first stop string to complete, token by
token (a shorter one that completes first wins over a longer one that started earlier), with `finish_reason` "stop"
("tool_calls" when complete calls came before it, "length" when it also cut a call started after them:
[Streaming and tool calls](#streaming-and-tool-calls)). A stream
holds back text that could be the start of a stop string until the next token decides it. Tokens the engine accepted in
the same cycle after the stop (MTP drafts) are dropped; the next request continues from the reply that was sent (the
reuse finds the divergence, as after `max_tokens`).

### Sampling

Absent values default to Unsloth's thinking-mode preset for Qwen3.8: `temperature` [1.0], `top_p` [0.95], `top_k` [20],
`min_p` [0]; `--temp`, `--top-p`, `--top-k` and `--min-p` change these defaults (a request's own values still win).
`top_k` runs 1..32 (<= 0 means 32, the engine's maximum; above 32 is clamped with a one-time warning; `--top-k` above
32 is refused at startup).
`seed` (absent or negative: a random one per request), `presence_penalty` / `frequency_penalty` (-2..2, vLLM's
semantics: over the tokens generated in this response). `repetition_penalty` and vLLM's fields for constrained output
(`guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`, `structured_outputs`) are ignored, with a warning in
the console the first time; `response_format` and `json_schema`, OpenAI's and llama-server's, are refused. Temperature 0
is greedy, and greedy replies are the same at any draft depth; sampled replies keep the distribution of sampling
without drafts ([BENCHMARKS.md](BENCHMARKS.md) has the tests).

Request fields the engine cannot honour are a 400 naming the field, never ignored silently (`/v1/messages` aside:
[Anthropic Messages API](#anthropic-messages-api)): `n` / `n_cmpl` > 1, `logprobs` / `top_logprobs` / `n_probs`,
`logit_bias`, `response_format` other than `{"type": "text"}`, `json_schema`, `grammar`, `tool_choice` other than "auto"
/ "none" (forcing a call needs constrained sampling), legacy `functions`, `ignore_eos`, audio output,
`add_generation_prompt: false` / `continue_final_message`, llama-server's `id_slot` other than 0 / -1 (the server picks
it) and `n_indent`, and llama.cpp's other samplers (`mirostat`, `typical_p` / `typ_p`, `tfs_z`, `xtc_probability`,
`dry_multiplier`, `top_n_sigma`, `dynatemp_range`, `min_tokens`) unless they have their "off" value (llama.cpp's web UI
sends them all). `samplers` (names, or a string of their letters) is accepted only when it asks for what the engine
does: top_k, top_p, min_p and temperature in llama.cpp's default order (others in their default places, penalties first
when one is set), e.g. the web UI's "edkypmxt". A body that is not a JSON object (or not in UTF-8: UTF-16 and UTF-32 are
refused, as RFC 8259 asks), non-numeric sampling values and a missing `messages` array are 400s too, and so is a tool
that is not an object whose function (wrapped or flat) is an object with a non-empty string `name` and `parameters`
absent, null or an object (Anthropic: `input_schema`; the Responses API's tools too), checked before the prompt is
rendered, and a `stream` that is not `true`, `false` or `null`. A lone UTF-16 surrogate in a request body (a
`\ud800`-`\udfff` escape without its pair, or its raw UTF-8 bytes: JS clients send them when they cut a string inside a
pair) is replaced with U+FFFD, as a JS client's UTF-8 encoder would, and the request runs (a one-time console warning).
The same goes for one written as an escape inside JSON text in a string (a tool call's `arguments` in the history, as a
client got them back) and for one the model writes as an escape in a tool-call parameter that is JSON (an array, an
object): the history renders, the stream's events encode.

Handled by the server: llama-server's `return_progress` (a stream gets `prompt_progress` chunks while the prompt is
processed: `{"total", "cache", "processed", "time_ms"}` with a `{"role": "assistant", "content": null}` delta, at the
start, about every 0.5 s and at the end, as llama-server's web UI shows them), `timings_per_token` (a stream's chunks
carry the `timings` so far; a finished reply's `timings` also have `draft_n` and `draft_n_accepted`, its drafts and the
accepted ones, when it had any), `t_max_predict_ms` (past it, the reply ends at the next token with a newline,
`finish_reason` "length", as in llama-server) and `stream_options.include_usage` (a stream's last chunk carries the
`usage`, as OpenAI's). Accepted without effect on the output: `user`, `metadata`, `store`,
`cache_prompt` (the cache is always used), llama-server's `n_keep` / `n_discard` (there is no context
shift: a prompt too long for the context is a 400), `response_fields` / `return_tokens` (they shape llama-server's
`/completion` replies only), `n_cache_reuse`, `sse_ping_interval`, `verbose`, and other bookkeeping fields.

### Chat template

The template stored in the GGUF renders every prompt; a GGUF without one gets ChatML, as in llama-server.
`--chat-template-file PATH` (the file's text, UTF-8; CRLF line ends are read as LF, as llama-server on Windows reads
them) or `--chat-template TEMPLATE` (the Jinja source itself, or `chatml`) replaces it everywhere: chat and Anthropic
requests, `/apply-template`, token counts and `/props` `chat_template`; the last of the two options given wins
(`MK_CHAT_TEMPLATE_FILE` in the launchers). The server does not start (it exits before it opens the port) when the file
cannot be read, the template does not compile, or it fails on a short conversation (system, user, assistant, user). The
template in use (the GGUF's too) is also rendered on that conversation with `--chat-template-kwargs` at load: when it
fails, the console warns that requests like it get a 400 (the server starts). Use: a fine-tune of the same model whose
GGUF ships Qwen's original template, which answers a second system message or a turn without a user query with a 400;
Unsloth's template (the one in its Qwen3.8-27B GGUFs) takes both. (The original refuses the reasoning effort "high" too:
a request's `reasoning_effort` "high" is rendered as "xhigh", its highest, under a template that refuses "high" and
takes "xhigh", found once at load; a `chat_template_kwargs` "high" reaches it as sent.) (A `developer` message is a
system message under any template without `<|channel|>`.)

### Images

With `--mmproj <mmproj GGUF>` (projector `qwen3vl_merger`, e.g. Unsloth's `mmproj-BF16.gguf`; the launchers pass it when
they find it) the server accepts OpenAI `image_url` parts, Anthropic `image` blocks and Responses `input_image` parts,
base64 only (`data:` URLs; Anthropic's base64 source; no remote URLs), and `/props` reports `modalities.vision`. The
vision tower runs on the CPU, so the encoder takes no GPU memory (an image's tokens take KV cache positions, as text
does). Host memory of the cpu backend with Qwen3.8-27B's tower: ~1.85 GB for its weights (widened to fp32 from the
mmproj's BF16), up to ~1.1 GB of encoder scratch for a 4,096-token image (kept for the next encode), and ~20 KB per
token of every cached image's rows.

```sh
IMG=$(base64 -w0 photo.jpg)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}]}]}'
```

- **The prompt is llama-server's:** a message whose content is a list of parts is flattened llama-server's way (text
  parts joined by newlines, none next to an image or video), with or without images, so Claude Code's text blocks and
  Codex's `input_text` parts are never run together; text that reads `<__media__>` (llama-server's image marker) is
  plain text, only image and video parts become images. Each image becomes `<|vision_start|>`, its rows,
  `<|vision_end|>`, and decoding and preprocessing (stb_image; smart resize to multiples of 32 px within 8 .. 4,096
  tokens, rounding half to even; Pillow's bicubic resize straight to that size, no padding; normalisation) are those of
  the pinned llama.cpp v1.0.0, bit for bit, which resizes Qwen-VL images as Hugging Face's processor does (#27594,
  #30736): the same token counts and pixels as its `llama-server --mmproj` and `--vision-backend mtmd`. (llama.cpp
  b10246 and older pad a bilinear resize, round half up, and merge two images of the same size with no text
  between them into one temporal pair; this server and Hugging Face keep them as two stills.) EXIF orientation is not
  applied (as in llama.cpp; Hugging Face's loader applies it): rotate phone photos before sending them. One thing is not
  llama-server's: transparent areas (next point).
  `--image-min-tokens` / `--image-max-tokens` set the limits (fewer tokens encode faster; without them an mmproj's own
  `clip.vision.image_min_pixels` / `image_max_pixels`, as llama.cpp reads them, else 8 / 4,096). The cpu backend keeps
  its working memory for the next image: about 1.07 GB of RAM after one of 4,096 tokens, less with a lower limit.
- **Transparent areas** of a PNG, GIF or WebP become white, each pixel blended by its alpha, as Qwen's own
  preprocessing, Hugging Face's and vLLM's have it; llama-server drops the alpha channel, which shows the colour under
  it, mostly black: a dark diagram on a clear background comes out black on black. When what is visible is itself nearly
  white (a mean brightness over 215 of 255: a white icon), the background is black. Pictures without transparent pixels
  keep their pixels. `MK_IMAGE_ALPHA=drop` gives llama-server's.
- **Image formats:** PNG, JPEG, GIF (its first frame) and BMP, and WebP where the server has an ffmpeg (the one for
  [video](#video); `MK_IMAGE_WEBP=0` turns it off). The file's bytes decide, not the type the client names. ffmpeg turns
  a WebP into a PNG, with its WebP demuxer and decoder only and no file or network access; a picture over the limits,
  cut off or animated is refused from its header, before ffmpeg starts, and without an ffmpeg every WebP is, with a 400
  that says to send PNG or JPEG. The other formats stb_image reads (TGA, PSD, HDR, PIC, PNM) are refused with a 400:
  their loaders have unfixed memory bugs a crafted file reaches (GHSL-2023-147, -149). So are HEIC and AVIF.
- **Decoding:** a file whose decode would cost more time or memory than its header's size allows is refused (400): a
  JPEG of more than 40 scans or whose scans code the same data twice, a GIF whose first frame's data expands past its
  pixels, a decode that needs more memory than an image of its size ([Limits](#limits)). So is a progressive JPEG that
  is cut off before its end marker (it has no pixels until then). A client that disconnects gets none of its remaining
  images decoded (an image being decoded or encoded finishes first).
- **Aspect ratio:** an image or video frame whose long side is more than 200 times its short side is refused (400)
  from its size, before it is decoded or resized, as Hugging Face's Qwen-VL processor refuses it (llama-server v1.0.0
  takes more): the bicubic resize's memory grows with the long side (~140 bytes per pixel of it), so a ~400 KB PNG of
  1 x 100,000,000 pixels would take ~14 GB.
- **One exception**, where llama.cpp's smart resize breaks its own limit: past an aspect ratio of the token limit
  (4096:1 by default; within 200:1 with a low `--image-max-tokens` / `--video-max-tokens`) it clamps the short side up
  to 32 px after scaling, so a 1,000,000 x 1 PNG of a few KB becomes 64,000 tokens (hours of CPU encoding, ~16 GB).
  Here the long side is cut so that the image gets at most the limit (the cpu encoder; video frames too), and the mtmd
  backend, which resizes inside libmtmd, refuses such an image (400). Every image within the limit keeps llama.cpp's
  size and pixels.
- **Reuse:** an image's placeholder tokens are all alike, so the reused prefix ends at the first image that is not the
  same file (content hash) at the same place. Decoded and encoded images are cached (`--image-cache` [8; the launchers
  32] images between requests, in at most `--image-cache-mb` [2048] MB: an encoded image holds its rows, 20 KB a token,
  80 MB at 4,096 tokens; past either limit the least recently used one is freed; a request holds every image it
  references until it ends, so it may use more).
- **Encode time** (Ryzen 9 5900XT, 16 cores, BF16 mmproj, steady state): 0.51 s for a 448 x 448 image (196
  tokens), 0.78 s for 640 x 480 (300), 3.56 s for 1024 x 1024 (1,024). The first encode after the load costs ~0.5 s
  more, which the server absorbs with a warm-up encode at startup; a new image after the CPU has been idle takes
  ~1.2-1.5 s for 300 tokens while the cores ramp up. The encoder uses every logical CPU but two (`--vision-threads`):
  its workers meet at a barrier after every step, so one other busy thread on a CPU they use doubles the encode time,
  and the keep-warm load is such a thread (a 220-token frame pair took 1.15 s next to it with all 32 threads, 0.65 s
  without it).
- `--vision-backend auto|cpu|mtmd` picks the encoder; the encoder itself and its accuracy are in
  [ENGINE.md](ENGINE.md#images-vision).

### Video

With `--mmproj` and an ffmpeg (`--ffmpeg` / `MK_FFMPEG`: the executable or its directory; else `ffmpeg` on `PATH`;
else the binary of the `imageio-ffmpeg` Python package, which bundles one for Windows, Linux and macOS) the server
takes video clips: llama-server's `{"type": "input_video", "input_video": {"data": <base64>}}` and vLLM-style
`{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` (no remote or file URLs). The containers
read are MP4 / MOV (3GP, M4V), Matroska / WebM, AVI, MPEG-TS, MPEG-PS, Ogg, FLV and GIF (ffmpeg's `-format_whitelist`),
in the codecs of the server's [decoder list](#video-decoders): H.264, HEVC, VP8, VP9, AV1, MPEG-4 Part 2, MPEG-1 /
MPEG-2, Motion JPEG, GIF and Theora by default. Another container or codec is a 400, including DASH manifests, HLS
playlists and concat lists, which would make ffmpeg open other files or URLs. `/props` `modalities.video` says whether
video works in this process; without ffmpeg, or with an older vision library, a video request gets a 400 naming what is
missing. There is no audio.

```sh
VID=$(base64 -w0 clip.mp4)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [{"type": "text", "text": "What happens in this video?"},
    {"type": "input_video", "input_video": {"data": "'"$VID"'"}}]}]}'
```

- **Frames:** ffmpeg decodes the clip (written to a temporary file, `mkvideo*` in the system's temporary folder, read
  with the file protocol only, and removed after the decode; a server killed during one leaves it there) through its
  `fps` filter at `--video-fps` [2, Qwen3-VL's: Hugging Face's video processor samples 2 fps, as llama.cpp does for this
  projector] into RGB24 (`-vf fps=2.000000 -pix_fmt rgb24`), on 4 decoder threads, read as a PPM stream so that no
  ffprobe is needed: frame k is the one at k / fps seconds. Each frame is resized like an image (the pixels libmtmd
  gives a frame of that size); `--video-max-tokens` caps a frame pair's tokens (default: the image limit). A decode that
  takes over 300 s, or a clip ffmpeg cannot read, is a 400. (Hugging Face and llama.cpp v1.0.0 pick and size the frames
  otherwise: 2 fps evenly over the clip from its first frame to its last, at least 4 and at most 768 frames, all of one
  size from a budget for the whole clip, at most 12,288 tokens over its frame pairs, resized with torchvision's /
  ffmpeg's bicubic.)
- **Prompt, Qwen3-VL's** (Hugging Face's Qwen3VLProcessor; llama.cpp's for this projector since #31619): consecutive
  frames merge in pairs into one grid of tokens (Qwen-VL's temporal patch of 2), each after its time as a text, the mean
  of its two frames' times: `<0.2 seconds>`, `<|vision_start|>`, the pair's rows, `<|vision_end|>`, `<1.2 seconds>`,
  ... at 2 fps. An odd last frame is a grid of its own after its own time (the processor pairs it with a copy of
  itself: the same rows). Nothing else marks the clip; the M-RoPE positions of each pair are an image's. (llama.cpp
  b10246 writes `Video:`, a lone first frame and a `[0m5.00s]` text after every 5 s.)
- **Reuse:** each frame or pair is an image to the reuse logic (its key: the clip's hash, the frame rate, the token
  limit and its place), so a follow-up turn reuses the whole clip. Decoded and encoded clips are cached
  (`--video-cache` [2] clips between requests, in at most `--video-cache-mb` [5120] MB: a clip's rows take 20 KB a
  token, so the default keeps one clip as long as the model's whole context of 262,144 tokens, or two of half that;
  past either limit the least recently used clip is freed); a request holds all of its own. A client that disconnects
  stops the decode and the encodes between pairs.
- **Limits:** at most `MK_MAX_VIDEO_FRAMES` [256] frames per request (all of its videos; 128 s at 2 fps), and frames of
  more than `MK_IMAGE_MAX_PIXELS` pixels or an aspect ratio over 200 are refused from their header ([Limits](#limits)).
  A clip whose frames' tokens alone pass the context stops decoding at the first pair that does (the context's 400).

Cost (Ryzen 9 5900XT, BF16 mmproj, 30 threads, steady state; tokens per second of video include each frame
or pair's `<|vision_start|>` / `<|vision_end|>` and the timestamps):

| frames | tokens per pair | encode per pair | tokens per second of a 1-minute clip at 1 / 2 / 4 fps |
|---|---|---|---|
| 320 x 240 | 80 | 0.22 s | 44 / 89 / 177 |
| 640 x 360 | 220 | 0.56 s | 114 / 229 / 457 |
| 1280 x 720 (1280 x 704) | 880 | 2.9 s | 444 / 889 / 1,777 |

A pair's time text is 6 tokens below 10 s, 7 below 100 s, 8 beyond. A 640 x 360 clip at 4 fps encodes at about real
time.

**Live feeds** need no extra API: cut the feed into short segments and append each as a new user message (with the
stream time as a text part) to the conversation you re-send; send "watching" requests with `max_tokens: 1` and drop
their one-token reply, and ask a question whenever you want an answer. Each request then encodes and prefills only the
new segment (the earlier ones are reused up to the checkpoint at the generation prompt), so a tick costs the same at
any stream age. Set `--video-cache` to at least the number of segments in the conversation, or every request decodes
the earlier segments again; cached segments keep their rows (~20 KB per token, bounded by the context: the default
`--video-cache-mb` holds a whole context of them, one feed's; raise it for several feeds at once). When the
context fills, start a new conversation from a summary plus the latest segments (one prefill, no re-encode). Tested
with 3 s segments of 480 x 272 at 4 fps: 10 ticks of 3.7-4.2 s each (3.0 s of encoding), and the model placed a color
change at the right time after 30 s of feed.

#### Video decoders

ffmpeg decodes a clip with the decoders on the server's list only (`--video-codecs LIST`, env `MK_VIDEO_CODECS`;
ffmpeg's `-codec_whitelist`). The default list is what phones, browsers' recorders, screen recorders and GIF makers
give:

```text
h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,mpeg2video,mjpeg,gif,theora
```

H.264, HEVC (H.265), VP8, VP9, AV1, MPEG-4 Part 2 (Xvid, DivX), MPEG-1 and MPEG-2, Motion JPEG, GIF and Theora. The
names are ffmpeg's decoder names, not codec names: for each stream ffmpeg picks the first decoder of its codec that the
build has, and checks that one against the list (it does not try the next). So AV1 needs `libdav1d` (Ubuntu's ffmpeg
picks it) or `libaom-av1` (the imageio-ffmpeg build for Windows has no dav1d). ffmpeg's own `av1` decoder is not on
the list: it works only with a hardware accelerator, which the server does not ask for, so it would parse a client's
bytes and decode nothing (an ffmpeg build with neither of the two decodes no AV1; adding `av1` does not change that). A
clip in any other codec gets a 400 that names the decoder it needs:

```text
video: the prores decoder is not on the server's list (--video-codecs: h264, hevc, vp8, vp9, libdav1d, ...)
```

The list binds every decoder ffmpeg opens for the file, also those its probing would open for the clip's audio and
subtitle streams (ffmpeg refuses them with an error line, and the clip still decodes): audio is never decoded, so no
audio decoder belongs on it. With ffmpeg 6.1 (Ubuntu 24.04) and 7.1 (imageio-ffmpeg, Windows), a clip of each
codec on the list decodes, with AAC, MP3, MP2, Opus, Vorbis or PCM audio too; FFV1, ProRes, PNG, QuickTime RLE, H.263,
Sorenson Spark (FLV1), MS-MPEG-4 and raw video get the 400.

> **Warning: why there is a list.** A decoder is code that parses whatever bytes the client sends, inside an ffmpeg
> process that runs with the server's rights (your account's) and no sandbox. ffmpeg has about 300 video decoders, most
> of them for rare, old or niche formats (game cutscenes, screen capture, video editing) that see little use and less
> testing, and many of ffmpeg's memory-safety bugs (CVEs) have been found in them. A file picks its decoder: inside an
> allowed container such as Matroska any codec can be named, so anyone who can POST to the server (with `--api-key`,
> anyone with the key) can steer a crafted file to any decoder on the list. Every decoder you add puts more of that code
> within their reach. Add only what your clients actually send, and keep your ffmpeg up to date.

**To allow another decoder**, copy the default list and append its name (`ffmpeg -decoders` lists the names; the 400
above names the one a clip needs). For example, for Apple ProRes clips:

```sh
python3 server/mk_server.py ... --video-codecs h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,mpeg2video,mjpeg,gif,theora,prores
# or in the environment, which the launchers pass on (Windows: set MK_VIDEO_CODECS=... before scripts\serve.bat)
MK_VIDEO_CODECS=h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,mpeg2video,mjpeg,gif,theora,prores scripts/serve.sh
```

The list replaces the default one: a decoder you leave out is refused, so a shorter list (`h264,hevc`) narrows it
further. The option wins over the variable. Names are lower case and comma-separated; anything else stops the server at
startup with a message, and a list other than the default is named on the console at startup. The container must be
one of those read too ([Video](#video)); that list is fixed.

## Keep-warm

The driver lowers the GPU's clocks after a few seconds without work, and a reply that starts from there runs its first
~2 s at ramping clocks. After each request (and at startup) the engine therefore keeps a light load on the GPU, a
one-block polling kernel relaunched every 50 ms, for `MK_KEEP_WARM_S` seconds [120; 0 = off]; the next request stops it
within microseconds. The driver keys its power state to utilization, so only a continuous load holds full clocks; the
driver's power settings are left alone. On an RTX 3090: ~165 W while warm against 30-35 W idle; from
idle the clocks take 2.2-2.7 s to come up. An image the request encodes on the CPU re-arms it first, so the GPU stays
warm until the prefill's first launch. `MK_KEEP_WARM_LOAD` changes the load (for measurements;
[CONFIGURATION.md](CONFIGURATION.md)).

## Monitoring

### The console

Every server line on stderr is `[mk-server] HH:MM:SS ...`; the engine's own lines start with `[mk]`. At startup the
console shows the port, the engine's load summary and KV cache, the host cache's limits, the thinking cap and a last
`ready` line (model, context or slots, drafts, exact reuse, vision, the free VRAM; with `--agents`, text only and what
is off); `-v` (`MK_VERBOSE=1`) adds the load's details. A generation request is numbered (`#12`) and logs three lines,
the same with `--agents`:

- **request:** route, stream, the `model` field, prompt tokens, messages, tools, images / videos, thinking,
  `max_tokens`, the sampling used;
- **prompt:** `N cached + M prefilled in s = tok/s` (the prefill alone: image encodes, parks and restores are left out;
  no rate under 128 prefilled tokens: that is launch latency, not throughput) and how the cache was used: continued,
  resumed at a checkpoint, `nothing reused`, or `CACHE MISS` when the prompt shared 256 tokens or more with the cached
  sequence and none of it could be reused; the parks, restores and evictions it needed, with their time, or a side
  request; with `--agents` the slot and what it shared with the prompt; images and their CPU encode time;
- **reply:** `tok in s = tok/s` over the decode (from the first token to the end of the reply), `tok/cycle` (tokens
  per engine cycle: 1 plus the accepted MTP drafts) and the share of drafts accepted, the tokens of the thinking /
  answer / tool calls, the finish reason and the whole request's time. A one-token reply, made by the prefill, shows no
  rate. Thinking that [the cap](#the-thinking-cap) ended has a line of its own when it happens, and shows here again.

With `-v` each park, restore, eviction and side request also logs a line of its own
([examples](#what-the-console-shows)); without it, only the ones that could not keep a conversation (not parked for lack
of room, a side request whose kept sequence or own conversation was dropped). A request that waits for the engine, 4xx
answers and disconnects are logged with the request number; each token count logs a line without one. A client
resetting an idle keep-alive connection is not logged. Written to a file or a pipe, these log lines are all there is.
Text from a request stays on its line: control characters show escaped (`\x1b`, and in a 4xx message, a path or a
warning also `\x0a` for a line break and `\x09` for a tab), and a 4xx message or warning shows at most 2,000 of its
characters, a path 200 (the client's error body has the whole message).

#### Watching the card

Two things make replies slow without any error: another program that keeps the GPU busy, and one that takes the VRAM
beside the model. On Windows and WSL2 the driver then moves part of the engine's memory to system RAM, and decoding
drops to a fraction of its speed for as long as that lasts. The console warns of both, once until it is over:

- **Little free VRAM** (Windows, WSL2): under 256 MiB, as `nvidia-smi` shows it, at the start or after a request. Close
  programs that use the card (browsers, game launchers, games), or start with a smaller context.
- **Slow replies:** two long replies in a row (100 engine cycles or more each) that took over 10% more time per engine
  cycle than the card needs for their context and drafts. `MK_SLOW_PCT` sets the limit, 0 turns it off. The expected
  times are measured ones of an RTX 3090 with the `UD-Q4_K_XL` file or a smaller one, `--kv q8` (with or without a
  preset) and one conversation at a time: with another card or file, or with `--agents`, nothing is judged. `-v` logs
  each long reply's time beside the expected one.

#### The full-screen view

On a terminal the server draws a full-screen view instead of scrolling the log (text mode: box and block characters,
24-bit colors; it needs 80 x 20 characters, a smaller window shows the log). `--plain` (`MK_PLAIN=1`) keeps the log
lines on a terminal too, with one status line under them that is rewritten in place while a request runs. There each
line is written by the thread that logs it, so a selection in the console window (QuickEdit) or Ctrl+S there pauses
the server at its next status line until the selection or the pause ends; the full-screen view has no such stall. The
view has:

- **Engine, since start:** the context in use (the running or last request's prompt and reply; with `--agents` the
  slots busy and waiting instead), the share of all prompt tokens that was reused from the cache, the share of MTP
  drafts accepted, the parked conversations and their host memory, and the requests done, running, waiting, failed,
  refused and left by their client;
- **Speed:** decode tok/s (last, mean, peak) with a column for each reply, the newest at the right, on a round scale
  that starts at zero, with a line at the mean and the running reply's rate so far as a column of its own; and the
  prefill tok/s. Replies under 32 tokens and prefills under 128 are left out: that is latency, not throughput;
- **Now:** the running request (when idle, the last one): what it is, its state and its time since it arrived; its
  prompt as a bar of cached and prefilled tokens, with the prefill's progress, rate and time left while it runs and
  how the cache was used after it; its reply as a bar of thinking, answer and tool-call tokens with tok/s and
  tok/cycle. With `--agents`, one row for each request, in slot order;
- **Requests:** a row for each finished request, the newest first: prompt tokens, the share cached (`MISS` for a
  `CACHE MISS`), the prefill rate, reply tokens and tok/s, drafts accepted, the finish reason and the time from its
  arrival, its wait for the engine or a slot included (the log's `request` time starts when it got the engine). A
  request that was refused, failed or whose client left shows its log line instead. A narrow window drops columns;
- **Messages:** the last log lines that are not a request's routine ones: startup, the engine's own lines, warnings,
  errors, refusals, disconnects, cache misses.

`L` switches to the whole log and back (the arrow keys, PgUp, PgDn, Home and End scroll it; the last 2,000 lines are
kept); Ctrl+C ends the server, gives the terminal back and writes those log lines to it. While the view is up nothing
else writes to the terminal: Python's stderr and the engine library's (file descriptor 2) are shown as messages.
The view's text takes one cell a character: a control, zero-width or double-width character (in a request's model, the
model file's name or a log line) shows as `?`.

The engine ends the process itself, without any cleanup, when its watchdog fires or a CUDA error is sticky (the CUDA
context is unusable; other CUDA errors are an HTTP error: [errors](#errors-cancels-and-disconnects)). For that case
every console line, the engine's last ones included, is also written at once to a log file (named in the first
line of the log; `MK_CONSOLE_LOG` sets it, and a symbolic link or other reparse point at that path is not followed:
the console then stays plain, with a line saying why; it is removed when the view closes). `scripts/serve.bat` then
gives the terminal back and prints the file. Started another way, the terminal stays in the view after such an exit:
`cls` on Windows or `reset` elsewhere brings it back, and the file has the log. On Linux and macOS the view is used
only when the server runs in the foreground of its terminal.

The view is drawn 10 times a second while a request runs, 4 times while the model loads and once a second
otherwise. The server reports a request's progress 4 times a second; between two reports the bars and levels glide
to their new value, and the numbers are always the reported ones. A frame takes about 1.5 ms of one host thread at
120 x 40 characters, 3 ms at 200 x 60 and 6 ms at 300 x 90, and writes only the rows that changed; the view never
draws more often than a 20th of what its last frame took, so a slow terminal or a huge window slows the view down and
not the server. `scripts/console_demo.py` shows the view on made-up requests, without a model or a GPU.

### `/props`, `/slots`, `/v1/models`

`GET /props` has llama-server's fields: `default_generation_settings` (`n_ctx`, the sampling defaults), `total_slots` 1
(`--agents`: N), `model_alias`, `model_path` (the file name only), `modalities` (vision, video, audio), `chat_template`,
`build_info` (the commit and engine flags of the engine library, written by the Makefile and `build.ps1`; "unknown" for
libraries built otherwise). Its `engine` block holds what the server knows for sure: context, the KV format asked for
(`auto` is resolved inside the engine), MTP layer and draft depth, draft vocabulary, exact reuse, the checkpoint
settings (pool, every, messages, pinned, slots), the keep-warm window, `pinned_host_mib` (the page-locked host memory
the engine library holds now, in MiB: the token table, the checkpoint pool, the host cache's chunks as they are
allocated and the slots' checkpoints; `null` for a library without `mk_stats2`), `host_cache` (budget, side-request and
parking settings, the parked conversations and their token counts, how many are side conversations or low priority,
whether side conversations are kept, host memory in use and allocated), `saved_conversations` (`null` without
`--keep-conversations`: how many are on disk and their token counts, their size, the bytes written, saves and loads
since the start, the idle time and the limit), the vision settings, the limits, the `MK_*` variables of the server, its
engine and launchers that are set (`MK_API_KEY` as `(set)`, not the key, and so `MK_ALLOW_HOSTS` and `MK_CORS_ORIGINS`,
not your machines' names and web UIs' origins; `MK_HOST` as set; paths, here and in `mtp_file` / `mmproj`, as file
names; other `MK_*` names, such as another program's, are not shown), busy and uptime. Some clients (Hermes Agent) read
the context size from it. `GET /slots`: one slot with `is_processing`. `GET /v1/models`: the model with `meta`.

### `/metrics`

Prometheus text, always on, with llama-server's `llamacpp:` names where they mean the same and `megakernel:` names for
the rest:

| metric | meaning |
|---|---|
| `llamacpp:prompt_tokens_total`, `llamacpp:prompt_seconds_total` | prompt tokens prefilled (reused ones not) and their time |
| `llamacpp:tokens_predicted_total`, `llamacpp:tokens_predicted_seconds_total` | generated tokens and their time |
| `llamacpp:prompt_tokens_seconds`, `llamacpp:predicted_tokens_seconds` | average prefill and decode throughput |
| `llamacpp:requests_processing`, `llamacpp:requests_deferred` | the running request; requests waiting for the engine |
| `megakernel:prompt_tokens_reused_total` | prompt tokens reused from the cache |
| `megakernel:decode_cycles_total`, `megakernel:draft_tokens_total`, `megakernel:draft_tokens_accepted_total` | engine cycles, MTP drafts made and accepted |
| `megakernel:requests_total`, `..._bad_total`, `..._failed_total`, `..._cancelled_total` | generation requests: received, answered 4xx (but a message thread's routine 404), failed 5xx, client disconnected |
| `megakernel:thinking_cut_total` | replies whose thinking [the cap](#the-thinking-cap) ended |
| `megakernel:side_requests_total`, `megakernel:side_requests_dropped_total` | side requests; those after which the cached conversation was lost |
| `megakernel:side_conversations_parked_total`, `megakernel:side_conversations_resumed_total` | side conversations kept; continued as side requests |
| `megakernel:parks_total`, `megakernel:park_restores_total`, `megakernel:park_evictions_total` | conversations parked, brought back, evicted |
| `megakernel:parked_conversations`, `megakernel:host_cache_bytes` | parked conversations now, and their host memory |
| `megakernel:saves_total`, `megakernel:save_loads_total`, `megakernel:save_bytes_written_total` | conversations saved to disk, loaded from it, and the bytes written (`--keep-conversations`) |

## Errors, cancels and disconnects

- **Engine errors:** a CUDA error or non-finite logits make the engine throw; the server answers HTTP 500 and keeps
  serving. In a stream that has started (status 200 sent), the error is the last event, OpenAI style: `data: {"error":
  {"message": ..., "type": "server_error", "code": 500}}`, then `data: [DONE]` (Anthropic: an `error` event; Responses:
  `response.failed`). Errors carry llama-server's `code` (the HTTP status) next to `message` and `type`. The message
  of such a failure is the exception's text, as llama-server's; on a server other machines reach (an API key set, or
  listening past loopback without one) it is `internal error, see the server's console` instead (an exception's text
  can name a local path), and the console line has the text. 4xx messages and the server's own 503 texts are the same
  either way.
- **A prompt longer than the context** (the reply needs 16 tokens of it) is a 400 in llama-server's machine-readable
  shape, `{"error": {"code": 400, "type": "exceed_context_size_error", "message": "request (N tokens) exceeds the
  available context size (C tokens), try increasing it", "n_prompt_tokens": N, "n_ctx": C}}`: clients that compact or
  trim key on the type and the two numbers. With images the counting stops at the first image past the context ("at
  least N tokens"), and no more images are decoded once the prompt cannot fit. A text that cannot fit is not tokenized
  whole either: one of more UTF-8 bytes than the context times the vocabulary's longest token piece (read from the
  tokenizer at load) is refused before the tokenizer runs ("at least N tokens", N its bytes divided by that length),
  and one whose first tokenizer pass (room for 1,048,576 ids) already counts more tokens than the context holds is
  refused with that count, without the second pass that would build its ids. The count routes count every prompt
  whole. On `/v1/messages` it is Anthropic's
  `invalid_request_error` "prompt is too long: N tokens > M maximum" (the text Claude Code reads before it compacts;
  M = C - 17) with the same two fields; on `/v1/responses`, OpenAI's `invalid_request_error` with code
  `context_length_exceeded` and the two fields. Streams get it as the status, before the stream starts.
- **Disconnects:** before the prefill and before each decode cycle the server checks whether the client closed its
  connection, and stops. (On Windows, bytes the client sent behind its request, a pipelined request or a stray CRLF,
  hide its close from that check until a write of the reply fails; Linux sees the close behind them.) A request waiting
  for the engine checks every 0.5 s: one whose client left gives its place in the line up and frees its body at once. A
  client that stops reading its reply (streamed or not), or reads it only a little now and then, counts as a disconnect
  once the reply's writes have waited for it 60 s in all ([Limits](#limits)). A client on another machine that vanishes
  without closing (powered off, off the network) counts as one after about 12 minutes: each connection has TCP
  keepalive, a probe after 10 minutes without traffic, then every 30 s, four unanswered ones end it. A machine that
  sleeps longer than that loses a reply that is not streamed. During the prefill a watcher thread checks every 50 ms and
  asks the engine to stop at its next prefill chunk (a host flag read between chunks of `MK_PF_CAP` tokens, no device
  sync); the chunk running and the one queued behind it finish, so the engine is free 1-2 chunks later. With exact reuse
  the chunks that were done stay, with the checkpoints saved on the way and one where the prefill stopped: the same
  prompt sent again, or one that continues it, resumes there, and answers as on a server that never saw the stopped one.
  Without exact reuse nothing of a stopped prefill counts: the engine drops the checkpoints it saved and those it
  evicted for them, and goes back to the newest checkpoint the call neither saved nor evicted (or resets), with the
  draft vocabulary as it was at that position. A client that leaves during decoding leaves what was generated in the
  cache, as after a reply cut by `max_tokens`, and the next request reuses or rewinds it as usual. A disconnect during a
  side request brings the kept conversation back like a finished one. (On Windows an aborted client connection raises a
  different error than on Linux; both are counted as disconnects.)
- **Closing:** when the server ends a connection while the client may still be sending (a 400 / 411 / 413 for a body it
  does not read), it shuts down its write side, then reads and drops what the client still sends (at most 1 GiB and
  30 s, 5 s without data, as nginx's lingering close) before closing. Closing with unread data makes the kernel send a
  reset, and a client that sends its whole body before reading (Python's http.client, curl without `Expect:
  100-continue`) would then see a connection error instead of the answer.

## Security

The server is meant for one machine or a trusted LAN. It checks an API key only when given one; what it always checks
is that a web page you happen to open cannot use it. One server is one trust domain: its clients share the conversation
cache, so a client can tell from its reply's cached-token count (`prompt_tokens_details.cached_tokens`; Anthropic's
`cache_read_input_tokens`, the Responses API's `input_tokens_details.cached_tokens`), from `timings.prompt_n` (the
tokens not reused) and from the prompt time how much of its prompt matched the cached or a parked conversation, also
another client's, as with llama-server.

- **API key** (`--api-key KEY`, env `MK_API_KEY`; default none): every request but a `GET` or `HEAD` of `/health`
  (`/v1/health`) and an `OPTIONS` (CORS preflight) must carry the key, as `Authorization: Bearer KEY` (the OpenAI
  clients' `api_key`) or `x-api-key: KEY` (the Anthropic clients'); others get a 401 with `WWW-Authenticate: Bearer`
  (llama-server's error shape; Anthropic's on `/v1/messages`, the Responses API's on `/v1/responses`) before the body is
  read. The key is ASCII: one with any other character ends the server at startup with a message (clients cannot send
  it in a header reliably). Prefer the environment variable: an option shows in the process list. Over plain HTTP the
  key crosses the network in clear text: beyond a trusted LAN, put a TLS reverse proxy in front. A server listening on
  anything but a loopback address without a key says so in a warning at startup: anyone who can reach the port can use
  the model and read its replies.

- **Host names (DNS rebinding):** a request whose `Host` is not `localhost`, an IP address, the `--host` name or an
  `--allow-host` name (any port; repeatable or comma-separated, env `MK_ALLOW_HOSTS`) gets a 403 naming the option. A
  web page that points its own domain at this machine would otherwise be same-origin with the server and could read
  `/props`, `/metrics` and the replies. `--allow-host '*'` accepts any name (e.g. behind a reverse proxy) and turns this
  check off: set an API key with it (without one, a warning at startup says so). Reaching the server by its machine
  name from the LAN needs that name in `MK_ALLOW_HOSTS`. An HTTP/1.1 request without a `Host` header gets a 400 (RFC
  9112 3.2, as llama-server's); an HTTP/1.0 one needs none.
- **Origins (other sites' pages):** a request with an `Origin` header (browsers send one with every POST and every
  cross-origin request) is answered only when that origin is the server's own (Origin's host and port equal `Host`'s)
  or listed with `--cors-origin` (repeatable or comma-separated, env `MK_CORS_ORIGINS`; default none; `*` is refused:
  llama-server reflects any origin, this server does not). Pages of other sites, of another port on this machine (any
  other local web app) and `file:` pages (`Origin: null`, unless `null` is listed) get a 403, also for the simple
  requests (a `text/plain` POST) a page may send without a preflight, so a page cannot start a long prefill, evict the
  cached conversation or read anything. The 403 comes before the body is read and the connection closes. Requests a
  page sends without an Origin (an `<img>`, a `<script>`, a frame) are answered, but every response carries
  `Cross-Origin-Resource-Policy: same-origin` and `X-Content-Type-Options: nosniff`, so the browser hands another
  site's page neither the body nor the outcome of such a load (whether `/slots?fail_on_no_slot=1` says busy).
- **CORS:** a listed origin gets `Access-Control-Allow-Origin` + `Vary: Origin` on every response (errors, streams and
  the 503 while loading too), and its preflights (`OPTIONS`) are answered 200 with `Access-Control-Allow-Methods: GET,
  POST, OPTIONS`, the headers it asked for and `Access-Control-Max-Age: 86400` (Chrome's
  `Access-Control-Request-Private-Network` too). Use it for a browser UI served from another origin, e.g.
  `--cors-origin http://localhost:5173`. Clients that are not web pages (curl, the OpenAI / Anthropic SDKs, coding
  agents, Open WebUI's backend) send no `Origin` and are not affected; the `Content-Type` is not checked (`curl -d`
  without `-H` sends a form type), as the Origin check already stops pages.
- **Special-token text in content** (`--content-specials text|parse` [text], env `MK_CONTENT_SPECIALS`): the text of a
  control token (`<|im_end|>`, `<|im_start|>`, `<|endoftext|>`, `<|vision_start|>`, ...: the vocabulary's control
  tokens) inside messages of any role (user, system, tool results, assistant replies and their reasoning), tool-call
  arguments and tool definitions is tokenized as plain text, while the special tokens the template writes stay special.
  So a file an agent reads (this repository's own sources contain `<|im_end|>`), a web page or a tool result cannot
  forge a turn (`...<|im_end|>\n<|im_start|>system\n...`). llama-server (and `parse`) tokenizes the whole rendered
  prompt with special tokens parsed, content included.
  - How: the template renders the request as usual (the prompt text is unchanged: `/apply-template`, token counts), and
    once more with each such text replaced by a private-use character, and so is a request string's end that starts one
    (`read<|im_end|`) or start that ends one (`|>`, whitespace aside): the template's own `>` after a tool-call name or
    argument key, or the next string, would complete it. When that render, with the texts put back, is the same text,
    the prompt is tokenized piece by piece between the template's control tokens, a piece holding content's
    special-token text as plain text (one run of text, as llama.cpp tokenizes the text between special tokens), every
    other piece as usual. A template that renders the marked request differently keeps `parse` for it
    (logged once). User-defined tokens (`<think>`, `</think>`, `<tool_call>`, `<tool_response>`) are tokens in any
    text, as in llama.cpp and Hugging Face tokenizers.
  - Prompts without such text in their content get the same token ids as with `parse` (checked on 237 requests: the
    test suite's, the repro and API test requests, Claude Code's and OpenCode-shaped agent sessions of 10-25k tokens).
    Assistant turns are content too: a reply that quoted `<|im_end|>` as text comes back as the same text tokens, so
    exact reuse keeps it. A control token the model generates mid-reply that does not end it (`<|im_start|>`,
    `<|vision_pad|>`, ...; the end-of-turn ones end the reply) has no text in the reply (content, reasoning, tool-call
    arguments), as in llama-server without `--special`; it still counts as a generated token, stop strings still match
    its text (llama-server's do not), and the console names it. The next turn's prompt then lacks it and re-prefills
    from there.
- **Bodies that are not read:** only the bodies of POSTs to the server's routes are read. Any other request with a body
  (a `Content-Length` other than 0, or a `Transfer-Encoding`), e.g. a `GET`, or a POST to another path (404, or 501 for
  llama-server's routes this server lacks, answered before a byte of the body is read or charged to
  `MK_MAX_INFLIGHT_MB`), is answered with `Connection: close` and the connection closes, so the body is never taken for
  the next request (behind a reverse proxy: a request the proxy never saw).
- **Saved conversations** (`--keep-conversations`, off by default) are files with the token ids of your conversations,
  not encrypted: who can read them, and how to delete them, is [above](#after-a-restart-saved-conversations).
- **Untrusted uploads:** the limits below refuse oversized bodies, images and video frames before they are decoded, and
  video is decoded with a short list of ffmpeg's decoders only ([Video decoders](#video-decoders)).

## Limits

Read from the environment at startup ([CONFIGURATION.md](CONFIGURATION.md)):

| limit | default | answer |
|---|---|---|
| request body, `MK_MAX_BODY_MB` | 128 MB | 413, refused before the body is read (also on `Expect: 100-continue`) |
| request bodies in memory at once, all connections, with the reasoning Responses `encrypted_content` inflates to and what `/tokenize`, `/detokenize` and the token-count routes make of theirs (64 bytes a token id, 384 with its piece), `MK_MAX_INFLIGHT_MB` | 256 MB, or 2 x `MK_MAX_BODY_MB` when that is larger (set: at least `MK_MAX_BODY_MB`) | 503 with `Retry-After`, and the connection closes |
| a connection's read or write without progress, `MK_TIMEOUT_S` | 600 s (llama-server's `--timeout`; 0: none) | the connection closes: an idle keep-alive one, a stalled request (a reply has the limit below) |
| a reply's writes waiting for its client to read, in all over the reply, its status line and headers included, streamed or not (fixed) | 60 s, or `MK_TIMEOUT_S` when that is shorter and not 0 | the client counts as gone, as after a disconnect: the generation stops and the engine is free for the requests waiting for it. What the socket takes at once does not count, so a client that reads as the reply comes never nears it; one that reads a little before each write would time out reaches it as one that stopped reading does |
| a request's arrival, first byte to the last of its body, `MK_REQUEST_TIMEOUT_S` | 300 s (0: none) | the connection closes. A client sending a byte at a time never hits `MK_TIMEOUT_S`, but hits this; generating the reply does not count |
| open connections, `MK_MAX_CONNECTIONS` | 256 | 503 with `Retry-After` as the connection is accepted, and it closes |
| a request's header section, all of its lines (fixed) | 64 KiB (Python's parser alone takes 100 lines of 64 KiB; llama-server's 8 KiB each) | 431 before the gate (API key, `Host`, `Origin`) reads it, and the connection closes |
| images per request, `MK_MAX_IMAGES` | 32 | 400 |
| pixels per image or video frame, `MK_IMAGE_MAX_PIXELS` | 100,000,000 | 400, checked from the header before decoding |
| aspect ratio of an image or video frame, long side / short side (fixed: Hugging Face's Qwen-VL processor's) | 200 | 400, checked from the size before decoding or resizing |
| an image's decode, by its header's size (fixed) | a JPEG's scans: 40, and none that codes the same coefficients twice; a GIF's first frame: its LZW strings at most twice its pixels + 1,048,576; memory: 32 bytes per pixel + twice the file + 16 MiB | 400: scans and LZW strings counted before decoding, memory as the decode allocates it |
| video frames per request, `MK_MAX_VIDEO_FRAMES` | 256 (128 s at 2 fps) | 400 as soon as the frame past it is decoded |
| stop strings | 64, of at most 1,024 characters | 400 |
| arrays and objects nested in a request body, or in a tool call's arguments (fixed) | 512 levels, on every Python (its own json stops where the version and the thread's stack let it) | 400 "the request body must be a JSON object"; arguments nested deeper count as not JSON |
| a generation request's prompt text (fixed) | the context times the vocabulary's longest token piece, in UTF-8 bytes (it cannot fit) | 400 "exceeds the available context size", before the text is tokenized ([Errors](#errors-cancels-and-disconnects)) |

- **Bodies:** a request body needs a `Content-Length` (411 without one; 400 when malformed) or
  `Transfer-Encoding: chunked` (Node's `fetch` with a stream body, Go clients, proxies that do not buffer; as
  llama-server). Chunks are decoded into a buffer of at most `MK_MAX_BODY_MB` (413 as soon as a chunk would pass it, or
  at more chunks than one for every 64 bytes of that limit: 2,097,152 by default); extensions and trailers are dropped;
  a malformed size line (not hex, over 16 digits, no CRLF within 4,096 bytes, a control character but tab in an
  extension), chunk data without its CRLF, a trailer line that is no `name: value` field or more than 64 of them is a
  400 that closes the connection; another transfer coding is a 501, and a `Content-Length` next to it a 400. A chunked
  HTTP/1.0 request is read, then the connection closes (RFC 9112 6.1). Only spaces and tabs around a `Transfer-Encoding`
  or `Content-Length` value are ignored (`\x0bchunked` is a 501, `\xa05` a 400). A header section with a line that is no
  `name: value` field, a folded line, a bare CR or a NUL is a 400 that closes the connection: Python's parser drops such
  a line and the ones after it, or splits it, where a reverse proxy in front may read it otherwise. A refused upload
  still gets its answer (the server drains the rest, bounded).
- **Bodies in memory:** a body counts as it arrives, not by the size it declares, until its request ends, queued or
  running. Parsed JSON takes up to 44 times the bytes (arrays of one element nested 500 deep, measured; `[[],[],...]`
  22 times, text about once), so the default keeps all requests together under about 12 GB of Python objects; ten bodies
  of 128 MB at once would be 59 GB.
- **What the connection limits are for:** they keep the process alive, they do not keep a port open to strangers usable.
  The API key is checked once the headers have arrived, so anyone who can reach the port can hold connections up to
  `MK_MAX_CONNECTIONS` until they time out, each with at most 64 KiB of headers.
- **Refusals on the console:** a refused request (the gate's 400 / 401 / 403, the limits above, a malformed request,
  an unknown route, a route's 400 for a field or a conversion) is one log line, at most 20 a minute: past them one line
  says the rest are counted, and the first refusal after the minute logs how many were not shown. A request's row in
  the full-screen view still ends "refused" when its line is not shown.
- **Why the pixel limit:** without it, a 446 KB PNG declaring 12000 x 12000 pixels took 39 s and
  0.9 GB of server memory (decode, then 4,096 tokens encoded); a 20000 x 20000 one asks stb_image for ~2.4 GB. For
  video, ffmpeg does not decode frames past the limit plus 8 Mpx (its `-max_pixels`; the slack covers its decoders' row
  alignment; its default takes frames up to 2^31 pixels, so a clip of a few hundred KB declaring 40,000 x 40,000 frames
  means 4.8 GB of RGB per frame). Without the header check, a clip of 11000 x 10000 frames took 5.2 s, 0.66 GB in the
  server and 2 GB in ffmpeg before its frames were refused; with it, 0.05 s and ~50 MB.
- **Why the decode limits:** stb_image bounds neither a decode's time nor its memory by the size the header declares.
  A progressive JPEG can repeat empty 10-byte scans, each a pass over the whole image (25-150 ms at 100 Mpx, so 40
  minutes or more for a 1 MB file; up to 3.7 s for a scan that codes coefficients anew); a PNG's zlib data can inflate
  far past its header's size (a 407 KB 64 x 64 PNG to 400 MB); each LZW code of a GIF costs its whole string, also past
  the frame's end (a 1 MB 16 x 16 GIF: 5.7 s); and a decode runs under the engine's lock. With the limits such files are
  refused in milliseconds, and no valid file reaches them: encoders write at most ~20 scans (libjpeg's progressive
  script: 10, 18 for CMYK), a valid LZW stream expands to its frame's pixels once, and the costliest valid decode, a
  16-bit RGBA interlaced PNG, peaks at 28 bytes a pixel.
- **Context:** no more images are decoded once the prompt cannot fit the context (see the 400 above).

## Engine calls behind the server

The server loads the engine library (`libqwen38mk.so`, `qwen38mk.dll` on Windows; `--lib`) through ctypes and uses its
C API (`capi.cpp`, declared in `qwen38_mk_c.h`: [ENGINE.md](ENGINE.md#the-c-api)). Where each feature lives, for
reading the code:

| feature | C API | engine (`MKEngine`) |
|---|---|---|
| prompt reuse, checkpoints | `mk_prefill_cks`, `mk_prefill_img`, `mk_checkpoints`, `mk_rewind_to`, `mk_truncate`, `mk_sequence`, `mk_committed` | `MKEngine::prefill` and the checkpoint pool |
| exact reuse | `mk_exact` (`MK_EXACT=1` is read when the engine is built) | the prefill's exact attention form |
| pinned checkpoints | `mk_ck_pin`, `mk_ck_pinned` | `MKEngine::ck_pin` |
| parking | `mk_park`, `mk_unpark`, `mk_park_drop`, `mk_park_need`, `mk_store_budget`, `mk_store_info`, `mk_kv_sizes` | `MKEngine::park` / `unpark`, the host store of pinned chunks |
| side requests | `mk_side_begin`, `mk_side_end`, `mk_side_drop`, `mk_side_active`, `mk_side_end_park`, `mk_side_unpark` | `MKEngine::side_begin` / `side_end` / `side_end_park` / `side_unpark` |
| saved conversations | `mk_keep_desc`, `mk_keep_rows`, `mk_keep_ck`, `mk_keep_spans`, `mk_keep_put_rows`, `mk_keep_put` (copies between the engine and the server's buffers; the files are the server's, `server/mk_srv_keep.py`) | `MKEngine::Impl::keep_*` (`state_files.cu`) |
| stopping a prefill | `mk_cancel` (a host flag read between prefill chunks, no device sync) | `MKEngine::cancel` |
| the console's prefill progress | `mk_prefill_progress` (host counters per chunk, no device sync) | `MKEngine::prefill_progress` |
| step ahead | `mk_step_ahead`, `mk_step_finish` (a library before them: `mk_step`) | `MKEngine::step`, whose halves `capi.cpp` runs in two calls |
| the thinking cap | `mk_feed`, `mk_slot_feed` | `MKEngine::truncate` and `prefill` through the decode kernel, without a checkpoint |
| keep-warm | `mk_keep_warm` | `capi.cpp` |
| free VRAM, the card's name | `mk_device_mem`, `mk_device_name` | - |
| `--agents` | `mk_slots_open2`, `mk_slot_begin2`, `mk_slot_match`, `mk_slot_prefill`, `mk_slots_step`, `mk_slot_sequence`, `mk_slot_stats` (open-jet's slot API, which also has `mk_slots_step_mixed`) | `MKEngine::slots_open`, the lanes and their batched launch |
| `/props` `build_info` | `mk_build_info` (from `mk_build_info.h`, which the Makefile and `build.ps1` write) | - |
| decode counters, `/props` `pinned_host_mib` | `mk_stats2` (a library before it: `mk_stats`, no pinned total) | `MKEngine::stats`, `host_pin.h` |
| the C API's version | `mk_api_version` (another version: the server refuses the library at startup) | - |
| special-token text as text | `mk_tokenize2`, `mk_token_attr` | - |
| the probes of the GPU checks (the server does not call them) | `mk_state_digest`, `mk_draft_vocab`, `mk_last_cycle` | `MKEngine::state_digest`, `MKEngine::draft_vocab`, `MKEngine::last_cycle` |

A library built before one of these existed lacks the export: the server then turns that feature off with a startup
line that says to rebuild (with `--mmproj`, a library without `mk_prefill_img` stops it from starting). A library of
another C API version (`mk_api_version`) stops the server before the model loads, with a message that says so.

## Windows

- `scripts\serve.bat` takes the same settings as `scripts/serve.sh` (`set MK_KV=K*=6,V*=5` and `set MK_KV_WIN=2048` for
  preset D, `MK_HOST=0.0.0.0` with an `MK_API_KEY` for the LAN, `MK_MMPROJ=off` for no images); images are on when
  `mmproj-BF16.gguf` sits next to the model or `MK_MMPROJ` names it. It runs on the `.venv` beside `scripts\`;
  `MK_PYTHON` names another Python with the server's requirements.
- The Windows build gives the same replies as the Linux build, bit for bit: text, thinking, images and follow-up turns.
  v2026.12.29 and v2026.12.14 passed every exactness check natively, v2026.12.14 with every result compared with the Linux
  build's; other releases were checked in part ([BENCHMARKS.md](BENCHMARKS.md#windows-and-linux)).
- The port is bound exclusively, so a second server cannot share it silently: it fails at startup with a message.
- A client inside WSL2 with NAT networking does not reach a server running natively on Windows at `127.0.0.1`; run the
  client on Windows, or the server inside WSL2.
- Memory: a native server with the 8 GiB store took ~35 GB of Windows commit charge during the client replays
  (the model's host copy, the store and the checkpoint pool), so leave room for it next to other large
  programs.
