# Configuration

Every setting of the build, the launchers, the server and the engine: what it does, its default, what the served
configuration uses, and whether it changes the output. Most people need only the first two sections; the rest is
reference.

The list is checked against every name the code reads, so a setting that is missing here is a documentation bug.
Measurements with their dates and conditions are in [BENCHMARKS.md](BENCHMARKS.md).

- [How settings reach the engine](#how-settings-reach-the-engine)
- [You probably only need these](#you-probably-only-need-these)
- [KV cache presets](#kv-cache-presets)
- [Launchers: scripts/serve.sh and scripts/serve.bat](#launchers-scriptsservesh-and-scriptsservebat)
- [Server options](#server-options)
- [Engine environment variables](#engine-environment-variables)
- [Compile-time flags](#compile-time-flags)
- [The CLI: qwen38_mk](#the-cli-qwen38_mk)
- [Tools and benchmarks](#tools-and-benchmarks)
- [Measurement, test and debug switches](#measurement-test-and-debug-switches)
- [Not settings](#not-settings)

## How settings reach the engine

There are four layers. Each one passes its settings down to the next:

1. **Build** (`make` / `build.ps1`): compile-time flags (`MKFLAGS`, `-D...`) decide which kernels exist in the binary
   ([Compile-time flags](#compile-time-flags)).
2. **Launchers** (`scripts/serve.sh`, `scripts/serve.bat`): read `MK_*` environment variables, turn some of them into
   server options, and start the server with the rest of the environment unchanged.
3. **Server** (`server/mk_server.py`): command-line options. Some have an environment twin (`--side-max` /
   `MK_SIDE_MAX`); an option given on the command line wins over its twin. The host-name and CORS lists are the
   exception: `MK_ALLOW_HOSTS` / `MK_CORS_ORIGINS` and the options are combined.
4. **Engine** (`libqwen38mk.so` / `qwen38mk.dll`, also inside the CLI `qwen38_mk`): reads `MK_*` environment variables
   when the model loads. The server's `--exact-reuse` works by setting `MK_EXACT=1` for it.

A running server shows what it uses in its `/props` reply: the build's commit and `MKFLAGS` (`build_info`), the
resolved server settings, and the `MK_*` variables below that its environment sets (`engine.env`; paths as file names,
`MK_API_KEY`, `MK_ALLOW_HOSTS` and `MK_CORS_ORIGINS` as `(set)`, names the server, engine and launchers do not read are
left out).

Two columns appear in most tables:

- **Output**: `same` = the output is bit-identical with the setting on or off; `drafts only` = only the drafts change,
  so greedy output is identical and sampled output keeps its distribution (the sampled tokens themselves can differ);
  `changes` = the output differs (another arithmetic order, or a lossy format); `-` = no effect on generation;
  `not checked` = no record either way. The GPU checks (`scripts/exactness.py`, `scripts/gate.sh`:
  [BUILDING.md](BUILDING.md#checking-a-build)) re-run this for the draft settings (`-d`, `--no-mtp`, `MK_POLICY`), the
  prefill chunk (`MK_PF_CAP`) and the conversation cache (reuse, parking, side requests, pinned checkpoints) under exact
  reuse, and for `--agents`' slots against solo runs. Every other `same` holds by construction (the setting changes
  where or when the work runs, not its arithmetic) or by a comparison made once, which the row names where there was
  one; no script re-runs it.
- **Status**: `served` (what the launchers and the served build use), `option` (supported, off by default or a value
  to tune), `opt-in` (experimental, off by default), `slower` (measured slower, kept for A/B), `earlier path` (an
  alternative to the default path, kept for A/B), `debug` (tests, measurement, diagnostics).

## You probably only need these

The launchers start the server with 120,000 tokens of context, the q8_0 KV cache, 7 drafts, exact reuse on, and images
on when the vision projector is found. These are the settings worth knowing:

| What | Launcher variable (`serve.sh` / `serve.bat`) | Server option | Default | When to change it |
|---|---|---|---|---|
| Model file | `MK_MODEL` | `-m` | `$HOME/models/Qwen3.8-27B-UD-Q4_K_XL.gguf` (Windows: `%USERPROFILE%\models\...`) | another GGUF or another folder |
| Port, context | 1st and 2nd argument | `--port`, `-c` | 8080, 120000 | context up to 262,144 tokens: above 176k the launchers pick preset F (q8_0's cache fits 188,416 on a 24 GB card beside a 0.6 GiB desktop) |
| KV cache preset | `MK_KV`, `MK_KV_WIN` | (engine) | q8_0 | [preset D](#kv-cache-presets) frees ~1.1 GB at 120k; on 24 GB it fits the full 262,144 beside a desktop; near-lossless, not bit-identical. Above 176k the launchers use preset F unless `MK_KV` is set |
| Drafts per cycle | `MK_DRAFT` | `-d` | 7 | 0 turns speculation off; 8-15 only with the opt-in [deep-pass build](EXPERIMENTAL.md#the-deep-pass) and no `MK_KV` preset (so not above 176k with the launchers, which pick preset F there) |
| Lookup (copy) drafts | `MK_LOOKUP=1` | `--lookup` | off | replies that copy their prompt (a file returned with an edit, quoted lines); in the default build it slows agent turns, so it is meant for the opt-in [deep-pass build](EXPERIMENTAL.md#lookup-drafts) |
| Listen address | `MK_HOST` | `--host` | 127.0.0.1 | `0.0.0.0` for other machines on the LAN (then also `MK_API_KEY` and `MK_ALLOW_HOSTS`) |
| Host names, web pages | `MK_ALLOW_HOSTS`, `MK_CORS_ORIGINS` | `--allow-host`, `--cors-origin` | none | a LAN name or a reverse proxy; a browser UI on another origin |
| API key | `MK_API_KEY` | `--api-key` | none | other machines on the LAN: clients then send it as their API key (listening beyond this machine without one: a warning at startup) |
| Images and video | `MK_MMPROJ` | `--mmproj` | `mmproj-BF16.gguf` next to the model | another projector file, or images off |
| Exact reuse | `MK_EXACT_REUSE=0` turns it off | `--exact-reuse` | on | off: a follow-up turn appends to the previous reply instead of re-reading it (faster, but not bit-identical to the same request sent fresh) |
| Keep-warm | `MK_KEEP_WARM_S` | (engine) | 120 s | 0: no extra draw after a request (an RTX 3090 held ~165 W instead of 30-35 W), but a reply after a pause starts at low clocks |
| A CPU core while generating | `MK_WATCHDOG_SPIN` | (engine) | 0.25 s: the engine's waits for the GPU spin, one core at 100% while it works | 0: the waits sleep and the core is free for other work (6-8% of one core on Linux, decode 0.2% slower; 1.1% slower on Windows). [Why it spins](#keep-warm-and-watchdog) |
| Parked conversations | `MK_PARK_MIB` | `--park-mib` | 9344 MiB of host memory | less RAM to spare, or more conversations to keep |
| Conversations after a restart | `MK_KEEP_CONVERSATIONS=1` | `--keep-conversations` | off | you stop the server in the middle of work (to free the card, for an update): each conversation goes on where it was. It writes gigabytes to disk, and the files hold your conversations' token ids ([SERVER.md](SERVER.md#after-a-restart-saved-conversations)) |
| Side requests | `MK_SIDE_MAX` | `--side-max` | 8192 tokens | 0 turns them off (benchmarks of from-scratch prefill) |
| Smallest parked conversation | (not passed) | `--park-min` | 1024 tokens | 4096 halved the real evictions in a replay of recorded client sessions |
| Several agents at once | `MK_AGENTS` (with context `0`) | `--agents N` | off | serve up to 4 requests at once, each in a slot of its own context ([SERVER.md](SERVER.md#several-agents-at-once---agents)) |
| Prefill chunk | `MK_PF_CAP` | (engine) | the engine's [pick](#prefill): with exact reuse 2048, for a window cache (`MK_KV_WIN`) above 96k 1280 (1920 on a GPU of 100 SMs or more); without it the launchers set 1024 above 96k | with exact reuse a chunk takes no VRAM: 1024 saves ~225 MiB of page-locked host memory against 2048 |
| Thinking cap | `MK_THINK_CAP`, or `--think-cap N` behind port and context | `--think-cap` | `auto` | a number cuts every reply's thinking after that many tokens (or when an eighth of its `max_tokens` is left, if that comes first) and lets the model answer: 16384 for a coding agent whose replies sometimes think until their limit and return nothing; `off` never cuts ([SERVER.md](SERVER.md#the-thinking-cap)) |
| Thinking off by default | `MK_CHAT_TEMPLATE_KWARGS` | `--chat-template-kwargs` | thinking on | `{"enable_thinking": false}` |
| Python | `MK_PYTHON` | - | the `.venv` beside `scripts/`, else `python3` (Windows: `python.exe` on PATH, never the current folder's) | a virtual environment elsewhere |

Running `server/mk_server.py` directly instead of a launcher: its own defaults are more conservative (port 18080,
context 32768, 4 drafts, `--kv auto`, exact reuse off, no images unless `--mmproj`). More than 4 drafts needs the q8_0
cache, which `--kv auto` picks only when fp16 does not fit or `MK_KV` is set, so pass `--kv q8` with `-d 7`.

### Examples

Linux / WSL2:

```sh
scripts/serve.sh                                                # 127.0.0.1:8080, 120k context, q8_0, 7 drafts
scripts/serve.sh 8081 64000                                     # port 8081, 64k context
scripts/serve.sh 8080 262144                                    # the model's full context (preset F above 176k)
MK_KV='K*=6,V*=5' MK_KV_WIN=2048 scripts/serve.sh 8080 240000   # preset D (~250k fit beside a desktop)
MK_HOST=0.0.0.0 MK_ALLOW_HOSTS=gpu-box MK_API_KEY=change-me scripts/serve.sh   # the LAN, reached as http://gpu-box:8080
MK_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}' scripts/serve.sh   # thinking off unless a request asks
scripts/serve.sh 8080 120000 --think-cap 16384                  # no reply thinks for longer (or MK_THINK_CAP=16384)
MK_PARK_MIB=4096 MK_KEEP_WARM_S=0 scripts/serve.sh              # less host memory, no keep-warm
MK_WATCHDOG_SPIN=0 scripts/serve.sh                             # no CPU core held at 100% while it generates
```

Windows (`cmd`; `set` keeps the value for the rest of the window):

```bat
REM the model, then the defaults
set MK_MODEL=D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf
scripts\serve.bat

REM the model's full context: above 176k serve.bat uses preset F unless MK_KV is set
scripts\serve.bat 8080 262144

REM thinking off unless a request asks (the quotes around the whole assignment keep the inner ones)
set "MK_CHAT_TEMPLATE_KWARGS={"enable_thinking": false}"

REM no reply thinks for longer than 16,384 tokens (or: scripts\serve.bat 8080 120000 --think-cap 16384)
set "MK_THINK_CAP=16384"
```

The server directly, with the launchers' settings plus two that the launchers do not pass:

```sh
python3 server/mk_server.py -m Qwen3.8-27B-UD-Q4_K_XL.gguf --port 8080 -c 120000 --kv q8 -d 7 \
    --exact-reuse --mmproj mmproj-BF16.gguf --park-min 4096 --vision-threads 8
```

## KV cache presets

The launchers' KV cache is q8: 8 bits per value, K and V Hadamard-rotated with one fp16 scale per row of 256 values, in
the bytes of llama.cpp's q8_0 (a scale per 32 values, which `MK_KV_ROW=1` stores in a `-DMK_KV_OLD=1` build; these
documents call both q8_0). `--kv auto`, the CLI's default, picks fp16 when it fits and q8 otherwise. `MK_KV` stores
chosen layers' K and V at fewer bits, and `MK_KV_WIN` keeps the most recent positions at 8 bits in a ring on top. The
presets are opt-in and near-lossless: measured by KL divergence against llama.cpp's reference distributions, not
bit-identical to the 8-bit cache. With D and F, a prompt that fits in the window reads the same 8-bit rows as with q8,
its attention weights rounded to 8 bits instead of 16. A [deep-pass build](EXPERIMENTAL.md#the-deep-pass) runs the
presets at up to 7 drafts only: its drafts 8-15 need the plain q8_0 cache (the deep pass is in active development;
low-bit support is on the list).

| Preset | Settings | K / V bits |
|---|---|---|
| **D** | `MK_KV='K*=6,V*=5' MK_KV_WIN=2048` | 6 / 5, row format |
| D' | `MK_KV='K*=6,V*=5,*16=8' MK_KV_WIN=2048` | 6 / 5, row format; the MTP layer at 8 / 8 |
| F | `MK_KV='K*=5r,V*=5' MK_KV_WIN=2048` | 5 / 5, row format; the launchers above 176k |

Two more presets need a [`-DMK_KV_OLD=1`](#engine--d-flags) build (built and tested on Linux; a plain `make` of it needs
about 28 GiB of RAM); the served one refuses them:

- C, `MK_KV='V*=5'`: use D, `MK_KV='K*=6,V*=5' MK_KV_WIN=2048`.
- E, `MK_KV='K*=6r,V*=4r'`: use F, `MK_KV='K*=5r,V*=5' MK_KV_WIN=2048`.

The row format (`MK_KV_ROW`) is what the 8-bit cache and D's and F's layers use: both sides Hadamard-rotated,
one scale per row of 256 values and a whole-number ratio per 8 of them, in the bytes the other widths use. Its
rounding error is smaller than that of a scale per 32 values (squared, on K 0.75 of it at 5 bits and 0.65 at 6, on V
0.52), and both attention products run on 8-bit integers. `MK_KV_ROW=0` (a `-DMK_KV_OLD=1` build) stores a scale per 32
values, D's sides plain and of F's only K rotated.

C, D and E side by side (what each frees at 120k, the launchers' default context, how much context fits in the VRAM
q8_0 uses there, KL, decode and prefill cost): [BENCHMARKS.md](BENCHMARKS.md#c-d-and-e-side-by-side). F runs the
model's full 262,144 tokens on a 24 GB card beside a desktop, D on a card without one (below, and
[BENCHMARKS.md](BENCHMARKS.md#the-full-context)).

D' is D with the MTP layer's cache at 8 bits: ~70 MB more, and the drafts read q8_0 K / V (its speed against D:
[BENCHMARKS.md](BENCHMARKS.md#c-d-and-e-side-by-side)).

**Preset D** frees ~1.1 GB at 120k context. On a 24 GB card beside a desktop (native Windows, 0.6 GiB of the card) it
fits the full 262,144 tokens; the engine refuses more and names what fits. Its KL against llama.cpp is 0.00104 behind
32k tokens of code (q8_0 0.00103) and 0.00061 behind 100k (q8_0 0.00057), and it reads a 101.6k-token prompt in 61.9 s
against 63.7. Decode tok/s also depends on the text: with D the reply differs from q8_0's, and with it the draft
acceptance. At the full context (2026-10-20, 7322fbd, a card without a desktop) a 260,896-token prompt was read in 326
s, decode at that depth ran at 66 tok/s, and 4 of 4 needle-in-a-haystack and 4 of 6 LongBench v2 questions at that
length were right. Every number: [BENCHMARKS.md](BENCHMARKS.md#kv-cache-presets).

**Preset F** stores K and V at 5 bits, with the same window: 0.26 GB less KV cache than D at 120k context (2.99 against
3.25 GB) and 0.58 GB less at 262,144 (6.39 against 6.97 GB). Its KL against llama.cpp is 0.00108 at 32k and 0.00060 at
100k on the same texts, and on 100k tokens of prose 0.00069 against q8_0's 0.00061. A larger window did not change the
32k number (2026-10-25). On the 282 questions it answered 243 right (q8_0 243), and it reads prompts as fast as D. The
launchers use it above 176k context unless `MK_KV` is set: beside the same desktop q8_0's cache fits 188,416 tokens and
F's the full 262,144. Numbers: [BENCHMARKS.md](BENCHMARKS.md#preset-f).

### MK_KV syntax

`MK_KV` is a comma-separated list of `<K|V|*><slot>=<bits>[r]`:

- `K`, `V` or `*` (both); the slot is 0-15 for the 16 attention layers in model order (layer 4 x slot + 3) and 16 for
  the MTP layer; no slot or `*` means every slot. Later items override earlier ones for the same slot and side.
- bits 4-8 (8 = q8, 4 = q4; the served build reads K / V at 8 / 8, 6 / 5 and 5 / 5, the others need `-DMK_KV_OLD=1`);
  `r` stores the side Hadamard-rotated (K: the queries get the same rotation; V: the attention output is rotated back).
- It needs the q8_0 cache: `--kv q8`, or `--kv auto`, which picks q8_0 whenever `MK_KV` is set; `--kv f16` refuses it.
- `MK_KV_WIN=W` (only with a non-empty `MK_KV`) keeps every low-bit side's most recent W or more positions as q8_0 in
  a ring (sized in steps of 640 positions). With exact reuse, every checkpoint also holds the rings as of its position
  in pinned host memory (preset D': +107 MiB per checkpoint slot), and a prefill chunk is at most the ring's length:
  the engine lowers `MK_PF_CAP` to 1,280 for W up to 640 and to 1,920 up to 1,280 (the presets' 2,048 is not lowered).
- With exact reuse on, a reused or restored conversation under a preset continues bit for bit as the same request sent
  fresh under that preset (`scripts/exactness.py` and the state digest of `scripts/capi_checks.py`, on q8_0, D and F).

K is about 2.3 times as sensitive as V, and no setting that saves 0.5 GB or more
stays within the KL noise of the q8_0 cache, which is why the presets are opt-in. A plain 4-bit cache
(`MK_KV='*=4'`, no window) scores 0.00547 on the short prompts.

### Choosing the window and rotation

Every preset uses `MK_KV_WIN=2048` because the accuracy a low-bit cache loses comes almost entirely from the most
recent ~0.5-2k positions, where attention puts most of its weight. Keeping those at 8 bits removes it. Of 512,
1,024 and 2,048 positions, 2,048 is the smallest window at which K at 6 bits and V at 5 bits read at the
noise floor of the 32k test set; at 1,024 they are still near-lossless, but measurably worse. The numbers:
[BENCHMARKS.md](BENCHMARKS.md#the-window-size-and-rotation).

- **The ring is small and does not grow with the context.** With preset D (K and V low-bit in the 16 attention layers
  and the MTP layer: 34 rings) it takes 46 / 69 / 114 / 182 MiB at `MK_KV_WIN` 512 / 1024 / 2048 / 4096, at 32k context
  or at 262k. The presets' savings
  ([BENCHMARKS.md](BENCHMARKS.md#c-d-and-e-side-by-side)) are net of it. A smaller window saves tens of MiB at a
  measurable cost in accuracy. Larger windows gain nothing: at 2,048 preset D reads at the noise floor of
  the 32k set, and F reads the same from 2,048 to
  4,608 ([BENCHMARKS.md](BENCHMARKS.md#preset-f)).
- **The window is rounded up to steps of 640 positions**, the attention kernel's tile partition (which also keeps
  greedy output independent of the draft depth): `MK_KV_WIN=2048` keeps the last 2,561 to 3,200 positions at 8 bits,
  and any value from 1,921 to 2,560 gives the same ring. The startup line `[mk] KV recent window: ...` (the server's
  `-v`; the CLI prints it by default) prints the range and the ring's size. Without exact reuse (`MK_EXACT=0`) every
  row of a prefill chunk reads the window of the chunk's last position, so the first rows of a chunk keep up to a chunk
  (`MK_PF_CAP`) fewer of their latest positions at 8 bits (at 2,048 and the default chunk as few as 513); decode and
  exact reuse give every row its own window.
- **Rotation (`r`)** spreads each block's outliers over the block before rounding, so the one scale per 32 values fits
  the rest of the block better. Without a window it halves 6-bit K's extra KL, and it helps V on short prompts but not
  at 32k. Under the 2,048 window it makes no measurable difference, so with `MK_KV_ROW=0` preset D stores K and V
  unrotated (no rotation of the queries, no rotating back of the attention output); the row format always rotates both.
  It earns its place when going lower: preset E stores V at 4 bits, rotated.

## Launchers: scripts/serve.sh and scripts/serve.bat

`scripts/serve.sh [port] [ctx] [options]` (Linux / WSL2) and `scripts\serve.bat [port] [ctx] [options]` (native Windows)
check that the engine library and the model file exist, print one line with the settings, and start the server as

```text
<MK_PYTHON> server/mk_server.py -m <MK_MODEL> --host <MK_HOST> --port <port> -c <ctx> --kv q8 -d <MK_DRAFT>
    --exact-reuse                                   (unless MK_EXACT_REUSE=0)
    --mmproj <file> --image-cache 32 [--image-max-tokens N] [--video-fps F] [--video-max-tokens N]   (when images are on)
    --chat-template-file <MK_CHAT_TEMPLATE_FILE>    (when set)
    --temp / --top-p / --top-k / --min-p <MK_TEMP / MK_TOP_P / MK_TOP_K / MK_MIN_P>   (each when set)
    --think-cap <MK_THINK_CAP>                      (when set)
    [options]                                       (the launcher's words from the 3rd on, the last word on a repeated one)
```

with the environment passed on unchanged. `serve.bat` hands on up to seven such words; cmd splits them at spaces, commas
and `=`, so put one that holds any of these in quotes. The defaults are port 8080 and 120,000 tokens of context; the KV
cache is always q8_0 (`--kv q8`), with or without a low-bit preset on top. After an error `serve.bat` keeps a window
that a double-click opened until a key is pressed, 10 minutes at most; started any other way it ends at once with the
exit code.

These variables are read by the launchers themselves and turned into options:

| Variable | Default | What it does |
|---|---|---|
| `MK_MODEL` | `$HOME/models/Qwen3.8-27B-UD-Q4_K_XL.gguf`; Windows `%USERPROFILE%\models\Qwen3.8-27B-UD-Q4_K_XL.gguf` | the GGUF (`-m`). Under WSL2 keep it on the Linux filesystem: files on a Windows drive (`/mnt/c/...`) load several times slower |
| `MK_HOST` | `127.0.0.1` | listen address (`--host`); `0.0.0.0` for the LAN, with `MK_API_KEY` |
| `MK_DRAFT` | `7` | drafts per cycle (`-d`); 8-15 need a [deep-pass build](EXPERIMENTAL.md#the-deep-pass) and no `MK_KV`, so with the launchers above 176,000 (preset F) such a load fails |
| `MK_EXACT_REUSE` | on | `0` leaves out `--exact-reuse`; any other value keeps it |
| `MK_MMPROJ` | serve.sh: the first of `<model folder>/mmproj-BF16.gguf`, `$HOME/models/mmproj-BF16.gguf`, `$HOME/models/mmproj-Qwen3.8-27B-BF16.gguf` that exists; serve.bat: `<model folder>\mmproj-BF16.gguf` | the vision projector (`--mmproj`). Images are on when the file and the vision library (`libqwen38vision.so` / `qwen38vision.dll`) exist. Off: `MK_MMPROJ=` (set and empty) in serve.sh, `MK_MMPROJ=off` in serve.bat |
| `MK_IMAGE_MAX_TOKENS` | the projector's (4096) | `--image-max-tokens`, with images on |
| `MK_VIDEO_FPS` | 2 | `--video-fps`, with images on |
| `MK_VIDEO_MAX_TOKENS` | the image limit | `--video-max-tokens`, with images on |
| `MK_CHAT_TEMPLATE_FILE` | the GGUF's template | `--chat-template-file` |
| `MK_TEMP`, `MK_TOP_P`, `MK_TOP_K`, `MK_MIN_P` | the server's: 1.0, 0.95, 20, 0 | `--temp`, `--top-p`, `--top-k`, `--min-p`: the sampling of a request that sends none of its own (values a request sends win) |
| `MK_THINK_CAP` | the server's: `auto` | `--think-cap`: the [thinking cap](SERVER.md#the-thinking-cap), a number of tokens, `auto` or `off` |
| `MK_PYTHON` | `.venv/bin/python` (Windows `.venv\Scripts\python.exe`) in the folder above `scripts/` when it exists, else `python3` (Windows `python`) | the Python that runs the server (needs jinja2). `serve.bat` looks a name without a folder up on PATH only (cmd would run a `python.exe` / `python.bat` in the current folder first) |
| `MK_KV`, `MK_KV_WIN` | unset (q8_0): the launchers set preset F (`K*=5r,V*=5`, window `2048`) above 176,000 | read by the engine ([KV cache presets](#kv-cache-presets)) |
| `MK_PF_CAP` | unset: the engine picks the chunk. With `MK_EXACT_REUSE=0`, where a prompt's rows depend on it, the launchers set `1024` when the context is above 96,000 (`serve.bat` `512` above 240,000 when `MK_KV` was set by you) | read by the engine ([Prefill](#prefill)) |

Everything else is read from the environment by the server or the engine, so it works the same with or without a
launcher: `MK_KV`, `MK_KV_WIN`, `MK_KEEP_WARM_S`, `MK_DRAFT_Q4`, `MK_MTP`, `MK_NO_MTP`, `MK_SIDE_MAX`, `MK_PARK_MIB`,
`MK_KEEP_CONVERSATIONS`, `MK_KEEP_IDLE_S`, `MK_KEEP_MIB`, `MK_ALLOW_HOSTS`, `MK_CORS_ORIGINS`, `MK_API_KEY`,
`MK_CHAT_TEMPLATE_KWARGS`, `MK_CONTENT_SPECIALS`, `MK_REASONING_FORMAT`, `MK_TIMEOUT_S`, `MK_REQUEST_TIMEOUT_S`,
`MK_MAX_BODY_MB`, `MK_MAX_INFLIGHT_MB`, `MK_MAX_CONNECTIONS`, `MK_MAX_IMAGES`, `MK_IMAGE_MAX_PIXELS`, `MK_IMAGE_ALPHA`,
`MK_IMAGE_WEBP`, `MK_MAX_VIDEO_FRAMES`, `MK_FFMPEG`, `MK_VIDEO_CODECS`, `MK_IMAGE_CACHE_MB`, `MK_VIDEO_CACHE_MB`,
`MK_AGENTS`, `MK_LOOKUP`, `MK_PF_MIX`, `MK_PF_CHUNK`, `MK_PF_SOLO`, `MK_CK_EVERY`, `MK_VERBOSE`, `MK_PLAIN`,
`MK_CONSOLE_LOG` (most of them also described at the top of `scripts/serve.sh`) and every engine variable below.

The launchers set no `--park-min`, `--park-cks`, `--ck-every`, `--ck-msgs`, `--ck-pin`, `--image-min-tokens`,
`--video-cache`, `--vision-threads`, `--vision-backend`, `--chat-template`, `--lib`, `--vision-lib`
or `--draft-vocab`: those keep the server's defaults unless you add them behind the port and the context.

## Server options

`server/mk_server.py` options, in the order of `--help`. "Env" is the environment twin: the option given on the
command line wins, except for the two lists, which are combined. Most server options do not touch the arithmetic; the
behaviour behind the conversation-cache options (checkpoints, pinned checkpoints, parking, side requests) is described
in [SERVER.md](SERVER.md#the-conversation-cache), the security options in [SERVER.md](SERVER.md#security) and the
limits in [SERVER.md](SERVER.md#limits).

| Option | Env | Default | What it does | Output |
|---|---|---|---|---|
| `-m`, `--model` | - | required | the GGUF | - |
| `--host` | - | `127.0.0.1` | listen address | - |
| `--port` | - | `18080` (launchers 8080) | listen port; a port in use ends the server before the model loads | - |
| `--allow-host NAME` | `MK_ALLOW_HOSTS` | none | host names clients may use besides localhost, IP addresses and `--host`'s (repeatable or comma-separated; `*` = any name, which turns the DNS-rebinding check off); other names get a 403 | - |
| `--cors-origin`, `--cors-origins ORIGIN` | `MK_CORS_ORIGINS` | none | web origins (`scheme://host[:port]`) whose pages may call the server (CORS headers, preflights; `*` is refused); pages of other origins get a 403. Clients that are not web pages send no Origin and are not affected | - |
| `--api-key KEY` | `MK_API_KEY` | none | every request but a `GET` or `HEAD` of `/health` (`/v1/health`) and an `OPTIONS` (CORS preflight) must carry the key (`Authorization: Bearer KEY` or `x-api-key: KEY`); others get a 401. ASCII only: a key with another character ends the server at startup. With a key (or listening past loopback without one), a 500 (or a stream's error event) tells the client `internal error, see the server's console` instead of the exception's text | - |
| `-c`, `--ctx` | - | `32768` (launchers 120000); with `--agents` `0` (with `--parallel` 32768) | context in tokens, at least 1 and at most the model's full context of 262,144 (else the engine refuses to start; a KV cache that does not fit in the free device memory stops the load with an error naming what fits; `MK_VRAM_OVERCOMMIT=1`, with `--agents` `MK_SLOT_SPILL=1`, loads it anyway: [ENGINE.md](ENGINE.md#kv-cache)); with `--agents` each slot's, 0 = the most that fits | - |
| `-d`, `--draft` | - | `4` (launchers 7) | MTP drafts per cycle: 0-7, or 0-15 in a [deep-pass build](EXPERIMENTAL.md#the-deep-pass); more than 4 needs the q8_0 cache, more than 7 also no `MK_KV` | drafts only (8-15: [deep-pass build](EXPERIMENTAL.md#the-deep-pass)) |
| `--draft-vocab` | - | `draft_vocab_32k.bin` in the repo | the draft head's vocabulary (open-jet's 32,768 most frequent tokens, then the 512 the model emits most often outside them; tokens of the current conversation are added, with `--agents` each slot's own conversation's to its own list) | drafts only |
| `--mtp FILE` | `MK_MTP` (engine) | the model file's MTP layer | the MTP draft layer from another GGUF of the same model (checked against it) | drafts only |
| `--no-mtp` | `MK_NO_MTP=1` (engine) | off | no MTP layer: plain decoding at depth 0, no MTP weights or KV slot | drafts only |
| `--lookup` | `MK_LOOKUP=1` | off | lookup (copy) drafts: `copy=1` ahead of `MK_POLICY`'s keys (which still apply), for the engine's own sequence, not `--agents` slots ([lookup drafts](EXPERIMENTAL.md#lookup-drafts): which build, measurements) | drafts only |
| `--lib` | - | `libqwen38mk.so` / `qwen38mk.dll` in the repo root | the engine library | - |
| `--kv` | - | `auto` (launchers `q8`) | KV cache format: `f16`, `q8` (q8_0), `auto` (q8_0 when fp16 does not fit next to ~1.5 GB of working memory, or when `MK_KV` is set; with `--agents` q8_0, which the slots need) | changes (f16 vs q8_0) |
| `--agents N` | `MK_AGENTS` | `0`: one request at a time | up to N requests (1-4) at once, each in a parallel slot of the engine with its own context (`-c`, at most the model's context length, 262,144), decoded together in one batched launch per cycle; images, video and the presence / frequency penalties get a 400, side requests, parking and pinned checkpoints are off ([SERVER.md](SERVER.md#several-agents-at-once---agents)) | greedy: the reply alone, bit for bit (a prompt fed in chunks beside other slots: see `MK_PF_MIX`); sampled: the same distribution, not the same tokens beside other requests |
| `--parallel N`, `-np N` | - | `0` | `--agents N` with `-c` defaulting to 32,768 per slot (llama-server's and open-jet's option) | as `--agents` |
| `--ck-every N` | `MK_CK_EVERY` | `4096` | a DeltaNet checkpoint every N prompt tokens (0: off); the pool has `MK_CK_SLOTS` slots. A long first message gets two near its end besides ([checkpoints](SERVER.md#checkpoints)) | same with exact reuse |
| `--ck-msgs` | - | `1` | a checkpoint at each message start (1 / 0) | same with exact reuse |
| `--ck-pin` | - | `1` | pin the checkpoint at the end of the system message (and where new sessions left the cached one) against eviction, and park it with the conversation: a client's new session resumes after its system prompt and tools | same with exact reuse |
| `--exact-reuse` | `MK_EXACT=1` (engine) | off (launchers on) | reused requests answer exactly as fresh ones: restore a checkpoint and prefill, instead of appending to decoded rows ([MK_EXACT](#exact-reuse-and-checkpoints)) | makes reuse bit-exact |
| `--side-max N` | `MK_SIDE_MAX` | `8192` | side requests: a first-turn prompt of at most N tokens (with parking on: one without tools or with `max_tokens` <= 1024; also any request without tools beside a conversation whose last request had tools) that would discard at least twice its length, and at least `--park-min` tokens, of the cached conversation runs beside it (0: off) | same with exact reuse |
| `--park-mib MIB` | `MK_PARK_MIB` | `9344` | host memory for parked conversations, allocated on first use (0: off; side requests alone then use 1024 MiB) | same with exact reuse |
| `--park-min N` | - | `1024` | conversations of fewer tokens are not parked; a parked one comes back when its prompt reuses at least N more tokens than the cached one's; a side request must spare at least N cached tokens | same with exact reuse |
| `--park-cks N` | - | `2` | checkpoints kept with a parked conversation (the newest ones, besides its pinned ones and the two near a long first message's end) | same with exact reuse |
| `--keep-conversations [DIR]` | `MK_KEEP_CONVERSATIONS` (`1`: the default folder, or a folder) | off | saves the conversations in memory to disk while no request runs and goes on with them after a restart with the same model, build of the kernels and cache settings ([SERVER.md](SERVER.md#after-a-restart-saved-conversations)). Without DIR: `%LOCALAPPDATA%\qwen38-megakernel\conversations` on Windows, `~/.cache/qwen38-megakernel/conversations` (or under `XDG_CACHE_HOME`) elsewhere. Not with `--agents` | same with exact reuse |
| `--keep-idle S` | `MK_KEEP_IDLE_S` | `60` | seconds without a request before the conversations that changed are saved (at least 1) | - |
| `--keep-mib MIB` | `MK_KEEP_MIB` | `32768` | most the saved conversations take on disk; the oldest are deleted first (at least 1) | - |
| `--content-specials` | `MK_CONTENT_SPECIALS` | `text` | special-token text (`<\|im_end\|>`, ...) inside messages, tool results, tool calls and tool definitions: `text` (tokenized as text, so content cannot forge turns) or `parse` (as special tokens, as llama-server does) | changes (tokenization) |
| `--chat-template-file PATH` | `MK_CHAT_TEMPLATE_FILE` (launchers) | the GGUF's template | a Jinja chat template file instead of the GGUF's (llama-server's option) | changes (prompt) |
| `--chat-template TEMPLATE` | - | the GGUF's template | the template itself (`chatml`: llama.cpp's ChatML); the last of the two options wins | changes (prompt) |
| `--reasoning-format` | `MK_REASONING_FORMAT` | `auto` | llama-server's: `auto` / `deepseek` (thinking as `reasoning_content`), `deepseek-legacy`, `none` (left in the content); a request's `reasoning_format` wins | - (formatting) |
| `--think-cap N` | `MK_THINK_CAP` | `auto` | cuts a reply's thinking after N tokens or when an eighth of the reply's `max_tokens` is left (of at least 1,024), whichever comes first, at the next line's end, and lets the model answer; `auto`: only the eighth, and without a `max_tokens` 65,536 tokens at most; `off` or `0`: never ([the thinking cap](SERVER.md#the-thinking-cap)) | a reply past the cap changes, one under it does not |
| `--chat-template-kwargs JSON` | `MK_CHAT_TEMPLATE_KWARGS` | none | defaults under every request's `chat_template_kwargs` (keys `enable_thinking`, `preserve_thinking`, `reasoning_effort`; `enable_thinking` and `preserve_thinking` `true`, `false` or `null`, else the server does not start; `null` counts as left out); the request's own win | changes (prompt) |
| `--temp` | - | `1.0` | sampling temperature of a request that sends none (0: greedy) | - (sampling) |
| `--top-p` | - | `0.95` | top_p of a request that sends none; (0, 1] | - (sampling) |
| `--top-k` | - | `20` | top_k of a request that sends none; <= 0: off (32, the engine's maximum); above 32 refused | - (sampling) |
| `--min-p` | - | `0` | min_p of a request that sends none; [0, 1] | - (sampling) |
| `--mmproj` | `MK_MMPROJ` (launchers) | none: no images | the vision projector GGUF: image and video input, encoded on the CPU (no VRAM) | - |
| `--vision-lib` | - | `libqwen38vision.so` / `qwen38vision.dll` in the repo root | the vision library | - |
| `--vision-threads` | - | `0`: every logical CPU but two (Linux: of those the process may run on: taskset, a container's cpuset) | CPU threads of the image encoder | same |
| `--vision-backend` | - | `auto` | `cpu` (the AVX2 / FMA encoder), `mtmd` (llama.cpp's), `auto` (cpu when the CPU has AVX2 and FMA) | changes (image rows) |
| `--image-min-tokens` | - | `0`: the projector's | fewest tokens per image | changes (image rows) |
| `--image-max-tokens` | `MK_IMAGE_MAX_TOKENS` (launchers) | `0`: the projector's (4096 for Qwen3.x) | most tokens per image; fewer encode faster | changes (image rows) |
| `--image-cache` | - | `8`; the launchers `32` | images kept decoded / encoded for reuse by later requests. The launchers' 32 is as many as one request may carry (`MK_MAX_IMAGES`), so a conversation's earlier images are not decoded again each turn (~0.2 s for a 12 MP JPEG) while they fit `--image-cache-mb`: 32 screenshots of 1080p (~2,000 tokens, ~40 MB each encoded) hold ~1.3 GB | - |
| `--image-cache-mb MB` | `MK_IMAGE_CACHE_MB` | `2048` | most host memory in MB the cached images hold between requests: past it, as past `--image-cache`, the least recently used are freed; the images of running requests count but stay. An image holds its rows once encoded (20 KB a token for the 27B: 80 MB at 4,096 tokens), before that its resized pixels (3 KB a token; the mtmd backend keeps them as fp32, 12 KB a token, beside the rows). At the server's defaults the count binds first (8 images of 80 MB); at the launchers' 32 the megabytes do for images of more than ~3,300 tokens (25 of 80 MB); `0`: no limit but `--image-cache` | - |
| `--video-fps` | `MK_VIDEO_FPS` (launchers) | `2.0` (Qwen3-VL's, as Hugging Face's processor and llama.cpp) | video frames sampled per second, in (0, 30]; two frames make one grid of tokens, after its time as text | changes (video rows) |
| `--video-max-tokens` | `MK_VIDEO_MAX_TOKENS` (launchers) | `0`: `--image-max-tokens` | most tokens per frame pair (0 or at least 8; the cpu backend only); fewer fit longer clips | changes (video rows) |
| `--video-cache` | - | `2` | videos kept decoded / encoded for the next requests of a conversation | - |
| `--video-cache-mb MB` | `MK_VIDEO_CACHE_MB` | `5120`: one clip as long as the model's whole context (262,144 tokens of 20 KB) | most host memory in MB the cached videos hold between requests, counted as for images (a frame pair before its encode: 6 KB a token): past it, as past `--video-cache`, the least recently used clips are freed; the clips of running requests count but stay. `0`: no limit but `--video-cache` (two clips of up to a context each) | - |
| `--video-codecs LIST` | `MK_VIDEO_CODECS` | `h264,hevc,vp8,vp9,libdav1d,libaom-av1,mpeg4,mpeg1video,mpeg2video,mjpeg,gif,theora` (AV1 by libdav1d or libaom-av1: ffmpeg's own `av1` decodes only with a hardware accelerator) | the ffmpeg decoders a client's video may use (ffmpeg's `-codec_whitelist`; decoder names as `ffmpeg -decoders` lists them, comma-separated): a clip that needs another gets a 400 naming its decoder. The list replaces the default one, so to add a decoder copy the default list and append it. Each decoder is code that parses untrusted files in the ffmpeg process: add only what your clients send ([SERVER.md](SERVER.md#video-decoders)) | - |
| `--ffmpeg` | `MK_FFMPEG` | `ffmpeg` (Windows: `ffmpeg.exe`, not `.bat` / `.cmd`) in a PATH folder, absolute entries only (never the current folder), else the imageio-ffmpeg package's | the ffmpeg executable (or its folder) for video input and WebP pictures; without one, both get a 400 | - |
| `-v`, `--verbose` | `MK_VERBOSE` | off | the console's details too: the engine's load steps and libllama's vocabulary log, the host cache's parks, restores, evictions and side-request ends; without it the console has a startup summary, each request's three lines, warnings and errors ([SERVER.md](SERVER.md#the-console)) | - |
| `--plain` | `MK_PLAIN` | off | on a terminal too, the console as log lines with a status line, not the [full-screen view](SERVER.md#the-full-screen-view); a file or a pipe always gets the log lines. Set it where a terminal is attached but nobody watches it (`docker run -t`, a compose service with `tty: true`: `docker logs` would hold screen frames) | - |
| - | `MK_CONSOLE_LOG` | a new file in the temporary directory | the file the full-screen view keeps the console's log in while it is up (removed when it closes; a file already there is emptied and used). A symbolic link (on Windows any reparse point) at that path is not followed: the view is then off, the console shows the log lines and one of them says why. `scripts/serve.bat` sets it, to show the log after a run that ended without closing the screen; it then deletes the file unless you named it | - |

"Same with exact reuse": with `--exact-reuse` these options decide only how much is re-read, never the output;
without it, a reused prompt appends to the rows the previous reply decoded, which is not bit-identical to a fresh
request. Measured effects: `--park-min 4096` against 1024 halved the real evictions (15 to 8) at equal prefill in a
replay of recorded client sessions; with pinned checkpoints a new Claude Code session starts with 8,288 cached prompt
tokens instead of 0, a new Codex session with 8,672 (preset D). More in
[SERVER.md](SERVER.md#the-conversation-cache).

### Server environment variables

Read by the server only (there is no option for them):

| Variable | Default | What it does |
|---|---|---|
| `MK_TIMEOUT_S` | `600` | seconds a connection's read or write may make no progress before the connection closes (llama-server's `--timeout`; `0`: none): idle keep-alive connections, stalled requests. A reply (streamed or not, its headers too) whose writes have waited 60 s in all for its client to read (this, when it is shorter and not `0`) counts as a disconnect: the generation stops and the engine is free |
| `MK_REQUEST_TIMEOUT_S` | `300` | seconds a request may take to arrive, from its first byte to the last of its body, before the connection closes (`0`: no limit): a client sending a byte at a time never hits `MK_TIMEOUT_S`. Generating the reply does not count |
| `MK_MAX_BODY_MB` | `128` | largest request body in MB, Content-Length or chunked; larger ones get a 413 |
| `MK_MAX_INFLIGHT_MB` | `256`, or 2 x `MK_MAX_BODY_MB` when that is larger | request bodies in memory at once in MB, all connections (set: at least `MK_MAX_BODY_MB`), with the reasoning a Responses request's `encrypted_content` inflates to and the ids and texts `/tokenize`, `/detokenize` and the token-count routes make of theirs; what goes past it gets a 503, unless its request is the only one holding any |
| `MK_MAX_CONNECTIONS` | `256` | open connections; a connection past it gets a 503 |
| `MK_MAX_IMAGES` | `32` | images per request; more get a 400. A request holds every image it uses in host memory until it ends, past `--image-cache-mb` if need be: an encoded image's rows take 20 KB a token (80 MB at 4,096 tokens: 2.6 GB for 32 such images, 5.3 GB for 66) |
| `MK_MAX_VIDEO_FRAMES` | `256` | video frames per request, all of its videos (128 s at 2 fps) |
| `MK_STEP_AHEAD` | `1` | step ahead: the engine launches a reply's next decode cycle before it hands over the last one's tokens, so the GPU does not wait while the server decodes, parses and sends them (about 0.13 ms a cycle). Not with `--agents`, nor for side requests. `0`: a cycle starts when the server asks for it. Same tokens, drafts and events either way |
| `MK_SLOW_PCT` | `10` | the console warns when two long replies in a row took this many percent more time per engine cycle than an RTX 3090 needs at their context ([watching the card](SERVER.md#watching-the-card)); `0`: never. A card you run at a low power limit may need a higher number |
| `MK_PF_MIX` | `256` | `--agents`: rows of a waiting prompt fed right before each decode cycle of the decoding slots (`mk_slot_prefill`, then `mk_slots_step`: separate launches), so they keep decoding while a long prompt is read; prompts that one such chunk completes are read one after the other, at most one per slot, before the next cycle; `0`: `MK_PF_CHUNK` tokens between the cycles. With `MK_EXACT` (the `--agents` default) a chunk before the prompt's last ends on the 32-token scan grid (up to 31 tokens off this budget), a last chunk of 32 tokens or fewer joins the one before (so the prompt keeps its checkpoint), and the chunking changes no reply |
| `MK_PF_CHUNK` | `512` | `--agents` with `MK_PF_MIX=0`: prompt tokens fed between two decode cycles (`0`: the whole prompt, the other slots wait); with `MK_EXACT`, on the 32-token grid as `MK_PF_MIX` |
| `MK_PF_SOLO` | `4096`, with one slot `0` | `--agents`: prompt tokens fed per call while no slot decodes, so that a request which arrives meanwhile waits for that many and not for a long prompt's end (`0`: the whole prompt in one call); with `MK_EXACT`, on the 32-token grid as `MK_PF_MIX`. With `-v` the server names it at start (`[mk] slot prefill chunk: 100 tokens (MK_PF_SOLO 100)`) |
| `MK_IMAGE_ALPHA` | `white` | the transparent areas of a PNG, GIF or WebP: `white` (black behind a picture whose visible part is nearly white), or `drop`: the colour the file has under them, mostly black, as llama-server shows them. Read by the vision library. Pictures without transparent pixels are the same with both ([SERVER.md](SERVER.md#images)) |
| `MK_IMAGE_WEBP` | `1` | `0`: WebP pictures are refused also where the server has an ffmpeg to decode them |
| `MK_IMAGE_MAX_PIXELS` | `100000000` | largest image or video frame in pixels, checked from the file header before decoding; also read by the vision library. The server reads it only with `--mmproj`. An image's decode is held to its header's size by fixed limits (no setting: a JPEG's scans, a GIF's LZW strings, the decode's memory at 32 bytes a pixel), which no valid file reaches ([SERVER.md](SERVER.md#limits)) |

`MK_MAX_BODY_MB`, `MK_MAX_INFLIGHT_MB`, `MK_MAX_CONNECTIONS`, `MK_MAX_IMAGES`, `MK_MAX_VIDEO_FRAMES` and (with
`--mmproj`) `MK_IMAGE_MAX_PIXELS` must be positive integers, `MK_IMAGE_WEBP`, `MK_STEP_AHEAD`, `MK_SLOW_PCT` and the
three `MK_PF_*` (with `--agents`) integers >= 0: anything else ends the server at startup with a message. `MK_SIDE_MAX`,
`MK_PARK_MIB`, `MK_IMAGE_CACHE_MB`, `MK_VIDEO_CACHE_MB`, `MK_AGENTS`, `MK_CK_EVERY`, `MK_TIMEOUT_S` and
`MK_REQUEST_TIMEOUT_S` accept `0` (off); `MK_KEEP_IDLE_S` and `MK_KEEP_MIB` start at 1. The server sets `MK_EXACT=1` for
the engine when `--exact-reuse` is given, and with `--agents` sets `MK_EXACT=1`, `MK_PF_CAP=1024` and `MK_CK_SLOTS=1`
unless they are set, and `MK_AGENTS` to the slot count (the engine's load lines then leave out its own warm-up
sequence's KV cache); `-v` sets `MK_VERBOSE=1`. It reports `MK_CK_SLOTS` in `/props`. llama-server's `LLAMA_ARG_*`
variables are not read.

## Engine environment variables

Read by the engine library (server) and the CLI when the model loads, unless said otherwise. Each row shows the values
the code checks: `0` turns a default-on switch off, `1` turns a default-off one on, and "set" means any value turns it
on (even `0`). The measurement and test switches are in [their own section](#measurement-test-and-debug-switches).
A numeric value is read strictly: an integer is an optional sign and decimal digits, a number (seconds, MiB) a decimal
number that is finite, each with any blanks around it (a Windows `set X=60 ` keeps the trailing blank), and an empty
value is the default. Anything else (`O60`, `2048x`, `1.5` for an integer, `inf`) stops the load, or the call that reads
the variable, with a message that names it and its value, e.g. `MK_PF_CAP=O60: expected an integer`. `MK_KV`,
`MK_KV_WIN`, `MK_POLICY`, `MK_PF_CAP`, `MK_PF_SLOTS` and `MK_PF_PARTS` are checked before the weights load, within a
second or two of the start.

### KV cache

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_KV` | empty: q8_0 everywhere | per-layer K / V formats on top of the q8_0 cache ([presets, syntax](#kv-cache-presets)) | changes (lossy, KL-gated) | opt-in |
| `MK_KV_WIN` | `0`: no window | with `MK_KV`: the most recent W positions of every low-bit side also kept as q8_0 in a ring (W up to 2^30, a bound of the ring arithmetic; without `MK_KV`, or when every side of it has 8 bits, the load says it is ignored) | changes (closer to q8_0) | opt-in |
| `MK_KV_ROW` | `2` | which layers of the q8 cache are stored in the row format, both sides Hadamard-rotated with one scale per row ([presets](#kv-cache-presets)), read by integer kernels. `2`: those with 8-bit K and V (the q8 cache without `MK_KV`) and those with K at 5 or 6 bits and V at 5; `1`: the latter only, 8-bit layers are llama.cpp's q8_0 (a scale per 32 values), as they are in a deep-pass build and with `MK_ATT_I8`; `0`: none. `1` and `0` need a [`-DMK_KV_OLD=1`](#engine--d-flags) build, any other stops the load | changes | served |
| `MK_MTP_WIN` | `0`: off | the MTP layer's decode attention sees only the first 32 positions and the last N (up to N + 35: the window starts on a 32-position tile, for all of a pass's rows). Draft acceptance falls from 97% to 88-90% at 101.6k context for any window of 1k-16k, 5-7% fewer tok/s. For the engine's own sequence: two and more parallel slots draft over the whole cache (a console line says so) | drafts only | slower |

### Exact reuse and checkpoints

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_EXACT` | `0`; the server sets `1` with `--exact-reuse`, and with `--agents` unless set | exact reuse: every prefill row comes out the same however the sequence was cut into prefill calls and chunks, as long as a prefill starts on the absolute 32-token grid (the engine warns, once, when one doesn't; the server's checkpoints are all on it) (prefill attention over absolute key segments, checkpoints on that grid, window rings saved with each checkpoint). The server then restores the last checkpoint at or before the point where a prompt diverges and prefills from there instead of appending to the reply's decoded rows. Cost: a 98k prefill from scratch +1.3%; a follow-up turn re-reads the previous reply (11.6k chat: 167 instead of 78 ms); edits cost the same | reuse = fresh, bit for bit; the prefill arithmetic differs from `0` (KL within noise: 98.662% / 0.00118 vs 98.654% / 0.00116) | served |
| `MK_EXACT_SEG` | `4096` | exact mode: positions per absolute key segment of the prefill attention (rounded down to a multiple of 32). Against 8192 on a 98k prompt: the same time from scratch, faster for a restore plus 32 tokens | changes (another fold order); reuse stays exact at any value | option |
| `MK_EXACT_SPLIT` | `1` | exact mode: the last wave of attention work is split into segment units to balance the GPU; `0`: whole items only | same (every split gives the same rows) | option |
| `MK_CK_SLOTS` | `10`; the CLI and `--agents` keep 1 unless set, the C API 8 | DeltaNet checkpoint slots in pinned host memory (1-64; ~0.17 GB each). Pinned checkpoints (`--ck-pin`) take slots from this pool. With `--agents` the engine's own sequence only warms up: each slot has its own checkpoints (`MK_SLOT_CK`). When pinned host memory runs out, the pool keeps the slots it got (with none: one slot in device memory), with a warning; with `MK_EXACT` and `MK_KV_WIN` a slot also needs pinned memory for its KV window rings (the pool keeps the slots before the first that got none; no pinned memory at all stops the load) | same with exact reuse | served |
| `MK_CK_DEVICE` | `0` | `1`: a single checkpoint slot in device memory instead of the pinned-host pool (refused when `MK_EXACT` and `MK_KV_WIN` are both set) | same | earlier path |

### Speculation (drafts)

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_POLICY` | empty: the defaults | the draft-depth policy as `key=value,...` ([keys](#mk_policy-keys)); the CLI's `--policy` sets it per job | drafts only | option |
| `MK_DRAFT_SK` | `1` | the draft head reads a table of 344 bytes per row of its lm_head rows (11 MiB) and scores only the best 8 rows of each block with the rows themselves ([SKETCH.md](SKETCH.md)): 0.045 ms per draft instead of 0.128, +1.3% to +1.8% decode; `0`: every row, or its Q4_K copy | drafts only | served |
| `MK_DRAFT_Q4` | `1` | the draft head without the table (`MK_DRAFT_SK=0`, policy `dsk=0`) reads a Q4_K copy of its lm_head rows (91 MiB of VRAM, 0.8 s to make): made at load when there is no table; `0`: lm_head itself | drafts only | served |
| `MK_HEAD_SK` | unset | decode launches bound every word's logit with a table of one bit per weight of lm_head (165 MiB, 0.7 s of load time) and score only the words that can still matter with lm_head's own rows, on [two int8 digits](SKETCH.md#two-digits) as the full pass does: 0.25 ms (greedy) to 0.45 ms per launch instead of 1.2, about +3% decode. Unset: on when the table leaves `MK_VRAM_MARGIN` free beside the KV cache and the prefill chunk picked without it, else off with a line that says so. Parallel slots read it too and it stays beside them; only a slot size given by hand that fits without it alone takes its memory. `1`: always, `0`: never (the slots' context gets the 165 MiB). Same tokens but for a proven chance below 1e-12 per row ([SKETCH.md](SKETCH.md)). Needs 82 SMs | same (proven rest risk) | served |
| `MK_LOUD` | `1` | decode rounds the inputs of its weight products to 8 bits with one scale per 32 channels, as llama.cpp does. One residual channel of Qwen3.8-27B is 45 to 69 times above the average, and its 31 neighbours lose nearly all their steps. `1`: that channel stays out of the rounding in front of the DeltaNet projections and the FFN's gate and up, and its part is added in fp32 from a column made at load (12 MiB; the channel is found from the file's norms, a file without one runs as with `0`) | decode's bits; closer to exact arithmetic | served |
| `MK_MTP_Q4` | `1` | the MTP layer's matrices of any type but Q4_K and IQ4_XS are re-quantized to Q4_K at load (UD-Q4_K_XL: -107 MiB). The file is not touched, and only the drafts change, never the model's output. Always on: `0` (as stored) and `ab` (both copies) are refused ([why](ENGINE.md#the-gguf)) | drafts only | served |
| `MK_MTP` | unset | the MTP layer from another GGUF of the same model (as `--mtp`; the CLI's and server's options win) | drafts only | option |
| `MK_NO_MTP` | unset | `1`: no MTP layer, plain decoding at depth 0 (as `--no-mtp`) | drafts only | option |
| `MK_MTP_KVC` | `1` | the MTP catch-up rows before the last 5 compute K / V only; `0`: the full pass (with `--agents` the batched passes keep `1`'s form). +0.9% at 38k, +0.7% at 101.6k | same (identical drafts) | served |

### MK_POLICY keys

`MK_POLICY` (and the CLI's `--policy`) take comma-separated `key=value` items; an empty string means the defaults.
Every key but `loud` changes only which drafts are made and verified, never the output (greedy ids identical; sampled
output keeps its distribution). The defaults are tuned on replayed decode logs.

| Key | Default | What it does |
|---|---|---|
| `depth` | `1` | `1`: always up to the `-d` drafts; `0`: one fewer (at least 3) after a cycle with a rejected draft; `2`: one more than the last cycle accepted, within [`dmin`, `-d`] |
| `dmin` | `1` | the least drafts for `depth=2` |
| `stop` | 0.4 from draft 2 on | stop drafting after a draft when the running product of the MTP's top-1 probabilities falls below this (every draft) |
| `drop` | none (the deepest draft: `droplast`) | drop a draft whose running product falls below this (every draft) |
| `stopK`, `dropK` | - | the same for draft K alone (K = 1-7; 1-15 in a deep-pass build), e.g. `drop4=0.4` |
| `droplast` | `0.4` | drop the deepest draft below this |
| `g7` | `1` | the gates for depths above 5: stop after drafts 2-4 below 0.25, drop draft 5 below 0.3, stop after drafts 5-6 below 0.3, never drop the deepest draft. Any explicit `stop`, `drop`, `stopK`, `dropK` or `droplast` key turns it off, unless `g7=1` follows it. +2.0% at 38k and +4.1% at 101.6k greedy, together with `MK_MTP_KVC` |
| `dstop` | `0.5` | [deep-pass build](EXPERIMENTAL.md#the-deep-pass) at depths above 7, with `g7`: stop after drafts 8 and later below this (after draft 7 below `stop`'s 0.4) |
| `tier` | `3` | deep-pass build: a cycle verifies its drafts past the 7th (the 16-row pass) only when the sum of the running products of their MTP probabilities, the MTP's own estimate of how many of them will be accepted, is at least this; else up to 7 drafts. `0`: no such condition. With sampled drafts verified by sampling (`h1=1`), the sum uses only what is known before the 8th draft is drawn: the running product through the 8th draft's probability, then that probability again for each further draft up to the depth (choosing by the later drafts' own probabilities which drafts get verified would bias the output) |
| `dctx` | off | from position N on, at most 4 drafts |
| `chain` | `1` | what the gates compare: `1` the running product of the top-1 probabilities, `0` each draft's own top-1 probability, `2` with sampled drafts the product of the drafted tokens' own probabilities (drop gates off) |
| `h1` | `1` | when sampling, draft by sampling the MTP head (`0`: its top-1 token) |
| `dsk` | `1` | the draft head: `1` its table of 344 bytes per row (`MK_DRAFT_SK`), `0` every row |
| `msk` | `1` | the main head while it has its table (`MK_HEAD_SK`): `1` the table, `0` every row, `2` both, every row's result compared, with parallel slots too (the counts go to stderr when `msk` changes and at the end) |
| `dq4` | - | the draft head without the table (`dsk=0`): `1` the Q4_K copy of its rows, made at the first use, `0` lm_head (from the next launch) |
| `copy` | `0` | `1` (the server's and the CLI's `--lookup`, `MK_LOOKUP=1`): lookup drafts. When the sequence's last `cmin` tokens occurred earlier in it, the tokens that followed the newest such occurrence are verified in place of the MTP's drafts, as many as the draft depth (`-d`, 4 from `dctx` on; none at 0): more than 7 only in the 16-row pass of a deep-pass build loaded with `-d` 8 or more (the engine's own sequence, not parallel slots; [EXPERIMENTAL.md](EXPERIMENTAL.md#lookup-drafts)) |
| `cmin` | `16` | the tokens the end of the sequence must match before a copy is proposed, 4 to 64 |
| `cmiss` | `4` | a lookup cycle that accepts fewer drafts than this doubles the required match (16, 32, 36 with the defaults); one that accepts all of them steps it back down |
| `cmax` | `36` | the longest match the backoff asks for, 4 to 256 (at or below `cmin`: no backoff) |
| `ctail` | `0` | MTP drafts kept at the tail of a lookup cycle whose source goes on (`0`: none, the MTP's catch-up rows still run); up to 7, 15 in a deep-pass build |
| `cwide` | `1` | `0`: lookup cycles verify at most 8 tokens, also in a deep-pass build (A/B against the 16-row pass) |
| `newest` | `1` | the draft vocabulary of a conversation with more than 4,095 words outside the 33,280 fixed ones: `1` the ones used last, `0` the first ones (from the next prompt on) |
| `feed` | `8` | sampled replies: how many of the main model's best words in each verified row join the draft vocabulary for the rest of the reply (0-32; `0`: only the conversation's own words). A seeded reply differs between two values, its distribution does not. Above `8` it can also depend on whether the main head has its table (`MK_HEAD_SK`), which completes the best 8 words of a row |
| `blk` | `1` | sampled replies: `1` verifies a cycle's drafts as one block instead of one by one (block verification, [arXiv 2403.10444](https://arxiv.org/abs/2403.10444)), so a later draft can save an earlier one. Its random numbers carry the cycle's position: a seeded reply differs from `0`'s, its distribution does not. Greedy replies keep the per-draft rule; for parallel slots (`--agents`) see `lblk` |
| `bstop` | by position: 0.1 at the start, 0.25 at 100k, 0.45 from 233k on | `blk=1`: a cycle always makes 4 drafts, and the rest only when the running product after draft 4 is at least this. It replaces `g7`'s gates there; explicit `stop` / `drop` keys replace both |
| `reuse` | `1` | `blk=1`: `1` mixes the main model's answers behind a rejected draft into the next drafts where their context comes back to the same word |
| `tune` | `7` | forms of the kernel's phases with the same bits, a sum: `1` and `2`: the FFN's (from 5 rows on) and the attention's partial sums are discarded from the L2 cache once they are summed, not written back to memory (together 0.6% off a cycle's main pass on an RTX 3090); `4`: the gate and up step's stores run their rows' shuffles interleaved (0.1% off the FFN) |
| `loud` | `1` | decode with (`1`) or without (`0`) the loud channel kept out of the 8-bit rounding (`MK_LOUD`, whose columns it needs). Other bits |
| `mix8`, `mix5` | `28672`, off | for 8-bit layers without the row format (`MK_KV_ROW=1`, a `-DMK_KV_OLD=1` build), the same bits: past position N they run the low-bit layers' decode attention, in 8-row launches (`mix8`: 3% faster attention at 45k tokens, 5.8% at 109k, slower below about 27k) and in launches of up to 5 rows (`mix5`: slower up to 45k, not measured beyond). A `-DMK_ATT_I8=1` build that runs with `MK_ATT_I8` has both off and refuses them |
| `mtp1` | `1` | the same drafts: in contexts of `dlfrom` positions and more the draft head runs its attention and everything behind it for the one row whose output is read, also after a launch that accepted several drafts (quantized cache). `0`: for every row, and no `dlist` |
| `dlist`, `dlfrom` | `266`, `12288` | the same output from other drafts (needs `mtp1=1`): in contexts of `dlfrom` positions and more, the draft steps after a launch's first read only the `dlist` blocks of 32 positions (0-606; `0`: every position) that weighed most in the first step, and the newest 1,024 positions. `266` fills the GPU's blocks evenly. 7 drafts per cycle take about 4% less time at 97k tokens on q8_0, 3% on preset F, with as many of them accepted. The list starts at 32 `dlist` + 1,024 positions at the earliest |

No gates: `depth=0,drop=0,stop=0,chain=0,h1=0` (adaptive depth, top-1 drafts; the deepest draft is still dropped below
`droplast`, 0.4), the A/B baseline for the defaults.

Parallel slots (`--agents`): a launch that decodes two or three slots together runs without the `stop` / `drop` /
`droplast` gates (its rows hold every draft, gated or not); four slots make 4 drafts each, without the gates too, and
the drafts most likely to be accepted get the rows. `lwide` changes the rows of two slots, `lblk` how sampled drafts are
verified. Greedy replies stay the same, a seeded sampled reply of a slot beside others can differ between its values,
its distribution does not:

| Key | Default | What it does |
|---|---|---|
| `lwide` | `0` | for two agents that write code or think about it: `1` lets two slots make up to `-d` drafts each, with the gates of a slot alone (`g7`), and verifies them in the 16-row pass when the first three confidences of both promise a token more there than 4 rows each give. Agent text gets 9% to 10% more tokens per second, prose 3% fewer |
| `lblk` | `5` | launches of this many slots or more, `2` to `5` (`5`: never), verify a slot's sampled drafts as one block (`blk`), without `bstop` and `reuse` |

### Prefill

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_PF_CAP` | the engine picks it (the load's KV cache line names it). With exact reuse (`MK_EXACT`) its scratch lies in the output layer's memory (`MK_PF_HEAD`) and takes no VRAM: `2048`, and for an `MK_KV` cache with `MK_KV_WIN` above 96k context `1280` (`1920` on a GPU of 100 SMs or more). Where the scratch has VRAM of its own, the largest that leaves `MK_VRAM_MARGIN` free beside the cache: of these, `1024`, `768` (a window cache above 96k: `640`) and `512`, and with exact reuse and no window `2048` only when another GiB stays free. `--agents`: `1024` | tokens per prefill chunk, 128-2048 in steps of 128. A larger chunk is not always faster (the cost follows how the GEMMs' blocks fill the GPU's SMs): a q8_0 prefill of 101k tokens took 3.1% longer at 896 and 1.4% longer at 1152 than at 1024, and 0.7% less at 1536 (the same rows at each). At 1024 prefill is 0.2-0.45% slower than at 2048 on UD-Q4_K_XL (RTX 3090; 3% on an RTX 4090, whose 128 SMs a 1024 chunk's matrix blocks do not fill). With exact reuse a chunk takes 0.22 MiB of page-locked host memory per token (225 MiB at 1024, 450 at 2048); a scratch of its own takes 0.25-0.32 MB of VRAM per token. With exact reuse a window cache's prefill attention runs in pieces that end at multiples of 640 positions, which a 1280 (or 640) chunk keeps whole in a prefill that starts on such a multiple, as a fresh prompt's does: prefill 2.3-2.4% faster than at 1024 at 240k-258k (presets D and F). With exact reuse and `MK_KV_WIN` up to 1,280 the engine lowers it to the window ring's length (1,280 or 1,920: a chunk must not wrap the rings a checkpoint saves) and says so at load. With `MK_VERBOSE` the load names the chunk it runs and the one asked for (`[mk] prefill chunk: 1280 tokens (MK_PF_CAP 2048)`) | same with exact reuse; not checked without | served |
| `MK_ATTN_S8` | `1` | layers without the row format (`MK_KV_ROW`), prefill attention: `1` int8 Q K^T with one Q scale per 32 dims (+16.7% prefill at 101.6k); `0` fp16 tensor cores. Another value stops the load | changes | served (`1`) |
| `MK_PREFILL` | batched | `mk`: prompts go through the decode megakernel instead of the batched prefill kernels; slower even at 42 tokens (460 vs 404 ms) | changes | earlier path (upstream's) |
| `MK_PF_Y1` | `0` | `1`: exact mode keeps the full-size y1 prefill buffer instead of the smaller one it needs when every gate / up pair is fused (about -44 MiB) | same | debug |
| `MK_PF_HEAD` | `1` | exact mode (`MK_EXACT=1`): the prefill's scratch lies in the memory of the output layer, which no prefill kernel reads, instead of taking its own (307 MiB less device memory at a 1,280 chunk, 245 at 1,024, 491 at 2,048). Page-locked host memory keeps the output layer's rows meanwhile (282 MiB at 1,280), and they come back before the next decode launch, nearly all of them while the prefill still runs. `--kld` scoring reads the output layer inside the prefill, so its first run takes a scratch of its own and is refused when none fits. `0`: the scratch has device memory of its own, as without exact mode (set after a load with `1`, the next prefill takes such a scratch beside it: both can be timed in one process). `2`: `1`, and the rows are compared with the host's before a launch reads them (tests; slow). Without page-locked memory for the copy the load goes on as with `0` and says so | same | served |
| `MK_PF_LASTW` | `16384` | exact mode, 8-bit and lower caches: on prompt rows the last attention layer reads its newest 16,384 to about 20,000 positions instead of all, because only the draft head uses its result there. Where a row's window starts depends on its position alone, so a prompt read on from a checkpoint still gives the reply it gives when it is read whole. A context of up to that many tokens is not affected. With a window ring (`MK_KV_WIN`) the last 640 positions of a context are read in full, so a conversation saved with a longer context is not taken over inside them. `0`: every position; another value is the window's length in positions | the same greedy replies; a seeded sampled reply behind a longer context differs from `0`'s, its distribution does not | served |
| `MK_PF_SLOTS` | `1` | exact mode, prefill attention: where the partial sums of its split items go. `1`: all the scratch that is idle at that moment (1,190 slots at a 1,280 chunk with preset F); `0`: two of those buffers (713), too few for the best split from about 150k tokens of context on. Read at every prefill | same (every split gives the same rows) | option |
| `MK_PF_PARTS` | `2` | a prefill GEMM may run as two launches, whole 128-token tiles and the rest in a smaller tile, where one would pay for a nearly empty last wave of blocks: `2` every GEMM on the main stream, `1` only those that run alone, `0` never. Changes chunks shorter than `MK_PF_CAP`, the last one of a prompt. Read at every prefill | same (every tile gives the same bits) | option |
| `MK_PF_BN` | `0`: by prompt size | force one token tile for every prefill GEMM: 32, 64 or 128 | same (32 checked byte-identical on Q4_K_M) | debug |
| `MK_PF_SYNC` | `0` | `1`: wait for each prefill chunk before queuing the next (GPU idle per prefill at 38k 11.8 ms vs 0.19 ms on native Windows, no measurable change in prefill time) | same | earlier path |
| `MK_K8` | `0` | bit `1` (other bits are ignored): the delta-net alpha / beta kernel `pk_ab2` on a second stream next to the in-projection GEMMs (opt-in, not measured) | same | option |
| `MK_PFX` | `0` | prefill launch order, bits (each set bit selects a non-default order): `1` no side streams for a layer's independent GEMMs (the delta-net gate next to qkv, attention k / v next to q), `4` `pk_ab2` after the in-projection join, `8` attention k and v both on side streams. Other bits are ignored, with a warning ([Former environment variables](#former-environment-variables)) | same | earlier path |

### Parallel slots (`--agents`)

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_SLOT_RESERVE_MIB` | `768` | device memory in MiB that stays free beside the slots (0 .. 16,777,216), free as `nvidia-smi` shows it after the slots have opened: with `-c 0` they take the most context that leaves it, a larger `-c` is refused. Where the driver's NVML library does not answer on Windows or WSL2 the default is `1280` by CUDA's number, which counts about 450 MiB of the desktop's memory as free. A Windows desktop shares the card and takes and gives back 500 MiB within an hour: with less left over, its driver moves the engine's memory to system memory and decoding becomes many times slower | - | option |
| `MK_SLOT_SPILL` | `0` | `1`: no check that the slots fit in the free device memory (plus the memory pool's unused reserve) before they are allocated. Without it a `-c` that does not fit is refused at once, naming what it needs, what stays free and what is free; with it a Windows / WSL2 driver's CUDA sysmem fallback (on by default; [switched off](ENGINE.md#kv-cache), the allocation fails) puts the rest in system memory (charged to Windows commit; the KV cache is then read over PCIe) | same | option |
| `MK_SLOT_CK` | `2` | DeltaNet checkpoints per slot (1-64; where a slot's next prompt resumes when it diverges inside the slot's sequence), in pinned host memory: when that runs out, a slot keeps fewer, with a warning | same with exact reuse | option |
| `MK_SLOT_SHARE` | `2` | with exact reuse: how many shared checkpoints the slots have beside their own (0-16, each as large as one of `MK_SLOT_CK`'s, in pinned host memory). One is saved where a prompt's system block with its tools ends (the server names the position to `mk_slot_begin2`) and one where a prompt parts from another slot's, each 1,024 tokens or more past what the slot reuses. A prompt that begins the same in another slot starts there: its cache rows are copied on the GPU, the state comes from the checkpoint. A slot's own checkpoints serve the other slots too. `0`: every slot reads its whole prompt | same | served |
| `MK_PAR_RMAX` | unset | a value up to 8: batched slot passes of 8 rows (the verify pass's width) instead of the build's `MK_PAR_RMAX` (16). The engine prints which it runs at load (`parallel slots: batched passes of ...`) | same | debug |

### Memory and host store

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_STORE_CHUNK_MIB` | `32` | chunk size of the host store that holds parked conversations and side requests: pinned chunks allocated on first use and reused | - | option |
| `MK_STORE_LIVE` | `1`; the server's `--exact-reuse` sets `0` unless it is set | `0`, with `MK_EXACT=1`: the copy of a parked or set-aside conversation leaves out its live recurrent state and window rings (174 MiB, 288 MiB with preset D or F): with exact reuse a conversation only ever resumes at a checkpoint, which holds its own. After an unpark or a side request the engine then refuses a prefill or step until a rewind to a checkpoint or a reset | same | served |
| `MK_STACK_LIMIT` | `0` | a CUDA per-thread stack limit in bytes above the megakernel's frame. For a nearly full GPU the engine sets the limit to the larger of the two right after the CUDA context is made (before the weights) and keeps it, and loads the kernels' code (loaded on first use) before the KV cache, so neither is placed last. The driver reserves local memory for every thread slot (1,536 per SM) by the larger of the limit and the kernels' own frames: on an RTX 3090 the megakernel's 752-byte frame reserves ~90 MiB (the parallel slots' kernel: 768 bytes, ~92 MiB), the driver's 1 KB default would reserve ~123 MiB | - | option |
| `MK_ROPE_WIN` | `1` | the device holds 4,096 rows of the RoPE table (1 MiB), those around the positions that run, instead of one row per position of the context (256 bytes each: 57 MiB at 232,000). The whole table stays in ordinary host memory. Parallel slots read a whole table of their own. `0`: the whole table on the device, as for a context of up to 8,176 positions | same | served |
| `MK_VRAM_MARGIN` | `384` | MiB that the KV fit check keeps free past what it counts. Before the KV cache is allocated it is checked against the free device memory: its bytes plus the RoPE table (`MK_ROPE_WIN=0`), the prefill scratch (when it takes memory of its own: `MK_PF_HEAD`), the scoring launches' logits and this margin must fit, else the load stops with the `-c` that fits; at load end and after the first launch a full device is reported (the CUDA sysmem fallback of Windows / WSL2, where it is on, then keeps part of the process in system memory: slower decode that varies per process). The margin covers the memory pool's overshoot (~100 MiB at a full cache) and the free figure's movement with the desktop's own use (up to ~150 MiB between processes on WSL2) | same | option |
| `MK_VRAM_OVERCOMMIT` | `0` | `1`: the KV fit check warns instead of stopping the load | same | option |
| `MK_EMBD_DEVICE` | `0` | `1`: token_embd in device memory (+0.72 GB of VRAM) instead of mapped pinned host memory, whose rows the kernels fetch over PCIe (no measurable time difference) | not checked (the same rows) | debug |

### Model load

The first two only change how the load runs: the weights on the device are the same bytes (a weight digest compared
them). With them and the load's built-in threads and device work (the weight uploads on a worker thread, the wide-verify
re-layout on the GPU, the MTP layer's re-quantization in the background, a pool of row workers) the CLI loads in 11.9 s
cold / 7.4-8.3 s warm (59.7 / 32.4 s without all of them), and the server is ready in 8.5 / 12.2 s (30.1 / 59.7 s
without).

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_LOAD_IO` | `8` (native Windows: `16`) | read-ahead threads over the GGUF, at most 3 GiB ahead (`0`: off) | same | served |
| `MK_LOAD_PINBG` | `1` | `0`: token_embd's pinned host table allocated in turn instead of on a helper thread (the helper's pin may hold up the loading thread's device allocations) | same | earlier path |
| `MK_VOCAB_SERIAL` | `0` | CLI and server (C API `mk_new`): `1` loads the tokenizer before the engine instead of next to it | - | debug |
| `MK_VERBOSE` | unset (the CLI: on) | set, and not `0`: the load's details on stderr (its steps and times, the weight layouts, the KV fit, libllama's vocabulary log) and the other engine notes; otherwise its warnings, errors, the KV cache line and a load summary (`[mk] loaded in 5.3 s: weights 16.82 GB on the GPU, 82 SMs`). The server's `-v` sets it | - | option |
| `MK_STATE_WARM_MS` | `1000` | CLI `--state-dir`: GPU warm-up in ms before decoding from a restored state file (`0`: off). Decode right after a 38k restore: 117 / 166 tok/s without, 168 / 168 with | same | served |

### Keep-warm and watchdog

| Variable | Default | What it does | Output | Status |
|---|---|---|---|---|
| `MK_KEEP_WARM_S` | `120` | seconds the engine keeps the GPU's clocks up after each server request with a one-block, 32-thread polling kernel (`0`: off; the CLI never warms). A short reply after 65 s idle started in ~65 ms instead of 391-397 ms and decoded at 80.2 instead of 61-63 tok/s (native Windows); an RTX 3090 draws ~165 W while warm instead of 30-35 W idle | same (reply text identical) | served |
| `MK_KEEP_WARM_LOAD` | `1,32,50,0,0` | the warm load as `blocks,threads,on_ms,off_ms,spin` (measurement knob: only a continuous load holds the clocks) | - | debug |
| `MK_WATCHDOG` | `60` | seconds a decode launch may take before the engine stops with an error and exit code 3 (prefill chunks, checkpoint copies, the weight upload and the keep-warm load get at least 120 s; `0`: plain blocking waits). It turns a GPU fault the runtime does not report into a message instead of a hang. Time in which the process was stopped or the PC slept does not count | - | served |
| `MK_WATCHDOG_SPIN` | `0.25` | seconds a device wait polls the GPU without pause before it sleeps between polls (100 us, 2 ms after 2 s). A decode launch takes 20-35 ms, so with the default the wait sees each launch end at once, at the cost of one CPU core at 100% while the engine generates (and for the first 0.25 s of each wait while it reads a prompt). The CUDA runtime's blocking waits (`MK_WATCHDOG=0`) do the same: they spin when the machine has more logical CPUs than GPU contexts. `0`: the waits sleep from the start, which frees the core. A 3,071-token decode used 6-8% of one core at 97.0 instead of 97.2 tok/s (Linux, WSL2), and 1% of one core at 89.1 instead of 90.1 tok/s on native Windows, whose high-resolution timer wakes later | - | option |

### Former environment variables

These switches selected earlier forms of a kernel or of the model load; only the served form is in the source. The
engine ignores them and warns at load when one is set.

| Former variable | Built in | What it selected | Output against the removed form |
|---|---|---|---|
| `MK_K1` | `1` | `0`: the DeltaNet input projection dealt its alpha / beta items to warps 0-3 (+ 4) of every block, which also take a qkv / z tile (`1`: the block's warps with one tile fewer; with `MK_K2`, decode +0.98..+1.58%) | same |
| `MK_K2` | `1` | `0`: the split-K residual combine loaded its partial sums token by token (`1`: `MK_K2_TB` tokens' loads together) | same |
| `MK_K6` | `6` | the attention projection's items, bits: without `4` each Q8_0 k / v tile was one item (`4`: two 8-row items, 88.5 to 78.0 us per call); without `2` the items were dealt in contiguous runs per block (`2`: across the blocks, per cycle -0.04 ms at 16 rows, -0.06 at 8, -0.02 at 40k context) | same |
| `MK_DATTN` | the pipelined decode attention for q8_0 layers (`attn_core_q8`) on chunks of more than one K / V tile | `0`: the earlier, unpipelined `attn_core_t` on every chunk (the pipelined one: decode +18.7% at 101.6k, +7.3% at 38k) | same |
| `MK_PF_GLU_MIX` | `1`: a prefill gate / up pair of two weight types (or layouts) with a mixed-type kernel runs as one fused GEMM | `0`: such a pair as two GEMMs into fp32 rows plus a GLU kernel (and the exact mode's larger y1 buffer) | same |
| `MK_K8` bits `2`, `4` (bit `1` remains) | `pk_norm_quant1` (x read once, kept in registers) and `pk_dn_prep_t` (4 tokens per block, each conv input read once): each -27..-29% in isolation, no measurable prefill change | without bit `2` `pk_norm_quant` (x read twice), without bit `4` `pk_dn_prep` (one token per block) | same |
| `MK_K8_NT` | `4` tokens per `pk_dn_prep_t` block | `8` tokens per block (slower) | same |
| `MK_PFX` bits `2`, `16`, `128` (the other bits remain) | the prefill delta-net scan with the `pk_dn_tri` pre-pass of its state-independent chunk matrices (`pk_dn_scan4`); `pk_ab2`; `pk_conv_ring` with every float4 load before the stores | `2` the scan without the pre-pass (`pk_dn_scan` alone); `16` `pk_ab` (the same values in more shared-memory loads); `128` `pk_conv_ring` copying one float per thread and step (14.8 vs 3.4 us per delta-net layer at 1024 tokens) | same |
| `MK_ATTN` | `0` | `1`: the original prefill attention kernel (q8_0 only, no `MK_KV`); the served kernels are 41.6% faster at 101.6k | changes |
| `MK_ATTN_SPLIT` | `1` | `0`: no tail split of long rows in the prefill attention (the last wave of equal items mostly idle; exact mode never splits) | changes |
| `MK_ATTN_PV16` | `1` | `0`: the prefill attention's P V accumulated in fp32 instead of fp16 per tile (fp16 runs the tensor cores at full rate; no measurable KLD change) | changes |
| `MK_PFX` bit `64` | clear | `pk_attn8` instead of `pk_attn9` for the prefill attention on the q8 cache: the same values with more instructions per tile (prefill 2.3-10.3% shorter with `pk_attn9` at 40k-258k on F, D and q8_0) | same |
| `MK_PFX` bit `256` | clear | `pk_attn2_comb` (the prefill attention's split merge) with 12 rows per warp instead of one row per warp: 45.8 vs 8.6 us per attention layer | same |
| `MK_REENC3` | Q3_K and IQ3_S in their own layouts ([ENGINE.md](ENGINE.md#the-gguf)) | `1`: Q3_K and IQ3_S re-encoded to Q6_K at load, which also let a Q3_K / IQ3_S `output.weight` through the head's type check (Q6_K or Q8_0) | same |
| `MK_IQ4NL_Q8` | IQ4_NL in its own layout | set: IQ4_NL tensors re-encoded to Q8_0 at load (the same values at 1.9x the bytes) | same |
| `MK_AB_F32` | Q8_0 DeltaNet alpha / beta weights as int8 rows, the norm weight applied on the fly | set: those weights folded into fp32 rows at load (+66 MiB) | same |
| `MK_LOAD_ASYNC` | `1` | `0`: weight uploads on the loading thread instead of a worker thread | same |
| `MK_LOAD_GPURL` | `1` | `0`: the wide-verify weight re-layout on the CPU instead of the GPU (the loader still makes it on the CPU for a matrix the GPU path does not take) | same |
| `MK_LOAD_RQBG` | `1` | `0`: the MTP layer's Q4_K re-quantization in turn instead of in the background | same |
| `MK_LOAD_POOL` | `1` | `0`: no pool of row-worker threads (the pool gains nothing measurable) | same |
| `MK_RESERVE_EARLY` | `1` | `0`: the stack limit, the kernels' code and the device buffers after the KV cache, with no KV fit check or full-device report (`MK_VRAM_OVERCOMMIT=1` loads past the check) | same |
| `MK_CUDAMALLOC` | `0`: device buffers from the stream-ordered memory pool (plain `cudaMalloc` on a device without memory pools) | `1`: one `cudaMalloc` per buffer, which rounds each to 2 MiB pages (~0.5 GB more over the ~900 weight tensors) | same |

## Compile-time flags

### The served build

`make` and `build.ps1` compile the served engine without flags: `MKFLAGS` is empty by default and takes only the debug
and experiment flags below and the opt-in deep-pass build's `MK_MAXD=16` (not in this version). A running server reports
them in `/props` (`build_info`).

The engine always runs wide verify (the verify pass on int8 tensor cores, up to 7 drafts; up to 15 with `MK_MAXD=16`),
every main-layer Q6_K matrix fragment-ordered on the tensor-core path (ms per cycle -1.5% at 101.6k and -2.6% at 38k
on q8_0), the split DeltaNet barrier, the per-chunk ffn_down waits and the host egress ([ENGINE.md](ENGINE.md)). What
it takes to compile: [BUILDING.md](BUILDING.md#requirements).

Wide verify measured against a dp4a verify pass of at most 4 drafts (another summation order, not in the source):
[BENCHMARKS.md](BENCHMARKS.md#wide-verify-2026-10-13).

### Former flags

These compile-time switches are built in at their served values; the other arms are not in the source. A `-D` for one
of them stops the build with an error that names it.

| Former flag | Built in | What it does | Output against the removed arm |
|---|---|---|---|
| `MK_WV` | `1` | wide verify: the main-pass matrix products run as int8 tensor-core GEMMs on a weight layout made at load, at every token count | changes (another summation order; still depth-invariant) |
| `MK_MAXT` | `8` | most tokens of one verify pass, 1 + drafts: 8 allows 7 drafts (more: [`MK_MAXD`](#engine--d-flags)), and every ffn_down runs on the tensor-core path (the removed `5`: up to 4 drafts, and not every ffn_down there) | changes |
| `MK_C1` | `1` | per-chunk waits instead of a grid barrier between the ffn gate / up and ffn_down phases: +0.41% at 38k, +0.59% at 101.6k, +0.44% short | same |
| `MK_EGRESS` | `1` | each launch's control block reaches the host through mapped memory, barrier counts carry across launches, draft-vocabulary uploads run asynchronously (+2 MiB): +0.74..+1.34% on Linux over two holds, +0.8..+1.0% native Windows | same |
| `MK_WV_Q6F` | `1` | every main-layer Q6_K matrix fragment-ordered on the tensor-core path: ms per cycle -1.5% at 101.6k, -2.6% at 38k (q8_0) | changes (KL 0.00119 mixed after it) |
| `MK_K5` | `1` | the DeltaNet projection -> core grid barrier becomes a split barrier: the 48 heads go to the first 48 blocks that finish, which load their state and replay accepted drafts before they wait. +1.11% at 38k, +0.75% at 101.6k | same |
| `MK_GSYNC` | `0` | the grid barrier's form: `0` upstream's; `1`-`3` flag-broadcast and relaxed-polling variants, slower (0.61-0.94 us against 0.51-0.55 us per barrier). The barrier benchmark (`MK_GSB`) runs every form | same |
| `MK_K7` | `1` | the DeltaNet state laid out so that each warp access is contiguous: the core phase 26.7 -> 18.3 us per call; `0`: upstream's layout | same |
| `MK_W48` | `1` | decode attention for 6-8 tokens in one pass over all 48 query rows instead of two head-group passes: 101.6k at 7 drafts 41.2 -> 38.0 ms per cycle on q8_0 | same |
| `MK_DA_ROUTE` | `1` | decode attention chunks of one K / V tile (contexts up to 640) on the simpler kernel: short-context decode +0.4-0.5% | same |
| `MK_DA_Q4` | `1` | low-bit `MK_KV` layers on the pipelined decode attention (q4 budgets 9.8-18.4% faster at 101.6k than on the earlier kernel) | same |
| `MK_AQ_EARLY` | `0` | low-bit decode attention's K / V copies are not all issued at the top of each interval (issuing them there: 2% slower per cycle at 101.6k) | same |
| `MK_XP_SM` | `0` | low-bit tile expansion rows on all 12 non-softmax warps (putting some on the softmax warps too: no speed difference) | same |
| `MK_K6_LD` | `1` | Q8_0 weight tiles loaded 16 bytes at a time plus one shuffle: the attention projection of the Q8_0-v layers 96 -> 84 us | same |
| `MK_W48S` | `1` | the one-pass attention keeps its per-call scalars in shared memory (fewer register spills) | same |
| `MK_MTP_KVC` (the `-D`) | `1` | the K / V-only MTP catch-up rows compiled in; the `MK_MTP_KVC` environment variable turns them off at run time ([Speculation](#speculation-drafts)) | same |
| `MK_WV_FMK` | `1` | Q4_K / Q5_K main-pass matrices fragment-ordered; `0`: tile-major whole blocks (decode -5.8% at 0 drafts, no gain at 4) | not checked |
| `MK_WV_OUT` | `0` | the out / ssm_out matrices of the offset types (Q3_K, IQ3_S) are not on the tensor-core path at every T (putting them there: per cycle +1.4% at 38k, no change at 101.6k) | changes (KL 0.00116 mixed) |
| `MK_K8_DEF`, `MK_K8_NT` | `6`, `4` | the defaults of the `MK_K8` environment variable and of the former `MK_K8_NT` ([Former environment variables](#former-environment-variables)): `MK_K8`'s bits 2 and 4 are built in, bit 1 is off unless the variable sets it; `pk_dn_prep_t` takes 4 tokens per block | same |
| `MK_PF_FRAG_G` | `-1` | prefill GEMMs: each kernel makes the next stage's scales and fragments after its own MMA group of the stage (`frag_g`, tuned per kernel), not one group for every kernel | not checked |
| `MK_PF_NS_IQ4` | `4` | cp.async stages of the IQ4_XS prefill GEMMs (3 stages are 2-5% slower) | not checked |
| `MK_FFNA` | `7` | the wv phase tops: a per-block dealing table (`cDeal`, checked against the device formulas at load) and ffn_gu_wv's packed loop word, the ssq loads first, the meta-first fill. Its bit 8 (the table's dealing for dn_proj_wv / attn_proj_wv too) is not in the source: with it, their T = 8 instances keep more values in stack slots and their tile parts run ~1 us longer per call | same |
| `MK_WVREMAT` | `1` | dn_proj_wv / attn_proj_wv take the layer index and rebuild their loop state after each tile call (dn_proj_wv's range end from the dealing table), so only a packed word stays live across it, however ptxas allocates the rest | same |
| `MK_SILUPAD` | `1` | ffn_gu_wv at T < 8: the padding columns feed silu a 1 (the division's fast path) instead of 0; the real columns are unchanged | same |
| `MK_Q32N` | `1` | resid_wv / resid_ck_last's split-K combine: a batch's `q32_store` chains interleaved (`q32_store_n`) instead of one token after another | same |
| `MK_FORMAL_SYNC` | `1` | the PTX memory model's fences and `__syncwarp`s at three hand-offs: lm_head's last-block ticket, the softmax groups' partials, resid's last arrival (the removed arm relied on the hardware's ordering there) | same |
| `MK_K6_DEF` | `6` | the default of the `MK_K6` environment variable, whose served form is built in ([Former environment variables](#former-environment-variables)) | same |
| `MK_W48X` | `1` | the decode attention of low-bit `MK_KV` slots with the cheaper K / V copies and expansion (`attn_core_q8m`, `attn_core_w48m`: the same staged bytes and partials): preset F at 258k, sustained decode -11%, -7% at T = 8 | same |
| `MK_W48X_Q8` | `0` | the all-q8_0 slots run their own decode attention kernels (`attn_core_q8`, `attn_core_w48q`), not the low-bit slots' (through those: +0.08 to +0.21 ms per launch at 40k and 101k context, 5 and 8 rows) | not checked |
| `MK_W48Z` | `1` | preset D / F decode attention at T = 8 (`attn_core_w48m`): the accumulator tile its S warps never read is re-zeroed and the next k-step's Q loads issue ahead of this one's MMAs | same |
| `MK_K6X` | `1` | preset D at T = 8: the 6-bit K expansion runs on the P V warps | same |
| `MK_LMH8` | `1` | lm_head at T = 8: the pen drafts staged in shared memory and loaded per row pair, so their addresses are not spilled across the row loop | same |
| `A9_RS`, `A9_CP`, `A9_EX` | `1`, `1`, `2` | prefill attention (`pk_attn9`, `prefill_attn.cuh`): the row-sum chain of each warp pair's second half runs in every warp without a branch, inside the P V block; a tile's copies are issued inside the S loop instead of at the barrier (`A9_CP` bit 2, each copy's source from its base: no gain); the softmax's exponentials are bare `ex2.approx.ftz` when no argument of the warp is below -126, where `exp2f` is exactly that instruction, decided from each lane's row minima (`A9_EX=1`, decided after a speculative pass: 3-11% slower when scores need `exp2f`'s subnormal path). All three: prefill attention -4.5% at 101k (q8_0 and D, real prompt); with exact reuse (`MK_EXACT=1`) -5.3% at 101k on q8_0, -3.7% on D, -3.5% at 258k on F | same (attn_bench's matrix with and without warp jitter, the exactness suite, 40k token ids F and D) |
| `A9_MX` | `0` | `pk_attn9`'s row maxima through the shuffle rounds (`1`, from the pair's lane maxima without them: slower on F) | same |

### Engine -D flags

| Flag | Default | Served | What it does | Output | Status |
|---|---|---|---|---|---|
| `MK_MAXD` | `8` | `8` | the most tokens of one decode verify pass: `8` (up to 7 drafts) or `16`, the [deep-pass build](EXPERIMENTAL.md#the-deep-pass): `-d` up to 15, cycles of 9-16 tokens verified as one 16-row pass, drafts 8-15 only with the q8_0 cache and no `MK_KV` / `MK_KV_WIN`. Needs `-DMK_PAR_RMAX=16` (its default). `16` does not build in this version ([why](EXPERIMENTAL.md#the-deep-pass)) | [EXPERIMENTAL.md](EXPERIMENTAL.md#the-deep-pass) | opt-in (in development) |
| `MK_ATT_I8` | `0` | `0` | experiment build ([EXPERIMENTAL.md](EXPERIMENTAL.md#int8-decode-attention)): int8 Q K^T in the decode attention of the all-q8_0 slots, used when the environment variable `MK_ATT_I8=1` is set. One score helper serves every attention kernel, so draft depths and parallel slots stay exact with it; at 40.5k tokens of context attention took 12% less time per 8-row pass, 3-5 rows unchanged (2026-11-02). In active development and on the list for the served build; not part of it yet, its KL divergence gate is not settled | changes | experiment (in development) |
| `MK_DEV` | `0` | `0` | developer build (`make dev`, `build.ps1 -Dev`): one device module, the decode kernel for one sequence and the prefill kernels, with the weight types of `Qwen3.8-27B-UD-Q4_K_XL` v3.1 only. Another model file is refused at load, parallel slots and the bench launches are not in it, and the package scripts refuse it. Its kernels are the full build's functions with fewer branches: the same bits, other registers, so times of the two builds do not compare | same | debug |
| `MK_DEV_BITS` | `0` | `0` | set by `make dev-bits` beside `MK_DEV`: the load says that the build is for bits only | same | debug |
| `MK_L2_TUNE` | `0` | `0` | experiment build ([EXPERIMENTAL.md](EXPERIMENTAL.md#l2-prefetch-budgets)): the L2 prefetch budgets read from the `MK_L2_*` environment variables, to tune them on a GPU with another L2 size. Without it the device code is unchanged. Hints only: no value changes a token. On an RTX 3090 no setting beat the defaults (2026-11-04) | same | experiment (in development) |
| `MK_FD_NOINL` | `0x1c` | `0x1c` | bit mask of the token counts whose ffn_down rows run out of line (T 2-4); inline they spill and the phase runs 0.17-0.25 ms per pass slower | same | served |
| `MK_NSEQ` | `4` | `4` | the most parallel slots the engine opens (`--agents` 1 to this): the lanes of a batched launch, each with its own views of the row buffers | same | served |
| `MK_PAR_RMAX` | `16` | `16` | rows of a batched slot pass: `16`, or up to `8` for passes of 8 rows (not with `MK_MAXD=16`). The wide pass also needs every main matrix but ffn gate / up in the wide-verify layout and enough SMs | same | served |
| `MK_K2_TB` | `8` | `8` | tokens per batch of the split-K residual combine | same | option |
| `MK_CK_PFL` | `12` | `12` | 128-byte lines per warp and matrix that the 16-row phases prefetch to L2 of the next sub-chunk's weights, before each activation fill | same | option |
| `MK_PROFILE` | `0` | `0` | measurement build: the output heads' serial section (ticket, candidates merged, sampled, control done) as four sub-stamps per decode phase, summed with the environment variable `MK_PROFILE` and printed as `# sub` lines by `MK_PROF_DUMP` | same | debug |
| `MK_PF_INFCHK` | `0` | `0` | debug build: counts fp16 overflows (inf / NaN, clamps) per prefill GEMM and layer, and the DeltaNet scan's fp16 MMA operands past 65504 (not clamped), printed after each prefill (the GEMMs count none on 38k and 101.6k prompts) | same | debug |
| `MK_SPEC_LOG` | `0` | `0` | analysis build: with `MK_SPEC_LOG_FILE=path`, one JSON line per decode cycle (drafts, their MTP top logits, verify rows, outcome) | not checked | debug |
| `MK_TEST_NAN` | `0` | `0` | test build: `MK_TEST_NAN_AT=N` writes NaN K scales into the first attention layer before decode launch N; the engine must stop with an error and the server answer HTTP 500 (or an error event in a started stream) and recover | - | debug |
| `MK_SK_DELAY` | `0` | `0` | test build: with the environment's `MK_SK_DELAY=BITS` one warp waits 40 us right before the writes of a hand-over point of the output layer's sketch ([SKETCH.md](SKETCH.md)); the replies must not change | - | debug |
| `MK_TEST_SLOTS_FAIL` | `0` | `0` | test build: `MK_TEST_SLOTS_FAIL_AT=k` makes `slots_open` fail (an `MKCudaError`) once slot k is built, so its roll-back runs over real slots (an out-of-memory failure cannot be forced where allocations spill past the VRAM); the next open must succeed | - | debug |
| `MK_TEST_PARK_FLIP` | `0` | `0` | test build: a park that keeps KV rows of the conversation an unpark brought back flips one byte of such a row in its host copy, an unpark that leaves rows on the device one byte of such a row there; `scripts/capi_checks.py`'s park and digest cases must then FAIL, which shows the copies the store skips are skipped (a normal build passes them) | - | debug |
| `MK_KV_OLD` | `0` | `0` | comparison build: also has the attention for K / V with a scale per 32 values, which `MK_KV_ROW=0` or `1` and every `MK_KV` width other than 8 / 8, 6 / 5 and 5 / 5 need (presets C and E). A plain `make` of it needs about 28 GiB of RAM instead of 19, and more time; built and tested on Linux. Deep-pass, `MK_ATT_I8` and `MK_KV_EMU` builds have it too | same | debug |
| `MK_KV_EMU` | `0` | `0` | accuracy build: `MK_KV_EMU_SPEC` rounds chosen KV layers to a lower-bit grid inside the q8_0 layout, so formats can be scored per layer before kernels exist (CLI `--kld-specs`). `1` does not build in this version: its constants take 66,112 bytes, and a GPU module holds 65,536 | changes | debug |
| `MKV_NO_VIT` | unset | unset on x86-64 | vision library without the AVX2 / FMA encoder (libmtmd only); the Makefile sets it on other CPUs | changes (image rows) | option |

### Make and build.ps1 variables

| Variable | Default | What it does |
|---|---|---|
| `MKFLAGS` (make) / `-MkFlags` (build.ps1) | empty (the served build) | extra engine `-D` flags (debug and experiment builds; `-DMK_ATT_I8=1`, int8 decode attention) |
| `DEV=1` (make; `make dev`) / `-Dev` (build.ps1) | off | the developer build, [`MK_DEV`](#engine--d-flags): it compiles in about a third of the time |
| `DEV=bits` (make; `make dev-bits`) | off | the developer build as relocatable device code (`-DMK_DEV_BITS=1`): the same tokens after 40 s of ptxas, at a speed that says nothing |
| `LINEINFO=1` (make) / `-LineInfo` (build.ps1) | off | line tables in the device code, for a profiler's source view (ncu); they cost compile time. Not in a release build |
| `-Serial` (build.ps1) | off | the two device modules one after the other, for less RAM at a time (make: without `-j`; [BUILDING.md](BUILDING.md#requirements)) |
| `ARCH` (make) / `-Arch` (build.ps1) | the first GPU's compute capability from nvidia-smi, else `sm_86` | the CUDA architecture, `sm_89` or `89` |
| `LLAMA` (make) / `-Llama` (build.ps1) | `../llama.cpp` | the llama.cpp checkout and build (tokenizer, libmtmd, reference tools) |
| `NVCC` (make) | `/usr/local/cuda/bin/nvcc` | the CUDA compiler |
| `-Cuda` (build.ps1), `CUDA_PATH` | `$env:CUDA_PATH` | the CUDA toolkit folder (with `bin\nvcc.exe`) |
| `-Targets` (build.ps1) | `all` | any of `all`, `engine` (DLL + CLI), `vision`, `tools` |
| `GLIBC_TUNABLES` (make, exported) | `glibc.malloc.hugetlb=1` | lets ptxas's malloc use transparent huge pages: the Linux build runs ~20% faster, same machine code (needs THP in `madvise` or `always` mode; glibc 2.35+) |

`build.ps1` skips the engine's compile when its object is newer than every engine source and was built with the same
flags and nvcc version. Make targets: `all` (the default: CLI, engine library, tools, and the vision library when
llama.cpp's build has libmtmd), `vision`, `check` (the kernel benches' self-checks, no model), `exactness` and `gate`
(`scripts/exactness.py` and `scripts/gate.sh` on the build, with `MK_MODEL=<gguf>`;
[BUILDING.md](BUILDING.md#checking-a-build)), `tools/vit_check`, `tests/gguf_fuzz`, `clean`. `NVFLAGS`, `VISION_INC`,
`VISION_LIBS`, `VIT_OBJ` and `VIT_DEF` are the Makefile's internal variables (`VIT_DEF` is `-DMKV_NO_VIT` on CPUs other
than x86-64); BUILDING.md has the build itself.

## The CLI: qwen38_mk

`qwen38_mk -m model.gguf [options]` runs one prompt (or a batch of them) through the engine and reports the decode
speed; it also scores the engine against reference files. It reads the same engine environment variables as the
server, keeps 1 checkpoint slot unless `MK_CK_SLOTS` is set, and never runs the keep-warm load. Sampling is greedy
unless `--temp` is given. "upstream" marks options that come from open-jet's original engine.

The CLI's defaults (no exact reuse, `--kv auto`, `-d 2`, one checkpoint slot) run another engine path than the server.
A measurement of what the launchers serve gives it their settings: `MK_EXACT=1` with `--kv q8 -d 7`, and the preset's
`MK_KV` / `MK_KV_WIN` where the launcher sets them; the engine picks the prefill chunk in both.

Model and engine (one per process; in `--batch` mode these stay the command line's):

| Option | Default | What it does |
|---|---|---|
| `-m FILE` | required | the GGUF |
| `-c N` | `8192` | context (KV capacity) in tokens, at least 1 and at most the model's context length (262,144) |
| `--kv f16\|q8\|auto` | `auto` | KV cache format; `auto`: q8_0 when fp16 does not fit, or when `MK_KV` is set |
| `--draft-vocab FILE` | none: the full lm_head | the draft head's vocabulary (`draft_vocab_32k.bin`) |
| `--mtp FILE`, `--no-mtp` | the model file's MTP layer | as the server's options (env `MK_MTP`, `MK_NO_MTP=1`) |
| `--batch FILE` | - | one job per line (the job options below plus `-o <prefix>`: stdout to `<prefix>.out`, stderr to `<prefix>.err`), one model load, the engine reset between jobs: each job's output equals a separate run's; `#` lines are comments. A `\` outside quotes escapes the next character: write Windows paths with `/` or in quotes |

Generation job (the command line's job, and the defaults of every `--batch` line):

| Option | Default | What it does |
|---|---|---|
| `-p TEXT`, `-f FILE` | a prime-number coding prompt | the prompt (wrapped in the chat template unless `--raw`) |
| `--prompt-ids FILE` | - | the prompt as whitespace-separated token ids (checked against the vocabulary) |
| `-n N` | `256` | tokens to generate |
| `-d N` | `2` | drafts per cycle: 0-7, or 0-15 in a [deep-pass build](EXPERIMENTAL.md#the-deep-pass) (more than 4 needs `--kv q8`, more than 7 also no `MK_KV`) |
| `--raw` | off | the prompt as given, without the chat template |
| `--think [xhigh\|medium\|low]` | off; `xhigh` when given without a value | thinking on; `xhigh` and `low` add the template's reasoning-effort system line, `medium` adds none |
| `--turn2 TEXT`, `--turn2-file FILE` | - | a second user turn appended after the first reply (the follow-up path) |
| `--temp T`, `--top-p P`, `--top-k K`, `--min-p P`, `--seed S` | `0` (greedy), `1`, `32`, `0`, `1` | sampling; top-k at most 32 |
| `--presence-penalty P`, `--frequency-penalty F` | `0` | penalties on the generated tokens (vLLM's semantics; exact under speculation) |
| `--policy SPEC` | `MK_POLICY` | the draft policy for this job ([keys](#mk_policy-keys)); in a batch it stays for the jobs after it |
| `--lookup` | off | [lookup drafts](EXPERIMENTAL.md#lookup-drafts): `copy=1` ahead of `--policy`'s keys, or else `MK_POLICY`'s; in a batch it stays for the jobs after it |
| `--state-dir DIR` | - | post-prefill state files: the first prompt's prefill is restored from DIR when a file of the same prompt, binary, GPU, model and settings is there, else saved there (`MK_STATE_WARM_MS` warms the GPU after a restore) |
| `--digest` | off | print a hash of the sequence state after the first prefill (tests) |
| `--ids` | off | print the prompt's and the generated token ids |
| `--quiet` | off | no generated text, only the statistics |
| `-o PREFIX` | - | `--batch` lines only: where the job's output goes |

Scoring and measurement:

| Option | Default | What it does |
|---|---|---|
| `--kld REF` | - | KL divergence, perplexity and top-token agreement against a reference file of `tools/llama_ref` (or of `--ref-out`) |
| `--ref-out FILE` | - | with `--kld`: also write the engine's own distributions as a reference |
| `--score-path prefill\|decode\|mixed` | `prefill` | which kernels score: the batched prefill, the decode megakernel, or the unscored prefix through the prefill and the scored positions through decode |
| `--kld-images FILE` | - | with `--kld`: the reference's image rows (`tools/vision_ref --images-out`) |
| `--kld-specs SPECS` | - | `-DMK_KV_EMU=1` builds: score the reference once per `;`-separated `MK_KV_EMU_SPEC` value, one model load |
| `--score FILE` | - | (not with `--kld`, which ends the run after its reports) teacher-forced top-1 agreement of the prompt plus the token ids in FILE |
| `--bench-phases` | off | (not with `--kld`) per-phase timing of the decode megakernel (with `MK_GSB`: the grid-barrier benchmark) |

Exit codes: 1 for an error the engine reports (bad arguments, a prompt over the context), 3 for a watchdog timeout,
4 for a sticky CUDA error.

A `--state-dir` file is keyed by the binary, the GPU (name, compute capability, SM count), the model file, the context,
the KV formats, the prompt, and every `MK_*` variable in the environment except those that only change decode,
logging, timing or the load path: names starting with `MK_STATE`, `MK_POLICY`, `MK_PROFILE`, `MK_SPEC_LOG`,
`MK_MEMLOG`, `MK_LOADLOG`, `MK_LOAD_`, `MK_WDIGEST`, `MK_WATCHDOG`, `MK_CK_SLOTS`, `MK_STACK_LIMIT`,
`MK_RESERVE_EARLY`, `MK_VRAM_`, `MK_GSB`, `MK_COPY_ORACLE`, `MK_PF_PROFILE`, `MK_PF_GAPS`, `MK_PF_SYNC`, `MK_CK_DEVICE`,
`MK_STORE_`, `MK_SLOT_RESERVE`, `MK_CUDAMALLOC`, `MK_VERBOSE`, `MK_AGENTS`, and the former `MK_K1`, `MK_K2`, `MK_K6`,
`MK_DATTN`, `MK_PF_GLU_MIX`, `MK_K8_NT`, `MK_ATTN`, `MK_ATTN_SPLIT`, `MK_ATTN_PV16`, `MK_REENC3`, `MK_IQ4NL_Q8`,
`MK_AB_F32`; nor any variable whose name marks a secret
(`KEY`, `TOKEN`, `SECRET`, `PASS`, `PASSWORD`, `APIKEY`, `PASSWD`, `PWD`, `AUTH` or `CREDENTIAL(S)` as one of the
`_`-separated words of its name, as `MK_API_KEY` and `MK_CLIENT_KEY`: the key is stored in the file in clear
text). Any other change saves a new file instead of restoring a stale one. A file is on the disk before it takes its
name (on Linux readable by its owner only: `0600`, a new directory `0700`), and one whose contents fail their checksum
(a crash during a save) is a miss: it is saved again.

## Tools and benchmarks

These are for measuring and checking, not for serving. Each one's usage text is at the top of its source.

| Tool | Options |
|---|---|
| `tools/llama_ref` (llama.cpp's own distributions, the accuracy reference) | `-m FILE`, `-f TEXT` (repeatable), `--ref-out FILE`, `--kld REF` (score another llama.cpp setup against a reference), `--chunk N` (tokens per sequence, default 2048), `--max-chunks N`, `--score-from I` (first scored position, default 0), `-ngl N` (GPU layers, default all), `--kv f16\|q8` (default q8), `-b N` (scored tokens per batch, default 512; 1 = token by token, as llama.cpp generates), `-t N` (threads) |
| `tools/vision_ref` (llama.cpp's distributions for an image prompt, and the image rows it fed) | `-m`, `--mmproj`, `--prompt-file`, `--image` (repeatable), `--ref-out`, `--images-out`, `--cont-file FILE` (continuation text), `--kv f16\|q8`, `-ngl`, `-t`, `--image-max-tokens`, `--text-batch N` (diagnostics: text decoded in batches of N), `--rows-in FILE` (the images' rows from a file instead of the encoder) |
| `tools/mkv_cli` (the vision library on image files: rows, time) | `-m`, `--mmproj`, `-t N`, `--min-tokens N`, `--max-tokens N`, `--fa -1\|0\|1` (libmtmd's flash attention), `--backend auto\|cpu\|mtmd`, `-r N` (repeats), `-o PREFIX` (the rows to `<prefix>.<k>.f32`), `-v` (libmtmd's log), then the images |
| `tools/mkv_test` (the vision library's C API on the CPU, with a tower it writes itself; `make tools/mkv_test`; exit 0 when every check passed) | `[DIR]`: where it writes the tower's GGUF (default `/tmp`) |
| `tools/vit_check` (the CPU encoder against libmtmd: pixels, rows, time; `make tools/vit_check`; exit 8 when a preprocessed image differs from libmtmd's) | `-m`, `--mmproj`, `-t N`, `-r N`, `--dump PREFIX`, `--max-tokens N`, `--pair` (video frame pairs), `--pixels` (the pixel comparison only, no encodes), then the images |
| `tools/vocab_freq` (builds a draft vocabulary) | `vocab_freq model.gguf N out.bin < files.txt`: the N most frequent tokens of the listed text files, plus every special and control token |
| `tools/vocab_outputs.py` (extends a draft vocabulary with the model's own outputs) | `python3 tools/vocab_outputs.py BASE.bin OUT.bin K FAMILY=LOG.jsonl ...`: BASE.bin, then the K tokens the `MK_SPEC_LOG` captures emit most often outside it (every FAMILY weighs the same; tokens of at least `--min-prompts` (2) prompts first) |
| `tests/gguf_fuzz` (the GGUF parser on malformed files, AddressSanitizer / UBSan) | no options: every check; `--dump FILE`: the parsed keys and tensors of a GGUF; env `GGUF_FUZZ_ONLY="<check>"` runs one check |
| `bench/bench.py` (decode speed, llama-server against the engine, same prompts, both on the q8_0 KV cache, one model load and one warm-up prompt each) | `llama\|mk`, `--spec N` (llama-server's MTP drafts, default 2), `--draft N` (the engine's, 0-7, default 2 as `--spec`), `-n N` (512), `--ctx N` (8192), `--reps N`, `--port N` (8091), `--dump DIR` (the first repeat's replies as JSON), `--draft-vocab FILE`, `--model FILE`; env `MK_BIN` (the engine binary, default `./qwen38_mk`) |
| `bench/code_bench.py` (code workloads, both engines) | `--ctx-sizes LIST` (default 0,2000,4000,8000,16000,30000), `--reps N` (2), `-n N` (256), `--model FILE` |
| `bench/think_bench.py` (thinking-mode decode, both engines) | `--seeds N` (2), `-n N` (1024) |
| `bench/wv_extract.py` | `[qwen38_mk.cu] [out.cuh]`: copies the engine's dp4a GEMV code from `mk_shared.cuh` and `qwen38_mk.cu` into `bench/wv_ref.cuh` for `wvgemm_bench` (`make check` runs it first) |
| `scripts/gate.sh` (every GPU check of a build: [checking a build](BUILDING.md#checking-a-build)) | `-m GGUF` (default `MK_MODEL`), `--record DIR` (keep the outputs as a reference) or `--ref DIR` (every output, and the inherited `MK_*` environment, must equal the reference's; a check it did not run is a skip), `--out DIR` (default `gate-out`; one holding a recorded reference is refused), `--legs LIST` (default `benches,exactness,pfcap,cli,tinv,slots,capi,kld`), `--model2 GGUF`, `--draft-vocab FILE` (default the tree's `draft_vocab_32k.bin`), `--kld-ref FILE` (the kld leg), `--capi FILE` (default `scripts/capi_checks.py`), `--capi-cases "CASE ..."` (one or more), `--python PY` (with jinja2), `--port N` (default 18190), `--timeout S` (per run, default 1800), `--kld-max-kl X` / `--kld-min-top P` (the kld reports' bounds, default 0.002 / 98.0%); exit 1 if a check failed, 2 for bad arguments, a stale build or a refused `--out` |
| `scripts/exactness.py` (the exact-output checks: [checking a build](BUILDING.md#checking-a-build)) | `-m GGUF` (default `MK_MODEL`), `--bin FILE` (the CLI), `--draft-vocab FILE`, `--depths LIST` (default `0,4,7`; two or more for the depth leg), `--legs LIST` (default every leg: `depth,mtp,sketch,long,policy,chunks,window,server,park,resume,deep,full,agents,agents2,agents3,thinking,image`), `--presets LIST` (default `q8,D,F`), `--long-tokens N` (2048), `--long-min N` (1000), `--deep-tokens N` (100000), `--full-tokens N` (258000), `--out DIR` (default `exactness-out`), `--compare DIR` (another run's results and draft counts must be identical, on the same model file and draft word list by content), `--new-drafts` (with it the draft counts are named, not judged, and seeded sampled replies are left out: for a build that drafts differently on purpose), `--port N` (18190), `--python PY` (the server's, with jinja2), `--mmproj FILE` (the image leg's vision projector; `''`: none, a SKIP; default as `scripts/serve.sh` finds it), `--vision-lib FILE` (default the build's vision library), `--timeout S` (1800, per run, server start or request); every run starts from the q8_0 cache's `MK_KV` / `MK_KV_WIN` (empty) unless its preset sets them, and without the shell's `MK_*` settings that change results, drafts, the prefill / checkpoint / slot path, the server's prompt or reply, or inject faults (`ENV_RESET` in the script: `MK_EXACT`, `MK_PF_CAP`, `MK_POLICY`, `MK_NO_MTP`, `MK_LOOKUP`, `MK_AGENTS`, `MK_THINK_CAP`, `MK_CHAT_TEMPLATE_KWARGS`, ...; a check sets those it tests); `exactness.json` records the shell's `MK_*` settings (secrets left out, the home folder as `~`) and lists the ones no run takes (`env_reset`); exit 1 on a FAIL |
| `bench/slots_bench.py` (parallel slots over the C API: speed and exactness; the gate's slots leg) | `MODEL`, `speed\|exact\|stagger\|all` (default `speed`), `--lib FILE`, `--draft-vocab FILE` (`''`: none), `--n N` (slots, default 4), `--nmin N` (speed: the fewest, 1), `--gen N` (tokens per slot, 256), `--draft N` (7), `--ctx N` (positions per slot, 8192), `--temp T` (speed, 0.6), `--reps N` (1), `--long` (3.8k-5.7k-token prompts, past the presets' window), `--budget N` (stagger: the late slot's chunk, 1024), `--lead N` (stagger: steps before it, 8), `--ref-chunked`; exit 1 when an exactness check differs, the repeat reuses no prompt token or the late prompt is fed in fewer than 2 chunks beside the others' steps |
| `scripts/capi_checks.py` (the C API: engine errors and roll-backs, out-of-memory inside the free VRAM, penalties, policies, a slot listed twice, a model's values the kernel does not have, the state after a resume, a park and a side request against a fresh prefill, a conversation copied to buffers and back, a step right after a restore, an `MK_EXACT` slot's checkpoint, the engine's own sequence between a slot's steps, the rows decoded at 0, 4 and 7 drafts, a slot's rows and DeltaNet states alone and beside one and three others, null pointers, the server's piecewise tokenizing with the model's vocabulary (needs jinja2, else SKIP), and every other export at least once) | `LIB MODEL DRAFT_VOCAB [CASE ...]`: the given cases (default: all), each in its own process, PASS / FAIL / SKIP, exit 1 on a FAIL and 2 for an unknown case; env `CAPI_DEVOOM=0` (skip the device out-of-memory cases), `CAPI_COMMIT_MIN_GB` (Windows commit those wait for, default 45) |
| `scripts/kl_exact.py` (mean KL of decode and of the KV presets against the engine's own prefill on the fp16 cache, on replies it writes: [what the numbers mean](BENCHMARKS.md#against-the-engines-own-exact-path)) | `-m GGUF` (default `MK_MODEL`), `--out DIR` (default `kl-out`: the replies, the reference, every row's KL), `--ref DIR` (an earlier run's `--out`: its replies and reference, and the difference to it), `--runs LIST` (default `decode:q8,decode:D,decode:F,prefill:q8,prefill:D,prefill:F`), `-n N` (tokens per reply, 384), `--bin FILE`, `--lib FILE`, `--draft-vocab FILE` |
| `bench/suite/fetch.py` (downloads the benchmark items and checks each against `bench/suite/items.json`) | `--data DIR` (default `bench/suite/data`), `--sets NAME ...` (default all, and `pf101k`), `--check` (check the files already there, download nothing) |
| `bench/suite/speed_client.py` (decode, prefill, first token, follow-up turns, prompt edits, VRAM; one server) | `--label L`, `--out FILE` (JSON lines, appended), `--url URL` (default `http://127.0.0.1:8080`), `--mode all\|edit` (default all; edit: the warm-up and the edit scenarios only), `--data DIR`, `--gpu N\|none` (nvidia-smi GPU for the VRAM and clock records, default 0) |
| `bench/suite/qa_client.py` (the 282 questions) | `--label`, `--out`, `--url`, `--data`, `--limit N` (the first N items of each set only), then set names (default all) |
| `bench/suite/scratch_client.py` (the 101.6k-token prompt from scratch; a server with `--side-max 0 --park-mib 0`) | `--label`, `--out`, `--url`, `--data` |
| `bench/suite/maxctx_client.py` (speed, needles and LongBench v2 at the full context) | `--ctx N` (the server's context; decides which items fit), `--label`, `--out`, `--url`, `--data`, `--gpu`, `--limit N` |
| `bench/suite/score.py` (scores the question runs offline) | the clients' files, `--data DIR`, `--labels L ...`, `--exec-humaneval` (runs the model-written HumanEval code; without it HumanEval is not scored), `--timeout S` (per HumanEval task, default 15), `--out FILE` (default `scores.json` next to the first file) |
| `bench/suite/summarize.py` (the published tables from the clients' files) | the clients' files (each one a session; a label in several files gets its best session per row), `--scores FILE ...`, `--col LABEL[=TITLE]` (repeatable), `--sub LABEL:KEY[,KEY]=OTHER` (rows of a column from another label), `--out FILE` |
| `scripts/console_demo.py` (the server's full-screen console with made-up requests, on a terminal: no model, no GPU) | `--agents N` (the screen of `--agents N`: N requests at once), `--seconds S` (end after S seconds; default: at Ctrl+C), `--speed X` (time runs X times faster), `--die S` (after S seconds, end as the engine does on a stuck GPU: a line on stderr and `_exit`, the screen not closed) |

The CUDA microbenchmarks in `bench/`: `make check` builds and runs `wvgemm_bench`, `mmq_bench`, `kvattn_tinv`
(`kvattn_bench.cu` on the kernels `bench/kvattn_gen.py` cuts out of `qwen38_mk.cu`), `kvrow_bench`, `mtp_attn_bench` and
`attn_bench`; `make bench/<name>`
builds one of them. They take these switches:

| Switch | File | What it does |
|---|---|---|
| `AB_VARS=<digits>` (env) | `attn_bench.cu` | prefill attention kernels to run, the first is the reference (0 `pk_attn9` reading the formats at run time, 1 `pk_attn9` as the engine instantiates it for the format; default `01`). On the row format (`RF`, `RD`, `R8`: preset F's, D's and 8 / 8 bits) 0 and 1 are `pk_attn9r`, 2 is `pk_attn9` on a cache of the same bits in the other format, for timing |
| `KVB_TS='X(1) X(5)'`, `KVB_NOOLD` (-D), `KVB_WARM=S` (env) | `kvrow_bench.cu` | the row counts to build (default 1 to 5 and 8); no kernels of the other formats; seconds of warm-up before timing (default 3) |
| `EXA=1\|2\|3`, `A2=1`, `QSCALE`, `SPECIAL=1`, `SEED`, `OUT_REPS`, `BETWEEN`, `DIFF_HIST=1`, `WARM_MS`, `NCU_N`, `REF` (env) | `attn_bench.cu` | MK_EXACT's form (2: split, 3: split over two partial buffers), `pk_attn2` instead (`MK_ATTN_S8=0`; the format `f16` runs the fp16 cache's), inputs, repeated comparisons under other launch timing, where outputs differ, the fp64 reference (`REF=0` off, `1` on; default on up to 32768 positions); the top of the file |
| `WV_L2PF`, `WV_LD256`, `WV_NOPOL`, `WV_TILEMAJ`, `WV_SBU`, `WV_SPS`, `WV_RH`, `WV_PF`, `WV_Q6FM`, `WV_Q6HP`, `WV2_ROLL`, `WV_V2` (-D) | `wvgemm_bench.cu` | variants of the tensor-core verify GEMM under test: L2 prefetch distance, 256-byte fetch hint, no evict-first policy, tile-major layout, super-blocks per batch, stage / row tiling parameters, prefetch form, Q6_K fragment-ordered forms, rolling prefetch, the v2 kernel |
| `WV_MODE` (-D) | `wvgemm_bench.cu` | diagnostics: 0 normal, 1 loads only, 2 compute only |
| `WV_QUICK`, `WV_T8ONLY`, `WV_DPMAX5`, `WV_DPONLY`, `WV_Q6ONLY` (-D) | `wvgemm_bench.cu` | shorter experiment builds: fewer token counts, dp4a up to T 5 only, dp4a only, Q6_K only |
| `KVB_Q8M=1`, `KVB_WARM=S`, `KVB_STRESS_OLD` (env) | `kvattn_bench.cu` (with `bench/kvattn_gen.py`, which cuts the kernels of two revisions out of `qwen38_mk.cu`) | q8_0 data through the new revision's low-bit kernel; seconds of warm-up before timing (default 4.5; 0 under ncu); the stress mode repeats the old kernel instead of the new |
| `MMQ_SET=1`, `MMQ_CAND='"file"'` (-D, through `MMQFLAGS`) | `mmq_bench.cu` | plain Q5_K only; candidate kernels from a file, each checked against the kernel it must match |
| `VIT_PROF` (env) | the vision library (`vision/vit_cpu.cpp`) | print a per-stage profile of the CPU image encoder |

## Measurement, test and debug switches

Engine environment variables for profiling, tests and fault finding. None of them is needed to serve. The switches
listed without a value (`MK_PROFILE`, `MK_PROFILE_SEQ`, `MK_PF_PROFILE`, `MK_MEMLOG`, `MK_LOADLOG`, `MK_WDIGEST`,
`MK_POISON_LOG`) are on when set to an integer other than `0`; `0`, empty or blank is off, and another value (`yes`) is
refused at load.

| Variable | What it does |
|---|---|
| `MK_PROFILE` | per-phase timing of the decode launches, printed when the engine is freed (at the CLI's end; the server never frees its engine, so it prints none), including a "min-composed" estimate per launch shape (T and barrier count) that filters out time-slicing by other GPU users |
| `MK_PROFILE_ALT=ARMS` | with `MK_PROFILE`: the decode launches of one sequence take turns between arms, in a new random order each round, and the end prints per token count and phase the median time and each arm's difference from the first with its standard error, then the differences over all launches in %. Each launch counts relative to the 8 before and after it, so a clock that drifts during the run cancels. Arms are separated by `;`, each a comma list of the [`MK_POLICY`](#speculation-drafts) keys `tune=N`, `mix8=N`, `mix5=N`, `mtp1=N`, `dlist=N`, `dlfrom=N`, `dsk=N`, `msk=N`, or empty (as served): `;tune=0`. The output is the same whatever the arms |
| `MK_PROFILE_ALT_FILE=FILE` | with `MK_PROFILE_ALT`: writes the launches there as CSV, in their order: tokens, arm (0: the first), ms per phase |
| `MK_PROFILE_SEQ` | with `MK_PROFILE`: every barrier position's phase and minimum time (per-layer costs) |
| `MK_PROF_DUMP=N` | with `MK_PROFILE`: the raw barrier stamps (every barrier's phase, end, duration and each block's arrival, in ns) of launch N, counting every megakernel launch and dumped when it is a decode launch, to `MK_PROF_DUMP_FILE` (default stderr); `MK_PROF_DUMP_N=k`: launches N to N + k - 1 (with a file, one per launch: `<file>.<n>`), so a phase's minimum over them filters out an occasional whole-GPU pause; `%p` in the file name becomes the process id, so each pass of Nsight Compute's application replay (one run of the program per pass) keeps its own stamps |
| `MK_PF_PROFILE` | per-category GPU time of the batched prefill; `MK_PF_PROFILE=2`: idempotent kernels are also timed alone (5 repeats, minimum) |
| `MK_PF_GAPS=1` | GPU idle time per prefill |
| `MK_MEMLOG` | device memory per load step: bytes allocated against the drop in free memory (under WSL2 cudaMemGetInfo reads ~550 MiB low, so the in-process deltas are what to trust) |
| `MK_LOADLOG` | the load's time per phase |
| `MK_WDIGEST` | a digest of the weights on the device after the load (to compare loaders) |
| `MK_POISON=1` | every device allocation filled with 0xFF bytes (NaN in fp32 / fp16) instead of zeros, so an output that reads memory nothing wrote changes; the counters that start at zero by design stay zeroed. The served paths give the same output with it |
| `MK_POISON_SKIP=i,j,...` | with `MK_POISON`: allocation numbers to zero instead (bisecting) |
| `MK_POISON_LOG` | with `MK_POISON`: log every allocation's number and size |
| `MK_FAULT=cuda:N`, `sticky:N`, `last:N` | the N-th prefill fails half-way through its layers: with a rejected CUDA call (the engine resets, the server answers with an error and keeps serving) or a trapping kernel (sticky: the process exits with code 4). `last`: the rejected call comes in the last attention layer, in the first prefill from the N-th on whose window there (`MK_PF_LASTW`) leaves positions out |
| `MK_TEST_NAN_AT=N` | `-DMK_TEST_NAN=1` builds: NaN K scales in the first attention layer before decode launch N |
| `MK_SK_DELAY=BITS` | `-DMK_SK_DELAY=1` builds: the hand-over points of the output layer's sketch that wait 40 us: 1 the turned rows, 2 a block's best rows, 4 the thresholds, 8 the values handed over, 16 the candidates, 32 and 64 the draft head's best rows and sums, 128 the main head's scalars inside a block |
| `MK_TEST_SLOTS_FAIL_AT=k` | `-DMK_TEST_SLOTS_FAIL=1` builds: `slots_open` fails once slot k (from 0) is built |
| `MK_KV_EMU_SPEC` | `-DMK_KV_EMU=1` builds: the layers and formats to emulate, as `MK_KV` items `<K\|V\|*><slot>=<bits 2-8><modes>` (modes `r` Hadamard rotation, `s` random signs + rotation, `a` q4_0-style scale, `l` Lloyd-Max codebook with an rms scale, `n` one scale per 256-value row, `t` / `T` variants of `s`; `8` without modes = plain q8_0) plus `sink=N` (positions below N stay q8_0) and `win=N` (an emulated recent window) |
| `MK_SPEC_LOG_FILE=path` | `-DMK_SPEC_LOG=1` builds: append one JSON line per decode cycle (its drafted and emitted token ids, so the file holds every reply as ids; created with the default file mode) |
| `MK_ATT_I8=1` (`2` is the same) | `-DMK_ATT_I8=1` builds: int8 Q K^T in the decode attention of the all-q8_0 slots ([Engine -D flags](#engine--d-flags)); other builds print that it is ignored |
| `MK_L2_DN`, `MK_L2_ATTN`, `MK_L2_ATTN_CTX`, `MK_L2_TOP`, `MK_L2_CK`, `MK_L2_MTP`, `MK_L2_MTP_R`, `MK_L2_MTP_KEEP` | `-DMK_L2_TUNE=1` builds: the L2 prefetch budgets ([EXPERIMENTAL.md](EXPERIMENTAL.md#l2-prefetch-budgets)); other builds print that they are ignored |
| `MK_KV_WIN_ALL=1` | with `MK_KV_WIN`: rings for the q8_0 sides too; their rows are the same q8_0 rows, so the output must stay byte-identical (a test of the ring paths) |
| `MK_GSB=N` | CLI `--bench-phases`: the grid-barrier benchmark on N blocks instead, every form: `0` upstream's (the engine's), `1`-`3` flag-broadcast and relaxed-polling variants (measured slower: 0.61-0.94 us against 0.51-0.55 us per barrier) |
| `MK_GSB_REPS` | repeats of the barrier benchmark (at least 3, default 15) |
| `MK_COPY_ORACLE=path` | with `MK_POLICY` key `copy=1`: the lookup drafts come from this file instead of the sequence's text. It holds token sequences, one per line, ids separated by blanks or commas (`bench/suite/copy_client.py --record` writes each request's); while the sequence is a prefix of one of them, the lookup proposes the rest of it: replayed greedy runs measure what a perfect lookup gains |

## Not settings

Names in the code that look like settings but are not, and fixed values that cannot be changed without editing the
code:

| Name | What it is |
|---|---|
| `MK_BUILD_COMMIT`, `MK_BUILD_FLAGS` | written by the build into `build/mk_build_info.h` (`build_win\` on Windows): the commit (with `-dirty` for local changes) and `MKFLAGS`. The server reports them as `/props` `build_info` |
| `MK_MAX_GRID` | constant 128: the most blocks of the persistent kernel; a GPU with more SMs runs 128 |
| `MK_BAR_LT`, `MK_EPOCH`, `MK_C1E` | helper macros of the barrier counters that run on across launches (egress, C1) |
| `MK_GLU_MIX_PAIRS`, `MK_GLU_ATTR`, `MK_GLU_GO` | macro lists of the fused gate / up weight-type pairs |
| `MK_SHARED_NS` | the namespace `mk_shared.cuh` puts its definitions in: `mk` in the host files, anonymous in `qwen38_mk.cu` (which defines it empty) |
| `MK_SLOTS_TU` | set by `qwen38_slots.cu`: this compile of `qwen38_mk.cu` is the module of batched launches |
| `MK_VIEW_INIT` | macro at the entry of every device kernel but the megakernel (which takes it from its launch): the block reads which buffer view (`cView`) it runs on |
| `MK_LANE_OUT` | macro in `lanes.cu`: a slot call's scope guard (its slot stays live for the next call on it; a failed call puts it away at once) |
| `MK_STR`, `MK_STR2` | stringify helpers |
| `MK_RC` | `scripts/serve.bat`'s own variable: the server's exit code, checked after it ends |
| `MTP_KVC` | derived: not `MK_KV_EMU` (the K / V-only MTP catch-up rows are compiled in) |
| `MK_STATE`, `MK_LOAD_` | prefixes in the state-file key's list of ignored variables (`MK_STATE_WARM_MS`, the `MK_LOAD_*` family) |
| `environ` | a Windows compatibility name (`compat_win32.h`) |
| `_CRT_SECURE_NO_WARNINGS`, `_CRT_NONSTDC_NO_WARNINGS` | MSVC warning switches in `build.ps1` |
| `NVFLAGS`, `VISION_INC`, `VISION_LIBS`, `VIT_OBJ`, `VIT_DEF` | Makefile internals ([Make and build.ps1 variables](#make-and-buildps1-variables)) |

`MK_CLIENT_KEY` in the client examples ([CLIENTS.md](CLIENTS.md)) is only the variable those clients read their API key
from; the server does not read it. `MK_API_KEY` is the server's own key (`--api-key`): do not set it for a client.

Fixed in the server: at most 64 stop strings per request of at most 1024 characters each; a video's ffmpeg decode
stops after 300 s; the sampling defaults for fields a request leaves out are Unsloth's thinking-mode preset for Qwen3.8
(temperature 1.0, top_p 0.95, top_k 20, min_p 0; `--temp` / `--top-p` / `--top-k` / `--min-p` change them); top_k is
at most 32 (0 or less means 32); one request runs at a time (without `--agents`). Conversation cache: with parking
on, a side request with tools must cap its reply at 1024 tokens; a side request
that does not cap its reply reserves room for 8192 rows in the host store; a side request's conversation is parked
with 1 checkpoint, and at most 4 of them are kept; a request without tools is taken for a summary by its answer, 256
tokens or more (thinking aside): a side request that quotes at least `--park-min` tokens, of the conversation beside it;
a longer one that replaced a conversation with tools, of that conversation (a shorter answer gives it normal priority
back); a conversation parked with low priority evicts only side conversations and other low-priority ones (it is not
parked when they do not make room), except the conversation a request without tools has just replaced; a shared prefix
shorter than 1024 tokens is not pinned. A Responses API stream sends a progress event every 10 s while a request's
images or video encode and during a long prefill; a reply whose writes have waited 60 s in all for its client ends
the request (the client counts as gone); browsers may keep a CORS preflight's answer for 86400 s.
