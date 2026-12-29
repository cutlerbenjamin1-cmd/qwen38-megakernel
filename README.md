# qwen38-megakernel

**Qwen3.8-27B on a single 24 GB GPU, decoding 1.7-2.7x as fast as llama.cpp.**

A CUDA engine and server built for one model. On an RTX 3090 it decodes 176 tok/s on short prompts and, with 100k tokens
of context, 177 tok/s of code or 95 of prose, and it fits the model's full 262k context on the card: older K / V drop to
5-6 bits while the newest 2,561 to 3,200 positions, where attention puts most of its weight, stay at 8. It speaks the
OpenAI, Anthropic and OpenAI Responses APIs, so coding agents and chat UIs connect to it directly.

**And it's exact, bit for bit.** Greedy output is the same at 0 drafts or 7, a cached, edited or resumed conversation
answers exactly like the same request sent fresh, and the Windows and Linux builds give identical tokens. Speculation
and caching never change the answer ([how](#exact-output)).

[Quick start](#quick-start) | [Benchmarks](docs/BENCHMARKS.md) | [Supported clients](docs/CLIENTS.md) |
[Configuration](docs/CONFIGURATION.md) | [Releases](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/releases)

Built on the megakernel from Louis Forster's [open-jet](https://github.com/L-Forster/open-jet), which ships
this engine as its own ([credits](#credits-and-license)).

![The server's console decoding at 101.6k tokens of context](docs/screens/console_q8.png)

![The server's console with --agents 4 at ~23k tokens of context per slot](docs/screens/console_agents.png)

The server's console during the 2026-11-29 benchmark run: one request decoding at 101.6k tokens of context (top), and
`--agents 4` with ~23k tokens of context in each slot (bottom).

## Speed

Against llama.cpp's `llama-server` (b13759, tuned, q8_0 KV cache, at 4 MTP drafts, with or without its
`--backend-sampling`, whichever was better in the row), on two nights in a row with the same client, prompts, model file
and card settings, both natively on Windows. RTX 3090, unsloth's UD-Q4_K_XL, 120k context, this engine's release
v2026.12.29 at its default 7 drafts, with the q8_0 KV cache and with [preset F](#the-full-262k-context-on-24-gb). The card
ran at its 480 W power limit with fans at 100%; each rate is the mean of its requests' rates, and this engine's of two
passes ([how far two nights differ](docs/BENCHMARKS.md#how-the-run-was-measured)).

| | llama.cpp | qwen38-megakernel, q8_0 | qwen38-megakernel, preset F |
|---|---|---|---|
| greedy decode, short prompts | 103.3 tok/s | **175.7 tok/s** (1.7x) | **177.6 tok/s** (1.7x) |
| sampled decode, thinking on | 88.3 tok/s | **170.9 tok/s** (1.9x) | **158.8 tok/s** (1.8x) |
| write code, 38k tokens of context | 93.8 tok/s | **197.2 tok/s** (2.1x) | **193.6 tok/s** (2.1x) |
| write prose, 38k tokens of context | 57.5 tok/s | **99.8 tok/s** (1.7x) | **107.0 tok/s** (1.9x) |
| write code, 101.6k tokens of context | 68.7 tok/s | **176.5 tok/s** (2.6x) | **182.9 tok/s** (2.7x) |
| write prose, 101.6k tokens of context | 42.6 tok/s | **95.4 tok/s** (2.2x) | **98.4 tok/s** (2.3x) |
| read a 101.6k-token prompt | 95.3 s | **63.7 s** (1.5x) | **61.5 s** (1.6x) |
| first token, short prompt (the server's `prompt_ms`) | 117 ms | **59 ms** (2.0x) | **59 ms** (2.0x) |
| edit an earlier message in an 11.7k-token chat | 271 ms | **74 ms** (3.7x) | **68 ms** (4.0x) |
| 282 benchmark questions (GSM8K, MMLU-Pro, ARC-C, MATH-500, HumanEval, NIAH, LongBench v2) | 245 right, 2,602 s | **243 right, 1,611 s** (1.6x) | **243 right, 1,561 s** (1.7x) |
| VRAM, idle at 120k context | 21.9 GiB | **21.1 GiB** | **19.7 GiB** |

Drafts hold more often in code than in prose, so the two have rows of their own. With drafting off on both sides it's
+11% on short prompts and +50% at 101.6k tokens of context against llama.cpp, so the gain isn't only speculation. Preset
F's replies differ from q8_0's, so its decode rows aren't like-for-like. VRAM is the whole card, desktop included.
Token-weighted rates, the no-draft table, the Linux build, the previous release and the method are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What you get

- **Speculative decoding with the model's own MTP head**, up to 7 drafts per step (15 with the opt-in
  [deep-pass build](docs/EXPERIMENTAL.md#the-deep-pass), q8_0 KV cache only, not in this version), verified on the GPU.
- **[Exact output](#exact-output):** greedy output is identical at any draft count, from a cached conversation or a
  fresh one, on Windows or Linux.
- **[The full 262k context on 24 GB](#the-full-262k-context-on-24-gb)** with near-lossless low-bit KV presets.
- **[A conversation cache](#picks-up-where-you-left-off)** that survives follow-ups, edits, new agent sessions and
  switching between conversations.
- **[OpenAI, Anthropic and Responses APIs](#works-with-your-coding-agent)**, tested with 11 coding agents and chat UIs.
- **Images and video**, encoded on the CPU, so the encoder takes no VRAM.
- **Several agents at once:** `--agents 4` serves 517 tok/s in total on short prompts (Q4_K_M), 447 with ~23k tokens of
  code as context for each, against 344 and 226 for llama.cpp b13759's `llama-server --parallel 4`, sampled ([parallel
  agents](docs/BENCHMARKS.md#parallel-agents)).
- **Prebuilt packages** for Windows and Linux.
- **[In active development](docs/EXPERIMENTAL.md):** the [deep pass](docs/EXPERIMENTAL.md#the-deep-pass) (up to 15
  drafts per step, q8_0 KV cache only for now, low-bit KV presets with it on the list; this version does not build it),
  int8 decode attention ([`-DMK_ATT_I8=1`](docs/CONFIGURATION.md#engine--d-flags), q8_0 KV cache) and [L2 prefetch
  budgets](docs/EXPERIMENTAL.md#l2-prefetch-budgets) you can set at run time, to tune a GPU other than the RTX 3090. All
  are opt-in source builds, not in the regular packages; the L2 build also has a [Windows
  pre-release](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/releases/tag/v2026.11.04-l2tune) (the code of
  2026-11-04, on llama.cpp b10246).

## Quick start

**Prebuilt packages** for Windows and Linux are on the [releases
page](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/releases), built for RTX 30-series GPUs (sm_86); RTX
40-series cards run the same code (an RTX 4090's owner measured 176 tok/s, with the same tokens in each of 24 runs).
Unpack one, make the Python environment and download the model as below (the `.venv` and `hf download` lines) and run
`scripts/serve.sh` or `scripts\serve.bat`. What they need: [docs/BUILDING.md](docs/BUILDING.md#prebuilt-packages).

**From source on Linux or WSL2** (CUDA 13.2, llama.cpp next to this repository for its tokenizer and image library):

```sh
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && git -C ../llama.cpp checkout v1.0.0
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF
cmake --build ../llama.cpp/build --target llama mtmd -j4
make                              # the served configuration: about 19 minutes and 19 GiB of RAM (make -j2: 11 minutes, 30 GiB)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt huggingface_hub
.venv/bin/hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir ~/models
scripts/serve.sh                  # http://127.0.0.1:8080: 120k context, 7 drafts, exact reuse, images on
```

The engine needs only llama.cpp's tokenizer and image library, so a CPU-only llama.cpp is enough (a CUDA one,
`-DGGML_CUDA=ON` and all its targets, only speeds up `tools/llama_ref`'s reference runs). The virtual environment keeps
the server's packages off the system Python, which Ubuntu 24.04 and Debian 12 refuse to `pip install` into (on those,
`sudo apt install python3-venv` first); both launchers use the `.venv` in this folder by themselves, and `MK_PYTHON`
names another Python.

**From source on Windows 10 / 11** (Visual Studio 2022 Build Tools, CUDA 13.2, CMake + Ninja, Python), in PowerShell
from an "x64 Native Tools" prompt, then the server from cmd:

```powershell
git clone https://github.com/ggml-org/llama.cpp ..\llama.cpp; git -C ..\llama.cpp checkout v1.0.0
cmake -S ..\llama.cpp -B ..\llama.cpp\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF
cmake --build ..\llama.cpp\build --target llama mtmd
powershell -ExecutionPolicy Bypass -File .\build.ps1   # uses $env:CUDA_PATH, or -Cuda <toolkit folder>
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt huggingface_hub
.venv\Scripts\hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir D:\models
```

(`-ExecutionPolicy Bypass`: Windows' default execution policy refuses to run a script such as `build.ps1`.)

```bat
set MK_MODEL=D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf
scripts\serve.bat
```

Then ask it something (a Linux or WSL2 shell):

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write quicksort in C."}], "max_tokens": 512}'
```

or in PowerShell:

```powershell
(Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Body '{
  "messages": [{"role": "user", "content": "Write quicksort in C."}], "max_tokens": 512}').choices[0].message.content
```

The launchers take the port and the context size as arguments (`scripts/serve.sh 8080 64000`) and everything else from
environment variables (`MK_HOST=0.0.0.0` with `MK_API_KEY` for the LAN, `MK_KV` / `MK_KV_WIN` for preset D, ...).
Building in detail: [docs/BUILDING.md](docs/BUILDING.md). Every setting: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Exact output

Speculative decoding is lossless on paper, but verifying several tokens in one pass rounds differently from verifying
one, so in practice greedy output moves with drafting: on the 282 benchmark questions, llama.cpp b12024's greedy answer
differs from its own without drafts on 113 at 4 drafts and on 113 at 7, and between 4 and 7 on 9 (8 of them reproducibly
from the depth). A reused cache or another compiler can drift the same way. This engine is built so none of them change
the output. All 282 of its answers were the same at 7 drafts as with none (2026-11-06):

- **Drafting never changes the answer.** Greedy token ids are identical at 0, 4 and 7 drafts, over about 2,000 tokens of
  output and under every draft policy. Sampled output keeps the distribution of sampling without drafts: the kernel's
  rule is exact in a small model whose law is known, and the gate compares every cycle of real replies with a second
  copy of it ([how](docs/BENCHMARKS.md#speculation)).
- **A cached conversation answers like a fresh one.** With exact reuse (the launchers' default), follow-ups, edits,
  resumed sessions and conversations restored from host memory all continue bit for bit like the same request sent
  fresh, greedy or sampled with the same seed.
- **Windows and Linux agree bit for bit.** The MSVC and g++ builds give the same token ids, server replies and
  image-encoder rows.

So an agent's run can be reproduced, and an odd reply is never the speculation's or the cache's doing. These hold on
q8_0 and on the presets, each against itself. Every release is gated on the drafting and cache checks, and you can run
them on your own build: `scripts/exactness.py` for the exact-output checks, `scripts/gate.sh` for those and the rest of
the GPU checks ([checking a build](docs/BUILDING.md#checking-a-build)). Windows against Linux is `scripts/exactness.py`
run on both builds and compared with `--compare`, by hand.

Not bit-identical, by design:
- **llama.cpp.** Its arithmetic is ordered and rounded differently. Against llama.cpp's own token-by-token distributions
  (13,299 positions of code and prose), this engine picks the same top token at 99.19% of positions with a mean KL
  divergence of 0.00074 nats. llama.cpp's own batched mode scores 99.37% / 0.00037 against the same reference.
- **The model itself.** Weights and activations are quantized here as in llama.cpp. Against the model's Transformers
  implementation in fp32 on the same file, a reply's distributions are 0.000167 nats away on q8_0, llama.cpp's on the
  same tokens, with the same 8-bit cache, 0.000347 ([every length and
  preset](docs/BENCHMARKS.md#against-the-model-itself)).
- **The low-bit KV presets** ([below](#the-full-262k-context-on-24-gb)): near-lossless and opt-in, except that
  the launchers use preset F above 176k context unless `MK_KV` is set.
- **`MK_EXACT_REUSE=0`**, which makes follow-up turns faster by appending to the previous reply instead of reading it
  again.
- **Sampled replies beside other requests with `--agents`**: they keep their distribution but not their tokens. Greedy
  replies are the same beside others as alone ([SERVER.md](docs/SERVER.md#several-agents-at-once---agents)).

Evidence and the tests behind each line: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#exactness).

## The full 262k context on 24 GB

Qwen3.8-27B reads up to 262,144 tokens, but a q8_0 KV cache that long doesn't fit next to the weights on a 24 GB card.
The low-bit presets store older K / V at 5-6 bits and keep the newest 2,561 to 3,200 positions at 8 bits
(`MK_KV_WIN=2048`, rounded up to the attention's 640-position tiles), because that's where attention puts most of its
weight and where low-bit storage costs accuracy.

| | q8_0 (default) | preset D | preset F |
|---|---|---|---|
| K / V bits (newest 2.5k-3.2k positions at 8) | 8 / 8 | 6 / 5 | 5 / 5 |
| VRAM, idle server at 120k context | 21.1 GiB | 20.0 GiB | 19.7 GiB |
| longest context natively on Windows, beside a desktop of 0.6 GiB | 188,416 | the full 262,144 | the full 262,144 |
| KL against llama.cpp at 32k / 100k tokens of code | 0.00103 / 0.00057 | 0.00104 / 0.00061 | 0.00108 / 0.00060 |
| 282 benchmark questions | 243 right | 243 right | 243 right |
| read a 101.6k-token prompt | 63.7 s | 61.9 s | 61.5 s |

At the full context, preset F reads a 260,896-token prompt in 213 s and decodes at that depth at 82 tok/s (Linux;
natively on Windows 213 s and 83 tok/s), and 4 / 4 needle-in-a-haystack questions came back right. A conversation
shorter than the window never leaves 8 bits.

```sh
scripts/serve.sh 8080 262144                                      # the full context (preset F above 176k)
MK_KV='K*=6,V*=5' MK_KV_WIN=2048 scripts/serve.sh 8080 240000     # preset D
```

**Recommendation:** for long-context work, or to free a gigabyte for something else, turn D on. The measured cost is
small; it stays opt-in only because it isn't bit-identical to q8_0. The launchers switch to F above 176k, where q8_0
stops fitting beside a desktop (the engine refuses a context that does not fit and names the one that does). Every
preset, the window and rotation sweeps, and KL from 2k to 262k:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#kv-cache-presets).

## Picks up where you left off

The server keeps whole conversations cached between requests, and with exact reuse anything it restores answers as the
same request sent fresh would.

| prompt time | llama.cpp | qwen38-megakernel |
|---|---|---|
| follow-up turn in an 11.8k-token chat | 223 ms | **168 ms** |
| edit an earlier message in an 11.7k-token chat | 271 ms | **74 ms** |
| edit the end of a 9.1k-token system prompt | 879 ms | **86 ms** |

- **Follow-ups and edits** resume from DeltaNet checkpoints: one at every message start, one every 4,096 tokens and two
  near the end of a long first message (another question behind the same text). The follow-up turn re-reads the previous
  reply, which is what keeps it exact.
- **New sessions** of the same client resume after its system prompt and tools, whose checkpoint is pinned. A new
  Claude Code session starts with 8,288 of its 11,850 prompt tokens already cached, a new Codex CLI session with 8,672
  of 8,847 (preset D at a 131,072-token context).
- **Several conversations** take turns: the inactive ones are parked in host memory. A 120k-token conversation comes
  back in 0.18 s instead of the 98 s it takes to read it again (2026-10-19).
- **A restart** keeps them too with `--keep-conversations` (off by default): they are saved to disk while the server is
  idle.
- **Title, tag and summary requests** run beside the session (side requests) instead of throwing its cache away.

How it works and how to size it: [docs/SERVER.md](docs/SERVER.md#the-conversation-cache).

## Works with your coding agent

The server implements OpenAI chat completions (`/v1/chat/completions`), the Anthropic Messages API (`/v1/messages`,
with token counting), the OpenAI Responses API (`/v1/responses`) and llama-server's endpoints (`/health`, `/props`,
`/v1/models`, `/slots`, `/metrics`, `/tokenize`, `/detokenize`, `/apply-template`), with streaming, tool calls streamed
as they're generated, thinking, images and video. These clients ran agent tasks against it (create a file, find and
fix a failing test, follow-ups, questions about a large file, an image):

| client | version tested | client | version tested |
|---|---|---|---|
| Claude Code (Anthropic Messages) | 2.1.306 | Goose | 1.55.0 |
| Codex CLI (OpenAI Responses) | 0.163.0 | Hermes Agent | v0.22.3 |
| Qwen Code | 0.25.3 | Aider | 0.86.2 |
| Pi | 1.3.0 | Open WebUI | 0.12.3 |
| DeepSeek Harness (`dsh`) | 0.2.1-rc.2 | OpenCode | 2.0.32 |
| Crush | v0.98.1 | | |

The others use chat completions. Each needs the base URL, any API key and the model id (the GGUF's file name); most
also need the context window set by hand, some the image flag or the thinking level. Per-client settings and quirks:
[docs/CLIENTS.md](docs/CLIENTS.md).

## How it's fast

- **One kernel launch per decode cycle.** The main model pass over up to 8 tokens (16 in the experimental deep-pass
  build), lm_head, draft verification, the MTP catch-up and the next drafts (about 340 phases) run in one persistent
  cooperative kernel. The host only reads back the accepted tokens.
- **Verification on int8 tensor cores.** The main pass runs as int8 GEMMs, so a cycle that verifies 8 tokens costs
  about 29 ms against 22 ms for one (a 2026-10-16 build: [ENGINE.md](docs/ENGINE.md#how-it-works)).
- **Weights stay in their GGUF k-quant encoding**, re-laid-out at load for aligned loads (values unchanged) and read
  once per cycle however many tokens are verified.
- **DeltaNet rollback by lazy replay.** The recurrent state commits only through the surely-accepted token; rejected
  drafts cost no state snapshots.
- **Attention on integers, straight from the cache:** decode and prefill multiply the cache's codes on int8 tensor
  cores, Q K^T as well as P V, at 8 bits and in the presets. The batched prefill reads a 101.6k-token prompt in 63.7 s.
- **Most of the output layer is never read.** One bit per weight bounds every word's logit, and only the words that can
  still matter are scored, exactly ([the proof](docs/SKETCH.md)).

The full tour: [docs/ENGINE.md](docs/ENGINE.md).

## Requirements

- **GPU:** NVIDIA Ampere or newer with 24 GB, and at least 80 SMs for more than 4 drafts (50 for up to 4). Tuned and
  tested on an RTX 3090 (sm_86); an RTX 4090 runs that build too, other architectures build but are untested. `--agents`
  with 2 or more slots needs 80 SMs at any draft count. Making its batched passes work on 50-79 SMs (A10, L4, RTX A5000)
  is open, and a pull request is welcome.
- **CUDA 13.2** (older 12.x versions are untested), Linux, WSL2 or Windows 10 / 11 x64.
- **RAM:** ~19 GiB free to compile the served configuration (~30 GiB with `make -j2`). At run time, page-locked host
  memory for parked conversations up to `MK_PARK_MIB` (9,344 MiB by default, allocated as needed).
- **llama.cpp v1.0.0** (b12359) next to this repository, **Python 3.10+** with jinja2 3.1.6+, an x86-64 CPU with AVX2 +
  FMA for the fast image encoder, and ffmpeg for video (optional).

Details: [docs/BUILDING.md](docs/BUILDING.md#requirements).

## Documentation

- [docs/BUILDING.md](docs/BUILDING.md): requirements, the Linux and Windows builds, model files, checking a build.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): every launcher setting, server option, environment variable and
  build flag.
- [docs/SERVER.md](docs/SERVER.md): the APIs, the conversation cache (exact reuse, checkpoints, parking, side
  requests), the console, limits and security.
- [docs/CLIENTS.md](docs/CLIENTS.md): settings for each coding agent and chat UI.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): headline numbers, then each measurement with its date, commit and method.
- [docs/ENGINE.md](docs/ENGINE.md): how the engine works inside.
- [docs/SKETCH.md](docs/SKETCH.md): the output layer's 1-bit sketch and why no word is missed.
- [docs/EXPERIMENTAL.md](docs/EXPERIMENTAL.md): the opt-in source builds.

## Credits and license

This engine began as the megakernel of [open-jet](https://github.com/L-Forster/open-jet), designed and first written by
Louis Forster, and was developed further here. Open-jet adopted it back as its engine in
[c20bf9e](https://github.com/L-Forster/open-jet/commit/c20bf9e49b13fc90dc0bbbb42a5389f22fe742c2) (November 2026).

It uses [llama.cpp](https://github.com/ggml-org/llama.cpp)'s tokenizer (libllama) and image library (libmtmd), and
follows its GGUF quantization formats and its prompt layout for images and video. The model files and the default
sampling settings are [Unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)'s; the model, Qwen3.8-27B, is Qwen's.

Licensed under the GNU AGPL v3, like open-jet ([LICENSE](LICENSE)).
