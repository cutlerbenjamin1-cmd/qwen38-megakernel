# Benchmarks

Every number here was measured on one machine: an RTX 3090 (24 GB, 480 W limit), a Ryzen 9 5900XT and 64 GB of RAM,
Windows 11 with WSL2, CUDA 13.2, with unsloth's `Qwen3.8-27B-UD-Q4_K_XL.gguf` unless a section says otherwise. Each
result carries its date and the commit or the release it was measured on.

Bit-level results are tied to the GPU's SM count: the kernel runs one block per SM and some sums are split by the grid
(lm_head's per-block softmax sums; without exact reuse, the prefill attention's last-wave split, `a2_plan`). A GPU
with another SM count (the 3090 has 82, an RTX 4090 128) can differ in the last bits and, at near-ties, in greedy
tokens, so its replies are not expected to match these runs token for token.

How to read them:
- **Sessions.** The same binary runs several percent faster or slower from one session to the next with GPU temperature
  and clocks (up to ~11% between sessions on 2026-10-12). Absolute numbers are only compared within one session, or
  between two whose drift a repeated run shows; changes made after a full run are measured A-B-A (old build, new build,
  old build again, in one session), never added onto older absolutes. The full run, this engine's parallel agents and
  the comparison with v2026.12.25 are one session (the night of 2026-12-27). llama.cpp's columns beside them are from
  the next night ([how far the two differ](#how-the-run-was-measured)).
- **Memory clock.** In the tables of 2026-12-27 and 28 both engines run natively on Windows with the card's memory at
  its full 10,101 MHz; the columns named Linux ran under WSL2, where it stays at 9,851 MHz. Every earlier number on this
  page was measured at 9,851 MHz ([what the clock is worth](#at-the-full-memory-clock)), and with an older revision of
  the model file, so it does not compare with the new ones.
- **Rates.** Decode "tok/s" is generated tokens over decode time, as the server reports it (`timings`). The
  short-prompt rows are means of the per-request rates, as the client reports them; token-weighted rates (total tokens
  over total time) are given next to them.
- **Code and prose.** With drafts, decode speed hangs on the text that is written: code drafts best and prose worst. The
  "one reply about code" rows (the "code context" rows of the runs up to 2026-12-15) have source code in the context and
  one greedy reply of 200 to 256 tokens that explains it, so what they time is prose about code. The "code" and "prose"
  rows are two lines per depth: code behind code, and prose behind a story of the same number of tokens, three tasks of
  512 tokens each ([how the run was measured](#how-the-run-was-measured)). The two kinds of rows do not compare with
  each other.
- **VRAM** is `nvidia-smi`'s memory used on the whole card, other processes included, unless a row says otherwise. The
  desktop's share moves, also within a session (Windows' window manager alone held 0.5 to 1.4 GiB on 2026-12-05). GiB =
  MiB / 1,024.
- **Other engines** are only compared where they ran on this machine: llama.cpp b13759 (master of 2026-12-28, tuned) for
  speed (b13360 in the 2026-12-15 rows, b12845 in the 2026-11-29 rows, b12024 before that) and as the accuracy reference
  (b13360 in the table with its fp16 cache, b10246 for the accuracy numbers before 2026-12-27), and upstream open-jet at
  72ba4a7.

Contents: [headline numbers](#headline-numbers) - [against llama.cpp, 2026-12-28](#against-llamacpp-2026-12-28) - [full
run 2026-12-27](#full-run-2026-12-27) - [against v2026.12.25](#against-v20261225) - [release run
2026-12-05](#release-run-2026-12-05) - [at a 250 W limit](#at-a-250-w-limit) - [parallel agents](#parallel-agents) - [KV
cache presets](#kv-cache-presets) - [Q4_K_M and upstream's scripts](#q4_k_m-and-upstreams-scripts) -
[exactness](#exactness) - [the conversation cache](#the-conversation-cache) - [keep-warm](#keep-warm) - [images and
video](#images-and-video) - [wide verify](#wide-verify-2026-10-13) - [earlier full runs](#earlier-full-runs) -
[reproducing](#reproducing).

## Headline numbers

The latest result in each area. The links lead to the details, and the previous full run is at the
[end of the file](#earlier-full-runs).

**Against llama.cpp** ([2026-12-28](#against-llamacpp-2026-12-28)): UD-Q4_K_XL, everything natively on Windows, the
server at 120k context, the same client, prompts, model file and card settings on two nights in a row. This engine: the
release v2026.12.29 at its default 7 drafts, with the q8_0 KV cache and with preset F. llama.cpp: master b13759's
`llama-server`, tuned, q8_0 KV cache, at 4 MTP drafts, with and without its `--backend-sampling`: each row shows the
better of the two.

| | llama.cpp, 4 drafts | this engine, q8_0 | this engine, preset F |
|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens) | 103.3 tok/s | 175.7 tok/s | 177.6 tok/s |
| sampled decode, thinking on (8 runs) | 88.3 tok/s | 170.9 tok/s | 158.8 tok/s |
| writing code at 38k / 101.6k tokens of context | 93.8 / 68.7 tok/s | 197.2 / 176.5 tok/s | 193.6 / 182.9 tok/s |
| writing prose at 38k / 101.6k tokens of context | 57.5 / 42.6 tok/s | 99.8 / 95.4 tok/s | 107.0 / 98.4 tok/s |
| read a 101.6k-token prompt from scratch | 95.3 s | 63.7 s | 61.5 s |
| first token, short prompt (the server's `prompt_ms`) | 117 ms | 59 ms | 59 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 223 ms | 168 ms | 170 ms |
| 282 benchmark questions: right, total time | 245, 2,602.0 s | 243, 1,610.6 s | 243, 1,560.9 s |
| VRAM, idle server at 120k context | 21.9 GiB | 21.1 GiB | 19.7 GiB |

Preset F's replies differ from q8_0's, and with them the share of accepted drafts, so its decode rows are not
like-for-like with the q8_0 column ([full run](#full-run-2026-12-27)).

Without drafts on either side (q8_0): llama.cpp 47.6 against 52.7 tok/s on the short prompts, 38.6 against 48.9 at 38k
and 29.1 against 43.8 at 101.6k tokens of context ([without drafts](#without-drafts)).

**Everything else:**

| | result | measured | details |
|---|---|---|---|
| 4 parallel agents (`--agents 4`, Q4_K_M, q8_0 KV, sampled) | 517.1 tok/s in total on short prompts, 446.7 with ~23k tokens of code as context for each and 297.7 with as much prose; llama.cpp b13759's `llama-server --parallel 4`: 343.9, 226.3 and 143.7 | 2026-12-27 / 29 | [parallel agents](#parallel-agents) |
| q8_0 at a 250 W limit | greedy 130.3 tok/s on short prompts, decode at 38k of code 94.5, the 282 questions 230 right in 2,237 s; 2.33 J per token on short prompts against 3.47 at 480 W and llama.cpp's 6.96 | 2026-11-06 | [at a 250 W limit](#at-a-250-w-limit) |
| upstream open-jet 72ba4a7, its own scripts (Q4_K_M, 4 drafts each) | writing code 163.8 against 132.6 tok/s; with 30k tokens of code in context 118.1 against 86.9; prefill 1,878 against 1,528 tok/s | 2026-10-25 | [Q4_K_M and upstream's scripts](#q4_k_m-and-upstreams-scripts) |
| what rounding costs a reply, against the model in Transformers (fp32, the same file) | mean KL 0.000167 nats on q8_0, 0.000207 on D, 0.000213 on F; llama.cpp b13759 on the same replies, with the same 8-bit cache, 0.000347 | 2026-12-29 | [against the model itself](#against-the-model-itself) |
| the same against v2026.12.25, measured from the engine's own exact path, without exact reuse | v2026.12.25 / v2026.12.29: 0.000247 / 0.000164 on q8_0, 0.000286 / 0.000216 on D, 0.000315 / 0.000217 on F | 2026-12-27 | [the exact path](#against-the-engines-own-exact-path) |
| accuracy against llama.cpp generating token by token | top token agrees on 99.188% of positions, mean KL 0.00074 nats (llama.cpp's own batched run: 99.368%, 0.00037) | 2026-12-29 | [against llama.cpp](#against-llamacpp) |
| KV presets D / F: KL at 100k context, code | 0.00061 / 0.00060, against q8_0's 0.00057 (from llama.cpp) | 2026-12-29 | [KV cache presets](#kv-cache-presets) |
| the same formats without the 8-bit ring: KL at 100k context | 0.00254 / 0.00281 (4-bit K and V: 0.00469) | 2026-11-02 | [without the ring](#without-the-ring) |
| the full 262,144-token context, preset F | a 260,896-token prompt in 213.1 s, decode at that depth 82.3 tok/s (Linux); 212.7 s and 83.5 tok/s natively on Windows | 2026-12-27 | [the full context](#the-full-context) |
| v2026.12.29 against v2026.12.25 | q8_0: short prompts +3.6%, code at 101.6k +12.2%, prose at 101.6k +7.4% tok/s; preset F: +3.6%, +15.9%, +14.2% | 2026-12-27 | [against v2026.12.25](#against-v20261225) |
| greedy token ids at 0, 4 and 7 drafts, and under every draft policy | identical | each release (`scripts/gate.sh`) | [speculation](#speculation) |
| the 282 questions at no drafts against drafted | this engine at 7 drafts: 0 differ. llama.cpp b12024 at 4 drafts: 113 differ, at 7: 113 (4 against 7: 9) | 2026-11-06 | [speculation](#speculation) |
| Windows build against Linux build | identical output | each release (by hand: `scripts/exactness.py --compare`) | [Windows and Linux](#windows-and-linux) |
| reused, parked and restored requests (exact reuse) | bit for bit equal to the same request sent fresh, q8_0, D and F, up to ~255k. Second turns on 20 conversations against a fresh server: 0 differ; llama.cpp b12024: 20 | 2026-11-06 | [exact reuse](#exact-reuse) |

## Against llama.cpp, 2026-12-28

Everything natively on Windows: this engine's release v2026.12.29 at its default 7 drafts on q8_0 and on preset F, as
`scripts\serve.bat` starts it, in the night of 2026-12-27, and llama.cpp master b13759's `llama-server` (fb64e154a,
built from source with CUDA 12.8 for sm_86) at 4 MTP drafts in the night of 2026-12-28, once with its default sampling
and once with `--backend-sampling` ([how far the two nights differ](#how-the-run-was-measured)). All at 120,000 tokens
of context, driven by [bench/suite](../bench/suite/README.md)'s clients with the same prompts and model file (UD-Q4_K_XL
v3.1); llama.cpp with a q8_0 KV cache and the tuned command in [bench/suite](../bench/suite/README.md#2-start-a-server).

| | llama.cpp, 4 drafts | the same with `--backend-sampling` | this engine, q8_0 | this engine, preset F |
|---|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 102.3 tok/s | 103.3 | 175.7 | 177.6 |
| the same, token-weighted | 92.6 tok/s | 93.5 | 151.2 | 152.0 |
| sampled decode, thinking on (8 runs), mean of request rates | 88.3 tok/s | 88.0 | 170.9 | 158.8 |
| the same, token-weighted | 84.8 tok/s | 84.6 | 160.4 | 150.0 |
| writing code behind 11.6k tokens of code | 109.5 tok/s | 109.1 | 194.1 | 195.9 |
| writing prose behind 11.6k tokens of a story | 65.9 tok/s | 65.5 | 106.9 | 110.2 |
| code at 38k | 93.6 tok/s | 93.8 | 197.2 | 193.6 |
| prose at 38k | 57.4 tok/s | 57.5 | 99.8 | 107.0 |
| code at 101.6k | 68.7 tok/s | 68.5 | 176.5 | 182.9 |
| prose at 101.6k | 42.6 tok/s | 42.5 | 95.4 | 98.4 |
| code at 38k, sampled | 87.6 tok/s | 87.4 | 175.2 | 176.7 |
| prose at 38k, sampled | 53.2 tok/s | 52.8 | 105.0 | 106.1 |
| code at 101.6k, sampled | 56.5 tok/s | 56.1 | 152.0 | 151.6 |
| prose at 101.6k, sampled | 39.8 tok/s | 39.7 | 93.7 | 100.3 |
| one reply about code at 11.6k (200 tokens) | 93.4 tok/s | 93.1 | 174.3 | 142.1 |
| one reply about code at 38k (256 tokens) | 78.0 tok/s | 78.7 | 135.4 | 130.1 |
| one reply about code at 101.6k (256 tokens) | 61.1 tok/s | 61.3 | 123.4 | 131.5 |
| read an 11.6k-token prompt | 7.43 s | 7.37 s | 5.67 s | 5.74 s |
| read a 38k-token prompt | 27.4 s | 27.4 s | 20.3 s | 20.2 s |
| read a 101.6k-token prompt from scratch | 95.5 s | 95.3 s | 63.7 s | 61.5 s |
| first token, short prompt (the server's `prompt_ms`) | 120 ms | 117 ms | 59 ms | 59 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 256 ms | 223 ms | 168 ms | 170 ms |
| edit an earlier message in an 11.7k-token chat, prompt time | 271 ms | 274 ms | 74 ms | 68 ms |
| edit the end of a 9.1k-token system prompt, prompt time | 879 ms | 879 ms | 86 ms | 89 ms |
| another question behind the same 101.6k tokens, prompt time (mean of 4) | 1,493 ms | 1,497 ms | 181 ms | 176 ms |
| VRAM, whole card, server idle | 21.9 GiB | 21.9 GiB | 21.1 GiB | 19.7 GiB |
| 282 benchmark questions: right, total time | 245, 2,602.0 s | - | 243, 1,610.6 s | 243, 1,560.9 s |

The four short prompts one by one (greedy; in brackets the tokens of q8_0's reply):

| prompt (reply tokens) | llama.cpp, 4 drafts | this engine, q8_0 | this engine, preset F | q8_0 against llama.cpp |
|---|---|---|---|---|
| a Python function that checks whether a number is prime, with a docstring and doctests (273) | 137.2 tok/s | 263.7 | 265.0 | 1.92x |
| how a hash map works internally, for a junior developer (512) | 100.8 tok/s | 163.2 | 169.8 | 1.62x |
| a ~300-word short story about a lighthouse keeper (500) | 68.4 tok/s | 106.8 | 104.9 | 1.56x |
| a step-by-step plan for migrating a Flask REST API to FastAPI (512) | 103.1 tok/s | 169.0 | 170.7 | 1.64x |

Code drafts best and prose worst, for both engines. At 38k tokens of context llama.cpp's 4 drafts hold 75% of the time
in code and 36% in prose, this engine's 7 (q8_0) 64% and 35%.

**Another question behind the same long text** reads only the end of the prompt again. The row's questions have 60 to 75
tokens and stand in one message with the text. This engine reads about 300 tokens for the first of them behind a text
(0.3 s) and 70 to 100 for each later one (0.13 to 0.14 s), llama.cpp about 1,000 every time. A long first message gets
checkpoints 256 and 1,024 tokens before its end ([SERVER.md](SERVER.md#checkpoints)), so that holds for questions of up
to about 250 tokens; one of up to about 1,000 reads about 1,050 again, and a longer one goes back further, to a multiple
of 4,096 tokens. The two checkpoints have a price: a prompt that takes the place of such a conversation waits 0.12 to
0.14 s longer while that is parked, and once 0.4 to 0.7 s, when the host store takes new memory. The same question asked
once more is no slower at the settings of this table; at 232,000 tokens of context with a checkpoint every 2,048 it took
up to 0.18 s longer than without the two.

### Without drafts

The same clients with no drafting on either side (llama.cpp without `--spec-type`, this engine with `MK_DRAFT=0`, both
on q8_0):

| | llama.cpp | this engine | this engine against llama.cpp |
|---|---|---|---|
| greedy decode, short prompts, mean of request rates | 47.6 tok/s | 52.7 | +10.6% |
| sampled decode, thinking on, mean of request rates | 47.4 tok/s | 52.4 | +10.6% |
| code at 11.6k / 38k / 101.6k | 44.3 / 38.5 / 29.0 tok/s | 51.3 / 48.7 / 43.7 | +15.8% / +26.5% / +50.7% |
| prose at 11.6k / 38k / 101.6k | 44.3 / 38.5 / 29.0 tok/s | 51.2 / 48.7 / 43.7 | +15.7% / +26.5% / +50.5% |
| one reply about code at 11.6k / 38k / 101.6k | 44.4 / 38.6 / 29.1 tok/s | 51.4 / 48.9 / 43.8 | +15.8% / +26.5% / +50.5% |
| VRAM, whole card, server idle | 21.0 GiB | 21.2 GiB | |

Notes:
- **Draft depth.** 4 drafts was llama.cpp's fastest setting on b12024, as on b11548; b12845, b13360 and b13759 ran at 4
  without a new sweep. Measured on b12024 in one session on 2026-10-31: 2, 5, 6 and 7 drafts were slower than 4 on every
  decode row (greedy short prompts 80.0, 82.1, 76.7 and 73.4 against 86.8 tok/s) except 2 drafts' token-weighted sampled
  rate (69.8 against 67.8); 2 drafts was also faster on the story prompt alone (66.9 against 61.4 tok/s, greedy). At 7
  drafts llama.cpp decoded 15% to 24% slower than at 4 and read prompts within 2% of it. Its greedy answers also change
  with the depth ([speculation](#speculation)).
- **`--backend-sampling`** samples on the GPU. It moves no decode row by more than 1% here, and is an experimental
  option of b13759.
- **b13759** can trim the MTP draft vocabulary (d2t) with a GGUF that carries the table; unsloth's file has none, so it
  ran with the full vocabulary.
- **The questions:** llama.cpp at 4 drafts got 245 of 282 (GSM8K 49 / 50, MMLU-Pro 63 / 70, ARC-C 47 / 50, MATH-500 29 /
  40, with thinking on 9 / 10, HumanEval 37 / 41, NIAH 9 / 9, LongBench v2 2 / 12) in 2,602.0 s. This engine's answers
  per set: [the full run](#full-run-2026-12-27). For each engine and cache they ran on a server of their own, started
  fresh.
- **Sampling:** the sampled requests set temperature 1.0, top_p 0.95, top_k 20 and a seed, not `min_p`, so each server
  used its own default: this engine 0, llama-server llama.cpp's 0.05 (b13759's `common.h`; the GGUF sets no
  `general.sampling.min_p`). llama-server's `preserve_thinking: true` is what Qwen3.8's template does when the key is
  absent, as on this server: both keep earlier turns' thinking.
- **Conditions:** fans pinned at 100%, power limit 480 W, memory clock 10,101 MHz for both engines
  ([how](#at-the-full-memory-clock)).

## Full run 2026-12-27

This engine's release v2026.12.29 in the night of 2026-12-27: its Windows build as `scripts\serve.bat` starts it, and its
Linux build under WSL2 as `scripts/serve.sh` does, at 120,000 tokens of context (7 drafts, exact reuse, side requests
and parked conversations on, the engine's own pick of the prefill chunk), driven by
[bench/suite](../bench/suite/README.md). The comparison with llama.cpp is in [against llama.cpp,
2026-12-28](#against-llamacpp-2026-12-28).

| | q8_0 | preset F | preset D | q8_0, Linux | preset F, Linux |
|---|---|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 175.7 tok/s | 177.6 | 178.1 | 172.9 | 173.7 |
| the same, token-weighted | 151.2 tok/s | 152.0 | 152.6 | 148.8 | 149.0 |
| sampled decode, thinking on (8 runs), mean of request rates | 170.9 tok/s | 158.8 | 159.4 | 167.7 | 155.7 |
| the same, token-weighted | 160.4 tok/s | 150.0 | 150.5 | 157.4 | 147.0 |
| writing code behind 11.6k tokens of code | 194.1 tok/s | 195.9 | 188.3 | 190.4 | 192.3 |
| writing prose behind 11.6k tokens of a story | 106.9 tok/s | 110.2 | 110.0 | 105.0 | 108.1 |
| code at 38k | 197.2 tok/s | 193.6 | 199.5 | 193.2 | 190.1 |
| prose at 38k | 99.8 tok/s | 107.0 | 104.1 | 97.8 | 105.0 |
| code at 101.6k | 176.5 tok/s | 182.9 | 169.6 | 173.4 | 180.2 |
| prose at 101.6k | 95.4 tok/s | 98.4 | 96.8 | 93.4 | 96.6 |
| code at 38k, sampled | 175.2 tok/s | 176.7 | 167.0 | 171.7 | 173.5 |
| prose at 38k, sampled | 105.0 tok/s | 106.1 | 106.9 | 102.9 | 104.1 |
| code at 101.6k, sampled | 152.0 tok/s | 151.6 | 189.2 | 149.3 | 149.3 |
| prose at 101.6k, sampled | 93.7 tok/s | 100.3 | 98.5 | 91.8 | 98.5 |
| one reply about code at 11.6k (200 tokens) | 174.3 tok/s | 142.1 | 167.4 | 171.1 | 139.6 |
| one reply about code at 38k (256 tokens) | 135.4 tok/s | 130.1 | 125.8 | 132.9 | 127.8 |
| one reply about code at 101.6k (256 tokens) | 123.4 tok/s | 131.5 | 128.6 | 121.1 | 129.3 |
| read an 11.6k-token prompt | 5.67 s | 5.74 s | 5.73 s | 5.67 s | 5.75 s |
| read a 38k-token prompt | 20.3 s | 20.2 s | 20.3 s | 20.7 s | 20.7 s |
| read a 101.6k-token prompt from scratch | 63.7 s | 61.5 s | 61.9 s | 63.7 s | 61.6 s |
| first token, short prompt (the server's `prompt_ms`) | 59 ms | 59 ms | 59 ms | 60 ms | 60 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 168 ms | 170 ms | 172 ms | 168 ms | 171 ms |
| edit an earlier message in an 11.7k-token chat, prompt time | 74 ms | 68 ms | 76 ms | 69 ms | 78 ms |
| edit the end of a 9.1k-token system prompt, prompt time | 86 ms | 89 ms | 87 ms | 80 ms | 89 ms |
| VRAM, whole card, server idle | 21.1 GiB | 19.7 GiB | 20.0 GiB | 21.2 GiB | 19.8 GiB |
| 282 benchmark questions: right, total time | 243, 1,610.6 s | 243, 1,560.9 s | 243, 1,552.7 s | - | - |

Notes:
- **The follow-up turn** re-reads the previous reply because exact reuse is on; `MK_EXACT_REUSE=0` appends to it
  instead (~80 ms on 2026-10-14, but not bit-identical to a fresh request).
- **The edit rows** of q8_0 and preset F on Windows are one pass of the finished release
  ([passes](#how-the-run-was-measured)), those of preset D and of the Linux columns are from the build before its last
  changes. On preset F the edited message took 76 ms with that build and 68 with the finished one, in one session.
- **The 101.6k-token prompt from scratch** is read on a freshly started server of its own, on both engines. This
  engine's has side requests and parking off (`MK_SIDE_MAX=0 MK_PARK_MIB=0`): with them on, the client's cache-clearing
  request runs beside the cached conversation instead of evicting it, and the "from scratch" request would be served
  from the cache.
- **The presets' decode rows** are not like-for-like with q8_0's: their replies differ from the start, and with the
  replies the share of accepted drafts changes. The time per engine cycle compares the kernels directly:

  | | q8_0: tokens per cycle, ms per cycle | preset F | F, ms per cycle against q8_0 | preset D | D, ms per cycle against q8_0 |
  |---|---|---|---|---|---|
  | code at 11.6k | 4.59, 24.3 | 4.55, 24.1 | -1.0% | 4.27, 23.9 | -1.7% |
  | prose at 11.6k | 2.43, 22.8 | 2.49, 22.7 | -0.5% | 2.44, 22.3 | -2.1% |
  | code at 38k | 4.67, 25.0 | 4.58, 25.1 | +0.3% | 4.81, 25.4 | +1.4% |
  | prose at 38k | 2.35, 23.6 | 2.49, 23.3 | -1.3% | 2.43, 23.5 | -0.7% |
  | code at 101.6k | 4.82, 28.3 | 4.88, 27.6 | -2.4% | 4.39, 27.8 | -1.7% |
  | prose at 101.6k | 2.50, 26.4 | 2.53, 25.8 | -2.3% | 2.48, 25.6 | -2.7% |

  A cycle that accepts more drafts also verifies more rows, so its time moves a little with the text.
- **The questions:** q8_0 243 right (GSM8K 49 / 50, MMLU-Pro 62 / 70, ARC-C 47 / 50, MATH-500 28 / 40, with thinking on
  9 / 10, HumanEval 37 / 41, NIAH 9 / 9, LongBench v2 2 / 12), preset F 243 (GSM8K 49 / 50, MMLU-Pro 61 / 70, ARC-C 47 /
  50, MATH-500 29 / 40, with thinking on 9 / 10, HumanEval 37 / 41, NIAH 9 / 9, LongBench v2 2 / 12). This client gives
  LongBench v2 answers 128 tokens, which cut 8 of its 12 answers on 2026-10-14; the 262,144-token runs give them 1,024.
  They ran on a server of their own, started fresh.
- **Preset F set up for long work** (232,000 tokens of context, `MK_CK_EVERY=2048`, `MK_CK_SLOTS=12`,
  `MK_PARK_MIB=16384`, `MK_DRAFT_Q4=1`: denser and more checkpoints, more room for parked conversations, larger limits
  for images) decodes 178.0 tok/s on short prompts, and at 101.6k tokens 183.4 on code and 98.5 on prose, with 22.2 GiB
  of the card in use when idle.
- **Conditions:** as [above](#against-llamacpp-2026-12-28); the Linux columns at 9,851 MHz, where WSL2 holds the
  memory clock.

### Against v2026.12.25

The release before this one in the same session: its Windows package with the same launcher, clients, prompts and model
file. Its pass lay between the two of this release, whose figures are the mean of both, so a drift of the card over the
session does not look like a gain. Other replies than this release's, because the rounding changed, so the decode rows
also move with the drafts that hold; the second table has the time per cycle.

| | v2026.12.25, q8_0 | this release | | v2026.12.25, preset F | this release | |
|---|---|---|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 169.6 tok/s | 175.7 | +3.6% | 171.4 tok/s | 177.6 | +3.6% |
| the same, token-weighted | 143.5 tok/s | 151.2 | +5.4% | 150.3 tok/s | 152.0 | +1.2% |
| sampled decode, thinking on (8 runs), mean of request rates | 148.2 tok/s | 170.9 | +15.3% | 150.7 tok/s | 158.8 | +5.4% |
| the same, token-weighted | 133.9 tok/s | 160.4 | +19.8% | 142.9 tok/s | 150.0 | +5.0% |
| writing code behind 11.6k tokens of code | 188.9 tok/s | 194.1 | +2.7% | 185.9 tok/s | 195.9 | +5.4% |
| writing prose behind 11.6k tokens of a story | 105.0 tok/s | 106.9 | +1.8% | 102.0 tok/s | 110.2 | +8.0% |
| code at 38k | 173.5 tok/s | 197.2 | +13.7% | 179.3 tok/s | 193.6 | +8.0% |
| prose at 38k | 98.4 tok/s | 99.8 | +1.4% | 97.1 tok/s | 107.0 | +10.3% |
| code at 101.6k | 157.3 tok/s | 176.5 | +12.2% | 157.9 tok/s | 182.9 | +15.9% |
| prose at 101.6k | 88.9 tok/s | 95.4 | +7.4% | 86.2 tok/s | 98.4 | +14.2% |
| code at 38k, sampled | 130.0 tok/s | 175.2 | +34.8% | 143.8 tok/s | 176.7 | +22.9% |
| prose at 38k, sampled | 98.7 tok/s | 105.0 | +6.4% | 96.1 tok/s | 106.1 | +10.4% |
| code at 101.6k, sampled | 144.7 tok/s | 152.0 | +5.1% | 127.2 tok/s | 151.6 | +19.2% |
| prose at 101.6k, sampled | 84.4 tok/s | 93.7 | +10.9% | 87.0 tok/s | 100.3 | +15.3% |
| one reply about code at 11.6k (200 tokens) | 166.3 tok/s | 174.3 | +4.8% | 135.5 tok/s | 142.1 | +4.9% |
| one reply about code at 38k (256 tokens) | 123.7 tok/s | 135.4 | +9.5% | 125.0 tok/s | 130.1 | +4.1% |
| one reply about code at 101.6k (256 tokens) | 108.3 tok/s | 123.4 | +13.9% | 118.1 tok/s | 131.5 | +11.4% |
| read an 11.6k-token prompt | 5.77 s | 5.67 | -1.8% | 5.83 s | 5.74 | -1.4% |
| read a 38k-token prompt | 20.9 s | 20.3 | -2.8% | 21.2 s | 20.2 | -4.5% |
| first token, short prompt (the server's `prompt_ms`) | 59 ms | 59 | +0.3% | 59 ms | 59 | -0.1% |
| follow-up turn in an 11.8k-token chat, prompt time | 168 ms | 168 | +0.2% | 174 ms | 170 | -2.1% |
| edit an earlier message in an 11.7k-token chat, prompt time | 69 ms | 74 | +7.8% | 68 ms | 68 | -0.6% |
| edit the end of a 9.1k-token system prompt, prompt time | 82 ms | 86 | +3.7% | 91 ms | 89 | -2.4% |
| another question behind the same 101.6k tokens, prompt time (mean of 4) | 3,446 ms | 181 | -94.8% | 3,474 ms | 176 | -94.9% |
| VRAM, whole card, server idle | 21.4 GiB | 21.1 | | 20.0 GiB | 19.7 | |

For the rows in s and ms a minus is faster. This release's edit rows and its row for another question are one pass on
2026-12-29 ([passes](#how-the-run-was-measured)), so an edit row is a single request. A control of 20 rounds per build
in one session that day has the two releases level on q8_0: after an edited system prompt a median of 67.3 ms on
v2026.12.25 and 66.5 on this release, after an edited message 82.0 and 81.1. Milliseconds per cycle and tokens per
cycle, v2026.12.25 and this release:

| | q8_0: ms per cycle | | tokens per cycle | preset F: ms per cycle | | tokens per cycle |
|---|---|---|---|---|---|---|
| code at 11.6k | 25.58 -> 24.31 | -4.9% | 4.72 -> 4.59 | 25.41 -> 24.08 | -5.2% | 4.59 -> 4.55 |
| prose at 11.6k | 23.59 -> 22.82 | -3.3% | 2.47 -> 2.43 | 23.58 -> 22.71 | -3.7% | 2.40 -> 2.49 |
| code at 38k | 27.18 -> 25.01 | -8.0% | 4.48 -> 4.67 | 26.98 -> 25.08 | -7.0% | 4.63 -> 4.58 |
| prose at 38k | 25.10 -> 23.62 | -5.9% | 2.46 -> 2.35 | 25.03 -> 23.30 | -6.9% | 2.42 -> 2.49 |
| code at 101.6k | 31.89 -> 28.31 | -11.2% | 4.87 -> 4.82 | 32.19 -> 27.64 | -14.1% | 4.93 -> 4.88 |
| prose at 101.6k | 28.66 -> 26.36 | -8.0% | 2.54 -> 2.50 | 28.45 -> 25.76 | -9.4% | 2.44 -> 2.53 |

### How the run was measured

- **Passes:** in the 2026-12-27 tables this engine's q8_0 and preset F columns on Windows are the mean of two passes,
  one before and one behind v2026.12.25's. Every other column is one pass, and so are the 101.6k-token read from
  scratch, the VRAM and the 282 questions in all columns.
- **Two builds:** those passes ran the build before the release's last three changes, with the same GPU kernels: the
  order of two copies when a prompt goes back to a checkpoint, two more checkpoints near the end of a long first
  message, and the order in which several agents' prompts are read. The rows they move are one pass of the finished
  release on 2026-12-29: the edits, another question behind the same text, and the first token of four agents with ~23k
  tokens each, all natively on Windows. In that session every decode and prompt-reading row of preset F came within 0.8%
  of that build's.
- **Two nights:** llama.cpp's columns ran one night after this engine's, with the same client, prompts, model file,
  fans, power limit and memory clock. Preset F, run again between llama.cpp's passes, came within 0.5% of the first
  night in every decode and prompt-reading row, and within 1.9% in the first token, the follow-up and the edits.
- **Client:** [bench/suite](../bench/suite/README.md)'s `speed_client.py` against `/v1/chat/completions` without
  streaming: the requests of the 2026-10-12 / 13 llama.cpp sessions plus a clock warm-up. It reads the server's
  `timings` (prompt and decode time) and `usage` (cached tokens). One warm-up request, then ~3 s of decode, so the
  timed requests start at full clocks.
- **Short prompts:** four chat prompts (a Python prime check with doctests, how a hash map works, a 300-word story, a
  Flask-to-FastAPI migration plan): greedy without thinking, 512 tokens each; then sampled with thinking (temperature
  1.0, top_p 0.95, top_k 20) with seeds 11 and 22, up to 768 tokens each. First token: three one-word questions,
  `max_tokens` 1; the row is each server's own `timings.prompt_ms` (the client waits longer on both sides: HTTP, the
  chat template and tokenization come on top).
- **Long context:** an 11.6k-token excerpt of a 38k-token document with a summary request (greedy, thinking on, 200
  tokens) and a follow-up question; the whole 38k-token document, then a 101.6k-token one, each with a 256-token answer
  (greedy, no thinking). In the main pass the 101.6k prompt reuses the 38k one's prefix; the from-scratch row is the
  separate server described above. These are the "one reply about code" rows (the "code context" rows of the earlier
  runs).
- **The code line and the prose line** (the runs up to 2026-12-15 have no such rows): at 11.6k, 38k and 101.6k tokens,
  three coding tasks behind the same code (the replies are one code block each) and three writing tasks behind a story
  cut to the same number of tokens within 1% (the replies are continuous prose), 512 tokens each, greedy, and at 38k and
  101.6k also sampled (temperature 1.0, top_p 0.95, top_k 20, seed 11). Thinking is off, because thinking text is prose
  about the task whatever the task is; the rows with thinking are those of the short prompts. A row is the mean of its
  three requests' rates, and the tasks of a line share their context, so it is read once. On this engine the greedy code
  line runs about 1.8 to 2.0 times as fast as the prose line at the same depth, because 62% of the drafts hold in code
  and 37% in prose. The story, "A Tolerable Winter"
  ([bench/suite/prompts/a_tolerable_winter.txt](../bench/suite/prompts/a_tolerable_winter.txt)), was written for this
  benchmark, so the model cannot recite it: its drafts hold as often as on a public report from after the model's
  release ([bench/suite](../bench/suite/README.md#the-code-line-and-the-prose-line)). One writing task got new words
  before the run, for one reason: with the old ones this engine's greedy reply at 101.6k tokens ran into a loop (19.8%
  of its 8-token runs were repeats on q8_0, 19.4% on preset F, 0% in llama.cpp's reply), and a reply that repeats itself
  drafts too well. With the new words no reply of the prose line is above 2.2%, on any engine.
- **Edits:** a three-turn chat over 30k characters of the document, then turn 2's user message edited; a 9.1k-token
  system prompt, then its last word changed. The row is the prompt time of the edited request.
- **Questions:** 282 items, greedy, zero-shot, the same prompts for both engines, thinking off except for the 10
  MATH-500 items with thinking; scored offline. The llama.cpp answers come from the same client. MATH-500 answers
  without thinking are cut at 1,536 tokens, on every engine alike: 8 of llama.cpp's 40, 8 of q8_0's and 7 of preset F's
  on 2026-12-15. The default thinking cap can only meet the 10 items with thinking, at 7,168 of their 8,192 tokens;
  their longest reply that day had 5,357. A few questions more or less are no difference in quality: between llama.cpp's
  own runs at 0 and 4 drafts 6 answers turned right or wrong ([speculation](#speculation)), and on this model file
  b13360 got 242 right and b13759 245, v2026.12.25 245 on q8_0 and 246 on preset F, this release 243 on both: two or
  three questions are chance. MMLU-Pro answers get up to 4,096 tokens, as [bench/suite](../bench/suite/README.md) gives
  them; the runs before 2026-11-29 gave them 1,024, which cut 22 to 25 of the 70 replies on 2026-11-12 before they named
  a choice, so their MMLU-Pro and total rows do not compare with the 2026-11-29 ones.

### Changes since the 2026-10-20 run

Each change to the GPU code was measured against the build before it, the two builds alternating in one session, with
the CLI under Linux / WSL2 (UD-Q4_K_XL, q8_0 KV cache, 7 drafts unless noted). None of them changed the greedy token
ids or the accuracy report.

| change | effect | measured |
|---|---|---|
| preset F's own 5-bit prefill kernels (fad007f) | F's prompt time -3.4% at 101.6k, -1.5% at 38k (exact mode), its KL report byte-identical; the other caches' kernels unchanged | 2026-10-25 |
| parallel slots (`--agents`, f09ef59) | one conversation decodes 0.6% slower (UD-Q4_K_XL), 1.3% slower (Q4_K_M) | 2026-10-28 |
| compile trim (752368c): code no served setting reaches is not compiled; lm_head's penalties and output type are runtime switches | ms per cycle -0.28% on short prompts, unchanged at 38k and with 4 slots, ~+0.2% with a presence / frequency penalty (estimated); ptxas peak ~36 -> 20.2 GiB, build 28.5 -> 13 minutes | 2026-10-29 |
| the megakernel's stack frame 2,016 -> 816 bytes (df0d418) | 144 MiB less local memory reserved; speed unchanged at 38k | 2026-10-30 |
| local memory and spills, frame 816 -> 752 bytes (6f3b257) | ms per cycle -1.55% at 0 drafts, -0.91% at 38k, -1.19% at 101.6k; 4 slots +7.4% tok/s | 2026-10-30 |
| decode and prefill speedups from Nsight runs, frame 752 -> 704 bytes (03daaa9) | against v2026.11.01: +5.5% tok/s on short prompts, +5.7% at 40.5k, the same tokens | 2026-11-03 |
| attention kernels for prefill (`pk_attn9`) and for decode on low-bit K / V (3ed5ce5) | sustained, against fbb8efb: preset F's ms per cycle -11.2% at 258k with the default draft gates, -7.5% at 258k with 7 drafts, -4.1% at 101k; prefill against `MK_PFX=64` (pk_attn8, a former option: [CONFIGURATION.md](CONFIGURATION.md#former-environment-variables)): F -2.3 / -6.5 / -9.9% and D -2.8 / -6.5 / -10.3% at 40k / 101k / 258k, q8_0 -2.4 / -5.0% at 40k / 101k; the same tokens and saved states | 2026-11-05 |
| resid's K2 combine interleaved, the wv phase tops' dealing table, the projection wrappers' loop state rebuilt after each tile call, the D / F T = 8 attention schedule, lm_head<8>'s staged drafts, prefill attention (row sums, copies, exponentials) and two small prefill kernels, PTX-model fences (6f6a3de) | against 1ecb507, interleaved per-barrier minima: ms per cycle -1.43% at 7 drafts on short prompts, -1.14% at 101k (q8_0), -1.95% at 101k (D), -2.19% at 258k (F); sustained at 101k +1.0% tok/s; prefill attention -4.4%, 101k prompt time -1.2%; the same tokens, KL report and saved states | 2026-11-09 |
| v2026.12.05 (552a2d1): the serial sections the last block runs while the grid waits (lm_head's merge, the MTP control), the phase tops' prologues run ahead by the first blocks at a grid barrier, the Gated DeltaNet layers' loads; the prefill attention's exact forms (the 5- and 6-bit K bias folded into the high-bit spread, less state between key segments) | against v2026.11.30, the CLI, 512 greedy tokens: +1.7% tok/s on a short code prompt, +1.6% at 40k, the same number of cycles; prefill attention -4.8% (F) and -5.6% (D) at 250k, -0.9% (q8_0) at 100k, a 258k-token prompt on F read 2.6% faster; the same tokens, KL report and written rows | 2026-12-05 |

### Release run 2026-12-05

The release v2026.12.05 (552a2d1), its Linux package under WSL2, with the 2026-11-29 run's server settings, client and
order of steps, in one session; llama.cpp was not run, so there is no control row and about 1% of any one row can be
the session rather than the code. In brackets: the change against 2026-11-29 (for times, a minus is faster).

| | q8_0, 7 drafts | q8_0, no drafts | preset F, 7 drafts |
|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 171.2 tok/s (+2.6%) | 49.0 tok/s (+0.5%) | 163.8 tok/s (+1.6%) |
| sampled decode, thinking on (8 runs), mean of request rates | 149.8 tok/s (+1.8%) | 48.8 tok/s (+0.6%) | 151.2 tok/s (+2.4%) |
| decode at 11.6k code context (200 tokens) | 151.4 tok/s (+1.8%) | 48.1 tok/s (+1.2%) | 137.2 tok/s (+2.4%) |
| decode at 38k code context (256 tokens) | 128.9 tok/s (+0.8%) | 45.8 tok/s (+1.3%) | 114.2 tok/s (+2.2%) |
| decode at 101.6k code context (256 tokens) | 118.5 tok/s (+1.2%) | 41.1 tok/s (+1.1%) | 126.2 tok/s (+1.3%) |
| read an 11.6k-token prompt | 5.80 s (+0.5%) | 5.78 s (+0.2%) | 5.86 s (-0.3%) |
| read a 38k-token prompt | 22.1 s (+0.8%) | 22.1 s (+0.3%) | 22.5 s (-0.8%) |
| read a 101.6k-token prompt from scratch | 68.3 s (+1.4%) | - | 69.1 s (-1.2%) |
| first token, short prompt (the server's `prompt_ms`) | 60 ms (-0.7%) | 58 ms (-0.3%) | 61 ms (-1.6%) |
| follow-up turn in an 11.8k-token chat, prompt time | 169 ms (-0.1%) | 166 ms (-0.1%) | 175 ms (-1.2%) |
| edit an earlier message in an 11.7k-token chat, prompt time | 68 ms (-2.2%) | 65 ms (-0.4%) | 69 ms (-0.8%) |
| edit the end of a 9.1k-token system prompt, prompt time | 81 ms (-0.7%) | 78 ms (+0.1%) | 92 ms (-1.8%) |
| 282 benchmark questions: right, total time | 245, 1,690.8 s (-0.6%) | - | 245, 1,732.4 s (-1.1%) |

- **The same work as on 2026-11-29:** every request of the speed passes produced the same reply tokens and accepted the
  same drafts (the sampled ones with fixed seeds), and the 282 answers are byte-identical on q8_0 and on preset F, so
  each decode change is the engine's time per cycle.
- **Prompt reads:** q8_0's are 0.2% to 1.4% slower, which no change in this release explains (in alternating runs on
  the release day, q8_0's prompt reads at 38k and 101k were within 0.1% of the build before the prefill change): this
  session's conditions. Preset F's are 0.3% to 1.7% faster.
- **Preset F at 262,144 tokens:** the 260,896-token prompt in 269.5 s (274.2 s), decode 78.6 tok/s (-0.3%), the
  follow-up turn's prompt 1,015 ms (-1.7%), the needle tests 4 / 4 and LongBench v2 3 / 6 as before.
- **`--agents 4`** (Q4_K_M, sampled without seeds): per engine cycle, from the server's console, 30.91 ms against 30.99
  with four short requests at once and 36.22 against 36.22 ms with ~23k tokens of context each; the tok/s totals (426.8
  and 358.2, against 431.8 and 368.4) move with how many drafts the sampled replies accepted.
- **Conditions:** GPU 47-68 C, SM clock 1,935-2,025 MHz at the start and end of each speed pass (53-69 C and
  1,950-2,025 MHz on 2026-11-29); the desktop held 694 MiB of the card (760 MiB then), so the whole-card VRAM reads
  about 0.1 GiB lower: 21.24 GiB idle on q8_0, 19.90 on preset F.

### At a 250 W limit

Measured on 2026-11-06: the release v2026.11.05 (3ed5ce5) with the settings and client of
[that day's full run](#2026-11-06-3ed5ce5), one session, with the card's power limit set to 250 W
(`nvidia-smi -pl 250`, as Windows admin; this card allows 100 to 480 W, default 350 W). The 480 W column is a speed and
from-scratch pass at the end of the same session, with the question time from that day's full run. llama.cpp b12024
ran in the same session at 480 W only.

| | q8_0, 250 W | q8_0, 480 W | 250 W against 480 W | llama.cpp, 4 drafts, 480 W |
|---|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 130.3 tok/s | 165.7 | -21% | 84.8 |
| the same, token-weighted | 110.8 | 140.9 | -21% | 78.5 |
| sampled decode, thinking on (8 runs), mean of request rates | 113.7 tok/s | 146.4 | -22% | 71.4 |
| the same, token-weighted | 108.7 | 139.8 | -22% | 66.7 |
| decode at 11.6k code context (200 tokens) | 113.1 tok/s | 148.2 | -24% | 71.3 |
| decode at 38k code context (256 tokens) | 94.5 tok/s | 127.6 | -26% | 65.3 |
| decode at 101.6k code context (256 tokens) | 81.9 tok/s | 115.7 | -29% | 54.2 |
| read an 11.6k-token prompt | 9.04 s | 5.77 s | +57% | 7.99 s |
| read a 38k-token prompt | 33.8 s | 22.1 s | +52% | 27.9 s |
| read a 101.6k-token prompt from scratch | 105.8 s | 68.6 s | +54% | 96.6 s |
| first token, short prompt (the server's `prompt_ms`) | 77 ms | 61 ms | +25% | 142 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 233 ms | 170 ms | +37% | 279 ms |
| edit an earlier message in an 11.7k-token chat, prompt time | 85 ms | 70 ms | +21% | 340 ms |
| edit the end of a 9.1k-token system prompt, prompt time | 105 ms | 85 ms | +24% | 882 ms |
| VRAM, whole card, server idle | 21.1 GiB | 21.1 GiB | | 22.8 GiB |
| 282 benchmark questions: right, total time | 230, 2,237 s | 230, 1,563 s | +43% | 229, 2,554 s |

Power and energy (`nvidia-smi` once a second, whole card, the desktop's idle draw included; energy = mean power x time):

| | q8_0, 250 W | q8_0, 480 W | llama.cpp, 4 drafts, 480 W |
|---|---|---|---|
| short prompts, greedy and sampled: tokens | 7,724 | 7,724 | 7,231 |
| the same: mean power | 249.6 W | 476.7 W | 463.0 W |
| the same: mean SM clock | 816 MHz | 1,962 MHz | 1,889 MHz |
| the same: energy per token | 2.33 J | 3.47 J | 6.96 J |
| the 101.6k-token read: mean power | 249.4 W | 445.5 W | 446.0 W |
| the same: mean SM clock | 1,126 MHz | 1,764 MHz | 1,854 MHz |
| the same: rate | 960 tok/s | 1,481 tok/s | 1,052 tok/s |
| the same: energy per prompt token | 0.260 J | 0.301 J | 0.424 J |
| the 282 questions: mean power | 249.2 W | | 457.9 W |
| the same: energy | 557.5 kJ | | 1,169.4 kJ |
| the same: energy per reply token | 4.31 J | | 9.03 J |

- **Output:** all 282 answers at 250 W are byte-identical to the 480 W run's, and to the same engine's at no drafts.
- **The session did not drift:** the 480 W pass at its end matched that day's full run's q8_0 column within 0.5% on
  decode at short prompts and 38k (0.6% at 101.6k), and the 101.6k-token read took 68.6 against 68.5 s. llama.cpp at no
  drafts matched its column within 0.8%; at 4 drafts it read 1.4 to 3.3% slower than in that full run, with all 282
  answers byte-identical, so that full run's llama.cpp column is the safer comparison for decode.
- **Prompt reads are the one place llama.cpp at 480 W beats this engine at 250 W.** It also uses 1.6x the energy for it.
- **The limit held:** every sample in the capped passes read an enforced limit of 250 W; the highest power reading was
  256.1 W.
- **Clocks:** under load the memory clock stayed at 9,851 MHz, so the limit takes the SM clock: 58% lower on
  short-prompt decode for 21% less speed, 36% lower on the 101.6k-token read for 35% less.
- **Conditions:** fans at 98-99%; GPU 26-39 C through the capped passes, 34-70 C for llama.cpp; the desktop held about
  520 MiB of the card.

### At the full memory clock

For CUDA programs the driver holds an RTX 3090's memory one step below its full clock (power state P2 instead of P0:
9,851 instead of 10,101 MHz on this card). The numbers on this page from before 2026-12-27 were measured that way. On
native Windows a driver setting lifts it: "CUDA - Force P2 State" (0x50166C5E) set to off in the base profile, for
instance with NVIDIA Profile Inspector, for every CUDA program started afterwards. Under WSL2 the clock stayed at 9,851
MHz with it.

| greedy decode, native Windows, 2026-12-25 | 9,851 MHz | 10,101 MHz | |
|---|---|---|---|
| short prompt, q8_0, 4 drafts | 23.10 ms per cycle | 22.59 | -2.2% |
| the same, 7 drafts | 25.22 ms | 24.68 | -2.1% |

- **How:** two runs per cell, in the order full, lower, lower, full clock.
- **Output:** `scripts/exactness.py` passed 91 of 91 checks in 65 minutes at 10,101 MHz, with the greedy results of a
  run at the lower clock. Another card's memory may not take its full clock under this load: run the script on it.

## Parallel agents

`--agents N` serves up to four requests at once, each in a parallel slot of the engine with its own context; every slot
that is decoding runs in the same batched launch ([SERVER.md](SERVER.md#several-agents-at-once---agents)). Measured
with [bench/suite/parallel_client.py](../bench/suite/README.md) (the prompts, sampling, context text and measurements
of open-jet's `bench/parallel_bench.py`, and a prose version of its context test) on unsloth's plain
`Qwen3.8-27B-Q4_K_M.gguf`, in the full run's session on 2026-12-27 (v2026.12.29, `--agents 4 -d 7 --kv q8`, q8_0 KV cache,
exact mode; the slowest first token natively on Windows on 2026-12-29):

| test | native Windows | Linux (WSL2) |
|---|---|---|
| 4 agents, short coding prompts: total decode (better of 2 runs) | 517.1 tok/s | 513.2 tok/s |
| the same, the requests' tokens over the concurrent span | 493.0 tok/s | 487.9 tok/s |
| 4 agents, each with ~23k tokens of code as its context: total decode | 446.7 tok/s | 423.7 tok/s |
| the same, the requests' tokens over the concurrent span | 388.5 tok/s | 378.9 tok/s |
| the same: the slowest first token | 0.29 s | 0.38 s |
| 4 agents, each with ~23k tokens of prose, writing prose: total decode | 297.7 tok/s | 286.9 tok/s |
| the same, the requests' tokens over the concurrent span | 279.8 tok/s | 271.6 tok/s |
| a ~20k-token prompt sent while another request decodes: its first token | 12.9 s | 13.0 s |
| the other request meanwhile | 15.7 tok/s | 15.3 tok/s |
| 1 agent, short prompts (better of 2 runs) | 245.2 tok/s | 229.3 tok/s |
| 1 agent, ~23k-token context | 217.3 tok/s | 192.9 tok/s |
| 1 agent, the same with prose | 111.6 tok/s | 100.9 tok/s |
| VRAM, whole card, the highest reading before and after the requests | 23,467 MiB | 23,510 MiB |

- A total adds the requests' decode rates (up to 512 tokens each, temperature 0.6), open-jet's metric. A rate counts the
  tokens of a request's first chunk (up to 8 on this server, 1 on llama.cpp) but not their time, which is worth at most
  1.4%. The span rows divide the requests' tokens by the concurrent span (the first request's first content chunk to the
  last request's end), which also counts the time a request waits for the others to start or finish.
- The slowest first token is one round of four requests. Natively on Windows it is the finished release's, which reads
  the prompts that wait one after the other before the replies go on; the Linux column is from the build before that
  change ([passes](#how-the-run-was-measured)).
- One agent's short-prompt rate follows how many sampled drafts it accepts: twelve passes on 2026-10-30 (v2026.10.30)
  ran 167 to 204 tok/s (median 187) at the same 26.2 to 26.9 ms per engine cycle, with 4.4 to 5.5 tokens per cycle.
- The "other request" row counts that request's streamed chunks while the long prompt is read; it varies between
  sessions (10.8 to 14.5 tok/s from 2026-10-28 to 2026-12-15).
- Each slot's greedy reply is the one the request gets alone, also when its prompt arrives while others decode; seeded
  sampling beside other slots keeps its distribution, not its tokens
  ([SERVER.md](SERVER.md#several-agents-at-once---agents)).

### Against open-jet's server

Open-jet's `bench/parallel_bench.py` (unchanged) against this server and against open-jet's own server (f246ff0) running
the same engine library: Q4_K_M, `--agents 4 -d 7`, one session on an RTX 3090 with open-jet's server first and last,
2026-10-28. A total adds the four requests' decode rates (512 tokens each, temperature 0.6).

| | open-jet's server | this server | this server, `MK_EXACT=0` | open-jet's server again |
|---|---|---|---|---|
| 4 short requests at once, total tok/s (2 runs) | 288 / 350 | 328 / 354 | 341 / 357 | 291 / 344 |
| 4 requests with ~23k-token contexts, total tok/s | 286 | 305 | 302 | 304 |
| a 20k-token prompt sent while another request decodes: its first token after | 15.7 s | 15.8 s | 15.8 s | 15.7 s |
| the other request meanwhile | 11.5 tok/s | 12.9 tok/s | 12.8 tok/s | 10.6 tok/s |
| 1 short request alone, tok/s (2 runs) | 193 / 184 | 190 / 201 | 185 / 205 | 163 / 187 |
| 1 request with a ~23k-token context alone, tok/s | 161 | 203 | 158 | 173 |

The decoding is the engine's either way, so the totals differ by run-to-run noise (one request alone with a long
context varies most). Exact mode (`MK_EXACT=1`, the `--agents` default) costs nothing measurable here. Feeding a
waiting prompt whole instead (`MK_PF_MIX=0 MK_PF_CHUNK=0`; another session that day, open-jet's server 15.7 s and
11.5 / 10.7 tok/s there) got the 20k-token prompt's first token after 11.0 s, while the other request made 0.6 tok/s
meanwhile.

### Against llama.cpp's server

The same client against llama.cpp b13759's `llama-server --parallel 4` (the tuned command of
[bench/suite](../bench/suite/README.md#2-start-a-server) with `-np 4` and `-c 100000`: 25,000 positions per slot; 4 MTP
drafts, q8_0 KV cache) on 2026-12-29, one night after this server's run above, both natively on Windows,
unsloth's plain `Qwen3.8-27B-Q4_K_M.gguf`:

| | llama-server b13759 --parallel 4 | this server | this server against llama-server |
|---|---|---|---|
| 4 agents, short coding prompts: total decode (better of 2 runs) | 343.9 tok/s | 517.1 tok/s | 1.50x |
| the same, the requests' tokens over the concurrent span | 335.4 tok/s | 493.0 tok/s | 1.47x |
| 4 agents, each with ~23k tokens of code as its context: total decode | 226.3 tok/s | 446.7 tok/s | 1.97x |
| the same, the requests' tokens over the concurrent span | 218.2 tok/s | 388.5 tok/s | 1.78x |
| the same: the slowest first token | 0.67 s | 0.29 s |  |
| 4 agents, each with ~23k tokens of prose, writing prose: total decode | 143.7 tok/s | 297.7 tok/s | 2.07x |
| the same, the requests' tokens over the concurrent span | 139.3 tok/s | 279.8 tok/s | 2.01x |
| a ~20k-token prompt sent while another request decodes: its first token | 14.2 s | 12.9 s |  |
| the other request meanwhile | 2.1 tok/s | 15.7 tok/s |  |
| 1 agent, short prompts (better of 2 runs) | 117.4 tok/s | 245.2 tok/s | 2.1x |
| 1 agent, ~23k-token context | 107.5 tok/s | 217.3 tok/s | 2.0x |
| 1 agent, the same with prose | 59.4 tok/s | 111.6 tok/s | 1.9x |
| VRAM, whole card, the highest reading before and after the requests | 21,471 MiB | 23,467 MiB |  |

- A total adds the requests' decode rates (up to 512 tokens each, sampled at temperature 0.6, top_p 0.95, top_k 20).
  llama.cpp's per-request token counts come from its stream's `timings.predicted_n`, as for this server.
- The slowest first token is one round and moves from round to round: on 2026-12-28 b13360 gave its four answers with
  code as context after 0.32 s.
- **b12845 against b12024:** llama.cpp's sampled decode with MTP drafts, its slow path on b12024, is 2.3x as fast with 4
  requests at once and 1.8x alone. Its single-stream sampled decode moved less ([against
  llama.cpp](#2026-11-29-9205b9d): 73.2 -> 81.6 tok/s with thinking on), so on b12845 the 4-request gap was
  smaller than the single-stream one.
- **Context:** with `-np 4` and MTP drafting, b12024's llama-server did not load at `-c 120000` on this card (its MTP
  draft context's KV cache, 472 MiB, failed to allocate); b12845, b13360 and b13759 ran at the same `-c 100000`. The ctx
  test's prompts are 23,316 to 23,323 tokens, plus 512 generated.
- The previous runs of both servers: [2026-12-15](#2026-12-15-v20261214) and [2026-11-29](#2026-11-29-9205b9d).

## KV cache presets

`MK_KV` stores K and V below 8 bits, and `MK_KV_WIN=2048` keeps the most recent 2,561 to 3,200 positions in an 8-bit
ring next to the low-bit cache (the presets C, D, D', E and F and their syntax:
[CONFIGURATION.md](CONFIGURATION.md#kv-cache-presets)). While a whole sequence fits in the window, every attention read
comes from the 8-bit ring: the same K and V rows as with `--kv q8`, but D and F round the attention weights to 8 bits
and q8 to 16, so their outputs are close and not identical.

Accuracy of the reply path (the prompt read by prefill, the scored positions decoded, as a server does it) on UD-Q4_K_XL
v3.1, 2026-12-29, v2026.12.29 with exact reuse on, the mode the server runs in, against llama.cpp b13759 generating token
by token with its q8_0 cache. Top-token agreement / mean KL in nats, lower is better:

| text, tokens (scored positions) | q8_0 | D | F |
|---|---|---|---|
| code and docs, 13 x 2,048 (13,299 in all) | 99.19% / 0.00074 | 99.22% / 0.00076 | 99.22% / 0.00076 |
| War and Peace, 13 x 2,048 (13,299) | 98.25% / 0.00106 | 98.51% / 0.00105 | 98.51% / 0.00105 |
| code, 32,768 (4,095) | 99.34% / 0.00103 | 99.34% / 0.00104 | 99.44% / 0.00108 |
| War and Peace, 32,768 (4,095) | 98.95% / 0.00056 | 98.93% / 0.00060 | 98.80% / 0.00063 |
| code, 65,536 (4,095) | 99.78% / 0.00052 | 99.76% / 0.00057 | 99.68% / 0.00050 |
| War and Peace, 65,536 (4,095) | 98.41% / 0.00060 | 98.53% / 0.00064 | 98.36% / 0.00067 |
| code, 100,352 (4,095) | 99.54% / 0.00057 | 99.34% / 0.00061 | 99.44% / 0.00060 |
| War and Peace, 100,352 (4,095) | 98.80% / 0.00061 | 98.66% / 0.00062 | 98.56% / 0.00069 |
| the 160k row's scored tokens behind 96k (4,095) | 97.95% / 0.00063 | 98.39% / 0.00067 | 98.49% / 0.00069 |
| code, 163,840 (4,095) | 99.68% / 0.00088 | 99.63% / 0.00093 | 99.58% / 0.00102 |
| War and Peace, 163,840 (4,095) | 98.24% / 0.00082 | 98.34% / 0.00083 | 98.41% / 0.00085 |

- **The texts:** "code and docs" is the text of [reproducing](#reproducing), scored after 1,024 tokens of each piece;
  the longer code rows are the beginning of `pf101k.txt` and of a longer text of the same kind, the prose rows Project
  Gutenberg's War and Peace (`pg2600.txt`) from its first byte. Each long row is one sequence, scored on its last 4,096
  positions. Which of the two texts reads higher changes from length to length: compare within a row.
- **llama.cpp's own rounding is in these numbers too.** How far each cache is from the model itself, also at 232k and
  262k where llama.cpp's reference does not fit the card: [against the model itself](#against-the-model-itself).
- The numbers of 2026-10-12 to 2026-11-06, against b10246 and with a cell's date and commit each, are in this file's
  history at c194c49. They do not compare: another reference, another model file, another row format.
- The MTP layer's cache only feeds the drafts, so D and D' score the same.
- **Memory:** the KV cache at 120k / 262,144 context takes 3.25 / 6.97 GB with preset D and 2.99 / 6.39 GB with F
  (2026-10-25). Whole-card VRAM, speed and the 282 questions under each preset: the
  [full run](#full-run-2026-12-27).

### C, D and E side by side

C and E need a `-DMK_KV_OLD=1` build (built and tested on Linux; its compile needs about 28 GiB of RAM); the served one
has D and F ([presets](CONFIGURATION.md#kv-cache-presets)).

One session on 2026-10-13 (1ed60cd, 4 drafts, A-B-A against q8_0; KL against llama.cpp's reference, relative to
q8_0's own). Memory is compared at 120k, the launchers' default context: the third column is how much context fits in
the VRAM q8_0 uses at 120k, not how far a preset was tested.

| Preset | Frees at 120k | Context that fits in q8_0's 120k VRAM | KL: short / 32k / 64k | Decode, ms per cycle at 38k / 101.6k | Prefill speed at 38k / 101.6k |
|---|---|---|---|---|---|
| C | 691 MiB | 144k | same / +4% / +2% | +1.2% / +3.7% | -1.3% / -2.7% |
| D | 1,132 MiB | 165k | same / +1% / +5% | +2.9% / +5.0% | -3.3% / -6.7% |
| E | 1,381 MiB | 180k | +2% / +5% / +10% | +2.4% / +4.9% | -2.0% / -4.2% |

D' is D with the MTP layer's cache at 8 bits (~70 MB more; the drafts read q8_0 K / V): at 7 drafts it decoded 1.2% /
2.9% faster than D at 101.6k / 38k with the same output ids and 32k KL as D (2026-10-13, 9dede7f).

### Preset F

K at 5 bits, stored Hadamard-rotated, and V at 5 bits, with the 2,048 window (`MK_KV='K*=5r,V*=5' MK_KV_WIN=2048`). In
the rounding emulator, rotated 5-bit K under the window read at the fp16 cache's floor (+4% at 32k, -2% at 64k). With
the real kernels (2026-10-25, 7322fbd):

- **Short prompts** fit in the window, but F's rotated K changes the ring's rows too, so its short-set KL (0.00113) is
  not q8_0's; the difference is within the 0.00006 the set moves between builds.
- **The 282 questions:** 229 right against q8_0's and D's 230 (2026-10-25, the 2026-10-20 client and settings; the
  2026-10-30, 2026-11-03 and 2026-11-06 runs gave the same 229, set for set). The answers match per set except three
  items: one more MATH-500 problem right, one MMLU-Pro answer cut by its 1,024-token cap before it named a choice, and
  one HumanEval task wrong. F's answers match D's word for word on 167 of the 282 (all of ARC-C and the needles, 36 of
  41 HumanEval tasks): with rotated K even a short prompt's rows differ from q8_0's, so longer answers take other words
  on the way.
- **A larger window did not help:** at 32k, F read 0.00242 / 0.00239 / 0.00245 / 0.00240 with `MK_KV_WIN` 2048 / 2688
  / 3328 / 4608 (rings of 114 / 137 / 159 / 204 MiB), all within the set's noise. Its excess over q8_0 sits in the
  older 5-bit rows.
- **Prompt speed:** F reads prompts as fast as D: a 101.6k-token prompt in 76.97 s against D's 77.40 s (2026-10-25,
  fad007f, one session).

### The full context

The model's full 262,144-token context with presets D and F, under WSL2 and natively on Windows (where the desktop
shares the card):

| | D, WSL2 (2026-10-20, 7322fbd) | F, WSL2 (2026-12-27, v2026.12.29) | F, native Windows (2026-12-27, v2026.12.29) | D, native Windows, 512-token chunk (2026-10-24) |
|---|---|---|---|---|
| read a 260,896-token prompt from scratch | 326 s | 213.1 s | 212.7 s | 366 s |
| decode at that depth | 66 tok/s | 82.3 tok/s | 83.5 tok/s | 64.3 tok/s |
| follow-up turn, prompt time | 1.28 s | 0.75 s | 0.75 s | 1.6 s |
| VRAM, whole card | 24,080 MiB after the prompt | 23,500 MiB after the prompt | 23,457 MiB after the prompt | peak 23,771 of 24,576 MiB |
| needle in a haystack (4 needles, asks one), at 190k and at the longest length that fits | 4 / 4 | 4 / 4 | 1 / 1 (asked once) | found at 190k |
| LongBench v2 at that length (6 questions, 1,024 answer tokens) | 4 / 6 | 3 / 6 | 1 / 1 (asked once) | |

- **Natively on Windows** preset D did not stay resident with the defaults of 2026-10-24 (a 1,024-token prefill chunk
  and the draft head's Q4_K copy, both in VRAM), and the engine paged: a 442-token reply decoded at 16 tok/s against
  82.5 under WSL2 (the same tokens and drafts). A 512-token chunk with the draft head on lm_head (0.17 GB less, the same
  output) kept it resident: the same reply at 81.6 tok/s, and the last column. Today the chunk takes no VRAM with exact
  reuse and the draft head's copy is not loaded; D has not been timed at this length since. Preset F stays resident, so
  the launchers use F at long context (above 176k, where q8_0 stops fitting) unless `MK_KV` is set.
- **Earlier runs of preset F** under WSL2: 274.2 s and 78.8 tok/s (2026-11-29), 269.5 s and 78.6 (2026-12-05), 262.2 s
  and 80.2 (2026-12-15, with the 1,280-token prefill chunk).
- **LongBench:** the item F missed in those runs was still reasoning toward the right choice when it reached the
  1,024-token answer cap; D answered it in 658 tokens.

### Without the ring

The presets' formats with no 8-bit ring (`MK_KV` without `MK_KV_WIN`) on the real kernels: the v2026.10.25 Linux
package, against llama.cpp b10246's q8_0 cache on the older model file, the last 4,096 positions of each text scored,
2026-11-02 (a `-DMK_KV_OLD=1` build has these widths today). Mean KL in nats, lower is better, with the excess over
q8_0's in the same row:

| set | q8_0 | `K*=6,V*=5`, no ring | `K*=5r,V*=5`, no ring | `K*=4,V*=4`, no ring |
|---|---|---|---|---|
| ~32k, code | 0.00219 | 0.00258 (+18%) | 0.00302 (+38%) | 0.00525 (2.4x) |
| 64k, code | 0.00163 | 0.00183 (+12%) | 0.00197 (+21%) | 0.00334 (2.0x) |
| 100k, code | 0.00217 | 0.00254 (+17%) | 0.00281 (+29%) | 0.00469 (2.2x) |
| 100k, War and Peace | 0.00311 | 0.00342 (+10%) | 0.00376 (+21%) | 0.00602 (1.9x) |
| 160k, War and Peace | 0.00467 | 0.00496 (+6%) | 0.00515 (+10%) | 0.00740 (1.6x) |

- With the 2,048 ring the same formats read q8_0's numbers from 64k out on that build (at 100k 0.00226 for D and 0.00218
  for F): the ring is what makes 5-bit K usable.

### The window size and rotation

Why the presets use a 2,048-position window and, except for F's K, unrotated rows. All rows below come from the
rounding emulator (2026-10-12 / 13), which stores the cache in each format and is scored like the real kernels; it
keeps exactly W recent positions at 8 bits, where the kernels round the window up to 640-position steps
([CONFIGURATION.md](CONFIGURATION.md#choosing-the-window-and-rotation)). KL is relative to q8_0's on the same build
(0.00113 on the short prompts, 0.00219 at 32k); the fp16 cache reads +0% / +3%, and the 32k set's noise is about 4%
either way. The low-bit loss of K and V sits almost entirely in the most recent ~0.5-2k positions.

The window. The short prompts are ~1k-token sequences, so any window of 1k or more holds all of them, and only the 32k
set can tell 1k from 2k:

| low-bit sides | short prompts: no window / 512 | 32k: no window / 512 / 1,024 / 2,048 |
|---|---|---|
| V at 5 bits, rotated | +27% / +6% | +16% / +5.5% / +4.6% / 0% |
| K at 6 bits, rotated | +12% / +2.7% | +4% / +7% / - / +3% |
| K at 6 and V at 5 bits, rotated | +42% / - | - / - / +6% / +2.7% |
| K at 6 and V at 5 bits (preset D) | - / - | - / - / - / +1.4% |

Attention sinks instead of a window (the first 4 positions kept at 8 bits) did nothing: K at 6 bits, rotated, read +11%
on the short prompts against +12% without.

Rotation helps without a window (on the short prompts, K at 6 bits read +23% plain and +12% rotated, V at 5 bits +40%
and +27%), but not under it: with the 2,048 window, K at 6 and V at 5 bits read +1.4% plain and +2.7% rotated at 32k,
the same within the set's noise, so preset D drops the rotation (no rotation of the queries, no rotating back of the
attention output). Other formats tried in the emulator (3-bit, codebooks, per-row scales, random signs, angle coding)
scored worse than the plain per-32-value grid.

## Q4_K_M and upstream's scripts

unsloth's plain `Qwen3.8-27B-Q4_K_M.gguf` (no longer in its repository, where `UD-Q4_K_M` is the file of that size) runs
on the same engine. Its last full run was on 2026-10-14 (b3be928), in one
session with UD-Q4_K_XL (q8_0 KV, 7 drafts, 120k context, WSL2):

| | UD-Q4_K_XL | Q4_K_M |
|---|---|---|
| greedy decode, short prompts | 144.7 tok/s | 148.1 tok/s |
| decode at 11.6k / 38k / 101.6k code context | 128.6 / 109.9 / 102.0 | 145.7 / 109.4 / 106.0 |
| read a 101.6k-token prompt from scratch | 79.0 s | 77.6 s |
| VRAM, whole card | 21.1 GB | 20.7 GB |
| 282 questions right | 230 | 231 |

The two files disagreed on 15 of the 282 answers and had the same perplexity. Accuracy against llama.cpp on Q4_K_M:
98.887% / 0.00127 (a wide-verify build with up to 4 drafts, 2026-10-13; llama.cpp batched on that file: 98.489% /
0.00184).

Upstream open-jet's own benchmark scripts at its master 72ba4a7 (`bench/code_bench.py`, `bench/think_bench.py`: their
megakernel halves, best of 2, greedy code runs, the thinking runs at temperature 1.0 with seeds 1000 / 1001), on
Q4_K_M, in one session on 2026-10-25 (WSL2): upstream's engine (`make qwen38_mk` with its default flags, 4 drafts, the
CLI's default KV cache) between two passes of this engine (7322fbd, the release's GPU code, q8_0 cache). The table gives
the lower of this engine's two passes, which agreed within 0.7%:

| test | open-jet 72ba4a7, 4 drafts | this engine, 4 drafts | this engine, 7 drafts |
|---|---|---|---|
| writing code (no context) | 132.6 tok/s | 163.8 tok/s | 184.9 tok/s |
| 30k tokens of code in context | 86.9 | 118.1 | 126.9 |
| short prompts (mean of 4) | 117.1 | 140.2 | 157.2 |
| reasoning mode (4 prompts x 2 seeds, 1,024 tokens) | 102.5 | 119.4 | 130.1 |
| prefill, 29.6k-token prompt | 1,528 tok/s | 1,878 tok/s | 1,877 tok/s |

Draft acceptance in reasoning mode: open-jet 55.6%, this engine 61.1% with 4 drafts and 51.8% with 7. Open-jet's later
versions run this engine, so the comparison is with 72ba4a7's own engine.
`code_bench.py` takes its context prompt from the checkout's own `qwen38_mk.cu`, `prefill.cuh` and `prefill_gemm.cuh`,
whose text differs between commits, so a run of the script on a later checkout is not comparable with these rows
either.

## Exactness

### Speculation

- **Greedy output does not depend on the draft depth.** The attention's split-K partition depends only on the context
  length, and the verify GEMMs compute every row the same way whatever the number of rows, so the same prompt gives the
  same token ids at 0, 4 and 7 drafts. Every release is checked this way (v2026.10.30: the Windows build's ids at 0 and
  7 drafts equal the Linux build's at 7). On v2026.11.05 (2026-11-06):
  - the 282 questions at no drafts against 7 drafts: 0 answers differ, 129,511 tokens on both sides, 41 answers past
    1,000 tokens (not in the gate: about an hour);
  - about 2,000 tokens of greedy output (1,874 to 2,048) at no drafts against 7, on q8_0 and on presets D and F past
    their window: identical (`scripts/exactness.py`, the long check);
  - the same essay under five draft policies, from no gates to tight gates: identical to no drafts (the policy check of
    that release; the script's has fifteen: [BUILDING.md](BUILDING.md#checking-a-build)).
- **llama.cpp's greedy output depends on drafting.** Its greedy answers to the 282 questions (b12024, 2026-11-06) differ
  from its own at no drafts on 113 at 4 drafts and 113 at 7; 72 of the 113 at 4 drafts are under 1,000 tokens. It
  repeats itself: a fresh no-draft server gave the first 120 questions' answers back byte for byte, the 73 of them that
  differ from 4 drafts included, and two sessions of 4 drafts agree on all 282. Quality doesn't visibly move: 231 right
  at no drafts, 229 at 4 and at 7, and 6 of the 113 at 4 drafts flipped right or wrong (4 for no drafts, 2 for 4
  drafts). With no drafts every token goes through the single-token kernels and with drafts most go through the batched
  ones (its code picks kernels by batch size), the likely reason the split is so much wider than between two draft
  counts. Between those, its answers at 4 and at 7 MTP drafts (b12024, 2026-10-31) differ on 9: none of the 236 answers
  under 1,000 tokens, 9 of the 46 longer ones. On MMLU-Pro (3) and MATH-500 (3) the first difference is 1,936 to 4,550
  characters in; on MATH-500 with thinking on (3) the reasoning itself went another way (2,228 against 4,795 tokens on
  one). Asked again twice at 4 drafts on a fresh server, the 9 got the same answer both times (reasoning text included),
  and on 8 of them the first run's: those 8 differences come from the draft depth. The ninth's first answer came after
  the other questions on the same server and is not reproduced without them (3,692 against 4,405 tokens). The speed
  run's short story shows it too: 460 tokens without drafts, 510 at 4 and at 7 (2026-10-31). A preregistered study of
  llama.cpp's MTP on one RTX 3090 (Hsiu-Chi Tsai, 2026-08-29,
  [repository](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090),
  [archive](https://doi.org/10.5281/zenodo.22149941)) found its output the same from pass to pass but different from
  decoding without drafts in 23 to 25 of 25 prompts by 1,600 tokens.
- **Sampling keeps the distribution of sampling without drafts**, by two rules ([ENGINE.md](ENGINE.md#correctness)):
  - One conversation verifies the drafts of a cycle as one block (the default, policy `blk=1`).
    `tests/test_spec_block.py` runs the kernel's own code in a small model whose law is known, in every run of the CPU
    tests: it is exact, and far off when the random numbers leave out the cycle's position. On the GPU
    `scripts/capi_checks.py` (case `block_rule`, in the gate) compares every cycle of real replies with a second copy of
    the rule, at several temperatures, top_p, min_p and penalties; `scripts/spec_cycles.py` does the same for replies of
    your choice.
  - Parallel slots, and one conversation with `blk=0`, take the drafts one by one: a draft drawn from the MTP's own
    sampling distribution q' is accepted with probability min(1, p / q'), a rejected position is resampled from max(0, p -
    q'). Checked with chi-square and PIT tests; the counter-based random numbers, keyed by seed and position, with a
    CPU replica of the loop (396k re-drafted positions) and a PIT test on 13,401 re-drafted rows of the engine at 7
    drafts (KS p = 0.70; 2026-10-17). These are one-off runs, not part of the gate: the replica is
    `tests/spec_rng_sim.py` (needs scipy; pytest does not collect it), and the PIT test's script is not in the
    repository.

  Policy settings that would bias sampled output are restricted ([ENGINE.md](ENGINE.md#correctness)). The gate's sampled
  runs check that a seeded run is reproducible and that the cache does not change it, not the distribution.
- **The MTP layer only drafts.** A model file without one runs at depth 0, and its greedy output equals the drafted
  engine's bit for bit (UD-Q4_K_XL, 2026-10-17).

### Exact reuse

With `--exact-reuse` (`MK_EXACT=1`; the launchers set it), a reused request is answered bit for bit like the same
request sent fresh. The test is a state digest after the prompt (every K / V row, every row of the 8-bit window ring,
the DeltaNet and convolution state), compared with a fresh prefill of the whole prompt.

| case | result | date |
|---|---|---|
| follow-up turns, edits, abandoned replies, 38k context, q8_0 and preset D', several chunk sizes | digest bitwise equal to fresh | 2026-10-14 |
| sampled follow-up / edit / restored park with a fixed seed (the draft vocabulary rebuilt as a fresh prefill builds it) | 9 / 9 equal to fresh (without the rebuild, 5 of 9 differ) | 2026-10-20 |
| a side request beside a cached conversation, a park and restore | digest after the side request / restore bitwise equal to before; the next replies equal to the conversation alone on a fresh server, greedy and sampled (8 / 8) | 2026-10-19 |
| a new session resumed at a pinned checkpoint (live, parked, after a side request, after the conversation grew to 63k) | replies equal to the same request on a fresh server, q8_0 and preset D, greedy and sampled | 2026-10-21 |
| a resume after decoding, a branch and back, a park and restore, a side request, ~11.8k tokens, q8_0, D and F (`scripts/capi_checks.py`) | state bitwise equal to a fresh prefill, and the next 64 greedy ids equal; 50 checks | 2026-11-06 |
| a follow-up, an edit, a sampled follow-up, three parked conversations, a side request and new sessions at a pinned checkpoint, q8_0, D and F (`scripts/exactness.py`) | replies equal to a fresh server's | 2026-11-06 |
| the same turns at ~99.5k with the launchers' settings (120k, a 1,024-token chunk) plus an edit inside the prompt, q8_0, D and F; a follow-up at ~255k on F at 262,144 | replies equal to a fresh server's | 2026-11-06 |
| 20 two-turn conversations, greedy, 2,048 tokens: the second turn after the first, against the same request on a fresh server | 0 of 20 differ | 2026-11-06 |

What it costs (2026-10-14): a follow-up turn re-reads the previous reply (11.6k-token chat, 7 drafts: 167 instead of
78 ms; with a thinking reply kept in the history: 469 instead of 86 ms). Edits cost the same either way. A fresh
98k-token prompt took 1.3% longer, and restoring a checkpoint and reading 32 / 128 / 512 tokens after it took 2.6% and
1.6% less and 0.7% more time (A-B-A, q8_0). The accuracy report is the same within noise: 98.662% / 0.00118 on the
short set and 99.121% / 0.00231 at 32k with exact reuse, 98.654% / 0.00116 and 99.023% / 0.00232 without. The tables in
[KV cache presets](#kv-cache-presets), [against llama.cpp](#against-llamacpp) and [against the model
itself](#against-the-model-itself) are scored with it (`MK_EXACT=1`), as the launchers' server runs; the one in
[against the engine's own exact path](#against-the-engines-own-exact-path) without it, the CLI's default.

The same 20 conversations on llama.cpp b12024 at 4 drafts (`cache_prompt` on, its default): 20 of 20 differ from a fresh
server, the first difference a median of about 355 characters in (4 to 1,671). They repeat: on another fresh server,
five of them gave the same warm answers and the same cold ones. With `cache_prompt` false on a running server, 3 of 20
still differ from a fresh server. Its [server
docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) say the option can change results.

### fp16 range in the prefill GEMMs

The prefill GEMMs add two 64-wide k stages (128 products) in fp16 before the fp32 accumulators, and store their inputs
as fp16 clamped to +-65504. A debug build with `MK_PF_INFCHK=1` (compiled out of the served build) counts,
per layer and GEMM, the fp16 partial sums that are inf / NaN, the non-finite outputs, and the inputs the clamp
saturates or turns from NaN into -65504, and the DeltaNet scan's fp16 MMA operands (S, K S, U, U d) past 65504, which
are not clamped. The runs below (73fd978) have the GEMM counters only.

| prompt | result | date |
|---|---|---|
| a 38,048- and a 101,583-token prompt, `-d 7`, q8_0 KV | every counter 0, in every layer | 2026-10-17 |
| positive control: an 81-token prompt with a NaN image row | every counter fires; the engine stops with "no finite logit" | 2026-10-17 |

### Against llama.cpp

The engine is not bit-identical to llama.cpp: the arithmetic is ordered and rounded differently, so where two tokens are
close the other one can win. It is scored against llama.cpp's own next-token distributions: llama.cpp b13759 generating
token by token with its q8_0 KV cache, on 13 sequences of open-jet's code and docs of 2026-10-11 (13,299 positions
scored after a 1,024-token prompt each; [the text](#reproducing)), with the 256 most likely tokens stored per position
(`tools/llama_ref`, `--kld`). UD-Q4_K_XL v3.1, 2026-12-29, v2026.12.29 with exact reuse on, the mode the server runs in:

| against llama.cpp generating token by token | top token agrees | KL divergence (mean, nats) | perplexity |
|---|---|---|---|
| llama.cpp, batched instead (512 tokens) | 99.368% | 0.00037 | 2.8062 |
| llama.cpp, five tokens at a time, as with 4 drafts | 99.316% | 0.00036 | 2.8070 |
| this engine, prefill then decode kernels (`mixed`, what a reply runs), q8_0 KV | 99.188% | 0.00074 | 2.8074 |
| this engine, prefill kernels only (what a prompt runs), q8_0 KV | 99.263% | 0.00070 | 2.8080 |

From 2026-10-15 through v2026.12.25 this report was byte-identical (98.737% / 0.00119 on `mixed`, against b10246 on the
older model file). The row format, the output layer's second digit and the exact loud channel changed the rounding, and
with it the report. Longer texts: [KV cache presets](#kv-cache-presets).

### Against the model itself

llama.cpp's distributions are rounded too: it rounds the activations of its matrix products to 8 bits, as this engine's
decode does. An engine that gets closer to exact arithmetic can therefore move away from it. This table has a reference
that rounds neither activations nor a cache: the model's Transformers implementation in fp32, without a KV cache, on the
weights of the same GGUF. Mean KL from it in nats on 2026-12-29, lower is better (v2026.12.29 with exact reuse on, the
mode the server runs in; llama.cpp b13759 with the same 8-bit cache, q8_0; `-` was not measured, or does not fit the
card):

| text, tokens (scored positions) | prompt path, q8_0 | prompt path, F | reply path, q8_0 | reply, D | reply, F | llama.cpp token by token | llama.cpp in batches of 512 |
|---|---|---|---|---|---|---|---|
| replies the engine wrote, behind up to 38k tokens | 0.000036 | 0.000098 | 0.000167 | 0.000207 | 0.000213 | 0.000347 | 0.000351 |
| code and docs, 13 x 2,048 (13,299 in all) | 0.000060 | 0.000076 | 0.000294 | 0.000319 | 0.000319 | 0.000659 | 0.000642 |
| War and Peace, 13 x 2,048 (13,299) | 0.000039 | 0.000044 | 0.000498 | 0.000457 | 0.000457 | 0.000774 | 0.000771 |
| code, 32,768 (4,095) | 0.000087 | 0.000242 | 0.000517 | 0.000514 | 0.000516 | 0.000797 | 0.001155 |
| War and Peace, 32,768 (4,095) | 0.000031 | 0.000110 | 0.000243 | 0.000280 | 0.000316 | 0.000460 | - |
| code, 65,536 (4,095) | 0.000044 | 0.000106 | 0.000217 | 0.000243 | 0.000260 | 0.000439 | - |
| War and Peace, 65,536 (4,095) | 0.000028 | 0.000096 | 0.000237 | 0.000261 | 0.000294 | 0.000512 | - |
| code, 100,352 (4,095) | 0.000057 | 0.000148 | 0.000331 | 0.000377 | 0.000403 | 0.000620 | 0.000874 |
| War and Peace, 100,352 (4,095) | 0.000031 | 0.000092 | 0.000224 | 0.000232 | 0.000299 | 0.000521 | - |
| code, 163,840 (4,095) | 0.000055 | 0.000204 | 0.000200 | 0.000234 | 0.000308 | 0.000851 | - |
| War and Peace, 163,840 (4,095) | 0.000028 | 0.000086 | 0.000218 | 0.000234 | 0.000262 | 0.000712 | 0.003352 |
| code, 231,936 (4,095) | - | 0.000309 | - | 0.000326 | 0.000518 | - | 0.002347 |
| War and Peace, 231,936 (4,095) | - | 0.000054 | - | 0.000190 | 0.000208 | - | 0.003792 |
| code, 262,080 (4,095) | - | 0.000211 | - | 0.000285 | 0.000370 | - | 0.003311 |
| War and Peace, 262,080 (4,095) | - | 0.000068 | - | 0.000204 | 0.000235 | - | 0.005078 |

- **Prompt path and reply path:** a prompt is read by the prefill kernels, whose activations stay in fp16; a reply is
  decoded with 8-bit activations. So the reply path is the larger number, and it is the one that writes your tokens.
- **llama.cpp's columns:** token by token is how it decodes a reply without drafts, and those rows already contain a
  prompt read in batches. The batch column is the distribution at the prompt's own positions, which a reply does not
  sample from. It grows with depth through a known rounding of llama.cpp's CUDA flash attention, a sum kept in fp16
  ([#35562](https://github.com/ggml-org/llama.cpp/issues/35562)): with that sum in fp32, b13360's 163,840-token prose
  row falls from 0.003291 to 0.000396. At 231,936 tokens and above a part of llama.cpp's weights was in host memory,
  which on b13360 gave the same rows as without at 100,352 tokens.
- **Closer in every row, on the mean:** the reply path is nearer to the model than llama.cpp token by token with the
  same 8-bit cache, on q8_0, D and F. In two places that is less than it looks. For D behind 32,768 tokens of code the
  difference is within chance (95% interval -0.000016 to 0.000504), and behind 100,352 tokens of code D and F are nearer
  on average only: position by position llama.cpp's is the farther one on 52% (D) and 54% (F) of them.
- **Row by row on the replies, with the same 8-bit cache:** llama.cpp's typical row is 1.83 times as far from the model
  as this engine's on q8_0 (95% interval 1.71 to 1.95), 1.56 times as on preset D (1.47 to 1.65) and 1.49 times as on F
  (1.41 to 1.57). 1 would be equally far.
- With 4 drafts llama.cpp verifies five tokens at a time (q8_0 cache). On the replies that path is 0.000348 nats from
  the model, and this engine's 0.000167.
- **The scale:** a few undecided tokens make up most of each mean, so small differences between two cells say little.

Without a cache type of its own llama.cpp keeps an fp16 cache. At the 120k tokens of context measured here it does not
fit beside this model file on 24 GB; on shorter contexts it reads, token by token (this table's two llama.cpp rows are
b13360's):

| | all replies | of them on short prompts | behind 4k to 38k tokens | code and docs, 13 x 2,048 | War and Peace, 13 x 2,048 |
|---|---|---|---|---|---|
| llama.cpp with its default fp16 cache (fits up to about 80k to 95k tokens here) | 0.000331 | 0.000262 | 0.000430 | 0.000616 | 0.000798 |
| llama.cpp with the q8_0 cache | 0.000348 | 0.000277 | 0.000449 | 0.000672 | 0.000790 |
| this engine, reply path, q8_0 | 0.000167 | 0.000158 | 0.000180 | 0.000294 | 0.000498 |

### Against the engine's own exact path

The engine has a path that is close to exact by itself: the batched prefill, which keeps the activations in fp16, on the
fp16 cache. `scripts/kl_exact.py` takes it as the reference and scores the other paths on replies: the engine writes a
sampled reply (temperature 1.0, top_p 0.95, top_k 20) to ten prompts of this repository, six short ones and four
questions behind 4k to 38k tokens of code, and only the replies' tokens count. It scores without exact reuse, the CLI's
default, so its figures are not those of the tables above. It needs no other software and about 5 minutes, so it is the
check to run on a change of your own. On v2026.12.25 and v2026.12.29, 2026-12-27, the same replies for both, written once
with their reference by a development build of this version (2,197 tokens on the short prompts, 1,536 behind the long
ones):

| path | what the number is | short prompts: v2026.12.25 | v2026.12.29 | behind 4k to 38k tokens: v2026.12.25 | v2026.12.29 |
|---|---|---|---|---|---|
| `decode:q8` | what decoding a reply costs: its 8-bit activations | 0.000239 | 0.000162 (0.000132 to 0.000197) | 0.000258 | 0.000168 (0.000110 to 0.000247) |
| `decode:D` | the same on the preset's cache, so the difference to `decode:q8` is the price of its low-bit rows | 0.000239 | 0.000183 (0.000144 to 0.000230) | 0.000354 | 0.000262 (0.000189 to 0.000347) |
| `decode:F` | as `decode:D` | 0.000250 | 0.000183 (0.000144 to 0.000230) | 0.000408 | 0.000266 (0.000208 to 0.000331) |
| `prefill:q8` | the 8-bit rows alone, as a prompt reads them | - | 0.000017 | - | 0.000062 |
| `prefill:D` | the preset's rows alone | - | 0.000021 | - | 0.000160 |
| `prefill:F` | as `prefill:D` | - | 0.000021 | - | 0.000177 |

- **Mean KL in nats, lower is better,** with a 95% interval from blocks of 32 rows. One undecided token can carry a
  tenth of a nat, so the intervals say more than the means.
- **The reference itself** is 0.000008 nats from the Transformers model on these replies.
- **Compare builds against this reference, never with each other:** two paths can be equally far from exact arithmetic
  and still differ from one another. `--ref` scores another build on the same replies against the same reference and
  gives the difference row by row, which resolves about 0.00001 nats between two close builds.
- **The other two yardsticks stay:** they are the only ones that would show an error both of the engine's paths share.

### Windows and Linux

The Windows build (MSVC + nvcc) against the Linux build (g++ + nvcc) of the same source (fdad907), on the same model
file, 2026-10-16:

| check | Windows vs Linux |
|---|---|
| greedy token ids, 7 and 0 drafts | identical |
| `--kld` report against llama.cpp (13,299 positions) | identical |
| server replies: text, thinking, an image, an image follow-up turn | identical |
| ptxas registers and spills, every function | identical |
| decode (38k context, chat prompts) and prefill (38k tokens) | within 1.5% |
| image encode, 196 / 300 / 1,024 tokens | 0.59 / 0.81 / 3.56 s vs 0.50 / 0.80 / 3.95 s |

Releases are checked natively too: v2026.10.30 the same way, with the side-request and parked-conversation scenarios
under q8_0 and preset D and the title scenario under preset D (all identical to the Linux build); v2026.12.05 by its
greedy ids at 7 and 0 drafts and its `--kld` report (identical) and a server reply; v2026.12.14 by the whole
`scripts/exactness.py` (78 of 78 checks, its 140 results identical to the Linux build's); v2026.12.29 by the whole script
on Windows (94 of 94 checks) and a shorter comparison with the Linux build (56 of 56 results identical: greedy token ids
and state digests at 0, 4 and 7 drafts, without the draft layer, at five prefill chunk sizes and past the presets'
window). The machine code of v2026.12.05's two builds, compared function by function (`scripts/cubin_cmp.py`), is
byte-identical in 149 of its 150 device functions; in the decode kernel `mk_cycle` ptxas allocates registers differently
in one MTP pass (the Linux build spills one value there), which the ptxas report above, of entry functions only, does
not show. These comparisons are made by hand, a run on each build (`scripts/exactness.py --compare`, [checking a
build](BUILDING.md#checking-a-build)); `scripts/gate.sh` runs on Linux / WSL2 only.

The image encoder's attention computes e^x with its own code, not the C library's (glibc's and Microsoft's `expf`
differ in the last bit on 193,924 of the 2^32 inputs), so the Windows rows equal the Linux rows bit for bit (57 images:
stills and every frame pair of 4 video clips, at 7 / 8 / 30 / 32 threads).

## The conversation cache

How it works: [SERVER.md](SERVER.md). Costs (WSL2, q8_0 unless noted, host memory already allocated, 2026-10-19):

| operation | 12k tokens | 38k tokens | 101.6k tokens | 120k tokens |
|---|---|---|---|---|
| park a conversation in host memory | 31 ms | 62 ms (D: 63 ms) | 151 ms | 177 ms (4.99 GB) |
| restore it | 29 ms | 65 ms (D: 74-92 ms) | 152 ms | 178 ms |
| read it again instead | 7.4 s | 23.9 s | 78.7 s | 98.4 s |

- The first park of a large conversation pays for page-locked host memory, under WSL2 (these numbers) at ~1.1 s per GB
  (5.7 s for 120k tokens); native Windows allocates 3.4 GiB in 0.26 to 0.44 s. It is kept for reuse until the server
  exits.
- A side request (a client's title or summary request beside a long conversation) moves only the rows it overwrites:
  12 ms each way for a 2.7k-token side prompt, 20 / 19 ms for 8k (preset D: 17-22 ms), whatever the length of the cached
  conversation (2026-10-19). Its own conversation is parked afterwards: 10-15 ms for a title, ~10 ms back, 15-21 ms for
  ~400 tokens (2026-10-20).
- Two OpenCode 2.0.32 sessions working at the same time on native Windows (230k context, preset D) finished in 110 s
  with ~72k prompt tokens read, against 242 s and ~232k tokens with the host store off (2026-10-19).

### Pinned prefix checkpoints

A new session of a client that keeps its system prompt and tools resumes after them. Measured with each client's
captured first requests (preset D, 131,072 context, native Windows, 2026-10-21): the server without pinned checkpoints
(538d441, with 7322fbd's engine: "before") against the one with them (2e659e0 + 4eb7b51: "after"). "Live": a
52-55k-token conversation of the same client is cached; "parked": another 9.8k-token conversation has parked it. Times
are the client's wall time, including the park of the long conversation and ~2.5-3.5 s of first-use host-memory
allocation.

| new session (prompt tokens) | | before: cached / time | after: cached / time |
|---|---|---|---|
| Claude Code, default settings (11,850) | live | 0 / 10.12 s | 8,288 / 5.92 s |
| | parked | 0 / 8.67 s | 8,288 / 3.98 s |
| Claude Code with its cache-friendly settings (11,809) | live | 0 / 9.96 s | 9,024 / 5.11 s |
| | parked | 0 / 8.28 s | 9,024 / 3.27 s |
| Codex CLI, `/v1/responses` (8,847) | live | 0 / 8.01 s | 8,672 / 3.44 s |
| | parked | 32 / 6.64 s | 8,672 / 2.00 s |
| Crush, another directory (11,168) | live | 0 / 9.30 s | 10,304 / 4.11 s |
| | parked | 32 / 7.67 s | 10,304 / 2.12 s |

### Replayed client traffic

The requests 9 clients sent during their test drives on 2026-10-21, replayed back to back against a native Windows
server (preset D, 230k context): ef4a6dd (the 2026-10-21 release) against the server before its pinned checkpoints and
side-request rules (538d441, the same engine). The server samples its own replies, so reply lengths differ slightly
from the live runs.

| | before (538d441) | ef4a6dd |
|---|---|---|
| 9 single-client sequences: time reading prompts | 885 s | 800 s |
| tokens read | 1,267k | 1,150k |
| first turns of new agent sessions (50 requests) | 173 s | 120 s |
| DeepSeek Harness / Crush / Qwen Code / Pi / Goose / Claude Code first turns | 29.8 / 30.5 / 62.3 / 8.4 / 5.7 / 27.9 s | 11.3 / 20.2 / 47.2 / 5.2 / 3.1 / 24.3 s |
| Open WebUI first turns | 92 s | 75 s |
| Claude Code + Open WebUI interleaved: tokens read, cache misses | 508k, 28 | 489k, 10 |
| DeepSeek Harness + Aider interleaved: tokens read, cache misses | 266k, 32 | 218k, 7 |

- **The cost:** every parked conversation carries its pinned checkpoint (+288 MiB with preset D), so fewer fit in the
  host store (Claude Code's sequence held 4 instead of 6, and two of its requests cached 4-6k fewer tokens).
- **Title requests** that quote a whole long chat (Open WebUI's default) are too long to run beside it, but they do not
  cost the chat its place in the cache: replayed on 2efba87 (2026-10-24), five of the sequences spent 698 s reading
  prompts, against 856 s when the chat is evicted. The trade-off: a chat whose title request looks the same but is never
  continued keeps its place too, and in one sequence it crowded out the pinned system prompt of two new Claude Code
  sessions (11.9k tokens read instead of 3.5k, each). With Open WebUI's title and tags templates set as in
  [CLIENTS.md](CLIENTS.md) (quoting only the end of the chat), these requests are short and run beside the chat.

`--park-min` (among its uses: conversations of fewer tokens are not parked; [SERVER.md](SERVER.md)), both interleaved
sequences, ef4a6dd, fixed seeds:

| `--park-min` | parks | GiB copied | real conversations evicted | tokens read | time reading prompts |
|---|---|---|---|---|---|
| 1024 (the default) | 68 | 106.5 | 15 | 706,771 | 489 s |
| 4096 | 51 | 81.4 | 8 | 709,651 | 489 s |

4096 halved the evictions of real conversations and copied a quarter less for the same prompt time; the default is
1024.

## Keep-warm

After each request the engine keeps the GPU's clocks up for `MK_KEEP_WARM_S` seconds (default 120). On native Windows
at 147054b, a 255-token reply after 65 s of idle started in ~65 ms instead of 391-397 ms and decoded at 80.2 instead of
61-63 tok/s (2026-10-17). Holding the clocks costs power: 164-173 W instead of 30-35 W at idle on this card
(2026-10-17).

## Images and video

On the Ryzen 9 5900XT (32 threads):
- **Images** (2026-10-16): a 196 / 300 / 1,024-token image encodes in 0.51 / 0.78 / 3.56 s back to back; llama.cpp's
  libmtmd on the same CPU took 0.80 / 1.29 / 6.07 s. A new image after the CPU has been idle takes ~1.2-1.5 s for 300
  tokens while the cores ramp up. The encoder's rows are within 4e-6 to 4e-5 (relative) of an fp64 forward of the vision
  tower as llama.cpp's graph runs it, tanh GELU in the patch merger included (libmtmd: 4e-3 to 2.7e-2). On six image
  prompts, the mean KL against llama.cpp fed the same image rows is 0.0006-0.0059 (text only: 0.0012). Prompt tokens
  equal llama-server's on 7 of 7 image prompts.
- **Video** (2026-10-18; frames sampled at 4 fps, where the default is 2 (`--video-fps`); two consecutive frames per
  grid of tokens): a 640 x 360 clip costs ~450 prompt tokens per second of video (228 at 2 fps) and its frame pairs
  encode in 0.56 s each, about real time at 4 fps; 320 x 240: 167 tokens per second, 0.22 s per pair; 1280 x 720: 1,861
  tokens per second, ~3.2 s per pair. The prompt token counts equal llama-server's on four clips, and the frame-pair
  rows are within 5e-6 to 1.1e-5 of an fp64 forward (libmtmd's: 5.5e-3 to 2.2e-2).

The image and video encoder runs on the CPU, so it takes no VRAM: with an image projector loaded, the idle server's
VRAM at 120k context did not grow (2026-10-16).

## Wide verify (2026-10-13)

The int8 tensor-core verify pass (wide verify, up to 7 drafts), 72a58cd at 7 drafts, against the dp4a verify pass,
999fc68 at its most, 4 drafts: greedy decode on the short prompts 17.6% faster, sampled with thinking 19.5% faster,
decode at 101.6k context 9.2% faster. The dp4a pass sums in another order (its greedy output is also independent of the
draft depth) and is not in the source ([CONFIGURATION.md](CONFIGURATION.md#former-flags)).

## Earlier full runs

Older runs (2026-10-14 and 10-15) are in this file's history at fe21771; the 2026-10-20 run (7322fbd) and the previous
comparison with llama.cpp (2026-10-31: b12024 at 4 and 7 drafts, v2026.10.30) at 605f82a; the 2026-10-30 run (6f3b257)
and the whole 2026-11-03 comparison at 3ed5ce5; the 2026-11-03 run's summary and the whole 2026-11-06 comparison at
ed0d237; the whole 2026-11-12 comparison at 9205b9d; the whole 2026-11-29 comparison at 6ecbdaf; the whole 2026-12-15
comparison at c194c49; and the llama.cpp column before that (b11548, the best of three sessions on 2026-10-12 / 13) at
d034e3a. The 2026-10-14 run with charts and raw data, and the gates behind each change up to 2026-10-16, are in the
open-jet fork's [perf docs](https://github.com/cutlerbenjamin1-cmd/open-jet/tree/qwen38-perf/perf), where this engine
was developed until it moved here.

### 2026-12-15 (v2026.12.14)

The release v2026.12.14 (6ecbdaf) under WSL2 against llama.cpp b13360 (ef7927ca1) natively on Windows, the memory at
9,851 MHz on both sides, one session, fans pinned at 100%, 985 MiB of the card the desktop's. v2026.12.25 has the same
GPU code.

| | llama.cpp b13360, 4 drafts | q8_0 KV | preset F |
|---|---|---|---|
| greedy decode, short prompts (mean / token-weighted) | 94.6 / 87.2 tok/s | 171.5 / 147.4 | 165.7 / 141.2 |
| sampled decode, thinking on (mean / token-weighted) | 83.0 / 80.7 tok/s | 142.0 / 136.4 | 147.2 / 142.7 |
| decode at 11.6k / 38k / 101.6k code context | 85.5 / 74.5 / 53.8 tok/s | 157.1 / 132.4 / 119.8 | 141.7 / 117.8 / 124.8 |
| read an 11.6k / 38k / 101.6k-token prompt | 7.66 / 28.3 / 99.0 s | 5.81 / 22.1 / 68.3 s | 5.90 / 22.7 / 69.4 s |
| first token, short prompt (the server's `prompt_ms`) | 113 ms | 61 ms | 62 ms |
| follow-up turn (11.8k chat) / edit a message / edit the system prompt, prompt time | 224 / 275 / 868 ms | 169 / 69 / 82 ms | 177 / 72 / 91 ms |
| VRAM, whole card, server idle | 22.3 GiB | 21.5 GiB | 20.2 GiB |
| 282 questions | 243 right, 2,739 s | 245 right, 1,688 s | 245 right, 1,725 s |

Without drafts, llama.cpp against this engine: 45.8 / 49.1 tok/s on short prompts, 37.4 / 45.7 at 38k and 28.4 / 41.0
at 101.6k. Time per engine cycle, q8_0 / F: 24.8 / 24.6 ms at 11.6k, 27.0 / 26.9 at 38k, 30.6 / 30.5 at 101.6k. The 4
agents on Q4_K_M: 457.5 tok/s on short prompts, 384.5 with ~23k-token contexts, 213.1 and 182.0 alone; llama.cpp
b13360's `--parallel 4`: 308.1 and 215.8, 111.9 and 97.4 alone. Preset F at 262,144 tokens: the 260,896-token prompt in
262 s, decode at that depth 80.2 tok/s. llama.cpp b12845 ran in the same session at 4 drafts as a control, within 0.7%
of its decode rows of 2026-11-29; b13360 decoded within about 2% of it.

### 2026-11-29 (9205b9d)

The engine at 9205b9d against llama.cpp b12845 (b80ec40d0), with the client and settings of the 2026-12-15 run, one
session, fans pinned at 100%, 760 MiB of the card the desktop's.

| | llama.cpp b12845, 4 drafts | q8_0 KV | preset F |
|---|---|---|---|
| greedy decode, short prompts (mean / token-weighted) | 96.8 / 89.3 tok/s | 167.0 / 141.7 | 161.1 / 136.0 |
| sampled decode, thinking on (mean / token-weighted) | 81.6 / 79.3 tok/s | 147.1 / 140.4 | 147.5 / 139.2 |
| decode at 11.6k / 38k / 101.6k code context | 83.4 / 73.5 / 53.7 tok/s | 148.7 / 127.9 / 117.2 | 134.0 / 111.7 / 124.6 |
| read an 11.6k / 38k / 101.6k-token prompt | 7.50 / 27.9 / 98.2 s | 5.78 / 22.0 / 67.4 s | 5.88 / 22.7 / 69.9 s |
| first token, short prompt (the server's `prompt_ms`) | 106 ms | 61 ms | 62 ms |
| follow-up turn (11.8k chat) / edit a message / edit the system prompt, prompt time | 209 / 268 / 891 ms | 169 / 70 / 82 ms | 177 / 69 / 93 ms |
| VRAM, whole card, server idle | 22.5 GiB | 21.4 GiB | 19.9 GiB |
| 282 questions | 243 right, 2,720 s | 245 right, 1,700 s | 245 right, 1,751 s |

Without drafts, llama.cpp against this engine: 44.6 / 48.7 tok/s on short prompts, 37.0 / 45.2 at 38k and 28.2 / 40.7
at 101.6k. Time per engine cycle, q8_0 / F: 25.1 / 25.1 ms at 11.6k, 27.6 / 27.4 at 38k, 30.7 / 30.7 at 101.6k. The 4
agents on Q4_K_M: 431.8 tok/s on short prompts, 368.4 with ~23k-token contexts, 203.5 and 201.0 alone; llama.cpp
b12845's `--parallel 4`: 309.3 and 205.2, 111.6 and 95.1 alone. Preset F at 262,144 tokens: the 260,896-token prompt in
274 s, decode at that depth 78.8 tok/s.

### 2026-11-12 (ed0d237)

The release v2026.11.11 against llama.cpp b12024 (ddf48f85c), with the client and settings of the 2026-11-29 run except
MMLU-Pro's answer cap (1,024 tokens), one session, fans pinned at 100%, 886 MiB of the card the desktop's.

| | llama.cpp b12024, 4 drafts | q8_0 KV | preset F |
|---|---|---|---|
| greedy decode, short prompts (mean / token-weighted) | 87.2 / 80.7 tok/s | 168.7 / 143.2 | 162.9 / 137.3 |
| sampled decode, thinking on (mean / token-weighted) | 73.2 / 68.1 tok/s | 148.8 / 142.0 | 149.1 / 140.7 |
| decode at 11.6k / 38k / 101.6k code context | 73.2 / 66.1 / 55.2 tok/s | 150.6 / 129.3 / 117.5 | 135.4 / 112.8 / 124.8 |
| read an 11.6k / 38k / 101.6k-token prompt | 7.66 / 27.6 / 95.6 s | 5.74 / 21.9 / 67.4 s | 5.84 / 22.6 / 69.8 s |
| first token, short prompt (the server's `prompt_ms`) | 140 ms | 61 ms | 61 ms |
| follow-up turn (11.8k chat) / edit a message / edit the system prompt, prompt time | 258 / 303 / 879 ms | 170 / 69 / 82 ms | 177 / 72 / 92 ms |
| VRAM, whole card, server idle | 23.1 GiB | 21.4 GiB | 20.1 GiB |
| 282 questions | 229 right, 2,537 s | 230 right, 1,544 s | 229 right, 1,580 s |

Without drafts, llama.cpp against this engine: 44.1 / 48.9 tok/s on short prompts, 36.6 / 45.5 at 38k and 28.2 / 40.9
at 101.6k. Time per engine cycle, q8_0 / F: 24.9 / 24.9 ms at 11.6k, 27.3 / 27.1 at 38k, 30.7 / 30.5 at 101.6k. The 4
agents on Q4_K_M: 425.0 tok/s on short prompts, 354.9 with ~23k-token contexts, 207.7 and 168.3 alone. Preset F at
262,144 tokens: the 260,896-token prompt in 273 s, decode at that depth 79.0 tok/s.

### 2026-11-06 (3ed5ce5)

The release v2026.11.05, with the same client and settings as the 2026-11-12 run, one session, fans pinned at 100%,
627 MiB of the card the desktop's.

| | llama.cpp, 4 drafts | q8_0 KV | preset D | preset F |
|---|---|---|---|---|
| greedy decode, short prompts (mean / token-weighted) | 87.7 / 81.1 tok/s | 166.5 / 141.4 | 165.9 / 141.1 | 160.7 / 135.6 |
| sampled decode, thinking on (mean / token-weighted) | 73.2 / 68.2 tok/s | 146.9 / 140.2 | 146.4 / 139.8 | 147.4 / 139.1 |
| decode at 11.6k / 38k / 101.6k code context | 73.3 / 66.2 / 55.2 tok/s | 148.6 / 127.8 / 116.4 | 147.5 / 111.6 / 110.6 | 133.9 / 111.3 / 123.2 |
| read an 11.6k / 38k / 101.6k-token prompt | 7.61 / 27.6 / 95.6 s | 5.77 / 22.0 / 68.5 s | 5.86 / 22.8 / 71.1 s | 5.85 / 22.7 / 70.7 s |
| first token, short prompt (the server's `prompt_ms`) | 117 ms | 61 ms | 62 ms | 61 ms |
| follow-up turn (11.8k chat) / edit a message / edit the system prompt, prompt time | 248 / 302 / 882 ms | 169 / 69 / 82 ms | 177 / 70 / 93 ms | 178 / 71 / 93 ms |
| VRAM, whole card, server idle | 22.9 GiB | 21.2 GiB | 20.1 GiB | 19.8 GiB |
| 282 questions | 229 right, 2,534 s | 230 right, 1,563 s | 230 right, 1,600 s | 229 right, 1,596 s |

Time per engine cycle, q8_0 / D / F: 25.3 / 26.0 / 25.1 ms at 11.6k, 27.6 / 26.7 / 27.5 at 38k, 31.0 / 30.7 / 31.0 at
101.6k. The 4 agents on Q4_K_M: 423.7 tok/s on short prompts, 360.0 with ~23k-token contexts, 194.8 and 173.2 alone.
Preset F at 262,144 tokens: the 260,896-token prompt in 279 s, decode at that depth 77.8 tok/s.

## Reproducing

- **Server benchmarks:** [bench/suite](../bench/suite/README.md) has the clients behind the server tables (speed, the
  282 questions, the from-scratch prefill, the 262,144-token run), the scorer and the summary script. The datasets are
  not in this repository: `python -I bench/suite/fetch.py` downloads them and checks every item against the hashes of
  the items these runs used (`bench/suite/items.json`). HumanEval answers are executed only with `score.py
  --exec-humaneval`. The runs from 2026-11-06 on are the suite as published at the time (MMLU-Pro
  answers at 1,024 tokens before 2026-11-29), and its summary script made their tables; re-scoring the saved
  2026-10-20 answers with the suite's scorer gives the same 230 right answers for q8_0 and preset D, item for item.
- **Parallel agents:** the parallel step of [bench/suite](../bench/suite/README.md) (`parallel_client.py`, its context
  fetched by `fetch.py`); without a server, `python3 bench/slots_bench.py <gguf> all` checks the engine's slots against
  each conversation alone and times them.
- **Speed, CLI:** `python3 bench/bench.py mk --draft 4 -n 512 --draft-vocab draft_vocab_32k.bin --model <gguf>` (the
  four chat prompts through one CLI process after a warm-up prompt, on the q8_0 KV cache as `bench.py llama` runs
  llama-server, so up to 7 drafts, and no exact reuse: not the engine path the launchers serve, which the server
  benchmarks above measure; a CLI run of that path takes the launchers' settings,
  [CONFIGURATION.md](CONFIGURATION.md#the-cli-qwen38_mk)). CLI rows dated before 2026-11-29 ran the CLI's default KV
  cache (fp16 at `-c 8192`, so at most 4 drafts), a process per prompt, no warm-up on either side, and `--draft` 3
  against `--spec` 2. `bench/code_bench.py`
  and `bench/think_bench.py` are upstream's scripts; `bench/*.cu` are kernel microbenchmarks.
- **Accuracy against llama.cpp:**

  The published numbers' reference is llama.cpp b13759's, and b10246's before 2026-12-27: `make tools/llama_ref
  LLAMA=<a build of that version>` rebuilds it. With the v1.0.0 build next to this repository the reference is v1.0.0's,
  against which these numbers are not measured. Its text (2026-10-11) is two files from upstream open-jet at
  [2993f47](https://github.com/L-Forster/open-jet/tree/2993f47fd044adedb4bd4709d655239cc22b671c): `code.txt`, the
  first 37,000 bytes of `megakernel/qwen38_mk.cu` (this repository's `qwen38_mk.cu` at 0f40d41), and `prose.txt`, its
  `README.md`, `docs/*.md` and `docs/*/*.md` in that order, cut to 60,000 bytes. The 13 sequences (`--max-chunks 13`,
  2,048 tokens each) are the first 80,673 bytes of the two: all of `code.txt`, then `README.md`,
  `docs/benchmarking.md` to `docs/quickstart.md` and the start of `docs/telemetry.md`. On the UD-Q4_K_XL of 2026-10
  the b10246 reference's perplexity is 2.8099.

  ```sh
  # the text, from a checkout of open-jet at 2993f47 in $OJ:
  #   code.txt  sha256 8ba6be382726e73bb9850b66631c7c7739f58ec11d4dae65048ce8708f079940
  #   prose.txt sha256 899ad43ca9a1f986402ca9a35e3866a9b4590ebd40ac05fcdd03376ff7052f41
  head -c 37000 "$OJ/megakernel/qwen38_mk.cu" > code.txt
  (cd "$OJ" && cat README.md docs/*.md docs/*/*.md) | head -c 60000 > prose.txt
  make tools/llama_ref
  tools/llama_ref -m model.gguf -f code.txt -f prose.txt --score-from 1024 -b 1 --max-chunks 13 --ref-out llama.ref
  tools/llama_ref -m model.gguf --kld llama.ref                            # llama.cpp batched, for scale
  MK_EXACT=1 ./qwen38_mk -m model.gguf --kld llama.ref --score-path mixed --kv q8     # this engine, exact reuse on
  # long context: one sequence of N tokens, its last 4,096 positions scored (here N = 100,352)
  tools/llama_ref -m model.gguf -f pf101k.txt --chunk 100352 --max-chunks 1 --score-from 96256 -b 1 --ref-out long.ref
  MK_EXACT=1 MK_KV='K*=5r,V*=5' MK_KV_WIN=2048 ./qwen38_mk -m model.gguf --kld long.ref --score-path mixed --kv q8   # preset F
  ```

- **Accuracy against the engine's own exact path:** about 5 minutes, the GPU to itself.

  ```sh
  python3 scripts/kl_exact.py -m model.gguf --out kl-old              # writes the replies and the reference, scores the paths
  python3 scripts/kl_exact.py -m model.gguf --out kl-new --ref kl-old # another build: the same replies, and the difference
  ```

- **Draft-depth independence:** `./qwen38_mk -m <gguf> -p "..." -n 256 -d 7 --kv q8 --draft-vocab draft_vocab_32k.bin
  --ids`, then the same with `-d 4` and `-d 0`: the ids must be identical.

More on each check: [BUILDING.md](BUILDING.md#checking-a-build).
