# Benchmarks

Every number here was measured on one machine: an RTX 3090 (24 GB, 480 W limit), a Ryzen 9 5900XT and 64 GB of RAM,
Windows 11 with WSL2, CUDA 13.2, with unsloth's `Qwen3.8-27B-UD-Q4_K_XL.gguf` unless a section says otherwise. Each
result carries its date and the commit it was measured on.

Bit-level results are tied to the GPU's SM count: the kernel runs one block per SM and some sums are split by the grid
(lm_head's per-block softmax sums; without exact reuse, the prefill attention's last-wave split, `a2_plan`). A GPU
with another SM count (the 3090 has 82, an RTX 4090 128) can differ in the last bits and, at near-ties, in greedy
tokens, so its replies are not expected to match these runs token for token.

How to read them:
- **Sessions.** The same binary runs several percent faster or slower from one session to the next with GPU temperature
  and clocks (up to ~11% between sessions on 2026-10-12). Absolute numbers are only compared within one session;
  changes made after a full run are measured A-B-A (old build, new build, old build again, in one session), never added
  onto older absolutes. The comparison with llama.cpp, the full run and the parallel agents' tables are one session
  (2026-12-15).
- **Rates.** Decode "tok/s" is generated tokens over decode time, as the server reports it (`timings`). The
  short-prompt rows are means of the per-request rates, as the client reports them; token-weighted rates (total tokens
  over total time) are given next to them.
- **Code and prose.** With drafts, decode speed hangs on the text that is written: code drafts best and prose worst. The
  "code context" rows (every full run up to 2026-12-15) have source code in the context and one greedy reply of 200 to
  256 tokens that explains it, so what they time is prose about code. The "code" and "prose" rows are two lines per depth:
  code behind code, and prose behind a story of the same number of tokens, three tasks of 512 tokens each
  ([how the run was measured](#how-the-run-was-measured)). The two kinds of rows do not compare with each other.
- **VRAM** is `nvidia-smi`'s memory used on the whole card, other processes included, unless a row says otherwise.
  GiB = MiB / 1,024.
- **Other engines** are only compared where they ran on this machine: llama.cpp b13360 (master of 2026-12-15, tuned)
  for speed (b12845 in the 2026-11-29 rows, b12024 before that), llama.cpp b10246 as the accuracy reference, and
  upstream open-jet at 72ba4a7.

Contents: [headline numbers](#headline-numbers) - [against llama.cpp, 2026-12-15](#against-llamacpp-2026-12-15) -
[full run 2026-12-15](#full-run-2026-12-15) - [release run 2026-12-05](#release-run-2026-12-05) -
[at a 250 W limit](#at-a-250-w-limit) - [parallel agents](#parallel-agents) - [KV cache presets](#kv-cache-presets) -
[Q4_K_M and upstream's scripts](#q4_k_m-and-upstreams-scripts) - [exactness](#exactness) -
[the conversation cache](#the-conversation-cache) - [keep-warm](#keep-warm) - [images and video](#images-and-video) -
[wide verify](#wide-verify-2026-10-13) - [earlier full runs](#earlier-full-runs) - [reproducing](#reproducing).

## Headline numbers

The latest result in each area. The links lead to the details, and the previous full run is at the
[end of the file](#earlier-full-runs).

**Against llama.cpp** ([2026-12-15](#against-llamacpp-2026-12-15)): one session, UD-Q4_K_XL, the server at 120k context,
the same client, prompts and model file. This engine: the release v2026.12.14 (6ecbdaf) at its default 7 drafts, with
the q8_0 KV cache and with preset F. llama.cpp: master b13360's `llama-server`, tuned, q8_0 KV cache, at 4 MTP drafts.

| | llama.cpp, 4 drafts | this engine, q8_0 | this engine, preset F |
|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens) | 94.6 tok/s | 171.5 tok/s | 165.7 tok/s |
| sampled decode, thinking on (8 runs) | 83.0 tok/s | 142.0 tok/s | 147.2 tok/s |
| decode at 38k / 101.6k code context | 74.5 / 53.8 tok/s | 132.4 / 119.8 tok/s | 117.8 / 124.8 tok/s |
| read a 101.6k-token prompt from scratch | 99.0 s | 68.3 s | 69.4 s |
| first token, short prompt (the server's `prompt_ms`) | 113 ms | 61 ms | 62 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 224 ms | 169 ms | 177 ms |
| 282 benchmark questions: right, total time | 243, 2,739.4 s | 245, 1,688.0 s | 245, 1,724.5 s |
| VRAM, idle server at 120k context | 22.3 GiB | 21.5 GiB | 20.2 GiB |

Preset F's replies differ from q8_0's, and with them the share of accepted drafts, so its decode rows are not
like-for-like with the q8_0 column ([full run](#full-run-2026-12-15)). With this release's larger draft vocabulary a
seed draws other tokens, so the sampled rows time other replies than the 2026-11-29 run's and do not compare with it.

Without drafts on either side (q8_0): llama.cpp 45.8 against 49.1 tok/s on the short prompts, 37.4 against 45.7 at 38k
and 28.4 against 41.0 at 101.6k code context ([without drafts](#without-drafts)).

**Everything else:**

| | result | measured | details |
|---|---|---|---|
| 4 parallel agents (`--agents 4`, Q4_K_M, q8_0 KV, sampled) | 457.5 tok/s in total on short prompts, 384.5 with a ~23k-token context each; llama.cpp b13360's `llama-server --parallel 4` in the same session: 308.1 and 215.8 | 2026-12-15 | [parallel agents](#parallel-agents) |
| q8_0 at a 250 W limit | greedy 130.3 tok/s on short prompts, decode at 38k of code 94.5, the 282 questions 230 right in 2,237 s; 2.33 J per token on short prompts against 3.47 at 480 W and llama.cpp's 6.96 | 2026-11-06 | [at a 250 W limit](#at-a-250-w-limit) |
| upstream open-jet 72ba4a7, its own scripts (Q4_K_M, 4 drafts each) | writing code 163.8 against 132.6 tok/s; with 30k tokens of code in context 118.1 against 86.9; prefill 1,878 against 1,528 tok/s | 2026-10-25 | [Q4_K_M and upstream's scripts](#q4_k_m-and-upstreams-scripts) |
| accuracy against llama.cpp generating token by token | top token agrees on 98.737% of positions, mean KL 0.00119 nats (llama.cpp's own batched run: 98.489%, 0.00166) | 2026-10-17, unchanged through v2026.12.14 | [against llama.cpp](#against-llamacpp) |
| KV presets D / F: KL at 100k context | 0.00226 / 0.00218, against q8_0's 0.00217 | 2026-10-25 | [KV cache presets](#kv-cache-presets) |
| the same formats without the 8-bit ring: KL at 100k context | 0.00254 / 0.00281 (4-bit K and V: 0.00469) | 2026-11-02 | [without the ring](#without-the-ring) |
| the full 262,144-token context, preset F | a 260,896-token prompt in 262.2 s, decode at that depth 80.2 tok/s | 2026-12-15 (v2026.12.14) | [full run](#full-run-2026-12-15), [the full context](#the-full-context) |
| v2026.12.14 against v2026.12.05's release run | q8_0 greedy decode 1.0% to 3.8% faster at 11.6k to 101.6k context (more accepted drafts, the same time per cycle); `--agents 4` 7.2% / 7.3% faster; the 282 answers byte-identical on q8_0 and preset F | 2026-12-15 | [full run](#full-run-2026-12-15) |
| greedy token ids at 0, 4 and 7 drafts, and under every draft policy | identical | each release (`scripts/gate.sh`) | [speculation](#speculation) |
| the 282 questions at no drafts against drafted | this engine at 7 drafts: 0 differ. llama.cpp b12024 at 4 drafts: 113 differ, at 7: 113 (4 against 7: 9) | 2026-11-06 | [speculation](#speculation) |
| Windows build against Linux build | identical output | each release (by hand: `scripts/exactness.py --compare`) | [Windows and Linux](#windows-and-linux) |
| reused, parked and restored requests (exact reuse) | bit for bit equal to the same request sent fresh, q8_0, D and F, up to ~255k. Second turns on 20 conversations against a fresh server: 0 differ; llama.cpp b12024: 20 | 2026-11-06 | [exact reuse](#exact-reuse) |

## Against llama.cpp, 2026-12-15

One session on 2026-12-15: llama.cpp master b13360's `llama-server` (ef7927ca1, built from source on Windows with CUDA
12.8 for sm_86, with the build options of the 2026-11-29 run's b12845) at 4 MTP drafts and at 0, b12845's binary of
2026-11-29 (b80ec40d0) at 4 drafts as a control, then this engine's release v2026.12.14 (6ecbdaf; the Linux build its
package was made from, on WSL2 as `scripts/serve.sh` starts it) at 0 drafts on q8_0 and at its default 7 drafts on q8_0
and preset F. All at 120,000 tokens of context, driven by [bench/suite](../bench/suite/README.md)'s clients with the
same prompts and model file; llama.cpp with a q8_0 KV cache and the tuned command in
[bench/suite](../bench/suite/README.md#2-start-a-server). Preset D was not run in this session; its last full run is
[2026-11-06](#2026-11-06-3ed5ce5).

| | llama.cpp, 4 drafts | this engine, q8_0 | this engine, preset F |
|---|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 94.6 tok/s | 171.5 | 165.7 |
| the same, token-weighted | 87.2 | 147.4 | 141.2 |
| sampled decode, thinking on (8 runs), mean of request rates | 83.0 tok/s | 142.0 | 147.2 |
| the same, token-weighted | 80.7 | 136.4 | 142.7 |
| decode at 11.6k code context (200 tokens) | 85.5 tok/s | 157.1 | 141.7 |
| decode at 38k code context (256 tokens) | 74.5 tok/s | 132.4 | 117.8 |
| decode at 101.6k code context (256 tokens) | 53.8 tok/s | 119.8 | 124.8 |
| read an 11.6k-token prompt | 7.66 s | 5.81 s | 5.90 s |
| read a 38k-token prompt | 28.3 s | 22.1 s | 22.7 s |
| read a 101.6k-token prompt from scratch | 99.0 s | 68.3 s | 69.4 s |
| first token, short prompt (the server's `prompt_ms`) | 113 ms | 61 ms | 62 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 224 ms | 169 ms | 177 ms |
| edit an earlier message in an 11.7k-token chat, prompt time | 275 ms | 69 ms | 72 ms |
| edit the end of a 9.1k-token system prompt, prompt time | 868 ms | 82 ms | 91 ms |
| VRAM, whole card, server idle | 22.3 GiB | 21.5 GiB | 20.2 GiB |
| 282 benchmark questions: right, total time | 243, 2,739.4 s | 245, 1,688.0 s | 245, 1,724.5 s |

The four short prompts one by one (greedy; the replies' lengths differ by at most 6 tokens, so the columns time about
the same amount of work):

| prompt (reply tokens) | llama.cpp, 4 drafts | this engine, q8_0 | this engine, preset F | q8_0 against llama.cpp |
|---|---|---|---|---|
| a Python function that checks whether a number is prime, with a docstring and doctests (273) | 125.5 tok/s | 254.6 | 253.9 | 2.03x |
| how a hash map works internally, for a junior developer (512) | 93.1 tok/s | 156.1 | 152.7 | 1.68x |
| a ~300-word short story about a lighthouse keeper (q8_0 511; llama.cpp 507, preset F 505) | 68.4 tok/s | 103.5 | 100.1 | 1.51x |
| a step-by-step plan for migrating a Flask REST API to FastAPI (512) | 91.4 tok/s | 171.9 | 155.9 | 1.88x |

Code drafts best and prose worst, for both engines: llama.cpp accepted 213 of 236 drafted tokens on the prime check at 4
drafts and 302 of 816 on the story; this engine on q8_0 at 7 drafts accepted 80% of 292 and 36% of 829.

### Without drafts

The same clients with no drafting on either side (llama.cpp without `--spec-type`, this engine with `MK_DRAFT=0`, both
on q8_0):

| | llama.cpp | this engine | this engine ahead |
|---|---|---|---|
| greedy decode, short prompts, mean of request rates | 45.8 tok/s | 49.1 | 7.2% |
| sampled decode, thinking on, mean of request rates | 45.6 tok/s | 48.9 | 7.3% |
| decode at 11.6k / 38k / 101.6k code context | 42.7 / 37.4 / 28.4 tok/s | 48.0 / 45.7 / 41.0 | 12% / 22% / 45% |
| VRAM, whole card, server idle | 21.5 GiB | 21.5 GiB | |

Per prompt, greedy: llama.cpp 45.6 to 46.0 tok/s, this engine 49.1 to 49.2 (6.6% to 7.7% ahead). llama.cpp's greedy
story without drafts was 506 tokens long, against 507 at 4 drafts ([speculation](#speculation)); this engine's was 511
at 0 and at 7.

Notes:
- **Draft depth.** 4 drafts was llama.cpp's fastest setting on b12024, as on b11548; b12845 and b13360 ran at 4 without
  a new sweep. Measured on b12024 in one session on 2026-10-31: 2, 5, 6 and 7 drafts were slower than 4 on every decode
  row (greedy short prompts 80.0, 82.1, 76.7 and 73.4 against 86.8 tok/s) except 2 drafts' token-weighted sampled rate
  (69.8 against 67.8); 2 drafts was also faster on the story prompt alone (66.9 against 61.4 tok/s, greedy). At 7 drafts
  llama.cpp decoded 15% to 24% slower than at 4 and read prompts within 2% of it. Its greedy answers also change with
  the depth ([speculation](#speculation)).
- **b13360 against b12845** (the control, in this session, the same model file and client): -1.6% on the greedy
  short prompts (-1.7% token-weighted), +2.1% sampled, +2.0% / +1.0% / +0.1% at 11.6k / 38k / 101.6k context; prompt
  reads -0.2% to +0.9%; the first token 111 -> 113 ms, the follow-up turn 213 -> 224 ms, the message edit 285 -> 275 ms;
  0.36 GiB less VRAM. b12845 itself decoded within 0.7% of its 2026-11-29 numbers, with its prompt rows 1% to 6%
  slower, so this session's decode rows compare with that run's. b13360's 282 answers are byte-identical to b12845's of
  2026-11-29. b13360 can trim the MTP draft vocabulary (d2t) with a GGUF that carries the table; unsloth's file has
  none, so it ran with the full vocabulary, as b12845 did.
- **b12845 against b12024** ([2026-11-12](#2026-11-12-ed0d237), the same model file and client): at 4 drafts the decode
  rows 11% to 16% faster on the short prompts and up to 38k context and 2.8% slower at 101.6k; the prompt reads 2.0%
  faster at 11.6k and 1.0% / 2.7% slower at 38k / 101.6k; the first token 140 -> 106 ms, the follow-up turn 258 -> 209
  ms, the message edit 303 -> 268 ms, and 0.65 GiB less VRAM. At 0 drafts it moved 0.0% to +1.8%, so the gain is in its
  MTP path. 133 of its 282 answers differ from b12024's, 65 of them outside MMLU-Pro (whose answer cap changed).
- **Against b11548** (the best of three sessions on 2026-10-12 / 13): b12024 at 4 drafts (2026-10-31) decoded 2% to
  11% faster, read prompts 5% to 9% faster and answered the follow-up turn in 222 instead of 323 ms. On the four greedy
  prompts through a simpler client, an A-B-A in one session gave b11548 85.2, b12024 89.5, b11548 84.9 tok/s.
- **The questions:** llama.cpp at 4 drafts got 243 (GSM8K 49 / 50, MMLU-Pro 61 / 70, ARC-C 47 / 50, MATH-500 29 / 40 and
  9 / 10 with thinking on, HumanEval 36 / 41, NIAH 9 / 9, LongBench v2 3 / 12), in 2,739.4 s. This engine's answers per
  set: [the full run](#full-run-2026-12-15).
- **Sampling:** the sampled requests set temperature 1.0, top_p 0.95, top_k 20 and a seed, not `min_p`, so each server
  used its own default: this engine 0, llama-server llama.cpp's 0.05 (b13360's `common.h`, as b12845's; the GGUF sets no
  `general.sampling.min_p`). llama-server's `preserve_thinking: true` is what Qwen3.8's template does when the key is
  absent, as on this server: both keep earlier turns' thinking.
- **Conditions:** fans pinned at 100% (they read 94-96% at the start and end of each speed pass); GPU 50-76 C and SM
  clock 1,860-2,010 MHz at those points; memory clock 9,851 MHz. llama.cpp ran natively on Windows, this engine under
  WSL2. No pass was repeated.

## Full run 2026-12-15

This engine's release v2026.12.14 (6ecbdaf), its Linux build on WSL2: the server at 120,000 tokens of context as
`scripts/serve.sh` starts it (wide verify, 7 drafts, exact reuse, side requests and parked conversations on; prefill
chunk 1,024 on q8_0, and 1,280 on preset F, which the engine takes above 96k context when it fits), driven by
[bench/suite](../bench/suite/README.md) in one session. The comparison with llama.cpp is in
[against llama.cpp, 2026-12-15](#against-llamacpp-2026-12-15). Preset D was not run this time; its last full run is
[2026-11-06](#2026-11-06-3ed5ce5).

| | q8_0 KV | preset F |
|---|---|---|
| greedy decode, short prompts (4 x 512 tokens), mean of request rates | 171.5 tok/s | 165.7 |
| the same, token-weighted | 147.4 | 141.2 |
| sampled decode, thinking on (8 runs), mean of request rates | 142.0 tok/s | 147.2 |
| the same, token-weighted | 136.4 | 142.7 |
| decode at 11.6k code context (200 tokens) | 157.1 tok/s | 141.7 |
| decode at 38k code context (256 tokens) | 132.4 tok/s | 117.8 |
| decode at 101.6k code context (256 tokens) | 119.8 tok/s | 124.8 |
| read an 11.6k-token prompt | 5.81 s | 5.90 s |
| read a 38k-token prompt | 22.1 s | 22.7 s |
| read a 101.6k-token prompt from scratch | 68.3 s | 69.4 s |
| first token, short prompt (the server's `prompt_ms`) | 61 ms | 62 ms |
| follow-up turn in an 11.8k-token chat, prompt time | 169 ms | 177 ms |
| edit an earlier message in an 11.7k-token chat, prompt time | 69 ms | 72 ms |
| edit the end of a 9.1k-token system prompt, prompt time | 82 ms | 91 ms |
| VRAM, whole card, server idle | 21.5 GiB | 20.2 GiB |
| 282 benchmark questions: right, total time | 245, 1,688.0 s | 245, 1,724.5 s |

Notes:
- **The follow-up turn** re-reads the previous reply because exact reuse is on; `MK_EXACT_REUSE=0` appends to it
  instead (~80 ms on 2026-10-14, but not bit-identical to a fresh request).
- **The 101.6k-token prompt from scratch** ran on a separate server with side requests and parking off
  (`MK_SIDE_MAX=0 MK_PARK_MIB=0`): with them on, the client's cache-clearing request runs beside the cached
  conversation instead of evicting it, and the "from scratch" request would be served from the cache.
- **Preset F's decode rows** are not like-for-like with q8_0's: its replies differ from the start (its rotated K changes
  the window's rows too), and with the replies the share of accepted drafts changes. The time per engine cycle compares
  the kernels directly (reply time / (reply tokens / tokens per cycle), from the server's console):

  | context | q8_0: tokens per cycle, ms per cycle | preset F | F, ms per cycle against q8_0 |
  |---|---|---|---|
  | 11.6k (200 tokens) | 3.90, 24.8 | 3.49, 24.6 | -0.6% |
  | 38k (256 tokens) | 3.58, 27.0 | 3.17, 26.9 | -0.4% |
  | 101.6k (256 tokens) | 3.66, 30.6 | 3.81, 30.5 | -0.3% |

  One reply each, timed to 0.01 s, so each derived value is good to about 0.5%. On the short prompts preset F's cycles
  were within 1% of q8_0's, and most of its lower greedy rate there comes from accepting fewer drafts (3.80 instead of
  4.16 tokens per cycle on one of the four prompts).
- **The questions:** on q8_0 and on preset F the 282 answers are byte-identical to those of 2026-11-29 and of
  v2026.12.05's release run. q8_0: GSM8K 50 / 50, MMLU-Pro 62 / 70, ARC-C 47 / 50, MATH-500 29 / 40 (and 9 / 10 with
  thinking on), HumanEval 37 / 41, NIAH 9 / 9, LongBench v2 2 / 12. Preset F: MATH-500 30 and HumanEval 36, the rest as
  q8_0. This client gives LongBench v2 answers 128 tokens, which cut 8 of its 12 answers on 2026-10-14; the
  262,144-token runs give them 1,024. The total time includes the side requests and parks the questions cause beside
  the cached long conversation.
- **VRAM:** the Windows desktop held 985 MiB of the card at the start of this session, against 760 MiB on 2026-11-29 and
  694 MiB on 2026-12-05. Net of that, q8_0 at 120k (idle) read about 21,070 MiB, against 21,114 and 21,056 then, and
  preset F about 19,726 against 19,613 and 19,680; the desktop's share also moves during a run.
- **Conditions:** fans pinned at 100% (they read 94-96%); GPU 50-76 C and SM clock 1,860-2,010 MHz (`nvidia-smi` at the
  start and end of each speed pass); memory clock 9,851 MHz.
- **Against the previous runs** ([2026-11-29](#2026-11-29-9205b9d) and v2026.12.05's
  [release run](#release-run-2026-12-05), with b12845's decode rows within 0.7% of 2026-11-29 in this session): against
  2026-12-05, q8_0's greedy decode +0.2% on short prompts and +1.0% to +3.8% at 11.6k to 101.6k context, from more
  accepted drafts at the same time per cycle (3.75 -> 3.90 tokens per cycle at 11.6k); preset F's +1.1% on short
  prompts, +3.3% / +3.2% at 11.6k / 38k and -1.1% at 101.6k, where its cycles took 1.0% longer with the same 3.81
  tokens per cycle (the card ran 4-6 C warmer than on 2026-12-05); without drafts -0.2% to +0.4%; prompt reads -0.3% to
  +1.0%. The sampled rows time other replies than then (one of them 370 tokens long instead of 540), so their -5.2%
  (q8_0) and -2.6% (F) do not compare. The questions took 1,688.0 against 1,690.8 s (q8_0) and 1,724.5 against 1,732.4
  s (F). The 4 agents, on Q4_K_M, sampled: 426.8 -> 457.5 and 358.2 -> 384.5 tok/s. Preset F at 262,144 tokens reads
  its prompt 2.7% faster, with its 1,280-token prefill chunk ([the full context](#the-full-context)).

### How the run was measured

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
  separate server described above. These are the "code context" rows: each is one reply, and it explains the code.
- **The code line and the prose line** (in the client since the 2026-12-15 run, whose tables have no such rows): at
  11.6k, 38k and 101.6k tokens, three coding tasks behind the same code (the replies are one code block each) and three
  writing tasks behind a story cut to the same number of tokens within 1% (the replies are continuous prose), 512 tokens
  each, greedy, and at 38k and 101.6k also sampled (temperature 1.0, top_p 0.95, top_k 20, seed 11). Thinking is off,
  because thinking text is prose about the task whatever the task is; the rows with thinking are those of the short
  prompts. A row is the mean of its three requests' rates, and the tasks of a line share their context, so it is read
  once. On this engine the greedy code line runs about @RATIO@ times as fast as the prose line at the same depth, because
  @ACC_CODE@ of the drafts hold in code and @ACC_PROSE@ in prose; the "code context" rows (one reply that explains code) lie between
  the two. The story, "A Tolerable Winter"
  ([bench/suite/prompts/a_tolerable_winter.txt](../bench/suite/prompts/a_tolerable_winter.txt)), was written for this
  benchmark, so the model cannot recite it: its drafts hold as often as on a public report from after the model's
  release ([bench/suite](../bench/suite/README.md#the-code-line-and-the-prose-line)).
- **Edits:** a three-turn chat over 30k characters of the document, then turn 2's user message edited; a 9.1k-token
  system prompt, then its last word changed. The row is the prompt time of the edited request.
- **Questions:** 282 items, greedy, zero-shot, the same prompts for both engines, thinking off except for the 10
  MATH-500 items with thinking; scored offline. The llama.cpp answers come from the same client in the same session.
  MMLU-Pro answers get up to 4,096 tokens, as [bench/suite](../bench/suite/README.md) gives them; the runs before
  2026-11-29 gave them 1,024, which cut 22 to 25 of the 70 replies on 2026-11-12 before they named a choice, so their
  MMLU-Pro and total rows do not compare with the 2026-11-29 ones.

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
- **Clocks:** under load the memory clock stayed at 9,851 MHz, so the limit takes the SM clock: 58% lower on short-prompt
  decode for 21% less speed, 36% lower on the 101.6k-token read for 35% less.
- **Conditions:** fans at 98-99%; GPU 26-39 C through the capped passes, 34-70 C for llama.cpp; the desktop held about
  520 MiB of the card.

### At the full memory clock

For CUDA programs the driver holds an RTX 3090's memory one step below its full clock (power state P2 instead of P0:
9,851 instead of 10,101 MHz on this card). Every other number on this page was measured that way. On native Windows a
driver setting lifts it: "CUDA - Force P2 State" (0x50166C5E) set to off in the base profile, for instance with NVIDIA
Profile Inspector, for every CUDA program started afterwards. Under WSL2 the clock stayed at 9,851 MHz with it.

| greedy decode, native Windows, 2026-12-25 | 9,851 MHz | 10,101 MHz | |
|---|---|---|---|
| short prompt, q8_0, 4 drafts | 23.10 ms per cycle | 22.59 | -2.2% |
| the same, 7 drafts | 25.22 ms | 24.68 | -2.1% |

- **How:** two runs per cell, in the order full, lower, lower, full clock.
- **Output:** `scripts/exactness.py` passed 91 of 91 checks in 65 minutes at 10,101 MHz, with the greedy results of a run
  at the lower clock. Another card's memory may not take its full clock under this load: run the script on it.

## Parallel agents

`--agents N` serves up to four requests at once, each in a parallel slot of the engine with its own context; every slot
that is decoding runs in the same batched launch ([SERVER.md](SERVER.md#several-agents-at-once---agents)). Measured
with [bench/suite/parallel_client.py](../bench/suite/README.md) (the prompts, sampling, context text and measurements
of open-jet's `bench/parallel_bench.py`) on unsloth's plain `Qwen3.8-27B-Q4_K_M.gguf`, in the full run's session on
2026-12-15 (WSL2, v2026.12.14, `--agents 4 -d 7 --kv q8`, q8_0 KV cache, exact mode):

| test | result |
|---|---|
| 4 agents, short coding prompts: total decode (better of 2 runs) | 457.5 tok/s |
| the same, the requests' tokens over the concurrent span | 422.8 tok/s |
| 4 agents, each with its own ~23k-token context: total decode | 384.5 tok/s |
| the same, the requests' tokens over the concurrent span | 351.6 tok/s |
| the same: the slowest first token | 0.41 s |
| a ~20k-token prompt sent while another request decodes: its first token | 13.2 s |
| the other request meanwhile | 14.5 tok/s |
| 1 agent, short prompts (better of 2 runs) | 213.1 tok/s |
| 1 agent, ~23k-token context | 182.0 tok/s |
| VRAM at ready, whole card | 23,015 MiB |

- A total adds the requests' decode rates (512 tokens each, temperature 0.6; every reply ran to 512), open-jet's
  metric. The span rows divide the requests' tokens by the concurrent span (the first request's first content chunk to
  the last request's end), which also counts the time a request waits for the others to start or finish. The two short
  passes gave 457.5 and 449.7 tok/s with 4 agents, 191.6 and 213.1 with one.
- One agent's short-prompt rate follows how many sampled drafts it accepts: twelve passes on 2026-10-30 (v2026.10.30)
  ran 167 to 204 tok/s (median 187) at the same 26.2 to 26.9 ms per engine cycle, with 4.4 to 5.5 tokens per cycle.
- The "other request" row counts that request's streamed chunks while the long prompt is read; it varies between
  sessions (10.8 to 14.5 tok/s since 2026-10-28).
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

The same client against llama.cpp b13360's `llama-server --parallel 4` (the tuned command of
[bench/suite](../bench/suite/README.md#2-start-a-server) with `-np 4` and `-c 100000`: 25,000 positions per slot; 4 MTP
drafts, q8_0 KV cache, natively on Windows), in the same session on 2026-12-15 as this server's run above (v2026.12.14,
`--agents 4 -d 7 --kv q8`: 33,920 positions per slot, WSL2), unsloth's plain `Qwen3.8-27B-Q4_K_M.gguf`. The last column
is llama.cpp b12845 with the same command and client on 2026-11-29, another session:

| | llama-server b13360 --parallel 4 | this server | this server against llama-server | llama-server b12845 (2026-11-29) |
|---|---|---|---|---|
| 4 short requests at once, total tok/s (better of 2 runs) | 308.1 | 457.5 | 1.48x | 309.3 |
| the same, the requests' tokens over the concurrent span | 297.4 | 422.8 | 1.42x | 296.7 |
| 4 requests with ~23k-token contexts, total tok/s | 215.8 | 384.5 | 1.78x | 205.2 |
| the same, the requests' tokens over the concurrent span | 208.8 | 351.6 | 1.68x | 196.2 |
| the same: the slowest first token | 0.38 s | 0.41 s | | 0.47 s |
| a ~20k-token prompt sent while another request decodes: its first token | 14.5 s | 13.2 s | | 14.6 s |
| the other request meanwhile | 2.1 tok/s | 14.5 tok/s | | 2.3 tok/s |
| 1 short request alone, tok/s (better of 2 runs) | 111.9 | 213.1 | 1.90x | 111.6 |
| 1 request with a ~23k-token context alone, tok/s | 97.4 | 182.0 | 1.87x | 95.1 |
| VRAM at ready, whole card | 21,946 MiB | 23,015 MiB | | 22,032 MiB |

- A total adds the requests' decode rates (512 tokens each, sampled at temperature 0.6, top_p 0.95, top_k 20).
  llama.cpp's per-request token counts come from its stream's `timings.predicted_n`, as for this server.
- **b12845 against b12024:** llama.cpp's sampled decode with MTP drafts, its slow path on b12024, is 2.3x as fast with 4
  requests at once and 1.8x alone. Its single-stream sampled decode moved less ([against
  llama.cpp](#2026-11-29-9205b9d): 73.2 -> 81.6 tok/s with thinking on), so the 4-request gap is now smaller
  than the single-stream one.
- **Context:** with `-np 4` and MTP drafting, b12024's llama-server did not load at `-c 120000` on this card (its MTP
  draft context's KV cache, 472 MiB, failed to allocate); b12845 and b13360 ran at the same `-c 100000`. The ctx
  test's prompts are 23,316 to 23,323 tokens, plus 512 generated.
- **b13360 against b12845** (another session, sampled): 309.3 -> 308.1 and 205.2 -> 215.8 tok/s with 4 requests at
  once, 111.6 -> 111.9 and 95.1 -> 97.4 alone.
- This server against v2026.12.05's release run (2026-12-05): 426.8 -> 457.5 and 358.2 -> 384.5 tok/s with 4 agents;
  per engine cycle, from the server's console, 30.92 -> 30.03 ms with four short requests and 36.24 -> 34.97 ms with
  ~23k tokens each, and 3.29 -> 3.40 tokens per cycle on the short requests (each slot drafts from its own vocabulary
  list now). Alone 219.1 -> 213.1 and 175.7 -> 182.0, which follow how many sampled drafts one agent accepts (above).

## KV cache presets

`MK_KV` stores K and V below 8 bits, and `MK_KV_WIN=2048` keeps the most recent 2,561 to 3,200 positions in an 8-bit
ring next to the low-bit cache (the presets C, D, D', E and F and their syntax:
[CONFIGURATION.md](CONFIGURATION.md#kv-cache-presets)). While a whole sequence fits in the window, every attention read
comes from the 8-bit ring, so preset D's output is q8_0's: its short-prompt accuracy report is byte-identical to
q8_0's. Preset F stores K rotated, which changes the ring's rows too.

Accuracy against llama.cpp (the reference in [against llama.cpp](#against-llamacpp)), top-token agreement / mean KL in
nats. The fp16 cache, more precise than q8_0, marks the floor of the measurement:

| KV cache | short prompts (13,299 positions) | ~32k (4,094) | 64k (4,095) | 100k (4,095) |
|---|---|---|---|---|
| fp16 (2026-10-12 / 10-13) | 98.774% / 0.00113 | 99.096% / 0.00226 | 0.00161 | |
| q8_0 | 98.737% / 0.00119 (2026-10-17, 7322fbd 10-20) | 99.121% / 0.00219 (10-17) | 99.267% / 0.00163 (10-15) | 99.121% / 0.00217 (10-25, 0278d09) |
| D: `K*=6,V*=5` + window | = q8_0 (2026-10-20, 7322fbd) | 98.950% / 0.00236 (10-20, 7322fbd) | 99.267% / 0.00161 (2026-11-06) | 99.121% / 0.00226 (10-25, 0278d09) |
| D': D + 8-bit MTP layer | = q8_0 (10-15, 7d67c5d) | 0.00236 (10-15) | 0.00161 (10-15) | |
| F: `K*=5r,V*=5` + window | 98.714% / 0.00113 (2026-10-25, 7322fbd) | 98.974% / 0.00242 (10-25, 7322fbd) | 99.341% / 0.00163 (10-25, 7322fbd) | 99.170% / 0.00218 (10-25, 0278d09) |
| C: `V*=5` + window | = q8_0 (10-13) | 99.072% / 0.00228 (10-13) | 99.316% / 0.00159 (10-13) | |
| 4-bit everywhere: `*=4`, no window | 0.00547 (10-15) | | | |

On v2026.11.05 (2026-11-06) every q8_0, D and F cell above, and their [100k and 160k rows](#100k-and-160k-context), read as
listed.

- The MTP layer's cache only feeds the drafts, so D and D' score the same wherever both were measured.
- The fp16 cache was no better than q8_0: on its 2026-10-12 / 13 builds q8_0 read 0.00113 on the short set and 0.00219
  at 32k (the reference itself was generated with a q8_0 cache).
- The short set's values moved by up to 0.00006 between builds as the kernels changed, which is why each cell carries
  its date. The 32k set's noise is about 4% either way.
- **Memory:** the KV cache at 120k / 262,144 context takes 3.25 / 6.97 GB with preset D and 2.99 / 6.39 GB with F
  (2026-10-25). Whole-card VRAM, speed and the 282 questions under each preset: the
  [full run](#full-run-2026-12-15) (q8_0 and F) and [2026-11-06](#2026-11-06-3ed5ce5) (D).

### C, D and E side by side

C and E need a `-DMK_KV_OLD=1` build; the served one has D and F ([presets](CONFIGURATION.md#kv-cache-presets)).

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
  items: one more
  MATH-500 problem right, one MMLU-Pro answer cut by its 1,024-token cap before it named a choice, and one HumanEval task
  wrong. F's answers match D's word for word on 167 of the 282 (all of ARC-C and the needles, 36 of 41 HumanEval tasks):
  with rotated K even a short prompt's rows differ from q8_0's, so longer answers take other words on the way.
- **A larger window did not help:** at 32k, F read 0.00242 / 0.00239 / 0.00245 / 0.00240 with `MK_KV_WIN` 2048 / 2688
  / 3328 / 4608 (rings of 114 / 137 / 159 / 204 MiB), all within the set's noise. Its excess over q8_0 sits in the
  older 5-bit rows.
- **Prompt speed:** F reads prompts as fast as D: a 101.6k-token prompt in 76.97 s against D's 77.40 s (2026-10-25,
  fad007f, one session).

### The full context

The model's full 262,144-token context with presets D and F, under WSL2 and natively on Windows (where the desktop
shares the card):

| | D, WSL2 (2026-10-20, 7322fbd) | F, WSL2 (2026-12-15, v2026.12.14) | F, native Windows (2026-10-25) | D, native Windows, 512-token chunk (2026-10-24) |
|---|---|---|---|---|
| read a 260,896-token prompt from scratch | 326 s | 262 s | 340 s | 366 s |
| decode at that depth | 66 tok/s | 80.2 tok/s | 66.5 tok/s | 64.3 tok/s |
| follow-up turn, prompt time | 1.28 s | 1.01 s | 1.3 s | 1.6 s |
| VRAM, whole card | 24,080 MiB after the prompt | 23,871 MiB after the prompt | peak 23,622 of 24,576 MiB | peak 23,771 of 24,576 MiB |
| needle in a haystack (4 needles, asks one), at 190k and at the longest length that fits | 4 / 4 | 4 / 4 | found at 190k | found at 190k |
| LongBench v2 at that length (6 questions, 1,024 answer tokens) | 4 / 6 | 3 / 6 | | |

- **Natively on Windows** the default settings (1,024-token prefill chunk, the draft head's Q4_K copy) leave preset D
  just past what the Windows driver keeps resident at this length, and the engine pages: a 442-token reply decoded at
  16 tok/s against 82.5 under WSL2 (the same tokens and drafts). A 512-token chunk with the draft head on lm_head
  (0.17 GB less, the same output) keeps it resident: the same reply at 81.6 tok/s, and the last column. Preset F stays
  resident with the defaults, so the launchers use F at long context (above 176k, where q8_0 stops fitting) unless
  `MK_KV` is set.
- **Against 2026-11-29 and 2026-12-05** (9205b9d and v2026.12.05, the same client): F read the prompt in 274.2 and
  269.5 s and decoded at 78.8 and 78.6 tok/s, with a 1.03 and 1.02 s follow-up; this run's 262.2 s is with the
  1,280-token prefill chunk the engine now takes there (1,024 before). The same answers to all 10 questions as both. The
  card read 23,871 MiB after the prompt, with 985 MiB of it the desktop's (760 and 694 MiB then).
- **LongBench:** the item F missed was still reasoning toward the right choice when it reached the 1,024-token answer
  cap; D answered it in 658 tokens.

### 100k and 160k context

The 32k / 64k measurement, further out (2026-10-25, the v2026.10.25 Linux package, 0278d09): llama.cpp b10246 with its
q8_0 cache reads one sequence and stores its last 4,096 positions (`tools/llama_ref --chunk N --max-chunks 1
--score-from N-4096 -b 512`), and the engine's `mixed` path is scored against that. Two texts: `pf101k.txt` (code, the
text of the 32k / 64k sets) and War and Peace (`pg2600.txt` from `bench/suite/fetch.py`, line ends converted to LF, from
its first byte). Prose has flatter next-token distributions than code, so it reads higher KL at any cache precision,
q8_0 included: compare within a row. Top-token agreement / mean KL / perplexity:

| text, tokens (scored positions) | q8_0 | D | F |
|---|---|---|---|
| code, 100,352 (96,256-100,351); reference perplexity 1.6250 | 99.121% / 0.00217 / 1.6226 | 99.121% / 0.00226 / 1.6210 | 99.170% / 0.00218 / 1.6230 |
| War and Peace, 100,352 (96,256-100,351); 9.4888 | 96.996% / 0.00311 / 9.4830 | 96.874% / 0.00317 / 9.4884 | 96.825% / 0.00317 / 9.4898 |
| War and Peace, 163,840 (159,744-163,839); 7.7330 | 96.361% / 0.00467 / 7.7244 | 96.581% / 0.00468 / 7.7282 | 96.459% / 0.00472 / 7.7329 |
| the same 4,096 tokens behind 96,256 (the novel from token 63,488); 7.7474 | 96.606% / 0.00336 / 7.7318 | 96.825% / 0.00335 / 7.7339 | 96.850% / 0.00344 / 7.7296 |

- **D and F read q8_0's KL at every depth here**, within the 32k set's ~4% noise; the largest gap is D's +4% at 100k
  on code.
- **The KL grows with depth for every cache, q8_0 included:** the same 4,096 tokens read 0.0034 behind ~100k of context
  and 0.0047 behind ~160k for q8_0, D and F alike (the last two rows), so the growth is between this engine's arithmetic
  and llama.cpp's, not in the cache formats. For scale, llama.cpp's own distributions for those tokens differ by
  0.00864 between the two depths. The disagreements stay near-ties: at 160k the median lead of llama.cpp's token over
  the engine's is 0.09 nats, and 1 of the 140-149 disagreements exceeds 0.5 nats for each cache.
- **160k** is about as far as llama.cpp's q8_0 cache fits on a 24 GB card to make the reference (34 KB per token).
  This engine's q8_0 cache held the 163,904 positions in 6.06 GB (the `--kld` CLI under WSL2: no server, no draft
  head).

### Without the ring

The presets' formats with no 8-bit ring (`MK_KV` without `MK_KV_WIN`) on the real kernels: the v2026.10.25 Linux package
(the build of the 100k / 160k rows above), the same references and scoring, 2026-11-02. Mean KL in nats, lower is
better, with the excess over q8_0's in the same row:

| set | q8_0 | `K*=6,V*=5`, no ring | `K*=5r,V*=5`, no ring | `K*=4,V*=4`, no ring |
|---|---|---|---|---|
| ~32k, code | 0.00219 | 0.00258 (+18%) | 0.00302 (+38%) | 0.00525 (2.4x) |
| 64k, code | 0.00163 | 0.00183 (+12%) | 0.00197 (+21%) | 0.00334 (2.0x) |
| 100k, code | 0.00217 | 0.00254 (+17%) | 0.00281 (+29%) | 0.00469 (2.2x) |
| 100k, War and Peace | 0.00311 | 0.00342 (+10%) | 0.00376 (+21%) | 0.00602 (1.9x) |
| 160k, War and Peace | 0.00467 | 0.00496 (+6%) | 0.00515 (+10%) | 0.00740 (1.6x) |

- With the 2,048 ring the same formats read q8_0's numbers from 64k out (presets D and F above): the ring is what makes
  5-bit K usable.
- Continuity: preset F with the ring at ~32k on this package gives the published report byte for byte (0.00242), and
  4-bit K and V at ~32k / 64k equal the 2026-10-15 build's 0.00525 / 0.00334.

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
  - the 282 questions at no drafts against 7 drafts: 0 answers differ, 129,511 tokens on both sides, 41 answers past 1,000
    tokens (not in the gate: about an hour);
  - about 2,000 tokens of greedy output (1,874 to 2,048) at no drafts against 7, on q8_0 and on presets D and F past their
    window: identical
    (`scripts/exactness.py`, the long check);
  - the same essay under five draft policies, from no gates to tight gates: identical to no drafts (the policy check of
    that release; the script's has fifteen: [BUILDING.md](BUILDING.md#checking-a-build)).
- **llama.cpp's greedy output depends on drafting.** Its greedy answers to the 282 questions (b12024, 2026-11-06) differ
  from its own at no drafts on 113 at 4 drafts and 113 at 7; 72 of the 113 at 4 drafts are under 1,000 tokens. It repeats
  itself: a fresh no-draft server gave the first 120 questions' answers back byte for byte, the 73 of them that differ from
  4 drafts included, and two sessions of 4 drafts agree on all 282. Quality doesn't visibly move: 231 right at no drafts,
  229 at 4 and at 7, and 6 of the 113 at 4 drafts flipped right or wrong (4 for no drafts, 2 for 4 drafts). With no
  drafts every token goes through the single-token kernels and with drafts most go through the batched ones (its code picks
  kernels by batch size), the likely reason the split is so much wider than between two draft counts. Between those, its answers at 4 and at 7 MTP
  drafts (b12024, 2026-10-31) differ on 9: none of the 236 answers under 1,000 tokens, 9 of the 46 longer ones. On
  MMLU-Pro (3) and MATH-500 (3) the first difference is 1,936 to 4,550 characters in; on MATH-500 with thinking on (3)
  the reasoning itself went another way (2,228 against 4,795 tokens on one). Asked again twice at 4 drafts on a fresh
  server, the 9 got the same answer both times (reasoning text included), and on 8 of them the first run's: those 8
  differences come from the draft depth. The ninth's first answer came after the other questions on the same server and
  is not reproduced without them (3,692 against 4,405 tokens). The speed run's short story shows it too: 460 tokens
  without drafts, 510 at 4 and at 7 (2026-10-31). A preregistered study of llama.cpp's MTP on one RTX 3090 (Hsiu-Chi
  Tsai, 2026-08-29, [repository](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090),
  [archive](https://doi.org/10.5281/zenodo.22149941)) found its output the same from pass to pass but different from
  decoding without drafts in 23 to 25 of 25 prompts by 1,600 tokens.
- **Sampling keeps the distribution of sampling without drafts.** A draft is drawn from the MTP's own sampling
  distribution q' and accepted with probability min(1, p / q'), and a rejected position is resampled from
  max(0, p - q') ([ENGINE.md](ENGINE.md#correctness)). Checked with chi-square and PIT tests; the counter-based
  random numbers, keyed by seed and position, were checked with a CPU replica of the loop (396k re-drafted positions)
  and a PIT test on 13,401 re-drafted rows of the engine at 7 drafts (KS p = 0.70; 2026-10-17). Policy settings that
  would bias sampled output are restricted ([ENGINE.md](ENGINE.md#correctness)). These are one-off runs,
  not part of the gate: the replica is `tests/spec_rng_sim.py` (needs scipy; pytest does not collect it), and the PIT
  test's script is not in the repository. The gate's sampled runs check that a seeded run is reproducible and that the
  cache does not change it, not the distribution.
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
short set and 99.121% / 0.00231 at 32k with exact reuse, 98.654% / 0.00116 and 99.023% / 0.00232 without. The CLI
measurements in [against llama.cpp](#against-llamacpp) run without exact reuse (the CLI's default); the launchers'
server runs with it.

The same 20 conversations on llama.cpp b12024 at 4 drafts (`cache_prompt` on, its default): 20 of 20 differ from a fresh
server, the first difference a median of about 355 characters in (4 to 1,671). They repeat: on another fresh server, five of them gave
the same warm answers and the same cold ones. With `cache_prompt` false on a running server, 3 of 20 still differ from a
fresh server. Its [server docs](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) say the option
can change results.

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
close the other one can win. It is scored against llama.cpp's own next-token distributions: llama.cpp b10246 generating
token by token with its q8_0 KV cache, on 13 sequences of open-jet's code and docs of 2026-10-11 (13,299 positions
scored after a 1,024-token prompt each; [the text](#reproducing)), with the 256 most likely tokens stored per position
(`tools/llama_ref`, `--kld`).

| against llama.cpp generating token by token | top token agrees | KL divergence (mean, nats) | perplexity (reference 2.8099) |
|---|---|---|---|
| llama.cpp, batched instead (2026-10-11) | 98.489% | 0.00166 | 2.8116 |
| this engine, prefill then decode kernels (`mixed`), q8_0 KV (2026-10-17) | 98.737% | 0.00119 | 2.8085 |
| this engine, prefill kernels only, q8_0 KV (2026-10-17) | 98.744% | 0.00124 | 2.8073 |

The `mixed` report is byte-identical from 2026-10-15 through v2026.12.14, and on the native Windows builds. Most
disagreements are near-ties: the median lead of llama.cpp's token over the engine's is 0.043 nats (llama.cpp batched:
0.051), and 1 of the 168 disagreements exceeds 0.5 nats. At long context (same reference setup, q8_0 KV): 99.121% /
0.00219 over 4,094 positions of 2 sequences at ~32k (2026-10-17), 99.267% / 0.00163 over 4,095 positions of one 64k
sequence (2026-10-15, 7d67c5d), and 99.121% / 0.00217 over 4,095 positions of one 100k sequence (2026-10-25, 0278d09;
more in [100k and 160k context](#100k-and-160k-context)).

### Against the engine's own exact path

**The table below was measured before the row format, against prefill on q8_0 rows.** Since then `scripts/kl_exact.py` takes
prefill on the fp16 cache as its reference: one on 8-bit rows favours whatever reads the same rounded rows, so it read
the row format's `decode:q8` as 0.00007 worse (0.00025 against 0.00018 behind the long prompts) where fp16 finds no
difference. Against fp16, q8_0 to the row format (2026-12-26): `decode:q8` 0.00022 to 0.00021 on the short prompts and
0.00018 to 0.00018 behind 4k to 38k tokens, `prefill:q8` 0.00002 to 0.00002 and 0.00005 to 0.00006.

The comparison with llama.cpp adds up the rounding of two engines: llama.cpp too rounds the activations of its matrix
products to 8 bits, as this engine's decode does, so its distributions are not exact ones, and an engine that gets
closer to exact arithmetic can move away from it. The closest to exact here is the batched prefill path on the q8_0
cache, which keeps the activations in fp16. Against the Transformers implementation on the same weights it reads 0.00003
to 0.00005 nats (2026-12-25, 1,000 to 2,000 tokens). `scripts/kl_exact.py` takes that path as the reference and scores
the others on replies: the engine writes a sampled reply (temperature 1.0, top_p 0.95, top_k 20) to ten prompts of this
repository, six short ones and four questions behind 4k to 38k tokens of code, and only the replies' tokens count.

| path | what the number is | short prompts | behind 4k to 38k tokens |
|---|---|---|---|
| `decode:q8` | what decoding a reply costs: its 8-bit activations, nothing else | 0.00025 (0.00020 to 0.00031) | 0.00018 (0.00014 to 0.00022) |
| `decode:D` | the same on the preset's cache, so the difference to `decode:q8` is the price of its low-bit rows | 0.00025 (0.00020 to 0.00031) | 0.00032 (0.00025 to 0.00040) |
| `decode:F` | as `decode:D` | 0.00024 (0.00020 to 0.00030) | 0.00034 (0.00027 to 0.00041) |
| `prefill:D` | the low-bit rows alone, as a prompt reads them | 0 | 0.00018 (0.00014 to 0.00023) |
| `prefill:F` | as `prefill:D` | 0.00003 (0.00002 to 0.00003) | 0.00021 (0.00016 to 0.00026) |

- **UD-Q4_K_XL (v3.1), 2026-12-25,** 2,207 reply tokens on the short prompts and 1,536 behind the long ones. The most
  likely token is the reference's in 99.3% of the rows for the decode paths and 99.9% for the prefill paths.
- **Mean KL in nats, lower is better,** each with a 95% interval from blocks of 32 rows. On the short prompts every
  position is inside the presets' 8-bit window: D reads q8_0's number there, F another one at the same distance (its
  8-bit rows are rotated too). One undecided token can carry a tenth of a nat, so the intervals say more than the means.
- **Compare builds against this reference, never with each other:** two paths can be equally far from exact arithmetic
  and still differ from one another. `--ref` scores another build on the same replies against the same reference and
  gives the difference row by row, which resolves about 0.0001 nats.
- **The llama.cpp number stays the second yardstick:** it is the only one that would show an error both of the engine's
  paths share.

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
`scripts/exactness.py` (78 of 78 checks, its 140 results identical to the Linux build's). The machine code of v2026.12.05's
two builds, compared function by function (`scripts/cubin_cmp.py`), is byte-identical in 149 of its 150 device
functions; in the decode kernel `mk_cycle` ptxas allocates registers differently in one MTP pass (the Linux build
spills one value there), which the ptxas report above, of entry functions only, does not show. These comparisons are
made by hand, a run on each build (`scripts/exactness.py --compare`, [checking a build](BUILDING.md#checking-a-build));
`scripts/gate.sh` runs on Linux / WSL2 only.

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
ed0d237; the whole 2026-11-12 comparison at 9205b9d; the whole 2026-11-29 comparison at 6ecbdaf; and the llama.cpp
column before that (b11548, the best of three sessions on 2026-10-12 / 13) at d034e3a. The 2026-10-14 run with charts
and raw data, and the gates behind each change up to 2026-10-16, are in the open-jet fork's
[perf docs](https://github.com/cutlerbenjamin1-cmd/open-jet/tree/qwen38-perf/perf), where this engine was developed
until it moved here.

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
  --exec-humaneval`. The runs of 2026-11-06 to 2026-12-15 are the suite as published at the time (MMLU-Pro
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

  The published numbers' reference is llama.cpp b10246's: `make tools/llama_ref LLAMA=<a b10246 llama.cpp build>`
  rebuilds it. With the v1.0.0 build next to this repository the reference is v1.0.0's, against which these numbers are
  not measured. Its text (2026-10-11) is two files from upstream open-jet at
  [2993f47](https://github.com/L-Forster/open-jet/tree/2993f47fd044adedb4bd4709d655239cc22b671c): `code.txt`, the
  first 37,000 bytes of `megakernel/qwen38_mk.cu` (this repository's `qwen38_mk.cu` at 0f40d41), and `prose.txt`, its
  `README.md`, `docs/*.md` and `docs/*/*.md` in that order, cut to 60,000 bytes. The 13 sequences (`--max-chunks 13`,
  2,048 tokens each) are the first 80,673 bytes of the two: all of `code.txt`, then `README.md`,
  `docs/benchmarking.md` to `docs/quickstart.md` and the start of `docs/telemetry.md`. On UD-Q4_K_XL the reference's
  perplexity is 2.8099.

  ```sh
  # the text, from a checkout of open-jet at 2993f47 in $OJ:
  #   code.txt  sha256 8ba6be382726e73bb9850b66631c7c7739f58ec11d4dae65048ce8708f079940
  #   prose.txt sha256 899ad43ca9a1f986402ca9a35e3866a9b4590ebd40ac05fcdd03376ff7052f41
  head -c 37000 "$OJ/megakernel/qwen38_mk.cu" > code.txt
  (cd "$OJ" && cat README.md docs/*.md docs/*/*.md) | head -c 60000 > prose.txt
  make tools/llama_ref
  tools/llama_ref -m model.gguf -f code.txt -f prose.txt --score-from 1024 -b 1 --max-chunks 13 --ref-out llama.ref
  tools/llama_ref -m model.gguf --kld llama.ref                            # llama.cpp batched, for scale
  ./qwen38_mk -m model.gguf --kld llama.ref --score-path mixed --kv q8     # this engine
  # long context: one sequence of N tokens, its last 4,096 positions scored (here N = 100,352)
  tools/llama_ref -m model.gguf -f pf101k.txt --chunk 100352 --max-chunks 1 --score-from 96256 -b 512 --ref-out long.ref
  MK_KV='K*=5r,V*=5' MK_KV_WIN=2048 ./qwen38_mk -m model.gguf --kld long.ref --score-path mixed --kv q8   # preset F
  ```

- **Accuracy against the engine's own exact path:** about 5 minutes, the GPU to itself.

  ```sh
  python3 scripts/kl_exact.py -m model.gguf --out kl-old              # writes the replies and the reference, scores the paths
  python3 scripts/kl_exact.py -m model.gguf --out kl-new --ref kl-old # another build: the same replies, and the difference
  ```

- **Draft-depth independence:** `./qwen38_mk -m <gguf> -p "..." -n 256 -d 7 --kv q8 --draft-vocab draft_vocab_32k.bin
  --ids`, then the same with `-d 4` and `-d 0`: the ids must be identical.

More on each check: [BUILDING.md](BUILDING.md#checking-a-build).
