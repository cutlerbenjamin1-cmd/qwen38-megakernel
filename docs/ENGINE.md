# The engine

How the engine works inside. Measurements are in [BENCHMARKS.md](BENCHMARKS.md), the server in
[SERVER.md](SERVER.md) and every setting in [CONFIGURATION.md](CONFIGURATION.md).

A specialised CUDA inference engine for Qwen3.8-27B `Q4_K_M` and unsloth's `UD-Q4_K_XL` (llama.cpp arch `qwen35`: 48
Gated-DeltaNet + 16 gated-attention layers, one MTP block). It is tuned and tested on an RTX 3090 (sm_86, 82 SMs);
`make` builds for the installed GPU's architecture, so other 24 GB GPUs (sm_89, sm_120) build too. An RTX 4090 runs the
sm_86 build ([BUILDING.md](BUILDING.md#prebuilt-packages)); sm_120 is untested.

## Model files

Which model file runs on it (details in [The GGUF](#the-gguf)):

| Model file | Runs on the engine |
|---|---|
| unsloth's Qwen3.8-27B `UD-Q4_K_XL` | yes (tuned on it) |
| unsloth's Qwen3.8-27B `UD-Q4_K_M`, and the older plain `Q4_K_M` | yes ([which file for what](BUILDING.md#model-files)) |
| another Qwen3.8-27B `Q4_K_M` | when every tensor has a type listed under [The GGUF](#the-gguf); untested |
| fine-tunes of Qwen3.8-27B (other quantizers) | when every tensor has a type listed under [The GGUF](#the-gguf); four checked |
| a file without the MTP layer | yes, without drafting (depth 0), or with `--mtp` and a separate MTP file of the same model |
| any other quant | refused by the loader, which names the first tensor it cannot read (use llama.cpp) |

## How it works

Decoding runs an entire speculative cycle in one persistent cooperative kernel launch:

```
main model over T = 1 + n_draft tokens (up to 8)  ->  lm_head + verification on device (greedy, or exact
speculative sampling)  ->  MTP catch-up rows for the accepted tokens  ->  up to n_draft MTP draft steps
```

The ~340 phases of a cycle (projections, DeltaNet core, attention, FFN, lm_head, MTP) are separated by a software grid
barrier; the host only reads back the accepted tokens. Prompts go through batched tensor-core kernels instead (see
[Prefill](#prefill)).

- **Wide verify**: the main pass's matrix products run as int8 tensor-core
  GEMMs (`mma.m16n8k32`, tokens on N; `wv.cuh`) on a weight layout made at load (fragment-ordered tiles, values
  unchanged), so a pass over 8 rows costs little more than a pass over 1. Every output is the same sequence of integer
  sums and float FMAs at any T.
- **Draft depth:** up to `-d` drafts per cycle. An on-device gate stops drafting early when the running product of the
  MTP head's own top-1 probabilities falls below a threshold (0.25-0.4, by draft index; at depth > 5 the deeper drafts
  have their own gates; a sampled reply of one conversation always gets 4 drafts, and the rest above one threshold).
  With sampling, the drafts are sampled too. `MK_POLICY` overrides the defaults (a `key=value,...` list, documented at
  `MKEngine::set_policy`; the keys: [CONFIGURATION.md](CONFIGURATION.md)).
- **Draft steps read the context that matters** (`mtp_attn.cuh`): from 12,288 positions on, the first draft pass of a
  cycle reads the whole context and records how much of each head's attention falls on every block of 32 positions. The
  later steps read the 266 blocks that weighed most and the newest 1,024 positions. A plain window loses 3% of the
  accepted tokens, since the MTP head looks far back; the list loses none measurably, because where it looks hardly
  changes within a cycle. Only drafts depend on it.
- **Greedy output does not depend on the draft depth:** the attention split-K partition depends only on the context
  length, and the verify GEMMs compute every row the same way at any T. With sampling, the token distribution is the
  one of sampling without drafts.
- **The deep-pass build** (`MK_MAXD=16`, opt-in, in active development, not in this version:
  [EXPERIMENTAL.md](EXPERIMENTAL.md#the-deep-pass)) takes up to 15 drafts and verifies 9 to 16 tokens as one 16-row pass
  (`main_forward_d`; rows past T are padding, as in the 8-row pass): the matrix products in the 16-row weight phases of
  the parallel slots' batched passes, attention as two 8-row calls, the second for rows 8-15 at position n + 8. A cycle
  takes it only when the MTP head's own probabilities expect enough of the drafts past the 7th to be accepted
  (`MK_POLICY` key `tier`), and drafts 8-15 need every attention layer's K and V at q8_0. Its output against the default
  build's: [EXPERIMENTAL.md](EXPERIMENTAL.md#the-deep-pass).

Speculation in numbers (CLI on 7d67c5d, 2026-10-16, UD-Q4_K_XL, q8_0 KV; tokens over total time). This is an older
build, so the rates sit below [the current ones](BENCHMARKS.md#headline-numbers), but the shape is the same:

| prompts | drafts | tok/s | draft acceptance | tokens / cycle | ms / cycle |
|---|---|---|---|---|---|
| 4 short chat prompts, greedy | 0 | 44.9 | - | 1.00 | 22.3 |
| | 2 | 99.2 | 76.9% | 2.38 | 24.0 |
| | 7 | 128.3 | 50.9% | 3.43 | 26.7 |
| the same, sampled, thinking on (8 runs) | 7 | 124.0 | 51.5% | 3.30 | 26.6 |
| a 38k-token prompt, greedy | 0 | 41.7 | - | 1.00 | 24.0 |
| | 7 | 113.6 | 48.4% | 3.40 | 29.9 |
| copying text verbatim, short / at 38k | 7 | 257.7 / 235.3 | 95.1% / 97.9% | 7.51 | 29.1 / 31.9 |

A cycle that verifies 8 rows took ~29.1 ms against 22.3 ms for 1 row (short context), so the gain comes from accepted
drafts. Without drafts on either side the engine still decodes faster than llama.cpp: 52.7 against 47.6 tok/s on short
prompts and 48.9 against 38.6 at 38k ([BENCHMARKS.md](BENCHMARKS.md#without-drafts)).

## Correctness

The output is not byte-identical to llama.cpp's: the arithmetic is ordered and rounded differently, so where two tokens
are close the other one can win, and a generation then continues differently. Measured against llama.cpp's own
next-token distributions (same GGUF; reference: llama.cpp b13759 generating token by token with its q8_0 KV cache; 13
sequences of open-jet's code and docs, 13,299 positions scored after a 1024-token prompt each), UD-Q4_K_XL with the q8_0
KV cache agrees on 99.188% of the top tokens with a mean KL divergence of 0.00074 nats (with exact reuse on, as the
server runs). llama.cpp's own batched run scores 99.368% / 0.00037 against the same reference: a scale for how far two
orderings of the same arithmetic drift apart, since the reference is not exact either (it rounds its KV cache to q8_0
and the activations of its matrix products to 8 bits). Two references that do not round them are the model's
Transformers implementation in fp32 ([BENCHMARKS.md](BENCHMARKS.md#against-the-model-itself)) and the engine's own
prefill path on the fp16 cache ([BENCHMARKS.md](BENCHMARKS.md#against-the-engines-own-exact-path)). The tables (the
prefill-only and `mixed` paths, 2k to 262k tokens of context, Q4_K_M) and the commands that reproduce them are in
[BENCHMARKS.md](BENCHMARKS.md#against-llamacpp).

`llama_ref` teacher-forces 2048-token chunks of the text (`--chunk`) and stores, per scored position, the 256 most
likely tokens (`logit_stats.h`); `--kld` compares an engine with such a file (`--ref-out` also writes its own). The
KL divergence takes the tokens outside those 256 as one bucket, so it is a lower bound of the full-vocabulary value
(the report gives the bucket's mean probability).
`--score-path` selects the megakernel's batched prefill kernels (`prefill`, the default), the decode kernel (`decode`),
or the prefill kernels for the unscored prompt and the decode kernel for the scored positions (`mixed`, what a
generation runs).

The prefill and decode kernels do not compute identical arithmetic. Their matrix products take different operands:
decode quantizes the activations to int8 (one scale per 16 or 32 values, as llama.cpp's q8_1; in front of the output
layer [two int8 digits](SKETCH.md#two-digits), as good as fp32) and sums integer products, scaled in fp32; prefill
multiplies fp16 activations with fp16 weights (the quantized integers exactly, but each sub-block's scale and min, the
block's `d` times an integer scale, rounded to fp16) and adds 128 products in fp16 before fp32 ([Prefill](#prefill)).
The prefill DeltaNet scan (`pk_dn_tri` and `pk_dn_scan4`) feeds the recurrent state to fp16 tensor-core MMAs and uses
`__expf`, decode's `dn_core` keeps it in fp32 and uses `expf`, and the two attention paths fold their partial sums in
different orders. A position's state and KV rows therefore differ depending on which path computed them, by operand
precision and not only by summation order, though little at the output: against llama.cpp the prefill-only path scores a
KL of 0.00070 and the mixed one, what a generation runs, 0.00074 ([BENCHMARKS.md](BENCHMARKS.md#against-llamacpp)). This
is why exact reuse prefills a reply's rows again instead of keeping the decoded ones.

One residual channel of Qwen3.8-27B (3994) is 45 to 69 times larger than a row's average. In an int8 block it sets the
scale, and its 31 neighbours keep one or two steps. Decode therefore leaves it out of the rounding in front of the
DeltaNet's input projections and the FFN's gate and up: the writers see its norm weight as 0, and those products add
`x * column` in fp32 after their sums, so every row count gives the same bits (`hot_add` in `wv.cuh`). The columns are
made at load (12 MiB). The file names the channel itself: training gives it the smallest weight in nearly every FFN
norm, 7.7 times below the layer's median, where the next channel is 2.4 times below; the load takes the smallest one if
it is at least 4 times below, and a model without such a channel keeps the plain rounding. Against the engine's exact
path the KL of decoded rows falls by 30% (q8 cache, behind 4k to 38k tokens) and 32% (short prompts). It costs one
conversation 0.07 ms a cycle (0.3%), four parallel slots nothing measurable. A layer whose gate, up or projection is not
in the tensor-core layout keeps the plain rounding (Q3_K: one FFN of UD-Q4_K_XL). `MK_LOUD=0` or the policy key `loud=0`
switch it off.

Speculative verification is exact: greedy output is the main model's greedy choice at every draft depth. With sampling
each draft is drawn from the MTP's own sampling distribution q' (the request's sampling settings on the MTP's logits),
and one of two rules decides how many of them stay. A sampled reply of one conversation verifies a cycle's drafts
together (block verification, below). Parallel slots, and `MK_POLICY` with `blk=0`, take them one by one: a draft is
accepted with probability min(1, p / q'), a rejected position is resampled from the residual max(0, p - q')
(normalized). Either way the sampled distribution is the one without drafts ([how it is
checked](BENCHMARKS.md#speculation)). With the policy key `h1=0` the drafts are the MTP's top-1 tokens instead, each
accepted with probability p(draft) and a rejected one resampled from the rest of p.

The random numbers come from a counter-based generator keyed by the seed and the position: a row's acceptance and
resampling numbers by its position, a sampled draft's by the position it drafts. Each position is decided once, and a
position drafted again after a rejection before it draws the same number, but that number is independent of
everything that decided the tokens before it, so the output stays exact (checked with a CPU replica of the loop,
`tests/spec_rng_sim.py`, 396k re-drafted positions, and a PIT test on 13,401 re-drafted rows of the engine at 7
drafts). The same reuse is why the main model's words join the draft vocabulary only behind the drafts they depend on
(`feed`): row i of a launch at position m has seen the drafts of the positions up to m + i, so its words enter the list
before a launch at n only when m + i <= n + 1, that is when its drafts, from n + 2 on, lie past them
(`tests/test_draft_feed.py` runs the engine's list code in a small model whose law is known: exact with this rule, far
off with n + 2). One opt-in `MK_POLICY` setting needs a restriction: `chain=2` with sampled drafts runs without drop
gates (dropping a draft on its own probability selects which drafts get verified: biased).

Block verification (`blk=1`, the default; [arXiv 2403.10444](https://arxiv.org/abs/2403.10444)) judges a cycle's sampled
drafts together: draft i has the weight w_i = min(1, w_(i-1) p / q'), and the last draft whose number lies below its
threshold ends the accepted block, so a draft that p / q' alone would have rejected stays when the ones around it have
weight to spare. The output keeps its distribution, and no rule that sees one chain accepts more of it. It reads numbers
and drafts behind the point where it stops, and those positions are drafted and verified again, so its numbers and its
drafts' carry the cycle's start position besides the seed and their own. With that, everything a later cycle takes from
an earlier one is independent of its numbers: the draft vocabulary's new words, the gates, and with `reuse=1` the main
model's own distributions behind a rejected draft, which are mixed into the next drafts where their text comes back to
the same word. `tests/test_spec_block.py` runs the kernel's code in a small model whose law is known (exact; far off
without the start position), `scripts/spec_cycles.py` compares every cycle of real replies with a second copy of both
rules.

**unsloth UD-Q4_K_XL** (`Qwen3.8-27B-UD-Q4_K_XL.gguf`, 17.6 GB: Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS per tensor plus a
few Q3_K, IQ3_S and IQ4_NL) puts its extra bits where the decode spends its time: its FFN gate / up average 5.1 bits
per weight against Q4_K's 4.5, so a cycle reads more weight bytes than with the plain Q4_K_M. Its MTP block (Q6_K in
the file) is re-quantized to Q4_K at load ([The GGUF](#the-gguf)). In a side-by-side run the plain Q4_K_M
decoded faster at most context lengths ([BENCHMARKS.md](BENCHMARKS.md#q4_k_m-and-upstreams-scripts)).

## Build / run

Building: [BUILDING.md](BUILDING.md).
The CLI:

```sh
./qwen38_mk -m ~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf -p "Write quicksort in C" -n 512 \
            -d 7 --kv q8 --draft-vocab draft_vocab_32k.bin --think --temp 1.0 --top-p 0.95 --top-k 20
```

Its flags, the environment variables the engine reads at load (KV presets, prefill chunk, exact reuse, checkpoint
slots, keep-warm, watchdog, draft policy, state files) and the measurement, A/B and debug switches, compile-time ones
included, are listed with their defaults in [CONFIGURATION.md](CONFIGURATION.md). Token ids read from files
(`--prompt-ids`, `--score`, a `--kld` reference's sequences and records) must lie in the vocabulary, and
`--kld-images` rows inside their sequence: anything else is refused with a message before it is used. After its
output the CLI leaves without freeing the engine's memory one buffer at a time (the process exit frees it; ~900
frees could hang on a failing driver).

### The GGUF

The kernels take the weight type as a template argument and pick each matrix's reader from its type at run time (wide
verify's tiles for most main-pass matrices, the dp4a GEMVs `gemv_pairs_any`, `resid_mtp` and `ffn_gu` for the rest and
the MTP block, the prefill `gemm` for all), so every projection of the trunk and the MTP block can be any of:

| type | how the kernels read it |
|---|---|
| Q4_K, Q5_K | the main-pass matrices re-laid-out at load into fragment-ordered tiles (values unchanged); the MTP block's Q4_K as stored, its Q5_K re-quantized to Q4_K (below) |
| Q6_K, Q8_0 | re-laid-out at load (values unchanged) |
| IQ4_XS | re-laid-out at load in pairs of 256-weight blocks, 272 B per pair (both block headers, then each block's index bytes in Q4_K order); 4-bit indices mapped to int8 weights with `__byte_perm` |
| Q3_K, IQ3_S | re-laid-out at load (values + scales streams, 114 / 112 B per 256 weights); the GEMV and the prefill GEMM feed exactly the integers and scales of a Q6_K re-encode of the same values: bit-identical results at ~0.54x its bytes; in the MTP block re-quantized to Q4_K (below) |
| IQ4_NL | re-laid-out at load into 144-byte blocks of 256 weights (the eight fp16 scales, then the index bytes); bit-identical to a Q8_0 re-encode of the same values at 0.53x its bytes |
| Q4_0 | re-encoded to Q8_0 at load (the same values, ~1.9x the bytes in VRAM), then read as Q8_0; in the MTP block re-quantized to Q4_K (below) |

`token_embd` can be Q4_K, Q6_K or Q8_0: it stays in mapped pinned host memory (not in VRAM) as stored, and each lookup
(the decode embed phase, the MTP block's input, the prefill embed kernels) stages the token's row and dequantizes it the
way ggml does. `output` can be Q6_K, Q8_0 or Q4_0 (re-encoded to Q8_0; Q8_0: ~0.3 GB more VRAM; lm_head and the draft
head switch on the type around the row reader). Q8_0 `ssm_alpha` / `ssm_beta` (UD) stay int8 with their block scales and
the kernels apply the norm weight on the fly; other types are dequantized to F32 at load and folded with the norm weight
into fp32 rows (the same values), or kept as bf16 rows when every value is one. The exact re-encode keeps every weight's
value (both formats store a small integer times the same fp16 `d`), and the loader checks each re-encoded row (Q4_0 to
Q8_0) and each native Q3_K / IQ3_S row bit for bit against ggml's dequantization of the original. The other re-layouts
(Q6_K, Q8_0, IQ4_XS, IQ4_NL, the wide-verify tiles) move bytes without a check at load; `MK_WDIGEST=1` hashes the loaded
weights, to compare two loaders. A file with any other type is refused, naming the first tensor that does not match.
Which files that covers: [Model files](#model-files).

The engine reads the file with its own parser (`gguf.h`, mmap), independently of libllama's loader (which reads only
the vocabulary, in parallel), so the parser checks every read against the file size: version 2 / 3, the kv and tensor
counts, string and array lengths (no nested arrays, as ggml), duplicate keys or tensor names, 1-4 dimensions of at
most 2^63 elements, the type and whole blocks per row, `general.alignment` (a power of two up to 1 MiB), and each
tensor's data (aligned, inside the file); sizes are computed without overflow. A malformed file is refused with an
error naming the field. A tensor's byte size always comes from its type and dimensions, and no dimension may be 0. The
loader then reads every tensor by the shape it expects (`File::get(name, dims)`, `gguf::shape_is`): each matrix is
exactly [K, N] (further dimensions 1), `token_embd` exactly [5120, 248320], the norms and vectors their exact sizes, so
a file with the right names but a short or reshaped tensor is refused, naming it, instead of being read past its end.
The values compiled into the kernel are checked too: a file whose `qwen35.rope.freq_base`,
`qwen35.attention.layer_norm_rms_epsilon`, `qwen35.rope.dimension_count` (64), `qwen35.rope.dimension_sections`
([11, 11, 10, 0]: the image M-RoPE split) or `qwen35.full_attention_interval` (4) differs is refused, naming the key
(without the key: a warning). So is a vocabulary of another size: `tokenizer.ggml.tokens` must hold the 248,320 tokens
of `token_embd` (libllama's tokenizer turns the ids the engine emits into text), and a draft vocabulary file
(`--draft-vocab`) 2 to 248,320 whole 4-byte token ids.
`tests/gguf_fuzz.cpp` (`make tests/gguf_fuzz`) feeds it malformed and randomly corrupted files (size and offset lies
included) under AddressSanitizer / UBSan, reads every byte of every tensor of the files that parse and tries the
shape-checked reads and the loader's other checks (`load_checks.h`: the vocabulary's size, the vectors' counts, the
draft vocabulary file); UD-Q4_K_XL, UD-Q4_K_M and Q4_K_M pass every check. The vision projector (mmproj) is read through
ggml's GGUF reader, which checks the same sizes; the CPU encoder then checks every tensor's size against the
projector's hyperparameters, and the hyperparameters and the types of the keys it reads (a crafted file is refused
with an error rather than ending the process).

The MTP draft block (`blk.64.*`, `nextn.eh_proj`) is the one lossy exception: its matrices of any type but Q4_K and
IQ4_XS (Q5_K, Q6_K, Q8_0: all of them in UD-Q4_K_XL, `eh_proj` / `attn_v` / `ffn_down` in Q4_K_M; Q4_0, IQ4_NL, and Q3_K
and IQ3_S, which the load names) are re-quantized to Q4_K at load (`ggml_quantize_chunk`, ~2.5 s of CPU for UD-Q4_K_XL,
on a background thread during the load). The file stays as it is, and only the drafts change: they are verified by the
unchanged main model, so greedy output and the sampled output distribution stay exact. On UD-Q4_K_XL it saves 107 MiB of
VRAM and moves acceptance by under a point. `MK_MTP_Q4=0` (the stored types), `ab` (both) and the policy key `mtpq` that
switched between them are refused: every main-layer matrix of those types is in the tensor-core layout, so only the MTP
block would reach dp4a kernels for them, and the engine does not compile them; a matrix of a type its dp4a kernels do
not read is refused at load.

The MTP layer can come from another file (`--mtp FILE`, `MK_MTP=FILE`; C API `mk_new_mtp`), e.g. the separate
`mtp-*.gguf` files published for conversions that dropped it: its `blk.64.*` tensors replace the model file's (the
file's own `token_embd` / `output` copies are not used: the MTP block shares the model's). The file goes through the
same parser and loader; the load stops with an error naming the mismatch unless its architecture, embedding / FFN
sizes, head counts and dimensions, `block_count` (the MTP block at layer 64), vocabulary size and tokenizer match the
model and all 15 `blk.64` tensors are there. A model file without the layer (`block_count` 64), or `--no-mtp` /
`MK_NO_MTP=1`, runs without drafting: depth 0 whatever is asked (a notice, not an error), no MTP weights, draft head
or MTP KV slot (1/17 of the KV cache), and the prefill skips the MTP block's K / V. Greedy output equals the drafted
engine's at depth 0 bit for bit (checked on UD-Q4_K_XL).

The draft head reads a sketch of its rows (`MK_DRAFT_SK`, on by default; [SKETCH.md](SKETCH.md)): the signs of 2,560
projections of each of the 33,280 rows of the draft vocabulary and a few numbers per row, 11 MiB, made at load. Each
draft pass estimates every row from it and scores the best 8 of each block with lm_head's rows, an eighth of the bytes
of all rows in Q4_K. Tokens added to the draft vocabulary on the fly are scored from lm_head as they stream. Greedy
output and the sampled distribution are unchanged (the main head verifies); the policy key `dsk=0|1` switches it at run
time. Parallel slots draft from the same sketch, one pass for all of them. Without it (`MK_DRAFT_SK=0`) the draft head
reads a Q4_K copy of its rows (`MK_DRAFT_Q4`, 91 MiB, 0.8 s to make; `0`: lm_head itself). The main head uses a table of
one bit per weight of the whole output layer where 165 MiB are left for it (`MK_HEAD_SK`).

Gate and up projections of different types (25 of the 65 layers of UD-Q4_K_XL) are read each in its own type over the
shared activations in decode. In prefill one mixed-type fused GEMM computes both (warps 0-3 gate rows, warps 4-7 up
rows) with the same products, sums and `silu(gate) * up` as two GEMMs plus a GLU kernel, so it is bit-identical to them
without the fp32 round trip. unsloth's Q4_K_M has no mixed pairs. A plain
`llama-quantize ... Q4_K_M` stores `ssm_out`, `ssm_alpha`, `ssm_beta` and `nextn.eh_proj` as Q4_K: alpha / beta are
dequantized and the other two run in their stored Q4_K.

To build a file with unsloth's mix from the BF16 GGUF (unsloth's imatrix optional):

```sh
llama-quantize --imatrix imatrix_unsloth.gguf \
    --tensor-type ssm_out=q5_k --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 \
    --tensor-type nextn.eh_proj=q8_0 \
    Qwen3.8-27B-BF16-00001-of-00002.gguf Qwen3.8-27B-Q4_K_M.gguf Q4_K_M
```

Benchmarks and microbenchmarks (`bench/`): [BENCHMARKS.md](BENCHMARKS.md#reproducing) and
[CONFIGURATION.md](CONFIGURATION.md#tools-and-benchmarks).

## Server

`server/mk_server.py` serves the engine through the C API in `capi.cpp` (`libqwen38mk.so` / `qwen38mk.dll`). What
it offers and how it behaves (the three APIs, the conversation cache with exact reuse, checkpoints, pinned prefixes,
parking and side requests, keep-warm, the console, limits and security) is in [SERVER.md](SERVER.md), with the
engine calls behind each feature under
[Engine calls behind the server](SERVER.md#engine-calls-behind-the-server). The engine side, in short:

- **Checkpoints:** DeltaNet state snapshots saved inside the batched prefill into a pool of `MK_CK_SLOTS` [8; the
  server's 10] slots in pinned host memory (when full: up to 4 dense near the end, the others evenly spaced before
  them); a rewind restores the last one at or before a divergence and prefills from there. Pinned checkpoints
  (`MKEngine::ck_pin`) are never evicted from the pool and travel with a parked conversation.
- **Exact reuse** (`MK_EXACT=1`): prefill rows that do not depend on where a chunk starts on the absolute 32-token
  scan grid (attention over absolute key segments, checkpoints and slot prefill chunks on that grid) and a draft
  vocabulary rebuilt as a fresh prefill builds it, so a restored prefix plus a prefill equals a fresh prefill of the
  whole prompt, bit for bit.
- **Host store:** pinned 32 MiB chunks (`MK_STORE_CHUNK_MIB`) up to a budget. `MKEngine::park` copies a sequence
  (KV rows, window rings, recurrent state, token sequence, image spans, draft vocabulary, its newest checkpoints and
  its pinned ones) and `unpark` makes the live engine that sequence again, bit for bit. Only the KV rows written since
  a host copy and the device last matched move: every launch, prefill, state-file load and restore notes the rows it
  writes, an unpark copies the rows another sequence wrote over the entry's, and the next park of the sequence it
  brought back reuses the entry's chunks (kept meanwhile, the first freed when the store needs room) and copies the rows
  written since; a checkpoint's block moves only when its pool slot was written since (each slot keeps a write
  generation), window rings and recurrent state every time. `side_begin` / `side_end`
  keep the live sequence aside while a short request runs from position 0: the recurrent state is copied out at
  once, KV and window-ring rows only just before a launch would overwrite them (1024 rows at a time), and
  everything is copied back afterwards. After `unpark` or `side_end` the sequence continues with a prefill, which
  refeeds from the committed position and rebuilds what a decode reads but neither copies (the DeltaNet replay rows
  of the last cycle's accepted drafts, the drafts' probabilities, the penalty counts); a `step` before it throws where
  it would read them (`qwen38_mk.h`). The server always prefills. With `MK_EXACT=1` and `MK_STORE_LIVE=0` (the
  exact-reuse server) the copies leave out the live recurrent state and window rings, which the restore of a checkpoint
  overwrites before anything reads them; such a sequence takes a `rewind_to` or `reset` first.
- **Keep-warm:** after each request `capi.cpp` runs a one-block, 32-thread polling kernel for `MK_KEEP_WARM_S`
  seconds, each launch ending itself after 50 ms, so the GPU's clocks are still up when the next request comes.

### The C API

`qwen38_mk_c.h` declares every export of `libqwen38mk.so` / `qwen38mk.dll` in C, for C callers and ctypes; the
release packages ship it. `capi.cpp` includes it, so a definition that differs from its declaration does not compile,
and `tests/test_engine_capi.py` checks the ctypes declarations of the server, `scripts/capi_checks.py` and
`bench/slots_bench.py` against it.

- **Version:** `mk_api_version()` returns the header's `QWEN38_MK_API_VERSION` (1). It changes when a caller written for
  the old version would break: an export with another signature, a removed one, or a changed meaning that caller relies
  on. A new export leaves it as it is, and a caller looks the new name up (the server with `hasattr`). The server
  refuses a library of another version before the model loads; a library older than `mk_api_version` is served with what
  its exports offer.
- **Counters:** `mk_stats2` gives the engine's decode counters as 64-bit integers (`mk_stats`' `long` is 32 bits on
  Windows), among them the lookup cycles with their drafts and the cycles that took the 16-row deep pass, and the
  page-locked host memory the process holds through the library: the token table, the checkpoint pool, the output
  layer's rows under the prefill's scratch (`MK_PF_HEAD`), the host store's chunks as they are allocated, the slots'
  checkpoints and a few small buffers (every pinned allocation of the engine and the C API goes through `host_pin.h`,
  which counts it). The server prints it at startup and shows it in `/props` (`engine.pinned_host_mib`).
- **Build info:** `mk_build_info()`'s JSON has `maxd`, the most tokens of one decode verify pass (8; 16 in the
  deep-pass build), which the server's reply reserve follows (for a library without it: the `-DMK_MAXD` in its flags).
- **Open-jet's names** stay: `mk_new2`, `mk_slots_open` and `mk_slot_begin` as compatibility forms of the newer calls,
  and `mk_slots_step_mixed`.
- **Device:** the engine is built on the CUDA device current in the thread that calls `mk_new` (device 0 unless the
  caller set another), and every later call must come from a thread whose current device is that one. Choose the GPU
  with `CUDA_VISIBLE_DEVICES`, e.g. `CUDA_VISIBLE_DEVICES=1` for the second one.

## KV cache

fp16, or 8 bits when fp16 does not fit the context or `--kv q8` asks for it: in the row format below, or as q8_0 (per 32
values, fp16 scale) with `MK_KV_ROW=1`. On top of the 8-bit cache, `MK_KV` can store each attention layer's K and V (and
the MTP block's) at 4 to 8 bits, optionally Hadamard-rotated, and `MK_KV_WIN=W` keeps the most recent >= W positions of
every low-bit side as q8_0 in a ring as well, so recent tokens are read at 8 bits. The window moves in steps of the
attention's 640-position tile partition (`ATT_BUCKET`): a tile is read from the ring when it starts at or after
`ws = (ceil(L / 640) - 1 - ceil(W / 640)) x 640`, so every row of a launch and every draft depth sees the same split of
tiles between the ring and the main buffer, and greedy output stays independent of the draft depth. Each ring holds
`(ceil(W / 640) + 1) x 640 + 32` rows per KV head; the 32 take the draft rows a launch writes past its partition. Why
the presets use W = 2048: [CONFIGURATION.md](CONFIGURATION.md#choosing-the-window-and-rotation). The decode attention
expands low-bit tiles in shared memory to bytes in the q8_0 layout (left biased, q + 2^(bits - 1): its fp16 conversion
subtracts the bias for free) and runs the same pipelined kernel as the q8_0 cache; the prefill attention expands low-bit
K tiles to int8.

Layers with K and V at 8 bits, and those with K at 5 or 6 bits and V at 5 (presets D and F), use the row format instead
(`kvrow.cuh`, `MK_KV_ROW`): K and V Hadamard-rotated, one fp16 scale S per row, a whole number r = 1 .. 8 (6 bits: 1 ..
4, 8 bits: 1) per 8 values, value = S x r x code. r x code fits 8 bits, so both products run on int8 tensor cores: a
score is one int32 sum over the 256 values, times the query's and the key's scale; V's scale joins the scores as a
logarithm, and P, cut to 8 bits against its largest value in the tile (prefill: two tiles), multiplies V's integers.
What the cut leaves of one position is added to the next one that the same thread handles (8 positions of a row in a
tile), so the sum of these P is right to half a step, and less error adds up along the direction the values share;
layers with 8 bits on both sides take P in 16 bits, in two products. The codes, their high bits as bit planes, and the
16 bytes that hold the 8 scales elsewhere (here the ratios in 3 bits each and S) take the same bytes per row, so
everything that copies rows (parking, checkpoints, slots, state files) treats both alike. Decode: `attn_row.cuh`, one
kernel for every row count and context; prefill: `prefill_row.cuh`, two tiles per step.

When every side has a window ring (D and F, not D'), the main buffers end where the window of a full context starts
(`Bufs::kvn`, 2,624 to 3,200 rows per KV head before the cache's end with W = 2048): a launch never reads the rows after
it from them. Parking, side requests, state files and saved conversations leave those rows out; a conversation saved
that close to the end of its context does not load into an engine with a larger one, which would read them.

With exact reuse, each checkpoint also holds the window rings as of its position. The `MK_KV` syntax and the presets D,
D' and F: [CONFIGURATION.md](CONFIGURATION.md#kv-cache-presets); their accuracy, VRAM and speed:
[BENCHMARKS.md](BENCHMARKS.md#kv-cache-presets).

Before the cache is allocated, the engine checks it against the free device memory: its bytes, the window rings, the
prefill scratch (without exact reuse; with it the scratch lies in the output layer's memory, [Prefill](#prefill)), the
scoring launches' logits (7.6 MiB) and `MK_VRAM_MARGIN` must fit, else the load stops with an
error naming the `-c` that fits (the presence / frequency penalty's counts are allocated before the check). A smaller
`-c`, a preset (`MK_KV`) or `--kv q8` fits. With `MK_VRAM_OVERCOMMIT=1` the load goes on with a warning: a driver with
the CUDA sysmem fallback (Windows, WSL2) puts the rest in system memory, read over PCIe and much slower, and without
the fallback (Linux) the allocation fails with an error that names the cache's size, the free memory and what fits.
The NVIDIA Control Panel can switch the fallback off (Manage 3D settings, "CUDA - Sysmem Fallback Policy": Prefer No
Sysmem Fallback). Measured on one PC (RTX 3090, driver 621.35, 2026-12-27), that setting reached native Windows programs
and not WSL2: natively an allocation past the card failed, under WSL2 28 GiB could still be allocated on the 24 GB card.
`--agents`' slots have their own check (`MK_SLOT_SPILL`).

Of the RoPE table the device holds a window of 4,096 rows (1 MiB; the whole table takes 256 bytes per position): only
the rows of new positions are ever read, since keys are stored rotated. `Bufs::rope` points as far before the window as
row 0 would lie, so the kernels index it by position, and a launch whose rows lie outside brings the window along first
(`rope_cover`, a copy on the launch stream every few thousand tokens). `MK_ROPE_WIN=0`: the whole table.

Each layer's cache and the RoPE table hold 2 x MAXD rows (`KV_PAD`: 16, 32 in the deep-pass build) past the context,
rounded up to a multiple of 64 rows (`kv_rows`; the row format's kernels copy whole tiles), ~2 MB in all: with more
than 5 drafts, the last cycles before "context full" write the MTP block's draft rows up to 4 positions past it (the
deep-pass build: with more than 9 drafts, up to 12).

K is ~2.3x as sensitive as V, and no setting that saves 0.5 GB
or more stays within the KL-divergence noise of the q8_0 cache, so the presets are opt-in.

## Images (vision)

What the server accepts, how a prompt with images is built (as llama-server builds it), the limits, reuse and encode
times: [SERVER.md](SERVER.md#images). Inside, the vision tower runs on the CPU (no GPU memory: the VRAM is the same
at any context) and the engine takes its output rows in the batched prefill. `make vision` builds
`libqwen38vision.so` (+ `tools/mkv_cli`, `tools/vision_ref`); `make` builds it when llama.cpp has libmtmd.

- **Engine** (`MKImage`, `MKEngine::prefill(tokens, cks, ck_exact, images)`, `mk_prefill_img`): an image's positions
  take its fp32 rows instead of token embeddings (`pk_embed_img`; the MTP block takes them too, as llama.cpp does) and
  llama.cpp's Qwen-VL M-RoPE positions (IMROPE: t / row / column per frequency, the text after an image continuing at
  `+ max(nx, ny)`): rows of the RoPE table are rewritten for the image spans (gathered from the plain table), so the
  attention kernels have no image path and a text-only prompt is unaffected (KLD logs byte-identical). Checkpoints,
  rewinds and exact reuse work across images; a rewind into an image re-feeds it. The rows reach the kernels through a
  pinned, mapped ring of two prefill chunks' rows (80 MiB at the default 2,048-token chunk, half that at 1,024),
  refilled from the caller's rows chunk by chunk, so pinned memory does not grow with the images of a prompt.
- **Encoder** (`vision/mk_vision.h`, `--vision-backend auto|cpu|mtmd`): `cpu` = `vision/vit_cpu.cpp`, the tower in fp32
  with AVX2 / FMA kernels (packed 6x16 FMA GEMM micro-kernel, attention on the same kernel with an online softmax,
  exact tanh-GELU, weights widened from the file's type, a pool of pinned workers that take tasks dynamically;
  x86-64 with AVX2 + FMA: Zen 2-5, Haswell+; results independent of the thread count and the same with g++ and MSVC:
  the exponentials are the encoder's own code, the online softmax's rescale factor glibc's `expf` algorithm (checked
  equal to glibc's on all 2^32 inputs) and its probabilities and the GELU a Cephes-style exp; the C library's `pow`,
  `cos` and `sin` build only the RoPE table, which no last-bit guarantee covers, but the two builds' rows agree on every
  image checked: [BENCHMARKS.md](BENCHMARKS.md#windows-and-linux)); `mtmd` = llama.cpp's libmtmd encoder (any CPU);
  `auto` = `cpu` where it runs.

Accuracy against an fp64 forward of llama.cpp's graph of the tower (`vision/vit_ref.py`, 5 images of 196 .. 1024
tokens, 2026-10-16, on llama.cpp b10246's pixels): relative L2 error of the rows, lowest row cosine. The reference,
like llama.cpp and vit_cpu, runs the patch merger's GELU in the tanh form, where the checkpoint's merger uses the exact
(erf) form, so this measures the distance to llama.cpp's graph (to the checkpoint's: below):

| encoder | rel. error | min row cosine |
|---|---|---|
| vit_cpu, BF16 mmproj | 4e-6 .. 4e-5 | 1.000000 |
| libmtmd, BF16 mmproj (BF16 GEMM inputs, fp16 K / V, table GELU) | 4e-3 .. 2.7e-2 | 0.903 |
| libmtmd, Q8_0 mmproj | 1.3e-2 .. 8.4e-2 | 0.889 |

The cpu encoder's pixels are libmtmd's (llama.cpp v1.0.0's Qwen-VL preprocessing, as Hugging Face's: `tools/vit_check`
finds them identical on 52 test images of 1 x 1 .. 60,000 x 20 pixels, odd sizes, sizes that round half to even, near
the token limits and in every format, and libmtmd's encoder gives the same rows on them as on its own path; past the
aspect-ratio limit, where libmtmd fails, the cpu encoder cuts the image: [SERVER.md](SERVER.md#images)). On those
pixels (v1.0.0's libmtmd, the same 5 images): vit_cpu 6.6e-6 .. 2.2e-5, min row cosine 1.000000; libmtmd 7.5e-3 ..
2.8e-2, 0.965.

Against Hugging Face transformers' own Qwen3.5 tower (`vision/hf_ref.py`: fp32, the mmproj's weights, the same pixels;
4 images and 2 frame pairs) vit_cpu's rows are 1.0e-4 .. 1.4e-4 off (mean row relative L2), and 5e-6 .. 1.2e-5 with
the tanh form in its merger too: that GELU is the whole difference. Its mirrored, flipped, transposed or frame-swapped
inputs are 7.8e-3 .. 1.3 off, and the text model's M-RoPE positions of image and video tokens are its
`get_rope_index`'s: the model sees an image as decoded, not mirrored or turned (a JPEG's EXIF orientation is not
applied, as in llama.cpp: [SERVER.md](SERVER.md#images)).

At the output (megakernel, q8 KV, teacher-forced on llama.cpp's distributions given the fp64 rows; `tools/vision_ref`,
`qwen38_mk --kld --kld-images`): mean KL with the fp64 rows 0.0006 .. 0.0016 (the text-only level, 0.0012), with
vit_cpu's rows the same, with libmtmd's BF16 rows up to 2.5x that, with Q8_0 rows up to 7x. The BF16 mmproj is the
one to use: vit_cpu widens either file to fp32, so a Q8_0 file is no faster, only less accurate.

## Video

How clips are decoded into frames (ffmpeg's fps filter), how the prompt is laid out (Qwen3-VL's: Hugging Face's
processor, and llama.cpp's since #31619), reuse, limits, cost and live feeds: [SERVER.md](SERVER.md#video). To the
engine each frame or frame pair is an image (the same M-RoPE positions, so the engine needs nothing new):

- **Encoder:** a lone frame is a still image (the patch embedding's two temporal kernels summed); a pair puts the first
  frame through the first kernel and the second through the other (`vit_cpu` `encode_pair`, `mkv_frames_load`).
  Against an fp64 forward (`vision/vit_ref.py`, 3 pairs of 220 .. 880 tokens, on v1.0.0's pixels): vit_cpu 4.8e-6 ..
  1.2e-5, min row cosine 1.000000 (as for images); libmtmd 7.0e-3 .. 1.2e-2, 0.999.

## How it gets its speed

- **Weights stay in their GGUF k-quant encoding** (Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS, plus Q3_K / IQ3_S / IQ4_NL),
  read once per cycle regardless of T. Q6_K, Q8_0, IQ4_XS, IQ4_NL, Q3_K and IQ3_S are re-laid-out at load time (values
  unchanged) so every lane does aligned 16/8-byte loads; IQ4_XS indices become int8 weights through two `__byte_perm`
  table lookups per 4 bytes (llama.cpp's `get_int_from_table_16`).
- **Wide verify**: the main-pass phases run int8 tensor-core GEMMs over the re-laid-out weights (Q4_K, Q5_K, Q6_K and
  IQ4_XS in fragment order, every lane load one 16-byte LDG of contiguous bytes; Q8_0, IQ4_NL, Q3_K and IQ3_S in
  tile-major blocks; integer to float without I2F through a magic-number add), so the cost of a verify pass grows
  little from 1 to 8 rows.
- **dp4a GEMV with shared activations** (the matrices wide verify does not take: the hybrid types, the MTP block):
  activations are int8 (per-16/32 scales, as llama.cpp's q8_1), each warp streams 2-4 weight rows at once and reuses
  every shared-memory activation load across them, so T = 4 costs almost the same memory time as T = 1. Weight loads
  bypass L1 and are marked L2 evict-first.
- **No launches, few round trips**: activations are re-quantised by the producing phase (including the next RMS norm's
  weight), so consumers only async-copy (`cp.async`) them.
- **Gated-DeltaNet rollback by lazy replay**: the recurrent state is committed only through the surely-accepted token;
  accepted drafts are replayed from a small (k, v, g, beta) ring at the start of the next cycle, so rejected drafts cost
  no state snapshots or extra state traffic.
- **Split barrier before the DeltaNet core**: the 48 DeltaNet heads go to the first 48 blocks
  that finish the DeltaNet projections; they load the head's state and replay its accepted drafts before waiting for
  the rest. Bitwise exact; about +1% decode at 38k and 101.6k context.
- **Per-chunk waits before ffn_down**: ffn_down runs in four split-K chunks, and
  each chunk's blocks compute exactly the gate / up tiles that chunk reads, count them on the chunk's own counter and
  wait only for that, instead of a grid barrier over all blocks. Bitwise exact; about +0.5% decode.
- **No per-launch copy or barrier reset**: the kernel writes its control block
  to mapped host memory instead of a device-to-host copy per launch, the barrier counts carry over between launches
  instead of being zeroed, and new draft-vocabulary rows are uploaded asynchronously. Bitwise exact; about +1% decode
  on Linux and Windows, for 2 MiB more VRAM.
- **Attention**: split-K flash decoding with an online softmax over 32-position K/V tiles; the chunk boundaries depend
  on the context length only, so greedy output does not depend on the draft depth. On the row format ([KV
  cache](#kv-cache)) one kernel, `attn_core_row` in `attn_row.cuh`, serves every row count and context with both
  products on int8 tensor cores. It is a software pipeline with one barrier per tile: while the scores of tile j are
  computed, tile j - 1 goes through its softmax, tile j - 2 through P V, and the next tiles stream in through cp.async
  rings. Two groups of four warps take turns at the scores and the softmax, and eight warps do P V. The fp16 cache keeps
  a simple loop with fp16 products (`attn_core_t`). A `-DMK_KV_OLD=1` build also has the pipelined kernels for a scale
  per 32 values (`attn_core_q8`, `attn_core_w48` and their low-bit forms).
- **MTP drafting on device**, with the draft lm_head restricted to 33,280 tokens (`draft_vocab_32k.bin`: open-jet's
  32,768 most frequent tokens, built by `tools/vocab_freq` from local code + docs whose list is not recorded, then the
  512 tokens the model emits most often outside them in spec-log captures of coding-agent, prose and Q&A replies,
  `tools/vocab_outputs.py`; on held-out requests of that traffic 87-98% of the tokens the model emits: 98% on
  coding-agent replies, 87% on prose and Q&A), plus the tokens of the current sequence that are missing from it, added
  on the fly (identifiers of pasted code; 4,095 rows for them: a conversation with more keeps the ones it used last, 512
  rows short of full so that the reply's words fit, and the engine says so once; with `--agents` each parallel slot
  keeps a list of its own, the base list then its own conversation's tokens). In a sampled reply the 8 best words of
  every verified row join it too (`MK_POLICY` key `feed`): a word the model weighed is often one it writes soon, which
  counts most in languages the fixed list covers badly. Such a word waits until no draft that led to it can be drawn
  again, since the draws are keyed by position ([Correctness](#correctness)), and leaves with the reply: a prefill
  builds that part of the list from the conversation's text alone, so a reused prefix drafts as the same prompt sent
  fresh. Verification always uses the full vocabulary, so this affects only the acceptance rate, never the output.
- **Sampling** keeps the 32 best logits of each verified row; a sampled draft is accepted with probability
  min(1, p / q') and a rejected position resampled from max(0, p - q') ([Correctness](#correctness)), which keeps the
  sampled distribution exact.
- **L2 warm-up**: before each barrier, blocks prefetch (evict-last) what their next latency-bound phase reads first
  (DeltaNet state, conv weights, norm weights, RoPE rows, first K/V tile).

## Prefill

A prompt (all but its last token) is processed in chunks of up to 2048 tokens (`MK_PF_CAP`) by ordinary kernel launches
(`prefill.cuh`), which leave exactly the state the megakernel expects (trunk and MTP K/V caches, committed DeltaNet
state, conv ring, hidden-state history); the last prompt token then goes through the megakernel, which produces the
first token and the first MTP drafts. The same path appends to a running conversation (`MKEngine::prefill` on a
non-empty sequence, e.g. the next user turn): it starts at the committed DeltaNet position and also re-feeds the last
emitted token and any accepted drafts not yet folded into the recurrent state. The earlier positions keep the rows the
decode kernels wrote, so the result can differ in the last bits from processing the whole conversation as one fresh
prompt ([Correctness](#correctness)), and at a near-tie in a token; exact reuse instead goes back to a checkpoint inside
the last prompt and prefills the reply again ([Server](#server)). The host queues each chunk's work before it waits for
the previous chunk, so the GPU does not idle between chunks (`MK_PF_SYNC=1`: wait for each chunk before queuing the
next); on Windows those waits use a high-resolution waitable timer, since a plain sleep ends at the next timer tick
(15.6 ms by default).

- **The scratch lies in the output layer's memory** (exact mode, `MK_PF_HEAD`). No prefill kernel reads the output
  layer, and the megakernel reads it 64 layers into its launch, so the chunk's buffers (231 KB per token) borrow its
  first rows instead of 307 MiB of their own (at a 1,280 chunk). `lent` lists the borrowed bytes, `lent_write` before a
  kernel writes them; the prompt's last chunk hands each buffer back as soon as its kernels are done with it
  (`lent_back`: a copy from page-locked memory on a stream of its own, behind an event), and `lent_ready`, before every
  megakernel launch, brings back what is left and has the launch wait for the copies. A cancelled or failed prefill
  hands nothing back itself: the next launch does. The last chunk's last FFN and its MTP part run in two row ranges
  each, the second one in the first one's buffers, so less is left to hand back at the end. `tests/test_lent_scratch.py`
  checks the order of every access on the traces of random prompts.
- **GEMMs on fp16 tensor cores straight from the k-quants** (`prefill_gemm.cuh`): 128 x 128 tiles (narrower token tiles
  for short prompts), software-pipelined through cp.async stages; weights stay in their GGUF blocks and are dequantised
  to fp16 in registers (exact small integers via the `0x6400` trick, then one fp16 scale and min per sub-block: the
  block's `d` times the sub-block's integer scale, rounded to fp16, exact only where a block has just its `d`, Q8_0 and
  IQ4_NL); activations are fp16 with the elements of each 16-group permuted so that a 4-byte weight word is directly an
  MMA A fragment. Products accumulate in fp16 over k = 128, then in fp32. Measured inside a 101.6k prefill: 89-105
  TFLOPS, 108-117 in isolation. FFN gate and up share one GEMM whose epilogue writes `silu(gate) * up` as the down
  projection's fp16 input. Stage hand-off per type: in the Q5_K and IQ4_NL GEMMs each warp copies the weight bytes of
  its own rows, so the block barrier covers only the activation tiles (one per two stages); Q6_K, Q3_K, IQ3_S and seven
  of the mixed-type gate / up pairs use per-stage mbarriers (copies two stages ahead) instead of the block barrier (both
  need four cp.async stages); the other kernels keep one block barrier per stage. Same products in the same order:
  bit-identical outputs.
- **DeltaNet in chunked (WY) form on tensor cores**: per 32-token chunk, `A = tril(beta K K^T)` with the gate decays,
  `T = (I + A)^-1` (forward substitution), then `U = T beta V - T beta gamma (K S)`, `O = gamma Q S + P U` and
  `S <- gamma_last S + K^T (decay U)`. A pre-pass (`pk_dn_tri`, a block per key head and chunk) forms the matrices
  that do not depend on the state (`T beta`, `T beta gamma`, `P`) for every chunk at once; the recurrence
  (`pk_dn_scan4`) then runs over the chunks. Value columns are independent, so a block owns (value head, 32 columns)
  and each of its 4 warps keeps its 128 x 8 slice of the state in fp32 MMA accumulators, turning it (and K S, U) into
  fp16 MMA operands in registers with `movmatrix`; gates are carried as log g, so tiny or zero gates are exact.
  `pk_dn_scan`, both in one kernel with the same arithmetic, scans the rows up to an off-grid checkpoint.
- **Attention**: causal flash attention over the KV cache on tensor cores (`prefill_attn.cuh`). A block takes 16 query
  positions of one KV head (6 q heads x 16 rows); two warps per q head split S by key positions and P V by head-dim
  halves, so 12 warps keep 64 fp32 accumulators each and K / V of the next phase load during the MMAs. P V accumulates
  in fp16 per 32-position tile, then in fp32. The q-tiles of the last, partial wave are split along the keys and merged.
  That is the fp16 cache's form (`pk_attn2`). On the row format (`pk_attn9r` in `prefill_row.cuh`) both products run on
  int8 tensor cores, two tiles per step: a score is one int32 sum over the 256 values of a row, and the next step's K
  and V are converted beside the score products, which leave the other units idle. A `-DMK_KV_OLD=1` build has
  `pk_attn9` for a scale per 32 values. With `MK_EXACT=1` the attention works on absolute key segments, so a row does
  not depend on where its chunk starts; on a slot with a KV window ring (presets D, F) it also runs a chunk in pieces
  that end at multiples of 640 positions, as decode launches end, so that the ring still holds the window of each
  piece's first rows when they read it (about 2.4 attention launches per 1,024-token chunk).

## Limitations

- Specialised to this model's shapes (27B) and the weight types under [The GGUF](#the-gguf) (tested: unsloth's Q4_K_M
  and UD-Q4_K_XL); the loader rejects any other model or type. Tuned and tested on sm_86 (RTX 3090), a build an RTX 4090
  runs too; builds for sm_89 and sm_120 are untested. `make` builds for one architecture, the installed GPU's (`make
  ARCH=sm_89` to override).
- More than 4 drafts needs the q8 KV cache (`--kv q8`; low-bit `MK_KV` presets are fine).
- The decode kernel runs one block per SM and needs at least 80 SMs for more than 4 drafts (50 for up to 4): the
  engine refuses a smaller GPU at load, naming the requirement (an RTX 3090 has 82). On a GPU with more than 128 SMs it
  runs 128 blocks.
- Sampling supports temperature, top-k (<= 32), top-p and min-p (llama.cpp's order), and presence / frequency
  penalties on the generated tokens (applied first; greedy too; exact under speculative verification: a verify row also
  counts the drafts before it); no repetition penalty.
- Text, images and video (no audio; images and clips as base64; video needs ffmpeg; Qwen-VL projectors only); one
  request at a time, or up to 4 text-only requests with `--agents`; several conversations are kept in host memory
  between requests ([SERVER.md](SERVER.md#the-conversation-cache)), and an edit re-prefills from the last checkpoint
  before it; no slot save / restore.

## Files

- `qwen38_mk.h` - the `MKEngine` API
- `qwen38_mk.cu` - the device code (the megakernel, its phases and the other kernels) and, at its end, the launchers
  and symbol copies the host side calls through `mk_launch.h`
- `qwen38_slots.cu` - the same source compiled as a second device module with one kernel, the megakernel of batched
  launches (two and more parallel slots); `qwen38_mk.cu`'s serves every launch of one sequence. ptxas's time and memory
  grow faster than the size of one kernel's call tree, so two kernels compile sooner than one with both. The module
  loads when slots open, and `mkl::` keeps its constants equal to the first one's from then on
- `mk_shared.cuh` - the structs, constants and build settings both sides use; the engine refuses a device object built
  with other settings, or for other GPU architectures, than its host files
- `engine_impl.h` - `MKEngine::Impl`, the engine's host-side state and methods, defined in `engine.cu` (launches,
  decode steps, policy, most of the API), `loader.cu` (the model load: repacks, re-encodes, the constructor),
  `prefill_host.cu` (the batched prefill's chunks and launches), `ck_pool.cu` (checkpoints), `host_store.cu` (side
  requests and parked conversations), `state_files.cu` (post-prefill state files, and a conversation's copy in the
  caller's buffers) and `lanes.cu` (parallel slots)
- `wv.cuh` - wide verify: the int8 tensor-core verify GEMM; `wv_dev.cuh` / `wv_host.cuh` - its load-time weight
  re-layout (kernels / host side)
- `kvrow.cuh` - the KV cache's row format; `attn_row.cuh` - decode attention on it; `mtp_attn.cuh` - the draft head's
  one-row attention and its list of context blocks
- `sketch.cuh` / `sketch.cu` / `sketch.h` / `sketch_dirs.h` - the output layer's sketch: its passes, the tables' build
  at load, what the host calls, the fixed directions ([SKETCH.md](SKETCH.md))
- `prefill.cuh` / `prefill_gemm.cuh` / `prefill_attn.cuh` / `prefill_row.cuh` - batched prefill kernels, their quantised
  fp16 GEMM and the prefill attention, `prefill_row.cuh` on the row format
- `loader.cuh` - the host side of the model load (read-ahead, reusable buffers); `gguf.h` - minimal mmap GGUF reader
- `capi.cpp` - C API (engine + libllama tokenizer + keep-warm) for `libqwen38mk.so`; `qwen38_mk_c.h` - its public
  header ([The C API](#the-c-api)); `host_pin.h` - every pinned host allocation, counted;
  `byte_ranges.h` - the output layer's bytes that hold prefill scratch
- `env_num.h` - the one reader of the numeric `MK_*` settings (whole parses, blanks taken, anything else refused);
  `load_checks.h` - the load's checks of what a model file declares besides tensor shapes; `copy_index.h` - lookup
  drafts' index of the sequence's tokens ([EXPERIMENTAL.md](EXPERIMENTAL.md)); `watchdog.h` - the watchdog's limits and
  clock; `card_mem.h` - a GPU's free memory as nvidia-smi shows it
- `server/mk_server.py` - the HTTP server's entry point: options and startup ([SERVER.md](SERVER.md));
  `scripts/serve.sh` / `scripts/serve.bat` - the launchers
- `server/mk_core.py` - `Server` (setup and state) and `SlotServer`; `mk_srv_cache.py`, `mk_srv_info.py`,
  `mk_srv_prompt.py`, `mk_srv_gen.py`, `mk_srv_keep.py` (saved conversations) - `Server`'s methods, as mixins
- `server/mk_think.py` - the thinking cap; `mk_speed.py` - the time per engine cycle an RTX 3090 needs, for the
  console's warning
- `server/mk_http.py`, `mk_gate.py` - the HTTP layer and the request gate; `mk_chat.py` - the chat request and reply;
  `mk_anthropic.py`, `mk_responses.py` - the other two APIs' translation to and from them
- `server/mk_engine.py`, `mk_media.py`, `mk_template.py`, `mk_slots.py` - the engine's binding, image and video input,
  chat templates, the slot scheduler; `mk_limits.py`, `mk_log.py`, `mk_errors.py` - shared by the others;
  `mk_screen.py` - the console's [full-screen view](SERVER.md#the-full-screen-view) (`scripts/console_demo.py` shows it
  on made-up requests, without a model or a GPU)
- `main.cu` - CLI (tokenization via libllama)
- `compat_win32.h` / `.cpp`, `vision/win32.h` / `.cpp`, `build.ps1` - the native Windows build
- `draft_vocab_32k.bin` - MTP draft-head token subset (int32 ids)
- `tools/vocab_freq.cpp` - builds a draft vocabulary from a list of text files
- `tools/llama_ref.cpp` / `logit_stats.h` - llama.cpp's next-token distributions and the comparison with them (KL
  divergence, perplexity, top-token agreement)
- `vision/mk_vision.{h,cpp}` - the CPU vision encoder's C API (`libqwen38vision.so`): image decoding, video frames and
  frame pairs, backends
- `vision/vit_cpu.{h,cpp}` - the vision tower in fp32 with AVX2 / FMA kernels (the `cpu` backend)
- `vision/mkv_cli.cpp` - encodes images from the command line (grid, time, rows)
- `vision/mkv_test.cpp` - test: the C API on the CPU with a tower it writes itself (sizes refused before a decode,
  frames, rows the same at any thread count; `make tools/mkv_test`, the gate's benches leg)
- `vision/vit_check.cpp` - test: vit_cpu against libmtmd (pixels, rows, times; `--pair`: video frame pairs);
  `vision/vit_ref.py` - the fp64 reference; `vision/hf_ref.py` - Hugging Face transformers' tower and M-RoPE positions
  (orientation and layout)
- `tools/vision_ref.cpp` - llama.cpp's distributions for an image prompt + the image rows it fed (`--kld-images`)
- `bench/` - benchmarks ([BENCHMARKS.md](BENCHMARKS.md#reproducing)); `tests/` - the CPU tests (no GPU needed): the
  server on fake engines, engine host code cut out of the sources into small libraries, the GGUF parser's fuzzer, the
  launchers and build scripts
