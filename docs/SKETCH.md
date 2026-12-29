# The 1-bit sketch of the output layer

The output layer has 248,320 rows of 5,120 weights, 1 GB. The main model needs about 20 of the products per token, the draft head 1 to 20.
A sketch keeps a few hundred bytes of signs and factors per row instead of 4,200. A pass over it estimates every product; the rows that
can matter are then scored exactly, with the full pass's own arithmetic, so a served value has the same bits.

Code: `sketch.cu` (builds the tables at load), `sketch.cuh` (the passes), `mk_shared.cuh` (layouts and constants, `SK_*` and `SD_*`).
Switches: `MK_DRAFT_SK`, `MK_HEAD_SK`, policy keys `dsk`, `msk` ([CONFIGURATION.md](CONFIGURATION.md)).

- **Draft head** (`sk_draft_head`): a table of the draft vocabulary, 344 bytes a row (11 MiB). The best 8 estimates of each block are scored exactly.
  A draft may be any token, so nothing needs a proof.
- **Main head** (`sk_head_open`, `sk_head_round`): a table of every row, one bit per weight, 696 bytes a row (165 MiB). Every row whose upper bound
  reaches a threshold is screened on int8 activations, and those that come near it are scored exactly, on [two int8 digits](#two-digits). The chance
  that a served row misses a word it needs is below 1e-12, by the proof below.

## The draft head's table

Per 512 weights of a row (less the mean row) the signs of 256 projections. The 256 directions lie in the part of the 512 dimensions in which the head's own
rows have most of their energy (`subspace256`: the square of the rows' second-moment matrix on random directions), turned at random. The estimate is
<c, h> + sum_b g_b <s_b, h_b P_b>, with g_b = |y|^2 / (sum of |y|) for the projections y. Its error is about 1.9 logits, against 1.65 with
all 640 bytes of signs, and loses no drafts: the best 8 of each block's 400 rows hold 98.8% of the target's probability or more.

## The main head's table

w: a row of the layer. c: the mean row. u_1 .. u_8: eight fixed directions (`sketch_dirs.h`). R_1 .. R_20: random rotations, one per 256 weights,
drawn once from a fixed seed, uniformly (Haar: the QR factor of independent normals).

1. cf_j = <w - c, u_j>, v = w - c - sum_j cf_j u_j.
2. Per block b of 256: y = v_b R_b, s = the signs of y, l1 = the sum of |y|, g = |v_b|^2 / l1.
3. Kept: s (32 bytes a block), g (fp16), per direction the coefficient d_j = cf_j + <v, u_j> - sum_b g_b <s_b, u_jb R_b> (int8 times one step per row), the
   bound's number rho.

For an activation row h (both int8 digits, as the exact kernels read it) the estimate is

    E = <c, h> + sum_j d_j <u_j, h> + sum_b g_b <s_b, h_b R_b>

With H_j = <u_j, h> and h' = h - sum_j H_j u_j this is <c, h> + sum_j (cf_j + <v, u_j>) H_j + sum_b g_b <s_b, h'_b R_b>, while the exact product is
<w, h> = <c, h> + sum_j (cf_j + <v, u_j>) H_j + <v, h'>. So E is wrong only by how well the last sum estimates <v, h'>. The directions need no projection of the
activations before the rotation: their part of the estimate is a constant of the row and sits in d_j.

## The bound

**One block.** Fix v_b and h'_b and let R_b be random. Turning R_b around v_b (any rotation that leaves v_b in place, applied first) changes neither v_b R_b nor the
signs s nor g. So, given y = v_b R_b, the part of h'_b orthogonal to v_b arrives in a uniformly random direction of the 255 dimensions orthogonal to y.
Split s = (l1 / |v_b|^2) y + s'. Then

    g <s, h'_b R_b> = <v_b, h'_b> + g <s', h'_b R_b>,   |s'|^2 = 256 - l1^2 / |v_b|^2

and the second term is g |s'| |h'_b orthogonal| X, X one coordinate of a uniform unit vector in 255 dimensions: mean 0 and E exp(t X) <= exp(t^2 / 510), since its even
moments are below those of a normal variable of variance 1 / 255.

**All blocks.** The R_b are independent. With A_b = |v_b|^2 (256 |v_b|^2 / l1^2 - 1) the error of E is sub-Gaussian with

    V = sum_b A_b |h'_b|^2 / 255 <= |A|_2 H^2 / 255,   H = (sum_b |h'_b|^4)^(1/4)   (Cauchy-Schwarz)

    P(<w, h> - E > z H sqrt(|A|_2 / 255)) <= exp(-z^2 / 2)

rho holds z = `SK_Z` = 7.9 of them, a chance of 2.8e-14. A row whose result hangs on K values needs sqrt(2 ln(K 1e12)): 7.43 for greedy, 7.83 for top_k 20, 7.89 for 32
(`skm_zf` scales H; the part of rho that is no multiple of z, at most `SK_DET` of it, stays whole).

**A served row.** The result of a row is a function of its K best values, K = top_k (at most 32; greedy: 1). A round screens every row whose bound reaches the threshold
th and scores those near it on [both digits](#two-digits). If none of the K best rows with a value at or above th has a bound below th, all of them
are known, and `skm_closed` accepts only if what is known fixes the kept count whatever the rest is below th (if they do not, another round runs with a lower threshold; the bounds hold for all rounds at once). The chance that one of the
K rows breaks its bound is at most K exp(-z^2 / 2) = 1e-12. The other 248,288 rows cannot change the result, so
they do not enter.

**Why the row may not depend on the rotations, and does not.** The bound needs w and h fixed before R is drawn. w is the model. h depends on the tokens before it, and the
served tokens do not depend on R: greedy text is a function of the prompt; sampled text has the model's own distribution for any drafts (speculative sampling
is exact for every draft head), so it is independent of R even if the drafts were not (they read a table of other random numbers). Rows behind a rejected draft do depend on R, and are never
served.

A year of decoding without a pause is about 5e9 rows: the chance of one wrong row in it is below 0.5%.

## Two digits

Decode rounds the inputs of its weight products to int8, one step per 32 values. In front of the output layer it keeps what the rounding leaves over as a
second int8 number, in 1/128 of the step (`digit2`), and a word's logit is the sum over both (`rows2`). The error that is left is below 1e-7 nats in every
row. With the first digit alone, a reply is 0.000013 nats further from the engine's [exact path](BENCHMARKS.md#against-the-engines-own-exact-path) on short prompts
and 0.000020 behind 4k to 38k tokens (mean KL, q8_0, 2026-12-27; on preset F 0.000012 and 0.000010).

Two digits for every row whose bound reaches the threshold would double the work of the longest step (in a launch of 8 tokens up to 40,000
rows at top_k 20 and top_p 0.95, up to 90,000 at top_k 32).
So the first digit screens. With e the second digit's part of the activation row,

    |<w, h> - <w, first digit>| = |<w, e>| <= |w| |e|   (Cauchy-Schwarz)

and `sk_dist` is that distance with the layer's largest |w| (`sk_wmax`, from the table's build), times the norm scale, plus 0.01 for the rounding of the two sums:
about 0.9 logits, while the second digit moves a logit by 0.013 (standard deviation) and by about 0.1 at most. Only a word whose screened logit lies within the distance of
the threshold is scored on both digits (`sk_exact`): 4 to 9 per activation row when greedy, 25 to 50 at top_k 20 and top_p 0.95, 80 to 120 at top_k 32. No chance is
involved, so nothing is added to the proof above. A screened value never enters a list; it only helps to set a threshold, which the exact values then
confirm, or another round lowers it.

The full pass reads both digits of every row (8 tokens at most fit shared memory; 16 rows take two passes). The draft heads read the first digit.

## The kernels' own rounding

Each step adds to the bound or is taken away exactly. rho is per row of the layer, H, C and m per activation row; the bound the kernel compares is

    B = (E + H rho + C) m   (m: the row's norm scale; B is a true logit)

| step | what it does to the bound | where |
|---|---|---|
| the turned activations are 8-bit | rounded at random (`sk_unif`, by position), mean error 0, range one step: Hoeffding, variance at most step^2 / 4 per value. 64 g^2 step^2 per block joins A_b; the step follows \|h_b\| before the directions are taken out, so it counts four times (`SK_VDITH`) and H grows if a block needs more | `k_build`, `sk_head_open` |
| values past 5 standard deviations are cut off | what is cut is summed (`SKA_CL`): C += (largest g) x sum | `sk_rotate`, `sk_head_open` |
| signs of values near 0 | y is computed in fp32; below 1e-5 \|v_b\| it is computed again in fp64, so s is the sign of the exact value (a value of 0 to fp64: rho = infinity, the row is always scored) | `k_build` |
| g is fp16 | relative error at most 2^-11, on the signal as well: rho += 6e-4 (sum_b \|v_b\|^(4/3))^(3/4), and z x 1.0005 | `k_build` |
| the rotation table is fp16 | R + F with a spectral norm of F below `SK_RERR` = 5e-4 (tests/test_sketch.py bounds it for the 20 tables): rho += 16 x 5e-4 (sum_b g_b^(4/3))^(3/4) | `k_build` |
| d_j is int8 | error at most half a step each: rho += step / 2 x `SK_S1`, with sum_j \|H_j\| <= `SK_S1` H (H is raised if not) | `k_build`, `sk_head_open` |
| the directions are fp16, not quite orthonormal | none: every formula above holds for any u_j; <v, u_j> is part of d_j, \|h'_b\|^2 uses their products inside each block (`SK_GRAM`) | |
| \|h'_b\|^2 is a difference of larger numbers | + 1e-5 \|h_b\|^2 | `sk_head_open` |
| fp32 sums of E | its terms sum to at most about 1,200 in absolute value (popcounts weighted up to 128), some 30 roundings of 2^-24 each: below 0.003 | C holds 0.02 logits |
| fp32 sums of the exact kernel | what counts is the value the exact kernel computes, not <w, h>: its terms sum to at most about 1,000 in absolute value, some 30 roundings: below 0.002 | in the same 0.02 |
| rho is fp16, B a byte | rounded up: B to the next fifth of a logit (`SKM_Q`), 255 for 51 and more. A row passes if its byte is at least floor(5 th). A threshold below half a logit (`SKM_LOW`) takes the full pass | `k_build`, `sk_head_open` |
| the kept count from known values | `cand_probs` compares running sums in fp32; `skm_theta` and `skm_closed` keep 1e-4 of distance from top_p | `SKM_SL` |

(sum_b x_b |h'_b| <= (sum_b x_b^(4/3))^(3/4) H by Hoelder's inequality: this is how the per-block errors become numbers of the row alone.)

## What a round does not cover, and what then runs

- **Penalties** lower logits: the bound of the plain logit stays a bound. Negative ones raise them: the launch takes the full pass.
- **No finite logit** (NaN activations), more than 512 values at or above a threshold, or a 5th further round: the full pass, which reports the error.
- **top_p 1 without min_p** needs the K best values: the threshold is the K-th best screened value less 0.05 (`SKM_SCR`). More rows are scored, nothing else changes.
- **Scoring, prompts**: the full pass.
- **Parallel slots** (`--agents`) run the same bounds and rounds over the rows of all slots, up to 16 in one pass, each row with its slot's sampling and its own
  threshold (`skb_open`, `skb_round`). A row of a greedy slot stands beside sampled ones; rows that belong to no slot ask for nothing.
- **The draft vocabulary** is fed the best 8 words of each sampled row (policy `feed`): a round is settled only when 8 exact values reach the threshold, so these are complete
  too and a seed's reply is the same with and without the sketch.
- **Ties**: equal logits keep the order of the full pass, through a key that says where that pass would meet the row. Greedy, the best is the largest
  logit after the final norm scale and, among equal ones, the lowest token id, in the full pass, in every sketch and in the lists of a sampled launch.
