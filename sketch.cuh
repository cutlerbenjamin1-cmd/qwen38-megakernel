// The output heads on the 1-bit sketches of output.weight (mk_shared.cuh: the tables' and the turned rows' layouts; sketch.cu
// builds the tables; docs/SKETCH.md). A pass over a sketch estimates every row's logit from 696 bytes (the draft head's: 344)
// instead of 4,200; the rows that can matter are then scored with lm_head's own arithmetic. Included by qwen38_mk.cu after
// lm_head, inside its namespace.
//
// The estimate of <w, h>: <c, h> + sum_j coef_j <u_j, h> + sum_b g_b <signs_b, h_b R_b>, h = the activations as the exact kernels
// read them (before the row's norm scale): both int8 digits for the main head, the first for the draft heads.
//
// Most of this code runs once per launch or draft step from a cold instruction cache: loops, not unrolled copies, outside the tile
// loops.

// -DMK_SK_DELAY=1 (tests): a warp waits 40 us right before it writes what another block (SKW_SUM: another warp) reads: SKW_ROT the turned
// rows, SKW_BEST a block's best, SKW_TH the thresholds, SKW_PUT the values handed over, SKW_CAND the candidates, SKW_DBEST and SKW_DLSE the
// draft head's best rows and sums, SKW_SUM the main head's scalars. ModelW::sk_delay: the points (bits) that wait. A hand-over that does
// not cover the write shows as another result.
enum { SKW_ROT = 1, SKW_BEST = 2, SKW_TH = 4, SKW_PUT = 8, SKW_CAND = 16, SKW_DBEST = 32, SKW_DLSE = 64, SKW_SUM = 128 };
// benches (SKM_STATS): thread 0's time at step k of this block, [k][block] at g_sk_t
#ifdef SKM_STATS
__device__ unsigned long long * g_sk_t;
__device__ __forceinline__ void sk_mark(int k) {
    if (threadIdx.x == 0 && g_sk_t) g_sk_t[k * 128 + blockIdx.x] = gtimer();
}
#else
__device__ __forceinline__ void sk_mark(int) {}
#endif
__device__ __forceinline__ void sk_wait(int point, bool here) {
#if MK_SK_DELAY
    if (here && (cW.sk_delay & point)) {
        const unsigned long long t = gtimer();
        while (gtimer() - t < 40000ull) {}
    }
#endif
}

// (d[0], d[1]: tile row lane / 4 against planes 2 (lane % 4), + 1; d[2], d[3]: row lane / 4 + 8)
__device__ __forceinline__ void mma_b1(int (&d)[4], const uint4 & a, const uint2 & b) {
    asm("mma.sync.aligned.m16n8k256.row.col.and.popc.s32.b1.b1.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0));
}

// The random rounding of a turned value (sk_rotate, the main head): a uniform number of the row's position and the value's index
__device__ __forceinline__ float sk_unif(unsigned pos, unsigned i) {
    unsigned x = (pos * 5120u + i) * 0x9E3779B1u ^ 0x5B4C9A3Du;
    x = (x ^ (x >> 15)) * 0x2C1B3C6Du;
    x = (x ^ (x >> 12)) * 0x297A2D39u;
    x ^= x >> 15;
    return (float) (x >> 8) * (1.f / 16777216.f);
}

// the warp's 32 8-bit values v (lane o: value 32 w + o of 256-block b) as bit planes of row t's planes at pl, and their sum to *x
__device__ __forceinline__ void sk_planes(int v, int b, int w, uint8_t * pl, float * x) {
    const int lane = threadIdx.x & 31;
    unsigned pw = 0;
#pragma unroll 1
    for (int p = 0; p < 8; p++) {
        const unsigned m = __ballot_sync(0xffffffffu, (v >> p) & 1);
        if (lane == p) pw = m;
    }
    int s = v;
#pragma unroll 1
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane < 8) reinterpret_cast<unsigned *>(pl + b * 256)[2 * (4 * lane + (w & 3)) + (w >> 2)] = pw;
    if (lane == 8) *x = __int_as_float(s);
}

// Final rows t0 .. t0 + T - 1 turned for the main head's sketch, into cB.skact rows D0 .. (a grid barrier before the readers), and their second
// digit into cB.p2 (as last_digits). One item = 32 of a 256-block's 256 values; two items per block at a time, 8 warps each, 4 values (and at most
// one of the block's products with c and the directions) per warp. The step of the 8-bit values is SK_CLIP standard deviations of a turned value /
// 127; the sum of what lies beyond it is kept (SKA_CL). They are rounded at random, up with the probability of their fraction, by numbers of the
// row's position pos(t) (the bound needs errors of mean zero). skip: the first `skip` blocks take no items.
template <int T, int D0 = 0, class Pos>
__device__ __noinline__ void sk_rotate(int t0, int skip, Pos pos) {
    static_assert(2 * T <= NW, "sk_rotate: a warp per item and row packs the planes");
    constexpr int NI = SK_NB * 8, NO = 5;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, half = warp >> 3, j = warp & 7;
    const int ng = gridDim.x - skip, bi = blockIdx.x - skip;
    if (bi < 0) return;
    int * const si = reinterpret_cast<int *>(smem);                      // [2][T][32] the 8-bit values
    float * const sc = reinterpret_cast<float *>(smem + 2 * T * 32 * 4); // [2][T][32] what clipping cut off
    float * const sh = reinterpret_cast<float *>(smem + 4 * T * 32 * 4); // [2][T][256] the items' 256-blocks, both digits, unit order
    for (int i0 = bi; i0 < NI; i0 += 2 * ng) {
        const int it = i0 + half * ng;
        if (it < NI) {
            const int k = threadIdx.x & 255;
            const Pos256 ps = pos256(it >> 3, k);
            int qp[T];
            float d[T];
#pragma unroll
            for (int t = 0; t < T; t++) qp[t] = digits_at(t0 + t, ps, &d[t]);
            sk_wait(SKW_ROT, blockIdx.x % 16 == 5);
#pragma unroll
            for (int t = 0; t < T; t++) {
                sh[(half * T + t) * 256 + k] = d[t] * (1.f / D2) * (float) (D2 * (int) (short) qp[t] + (qp[t] >> 16));
                if ((it & 7) == 0) __stcg(reinterpret_cast<signed char *>(p2_at(t0 + t, ps)), (signed char) (qp[t] >> 16));
            }
        }
        __syncthreads();
        if (it < NI) {
            const int b = it >> 3, w = it & 7, e = 8 * w + j;
            const __half * R = cW.sk_rot + (size_t) (b * SK_ROT + 32 * w + 4 * j) * 256 + 8 * lane;
            uint4 v[NO];
#pragma unroll
            for (int o = 0; o < NO; o++)
                v[o] = o < 4 ? *reinterpret_cast<const uint4 *>(R + o * 256)
                     : e <= SK_J ? *reinterpret_cast<const uint4 *>(cW.sk_rot + (size_t) (b * SK_ROT + 256 + e) * 256 + 8 * lane)
                                 : make_uint4(0u, 0u, 0u, 0u);
            float r[NO][8];
#pragma unroll
            for (int o = 0; o < NO; o++) {
                const unsigned a[4] = {v[o].x, v[o].y, v[o].z, v[o].w};
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&a[k]));
                    r[o][2 * k] = f.x;
                    r[o][2 * k + 1] = f.y;
                }
            }
#pragma unroll 1
            for (int t = 0; t < T; t++) {
                const float4 * const hs = reinterpret_cast<const float4 *>(sh + (half * T + t) * 256 + 8 * lane);
                const float4 h0 = hs[0], h1 = hs[1];
                const float h[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                float ss = 0.f, y[NO];
#pragma unroll
                for (int k = 0; k < 8; k++) ss += h[k] * h[k];
#pragma unroll
                for (int o = 0; o < NO; o++) {
                    y[o] = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; k++) y[o] += h[k] * r[o][k];
                }
#pragma unroll 1
                for (int x = 16; x > 0; x >>= 1) { // (the six sums over the warp, side by side)
                    ss += __shfl_xor_sync(0xffffffffu, ss, x);
#pragma unroll
                    for (int o = 0; o < NO; o++) y[o] += __shfl_xor_sync(0xffffffffu, y[o], x);
                }
                // (every warp of the block's 8 items has the same ss: the same sums in the same order)
                const float st = sqrtf(ss) * (SK_CLIP / 16.f / 127.f), inv = st > 0.f ? 1.f / st : 0.f;
                if (lane < 4) {
                    const float z = (lane == 0 ? y[0] : lane == 1 ? y[1] : lane == 2 ? y[2] : y[3]) * inv;
                    const float c = fminf(fmaxf(z, -127.f), 127.f), u1 = sk_unif((unsigned) pos(t), 256 * b + 32 * w + 4 * j + lane);
                    si[(half * T + t) * 32 + 4 * j + lane] = min((int) floorf(c + u1), 127);
                    sc[(half * T + t) * 32 + 4 * j + lane] = fabsf(z - c) * st;
                }
                float * const af = reinterpret_cast<float *>(cB.skact + (size_t) (D0 + t) * SK_ACT + SK_PLB) + b * SKA_N;
                if (lane == 4 && e == 0) af[SKA_D] = st;
                if (lane == 5 && e == 0) af[SKA_SS] = ss;
                if (lane == 6 && e <= SK_J) af[SKA_P + e] = y[4];
            }
        }
        __syncthreads();
        const int k = warp / T, t = warp - k * T, it1 = i0 + k * ng;
        if (k < 2 && it1 < NI) {
            const int b = it1 >> 3, w = it1 & 7;
            const float cl = wsum(sc[(k * T + t) * 32 + lane]);
            uint8_t * const ar = cB.skact + (size_t) (D0 + t) * SK_ACT;
            float * const af = reinterpret_cast<float *>(ar + SK_PLB) + b * SKA_N;
            sk_wait(SKW_ROT, warp == 1 && blockIdx.x % 16 == 5);
            sk_planes(si[(k * T + t) * 32 + lane], b, w, ar, af + SKA_X + w);
            if (lane == 9) af[SKA_CL + w] = cl;
        }
        __syncthreads();
    }
}

// The same for the draft head's sketch, into cB.skact rows of SD_ACT bytes: one item (32 of a 512-block's 256 values) per block, two values per
// warp, by int8 products; rounded to the nearest
template <int T>
__device__ __noinline__ void sd_rotate(const QBuf & q, int t0, int skip) {
    constexpr int NI = SD_NB * 8, NO = 3;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ng = gridDim.x - skip, bi = blockIdx.x - skip;
    if (bi < 0) return;
    float * const sy = reinterpret_cast<float *>(smem); // [T][33]: the values, the step
    for (int it = bi; it < NI; it += ng) {
        const int b = it >> 3, w = it & 7;
        {
            // lane l: 16 of the block's 512 inputs, one half (A or B) of a unit
            const int u = 8 * (2 * b + (lane >> 4)) + (lane & 7), part = (lane >> 3) & 1;
            const bool mean = warp == 0 && w == 0;
            const int o0 = b * SD_ROT + 32 * w + 2 * warp;
            const float * const sp = reinterpret_cast<const float *>(cW.sd_rot + SD_STEP);
            int4 r[NO];
            float so[NO];
#pragma unroll
            for (int o = 0; o < NO; o++) {
                const int i = o < 2 ? o0 + o : b * SD_ROT + 256;
                r[o] = o < 2 || mean ? *reinterpret_cast<const int4 *>(cW.sd_rot + (size_t) i * SD_K + 16 * lane) : make_int4(0, 0, 0, 0);
                so[o] = sp[i];
            }
#pragma unroll 1
            for (int t = 0; t < T; t++) {
                const size_t gu = (size_t) (t0 + t) * q.U + u;
                const int4 h = __ldcg(reinterpret_cast<const int4 *>(part ? q.xb : q.xa) + gu);
                const float d = __half2float(__ushort_as_half((unsigned short) (__ldcg(&q.meta[gu].x) >> (16 * part))));
                float y[NO], ss = d * d * (float) __dp4a(h.w, h.w, __dp4a(h.z, h.z, __dp4a(h.y, h.y, __dp4a(h.x, h.x, 0))));
#pragma unroll
                for (int o = 0; o < NO; o++) y[o] = d * (float) __dp4a(h.w, r[o].w, __dp4a(h.z, r[o].z, __dp4a(h.y, r[o].y, __dp4a(h.x, r[o].x, 0))));
#pragma unroll 1
                for (int x = 16; x > 0; x >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffu, ss, x);
#pragma unroll
                    for (int o = 0; o < NO; o++) y[o] += __shfl_xor_sync(0xffffffffu, y[o], x);
                }
                if (lane < 2) sy[t * 33 + 2 * warp + lane] = lane ? y[1] * so[1] : y[0] * so[0];
                if (lane == 2 && warp == 0) sy[t * 33 + 32] = sqrtf(ss) * (SK_CLIP / 16.f / 127.f);
                if (lane == 3 && mean) reinterpret_cast<float *>(cB.skact + (size_t) t * SD_ACT + SD_PLB)[b * SDA_N + SDA_C] = y[2] * so[2];
            }
        }
        __syncthreads();
        if (warp < T) {
            uint8_t * const ar = cB.skact + (size_t) warp * SD_ACT;
            float * const af = reinterpret_cast<float *>(ar + SD_PLB) + b * SDA_N;
            const float st = sy[warp * 33 + 32], v = st > 0.f ? sy[warp * 33 + lane] / st : 0.f;
            sk_wait(SKW_ROT, blockIdx.x % 16 == 5);
            sk_planes((int) rintf(fminf(fmaxf(v, -127.f), 127.f)), b, w, ar, af + SDA_X + w);
            if (lane == 9 && w == 0) af[SDA_D] = st;
        }
        __syncthreads();
    }
}

// the first lines of the tiles this block's warps read first, to L2 while the rows are turned
constexpr int SK_PFL = 16;
__device__ __forceinline__ void sk_pf(const uint8_t * tab, int tile, int nt, int lines = SK_PFL) {
    for (int i = tid_x(); i < NW * lines; i += NT) {
        const int w = i / lines, s = w * (int) gridDim.x + (int) ctaid_x();
        if (s < nt) pf_l2s(tab + (size_t) s * tile + 128 * (i - w * lines));
    }
}

// One tile (16 rows) of a sketch of NB 256-value blocks against T turned rows. pl: their planes, uint2 [T][NB][32]; cf: per row, block and lane of a
// tile row's four (factor of the popcounts, offset), float2 [T][NB][4]. a: this lane's part of the sums of tile rows lane / 4 and lane / 4 + 8 (the four
// lanes of a row have a quarter each). The factors g behind the signs: half2 [8 row pairs][NB, up to whole 16 bytes]
template <int NB, int T>
__device__ __forceinline__ void sk_codes(const uint8_t * p, const uint2 * pl, const float2 * cf, float (&a)[2][T]) {
    constexpr int GS = (NB * 4 + 15) / 16 * 16;
    const int lane = threadIdx.x & 31, ra = lane >> 2, c = lane & 3, s1 = c == 3 ? -2 : 2;
    zero_acc<T, 2>(a);
#pragma unroll(NB <= 12 ? 3 : 1)
    for (int i = 0; i < (NB + 3) / 4; i++) {
        const int4 g = ldw4(p + NB * 512 + ra * GS + 16 * i);
        int4 w[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
            if (4 * i + k < NB) w[k] = ldw4(p + (4 * i + k) * 512 + 16 * lane);
        const int gw[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (4 * i + k >= NB) break;
            const float2 gf = __half22float2(*reinterpret_cast<const __half2 *>(&gw[k]));
            const uint4 wu = make_uint4((unsigned) w[k].x, (unsigned) w[k].y, (unsigned) w[k].z, (unsigned) w[k].w);
#pragma unroll
            for (int t = 0; t < T; t++) {
                int d[4];
                mma_b1(d, wu, pl[(t * NB + 4 * i + k) * 32 + lane]);
                const float2 f = cf[(t * NB + 4 * i + k) * 4 + c];
                a[0][t] += gf.x * ((float) (d[0] + s1 * d[1]) * f.x + f.y);
                a[1][t] += gf.y * ((float) (d[2] + s1 * d[3]) * f.x + f.y);
            }
        }
    }
}
// sk_codes' (factor, offset) of one row and block from its step st and int sum x: est_b = g st (2 sum_p +-2^p popcount_p - x), lane c of a
// row's four holds planes 2 c, 2 c + 1, weights 4^c (1, +-2)
__device__ __forceinline__ void sk_coef(float2 * cf, float st, int x) {
#pragma unroll 1
    for (int c = 0; c < 4; c++) cf[c] = make_float2(st * (float) (2 << (2 * c)), -0.25f * st * (float) x);
}
// a tile row's sum over its four lanes
__device__ __forceinline__ float sk_sum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// (v, i) of the warp's largest v, the smallest i among equals
__device__ __forceinline__ void wargmax(float & v, int & i) {
#pragma unroll 1
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
}

// lane l's (v, key) sorted over the warp, best first (larger v, then smaller key); two sorted lists -> the best 32 of both. (Loops,
// not unrolled: they run in the last block's cold serial part)
__device__ __forceinline__ void skm_step(float & v, int & k, int d, bool low) { // low: this lane keeps the better of the pair
    const float ov = __shfl_xor_sync(0xffffffffu, v, d);
    const int ok = __shfl_xor_sync(0xffffffffu, k, d);
    if (low == tk_before(ov, ok, v, k)) {
        v = ov;
        k = ok;
    }
}
__device__ __forceinline__ void skm_sort(float & v, int & k) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int h = 1; h <= 16; h *= 2)
#pragma unroll 1
        for (int d = h; d >= 1; d >>= 1) skm_step(v, k, d, ((lane & d) == 0) != ((lane & (2 * h)) != 0 && h < 16));
}
__device__ __forceinline__ void skm_merge(float & v, int & k, float bv, int bk) {
    const int lane = threadIdx.x & 31;
    const float rv = __shfl_sync(0xffffffffu, bv, 31 - lane);
    const int rk = __shfl_sync(0xffffffffu, bk, 31 - lane);
    if (tk_before(rv, rk, v, k)) {
        v = rv;
        k = rk;
    }
#pragma unroll 1
    for (int d = 16; d >= 1; d >>= 1) skm_step(v, k, d, (lane & d) == 0);
}

// a further round's view of a hidden row: its known logits (v, k), complete down to th and sorted, then what the first round's screened values (sv, sk)
// say about the words below. One warp, lane i: the i-th best
__device__ __forceinline__ void skm_below(float & v, int & k, float th, float sv, int sk) {
    sv = fminf(sv, th);
#pragma unroll 1
    for (int o = 0; o < 32; o++)
        if (__shfl_sync(0xffffffffu, k, o) == sk) sv = -INFINITY; // (known)
    skm_sort(sv, sk);
    skm_merge(v, k, sv, sk);
}

// ---- the draft head ----
// a turned row in shared memory at SD_AT: planes uint2 [SD_NB][32], the blocks' scalars [SD_NB][SDA_N] as in cB.skact, then sk_codes'
// (factor, offset) float2 [SD_NB][4] and the row's product with the mean row; behind them the block's estimates
constexpr int SD_AT = 4096, SD_CF = SD_AT + SD_ACT, SD_MEAN = SD_CF + SD_NB * 4 * 8, SD_EST = (SD_MEAN + 4 + 127) / 128 * 128;
static_assert(U_D * 16 <= SD_AT && SD_EST + SKD_CAP * 4 <= SM_XB, "the sketch draft head's shared memory, below the B activations");
constexpr int SK_KEEP = 8;
constexpr float SKD_NEAR = 12.f; // rows more logits below the best than this are left out of a proposal (their share: e^-12 each)

// lm_head<1, .., LSE>'s results for one sequence's list cW.draft_ids, off row `row` of cB.qn and its turned copy in cB.skact row 0.
// The list's first cW.sk_draft rows are screened: a block estimates its tiles' rows and scores the SK_KEEP best of them exactly, on
// the rows of lm_head itself. The rows after them, the sequence's own words, are scored exactly as they stream. Returns true in the
// block that ends last: s_tok[0] = the best token, misc[LM_BEST] its true logit, misc[LM_LSE] the log-sum-exp over the list
// (estimates where there is no exact value), smp: the best 32 (value, id) within SKD_NEAR of the best in cand and at SM_CAND.
__device__ __noinline__ bool sk_draft_head(int row, int * s_tok, float2 * cand, bool smp, bool pen, float pres, float freq, int nx0) {
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    const SX sx = make_sx(sm, U_D);
    float * const m = misc(sm);
    float * const est = reinterpret_cast<float *>(sm + SD_EST);
    for (int i = tid; i < SD_ACT / 16; i += NT) cp_async16(sm + SD_AT + 16 * i, cB.skact + 16 * i);
    volatile int * const xts = reinterpret_cast<volatile int *>(m + LM_XT);
    if (pen && tid < MAXD - 1) xts[tid] = ((volatile Ctl *) cB.ctl)->tok[1 + tid];
    fill_xs<1>(cB.qn, row, true, sx, m); // (it waits for the copies above too, and has a barrier)
    const float2 * const cf = reinterpret_cast<const float2 *>(sm + SD_CF);
    if (warp == 0) {
        const bool in = lane < SD_NB;
        const float * const af = reinterpret_cast<const float *>(sm + SD_AT + SD_PLB) + (in ? lane : 0) * SDA_N;
        int x = 0;
#pragma unroll 1
        for (int k = 0; k < 8; k++) x += __float_as_int(af[SDA_X + k]);
        if (in) sk_coef(reinterpret_cast<float2 *>(sm + SD_CF) + 4 * lane, af[SDA_D], x);
        const float c = wsum(in ? af[SDA_C] : 0.f);
        if (lane == 0) *reinterpret_cast<float *>(sm + SD_MEAN) = c;
    }
    __syncthreads();
    sk_mark(0);
    const Mat head = cW.head;
    const bool q8 = !MK_DEV && head.type == T_Q8_0;
    const int * const ids = cW.draft_ids;
    const int nb = cW.sk_draft, nt = (nb + 15) / 16, np = (cW.head_d.N - nb) / 2; // screened rows, their tiles, pairs of own words
    // sequence s: tiles 0 .. nt - 1, then the pairs; s goes to warp s mod nwarps, so it is its block's item s / G
    const int nkt = (nt - (int) blockIdx.x + G - 1) / G, nk = (nt + np - (int) blockIdx.x + G - 1) / G;
    // the penalised true logit of a row sum (as lm_head's)
    const auto val = [&](float a, int id) {
        if (!pen) return a * m[0];
        int e = __ldcg(cB.pcnt + id);
        for (int i = 0; i < nx0 && i < MAXD - 1; i++) e += xts[i] == id;
        return pen_logit(a, m[0], e, pres, freq);
    };
    for (int s = gwarp(); s < nt + np; s += nwarps()) {
        const int k = s / G;
        if (s < nt) {
            float a[2][1];
            sk_codes<SD_NB, 1>(cW.sd + (size_t) s * SD_TILE, reinterpret_cast<const uint2 *>(sm + SD_AT), cf, a);
            const float c = *reinterpret_cast<const float *>(sm + SD_MEAN), e0 = (sk_sum4(a[0][0]) + c) * m[0], e1 = (sk_sum4(a[1][0]) + c) * m[0];
            const int r = 16 * s + (lane >> 2);
            if ((lane & 3) == 0) {
                est[16 * k + (lane >> 2)] = r < nb ? e0 : -INFINITY;
                est[16 * k + (lane >> 2) + 8] = r + 8 < nb ? e1 : -INFINITY;
            }
        } else {
            const int r = nb + 2 * (s - nt), p0 = __ldg(ids + r), p1 = __ldg(ids + r + 1);
            const uint8_t * rp[2] = {head.w + (size_t) p0 * head.rb, head.w + (size_t) p1 * head.rb};
            const __half * dp[2] = {head.d + (size_t) p0 * head.nd, head.d + (size_t) p1 * head.nd};
            float a[2][1];
            zero_acc<1, 2>(a);
            if (q8) rows_t<1, 5, 2, T_Q8_0>(rp, dp, sx, a);
            else rows_t<1, 5, 2, T_Q6K>(rp, dp, sx, a);
            wsum_acc<1, 2>(a);
            const float v0 = val(a[0][0], p0), v1 = val(a[1][0], p1);
            if (lane == 0) {
                est[16 * nkt + 2 * (k - nkt)] = v0;
                est[16 * nkt + 2 * (k - nkt) + 1] = v1;
            }
        }
    }
    __syncthreads();
    sk_mark(1);
    const int ne = 16 * nkt + 2 * (nk - nkt);
    // each warp's two best of its sixteenth of the entries, then the SK_KEEP best of the block's 32: warp w takes rank w
    float2 * const bw = reinterpret_cast<float2 *>(m + 16); // [32] (estimate, entry), then the warps' exact (value, id)
    {
        float bv = -INFINITY, cv = -INFINITY; // (the lane's two best)
        int bi = 1 << 30, ci = 1 << 30;
        for (int i = warp + NW * lane; i < ne; i += NW * 32) {
            const float v = est[i];
            if (v > bv) {
                cv = bv;
                ci = bi;
                bv = v;
                bi = i;
            } else if (v > cv) {
                cv = v;
                ci = i;
            }
        }
        float v1 = bv;
        int i1 = bi;
        wargmax(v1, i1);
        if (bi == i1) {
            bv = cv;
            bi = ci;
        }
        wargmax(bv, bi);
        if (lane == 0) bw[2 * warp] = make_float2(v1, __int_as_float(i1));
        if (lane == 1) bw[2 * warp + 1] = make_float2(bv, __int_as_float(bi));
        __syncthreads();
        float v = -INFINITY;
        int id = -1, en = -1;
        if (warp < SK_KEEP) {
            const float2 e = bw[lane];
            int rank = 0;
#pragma unroll 8
            for (int k = 0; k < 32; k++) {
                const float2 o = bw[k];
                rank += o.x > e.x || (o.x == e.x && k < lane);
            }
            const int src = __ffs(__ballot_sync(0xffffffffu, rank == warp)) - 1;
            en = __float_as_int(__shfl_sync(0xffffffffu, e.y, src));
            if (en < ne && en >= 16 * nkt) { // (an own word: its value is exact)
                const int s = blockIdx.x + (nkt + ((en - 16 * nkt) >> 1)) * G;
                v = __shfl_sync(0xffffffffu, e.x, src);
                id = ids[nb + 2 * (s - nt) + (en & 1)];
            } else if (en < ne) {
                id = ids[16 * (blockIdx.x + (en >> 4) * G) + (en & 15)];
                const uint8_t * rp[1] = {head.w + (size_t) id * head.rb};
                const __half * dp[1] = {head.d + (size_t) id * head.nd};
                float a[1][1];
                zero_acc<1, 1>(a);
                if (q8) rows_t<1, 5, 1, T_Q8_0>(rp, dp, sx, a);
                else rows_t<1, 5, 1, T_Q6K>(rp, dp, sx, a);
                wsum_acc<1, 1>(a);
                v = val(a[0][0], id);
            }
        }
        __syncthreads(); // (every warp has read the block's 32)
        sk_mark(2);
        if (lane == 0 && warp < SK_KEEP) {
            if (id >= 0) est[en] = v;
            bw[warp] = make_float2(v, __int_as_float(id));
            sk_wait(SKW_DBEST, warp == 3 && blockIdx.x % 16 == 7);
            cB.blk_best[(size_t) blockIdx.x * SK_KEEP + warp] = make_float2(v, __int_as_float(id));
        }
    }
    __syncthreads();
    { // the block's (max, sum of exp)
        float mx = lane < SK_KEEP ? bw[lane].x : -INFINITY;
        mx = wmax(mx);
        float s = 0.f;
        for (int i = tid; i < ne; i += NT) s += __expf(est[i] - mx);
        s = wsum(s);
        if (lane == 0) m[LM_WLSE + warp] = s;
        __syncthreads();
        if (warp == 0) {
            float t = lane < NW ? m[LM_WLSE + lane] : 0.f;
            t = wsum(t);
            sk_wait(SKW_DLSE, blockIdx.x % 16 == 9);
            if (lane == 0) cB.blk_lse[blockIdx.x] = make_float2(mx, t);
        }
    }
    __syncthreads();
    int * const s_last = reinterpret_cast<int *>(m + LM_LAST);
    if (tid == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cB.cnt) : "memory");
        s_last[0] = old == gridDim.x - 1;
    }
    __syncthreads();
    sk_mark(3);
    if (!s_last[0]) return false;
#if MK_PROFILE
    sub_stamp(0);
#endif
    // the last block: the sum on warp NW - 1; the blocks' best rows, those near the best put together in shared memory, sorted by 32s
    // and merged pairwise
    constexpr int NE = (MK_MAX_GRID * SK_KEEP + NT - 1) / NT;
    float2 * const ls = reinterpret_cast<float2 *>(sm); // (value, id)
    int * const ctr = reinterpret_cast<int *>(m) + 16;
    float2 e[NE];
#pragma unroll
    for (int k = 0; k < NE; k++) {
        const int i = tid + k * NT;
        e[k] = i < G * SK_KEEP ? __ldcg(cB.blk_best + i) : make_float2(-INFINITY, __int_as_float(-1));
    }
    if (warp == NW - 1) {
        constexpr int NL2 = (MK_MAX_GRID + 31) / 32;
        const float dch = __ldcg(&cB.ctl->dchain);
        float2 l[NL2];
#pragma unroll
        for (int k = 0; k < NL2; k++) l[k] = lane + 32 * k < G ? __ldcg(cB.blk_lse + lane + 32 * k) : make_float2(-INFINITY, 0.f);
        float mx = -INFINITY, t = 0.f;
#pragma unroll
        for (int k = 0; k < NL2; k++) mx = fmaxf(mx, l[k].x);
        mx = wmax(mx);
#pragma unroll
        for (int k = 0; k < NL2; k++) t += l[k].y * __expf(l[k].x - mx);
        t = wsum(t);
        if (lane == 0) {
            m[LM_LSE] = mx + __logf(t);
            m[LM_DCH] = dch;
        }
    }
    float v = -INFINITY;
    int id = 1 << 30;
#pragma unroll
    for (int k = 0; k < NE; k++)
        if (e[k].x > v || (e[k].x == v && __float_as_int(e[k].y) < id)) {
            v = e[k].x;
            id = __float_as_int(e[k].y);
        }
    wargmax(v, id);
    float2 * const wb = reinterpret_cast<float2 *>(m) + 16; // [NW] the warps' best
    if (lane == 0) wb[warp] = make_float2(v, __int_as_float(id));
    if (tid == 0) ctr[0] = 0;
    __syncthreads();
    v = wb[lane & 15].x;
    id = __float_as_int(wb[lane & 15].y);
    wargmax(v, id);
    const float best = v;
    if (tid == 0) {
        m[LM_BEST] = v;
        s_tok[0] = v > -INFINITY ? id : 0; // (no finite logit: token 0, as lm_head's)
    }
    if (smp) {
#pragma unroll
        for (int k = 0; k < NE; k++)
            if (e[k].x >= best - SKD_NEAR) ls[atomicAdd(ctr, 1)] = e[k];
        __syncthreads();
        const int n = ctr[0], nl = (n + 31) / 32;
        // (the order of equal values: by id, whatever order the atomics gave)
#pragma unroll 1
        for (int w = warp; w < nl; w += NW) {
            const float2 q = 32 * w + lane < n ? ls[32 * w + lane] : make_float2(-INFINITY, __int_as_float(-1));
            v = q.x;
            id = __float_as_int(q.y);
            skm_sort(v, id);
            __syncwarp();
            ls[32 * w + lane] = make_float2(v, __int_as_float(id));
        }
        __syncthreads();
#pragma unroll 1
        for (int d = 1; d < nl; d *= 2) {
#pragma unroll 1
            for (int a = 2 * d * warp; a + d < nl; a += 2 * d * NW) {
                const float2 x = ls[32 * a + lane], y = ls[32 * (a + d) + lane];
                v = x.x;
                id = __float_as_int(x.y);
                skm_merge(v, id, y.x, __float_as_int(y.y));
                __syncwarp();
                ls[32 * a + lane] = make_float2(v, __int_as_float(id));
            }
            __syncthreads();
        }
        if (warp == 0) {
            const float2 q = n > 0 ? ls[lane] : make_float2(-INFINITY, __int_as_float(-1));
            cand[lane] = q;
            reinterpret_cast<float2 *>(sm + SM_CAND)[lane] = q;
        }
    }
    if (tid == 0) *cB.cnt = 0;
    __syncthreads();
    sk_mark(4);
#if MK_PROFILE
    sub_stamp(1);
#endif
    return true;
}

// ---- the main head ----
// a block's copy of T turned rows in shared memory at `at`: planes uint2 [T][SK_NB][32], then sk_codes' (factor, offset) float2
// [T][SK_NB][4], then the products with c and the directions, float [T][1 + SK_J]. aux: room for the rows' scalars, float
// [T][SK_NB][SKA_N] (the caller may read them until its next barrier). sk_fill_copy issues the copies (the caller commits, waits, and
// has a barrier), sk_fill_sum makes the rest from them (a barrier before the readers)
constexpr int SK_CFB = SK_NB * 4 * 8;
constexpr int sk_sm_bytes(int T) { return T * (SK_PLB + SK_CFB + (1 + SK_J) * 4); }
template <int T>
__device__ __forceinline__ void sk_fill_copy(uint8_t * at, uint8_t * aux) {
    for (int i = threadIdx.x; i < T * SK_ACT / 16; i += NT) {
        const int t = i / (SK_ACT / 16), k = i - t * (SK_ACT / 16);
        cp_async16(k < SK_PLB / 16 ? at + (t * (SK_PLB / 16) + k) * 16 : aux + (t * ((SK_ACT - SK_PLB) / 16) + k - SK_PLB / 16) * 16,
                   cB.skact + (size_t) i * 16);
    }
}
template <int T>
__device__ __forceinline__ void sk_fill_sum(uint8_t * at, const uint8_t * aux) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp >= T) return;
    const bool in = lane < SK_NB;
    const float * const af = reinterpret_cast<const float *>(aux) + (warp * SK_NB + (in ? lane : 0)) * SKA_N;
    const float st = af[SKA_D];
    int x = 0;
#pragma unroll 1
    for (int k = 0; k < 8; k++) x += __float_as_int(af[SKA_X + k]);
    if (in) sk_coef(reinterpret_cast<float2 *>(at + T * SK_PLB) + (warp * SK_NB + lane) * 4, st, x);
    float * const sp = reinterpret_cast<float *>(at + T * (SK_PLB + SK_CFB)) + warp * (1 + SK_J);
#pragma unroll 1
    for (int k = 0; k <= SK_J; k++) {
        const float v = wsum(in ? af[SKA_P + k] : 0.f);
        if (lane == 0) sp[k] = v;
    }
}

// one tile's estimates for the T rows: lane l gets rows ra = l / 4 (a[0]) and ra + 8 (a[1]), the same on a row's 4 lanes
template <int T>
__device__ __forceinline__ void sk_tile(const uint8_t * p, const uint8_t * at, float (&a)[2][T]) {
    const int lane = threadIdx.x & 31, ra = lane >> 2, c = lane & 3;
    const float * const sp = reinterpret_cast<const float *>(at + T * (SK_PLB + SK_CFB));
    sk_codes<SK_NB, T>(p, reinterpret_cast<const uint2 *>(at), reinterpret_cast<const float2 *>(at + T * SK_PLB), a);
    // the directions: a row's coefficients 2 c, 2 c + 1 on lane c
    const uint8_t * const pc = p + SK_C + ra * SK_J + 2 * c, * const ps = p + SK_S + 2 * ra;
    unsigned short c0, c1, h0, h1;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(c0) : "l"(pc));
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(c1) : "l"(pc + 8 * SK_J));
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(h0) : "l"(ps));
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(h1) : "l"(ps + 16));
    const float e0 = __half2float(__ushort_as_half(h0)), e1 = __half2float(__ushort_as_half(h1));
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float u0 = sp[t * (1 + SK_J) + 1 + 2 * c], u1 = sp[t * (1 + SK_J) + 2 + 2 * c];
        a[0][t] += e0 * ((float) (int8_t) c0 * u0 + (float) (int8_t) (c0 >> 8) * u1);
        a[1][t] += e1 * ((float) (int8_t) c1 * u0 + (float) (int8_t) (c1 >> 8) * u1);
#pragma unroll
        for (int k = 0; k < 2; k++) a[k][t] = sk_sum4(a[k][t]) + sp[t * (1 + SK_J)];
    }
}

// Over tl rows of cB.qn (their turned copies in cB.skact), in place of lm_head's pass over every row:
//   sk_head_open: every block bounds its rows' logits from above (docs/SKETCH.md: estimate + margin, wrong for a needed row with a
//     chance below 1e-12) and screens its best rows per hidden row (SkM::BB): their logits on the first int8 digit. The block that
//     finishes last derives from those, per hidden row, a threshold: the logits at or above it settle the result.
//   sk_head_round, behind a grid barrier: every block screens each of its rows whose bound reaches a threshold. The second digit moves a
//     logit by at most SKMS_D (Cauchy-Schwarz), so only a screened value within that of the threshold can be one that counts: its logit
//     is taken in both digits (sk_exact: lm_head's own arithmetic, lm_head's bits) and handed over if it reaches the threshold. The last
//     block merges them. If the kept count of a sampled row is not settled by what is known, it publishes a lower threshold and all
//     blocks run another round. Every value in a list is one of sk_exact's; a screened one only sets a threshold.
// Ties keep lm_head's order through a key: sampled, the place in which lm_head's merge meets a row; greedy, the token id.
constexpr int SKM_ROUNDS = 4; // further rounds before the full pass
constexpr int SKM_CAP = 512, SKM_PB = 3; // values handed over per hidden row; a block's best ones published ahead of the threshold
struct SkHdr {                       // cB.skm
    float th[RMAX], prev[RMAX];      // this round's thresholds; the last one's (values at or above it are handed over already)
    int again, full;                 // > 0: another round, the n-th; lm_head's full pass instead (no finite best logit, a full list, rounds that do not end)
    unsigned cnt[RMAX];              // values handed over per hidden row
};
// the known best (value, key); [RMAX][SKM_CAP] handed over; the full pass's candidates of a checked launch (sk_check)
constexpr int SKM_LB = (sizeof(SkHdr) + 127) / 128 * 128, SKM_AP = SKM_LB + RMAX * TOPK_MAX * 8, SKM_CK = SKM_AP + RMAX * SKM_CAP * 8;
constexpr int SKM_SB = SKM_CK + RMAX * TOPK_MAX * 8; // the best (screened value, key; slots: id) known when a row's first threshold was made
static_assert(SKM_SB + RMAX * TOPK_MAX * 8 <= SKM_STAT, "cB.skm");
__device__ __forceinline__ SkHdr * skm_hdr() { return reinterpret_cast<SkHdr *>(cB.skm); }
__device__ __forceinline__ float2 * skm_lb(int t) { return reinterpret_cast<float2 *>(cB.skm + SKM_LB) + t * TOPK_MAX; }
__device__ __forceinline__ float2 * skm_sb(int t) { return reinterpret_cast<float2 *>(cB.skm + SKM_SB) + t * TOPK_MAX; }
__device__ __forceinline__ float2 * skm_ap(int t) { return reinterpret_cast<float2 *>(cB.skm + SKM_AP) + t * SKM_CAP; }

// Shared memory: at 0 the turned rows, later the activations (T <= 5: behind them, loaded ahead); the bounds, a byte each, [tiles][16]
// [T]; room for the rows' scalars while they are summed, then the scored rows' values and the last block's lists; in the last KB
// the scalars. A bound u is kept as the smallest c with c / SKM_Q >= u, 0 .. 255 (255: that or more): c >= floor(th SKM_Q) holds for
// every u >= th. 0 also marks a row that is done with or not to be seen, so a threshold below SKM_LOW takes the full pass.
constexpr float SKM_Q = 5.f, SKM_LOW = 0.5f;
template <int T> struct SkM {
    static constexpr bool PRE = T <= 5;
    static constexpr int PL = (sk_sm_bytes(T) + 127) / 128 * 128, ACT = T * U_D * 40, AT = PRE ? PL : 0;
    static constexpr int UB = PRE ? PL + ACT : PL > ACT ? PL : ACT, SC = UB + (SKM_TILES * 16 * T + 127) / 128 * 128, MS = SM_TOTAL - 1024;
    static constexpr int BB = 32 / T < 8 ? 32 / T : 8, NR = BB * T; // rows a block scores ahead of the threshold, two per warp
    static constexpr int LS = SC + NR * 8 * 4;                       // [T][32] (value, key): the block's sorted; the last block's behind them, and [T][64] floats
    static_assert(NR <= 2 * NW && LS + 2 * T * 32 * 8 + T * 64 * 4 <= SM_MISC, "the main head's lists, below misc() (s_tok)");
    static_assert(UB + T * SK_NB * SKA_N * 4 + SK_NB * SK_J * SK_J * 4 <= MS, "the scalars' room");
};
enum { SKMS_M = 0, SKMS_H = 8, SKMS_C = 16, SKMS_TH = 24, SKMS_PV = 32, SKMS_TQ = 40, SKMS_ROW = 48, SKMS_OK = 80, SKMS_CTR = 88, SKMS_D = 96, SKMS_W2 = 128 }; // (floats / ints)
static_assert(SKMS_W2 + MAXT * NW <= 256 && MAXT <= 8, "the main head's scalars");
template <int T>
__device__ __forceinline__ SX skm_sx() {
    uint8_t * const a = smem + SkM<T>::AT;
    return SX{reinterpret_cast<int4 *>(a), reinterpret_cast<int4 *>(a + T * U_D * 16), reinterpret_cast<uint2 *>(a + 2 * T * U_D * 16), U_D};
}
template <int T>
__device__ __forceinline__ void skm_fill_act() { // (fill_xs's copies, committed; the caller waits)
    const SX s = skm_sx<T>();
    const QBuf & q = cB.qn;
    for (int i = threadIdx.x; i < T * U_D; i += NT) {
        cp_async16(s.xa + i, q.xa + (size_t) i * 16);
        cp_async16(s.xb + i, q.xb + (size_t) i * 16);
    }
    for (int i = threadIdx.x; i < T * U_D / 2; i += NT) cp_async16(s.xm + 2 * i, q.meta + 2 * i);
    asm volatile("cp.async.commit_group;" ::: "memory");
}
// the tie key of token id (greedy: the id itself; else block, warp and turn in lm_head's dealing of the row pairs) and back
__device__ __forceinline__ int skm_key(int id, bool smp) {
    if (!smp) return id;
    const int nw = nwarps(), p = id >> 1, seq = p / nw, gw = p - seq * nw, w = gw / (int) gridDim.x, b = gw - w * (int) gridDim.x;
    return ((b * NW + w) * ((VOCAB / 2 + nw - 1) / nw) + seq) * 2 + (id & 1);
}
__device__ __forceinline__ int skm_id(int key, bool smp) {
    if (!smp || key < 0) return key;
    const int nw = nwarps(), ns = (VOCAB / 2 + nw - 1) / nw, h = key >> 1, bw = h / ns, seq = h - bw * ns, b = bw / NW, w = bw - b * NW;
    return 2 * (seq * nw + w * (int) gridDim.x + b) + (key & 1);
}
// the first digit where the block has it in shared memory (S: SX or SXH), the second from cB.p2: rows2's source for one word and one final row
__device__ __forceinline__ unsigned sx_step(const SX & s, int t, int u) { return s.xm[t * U_D + u].x; }
__device__ __forceinline__ unsigned sx_step(const SXH & s, int t, int u) { return s.xd[t * (U_D / 2) + (u >> 1)]; }
template <class S> struct SX1 {
    S s;
    __device__ __forceinline__ int4 qa(int t, int u) const { return s.xa[t * U_D + u]; }
    __device__ __forceinline__ int4 qb(int t, int u) const { return s.xb[t * U_D + u]; }
    __device__ __forceinline__ int4 p2a(int t, int u) const { return __ldcg(reinterpret_cast<const int4 *>(cB.p2) + (size_t) t * U_D + u); }
    __device__ __forceinline__ int4 p2b(int t, int u) const { return __ldcg(reinterpret_cast<const int4 *>(cB.p2) + (size_t) (RMAX + t) * U_D + u); }
    __device__ __forceinline__ unsigned d(int t, int u) const { return sx_step(s, t, u); }
};
// word id's logit for final row t in both digits, before the norm scale, on every lane
template <class S>
__device__ __noinline__ float sk_exact(int id, int t, S x) {
#if MK_SK_DELAY // (a control without its barrier may come with any number; counted, since no other run may)
    if ((unsigned) id >= (unsigned) VOCAB) {
        id = 0;
        if ((threadIdx.x & 31) == 0) atomicAdd(reinterpret_cast<unsigned *>(cB.skm + SKM_STAT) + SKMT_WILD, 1u);
    }
#endif
    const Mat head = cW.head;
    const uint8_t * rp[1] = {head.w + (size_t) id * head.rb};
    const __half * dp[1] = {head.d + (size_t) id * head.nd};
    const SX1<S> s{x};
    float a[1][1];
    zero_acc<1, 1>(a);
    if (!MK_DEV && head.type == T_Q8_0) rows2<1, 1, T_Q8_0>(rp, dp, s, t, a);
    else rows2<1, 1, T_Q6K>(rp, dp, s, t, a);
    wsum_acc<1, 1>(a);
    return a[0][0];
}
// how far the second digit can move a logit of final row t: the largest row norm of the layer times the norm of the digit's part of the row (m: the
// row's norm scale), and 0.01 for the rounding of the two sums. One warp, on every lane
__device__ __forceinline__ float sk_dist(int t, float m) {
    const int lane = threadIdx.x & 31;
    int4 p[2 * (U_D / 32)];
    unsigned d[U_D / 32];
#pragma unroll
    for (int i = 0; i < U_D / 32; i++) {
        const size_t u = (size_t) t * U_D + lane + 32 * i;
        p[2 * i] = __ldcg(reinterpret_cast<const int4 *>(cB.p2) + u);
        p[2 * i + 1] = __ldcg(reinterpret_cast<const int4 *>(cB.p2) + (size_t) RMAX * U_D + u);
        d[i] = __ldcg(&cB.qn.meta[u].x);
    }
    float e = 0.f;
#pragma unroll
    for (int i = 0; i < U_D / 32; i++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&d[i]));
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int4 & x = p[2 * i + k];
            const float g = (k ? f.y : f.x) * (1.f / D2);
            e += g * g * (float) __dp4a(x.x, x.x, __dp4a(x.y, x.y, __dp4a(x.z, x.z, __dp4a(x.w, x.w, 0))));
        }
    }
    return cW.sk_wmax * sqrtf(wsum(e)) * m * 1.0001f + 0.01f;
}
// the logits on the first digit alone (less the penalty) of rows id[0], id[1] for the T rows
template <int T>
__device__ __forceinline__ void skm_score(const int (&id)[2], float (&a)[2][T], bool pen, float pres, float freq) {
    const Mat head = cW.head;
    const uint8_t * rp[2] = {head.w + (size_t) id[0] * head.rb, head.w + (size_t) id[1] * head.rb};
    const __half * dp[2] = {head.d + (size_t) id[0] * head.nd, head.d + (size_t) id[1] * head.nd};
    const SX sx = skm_sx<T>();
    const float * const ms = reinterpret_cast<const float *>(smem + SkM<T>::MS);
    zero_acc<T, 2>(a);
    if (!MK_DEV && head.type == T_Q8_0) rows_t<T, 5, 2, T_Q8_0>(rp, dp, sx, a);
    else rows_t<T, 5, 2, T_Q6K>(rp, dp, sx, a);
    wsum_acc<T, 2>(a);
    if (pen) {
        int e[2] = {__ldcg(cB.pcnt + id[0]), __ldcg(cB.pcnt + id[1])};
#pragma unroll
        for (int t = 0; t < T; t++) { // (row t has the drafts tok[1 .. t] in its context)
            if (t > 0) {
                const int x = ((volatile Ctl *) cB.ctl)->tok[t];
                e[0] += x == id[0];
                e[1] += x == id[1];
            }
            a[0][t] = pen_logit(a[0][t], ms[SKMS_M + t], e[0], pres, freq);
            a[1][t] = pen_logit(a[1][t], ms[SKMS_M + t], e[1], pres, freq);
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; t++) {
            a[0][t] = a[0][t] * ms[SKMS_M + t];
            a[1][t] = a[1][t] * ms[SKMS_M + t];
        }
    }
}
// the true logit of word id for final row t, in both digits, less the penalty: what lm_head's full pass has for it
template <int T>
__device__ __forceinline__ float skm_true(int id, int t, bool pen, float pres, float freq) {
    const float a = sk_exact(id, t, skm_sx<T>()), m = reinterpret_cast<const float *>(smem + SkM<T>::MS)[SKMS_M + t];
    if (!pen) return a * m;
    int e = __ldcg(cB.pcnt + id);
#pragma unroll 1
    for (int i = 1; i <= t; i++) e += ((volatile Ctl *) cB.ctl)->tok[i] == id;
    return pen_logit(a, m, e, pres, freq);
}
// cand_probs keeps the first K' of a row's K = top_k best logits: K' by top_p of the sum over those K, then min_p. Single thread, v
// the known logits, best first, e[32] scratch. SKM_SL covers the rounding of cand_probs's own sums.
// skm_theta: a threshold th such that the logits at or above it and "the rest is below th" fix K' if v is complete. v may hold screened values:
// a threshold that is one of them, not a distance from the best, lies SKM_SCR lower, some four standard deviations of what a second digit adds.
// skm_closed: they do, with v true logits, complete down to th.
constexpr float SKM_SL = 1e-4f;
constexpr float SKM_SCR = 0.05f;
#ifndef SKM_SLACK
#define SKM_SLACK 0.3f // skm_theta's distance below the highest threshold that would do: a word still unknown shifts it
#endif
// A sampled row's best SKM_FEED words are complete too, whatever the sampler keeps: the host feeds them to the draft vocabulary (policy
// feed, 8), so the drafts, and with them a seed's reply, are those of the full pass
constexpr int SKM_FEED = 8;
__device__ __forceinline__ int skm_K(const Launch & P) { return P.top_k > 0 ? min(P.top_k, TOPK_MAX) : TOPK_MAX; }
// H's factor for a row whose result hangs on K values: rho holds SK_Z standard deviations, sqrt(2 ln(K 1e12)) are enough for a chance of
// 1e-12 that one of the K breaks its bound (K = 32: 7.893); rho's other part, at most SK_DET of it, stays whole
__device__ __forceinline__ float skm_zf(int K) {
    const float f = sqrtf(2.f * __logf((float) K * 1e12f)) * (1.0001f / SK_Z);
    return fminf(1.f, f + SK_DET * (1.f - f));
}
__device__ __noinline__ float skm_theta(const float * v, float * e, int K, float top_p, float min_p) {
    int n = K;
    while (n > 1 && !(v[n - 1] > -INFINITY)) n--;
    const float v0 = v[0];
    if (!(top_p < 1.f)) return (min_p > 0.f ? fmaxf(v[n - 1], v0 + __logf(min_p)) : v[n - 1]) - SKM_SCR;
    float s = 0.f;
    for (int j = 0; j < n; j++) e[j] = (s += __expf(v[j] - v0)); // (the running sums)
    int k = 1;
    while (k < n && e[k - 1] < top_p * s) k++;
    for (int m = k; m <= n; m++) {
        if (k > 1 && !(e[k - 2] < top_p * (1.f - SKM_SL) * e[m - 1])) continue;
        if (m == K) break;
        const float room = e[k - 1] / (top_p * (1.f + SKM_SL)) - e[m - 1];
        if (!(room > 0.f)) continue;
        const float th = v0 + __logf(room / (float) (K - m)) - SKM_SLACK;
        if (m == n || th > v[m]) return fminf(th, v[m - 1] - SKM_SCR);
    }
    return v[n - 1] - SKM_SCR;
}
__device__ __noinline__ bool skm_closed(const float * v, float * e, float th, int K, float top_p, float min_p) {
    int m = 0;
    while (m < K && v[m] >= th) m++;
    if (m == K) return true;
    if (m == 0) return false;
    const float v0 = v[0];
    if (!(top_p < 1.f)) return min_p > 0.f && th <= v0 + __logf(min_p) - 5e-4f;
    float s = 0.f;
    for (int j = 0; j < m; j++) e[j] = (s += __expf(v[j] - v0));
    const float hi = s + (float) (K - m) * __expf(th - v0);
    int k = 1;
    while (k <= m && !(e[k - 1] >= top_p * (1.f + SKM_SL) * hi)) k++;
    return k <= m && (k == 1 || e[k - 2] < top_p * (1.f - SKM_SL) * s);
}

template <int T>
__device__ __noinline__ void sk_head_open(int tl, bool smp, const Launch & P, bool pen, float pres, float freq) {
    using M = SkM<T>;
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    float * const ms = reinterpret_cast<float *>(sm + M::MS);
    int * const mi = reinterpret_cast<int *>(ms);
    uint8_t * const ub = sm + M::UB;
    {
        uint8_t * const aux = sm + M::UB, * const gr = aux + T * SK_NB * SKA_N * 4;
        sk_fill_copy<T>(sm, aux);
        if (tid < SK_NB * SK_J * SK_J / 4) cp_async16(gr + 16 * tid, reinterpret_cast<const uint8_t *>(cW.sk_rot + SK_GRAM) + 16 * tid);
        if constexpr (M::PRE) skm_fill_act<T>();
        else asm volatile("cp.async.commit_group;" ::: "memory");
        float p[U_D / 32];
#pragma unroll
        for (int k = 0; k < U_D / 32; k++) p[k] = warp < T ? __ldcg(cB.qn.ssq + warp * U_D + lane + 32 * k) : 0.f;
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        sk_fill_sum<T>(sm, aux);
        __syncwarp();
        if (warp < T) { // the norm scale (as fill_xs's), and the bound's numbers of row `warp`
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < U_D / 32; k++) acc += p[k];
            const float m = rsqrtf(wsum(acc) / (float) D + EPS);
            // B = |h_b less its parts along the directions|^2, the parts taken with the row's coefficients hj
            const bool in = lane < SK_NB;
            const float * const af = reinterpret_cast<const float *>(aux) + (warp * SK_NB + (in ? lane : 0)) * SKA_N;
            const float * const g = reinterpret_cast<const float *>(gr) + (in ? lane : 0) * SK_J * SK_J;
            const float * const hj = reinterpret_cast<const float *>(sm + T * (SK_PLB + SK_CFB)) + warp * (1 + SK_J) + 1;
            const float ss = in ? af[SKA_SS] : 0.f;
            float s1 = 0.f, B = ss, cl = 0.f;
#pragma unroll 1
            for (int k = 0; k < SK_J; k++) {
                float q = -2.f * af[SKA_P + 1 + k];
#pragma unroll
                for (int l = 0; l < SK_J; l++) q += hj[l] * g[k * SK_J + l];
                B += hj[k] * q;
                s1 += fabsf(hj[k]);
                cl += af[SKA_CL + k];
            }
            static_assert(SK_J == 8, "SKA_CL's eight sums in the loop over the directions");
            B = in ? fmaxf(B, 0.f) + 1e-5f * ss : 0.f;
            const float ra = wmax(B > 0.f ? ss / B : 0.f); // (SK_VDITH counts on at most 4)
            float H = sqrtf(sqrtf(wsum(B * B)));
            H = fmaxf(H * fmaxf(1.f, 0.5f * sqrtf(ra)), s1 * (1.f / SK_S1)) * skm_zf(smp ? max(skm_K(P), SKM_FEED) : 1) * 1.00001f;
            cl = wsum(in ? cl : 0.f);
            const float ds = sk_dist(warp, m);
            sk_wait(SKW_SUM, warp == T - 1 && blockIdx.x % 16 == 3);
            if (lane == 0) {
                ms[SKMS_M + warp] = m;
                ms[SKMS_D + warp] = ds;
                ms[SKMS_H + warp] = H;
                ms[SKMS_C + warp] = cW.sk_gmax * cl + 0.02f / m; // (0.02 logits: the float sums of the estimate and of the exact value)
            }
        }
        __syncthreads();
    }
    mark_fill();
    sk_mark(0);
    const int nt = SK_NT, nkt = (nt - (int) blockIdx.x + G - 1) / G;
    float bv[T];
    int bi[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        bv[t] = 0.f;
        bi[t] = 0xffff;
    }
    for (int s = gwarp(); s < nt; s += nwarps()) {
        const uint8_t * const p = cW.sk + (size_t) s * SK_TILE;
        const int k = s / G;
        unsigned short r0, r1;
        asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r0) : "l"(p + SK_S + 32 + 2 * (lane >> 2)));
        asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r1) : "l"(p + SK_S + 32 + 2 * (lane >> 2) + 16));
        float a[2][T];
        sk_tile<T>(p, sm, a);
        const float q0 = __half2float(__ushort_as_half(r0)), q1 = __half2float(__ushort_as_half(r1));
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float m = ms[SKMS_M + t], h = ms[SKMS_H + t], c = ms[SKMS_C + t];
            const float u0 = (a[0][t] + h * q0 + c) * m, u1 = (a[1][t] + h * q1 + c) * m;
            const int i0 = 16 * k + (lane >> 2);
            if ((lane & 3) == 0) {
                ub[i0 * T + t] = (uint8_t) __float2uint_ru(fminf(fmaxf(u0 * SKM_Q, 0.f), 255.f));
                ub[(i0 + 8) * T + t] = (uint8_t) __float2uint_ru(fminf(fmaxf(u1 * SKM_Q, 0.f), 255.f));
            }
            if (u0 > bv[t]) {
                bv[t] = u0;
                bi[t] = i0;
            }
            if (u1 > bv[t]) {
                bv[t] = u1;
                bi[t] = i0 + 8;
            }
        }
    }
    // the block's BB best bounds per hidden row, of its warps' best: [T][NW] fp16 value << 16 | entry
    unsigned * const w2 = reinterpret_cast<unsigned *>(ms + SKMS_W2);
    static_assert(16 * SKM_TILES <= 0xffff, "a block's entries");
    __syncthreads();
    sk_mark(1);
    if constexpr (!M::PRE) skm_fill_act<T>(); // (over the turned rows, done with)
#pragma unroll
    for (int t = 0; t < T; t++) {
        wargmax(bv[t], bi[t]);
        if (lane == t) w2[t * NW + warp] = (unsigned) __half_as_ushort(__float2half_rn(bv[t])) << 16 | (unsigned) bi[t];
    }
    if constexpr (!M::PRE) asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    uint16_t * const rw = reinterpret_cast<uint16_t *>(ms + SKMS_ROW); // [NR] their entries, 0xffff: none (a repeated one: once)
    if (warp < T) {
        // (bounds of NaN: every lane hands over the same word and rank 0, and the other places must read "none", not what the
        // shared memory held)
        if (lane < M::BB) rw[warp * M::BB + lane] = 0xffff;
        __syncwarp();
        const unsigned e = lane < NW ? w2[warp * NW + lane] : 0u;
        int rank = 0;
#pragma unroll 1
        for (int k = 0; k < NW; k++) {
            const unsigned o = w2[warp * NW + k]; // (positive fp16 values order as integers; the entry breaks ties)
            rank += o > e;
        }
        if (lane < NW && rank < M::BB) rw[warp * M::BB + rank] = warp < tl ? (uint16_t) e : 0xffff;
    }
    __syncthreads();
    float * const vt = reinterpret_cast<float *>(sm + M::SC); // [NR][8] their screened values, less than any where there is none
    int * const kt = mi + SKMS_W2;                            // [NR] their tie keys
    if (warp < M::NR / 2) {
        int id[2], en[2];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            en[k] = rw[2 * warp + k];
            for (int o = 0; o < 2 * warp + k; o++)
                if (rw[o] == en[k]) en[k] = 0xffff;
            id[k] = en[k] == 0xffff ? -1 : 16 * ((int) blockIdx.x + (en[k] >> 4) * G) + (en[k] & 15);
        }
        const int sc[2] = {max(id[0], 0), max(id[1], 0)};
        float a[2][T];
        skm_score<T>(sc, a, pen, pres, freq);
        // (the entry list is read by every warp until the barrier below)
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (lane == 2 * t) vt[(2 * warp) * 8 + t] = id[0] < 0 ? -INFINITY : a[0][t];
            if (lane == 2 * t + 1) vt[(2 * warp + 1) * 8 + t] = id[1] < 0 ? -INFINITY : a[1][t];
        }
        if (lane < 2) kt[2 * warp + lane] = id[lane] < 0 ? 1 << 30 : skm_key(id[lane], smp);
        if (lane < 2 && en[lane] != 0xffff) // screened: off the bounds (sk_head_round goes on from vt)
#pragma unroll 1
            for (int t = 0; t < T; t++) ub[en[lane] * T + t] = 0;
    }
    __syncthreads();
    // per hidden row the values sorted, the SKM_PB best to the last block
    float2 * const ls = reinterpret_cast<float2 *>(sm + M::LS);
    if (warp < tl) {
        float v = lane < M::NR ? vt[lane * 8 + warp] : -INFINITY;
        int k = lane < M::NR ? kt[lane] : 1 << 30;
        if (!(v > -INFINITY)) { // (NaN: as no value)
            v = -INFINITY;
            k = 1 << 30;
        }
        skm_sort(v, k);
        ls[warp * 32 + lane] = make_float2(v, __int_as_float(k));
        sk_wait(SKW_BEST, warp == tl - 1 && blockIdx.x % 16 == 11);
        if (lane < SKM_PB) cB.blk_best[((size_t) blockIdx.x * MAXT + warp) * SKM_PB + lane] = make_float2(v, __int_as_float(k));
    }
    __syncthreads();
    if (tid == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cB.cnt) : "memory");
        mi[SKMS_CTR] = old == gridDim.x - 1;
    }
    __syncthreads();
    sk_mark(2);
    if (!mi[SKMS_CTR]) return;
    // the last block: per hidden row the threshold from the best 32 screened values
    float * const sl = reinterpret_cast<float *>(ls + T * 32); // [T][64] scratch
    if (warp < tl) {
        const int t = warp, n = SKM_PB * G;
        float v = -INFINITY;
        int k = 1 << 30;
        constexpr int NL = (SKM_PB * MK_MAX_GRID + 31) / 32;
        float2 e[NL];
#pragma unroll
        for (int j = 0; j < NL; j++) {
            const int i = 32 * j + lane, b = i / SKM_PB;
            e[j] = i < n ? __ldcg(cB.blk_best + ((size_t) b * MAXT + t) * SKM_PB + i - b * SKM_PB) : make_float2(-INFINITY, __int_as_float(1 << 30));
        }
#pragma unroll
        for (int j = 0; j < NL; j++) {
            if (32 * j >= n) break;
            float ev = e[j].x;
            int ek = __float_as_int(e[j].y);
            skm_sort(ev, ek);
            skm_merge(v, k, ev, ek);
        }
        skm_sb(t)[lane] = make_float2(v, __int_as_float(k));
        skm_lb(t)[lane] = make_float2(-INFINITY, __int_as_float(1 << 30));
        float * const vl = sl + t * 64;
        vl[lane] = v;
        __syncwarp();
        if (lane == 0) {
            SkHdr * const h = skm_hdr();
            const float th = !(fabsf(v) < INFINITY) ? -INFINITY : smp ? fminf(skm_theta(vl, vl + 32, skm_K(P), P.top_p, P.min_p), vl[SKM_FEED - 1] - SKM_SCR) : v - ms[SKMS_D + t];
            sk_wait(SKW_TH, t == tl - 1);
            h->th[t] = th;
            h->prev[t] = INFINITY;
            mi[SKMS_OK + t] = th >= SKM_LOW;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int full = 0;
        for (int t = 0; t < tl; t++) full |= !mi[SKMS_OK + t];
        skm_hdr()->full = full;
        skm_hdr()->again = 0;
        *cB.cnt = 0;
    }
    __syncthreads();
    sk_mark(3);
}
// (lm_head's full pass has ended a launch the sketch began: the hand-over words as a settled round leaves them; one thread)
__device__ __forceinline__ void skm_reset(int tl) {
    SkHdr * const h = skm_hdr();
    h->again = h->full = 0;
    for (int t = 0; t < tl; t++) h->cnt[t] = 0;
}
// (after the barrier behind sk_head_open or a round) .x: another round, .y: the next one is lm_head's full pass
__device__ __forceinline__ int2 sk_head_next() { return __ldcg(reinterpret_cast<const int2 *>(&skm_hdr()->again)); }
static_assert(offsetof(SkHdr, again) % 8 == 0 && offsetof(SkHdr, full) == offsetof(SkHdr, again) + 4, "one load of both");

// One round. 0: not the last block. 1: the last block, the result is settled: what lm_head<T, smp> leaves (s_tok, cB.cand and SM_CAND, the
// drafts' q' at SM_DQ; a sampled row's list is complete as far as cand_probs keeps it). 2: the last block, another round.
template <int T>
__device__ __noinline__ int sk_head_round(int tl, int * s_tok, bool smp, const Launch & P, bool pen, float pres, float freq) {
    using M = SkM<T>;
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    float * const ms = reinterpret_cast<float *>(sm + M::MS);
    int * const mi = reinterpret_cast<int *>(ms);
    const uint8_t * const ub = sm + M::UB;
    float2 * const ls = reinterpret_cast<float2 *>(sm + M::LS);
    const int nt = SK_NT, nkt = (nt - (int) blockIdx.x + G - 1) / G;
    if (tid < T) {
        const float th = tid < tl ? __ldcg(&skm_hdr()->th[tid]) : INFINITY;
        ms[SKMS_TH + tid] = th;
        mi[SKMS_TQ + tid] = th < INFINITY ? (int) floorf(fminf(th * SKM_Q, 255.f)) : 256;
    } else if (tid < 2 * T) {
        ms[SKMS_PV + tid - T] = tid - T < tl ? __ldcg(&skm_hdr()->prev[tid - T]) : INFINITY;
    }
    if (tid == 32) mi[SKMS_CTR] = 0;
    __syncthreads();
    const auto put = [&](int t, float v, int key) { // (one lane)
        sk_wait(SKW_PUT, true);
        const unsigned i = atomicAdd(&skm_hdr()->cnt[t], 1u);
        if (i < (unsigned) SKM_CAP) skm_ap(t)[i] = make_float2(v, __int_as_float(key));
    };
    const auto id_of = [&](int i) { return 16 * ((int) blockIdx.x + (i >> 4) * G) + (i & 15); };
    // a word whose screened value lies near the threshold: its logit in both digits, handed over if it counts
    const auto exact = [&](int id, int t) {
        const float v = skm_true<T>(id, t, pen, pres, freq);
#ifdef SKM_STATS
        if (lane == 0) atomicAdd(reinterpret_cast<unsigned *>(cB.skm + SKM_STAT) + SKMT_EXACT, 1u);
#endif
        if (v >= ms[SKMS_TH + t] && v < ms[SKMS_PV + t] && lane == 0) put(t, v, skm_key(id, smp));
    };
    { // those sk_head_open screened
        const float * const vt = reinterpret_cast<const float *>(sm + M::SC);
#pragma unroll 1
        for (int q = warp; q < M::NR * T; q += NW) {
            const int r = q / T, t = q - r * T;
            const float v = vt[r * 8 + t], ds = ms[SKMS_D + t];
            if (t < tl && v >= ms[SKMS_TH + t] - ds && v < ms[SKMS_PV + t] + ds) exact(skm_id(mi[SKMS_W2 + r], smp), t);
        }
    }
    int pend = -1;
    const auto score = [&](int i, int j) { // (j < 0: one row)
#ifdef SKM_STATS // (benches: the rows screened)
        if (lane == 0) atomicAdd(reinterpret_cast<unsigned *>(cB.skm + SKM_STAT) + SKMT_SCORED, j < 0 ? 1u : 2u);
#endif
        const int id[2] = {id_of(i), id_of(j < 0 ? i : j)};
        float a[2][T];
        skm_score<T>(id, a, pen, pres, freq);
        unsigned hits = 0; // bit 2 t + k
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float ds = ms[SKMS_D + t], lo = ms[SKMS_TH + t] - ds, hi = ms[SKMS_PV + t] + ds;
            hits |= (unsigned) (a[0][t] >= lo && a[0][t] < hi) << (2 * t) | (unsigned) (j >= 0 && a[1][t] >= lo && a[1][t] < hi) << (2 * t + 1);
        }
        for (; hits; hits &= hits - 1) {
            const int b = __ffs(hits) - 1;
            exact(id[b & 1], b >> 1);
        }
    };
    for (;;) {
        int k = 0;
        if (lane == 0) k = atomicAdd(mi + SKMS_CTR, 1);
        k = __shfl_sync(0xffffffffu, k, 0);
        if (k >= nkt) break;
        // lane l: row l / 2, the hidden rows of its half
        bool hit = false;
#pragma unroll
        for (int t = 0; t < (T + 1) / 2; t++) {
            const int tt = 2 * t + (lane & 1);
            if (tt < T) hit = hit || (int) ub[(16 * k + (lane >> 1)) * T + tt] >= mi[SKMS_TQ + tt];
        }
        unsigned w = __ballot_sync(0xffffffffu, hit);
        w = (w | (w >> 1)) & 0x55555555u;
        while (w) {
            const int i = 16 * k + (__ffs(w) >> 1);
            w &= w - 1;
            if (pend < 0) {
                pend = i;
            } else {
                score(pend, i);
                pend = -1;
            }
        }
    }
    if (pend >= 0) score(pend, -1);
    __syncthreads();
    sk_mark(4);
    if (tid == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cB.cnt) : "memory");
        mi[SKMS_CTR] = old == gridDim.x - 1;
    }
    __syncthreads();
    sk_mark(5);
    if (!mi[SKMS_CTR]) return 0;
#if MK_PROFILE
    sub_stamp(0);
#endif
    // (another round reads the block's own list again: the merged ones go behind it)
    float2 * const sl = ls + T * 32; // [T][32], and scratch: float [T][64] behind them
    if (warp < tl) {
        const int t = warp;
        const int n = (int) __ldcg(&skm_hdr()->cnt[t]);
        const float2 l = __ldcg(skm_lb(t) + lane);
        float v = l.x;
        int k = __float_as_int(l.y);
        for (int i0 = 0; i0 < n && i0 < SKM_CAP; i0 += 32) {
            const float2 e = i0 + lane < n ? __ldcg(skm_ap(t) + i0 + lane) : make_float2(-INFINITY, __int_as_float(1 << 30));
            float ev = e.x;
            int ek = __float_as_int(e.y);
            skm_sort(ev, ek);
            skm_merge(v, k, ev, ek);
        }
        sl[t * 32 + lane] = make_float2(v, __int_as_float(k));
        float * const vl = reinterpret_cast<float *>(sl + T * 32) + t * 64;
        vl[lane] = v;
        __syncwarp();
        if (lane == 0) {
            const float th = ms[SKMS_TH + t]; // (INFINITY: settled in an earlier round)
            // (no value at all: a full pass, as in skb_round, not a reply without a word)
            mi[SKMS_OK + t] = n > SKM_CAP || !(v > -INFINITY) ? 2 : !smp || th == INFINITY || (vl[SKM_FEED - 1] >= th && skm_closed(vl, vl + 32, th, skm_K(P), P.top_p, P.min_p));
        }
    }
    __syncthreads();
    int ok = 1;
    for (int t = 0; t < tl; t++) ok &= mi[SKMS_OK + t] == 1;
    if (!ok) {
        SkHdr * const h = skm_hdr();
        if (warp < tl) {
            const int t = warp;
            const float2 l = sl[t * 32 + lane], b = __ldcg(skm_sb(t) + lane);
            skm_lb(t)[lane] = l;
            float * const vl = reinterpret_cast<float *>(sl + T * 32) + t * 64;
            const float d = vl[SKM_FEED - 1] >= ms[SKMS_TH + t] ? SKM_SCR : ms[SKMS_D + t]; // (the least the threshold falls)
            __syncwarp();
            float v = l.x;
            int k = __float_as_int(l.y);
            skm_below(v, k, ms[SKMS_TH + t], b.x, __float_as_int(b.y));
            vl[lane] = v;
            __syncwarp();
            if (lane == 0) {
                h->cnt[t] = 0;
                h->prev[t] = ms[SKMS_TH + t];
                const float th = mi[SKMS_OK + t] == 1 ? INFINITY : fminf(skm_theta(vl, vl + 32, skm_K(P), P.top_p, P.min_p), ms[SKMS_TH + t] - d);
                h->th[t] = th;
                if (th < SKM_LOW) mi[SKMS_OK + t] = 2; // (as sk_head_open: the bounds cannot tell such a row from one that is done with)
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int n = __ldcg(&h->again) + 1;
            int full = n > SKM_ROUNDS;
            for (int t = 0; t < tl; t++) full |= mi[SKMS_OK + t] == 2;
            h->again = n;
            h->full = full;
            *cB.cnt = 0;
        }
        __syncthreads();
        return 2;
    }
    // settled: the candidates, as lm_head leaves them (the block's bounds are done with)
    float2 * const cd = reinterpret_cast<float2 *>(sm + SM_CAND);
    if (warp < tl) {
        const float2 e = sl[warp * 32 + lane];
        const float2 c = make_float2(e.x, __int_as_float(e.x > -INFINITY ? skm_id(__float_as_int(e.y), smp) : -1));
        cd[warp * TOPK_MAX + lane] = c;
        sk_wait(SKW_CAND, warp == tl - 1);
        cB.cand[warp * TOPK_MAX + lane] = c;
        if (lane == 0) skm_hdr()->cnt[warp] = 0;
    }
    if (smp)
        for (int q = tid; q < (T - 1) * TOPK_MAX; q += NT) reinterpret_cast<float2 *>(sm + SM_DQ)[q] = __ldcg(cB.dq + q);
    if (tid == 0) {
        *cB.cnt = 0;
        skm_hdr()->again = 0;
    }
    __syncthreads();
    if (tid < tl) s_tok[tid] = __float_as_int(cd[tid * TOPK_MAX].y);
    __syncthreads();
#if MK_PROFILE
    sub_stamp(1);
#endif
    return 1;
}

// ---- the heads of a batched launch ----
// The main head over T = MAXT or LM_RB rows of cB.qn (turned: cB.skact rows 0 .. T - 1), each row with its lane's own sampling. The steps of
// sk_head_open and sk_head_round, with the shared memory dealt otherwise, since 16 turned rows alone take 92 KB of it:
//   the bounds, a byte each, go to cB.skbd, T per vocabulary row;
//   the activations come in when the table is done with, 16 rows in SXH's layout;
//   the values a block screens ahead only set the threshold: the first round looks at those rows again.
// The lists end in cB.cand, as lm_head's passes leave them there.
struct SkbRow {
    int K; // the words the row's sampler looks at; 0: greedy; -1: a row of no lane
    float top_p, min_p;
};
__device__ __forceinline__ SkbRow skb_row(const Launch & P, int t) {
    SkbRow r{-1, 1.f, 0.f};
#pragma unroll 1
    for (int i = 0; i < P.nl; i++) {
        const Launch::Lane & l = P.ln[i];
        if (t < l.r0 || t >= l.r0 + l.T) continue;
        r.K = !(l.temp > 0.f) ? 0 : l.top_k > 0 ? min(l.top_k, TOPK_MAX) : TOPK_MAX;
        r.top_p = l.top_p;
        r.min_p = l.min_p;
    }
    return r;
}
constexpr int SKB_BB = 2; // rows a block screens per hidden row ahead of the threshold (4: fewer second rounds, but every launch pays for them)
template <int T> struct SkB {
    static_assert(T == MAXT || T == LM_RB, "SkB: 8 or 16 rows");
    // beside the turned rows: M, H, C [T] (SKMS_*'s), the warps' best bounds [T][NW], the directions' products
    static constexpr int SC = (sk_sm_bytes(T) + 15) / 16 * 16, W2 = SC + 3 * T * 4, GR = (W2 + T * NW * 4 + 15) / 16 * 16;
    static_assert(GR + SK_NB * SK_J * SK_J * 4 <= SM_TOTAL, "SkB: the pass over the table");
};
// with the activations in place, in misc() (floats / ints): the norm scales, thresholds, the last round's, the thresholds in bounds, settled, the
// sampling; the last block's lists of values [T][32] behind SXH's layout, the last four rows' in misc()
enum { SKBS_M = 0, SKBS_TH = 16, SKBS_PV = 32, SKBS_TQ = 48, SKBS_OK = 64, SKBS_K = 80, SKBS_P = 96, SKBS_Q = 112, SKBS_CTR = 128, SKBS_V = 144, SKBS_D = 416 };
constexpr int LH_END = LH_XQ + 16 * U_D * 4, SKB_VT = (SM_TOTAL - LH_END) / 128;
static_assert(SKB_VT >= 12 && SKBS_V + (LM_RB - 12) * 32 <= 400 && SKBS_D + LM_RB <= LM_XT, "skb_vl, the distances behind s_tok");
__device__ __forceinline__ float * skb_vl(int t) {
    return t < 12 ? reinterpret_cast<float *>(smem + LH_END) + 32 * t : misc(smem) + SKBS_V + 32 * (t - 12);
}
template <int T>
__device__ __forceinline__ void skb_fill() {
    if constexpr (T == LM_RB) fill_xs16(cB.qn, 0, make_sxh(), misc(smem) + SKBS_M);
    else fill_xs<T>(cB.qn, 0, true, make_sx(smem, U_D), misc(smem) + SKBS_M);
}
// the logits on the first digit alone of vocabulary rows id[0], id[1]: lane 2 t + k (< 2 T) gets row id[k]'s for hidden row t
template <int T>
__device__ __forceinline__ float skb_score(const int (&id)[2]) {
    const Mat head = cW.head;
    const uint8_t * rp[2] = {head.w + (size_t) id[0] * head.rb, head.w + (size_t) id[1] * head.rb};
    const __half * dp[2] = {head.d + (size_t) id[0] * head.nd, head.d + (size_t) id[1] * head.nd};
    const bool q8 = !MK_DEV && head.type == T_Q8_0;
    const int lane = threadIdx.x & 31, t = lane >> 1;
    float a[2][T], v = 0.f;
    zero_acc<T, 2>(a);
    if constexpr (T == LM_RB) {
        SXH su = make_sxh();
        if (q8) {
            rows_t<T, 5, 2, T_Q8_0>(rp, dp, su, a);
        } else {
#pragma unroll 1
            for (int i = 0; i < 5; i++) { // (one unit per call: the registers of 16 rows' sums)
                rows_t<T, 1, 2, T_Q6K, U_D - 32>(rp, dp, su, a);
                rp[0] += 4 * Q6_BLK;
                rp[1] += 4 * Q6_BLK;
                dp[0] += 4 * Q6_META / 2;
                dp[1] += 4 * Q6_META / 2;
                su.xa += 32;
                su.xb += 32;
                su.xd += 16;
                su.xq += 32;
            }
        }
        wsum_rows16<16, 2>(a);
        v = lane & 1 ? a[1][0] : a[0][0];
    } else {
        const SX sx = make_sx(smem, U_D);
        if (q8) rows_t<T, 5, 2, T_Q8_0>(rp, dp, sx, a);
        else rows_t<T, 5, 2, T_Q6K>(rp, dp, sx, a);
        wsum_acc<T, 2>(a);
#pragma unroll
        for (int k = 0; k < T; k++)
            if (k == t) v = lane & 1 ? a[1][k] : a[0][k];
    }
    return t < T ? v * (misc(smem) + SKBS_M)[t] : 0.f;
}
// skm_true for these launches (they have no penalties)
template <int T>
__device__ __forceinline__ float skb_true(int id, int t) {
    if constexpr (T == LM_RB) return sk_exact(id, t, make_sxh()) * (misc(smem) + SKBS_M)[t];
    else return sk_exact(id, t, make_sx(smem, U_D)) * (misc(smem) + SKBS_M)[t];
}
// one tile's estimates without the mean row's part: lane l gets rows l / 4 (q[0]) and l / 4 + 8 (q[1]) for its quarter of the hidden rows,
// skb_t0(l) .. + T / 4 - 1 (sk_tile's sums in its order; each step passes on only the half that the other lane keeps)
template <int T>
__device__ __forceinline__ int skb_t0() {
    const int lane = threadIdx.x & 31;
    return (lane & 1) * (T / 2) + ((lane >> 1) & 1) * (T / 4);
}
template <int T>
__device__ __forceinline__ void skb_tile(const uint8_t * p, const uint8_t * at, float (&q)[2][T / 4]) {
    const int lane = threadIdx.x & 31, ra = lane >> 2, c = lane & 3;
    const float * const sp = reinterpret_cast<const float *>(at + T * (SK_PLB + SK_CFB));
    float a[2][T], b[2][T / 2];
    sk_codes<SK_NB, T>(p, reinterpret_cast<const uint2 *>(at), reinterpret_cast<const float2 *>(at + T * SK_PLB), a);
    const uint8_t * const pc = p + SK_C + ra * SK_J + 2 * c, * const ps = p + SK_S + 2 * ra;
    unsigned short c0, c1, h0, h1;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(c0) : "l"(pc));
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(c1) : "l"(pc + 8 * SK_J));
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(h0) : "l"(ps));
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(h1) : "l"(ps + 16));
    const float e0 = __half2float(__ushort_as_half(h0)), e1 = __half2float(__ushort_as_half(h1));
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float u0 = sp[t * (1 + SK_J) + 1 + 2 * c], u1 = sp[t * (1 + SK_J) + 2 + 2 * c];
        a[0][t] += e0 * ((float) (int8_t) c0 * u0 + (float) (int8_t) (c0 >> 8) * u1);
        a[1][t] += e1 * ((float) (int8_t) c1 * u0 + (float) (int8_t) (c1 >> 8) * u1);
    }
    const bool s1 = lane & 1, s2 = lane & 2;
#pragma unroll
    for (int k = 0; k < 2; k++) {
#pragma unroll
        for (int i = 0; i < T / 2; i++) b[k][i] = (s1 ? a[k][i + T / 2] : a[k][i]) + __shfl_xor_sync(0xffffffffu, s1 ? a[k][i] : a[k][i + T / 2], 1);
#pragma unroll
        for (int i = 0; i < T / 4; i++) q[k][i] = (s2 ? b[k][i + T / 4] : b[k][i]) + __shfl_xor_sync(0xffffffffu, s2 ? b[k][i] : b[k][i + T / 4], 2);
    }
}

template <int T>
__device__ __noinline__ void skb_open(const Launch & P) {
    using M = SkB<T>;
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    float * const ms = reinterpret_cast<float *>(sm + M::SC);
    unsigned * const w2 = reinterpret_cast<unsigned *>(sm + M::W2);
    SkbRow rw{-1, 1.f, 0.f};
    if (warp < T) rw = skb_row(P, warp);
    {
        for (int i = tid; i < T * SK_PLB / 16; i += NT) {
            const int t = i / (SK_PLB / 16), k = i - t * (SK_PLB / 16);
            cp_async16(sm + 16 * i, cB.skact + (size_t) t * SK_ACT + 16 * k);
        }
        if (tid < SK_NB * SK_J * SK_J / 4) cp_async16(sm + M::GR + 16 * tid, reinterpret_cast<const uint8_t *>(cW.sk_rot + SK_GRAM) + 16 * tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const bool in = lane < SK_NB;
        const int t = warp < T ? warp : 0;
        constexpr int NA = (SKA_P + 1 + SK_J + 3) / 4;
        float4 f4[NA];
        float p[U_D / 32];
        const float4 * const ga = reinterpret_cast<const float4 *>(cB.skact + (size_t) t * SK_ACT + SK_PLB) + (in ? lane : 0) * (SKA_N / 4);
#pragma unroll
        for (int k = 0; k < NA; k++) f4[k] = __ldcg(ga + k);
#pragma unroll
        for (int k = 0; k < U_D / 32; k++) p[k] = __ldcg(cB.qn.ssq + t * U_D + lane + 32 * k);
        const float * const af = reinterpret_cast<const float *>(f4); // (read at constant indices only)
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if (warp < T) { // sk_fill_sum's and sk_head_open's numbers of row `warp`
            int x = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) x += __float_as_int(af[SKA_X + k]);
            if (in) sk_coef(reinterpret_cast<float2 *>(sm + T * SK_PLB) + (warp * SK_NB + lane) * 4, af[SKA_D], x);
            float * const sp = reinterpret_cast<float *>(sm + T * (SK_PLB + SK_CFB)) + warp * (1 + SK_J);
            float hj[SK_J];
#pragma unroll
            for (int k = 0; k <= SK_J; k++) {
                const float v = wsum(in ? af[SKA_P + k] : 0.f);
                if (lane == 0) sp[k] = v;
                if (k > 0) hj[k - 1] = v;
            }
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < U_D / 32; k++) acc += p[k];
            const float m = rsqrtf(wsum(acc) / (float) D + EPS);
            const float * const g = reinterpret_cast<const float *>(sm + M::GR) + (in ? lane : 0) * SK_J * SK_J;
            const float ss = in ? af[SKA_SS] : 0.f;
            float s1 = 0.f, B = ss, cl = 0.f;
#pragma unroll
            for (int k = 0; k < SK_J; k++) {
                float q = -2.f * af[SKA_P + 1 + k];
#pragma unroll
                for (int l = 0; l < SK_J; l++) q += hj[l] * g[k * SK_J + l];
                B += hj[k] * q;
                s1 += fabsf(hj[k]);
                cl += af[SKA_CL + k];
            }
            B = in ? fmaxf(B, 0.f) + 1e-5f * ss : 0.f;
            const float ra = wmax(B > 0.f ? ss / B : 0.f);
            float H = sqrtf(sqrtf(wsum(B * B)));
            H = fmaxf(H * fmaxf(1.f, 0.5f * sqrtf(ra)), s1 * (1.f / SK_S1)) * skm_zf(rw.K > 0 ? max(rw.K, SKM_FEED) : 1) * 1.00001f;
            cl = wsum(in ? cl : 0.f);
            sk_wait(SKW_SUM, warp == T - 1 && blockIdx.x % 16 == 3);
            if (lane == 0) {
                ms[warp] = m;
                ms[T + warp] = H;
                ms[2 * T + warp] = cW.sk_gmax * cl + 0.02f / m;
            }
        }
        __syncthreads();
    }
    mark_fill();
    sk_mark(0);
    constexpr int Q = T / 4;
    const int tb = skb_t0<T>();
    uint8_t * const bd = cB.skbd;
    float rm[Q], rh[Q], rc[Q], bv[Q]; // the lane's hidden rows: norm scale, H, the constant part; the best bound so far and its entry
    int bi[Q];
#pragma unroll
    for (int i = 0; i < Q; i++) {
        rm[i] = ms[tb + i];
        rh[i] = ms[T + tb + i];
        rc[i] = ms[2 * T + tb + i];
        bv[i] = 0.f;
        bi[i] = 0xffff;
    }
    const float * const sp = reinterpret_cast<const float *>(sm + T * (SK_PLB + SK_CFB));
    for (int s = gwarp(); s < SK_NT; s += nwarps()) {
        const uint8_t * const p = cW.sk + (size_t) s * SK_TILE;
        const int i0 = 16 * (s / G) + (lane >> 2);
        unsigned short r0, r1;
        asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r0) : "l"(p + SK_S + 32 + 2 * (lane >> 2)));
        asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r1) : "l"(p + SK_S + 32 + 2 * (lane >> 2) + 16));
        float a[2][Q];
        skb_tile<T>(p, sm, a);
        const float q0 = __half2float(__ushort_as_half(r0)), q1 = __half2float(__ushort_as_half(r1));
        unsigned c0 = 0, c1 = 0;
#pragma unroll
        for (int i = 0; i < Q; i++) {
            const float mean = sp[(tb + i) * (1 + SK_J)];
            const float u0 = (a[0][i] + mean + rh[i] * q0 + rc[i]) * rm[i], u1 = (a[1][i] + mean + rh[i] * q1 + rc[i]) * rm[i];
            c0 |= __float2uint_ru(fminf(fmaxf(u0 * SKM_Q, 0.f), 255.f)) << (8 * i);
            c1 |= __float2uint_ru(fminf(fmaxf(u1 * SKM_Q, 0.f), 255.f)) << (8 * i);
            if (u0 > bv[i]) {
                bv[i] = u0;
                bi[i] = i0;
            }
            if (u1 > bv[i]) {
                bv[i] = u1;
                bi[i] = i0 + 8;
            }
        }
        uint8_t * const o = bd + (size_t) (16 * s + (lane >> 2)) * T + tb;
        if constexpr (Q == 4) {
            __stcg(reinterpret_cast<unsigned *>(o), c0);
            __stcg(reinterpret_cast<unsigned *>(o + 8 * T), c1);
        } else {
            static_assert(Q == 2, "a lane's bounds");
            __stcg(reinterpret_cast<unsigned short *>(o), (unsigned short) c0);
            __stcg(reinterpret_cast<unsigned short *>(o + 8 * T), (unsigned short) c1);
        }
    }
    sk_mark(1);
    // the block's SKB_BB best bounds per hidden row, of its warps' best (the lanes of a quarter have the same hidden rows)
#pragma unroll
    for (int i = 0; i < Q; i++) {
#pragma unroll 1
        for (int o = 16; o >= 4; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv[i], o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi[i], o);
            if (ov > bv[i] || (ov == bv[i] && oi < bi[i])) {
                bv[i] = ov;
                bi[i] = oi;
            }
        }
        if (lane < 4) w2[(tb + i) * NW + warp] = (unsigned) __half_as_ushort(__float2half_rn(bv[i])) << 16 | (unsigned) bi[i];
    }
    __syncthreads();
    int id[2] = {-1, -1};
    if (warp < T && rw.K >= 0) {
        const unsigned e = lane < NW ? w2[warp * NW + lane] : 0u;
        int rank = 0;
#pragma unroll 1
        for (int k = 0; k < NW; k++) rank += w2[warp * NW + k] > e; // (positive fp16 values order as integers; the entry breaks ties)
#pragma unroll
        for (int k = 0; k < SKB_BB; k++) {
            const int src = __ffs(__ballot_sync(0xffffffffu, lane < NW && rank == k)) - 1;
            const int en = src < 0 ? 0xffff : (int) (__shfl_sync(0xffffffffu, e, src < 0 ? 0 : src) & 0xffffu);
            id[k] = en == 0xffff ? -1 : 16 * ((int) blockIdx.x + (en >> 4) * G) + (en & 15);
        }
    }
    __syncthreads(); // (the activations go over all of it)
    skb_fill<T>();
    int * const mi = reinterpret_cast<int *>(misc(sm));
    if (warp < T) {
        float v[2] = {-INFINITY, -INFINITY};
        const float ds = sk_dist(warp, misc(sm)[SKBS_M + warp]);
        if (lane == 0) misc(sm)[SKBS_D + warp] = ds;
        if (rw.K >= 0) {
            const int sc[2] = {max(id[0], 0), max(id[1], 0)};
            const float x = skb_score<T>(sc);
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const float y = __shfl_sync(0xffffffffu, x, 2 * warp + k);
                if (id[k] >= 0 && y > -INFINITY) v[k] = y; // (NaN: as no value)
            }
        }
        sk_wait(SKW_BEST, warp == T - 1 && blockIdx.x % 16 == 11);
        if (lane < SKB_BB) cB.blk_best[((size_t) blockIdx.x * T + warp) * SKB_BB + lane] = make_float2(v[lane & 1], __int_as_float(id[lane & 1]));
        if (lane == 0) {
            mi[SKBS_K + warp] = rw.K;
            misc(sm)[SKBS_P + warp] = rw.top_p;
            misc(sm)[SKBS_Q + warp] = rw.min_p;
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cB.cnt) : "memory");
        mi[SKBS_CTR] = old == gridDim.x - 1;
    }
    __syncthreads();
    sk_mark(2);
    if (!mi[SKBS_CTR]) return;
    // the last block: the thresholds
    if (warp < T) {
        const int t = warp, n = SKB_BB * G;
        constexpr int NL = (SKB_BB * MK_MAX_GRID + 31) / 32;
        float v = -INFINITY;
        int k = 1 << 30;
        float2 e[NL];
#pragma unroll
        for (int j = 0; j < NL; j++) {
            const int i = 32 * j + lane, b = i / SKB_BB;
            e[j] = i < n ? __ldcg(cB.blk_best + ((size_t) b * T + t) * SKB_BB + i - b * SKB_BB) : make_float2(-INFINITY, __int_as_float(1 << 30));
        }
#pragma unroll 1
        for (int j = 0; j < NL && 32 * j < n; j++) {
            float ev = -INFINITY;
            int ek = 1 << 30;
#pragma unroll
            for (int o = 0; o < NL; o++) // (a select: the array stays in registers)
                if (o == j) {
                    ev = e[o].x;
                    ek = __float_as_int(e[o].y);
                }
            skm_sort(ev, ek);
            skm_merge(v, k, ev, ek);
        }
        skm_sb(t)[lane] = make_float2(v, __int_as_float(k));
        float * const vl = skb_vl(t);
        vl[lane] = v;
        __syncwarp();
        if (lane == 0) {
            SkHdr * const h = skm_hdr();
            float th = INFINITY, sc[32];
            if (rw.K == 0) th = v - misc(sm)[SKBS_D + t];
            if (rw.K > 0) th = fminf(skm_theta(vl, sc, rw.K, rw.top_p, rw.min_p), vl[SKM_FEED - 1] - SKM_SCR);
            if (rw.K >= 0 && !(fabsf(v) < INFINITY)) th = -INFINITY;
            sk_wait(SKW_TH, t == T - 1);
            h->th[t] = th;
            h->prev[t] = INFINITY;
            mi[SKBS_OK + t] = th >= SKM_LOW;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int full = 0;
        for (int t = 0; t < T; t++) full |= !mi[SKBS_OK + t];
        skm_hdr()->full = full;
        skm_hdr()->again = 0;
        *cB.cnt = 0;
    }
    __syncthreads();
    sk_mark(3);
}

// One round (sk_head_round's results 0, 1, 2). smp: a lane samples, so the lists' ties go by lm_head<.., true>'s order; else by the id.
// again: this is a further round
template <int T>
__device__ __noinline__ int skb_round(bool smp, bool again) {
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    float * const ms = misc(sm);
    int * const mi = reinterpret_cast<int *>(ms);
    if (tid < T) {
        const float th = __ldcg(&skm_hdr()->th[tid]);
        ms[SKBS_TH + tid] = th;
        mi[SKBS_TQ + tid] = th < INFINITY ? (int) floorf(fminf(th * SKM_Q, 255.f)) : 256;
    } else if (tid < 2 * T) {
        ms[SKBS_PV + tid - T] = __ldcg(&skm_hdr()->prev[tid - T]);
    }
    if (tid == 32) mi[SKBS_CTR] = 0;
    __syncthreads();
    constexpr int Q = T / 4;
    const int tb = skb_t0<T>(), nkt = (SK_NT - (int) blockIdx.x + G - 1) / G;
    const uint8_t * const bd = cB.skbd;
    int tq[Q];
#pragma unroll
    for (int i = 0; i < Q; i++) tq[i] = mi[SKBS_TQ + tb + i];
    const int ht = min(lane >> 1, T - 1); // the hidden row whose values the lane has (skb_score)
    const float lo = ms[SKBS_TH + ht] - ms[SKBS_D + ht], hi = ms[SKBS_PV + ht] + ms[SKBS_D + ht];
    const auto score = [&](int i, int j) { // vocabulary rows i, j (j < 0: one)
#ifdef SKM_STATS
        if (lane == 0) atomicAdd(reinterpret_cast<unsigned *>(cB.skm + SKM_STAT) + SKMT_SCORED, j < 0 ? 1u : 2u);
#endif
        const int id[2] = {i, j < 0 ? i : j};
        const float a = skb_score<T>(id);
        for (unsigned hits = __ballot_sync(0xffffffffu, lane < 2 * T && a >= lo && a < hi && (j >= 0 || !(lane & 1))); hits; hits &= hits - 1) {
            const int l = __ffs(hits) - 1, t = l >> 1;
            const float v = skb_true<T>(id[l & 1], t);
#ifdef SKM_STATS
            if (lane == 0) atomicAdd(reinterpret_cast<unsigned *>(cB.skm + SKM_STAT) + SKMT_EXACT, 1u);
#endif
            if (lane == 0 && v >= ms[SKBS_TH + t] && v < ms[SKBS_PV + t]) {
                sk_wait(SKW_PUT, true);
                const unsigned k = atomicAdd(&skm_hdr()->cnt[t], 1u);
                if (k < (unsigned) SKM_CAP) skm_ap(t)[k] = make_float2(v, __int_as_float(skm_key(id[l & 1], smp)));
            }
        }
    };
    int pend = -1;
    for (;;) {
        int k = 0;
        if (lane == 0) k = atomicAdd(mi + SKBS_CTR, 1);
        k = __shfl_sync(0xffffffffu, k, 0);
        if (k >= nkt) break;
        const int r0 = 16 * ((int) blockIdx.x + k * G);
        const uint8_t * const o = bd + (size_t) (r0 + (lane >> 2)) * T + tb;
        unsigned c0, c1;
        if constexpr (Q == 4) {
            c0 = __ldcg(reinterpret_cast<const unsigned *>(o));
            c1 = __ldcg(reinterpret_cast<const unsigned *>(o + 8 * T));
        } else {
            c0 = __ldcg(reinterpret_cast<const unsigned short *>(o));
            c1 = __ldcg(reinterpret_cast<const unsigned short *>(o + 8 * T));
        }
        bool h0 = false, h1 = false;
#pragma unroll
        for (int i = 0; i < Q; i++) {
            h0 = h0 || (int) ((c0 >> (8 * i)) & 255u) >= tq[i];
            h1 = h1 || (int) ((c1 >> (8 * i)) & 255u) >= tq[i];
        }
#pragma unroll 1
        for (int half = 0; half < 2; half++) {
            unsigned w = __ballot_sync(0xffffffffu, half ? h1 : h0);
            w |= w >> 1;
            w = (w | w >> 2) & 0x11111111u;
            while (w) {
                const int i = r0 + 8 * half + ((__ffs(w) - 1) >> 2);
                w &= w - 1;
                if (pend < 0) {
                    pend = i;
                } else {
                    score(pend, i);
                    pend = -1;
                }
            }
        }
    }
    if (pend >= 0) score(pend, -1);
    __syncthreads();
    sk_mark(4);
    if (tid == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cB.cnt) : "memory");
        mi[SKBS_CTR] = old == gridDim.x - 1;
    }
    __syncthreads();
    sk_mark(5);
    if (!mi[SKBS_CTR]) return 0;
#if MK_PROFILE
    sub_stamp(0);
#endif
    float v = -INFINITY;
    int k = 1 << 30;
    const int K = warp < T ? mi[SKBS_K + warp] : -1;
    if (K >= 0) {
        const int t = warp, n = (int) __ldcg(&skm_hdr()->cnt[t]);
        if (again) {
            const float2 l = __ldcg(skm_lb(t) + lane);
            v = l.x;
            k = __float_as_int(l.y);
        }
#pragma unroll 1
        for (int i0 = 0; i0 < n && i0 < SKM_CAP; i0 += 32) {
            const float2 e = i0 + lane < n ? __ldcg(skm_ap(t) + i0 + lane) : make_float2(-INFINITY, __int_as_float(1 << 30));
            float ev = e.x;
            int ek = __float_as_int(e.y);
            skm_sort(ev, ek);
            skm_merge(v, k, ev, ek);
        }
        float * const vl = skb_vl(t);
        vl[lane] = v;
        __syncwarp();
        if (lane == 0) {
            const float h = ms[SKBS_TH + t]; // (INFINITY: settled in an earlier round)
            float sc[32];
            mi[SKBS_OK + t] = n > SKM_CAP || !(v > -INFINITY) ? 2 : K == 0 || h == INFINITY || (vl[SKM_FEED - 1] >= h && skm_closed(vl, sc, h, K, ms[SKBS_P + t], ms[SKBS_Q + t]));
        }
    } else if (warp < T && lane == 0) {
        mi[SKBS_OK + warp] = 1;
    }
    __syncthreads();
    int ok = 1;
    for (int t = 0; t < T; t++) ok &= mi[SKBS_OK + t] == 1;
    SkHdr * const h = skm_hdr();
    if (!ok) {
        if (K >= 0) {
            const int t = warp;
            skm_lb(t)[lane] = make_float2(v, __int_as_float(k));
            const float t0 = ms[SKBS_TH + t], d = skb_vl(t)[SKM_FEED - 1] >= t0 ? SKM_SCR : ms[SKBS_D + t];
            const float2 b = __ldcg(skm_sb(t) + lane);
            __syncwarp();
            float bv = v;
            int bk = k;
            skm_below(bv, bk, t0, b.x, skm_key(__float_as_int(b.y), smp));
            skb_vl(t)[lane] = bv;
            __syncwarp();
            if (lane == 0) {
                float sc[32];
                const float t1 = mi[SKBS_OK + t] == 1 ? INFINITY : fminf(skm_theta(skb_vl(t), sc, K, ms[SKBS_P + t], ms[SKBS_Q + t]), t0 - d);
                h->cnt[t] = 0;
                h->prev[t] = t0;
                h->th[t] = t1;
                if (t1 < SKM_LOW) mi[SKBS_OK + t] = 2;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int n = __ldcg(&h->again) + 1;
            int full = n > SKM_ROUNDS;
            for (int t = 0; t < T; t++) full |= mi[SKBS_OK + t] == 2;
            h->again = n;
            h->full = full;
            *cB.cnt = 0;
        }
        __syncthreads();
        return 2;
    }
    if (K >= 0) {
        sk_wait(SKW_CAND, warp == T - 1);
        cB.cand[warp * TOPK_MAX + lane] = make_float2(v, __int_as_float(v > -INFINITY ? skm_id(k, smp) : -1));
        if (lane == 0) h->cnt[warp] = 0;
    }
    if (tid == 0) {
        *cB.cnt = 0;
        h->again = 0;
    }
    __syncthreads();
#if MK_PROFILE
    sub_stamp(1);
#endif
    return 1;
}

// The draft heads of a batched launch's lanes in one pass: hidden row t of cB.qn (turned: cB.skact row t) is lane slot t's, over that slot's own
// list (LvRows at misc slot LM_LVR, as lm_head<.., LV>'s), whose first cW.sk_draft rows are the sketch's. rows: bit t: row t is in the pass.
// Per row what sk_draft_head does for one: the table's estimates, the block's SK_KEEP best scored on the rows of lm_head, the slot's own words
// scored as they stream. Returns true in the block that ends last, with row t's best token in s_tok[t], its logit at misc[LM_LVB + t], the
// log-sum-exp over the list at misc[LM_LVL + t] and, sorted, the best 32 within SKD_NEAR of the best at SM_CAND + t (all rows: greedy or not).
// Shared memory: the activations as fill_xs<R> has them; between their A and B parts the turned rows and the estimates, behind the B part the
// block's short lists.
constexpr int SDB_AT = NSEQ * U_D * 16, SDB_AUX = SDB_AT + NSEQ * SD_PLB, SDB_CF = SDB_AUX + NSEQ * (SD_ACT - SD_PLB), SDB_MEAN = SDB_CF + NSEQ * SD_NB * 4 * 8;
constexpr int SDB_EST = (SDB_MEAN + NSEQ * 4 + 127) / 128 * 128, SDB_CAP = SKD_CAP_B; // estimates a block holds per row
constexpr int SDB_L = SM_XB + NSEQ * U_D * 16, SDB_X = SDB_L + NSEQ * 32 * 8;                                       // [NSEQ][32], [NSEQ][SK_KEEP] (value, entry / id)
static_assert(SDB_EST + NSEQ * SDB_CAP * 4 <= SM_XB && SDB_X + NSEQ * SK_KEEP * 8 <= SM_CAND && SM_CAND + NSEQ * TOPK_MAX * 8 <= SM_XM,
              "sk_draft_heads' shared memory");
__device__ __noinline__ bool sk_draft_heads(unsigned rows, int * s_tok) {
    constexpr int R = NSEQ, NQ = NW / R;
    static_assert(NW % R == 0 && R * SK_KEEP == 2 * NW, "sk_draft_heads: warps per row, two exact rows per warp");
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    const SX sx = make_sx(sm, U_D);
    float * const m = misc(sm);
    const LvRows & lr = *reinterpret_cast<const LvRows *>(m + LM_LVR);
    float * const est = reinterpret_cast<float *>(sm + SDB_EST);
    for (int i = tid; i < R * SD_ACT / 16; i += NT) {
        const int t = i / (SD_ACT / 16), k = i - t * (SD_ACT / 16);
        cp_async16(k < SD_PLB / 16 ? sm + SDB_AT + (t * (SD_PLB / 16) + k) * 16 : sm + SDB_AUX + (t * ((SD_ACT - SD_PLB) / 16) + k - SD_PLB / 16) * 16,
                   cB.skact + (size_t) i * 16);
    }
    fill_xs<R>(cB.qn, 0, true, sx, m); // (it waits for the copies above too, and has a barrier)
    const float2 * const cf = reinterpret_cast<const float2 *>(sm + SDB_CF);
    const float * const mean = reinterpret_cast<const float *>(sm + SDB_MEAN);
    if (warp < R) {
        const bool in = lane < SD_NB;
        const float * const af = reinterpret_cast<const float *>(sm + SDB_AUX) + (warp * SD_NB + (in ? lane : 0)) * SDA_N;
        int x = 0;
#pragma unroll 1
        for (int k = 0; k < 8; k++) x += __float_as_int(af[SDA_X + k]);
        if (in) sk_coef(reinterpret_cast<float2 *>(sm + SDB_CF) + (warp * SD_NB + lane) * 4, af[SDA_D], x);
        const float c = wsum(in ? af[SDA_C] : 0.f);
        if (lane == 0) reinterpret_cast<float *>(sm + SDB_MEAN)[warp] = c;
    }
    __syncthreads();
    const Mat head = cW.head;
    const bool q8 = !MK_DEV && head.type == T_Q8_0;
    const int nb = cW.sk_draft, nt = (nb + 15) / 16, nkt = (nt - (int) blockIdx.x + G - 1) / G, gw = gwarp(), nw = nwarps();
    for (int s = gw; s < nt; s += nw) {
        float a[2][R];
        sk_codes<SD_NB, R>(cW.sd + (size_t) s * SD_TILE, reinterpret_cast<const uint2 *>(sm + SDB_AT), cf, a);
        const int ra = lane >> 2, r = 16 * s + ra, k = 16 * (s / G) + ra;
#pragma unroll
        for (int t = 0; t < R; t++) {
            const float e0 = (sk_sum4(a[0][t]) + mean[t]) * m[t], e1 = (sk_sum4(a[1][t]) + mean[t]) * m[t];
            if ((lane & 3) == 0) {
                est[t * SDB_CAP + k] = r < nb ? e0 : -INFINITY;
                est[t * SDB_CAP + k + 8] = r + 8 < nb ? e1 : -INFINITY;
            }
        }
    }
    // row t over ids[0], ids[1]: the exact logits, on every lane
    const auto two = [&](int t, int p0, int p1, float & v0, float & v1) {
        const uint8_t * rp[2] = {head.w + (size_t) p0 * head.rb, head.w + (size_t) p1 * head.rb};
        const __half * dp[2] = {head.d + (size_t) p0 * head.nd, head.d + (size_t) p1 * head.nd};
        SX st = sx; // (row t's units from 0: the one-row layout)
        st.xa += t * U_D;
        st.xb += t * U_D;
        st.xm += t * U_D;
        float a[2][1];
        zero_acc<1, 2>(a);
        if (q8) rows_t<1, 5, 2, T_Q8_0>(rp, dp, st, a);
        else rows_t<1, 5, 2, T_Q6K>(rp, dp, st, a);
        wsum_acc<1, 2>(a);
        v0 = a[0][0] * m[t];
        v1 = a[1][0] * m[t];
    };
    // the slots' own words, pairs of rows: the grid's deal goes on from the tiles to slot 0's pairs, then slot 1's. A block has the items that are
    // blockIdx.x mod G, a slot's entries for them from 16 nkt on
    const auto own = [&](int t) { return (rows >> t & 1) ? (lr.n[t] - nb) / 2 : 0; };
#pragma unroll 1
    for (int t = 0, base = nt; t < R; t++) {
        const int np = own(t);
        const int f = base + ((int) blockIdx.x - base % G + G) % G;
        for (int s = base + ((gw - base % nw) + nw) % nw; s < base + np; s += nw) {
            const int r = nb + 2 * (s - base), e = t * SDB_CAP + 16 * nkt + 2 * ((s - f) / G);
            float v0, v1;
            two(t, __ldg(lr.ids[t] + r), __ldg(lr.ids[t] + r + 1), v0, v1);
            if (lane == 0) {
                est[e] = v0;
                est[e + 1] = v1;
            }
        }
        base += np;
    }
    __syncthreads();
    // slot t's first pair and count of entries in this block
    const auto first = [&](int t) {
        int base = nt;
        for (int i = 0; i < t; i++) base += own(i);
        return base + ((int) blockIdx.x - base % G + G) % G - base; // (as the pair's number in the slot)
    };
    float2 * const sl = reinterpret_cast<float2 *>(sm + SDB_L), * const sx8 = reinterpret_cast<float2 *>(sm + SDB_X);
    const int tw = warp % R, qw = warp / R; // (the warp's row and its part of that row's entries)
    const int f0 = first(tw), nk = own(tw), ne = 16 * nkt + (f0 < nk ? 2 * ((nk - f0 + G - 1) / G) : 0);
    {
        float v = -INFINITY;
        int i = 1 << 30;
#pragma unroll 1
        for (int j = qw + NQ * lane; j - NQ * lane < ne; j += NQ * 32) {
            float ev = j < ne ? est[tw * SDB_CAP + j] : -INFINITY;
            int ei = j < ne ? j : 1 << 30;
            skm_sort(ev, ei);
            skm_merge(v, i, ev, ei);
        }
        static_assert(NQ * SK_KEEP == 32, "a row's warps' best in one list");
        if (lane < SK_KEEP) sl[tw * 32 + qw * SK_KEEP + lane] = make_float2(v, __int_as_float(i));
    }
    __syncthreads();
    { // the row's SK_KEEP best of the block's 32, exactly, two per warp
        const int t = warp / NQ, k0 = 2 * (warp % NQ);
        const float2 e = sl[t * 32 + lane];
        int rank = 0;
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            const float2 o = sl[t * 32 + k];
            rank += o.x > e.x || (o.x == e.x && k < lane);
        }
        const bool on = rows >> t & 1;
        const int f = first(t);
        int en[2], id[2];
        float v[2];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int src = __ffs(__ballot_sync(0xffffffffu, rank == k0 + k)) - 1;
            en[k] = __float_as_int(__shfl_sync(0xffffffffu, e.y, src));
            v[k] = __shfl_sync(0xffffffffu, e.x, src);
            const int o = en[k] - 16 * nkt; // (>= 0: an own word, its value is exact)
            id[k] = !on || en[k] == 1 << 30 || !(v[k] > -INFINITY) ? -1
                    : lr.ids[t][o >= 0 ? nb + 2 * (f + (o >> 1) * G) + (o & 1) : 16 * ((int) blockIdx.x + (en[k] >> 4) * G) + (en[k] & 15)];
        }
        const bool s0 = id[0] >= 0 && en[0] < 16 * nkt, s1 = id[1] >= 0 && en[1] < 16 * nkt;
        if (s0 || s1) {
            float a, b;
            two(t, max(id[0], 0), max(id[1], 0), a, b);
            if (s0) v[0] = a;
            if (s1) v[1] = b;
        }
        sk_wait(SKW_DBEST, warp == 3 && blockIdx.x % 16 == 7);
        if (lane < 2) {
            const bool ok = id[lane] >= 0;
            const float2 o = make_float2(ok ? v[lane] : -INFINITY, __int_as_float(id[lane]));
            if (ok) est[t * SDB_CAP + en[lane]] = o.x;
            sx8[t * SK_KEEP + k0 + lane] = o;
            cB.blk_best[((size_t) blockIdx.x * R + t) * SK_KEEP + k0 + lane] = o;
        }
    }
    __syncthreads();
    { // the block's (max, sum of exp) per row
        float mx = wmax(lane < SK_KEEP ? sx8[tw * SK_KEEP + lane].x : -INFINITY), s = 0.f;
        for (int j = qw + NQ * lane; j < ne; j += NQ * 32) s += __expf(est[tw * SDB_CAP + j] - mx);
        s = wsum(s);
        if (lane == 0) m[LM_WLSE + warp] = s;
        __syncthreads();
        if (warp < R) {
            const float t = wsum(lane < NQ ? m[LM_WLSE + warp + R * lane] : 0.f);
            sk_wait(SKW_DLSE, blockIdx.x % 16 == 9);
            if (lane == 0) cB.blk_lse[warp * G + blockIdx.x] = make_float2(mx, t);
        }
    }
    __syncthreads();
    int * const s_last = reinterpret_cast<int *>(m + LM_LAST);
    if (tid == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cB.cnt) : "memory");
        s_last[0] = old == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last[0]) return false;
    // the last block: per row the blocks' best sorted by its warps, then merged; the sum
    float2 * const ls = reinterpret_cast<float2 *>(sm); // [NW][32]
    constexpr int NB = (MK_MAX_GRID * SK_KEEP + NQ * 32 - 1) / (NQ * 32);
    float v = -INFINITY;
    int id = 1 << 30;
    {
        float2 e[NB];
#pragma unroll
        for (int k = 0; k < NB; k++) {
            const int i = qw + NQ * (lane + 32 * k);
            e[k] = i < G * SK_KEEP ? __ldcg(cB.blk_best + ((size_t) (i / SK_KEEP) * R + tw) * SK_KEEP + i % SK_KEEP) : make_float2(-INFINITY, __int_as_float(1 << 30));
        }
        float2 l = make_float2(-INFINITY, 0.f), l2 = l, l3 = l, l4 = l;
        static_assert(MK_MAX_GRID <= 128, "four rows of lanes read the blocks' sums");
        if (qw == 0) {
            if (lane < G) l = __ldcg(cB.blk_lse + tw * G + lane);
            if (lane + 32 < G) l2 = __ldcg(cB.blk_lse + tw * G + lane + 32);
            if (lane + 64 < G) l3 = __ldcg(cB.blk_lse + tw * G + lane + 64);
            if (lane + 96 < G) l4 = __ldcg(cB.blk_lse + tw * G + lane + 96);
        }
#pragma unroll 1
        for (int k = 0; k < NB; k++) {
            float ev = -INFINITY;
            int ei = 1 << 30;
#pragma unroll
            for (int o = 0; o < NB; o++) // (a select: the array stays in registers)
                if (o == k) {
                    ev = e[o].x;
                    ei = __float_as_int(e[o].y);
                }
            if (!(ev > -INFINITY)) ei = 1 << 30;
            skm_sort(ev, ei);
            skm_merge(v, id, ev, ei);
        }
        if (qw == 0) {
            const float mx = wmax(fmaxf(fmaxf(l.x, l2.x), fmaxf(l3.x, l4.x)));
            const float t = wsum(l.y * __expf(l.x - mx) + l2.y * __expf(l2.x - mx) + l3.y * __expf(l3.x - mx) + l4.y * __expf(l4.x - mx));
            if (lane == 0) m[LM_LVL + tw] = mx + __logf(t);
        }
    }
#pragma unroll 1
    for (int d = 1; d < NQ; d *= 2) { // warps qw and qw + d of a row
        ls[warp * 32 + lane] = make_float2(v, __int_as_float(id));
        __syncthreads();
        if (qw % (2 * d) == 0) {
            const float2 y = ls[(warp + d * R) * 32 + lane];
            skm_merge(v, id, y.x, __float_as_int(y.y));
        }
        __syncthreads();
    }
    if (qw == 0) {
        const float best = __shfl_sync(0xffffffffu, v, 0);
        const bool in = v >= best - SKD_NEAR && v > -INFINITY;
        reinterpret_cast<float2 *>(sm + SM_CAND)[tw * TOPK_MAX + lane] = make_float2(in ? v : -INFINITY, __int_as_float(in ? id : -1));
        if (lane == 0) {
            m[LM_LVB + tw] = v;
            s_tok[tw] = v > -INFINITY ? id : 0; // (no finite logit: token 0, as lm_head's)
        }
    }
    if (tid == 0) *cB.cnt = 0;
    __syncthreads();
    return true;
}
