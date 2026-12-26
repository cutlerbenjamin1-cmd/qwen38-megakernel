// The output heads on the 1-bit sketch of output.weight (mk_shared.cuh: the table's and the rotated rows' layouts; sketch.cu
// builds the table). A pass over the sketch estimates every row's logit from 696 bytes instead of 4,200; the rows that can
// matter are then scored with lm_head's own arithmetic. Included by qwen38_mk.cu after lm_head, inside its namespace.
//
// The estimate of <w, h>: <c, h> + sum_j coef_j <u_j, h> + sum_b g_b <signs_b, h_b R_b>, h = the int8 activations as lm_head
// reads them (before the row's norm scale). It is unbiased over the draw of the rotations R_b.

// (d[0], d[1]: tile row lane / 4 against planes 2 (lane % 4), + 1; d[2], d[3]: row lane / 4 + 8)
__device__ __forceinline__ void mma_b1(int (&d)[4], const uint4 & a, const uint2 & b) {
    asm("mma.sync.aligned.m16n8k256.row.col.and.popc.s32.b1.b1.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0));
}

// Rows t0 .. t0 + T - 1 of q turned for the sketch pass, into cB.skact rows 0 .. T - 1 (a grid barrier before the readers). One
// item = 32 of a 256-block's 256 rotated values; two items per block at a time, 8 warps each, 4 values (and at most one of the
// block's products with c and the directions) per warp. The step of the 8-bit values is SK_CLIP standard deviations of a
// rotated value / 127; the sum of what lies beyond it is kept (SKA_CL). skip: the first `skip` blocks take no items.
constexpr float SK_CLIP = 5.f;
template <int T>
__device__ __noinline__ void sk_rotate(const QBuf & q, int t0, int skip) {
    static_assert(2 * T <= NW, "sk_rotate: a warp per item and row packs the planes");
    constexpr int NI = SK_NB * 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, half = warp >> 3, j = warp & 7;
    const int ng = gridDim.x - skip, bi = blockIdx.x - skip;
    if (bi < 0) return;
    int * const si = reinterpret_cast<int *>(smem);                      // [2][T][32] the 8-bit values
    float * const sc = reinterpret_cast<float *>(smem + 2 * T * 32 * 4); // [2][T][32] what clipping cut off
    for (int i0 = bi; i0 < NI; i0 += 2 * ng) {
        const int it = i0 + half * ng;
        if (it < NI) {
            const int b = it >> 3, w = it & 7, e = 8 * w + j;
            const __half * R = cW.sk_rot + (size_t) (b * SK_ROT + 32 * w + 4 * j) * 256 + 8 * lane;
            constexpr int NO = 5;
            float r[NO][8];
            {
                uint4 v[NO];
#pragma unroll
                for (int o = 0; o < NO; o++)
                    v[o] = o < 4 ? *reinterpret_cast<const uint4 *>(R + o * 256)
                         : e <= SK_J ? *reinterpret_cast<const uint4 *>(cW.sk_rot + (size_t) (b * SK_ROT + 256 + e) * 256 + 8 * lane)
                                     : make_uint4(0u, 0u, 0u, 0u);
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
            }
            const int u = 8 * b + ((lane & 15) >> 1), part = lane >> 4;
#pragma unroll
            for (int t = 0; t < T; t++) {
                const size_t gu = (size_t) (t0 + t) * q.U + u;
                const uint2 hv = __ldcg(reinterpret_cast<const uint2 *>((part ? q.xb : q.xa) + gu * 16 + 8 * (lane & 1)));
                const float2 dx = __half22float2(*reinterpret_cast<const __half2 *>(&q.meta[gu].x));
                const float d = part ? dx.y : dx.x;
                float h[8], ss = 0.f, y[NO];
#pragma unroll
                for (int k = 0; k < 8; k++) h[k] = d * (float) (int8_t) ((k < 4 ? hv.x : hv.y) >> (8 * (k & 3)));
#pragma unroll
                for (int o = 0; o < NO; o++) {
                    y[o] = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; k++) y[o] += h[k] * r[o][k];
                    y[o] = wsum(y[o]);
                }
#pragma unroll
                for (int k = 0; k < 8; k++) ss += h[k] * h[k];
                ss = wsum(ss);
                // (every warp of the block's 8 items has the same ss: the same sums in the same order)
                const float st = sqrtf(ss) * (SK_CLIP / 16.f / 127.f), inv = st > 0.f ? 1.f / st : 0.f;
                if (lane < 4) {
                    const float v = (lane == 0 ? y[0] : lane == 1 ? y[1] : lane == 2 ? y[2] : y[3]) * inv;
                    const float c = fminf(fmaxf(v, -127.f), 127.f);
                    si[(half * T + t) * 32 + 4 * j + lane] = __float2int_rn(c);
                    sc[(half * T + t) * 32 + 4 * j + lane] = fabsf(v - c) * st;
                }
                float * const af = reinterpret_cast<float *>(cB.skact + (size_t) t * SK_ACT + SK_PLB) + b * SKA_N;
                if (lane == 4 && e == 0) af[SKA_D] = st;
                if (lane == 5 && e == 0) af[SKA_SS] = ss;
                if (lane == 6 && e <= SK_J) af[SKA_P + e] = y[4];
            }
        }
        __syncthreads();
        const int k = warp / T, t = warp - k * T, it1 = i0 + k * ng;
        if (k < 2 && it1 < NI) {
            const int b = it1 >> 3, w = it1 & 7, v = si[(k * T + t) * 32 + lane];
            const float cl = wsum(sc[(k * T + t) * 32 + lane]);
            unsigned pw = 0;
#pragma unroll
            for (int p = 0; p < 8; p++) {
                const unsigned m = __ballot_sync(0xffffffffu, (v >> p) & 1);
                if (lane == p) pw = m;
            }
            int x = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            uint8_t * const ar = cB.skact + (size_t) t * SK_ACT;
            float * const af = reinterpret_cast<float *>(ar + SK_PLB) + b * SKA_N;
            if (lane < 8) reinterpret_cast<unsigned *>(ar + b * 256)[2 * (4 * lane + (w & 3)) + (w >> 2)] = pw;
            if (lane == 8) af[SKA_X + w] = __int_as_float(x);
            if (lane == 9) af[SKA_CL + w] = cl;
        }
        __syncthreads();
    }
}

// a block's copy of T rotated rows in shared memory at `at`: planes uint2 [T][SK_NB][32], then per row and 256-block the lanes'
// (factor of the popcounts, offset) float2 [T][SK_NB][4], then the products with c and the directions, float [T][1 + SK_J]
constexpr int SK_CFB = SK_NB * 4 * 8;
constexpr int sk_sm_bytes(int T) { return T * (SK_PLB + SK_CFB + (1 + SK_J) * 4); }
template <int T>
__device__ __forceinline__ void sk_fill(uint8_t * at) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < T * SK_PLB / 16; i += NT) {
        const int t = i / (SK_PLB / 16);
        cp_async16(at + i * 16, cB.skact + (size_t) t * SK_ACT + (i - t * (SK_PLB / 16)) * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (warp < T) {
        const float * af = reinterpret_cast<const float *>(cB.skact + (size_t) warp * SK_ACT + SK_PLB) + lane * SKA_N;
        const bool in = lane < SK_NB;
        const float4 a0 = in ? __ldcg(reinterpret_cast<const float4 *>(af)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 a1 = in ? __ldcg(reinterpret_cast<const float4 *>(af) + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float st = in ? __ldcg(af + SKA_D) : 0.f;
        float p[1 + SK_J];
#pragma unroll
        for (int k = 0; k <= SK_J; k++) p[k] = in ? __ldcg(af + SKA_P + k) : 0.f;
        // est_b = g st (2 sum_p +-2^p popcount_p - x): lane c of a row's four holds planes 2 c, 2 c + 1, weights 4^c (1, +-2)
        const int x = __float_as_int(a0.x) + __float_as_int(a0.y) + __float_as_int(a0.z) + __float_as_int(a0.w) +
                      __float_as_int(a1.x) + __float_as_int(a1.y) + __float_as_int(a1.z) + __float_as_int(a1.w);
        float2 * const cf = reinterpret_cast<float2 *>(at + T * SK_PLB) + (warp * SK_NB + lane) * 4;
        if (in)
#pragma unroll
            for (int c = 0; c < 4; c++) cf[c] = make_float2(st * (float) (2 << (2 * c)), -0.25f * st * (float) x);
        float * const sp = reinterpret_cast<float *>(at + T * (SK_PLB + SK_CFB)) + warp * (1 + SK_J);
#pragma unroll
        for (int k = 0; k <= SK_J; k++) {
            const float v = wsum(p[k]);
            if (lane == 0) sp[k] = v;
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// one tile (16 rows) against T rotated rows: lane l gets rows ra = l / 4 (a[0]) and ra + 8 (a[1]), the same on a row's 4 lanes
template <int T>
__device__ __forceinline__ void sk_tile(const uint8_t * p, const uint8_t * at, float (&a)[2][T]) {
    const int lane = threadIdx.x & 31, ra = lane >> 2, c = lane & 3, s1 = c == 3 ? -2 : 2;
    const uint2 * const pl = reinterpret_cast<const uint2 *>(at) + lane;
    const float2 * const cf = reinterpret_cast<const float2 *>(at + T * SK_PLB) + c;
    const float * const sp = reinterpret_cast<const float *>(at + T * (SK_PLB + SK_CFB));
    zero_acc<T, 2>(a);
#pragma unroll 1
    for (int i = 0; i < SK_NB / 4; i++) {
        const int4 g = ldw4(p + SK_G + ra * (SK_NB * 4) + 16 * i);
        int4 w[4];
#pragma unroll
        for (int k = 0; k < 4; k++) w[k] = ldw4(p + (4 * i + k) * 512 + 16 * lane);
        const int gw[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2 *>(&gw[k]));
            const uint4 wu = make_uint4((unsigned) w[k].x, (unsigned) w[k].y, (unsigned) w[k].z, (unsigned) w[k].w);
#pragma unroll
            for (int t = 0; t < T; t++) {
                int d[4];
                mma_b1(d, wu, pl[(t * SK_NB + 4 * i + k) * 32]);
                const float2 f = cf[(t * SK_NB + 4 * i + k) * 4];
                a[0][t] += gf.x * ((float) (d[0] + s1 * d[1]) * f.x + f.y);
                a[1][t] += gf.y * ((float) (d[2] + s1 * d[3]) * f.x + f.y);
            }
        }
    }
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
        for (int k = 0; k < 2; k++) {
            a[k][t] += __shfl_xor_sync(0xffffffffu, a[k][t], 1);
            a[k][t] += __shfl_xor_sync(0xffffffffu, a[k][t], 2);
            a[k][t] += sp[t * (1 + SK_J)];
        }
    }
}

// (v, i) of the warp's largest v, the smallest i among equals
__device__ __forceinline__ void wargmax(float & v, int & i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
}

// The draft head on the sketch (LSE: lm_head<1, .., LSE>'s results, for one sequence's list cW.draft_ids): row `row` of cB.qn, its
// rotated copy in cB.skact row 0. The list's first cW.sk_draft rows are screened: each block estimates its tiles' rows and scores
// the SK_KEEP best of them exactly (the rows of lm_head itself). The rows after them, the sequence's own words, are scored exactly as they stream. Returns true in the block that
// finished last: s_tok[0] = the best token, misc[LM_BEST] its true logit, misc[LM_LSE] the log-sum-exp over the list (estimates
// where there is no exact value), smp: the 32 best (value, id) of the exactly scored rows in cand and at SM_CAND.
constexpr int SK_KEEP = 8;
constexpr int SKD_AT = 4096, SKD_EST = (SKD_AT + sk_sm_bytes(1) + 127) / 128 * 128, SKD_CAP = 4096; // (shared memory: [SKD_CAP] estimates)
static_assert(U_D * 16 <= SKD_AT && SKD_EST + SKD_CAP * 4 <= SM_XB, "the sketch draft head's shared memory, below the B activations");
__device__ __noinline__ bool sk_draft_head(int row, int * s_tok, float2 * cand, bool smp, bool pen, float pres, float freq, int nx0) {
    uint8_t * const sm = smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
    const SX sx = make_sx(sm, U_D);
    float * const m = misc(sm);
    float * const est = reinterpret_cast<float *>(sm + SKD_EST);
    sk_fill<1>(sm + SKD_AT);
    volatile int * const xts = reinterpret_cast<volatile int *>(m + LM_XT);
    if (pen && tid < MAXD - 1) xts[tid] = ((volatile Ctl *) cB.ctl)->tok[1 + tid];
    fill_xs<1>(cB.qn, row, true, sx, m);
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
            sk_tile<1>(cW.sk + (size_t) s * SK_TILE, sm + SKD_AT, a);
            const int r = 16 * s + (lane >> 2);
            if ((lane & 3) == 0) {
                est[16 * k + (lane >> 2)] = r < nb ? a[0][0] * m[0] : -INFINITY;
                est[16 * k + (lane >> 2) + 8] = r + 8 < nb ? a[1][0] * m[0] : -INFINITY;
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
        if (lane == 0 && warp < SK_KEEP) {
            if (id >= 0) est[en] = v;
            bw[warp] = make_float2(v, __int_as_float(id));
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
    if (!s_last[0]) return false;
#if MK_PROFILE
    sub_stamp(0);
#endif
    // the last block: the grid's best rows and the sum. Warp NW - 1 the sum, every warp a share of the blocks' rows
    float * const tkv = reinterpret_cast<float *>(sm);
    int * const tki = reinterpret_cast<int *>(sm) + 512, * const tks = reinterpret_cast<int *>(sm) + 1024;
    {
        // list w: entries [32 w, + 32) and [32 w + NT, + 32) .. of the blocks' [G][SK_KEEP], each sorted (value, then entry), merged
        float v = -INFINITY;
        int id = -1, s = 0;
        const int n = G * SK_KEEP;
        float2 e[(MK_MAX_GRID * SK_KEEP + NT - 1) / NT];
#pragma unroll
        for (int k = 0; k < (MK_MAX_GRID * SK_KEEP + NT - 1) / NT; k++) {
            const int i = tid + k * NT;
            e[k] = i < n ? __ldcg(cB.blk_best + i) : make_float2(-INFINITY, __int_as_float(-1));
        }
        float dch = 0.f;
        float2 l[(MK_MAX_GRID + 31) / 32];
        if (warp == NW - 1) {
            dch = __ldcg(&cB.ctl->dchain);
#pragma unroll
            for (int k = 0; k < (MK_MAX_GRID + 31) / 32; k++)
                l[k] = lane + 32 * k < G ? __ldcg(cB.blk_lse + lane + 32 * k) : make_float2(-INFINITY, 0.f);
        }
        if (smp) {
#pragma unroll 1
            for (int k = 0; k < (MK_MAX_GRID * SK_KEEP + NT - 1) / NT; k++) {
                if (k * NT >= n) break;
                float bv = e[k].x;
                int bid = __float_as_int(e[k].y), bs = tid + k * NT;
                // a bitonic sort of the 32: halves sorted in opposite directions, merged at each size
#pragma unroll
                for (int h = 1; h <= 16; h *= 2)
#pragma unroll
                    for (int d = h; d >= 1; d >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
                        const int oi = __shfl_xor_sync(0xffffffffu, bid, d), os = __shfl_xor_sync(0xffffffffu, bs, d);
                        const bool up = (lane & (2 * h)) && h < 16; // (this run ascending)
                        if ((((lane & d) == 0) != up) == tk_before(ov, os, bv, bs)) {
                            bv = ov;
                            bid = oi;
                            bs = os;
                        }
                    }
                if (k == 0) {
                    v = bv;
                    id = bid;
                    s = bs;
                } else {
                    tk_merge(v, id, s, bv, bid, bs);
                }
            }
            tkv[tid] = v;
            tki[tid] = id;
            tks[tid] = s;
        } else {
            v = e[0].x;
            id = __float_as_int(e[0].y);
#pragma unroll
            for (int k = 1; k < (MK_MAX_GRID * SK_KEEP + NT - 1) / NT; k++)
                if (e[k].x > v || (e[k].x == v && __float_as_int(e[k].y) < id)) {
                    v = e[k].x;
                    id = __float_as_int(e[k].y);
                }
            wargmax(v, id);
            if (lane == 0) {
                tkv[warp] = v;
                tki[warp] = id;
            }
        }
        if (warp == NW - 1) {
            float mx = -INFINITY, t = 0.f;
#pragma unroll
            for (int k = 0; k < (MK_MAX_GRID + 31) / 32; k++) mx = fmaxf(mx, l[k].x);
            mx = wmax(mx);
#pragma unroll
            for (int k = 0; k < (MK_MAX_GRID + 31) / 32; k++) t += l[k].y * __expf(l[k].x - mx);
            t = wsum(t);
            if (lane == 0) {
                m[LM_LSE] = mx + __logf(t);
                m[LM_DCH] = dch;
            }
        }
    }
    __syncthreads();
    if (smp) {
        tk_tree16<1>(tkv, tki, tks);
        if (warp == 0) {
            const float v = tkv[lane];
            const int id = tki[lane];
            cand[lane] = make_float2(v, __int_as_float(id));
            reinterpret_cast<float2 *>(sm + SM_CAND)[lane] = make_float2(v, __int_as_float(id));
            if (lane == 0) {
                s_tok[0] = id;
                m[LM_BEST] = v;
            }
        }
    } else if (warp == 0) {
        float v = lane < NW ? tkv[lane] : -INFINITY;
        int id = lane < NW ? tki[lane] : 1 << 30;
        wargmax(v, id);
        if (lane == 0) {
            s_tok[0] = max(id, 0); // (no finite logit: token 0, as lm_head's)
            m[LM_BEST] = v;
        }
    }
    if (tid == 0) *cB.cnt = 0;
    __syncthreads();
#if MK_PROFILE
    sub_stamp(1);
#endif
    return true;
}
