// Decode attention on the row format (kvrow.cuh). Included from qwen38_mk.cu inside its anonymous namespace, behind its attention
// helpers, and by bench/kvrow_bench.cu.
//
// attn_core_row: split-K decode attention over (kv head, chunk) items on the row format, every row count and context. attn_core_t's
// partition (attn_dims, attn_chunk), item prologue and results (partials, (m, l) in natural units), its own arithmetic: Q int8 with
// one scale per row, a score = one int32 sum x Q's scale x K's scale + log2 of V's scale, P cut to u8 against the row's largest
// value in the tile, the rest carried to the lane's next position (8 / 8 slots: 16 bits, two products), P V in int32 per tile. Each of a
// row's floats depends on its own position and the keys before it alone, never on T.
//
// One block barrier per interval; tile t of the chunk goes through the intervals
//   t - NSK        K(t) and V(t)'s 16 B per row are issued (t + 3 - NSV: V(t)'s codes)
//   t - 1          K(t) to operand words in the registers of the warps that multiply next, its scales, V's
//   t              S(t) = Q K(t)^T
//   t + 1          softmax of tile t: P as u8
//   t + 2          O = O alpha + P V(t), V's operand words made from its codes on the way
// Warps 0 - 3 and 12 - 15 are two groups (one warp of each per scheduler) that take turns: one issues V's codes and multiplies S(t) while
// the other issues K's codes and both sides' 16 B per row, runs softmax(t - 1), whose scores it computed itself, and converts K(t + 1).
// Warps 4 - 11 run P V, 32 dims each.
constexpr int KVR_LDQ = HD + 16;   // int8 q row: 256 values, then {scale, -MAGIC scale, first accumulator value}
// P row: 32 high bytes, {alpha, tile maximum / 255}, with FINE 32 low bytes: 8 rows of an ldmatrix hit distinct banks
__host__ __device__ constexpr int kvr_ldp(bool fine) { return (fine ? 2 : 1) * ATP + 16; }
constexpr int KVR_NSK = 4, KVR_NVM = KVR_NSK + 3; // K stages; stages of V's 16 B per row (issued with K, read until t + 2)
__host__ __device__ constexpr int kvr_rp(int T) { return T <= 5 ? 32 : 48; }  // query rows shared memory holds
__host__ __device__ constexpr int kvr_nsv(int T) { return T <= 5 ? 4 : 3; }   // V stages
__host__ __device__ constexpr int kvr_smem(int T, bool fine) {
    return kvr_rp(T) * KVR_LDQ + 2 * kvr_rp(T) * AQ_LDS * 4 + 2 * kvr_rp(T) * kvr_ldp(fine) + 3 * ATP * 4 + KVR_NVM * ATP * 16 +
           (KVR_NSK + kvr_nsv(T)) * AQ_STG;
}
static_assert(kvr_smem(5, true) <= SM_TOTAL && kvr_smem(MAXT, true) <= SM_TOTAL, "attn_core_row shared memory");

__device__ __forceinline__ void kvr_imma_su(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) { // s8 x u8, onto d
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void kvr_imma_us(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, const int (&c)[4]) { // u8 x s8 + c
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
__device__ __forceinline__ void kvr_ldsm(unsigned (&a)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
// the codes of one side of a tile (rows row .. row + 31 of buffer q, rb bytes each) -> stage st (row stride KVQ_ROW), by 4 warps (wi)
__device__ __forceinline__ void kvr_cp_codes(int wi, int lane, const int8_t * q, unsigned row, unsigned rb, uint8_t * st) {
    const unsigned c = lane & 15, rp = lane >> 4, d = (unsigned) __cvta_generic_to_shared(st) + (2 * wi + rp) * KVQ_ROW + 16u * c;
    const int8_t * const p = q + (size_t) ((row + 2 * wi + rp) * rb + 16u * c); // (32 bits: rows < 2^23, ctx_limit)
#pragma unroll
    for (int k = 0; k < 4; k++) aqx_cp16(d + 8 * k * KVQ_ROW, p + 8 * k * rb, c, rb >> 4);
}
__device__ __forceinline__ void kvr_cp_meta(int lane, const __half * s, unsigned row, uint8_t * d, int ld) { // 16 B per row, one warp
    cp_async16(d + lane * ld, s + (size_t) (row + lane) * (HD / 32));
}

// FINE: the 8 / 8 slots' instance, P in 16 bits (pk_attn9r's note)
// The draft head's forms (T 1; mtp_attn.cuh has what they are for; DA 1: everything, np and t0 are 0; 2: a list, one row to store and
// nothing to record): the query row at position n, the K / V rows of positions n - r, r < R, stored from rows r of kbuf / vbuf; the
// np tiles of Bufs::da_ls, then those from tile t0 on; rec: the log of every tile's softmax sum to Bufs::da_rec
struct RowDA { int R, np, t0; bool rec; };
template <int T, bool FINE, int DA = 0>
__device__ __noinline__ void attn_core_row(const LayerW & W, int slot, int n, int b0, RowDA da = {1, 0, 0, false}) { // b0: att_rank
    static_assert(!DA || T == 1, "one query row");
    if constexpr (DA == 1) da.np = da.t0 = 0;
    if constexpr (DA == 2) da.R = 1, da.rec = false;
    uint8_t * const sm = smem;
    constexpr int R = 6 * T, RP = kvr_rp(T);
    constexpr int MT = (R + 15) / 16, MTA = MT > 2 ? MT : 2; // 16-row MMA tiles of query rows
    constexpr int KVR_LDP = kvr_ldp(FINE);
    constexpr int TP = ATP, NSK = KVR_NSK, NSV = kvr_nsv(T), LDS = AQ_LDS;
    static_assert(R <= RP && TP == 32, "32-position tiles");
    const int L_ctx = n + T;
    const int ws = DA ? 0 : mtp_ws(slot, n); // MK_MTP_WIN
    const int nt = DA ? da.np + (L_ctx + TP - 1) / TP - da.t0 : 0; // (ma_tiles)
    int nch, CS;
    attn_dims_w(DA ? nt * TP : L_ctx, ws, nch, CS);
    int8_t * const sQ = reinterpret_cast<int8_t *>(sm);                 // [RP][KVR_LDQ]
    float * const sS = reinterpret_cast<float *>(sm + RP * KVR_LDQ);    // [2][RP][LDS]; pad columns: m (32), l (33)
    uint8_t * const sP = reinterpret_cast<uint8_t *>(sS + 2 * RP * LDS); // [2][RP][KVR_LDP]
    float * const sI = reinterpret_cast<float *>(sP + 2 * RP * KVR_LDP); // [3][32] 1 / S of V's rows
    uint8_t * const vmr = reinterpret_cast<uint8_t *>(sI + 3 * TP);      // [KVR_NVM][32][16]
    uint8_t * const kring = vmr + KVR_NVM * TP * 16;                     // [NSK] stages
    uint8_t * const vring = kring + NSK * AQ_STG;                        // [NSV] stages
    int * const sT = reinterpret_cast<int *>(vring + NSV * AQ_STG);      // DA with a list: the positions of the chunk's tiles
    static_assert(DA != 2 || kvr_smem(T, FINE) + MA_CHUNK * 4 <= SM_TOTAL, "attn_core_row shared memory");
    const int wsr = kv_ws(L_ctx), wsm = kv_wsm(wsr);
    const int kbm = cB.kvb[0][slot], vbm = cB.kvb[1][slot];

    for (int item = att_rank(b0); item < NKV * nch; item += gridDim.x) {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, tig = lane & 3, wi = warp & 3;
        const int g = item / nch, c = item % nch;
        int c0, c1;
        int i0 = 0, tl = 0; // DA: the chunk's first tile in the order they are read; c0: tile t's position is c0 + 32 t off the list
        if constexpr (DA) {
            i0 = c * (CS / TP);
            c0 = (da.t0 + i0 - da.np) * TP;
            c1 = c0 + min(CS / TP, nt - i0) * TP;
            if (da.np && tid < MA_CHUNK && i0 + tid < nt) tl = i0 + tid < da.np ? __ldcg(cB.da_ls + i0 + tid) * TP : c0 + tid * TP;
        } else {
        attn_chunk(c, ws, CS, L_ctx, c0, c1);
        }
        auto tpos = [&](int t) { return DA && da.np ? sT[t] : c0 + t * TP; };
        // ---- item prologue: q rows -> sQ, this cycle's K / V rows -> cache, m / l. The q rows' loads first, then the q-norm and RoPE
        // ones (issued last, the q loads queue behind those)
        float qv[MT][8], qw[8];
        const float * const qb = cB.qbuf;
#pragma unroll
        for (int k2 = 0; k2 < MT; k2++) {
            const int r = min(warp + 16 * k2, R - 1);
            load8(qb + (r % T) * QG + (g * 6 + r / T) * 512 + lane * 8, qv[k2]);
        }
        load8_ro(W.qn + lane * 8, qw);
        constexpr bool RT1 = 16 % T == 0; // the warp's rows are one token: one RoPE row
        float2 rcw[8];
        if constexpr (RT1) rope_row(rcw, n + warp % T, lane);
        (void) rcw;
#pragma unroll
        for (int k2 = 0; k2 < MT; k2++) {
            const int r = warp + 16 * k2;
            int8_t * const qr = sQ + r * KVR_LDQ;
            if (r < R) {
                float v[8]; // (a copy, not a pointer into qv: attn_core_t's note)
#pragma unroll
                for (int k = 0; k < 8; k++) v[k] = qv[k2][k];
                float2 rc[8];
                if constexpr (RT1) {
#pragma unroll
                    for (int k = 0; k < 8; k++) rc[k] = rcw[k];
                } else {
                    rope_row(rc, n + r % T, lane);
                }
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) ss = __fmaf_rn(v[k], v[k], ss);
                const float rs = rsqrtf(__fmaf_rn(wsum(ss), 1.f / 256.f, EPS));
#pragma unroll
                for (int k = 0; k < 8; k++) v[k] *= rs * qw[k];
                float o[8];
#pragma unroll
                for (int k = 0; k < 8; k++) o[k] = __shfl_xor_sync(0xffffffffu, v[k], 4);
                if (lane < 8) {
#pragma unroll
                    for (int k = 0; k < 8; k++)
                        v[k] = lane < 4 ? fms2(v[k], rc[k].x, o[k], rc[k].y) : fma2(o[k], rc[k].y, v[k], rc[k].x);
                }
                fwht256(v);
                float am = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) am = fmaxf(am, fabsf(v[k]));
                am = wmax(am);
                const float id = am > 0.f ? __fdiv_rn(127.0f, am) : 0.f;
                unsigned x[2] = {0u, 0u};
                int sq = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int i = __float2int_rn(__fmul_rn(v[k], id));
                    sq += i;
                    x[k >> 2] |= ((unsigned) i & 0xffu) << (8 * (k & 3));
                }
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o2);
                // (kvr_k_words' order: this lane's group is k-step lane & 7 of tig = lane >> 3)
                *reinterpret_cast<unsigned *>(qr + 32 * (lane & 7) + 4 * (lane >> 3)) = x[0];
                *reinterpret_cast<unsigned *>(qr + 32 * (lane & 7) + 16 + 4 * (lane >> 3)) = x[1];
                if (lane == 0) {
                    const float qs = __fmul_rn(am, 0.0625f * KVR_L2E / 127.0f);
                    *reinterpret_cast<float4 *>(qr + HD) = make_float4(qs, __fmul_rn(-KVR_MAGIC, qs), __int_as_float(KVR_MAGIC_I - 128 * sq), 0.f);
                }
            } else { // padding: zero scores, P 0 in both buffers, alpha 1, maximum 0
                *reinterpret_cast<uint2 *>(qr + 8 * lane) = make_uint2(0u, 0u);
                if (lane == 0) *reinterpret_cast<float4 *>(qr + HD) = make_float4(0.f, 0.f, KVR_MAGIC, 0.f);
                if (lane < 4) {
#pragma unroll
                    for (int b = 0; b < 2; b++) *reinterpret_cast<uint2 *>(sP + (b * RP + r) * KVR_LDP + 8 * lane) = make_uint2(0u, 0u);
                } else if (lane < 6) {
                    *reinterpret_cast<float2 *>(sP + ((lane - 4) * RP + r) * KVR_LDP + 32) = make_float2(1.f, 0.f);
                }
            }
        }
        const int pn0 = max(c0, n), np = DA ? da.R : min(c1, n + T) - pn0;
        for (int j = NW - 1 - warp; j < 2 * np; j += NW) { // attn_core_t's K / V row jobs
            const bool vr = j >= np;
            const int t = DA ? (vr ? j - np : j) : pn0 + (vr ? j - np : j) - n, pp = DA ? n - t : n + t;
            if (DA && (pp < c0 + max(0, da.np - i0) * TP || pp >= c1)) continue; // (another chunk's; new rows are never on the list)
            float v[8];
            if (!vr) {
                load8(cB.kbuf + t * KVD + g * 256 + lane * 8, v);
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) ss = __fmaf_rn(v[k], v[k], ss);
                const float rs = rsqrtf(__fmaf_rn(wsum(ss), 1.f / 256.f, EPS));
#pragma unroll
                for (int k = 0; k < 8; k++) v[k] *= rs * W.kn[lane * 8 + k];
                rope8(v, lane, pp);
                kv_store(0, slot, g, pp, v);
            } else {
                load8(cB.vbuf + t * KVD + g * 256 + lane * 8, v);
                kv_store(1, slot, g, pp, v);
            }
        }
        if (tid < RP) {
            sS[tid * LDS + 32] = KVR_NEG;
            sS[tid * LDS + 33] = 0.f;
        }
        __threadfence_block();
        // ---- the tiles of this chunk: jt < jtr_* from the main buffers (kbm / vbm bits), the others from the 8-bit rings
        const int ntl = (c1 - c0 + TP - 1) / TP;
        int jtr_k = kv_ring_tile(cB.kvrp[0][slot] != nullptr, wsr, c0, TP), jtr_v = kv_ring_tile(cB.kvrp[1][slot] != nullptr, wsr, c0, TP);
        if constexpr (DA) {
            if (da.np && tid < ntl) sT[tid] = tl;
            const int old = __syncthreads_count(tid < ntl && tl < wsr);
            if (da.np) {
                if (jtr_k != 0x7fffffff) jtr_k = old;
                if (jtr_v != 0x7fffffff) jtr_v = old;
            }
        } else {
        __syncthreads();
        }
        const unsigned rowb = (unsigned) g * (unsigned) cB.kvn;
        auto rrow = [&](int t) { // (kv_tile_src's ring row)
            int r0 = wsm + (tpos(t) - wsr);
            if (r0 >= cB.kvrc) r0 -= cB.kvrc;
            return (unsigned) g * cB.kvrc + r0;
        };
        // the copies of interval jt (all TP rows of a tile: those past the context weigh nothing): V(jt + NSV - 3) into the stage of V(jt - 3),
        // K(jt + NSK) into K(jt)'s with V's 16 B per row. An interval is as long as its busiest warp's work, so V's codes go to the group that
        // multiplies, and the 16 B per row to warps 2 and 3 of the group that converts: past 32 query rows its warps 0 and 1 have two softmax
        // groups. Each call commits one group, an empty one too: land() counts them
        auto issue_v = [&](int jt) {
            const int tv = jt + NSV - 3;
            if (tv >= 0 && tv < ntl) {
                const bool rg = tv >= jtr_v;
                kvr_cp_codes(wi, lane, rg ? cB.kvrp[1][slot] : cB.kvp[1][slot], rg ? rrow(tv) : rowb + tpos(tv), rg ? HD : 32 * vbm, vring + (tv % NSV) * AQ_STG);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        auto issue_k = [&](int jt) {
            const int tk = jt + NSK;
            if (tk < ntl) {
                const bool rg = tk >= jtr_k, rv = tk >= jtr_v;
                const unsigned rk = rg ? rrow(tk) : rowb + tpos(tk);
                kvr_cp_codes(wi, lane, rg ? cB.kvrp[0][slot] : cB.kvp[0][slot], rk, rg ? HD : 32 * kbm, kring + (tk % NSK) * AQ_STG);
                if (wi == 2) kvr_cp_meta(lane, rg ? cB.kvrs[0][slot] : cB.kvs[0][slot], rk, kring + (tk % NSK) * AQ_STG + HD, KVQ_ROW);
                if (wi == 3) kvr_cp_meta(lane, rv ? cB.kvrs[1][slot] : cB.kvs[1][slot], rv ? rrow(tk) : rowb + tpos(tk), vmr + (tk % KVR_NVM) * TP * 16, 16);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        const int sg = warp < 4 ? 0 : warp >= 12 ? 1 : -1; // group sg converts in the intervals with (jt & 1) != sg
        // by the end of interval jt K(jt + 2) and V(jt - 1) have landed. A group's commits alternate, K's when it converts and V's when it
        // multiplies: K(jt + 2) is two commits back in the group that converts; V(jt - 1) is one back in the same group with 3 V stages, two
        // back in the group that multiplies with 4
        auto land = [&](bool conv) {
            if (NSV == 4) asm volatile("cp.async.wait_group 2;" ::: "memory");
            else if (conv) asm volatile("cp.async.wait_group 1;" ::: "memory");
        };
        static_assert(NSK == 4 && (NSV == 3 || NSV == 4), "land()");
        if (sg >= 0) {
#pragma unroll
            for (int jt = -NSK; jt < -1; jt++)
                if (sg != (jt & 1)) issue_k(jt);
                else issue_v(jt);
            land(sg != 0); // (interval -2)
        }
        __syncthreads();

        float acc[MTA][4][4]; // P V warps: O rows 16 i + {g8, g8 + 8}, dims 32 wn + 8 tig + jj and + 4; the groups: K's words and scales
#pragma unroll
        for (int i = 0; i < MTA; i++) aqx_zero(acc[i]);
        for (int jt = -1; jt < ntl + 2; jt++) {
            const bool conv = sg >= 0 && sg != (jt & 1);
            if (conv) {
                issue_k(jt);
                // ---- softmax of tile jt - 1. Lane l4 of a row's quad holds positions 8 k + 2 l4 + {0, 1} (k 0 .. 3), columns 8 l4 ..
                if (jt >= 1 && jt <= ntl) {
                    const int jp = jt - 1, b = jp & 1, tb = tpos(jp), l4 = tig;
                    const float4 * const ivp = reinterpret_cast<const float4 *>(sI + (jp % 3) * TP + 8 * l4);
                    const float4 iv0 = ivp[0], iv1 = ivp[1];
                    const float iv[8] = {iv0.x, iv0.y, iv0.z, iv0.w, iv1.x, iv1.y, iv1.z, iv1.w};
#pragma unroll
                    for (int sub = 0; sub < RP / 32 + (RP % 32 != 0); sub++) {
                        if (32 * sub + 8 * wi >= R) continue; // (warp-uniform)
                        const int r = 32 * sub + 8 * wi + g8; // rows >= R are not stored
                        const float4 * const srow = reinterpret_cast<const float4 *>(sS + (b * RP + r) * LDS + 8 * l4);
                        const float4 s0 = srow[0], s1 = srow[1];
                        float s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                        const int lim = n + r % T;
                        if (tb + TP - 1 > n) { // causal mask: row token t sees positions <= n + t
#pragma unroll
                            for (int k = 0; k < 8; k++)
                                if (tb + 8 * (k >> 1) + 2 * l4 + (k & 1) > lim) s[k] = -INFINITY;
                        }
                        float mt = fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])), fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
                        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
                        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
                        mt = fmaxf(mt, KVR_NEG);
                        float * const st = sS + r * LDS + 32;
                        const float2 ml = *reinterpret_cast<const float2 *>(st);
                        const float mn = fmaxf(ml.x, mt), al = kvr_ex2(__fsub_rn(ml.x, mn)), pm = kvr_ex2(__fsub_rn(mt, mn));
                        float ps = 0.f;
                        // P x 255 in the second byte of e x 255 + 1.5 x 2^15 (0x47400000), cut, with 8 more bits in the first: FINE uses both,
                        // else the first byte is added to the lane's next position (0.5 to its first): their sum is right to half a step
                        unsigned w[8], rest = 128u;
#pragma unroll
                        for (int k = 0; k < 8; k++) {
                            const float e = kvr_ex2(__fsub_rn(s[k], mt));
                            ps = __fmaf_rn(e, iv[k], ps);
                            w[k] = __float_as_uint(__fmaf_rn(e, 255.f, __uint_as_float(0x47400000u | (FINE ? 0u : rest))));
                            rest = w[k] & 0xffu;
                        }
                        ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, 2));
                        ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, 1));
                        __syncwarp(); // the quad's (m, l) reads before lane l4 == 0 rewrites them (shfl.sync orders no memory)
                        if (r < R) {
                            uint8_t * const prow = sP + (b * RP + r) * KVR_LDP;
                            const unsigned p0 = __byte_perm(__byte_perm(w[0], w[1], 0x0051), __byte_perm(w[2], w[3], 0x0051), 0x5410);
                            const unsigned p1 = __byte_perm(__byte_perm(w[4], w[5], 0x0051), __byte_perm(w[6], w[7], 0x0051), 0x5410);
                            if constexpr (FINE) {
                                *reinterpret_cast<unsigned *>(prow + 48 + 4 * l4) = __byte_perm(__byte_perm(w[0], w[1], 0x0040), __byte_perm(w[2], w[3], 0x0040), 0x5410);
                                *reinterpret_cast<unsigned *>(prow + 64 + 4 * l4) = __byte_perm(__byte_perm(w[4], w[5], 0x0040), __byte_perm(w[6], w[7], 0x0040), 0x5410);
                            }
                            *reinterpret_cast<unsigned *>(prow + 4 * l4) = p0;
                            *reinterpret_cast<unsigned *>(prow + 16 + 4 * l4) = p1;
                            if (l4 == 0) {
                                *reinterpret_cast<float2 *>(st) = make_float2(mn, __fmaf_rn(ml.y, al, __fmul_rn(ps, pm)));
                                *reinterpret_cast<float2 *>(prow + 32) = make_float2(al, __fmul_rn(pm, 1.f / 255.f));
                                if constexpr (DA)
                                    if (da.rec) cB.da_rec[(size_t) (da.t0 + i0 + jp) * NH + g * 6 + r] = (mt + kvr_lg2(ps)) * (1.f / KVR_L2E);
                            }
                        }
                    }
                }
                // ---- K(jt + 1) -> this group's operand words: position 8 wi + g8; the scales of positions 8 wi + 2 tig + {0, 1}
                if (jt + 1 < ntl) {
                    const int t = jt + 1;
                    const uint8_t * const kst = kring + (t % NSK) * AQ_STG, * const row = kst + (8 * wi + g8) * KVQ_ROW;
                    if (t >= jtr_k || kbm == 8) kvr_k_words<8>(row, tig, acc[0]);
                    else if (kbm == 5) kvr_k_words<5>(row, tig, acc[0]);
                    else kvr_k_words<6>(row, tig, acc[0]);
                    const uint8_t * const vm = vmr + (t % KVR_NVM) * TP * 16;
                    float iv[2];
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const int p = 8 * wi + 2 * tig + i;
                        const uint2 mk = *reinterpret_cast<const uint2 *>(kst + p * KVQ_ROW + HD), mv = *reinterpret_cast<const uint2 *>(vm + 16 * p);
                        const float sv = kvr_scale(mv.x, mv.y);
                        acc[1][0][i] = kvr_scale(mk.x, mk.y);
                        acc[1][0][2 + i] = kvr_lg2(sv);
                        iv[i] = kvr_inv(sv);
                    }
                    if (g8 == 0) *reinterpret_cast<float2 *>(sI + (t % 3) * TP + 8 * tig + 2 * wi) = make_float2(iv[0], iv[1]);
                }
            } else if (sg >= 0) {
                issue_v(jt);
                // ---- S(jt) = Q K(jt)^T from the words this group made in the interval before
                if (jt >= 0 && jt < ntl) {
                    const unsigned qaddr = (unsigned) __cvta_generic_to_shared(sQ + (lane & 15) * KVR_LDQ + (lane >> 4) * 16);
                    float3 qs[MT][2];
                    int d[MT][4];
#pragma unroll
                    for (int i = 0; i < MT; i++) {
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            const float4 x = *reinterpret_cast<const float4 *>(sQ + (16 * i + g8 + 8 * j) * KVR_LDQ + HD);
                            qs[i][j] = make_float3(x.x, x.y, x.z);
                        }
                        d[i][0] = d[i][1] = __float_as_int(qs[i][0].z);
                        d[i][2] = d[i][3] = __float_as_int(qs[i][1].z);
                    }
#pragma unroll
                    for (int kb = 0; kb < HD / 32; kb++)
#pragma unroll
                        for (int i = 0; i < MT; i++) {
                            unsigned a[4];
                            kvr_ldsm(a, qaddr + 16 * i * KVR_LDQ + 32 * kb);
                            kvr_imma_su(d[i], a, __float_as_uint(acc[0][kb >> 1][2 * (kb & 1)]), __float_as_uint(acc[0][kb >> 1][2 * (kb & 1) + 1]));
                        }
                    float * const so = sS + ((jt & 1) * RP + g8) * LDS + 8 * tig + 2 * wi;
#pragma unroll
                    for (int i = 0; i < MT; i++)
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            const float x0 = __fmaf_rn(__int_as_float(d[i][2 * j]), qs[i][j].x, qs[i][j].y);
                            const float x1 = __fmaf_rn(__int_as_float(d[i][2 * j + 1]), qs[i][j].x, qs[i][j].y);
                            *reinterpret_cast<float2 *>(so + (16 * i + 8 * j) * LDS) =
                                make_float2(__fmaf_rn(x0, acc[1][0][0], acc[1][0][2]), __fmaf_rn(x1, acc[1][0][1], acc[1][0][3]));
                        }
                }
            } else if (jt >= 2) {
                // ---- O = O alpha + P V of tile jt - 2
                const int wn = warp - 4, jp = jt - 2, b = jp & 1;
                const uint8_t * const vst = vring + (jp % NSV) * AQ_STG, * const vm = vmr + (jp % KVR_NVM) * TP * 16;
                unsigned bf[2][4];
                if (jp >= jtr_v || vbm == 8) kvr_v_words<8>(vst, vm, wn, g8, tig, bf);
                else kvr_v_words<5>(vst, vm, wn, g8, tig, bf); // (V has 5 bits in every low-bit slot of the format, 8 or 5 / 6 on K's side)
                const unsigned paddr = (unsigned) __cvta_generic_to_shared(sP + (b * RP + (lane & 15)) * KVR_LDP + (lane >> 4) * 16);
                const int mg[4] = {KVR_MAGIC_I, KVR_MAGIC_I, KVR_MAGIC_I, KVR_MAGIC_I};
                constexpr float mz = FINE ? -KVR_MAGIC * (1.f + 1.f / 256.f) : -KVR_MAGIC; // (both passes')
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    const float2 a0 = *reinterpret_cast<const float2 *>(sP + (b * RP + 16 * i + g8) * KVR_LDP + 32);
                    const float2 a1 = *reinterpret_cast<const float2 *>(sP + (b * RP + 16 * i + g8 + 8) * KVR_LDP + 32);
                    const float n0 = __fmul_rn(mz, a0.y), n1 = __fmul_rn(mz, a1.y);
                    unsigned a[4];
                    kvr_ldsm(a, paddr + 16 * i * KVR_LDP);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int d[4];
                        kvr_imma_us(d, a, bf[0][j], bf[1][j], mg);
                        acc[i][j][0] = __fmaf_rn(__int_as_float(d[0]), a0.y, __fmaf_rn(acc[i][j][0], a0.x, n0));
                        acc[i][j][1] = __fmaf_rn(__int_as_float(d[1]), a0.y, __fmaf_rn(acc[i][j][1], a0.x, n0));
                        acc[i][j][2] = __fmaf_rn(__int_as_float(d[2]), a1.y, __fmaf_rn(acc[i][j][2], a1.x, n1));
                        acc[i][j][3] = __fmaf_rn(__int_as_float(d[3]), a1.y, __fmaf_rn(acc[i][j][3], a1.x, n1));
                    }
                    if constexpr (FINE) { // the low bytes' products
                        const float g0 = __fmul_rn(a0.y, 1.f / 256.f), g1 = __fmul_rn(a1.y, 1.f / 256.f);
                        kvr_ldsm(a, paddr + 16 * i * KVR_LDP + 48);
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            int d[4];
                            kvr_imma_us(d, a, bf[0][j], bf[1][j], mg);
                            acc[i][j][0] = __fmaf_rn(__int_as_float(d[0]), g0, acc[i][j][0]);
                            acc[i][j][1] = __fmaf_rn(__int_as_float(d[1]), g0, acc[i][j][1]);
                            acc[i][j][2] = __fmaf_rn(__int_as_float(d[2]), g1, acc[i][j][2]);
                            acc[i][j][3] = __fmaf_rn(__int_as_float(d[3]), g1, acc[i][j][3]);
                        }
                    }
                }
            }
            if (sg >= 0) land(conv);
            __syncthreads();
        }
        if (warp >= 4 && warp < 12) {
            const int wn = warp - 4;
#pragma unroll
            for (int i = 0; i < MT; i++) { // attn_core_q8_t's stores: a lane's 8 dims of a row are one 32-byte sector
                const int r0 = 16 * i + g8, d0 = 32 * wn + 8 * tig;
                if (r0 < R) {
                    float4 * o = reinterpret_cast<float4 *>(cB.apart + ((size_t) item * AR + r0) * 256 + d0);
                    o[0] = make_float4(acc[i][0][0], acc[i][1][0], acc[i][2][0], acc[i][3][0]);
                    o[1] = make_float4(acc[i][0][1], acc[i][1][1], acc[i][2][1], acc[i][3][1]);
                }
                if (r0 + 8 < R) {
                    float4 * o = reinterpret_cast<float4 *>(cB.apart + ((size_t) item * AR + r0 + 8) * 256 + d0);
                    o[0] = make_float4(acc[i][0][2], acc[i][1][2], acc[i][2][2], acc[i][3][2]);
                    o[1] = make_float4(acc[i][0][3], acc[i][1][3], acc[i][2][3], acc[i][3][3]);
                }
            }
        }
        if (tid < R) { // (attn_combine's natural units; a row that sees nothing of the chunk: l 0, any m far below)
            const float2 ml = *reinterpret_cast<const float2 *>(sS + tid * LDS + 32);
            cB.aml[item * AR + tid] = make_float2(__fmul_rn(ml.x, 1.f / KVR_L2E), ml.y);
        }
        __syncthreads();
    }
}
