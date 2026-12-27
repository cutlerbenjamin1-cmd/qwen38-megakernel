// The attention of the draft head's own layer (K / V slot N_ATT_SLOTS - 1) for ONE query row, decode launches of one sequence on
// the q8 / low-bit cache. Included by qwen38_mk.cu behind attn_combine, and by bench/mtp_attn_bench.cu.
// One row, because every pass of the draft head needs one row's output: a draft step has one, and of a cycle's catch-up rows
// only the last one's output is read, the others are there for their K / V (mtp_pass<R, 1>).
// - Full scan: attn_core_q8_t<1>'s partition and per-row arithmetic, bit for bit (bench/mtp_attn_bench check).
// Two kernels: mtp_attn for the q8 / q4 .. q7 formats, attn_core_row<1, FINE, 1 | 2> (attn_row.cuh) for a slot in the row format.
// - List: the tiles (ATP positions each) named by Bufs::da_ls and every tile from MA_NEW positions back on. The first draft pass
//   of a launch reads everything and records what each tile weighed, the later ones read the tiles that weighed most: the draft
//   head looks far back (a plain window of 4,096 positions loses 3.7% of the accepted tokens), but where it looks hardly
//   changes within one launch. Only drafts depend on it, no output.

constexpr int MA_SLOT = N_ATT_SLOTS - 1;
constexpr int MA_NQ = NH / NKV;      // query rows per kv head (6; the MMA fragments hold 8, rows 6 and 7 are read by nobody)
constexpr int MA_NS = 5;             // stages of the K and of the V ring
constexpr int MA_LDH = HD + 8, MA_LDP = ATP + 8;
constexpr int SM_MA_K = 8 * MA_LDH * 2, SM_MA_V = SM_MA_K + MA_NS * AQ_STG, SM_MA_S = SM_MA_V + MA_NS * AQ_STG,
              SM_MA_P = SM_MA_S + 2 * 8 * AQ_LDS * 4, SM_MA_T = SM_MA_P + 2 * 8 * MA_LDP * 2;
static_assert(SM_MA_T + MA_CHUNK * 4 <= SM_TOTAL, "mtp_attn shared memory");
static_assert(MA_NQ == 6 && ATP == 32, "mtp_attn: 6 query rows per kv head, 32-position tiles");

// A pass reads the np tiles of Bufs::da_ls (0: none), then the tiles t0, t0 + 1, .. up to the one that holds position lc - 1
// (np = t0 = 0: every tile). The number of tiles, and the positions attn_dims splits them as (attn_combine's n + 1)
__device__ __forceinline__ int ma_tiles(int np, int t0, int lc) { return np + (lc + ATP - 1) / ATP - t0; }

// one side (w: 0 K, 1 V) of the tile at position p0, `rows` of them written, to stage st; by WG warps (wi: this one)
template <int WG>
__device__ __forceinline__ void ma_copy(int w, int g, int p0, int rows, int wsr, int wsm, int bits, int has_ring, uint8_t * st, int wi) {
    const int lane = threadIdx.x & 31;
    const bool ring = has_ring && p0 >= wsr;
    const int8_t * q;
    const __half * s;
    if (rows == ATP) {
        unsigned row;
        if (ring) { // (kv_tile_src's ring row)
            int r0 = wsm + (p0 - wsr);
            if (r0 >= cB.kvrc) r0 -= cB.kvrc;
            row = (unsigned) g * cB.kvrc + r0;
            q = cB.kvrp[w][MA_SLOT];
            s = cB.kvrs[w][MA_SLOT];
        } else {
            row = (unsigned) g * cB.kvn + p0;
            q = cB.kvp[w][MA_SLOT];
            s = cB.kvs[w][MA_SLOT];
        }
        aqx_side<WG>(wi, lane, q, s, row, ring ? 8 : bits, st);
    } else { // the newest tile: zero scales past its last row
        kv_tile_src(w, MA_SLOT, g, p0, wsr, wsm, bits, ring, q, s);
        aq_issue<32 * WG, true>(32 * wi + lane, st, q, s, rows, st, q, s, -1, ring ? 8 : bits, 8);
    }
}

// an MMA whose rows 8 .. 15 are zero: c0, c1 = the lane's two elements of its row g8
__device__ __forceinline__ void ma_mma(float & c0, float & c1, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    float d0, d1;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%8,%5,%8}, {%6,%7}, {%0,%1,%9,%9};"
                 : "+f"(c0), "+f"(c1), "=f"(d0), "=f"(d1)
                 : "r"(a0), "r"(a2), "r"(b0), "r"(b1), "r"(0u), "f"(0.f));
}
// the A fragments of rows 0 .. 7, columns c .. c + 15 (addr: this lane's row and half, ma_frag_row)
__device__ __forceinline__ void ma_ldm(unsigned & a0, unsigned & a2, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(a0), "=r"(a2) : "r"(addr));
}
__device__ __forceinline__ int ma_frag_row(int lane, int ld) { return (lane & 7) * ld + ((lane >> 3) & 1) * 8; }

// The kernel for slots that are not in the row format: a build without those formats (KV_OLD 0) leaves it out.
// pos: the query row's position (row 0 of qbuf); the pass also stores the K / V rows of positions pos - r, r < R (rows r of
// kbuf / vbuf). np, t0: ma_tiles. rec (full scan): Bufs::da_rec gets the log of every tile's softmax sum per head.
// Interval j multiplies S(j) = Q K(j)^T (warps 0-3), P(j - 2) V(j - 2) (warps 4-11), runs the softmax of tile j - 1 (warp 12),
// expands the low-bit K(j + 1) and V(j - 1) to bytes (warps 4-11 and 13-15, V's last 8 rows 4-11: the softmax warp sets the
// pace when it expands rows too) and issues the copies of K(j + 4) and V(j + 2) (warps 12-15) into the stages
// that K(j - 1) and V(j - 3) left at the last barrier. So a copy has two intervals to land (three on an all-q8 slot, which has
// nothing to expand): with one row the products are short and the copies' latency sets the pace.
#if !defined(KV_OLD) || KV_OLD
#define MA_OLD 1
#else
#define MA_OLD 0
#endif
#if MA_OLD
// LS: the pass has a list (a draft step: one row to store, nothing to record); without it np and t0 are 0. An instance each: the
// scan of everything keeps no list in its registers
template <bool LS>
__device__ __noinline__ void mtp_attn(const LayerW & W, int pos, int R, int np, int t0, bool rec) {
    if constexpr (LS) R = 1, rec = false;
    else np = t0 = 0;
    uint8_t * const sm = smem;
    constexpr int TP = ATP, LDH = MA_LDH, LDP = MA_LDP, LDS = AQ_LDS, NS = MA_NS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, tig = lane & 3;
    __half * const sQ = reinterpret_cast<__half *>(sm);             // [8][LDH]
    uint8_t * const kring = sm + SM_MA_K, * const vring = sm + SM_MA_V; // [NS][AQ_STG]
    float * const sS = reinterpret_cast<float *>(sm + SM_MA_S);     // [2][8][LDS]; column 34: alpha
    __half * const sP = reinterpret_cast<__half *>(sm + SM_MA_P);   // [2][8][LDP]
    int * const sT = reinterpret_cast<int *>(sm + SM_MA_T);         // list: the positions of the chunk's tiles
    const int lc = pos + 1, nt = ma_tiles(np, t0, lc), last_rows = ((lc - 1) & (TP - 1)) + 1;
    int nch, cs;
    attn_dims(nt * TP, nch, cs);
    const int wsr = kv_ws(lc), wsm = kv_wsm(wsr);
    const KvFmt kf = kv_fmt(MA_SLOT);
    const bool low = kf.kb != 8 || kf.vb != 8;
    for (int item = blockIdx.x; item < NKV * nch; item += gridDim.x) {
        const int g = item / nch, i0 = (item - g * nch) * (cs / TP), ntl = min(cs / TP, nt - i0);
        const int pb = (t0 + i0 - np) * TP; // (tile t's position when it is not on the list)
        auto tpos = [&](int t) { return np ? sT[t] : pb + t * TP; };
        auto rows = [&](int t) { return i0 + t == nt - 1 ? last_rows : TP; };

        // ---- one round of small loads: the query row, its norm weights and RoPE row, the first tiles' positions
        // (unconditional: arrays assigned under a condition would live in local memory)
        float qv[8], qw[8];
        float2 rc[8];
        load8(cB.qbuf + (g * MA_NQ + min(warp, MA_NQ - 1)) * 512 + lane * 8, qv);
        load8_ro(W.qn + lane * 8, qw);
        rope_row(rc, pos, lane);
        int h0 = pb, h1 = pb + TP, h2 = pb + 2 * TP, h3 = pb + 3 * TP, tl = 0;
        if (np) {
            const int * const ls = cB.da_ls + i0;
            if (i0 < np) h0 = __ldcg(ls) * TP;
            if (i0 + 1 < np) h1 = __ldcg(ls + 1) * TP;
            if (i0 + 2 < np) h2 = __ldcg(ls + 2) * TP;
            if (i0 + 3 < np) h3 = __ldcg(ls + 3) * TP;
            if (tid < ntl) tl = i0 + tid < np ? __ldcg(ls + tid) * TP : pb + tid * TP;
        }
        // commit groups {K(0)}, {K(1)}, {K(2), V(0)}, {K(3), V(1)}: those of the intervals -4 .. -1
        auto fill = [&]() {
#pragma unroll 1
            for (int k = 0; k < 4; k++) {
                if (k < ntl) ma_copy<NW>(0, g, k == 0 ? h0 : k == 1 ? h1 : k == 2 ? h2 : h3, rows(k), wsr, wsm, kf.kb, kf.kr, kring + k * AQ_STG, warp);
                if (k >= 2 && k - 2 < ntl) ma_copy<NW>(1, g, k == 2 ? h0 : h1, rows(k - 2), wsr, wsm, kf.vb, kf.vr, vring + (k - 2) * AQ_STG, warp);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        };
        auto landed = [&]() { // what the next interval reads
            if (low) asm volatile("cp.async.wait_group 2;" ::: "memory");
            else asm volatile("cp.async.wait_group 3;" ::: "memory");
        };
        // the first copies go out here, unless one of their tiles gets a row from this pass
        const bool early = np + (pos - R + 1) / TP - t0 - i0 >= min(4, ntl);
        if (early) fill();

        // ---- item prologue, attn_core_t's: q row -> sQ, this pass's K / V rows -> cache
        if (warp < MA_NQ) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = qv[k];
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) ss += v[k] * v[k];
            const float rs = rsqrtf(wsum(ss) / 256.0f + EPS);
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] *= rs * qw[k];
            float o[8];
#pragma unroll
            for (int k = 0; k < 8; k++) o[k] = __shfl_xor_sync(0xffffffffu, v[k], 4);
            if (lane < 8) {
#pragma unroll
                for (int k = 0; k < 8; k++) v[k] = lane < 4 ? fms2(v[k], rc[k].x, o[k], rc[k].y) : fma2(o[k], rc[k].y, v[k], rc[k].x);
            }
            if (cB.kvr[MA_SLOT]) fwht256(v); // K of this slot is stored rotated (MK_KV "r")
            __half2 hq2[4];
#pragma unroll
            for (int k = 0; k < 4; k++) hq2[k] = __floats2half2_rn(v[2 * k] * 0.0625f, v[2 * k + 1] * 0.0625f);
            *reinterpret_cast<int4 *>(sQ + warp * LDH + lane * 8) = *reinterpret_cast<int4 *>(hq2);
        } else if (warp < 8) {
            *reinterpret_cast<int4 *>(sQ + warp * LDH + lane * 8) = make_int4(0, 0, 0, 0);
        }
        const int jr = NW - 1 - warp; // warps 15, 14, ..: the K and V rows of position pos, of pos - 1, ..
        if (jr < 2 * R) {
            const int r = jr >> 1, pp = pos - r, it = np + pp / TP - t0 - i0;
            if (it >= 0 && it < ntl) {
                float v[8];
                if (!(jr & 1)) {
                    load8(cB.kbuf + r * KVD + g * 256 + lane * 8, v);
                    float ss = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; k++) ss += v[k] * v[k];
                    const float rs = rsqrtf(wsum(ss) / 256.0f + EPS);
#pragma unroll
                    for (int k = 0; k < 8; k++) v[k] *= rs * W.kn[lane * 8 + k];
                    rope8(v, lane, pp);
                    kv_store(0, MA_SLOT, g, pp, v);
                } else {
                    load8(cB.vbuf + r * KVD + g * 256 + lane * 8, v);
                    kv_store(1, MA_SLOT, g, pp, v);
                }
            }
        }
        if (np && tid < ntl) sT[tid] = tl;
        if (early) landed();
        __threadfence_block();
        const int old = __syncthreads_count(tid < ntl && tl < wsr); // (list: the chunk's tiles in front of the ring's window)
        if (!early) {
            fill();
            landed();
            __syncthreads();
        }
        // tiles jk / jv .. of this chunk come from the q8 rings (MK_KV_WIN), the others from the slot's main buffer
        const int jtr = np ? old : max(0, (wsr - pb + TP - 1) / TP);
        const int jk = kf.kr ? jtr : 0x7fffffff, jv = kf.vr ? jtr : 0x7fffffff;
        auto kbt = [&](int t) { return t >= jk ? 8 : kf.kb; };
        auto vbt = [&](int t) { return t >= jv ? 8 : kf.vb; };
        if (kbt(0) != 8) {
            kvx_tile<TP / NW>(kring, kbt(0), TP / NW * warp);
            __syncthreads();
        }

        float acc[4][2]; // P V warps: O row g8, dims 32 wn + 8 tig + j and + 4
#pragma unroll
        for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = 0.f;
        float m = -INFINITY, l = 0.f; // the softmax warp: row lane / 4's running maximum and sum
        for (int j = 0; j < ntl + 2; j++) {
            if (warp < 4) {
                // ---- S(j) = Q K(j)^T: B = positions 8 warp + g8 (all 16 k-steps converted first)
                if (j < ntl) {
                    const uint8_t * krow = kring + (j % NS) * AQ_STG + (8 * warp + g8) * KVQ_ROW;
                    const uint4 scv = *reinterpret_cast<const uint4 *>(krow + 256);
                    const unsigned scw[4] = {scv.x, scv.y, scv.z, scv.w};
                    const int kbj = kbt(j);
                    const unsigned kxm = kbj == 8 ? 0x8080u : 0u, ksub = aq_sub(kbj);
                    unsigned kb[HD / 16][2];
#pragma unroll
                    for (int ks = 0; ks < HD / 16; ks++) {
                        const unsigned sw = __byte_perm(scw[ks >> 2], 0, (ks & 2) ? 0x3232 : 0x1010);
                        const __half2 dd = *reinterpret_cast<const __half2 *>(&sw);
                        kb[ks][0] = aq_q8x2(*reinterpret_cast<const unsigned short *>(krow + 16 * ks + 2 * tig), dd, kxm, ksub);
                        kb[ks][1] = aq_q8x2(*reinterpret_cast<const unsigned short *>(krow + 16 * ks + 2 * tig + 8), dd, kxm, ksub);
                    }
                    const unsigned qaddr = (unsigned) __cvta_generic_to_shared(sQ + ma_frag_row(lane, LDH));
                    float s0 = 0.f, s1 = 0.f;
#pragma unroll
                    for (int ks = 0; ks < HD / 16; ks++) {
                        unsigned a0, a2;
                        ma_ldm(a0, a2, qaddr + 32 * ks);
                        ma_mma(s0, s1, a0, a2, kb[ks][0], kb[ks][1]);
                    }
                    *reinterpret_cast<float2 *>(sS + ((j & 1) * 8 + g8) * LDS + 8 * warp + 2 * tig) = make_float2(s0, s1);
                }
            } else if (warp < 12) {
                // ---- O = O * alpha + P(j - 2) V(j - 2): B = dims 32 wn + 4 g8 + jj of n8 tile jj
                if (j >= 2) {
                    const int wn = warp - 4, jp = j - 2, b = jp & 1;
                    const float al = sS[(b * 8 + g8) * LDS + 34];
#pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        acc[jj][0] *= al;
                        acc[jj][1] *= al;
                    }
                    const unsigned paddr = (unsigned) __cvta_generic_to_shared(sP + b * 8 * LDP + ma_frag_row(lane, LDP));
                    const uint8_t * vst = vring + (jp % NS) * AQ_STG + 32 * wn + 4 * g8;
                    const uint8_t * vsc = vring + (jp % NS) * AQ_STG + 256 + 2 * wn;
                    const int vbj = vbt(jp);
                    const unsigned vxm = vbj == 8 ? 0x80808080u : 0u, vsub = aq_sub(vbj);
#pragma unroll
                    for (int ks = 0; ks < TP / 16; ks++) {
                        unsigned bf[2][4]; // [b0 / b1][tile jj]
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int p = 16 * ks + 2 * tig + 8 * h; // k rows p, p + 1 of the fragment
                            const unsigned xa = *reinterpret_cast<const unsigned *>(vst + p * KVQ_ROW) ^ vxm;
                            const unsigned xb = *reinterpret_cast<const unsigned *>(vst + (p + 1) * KVQ_ROW) ^ vxm;
                            const unsigned sw = (unsigned) *reinterpret_cast<const unsigned short *>(vsc + p * KVQ_ROW) |
                                                ((unsigned) *reinterpret_cast<const unsigned short *>(vsc + (p + 1) * KVQ_ROW) << 16);
                            const __half2 dd = *reinterpret_cast<const __half2 *>(&sw);
                            const unsigned y0 = __byte_perm(xa, xb, 0x5140), y1 = __byte_perm(xa, xb, 0x7362);
                            bf[h][0] = aq_q8x2p(y0, 0x4140, dd, vsub);
                            bf[h][1] = aq_q8x2p(y0, 0x4342, dd, vsub);
                            bf[h][2] = aq_q8x2p(y1, 0x4140, dd, vsub);
                            bf[h][3] = aq_q8x2p(y1, 0x4342, dd, vsub);
                        }
                        unsigned a0, a2;
                        ma_ldm(a0, a2, paddr + 32 * ks);
#pragma unroll
                        for (int jj = 0; jj < 4; jj++) ma_mma(acc[jj][0], acc[jj][1], a0, a2, bf[0][jj], bf[1][jj]);
                    }
                }
                if (low && j + 1 < ntl) {
                    const int kbx = kbt(j + 1);
                    if (kbx != 8) kvx_tile<4>(kring + ((j + 1) % NS) * AQ_STG, kbx, 4 * (warp - 4));
                }
                if (low && j >= 1 && j - 1 < ntl) {
                    const int vbx = vbt(j - 1);
                    if (vbx != 8) kvx_tile<1>(vring + ((j - 1) % NS) * AQ_STG, vbx, 24 + warp - 4);
                }
            } else {
                // ---- the next copies, into the stages of K(j - 1) and V(j - 3) (last read in interval j - 1)
                if (j + 4 < ntl) ma_copy<4>(0, g, tpos(j + 4), rows(j + 4), wsr, wsm, kf.kb, kf.kr, kring + ((j + 4) % NS) * AQ_STG, warp - 12);
                if (j + 2 < ntl) ma_copy<4>(1, g, tpos(j + 2), rows(j + 2), wsr, wsm, kf.vb, kf.vr, vring + ((j + 2) % NS) * AQ_STG, warp - 12);
                // ---- online softmax of tile j - 1; lane l4 of the row's quad holds positions l4 + 4 k
                if (warp == 12 && j >= 1 && j <= ntl) {
                    const int r = lane >> 2, l4 = lane & 3, b = (j - 1) & 1, nr = rows(j - 1);
                    const float * srow = sS + (b * 8 + r) * LDS;
                    float sv[8];
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const int q = l4 + 4 * k;
                        sv[k] = srow[q];
                        if (q >= nr) sv[k] = -INFINITY;
                    }
                    float mx = sv[0];
#pragma unroll
                    for (int k = 1; k < 8; k++) mx = fmaxf(mx, sv[k]);
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    const float mnew = fmaxf(m, mx);
                    float p[8], al = 1.f;
#pragma unroll
                    for (int k = 0; k < 8; k++) p[k] = 0.f;
                    if (mnew != -INFINITY) {
#pragma unroll
                        for (int k = 0; k < 8; k++) p[k] = expf(sv[k] - mnew);
                        al = expf(m - mnew);
                    }
                    const float a0 = p[0] + p[4], a1 = p[1] + p[5], a2 = p[2] + p[6], a3 = p[3] + p[7]; // attn_core_t's wsum tree
                    const float u0 = a0 + a2, u1 = a1 + a3;
                    float ps = u0 + u1;
                    ps += __shfl_xor_sync(0xffffffffu, ps, 2);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 1);
                    __half * prow = sP + (b * 8 + r) * LDP;
#pragma unroll
                    for (int k = 0; k < 8; k++) prow[l4 + 4 * k] = __float2half_rn(p[k]);
                    l = l * al + ps;
                    m = mnew;
                    if (l4 == 0) {
                        sS[(b * 8 + r) * LDS + 34] = al;
                        if (rec && r < MA_NQ) cB.da_rec[(size_t) (t0 + i0 + j - 1) * NH + g * MA_NQ + r] = mnew + logf(ps);
                    }
                }
                if (low && warp > 12 && j >= 1 && j - 1 < ntl) {
                    const int vbx = vbt(j - 1);
                    if (vbx != 8) kvx_tile<8>(vring + ((j - 1) % NS) * AQ_STG, vbx, 8 * (warp - 13));
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory"); // (every warp: they all issued the first groups)
            landed();
            __syncthreads();
        }
        if (warp >= 4 && warp < 12) {
            if (g8 < MA_NQ) { // (the lane's 8 dims of its row, two 16-byte words)
                float4 * o = reinterpret_cast<float4 *>(cB.apart + ((size_t) item * AR + g8) * 256 + 32 * (warp - 4) + 8 * tig);
                o[0] = make_float4(acc[0][0], acc[1][0], acc[2][0], acc[3][0]);
                o[1] = make_float4(acc[0][1], acc[1][1], acc[2][1], acc[3][1]);
            }
        } else if (warp == 12 && (lane & 3) == 0 && (lane >> 2) < MA_NQ) {
            cB.aml[item * AR + (lane >> 2)] = make_float2(m, l);
        }
        __syncthreads();
    }
}

#endif

// b0: att_rank (a lane of a batched launch; the row format only)
__device__ __forceinline__ void mtp_attn_pass(const LayerW & W, int pos, int R, int np, int t0, bool rec, int b0 = 0) {
    if (!MA_OLD || cB.kvrow[MA_SLOT]) {
        const RowDA da{R, np, t0, rec};
        if (cB.kvb[0][MA_SLOT] == 8) np ? attn_core_row<1, true, 2>(W, MA_SLOT, pos, b0, da) : attn_core_row<1, true, 1>(W, MA_SLOT, pos, b0, da);
        else np ? attn_core_row<1, false, 2>(W, MA_SLOT, pos, b0, da) : attn_core_row<1, false, 1>(W, MA_SLOT, pos, b0, da);
    }
#if MA_OLD
    else np ? mtp_attn<true>(W, pos, R, np, t0, rec) : mtp_attn<false>(W, pos, R, np, t0, rec);
#endif
}

// the tiles a block's first intervals wait for (K 0 .. 3, V 0 .. 2), to L2 from the end of the phase before mtp_attn
__device__ __noinline__ void mtp_attn_pf(int pos, int np, int t0) {
    constexpr int LN = 8 * 8 + ATP * (HD / 32) * 2 / 128; // 128-byte lines of a q8 tile side and its scales
    const int tid = threadIdx.x, s = tid / LN, i = tid - s * LN, t = s >> 1, w = s & 1;
    const int lc = pos + 1, nt = ma_tiles(np, t0, lc), item = blockIdx.x;
    int nch, cs;
    attn_dims(nt * ATP, nch, cs);
    if (item >= NKV * nch || s >= 7) return;
    const int g = item / nch, idx = (item - g * nch) * (cs / ATP) + t;
    if (t >= cs / ATP || idx >= nt) return;
    const int p0 = (idx < np ? __ldcg(cB.da_ls + idx) : t0 + idx - np) * ATP;
    const int wsr = kv_ws(lc);
    const bool ring = cB.kvrp[w][MA_SLOT] != nullptr && p0 >= wsr;
    const int bits = cB.kvb[w][MA_SLOT];
    const int8_t * q;
    const __half * sc;
    kv_tile_src(w, MA_SLOT, g, p0, wsr, kv_wsm(wsr), bits, ring, q, sc);
    if (i >= 64) pf_l2(sc + (i - 64) * 64);
    else if (i < 8 * (ring ? 8 : bits)) pf_l2(q + 128 * i);
}

// ---- the list: the np tiles in front of t0 that weighed most in the recording pass
// Stage 1, beside that pass's attn_combine, on blocks without a combine item: a tile's score is the largest share any head gave
// it, on a log scale of 1/128 nat steps down to exp(-32). Tile 0 (the positions attention sinks to) always leads.
__device__ __forceinline__ void mtp_pick_score_at(int pos, int t0, int ib, int nb) { // this block's part of nb
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int cnt = (t0 + nb - 1) / nb, tile = ib * cnt + tid; // (cnt <= NT: MA_TILES tiles on 38 blocks)
    const bool on = tid < cnt && tile < t0;
    int nch, cs;
    attn_dims(pos + 1, nch, cs);
    float * const s_lz = reinterpret_cast<float *>(smem); // [NH]: log of each head's softmax denominator
    float4 v[NH / 4];
#pragma unroll
    for (int k = 0; k < NH / 4; k++) v[k] = on ? __ldcg(reinterpret_cast<const float4 *>(cB.da_rec) + (size_t) tile * (NH / 4) + k) : make_float4(0.f, 0.f, 0.f, 0.f);
    float2 ml[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int h = warp + NW * k;
        ml[k] = h < NH && lane < nch ? __ldcg(cB.aml + ((size_t) (h / MA_NQ) * nch + lane) * AR + h % MA_NQ) : make_float2(-INFINITY, 0.f);
    }
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const float M = wmax(ml[k].x), z = wsum(ml[k].x == -INFINITY ? 0.f : expf(ml[k].x - M) * ml[k].y);
        if (lane == 0 && warp + NW * k < NH) s_lz[warp + NW * k] = M + logf(z);
    }
    __syncthreads();
    if (!on) return;
    float s = -INFINITY;
#pragma unroll
    for (int k = 0; k < NH / 4; k++) {
        const float4 z = reinterpret_cast<const float4 *>(s_lz)[k];
        s = fmaxf(s, fmaxf(fmaxf(v[k].x - z.x, v[k].y - z.y), fmaxf(v[k].z - z.z, v[k].w - z.w)));
    }
    cB.da_sc[tile] = (unsigned short) (tile == 0 ? 4095 : s > -32.f ? min(4094, (int) ((s + 32.f) * 128.f)) : 0);
}
__device__ __noinline__ void mtp_pick_score(int pos, int t0) {
    const int b0 = min((int) gridDim.x / 4, 20), nb = (int) gridDim.x - b0, ib = (int) blockIdx.x - b0;
    if (ib < 0) return;
    mtp_pick_score_at(pos, t0, ib, nb);
}
// lane q of m in a batched launch, on its share of the blocks
__device__ __noinline__ void mtp_pick_score_b(int pos, int t0, int q, int m) {
    const int nb = (int) gridDim.x / m, ib = (int) blockIdx.x - q * nb;
    if (ib < 0 || ib >= nb) return;
    mtp_pick_score_at(pos, t0, ib, nb);
}
// Stage 2, on one block: the np best of the t0 scores in ascending order of position (equal scores: the oldest first).
// Whatever the scores hold, the list gets exactly np tiles < t0.
__device__ __noinline__ void mtp_pick(int np, int t0) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned short * const sc = reinterpret_cast<unsigned short *>(smem);
    uint2 * const sw = reinterpret_cast<uint2 *>(smem + 2 * MA_TILES); // [2][NW]
    static_assert(2 * MA_TILES + 2 * NW * 8 <= SM_TOTAL, "mtp_pick shared memory");
    for (int i = tid; 8 * i < t0; i += NT) reinterpret_cast<uint4 *>(sc)[i] = __ldcg(reinterpret_cast<const uint4 *>(cB.da_sc) + i);
    __syncthreads();
    const int m = (t0 + NT - 1) / NT, a = min(t0, tid * m), e = min(t0, a + m); // this thread's tiles
    // the sum over the block of (x, y), through sw[b]
    auto bsum2 = [&](int b, unsigned x, unsigned y) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            x += __shfl_xor_sync(0xffffffffu, x, o);
            y += __shfl_xor_sync(0xffffffffu, y, o);
        }
        if (lane == 0) sw[b * NW + warp] = make_uint2(x, y);
        __syncthreads();
        uint2 r = lane < NW ? sw[b * NW + lane] : make_uint2(0u, 0u);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r.x += __shfl_xor_sync(0xffffffffu, r.x, o);
            r.y += __shfl_xor_sync(0xffffffffu, r.y, o);
        }
        return r;
    };
    // the largest score thr that at least np tiles reach, two bits per round
    int thr = 0, b = 0;
#pragma unroll 1
    for (int d = 1024; d > 0; d >>= 2, b ^= 1) {
        unsigned x = 0u, y = 0u; // tiles at thr + d or more | thr + 2 d or more << 16, thr + 3 d or more
#pragma unroll 1
        for (int i = a; i < e; i++) {
            const int v = (int) sc[i] - thr;
            x += (v >= d ? 1u : 0u) + (v >= 2 * d ? 0x10000u : 0u);
            y += v >= 3 * d ? 1u : 0u;
        }
        const uint2 r = bsum2(b, x, y);
        thr += (int) r.y >= np ? 3 * d : (int) (r.x >> 16) >= np ? 2 * d : (int) (r.x & 0xffffu) >= np ? d : 0;
    }
    // tiles above thr | tiles at thr << 16: all of the first, the first `at` of the second
    unsigned x = 0u;
#pragma unroll 1
    for (int i = a; i < e; i++) x += (int) sc[i] > thr ? 1u : (int) sc[i] == thr ? 0x10000u : 0u;
    const int at = np - (int) (bsum2(b, x, 0u).x & 0xffffu);
    b ^= 1;
    unsigned in = x; // inclusive prefix sum over the warp's lanes
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned p = __shfl_up_sync(0xffffffffu, in, o);
        if (lane >= o) in += p;
    }
    if (lane == 31) sw[b * NW + warp].x = in;
    __syncthreads();
    const unsigned pre = in - x; // (before the shuffle below: this lane's own part)
    unsigned w = lane < warp ? sw[b * NW + lane].x : 0u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    int hi = (int) ((w + pre) & 0xffffu), eq = (int) ((w + pre) >> 16);
#pragma unroll 1
    for (int i = a; i < e; i++) {
        const int v = sc[i];
        if (v > thr || (v == thr && eq < at)) cB.da_ls[hi + min(eq, at)] = i;
        hi += v > thr;
        eq += v == thr;
    }
}
