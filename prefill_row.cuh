// Prefill attention on the row format (kvrow.cuh). Included from prefill.cuh behind prefill_attn.cuh, whose work units, EXA segments and
// partials it shares, and by bench/attn_bench.cu.
//
// pk_attn9r: 16 query rows x one kv head per block, a pair of warps per q head, as pk_attn9, with both products on integers and 64
// positions (two tiles) per step:
// - Scores: warp half hf takes positions 32 hf .. + 31. One int32 sum over the 256 dims (8 chained m16n8k32 MMAs, s8 Q x u8 K; the first
//   accumulator takes 128 sum(Q) off), one multiply-add by Q's scale and one by K's, which adds log2 of V's scale S_v.
// - So the online softmax runs on P S_v, which is what multiplies V's integers: P S_v against the row's largest value in the step is
//   rounded to u8, the row sum takes P S_v / S_v before rounding, and outputs are o / l as ever.
// - P V: half hf takes dims 128 hf .. + 127. Two chained m16n8k32 MMAs over the 64 positions, one int32 result scaled into the fp32 sums:
//   the kernel is bound by its instruction count, and these two multiply-adds per output and step are its largest part.
// - The first step and the most recent positions' (kvr_fine_from) take P in 16 bits, the low 8 through a second pass of products.
// Steps are absolute (positions 64 i ..), so a row's result does not depend on its chunk or on how the work is split.
// A step's life: copied during the P V products of step i - 2, converted (K's bytes in place, V to words of four positions) beside the
// score products of step i - 1, whose tensor cores leave the other units idle, read in step i. Two block barriers per step: at its start
// (the next step's copies landed, this one converted, every warp done with the last products) and before P V (P exchanged, K(i) and the V
// codes read).
// KB / VB: the slot's main-buffer bits (5 / 5, 6 / 5, 8 / 8). Steps at positions >= the window start come from the 8-bit rings (a window
// starts on a whole step): other copies, no K conversion, another V conversion, all behind the products (the ones between them are of the
// main format: a branch there costs ~9%). Every thread's conversion stores go to slots of its own.
constexpr int A9R_P = 64;                                    // positions per step
constexpr int A9R_CVL = HD + 16;                             // row stride of a converted V tile (256 B per group of 8 dims)
constexpr int A9R_K = 0, A9R_KS = A9R_P * A8_KLD;            // K codes / bytes [2 sets][64][272], the rows' 16 B behind their 256
constexpr int A9R_C = 2 * A9R_KS, A9R_CS = 2 * 32 * A9R_CVL; // converted V [2 sets][2 tiles][32][272]
constexpr int A9R_V = A9R_C + 2 * A9R_CS;                    // V codes [64][256], then the rows' 16 B [64][16]
constexpr int A9R_VM = A9R_V + A9R_P * HD;
constexpr int A9R_T = A9R_VM + A9R_P * 16, A9R_TS = A9R_P * 12; // tables [2 sets]: (S_k, S_k, log2 S_v, log2 S_v) per position pair, 1 / S_v per position
constexpr int A9R_X = A9R_T + 2 * A9R_TS;                    // exchange: row maxima, partial row sums (finally: l) [12][32], P words [12][32], EXA's M / L
constexpr int A9R_SMEM = A9R_X + 384 * (8 + 16) + 2 * 2 * 6 * A2_Q * 4;
static_assert(A9R_SMEM <= 99 * 1024, "pk_attn9r shared memory");

// NR rows r0, r0 + rs, .. of a staged K step -> bytes in place (on = 0: no store)
template <int B, int NR>
__device__ __forceinline__ void a9r_k_rows(uint8_t * st, int r0, int rs, unsigned on) {
    if constexpr (B != 8) {
        constexpr int PW = 8 / (B - 4);
        const int c = threadIdx.x & 31;
        const unsigned rt = kvr_rot<B>(2 * c), sr = 3 * (c & 7);
        unsigned w[NR], x[NR], m[NR];
#pragma unroll
        for (int k = 0; k < NR; k++) {
            const uint8_t * row = st + (r0 + rs * k) * A8_KLD;
            w[k] = *reinterpret_cast<const unsigned *>(row + 4 * c);
            x[k] = *reinterpret_cast<const unsigned *>(row + 128 + 4 * (2 * c / PW));
            m[k] = *reinterpret_cast<const unsigned *>(row + HD + 4 * (c >> 3));
        }
        __syncwarp(); // (the output overlaps the codes)
#pragma unroll
        for (int k = 0; k < NR; k++) {
            const unsigned r1 = (m[k] >> sr) & 7u, r = r1 + 1u, b = kvr_bias<B>(r1);
            const unsigned lo = kvr_n4<B>(w[k], kvr_rotl(x[k], rt)) * r + b, hi = kvr_n4<B>(w[k] >> 4, kvr_rotl(x[k], rt - (B - 4))) * r + b;
            a9_st64p(on, (unsigned) __cvta_generic_to_shared(st + (r0 + rs * k) * A8_KLD + 8 * c), lo, hi);
        }
    }
}
// V: position quad q (0 .. 7) of tile t = positions 32 t + 16 (q >> 2) + 2 (q & 3) + {0, 1, 8, 9}, the order of the P words. Lane c turns
// values 8 c .. + 7 of its four rows into 8 words (one dim, four positions each). Word [c][q & 3][dim][q >> 2]: the two words of one
// product's column sit side by side, so four 16-B loads bring a lane its 8 register pairs; the row stride spreads both the stores and the
// loads over the banks
template <int B>
__device__ __forceinline__ void a9r_cv_rows(const uint8_t * sm, unsigned (&lo)[4], unsigned (&hi)[4], int t, int q, int i0, int i1) { // rows i0 .. i1 - 1 of the job's four
    const int c = threadIdx.x & 31;
#pragma unroll
    for (int i = i0; i < i1; i++) {
        const int p = 32 * t + 16 * (q >> 2) + 2 * (q & 3) + (i & 1) + 8 * (i >> 1);
        const uint8_t * row = sm + A9R_V + p * HD;
        if constexpr (B == 8) {
            const uint2 x = *reinterpret_cast<const uint2 *>(row + 8 * c);
            lo[i] = x.x, hi[i] = x.y;
        } else {
            constexpr int PW = 8 / (B - 4);
            const unsigned rt = kvr_rot<B>(2 * c);
            const unsigned w = *reinterpret_cast<const unsigned *>(row + 4 * c), x = *reinterpret_cast<const unsigned *>(row + 128 + 4 * (2 * c / PW));
            const unsigned r1 = (*reinterpret_cast<const unsigned *>(sm + A9R_VM + 16 * p + 4 * (c >> 3)) >> (3 * (c & 7))) & 7u;
            const unsigned r = r1 + 1u, b = kvr_bias<B>(r1);
            lo[i] = (kvr_n4<B>(w, kvr_rotl(x, rt)) * r + b) ^ 0x80808080u;
            hi[i] = (kvr_n4<B>(w >> 4, kvr_rotl(x, rt - (B - 4))) * r + b) ^ 0x80808080u;
        }
    }
}
__device__ __forceinline__ void a9r_cv_put(uint8_t * cv, const unsigned (&lo)[4], const unsigned (&hi)[4], int t, int q) {
    const int c = threadIdx.x & 31;
    unsigned y0[4], y1[4];
    kvr_t4(lo, y0);
    kvr_t4(hi, y1);
    unsigned * d = reinterpret_cast<unsigned *>(cv + (32 * t + c) * A9R_CVL + 64 * (q & 3) + 4 * (q >> 2));
#pragma unroll
    for (int j = 0; j < 4; j++) d[2 * j] = y0[j], d[8 + 2 * j] = y1[j];
}
template <int B>
__device__ __forceinline__ void a9r_cv(const uint8_t * sm, uint8_t * cv, int t, int q) {
    unsigned lo[4], hi[4];
    a9r_cv_rows<B>(sm, lo, hi, t, q, 0, 4);
    a9r_cv_put(cv, lo, hi, t, q);
}
// the scales of tile t's rows out of their 16 B (one warp, lane = position)
__device__ __forceinline__ void a9r_scales(const uint8_t * sm, const uint8_t * k, uint8_t * tb, int t) {
    const int p = 32 * t + (threadIdx.x & 31);
    const uint2 mk = *reinterpret_cast<const uint2 *>(k + p * A8_KLD + HD), mv = *reinterpret_cast<const uint2 *>(sm + A9R_VM + 16 * p);
    const float sv = kvr_scale(mv.x, mv.y);
    float * const e = reinterpret_cast<float *>(tb) + 4 * (p >> 1) + (p & 1);
    e[0] = kvr_scale(mk.x, mk.y);
    e[2] = kvr_lg2(sv);
    reinterpret_cast<float *>(tb + A9R_P * 8)[p] = kvr_inv(sv);
}
__device__ __forceinline__ void a9r_imma_su(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) { // s8 x u8, onto d
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void a9r_imma_us(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, const int (&c)[4]) { // u8 x s8 + c
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

template <int KB, int VB, bool EXA>
__global__ void __launch_bounds__(A2_NT, 1) pk_attn9r(int T, int n0, int slot, int nfull, int S, float * __restrict__ part, int r0, int segt, int exh,
                                                      float * __restrict__ part2, int exa) { MK_VIEW_INIT();
    extern __shared__ __align__(16) uint8_t asm_[];
    float2 * xmax = reinterpret_cast<float2 *>(asm_ + A9R_X);  // [6][2][32]
    uint4 * xp = reinterpret_cast<uint4 *>(xmax + 6 * 2 * 32); // [6][2][32]
    float * exml = reinterpret_cast<float *>(xp + 6 * 2 * 32); // [2][2][6][A2_Q]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int hq = warp >> 1, hf = warp & 1;
    // ---- the work unit: pk_attn9's (EXA: whole item, head of a split item, or one tail segment)
    const int nqt = (T + A2_Q - 1) / A2_Q;
    int item = blockIdx.x, seg = 0, nseg = 1;
    if (item >= nfull) {
        const int v = item - nfull;
        if (EXA) {
            const int nsplit = nqt * NKV - nfull;
            item = nfull + v % nsplit;
            seg = v / nsplit;
        } else {
            item = nfull + v / S;
            seg = v % S;
        }
        nseg = S;
    }
    const int qt = item % nqt, g = item / nqt;
    const int t0 = qt * A2_Q, nq = min(A2_Q, T - t0);
    const int qpos0 = n0 + t0, pmax = qpos0 + nq - 1;
    const int ntile = pmax / A2_K + 1;
    int it0 = ntile * seg / nseg & ~1, it1 = seg + 1 == nseg ? ntile : ntile * (seg + 1) / nseg & ~1; // (whole steps)
    int ex_role = 0, ex_h = 0;
    float * ex_base = nullptr;
    if (EXA) {
        const int nsg = (ntile + segt - 1) / segt;
        it0 = 0;
        it1 = ntile;
        if (nseg > 1) {
            const int k0 = seg == 0 ? 0 : exh + seg - 1, k1 = seg == 0 ? exh : k0 + 1;
            if (k0 >= nsg) return; // (idle unit: this item has fewer segments than the plan's longest)
            it0 = k0 * segt;
            it1 = min(ntile, k1 * segt);
            ex_h = exh;
            ex_role = seg == 0 ? 1 : 2;
            const int j = item - nfull;
            ex_base = j < exa ? part + (size_t) j * S * A2_PART : part2 + (size_t) (j - exa) * S * A2_PART;
        }
    }
    const int wsr = kv_ws(cP.wsrow ? pmax + 1 : n0 + T), wsm = kv_wsm(wsr); // (MK_EXACT: per query tile, see PBufs)
    const int ip0 = it0 >> 1, ip1 = (it1 + 1) >> 1;                         // steps: tiles 2 ip, 2 ip + 1
    static_assert(ATT_BUCKET % A9R_P == 0, "a window starts on a whole step");
    const int ipr = kv_ring_tile(cB.kvrp[0][slot] != nullptr, wsr, 0, A9R_P); // first step from the rings (both sides have one or neither)
    const int ipf = kvr_fine_from(cP.wsrow ? pmax + 1 : n0 + T) / A9R_P; // first step with P in 16 bits

    // ---- this thread's fixed share of a main-format step's copies, all 64 rows (those past the chunk are masked; kv_rows): slot k of K:
    // chunk tid + A2_NT k of its codes; of V: its codes, then V's 16 B per row, then K's
    const unsigned smem0 = (unsigned) __cvta_generic_to_shared(asm_);
    constexpr int CKR = 2 * KB, CVR = 2 * VB, NK = A9R_P * CKR, NVC = A9R_P * CVR, NVM = NVC + 2 * A9R_P;
    constexpr int NSK = (NK + A2_NT - 1) / A2_NT, NSV = (NVM + A2_NT - 1) / A2_NT;
    const char *kps[NSK], *vps[NSV]; // (step 0's source; step ip: + ip x the chunk kind's bytes per step, one wide multiply-add)
    unsigned kpd[NSK], vpd[NSV];
    {
        const size_t row0 = (size_t) g * cB.kvn;
        const char * kq = reinterpret_cast<const char *>(cB.kvp[0][slot]) + row0 * (16 * CKR), * vq = reinterpret_cast<const char *>(cB.kvp[1][slot]) + row0 * (16 * CVR);
        const char * km = reinterpret_cast<const char *>(cB.kvs[0][slot] + row0 * (HD / 32)), * vm = reinterpret_cast<const char *>(cB.kvs[1][slot] + row0 * (HD / 32));
#pragma unroll
        for (int k = 0; k < NSK; k++) {
            const int j = tid + A2_NT * k;
            kps[k] = kq + 16 * j, kpd[k] = (j / CKR) * A8_KLD + 16 * (j % CKR);
        }
#pragma unroll
        for (int k = 0; k < NSV; k++) {
            int j = tid + A2_NT * k;
            if (j < NVC) {
                vps[k] = vq + 16 * j, vpd[k] = A9R_V + (j / CVR) * HD + 16 * (j % CVR);
            } else {
                j -= NVC;
                const bool v = j < A9R_P;
                j &= A9R_P - 1; // (chunks past NVM are never issued)
                vps[k] = (v ? vm : km) + 16 * j, vpd[k] = v ? A9R_VM + 16 * j : j * A8_KLD + HD; // (K's: in the set copy_v adds)
            }
        }
    }
    // step ip's copies: K's codes into set ip & 1; V's codes, both sides' 16 B
    auto copy_k = [&](int ip, unsigned on, int k) {
        const int a = A2_NT * k;
        a9_cp16p(a + A2_NT <= NK ? on : on & (tid + a < NK), smem0 + (ip & 1) * A9R_KS + kpd[k], kps[k] + (unsigned long long) (unsigned) ip * (NK * 16));
    };
    auto copy_v = [&](int ip, unsigned on, int k) {
        const int a = A2_NT * k;
        const bool code = a + A2_NT <= NVC || tid + a < NVC;
        const unsigned per = code ? NVC * 16 : A9R_P * 16, set = code || tid + a < NVC + A9R_P ? 0u : (unsigned) (ip & 1) * A9R_KS;
        a9_cp16p(a + A2_NT <= NVM ? on : on & (tid + a < NVM), smem0 + set + vpd[k], vps[k] + (unsigned long long) (unsigned) ip * per);
    };
    // the same for a step from the rings: 256 B + 16 B per row and side (w), a ring's tile never wraps
    auto copy_ring = [&](int ip, int w) {
        int rr = wsm + (ip * A9R_P - wsr);
        const unsigned kset = (ip & 1) * A9R_KS;
#pragma unroll
        for (int k = 0; k < 3; k++) {
            int j = tid + A2_NT * k, p = j >> 4, c = j & 15;
            const bool code = j < 16 * A9R_P;
            if (!code) j -= 16 * A9R_P, p = j & (A9R_P - 1);
            if (!code && (w == 0 || j >= 2 * A9R_P)) continue; // (K's 16 B come with V)
            const int side = code ? w : j >= A9R_P ? 0 : 1;
            int r = rr + p;
            if (r >= cB.kvrc) r -= cB.kvrc;
            const size_t row = (size_t) g * cB.kvrc + r;
            const char * src = code ? reinterpret_cast<const char *>(cB.kvrp[side][slot] + row * HD + 16 * c) : reinterpret_cast<const char *>(cB.kvrs[side][slot] + row * (HD / 32));
            const unsigned d = side ? (code ? A9R_V + p * HD + 16 * c : A9R_VM + 16 * p) : kset + p * A8_KLD + (code ? 16 * c : HD);
            cp_async16_to(smem0 + d, src);
        }
    };
    auto copy_all = [&](int ip, bool kv) { // all of one side's copies at once (kv: V)
        if (ip >= ip1) {
        } else if (ip >= ipr) {
            copy_ring(ip, kv);
        } else if (kv) {
#pragma unroll
            for (int k = 0; k < NSV; k++) copy_v(ip, 1u, k);
        } else {
#pragma unroll
            for (int k = 0; k < NSK; k++) copy_k(ip, 1u, k);
        }
        pf::cpa_commit();
    };
    copy_all(ip0, false);
    copy_all(ip0, true);

    // ---- Q of head g * 6 + hq, rows g8 and g8 + 8 -> int8 A fragments (natural dim order), one scale per row
    unsigned qf[8][4];
    float qs[2], qc[2]; // scale, -MAGIC scale
    int qz[2];          // the first accumulator's value
    {
        const __half * qg = cP.qh + ((size_t) (r0 + t0) * NH + g * 6 + hq) * HD + 4 * t4;
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int t = g8 + 8 * rr;
            float v[8][8], am = 0.f;
#pragma unroll
            for (int b = 0; b < 8; b++) {
                uint2 lo = make_uint2(0, 0), hi = make_uint2(0, 0);
                if (t < nq) {
                    const __half * src = qg + (size_t) t * NH * HD + 32 * b;
                    lo = __ldg(reinterpret_cast<const uint2 *>(src));
                    hi = __ldg(reinterpret_cast<const uint2 *>(src + 16));
                }
                const float2 f0 = __half22float2(pf::u2h(lo.x)), f1 = __half22float2(pf::u2h(lo.y)), f2 = __half22float2(pf::u2h(hi.x)), f3 = __half22float2(pf::u2h(hi.y));
                v[b][0] = f0.x, v[b][1] = f0.y, v[b][2] = f1.x, v[b][3] = f1.y, v[b][4] = f2.x, v[b][5] = f2.y, v[b][6] = f3.x, v[b][7] = f3.y;
#pragma unroll
                for (int k = 0; k < 8; k++) am = fmaxf(am, fabsf(v[b][k]));
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float inv = am > 0.f ? 127.f / am : 0.f;
            unsigned su = 0; // (mod 2^32)
#pragma unroll
            for (int b = 0; b < 8; b++) {
                int w[8]; // low byte of 1.5 * 2^23 + round(v / scale) = the int8 value
#pragma unroll
                for (int k = 0; k < 8; k++) w[k] = __float_as_int(fmaf(v[b][k], inv, KVR_MAGIC)), su += (unsigned) w[k];
                qf[b][rr] = __byte_perm(__byte_perm(w[0], w[1], 0x0040), __byte_perm(w[2], w[3], 0x0040), 0x5410);
                qf[b][2 + rr] = __byte_perm(__byte_perm(w[4], w[5], 0x0040), __byte_perm(w[6], w[7], 0x0040), 0x5410);
            }
            int sq = (int) (su - 64u * (unsigned) KVR_MAGIC_I);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            qs[rr] = am * (KVR_L2E / 127.f);
            qc[rr] = -KVR_MAGIC * qs[rr];
            qz[rr] = KVR_MAGIC_I - 128 * sq;
        }
    }

    // step ip's codes -> K's bytes in place, V's words, the tables. conv_w: a warp's own share, conv_a: the share every warp has. 16 V jobs
    // (~95 instructions) and 64 K rows (~17) over 12 warps. on: a main-format step (else K's stores are off, and conv_ring writes V's again)
    uint8_t * const sC = asm_ + A9R_C, * const sT = asm_ + A9R_T;
    auto conv_w = [&](int ip, unsigned on) {
        uint8_t * const k = asm_ + (ip & 1) * A9R_KS;
        if (warp < 4) {
            a9r_cv<VB>(asm_, sC + (ip & 1) * A9R_CS, 1, 4 + warp);
        } else {
            a9r_k_rows<KB, 5>(k, 24 + 5 * (warp - 4), 1, on);
            if (warp >= 10) a9r_scales(asm_, k, sT + (ip & 1) * A9R_TS, warp - 10);
        }
    };
    auto conv_v = [&](int ip) { a9r_cv<VB>(asm_, sC + (ip & 1) * A9R_CS, warp >> 3, warp & 7); };
    auto conv_k = [&](int ip, unsigned on) { a9r_k_rows<KB, 2>(asm_ + (ip & 1) * A9R_KS, warp, 12, on); };
    auto conv_ring = [&](int ip) {
        uint8_t * const c = sC + (ip & 1) * A9R_CS;
        a9r_cv<8>(asm_, c, warp >> 3, warp & 7);
        if (warp < 4) a9r_cv<8>(asm_, c, 1, 4 + warp);
    };
    pf::cpa_wait<0>();
    __syncthreads();
    if (ip0 < ip1) {
        conv_w(ip0, ip0 < ipr);
        conv_v(ip0);
        conv_k(ip0, ip0 < ipr);
        if (ip0 >= ipr) conv_ring(ip0);
    }
    __syncthreads(); // (the V codes are read)
    copy_all(ip0 + 1, true);
    copy_all(ip0 + 1, false);
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = KVR_NEG, m1 = KVR_NEG, l0 = 0.f, l1 = 0.f; // rows g8, g8 + 8 (l: right in half 1)
    const int qr0 = qpos0 + g8, qr1 = qpos0 + g8 + 8;
    const unsigned kofs = smem0 + (32 * hf + 8 * (lane >> 4) + (lane & 7)) * A8_KLD + ((lane >> 3) & 1) * 16;
    const unsigned va0 = smem0 + A9R_C + (16 * hf + g8) * A9R_CVL + 64 * t4;
    int mgc[4]; // (as a constant ptxas would set the accumulators' registers again for every product)
    asm volatile("mov.u32 %0, 0x4B400000;\nmov.u32 %1, 0x4B400000;\nmov.u32 %2, 0x4B400000;\nmov.u32 %3, 0x4B400000;" : "=r"(mgc[0]), "=r"(mgc[1]), "=r"(mgc[2]), "=r"(mgc[3]));

    // o element (n, column c of this lane's two) = dim a9r_dim(n) + 8 c: tile n = 8 m + j holds dims 8 (16 hf + 8 m + 2 t4 + column) + j
    auto dim = [&](int n, int hf_, int t4_) { return 8 * (16 * hf_ + 8 * (n >> 3) + 2 * t4_) + (n & 7); };

    // EXA: the fold R of the finished segments (pk_attn9's ex_fold: R.o in global memory at this thread's own elements, M / L per row in
    // exml's two buffers; kr: the segments R holds)
    auto ex_fold = [&](bool reset, int kr) {
        const bool have_r = kr > 0;
        unsigned ln;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ln)); // (from threadIdx.x the compiler carries these through the tile loop)
        const int fg8 = (ln & 31) >> 2, ft4 = ln & 3, fhq = ln >> 6, fhf = (ln >> 5) & 1;
        float * const ml = exml + fhq * A2_Q + fg8;
        float M0 = KVR_NEG, M1 = KVR_NEG, L0 = 0.f, L1 = 0.f;
        if (have_r) {
            const float * e = ml + (kr & 1) * 2 * 6 * A2_Q;
            M0 = e[0], M1 = e[8], L0 = e[6 * A2_Q], L1 = e[6 * A2_Q + 8];
        }
        float *rb0, *rb1;
        bool rv0 = true, rv1 = true;
        if (ex_role == 0) {
            rb0 = cP.y2 + (size_t) (r0 + t0 + fg8) * VD + (g * 6 + fhq) * HD;
            rb1 = rb0 + (size_t) 8 * VD;
            rv0 = fg8 < nq;
            rv1 = fg8 + 8 < nq;
        } else {
            rb0 = ex_base + (size_t) (fhq * A2_Q + fg8) * HD; // (slot 0)
            rb1 = rb0 + (size_t) 8 * HD;
        }
        rb0 += dim(0, fhf, ft4), rb1 += dim(0, fhf, ft4);
        float Mn0, a0, b0, Mn1, a1, b1;
        ex_ab(M0, m0, Mn0, a0, b0);
        ex_ab(M1, m1, Mn1, a1, b1);
        // a lane's dims are 4 stretches of 8: (tiles 8 m .. + 7, column c) = 64 m + 8 c. R.o is loaded a stretch pair ahead of its stores
#pragma unroll
        for (int m = 0; m < 2; m++) {
            float ro[2][2][8];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f), x1 = x0; // (read only where loaded)
                    const int e = 64 * m + 8 * c + 4 * h;
                    if (have_r && rv0) x0 = *reinterpret_cast<const float4 *>(rb0 + e);
                    if (have_r && rv1) x1 = *reinterpret_cast<const float4 *>(rb1 + e);
                    ro[0][c][4 * h] = x0.x, ro[0][c][4 * h + 1] = x0.y, ro[0][c][4 * h + 2] = x0.z, ro[0][c][4 * h + 3] = x0.w;
                    ro[1][c][4 * h] = x1.x, ro[1][c][4 * h + 1] = x1.y, ro[1][c][4 * h + 2] = x1.z, ro[1][c][4 * h + 3] = x1.w;
                }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                float v0[8], v1[8];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    v0[j] = o[8 * m + j][c], v1[j] = o[8 * m + j][2 + c];
                    if (have_r && rv0) v0[j] = ex_f(a0, ro[0][c][j], b0, v0[j]);
                    if (have_r && rv1) v1[j] = ex_f(a1, ro[1][c][j], b1, v1[j]);
                    if (reset) o[8 * m + j][c] = o[8 * m + j][2 + c] = 0.f;
                    else o[8 * m + j][c] = v0[j], o[8 * m + j][2 + c] = v1[j];
                }
                if (reset)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int e = 64 * m + 8 * c + 4 * h;
                        if (rv0) *reinterpret_cast<float4 *>(rb0 + e) = make_float4(v0[4 * h], v0[4 * h + 1], v0[4 * h + 2], v0[4 * h + 3]);
                        if (rv1) *reinterpret_cast<float4 *>(rb1 + e) = make_float4(v1[4 * h], v1[4 * h + 1], v1[4 * h + 2], v1[4 * h + 3]);
                    }
            }
        }
        if (have_r) L0 = ex_f(a0, L0, b0, l0), L1 = ex_f(a1, L1, b1, l1), M0 = Mn0, M1 = Mn1;
        else L0 = l0, L1 = l1, M0 = m0, M1 = m1;
        if (reset && fhf && ft4 == 0) {
            float * e = ml + ((kr + 1) & 1) * 2 * 6 * A2_Q;
            e[0] = M0, e[8] = M1, e[6 * A2_Q] = L0, e[6 * A2_Q + 8] = L1;
        }
        if (reset) m0 = m1 = KVR_NEG, l0 = l1 = 0.f;
        else m0 = M0, m1 = M1, l0 = L0, l1 = L1;
    };
    // this thread's o x f into rows d0 / d1 (head rows of 256 floats)
    auto put = [&](float * d0, float * d1, float f0, float f1, bool on0, bool on1) {
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int e = dim(0, hf, t4) + 64 * m + 8 * c + 4 * h, j = 8 * m + 4 * h;
                    if (on0) *reinterpret_cast<float4 *>(d0 + e) = make_float4(o[j][c] * f0, o[j + 1][c] * f0, o[j + 2][c] * f0, o[j + 3][c] * f0);
                    if (on1) *reinterpret_cast<float4 *>(d1 + e) = make_float4(o[j][2 + c] * f1, o[j + 1][2 + c] * f1, o[j + 2][2 + c] * f1, o[j + 3][2 + c] * f1);
                }
    };

    for (int sb = it0, se; sb < it1; sb = se) { // (EXA: a segment per pass)
        se = EXA ? min(it1, sb + segt) : it1;
        if (EXA && sb > it0) { // a segment boundary: tiles < sb are done
            if (ex_role != 2) {
                ex_fold(true, (sb - it0) / segt - 1);
            } else { // segment sb / segt - 1 -> its slot, then a fresh online softmax
                float * q = ex_base + (size_t) (1 + sb / segt - 1 - ex_h) * A2_PART, * qd = q + (size_t) (hq * A2_Q + g8) * HD;
                put(qd, qd + (size_t) 8 * HD, 1.f, 1.f, true, true);
#pragma unroll
                for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
                if (hf && t4 == 0) {
                    float2 * ml = reinterpret_cast<float2 *>(q + 6 * A2_Q * HD);
                    ml[hq * A2_Q + g8] = make_float2(m0, l0);
                    ml[hq * A2_Q + g8 + 8] = make_float2(m1, l1);
                }
                m0 = m1 = KVR_NEG, l0 = l1 = 0.f;
            }
        }
        // P in 16 bits at step 0 (the text's first tokens draw a large weight) and from ipf on: two copies of the step's code, since the
        // choice inside one costs the other steps 5%
        for (int ip = sb >> 1, ie = (se + 1) >> 1; ip < ie;)
#pragma unroll
        for (int ph = 0; ph < 2; ph++)
        for (const int ep = min(ie, ph ? max(ipf, 1) : ip == 0 ? 1 : ip >= ipf ? ie : ip); ip < ep; ip++) {
            const bool fine = ph == 0;
            pf::cpa_wait<KB == 8>(); // own copies of step ip + 1 (8-bit K, the last group, is not converted: a step later)
            __syncthreads();   // everyone's landed, step ip is converted, every warp is done with the last products
            const int kb = ip * A9R_P;
            const unsigned ka = kofs + (ip & 1) * A9R_KS, kon = ip + 1 < ipr;
            // scores of this warp's 32 positions, n8 tile ni = positions 32 hf + 8 ni ..
            float s[4][4], iv[4][2];
            {
                int d[4][4];
#pragma unroll
                for (int ni = 0; ni < 4; ni++) d[ni][0] = d[ni][1] = qz[0], d[ni][2] = d[ni][3] = qz[1];
                auto mma = [&](int b0, int b1) {
#pragma unroll
                    for (int b = b0; b < b1; b++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            unsigned kf[4];
                            pf::ldsm_x4(kf, ka + 32 * b + h * 16 * A8_KLD);
                            a9r_imma_su(d[2 * h], qf[b], kf[0], kf[1]);
                            a9r_imma_su(d[2 * h + 1], qf[b], kf[2], kf[3]);
                        }
                };
                // step ip + 1 is converted beside these products, whose tensor cores leave the other units idle
                uint8_t * const kn = asm_ + (ip + 1 & 1) * A9R_KS, * const cn = sC + (ip + 1 & 1) * A9R_CS;
                {
                    unsigned lo[4], hi[4];
                    mma(0, 1);
                    a9r_cv_rows<VB>(asm_, lo, hi, warp >> 3, warp & 7, 0, 2);
                    __syncwarp();
                    mma(1, 2);
                    a9r_cv_rows<VB>(asm_, lo, hi, warp >> 3, warp & 7, 2, 4);
                    __syncwarp();
                    mma(2, 3);
                    a9r_cv_put(cn, lo, hi, warp >> 3, warp & 7);
                    __syncwarp();
                }
                mma(3, 4);
                a9r_k_rows<KB, 2>(kn, warp, 12, kon);
                __syncwarp();
                if (warp < 4) {
                    unsigned lo[4], hi[4];
                    mma(4, 5);
                    a9r_cv_rows<VB>(asm_, lo, hi, 1, 4 + warp, 0, 2);
                    __syncwarp();
                    mma(5, 6);
                    a9r_cv_rows<VB>(asm_, lo, hi, 1, 4 + warp, 2, 4);
                    __syncwarp();
                    mma(6, 7);
                    a9r_cv_put(cn, lo, hi, 1, 4 + warp);
                    __syncwarp();
                    mma(7, 8);
                } else {
                    mma(4, 5);
                    a9r_k_rows<KB, 2>(kn, 24 + 5 * (warp - 4), 1, kon);
                    __syncwarp();
                    mma(5, 6);
                    a9r_k_rows<KB, 2>(kn, 26 + 5 * (warp - 4), 1, kon);
                    __syncwarp();
                    mma(6, 7);
                    a9r_k_rows<KB, 1>(kn, 28 + 5 * (warp - 4), 1, kon);
                    if (warp >= 10) a9r_scales(asm_, kn, sT + (ip + 1 & 1) * A9R_TS, warp - 10);
                    __syncwarp();
                    mma(7, 8);
                }
                const uint8_t * const tb = asm_ + A9R_T + (ip & 1) * A9R_TS;
                const float4 * const sl = reinterpret_cast<const float4 *>(tb) + 16 * hf + t4;
                const float2 * const ivp = reinterpret_cast<const float2 *>(tb + A9R_P * 8) + 16 * hf + t4;
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    const float4 k = sl[4 * ni]; // S_k and log2 S_v of the two positions
                    s[ni][0] = fmaf(fmaf(__int_as_float(d[ni][0]), qs[0], qc[0]), k.x, k.z);
                    s[ni][1] = fmaf(fmaf(__int_as_float(d[ni][1]), qs[0], qc[0]), k.y, k.w);
                    s[ni][2] = fmaf(fmaf(__int_as_float(d[ni][2]), qs[1], qc[1]), k.x, k.z);
                    s[ni][3] = fmaf(fmaf(__int_as_float(d[ni][3]), qs[1], qc[1]), k.y, k.w);
                    const float2 v = ivp[4 * ni];
                    iv[ni][0] = v.x, iv[ni][1] = v.y;
                }
            }
            if (ip + 1 >= ipr) conv_ring(ip + 1);
            if (kb + A9R_P - 1 > qpos0) { // causal mask
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    const int p = kb + 32 * hf + 8 * ni + 2 * t4;
                    if (p > qr0) s[ni][0] = -INFINITY;
                    if (p + 1 > qr0) s[ni][1] = -INFINITY;
                    if (p > qr1) s[ni][2] = -INFINITY;
                    if (p + 1 > qr1) s[ni][3] = -INFINITY;
                }
            }
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int ni = 0; ni < 4; ni++) mx0 = fmaxf(mx0, fmaxf(s[ni][0], s[ni][1])), mx1 = fmaxf(mx1, fmaxf(s[ni][2], s[ni][3]));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            xmax[tid] = make_float2(mx0, mx1);
            a2_pair_sync(hq);
            {
                const float2 t = xmax[tid ^ 32];
                mx0 = fmaxf(fmaxf(mx0, t.x), KVR_NEG);
                mx1 = fmaxf(fmaxf(mx1, t.y), KVR_NEG);
            }
            const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
            const float al0 = a9_ex2(m0 - mn0), al1 = a9_ex2(m1 - mn1), pm0 = a9_ex2(mx0 - mn0), pm1 = a9_ex2(mx1 - mn1);
            float ps0 = 0.f, ps1 = 0.f; // this warp's part of the row sums, in units of pm
            // P x 255 in the second byte of e x 255 + 1.5 x 2^15: rounded, or (fine) cut, with 8 more bits in the first byte
            const float pc = fine ? 49152.f : 49152.5f;
            unsigned pw[4], pl[4];
#pragma unroll
            for (int h = 0; h < 2; h++) { // P words: rows g8, g8 + 8 x positions 32 hf + 16 h + 2 t4 + {0, 1, 8, 9}
                unsigned w[2][4];
#pragma unroll
                for (int ni = 0; ni < 2; ni++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float e = a9_ex2(s[2 * h + ni][j] - (j < 2 ? mx0 : mx1));
                        float & ps = j < 2 ? ps0 : ps1;
                        ps = fmaf(e, iv[2 * h + ni][j & 1], ps);
                        w[ni][j] = __float_as_uint(fmaf(e, 255.f, pc));
                    }
                pw[2 * h] = __byte_perm(__byte_perm(w[0][0], w[0][1], 0x0051), __byte_perm(w[1][0], w[1][1], 0x0051), 0x5410);
                pw[2 * h + 1] = __byte_perm(__byte_perm(w[0][2], w[0][3], 0x0051), __byte_perm(w[1][2], w[1][3], 0x0051), 0x5410);
                if (fine) {
                    pl[2 * h] = __byte_perm(__byte_perm(w[0][0], w[0][1], 0x0040), __byte_perm(w[1][0], w[1][1], 0x0040), 0x5410);
                    pl[2 * h + 1] = __byte_perm(__byte_perm(w[0][2], w[0][3], 0x0040), __byte_perm(w[1][2], w[1][3], 0x0040), 0x5410);
                }
            }
            xp[tid] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
            if (hf == 0) xmax[tid | 32] = make_float2(ps0, ps1);
            __syncthreads(); // P and the partial row sums are out, K(ip) and the V codes of step ip + 1 are read
            // half 1's row sums, in every warp and without a branch, finished between the products; half 0's result is dropped
            float rs0, rs1;
            {
                const float2 t = xmax[tid];
                rs0 = t.x + ps0, rs1 = t.y + ps1;
            }
            m0 = mn0, m1 = mn1;
            const unsigned cok = ip + 2 < min(ipr, ip1);
            {
                const uint4 P0 = xp[tid & ~32], P1 = xp[tid | 32];
                const unsigned A0[4] = {P0.x, P0.y, P0.z, P0.w}, A1[4] = {P1.x, P1.y, P1.z, P1.w};
                if (fine) {
                    a2_pair_sync(hq); // (both have read the high bytes)
                    xp[tid] = make_uint4(pl[0], pl[1], pl[2], pl[3]);
                }
                const float f0 = pm0 * (1.f / 255.f), f1 = pm1 * (1.f / 255.f), mg = fine ? -KVR_MAGIC * (1.f + 1.f / 256.f) : -KVR_MAGIC; // (both passes')
                const float c0 = mg * f0, c1 = mg * f1;
                const unsigned va = va0 + (ip & 1) * A9R_CS;
#pragma unroll
                for (int m = 0; m < 2; m++)
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const int u = 4 * m + k;
                        if (u < NSV) copy_v(ip + 2, cok, u); // (K(ip)'s set and the V codes' buffer are free from the barrier on)
                        else if (u < NSV + NSK) copy_k(ip + 2, cok, u - NSV);
                        if (KB == 8 && u == NSV - 1) {
                            if (ip + 2 >= ipr && ip + 2 < ip1) copy_ring(ip + 2, 1);
                            pf::cpa_commit();
                        }
                        if (u == 1) rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1), rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
                        if (u == 2) rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2), rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
                        uint4 b[2];
#pragma unroll
                        for (int t = 0; t < 2; t++)
                            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[t].x), "=r"(b[t].y), "=r"(b[t].z), "=r"(b[t].w) : "r"(va + m * 8 * A9R_CVL + 16 * k + t * 32 * A9R_CVL));
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            int d[4];
                            a9r_imma_us(d, A0, j ? b[0].z : b[0].x, j ? b[0].w : b[0].y, mgc);
                            a9r_imma_us(d, A1, j ? b[1].z : b[1].x, j ? b[1].w : b[1].y, d);
                            float(&y)[4] = o[8 * m + 2 * k + j];
                            y[0] = fmaf(__int_as_float(d[0]), f0, fmaf(y[0], al0, c0));
                            y[1] = fmaf(__int_as_float(d[1]), f0, fmaf(y[1], al0, c0));
                            y[2] = fmaf(__int_as_float(d[2]), f1, fmaf(y[2], al1, c1));
                            y[3] = fmaf(__int_as_float(d[3]), f1, fmaf(y[3], al1, c1));
                        }
                    }
                if (fine) { // the low bytes' products
                    a2_pair_sync(hq);
                    const uint4 L0 = xp[tid & ~32], L1 = xp[tid | 32];
                    const unsigned B0[4] = {L0.x, L0.y, L0.z, L0.w}, B1[4] = {L1.x, L1.y, L1.z, L1.w};
                    const float g0 = f0 * (1.f / 256.f), g1 = f1 * (1.f / 256.f);
#pragma unroll
                    for (int u = 0; u < 8; u++) {
                        uint4 b[2];
#pragma unroll
                        for (int t = 0; t < 2; t++)
                            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[t].x), "=r"(b[t].y), "=r"(b[t].z), "=r"(b[t].w) : "r"(va + (u >> 2) * 8 * A9R_CVL + 16 * (u & 3) + t * 32 * A9R_CVL));
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            int d[4];
                            a9r_imma_us(d, B0, j ? b[0].z : b[0].x, j ? b[0].w : b[0].y, mgc);
                            a9r_imma_us(d, B1, j ? b[1].z : b[1].x, j ? b[1].w : b[1].y, d);
                            float(&y)[4] = o[2 * u + j];
                            y[0] = fmaf(__int_as_float(d[0]), g0, y[0]);
                            y[1] = fmaf(__int_as_float(d[1]), g0, y[1]);
                            y[2] = fmaf(__int_as_float(d[2]), g1, y[2]);
                            y[3] = fmaf(__int_as_float(d[3]), g1, y[3]);
                        }
                    }
                }
            }
            if (ip + 2 >= ipr && ip + 2 < ip1) {
                copy_ring(ip + 2, 0);
                if (KB != 8) copy_ring(ip + 2, 1);
            }
            pf::cpa_commit();
            l0 = fmaf(l0, al0, rs0 * pm0);
            l1 = fmaf(l1, al1, rs1 * pm1);
        }
    }
    pf::cpa_wait<0>();
    if (EXA && ex_role != 2) ex_fold(false, (it1 - it0 - 1) / segt);
    if (hf) xmax[tid] = make_float2(l0, l1);
    a2_pair_sync(hq);
    if (!hf) {
        const float2 t = xmax[tid ^ 32];
        l0 = t.x, l1 = t.y;
    }
    if (nseg == 1) {
        float * y = cP.y2 + (size_t) (r0 + t0 + g8) * VD + (g * 6 + hq) * HD;
        put(y, y + (size_t) 8 * VD, l0 > 0.f ? 1.f / l0 : 0.f, l1 > 0.f ? 1.f / l1 : 0.f, g8 < nq, g8 + 8 < nq);
    } else {
        float * pp = !EXA ? part + (size_t) (blockIdx.x - nfull) * A2_PART : ex_base + (size_t) (ex_role == 1 ? 0 : 1 + (it1 - 1) / segt - ex_h) * A2_PART;
        const int r = hq * A2_Q + g8;
        put(pp + (size_t) r * HD, pp + (size_t) (r + 8) * HD, 1.f, 1.f, true, true);
        if (hf && t4 == 0) { // natural-log units for pk_attn2_comb (EXA: log2)
            float2 * ml = reinterpret_cast<float2 *>(pp + 6 * A2_Q * HD);
            ml[r] = make_float2(EXA ? m0 : m0 * (1.f / KVR_L2E), l0);
            ml[r + 8] = make_float2(EXA ? m1 : m1 * (1.f / KVR_L2E), l1);
        }
    }
}
