// The row format of low-bit K / V (presets D and F): its layout, its writer and the pieces its readers share (attn_row.cuh: decode,
// prefill_row.cuh: prefill). Included from qwen38_mk.cu inside its anonymous namespace, behind wsum / wmax, and by the benches.
//
// A row (256 values, Hadamard-rotated, K and V alike) has ONE scale: value = S r (n - h), n its B-bit code (B 5 or 6), h = 2^(B-1),
// r = 1 .. 2^(8-B) a whole number per group of 8 values. r (n - h) fits int8, so a score is one int32 sum over the 256 values and
// P V runs on integers too. The bytes are those of the other low-bit formats, in the same places: HD B / 8 of codes and, where they
// keep 8 fp16 scales, 16 B of ratios and scale. Group c = values 8 c .. 8 c + 7:
//   byte 4 c + k (k 0 .. 3)   the low 4 bits of value 8 c + k, then those of 8 c + 4 + k (kv_store_qn's words)
//   128 ..                    the high bits as planes: half group g = 2 c + (value >= 4), its value v at bits 8 v + (B - 4) j of word
//                             g / (8 / (B - 4)), j = g % (8 / (B - 4)): one rotate and one mask put four of them on four bytes
//   16 B                      word i: r - 1 of groups 8 i .. 8 i + 7 in 3 bits each; the top bytes of words 0 and 1: S as fp16
// 8-bit rows (the window ring, or a side kept at 8 bits) are 256 bytes and the same 16 B with every r = 1: V as int8, K plus 128, the
// unsigned operand the scores take. K's S has the sign that gives the row's largest value the code -h; V's S is positive (its logarithm
// goes into the scores).

constexpr float KVR_L2E = 1.4426950408889634f; // scores are in log2 units
constexpr float KVR_NEG = -1e30f;              // "no position yet": finite, so s - m needs no NaN guard
constexpr float KVR_MAGIC = 12582912.f;        // 1.5 x 2^23: as_float(KVR_MAGIC_I + d) = KVR_MAGIC + d for |d| < 2^22
constexpr int KVR_MAGIC_I = 0x4B400000;
constexpr float KVR_SMIN = 6.103515625e-5f; // (the least normal fp16: a row of zeros still has a logarithm)

// first position from which the products take P in 16 bits instead of 8, for context length L (they do so in the first tile as well): the
// most recent positions and the text's first tokens carry most of the attention's weight. P's rounding to 8 bits is the largest error of this arithmetic (on 32k tokens of text, more KL than K, V and Q in
// 8 bits together). The start of a window of 2,048 positions (kv_ws), whatever MK_KV_WIN is: 8-bit rows give the same result from a ring
// and from a main buffer
__device__ __forceinline__ int kvr_fine_from(int L) {
    const int ws = (L + ATT_BUCKET - 1) / ATT_BUCKET - 1 - (2048 + ATT_BUCKET - 1) / ATT_BUCKET;
    return ws > 0 ? ws * ATT_BUCKET : 0;
}
// S out of the first two words of a row's 16 B
__device__ __forceinline__ float kvr_scale(unsigned m0, unsigned m1) {
    return __half2float(__ushort_as_half((unsigned short) __byte_perm(m0, m1, 0x0073)));
}
// 1 / S as the row sums take it: finite whatever the bytes are (rows past the context's end are read and weigh nothing)
__device__ __forceinline__ float kvr_inv(float s) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
    return fminf(r, 1e30f);
}
__device__ __forceinline__ float kvr_lg2(float s) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
    return r;
}
__device__ __forceinline__ float kvr_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// four codes: w the word with their low nibbles in bits 0 .. 3 of each byte, x the plane word rotated so that their high bits sit
// at bit 4 of each byte
template <int B>
__device__ __forceinline__ unsigned kvr_n4(unsigned w, unsigned x) {
    return (w & 0x0f0f0f0fu) | (x & (B == 5 ? 0x10101010u : 0x30303030u));
}
// the plane word's rotation (left) for half group g
template <int B>
__device__ __forceinline__ unsigned kvr_rot(unsigned g) {
    return (4u - (B - 4) * (g % (8 / (B - 4)))) & 31u;
}
__device__ __forceinline__ unsigned kvr_rotl(unsigned x, unsigned s) { return __funnelshift_l(x, x, s); } // (s modulo 32)
// r (n - h) + 128 of four codes n as bytes: n r + kvr_bias(r), no byte leaves 0 .. 255
template <int B>
__device__ __forceinline__ unsigned kvr_bias(unsigned r1) { // r1 = r - 1
    constexpr unsigned H = (1u << (B - 1)) * 0x01010101u;
    return 0x80808080u - H - H * r1;
}
__device__ __forceinline__ void kvr_t4(const unsigned (&x)[4], unsigned (&y)[4]) { // 4 x 4 bytes transposed
    const unsigned t0 = __byte_perm(x[0], x[1], 0x5140), t1 = __byte_perm(x[2], x[3], 0x5140);
    const unsigned t2 = __byte_perm(x[0], x[1], 0x7362), t3 = __byte_perm(x[2], x[3], 0x7362);
    y[0] = __byte_perm(t0, t1, 0x5410), y[1] = __byte_perm(t0, t1, 0x7632);
    y[2] = __byte_perm(t2, t3, 0x5410), y[3] = __byte_perm(t2, t3, 0x7632);
}

// One row, one warp: lane l holds the rotated values 8 l .. 8 l + 7. w: 0 K, 1 V. Stored at bits (5, 6 or 8) in q / meta (null: only in the
// ring) and, with a window ring (rq), at 8 bits in rq / rmeta. r is rounded up, so nothing is clipped, and S is scaled by <v, v> / <v, stored v>: the rounding
// shrinks a row by about 0.2%. The approximate reciprocals only pick the grid, S is what the codes were made with
__device__ __forceinline__ unsigned kvr_sbits(int lane, float S) { // S's bytes in words 0 and 1 of the 16 B (lanes 0 and 8)
    const unsigned s = __half_as_ushort(__float2half_rn(S));
    return lane == 0 ? s << 24 : lane == 8 ? (s >> 8) << 24 : 0u;
}
__device__ __forceinline__ void kvr_store8(int w, int8_t * q, __half * meta, const float (&v)[8], float am) { // am: the row's largest magnitude
    const int lane = threadIdx.x & 31;
    const float S = __half2float(__float2half_rn(fmaxf(am * (1.f / 127.f), KVR_SMIN))), id = kvr_inv(S);
    unsigned x[2];
#pragma unroll
    for (int h = 0; h < 2; h++) { // (am / S can pass 127 by S's rounding, not by half a step: the low byte is the code)
        int c[4];
#pragma unroll
        for (int k = 0; k < 4; k++) c[k] = __float_as_int(__fmaf_rn(v[4 * h + k], id, KVR_MAGIC));
        x[h] = __byte_perm(__byte_perm(c[0], c[1], 0x0040), __byte_perm(c[2], c[3], 0x0040), 0x5410);
        if (w == 0) x[h] ^= 0x80808080u;
    }
    *reinterpret_cast<uint2 *>(q + lane * 8) = make_uint2(x[0], x[1]);
    if ((lane & 7) == 0) reinterpret_cast<unsigned *>(meta)[lane >> 3] = kvr_sbits(lane, S);
}
__device__ __forceinline__ void kvr_store(int w, int8_t * q, __half * meta, int8_t * rq, __half * rmeta, const float (&v)[8], int bits) {
    const int lane = threadIdx.x & 31;
    float hi = 0.f, lo = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) hi = fmaxf(hi, v[k]), lo = fmaxf(lo, -v[k]);
    const float rh = wmax(hi), rl = wmax(lo);
    if (rq) kvr_store8(w, rq, rmeta, v, fmaxf(rh, rl));
    if (!q) return;
    if (bits == 8) {
        kvr_store8(w, q, meta, v, fmaxf(rh, rl));
        return;
    }
    const bool neg = w == 0 && rh > rl, b5 = bits == 5;
    const float sg = neg ? -1.f : 1.f, h = b5 ? 16.f : 32.f, R = b5 ? 8.f : 4.f;
    const float need = fmaxf((neg ? lo : hi) * (b5 ? 1.f / 15.5f : 1.f / 31.5f), (neg ? hi : lo) * (b5 ? 1.f / 16.49f : 1.f / 32.49f));
    float S = __half2float(__float2half_rn(fmaxf(wmax(need) * (b5 ? 0.125f : 0.25f), KVR_SMIN)));
    const float r = fminf(fmaxf(ceilf(__fmaf_rn(need, kvr_inv(S), -1e-3f)), 1.f), R), id = sg * kvr_inv(S * r);
    float vv = 0.f, vq = 0.f;
    unsigned x = 0, p = 0;
    const int hb = bits - 4, j0 = hb * (b5 ? 2 * (lane & 3) : 2 * (lane & 1));
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float c = fminf(fmaxf(rintf(v[k] * id), -h), h - 1.f);
        vv += v[k] * v[k];
        vq += v[k] * c;
        const unsigned n = (unsigned) (int) (c + h);
        x |= (n & 15u) << (k < 4 ? 8 * k : 8 * (k - 4) + 4);
        p |= (n >> 4) << (8 * (k & 3) + j0 + (k < 4 ? 0 : hb));
    }
    vv = wsum(vv), vq = wsum(vq * r) * S * sg;
    if (vq > 0.f) S *= vv * kvr_inv(vq);
    S = fmaxf(S, KVR_SMIN) * sg;
    *reinterpret_cast<unsigned *>(q + lane * 4) = x;
    p |= __shfl_xor_sync(0xffffffffu, p, 1);
    if (b5) p |= __shfl_xor_sync(0xffffffffu, p, 2);
    if ((lane & (b5 ? 3 : 1)) == 0) *reinterpret_cast<unsigned *>(q + 128 + (b5 ? lane : 2 * lane)) = p;
    unsigned m = ((unsigned) (int) r - 1u) << (3 * (lane & 7));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m |= __shfl_xor_sync(0xffffffffu, m, o);
    if ((lane & 7) == 0) reinterpret_cast<unsigned *>(meta)[lane >> 3] = m | kvr_sbits(lane, S);
}
// the values back (one row, one warp): kvr_store's rows
__device__ __forceinline__ void kvr_load(int w, const int8_t * q, const __half * meta, float (&v)[8], int bits) {
    const int lane = threadIdx.x & 31;
    const unsigned * m = reinterpret_cast<const unsigned *>(meta);
    const float S = kvr_scale(m[0], m[1]);
    if (bits == 8) {
        const uint2 x = *reinterpret_cast<const uint2 *>(q + lane * 8);
#pragma unroll
        for (int k = 0; k < 8; k++) v[k] = S * (float) (int8_t) (((k < 4 ? x.x : x.y) ^ (w == 0 ? 0x80808080u : 0u)) >> (8 * (k & 3)));
        return;
    }
    const float r = S * (float) (((m[lane >> 3] >> (3 * (lane & 7))) & 7u) + 1u);
    const unsigned x = *reinterpret_cast<const unsigned *>(q + lane * 4);
    const int hb = bits - 4, pw = 8 / hb, h = 1 << (bits - 1);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int g = 2 * lane + (k >> 2);
        const unsigned p = reinterpret_cast<const unsigned *>(q + 128)[g / pw] >> (8 * (k & 3) + hb * (g % pw));
        const int n = (int) (((x >> (k < 4 ? 8 * k : 8 * (k - 4) + 4)) & 15u) | ((p & ((1u << hb) - 1u)) << 4));
        v[k] = r * (float) (n - h);
    }
}

// K operand words of one position, dims in the order both operands of the scores use: k-step kb of lane tig = group 8 tig + kb,
// its values 0 .. 3 (b0) and 4 .. 7 (b1); so a lane's 8 groups are one stretch of the row. row: the position's row in a stage (row stride KVQ_ROW: codes, then its 16 B at 256).
// e: the 16 words, k-step kb's two at 2 kb (as floats: attn_core_row keeps them in its accumulators' registers)
template <int B>
__device__ __forceinline__ void kvr_k_words(const uint8_t * row, int tig, float (&e)[4][4]) {
    if constexpr (B == 8) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float4 x = *reinterpret_cast<const float4 *>(row + 64 * tig + 16 * k);
            e[k][0] = x.x, e[k][1] = x.y, e[k][2] = x.z, e[k][3] = x.w;
        }
    } else {
    const uint4 w0 = *reinterpret_cast<const uint4 *>(row + 32 * tig), w1 = *reinterpret_cast<const uint4 *>(row + 32 * tig + 16);
    const unsigned w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const unsigned m = *reinterpret_cast<const unsigned *>(row + 256 + 4 * tig);
    unsigned x[4];
    if constexpr (B == 5) {
        const uint2 h = *reinterpret_cast<const uint2 *>(row + 128 + 8 * tig);
        x[0] = h.x, x[1] = h.y, x[2] = x[3] = 0u;
    } else {
        const uint4 h = *reinterpret_cast<const uint4 *>(row + 128 + 16 * tig);
        x[0] = h.x, x[1] = h.y, x[2] = h.z, x[3] = h.w;
    }
    constexpr int PW = 8 / (B - 4); // half groups per plane word
#pragma unroll
    for (int kb = 0; kb < 8; kb++) {
        const unsigned r1 = (m >> (3 * kb)) & 7u, r = r1 + 1u, b = kvr_bias<B>(r1);
        const unsigned lo = kvr_n4<B>(w[kb], kvr_rotl(x[2 * kb / PW], kvr_rot<B>(2 * kb)));
        const unsigned hi = kvr_n4<B>(w[kb] >> 4, kvr_rotl(x[(2 * kb + 1) / PW], kvr_rot<B>(2 * kb + 1)));
        e[kb >> 1][2 * (kb & 1)] = __uint_as_float(lo * r + b);
        e[kb >> 1][2 * (kb & 1) + 1] = __uint_as_float(hi * r + b);
    }
    }
}
// V operand words of lane (g8, tig) of P V warp wn: column g8 of n8 tile jj = value 4 (g8 & 1) + jj of group 4 wn + (g8 >> 1),
// positions 16 h + 2 tig + {0, 1, 8, 9} (the order of P's words) -> b[h][jj]
template <int B>
__device__ __forceinline__ void kvr_v_words(const uint8_t * st, const uint8_t * vm, int wn, int g8, int tig, unsigned (&b)[2][4]) {
    const int c = 4 * wn + (g8 >> 1), hh = g8 & 1, g = 2 * c + hh;
    const unsigned sw = 4 * hh, sr = 3 * (c & 7), rx = B == 8 ? 0u : kvr_rot<B == 8 ? 5 : B>(g);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        unsigned x[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int p = 16 * h + 2 * tig + (i & 1) + 8 * (i >> 1);
            const uint8_t * row = st + p * KVQ_ROW;
            if constexpr (B == 8) {
                x[i] = *reinterpret_cast<const unsigned *>(row + 8 * c + 4 * hh);
            } else {
                const unsigned w = *reinterpret_cast<const unsigned *>(row + 4 * c);
                const unsigned pl = *reinterpret_cast<const unsigned *>(row + 128 + 4 * (g / (8 / (B - 4))));
                const unsigned r1 = (*reinterpret_cast<const unsigned *>(vm + 16 * p + 4 * (c >> 3)) >> sr) & 7u;
                x[i] = (kvr_n4<B>(w >> sw, kvr_rotl(pl, rx)) * (r1 + 1u) + kvr_bias<B>(r1)) ^ 0x80808080u;
            }
        }
        kvr_t4(x, b[h]);
    }
}
