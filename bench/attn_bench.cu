// Correctness + throughput of the prefill attention kernel pk_attn9 (prefill_attn.cuh) on a random KV cache in the engine's
// layouts (one attention slot, view 0). Per config, each of these that fails counts:
// - its run-time-format instances (KB = VB = 0: the K expansion and V conversion in each tile's tail, the reference variant)
//   against the compile-time-format ones the engine runs for q8, D and F (inside the P V loop), bit for bit. Vl and
//   any<k><v> have run-time-format instances only: there both variants are the same kernel (a run-to-run check);
// - every output element written and none NaN (SPECIAL=1: NaN allowed): before each launch y2 is filled with 0xffffffff, a
//   NaN no arithmetic writes, including A2_Q guard rows past the chunk that must stay so;
// - a host fp64 attention (REF, below) over the cache's stored bytes, decoded here (no code shared with the kernels; the q8
//   ring for positions >= the window start), with Q rounded per (row, 32-dim block) as the kernel defines
//   its int8 Q, on 3 rows of every query tile x every head of the reference variant's output, within a bound built from the
//   kernel's arithmetic relative to sum w |v| (w the softmax weights): P and V rounded to fp16 (2^-11 each), the tile's
//   fp16-accumulated P V (two m16n8k16 steps of <= 2^-9 alignment + 2^-10 rounding), the fp32 scores, exponentials and
//   accumulators, plus fp16 subnormals (2^-24 absolute per rounding);
// - EXA: a row's result is a function of its position only: the other split form (EXA 1 <-> 2, 3 -> 1) and the chunk run in
//   pieces (cut at the first multiple of ATT_BUCKET, as pf_run cuts a chunk with a window ring, and mid-chunk; rows r0 ..)
//   give the reference variant's bits.
// RF, RD, R8: pk_attn9r on the row format (kvrow.cuh) at preset F's, D's and 8 / 8 bits: variants 0 and 1 are the one kernel; AB_VARS=21 times
// it against pk_attn9 on a cache of the same bits in the other format (timings only).
// A2=1 (and fmt f16) runs pk_attn2 instead, the prefill attention of MK_ATTN_S8=0 (pk_attn2<true>, any q8-cache format) and of
// the fp16 KV cache (pk_attn2<false>, fmt f16): written elements and the fp64 reference as above (its Q the fp16 rows as stored;
// the bound with the K tiles' fp16 conversion and fp16 Q K^T MMAs), a run-to-run check (both variants are the one kernel).
// A "HASH" line per config gives the reference variant's output (FNV-1a 64): gate.sh --ref compares them across builds.
//   make bench/attn_bench
//   bench/attn_bench <fmt> <ctx> <reps> <T:n0> ...     e.g. bench/attn_bench F 262144 5 1024:39000 1024:100000 1024:257000
//   bench/attn_bench sustain <fmt> <ctx> <T:n0> [secs] [rounds] [pair]    variants in turns of secs seconds (default 5, 4 rounds, pair 01; 00 or 11:
//   the same kernel in both turns, the noise): launches / s with the power cap in the loop, nvidia-smi sampled per segment. Interleaved launches share one
//   clock, so the mode above cannot show a kernel that draws more power and loses clock. A prefill's other kernels draw differently: only its wall time decides.
// Exit status 1 if any check fails.
// fmt: q8 (all q8, no ring), Vl (K q8, V q5 at run time), D (K q6, V q5, 2048-position q8 ring), F (K q5, V q5, ring),
// any<k><v> (run-time KB / VB, ring), e.g. any45, f16 (the fp16 cache: K and V rows of fp16 values, pk_attn2 only). Per config: ms
// per launch (min, median of reps, the variants alternating), and the number of output floats that differ from the reference.
// env: AB_VARS (digits, the first is the reference for the output comparison and the timing: 0 pk_attn9 with run-time formats,
// 1 pk_attn9 as the engine instantiates it for fmt; default "01"), EXA=1 (MK_EXACT form, unsplit), EXA=2 (split, + pk_attn9_combx),
// EXA=3 (split, the split items' partial slots in two buffers, the first half in one, as ex_plan's plans with nA < the split
// items: MKEngine's ex_part), EXA_H / EXA_NS / EXA_NA (EXA 2 / 3: the plan's head segments, rem + slots split items when
// EXA_NS=1, split items in the first buffer: ex_plan's plan space; make_plan), A2=1 (pk_attn2: no EXA form),
// QSCALE (Q multiplier, default 1), SPECIAL=1 (Inf / NaN / zero rows in Q and the
// K scales; no fp64 reference), SEED, WARM_MS (default 4000: clocks), NCU_N=<launches> (the first variant of AB_VARS only, for ncu),
// OUT_REPS (repeat the other variants' output comparison), DIFF_HIST=1 (where outputs differ: per head, row of a query tile, dim / 8),
// BETWEEN=<n> (n launches of v0 before each compared launch), REF (the fp64 reference: 1 on, 0 off; default on when no config
// reaches past 32768 positions).
#define MK_SHARED_NS // (anonymous, as in qwen38_mk.cu)
#include "../mk_shared.cuh"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <thread>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

namespace {
__constant__ Bufs cBs[NVIEW];
__constant__ int cView;
__shared__ int s_view;
#define cB cBs[s_view]
#define MK_VIEW_INIT()                          \
    do {                                        \
        if (threadIdx.x == 0) s_view = cView;   \
        __syncthreads();                        \
    } while (0)
__constant__ PBufs cP;

// ---- copies of the engine's device helpers (qwen38_mk.cu, prefill_gemm.cuh)
__device__ __forceinline__ void cp_async16(void * smem_dst, const void * gsrc) {
    const unsigned d = (unsigned) __cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
namespace pf {
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void hmma16(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void hmma16z(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
                 : "=r"(d[0]), "=r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ __half2 u2h(unsigned u) { return *reinterpret_cast<__half2 *>(&u); }
} // namespace pf
__device__ __forceinline__ int kv_ws(int L_ctx) {
    if (cB.kvwin <= 0) return 0;
    const int ws = (L_ctx + ATT_BUCKET - 1) / ATT_BUCKET - 1 - (cB.kvwin + ATT_BUCKET - 1) / ATT_BUCKET;
    return ws > 0 ? ws * ATT_BUCKET : 0;
}
__device__ __forceinline__ int kv_wsm(int ws) { return cB.kvrc > 0 ? ws % cB.kvrc : 0; }
struct KvFmt { int kb, vb, kr, vr; };
__device__ __forceinline__ KvFmt kv_fmt(int slot) {
    return {cB.kvb[0][slot], cB.kvb[1][slot], cB.kvrp[0][slot] != nullptr, cB.kvrp[1][slot] != nullptr};
}
__device__ __forceinline__ int kv_ring_tile(int ring, int ws, int base, int tp) {
    return ring ? max(0, (ws - base + tp - 1) / tp) : 0x7fffffff;
}
__device__ __forceinline__ void kv_tile_src(int w, int slot, int g, int p0, int ws, int wsm, int bits, bool ring, const int8_t *& q, const __half *& s) {
    if (ring) {
        int r0 = wsm + (p0 - ws);
        if (r0 >= cB.kvrc) r0 -= cB.kvrc;
        const size_t rr = (size_t) g * cB.kvrc + r0;
        q = cB.kvrp[w][slot] + rr * HD;
        s = cB.kvrs[w][slot] + rr * (HD / 32);
    } else {
        const size_t row = (size_t) g * cB.kvn + p0;
        q = cB.kvp[w][slot] + row * (HD * bits / 8);
        s = cB.kvs[w][slot] + row * (HD / 32);
    }
}
__device__ __forceinline__ int kv_src(int w, int slot, int g, int p0, int ws, int wsm, const int8_t *& q, const __half *& s) {
    const bool ring = cB.kvrp[w][slot] != nullptr && p0 >= ws;
    const int bits = cB.kvb[w][slot];
    kv_tile_src(w, slot, g, p0, ws, wsm, bits, ring, q, s);
    return ring ? 8 : bits;
}
__device__ __forceinline__ unsigned kv_hi(const uint8_t * p, int hb) {
    unsigned x = p[0];
    if (hb > 1) x |= (unsigned) p[1] << 8;
    if (hb > 2) x |= (unsigned) p[2] << 16;
    return x;
}
__device__ __forceinline__ unsigned kv_hi4(unsigned x, int k0, int hb) {
    const unsigned m = (1u << hb) - 1u;
    x >>= hb * k0;
    return ((x & m) | (((x >> hb) & m) << 8) | (((x >> (2 * hb)) & m) << 16) | (((x >> (3 * hb)) & m) << 24)) << 4;
}
template <int HB>
__device__ __forceinline__ unsigned kv_spread4(unsigned x) {
    if constexpr (HB == 1) return ((x & 0xfu) * 0x02040810u) & 0x10101010u;
    if constexpr (HB == 2) {
        x = ((x & 0xffu) * 0x10010u) & 0x00f000f0u;
        return (x * 0x41u) & 0x30303030u;
    }
    if constexpr (HB == 3) {
        x &= 0xfffu;
        x = (x | (x << 10)) & 0x003f003fu;
        x = (x | (x << 5)) & 0x07070707u;
        return x << 4;
    }
    return 0u;
}
template <int BITS, bool SIGNED = true>
__device__ __forceinline__ void kv_rows_expand(uint8_t * st, int np, int r0, int rs, int ld) {
    constexpr int HB = BITS - 4;
    const int lane = threadIdx.x & 31;
    unsigned wd[3], hi[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int r = r0 + k * rs;
        wd[k] = 0u;
        hi[k] = 0u;
        if (r < np) {
            const uint8_t * row = st + r * ld;
            wd[k] = *reinterpret_cast<const unsigned *>(row + 4 * lane);
            if constexpr (HB == 1) hi[k] = row[128 + lane];
            if constexpr (HB == 2) hi[k] = *reinterpret_cast<const unsigned short *>(row + 128 + 2 * lane);
            if constexpr (HB == 3) hi[k] = (unsigned) row[128 + 3 * lane] | ((unsigned) row[129 + 3 * lane] << 8) | ((unsigned) row[130 + 3 * lane] << 16);
        }
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int r = r0 + k * rs;
        if (r < np) {
            unsigned lo = wd[k] & 0x0f0f0f0fu, hv = (wd[k] >> 4) & 0x0f0f0f0fu;
            if constexpr (HB > 0) {
                lo |= kv_spread4<HB>(hi[k]);
                hv |= kv_spread4<HB>(hi[k] >> (4 * HB));
            }
            if constexpr (SIGNED) {
                constexpr unsigned bias = (1u << (BITS - 1)) * 0x01010101u;
                lo = ((lo | 0x80808080u) - bias) ^ 0x80808080u;
                hv = ((hv | 0x80808080u) - bias) ^ 0x80808080u;
            }
            *reinterpret_cast<uint2 *>(st + r * ld + 8 * lane) = make_uint2(lo, hv);
        }
    }
}
template <bool SIGNED = true>
__device__ __forceinline__ void kv_tile_expand(uint8_t * st, int bits, int np, int r0, int rs, int ld) {
    switch (bits) {
    case 4:
        for (int r = r0; r < np; r += 3 * rs) kv_rows_expand<4, SIGNED>(st, np, r, rs, ld);
        break;
    case 5:
        for (int r = r0; r < np; r += 3 * rs) kv_rows_expand<5, SIGNED>(st, np, r, rs, ld);
        break;
    case 6:
        for (int r = r0; r < np; r += 3 * rs) kv_rows_expand<6, SIGNED>(st, np, r, rs, ld);
        break;
    case 7:
        for (int r = r0; r < np; r += 3 * rs) kv_rows_expand<7, SIGNED>(st, np, r, rs, ld);
        break;
    default:
        break;
    }
}

#include "../prefill_attn.cuh"
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o)); // (v may come in as a product)
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
#include "../kvrow.cuh"
#include "../prefill_row.cuh"

// ---- host
inline void a2_plan(int T, int n0, int slots, size_t part_floats, int & nfull, int & S) { // prefill_host.cu
    const int nqt = (T + A2_Q - 1) / A2_Q, N = nqt * NKV, rem = slots > 0 ? N % slots : 0;
    nfull = N;
    S = 1;
    if (rem == 0) return;
    const int qt = (N - rem) % nqt;
    const int ntile_min = (n0 + qt * A2_Q + std::min(A2_Q, T - qt * A2_Q) - 1) / A2_K + 1;
    const int smax = std::min(std::min(32, ntile_min / 2), (int) std::min<size_t>(1024, part_floats / ((size_t) A2_PART * rem)));
    double best = 1.0;
    for (int s = 2; s <= smax; s++) {
        const double t = (double) ((rem * s + slots - 1) / slots) / s;
        if (t < best - 0.02) {
            best = t;
            S = s;
        }
    }
    if (S > 1) nfull = N - rem;
}

enum Form { F_Q8, F_D, F_F, F_ANY, F_RF, F_RD, F_R8 }; // (R*: the row format, pk_attn9r)
struct Plan {
    dim3 grid;
    int T, n0, r0, nfull, S, segt, exh, exa; // r0: the launch's first row of qh / y2 (EXA pieces)
    float *part, *part2;
};
void launch_row(Form f, bool exa, const Plan & p) {
#define LR(KB, VB)                                                                                                                                                   \
    if (exa) pk_attn9r<KB, VB, true><<<p.grid, A2_NT, A9R_SMEM>>>(p.T, p.n0, 0, p.nfull, p.S, p.part, p.r0, p.segt, p.exh, p.part2, p.exa);                          \
    else pk_attn9r<KB, VB, false><<<p.grid, A2_NT, A9R_SMEM>>>(p.T, p.n0, 0, p.nfull, p.S, p.part, p.r0, p.segt, p.exh, p.part2, p.exa)
    if (f == F_RF) { LR(5, 5); }
    else if (f == F_RD) { LR(6, 5); }
    else { LR(8, 8); }
#undef LR
}
#define L_(K, ...) K<__VA_ARGS__><<<p.grid, A2_NT, A8_SMEM>>>(p.T, p.n0, g_slot, p.nfull, p.S, p.part, p.r0, p.segt, p.exh, p.part2, p.exa)
int g_slot = 0; // the cache slot of pk_attn9's launches (1: variant 2 of the R* formats, the same bits in the other format)
// one launch of variant v of form f (exa: EXA)
template <int V> void launch1(Form f, bool klow, bool exa, const Plan & p);
#define LAUNCH_BODY(K)                                                                           \
    if (exa) {                                                                                   \
        if (f == F_D) L_(K, true, true, 6, 5);                                                   \
        else if (f == F_F) L_(K, true, true, 5, 5);                                              \
        else if (klow) L_(K, true, true);                                                        \
        else if (f == F_Q8) Q8EXA;                                                               \
        else L_(K, false, true);                                                                 \
    } else {                                                                                     \
        if (f == F_D) L_(K, true, false, 6, 5);                                                  \
        else if (f == F_F) L_(K, true, false, 5, 5);                                             \
        else if (klow) L_(K, true);                                                              \
        else if (f == F_Q8) Q8PLN;                                                               \
        else L_(K, false);                                                                       \
    }
template <> void launch1<0>(Form f, bool klow, bool exa, const Plan & p) { // (run-time formats: KB = VB = 0)
    (void) f;
    if (exa) {
        if (klow) L_(pk_attn9, true, true);
        else L_(pk_attn9, false, true);
    } else {
        if (klow) L_(pk_attn9, true);
        else L_(pk_attn9, false);
    }
}
template <> void launch1<1>(Form f, bool klow, bool exa, const Plan & p) {
#define Q8EXA L_(pk_attn9, false, true, 0, 8)
#define Q8PLN L_(pk_attn9, false, false, 0, 8)
    LAUNCH_BODY(pk_attn9)
#undef Q8EXA
#undef Q8PLN
}
#define ATTR1(K, ...) CK(cudaFuncSetAttribute(K<__VA_ARGS__>, cudaFuncAttributeMaxDynamicSharedMemorySize, A8_SMEM))
#define ATTR_ALL(K)                  \
    ATTR1(K, true, true, 6, 5);  \
    ATTR1(K, true, true, 5, 5);  \
    ATTR1(K, true, true);        \
    ATTR1(K, false, true);       \
    ATTR1(K, true, false, 6, 5); \
    ATTR1(K, true, false, 5, 5); \
    ATTR1(K, true);              \
    ATTR1(K, false)

constexpr int NROWS_RAND = 8192;
// one value row -> the engine's storage: bits 8: int8 (HD bytes), else kv_store_qn's layout (HD * bits / 8 bytes); fp16 scale per 32 values;
// bits 16: the fp16 cache's row (HD fp16 values, no scales)
void store_row(const float * v, int bits, uint8_t * row, __half * sc) {
    if (bits == 16) {
        for (int i = 0; i < HD; i++) {
            const __half h = __float2half(v[i]);
            memcpy(row + 2 * i, &h, 2);
        }
        return;
    }
    const int maxq = (1 << (bits - 1)) - 1;
    uint8_t n[HD];
    for (int b = 0; b < HD / 32; b++) {
        float am = 1e-6f;
        for (int k = 0; k < 32; k++) am = std::max(am, std::fabs(v[32 * b + k]));
        const float d = am / maxq;
        sc[b] = __float2half(d);
        for (int k = 0; k < 32; k++) {
            int q = (int) std::lrint(v[32 * b + k] / d);
            q = std::max(-maxq - 1, std::min(maxq, q));
            n[32 * b + k] = bits == 8 ? (uint8_t) (int8_t) q : (uint8_t) (q + (1 << (bits - 1)));
        }
    }
    if (bits == 8) {
        memcpy(row, n, HD);
        return;
    }
    const int hb = bits - 4;
    memset(row, 0, HD * bits / 8);
    for (int w = 0; w < HD / 8; w++) {
        unsigned word = 0, hi = 0;
        for (int j = 0; j < 8; j++) {
            const unsigned x = n[8 * w + j];
            word |= (x & 15u) << (j < 4 ? 8 * j : 8 * (j - 4) + 4);
            if (hb) hi |= (x >> 4) << (hb * j);
        }
        memcpy(row + 4 * w, &word, 4);
        if (hb) memcpy(row + 128 + w * hb, &hi, hb);
    }
}
// value i of a stored row, decoded for the fp64 reference from the cache's layout (no kernel code): bits 8: int8; else
// kv_store_qn's (kv_store_q4's at 4): the low nibble of value 8 w + j in word w at bit (j < 4 ? 8 j : 8 (j - 4) + 4), its
// bits - 4 high bits at bit (bits - 4) j of the bytes from 128 + (bits - 4) w, the value n - 2^(bits - 1); times the 32-value
// block's fp16 scale (exact in fp32); bits 16: the fp16 values
void decode_row(const uint8_t * row, const __half * sc, int bits, float * out) {
    if (bits == 16) {
        for (int i = 0; i < HD; i++) {
            __half h;
            memcpy(&h, row + 2 * i, 2);
            out[i] = __half2float(h);
        }
        return;
    }
    const int hb = bits - 4;
    for (int i = 0; i < HD; i++) {
        int q;
        if (bits == 8) {
            q = (int8_t) row[i];
        } else {
            const int w = i / 8, j = i % 8;
            unsigned word, hi = 0;
            memcpy(&word, row + 4 * w, 4);
            unsigned n = (word >> (j < 4 ? 8 * j : 8 * (j - 4) + 4)) & 15u;
            for (int k = 0; k < hb; k++) hi |= (unsigned) row[128 + hb * w + k] << (8 * k);
            n |= ((hi >> (hb * j)) & ((1u << hb) - 1u)) << 4;
            q = (int) n - (1 << (bits - 1));
        }
        out[i] = (float) q * __half2float(sc[i / 32]);
    }
}
// the row format (kvrow.cuh), from its description: w 0 K, 1 V. store: any scale and ratios that hold the row
void store_rowf(const float * v, int w, int bits, uint8_t * row, __half * meta) {
    uint32_t m[4] = {0, 0, 0, 0};
    float am = 1e-6f;
    for (int i = 0; i < HD; i++) am = std::max(am, std::fabs(v[i]));
    const int h = 1 << (bits - 1), R = bits == 8 ? 1 : 1 << (8 - bits);
    __half s = __float2half(am / (float) (h - 1) / (float) R);
    const float S = __half2float(s);
    if (bits != 8) memset(row, 0, HD * bits / 8);
    for (int c = 0; c < HD / 8; c++) {
        float a = 0.f;
        for (int k = 0; k < 8; k++) a = std::max(a, std::fabs(v[8 * c + k]));
        const int r = std::max(1, std::min(R, (int) std::ceil(a / (float) (h - 1) / S - 1e-3f)));
        m[c / 8] |= (uint32_t) (r - 1) << (3 * (c % 8));
        for (int k = 0; k < 8; k++) {
            const int q = std::max(-h, std::min(h - 1, (int) std::lrint(v[8 * c + k] / (S * r))));
            if (bits == 8) {
                row[8 * c + k] = (uint8_t) (w ? q : q + 128);
                continue;
            }
            const int n = q + h, hb = bits - 4, g = 2 * c + k / 4, pw = 8 / hb;
            row[4 * c + k % 4] |= (n & 15) << (k < 4 ? 0 : 4);
            row[128 + 4 * (g / pw) + k % 4] |= (n >> 4) << (hb * (g % pw)); // (value v's field sits in byte v of the plane word)
        }
    }
    uint16_t u;
    if (w == 0 && am == am && (int) (am * 1e6f) % 2) { // K's scale may be negative: the codes' sign then flips with it (8 bits only, whose range allows it)
        if (bits == 8) {
            for (int i = 0; i < HD; i++) row[i] = (uint8_t) (256 - (row[i] ? row[i] : 1));
            s = __float2half(-S);
        }
    }
    memcpy(&u, &s, 2);
    m[0] |= (uint32_t) (u & 255) << 24, m[1] |= (uint32_t) (u >> 8) << 24;
    memcpy(meta, m, 16);
}
float decode_rowf(const uint8_t * row, const __half * meta, int w, int bits, float * out) { // -> |S|
    uint32_t m[4];
    memcpy(m, meta, 16);
    const uint16_t u = (uint16_t) ((m[0] >> 24) | ((m[1] >> 24) << 8));
    __half s;
    memcpy(&s, &u, 2);
    const float S = __half2float(s);
    for (int i = 0; i < HD; i++) {
        if (bits == 8) {
            out[i] = S * (float) (w ? (int) (int8_t) row[i] : (int) row[i] - 128);
            continue;
        }
        const int c = i / 8, k = i % 8, hb = bits - 4, g = 2 * c + k / 4, pw = 8 / hb;
        uint32_t pl;
        memcpy(&pl, row + 128 + 4 * (g / pw), 4);
        const int n = ((row[4 * c + k % 4] >> (k < 4 ? 0 : 4)) & 15) | (int) ((pl >> (8 * (k % 4) + hb * (g % pw))) & ((1u << hb) - 1)) << 4;
        out[i] = S * (float) (1 + ((m[c / 8] >> (3 * (c % 8))) & 7)) * (float) (n - (1 << (bits - 1)));
    }
    return std::fabs(S);
}
struct Side {
    int8_t * q = nullptr;
    __half * s = nullptr;
    int bits = 8, rf = -1;    // rf: the row format, side 0 (K) or 1 (V); -1: not
    size_t rows = 0;          // per kv head
    std::vector<uint8_t> hq; // host copies of the device rows [g][rows][HD bits / 8] and scales [g][rows][HD / 32]
    std::vector<__half> hs;
};
// [g][rows][..]: every row a copy of one of NROWS_RAND random rows (the kernels' timing does not depend on the values)
Side make_side(std::mt19937 & rng, int bits, size_t rows_per_head, int rf = -1) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t rb = HD * bits / 8, total = rows_per_head * NKV;
    std::vector<uint8_t> rq(NROWS_RAND * rb);
    std::vector<__half> rs(NROWS_RAND * (HD / 32));
    for (int r = 0; r < NROWS_RAND; r++) {
        float v[HD], dv[HD];
        const float gain = std::exp(0.3f * nd(rng));
        for (int i = 0; i < HD; i++) v[i] = nd(rng) * gain;
        if (rf >= 0) {
            store_rowf(v, rf, bits, rq.data() + r * rb, rs.data() + r * (HD / 32));
            const float S = decode_rowf(rq.data() + r * rb, rs.data() + r * (HD / 32), rf, bits, dv);
            for (int i = 0; i < HD; i++)
                if (!(std::fabs(dv[i] - v[i]) <= S * (bits == 8 ? 1.2f : bits == 6 ? 2.2f : 4.2f))) {
                    fprintf(stderr, "decode_rowf does not invert store_rowf (side %d, bits %d, row %d, value %d: %g vs %g)\n", rf, bits, r, i, dv[i], v[i]);
                    exit(1);
                }
            continue;
        }
        store_row(v, bits, rq.data() + r * rb, rs.data() + r * (HD / 32));
        // the reference's decoder must invert store_row: |decoded - v| <= d / 2 + (2^(bits-1)) |d - fp16(d)| (bits 16: fp16's
        // rounding, 2^-11 relative, 2^-25 absolute below 2^-14)
        decode_row(rq.data() + r * rb, rs.data() + r * (HD / 32), bits, dv);
        for (int i = 0; i < HD; i++) {
            const float d = bits == 16 ? 0.f : __half2float(rs[r * (HD / 32) + i / 32]);
            const float tol = bits == 16 ? std::fabs(v[i]) * 0x1p-11f + 0x1p-25f : d * (0.5f + (1 << (bits - 1)) * 0x1p-11f) * 1.001f;
            if (!(std::fabs(dv[i] - v[i]) <= tol)) {
                fprintf(stderr, "decode_row does not invert store_row (bits %d, row %d, value %d: %g vs %g)\n", bits, r, i, dv[i], v[i]);
                exit(1);
            }
        }
    }
    std::vector<uint8_t> hq(total * rb);
    std::vector<__half> hs(total * (HD / 32));
    for (size_t r = 0; r < total; r++) {
        const uint32_t x = (uint32_t) (r * 2654435761u) >> 19; // < 8192
        memcpy(hq.data() + r * rb, rq.data() + x * rb, rb);
        memcpy(hs.data() + r * (HD / 32), rs.data() + x * (HD / 32), HD / 32 * 2);
    }
    Side o;
    void * d;
    CK(cudaMalloc(&d, total * rb));
    CK(cudaMemcpy(d, hq.data(), total * rb, cudaMemcpyHostToDevice));
    o.q = static_cast<int8_t *>(d);
    CK(cudaMalloc(&d, total * (HD / 32) * 2));
    CK(cudaMemcpy(d, hs.data(), total * (HD / 32) * 2, cudaMemcpyHostToDevice));
    o.s = static_cast<__half *>(d);
    o.bits = bits, o.rf = rf, o.rows = rows_per_head, o.hq = std::move(hq), o.hs = std::move(hs);
    return o;
}

// ---- the fp64 reference
struct RefKV { // the decoded rows [g][rows][HD] of one side
    std::vector<float> v, s; // (s: the row format's |S| per row)
    size_t rows = 0;
    const float * row(int g, size_t r) const { return v.data() + ((size_t) g * rows + r) * HD; }
};
RefKV decode_side(const Side & sd, size_t rows) { // positions 0 .. rows - 1 of every head
    RefKV o;
    o.rows = rows;
    o.v.resize((size_t) NKV * rows * HD);
    if (sd.rf >= 0) o.s.resize((size_t) NKV * rows);
    const size_t rb = HD * sd.bits / 8;
    for (int g = 0; g < NKV; g++)
        for (size_t r = 0; r < rows; r++) {
            const size_t i = (size_t) g * sd.rows + r;
            if (sd.rf >= 0) o.s[(size_t) g * rows + r] = decode_rowf(sd.hq.data() + i * rb, sd.hs.data() + i * (HD / 32), sd.rf, sd.bits, o.v.data() + ((size_t) g * rows + r) * HD);
            else decode_row(sd.hq.data() + i * rb, sd.hs.data() + i * (HD / 32), sd.bits, o.v.data() + ((size_t) g * rows + r) * HD);
        }
    return o;
}
// the window start for context length L (positions >= ws are read from the q8 ring): the engine's kv_ws (qwen38_mk.cu)
int ref_ws(int L, int win) {
    if (win <= 0) return 0;
    const int ws = (L + ATT_BUCKET - 1) / ATT_BUCKET - 1 - (win + ATT_BUCKET - 1) / ATT_BUCKET;
    return ws > 0 ? ws * ATT_BUCKET : 0;
}
struct RefIn {
    const RefKV *km, *vm, *kr, *vr; // main buffers; the q8 rings (nullptr: none), row = position % kvrc (kv_store)
    int kvrc, win;
    const __half * q; // [rows][NH][HD]
    bool exa;
    bool rf;       // the row format: Q with one scale per row, P in u8 per step of A9R_P positions
    bool a2, kf16; // pk_attn2: Q K^T in fp16 (Q as stored); kf16: the K tiles converted to fp16 (the q8 cache's formats)
};
struct RefStat {
    size_t n = 0, bad = 0, nonfinite = 0;
    double worst = 0, wy = 0, wr = 0, wb = 0; // the largest |y - ref| / bound and its element
    int wt = -1, wh = -1, wd = -1;
    void add(const RefStat & o) {
        n += o.n, bad += o.bad, nonfinite += o.nonfinite;
        if (o.worst > worst || wt < 0) worst = o.worst, wy = o.wy, wr = o.wr, wb = o.wb, wt = o.wt, wh = o.wh, wd = o.wd;
    }
};
// row t (of a launch of T rows at positions n0 ..), head h of the kernel's output y [T][VD] against fp64
void ref_row(const RefIn & c, int T, int n0, int t, int h, const float * y, std::vector<double> & s, std::vector<double> & sa, RefStat & st) {
    constexpr double U = 0x1p-24;
    const int g = h / 6, t0 = t / A2_Q * A2_Q, nq = std::min(A2_Q, T - t0), P = n0 + t; // keys 0 .. P
    const int ws = ref_ws(c.exa ? n0 + t0 + nq : n0 + T, c.win);                       // (EXA: per query tile, PBufs::wsrow)
    // Q as the kernel defines it: per block round-to-even of v * fp32(127 / max |v|) (exact in fp64), scale max |v| / 127
    float qv[HD];
    double qd[HD];
    for (int i = 0; i < HD; i++) qv[i] = __half2float(c.q[((size_t) t * NH + h) * HD + i]);
    float qam = 0.f;
    for (int i = 0; i < HD; i++) qam = std::max(qam, std::fabs(qv[i]));
    for (int b = 0; b < HD; b += 32) {
        float am = c.rf ? qam : 0.f;
        for (int i = b; i < b + 32; i++) am = std::max(am, std::fabs(qv[i]));
        const float inv = am > 0.f ? 127.f / am : 0.f;
        for (int i = b; i < b + 32; i++) qd[i] = c.a2 ? (double) qv[i] : std::nearbyint((double) qv[i] * inv) * ((double) am / 127.0);
    }
    double qa = 0; // sum |q|: K's fp16 subnormals (kf16), 2^-25 absolute each
    for (int i = 0; i < HD; i++) qa += std::fabs(qd[i]);
    s.resize(P + 1), sa.resize(P + 1);
    double M = -INFINITY;
    for (int p = 0; p <= P; p++) {
        const float * k = c.kr && p >= ws ? c.kr->row(g, p % c.kvrc) : c.km->row(g, p);
        double a = 0, b = 0;
        for (int i = 0; i < HD; i++) {
            const double x = qd[i] * k[i];
            a += x, b += std::fabs(x);
        }
        s[p] = a, sa[p] = b, M = std::max(M, a);
    }
    // eps: a score's fp32 error (block products, scale products, 8 FMAs, log2 e, s - m) bounds its weight's. pk_attn2: 16
    // fp32-accumulated m16n8k16 steps (<= 256 U sum |q k| for the tensor cores' truncating adds), expf's s - m, and with kf16
    // each K value rounded once to fp16 (2^-11 of |q k|, 2^-25 |q| below 2^-14)
    double l = 0, eps = 0;
    for (int p = 0; p <= P; p++) {
        if (c.rf) { // the int32 sum is exact; as_float(MAGIC + d) x scale - MAGIC x scale: at most 1.5 units of d; lg2 / ex2 / rcp: 2^-21 each
            const RefKV & k = c.kr && p >= ws ? *c.kr : *c.km;
            const double Sk = k.s[(size_t) g * k.rows + (c.kr && p >= ws ? p % c.kvrc : p)];
            eps = std::max(eps, 1.5 * qam / 127.0 * Sk + 24 * U * sa[p] + 2 * U * A8_L2E * (M - s[p]) + 0x1p-19);
        } else
        if (c.a2) eps = std::max(eps, (256 * U + (c.kf16 ? 0x1p-11 : 0.0)) * sa[p] + (c.kf16 ? 0x1p-25 * qa : 0.0) + 2 * U * (M - s[p]));
        else
        eps = std::max(eps, 24 * U * sa[p] + 2 * U * A8_L2E * (M - s[p]));
        s[p] = std::exp(s[p] - M);
        l += s[p];
    }
    double yr[HD] = {}, aw[HD] = {}, av[HD] = {}, pq[HD] = {}, tv[HD] = {}, tm = 0; // pq: P in u8 against the step's largest P S_v, less than a step off (cut, with the rest of the position before)
    for (int p = 0; p <= P; p++) {
        const float * v = c.vr && p >= ws ? c.vr->row(g, p % c.kvrc) : c.vm->row(g, p);
        const double w = s[p];
        for (int d = 0; d < HD; d++) {
            const double x = v[d];
            yr[d] += w * x, aw[d] += w * std::fabs(x), av[d] += std::fabs(x);
        }
        if (c.rf) {
            const RefKV & k = c.vr && p >= ws ? *c.vr : *c.vm;
            const double Sv = k.s[(size_t) g * k.rows + (c.vr && p >= ws ? p % c.kvrc : p)];
            tm = std::max(tm, w * Sv);
            for (int d = 0; d < HD; d++) tv[d] += std::fabs(v[d]) / Sv;
            if (p % A9R_P == A9R_P - 1 || p == P) {
                for (int d = 0; d < HD; d++) pq[d] += tm / 255 * (1.001 * tv[d] + 3.0), tv[d] = 0;
                tm = 0;
            }
        }
    }
    // relative to sum w |v|: P and V in fp16 (2^-11 each), two fp16-accumulated m16n8k16 steps per tile (2^-9 + 2^-10
    // each), the weights' score / exp2 errors (num and den), the fp32 rescale chains over the tiles and the merges;
    // absolute (/ l): fp16 subnormals of P (per position), of the accumulators (2 per tile) and of V
    const int nt = P / A2_K + 1;
    const double R = 0x1p-10 + 6 * 0x1p-10 + 2 * (eps + 0x1p-21) + (nt + 64) * 0x1p-20;
    for (int d = 0; d < HD; d++) {
        const double r = yr[d] / l, bound = R * aw[d] / l + (av[d] + 2 * nt + l) * 0x1p-24 / l + pq[d] / l;
        const double yk = y[(size_t) t * VD + h * HD + d], e = std::fabs(yk - r) / bound;
        st.n++;
        if (!std::isfinite(yk)) st.nonfinite++;
        if (!(e <= 1.0)) st.bad++;
        if (!(e <= st.worst) || st.wt < 0) st.worst = std::isfinite(e) ? e : INFINITY, st.wy = yk, st.wr = r, st.wb = bound, st.wt = t, st.wh = h, st.wd = d;
    }
}
// the reference on 3 rows of each query tile (its first, its last, one more) x every head, on every thread
RefStat ref_check(const RefIn & c, int T, int n0, const float * y) {
    std::vector<std::pair<int, int>> jobs;
    for (int t0 = 0; t0 < T; t0 += A2_Q) {
        const int nq = std::min(A2_Q, T - t0), r[3] = {t0, t0 + nq - 1, t0 + (7 * (t0 / A2_Q) + 5) % nq};
        for (int k = 0; k < 3; k++) {
            if ((k >= 1 && r[k] == r[0]) || (k == 2 && r[2] == r[1])) continue;
            for (int h = 0; h < NH; h++) jobs.push_back({r[k], h});
        }
    }
    const int nth = (int) std::max(1u, std::min(64u, std::thread::hardware_concurrency()));
    std::vector<RefStat> st(nth);
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int i = 0; i < nth; i++)
        th.emplace_back([&, i] {
            std::vector<double> s, sa;
            for (size_t j; (j = next++) < jobs.size();) ref_row(c, T, n0, jobs[j].first, jobs[j].second, y, s, sa, st[i]);
        });
    for (auto & x : th) x.join();
    RefStat r;
    for (const RefStat & x : st) r.add(x);
    return r;
}
uint64_t fnv1a(const void * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ static_cast<const uint8_t *>(p)[i]) * 1099511628211ull;
    return h;
}
constexpr uint32_t Y_FILL = 0xffffffffu; // y2's fill before each launch: a NaN no arithmetic writes (CUDA's is 0x7fffffff)
// nvidia-smi sampled in a thread until it is stopped; take() returns the means since the last take()
struct Smi {
    std::atomic<bool> stop{false};
    std::mutex mu;
    double clk = 0, mem = 0, pw = 0;
    int n = 0, capped = 0;
    std::thread th;
    Smi() {
        th = std::thread([this] {
            while (!stop) {
                FILE * f = popen("nvidia-smi --query-gpu=clocks.current.sm,clocks.current.memory,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null", "r");
                double c = 0, m = 0, w = 0;
                char r[64] = "";
                if (f) {
                    if (fscanf(f, "%lf, %lf, %lf, %63s", &c, &m, &w, r) == 4) {
                        std::lock_guard<std::mutex> l(mu);
                        clk += c, mem += m, pw += w, n++;
                        capped += (strtoull(r, nullptr, 16) & 4) != 0; // sw_power_cap
                    }
                    pclose(f);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
        });
    }
    ~Smi() {
        stop = true;
        th.join();
    }
    void reset() {
        std::lock_guard<std::mutex> l(mu);
        clk = mem = pw = 0;
        n = capped = 0;
    }
    void take(double & c, double & m, double & w, double & cap) {
        std::lock_guard<std::mutex> l(mu);
        const double d = n > 0 ? n : 1;
        c = clk / d, m = mem / d, w = pw / d, cap = 100.0 * capped / d;
    }
};
} // namespace

int main(int argc, char ** argv) {
    const bool sustain = argc >= 2 && !strcmp(argv[1], "sustain");
    if (sustain) { // sustain <fmt> <ctx> <T:n0> [secs] [rounds] [pair] -> the common parse below sees <fmt> <ctx> 0 <T:n0>
        argv++, argc--;
    }
    const double sus_secs = sustain && argc >= 5 ? atof(argv[4]) : 5.0;
    const int sus_rounds = sustain && argc >= 6 ? atoi(argv[5]) : 4;
    const std::string sus_pair = sustain && argc >= 7 ? argv[6] : "01";
    char sus_cfg[64] = "";
    char * sus_argv[5];
    if (sustain) {
        if (argc < 4) {
            fprintf(stderr, "usage: attn_bench sustain <fmt> <ctx> <T:n0> [secs] [rounds] [pair]\n");
            return 1;
        }
        snprintf(sus_cfg, sizeof sus_cfg, "%s", argv[3]);
        static char zero[] = "0";
        sus_argv[0] = argv[0], sus_argv[1] = argv[1], sus_argv[2] = argv[2], sus_argv[3] = zero, sus_argv[4] = sus_cfg;
        argv = sus_argv, argc = 5;
    }
    if (argc < 5) {
        fprintf(stderr, "usage: attn_bench <q8|Vl|D|F|any<k><v>|f16> <ctx> <reps> <T:n0> ...\n");
        return 1;
    }
    const std::string fs = argv[1];
    Form f = F_Q8;
    int kb = 8, vb = 8, win = 0;
    if (fs == "D") f = F_D, kb = 6, vb = 5, win = 2048;
    else if (fs == "F") f = F_F, kb = 5, vb = 5, win = 2048;
    else if (fs == "Vl") f = F_ANY, kb = 8, vb = 5, win = 0;
    else if (fs.rfind("any", 0) == 0 && fs.size() == 5) f = F_ANY, kb = fs[3] - '0', vb = fs[4] - '0', win = 2048;
    else if (fs == "f16") kb = 16, vb = 16, win = 0;
    else if (fs == "RF") f = F_RF, kb = 5, vb = 5, win = 2048;
    else if (fs == "RD") f = F_RD, kb = 6, vb = 5, win = 2048;
    else if (fs == "R8") f = F_R8;
    else if (fs != "q8") { fprintf(stderr, "bad format %s\n", fs.c_str()); return 1; }
    const bool rf = f >= F_RF;
    const int ctx = atoi(argv[2]), reps = atoi(argv[3]);
    const bool klow = kb != 8;
    const int exa_mode = getenv("EXA") ? atoi(getenv("EXA")) : 0;
    const bool exa = exa_mode > 0;
    const bool f16 = kb == 16, a2 = f16 || (getenv("A2") && atoi(getenv("A2")) != 0); // pk_attn2<!f16>
    if (a2 && exa) { fprintf(stderr, "A2 / f16: pk_attn2 has no EXA form\n"); return 1; }
    const float qscale = getenv("QSCALE") ? (float) atof(getenv("QSCALE")) : 1.f;
    const bool special = getenv("SPECIAL") && atoi(getenv("SPECIAL")) != 0;
    const int warm_ms = getenv("WARM_MS") ? atoi(getenv("WARM_MS")) : 4000;
    const int ncu_n = getenv("NCU_N") ? atoi(getenv("NCU_N")) : 0;
    const std::string vsel = getenv("AB_VARS") ? getenv("AB_VARS") : "01";
    const int between = getenv("BETWEEN") ? atoi(getenv("BETWEEN")) : 0;
    int nfail = 0;
    int maxT = 0, maxL = 0;
    std::vector<std::pair<int, int>> cfg;
    for (int ai = 4; ai < argc; ai++) {
        int T, n0;
        if (sscanf(argv[ai], "%d:%d", &T, &n0) != 2 || T < 1 || n0 < 0 || n0 + T > ctx) { fprintf(stderr, "bad config %s\n", argv[ai]); return 1; }
        cfg.push_back({T, n0});
        maxT = std::max(maxT, T);
        maxL = std::max(maxL, n0 + T);
    }
    const int ref_env = getenv("REF") ? atoi(getenv("REF")) : -1;
    const bool f64 = !special && !sustain && ncu_n <= 0 && (ref_env > 0 || (ref_env < 0 && maxL <= 32768));
    ATTR_ALL(pk_attn9);
    ATTR1(pk_attn9, false, false, 0, 8);
    ATTR1(pk_attn9, false, true, 0, 8);
#define ATTRR(KB, VB, X) CK(cudaFuncSetAttribute(pk_attn9r<KB, VB, X>, cudaFuncAttributeMaxDynamicSharedMemorySize, A9R_SMEM))
    ATTRR(5, 5, false); ATTRR(5, 5, true); ATTRR(6, 5, false); ATTRR(6, 5, true); ATTRR(8, 8, false); ATTRR(8, 8, true);
    CK(cudaFuncSetAttribute(pk_attn2<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, A2_SMEM));
    CK(cudaFuncSetAttribute(pk_attn2<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, A2_SMEM));
    int nsm = 0, occ = 0;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    if (a2) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, pk_attn2<true>, A2_NT, A2_SMEM)); // (the engine's a2_slots)
    else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, pk_attn9<false>, A2_NT, A8_SMEM));
    const int slots = nsm * occ;
    printf("fmt %s (K %d V %d win %d) ctx %d SMs %d CTAs/SM %d smem %d exa %d qscale %g special %d a2 %d fp64 reference %s\n", fs.c_str(), kb,
           vb, win, ctx, nsm, occ, a2 ? A2_SMEM : A8_SMEM, exa_mode, qscale, special, a2, f64 ? "on" : "off");
    fflush(stdout);

    std::mt19937 rng(getenv("SEED") ? atoi(getenv("SEED")) : 1234);
    Bufs b;
    memset(static_cast<void *>(&b), 0, sizeof b);
    b.kvq8 = f16 ? 0 : 1; // (f16: kc / vc hold the fp16 rows)
    b.ctx = b.kvn = ctx;
    Side sk = make_side(rng, kb, ctx, rf ? 0 : -1), sv = make_side(rng, vb, ctx, rf ? 1 : -1), srk, srv; // main buffers, q8 rings (MK_KV_WIN)
    b.kvp[0][0] = sk.q, b.kvs[0][0] = sk.s, b.kvb[0][0] = kb;
    b.kvp[1][0] = sv.q, b.kvs[1][0] = sv.s, b.kvb[1][0] = vb;
    b.kc = sk.q, b.vc = sv.q, b.ksc = sk.s, b.vsc = sv.s;
    if (win) {
        const int Wb = (win + ATT_BUCKET - 1) / ATT_BUCKET;
        b.kvwin = win;
        b.kvrc = (Wb + 1) * ATT_BUCKET + ATP;
        if (kb != 8) {
            srk = make_side(rng, 8, b.kvrc, rf ? 0 : -1);
            b.kvrp[0][0] = srk.q, b.kvrs[0][0] = srk.s;
        }
        if (vb != 8) {
            srv = make_side(rng, 8, b.kvrc, rf ? 1 : -1);
            b.kvrp[1][0] = srv.q, b.kvrs[1][0] = srv.s;
        }
    }
    if (rf && vsel.find('2') != std::string::npos) { // variant 2: pk_attn9 as the engine runs it on the same bits in the other format (slot 1)
        for (int w = 0; w < 2; w++) {
            const Side m = make_side(rng, w ? vb : kb, ctx);
            b.kvp[w][1] = m.q, b.kvs[w][1] = m.s, b.kvb[w][1] = w ? vb : kb;
            if (win) {
                const Side r = make_side(rng, 8, b.kvrc);
                b.kvrp[w][1] = r.q, b.kvrs[w][1] = r.s;
            }
        }
    }
    RefKV rkm, rvm, rkr, rvr;
    if (f64) {
        rkm = decode_side(sk, maxL), rvm = decode_side(sv, maxL);
        if (srk.q) rkr = decode_side(srk, b.kvrc);
        if (srv.q) rvr = decode_side(srv, b.kvrc);
    }
    for (Side * s : {&sk, &sv, &srk, &srv}) s->hq = {}, s->hs = {};
    if (special) { // non-finite K scales in a few rows of main buffer (all tiles' rows repeat, so they are spread everywhere)
        std::vector<__half> s(ctx * NKV * (HD / 32));
        CK(cudaMemcpy(s.data(), sk.s, s.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t r = 0; r < s.size(); r += 104729) s[r] = __float2half(r % 3 == 0 ? INFINITY : r % 3 == 1 ? NAN : 0.f);
        CK(cudaMemcpy(sk.s, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    }
    __half * qh;
    float * y2; // maxT rows + A2_Q guard rows
    std::vector<__half> hq((size_t) maxT * NH * HD);
    {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & x : hq) x = __float2half(nd(rng) * 3.f / 16.f * qscale);
        if (special) {
            for (size_t i = 0; i + HD < hq.size(); i += 523 * HD + 17) hq[i] = __float2half(i % 2 ? INFINITY : NAN);
            for (size_t r = 0; r + 1 < (size_t) maxT * NH; r += 97) memset(&hq[r * HD], 0, HD * 2);
        }
        CK(cudaMalloc(&qh, hq.size() * 2));
        CK(cudaMemcpy(qh, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&y2, (size_t) (maxT + A2_Q) * VD * 4));
    }
    const RefIn rin{&rkm, &rvm, srk.q ? &rkr : nullptr, srv.q ? &rvr : nullptr, b.kvrc, win, hq.data(), exa, rf, a2, a2 && !f16};
    const size_t part_floats = (size_t) std::max(maxT * 17408, 64 * 64 * A2_PART);
    float * part, * part2 = nullptr; // part2: EXA=3's second partial buffer
    CK(cudaMalloc(&part, part_floats * 4));
    if (exa_mode == 3) CK(cudaMalloc(&part2, part_floats * 4));
    PBufs p;
    memset(static_cast<void *>(&p), 0, sizeof p);
    p.qh = qh, p.y2 = y2, p.cap = maxT, p.wsrow = exa ? 1 : 0;
    const int view0 = 0;
    CK(cudaMemcpyToSymbol(cBs, &b, sizeof b));
    CK(cudaMemcpyToSymbol(cView, &view0, sizeof view0));
    CK(cudaMemcpyToSymbol(cP, &p, sizeof p));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto run = [&](int v, const Plan & pl) {
        if (rf && v == 2) {
            g_slot = 1;
            launch1<1>(f == F_RF ? F_F : f == F_RD ? F_D : F_Q8, klow, exa, pl);
            g_slot = 0;
        } else if (rf) {
            launch_row(f, exa, pl);
        } else if (v != 0 && v != 1) {
            fprintf(stderr, "variant v%d: 0 or 1\n", v);
            exit(1);
        }
        if (rf) {
        } else if (a2) { // (either variant: the one kernel)
            if (f16) pk_attn2<false><<<pl.grid, A2_NT, A2_SMEM>>>(pl.T, pl.n0, 0, pl.nfull, pl.S, pl.part, pl.r0);
            else pk_attn2<true><<<pl.grid, A2_NT, A2_SMEM>>>(pl.T, pl.n0, 0, pl.nfull, pl.S, pl.part, pl.r0);
        } else if (v == 0) launch1<0>(f, klow, exa, pl);
        else launch1<1>(f, klow, exa, pl);
        const int N = (pl.T + A2_Q - 1) / A2_Q * NKV;
        if (N > pl.nfull) {
            if (exa) pk_attn9_combx<<<N - pl.nfull, 256>>>(pl.T, pl.n0, pl.nfull, pl.S, pl.segt, pl.exh, pl.r0, pl.part, pl.part2, pl.exa);
            else pk_attn2_comb<<<dim3(N - pl.nfull, 6 * A2_Q / 8), 256>>>(pl.T, pl.nfull, pl.S, pl.part); // (as the engine)
        }
    };
    // the launch plan of T rows at positions n0 .. (rows r0 .. of qh / y2); mode 0: a2_plan's split, 1: EXA unsplit, 2: EXA split,
    // 3: EXA split with the first half of the split items' slots in part, the others in part2
    auto make_plan = [&](int T, int n0, int r0, int mode) {
        const int N = (T + A2_Q - 1) / A2_Q * NKV;
        Plan pl{};
        pl.T = T, pl.n0 = n0, pl.r0 = r0, pl.part = part, pl.part2 = nullptr, pl.segt = 0, pl.exh = 0, pl.exa = 0;
        int nfull = N, S = 1;
        if (mode) {
            pl.segt = 4096 / A2_K;
            if (mode == 2 || mode == 3) {
                const int rem = N % slots > 0 ? N % slots : std::min(N, slots), ntm = (n0 + T - 1) / A2_K + 1, mx = (ntm + pl.segt - 1) / pl.segt;
                // ex_plan's plan space: EXA_H head segments (1 .. mx - 1; default mx / 2), EXA_NS=1 rem + slots split items
                // (default rem), EXA=3: EXA_NA of them in part (default half), the others in part2
                const int ns = getenv("EXA_NS") && atoi(getenv("EXA_NS")) == 1 ? std::min(N, rem + slots) : rem;
                const int h = getenv("EXA_H") ? std::max(1, std::min(mx - 1, atoi(getenv("EXA_H")))) : std::max(1, mx / 2);
                const int na = mode == 3 ? (getenv("EXA_NA") ? std::max(0, std::min(ns, atoi(getenv("EXA_NA")))) : ns / 2) : ns;
                S = 1 + mx - h, nfull = N - ns;
                if (mx < 2 || (size_t) ns * S * A2_PART > part_floats) S = 1, nfull = N; // no split
                else pl.exh = h, pl.exa = na, pl.part2 = mode == 3 ? part2 : nullptr;
            }
        } else {
            a2_plan(T, n0, slots, part_floats, nfull, S);
        }
        pl.nfull = nfull, pl.S = S;
        pl.grid = dim3(nfull + (N - nfull) * S);
        return pl;
    };
    // y2 <- the fill, `between` launches of v0, then variant v's output of plan pl; o <- rows 0 .. T + A2_Q - 1
    auto run_out = [&](int v, const Plan & pl, int T, std::vector<float> & o) {
        o.resize((size_t) (T + A2_Q) * VD);
        for (int bb = 0; bb < between; bb++) run(0, pl);
        CK(cudaMemset(y2, 0xff, o.size() * 4));
        run(v, pl);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        CK(cudaMemcpy(o.data(), y2, o.size() * 4, cudaMemcpyDeviceToHost));
    };
    // rows 0 .. T - 1 of o: elements left at the fill, NaN ones; the guard rows T .. T + A2_Q - 1: elements not at the fill
    auto out_check = [&](const std::vector<float> & o, int T, const char * what) {
        size_t unw = 0, nnan = 0, over = 0;
        for (size_t i = 0; i < o.size(); i++) {
            uint32_t u;
            memcpy(&u, &o[i], 4);
            if (i >= (size_t) T * VD) over += u != Y_FILL;
            else if (u == Y_FILL) unw++;
            else nnan += std::isnan(o[i]);
        }
        const bool bad = unw || over || (nnan && !special);
        if (bad || nnan)
            printf("  %s: unwritten %zu / %zu, NaN %zu, written past the chunk %zu%s\n", what, unw, (size_t) T * VD, nnan, over, bad ? "  <<< FAIL" : "");
        return bad;
    };
    for (auto [T, n0] : cfg) {
        const int N = (T + A2_Q - 1) / A2_Q * NKV;
        const Plan pl = make_plan(T, n0, 0, exa_mode);
        printf("T %d n0 %d: items %d, grid %d nfull %d S %d\n", T, n0, N, pl.grid.x, pl.nfull, pl.S);
        fflush(stdout);
        if (sustain) {
            Smi smi;
            double tot[2] = {0, 0}, mhz[2] = {0, 0}, wat[2] = {0, 0}, cp[2] = {0, 0};
            long cnt[2] = {0, 0};
            auto seg = [&](int v, int w) {
                for (int phase = 0; phase < 2; phase++) { // the first third of a segment: the power loop settles
                    const auto ts = std::chrono::steady_clock::now();
                    const double dur = phase ? sus_secs : sus_secs / 3;
                    long n = 0;
                    smi.reset();
                    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count() < dur) {
                        run(v, pl);
                        n++;
                        if (n % 4 == 0) CK(cudaDeviceSynchronize());
                    }
                    CK(cudaDeviceSynchronize());
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                    if (phase) {
                        double c, m, pw, cap;
                        smi.take(c, m, pw, cap);
                        tot[w] += el, cnt[w] += n, mhz[w] += c, wat[w] += pw, cp[w] += cap;
                        printf("  slot %d v%d: %7.3f ms/launch  %6.2f launches/s  SM %5.0f MHz  mem %5.0f MHz  %5.0f W  power cap %3.0f%%\n", w, v, 1e3 * el / n, n / el, c, m, pw, cap);
                        fflush(stdout);
                    }
                }
            };
            for (int rr = 0; rr < sus_rounds; rr++) {
                seg(sus_pair[0] - '0', 0);
                seg(sus_pair[1] - '0', 1);
            }
            printf("SUSTAINED %s T %d n0 %d pair %s: slot 0 %.3f ms (%.0f MHz, %.0f W, cap %.0f%%), slot 1 %.3f ms (%.0f MHz, %.0f W, cap %.0f%%): %+.2f%% time\n", fs.c_str(), T, n0, sus_pair.c_str(),
                   1e3 * tot[0] / cnt[0], mhz[0] / sus_rounds, wat[0] / sus_rounds, cp[0] / sus_rounds, 1e3 * tot[1] / cnt[1], mhz[1] / sus_rounds, wat[1] / sus_rounds, cp[1] / sus_rounds,
                   100.0 * ((tot[1] / cnt[1]) / (tot[0] / cnt[0]) - 1.0));
            fflush(stdout);
            continue;
        }
        const size_t ny = (size_t) T * VD;
        std::vector<float> ref, out;
        std::vector<int> vs;
        for (char c : vsel) vs.push_back(c - '0');
        const bool other = rf && vsel.find('2') != std::string::npos; // (two caches: timings only)
        if (ncu_n > 0) { // profiler run: N launches of the one variant
            for (int i = 0; i < ncu_n; i++) {
                run(vs[0], pl);
                CK(cudaDeviceSynchronize());
            }
            continue;
        }
        bool have_ref = false;
        const int oreps = getenv("OUT_REPS") ? atoi(getenv("OUT_REPS")) : 1; // (> 1: a race would show as an occasional difference)
        for (int orep = 0; orep < (other ? 0 : oreps); orep++)
        for (int v : vs) { // outputs (non-final launches may start at cold clocks: not timed)
            if (orep > 0 && v == vs[0]) continue;
            char what[16];
            snprintf(what, sizeof what, "v%d", v);
            if (!have_ref) {
                run_out(v, pl, T, ref);
                have_ref = true;
                nfail += out_check(ref, T, what);
                size_t nnan = 0;
                double am = 0;
                for (size_t i = 0; i < ny; i++) nnan += std::isnan(ref[i]), am = std::max(am, (double) std::fabs(ref[i]));
                printf("  ref v%d: NaN %zu max|y| %.3g\n", v, nnan, am);
            } else {
                run_out(v, pl, T, out);
                nfail += out_check(out, T, what);
                size_t nbits = 0, first = (size_t) -1, nnan = 0;
                double md = 0;
                for (size_t i = 0; i < ny; i++) {
                    if (memcmp(&out[i], &ref[i], 4)) {
                        if (!nbits) first = i;
                        nbits++;
                        md = std::max(md, (double) std::fabs(out[i] - ref[i]));
                    }
                    nnan += std::isnan(out[i]);
                }
                printf("  v%d vs ref: differing %zu / %zu (first %zd, max|d| %.3g), NaN %zu%s\n", v, nbits, ny, (ssize_t) first, md, nnan, nbits ? "  <<< NOT EXACT" : "");
                nfail += nbits != 0;
                if (nbits && getenv("DIFF_HIST")) { // where: per output head, per row of a query tile, per dim / 8
                    size_t hh[NH] = {}, hr[A2_Q] = {}, hd[HD / 8] = {};
                    for (size_t i = 0; i < ny; i++)
                        if (memcmp(&out[i], &ref[i], 4)) hh[(i % VD) / HD]++, hr[(i / VD) % A2_Q]++, hd[(i % HD) / 8]++;
                    printf("  head:");
                    for (int k = 0; k < NH; k++) printf(" %zu", hh[k]);
                    printf("\n  row:");
                    for (int k = 0; k < A2_Q; k++) printf(" %zu", hr[k]);
                    printf("\n  dim/8:");
                    for (int k = 0; k < HD / 8; k++) printf(" %zu", hd[k]);
                    printf("\n");
                }
            }
            fflush(stdout);
        }
        if (!other) printf("HASH %s%s exa %d T %d n0 %d v%d: %016llx\n", a2 ? "a2:" : "", fs.c_str(), exa_mode, T, n0, vs[0],
               (unsigned long long) fnv1a(ref.data(), ny * 4));
        if (f64 && !other) {
            const auto t1 = std::chrono::steady_clock::now();
            const RefStat r = ref_check(rin, T, n0, ref.data());
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            printf("  fp64 reference: %zu of %zu elements outside the bound, %zu not finite; largest |d| / bound %.3g (t %d h %d d %d: %.6g vs %.6g, "
                   "bound %.3g) [%.1f s]%s\n", r.bad, r.n, r.nonfinite, r.worst, r.wt, r.wh, r.wd, r.wy, r.wr, r.wb, sec, r.bad ? "  <<< FAIL" : "");
            nfail += r.bad != 0 || r.n == 0;
        }
        if (exa && !other) { // rows as a function of their position: the other split form, and the chunk in pieces, give the same bits
            const int ve = std::find(vs.begin(), vs.end(), 1) != vs.end() ? 1 : vs[0]; // (the engine's instance)
            std::vector<float> base, alt;
            run_out(ve, pl, T, base);
            auto same = [&](const char * what) {
                size_t nd = 0;
                for (size_t i = 0; i < ny; i++) nd += memcmp(&alt[i], &base[i], 4) != 0;
                printf("  EXA v%d %s: differing %zu / %zu%s\n", ve, what, nd, ny, nd ? "  <<< NOT EXACT" : "");
                nfail += nd != 0;
            };
            const Plan po = make_plan(T, n0, 0, exa_mode == 1 ? 2 : 1);
            if (po.S != pl.S || po.nfull != pl.nfull) {
                run_out(ve, po, T, alt);
                nfail += out_check(alt, T, "EXA other split");
                same(exa_mode == 1 ? "split vs unsplit" : "unsplit vs split");
            } else {
                printf("  EXA: one segment per item, no split form to compare\n");
            }
            // pieces cut on the chunk's 16-row tile grid: at the first multiple of ATT_BUCKET (pf_run's cut) and mid-chunk
            std::vector<int> cuts{n0, n0 + T};
            const int cb = (n0 / ATT_BUCKET + 1) * ATT_BUCKET, cm = n0 + T / 2 / A2_Q * A2_Q;
            for (int c : {cb, cm})
                if (c > n0 && c < n0 + T && (c - n0) % A2_Q == 0 && std::find(cuts.begin(), cuts.end(), c) == cuts.end()) cuts.push_back(c);
            std::sort(cuts.begin(), cuts.end());
            if (cuts.size() > 2) {
                alt.resize((size_t) (T + A2_Q) * VD);
                CK(cudaMemset(y2, 0xff, alt.size() * 4));
                std::string desc = "pieces";
                for (size_t k = 0; k + 1 < cuts.size(); k++) {
                    run(ve, make_plan(cuts[k + 1] - cuts[k], cuts[k], cuts[k] - n0, exa_mode));
                    desc += " " + std::to_string(cuts[k]) + ".." + std::to_string(cuts[k + 1] - 1);
                }
                CK(cudaDeviceSynchronize());
                CK(cudaGetLastError());
                CK(cudaMemcpy(alt.data(), y2, alt.size() * 4, cudaMemcpyDeviceToHost));
                nfail += out_check(alt, T, "EXA pieces");
                same(desc.c_str());
            } else {
                printf("  EXA: no cut on the 16-row grid inside the chunk\n");
            }
            fflush(stdout);
        }
        if (reps <= 0) continue;
        const auto t00 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t00).count() < warm_ms) { // clocks
            run(vs[0], pl);
            CK(cudaDeviceSynchronize());
        }
        std::vector<std::vector<float>> ms(vs.size());
        for (int r = 0; r < reps; r++)
            for (size_t i = 0; i < vs.size(); i++) {
                CK(cudaEventRecord(e0));
                run(vs[i], pl);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float t;
                CK(cudaEventElapsedTime(&t, e0, e1));
                ms[i].push_back(t);
            }
        double b0 = 0;
        for (size_t i = 0; i < vs.size(); i++) {
            std::sort(ms[i].begin(), ms[i].end());
            const double mn = ms[i][0], md = ms[i][ms[i].size() / 2];
            if (i == 0) b0 = md;
            printf("  v%d: min %9.3f med %9.3f ms  (%.2f us/position, %+.2f%%)\n", vs[i], mn, md, md * 1e3 / (n0 + T / 2), 100 * (md / b0 - 1));
        }
        fflush(stdout);
    }
    printf(nfail ? "FAILED: %d checks\n" : "DONE\n", nfail);
    return nfail ? 1 : 0;
}
