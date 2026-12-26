// Decode attention on the row format (kvrow.cuh, attn_row.cuh): checked against fp64 attention on the rows it stored, its rows
// against one-row launches bit for bit, and timed against the kernels of the other low-bit formats (cut out of qwen38_mk.cu by
// bench/kvattn_gen.py) on random data, with the engine's launch shape (82 blocks x 512 threads).
//   python3 bench/kvattn_gen.py . WORK <gen>/kvattn_new.inc; python3 bench/kvattn_gen.py . <WORK or a revision> <gen>/kvattn_old.inc
//   nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas=-dlcm=cg,-v -I. -Ibench/stub -I<gen> bench/kvrow_bench.cu -o bench/kvrow_bench
//   ./kvrow_bench check                                   fp64 and T-invariance, exit 1 on a failure
//   ./kvrow_bench time <F|D|q8> <n> <T> <rounds> <reps>   interleaved old / new, ms per call (q8: the q8_0 kernels against row-format
//                                                         rows at 8 bits)
//   ./kvrow_bench stress <F|D|q8> <n> <T> <runs>          the new kernel again and again: any difference is a race
// ptxas schedules the same function differently in the engine: judge a gain there.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define MK_SHARED_NS // (anonymous)
#include "mk_shared.cuh"

namespace {
__constant__ Bufs cBs[NVIEW];
__constant__ int cView;
__constant__ LayerW cL;
#define MK_ATT_PF_CTX (2 * ATT_BUCKET)
__shared__ int s_view;
#define cB cBs[s_view]
#define MK_VIEW_INIT()                          \
    do {                                        \
        if (threadIdx.x == 0) s_view = cView;   \
        __syncthreads();                        \
    } while (0)
extern __shared__ __align__(16) uint8_t smem[];
__shared__ int s_args[4]; // the call's scalars through shared memory, as in the engine: ptxas must not see them as uniform

__constant__ ModelW cW;
#ifndef KVB_NOOLD
namespace kold { // the other low-bit formats' kernels, of the tree the first cut was made from
__device__ __forceinline__ void attn_idle_pf(const Mat &, int, int) {}
template <int T> __device__ __forceinline__ void attn_combine(int, int, int, int = 0) {}
__device__ __forceinline__ float wsum(float v);
__device__ __forceinline__ float wmax(float v);
#include "kvrow.cuh"
#include "kvattn_old.inc"
} // namespace kold
#endif
namespace knew {
__device__ __forceinline__ void attn_idle_pf(const Mat &, int, int) {}
template <int T> __device__ __forceinline__ void attn_combine(int, int, int, int = 0) {}
__device__ __forceinline__ float wsum(float v);
__device__ __forceinline__ float wmax(float v);
#include "kvrow.cuh"
#include "kvattn_new.inc" // (the prologue's helpers and kv_store)
#include "attn_row.cuh"
} // namespace knew

#ifndef KVB_TS
#define KVB_TS X(1) X(2) X(3) X(4) X(5) X(8)
#endif
__global__ void __launch_bounds__(NT, 1) k_new(int T, int slot_, int n_, int b0_, int reps) {
    MK_VIEW_INIT();
    const LayerW W = cL;
    if (threadIdx.x == 0) { s_args[0] = slot_; s_args[1] = n_; s_args[2] = b0_; }
    __syncthreads();
    for (int rep = 0; rep < reps; rep++) {
        const int slot = s_args[0], n = s_args[1], b0 = s_args[2];
#define X(t) if (T == t) cB.kvb[0][slot] == 8 ? knew::attn_core_row<t, true>(W, slot, n, b0) : knew::attn_core_row<t, false>(W, slot, n, b0);
        KVB_TS
#undef X
        __syncthreads();
    }
}
#ifndef KVB_NOOLD
__global__ void __launch_bounds__(NT, 1) k_old(int q8, int T, int slot_, int n_, int b0_, int reps) {
    MK_VIEW_INIT();
    const LayerW W = cL;
    if (threadIdx.x == 0) { s_args[0] = slot_; s_args[1] = n_; s_args[2] = b0_; }
    __syncthreads();
    for (int rep = 0; rep < reps; rep++) {
        const int slot = s_args[0], n = s_args[1], b0 = s_args[2];
        if (q8) {
            if (T == 1) kold::attn_core_q8<1>(W, slot, n, b0);
            else if (T == 5) kold::attn_core_q8<5>(W, slot, n, b0);
            else if (T == 8) kold::attn_core_w48q<8>(W, slot, n, -1, b0);
        } else {
            if (T == 1) kold::attn_core_q8m<1>(W, slot, n, b0);
            else if (T == 3) kold::attn_core_q8m<3>(W, slot, n, b0);
            else if (T == 5) kold::attn_core_q8m<5>(W, slot, n, b0);
            else if (T == 8) kold::attn_core_w48m<8>(W, slot, n, b0);
        }
        __syncthreads();
    }
}
#endif
// about N(0, 1), a function of (side, head, position, value) alone; every row's own size (0.5 .. 2)
__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x ^= x >> 30, x *= 0xbf58476d1ce4e5b9ull, x ^= x >> 27, x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
__global__ void k_fill(int w, int rows, float scale) { // one row per warp: the main rows and, for the newest ones, the ring's
    MK_VIEW_INIT();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x / 32;
    for (int i = blockIdx.x * nw + warp; i < NKV * rows; i += gridDim.x * nw) {
        const int g = i / rows, p = i % rows;
        const float size = scale * exp2f((float) (mix64(((unsigned long long) i * 2 + w) * 0x9e3779b97f4a7c15ull) & 1023) / 512.f - 1.f);
        float v[8];
        for (int k = 0; k < 8; k++) {
            const unsigned long long x = mix64((((unsigned long long) i * 2 + w) * 256 + lane * 8 + k + 1) * 0x9e3779b97f4a7c15ull);
            const float u = ((float) (unsigned) (x & 0xffffff) + 0.5f) / 16777216.f, t = (float) (unsigned) ((x >> 24) & 0xffffff) / 16777216.f;
            v[k] = size * sqrtf(-2.f * logf(u)) * cosf(6.2831853f * t);
        }
        const bool ring = cB.kvrp[w][0] && p >= rows - cB.kvrc;
        const size_t rr = ring ? (size_t) g * cB.kvrc + p % cB.kvrc : 0;
        knew::kvr_store(w, cB.kvp[w][0] + (size_t) i * (HD * cB.kvb[w][0] / 8), cB.kvs[w][0] + (size_t) i * (HD / 32), ring ? cB.kvrp[w][0] + rr * HD : nullptr, cB.kvrs[w][0] + rr * (HD / 32), v,
                  cB.kvb[w][0]);
    }
}
} // namespace

namespace {
constexpr int NB = 82; // the engine's blocks: 82 SMs
int g_ctx, g_rows;
Bufs hb;
LayerW hL;
int8_t *g_q[2], *g_rq[2];
__half *g_s[2], *g_rs[2];
std::vector<float> h_q, h_qn, h_rope;

template <class X>
X * dalloc(size_t n) {
    X * p;
    CK(cudaMalloc(&p, n * sizeof(X)));
    return p;
}
std::vector<float> floats(size_t n, uint64_t seed) {
    std::vector<float> t(n);
    uint64_t s = seed * 0xA0761D6478BD642Full + 777ull;
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        const double u = ((s & 0xffffff) + 0.5) / (double) (1 << 24), v = (((s >> 24) & 0xffffff) + 0.5) / (double) (1 << 24);
        t[i] = (float) (sqrt(-2 * log(u)) * cos(6.283185307 * v));
    }
    return t;
}
float * up(const std::vector<float> & v) {
    float * d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

struct Fmt {
    int kb, vb, win;
    const char * name;
};
const Fmt PF{5, 5, 2048, "F"}, PD{6, 5, 2048, "D"}, P8{8, 8, 0, "q8"};
Fmt fmt_of(const char * p) { return !strcmp(p, "F") ? PF : !strcmp(p, "D") ? PD : P8; }

void set_fmt(const Fmt & f, float kscale) {
    const int wb = (f.win + ATT_BUCKET - 1) / ATT_BUCKET;
    hb.kvwin = f.win;
    hb.kvrc = f.win ? (wb + 1) * ATT_BUCKET + ATP : 0;
    for (int s = 0; s < N_ATT_SLOTS; s++) {
        hb.kvb[0][s] = f.kb, hb.kvb[1][s] = f.vb;
        hb.kvr[s] = hb.kvrv[s] = f.kb != 8; // (q8: the old kernels' rows are plain)
        hb.kvrow[s] = 1;
        for (int w = 0; w < 2; w++) {
            hb.kvp[w][s] = g_q[w], hb.kvs[w][s] = g_s[w];
            const bool r = f.win && (w ? f.vb : f.kb) != 8;
            hb.kvrp[w][s] = r ? g_rq[w] : nullptr, hb.kvrs[w][s] = r ? g_rs[w] : nullptr;
        }
    }
    CK(cudaMemcpyToSymbol(cBs, &hb, sizeof hb));
    k_fill<<<NB, 256>>>(0, g_rows, kscale);
    k_fill<<<NB, 256>>>(1, g_rows, 1.f);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
}
void setup(int positions) {
    g_rows = kv_rows(positions);
    g_ctx = g_rows;
    memset(&hb, 0, sizeof hb);
    const size_t rows = (size_t) NKV * g_ctx, rr = (size_t) NKV * (6 * ATT_BUCKET + ATP);
    for (int w = 0; w < 2; w++) {
        g_q[w] = dalloc<int8_t>(rows * HD), g_s[w] = dalloc<__half>(rows * (HD / 32));
        g_rq[w] = dalloc<int8_t>(rr * HD), g_rs[w] = dalloc<__half>(rr * (HD / 32));
    }
    hb.ctx = hb.kvn = g_ctx;
    hb.kvq8 = 1;
    h_q = floats((size_t) MAXD * QG + 64, 9);
    hb.qbuf = up(h_q);
    hb.kbuf = up(floats((size_t) MAXD * KVD + 64, 10));
    hb.vbuf = up(floats((size_t) MAXD * KVD + 64, 11));
    hb.apart = dalloc<float>((size_t) NKV * MAX_CH * AR * 256);
    hb.aml = dalloc<float2>((size_t) NKV * MAX_CH * AR);
    h_rope.resize((size_t) g_ctx * 64);
    for (size_t i = 0; i < (size_t) g_ctx * 32; i++) {
        const double a = (double) (i / 32) * pow(1e7, -2.0 * (double) (i % 32) / 64.0);
        h_rope[2 * i] = (float) cos(a), h_rope[2 * i + 1] = (float) sin(a);
    }
    hb.rope = reinterpret_cast<float2 *>(up(h_rope));
    memset(&hL, 0, sizeof hL);
    h_qn.resize(HD);
    std::vector<float> kn(HD);
    for (int i = 0; i < HD; i++) h_qn[i] = 0.5f + (float) ((i * 2654435761u) >> 24) / 256.0f, kn[i] = 0.5f + (float) ((i * 40503u + 7) & 255) / 256.0f;
    hL.qn = up(h_qn);
    hL.kn = up(kn);
    CK(cudaMemcpyToSymbol(cL, &hL, sizeof hL));
    int v0 = 0;
    CK(cudaMemcpyToSymbol(cView, &v0, sizeof v0));
    CK(cudaFuncSetAttribute(k_new, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
#ifndef KVB_NOOLD
    CK(cudaFuncSetAttribute(k_old, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
#endif
}
void launch(bool nw, bool q8, int T, int slot, int n, int b0, int reps) {
    int a0 = q8, a1 = T, a2 = slot, a3 = n, a4 = b0, a5 = reps;
    void * args[] = {&a0, &a1, &a2, &a3, &a4, &a5};
    if (nw) CK(cudaLaunchCooperativeKernel((void *) k_new, dim3(NB), dim3(NT), args + 1, SM_TOTAL, 0));
#ifndef KVB_NOOLD
    else CK(cudaLaunchCooperativeKernel((void *) k_old, dim3(NB), dim3(NT), args, SM_TOTAL, 0));
#endif
    CK(cudaDeviceSynchronize());
}
void dims(int L, int & nch, int & cs) { // attn_dims
    cs = ATP * std::max(1, (L + ATT_BUCKET - 1) / ATT_BUCKET);
    nch = std::max(1, (L + cs - 1) / cs);
}
struct Out {
    std::vector<float> ap;
    std::vector<float2> ml;
};
void run(int T, int slot, int n, int b0, Out & o) {
    const size_t it = NKV * MAX_CH;
    CK(cudaMemset(hb.apart, 0xA5, it * AR * 256 * 4));
    CK(cudaMemset(hb.aml, 0xA5, it * AR * 8));
    launch(true, false, T, slot, n, b0, 1);
    o.ap.resize(it * AR * 256), o.ml.resize(it * AR);
    CK(cudaMemcpy(o.ap.data(), hb.apart, o.ap.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.ml.data(), hb.aml, o.ml.size() * 8, cudaMemcpyDeviceToHost));
}

float h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? ldexpf((float) (1024 + m), e - 25) : ldexpf((float) m, -24);
    return h >> 15 ? -v : v;
}
// a stored row's values, read from the layout's description alone
void row_vals(int w, int bits, const uint8_t * q, const uint8_t * m, double * v) {
    uint32_t mw[4];
    memcpy(mw, m, 16);
    const double S = h2f((uint16_t) ((mw[0] >> 24) | ((mw[1] >> 24) << 8)));
    for (int i = 0; i < 256; i++) {
        if (bits == 8) {
            v[i] = S * (w ? (int) (int8_t) q[i] : (int) q[i] - 128);
            continue;
        }
        const int c = i / 8, k = i % 8, hb_ = bits - 4, g = 2 * c + k / 4, pw = 8 / hb_;
        uint32_t pl;
        memcpy(&pl, q + 128 + 4 * (g / pw), 4);
        const int lo = (q[4 * c + k % 4] >> (k < 4 ? 0 : 4)) & 15, hi = (pl >> (8 * (k % 4) + hb_ * (g % pw))) & ((1 << hb_) - 1);
        const int r = 1 + ((mw[c / 8] >> (3 * (c % 8))) & 7);
        v[i] = S * r * ((lo | hi << 4) - (1 << (bits - 1)));
    }
}
int check_ref(const Fmt & f, int T, int n) {
    Out o;
    run(T, 0, n, 0, o);
    const int L = n + T;
    int nch, cs;
    dims(L, nch, cs);
    const int ws = f.win ? std::max(0, (L + ATT_BUCKET - 1) / ATT_BUCKET - 1 - (f.win + ATT_BUCKET - 1) / ATT_BUCKET) * ATT_BUCKET : 0;
    double num = 0, den = 0, worst = 0, dl = 0;
    long bad = 0;
    for (int g = 0; g < NKV; g++) {
        std::vector<double> kv[2];
        for (int w = 0; w < 2; w++) {
            const int bits = w ? f.vb : f.kb;
            std::vector<uint8_t> q((size_t) L * HD * bits / 8), m((size_t) L * 16), rq((size_t) hb.kvrc * HD + 1), rm((size_t) hb.kvrc * 16 + 1);
            CK(cudaMemcpy(q.data(), g_q[w] + (size_t) g * g_ctx * (HD * bits / 8), q.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(m.data(), g_s[w] + (size_t) g * g_ctx * 8, m.size(), cudaMemcpyDeviceToHost));
            const bool ring = hb.kvrp[w][0] != nullptr;
            if (ring) {
                CK(cudaMemcpy(rq.data(), g_rq[w] + (size_t) g * hb.kvrc * HD, rq.size() - 1, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rm.data(), g_rs[w] + (size_t) g * hb.kvrc * 8, rm.size() - 1, cudaMemcpyDeviceToHost));
            }
            kv[w].resize((size_t) L * 256);
            for (int p = 0; p < L; p++) {
                if (ring && p >= ws) row_vals(w, 8, &rq[(size_t) (p % hb.kvrc) * HD], &rm[(size_t) (p % hb.kvrc) * 16], &kv[w][(size_t) p * 256]);
                else row_vals(w, bits, &q[(size_t) p * (HD * bits / 8)], &m[(size_t) p * 16], &kv[w][(size_t) p * 256]);
            }
        }
        for (int r = 0; r < 6 * T; r++) {
            const int t = r % T, h = g * 6 + r / T;
            double q[256], ss = 0;
            for (int i = 0; i < 256; i++) q[i] = h_q[(size_t) t * QG + h * 512 + i], ss += q[i] * q[i];
            const double rs = 1 / sqrt(ss / 256 + 1e-6);
            for (int i = 0; i < 256; i++) q[i] *= rs * h_qn[i];
            for (int i = 0; i < 32; i++) {
                const double c = h_rope[((size_t) (n + t) * 32 + i) * 2], s = h_rope[((size_t) (n + t) * 32 + i) * 2 + 1], a = q[i], b = q[32 + i];
                q[i] = a * c - b * s, q[32 + i] = b * c + a * s;
            }
            for (int m = 1; m < 256; m <<= 1)
                for (int i = 0; i < 256; i++)
                    if (!(i & m)) {
                        const double a = q[i], b = q[i | m];
                        q[i] = a + b, q[i | m] = a - b;
                    }
            for (int i = 0; i < 256; i++) q[i] /= 256; // (/ 16 for the rotation, / 16 for the scores)
            for (int c = 0; c < nch; c++) {
                const int c0 = c * cs, c1 = std::min(n + t + 1, c0 + cs);
                const size_t at = ((size_t) g * nch + c) * AR + r;
                if (c1 <= c0) {
                    bad += o.ml[at].y != 0.f;
                    continue;
                }
                std::vector<double> s(c1 - c0);
                double mx = -1e300, l = 0, y[256] = {0};
                for (int p = c0; p < c1; p++) {
                    double d = 0;
                    for (int i = 0; i < 256; i++) d += q[i] * kv[0][(size_t) p * 256 + i];
                    s[p - c0] = d, mx = std::max(mx, d);
                }
                for (int p = c0; p < c1; p++) {
                    const double e = exp(s[p - c0] - mx);
                    l += e;
                    for (int i = 0; i < 256; i++) y[i] += e * kv[1][(size_t) p * 256 + i];
                }
                double e = 0, d = 0;
                for (int i = 0; i < 256; i++) {
                    const double x = y[i] / l, z = o.ap[at * 256 + i] / (double) o.ml[at].y;
                    e += (x - z) * (x - z), d += x * x;
                }
                num += e, den += d, worst = std::max(worst, sqrt(e / d));
                const double dd = fabs(log(o.ml[at].y) + o.ml[at].x - log(l) - mx);
                dl = std::max(dl, dd);
                if (!(e < 0.04 * d) || !(dd < 0.2)) {
                    if (!bad++) printf("  first: head %d row %d chunk %d (%d .. %d): error %.2e of %.2e, log sum %.4f against %.4f, m %.4f l %.4e\n", g, r, c, c0, c1, sqrt(e), sqrt(d), log(o.ml[at].y) + o.ml[at].x, log(l) + mx, o.ml[at].x, o.ml[at].y);
                }
            }
        }
    }
    printf("ref %-2s T%d n %6d: outputs differ from fp64 by %.2e (worst row %.2e), log sums by up to %.2e%s\n", f.name, T, n, sqrt(num / den), worst, dl, bad ? "  FAIL" : "");
    fflush(stdout);
    return bad != 0;
}
// row (hq, t) of a T-row launch at n = row hq of a one-row launch at n + t, in every chunk of the one-row launch; its chunks past that
// one weigh nothing (l 0)
int check_tinv(const Fmt & f, int T, int n) {
    Out a, b;
    int nch, cs, nch1, cs1;
    dims(n + T, nch, cs);
    dims(n + 1, nch1, cs1);
    if (cs != cs1) return 0; // (the host never lets one launch's rows straddle a bucket)
    run(T, 0, n, 0, a);
    long bad = 0, chk = 0;
    for (int t = 0; t < T; t++) {
        Bufs h1 = hb;
        h1.qbuf += (size_t) t * QG, h1.kbuf += (size_t) t * KVD, h1.vbuf += (size_t) t * KVD;
        CK(cudaMemcpyToSymbol(cBs, &h1, sizeof h1));
        run(1, 0, n + t, t & 1 ? 5 : 0, b);
        CK(cudaMemcpyToSymbol(cBs, &hb, sizeof hb));
        dims(n + t + 1, nch1, cs1);
        for (int g = 0; g < NKV; g++)
            for (int c = 0; c < nch; c++)
                for (int hq = 0; hq < 6; hq++, chk++) {
                    const size_t oT = (size_t) (g * nch + c) * AR + hq * T + t, o1 = (size_t) (g * nch1 + c) * AR + hq;
                    if (c < nch1) bad += memcmp(&a.ml[oT], &b.ml[o1], 8) || memcmp(&a.ap[oT * 256], &b.ap[o1 * 256], 1024);
                    else bad += a.ml[oT].y != 0.f;
                }
    }
    printf("tinv %-2s T%d n %6d: %s (%ld of %ld (row, chunk) partials differ from the one-row launches)\n", f.name, T, n, bad ? "DIFF" : "OK", bad, chk);
    fflush(stdout);
    return bad != 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) return fprintf(stderr, "usage: kvrow_bench check | time <F|D|q8> <n> <T> <rounds> <reps> | stress <F|D|q8> <n> <T> <runs>\n"), 2;
#define X(t) t,
    const std::vector<int> Ts = {KVB_TS};
#undef X
    if (!strcmp(argv[1], "check")) {
        setup(42000);
        int bad = 0;
        for (const Fmt & f : std::vector<Fmt>{PF, PD, P8, {5, 5, 0, "F-"}, {6, 5, 0, "D-"}}) { // (F- / D-: no window, short contexts read the low-bit rows)
            set_fmt(f, 3.f);
            for (int T : Ts)
                for (int n : {1, 100, 700, 5000}) bad += check_ref(f, T, n);
            for (int T : Ts)
                for (int n : {0, 1, 30, 100, 600, 636, 700, 1300, 2600, 5000, 10007, 40013})
                    if (T > 1) bad += check_tinv(f, T, n);
        }
        printf(bad ? "FAILED: %d cases\n" : "OK (%d failures)\n", bad);
        return bad != 0;
    }
    const Fmt f = fmt_of(argv[2]);
    const int n = atoi(argv[3]), T = atoi(argv[4]), slot = T == 1 ? 16 : 0;
    setup(n + 16);
    set_fmt(f, 1.f);
    if (!strcmp(argv[1], "stress")) {
        Out a, b;
        run(T, slot, n, 0, a);
        int bad = 0;
        const int runs = atoi(argv[5]);
        for (int r = 0; r < runs; r++) {
            run(T, slot, n, r % NB, b);
            bad += memcmp(a.ap.data(), b.ap.data(), a.ap.size() * 4) || memcmp(a.ml.data(), b.ml.data(), a.ml.size() * 8);
        }
        printf("stress %s n %d T %d: %d of %d runs differ\n", f.name, n, T, bad, runs);
        return bad != 0;
    }
    const int rounds = atoi(argv[5]), reps = atoi(argv[6]);
    const bool q8 = f.kb == 8;
    // (past the memory clock's ramp under load, then old / new in turns)
    const double warm = getenv("KVB_WARM") ? atof(getenv("KVB_WARM")) : 3.0;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    for (const auto t0 = now(); std::chrono::duration<double>(now() - t0).count() < warm;) launch(false, q8, T, slot, n, 0, reps), launch(true, q8, T, slot, n, 0, reps);
    std::vector<double> t[2];
    for (int r = 0; r < rounds; r++)
        for (int v = 0; v < 2; v++) {
            const bool nw = (r & 1) ? v == 0 : v == 1;
            const auto t0 = now();
            launch(nw, q8, T, slot, n, 0, reps);
            t[nw].push_back(std::chrono::duration<double, std::milli>(now() - t0).count() / reps);
        }
    for (auto & x : t) std::sort(x.begin(), x.end());
    int nch, cs;
    dims(n + T, nch, cs);
    printf("%-2s n %d T %d: old min %.4f med %.4f ms | new min %.4f med %.4f ms | %+.1f%% | us per tile old %.3f new %.3f (%d tiles, %d chunks)\n", f.name, n, T, t[0][0],
           t[0][t[0].size() / 2], t[1][0], t[1][t[1].size() / 2], 100 * (t[1][t[1].size() / 2] / t[0][t[0].size() / 2] - 1), t[0][0] * 1e3 / (cs / ATP),
           t[1][0] * 1e3 / (cs / ATP), cs / ATP, nch);
    return 0;
}
