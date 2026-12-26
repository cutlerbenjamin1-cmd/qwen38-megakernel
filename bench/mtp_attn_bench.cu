// The draft head's one-row attention (mtp_attn.cuh) against the engine's attn_core at T 1 .. 5, both cut from the working tree
// (bench/kvattn_gen.py), on one random KV cache, and its list of tiles against a host sort.
//   make bench/mtp_attn_bench; bench/mtp_attn_bench check
//     full scan: partials, (m, l) and stored rows of the last query row bit for bit, formats x contexts x 1 .. 5 stored rows
//     record: per chunk and head the tiles' recorded shares sum to the chunk's softmax sum
//     list: every tile named = the full scan bit for bit; a random list = the full scan of a cache that holds only those tiles
//     pick: the engine's two stages = a host sort of the same scores
//   bench/mtp_attn_bench time <F|FR|D|q8> <pos> <picks> <rounds> <reps>   us per call (FR: F in the row format), arms in turns
//   bench/mtp_attn_bench stress <F|D|q8> <pos> <picks> <runs>           the same launch again and again: races
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define MK_SHARED_NS // (anonymous)
#include "mk_shared.cuh"

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_));        \
            exit(1);                                                                                                \
        }                                                                                                           \
    } while (0)

namespace {
__constant__ Bufs cBs[1];
__constant__ LayerW cL;
struct BenchW { int tune; }; // (the engine's cW: ModelW::tune is all the attention cores read of it)
__constant__ BenchW cW;
#define MK_ONE_VIEW 1
#define MK_ATT_PF_CTX (2 * ATT_BUCKET)
#define cB cBs[0]
#define MK_VIEW_INIT() do { } while (0)
extern __shared__ __align__(16) uint8_t smem[];
__shared__ int s_args[6]; // the call's scalars through shared memory, as in the engine: ptxas must not see them as uniform
__device__ __forceinline__ void pf_l2(const void * p) { asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p)); }
__device__ __forceinline__ void attn_idle_pf(const Mat &, int, int) {}
template <int T> __device__ __forceinline__ void attn_combine(int, int, int, int = 0) {} // (idle blocks' dry pass: writes nothing)
__device__ __forceinline__ float wsum(float v); // (kvattn_new.inc has them)
__device__ __forceinline__ float wmax(float v);
#include "kvrow.cuh"
#include "kvattn_new.inc"
#include "attn_row.cuh"
#include "mtp_attn.cuh"
template <int T> __device__ __noinline__ void core_t(const LayerW & W, int slot, int n) { attn_core_t<T, true>(W, slot, n, 0); }

#define OLD_CASE(TT)                                                       \
    case TT:                                                               \
        if (cB.kvrow[MA_SLOT]) attn_core_row<TT>(W, MA_SLOT, n, 0);        \
        else if (n + TT <= ATT_BUCKET) core_t<TT>(W, MA_SLOT, n);          \
        else if (q8) attn_core_q8<TT>(W, MA_SLOT, n, 0);                   \
        else attn_core_q8m<TT>(W, MA_SLOT, n, 0);                          \
        break;
// the engine's attention of the MTP slot: T rows at positions n ..
__global__ void __launch_bounds__(NT, 1) k_old(int T, int n_, int reps) {
    const LayerW W = cL;
    if (threadIdx.x == 0) s_args[0] = n_;
    __syncthreads();
    const bool q8 = cB.kvb[0][MA_SLOT] == 8 && cB.kvb[1][MA_SLOT] == 8;
    for (int rep = 0; rep < reps; rep++) {
        const int n = s_args[0];
        switch (T) { OLD_CASE(1) OLD_CASE(2) OLD_CASE(3) OLD_CASE(4) OLD_CASE(5) }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(NT, 1) k_new(int pos, int R, int np, int t0, int rec, int reps) {
    const LayerW W = cL;
    if (threadIdx.x == 0) { s_args[0] = pos; s_args[1] = R; s_args[2] = np; s_args[3] = t0; s_args[4] = rec; }
    __syncthreads();
    for (int rep = 0; rep < reps; rep++) {
        if (cB.kvrow[MA_SLOT]) attn_core_row<1, true>(W, MA_SLOT, s_args[0], 0, RowDA{s_args[1], s_args[2], s_args[3], s_args[4] != 0});
        else mtp_attn(W, s_args[0], s_args[1], s_args[2], s_args[3], s_args[4]);
        __syncthreads();
    }
}
// the row format's cache: every row as its writer stores it, from values of about N(0, 1)
__global__ void __launch_bounds__(NT, 1) k_rows(int ctx) {
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * NW + (threadIdx.x >> 5); i < 2 * NKV * ctx; i += gridDim.x * NW) {
        float v[8];
        unsigned x = (i * 32u + lane) * 2654435761u + 12345u;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float u = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x ^= x << 13, x ^= x >> 17, x ^= x << 5;
                u += (float) (x >> 8) * (1.f / 16777216.f) - 0.5f;
            }
            v[k] = u * 1.7f;
        }
        kv_store(i & 1, MA_SLOT, (i >> 1) % NKV, (i >> 1) / NKV, v);
    }
}
__global__ void __launch_bounds__(NT, 1) k_score(int pos, int t0) { mtp_pick_score(pos, t0); }
__global__ void __launch_bounds__(NT, 1) k_pick(int np, int t0) { mtp_pick(np, t0); }
} // namespace

namespace {
constexpr int NB = 82; // the engine's blocks: 82 SMs
int ma_tiles_h(int np, int t0, int lc) { return np + (lc + ATP - 1) / ATP - t0; } // (ma_tiles)
constexpr size_t APART_ITEMS = NKV * (ATT_NCH + 1);

int g_ctx;
Bufs hb;
LayerW hL;

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

template <class X>
X * dalloc(size_t n) {
    X * p;
    CK(cudaMalloc(&p, n * sizeof(X)));
    return p;
}

void fill_bytes(void * d, size_t bytes, uint64_t seed, std::vector<uint8_t> & tmp) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 88172645463325252ull};
    tmp.resize(bytes);
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
        const uint64_t x = r.next();
        memcpy(&tmp[i], &x, 8);
    }
    CK(cudaMemcpy(d, tmp.data(), bytes, cudaMemcpyHostToDevice));
}

// fp16 scales: magnitudes around 0.1, both signs (q4_0-style scales are negative at times), a few zeros
void fill_scales(__half * d, size_t n, uint64_t seed) {
    Rng r{seed * 0xD1342543DE82EF95ull + 1234567ull};
    std::vector<uint16_t> t(n);
    for (size_t i = 0; i < n; i++) {
        const uint64_t x = r.next();
        const uint16_t e = 9 + (x >> 8) % 8;
        const uint16_t m = (uint16_t) ((x >> 16) & 0x3ff), s = (x >> 32) & 1;
        t[i] = (x & 255) == 0 ? 0 : (uint16_t) ((s << 15) | (e << 10) | m);
    }
    CK(cudaMemcpy(d, t.data(), n * 2, cudaMemcpyHostToDevice));
}

void fill_floats(float * d, size_t n, uint64_t seed) {
    Rng r{seed * 0xA0761D6478BD642Full + 777ull};
    std::vector<float> t(n);
    for (size_t i = 0; i < n; i++) {
        const uint64_t x = r.next();
        const double u = ((x & 0xffffff) + 0.5) / (double) (1 << 24), v = (((x >> 24) & 0xffffff) + 0.5) / (double) (1 << 24);
        t[i] = (float) (sqrt(-2 * log(u)) * cos(6.283185307 * v));
    }
    CK(cudaMemcpy(d, t.data(), n * 4, cudaMemcpyHostToDevice));
}

struct Fmt {
    int kb, vb, kr, win;
    const char * name;
    int vr = 0; // V stored rotated (MK_KV "r" on V)
    int row = 0; // the row format (kvrow.cuh)
};

// the KV buffers are big enough for q8 at this context and hold the same random bytes for every format
int8_t * g_kq, * g_vq, * g_krq, * g_vrq;
__half * g_ks, * g_vs, * g_krs, * g_vrs;

void set_fmt(const Fmt & f) {
    for (int s = 0; s < N_ATT_SLOTS; s++) {
        hb.kvp[0][s] = g_kq;
        hb.kvp[1][s] = g_vq;
        hb.kvs[0][s] = g_ks;
        hb.kvs[1][s] = g_vs;
        hb.kvb[0][s] = f.kb;
        hb.kvb[1][s] = f.vb;
        hb.kvr[s] = f.kr;
        hb.kvrv[s] = f.vr;
        hb.kvrow[s] = f.row;
        hb.kvrp[0][s] = f.win && f.kb != 8 ? g_krq : nullptr;
        hb.kvrp[1][s] = f.win && f.vb != 8 ? g_vrq : nullptr;
        hb.kvrs[0][s] = f.win && f.kb != 8 ? g_krs : nullptr;
        hb.kvrs[1][s] = f.win && f.vb != 8 ? g_vrs : nullptr;
    }
    hb.kvwin = f.win;
    const int wb = (f.win + ATT_BUCKET - 1) / ATT_BUCKET;
    hb.kvrc = f.win ? (wb + 1) * ATT_BUCKET + ATP : 0;
    CK(cudaMemcpyToSymbol(cBs, &hb, sizeof hb));
}

void setup(int ctx_positions) {
    g_ctx = ctx_positions + KV_PAD;
    memset(&hb, 0, sizeof hb);
    std::vector<uint8_t> tmp;
    const size_t rows = (size_t) NKV * g_ctx;
    g_kq = dalloc<int8_t>(rows * HD);
    g_vq = dalloc<int8_t>(rows * HD);
    g_ks = dalloc<__half>(rows * (HD / 32));
    g_vs = dalloc<__half>(rows * (HD / 32));
    fill_bytes(g_kq, rows * HD, 1, tmp);
    fill_bytes(g_vq, rows * HD, 2, tmp);
    fill_scales(g_ks, rows * (HD / 32), 3);
    fill_scales(g_vs, rows * (HD / 32), 4);
    const size_t rr = (size_t) NKV * (6 * ATT_BUCKET + ATP);
    g_krq = dalloc<int8_t>(rr * HD);
    g_vrq = dalloc<int8_t>(rr * HD);
    g_krs = dalloc<__half>(rr * (HD / 32));
    g_vrs = dalloc<__half>(rr * (HD / 32));
    fill_bytes(g_krq, rr * HD, 5, tmp);
    fill_bytes(g_vrq, rr * HD, 6, tmp);
    fill_scales(g_krs, rr * (HD / 32), 7);
    fill_scales(g_vrs, rr * (HD / 32), 8);
    hb.ctx = hb.kvn = g_ctx;
    hb.kvq8 = 1;
    hb.qbuf = dalloc<float>((size_t) MAXD * QG + 64);
    hb.kbuf = dalloc<float>((size_t) MAXD * KVD + 64);
    hb.vbuf = dalloc<float>((size_t) MAXD * KVD + 64);
    fill_floats(hb.qbuf, (size_t) MAXD * QG, 9);
    fill_floats(hb.kbuf, (size_t) MAXD * KVD, 10);
    fill_floats(hb.vbuf, (size_t) MAXD * KVD, 11);
    hb.apart = dalloc<float>(APART_ITEMS * AR * 256);
    hb.aml = dalloc<float2>(APART_ITEMS * AR);
    // RoPE [ctx][32] (cos, sin): any unit pairs do
    const size_t nr = (size_t) g_ctx * 32;
    std::vector<float2> rp(nr);
    for (size_t i = 0; i < nr; i++) {
        const double a = (double) (i / 32) * pow(1e7, -2.0 * (double) (i % 32) / 64.0);
        rp[i] = make_float2((float) cos(a), (float) sin(a));
    }
    float2 * drp = dalloc<float2>(nr);
    CK(cudaMemcpy(drp, rp.data(), nr * 8, cudaMemcpyHostToDevice));
    hb.rope = drp;
    hb.da_rec = dalloc<float>((size_t) (g_ctx / ATP + 2) * NH);
    hb.da_sc = dalloc<unsigned short>(MA_TILES + 8);
    hb.da_ls = dalloc<int>(NKV * ATT_BUCKET);
    memset(&hL, 0, sizeof hL);
    float * qn = dalloc<float>(HD), * kn = dalloc<float>(HD);
    std::vector<float> w(HD);
    for (int i = 0; i < HD; i++) w[i] = 0.5f + 1.0f * (float) ((i * 2654435761u) >> 24) / 256.0f;
    CK(cudaMemcpy(qn, w.data(), HD * 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < HD; i++) w[i] = 0.5f + 1.0f * (float) ((i * 40503u + 7) & 255) / 256.0f;
    CK(cudaMemcpy(kn, w.data(), HD * 4, cudaMemcpyHostToDevice));
    hL.qn = qn;
    hL.kn = kn;
    CK(cudaMemcpyToSymbol(cL, &hL, sizeof hL));
    CK(cudaFuncSetAttribute(k_old, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
    CK(cudaFuncSetAttribute(k_new, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
    CK(cudaFuncSetAttribute(k_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
    CK(cudaFuncSetAttribute(k_score, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
    CK(cudaFuncSetAttribute(k_pick, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_TOTAL));
}

template <class... A>
void launch(const void * k, int blocks, A... a) {
    void * args[] = {&a...};
    CK(cudaLaunchKernel(k, dim3(blocks), dim3(NT), args, SM_TOTAL, 0));
    CK(cudaDeviceSynchronize());
}
void run_old(int T, int n, int reps = 1) { launch((const void *) k_old, NB, T, n, reps); }
void run_new(int pos, int R, int np, int t0, int rec, int reps = 1) { launch((const void *) k_new, NB, pos, R, np, t0, rec, reps); }

void set_fmt_rows(const Fmt & f) { // set_fmt, and rows of the format when random bytes are none
    set_fmt(f);
    if (f.row) launch((const void *) k_rows, NB, g_ctx);
}

template <class X>
std::vector<X> get(const X * p, size_t n) {
    std::vector<X> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost));
    return v;
}
template <class X>
void put(X * p, const std::vector<X> & v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(X), cudaMemcpyHostToDevice)); }

// the engine's attn_dims (qwen38_mk.cu): chunk size and count at context length L
void dims(int L, int & nch, int & cs) {
    cs = ATP * std::max(1, (L + ATT_BUCKET - 1) / ATT_BUCKET);
    nch = std::max(1, (L + cs - 1) / cs);
}

constexpr size_t ITEMS = APART_ITEMS;
struct Out { // rows [item][6]: partials, (m, l); the stored K / V rows
    std::vector<float> ap;
    std::vector<float2> ml;
    std::vector<int8_t> rows;
};
void clear() {
    CK(cudaMemset(hb.apart, 0xA5, ITEMS * AR * 256 * 4));
    CK(cudaMemset(hb.aml, 0xA5, ITEMS * AR * 8));
}
// query row t of a T-row launch; the K / V rows of positions n .. n + T - 1
void fetch(Out & o, const Fmt & f, int T, int t, int n) {
    const auto ap = get(hb.apart, ITEMS * AR * 256);
    const auto ml = get(hb.aml, ITEMS * AR);
    o.ap.assign(ITEMS * 6 * 256, 0.f);
    o.ml.assign(ITEMS * 6, make_float2(0.f, 0.f));
    for (size_t it = 0; it < ITEMS; it++)
        for (int h = 0; h < 6; h++) {
            memcpy(&o.ap[(it * 6 + h) * 256], &ap[(it * AR + h * T + t) * 256], 1024);
            o.ml[it * 6 + h] = ml[it * AR + h * T + t];
        }
    o.rows.clear();
    auto add = [&](const void * p, size_t b) {
        const size_t z = o.rows.size();
        o.rows.resize(z + b);
        CK(cudaMemcpy(o.rows.data() + z, p, b, cudaMemcpyDeviceToHost));
    };
    for (int g = 0; g < NKV; g++) {
        const size_t r = (size_t) g * g_ctx + n;
        add(g_kq + r * (HD * f.kb / 8), (size_t) T * (HD * f.kb / 8));
        add(g_vq + r * (HD * f.vb / 8), (size_t) T * (HD * f.vb / 8));
        add(g_ks + r * (HD / 32), (size_t) T * (HD / 32) * 2);
        add(g_vs + r * (HD / 32), (size_t) T * (HD / 32) * 2);
        if (hb.kvrc)
            for (int k = 0; k < T; k++) {
                const size_t rr = (size_t) g * hb.kvrc + (n + k) % hb.kvrc;
                if (hb.kvrp[0][0]) add(g_krq + rr * HD, HD);
                if (hb.kvrp[1][0]) add(g_vrq + rr * HD, HD);
            }
    }
}
// differing (item, row)s of the first `items` items
long diff(const Out & a, const Out & b, int items) {
    long n = 0;
    for (int i = 0; i < items * 6; i++) n += memcmp(&a.ml[i], &b.ml[i], 8) || memcmp(&a.ap[(size_t) i * 256], &b.ap[(size_t) i * 256], 1024);
    return n;
}

// q / k / v rows in reverse order (mtp_pass<R, 1>: row 0 is the last position)
float * g_rq, * g_rk, * g_rv;
void reverse_rows(int R) {
    for (int r = 0; r < R; r++) {
        CK(cudaMemcpy(g_rq + (size_t) r * QG, hb.qbuf + (size_t) (R - 1 - r) * QG, QG * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(g_rk + (size_t) r * KVD, hb.kbuf + (size_t) (R - 1 - r) * KVD, KVD * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(g_rv + (size_t) r * KVD, hb.vbuf + (size_t) (R - 1 - r) * KVD, KVD * 4, cudaMemcpyDeviceToDevice));
    }
}
struct View { // hb with some fields replaced, for one launch
    Bufs h = hb;
    void on() const { CK(cudaMemcpyToSymbol(cBs, &h, sizeof h)); }
    ~View() { CK(cudaMemcpyToSymbol(cBs, &hb, sizeof hb)); }
};

int check_full(const Fmt & f, int n, int R) {
    Out a, b;
    int nch, cs, nch1, cs1;
    dims(n + 1, nch1, cs1);
    dims(n + R, nch, cs);
    if (cs != cs1) return 0; // (att_cap_T: one launch's rows never straddle a partition)
    clear();
    run_old(R, n);
    fetch(a, f, R, R - 1, n);
    reverse_rows(R);
    CK(cudaMemset(hb.da_rec, 0xff, (size_t) (g_ctx / ATP + 2) * NH * 4));
    clear();
    {
        View v;
        v.h.qbuf = g_rq, v.h.kbuf = g_rk, v.h.vbuf = g_rv;
        v.on();
        run_new(n + R - 1, R, 0, 0, 1);
    }
    fetch(b, f, 1, 0, n + R - 1);
    Out c;
    fetch(c, f, R, 0, n); // (its stored rows)
    const long nd = diff(a, b, NKV * nch);
    const bool rows = a.rows == c.rows;
    // the record: sum over a chunk's tiles of exp(rec) = exp(m) l
    const auto rec = get(hb.da_rec, (size_t) ((n + R + ATP - 1) / ATP) * NH);
    double worst = 0;
    for (int g = 0; g < NKV; g++)
        for (int c0 = 0; c0 < nch; c0++)
            for (int h = 0; h < 6; h++) {
                const float2 ml = b.ml[(size_t) (g * nch + c0) * 6 + h];
                double s = 0;
                for (int t = c0 * cs / ATP; t < std::min((c0 + 1) * cs, n + R + ATP - 1) / ATP; t++) s += exp((double) rec[(size_t) t * NH + g * 6 + h] - ml.x);
                const double e = fabs(s / ml.y - 1);
                worst = e > worst || std::isnan(e) ? (std::isnan(e) ? 1e9 : e) : worst;
            }
    const bool ok = !nd && rows && worst < 1e-4;
    printf("full K%d V%d r%d w%d n %6d R%d: %s (%ld of %d rows differ, stored rows %s, record off by %.1e)\n", f.kb, f.vb, f.kr, f.win, n, R, ok ? "OK" : "DIFF", nd,
           NKV * nch * 6, rows ? "same" : "DIFF", worst);
    fflush(stdout);
    return !ok;
}

// np = t0 = the full scan's first tiles: the list form must give the full scan's bits
int check_list_all(const Fmt & f, int pos) {
    const int nt = (pos + ATP) / ATP, t0 = nt - MA_NEW / ATP;
    if (t0 < 1 || nt > ATT_NCH * MA_CHUNK) return 0;
    int nch, cs;
    dims(pos + 1, nch, cs);
    Out a, b;
    clear();
    run_new(pos, 1, 0, 0, 0);
    fetch(a, f, 1, 0, pos);
    std::vector<int> ls(t0);
    std::iota(ls.begin(), ls.end(), 0);
    put(hb.da_ls, ls);
    clear();
    run_new(pos, 1, t0, t0, 0);
    fetch(b, f, 1, 0, pos);
    const long nd = diff(a, b, NKV * nch);
    const bool ok = !nd && a.rows == b.rows;
    printf("list of all %4d tiles K%d V%d r%d w%d pos %6d: %s (%ld of %d rows differ)\n", t0, f.kb, f.vb, f.kr, f.win, pos, ok ? "OK" : "DIFF", nd, NKV * nch * 6);
    fflush(stdout);
    return !ok;
}

std::vector<int> random_list(int np, int t0, uint64_t seed) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 5};
    std::vector<int> a(t0);
    std::iota(a.begin(), a.end(), 0);
    for (int i = 0; i < np; i++) std::swap(a[i], a[i + r.next() % (t0 - i)]);
    a.resize(np);
    std::sort(a.begin(), a.end());
    return a;
}

// a random list against the full scan of a cache that holds the named tiles in a row (no ring: a ring's window is by position)
int check_list_some(const Fmt & f, int pos, int np) {
    const int t0 = (pos + 1 - MA_NEW) / ATP, nt = ma_tiles_h(np, t0, pos + 1), pos2 = (nt - 1) * ATP + pos % ATP;
    if (t0 < np) return 0;
    int nch, cs;
    dims(nt * ATP, nch, cs);
    const auto ls = random_list(np, t0, pos + np);
    put(hb.da_ls, ls);
    Out a, b;
    clear();
    run_new(pos, 1, np, t0, 0);
    fetch(a, f, 1, 0, pos);
    static int8_t * q[2];
    static __half * s[2];
    static float2 * rope;
    const int ctx2 = ATT_NCH * MA_CHUNK * ATP + 64;
    if (!q[0]) {
        for (int w = 0; w < 2; w++) q[w] = dalloc<int8_t>((size_t) NKV * ctx2 * HD), s[w] = dalloc<__half>((size_t) NKV * ctx2 * 8);
        rope = dalloc<float2>((size_t) ctx2 * 32);
    }
    View v;
    v.h.ctx = v.h.kvn = ctx2;
    v.h.rope = rope;
    CK(cudaMemcpy(rope + (size_t) pos2 * 32, hb.rope + (size_t) pos * 32, 32 * 8, cudaMemcpyDeviceToDevice));
    for (int w = 0; w < 2; w++) {
        const size_t rb = HD * (w ? f.vb : f.kb) / 8;
        for (int g = 0; g < NKV; g++)
            for (int t = 0; t < nt; t++) {
                const size_t src = (size_t) g * g_ctx + (size_t) (t < np ? ls[t] : t0 + t - np) * ATP, dst = (size_t) g * ctx2 + (size_t) t * ATP;
                CK(cudaMemcpy(q[w] + dst * rb, (w ? g_vq : g_kq) + src * rb, ATP * rb, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(s[w] + dst * 8, (w ? g_vs : g_ks) + src * 8, ATP * 16, cudaMemcpyDeviceToDevice));
            }
        for (int k = 0; k < N_ATT_SLOTS; k++) v.h.kvp[w][k] = q[w], v.h.kvs[w][k] = s[w];
    }
    clear();
    v.on();
    run_new(pos2, 1, 0, 0, 0);
    fetch(b, f, 1, 0, pos);
    const long nd = diff(a, b, NKV * nch);
    printf("list of %4d + %d tiles K%d V%d r%d pos %6d (%d chunks of %d): %s (%ld of %d rows differ)\n", np, nt - np, f.kb, f.vb, f.kr, pos, nch, cs / ATP, nd ? "DIFF" : "OK", nd, NKV * nch * 6);
    fflush(stdout);
    return nd != 0;
}

// kind 0: spread shares, 1: many equal, 2: NaN and infinities among them
int check_pick(int pos, int np, int kind) {
    const int t0 = (pos + 1 - MA_NEW) / ATP;
    if (t0 < np) return 0;
    int nch, cs;
    dims(pos + 1, nch, cs);
    Rng r{(uint64_t) (pos * 31 + np + kind) * 0x9E3779B97F4A7C15ull + 99};
    auto uni = [&]() { return (float) ((r.next() >> 20 & 0xffffff) / (double) (1 << 24)); };
    std::vector<float> rec((size_t) (g_ctx / ATP + 2) * NH);
    for (auto & x : rec) x = kind == 1 ? -5.f - (float) (r.next() % 3) : -40.f * uni() * uni();
    if (kind == 2)
        for (size_t i = 0; i < rec.size(); i += 97) rec[i] = i % 3 == 0 ? NAN : -INFINITY;
    std::vector<float2> ml(ITEMS * AR);
    for (auto & x : ml) x = make_float2(uni() * 6.f, 1.f + 30.f * uni());
    put(hb.da_rec, rec);
    put(hb.aml, ml);
    launch((const void *) k_score, NB, pos, t0);
    launch((const void *) k_pick, 1, np, t0);
    const auto sc = get(hb.da_sc, t0);
    const auto ls = get(hb.da_ls, np);
    std::vector<int> o(t0);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    o.resize(np);
    std::sort(o.begin(), o.end());
    // the scores against fp64: within one step (fp32 logs)
    long off = 0;
    for (int t = 1; t < t0; t++) {
        double s = -INFINITY;
        for (int h = 0; h < NH; h++) {
            double z = 0;
            for (int c = 0; c < nch; c++) {
                const float2 x = ml[((size_t) (h / 6) * nch + c) * AR + h % 6];
                z += exp((double) x.x) * x.y;
            }
            s = fmax(s, (double) rec[(size_t) t * NH + h] - log(z));
        }
        const double v = s > -32 ? fmin(4094, floor((s + 32) * 128)) : 0;
        off += fabs(v - sc[t]) > 1;
    }
    const bool ok = o == ls && !off && sc[0] == 4095 && ls[0] == 0;
    printf("pick %4d of %5d tiles, kind %d: %s (list %s, %ld scores off)\n", np, t0, kind, ok ? "OK" : "DIFF", o == ls ? "same" : "DIFF", off);
    fflush(stdout);
    return !ok;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: mtp_attn_bench check [smoke] | time|stress <F|FR|D|q8> <pos> <picks> <rounds> [reps]\n");
        return 2;
    }
    const Fmt F{5, 5, 1, 2048, "F"}, D{6, 5, 0, 2048, "D"}, Q{8, 8, 0, 0, "q8"}, FR{5, 5, 1, 2048, "FR", 1, 1};
    auto alloc_rows = [&]() {
        g_rq = dalloc<float>((size_t) MAXD * QG + 64), g_rk = dalloc<float>((size_t) MAXD * KVD + 64), g_rv = dalloc<float>((size_t) MAXD * KVD + 64);
        CK(cudaMemset(g_rq, 0, ((size_t) MAXD * QG + 64) * 4));
    };
    if (!strcmp(argv[1], "check")) {
        const bool smoke = argc > 2;
        setup(smoke ? 42000 : 233000);
        alloc_rows();
        long bad = 0;
        const std::vector<Fmt> fmts = {Q, F, D, {4, 4, 0, 2048, "44"}, {7, 6, 0, 0, "76"}, {8, 5, 0, 2048, "85"}, {5, 8, 1, 2048, "58"}, {6, 4, 1, 2048, "E", 1}, FR, {6, 5, 1, 2048, "DR", 1, 1}, {8, 8, 1, 0, "QR", 1, 1}};
        const std::vector<int> ns = smoke ? std::vector<int>{0, 31, 636, 700, 5000, 40013}
                                          : std::vector<int>{0, 1, 31, 66, 100, 600, 636, 650, 1300, 2049, 2600, 5000, 10007, 40013, 101600, 200031, 231900};
        for (const Fmt & f : fmts) {
            set_fmt_rows(f);
            for (int n : ns)
                for (int R = 1; R <= 5; R++) bad += check_full(f, n, R);
            for (int pos : {1100, 1311, 5000, 9599, 9600, 12345, 20000}) bad += check_list_all(f, pos);
        }
        for (Fmt f : {Q, F, D, Fmt{4, 7, 0, 0, "47"}, FR}) {
            f.win = 0;
            set_fmt_rows(f);
            for (int pos : {12000, 20001, 33333, 41983})
                for (int np : {40, 246, 266, 606}) bad += check_list_some(f, pos, np);
            if (!smoke)
                for (int pos : {101600, 101615, 231900}) bad += check_list_some(f, pos, 266);
        }
        for (int pos : smoke ? std::vector<int>{12000, 40000} : std::vector<int>{9600, 12000, 40000, 97001, 135000, 232000})
            for (int np : {40, 266, 606})
                for (int kind : {0, 1, 2}) bad += check_pick(pos, np, kind);
        printf(bad ? "CHECK FAILED: %ld cases differ\n" : "CHECK OK (%ld differ)\n", bad);
        return bad ? 1 : 0;
    }
    if (argc < 6) return 2;
    const char * p = argv[2];
    const Fmt f = !strcmp(p, "F") ? F : !strcmp(p, "FR") ? FR : !strcmp(p, "D") ? D : Q;
    const int pos = atoi(argv[3]), np = atoi(argv[4]), rounds = atoi(argv[5]), reps = argc > 6 ? atoi(argv[6]) : 200;
    setup(std::max(pos, 10000) + 32);
    alloc_rows();
    set_fmt_rows(f);
    const int t0 = (pos + 1 - MA_NEW) / ATP, nt = np ? ma_tiles_h(np, t0, pos + 1) : 0;
    if (np) put(hb.da_ls, random_list(np, t0, 1));
    if (!strcmp(argv[1], "stress")) {
        long bad = 0;
        for (int lst = 0; lst < (np ? 2 : 1); lst++) {
            Out a, b;
            for (int r = 0; r <= rounds; r++) {
                clear();
                run_new(pos, 1, lst ? np : 0, lst ? t0 : 0, 0);
                fetch(r ? b : a, f, 1, 0, pos);
                if (r && (a.rows != b.rows || diff(a, b, ITEMS))) bad++;
            }
        }
        printf("STRESS %s pos %d: %ld of %d runs differ\n", p, pos, bad, (np ? 2 : 1) * rounds);
        return bad ? 1 : 0;
    }
    struct Arm {
        const char * name;
        std::vector<double> t;
    };
    std::vector<Arm> arms = {{"attn_core<1> full", {}}, {"mtp_attn full", {}}, {"mtp_attn full + record", {}}};
    if (np) arms.push_back({"attn_core<1>, a context as long as the list", {}}), arms.push_back({"mtp_attn list", {}});
    auto run = [&](size_t a) {
        const int rp = a >= 3 ? reps * 8 : reps;
        const auto s = std::chrono::steady_clock::now();
        if (a == 0) run_old(1, pos, rp);
        else if (a == 1) run_new(pos, 1, 0, 0, 0, rp);
        else if (a == 2) run_new(pos, 1, 0, 0, 1, rp);
        else if (a == 3) run_old(1, nt * ATP - 1, rp);
        else run_new(pos, 1, np, t0, 0, rp);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s).count() / rp;
    };
    const auto tw = std::chrono::steady_clock::now(); // (past the memory clock's ramp)
    const double warm = getenv("KVB_WARM") ? atof(getenv("KVB_WARM")) : 4.5;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count() < warm)
        for (size_t a = 0; a < arms.size(); a++) run(a);
    for (int r = 0; r < rounds; r++)
        for (size_t a = 0; a < arms.size(); a++) {
            const size_t i = (r & 1) ? arms.size() - 1 - a : a;
            arms[i].t.push_back(run(i));
        }
    printf("%s pos %d, list of %d tiles\n", p, pos, nt);
    for (auto & a : arms) {
        std::sort(a.t.begin(), a.t.end());
        printf("  %-46s min %8.2f med %8.2f us\n", a.name, a.t[0], a.t[a.t.size() / 2]);
    }
    return 0;
}
