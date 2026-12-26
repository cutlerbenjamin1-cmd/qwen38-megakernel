// Builds the 1-bit sketches of output.weight at load (layouts: mk_shared.cuh; the kernels that read them: sketch.cuh): the rotations on
// the host, the tables on the device from the matrix already there. Its own device kernels, small ones: no part of the megakernel.
#include "sketch.h"
#include "sketch_dirs.h"

namespace {
using namespace mk;

// ---- the rotations, host. Integers and + - * / sqrt on doubles only: the same table on every system
struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double unit() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); } // [0, 1)
    // ln x, x in (0, 1): x = m 2^e, m in [sqrt(1/2), sqrt(2)), ln m = 2 atanh((m - 1) / (m + 1))
    static double ln(double x) {
        int e = 0;
        while (x < 0.70710678118654752) x *= 2.0, e--;
        const double z = (x - 1.0) / (x + 1.0), z2 = z * z;
        double t = 0.0;
        for (int k = 27; k >= 1; k -= 2) t = t * z2 + 1.0 / k;
        return 2.0 * z * t + e * 0.69314718055994531;
    }
    double normal() { // (Marsaglia's polar method, one of its two values)
        for (;;) {
            const double u = 2.0 * unit() - 1.0, v = 2.0 * unit() - 1.0, r = u * u + v * v;
            if (r > 0.0 && r < 1.0) return u * std::sqrt(-2.0 * ln(r) / r);
        }
    }
};

// a: 256 x 256 independent normals (rows) -> q: a rotation drawn uniformly (Haar): Householder QR, the signs of R's diagonal moved into Q
void haar256(uint64_t seed, double * q) {
    constexpr int N = 256;
    Rng g{seed};
    std::vector<double> a(N * N), beta(N), sgn(N), w(N);
    for (double & x : a) x = g.normal();
    for (int k = 0; k < N; k++) { // (column k below the diagonal becomes the reflector)
        double n2 = 0.0;
        for (int i = k; i < N; i++) n2 += a[i * N + k] * a[i * N + k];
        const double x0 = a[k * N + k], nr = std::sqrt(n2), al = x0 >= 0.0 ? -nr : nr; // (R's diagonal entry)
        sgn[k] = al >= 0.0 ? 1.0 : -1.0;
        const double v0 = x0 - al;
        a[k * N + k] = 1.0;
        for (int i = k + 1; i < N; i++) a[i * N + k] /= v0;
        beta[k] = -v0 / al;
        for (int j = k + 1; j < N; j++) w[j] = 0.0;
        for (int i = k; i < N; i++)
            for (int j = k + 1; j < N; j++) w[j] += a[i * N + k] * a[i * N + j];
        for (int i = k; i < N; i++)
            for (int j = k + 1; j < N; j++) a[i * N + j] -= beta[k] * a[i * N + k] * w[j];
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) q[i * N + j] = i == j ? 1.0 : 0.0;
    for (int k = N - 1; k >= 0; k--) { // Q = H_0 H_1 ..
        for (int j = 0; j < N; j++) w[j] = 0.0;
        for (int i = k; i < N; i++)
            for (int j = 0; j < N; j++) w[j] += a[i * N + k] * q[i * N + j];
        for (int i = k; i < N; i++)
            for (int j = 0; j < N; j++) q[i * N + j] -= beta[k] * a[i * N + k] * w[j];
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) q[i * N + j] *= sgn[j];
}

// v [n][256], full rank -> orthonormal columns of the same span: v L^-T with L L^T = v^T v, twice (once leaves the square of v's condition)
void ortho256(std::vector<double> & v, int n) {
    constexpr int K = 256;
    std::vector<double> g(K * K);
    for (int pass = 0; pass < 2; pass++) {
        std::fill(g.begin(), g.end(), 0.0);
        for (int r0 = 0; r0 < n; r0 += 64)
            for (int i = 0; i < K; i++) {
                double * const gi = g.data() + i * K;
                for (int r = r0; r < std::min(n, r0 + 64); r++) {
                    const double * const x = v.data() + (size_t) r * K;
                    const double e = x[i];
                    for (int j = i; j < K; j++) gi[j] += e * x[j];
                }
            }
        for (int i = 0; i < K; i++) { // (the upper factor U = L^T, in place)
            const double d = 1.0 / std::sqrt(g[i * K + i]);
            for (int j = i; j < K; j++) g[i * K + j] *= d;
            for (int k = i + 1; k < K; k++) {
                const double e = g[i * K + k];
                for (int j = k; j < K; j++) g[k * K + j] -= e * g[i * K + j];
            }
        }
        for (int r = 0; r < n; r++) { // x U = v
            double * x = v.data() + (size_t) r * K;
            for (int i = 0; i < K; i++) {
                const double e = x[i] /= g[i * K + i];
                for (int j = i + 1; j < K; j++) x[j] -= e * g[i * K + j];
            }
        }
    }
}
// out [n][256] = a [n][m] b [m][256], in parts of b that stay in a core's cache
void matmul256(const std::vector<double> & a, const std::vector<double> & b, int n, int m, std::vector<double> & out) {
    out.assign((size_t) n * 256, 0.0);
    for (int l0 = 0; l0 < m; l0 += 64)
        for (int i = 0; i < n; i++)
            for (int l = l0; l < std::min(m, l0 + 64); l++) {
                const double x = a[(size_t) i * m + l], * const y = b.data() + (size_t) l * 256;
                double * const o = out.data() + (size_t) i * 256;
                for (int j = 0; j < 256; j++) o[j] += x * y[j];
            }
}
// 256 random orthonormal directions p [n][256] inside the span in which the rows x [rows][n] have most of their energy: the square of
// C = X^T X on random directions (close to C's first 256 eigenvectors), turned at random
void subspace256(const float * x, int rows, int n, uint64_t seed, std::vector<double> & p) {
    std::vector<double> c((size_t) n * n, 0.0), v((size_t) n * 256), t, h(65536);
    for (int r0 = 0; r0 < rows; r0 += 64)
        for (int i = 0; i < n; i++)
            for (int r = r0; r < std::min(rows, r0 + 64); r++) {
                const float * y = x + (size_t) r * n;
                const double e = y[i];
                double * const o = c.data() + (size_t) i * n;
                for (int j = i; j < n; j++) o[j] += e * y[j];
            }
    double tr = 0.0;
    for (int i = 0; i < n; i++) tr += c[(size_t) i * n + i];
    if (!(tr > 0.0)) tr = 1.0;
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++) c[(size_t) j * n + i] = c[(size_t) i * n + j] = c[(size_t) i * n + j] / tr + (i == j ? 1e-9 : 0.0); // (full rank whatever x is)
    Rng g{seed};
    for (double & e : v) e = g.normal();
    matmul256(c, v, n, n, t);
    matmul256(c, t, n, n, v);
    ortho256(v, n);
    haar256(seed + 1, h.data());
    matmul256(v, h, n, 256, p);
}

// position of value j of a 256-block in the activation buffers' order (QBuf: unit 2 p + h holds A = [64 p + 16 h, + 16), B = 32 later)
int unit_pos(int j) {
    const int p = j >> 6, part = (j >> 5) & 1, h = (j >> 4) & 1;
    return 128 * part + 16 * (2 * p + h) + (j & 15);
}

// ---- device
// value (true weight) i, in unit order, of 256-block b of a row of the head: Q6_K as up_mat repacks it (rows_q6k), or Q8_0 (rows_q80)
struct Unit8 { float v[8]; };
__device__ __forceinline__ Unit8 head8(const Mat & m, int row, int b, int k) { // the 8 values 8 k .. 8 k + 7 of the block
    Unit8 r;
    const int part = k >> 4, u = 8 * b + ((k & 15) >> 1), hi = k & 1, p = (u >> 1) & 3, hh = u & 1;
    const uint8_t * w = m.w + (size_t) row * m.rb;
    const __half * d = m.d + (size_t) row * m.nd;
    if (m.type == T_Q8_0) {
        const uint8_t * q = w + 32 * u + 16 * part + 8 * hi;
        const float f = __half2float(d[2 * (u >> 1) + part]);
        for (int i = 0; i < 8; i++) r.v[i] = f * (float) (int8_t) q[i];
        return r;
    }
    const uint8_t * blk = w + b * Q6_BLK, * mp = reinterpret_cast<const uint8_t *>(d) + (b >> 1) * (2 * Q6_META);
    const unsigned hw = reinterpret_cast<const unsigned *>(blk + 128 + 8 * (u & 7))[part];
    const float dd = __half2float(reinterpret_cast<const __half *>(mp + 32)[b & 1]);
    const float f = dd * (float) reinterpret_cast<const int8_t *>(mp + 16 * (b & 1) + 4 * p)[2 * part + hh];
    for (int i = 0; i < 8; i++) {
        const int e = 8 * hi + i; // (of the unit's 16)
        const int lo = (blk[32 * p + 16 * hh + e] >> (4 * part)) & 15, h2 = (hw >> (8 * (e & 3) + 2 * (e >> 2))) & 3;
        r.v[i] = f * (float) ((lo | (h2 << 4)) - 32);
    }
    return r;
}

// out[blockIdx][D] = row ids[blockIdx * step] less c (unit order)
__global__ void k_rows(const Mat m, const int * ids, int step, const float * c, float * out) {
    for (int k = threadIdx.x; k < D / 8; k += blockDim.x) {
        const Unit8 v = head8(m, ids[blockIdx.x * step], k >> 5, k & 31);
        for (int j = 0; j < 8; j++) out[(size_t) blockIdx.x * D + 8 * k + j] = v.v[j] - c[8 * k + j];
    }
}

// out[blockIdx][D] = the sums of its share of the rows 0, step, 2 step, .. (unit order)
__global__ void k_mean(const Mat m, int step, float * out) {
    const int per = 256;
    for (int c = threadIdx.x; c < D / 8; c += blockDim.x) {
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < per; i++) {
            const int row = (blockIdx.x * per + i) * step;
            if (row >= m.N) break;
            const Unit8 v = head8(m, row, c >> 5, c & 31);
            for (int k = 0; k < 8; k++) s[k] += v.v[k];
        }
        for (int k = 0; k < 8; k++) out[(size_t) blockIdx.x * D + 8 * c + k] = s[k];
    }
}

// The draft head's sketch, one tile per block, 512 threads: rows ids[..], tab: mk_shared.cuh SD_TAB
constexpr int BT = 512, DSM = 16 * SD_K * 4 + 16 * 256 * 4;
__global__ void __launch_bounds__(BT) kd_build(const Mat m, const int * ids, int n, const uint8_t * tab, uint8_t * out) {
    extern __shared__ float sm[];
    float * const W = sm, * const Y = sm + 16 * SD_K; // [16][SD_K] a block's rows less c; [16][256] their parts along the directions
    const int tid = threadIdx.x, lane = tid & 31, r = tid >> 5;
    const float * const st = reinterpret_cast<const float *>(tab + SD_STEP);
    uint8_t * const to = out + (size_t) blockIdx.x * SD_TILE;
    for (int b = 0; b < SD_NB; b++) {
        for (int i = tid; i < 16 * SD_K / 8; i += BT) {
            const int q = i / (SD_K / 8), k = i - q * (SD_K / 8), row = ids[min(16 * (int) blockIdx.x + q, n - 1)]; // (past the end: the last row again)
            const Unit8 v = head8(m, row, 2 * b + (k >> 5), k & 31);
            const int8_t * c = reinterpret_cast<const int8_t *>(tab) + (size_t) (b * SD_ROT + 256) * SD_K + 8 * k;
            for (int j = 0; j < 8; j++) W[q * SD_K + 8 * k + j] = v.v[j] - st[b * SD_ROT + 256] * (float) c[j];
        }
        __syncthreads();
        for (int i = tid; i < 16 * 256; i += BT) {
            const int o = b * SD_ROT + (i & 255);
            const float * const w = W + (i >> 8) * SD_K;
            const char4 * const p = reinterpret_cast<const char4 *>(tab + (size_t) o * SD_K);
            float s = 0.f;
            for (int k = 0; k < SD_K / 4; k++) {
                const char4 x = p[k];
                s += w[4 * k] * (float) x.x + w[4 * k + 1] * (float) x.y + w[4 * k + 2] * (float) x.z + w[4 * k + 3] * (float) x.w;
            }
            Y[i] = s * st[o];
        }
        __syncthreads();
        float a2 = 0.f, a1 = 0.f;
        for (int w = 0; w < 8; w++) {
            const float y = Y[r * 256 + 32 * w + lane];
            a2 += y * y;
            a1 += fabsf(y);
            const unsigned bits = __ballot_sync(0xffffffffu, y >= 0.f);
            if (lane == w) reinterpret_cast<unsigned *>(to + b * 512)[((r & 7) * 4 + (w & 3)) * 4 + (r >> 3) + 2 * (w >> 2)] = bits;
        }
        for (int o = 16; o > 0; o >>= 1) {
            a2 += __shfl_xor_sync(0xffffffffu, a2, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        }
        if (lane == 0) reinterpret_cast<__half *>(to + SD_NB * 512)[((r & 7) * SD_GN + b) * 2 + (r >> 3)] = __float2half_rn(a1 > 0.f ? a2 / a1 : 0.f);
        __syncthreads();
    }
    if (tid < 8)
        for (int b = SD_NB; b < SD_GN; b++) reinterpret_cast<unsigned *>(to + SD_NB * 512)[tid * SD_GN + b] = 0u;
}

// The main head's sketch, one tile per block, 512 threads. rot: SK_ROT rows of 256 per 256-block (mk_shared.cuh); r64, r32: the
// rotations unrounded and as fp32, [SK_NB][output][input], inputs in unit order; ur: the directions turned, [SK_NB][SK_J][256]; gmax:
// the largest factor of the table.
// A row's signs are those of its exact turned values: a value too close to 0 for the fp32 sum is taken again in fp64 (the bound's
// proof needs signs that depend on the rotation only through the turned row).
constexpr int BSM = 16 * 256 * 4 * 2 + 16 * (2 * SK_J + SK_NB * 2 + 4) * 4;
__global__ void __launch_bounds__(BT) k_build(const Mat m, int tile0, const __half * rot, const double * r64, const float4 * r32, const float * ur, uint8_t * out,
                                              float * gmax) {
    extern __shared__ __align__(16) float sm[];
    float * const W = sm, * const Y = sm + 16 * 256;              // [16][256] a 256-block's rows, before and after the rotation
    float * const cf = Y + 16 * 256, * const kp = cf + 16 * SK_J; // [16][SK_J] parts along the directions; the estimate's own parts
    float * const n2 = kp + 16 * SK_J, * const l1 = n2 + 16 * SK_NB; // [16][SK_NB]
    int * const zero = reinterpret_cast<int *>(l1 + 16 * SK_NB);     // [16] a turned value is 0 to fp64
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint8_t * const to = out + (size_t) (tile0 + blockIdx.x) * SK_TILE;
    const auto row_of = [&](int r) { return 16 * (tile0 + (int) blockIdx.x) + r; };
    const auto warp_sum = [](float v) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    };
    const auto load = [&](int b) { // W = the rows less the mean
        for (int i = tid; i < 16 * 32; i += BT) {
            const int r = i >> 5, k = i & 31;
            const Unit8 v = head8(m, row_of(r), b, k);
            for (int j = 0; j < 8; j++) W[r * 256 + 8 * k + j] = v.v[j] - __half2float(rot[(size_t) (b * SK_ROT + 256) * 256 + 8 * k + j]);
        }
    };
    for (int i = tid; i < 16 * SK_J; i += BT) cf[i] = kp[i] = 0.f;
    if (tid < 16) zero[tid] = 0;
    for (int b = 0; b < SK_NB; b++) {
        load(b);
        __syncthreads();
        for (int r = 0; r < 16; r++)
            if (r % (BT / 32) == warp)
                for (int j = 0; j < SK_J; j++) {
                    float s = 0.f;
                    for (int k = 0; k < 8; k++)
                        s += W[r * 256 + 8 * lane + k] * __half2float(rot[(size_t) (b * SK_ROT + 257 + j) * 256 + 8 * lane + k]);
                    s = warp_sum(s);
                    if (lane == 0) cf[r * SK_J + j] += s;
                }
        __syncthreads();
    }
    for (int b = 0; b < SK_NB; b++) {
        load(b);
        __syncthreads();
        for (int i = tid; i < 16 * 256; i += BT) { // less the parts along the directions
            const int r = i >> 8, k = i & 255;
            float v = W[i];
            for (int j = 0; j < SK_J; j++) v -= cf[r * SK_J + j] * __half2float(rot[(size_t) (b * SK_ROT + 257 + j) * 256 + k]);
            W[i] = v;
        }
        __syncthreads();
        { // Y = W R_b: a thread takes one output of 8 rows
            const int o = tid & 255, r0 = tid >> 8;
            const float4 * const x = r32 + ((size_t) b * 256 + o) * 64, * const w = reinterpret_cast<const float4 *>(W) + r0 * 64;
            float4 s[8];
            for (float4 & v : s) v = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < 64; k++) {
                const float4 e = x[k];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float4 v = w[128 * j + k];
                    s[j].x += v.x * e.x, s[j].y += v.y * e.y, s[j].z += v.z * e.z, s[j].w += v.w * e.w;
                }
            }
            for (int j = 0; j < 8; j++) Y[(r0 + 2 * j) * 256 + o] = (s[j].x + s[j].y) + (s[j].z + s[j].w);
        }
        __syncthreads();
        if (warp < 16) { // warp r: row r's signs, factor and own parts along the directions
            const int r = warp;
            float a2 = 0.f, a1 = 0.f;
            unsigned bits[8];
            for (int w = 0; w < 8; w++) {
                const float y = Y[r * 256 + 32 * w + lane];
                a2 += y * y;
                a1 += fabsf(y);
            }
            a2 = warp_sum(a2);
            a1 = warp_sum(a1);
            const float lim = 1e-5f * sqrtf(a2); // (the fp32 value's error is below 5e-6 |w_b|: sums of 64 terms)
            for (int w = 0; w < 8; w++) {
                const float y = Y[r * 256 + 32 * w + lane];
                bits[w] = __ballot_sync(0xffffffffu, y >= 0.f);
                for (unsigned near = __ballot_sync(0xffffffffu, fabsf(y) < lim); near; near &= near - 1) { // (one value over the whole warp)
                    const int l = __ffs(near) - 1;
                    const double * R = r64 + ((size_t) b * 256 + 32 * w + l) * 256 + 8 * lane;
                    const Unit8 v = head8(m, row_of(r), b, lane);
                    double e = 0.0;
                    for (int j = 0; j < 8; j++) {
                        const int i = 8 * lane + j;
                        double x = (double) v.v[j] - (double) __half2float(rot[(size_t) (b * SK_ROT + 256) * 256 + i]);
                        for (int d = 0; d < SK_J; d++) x -= (double) cf[r * SK_J + d] * (double) __half2float(rot[(size_t) (b * SK_ROT + 257 + d) * 256 + i]);
                        e += x * R[j];
                    }
                    for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
                    bits[w] = (bits[w] & ~(1u << l)) | (unsigned) (e >= 0.0) << l;
                    if (lane == 0 && fabs(e) < 1e-13 * (double) lim) zero[r] = 1;
                }
            }
            const __half gh = __float2half_rn(a1 > 0.f ? a2 / a1 : 0.f); // (the kept factor is the fp16 one: the parts below use it)
            const float g = __half2float(gh);
            if (lane < 8) {
                const int la = (r & 7) * 4 + (lane & 3), ia = (r >> 3) + 2 * (lane >> 2);
                reinterpret_cast<unsigned *>(to + b * 512)[la * 4 + ia] = bits[lane];
            }
            if (lane == 0) {
                reinterpret_cast<__half *>(to + SK_G)[((r & 7) * SK_NB + b) * 2 + (r >> 3)] = gh;
                n2[r * SK_NB + b] = a2;
                l1[r * SK_NB + b] = a1;
            }
            for (int j = 0; j < SK_J; j++) {
                float s = 0.f, t = 0.f;
                for (int w = 0; w < 8; w++) {
                    const float ub = ur[((size_t) b * SK_J + j) * 256 + 32 * w + lane];
                    s += (bits[w] >> lane) & 1 ? ub : -ub;
                }
                for (int k = 0; k < 8; k++) t += W[r * 256 + 8 * lane + k] * __half2float(rot[(size_t) (b * SK_ROT + 257 + j) * 256 + 8 * lane + k]);
                s = warp_sum(s);
                t = warp_sum(t); // (what the directions, orthonormal to fp16 only, leave behind)
                if (lane == 0) kp[r * SK_J + j] += t - g * s;
            }
        }
        __syncthreads();
    }
    if (tid < 16) {
        const int r = tid;
        float c[SK_J], mx = 0.f;
        for (int j = 0; j < SK_J; j++) {
            c[j] = cf[r * SK_J + j] + kp[r * SK_J + j];
            mx = fmaxf(mx, fabsf(c[j]));
        }
        const __half sh = __float2half_rn(mx / 127.f);
        const float st = __half2float(sh);
        for (int j = 0; j < SK_J; j++)
            reinterpret_cast<int8_t *>(to + SK_C)[r * SK_J + j] = (int8_t) (st > 0.f ? fminf(fmaxf(rintf(c[j] / st), -127.f), 127.f) : 0.f);
        // the bound's row number (docs/SKETCH.md): SK_Z standard deviations of the estimate's error for |h| norm 1, and the
        // rounding of the factors, the rotation tables and the coefficients
        float A = 0.f, N = 0.f, F = 0.f, gm = 0.f;
        for (int b = 0; b < SK_NB; b++) {
            const float a2 = n2[r * SK_NB + b], a1 = l1[r * SK_NB + b];
            if (!(a1 > 0.f)) continue;
            const float g = a2 / a1, e = a2 * (256.f * a2 / (a1 * a1) - 1.f) + SK_VDITH * g * g;
            A += e * e;
            N += powf(a2, 2.f / 3.f); // |w_b|^(4/3)
            F += powf(g, 4.f / 3.f);
            gm = fmaxf(gm, g);
        }
        const float det = 6e-4f * powf(N, 0.75f) + 16.f * SK_RERR * powf(F, 0.75f) + 0.5f * SK_S1 * st;
        const float rho = fmaxf(SK_Z * 1.0005f * sqrtf(sqrtf(A) / 255.f) + det, det / SK_DET);
        __half * const s = reinterpret_cast<__half *>(to + SK_S);
        s[r] = sh;
        s[16 + r] = zero[r] ? __float2half_rn(INFINITY) : __float2half_ru(rho * 1.0001f);
        s[32 + r] = __float2half_ru(gm);
        s[48 + r] = __float2half_rn(0.f);
        atomicMax(reinterpret_cast<int *>(gmax), __float_as_int(gm * 1.001f)); // (positive floats compare as ints)
    }
}
} // namespace

namespace {
// the SK_NB random rotations, 256 x 256 each, R[input][output]
std::vector<double> sk_rotations() {
    std::vector<double> q((size_t) SK_NB * 256 * 256);
    std::vector<std::thread> th;
    for (int b = 0; b < SK_NB; b++) th.emplace_back([&q, b] { haar256(20261225ull * 1000003ull + (uint64_t) b, q.data() + (size_t) b * 65536); });
    for (auto & t : th) t.join();
    return q;
}

// the SK_J directions taken out of every row (sketch_dirs.h), orthonormal, natural order
std::vector<float> sk_dirs() {
    std::vector<uint8_t> raw;
    raw.reserve((size_t) SK_J * D + 3);
    unsigned acc = 0;
    int nb = 0;
    for (const char * line : SK_DIRS_B64)
        for (const char * c = line; *c && *c != '='; c++) {
            const int v = *c >= 'A' && *c <= 'Z' ? *c - 'A' : *c >= 'a' && *c <= 'z' ? *c - 'a' + 26 : *c >= '0' && *c <= '9' ? *c - '0' + 52 : *c == '+' ? 62 : 63;
            acc = acc << 6 | (unsigned) v;
            if ((nb += 6) >= 8) raw.push_back((uint8_t) (acc >> (nb -= 8)));
        }
    if (raw.size() != (size_t) SK_J * D) throw std::runtime_error("sketch_dirs.h: not " + std::to_string(SK_J * D) + " values");
    std::vector<double> q(raw.size());
    std::vector<float> f(raw.size());
    for (int j = 0; j < SK_J; j++) { // (orthonormal again)
        double * a = q.data() + (size_t) j * D;
        for (int i = 0; i < D; i++) a[i] = (int8_t) raw[(size_t) j * D + i];
        for (int k = 0; k <= j; k++) {
            const double * b = q.data() + (size_t) k * D;
            double s = 0.0;
            for (int i = 0; i < D; i++) s += a[i] * b[i];
            if (k < j)
                for (int i = 0; i < D; i++) a[i] -= s * b[i];
            else {
                s = std::sqrt(s);
                for (int i = 0; i < D; i++) a[i] /= s;
            }
        }
        for (int i = 0; i < D; i++) f[(size_t) j * D + i] = (float) a[i];
    }
    return f;
}

// ModelW::sk_rot's words and the turned directions for k_build
void sk_tables(const std::vector<double> & rot, const float * mean, const float * dirs, std::vector<uint16_t> & tab, std::vector<float> & ur) {
    // R[i][o]: output o of input i (natural order); the tables hold each output's 256 inputs in unit order
    const auto h = [](double x) { return ggml_fp32_to_fp16((float) x); };
    tab.assign(SK_ROTN, 0);
    ur.assign((size_t) SK_NB * SK_J * 256, 0.f);
    for (int b = 0; b < SK_NB; b++) {
        const double * R = rot.data() + (size_t) b * 65536;
        uint16_t * t = tab.data() + (size_t) b * SK_ROT * 256;
        for (int i = 0; i < 256; i++) {
            const int u = unit_pos(i);
            for (int o = 0; o < 256; o++) t[o * 256 + u] = h(R[i * 256 + o]);
            t[256 * 256 + u] = h(mean[256 * b + u]); // (the mean comes in unit order)
            for (int j = 0; j < SK_J; j++) t[(257 + j) * 256 + u] = h(dirs[j * D + 256 * b + i]);
        }
        for (int j = 0; j < SK_J; j++)
            for (int o = 0; o < 256; o++) { // (with the tables' rounded values: what the kernels compute)
                double s = 0.0;
                for (int i = 0; i < 256; i++) s += (double) ggml_fp16_to_fp32(t[(257 + j) * 256 + i]) * ggml_fp16_to_fp32(t[o * 256 + i]);
                ur[((size_t) b * SK_J + j) * 256 + o] = (float) s;
            }
        float gram[SK_J * SK_J];
        for (int j = 0; j < SK_J; j++)
            for (int k = 0; k < SK_J; k++) {
                double s = 0.0;
                for (int i = 0; i < 256; i++) s += (double) ggml_fp16_to_fp32(t[(257 + j) * 256 + i]) * ggml_fp16_to_fp32(t[(257 + k) * 256 + i]);
                gram[j * SK_J + k] = (float) s;
            }
        memcpy(reinterpret_cast<float *>(tab.data() + SK_GRAM) + (size_t) b * SK_J * SK_J, gram, sizeof gram);
    }
}
} // namespace

namespace mk {

std::vector<float> sk_mean(const void * head) {
    const Mat m = *static_cast<const Mat *>(head);
    constexpr int STEP = 16;
    const int nb = (m.N / STEP + 255) / 256;
    float * d = nullptr;
    CK(cudaMalloc(&d, (size_t) nb * D * 4));
    k_mean<<<nb, 128>>>(m, STEP, d);
    std::vector<float> h((size_t) nb * D), c(D);
    const cudaError_t e = cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(d);
    CK(e);
    const int rows = (m.N + STEP - 1) / STEP;
    for (int i = 0; i < D; i++) {
        double s = 0.0;
        for (int b = 0; b < nb; b++) s += h[(size_t) b * D + i];
        c[i] = (float) (s / rows);
    }
    return c;
}

float sk_build(const void * head, const float * mean, void * rot, uint8_t * out) {
    const std::vector<double> r = sk_rotations();
    std::vector<uint16_t> tab;
    std::vector<float> ur;
    sk_tables(r, mean, sk_dirs().data(), tab, ur);
    CK(cudaMemcpy(rot, tab.data(), tab.size() * 2, cudaMemcpyHostToDevice));
    std::vector<double> t(r.size()); // (outputs first, inputs in unit order: as the fp16 tables)
    std::vector<float> f(r.size());
    for (size_t b = 0; b < SK_NB; b++)
        for (int i = 0; i < 256; i++)
            for (int o = 0; o < 256; o++) f[(b * 256 + o) * 256 + unit_pos(i)] = (float) (t[(b * 256 + o) * 256 + unit_pos(i)] = r[(b * 256 + i) * 256 + o]);
    uint8_t * tmp = nullptr;
    const size_t n1 = t.size() * 8, n2 = f.size() * 4, n3 = ur.size() * 4;
    CK(cudaMalloc(&tmp, n1 + n2 + n3 + 16));
    float g = 0.f;
    const auto run = [&]() -> cudaError_t {
        cudaError_t e = cudaMemcpy(tmp, t.data(), n1, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(tmp + n1, f.data(), n2, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(tmp + n1 + n2, ur.data(), n3, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemset(tmp + n1 + n2 + n3, 0, 16);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_build, cudaFuncAttributeMaxDynamicSharedMemorySize, BSM);
        if (e != cudaSuccess) return e;
        for (int t0 = 0; t0 < SK_NT; t0 += 4096) // (short launches: the display driver shares the card on Windows)
            k_build<<<std::min(4096, SK_NT - t0), BT, BSM>>>(*static_cast<const Mat *>(head), t0, static_cast<const __half *>(rot),
                                                             reinterpret_cast<const double *>(tmp), reinterpret_cast<const float4 *>(tmp + n1),
                                                             reinterpret_cast<const float *>(tmp + n1 + n2), out, reinterpret_cast<float *>(tmp + n1 + n2 + n3));
        e = cudaGetLastError();
        return e == cudaSuccess ? cudaMemcpy(&g, tmp + n1 + n2 + n3, 4, cudaMemcpyDeviceToHost) : e;
    };
    const cudaError_t e = run();
    cudaFree(tmp);
    CK(e);
    return g;
}

void sd_build(const void * head, const std::vector<int> & ids, const float * mean, uint8_t * tab, uint8_t * out) {
    const Mat m = *static_cast<const Mat *>(head);
    constexpr int NR = 1024, CH = 256; // rows of the list the subspaces come from; per copy
    const int step = std::max(1, (int) ids.size() / NR), nr = std::min(NR, (int) ids.size());
    std::vector<float> x((size_t) nr * D);
    uint8_t * tmp = nullptr;
    const size_t n0 = (size_t) CH * D * 4, n1 = (size_t) D * 4, n2 = ids.size() * 4;
    CK(cudaMalloc(&tmp, n0 + n1 + n2));
    const int * const di = reinterpret_cast<const int *>(tmp + n0 + n1);
    const auto run = [&]() -> cudaError_t {
        cudaError_t e = cudaMemcpy(tmp + n0, mean, n1, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(tmp + n0 + n1, ids.data(), n2, cudaMemcpyHostToDevice);
        for (int r = 0; r < nr && e == cudaSuccess; r += CH) {
            const int n = std::min(CH, nr - r);
            k_rows<<<n, 128>>>(m, di + r * step, step, reinterpret_cast<const float *>(tmp + n0), reinterpret_cast<float *>(tmp));
            e = cudaGetLastError();
            if (e == cudaSuccess) e = cudaMemcpy(x.data() + (size_t) r * D, tmp, (size_t) n * D * 4, cudaMemcpyDeviceToHost);
        }
        if (e != cudaSuccess) return e;
        std::vector<uint8_t> t(SD_TAB);
        std::vector<std::thread> th;
        for (int b = 0; b < SD_NB; b++)
            th.emplace_back([&, b] {
                std::vector<float> xb((size_t) nr * SD_K);
                for (int r = 0; r < nr; r++) memcpy(xb.data() + (size_t) r * SD_K, x.data() + (size_t) r * D + b * SD_K, SD_K * 4);
                std::vector<double> p;
                subspace256(xb.data(), nr, SD_K, 20261226ull * 1000003ull + 2ull * (uint64_t) b, p);
                for (int o = 0; o < SD_ROT; o++) { // each output's inputs as int8 times a step
                    const auto at = [&](int i) { return o < 256 ? p[(size_t) i * 256 + o] : (double) mean[b * SD_K + i]; };
                    double mx = 0.0;
                    for (int i = 0; i < SD_K; i++) mx = std::max(mx, std::fabs(at(i)));
                    const double st = mx > 0.0 ? mx / 127.0 : 1.0;
                    for (int i = 0; i < SD_K; i++)
                        reinterpret_cast<int8_t *>(t.data())[((size_t) b * SD_ROT + o) * SD_K + i] = (int8_t) std::floor(at(i) / st + 0.5);
                    reinterpret_cast<float *>(t.data() + SD_STEP)[b * SD_ROT + o] = (float) st;
                }
            });
        for (auto & q : th) q.join();
        e = cudaMemcpy(tab, t.data(), t.size(), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(kd_build, cudaFuncAttributeMaxDynamicSharedMemorySize, DSM);
        if (e != cudaSuccess) return e;
        kd_build<<<((int) ids.size() + 15) / 16, BT, DSM>>>(m, di, (int) ids.size(), tab, out);
        e = cudaGetLastError();
        return e == cudaSuccess ? cudaDeviceSynchronize() : e;
    };
    const cudaError_t e = run();
    cudaFree(tmp);
    CK(e);
}

} // namespace mk
