// Builds the 1-bit sketch of output.weight at load (layout: mk_shared.cuh; the kernels that read it: sketch.cuh): the rotations on
// the host, the table on the device from the matrix already there. Its own device kernels, small ones: no part of the megakernel.
#include "sketch.h"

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

// One tile per block, 512 threads. rot: SK_ROT rows of 256 per 256-block (mk_shared.cuh); ur: the directions turned, [SK_NB][SK_J][256]
constexpr int BT = 512, BSM = 16 * 256 * 4 * 2 + 16 * (2 * SK_J + SK_NB * 2 + 4) * 4;
__global__ void __launch_bounds__(BT) k_build(const Mat m, const int * ids, int n, int tile0, const __half * rot, const float * ur, uint8_t * out) {
    extern __shared__ float sm[];
    float * const W = sm, * const Y = sm + 16 * 256;              // [16][256] a 256-block's rows, before and after the rotation
    float * const cf = Y + 16 * 256, * const kp = cf + 16 * SK_J; // [16][SK_J] parts along the directions; the estimate's own parts
    float * const n2 = kp + 16 * SK_J, * const l1 = n2 + 16 * SK_NB; // [16][SK_NB]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint8_t * const to = out + (size_t) (tile0 + blockIdx.x) * SK_TILE;
    const auto row_of = [&](int r) {
        const int i = min(16 * (tile0 + (int) blockIdx.x) + r, n - 1); // (past the end: the last row again)
        return ids ? ids[i] : i;
    };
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
        for (int o = warp; o < 256; o += BT / 32) { // Y = W R_b
            float R[8];
            for (int k = 0; k < 8; k++) R[k] = __half2float(rot[(size_t) (b * SK_ROT + o) * 256 + 8 * lane + k]);
            for (int r = 0; r < 16; r++) {
                float s = 0.f;
                for (int k = 0; k < 8; k++) s += W[r * 256 + 8 * lane + k] * R[k];
                s = warp_sum(s);
                if (lane == 0) Y[r * 256 + o] = s;
            }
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
                bits[w] = __ballot_sync(0xffffffffu, y >= 0.f);
            }
            a2 = warp_sum(a2);
            a1 = warp_sum(a1);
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
        float A = 0.f, gm = 0.f;
        for (int b = 0; b < SK_NB; b++) {
            const float a2 = n2[r * SK_NB + b], a1 = l1[r * SK_NB + b];
            if (!(a1 > 0.f)) continue;
            const float e = a2 * (256.f * a2 / (a1 * a1) - 1.f); // |w_b|^2 (1 - a^2) / a^2, a = the cosine between the block and its signs
            A += e * e;
            gm = fmaxf(gm, a2 / a1);
        }
        __half * const s = reinterpret_cast<__half *>(to + SK_S);
        s[r] = sh;
        s[16 + r] = __float2half_ru(sqrtf(A) * 1.0001f);
        s[32 + r] = __float2half_ru(gm * 1.0001f);
        s[48 + r] = __float2half_rn(0.f);
    }
}
} // namespace

namespace mk {

std::vector<double> sk_rotations() {
    std::vector<double> q((size_t) SK_NB * 256 * 256);
    std::vector<std::thread> th;
    for (int b = 0; b < SK_NB; b++) th.emplace_back([&q, b] { haar256(20261225ull * 1000003ull + (uint64_t) b, q.data() + (size_t) b * 65536); });
    for (auto & t : th) t.join();
    return q;
}

void sk_tables(const std::vector<double> & rot, const float * mean, const float * dirs, std::vector<uint16_t> & tab, std::vector<float> & ur) {
    // R[i][o]: output o of input i (natural order); the tables hold each output's 256 inputs in unit order
    const auto h = [](double x) { return ggml_fp32_to_fp16((float) x); };
    tab.assign((size_t) SK_NB * SK_ROT * 256, 0);
    ur.assign((size_t) SK_NB * SK_J * 256, 0.f);
    for (int b = 0; b < SK_NB; b++) {
        const double * R = rot.data() + (size_t) b * 65536;
        uint16_t * t = tab.data() + (size_t) b * SK_ROT * 256;
        for (int i = 0; i < 256; i++) {
            const int u = unit_pos(i);
            for (int o = 0; o < 256; o++) t[o * 256 + u] = h(R[i * 256 + o]);
            t[256 * 256 + u] = h(mean[256 * b + u]); // (the mean comes in unit order)
            for (int j = 0; j < SK_J; j++) t[(257 + j) * 256 + u] = dirs ? h(dirs[j * D + 256 * b + i]) : (uint16_t) 0;
        }
        if (dirs)
            for (int j = 0; j < SK_J; j++)
                for (int o = 0; o < 256; o++) { // (with the tables' rounded values: what the kernels compute)
                    double s = 0.0;
                    for (int i = 0; i < 256; i++) s += (double) ggml_fp16_to_fp32(t[(257 + j) * 256 + i]) * ggml_fp16_to_fp32(t[o * 256 + i]);
                    ur[((size_t) b * SK_J + j) * 256 + o] = (float) s;
                }
    }
}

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

void sk_build(const void * head, const int * ids, int n, const void * rot, const std::vector<float> & ur, uint8_t * out) {
    float * u = nullptr;
    CK(cudaMalloc(&u, ur.size() * 4));
    CK(cudaMemcpy(u, ur.data(), ur.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaFuncSetAttribute(k_build, cudaFuncAttributeMaxDynamicSharedMemorySize, BSM));
    const int nt = (n + 15) / 16;
    for (int t0 = 0; t0 < nt; t0 += 4096) // (short launches: the display driver shares the card on Windows)
        k_build<<<std::min(4096, nt - t0), BT, BSM>>>(*static_cast<const Mat *>(head), ids, n, t0, static_cast<const __half *>(rot), u, out);
    const cudaError_t e = cudaDeviceSynchronize();
    cudaFree(u);
    CK(e);
}

} // namespace mk
