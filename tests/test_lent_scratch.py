"""The prefill's scratch in the output layer's memory (MK_PF_HEAD) without a GPU: prefill_host.cu's pf_run, its layout, its plans and
the lent_* calls, with ck_pool.cu's staging slots, cut out of the sources into a small library (a C++ compiler on PATH). Launches,
copies and events are stand-ins that write a trace: the stream, and for each kernel the bytes it reads and writes, as its source has it.

On the trace: a copy that brings weights back is ordered, by streams and events alone, against every kernel or copy that touches the same
bytes; every kernel reads what the right kernel wrote and no weights; and when mk_cycle starts, every byte is a weight again. Random
prompts, chunk sizes, depths, checkpoints, cache formats, launch orders, cancelled runs and slot chunks. Also byte_ranges.h alone."""
import bisect
import ctypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
@RANGES@
typedef unsigned short __half;
typedef int cudaStream_t;
typedef int cudaEvent_t; // (0: none)
typedef unsigned dim3;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
#define CK(x) (void) (x)
#define MK_PF_INFCHK 0
#define MK_KV_EMU 0
// (attn launches pk_attn9r for a slot in the row format and, in a build with the older kernels, pk_attn9 for any other: half the
// slots each here. A build without them refuses to load a slot in another format)
#define KV_OLD 1
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
@CONST@
constexpr int NLA = NL + 1, N_ATT_SLOTS = 17, ATT_BUCKET = 640, NVH = 48, H_RING = 16, CONV_RING = 16, MAXD = 8, MODE_PREFILL = 0, T_Q4K = 12, T_Q6K = 14, T_Q8_0 = 8;
namespace pf { enum { OUT_STORE = 0, OUT_ADD = 1 }; }

// ---- the trace: rows of 8 numbers. {0, stream, reads, writes} then its ranges {address, bytes, what it holds}; {1, stream, event}: a
// record; {2, stream, event}: a wait
static std::vector<long long> LOG;
struct Acc { const void * p; size_t n; int what; };
enum { X = 1, XM, XH, XH2, DQ, Y0, Y1, Y2, QH, AB, GB, H, TRI, STG, PART, PART2, X_OR_XM, MTP_KV };
static void op(cudaStream_t st, std::vector<Acc> rd, std::vector<Acc> wr) {
    LOG.insert(LOG.end(), {0, st, (long long) rd.size(), (long long) wr.size()});
    for (const auto * v : {&rd, &wr})
        for (const Acc & a : *v) LOG.insert(LOG.end(), {(long long) (uintptr_t) a.p, (long long) a.n, a.what});
}
static int cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0) { return LOG.insert(LOG.end(), {1, s, e}), 0; }
static int cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, int) { return LOG.insert(LOG.end(), {2, s, e}), 0; }
enum { RESTORE, RESTORED, UPLOAD };
static std::vector<int> ORDER; // (a restore's copies issued, all of them waited for, a host copy on stream 0)
static int cudaMemcpyAsync(void * d, const void * s, size_t n, int k, cudaStream_t st = 0) {
    if (k == cudaMemcpyHostToDevice && st == 0) ORDER.push_back(UPLOAD);
    return op(st, {{s, n, -1}}, {{d, n, -1}}), 0;
}
static int cudaMemcpy(void * d, const void * s, size_t n, int k) { return cudaMemcpyAsync(d, s, n, k), 0; }
static int cudaMemsetAsync(void * p, int, size_t n, cudaStream_t st = 0) { return op(st, {}, {{p, n, H}}), 0; } // (h row 0)
static int cudaGetLastError() { return 0; }
static int cudaEventCreate(cudaEvent_t * e) { static int k = 1000; return *e = k++, 0; }
static int cudaEventElapsedTime(float * ms, cudaEvent_t, cudaEvent_t) { return *ms = 0.f, 0; }
static int cudaEventSynchronize(cudaEvent_t) { return 0; }
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
// (behind 2^50: no memory of this process, whose host copies are in the trace too, is there)
template <class T> static T * fake(uintptr_t gib) { return reinterpret_cast<T *>(((uintptr_t) 1 << 50) + (gib << 30)); }

struct Mat { const uint8_t * w; int K, N, type; };
struct LayerW { int attn, abh; const float *attn_norm, *post_norm, *ab, *conv, *dt, *A, *snorm; const signed char * abq; const __half * abd;
                const float *qn, *kn; Mat qkv, gate, sout, q, k, v, o, fg, fu, fd; };
struct PBufs { int cap; float *x, *xm, *rs; __half *xh, *xh2; float *y0, *y1, *y2; __half * dq; float *gb, *ab, *h; __half * qh;
               int *tok, *erow; const float * emb; int * amax; int wsrow; };
struct Bufs { bool kvq8 = true; int kvb[2][17] = {}, kvwin = 2048, kvrc = 3232, kvn = 1 << 30;
              bool kvrow[17] = {false, true, false, true, false, true, false, true, false, true, false, true, false, true, false, true, false};
              void * kvrp[2][17] = {}; int8_t * kvp[2][17] = {}; __half * kvs[2][17] = {}; float *dstate = fake<float>(8), *h_hist = fake<float>(9); };
static PBufs * HP = nullptr;
static Bufs VIEW;               // (the slots' pointers as the kernels see them)
static std::vector<int> LASTS;  // (every launch of the last layer's prep and attention: 0 / 1, the position its view begins at, n0, first row, rows)
static int THROW = 0, VFAIL = 0; // (the THROW-th attention launch of the last layer from now on has no memory; then VFAIL uploads fail)
static void last_op(int kind, int slot, int n0, int r0, int T) {
    if (slot == NL / 4 - 1 && kind == 1 && THROW && !--THROW) {
        VFAIL = -VFAIL;
        throw std::bad_alloc();
    }
    if (slot == NL / 4 - 1) LASTS.insert(LASTS.end(), {kind, (int) ((VIEW.kvs[0][slot] - fake<__half>(60)) / (HD / 32)), n0, r0, T});
}
namespace mkenv { static int env_int(const char *, int d) { return d; } }
namespace mkl {
static PBufs & P() { return *HP; }
static int set_cBs_async(const void * v, size_t n, size_t at, int, cudaStream_t) {
    if (VFAIL > 0) throw MKCudaError(std::to_string(VFAIL--));
    ORDER.push_back(UPLOAD);
    return memcpy(reinterpret_cast<char *>(&VIEW) + at, v, n), 0; }
template <int> static void pk_embed(int T) { op(0, {}, {{P().x, (size_t) T * D * 4, X}}); }
template <int> static void pk_embed_img(int T) { pk_embed<0>(T); }
static void pk_norm_quant1(int T, const float * src, const float *) {
    op(0, {{src, (size_t) T * D * 4, X_OR_XM}}, {{P().xh, (size_t) T * D * 2, XH}});
}
static void pk_ab2(const float *, const signed char *, const __half *, bool, const float *, int T, cudaStream_t st) {
    std::vector<Acc> w;
    for (int c = 0; c < 8; c++) w.push_back({P().ab + (size_t) c * P().cap * 96, (size_t) T * 96 * 4, AB});
    op(st, {{P().x, (size_t) T * D * 4, X}}, w);
}
template <int> static void pk_dn_prep_t(int T, int, int, const float *, const float *, const float *) {
    std::vector<Acc> r = {{P().y0, (size_t) T * QKV * 4, Y0}};
    for (int c = 0; c < 8; c++) r.push_back({P().ab + (size_t) c * P().cap * 96, (size_t) T * 96 * 4, AB});
    op(0, r, {{P().dq, (size_t) T * QKV * 2, DQ}, {P().gb, (size_t) T * 96 * 4, GB}});
}
static size_t CK_SL_B = (size_t) NVH * 128 * 128 * 4, CK_CL_B = (size_t) CONV_RING * QKV * 4;
static void pk_ck_conv(int, int, int, float * dst) { op(0, {{P().y0, (size_t) QKV * 4, Y0}}, {{dst, CK_CL_B, STG}}); }
static void pk_conv_ring(int T, int, int) { op(0, {{P().y0, (size_t) T * QKV * 4, Y0}}, {}); }
static void pk_dn_tri(int T, __half * tri) {
    op(0, {{P().dq, (size_t) T * QKV * 2, DQ}, {P().gb, (size_t) T * 96 * 4, GB}}, {{tri, (size_t) (T + 31) / 32 * NVH * 3 * 1024 * 2, TRI}});
}
static void scan(int T, int t0, const float * a, float * b, const __half * tri) {
    std::vector<Acc> r = {{P().dq + (size_t) t0 * QKV, (size_t) T * QKV * 2, DQ}, {P().gb + (size_t) t0 * 96, (size_t) T * 96 * 4, GB}, {a, CK_SL_B, STG}};
    if (tri) r.push_back({tri + (size_t) t0 / 32 * NVH * 3 * 1024, (size_t) (T + 31) / 32 * NVH * 3 * 1024 * 2, TRI});
    op(0, r, {{P().y2 + (size_t) t0 * VD, (size_t) T * VD * 4, Y2}, {b, CK_SL_B, STG}});
}
static void pk_dn_scan4(int T, int t0, const float * a, float * b, const __half * tri) { scan(T, t0, a, b, tri); }
static void pk_dn_scan(int T, int t0, const float * a, float * b) { scan(T, t0, a, b, nullptr); }
static void pk_dn_out(int T, const float *) {
    op(0, {{P().y2, (size_t) T * VD * 4, Y2}, {P().y1, (size_t) T * VD * 4, Y1}}, {{P().xh, (size_t) T * VD * 2, XH}});
}
static void pk_attn_prep(int T, int n0, int slot, const float *, const float *, int do_q, int r0) {
    last_op(0, slot, n0, r0, T);
    std::vector<Acc> r = {{P().y1 + (size_t) r0 * 2 * KVD, (size_t) T * 2 * KVD * 4, Y1}}, w;
    if (do_q) r.push_back({P().y0 + (size_t) r0 * QG, (size_t) T * QG * 4, Y0}), w.push_back({P().qh + (size_t) r0 * NH * HD, (size_t) T * NH * HD * 2, QH});
    else w.push_back({fake<char>(40) + n0 + r0, (size_t) T, MTP_KV}); // (a byte per position)
    op(0, r, w);
}
static size_t part_b(int ns, int S) { return (size_t) std::max(0, ns) * S * A2_PART * 4; }
template <bool, bool, int = 0, int = 0>
static void pk_attn9(int, int T, int n0, int slot, int nfull, int S, float * p1, int r0, int, int, float * p2, int nA) {
    last_op(1, slot, n0, r0, T);
    const int ns = (T + A2_Q - 1) / A2_Q * NKV - nfull;
    op(0, {{P().qh + (size_t) r0 * NH * HD, (size_t) T * NH * HD * 2, QH}},
       {{P().y2 + (size_t) r0 * VD, (size_t) T * VD * 4, Y2}, {p1, part_b(std::min(ns, nA), S), PART}, {p2, part_b(ns - nA, S), PART2}});
}
static void pk_attn9r(int, int, bool, int grid, int T, int n0, int slot, int nfull, int S, float * p1, int r0, int segt, int exh, float * p2, int nA) {
    pk_attn9<true, true>(grid, T, n0, slot, nfull, S, p1, r0, segt, exh, p2, nA);
}
static void pk_attn9_combx(int ns, int T, int, int, int S, int, int, int r0, const float * p1, const float * p2, int nA) {
    op(0, {{p1, part_b(std::min(ns, nA), S), PART}, {p2, part_b(ns - nA, S), PART2}}, {{P().y2 + (size_t) r0 * VD, (size_t) T * VD * 4, Y2}});
}
static void pk_attn_out(int T, int) {
    op(0, {{P().y2, (size_t) T * VD * 4, Y2}, {P().y0, (size_t) T * QG * 4, Y0}}, {{P().xh, (size_t) T * VD * 2, XH}});
}
static void pk_final_h(int T, int) { op(0, {{P().x, (size_t) T * D * 4, X}}, {{P().h + D, (size_t) T * D * 4, H}}); }
static void pk_ck_hist(int k, int lo, int n0, int from_ring, float *) {
    if (from_ring) op(0, {}, {});
    else op(0, {{P().h + (size_t) (lo - n0 + 1) * D, (size_t) k * D * 4, H}}, {});
}
template <bool, int> static void pk_mtp_in(int T) { op(0, {{P().h, (size_t) T * D * 4, H}}, {{P().xh, (size_t) T * 2 * D * 2, XH}}); }
static void pk_argmax(int, int) {}
}
static void attn_prep_rows(int T, int n0, int slot, const float * qn, const float * kn, int do_q, int) { mkl::pk_attn_prep(T, n0, slot, qn, kn, do_q, 0); }

struct MKEngine {
    using LogitSink = std::function<void(int, int, const float *)>;
    struct Impl {
        struct { Mat head, eh; const float * onorm; LayerW L[NLA]; int embd_t = T_Q6K; } hw{};
        Bufs hb;
        int pf_lastw = 0, live_view = 0;
@LASTP@
        LastPiece last_piece(int n, int a, int T, int slot) const;
        void attn_last(int T, int n, int slot, const LayerW & W);
        PBufs hp{}, hp_other{};
        int pf_head = 1, a2_slots = 82, attn_s8 = 1, pfx_bits = 0, kv_top = 0, pf_stop = 0, pf_rows = 0, wd_T = 0, wd_mode = 0, live = -1;
        bool pf_own = false, pf_apart = false, exact = true, poison = false, pf_sync = false, pf_gaps = false, pf_fork = true, pf_prof = false, k8_ab = false, pf_beside = false,
             pf_cancelled = false, has_mtp = true, fault_now = false, memlog = false, two = false, attn_split = false, pf_mid = false;
        long pf_runs_seen = 0;
        std::atomic<int> pf_cancel{0}, pf_pos{0};
        uint8_t * lent_host = fake<uint8_t>(20);
        size_t lent_n = 0, lent_moved = 0, ring_bytes_ck = 1, y0_floats = 0, y1_floats = 0;
        ByteRanges lent;
        cudaStream_t lent_st = 5, pf_s2 = 2, pf_s3 = 3, ck_sv = 4;
        cudaEvent_t lent_ev = 1, lent_done = 2, lent_t = 3, pf_e0 = 4, pf_e1 = 5, pf_e2 = 6, pf_cev[2] = {7, 8}, ck_ev_sv = 9, rs_ev[17] = {}, ck_ev_grp[5] = {};
        bool lent_busy = false;
        std::vector<cudaEvent_t> pf_gev;
        struct Lane { std::vector<int> pend, seq; bool dead = false; };
        std::vector<Lane> lanes;
        uint8_t * lent_dev() const { return const_cast<uint8_t *>(hw.head.w); }
        size_t lent_off(const void * p) const { return static_cast<const uint8_t *>(p) - lent_dev(); }
        bool pf_lends() const { return pf_head && !pf_own; }
        void lent_write(const void * p, size_t n);
        void lent_back(const void * p, size_t n);
        void lent_back_but(const ByteRanges & keep, const void * p, const void * end);
        void lent_after();
        void lent_wait();
        void lent_ready();
        size_t pf_carve(PBufs & b, float *& stg, uint8_t * base, int cap, bool ex);
        void pf_y_floats(int cap, bool ex, size_t & y0, size_t & y1);
        void pf_use(bool) {}
        ByteRanges lent_rows(int T, bool cks) const;
@XH2@
        void lent_parts(ByteRanges & w, int T, int n, int slot, bool late);
@PIECE@
@PART@
@CAP@
        bool pf_slots = true, ex_split = true, pf_late = false;
        int ex_segt = 128;
        @PLAN_T@
        std::map<std::tuple<int, int, size_t, size_t, bool>, ExPlan> ex_memo;
        ExPlan ex_plan(int T, int n0, std::pair<size_t, size_t> cap, bool late = false);
        void ex_extent(const ExPlan & p, int T, size_t (&n)[2]) const;
        bool kv_k6v5(int) const { return false; }
        bool kv_k5v5(int) const { return true; }
        void attn(int T, int n, int slot, int r0 = 0);
        // (glu_fused / glu_mix of every pair but the last layer's when `two`)
        bool glu_fused(const Mat & g, const Mat &) const { return !(two && g.type == 99); }
        bool glu_mix(const Mat &, const Mat &, int) const { return false; }
        void gemm(const Mat & m, int n, float * y, int ldy, int mode, int t0 = 0, const __half * xin = nullptr, cudaStream_t st = 0) {
            const int what = y == hp.xm && mode == pf::OUT_STORE ? XM : mode == pf::OUT_ADD ? X : y == hp.y0 ? Y0 : Y1;
            const Acc out{y, ((size_t) (n - 1) * ldy + m.N) * 4, what};
            std::vector<Acc> rd = {{(xin ? xin : hp.xh) + (size_t) t0 * m.K, (size_t) n * m.K * 2, xin ? XH2 : XH}};
            if (mode == pf::OUT_ADD) rd.push_back(out);
            op(st, rd, {out});
        }
        void gemm_glu(const Mat & g, const Mat & u, int n, int t0 = 0) {
            if (!glu_fused(g, u)) {
                gemm(g, n, hp.y0, FF, pf::OUT_STORE, t0);
                gemm(u, n, hp.y1, FF, pf::OUT_STORE, t0);
                op(0, {{hp.y0, (size_t) n * FF * 4, Y0}, {hp.y1, (size_t) n * FF * 4, Y1}}, {{hp.xh2, (size_t) n * FF * 2, XH2}});
            } else {
                op(0, {{hp.xh + (size_t) t0 * D, (size_t) n * D * 2, XH}}, {{hp.xh2, (size_t) n * FF * 2, XH2}});
            }
        }
        static constexpr size_t CK_SL = (size_t) NVH * 128 * 128, CK_CL = (size_t) CONV_RING * QKV;
        static constexpr int CK_NG = 5;
        struct CkSlot { bool dmem = false; float *dstate = fake<float>(30), *conv = fake<float>(31), *hdev = fake<float>(32); cudaEvent_t ev = 90; bool pending = false, ring_ok = false; };
        std::vector<CkSlot> ck = std::vector<CkSlot>(16);
        struct Snap { int pos, slot; };
        int ck_rs_src = -1;
@STG@
        int stg_n = 0, stg_next = 0, stg_last = -1;
        cudaEvent_t stg_ev[STG_MAX] = {};
        bool stg_busy[STG_MAX] = {};
        float * pf_stg = nullptr;
        float * stg_state(int s) { return pf_stg + (size_t) s * STG_F; }
        float * stg_conv(int s) { return stg_state(s) + CK_SL; }
        int stg_take();
        void stg_flush(int dl, int sn, const int * sg, const int * ss);
        void stg_drain();
        struct SideJoin { Impl & p; };
        void pf_init() {}
        void pf_switches() {}
        void sw_need(int) {}
        void kv_note(int, int) {}
        void ck_scr_guard() {}
        void ck_guard_state() {}
        void emb_stage(const int *, int, int, int *) {}
        bool due = false; // (a restore whose copies are not issued yet)
        void ck_issue_restore() {
            if (due) ORDER.push_back(RESTORE);
            due = false;
        }
        void ck_wait_restore(int dl = -1) {
            if (dl < 0 || dl == 24) ORDER.push_back(RESTORED); // (the last group's first layer)
        }
        void ring_snap_guard() {}
        void ring_snap_begin(int, const int *) {}
        void ring_snap_rows(int, int, int, const int *, const int *) {}
        void rope_cover(int, int) { ORDER.push_back(UPLOAD); }
        int fault_kind = 1;
        void fault_inject() { throw std::runtime_error("fault"); }
        double wd_long() const { return 0; }
        void wait_device(const char *, double) {}
        void wait_event(cudaEvent_t, const char *, double) {}
        void mem_mark(const char *) {}
        void pf_report() {}
        template <class F> void pf_time(const char *, F f, int = -1) { f(); }
        void pf_norm_quant(const float * src, const float * w, int T);
        void pf_dn_prep(int T, int n, int dl, const LayerW & W);
        void pf_run(const std::vector<int> & toks, int n0, std::vector<int> * pred, const MKEngine::LogitSink * sink = nullptr, int first = 0,
                    const std::vector<Snap> * snaps = nullptr, const int * erow = nullptr);
    };
};
@FUNCS@

static MKEngine::Impl * I = nullptr;
// rings: 0 no slot has a window ring, 1 every slot, 2 every other
EXPORT void mkt_new(int cap, int rings, int fork, int pfx, int k8, int mtp, int two, int slots, int poison) {
    delete I;
    I = new MKEngine::Impl;
    HP = &I->hp;
    I->hw.head.w = fake<uint8_t>(1);
    I->hw.eh = {nullptr, 2 * D, D, T_Q4K};
    for (int L = 0; L < NLA; L++) {
        LayerW & W = I->hw.L[L];
        W.attn = L % 4 == 3 || L == NL;
        W.qkv = {nullptr, D, QKV, T_Q4K}, W.gate = {nullptr, D, VD, T_Q4K}, W.sout = {nullptr, VD, D, T_Q4K};
        W.q = {nullptr, D, QG, T_Q4K}, W.k = W.v = {nullptr, D, KVD, T_Q4K}, W.o = {nullptr, VD, D, T_Q4K};
        W.fg = W.fu = {nullptr, D, FF, two && L == NL - 1 ? 99 : T_Q4K}, W.fd = {nullptr, FF, D, T_Q4K};
    }
    I->pf_fork = fork, I->pfx_bits = pfx, I->k8_ab = k8, I->has_mtp = mtp, I->two = two, I->pf_slots = slots, I->poison = poison;
    for (int s = 0; s < 17; s++) {
        I->hb.kvb[0][s] = I->hb.kvb[1][s] = 5;
        if (rings == 1 || (rings == 2 && s % 2)) I->hb.kvrp[0][s] = I;
        I->rs_ev[s] = 40 + s;
    }
    for (int s = 0; s < MKEngine::Impl::STG_MAX; s++) I->stg_ev[s] = 60 + s;
    I->pf_y_floats(cap, true, I->y0_floats, I->y1_floats);
    I->lent_n = I->pf_carve(I->hp, I->pf_stg, I->lent_dev(), cap, true);
    for (int ** p : {&I->hp.tok, &I->hp.erow, &I->hp.amax}) *p = fake<int>(40);
    I->hp.rs = fake<float>(41);
    I->stg_n = (int) std::min<size_t>(MKEngine::Impl::STG_MAX, (size_t) cap * D / MKEngine::Impl::STG_F);
    for (int s = 0; s < 17; s++) I->hb.kvp[0][s] = I->hb.kvp[1][s] = fake<int8_t>(50), I->hb.kvs[0][s] = I->hb.kvs[1][s] = fake<__half>(60);
    VIEW = I->hb;
    LOG.clear();
    LASTS.clear();
    ORDER.clear();
}
EXPORT void mkt_restore() { I->due = true; } // (the next run starts at a checkpoint)
EXPORT int mkt_order(const int ** p) { return *p = ORDER.data(), (int) ORDER.size(); }
// MK_PF_LASTW, and the rows of the main buffers (0: enough)
EXPORT void mkt_lastw(int w, int kvn) { I->pf_lastw = w, I->hb.kvn = kvn ? kvn : 1 << 30; }
// the k-th attention launch of the last layer throws, and the next `uploads` view uploads behind it
EXPORT void mkt_throw(int k, int uploads) { THROW = k, VFAIL = -uploads; }
// the device's view has the pointers hb has
EXPORT int mkt_view_ok() { return !memcmp(VIEW.kvp, I->hb.kvp, sizeof VIEW.kvp) && !memcmp(VIEW.kvs, I->hb.kvs, sizeof VIEW.kvs); }
EXPORT int mkt_lasts(const int ** p) { return *p = LASTS.data(), (int) LASTS.size(); }
EXPORT void mkt_piece(int n, int a, int T, int * out) {
    const auto q = I->last_piece(n, a, T, NL / 4 - 1);
    out[0] = q.b, out[1] = q.st;
}
EXPORT long long mkt_bytes() { return (long long) I->lent_n; }
EXPORT int mkt_stg_n() { return I->stg_n; }
// a prefill run of N tokens at n0 with checkpoints at pos[0 .. k); cancel: the flag is set (it stops behind the first chunk); mid: a
// slot prompt's earlier chunk, 2: and another slot has a reply running; fault: it throws half-way
EXPORT int mkt_run(int N, int n0, int k, const int * pos, int cancel, int mid, int fault) {
    std::vector<MKEngine::Impl::Snap> v;
    for (int i = 0; i < k; i++) v.push_back({pos[i], i % 16});
    I->pf_cancel = cancel;
    I->pf_mid = mid != 0;
    I->lanes.assign(mid ? 2 : 0, {});
    I->live = mid ? 0 : -1;
    if (mid == 2) I->lanes[1].seq = {1};
    I->fault_now = fault != 0;
    I->fault_kind = fault == 3 ? 3 : 1;
    try {
        I->pf_run(std::vector<int>((size_t) N, 1), n0, nullptr, nullptr, 0, &v);
    } catch (const std::exception &) {
        I->stg_drain(); // (reset)
        I->fault_now = false;
        return -1;
    }
    return (int) (I->lent_moved >> 10);
}
EXPORT void mkt_ready() { // before a mk_cycle launch, which reads all of the output layer
    I->lent_ready();
    op(0, {{I->lent_dev(), I->lent_n, 0}}, {});
}
EXPORT long long mkt_log(const long long ** p) { return *p = LOG.data(), (long long) LOG.size(); }
EXPORT void mkt_clear() { LOG.clear(); }
EXPORT int mkt_lent_empty() { return I->lent.empty(); }

static ByteRanges R;
EXPORT void mkr_reset() { R = ByteRanges(); }
EXPORT void mkr_add(int a, int b) { R.add(a, b); }
EXPORT void mkr_cut(int a, int b) { R.cut(a, b); }
EXPORT int mkr_get(int how, int a, int b, int * out) { // 0: the set, 1: within, 2: gaps
    const auto v = how == 0 ? R.list() : how == 1 ? R.within(a, b) : R.gaps(a, b);
    for (size_t i = 0; i < v.size(); i++) out[2 * i] = (int) v[i].first, out[2 * i + 1] = (int) v[i].second;
    return (int) v.size();
}
'''


def _src(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _cut(path, head):
    src = _src(path)
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_lent_scratch.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _line(path, pattern):
    m = re.findall(pattern, _src(path), re.M)
    if len(m) != 1:
        raise LookupError(f"{path}: {pattern!r}: {len(m)} matches: update tests/test_lent_scratch.py")
    return m[0]


SH, IMPL, HOST, POOL = "mk_shared.cuh", "engine_impl.h", "prefill_host.cu", "ck_pool.cu"


def _tu():
    parts = {
        "@RANGES@": re.sub(r"(?m)^#pragma once.*$", "", _src("byte_ranges.h")),
        "@CONST@": "\n".join([_line(SH, r"^constexpr int D = .*;$").replace(", NLA = 65", ""), _line(SH, r"^constexpr int NH = 24.*;$"),
                              _line(SH, r"^constexpr int QKV = .*;$"),
                              _line(SH, r"^constexpr int A2_Q = 16, .*;$").replace("A2_LD = HD + 8, ", ""),
                              _line(SH, r"^constexpr int A2_PART = .*$")]),
        "@PIECE@": _cut(IMPL, "    int pf_piece("),
        "@XH2@": _line(IMPL, r"^    static size_t lent_xh2\(.*$"),
        "@PART@": _cut(IMPL, "    std::pair<float *, float *> ex_part(bool pieces) {"),
        "@CAP@": _cut(IMPL, "    std::pair<size_t, size_t> ex_cap(bool pieces) const {"),
        "@PLAN_T@": _line(IMPL, r"^    (struct ExPlan \{.*\};)$"),
        "@LASTP@": _line(IMPL, r"^    struct LastPiece \{.*?\};"),
        "@STG@": _line(IMPL, r"^    static constexpr size_t STG_F = .*$") + "\n" + _line(IMPL, r"^    static constexpr int STG_MAX = .*$"),
        "@FUNCS@": "\n".join([_cut(HOST, h) for h in (
            "void MKEngine::Impl::pf_y_floats(", "size_t MKEngine::Impl::pf_carve(", "auto MKEngine::Impl::ex_plan(", "void MKEngine::Impl::attn(",
            "void MKEngine::Impl::lent_after(", "void MKEngine::Impl::lent_back(", "void MKEngine::Impl::lent_back_but(",
            "void MKEngine::Impl::lent_wait(", "void MKEngine::Impl::lent_ready(", "void MKEngine::Impl::lent_write(",
            "void MKEngine::Impl::ex_extent(", "auto MKEngine::Impl::last_piece(", "void MKEngine::Impl::attn_last(", "void MKEngine::Impl::lent_parts(", "ByteRanges MKEngine::Impl::lent_rows(",
            "void MKEngine::Impl::pf_norm_quant(", "void MKEngine::Impl::pf_dn_prep(", "void MKEngine::Impl::pf_run(")] +
            [_cut(POOL, h) for h in ("int MKEngine::Impl::stg_take(", "void MKEngine::Impl::stg_flush(", "void MKEngine::Impl::stg_drain(")]),
    }
    # (attn's paths outside exact mode launch kernels that no lent scratch meets)
    f = parts["@FUNCS@"]
    i = f.index("    // y1 (k, v of the layer) is free between pk_attn_prep and the FFN")
    j = f.index("\n}\n", i)
    parts["@FUNCS@"] = f[:i] + '    throw std::runtime_error("not exact");' + f[j:]
    t = TU
    for k, v in parts.items():
        t = t.replace(k, v)
    return t


def fake(gib):
    return (1 << 50) + (gib << 30)


class Trace:
    """The operations in the order they were queued, each with its vector clock: a comes before b iff b's clock covers a. kv: the
    positions the MTP part stores, (operation, first, rows)"""

    def __init__(self, raw, base, size):
        self.ops, self.kv, clock, event = [], [], {}, {}
        i = 0
        while i < len(raw):
            kind, st = raw[i], raw[i + 1]
            c = clock.setdefault(st, {})
            if kind == 1:
                event[raw[i + 2]] = dict(c)
                i += 3
                continue
            if kind == 2:
                for s, v in event.get(raw[i + 2], {}).items():
                    c[s] = max(c.get(s, 0), v)
                i += 3
                continue
            nr, nw = raw[i + 2], raw[i + 3]
            i += 4
            acc = []
            for k in range(nr + nw):
                a, n, what = raw[i:i + 3]
                i += 3
                if what == MTP_KV:
                    self.kv.append((len(self.ops), a - fake(40), n))
                if n > 0 and base <= a < base + size:
                    if a + n > base + size:
                        raise AssertionError("an access runs past the lent bytes")
                    acc.append((k >= nr, a - base, a - base + n, what))
            c[st] = c.get(st, 0) + 1
            self.ops.append((st, c[st], dict(c), acc))

    def races(self, st):
        """accesses of stream `st` (the copies that bring weights back) and another stream's to the same bytes, unordered"""
        bad = []
        mine = [o for o in self.ops if o[0] == st and o[3]]
        for s, k, c, acc in self.ops:
            if s == st or not acc:
                continue
            for s2, k2, c2, acc2 in mine:
                if c2.get(s, 0) >= k or c.get(s2, 0) >= k2:
                    continue
                for w, a, b, what in acc:
                    for w2, a2, b2, _ in acc2:
                        if (w or w2) and a < b2 and a2 < b:
                            bad.append((s, k, what, a, b, a2, b2))
        return bad

    def replay(self, size, lent_st):
        """what each byte holds, in the queued order: 0 a weight, else the kind of the kernel that wrote it. Returns the reads that found
        something else"""
        at, val, bad = [0, size], [0], []

        def split(x):
            i = bisect.bisect_left(at, x)
            if at[i] != x:
                at.insert(i, x)
                val.insert(i, val[i - 1])
            return i

        for s, k, _, acc in self.ops:
            for w, a, b, what in acc:
                i = split(a)
                j = split(b)
                if w:
                    v = 0 if s == lent_st else H if what == -1 else what
                    at[i + 1:j] = []
                    val[i:j] = [v]
                elif what != -1 and any(v != what and not (what == X_OR_XM and v in (X, XM)) for v in val[i:j]):
                    bad.append((s, k, what, a, b, sorted(set(val[i:j]))))
                elif what == -1 and any(v != STG for v in val[i:j]):  # (a copy out of a staging slot)
                    bad.append((s, k, "staged", a, b, sorted(set(val[i:j]))))
        return bad


X, XM, XH, XH2, H, STG, X_OR_XM, MTP_KV, LENT_ST = 1, 2, 3, 4, 12, 14, 17, 18, 5


class LentScratch(unittest.TestCase):
    RESTORE, RESTORED, UPLOAD = range(3)

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="mk-lent-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src, lib = Path(cls.dir, "lent.cpp"), Path(cls.dir, "lent.dll" if os.name == "nt" else "lent.so")
        src.write_text(_tu(), encoding="utf-8")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)
        cls.L.mkt_bytes.restype = cls.L.mkt_log.restype = ctypes.c_longlong

    def new(self, cap=1280, rings=1, fork=1, pfx=0, k8=0, mtp=1, two=0, slots=1, poison=0, lastw=16384):
        self.L.mkt_new(cap, rings, fork, pfx, k8, mtp, two, slots, poison)
        self.L.mkt_lastw(lastw, 0)
        self.size = self.L.mkt_bytes()

    def lasts(self):
        """the last attention layer's launches: (prep / attn, the position its view begins at, n0, first row, rows)"""
        p = ctypes.POINTER(ctypes.c_int)()
        n = self.L.mkt_lasts(ctypes.byref(p))
        return [tuple(p[i:i + 5]) for i in range(0, n, 5)]

    def run_pf(self, N, n0, cks=(), cancel=0, mid=0, fault=0):
        return self.L.mkt_run(N, n0, len(cks), (ctypes.c_int * max(1, len(cks)))(*cks), cancel, mid, fault)

    def trace(self):
        p = ctypes.POINTER(ctypes.c_longlong)()
        n = self.L.mkt_log(ctypes.byref(p))
        return Trace(p[:n], fake(1), self.size)

    def check(self, what):
        t = self.trace()
        self.assertEqual(t.races(LENT_ST)[:3], [], what)
        self.assertEqual(t.replay(self.size, LENT_ST)[:3], [], what)
        return t

    def test_every_layer_has_all_rows_through_its_ffn_once(self):
        """the last layer's two row ranges: each gate / up launch reads the rows its ffn_down adds to, and together they are the chunk's"""
        for N in (1, 200, 257, 320, 640, 1000, 1280, 1280 + 700, 2048):
            for two in (0, 1):
                self.new(cap=2048 if N == 2048 else 1280, two=two)
                self.run_pf(N, 4096)
                chunks, ranges, glu, x0, xh0 = [], [], None, None, None
                for _, _, _, acc in self.trace().ops:
                    if len(acc) == 1 and acc[0][0] and acc[0][3] == X:  # (embed: a chunk begins)
                        x0 = acc[0][1]
                        ranges = []
                        chunks.append(((acc[0][2] - x0) // (5120 * 4), ranges))
                    rd, wr = ([(a, b, what) for w, a, b, what in acc if w == k] for k in (False, True))
                    if any(q[2] == XH2 for q in wr):
                        xs = [q for q in rd if q[2] == XH]
                        rows = (wr[0][1] - wr[0][0]) // (17408 * 2)
                        glu = (0 if not xs else (xs[0][0] - xh0) // (5120 * 2), rows)
                    elif any(q[2] == XH2 for q in rd):
                        ranges.append((glu, ((wr[0][0] - x0) // (5120 * 4), (wr[0][1] - wr[0][0]) // (5120 * 4))))
                    elif len(wr) == 1 and wr[0][2] == XH and xh0 is None:
                        xh0 = wr[0][0]
                self.assertEqual(sum(T for T, _ in chunks), N)
                for k, (T, r) in enumerate(chunks):
                    last = k == len(chunks) - 1 and T > 256 and not two
                    self.assertEqual(len(r), 65 if last else 64)
                    self.assertTrue(all(q == (r[0][0][:0] + (0, T), (0, T)) for q in r[:63]), r[:63])
                    if not two:
                        self.assertTrue(all(g == d for g, d in r))
                    self.assertEqual([d for _, d in r[63:]], [(0, r[63][1][1])] + ([(r[63][1][1], T - r[63][1][1])] if last else []))

    def test_the_mtp_part_stores_every_row_once_at_its_position(self):
        """each row range: eh reads rows a .. b - 1 of its input, and the keys and values stored after it are those positions'"""
        for N in (1, 200, 257, 320, 1000, 1280, 1280 + 700, 2047):
            cap = 2048 if N == 2047 else 1280
            self.new(cap=cap)
            self.run_pf(N, 4096)
            t = self.trace()
            eh, xh0 = [], None  # (operation, first row, rows)
            for k, (_, _, _, acc) in enumerate(t.ops):
                rd, wr = ([(a, b, what) for w, a, b, what in acc if w == f] for f in (False, True))
                if len(wr) == 1 and wr[0][2] == XH and xh0 is None:
                    xh0 = wr[0][0]
                if any(q[2] == XM for q in wr):
                    a, b, _ = next(q for q in rd if q[2] == XH)
                    eh.append((k, (a - xh0) // (5120 * 4), (b - a) // (5120 * 4)))
            self.assertEqual(len(t.kv), (N + cap - 1) // cap + ((N - 1) % cap >= 256))
            at = 4096
            for (k, a, rows), (kv, p, stored) in zip(eh, t.kv, strict=True):
                self.assertLess(k, kv)
                self.assertEqual((p, stored), (at, rows))
                self.assertEqual((p - 4096) % cap, a)
                at += rows
            self.assertEqual(at, 4096 + N)

    def test_a_prompt_gives_all_of_it_back_before_the_first_launch(self):
        for N in (1, 2, 31, 50, 320, 640, 1279, 1280, 1281, 1330, 2600, 3840):
            for n0 in (0, 4096, 153600 + 160, 217600):
                self.new()
                self.run_pf(N, n0)
                self.assertEqual(self.L.mkt_lent_empty(), 1)
                self.L.mkt_ready()
                self.check((N, n0))

    def test_last_chunks_around_every_tile(self):
        """the row ranges of the last chunk end on tiles: one row more or less than a tile is where a range outgrows its buffer"""
        for cap in (1280, 2048):
            for T in sorted({t + d for t in range(64, cap + 1, 64) for d in (-1, 0, 1)} | {1, 2, 31, 32, 33}):
                if T <= cap:
                    self.new(cap=cap, two=T % 5 == 0, rings=T % 3)
                    self.run_pf(T, 3200)
                    self.L.mkt_ready()
                    self.check((cap, T))

    def test_random_runs(self):
        rng = random.Random(7)
        for it in range(120):
            cap = rng.choice((512, 640, 1024, 1280, 1280, 1920, 2048))
            kw = dict(cap=cap, rings=rng.randrange(3), fork=rng.randrange(4) > 0, pfx=rng.choice((0, 0, 4, 8, 12)), k8=rng.randrange(2),
                      mtp=rng.randrange(5) > 0, two=rng.randrange(4) == 0, slots=rng.randrange(4) > 0, poison=rng.randrange(6) == 0,
                      lastw=rng.choice((0, 2048, 16384, 16384, 65536)))
            self.new(**kw)
            did = [kw]
            for _ in range(rng.randrange(1, 4)):
                n0 = rng.choice((0, rng.randrange(0, 7000) * 32))
                N = rng.choice((rng.randrange(1, 64), rng.randrange(1, cap + 1), rng.randrange(1, 3 * cap), cap, cap + rng.randrange(1, 80)))
                cks = sorted(rng.sample(range(n0 + 1, n0 + N + 1), min(N, rng.randrange(0, 4))))
                k = rng.randrange(8)
                run = dict(N=N, n0=n0, cks=cks, cancel=int(k == 0), mid={1: 1, 2: 2}.get(k, 0), fault=int(k == 3))
                did.append(run)
                self.run_pf(**run)
                if rng.randrange(3):
                    did.append("launch")
                    self.L.mkt_ready()
            self.L.mkt_ready()
            self.check(did)

    def test_the_last_layers_window(self):
        """a row of the last attention layer reads its newest pf_lastw positions and up to a step more, from a position that is the
        same however the prompt was cut; the prep stores rows through the whole view; every row has one of each"""
        rng = random.Random(9)
        for it in range(60):
            W, rings, cap = rng.choice((2048, 16384)), rng.randrange(2), rng.choice((1024, 1280, 2048))
            G, start = 3232 if rings else 4096, {}
            lo, N = 32 * rng.randrange(0, 1500), rng.randrange(1000, 7000)
            for cut in (0, 1):  # (in one run, or in several from grid points on)
                self.new(cap=cap, rings=rings, lastw=W)
                at = sorted({lo, *(lo + 32 * rng.randrange(1, N // 32) for _ in range(3 * cut))})
                for a, b in zip(at, at[1:] + [lo + N]):
                    self.run_pf(b - a, a)
                self.L.mkt_ready()
                self.check((W, rings, cap, lo, N, at))
                rows, seen = {0: [], 1: []}, {}
                for kind, st, n0, r0, T in self.lasts():
                    if kind == 0:
                        self.assertEqual(st, 0)
                    p = n0 + r0 if kind == 0 else n0 + st  # (the attention's n0 is its first row's position, counted from st)
                    rows[kind] += range(p, p + T)
                    if kind == 1:
                        self.assertEqual((p % 32, st % G), (0, 0))
                        seen.update((q, st) for q in range(p, p + T))
                self.assertEqual(rows[0], list(range(lo, lo + N)))
                self.assertEqual(rows[1], rows[0])
                for p, st in seen.items():
                    self.assertTrue(st == 0 if p < W + G else W <= p - st < W + G, (p, st))
                    if rings:  # (its ring / main split: the ring holds the rows from there to the partition's end)
                        end = st + ((p - st) // 640 + 1) * 640
                        self.assertLessEqual(end - max(st, end - 5 * 640), 3232 - 32)
                start[cut] = seen
            self.assertEqual(start[0], start[1])

    def test_an_error_in_the_last_layer_leaves_its_pointers_where_they_belong(self):
        """a prefill that fails while the last attention layer's view is moved puts it back, also when the first upload that does so
        fails, and the next prompt's rows go to their positions"""
        for rings, first in ((1, 16384 + 3232), (0, 16384 + 4096)):
            for how in ("fault", *range(1, 12)):
                for uploads in (0, 1) if how != "fault" else (0,):
                    self.new(rings=rings)
                    moved = []
                    if how == "fault":
                        self.assertEqual(self.run_pf(1200, 4096, fault=3), self.run_pf(1200, 4096))  # (no moved view yet: no fault)
                        r = self.run_pf(3000, first, fault=3)
                    else:
                        self.L.mkt_throw(how, uploads)
                        r = self.run_pf(3000, first)
                        self.L.mkt_throw(0, 0)
                    moved = [x for x in self.lasts() if x[1]]
                    self.assertEqual(self.L.mkt_view_ok(), 1, (rings, how, uploads))
                    if r >= 0:
                        self.assertGreater(how, 3 if rings else 2)  # (it had fewer launches than that)
                        continue
                    self.assertTrue(moved or how in ("fault", 1), (rings, how))
                    n = len(self.lasts())
                    self.run_pf(3000, 64)
                    self.assertEqual({x[1] for x in self.lasts()[n:]}, {0})
                    self.assertEqual(self.L.mkt_view_ok(), 1)

    def test_the_last_layers_window_at_the_end_of_the_context(self):
        """with a ring the main buffers end where the context's last window starts: a row whose split would lie behind that reads everything"""
        self.new(rings=1)
        ctx, full = 33000 // 64 * 64, 0
        kvn = ((ctx + 639) // 640 - 1 - 4) * 640
        self.L.mkt_lastw(16384, kvn)
        out, a, n = (ctypes.c_int * 2)(), 0, 16384 + 3232 * 3 - 64
        while n + a < ctx:
            self.L.mkt_piece(n, a, ctx - n, out)
            b, st = out
            p, last = n + a, n + b - 1
            self.assertEqual((p - st) // 640, (last - st) // 640)
            self.assertLessEqual(st + max(0, (p - st) // 640 - 4) * 640, kvn)
            full += st == 0
            if st == 0:
                self.assertGreaterEqual(p, kvn + 4 * 640)  # (Impl::own_rows_from)
            a = b
        self.assertGreater(full, 0)

    def test_no_upload_waits_for_a_checkpoints_copies(self):
        """the copy engine takes host copies in order: one on stream 0 behind a restore's 174 to 288 MiB holds up the first layer"""
        for cap in (1280, 2048):
            for N in (1, 10, 21, 127, cap, cap + 40, 3 * cap):
                for n0 in (32, 11648, 40000):
                    for cks in ((), (n0 + N,)):
                        self.new(cap=cap)
                        self.L.mkt_restore()
                        self.run_pf(N, n0, cks)
                        p = ctypes.POINTER(ctypes.c_int)()
                        n = self.L.mkt_order(ctypes.byref(p))
                        order = p[:n]
                        a = order.index(self.RESTORE)
                        self.assertNotIn(self.UPLOAD, order[a:order.index(self.RESTORED, a)], (cap, N, n0, cks))
                        self.assertGreaterEqual(order[:a].count(self.UPLOAD), 2)  # (the tokens, the RoPE rows)

    def test_a_reply_right_after_a_long_read_waits_for_little(self):
        """the bytes that come back behind the prefill's last kernel: at most what the MTP part itself holds (20 KB a row and the 8 KB of its k and v)"""
        for N in (50, 640, 1280, 1330):
            self.new()
            self.run_pf(N, 153600)
            T = (N - 1) % 1280 + 1
            ops = self.trace().ops
            last = max(i for i, o in enumerate(ops) if o[0] == 0)
            late = sum(b - a for o in ops if o[0] == LENT_ST and o[2].get(0, 0) >= ops[last][1] for w, a, b, _ in o[3] if w)
            self.assertLessEqual(late, T * (5120 * 2 + 8192), N)

    def test_a_cancelled_run_and_a_slots_earlier_chunk_keep_it(self):
        self.new()
        self.run_pf(4000, 0, cancel=1)
        self.assertEqual(self.L.mkt_lent_empty(), 0)
        self.run_pf(4000, 1280)  # (the prompt goes on: nothing was copied for the stop)
        self.L.mkt_ready()
        self.check("cancel")
        self.new()
        self.run_pf(640, 0, mid=1)
        self.assertEqual(self.L.mkt_lent_empty(), 0)
        self.run_pf(640, 640, mid=2)  # (another slot's reply runs: a launch follows)
        self.assertEqual(self.L.mkt_lent_empty(), 1)
        self.L.mkt_ready()
        self.check("slots")

    def test_the_trace_finds_a_buffer_given_back_too_early(self):
        """the checks themselves: without the events of lent_after the copies race the kernels"""
        self.new()
        self.run_pf(1280, 0)
        p = ctypes.POINTER(ctypes.c_longlong)()
        n = self.L.mkt_log(ctypes.byref(p))
        raw, out, i = p[:n], [], 0
        while i < len(raw):
            k = 3 if raw[i] else 4 + 3 * (raw[i + 2] + raw[i + 3])
            if not (raw[i] == 2 and raw[i + 1] == LENT_ST):
                out += raw[i:i + k]
            i += k
        self.assertTrue(Trace(out, fake(1), self.size).races(LENT_ST))

    def test_every_launch_of_mk_cycle_comes_behind_lent_ready(self):
        """mk_cycle reads the output layer (lm_head, the draft head, the sketches' exact rows)"""
        ready, bare = [], []
        for p in sorted(ROOT.glob("*.cu")):
            s = _src(p.name)
            for m in re.finditer(r"cudaLaunchCooperativeKernel\(mk[ls]::k_mk_cycle", s):
                fn = list(re.finditer(r"^[^\s#/}].*?\bMKEngine::(?:Impl::)?(~?\w+)\(", s[:m.start()], re.M))[-1]
                (ready if "lent_ready();" in s[fn.start():m.start()] else bare).append(fn[1])
        self.assertEqual(set(ready), {"launch_start", "bench", "lanes_step"})
        self.assertEqual(bare, ["gsync_bench_host"])  # (bench calls it, behind its own lent_ready)
        body = _cut("engine.cu", "void MKEngine::Impl::bench() {")
        self.assertLess(body.index("lent_ready();"), body.index("gsync_bench_host("))

    def test_byte_ranges(self):
        rng, out = random.Random(1), (ctypes.c_int * 400)()
        for _ in range(300):
            self.L.mkr_reset()
            ref = set()
            for _ in range(rng.randrange(1, 25)):
                a, b = sorted((rng.randrange(120), rng.randrange(120)))
                if rng.randrange(3):
                    self.L.mkr_add(a, b)
                    ref |= set(range(a, b))
                else:
                    self.L.mkr_cut(a, b)
                    ref -= set(range(a, b))
            a, b = sorted((rng.randrange(120), rng.randrange(120)))
            for how, want in ((0, ref), (1, ref & set(range(a, b))), (2, set(range(a, b)) - ref)):
                n = self.L.mkr_get(how, a, b, out)
                got = [(out[2 * i], out[2 * i + 1]) for i in range(n)]
                self.assertEqual(sorted(x for p, q in got for x in range(p, q)), sorted(want))
                self.assertTrue(all(p < q for p, q in got) and all(x[1] < y[0] for x, y in zip(got, got[1:])), got)


if __name__ == "__main__":
    unittest.main()
