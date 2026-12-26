"""A prefill that MKEngine::cancel stops, without a GPU: engine.cu's MKEngine::prefill, score_logits, rewind_to and reset with
the checkpoint pool, RoPE, image span and draft vocabulary code they call, cut out of the sources into a small library (a C++ compiler on
PATH) around a stand-in model. Its "device" is host memory; a row's result is a hash of the state before it, its token or
image row and its RoPE row, so any wrong row, position, ring, checkpoint or image shows in every later one. The rows of the
prompt's last token hash differently (the megakernel's), and without MK_EXACT so does everything with the prefill's start.

With MK_EXACT a stopped prefill leaves exactly what a prefill of the chunks it had done leaves, and prompts that go on from
there, or back to any checkpoint, end as they do sent fresh; without it the engine is back where it was. A stopped
score_logits says so. A cancel ends with the prompt it was for, also when that is refused. An image prompt without host
memory for the RoPE table is refused before anything changes."""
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
CAP, KVRC, CTX, VOCAB = 128, 224, 3000, 1000  # (tokens per chunk, window ring rows, positions, token ids)

TU = EXPORT + r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
typedef uint32_t u32;
typedef uint64_t u64;
constexpr int MAXD = 8, MAXT = 8, MAXT_PF = 5, D = 8, NVH = 48, VOCAB = @VOCAB@, N_ATT_SLOTS = 2, NKV = 1, HD = 32, H_RING = 16, CONV_RING = 16,
              QKV = 2, DV_EXTRA = 4096, TOPK_MAX = 32, MODE_PREFILL = 1, CTX = @CTX@;
typedef unsigned short __half;
struct float2 { float x, y; };
struct Ctl { int n, tok[MAXD], dn_c, mtp_valid, n_out, out[MAXD], n_acc, nd_prod; };
struct Mat { int N; };
struct ModelW { Mat head_d; const int * draft_ids; };
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKCancelled : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKStats { long long cycles = 0; };
struct MKImage { int pos, nx, ny; const float * embd; };
typedef int cudaError_t;
typedef int cudaStream_t;
typedef void * cudaEvent_t;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
#define CK(x) (void) (x)
static std::map<const void *, size_t> SIZE; // (the device buffers a memset takes: their size here, not the model's)
static int cudaMemset(void * p, int v, size_t n) { return memset(p, v, SIZE.count(p) ? std::min(n, SIZE[p]) : n), 0; }
static int cudaMemsetAsync(void * p, int v, size_t n) { return cudaMemset(p, v, n); }
static int cudaMemcpy(void * d, const void * s, size_t n, int) { return memcpy(d, s, n), 0; }
static int cudaMemcpyAsync(void * d, const void * s, size_t n, int, int) { return memcpy(d, s, n), 0; }
static int cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
static int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, int) { return 0; }
static int cudaGetLastError() { return 0; }
static ModelW cWdev;
static bool no_rope = false; // (there is no host memory for the RoPE table)
namespace mkl {
static int set_cW(const void * s, size_t n, size_t off) { return memcpy(reinterpret_cast<char *>(&cWdev) + off, s, n), 0; }
static int set_cW_async(const void * s, size_t n, size_t off, int, int) { return set_cW(s, n, off); }
static void k_ring_refill(int a, int b); // (rows from the low-bit main buffer: not the ones the prefill stored)
}
static int att_cap_T(int, int T) { return T; }
@COPY@
@IDS@
static u32 mix(u64 a, u64 b) {
    u64 h = (a ^ 0x9e3779b97f4a7c15ull) * 0xbf58476d1ce4e5b9ull + b;
    h ^= h >> 29;
    h *= 0x94d049bb133111ebull;
    return (u32) (h >> 32);
}
struct MKEngine {
    struct Impl {
        ModelW hw{};
        struct {
            int ctx = CTX, kvwin = 0, kvrc = 0;
            float *dstate = nullptr, *conv = nullptr, *h_hist = nullptr;
            const float2 * rope = nullptr;
            Ctl * ctl = nullptr;
            int * cnt = nullptr;
            float * logits = nullptr;
            unsigned short * pcnt = nullptr;
        } hb;
        struct { int cap = @CAP@; } hp;
        int ctx = CTX;
        Ctl hctl{};
        std::vector<int> seq;
        CopyIndex cix;
@SPAN@
        std::vector<Span> spans, rope_spans;
        std::vector<float2> rope_base;
        struct { bool on = false; int lo = 0, hi = 0; } rope_win; // (MK_ROPE_WIN=0; tests/test_rope_table.py has the window)
        std::vector<const float *> emb_src;
        static std::vector<float2> rope_table(int rows) { // (each row its own: tests/test_rope_table.py has the angles)
            if (no_rope) throw std::bad_alloc();
            std::vector<float2> t((size_t) rows * 32);
            for (int p = 0; p < rows; p++)
                for (int i = 0; i < 32; i++) t[(size_t) p * 32 + i] = {(float) p, (float) (i + 1)};
            return t;
        }
        void rope_sync();
        void spans_cut(int len);
        void rope_own_check() const {}
        void emb_reserve() {}
@CKCONST@
        static constexpr size_t CK_SL = 4, CK_CL = (size_t) CONV_RING * QKV;
        static constexpr size_t CK_NS = 48 * CK_SL, CK_NC = 48 * CK_CL, CK_NH = (size_t) H_RING * D;
@CKSLOT@
@SNAP@
        unsigned long long ck_wgen = 0;
        std::vector<CkSlot> ck;
        bool exact = false, exact_off_grid = false, memlog = false;
@RINGSIDE@
        std::vector<RingSide> rsides[N_ATT_SLOTS];
        size_t ring_bytes_ck = 0;
        cudaEvent_t rs_ev[N_ATT_SLOTS] = {}, rs_ev_pf = 0, rs_ev_done = 0;
        bool rs_busy = false;
@RINGVB@
@RINGSB@
        double ck_ms = 0;
        cudaStream_t ck_st = 1, ck_sv = 2;
        cudaEvent_t ck_ev_src = 0, ck_ev_sv = 0, ck_ev_scr = 0, ck_ev_grp[CK_NG] = {};
        bool ck_scr_busy = false;
        int ck_direct = -1, ck_rs_slot = -1, ck_rs_src = -1, ck_rs_next = CK_NG;
@CKCHUNK@
        std::vector<CkChunk> ck_plan;
        int stg_n = 4;
        int ring_grp[N_ATT_SLOTS] = {1, CK_NG - 1};
        void ck_scr_guard();
        void ck_guard_state();
        void ring_snap_begin(int sn, const int * ss);
        void ring_snap_guard();
        void ck_issue_restore();
        void ck_wait_restore(int dl = -1);
@SAVEDECL@
        void ck_restore(int si);
        int kv_top = 0;
        void ring_rewind(int P);
        int ck_find(int pos) const;
        int pin_max = 2;
        unsigned pin_clock = 0, pin_stamp = 0;
        std::vector<int> pin_req;
        int pin_count() const;
        int pin_slot(int P) const;
        void pin_set(int si, unsigned t);
        std::vector<int> ck_assign(const std::vector<int> & want, int keep, int E, const std::vector<char> & wpin = {});
        std::vector<int> ck_positions(const std::vector<int> & cks, int exact, int n0, int hend, const std::vector<int> & pins = {},
                                      std::vector<char> * vpin = nullptr);
        void stg_drain() {}
        // (no side request, no parked copies here: tests/test_ck_pool.py, tests/test_park_copies.py)
        bool sw_on = false;
        struct SwCk { bool pin; };
        std::vector<SwCk> sw_ck;
        bool sw_ck_held(int) const { return false; }
        bool sw_ck_take(int) { return true; }
        bool ck_kept(int) const { return false; }
        void sw_need(int, bool = false) {}
        std::vector<int> dv_ids;
        std::vector<uint8_t> dv_in;
        static constexpr int DV_WORDS = DV_EXTRA - 1, DV_FREE = 512;
        struct { int newest = 1, feed = 0; } pol;
        struct DvWord { int at, id; };
        std::vector<DvWord> dv_wait;
        std::vector<int> dv_fed;
        int dv_base = 0;
        bool dv_told = false;
        int *dv_pin = nullptr, *dv_dev = nullptr, *dv_nw = nullptr;
        bool dv_add(const int * toks, size_t n);
        void dv_reply(const int * toks, size_t n, const float2 * cand, int T);
        void dv_reset();
        void dv_rebuild(int n, const std::vector<Span> & sp, bool full = false);
        void dv_truncate(size_t n);
        std::atomic<int> pf_cancel{0}, pf_from{0}, pf_to{0}, pf_pos{0};
        bool pf_cancelled = false, pf_dirty = false, pf_mid = false;
        int pf_stop = 0;
        int live = -1; // (0: as if a parallel slot's state were in these members)
        void own_live() {}
        std::string st_dir;
        int st_how = 0;
        void st_name(const std::vector<int> &, std::string &, std::string &) {}
        bool st_load(const std::string &, const std::string &, int) { return false; }
        void st_save(const std::string &, const std::string &, int) {}
        int fault_at = 0, fault_seen = 0;
        bool fault_now = false;
        bool pen = false, pcnt_dirty = false;
        int resp0 = 0;
        void lend_fed(int, int, bool) {} // (tests/test_slot_share.py)
        void pcnt_clear();
        void pcnt_recount();
        int nd_avail = 0, ndraft = 0, last_acc = 0, demoted = 0;
        bool all_acc = false, stale_replay = false, stale_pcnt = false, live_void = false;
        void live_ok(const char *) const {}
        int depth_top(int) const { return 3; }
        void launch(int mode, int T, int last, int score = 0);
        void logits_alloc() {}
        void pf_run(const std::vector<int> & toks, int n0, std::vector<int> * pred, const void * sink, int first,
                    const std::vector<Snap> * snaps, const int * erow);
        void row(int p, const u32 * x, int nx, u32 salt);
        void reset();
    };
    Impl * p_ = nullptr;
    MKStats stats;
    int prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact, const std::vector<MKImage> & images_in);
    bool rewind_to(int pos);
    void reset();
    void truncate(int len);
    using LogitSink = std::function<void(int, int, const float *)>;
    void score_logits(const std::vector<int> & tokens, int mk_from, int first, const LogitSink & sink, const std::vector<MKImage> & images);
};
@FEED@
@FUNCS@

// ---- the stand-in model: the device's buffers and one row's work ----
static std::vector<float> DST, CONV, HH;
static std::vector<float2> ROPE;
static std::vector<u32> KV, MTPKV;                  // (one word per position)
static std::vector<char> RQ[N_ATT_SLOTS], RS[N_ATT_SLOTS]; // (the window rings: values, scales)
static std::vector<std::vector<char>> HOST;         // (the checkpoint slots' pinned blocks)
static std::vector<int> DV, DVP;
static std::vector<float> LOGITS;
static std::vector<unsigned short> PCNT; // (the penalty counts)
static Ctl CTL;
static int CNT[4];
static MKEngine::Impl * I = nullptr;
static MKEngine E;
static int cancel_chunk = -1; // (the flag is set before this chunk of the next prefill: -1 never)
static std::string msg;
static u32 word(const float & f) {
    u32 v;
    memcpy(&v, &f, 4);
    return v;
}
static void put(float & f, u32 v) { memcpy(&f, &v, 4); }
static u32 rope_word(int p) {
    u32 h = 7;
    for (int i = 0; i < 32; i++) h = mix(h, mix(word(ROPE[(size_t) p * 32 + i].x), word(ROPE[(size_t) p * 32 + i].y)));
    return h;
}
static void ring_row(int p, u32 v) {
    if (!I->hb.kvrc) return;
    const size_t r = (size_t) (p % I->hb.kvrc);
    for (int s = 0; s < N_ATT_SLOTS; s++) {
        for (int b = 0; b < HD; b++) RQ[s][r * HD + b] = (char) mix(v, s * 100 + b);
        RS[s][r * 2] = (char) mix(v, s + 50), RS[s][r * 2 + 1] = (char) mix(v, s + 60);
    }
}
static void mkl::k_ring_refill(int a, int b) {
    for (int p = a; p < b; p++) ring_row(p, KV[p] ^ 0xdead);
}
void MKEngine::Impl::row(int p, const u32 * x, int nx, u32 salt) {
    u32 in = mix(salt, rope_word(p));
    for (int i = 0; i < nx; i++) in = mix(in, x[i]);
    if (p > 0) MTPKV[p] = mix(in, word(HH[(size_t) ((p - 1) % H_RING) * D])); // (the hidden state before the row)
    else MTPKV[p] = in;
    for (int k = 1; k <= 3 && k <= p; k++) in = mix(in, word(CONV[(size_t) ((p - k) % CONV_RING) * QKV])); // (3 rows back)
    for (size_t l = 0; l < CK_NS; l++) put(DST[l], mix(word(DST[l]), in + l));
    for (size_t l = 0; l < 48; l++)
        for (int q = 0; q < QKV; q++) put(CONV[l * CK_CL + (size_t) (p % CONV_RING) * QKV + q], mix(in, l * 10 + q));
    for (int j = 0; j < D; j++) put(HH[(size_t) (p % H_RING) * D + j], mix(word(DST[1]), j));
    KV[p] = mix(word(DST[2]), in);
    ring_row(p, KV[p]);
}
// (prefill mode: rows n .. n + T - 1; last: the first reply token; score 2: each row's logits, here one word of them)
void MKEngine::Impl::launch(int, int T, int last, int score) {
    ck_wait_restore();
    ck_guard_state();
    ring_snap_guard();
    Ctl & c = CTL;
    for (int t = 0; t < T; t++) {
        const u32 x = (u32) c.tok[t];
        row(c.n + t, &x, 1, 0x5a5a);
        if (score == 2) put(LOGITS[(size_t) t * VOCAB], mix(word(DST[3]), 2) >> 2); // (a finite float)
    }
    kv_top = std::max(kv_top, c.n + T);
    c.n += T;
    c.dn_c = c.mtp_valid = c.n;
    if (last) c.out[0] = (int) (mix(word(DST[3]), 1) % VOCAB);
    if (last && pen) hb.pcnt[c.out[0]]++, pcnt_dirty = true;
}
// pf_run as MKEngine::prefill sees it: chunks of hp.cap, the checkpoints on the way, the stop at a chunk boundary (its lines)
void MKEngine::Impl::pf_run(const std::vector<int> & toks, int n0, std::vector<int> * pred, const void * sink, int,
                            const std::vector<Snap> * snaps, const int * erow) {
    const int kv_top0 = kv_top, N = (int) toks.size(), cap = hp.cap;
    kv_top = std::max(kv_top, n0 + N);
    pf_cancelled = false;
    ck_scr_guard();
    ck_guard_state();
    for (int c0 = 0; c0 < N; c0 += cap) {
        if (c0 / cap == cancel_chunk) pf_cancel.store(1);
@STOP@
        const int T = std::min(cap, N - c0), n = n0 + c0;
        ck_wait_restore();
        ring_snap_guard();
        if (snaps)
            for (const Snap & q : *snaps)
                if (q.pos > n && q.pos <= n + T) ck[q.slot].ring_ok = false;
        for (int t = 0; t < T; t++) {
            const int r = erow ? erow[c0 + t] : -1;
            u32 x[D] = {(u32) toks[c0 + t]};
            if (r >= 0) memcpy(x, emb_src[(size_t) r], sizeof x);
            row(n + t, x, r >= 0 ? D : 1, exact ? 0 : (u32) (n0 * 7919 + n0 + N)); // (else: where the prefill starts and ends)
            if (snaps)
                for (const Snap & q : *snaps)
                    if (q.pos == n + t + 1) {
                        CkSlot & s = ck[q.slot];
                        memcpy(s.dstate, hb.dstate, CK_NS * 4), memcpy(s.conv, hb.conv, CK_NC * 4), memcpy(s.hhist, hb.h_hist, CK_NH * 4);
                        for (int a = 0; a < N_ATT_SLOTS && s.ring; a++)
                            for (const RingSide & g : rsides[a])
                                memcpy(s.ring + g.off, g.q, ring_vb()), memcpy(s.ring + g.off + ring_vb(), g.s, ring_sb());
                        s.ring_ok = s.ring != nullptr;
                    }
        }
    }
    if (snaps)
        for (const Snap & q : *snaps) ck[q.slot].pending = true;
}

// ---- the calls ----
// an engine: MK_EXACT or not, window rings or not, checkpoint slots, a draft vocabulary of 10 ids, staging slots (< 2: no
// checkpoint inside a prefill)
EXPORT void mkt_open(int exact, int rings, int nck, int stg_n) {
    no_rope = false;
    delete I;
    I = new MKEngine::Impl;
    E = MKEngine{};
    E.p_ = I;
    I->exact = exact != 0;
    I->stg_n = stg_n;
    using P = MKEngine::Impl;
    DST.assign(P::CK_NS, 0.f), CONV.assign(P::CK_NC, 0.f), HH.assign(P::CK_NH, 0.f);
    KV.assign(CTX, 0), MTPKV.assign(CTX, 0);
    ROPE = P::rope_table(CTX);
    memset(&CTL, 0, sizeof CTL);
    I->hb.dstate = DST.data(), I->hb.conv = CONV.data(), I->hb.h_hist = HH.data();
    I->hb.rope = ROPE.data(), I->hb.ctl = &CTL, I->hb.cnt = CNT;
    LOGITS.assign((size_t) MAXT * VOCAB, 0.f), I->hb.logits = LOGITS.data();
    PCNT.assign(VOCAB, 0), I->hb.pcnt = PCNT.data();
    SIZE.clear();
    SIZE[DST.data()] = DST.size() * 4, SIZE[HH.data()] = HH.size() * 4;
    if (rings) {
        I->hb.kvwin = 1, I->hb.kvrc = @KVRC@;
        for (int s = 0; s < N_ATT_SLOTS; s++) {
            RQ[s].assign(I->ring_vb(), 0), RS[s].assign(I->ring_sb(), 0);
            if (!exact) continue;
            I->rsides[s].push_back({reinterpret_cast<int8_t *>(RQ[s].data()), reinterpret_cast<__half *>(RS[s].data()), I->ring_bytes_ck});
            I->ring_bytes_ck += I->ring_vb() + I->ring_sb();
        }
    }
    HOST.clear();
    HOST.reserve((size_t) 2 * nck);
    I->ck.resize(nck);
    for (auto & s : I->ck) {
        HOST.emplace_back((P::CK_NS + P::CK_NC + P::CK_NH) * 4, 0x55);
        s.mem = HOST.back().data();
        s.dstate = static_cast<float *>(s.mem), s.conv = s.dstate + P::CK_NS, s.hhist = s.conv + P::CK_NC;
        if (I->ring_bytes_ck) HOST.emplace_back(I->ring_bytes_ck, 0x55), s.ring = HOST.back().data();
    }
    I->pin_max = std::min(2, nck / 4);
    I->dv_base = 10;
    DV.assign(10 + DV_EXTRA + 1, -1), DVP.assign(10 + DV_EXTRA + 1, -1);
    I->dv_in.assign(VOCAB, 0);
    for (int i = 0; i < 10; i++) I->dv_ids.push_back(i), I->dv_in[i] = 1, DV[i] = i;
    I->dv_dev = DV.data(), I->dv_pin = DVP.data();
    I->hw.draft_ids = DV.data(), I->hw.head_d.N = 10;
    cWdev = I->hw;
    cancel_chunk = -1;
}
// a prefill: images im (pos, nx, ny each) with their rows end to end in embd; mid: rows only (Impl::pf_mid); stop: the chunk
// before which the cancel flag is set (-1: none). The first token, -1 (mid), -2 stopped, -3 another error
EXPORT int mkt_prefill(const int * t, int n, const int * cks, int nc, int ck_exact, const int * im, int ni, const float * embd,
                       const int * pins, int np, int mid, int stop) {
    std::vector<MKImage> v;
    for (int i = 0; i < ni; i++) {
        v.push_back({im[3 * i], im[3 * i + 1], im[3 * i + 2], embd});
        embd += (size_t) im[3 * i + 1] * im[3 * i + 2] * D;
    }
    I->pin_req.assign(pins, pins + np), I->pin_stamp = ++I->pin_clock;
    I->pf_mid = mid != 0;
    cancel_chunk = stop;
    int r;
    try {
        r = E.prefill(std::vector<int>(t, t + n), std::vector<int>(cks, cks + nc), ck_exact, v);
    } catch (const MKCancelled & e) {
        msg = e.what(), r = -2;
    } catch (const std::exception & e) {
        msg = e.what(), r = -3;
    }
    I->pf_mid = false;
    if (I->pf_cancel.load()) msg = "the cancel flag stayed set", r = -4;
    return r;
}
// score_logits of n tokens (the ones before mk_from batched), the cancel flag set before chunk `stop` of its batched part:
// out[p - first] the logits' word at p (0: none given); returns the positions given, -2 stopped, -3 another error
EXPORT int mkt_score(const int * t, int n, int mk_from, int first, int stop, u32 * out) {
    cancel_chunk = stop;
    int got = 0;
    try {
        E.score_logits(std::vector<int>(t, t + n), mk_from, first, [&](int p, int k, const float * l) {
            for (int i = 0; i < k; i++) out[p + i - first] = word(l[(size_t) i * VOCAB]);
            got += k;
        }, {});
    } catch (const MKCancelled & e) {
        msg = e.what(), got = -2;
    } catch (const std::exception & e) {
        msg = e.what(), got = -3;
    }
    if (I->pf_cancel.load()) msg = "the cancel flag stayed set", got = -4;
    return got;
}
EXPORT void mkt_cancel() { I->pf_cancel.store(1); }
EXPORT void mkt_no_rope(int on) { no_rope = on != 0; }
EXPORT void mkt_stopped() { I->pf_cancelled = true; } // (as a pf_run that was stopped and then failed in its last wait)
EXPORT const char * mkt_msg() { return msg.c_str(); }
EXPORT int mkt_rewind(int pos) { return E.rewind_to(pos); }
EXPORT void mkt_reset() { E.reset(); }
EXPORT void mkt_live(int k) { I->live = k; }
EXPORT void mkt_stats(int cycles) { E.stats.cycles = cycles; }
EXPORT int mkt_cycles() { return (int) E.stats.cycles; }
EXPORT void mkt_reply(int n) { // (n tokens emitted and processed by the decode kernels, one more emitted)
    for (int k = 0; k < n; k++) {
        CTL.tok[0] = I->seq.back();
        I->launch(MODE_PREFILL, 1, 1);
        I->seq.push_back(CTL.out[0]);
        I->dv_reply(&I->seq.back(), 1, nullptr, 1);
    }
    I->hctl = CTL;
}
// tokens emitted as accepted drafts: in the sequence and the counts, their rows not committed
EXPORT void mkt_emit(const int * t, int n) {
    I->seq.insert(I->seq.end(), t, t + n);
    for (int k = 0; k < n && I->pen; k++) I->hb.pcnt[t[k]]++;
}
EXPORT void mkt_penalty(int on) { I->pen = on != 0; }
EXPORT int mkt_count(int t) { return PCNT[t]; }
// mk_feed: the n tokens from position len on; the token that follows, or -3
EXPORT int mkt_feed(int len, const int * t, int n) {
    const std::vector<int> v(t, t + n);
    int r;
    try {
        mkfeed::toks() = &v; // (as mk_feed does it: set for both calls)
        E.truncate(len);
        r = E.prefill(v, {}, -1, {});
    } catch (const std::exception & e) {
        msg = e.what(), r = -3;
    }
    mkfeed::toks() = nullptr;
    return r;
}
EXPORT int mkt_n() { return I->hctl.n == CTL.n ? CTL.n : -1; } // (a step needs the sequence to end one past it)
EXPORT int mkt_seq(int * out) { return std::copy(I->seq.begin(), I->seq.end(), out), (int) I->seq.size(); }
// the checkpoints: position, pinned, and whether the slot's ctl and rings are what a restore needs
EXPORT int mkt_cks(int * out) {
    int n = 0;
    for (const auto & s : I->ck)
        if (s.pos >= 0) {
            out[3 * n] = s.pos, out[3 * n + 1] = s.pin;
            out[3 * n++ + 2] = s.ctl.dn_c == s.pos && s.ctl.mtp_valid == s.pos && s.ring_ok == (I->ring_bytes_ck > 0);
        }
    return n;
}
// what the next prefill reads (a restore still to be issued counts as done), as text: the counters, then hashes of the KV rows,
// the MTP's, the window rings' rows, the recurrent state, the conv and h rings, the RoPE table, the images, the draft list
EXPORT const char * mkt_state() {
    static std::string s;
    I->ck_wait_restore();
    const auto h = [](const void * p, size_t n) {
        u32 v = 1;
        for (size_t i = 0; i < n; i++) v = mix(v, static_cast<const unsigned char *>(p)[i]);
        return std::to_string(v) + " ";
    };
    const int n = CTL.dn_c;
    s = "n " + std::to_string(n) + " mtp " + std::to_string(CTL.mtp_valid) + " host " +
        std::to_string(I->hctl.dn_c == n && I->hctl.mtp_valid == CTL.mtp_valid) + " kv " + h(KV.data(), (size_t) n * 4) + "mtpkv " +
        h(MTPKV.data(), (size_t) n * 4) + "rings ";
    if (I->hb.kvrc)
        for (int q = 0; q < N_ATT_SLOTS; q++) {
            u32 v = 1;
            for (int p = std::max(0, n - I->hb.kvrc); p < n; p++) {
                const size_t r = (size_t) (p % I->hb.kvrc);
                for (int b = 0; b < HD; b++) v = mix(v, (unsigned char) RQ[q][r * HD + b]);
                v = mix(v, (unsigned char) RS[q][r * 2] * 256 + (unsigned char) RS[q][r * 2 + 1]);
            }
            s += std::to_string(v) + " ";
        }
    s += "state " + h(DST.data(), DST.size() * 4) + "conv " + h(CONV.data(), CONV.size() * 4) + "h " + h(HH.data(), HH.size() * 4) +
         "rope " + h(ROPE.data(), ROPE.size() * sizeof(float2)) + "images";
    for (const auto & q : I->spans) s += " " + std::to_string(q.pos) + ":" + std::to_string(q.nx) + "x" + std::to_string(q.ny);
    const int nd = cWdev.head_d.N;
    s += " dv " + std::to_string(nd) + " " + h(DV.data(), (size_t) nd * 4) +
         (nd == (int) I->dv_ids.size() && std::equal(I->dv_ids.begin(), I->dv_ids.end(), DV.begin()) ? "" : "host list differs");
    return s.c_str();
}
'''


def _src(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _cut(path, head):
    """the definition (or block) starting at the line `head` begins in ROOT / path, through its closing brace"""
    src = _src(path)
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_prefill_cancel.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _line(path, pattern):
    m = re.findall(pattern, _src(path), re.M)
    if len(m) != 1:
        raise LookupError(f"{path}: {pattern!r}: {len(m)} matches: update tests/test_prefill_cancel.py")
    return m[0]


def _prefill():
    """MKEngine::prefill with images, its function-try-block's handlers included (to the first brace alone on a line)"""
    src = _src("engine.cu")
    i = src.index("\nint MKEngine::prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact,\n")
    return src[i + 1:src.index("\n}\n", i) + 3]


POOL = ("void MKEngine::Impl::ck_scr_guard() {", "void MKEngine::Impl::ck_guard_state() {",
        "void MKEngine::Impl::ring_snap_begin(int sn, const int * ss) {", "void MKEngine::Impl::ring_snap_guard() {",
        "void MKEngine::Impl::ck_issue_restore() {", "void MKEngine::Impl::ck_wait_restore(int dl) {",
        "void MKEngine::Impl::ck_save_end(", "void MKEngine::Impl::ck_restore(int si) {", "void MKEngine::Impl::ring_rewind(int P) {",
        "int MKEngine::Impl::ck_find(int pos) const {", "int MKEngine::Impl::pin_count() const {",
        "int MKEngine::Impl::pin_slot(int P) const {", "void MKEngine::Impl::pin_set(int si, unsigned t) {",
        "std::vector<int> MKEngine::Impl::ck_assign(")
CORE = ("void MKEngine::Impl::rope_sync() {", "void MKEngine::Impl::spans_cut(int len) {",
        "bool MKEngine::Impl::dv_add(const int * toks, size_t n) {",
        "void MKEngine::Impl::dv_reply(const int * toks, size_t n, const float2 * cand, int T) {",
        "void MKEngine::Impl::dv_reset() {", "static bool dv_pick(std::vector<int> & text, ",
        "void MKEngine::Impl::dv_rebuild(int n, const std::vector<Span> & sp, bool full) {",
        "void MKEngine::Impl::dv_truncate(size_t n) {", "void MKEngine::Impl::reset() {", "void MKEngine::reset() {",
        "bool MKEngine::rewind_to(int pos) {", "void MKEngine::truncate(int len) {", "void MKEngine::Impl::pcnt_clear() {",
        "void MKEngine::Impl::pcnt_recount() {")


def _tu():
    impl = "engine_impl.h"
    parts = {
        "@COPY@": re.sub(r"(?m)^#pragma once.*$", "", _src("copy_index.h")),
        "@IDS@": _cut(impl, "inline void check_ids("),
        "@SPAN@": _cut(impl, "    struct Span {") + ";",
        "@CKCONST@": (_line(impl, r"^    static constexpr int CK_NG = .*$") + "\n" + _line(impl, r"^    static constexpr int ck_gb\[.*$")),
        "@CKSLOT@": _cut(impl, "    struct CkSlot {") + ";",
        "@SNAP@": _line(impl, r"^    struct Snap \{.*$"),
        "@RINGSIDE@": _line(impl, r"^    struct RingSide \{.*$"),
        "@RINGVB@": _line(impl, r"^    size_t ring_vb\(\) const \{.*$"),
        "@RINGSB@": _line(impl, r"^    size_t ring_sb\(\) const \{.*$"),
        "@CKCHUNK@": _line(impl, r"^    struct CkChunk \{.*$"),
        "@SAVEDECL@": _line(impl, r"^    void ck_save_end\(.*;$"),
        "@STOP@": _cut("prefill_host.cu", "        if (c0 > 0 && !pred && !sink && pf_cancel.load("),
        "@FEED@": _cut("engine.cu", "namespace mkfeed {"),
        "@FUNCS@": "\n".join([_cut("ck_pool.cu", h) for h in POOL] + [_cut("engine.cu", h) for h in CORE] +
                             [_cut("prefill_host.cu", "std::vector<int> MKEngine::Impl::ck_positions("), _prefill(),
                              _cut("engine.cu", "void MKEngine::score_logits(const std::vector<int> & tokens, int mk_from, int first, "
                                                "const LogitSink & sink,\n")]),
    }
    t = TU
    for k, v in parts.items():
        t = t.replace(k, v)
    return t.replace("@CTX@", str(CTX)).replace("@VOCAB@", str(VOCAB)).replace("@CAP@", str(CAP)).replace("@KVRC@", str(KVRC))


def _ints(v):
    return (ctypes.c_int * max(1, len(v)))(*v)


class Prompt:
    """token ids and images [(pos, nx, ny, seed)]: an image's positions hold a placeholder id, its rows come from its seed"""

    def __init__(self, toks, images=()):
        self.toks, self.images = list(toks), list(images)

    def upto(self, n):
        return Prompt(self.toks[:n], [im for im in self.images if im[0] < n])

    @staticmethod
    def make(rng, n, images=()):
        toks = [rng.randrange(10, 900) for _ in range(n)]
        for p, nx, ny, _ in images:
            toks[p:p + nx * ny] = [999] * (nx * ny)
        return Prompt(toks[:n], images)


STOPPED, ERROR = -2, -3


class PrefillCancel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-pfcancel-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "pfcancel.cpp")
        src.write_text(_tu(), encoding="utf-8")
        lib = Path(cls.dir, "pfcancel.dll" if os.name == "nt" else "pfcancel.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)
        cls.L.mkt_state.restype = cls.L.mkt_msg.restype = ctypes.c_char_p
        cls.L.mkt_reset.restype = None  # (a void function: as an int it returns what a register holds)

    # ---- the library's calls ----
    def open(self, exact=1, rings=1, nck=8, stg_n=4):
        self.cfg = (exact, rings, nck, stg_n)
        self.L.mkt_open(*self.cfg)

    def feed(self, p, start=0, cks=(), ck_exact=-1, pins=(), mid=0, stop=-1):
        """prompt p's tokens from `start` on (the engine holds the ones before), with the images that reach past it"""
        toks = p.toks[start:]
        im = [i for i in p.images if i[0] + i[1] * i[2] > start]
        rows = []
        for pos, nx, ny, seed in im:
            rng = random.Random(seed)
            rows += [rng.random() for _ in range(nx * ny * 8)]
        return self.L.mkt_prefill(_ints(toks), len(toks), _ints(cks), len(cks), ck_exact, _ints([x for i in im for x in i[:3]]), len(im),
                                  (ctypes.c_float * max(1, len(rows)))(*rows), _ints(pins), len(pins), mid, stop)

    def state(self):
        return self.L.mkt_state().decode()

    def seq(self):
        a = (ctypes.c_int * CTX)()
        return list(a[:self.L.mkt_seq(a)])

    def cks(self):
        """{position: pinned}, every slot checked for what a restore needs"""
        a = (ctypes.c_int * 200)()
        n = self.L.mkt_cks(a)
        self.assertTrue(all(a[3 * i + 2] for i in range(n)) or not self.cfg[0], "a checkpoint's control block or rings")
        return {a[3 * i]: a[3 * i + 1] for i in range(n)}

    def fresh(self, p, **kw):
        """(first token, state) of p in a new engine"""
        cfg = self.cfg
        self.L.mkt_open(*cfg)
        r = self.feed(p, **kw)
        self.assertGreaterEqual(r, -1, self.L.mkt_msg())
        return r, self.state()

    def stopped(self, before, p, stop, cks, start=0, reply=0, **kw):
        """a new engine that ran `before` (a list of (prompt, cks)) and a reply, resumed p at the newest checkpoint <= start and
        was stopped there before chunk `stop`: that position"""
        self.L.mkt_open(*self.cfg)
        for q, c in before:
            self.assertGreaterEqual(self.feed(q, cks=c), 0, self.L.mkt_msg())
            self.L.mkt_reply(reply)
        at = max((c for c in self.cks() if c <= start), default=0)
        if at:
            self.assertEqual(self.L.mkt_rewind(at), 1)
        else:
            self.L.mkt_reset()
        r = self.feed(p, at, cks=cks, stop=stop, **kw)
        self.assertEqual(r, STOPPED, self.L.mkt_msg())
        return at

    IMAGES = {
        "text": [],
        "an image before, across and after the stops": [(40, 5, 8, 1), (300, 12, 15, 2), (700, 6, 6, 3)],
        "images side by side": [(100, 9, 9, 4), (181, 20, 14, 5), (461, 1, 30, 6)],
    }

    # ---- the cancel flag ----
    def test_a_refused_prompt_ends_its_cancel(self):
        self.open()
        p = Prompt.make(random.Random(3), 600)
        full = self.fresh(p)
        for toks in ([], p.toks * 6, [5, VOCAB]):  # (no token, past the context, an id outside the vocabulary)
            self.L.mkt_open(*self.cfg)
            self.L.mkt_cancel()
            self.assertEqual(self.feed(Prompt(toks)), ERROR, self.L.mkt_msg())
            self.assertEqual(self.feed(p), full[0], self.L.mkt_msg())
            self.assertEqual(self.state(), full[1])

    def score(self, toks, mk_from, first, stop=-1):
        out = (ctypes.c_uint32 * max(1, len(toks) - first))()
        r = self.L.mkt_score(_ints(toks), len(toks), mk_from, first, stop, out)
        return r, list(out)

    def test_a_stopped_score_logits_says_so(self):
        self.open()
        p = Prompt.make(random.Random(4), 700)
        n, want = self.score(p.toks, 512, 600)
        self.assertEqual((n, 0 in want), (100, False), self.L.mkt_msg())
        for stop in (1, 2, 3):
            self.assertEqual(self.score(p.toks, 512, 600, stop), (STOPPED, [0] * 100))  # (no logits after missing rows)
            self.assertIn(f"score_logits cancelled at {stop * CAP}; the sequence is empty", self.L.mkt_msg().decode())
            self.assertEqual((self.seq(), self.L.mkt_n()), ([], 0))
            self.assertEqual(self.score(p.toks, 512, 600), (100, want))

    def test_a_score_logits_without_a_batched_part_is_not_stopped_by_an_earlier_prefill(self):
        self.open()
        p = Prompt.make(random.Random(4), 40)
        want = self.score(p.toks, 0, 0)
        self.assertEqual(want[0], 40, self.L.mkt_msg())
        self.L.mkt_stopped()
        self.assertEqual(self.score(p.toks, 0, 0), want, self.L.mkt_msg())

    # ---- a feed into a running reply ----
    def test_a_feed_does_not_depend_on_what_the_last_cycle_committed(self):
        """mk_feed after 5 of 9 emitted tokens: rows, state, draft list and next token are the same whether 0 to 5 of them were
        committed (the rest accepted drafts, with 4 more behind the cut); no checkpoint; the penalty counts are the kept, the
        fed and the next token's"""
        line = [700, 701, 702, 703, 701, 704, 705]
        for exact in (1, 0):
            p, want = Prompt.make(random.Random(21), 700), None
            self.open(exact=exact, rings=exact)
            self.assertGreaterEqual(self.feed(p, cks=[256]), 0, self.L.mkt_msg())
            self.L.mkt_reply(8)
            reply = self.seq()[700:]
            self.assertEqual(len(reply), 9)
            for committed in range(6):
                self.open(exact=exact, rings=exact)
                self.L.mkt_penalty(1)
                self.feed(p, cks=[256])
                cks = self.cks()
                self.L.mkt_reply(committed)
                rest = reply[committed + 1:] + [11, 12]
                self.L.mkt_emit(_ints(rest), len(rest))
                r = self.L.mkt_feed(705, _ints(line), len(line))
                self.assertEqual(self.seq(), p.toks + reply[:5] + line + [r], self.L.mkt_msg())
                got = r, self.state(), [self.L.mkt_count(t) for t in range(VOCAB)]
                want = want or got
                self.assertEqual(got, want, (exact, committed))
                self.assertEqual(self.cks(), cks)
                counted = reply[:5] + line + [r]
                self.assertEqual(got[2], [counted.count(t) for t in range(VOCAB)])
            self.assertEqual(self.L.mkt_feed(703, _ints(line), 1), ERROR)  # (behind the committed position)

    def test_a_refused_feed_leaves_the_reply_as_it_is(self):
        """an id outside the vocabulary, or no room in the context: the tokens behind the cut are still there"""
        p = Prompt.make(random.Random(22), CTX - 15)
        self.open()
        self.assertGreaterEqual(self.feed(p), 0, self.L.mkt_msg())
        self.L.mkt_emit(_ints([11, 12, 13, 14]), 4)
        seq, state, at = self.seq(), self.state(), CTX - 12  # (two of the five emitted tokens stay)
        for line, why in (([1, VOCAB, 2], b"out of range"), ([1, -1], b"out of range"), ([1, 2, 3, 4, 5], b"exceed the context")):
            self.assertEqual(self.L.mkt_feed(at, _ints(line), len(line)), ERROR)
            self.assertIn(why, self.L.mkt_msg())
            self.assertEqual((self.seq(), self.state()), (seq, state), line)
        r = self.L.mkt_feed(at, _ints([1, 2, 3, 4]), 4)
        self.assertEqual(self.seq(), seq[:at] + [1, 2, 3, 4, r], self.L.mkt_msg())

    # ---- the decode counters ----
    def test_a_slots_reset_leaves_the_own_sequences_counters(self):
        self.open()
        self.L.mkt_stats(7)
        self.L.mkt_live(0)
        self.L.mkt_reset()  # (as slot_begin starts a slot from scratch)
        self.assertEqual(self.L.mkt_cycles(), 7)
        self.L.mkt_live(-1)
        self.L.mkt_reset()
        self.assertEqual(self.L.mkt_cycles(), 0)

    # ---- the first image ----
    def test_no_memory_for_the_first_images_rope_table_refuses_its_prompt_only(self):
        images = [(600, 5, 8, 1)]
        p = Prompt.make(random.Random(12), 900, images)
        for exact in (1, 0):
            def run(fail):
                self.open(exact=exact, rings=exact)
                self.assertGreaterEqual(self.feed(p.upto(500), cks=[256]), 0, self.L.mkt_msg())
                self.assertEqual(self.L.mkt_rewind(256), 1)
                if fail:
                    before = (self.seq(), self.state(), self.cks())
                    self.L.mkt_no_rope(1)
                    self.assertEqual(self.feed(p, 256, cks=[512]), ERROR)
                    self.L.mkt_no_rope(0)
                    self.assertNotIn("needs a reset", self.L.mkt_msg().decode())
                    self.assertEqual((self.seq(), self.state(), self.cks()), before)
                return self.feed(p, 256, cks=[512]), self.state()
            self.assertEqual(run(True), run(False))

    # ---- MK_EXACT ----
    def test_the_chunks_that_were_done_stay_as_a_prefill_of_them_leaves_them(self):
        for rings in (1, 0):
            for name, images in self.IMAGES.items():
                self.open(rings=rings)
                p = Prompt.make(random.Random(5), 900, images)
                full = self.fresh(p)
                for stop in range(1, (900 - 1 + CAP - 1) // CAP):
                    at = stop * CAP
                    with self.subTest(images=name, rings=rings, at=at):
                        self.stopped([], p, stop, [200, 256, 500, 512, 800])
                        self.assertEqual((self.seq(), self.L.mkt_n()), (p.toks[:at], at))  # (a step is refused: prefill first)
                        self.assertEqual(self.state(), self.state_at(p, at))
                        if not images:  # (what slot_prefill's chunks before a prompt's last leave: rows only, up to there)
                            self.assertEqual(self.state(), self.other().fresh(p.upto(at), mid=1)[1])
                        grid = [c // 32 * 32 for c in (200, 256, 500, 512, 800)]
                        self.assertEqual(sorted(self.cks()), sorted({c for c in grid if c <= at} | {at}))
                        # the rest from the live state
                        self.assertEqual((self.feed(p, at), self.state()), full)
                        # and from every checkpoint, the newest first
                        for ck in sorted({c for c in grid if c <= at} | {at}, reverse=True):
                            self.assertEqual(self.L.mkt_rewind(ck), 1)
                            self.assertEqual(self.state(), self.state_at(p, ck))
                            self.assertEqual((self.feed(p, ck), self.state()), full, f"from the checkpoint at {ck}")

    def state_at(self, p, at):
        """the state of p's first `at` positions: a prefill of all of p in another engine that saved a checkpoint there, gone
        back to it"""
        twin = self.other()
        self.assertGreaterEqual(twin.fresh(p, cks=[at])[0], 0)
        self.assertEqual(twin.L.mkt_rewind(at), 1)
        return twin.state()

    def other(self):
        """a second engine (a copy of the library with its own state), configured as this one"""
        if not hasattr(self, "twin"):
            path = Path(self.dir, f"twin_{id(self)}" + (".dll" if os.name == "nt" else ".so"))
            shutil.copy(next(q for q in Path(self.dir).iterdir() if q.stem == "pfcancel" and q.suffix in (".dll", ".so")), path)
            self.twin = PrefillCancel("open")
            self.twin.L = ctypes.CDLL(str(path))
            self.twin.L.mkt_state.restype = self.twin.L.mkt_msg.restype = ctypes.c_char_p
            self.addCleanup(unload, self.twin.L)
        self.twin.cfg = self.cfg
        return self.twin

    def test_a_follow_up_or_another_prompt_after_the_stop_is_answered_as_sent_fresh(self):
        rng = random.Random(9)
        for name, images in self.IMAGES.items():
            for trial in range(6):
                nck = rng.choice((1, 2, 4, 8))
                self.open(nck=nck, rings=trial % 2)
                images = [i for i in images if i[0] < 600]
                first = Prompt.make(rng, 700, images)
                # the conversation's next turn (its history up to `keep`), stopped, then a prompt that shares some of it
                keep = rng.choice((64, 330, 650))
                turn = Prompt(first.toks[:keep] + Prompt.make(rng, 900).toks, [i for i in images if i[0] + i[1] * i[2] <= keep])
                keep = keep if all(i in turn.images or i[0] >= keep for i in images) else min(i[0] for i in images if i not in turn.images)
                at = self.stopped([(first, [320, 640])], turn, rng.randint(1, 4), [512, 1024], start=keep, reply=3)
                n = len(self.seq())
                self.assertEqual(self.seq(), turn.toks[:n])
                self.assertTrue(n % CAP == at % CAP and n in self.cks(), (n, at, self.cks()))
                for share in (len(turn.toks), n + 40, n, n - 70):
                    share = min(share, len(turn.toks))
                    q = Prompt(turn.toks[:share] + Prompt.make(rng, 333).toks, turn.images)
                    ck = max((c for c in self.cks() if c <= min(share, n)), default=0)
                    if ck:
                        self.assertEqual(self.L.mkt_rewind(ck), 1)
                    else:
                        self.L.mkt_reset()
                    got = (self.feed(q, ck, cks=[ck + 200]), self.state())
                    twin = self.other()
                    self.assertEqual(got, twin.fresh(q), (name, trial, share, ck))
                    if nck >= 4 or not ck or ck in self.cks():  # (a smaller pool gives its slot to the new checkpoint)
                        self.assertEqual(self.L.mkt_rewind(ck) if ck else self.L.mkt_reset() or 1, 1)

    def test_pins_and_a_pool_of_one_slot(self):
        self.open(nck=8)
        p = Prompt.make(random.Random(3), 900)
        self.stopped([], p, 3, [], pins=[200, 600])
        self.assertEqual(self.cks(), {192: 1, 384: 0})  # (the pin at 600 was not reached: the next prefill's request saves it)
        self.open(nck=1)
        self.stopped([], p, 3, [256])
        self.assertEqual(self.cks(), {384: 0})  # (one slot: the stop's own)

    def test_a_parallel_slot_goes_on_from_its_state(self):
        # (its pool is small and slot_begin continues the slot's own rows: no checkpoint is made at the stop)
        self.open(nck=2)
        p = Prompt.make(random.Random(4), 900)
        full = self.fresh(p)
        self.L.mkt_open(*self.cfg)
        self.L.mkt_live(0)
        self.assertEqual(self.feed(p, ck_exact=899, stop=4), STOPPED)
        self.assertEqual((self.seq(), self.cks()), (p.toks[:512], {}))
        self.assertEqual((self.feed(p, 512, ck_exact=899), self.state()), full)
        self.assertEqual(self.cks(), {896: 0})

    def test_no_staging_slots(self):
        # (MK_PF_CAP below 384: no checkpoint inside a prefill, the stop still leaves one)
        self.open(stg_n=1)
        p = Prompt.make(random.Random(6), 700, self.IMAGES["images side by side"])
        full = self.fresh(p)
        self.stopped([], p, 2, [100])
        self.assertEqual((self.seq(), self.cks()), (p.toks[:256], {256: 0}))
        self.assertEqual(self.L.mkt_rewind(256), 1)
        self.assertEqual((self.feed(p, 256), self.state()), full)

    # ---- off the grid, or without MK_EXACT ----
    def test_otherwise_nothing_of_the_stopped_prefill_counts(self):
        for exact, first_n in ((0, 640), (0, 700), (1, 700)):
            for images in self.IMAGES.values():
                self.open(exact=exact, rings=exact)
                first = Prompt.make(random.Random(7), first_n, [i for i in images if i[0] < 600])
                more = Prompt(first.toks + Prompt.make(random.Random(8), 600).toks, first.images)
                # appended to the reply: from 703, off the grid
                self.assertGreaterEqual(self.feed(first, cks=[320, 640]), 0)
                self.L.mkt_reply(3)
                back = max(self.cks())
                self.assertEqual(self.L.mkt_rewind(back), 1)
                want = (self.seq(), self.state(), self.cks())
                self.L.mkt_reset()
                self.assertGreaterEqual(self.feed(first, cks=[320, 640]), 0)
                self.L.mkt_reply(3)
                history = self.seq()
                q = Prompt(history + more.toks[first_n:], more.images)
                self.assertEqual(self.feed(q, len(history), cks=[900], stop=2), STOPPED)
                self.assertEqual((self.seq(), self.state(), self.cks()), want, (exact, first_n))
                self.assertIn(f"the sequence is back at position {back}", self.L.mkt_msg().decode())
        self.open(exact=0, rings=0)  # (nothing before the call: a reset)
        self.assertEqual(self.feed(Prompt.make(random.Random(1), 600), cks=[256], stop=3), STOPPED)
        self.assertEqual((self.seq(), self.cks()), ([], {}))


if __name__ == "__main__":
    unittest.main()
