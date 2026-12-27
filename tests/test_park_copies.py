"""Parked conversations without a GPU: host_store.cu's park / unpark / side request paths, cut out of the source into a
small library (a C++ compiler on PATH) over "device" buffers in host memory (the CUDA copies are memcpy). A park of the
conversation an unpark brought back copies only the KV rows written since (the shadow), an unpark only the rows of its
entry the device does not hold (kv_note / kv_fold), and every entry still restores exactly the bytes a full copy
gives: through random sequences of writes, rewinds, checkpoints, parks, unparks, drops, side requests and budget cuts, for
q8 and fp16 KV, window rings, checkpoints with rings, device checkpoints and small store chunks. A write the engine did not
note is caught by the same checks, and an MK_KV_EMU build (writers it does not note) copies every row. A host allocation
that fails anywhere in a park or a side request's start loses no chunk, and no later entry takes rows it does not hold;
one that fails in the copies a side request makes is a full store, and one in an unpark leaves an empty sequence.
Without the live state in the copies (MK_STORE_LIVE=0) the KV rows and the checkpoints come back the same. After every park
state_files.cu's keep_rows / keep_ck read the same bytes from the entry as from the device, and keep_put_rows puts them back;
rows, sizes and checkpoints that are not there are refused. With exact reuse keep_ck refuses a checkpoint behind a reply's rows, and
keep_put one that lies in the last partition of this context when its rows come from a longer one."""
import ctypes
import os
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
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifndef MK_KV_EMU
#define MK_KV_EMU 0
#endif
#ifndef MK_TEST_PARK_FLIP
#define MK_TEST_PARK_FLIP 0
#endif
#define MK_TEST_NAN 0
// the library's allocations (vectors, map nodes): number FAIL_NEW from now on (1: the next; 0: none) throws std::bad_alloc
static long FAIL_NEW = 0;
void * operator new(size_t n) {
    if (FAIL_NEW > 0 && --FAIL_NEW == 0) throw std::bad_alloc();
    if (void * p = malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void * p) noexcept { free(p); }
void operator delete(void * p, size_t) noexcept { free(p); }
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaHostAllocDefault = 0, cudaMemcpyHostToDevice = 1,
       cudaMemcpyDeviceToHost = 2 };
#define CK(x) (void) (x)
typedef uint16_t __half;
static size_t D2H = 0, H2D = 0; // (bytes of the copies on stream 0)
static long HOST_LEFT = -1; // (pinned allocations that succeed before they fail: -1 all)
static cudaError_t mk_host_alloc(void ** p, size_t n, unsigned) {
    if (HOST_LEFT == 0) return cudaErrorMemoryAllocation;
    if (HOST_LEFT > 0) HOST_LEFT--;
    *p = malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
static cudaError_t mk_host_free(void * p) noexcept {
    free(p);
    return cudaSuccess;
}
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static cudaError_t cudaStreamSynchronize(int) { return cudaSuccess; }
static cudaError_t cudaMemcpyAsync(void * d, const void * s, size_t n, int kind, int) {
    memcpy(d, s, n);
    (kind == cudaMemcpyDeviceToHost ? D2H : H2D) += n;
    return cudaSuccess;
}
static cudaError_t cudaMemcpy(void * d, const void * s, size_t n, int) {
    memcpy(d, s, n);
    return cudaSuccess;
}
constexpr int MAXD = 8, NKV = 2, HD = 64, N_ATT_SLOTS = 3, ATT_BUCKET = 32; // (small partitions: the contexts here are)
static void check_ids(const std::vector<int> &, size_t) {}
struct Ctl { int n = 0, dn_c = 0, mtp_valid = 0; };
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKEngine {
    struct Impl;
    Impl * p_ = nullptr;
    void reset();
    bool side_begin();
    int side_end();
    int side_end_park(int max_checkpoints, int * id);
    int side_unpark(int id);
    void side_drop();
    int park(int max_checkpoints);
    bool unpark(int id);
    bool park_drop(int id);
    size_t park_need(int max_checkpoints) const;
    void store_budget(size_t bytes);
    int keep_rows(int id, int a, int b, char * buf, int cap);
    int keep_ck(int id, int pos, char * buf, int cap, int * mtp_valid);
    void keep_put_rows(int a, int b, int upto, const char * buf, int n);
    void keep_put(const std::vector<int> & toks, const std::vector<int> & grids, int mtp_valid, const char * block, int n);
};
struct MKEngine::Impl {
@AFTER@
    struct {
        int ctx = 0, kvq8 = 1, kvwin = 0, kvrc = 0, kvn = 0;
        int kvb[2][N_ATT_SLOTS] = {};
        int8_t * kvp[2][N_ATT_SLOTS] = {};
        __half * kvs[2][N_ATT_SLOTS] = {};
        void *kc = nullptr, *vc = nullptr;
        int8_t * kvrp[2][N_ATT_SLOTS] = {};
        __half * kvrs[2][N_ATT_SLOTS] = {};
        float *dstate = nullptr, *conv = nullptr, *h_hist = nullptr;
    } hb;
    int kv_slots = N_ATT_SLOTS;
    static constexpr size_t CK_NS = 64, CK_NC = 16, CK_NH = 8;
    size_t ring_bytes_ck = 0;
    struct CkSlot {
        void * mem = nullptr;
        bool dmem = false;
        Ctl ctl{};
        int pos = -1;
        bool pending = false;
        char * ring = nullptr;
        int ev = 0;
        bool ring_ok = false, pin = false;
        unsigned pin_t = 0;
        unsigned long long wgen = 0;
    };
    unsigned long long ck_wgen = 0;
    std::vector<CkSlot> ck;
    struct Span { int pos, nx, ny; };
    struct Book { std::vector<int> seq; Ctl ctl{}; std::vector<Span> spans; int kv_top = 0, lend_end = 0; };
    bool keep_live = true;
    std::vector<int> seq, lanes;
    std::vector<Span> spans;
    int kv_top = 0, live = -1, resp0 = 0, lend_end = 0;
    bool exact = false, kv_ringed = false; // (mkt_takes, keep_ok)
    int last_window() const { return exact && hb.kvq8 ? 16384 : 0; }
@OWNROWS@
    void rope_sync() {}
    void dv_rebuild(int, const std::vector<Span> &) {}
    std::vector<int> ck_assign(const std::vector<int> &, int, int) { return {0}; }
    void ck_restore(int si) { hctl = ck[si].ctl; }
    Ctl hctl{};
    bool memlog = false;
@RINGVB@
@RINGSB@
    size_t hs_chunk = 64, hs_budget = 0, hs_alloc = 0;
@CAP@
    std::vector<char *> hs_free;
    double hs_ms = 0;
    size_t hs_bytes = 0;
@BLOB@
    char * hs_take();
    char * hs_new();
    void hs_release(Blob & b);
    void hs_trim();
    bool blob_put(Blob & b, const void * src, size_t n, bool host);
    void blob_get(const Blob & b);
    bool blob_room(Blob & b, size_t n);
    void blob_at(Blob & b, size_t off, char * p, size_t n, bool put, bool host);
    bool kv_put(Blob & bl, int a, int b);
    bool ring_put(Blob & bl, int a, int b);
    bool live_put(Blob & bl);
    size_t kv_token_bytes() const;
    size_t ring_bytes() const;
    Book book_get() const {
        Book k;
        k.seq = seq, k.ctl = hctl, k.kv_top = kv_top, k.lend_end = lend_end;
        return k;
    }
    void book_set(const Book & k) { seq = k.seq, hctl = k.ctl, kv_top = k.kv_top, lend_end = k.lend_end; }
    void hs_quiesce() {}
    double wd_long() const { return 0.0; }
    void wait_all(const char *, double) {}
    int fail_wait = 0; // (the wait for the kept sequence's copies: 1 a failed device call, 2 another failure)
    void wait_device(const char * what, double) {
        if (!fail_wait || strcmp(what, "side request copies")) return;
        if (fail_wait == 1) throw MKCudaError("a failed copy");
        throw std::runtime_error("no more");
    }
    void rope_own_check() const {}
    void own_live() {} // (a parallel slot left live put away first: never live here, live < 0)
    struct OwnPeek {
        explicit OwnPeek(Impl &) {}
    };
    static constexpr int SW_BLK = 1024;
    bool sw_on = false, sw_broken = false;
    int sw_top = 0, sw_hi = 0, sw_rhi = 0;
    Blob sw_blob;
    Book sw_book;
@SWCK@
    std::vector<SwCk> sw_ck;
    double sw_ms_out = 0;
    void sw_need(int X, bool rings_all = false);
@HELD@
    bool sw_ck_take(int i);
@ROOM@
@KVRANGE@
@PARKED@
    std::map<int, Parked> parked;
@TRACK@
@RANGES@
    Parked shadow;
    bool shadow_on = false;
    int kw_lo = INT_MAX, kw_hi = 0;
    int sw_glo = INT_MAX, sw_ghi = 0;
@NOTE@
    void kv_fold();
    void shadow_drop();
@PIECE@
    std::vector<HsPiece> kv_pieces(const std::vector<KvRange> & kv, int x, int y) const;
    std::vector<HsPiece> live_pieces(size_t off) const;
@LIVEB@
@CKITEM@
    bool park_plan(Parked & e, const std::vector<int> & cs, size_t fresh, std::vector<std::pair<int, int>> & rows, size_t & end,
                   std::vector<char> & held);
    size_t entry_get(Parked & e);
    bool ck_kept(int i) const;
    int park_next = 1;
    size_t hs_used() const;
@SEQTOP@
    std::vector<int> park_cks(int max_cks) const;
@CKBLOCK@
    double hs_park_ms = 0;
    size_t hs_park_bytes = 0;
    int park_entry(int max_cks);
    void side_restore();
    int ctx = 0;
    void wait_event(int, const char *, double) {}
    int ck_find(int pos) const {
        for (int i = 0; i < (int) ck.size(); i++)
            if (ck[i].pos == pos) return i;
        return -1;
    }
    Parked * keep_entry(int id);
@PINBUF@
    char * keep_stage(size_t n);
    int keep_hi = 0;
    bool keep_longer = false;
};
void MKEngine::reset() { // (engine.cu's: the recurrent state and the bookkeeping, no KV row)
    Impl & I = *p_;
    I.kv_top = 0;
    memset(I.hb.dstate, 0, Impl::CK_NS * 4);
    memset(I.hb.h_hist, 0, Impl::CK_NH * 4);
    I.hctl = Ctl{};
    I.seq.clear();
    for (auto & k : I.ck) k.pos = -1;
}
@STORE@

// ---- the harness: "device" buffers, writes, snapshots, checks ----
using Impl = MKEngine::Impl;
static MKEngine::Impl I;
static MKEngine E;
static std::vector<std::vector<char>> DEV; // (every device and pinned buffer, freed by the next mkt_init)
static std::string ERR;
static std::mt19937 RNG;
static unsigned BYTE = 1;
static bool NOTE = true;
static bool CKGEN = true; // (a checkpoint save takes a new wgen first, as ck_assign gives one)
static char * dev(size_t n) {
    DEV.emplace_back(n, 0);
    return DEV.back().data();
}
struct Arr { char * row0; size_t rb; };
static int held_rows() { return I.hb.kvq8 ? I.hb.kvn : I.hb.ctx; } // (the main buffers' rows: positions past them are in the rings alone)
static std::vector<Arr> arrays() { // every KV array as kv_put lays them (its formula, not kv_pieces')
    std::vector<Arr> v;
    const size_t cx = (size_t) held_rows();
    for (int s = 0; s < I.kv_slots; s++)
        for (int w = 0; w < 2; w++)
            for (int g = 0; g < NKV; g++)
                if (I.hb.kvq8) {
                    const size_t rb = (size_t) HD * I.hb.kvb[w][s] / 8;
                    v.push_back({reinterpret_cast<char *>(I.hb.kvp[w][s]) + g * cx * rb, rb});
                    v.push_back({reinterpret_cast<char *>(I.hb.kvs[w][s] + g * cx * (HD / 32)), (HD / 32) * sizeof(__half)});
                } else {
                    __half * b = static_cast<__half *>(w ? I.hb.vc : I.hb.kc) + ((size_t) s * NKV + g) * cx * HD;
                    v.push_back({reinterpret_cast<char *>(b), HD * sizeof(__half)});
                }
    return v;
}
static std::vector<std::pair<char *, size_t>> live() { // the rings, then the recurrent state
    std::vector<std::pair<char *, size_t>> v;
    for (int s = 0; s < I.kv_slots; s++)
        for (int w = 0; w < 2; w++)
            if (I.hb.kvrp[w][s]) {
                v.push_back({reinterpret_cast<char *>(I.hb.kvrp[w][s]), (size_t) NKV * I.hb.kvrc * HD});
                v.push_back({reinterpret_cast<char *>(I.hb.kvrs[w][s]), (size_t) NKV * I.hb.kvrc * (HD / 32) * sizeof(__half)});
            }
    v.push_back({reinterpret_cast<char *>(I.hb.dstate), Impl::CK_NS * 4});
    v.push_back({reinterpret_cast<char *>(I.hb.conv), Impl::CK_NC * 4});
    v.push_back({reinterpret_cast<char *>(I.hb.h_hist), Impl::CK_NH * 4});
    return v;
}
static void fill(char * p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (char) ((BYTE = BYTE * 1103515245u + 12345u) >> 16);
}
static std::string rows(int a, int b) {
    std::string s;
    b = std::min(b, held_rows()), a = std::min(a, b);
    for (const Arr & x : arrays()) s.append(x.row0 + (size_t) a * x.rb, (size_t) (b - a) * x.rb);
    return s;
}
static std::string live_bytes() {
    std::string s;
    for (const auto & x : live()) s.append(x.first, x.second);
    return s;
}
static std::string ck_bytes(int si) {
    const MKEngine::Impl::CkSlot & c = I.ck[si];
    std::string s(static_cast<char *>(c.mem), I.ck_block_bytes());
    if (c.ring_ok) s.append(c.ring, I.ring_bytes_ck);
    return s;
}
struct Snap {
    int top = 0;
    std::string kv, live;
    std::map<int, std::string> cks;
};
static std::map<int, Snap> SN; // (parked id: what a full copy of it holds)
static Snap snap(const std::vector<int> & slots) {
    Snap s;
    s.top = I.seq_top();
    s.kv = rows(0, s.top);
    s.live = live_bytes();
    for (int si : slots) s.cks[si] = ck_bytes(si);
    return s;
}
static std::vector<int> held() {
    std::vector<int> v;
    for (int i = 0; i < (int) I.ck.size(); i++)
        if (I.ck[i].pos >= 0) v.push_back(i);
    return v;
}
static bool same(const Snap & s, const char * what) { // the device holds s (its rows, rings and state, its checkpoints)
    if (rows(0, s.top) != s.kv) return ERR = std::string(what) + ": KV rows differ", false;
    if (I.keep_live && live_bytes() != s.live) return ERR = std::string(what) + ": rings / state differ", false;
    for (const auto & c : s.cks)
        if (I.ck[c.first].pos >= 0 && ck_bytes(c.first) != c.second) return ERR = std::string(what) + ": checkpoint block differs", false;
    return true;
}
template <class F> static bool throws(F f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}
// the C API's copies of an entry just parked and of the live sequence it was made from, and the rows' way back
static std::string kept(int a, int b) { // rows a .. b - 1 as keep_rows writes them: zeros for those the main buffers do not hold
    std::string s;
    const int m = std::max(a, std::min(b, held_rows()));
    for (const Arr & x : arrays()) s.append(x.row0 + (size_t) a * x.rb, (size_t) (m - a) * x.rb), s.append((size_t) (b - m) * x.rb, '\0');
    return s;
}
static bool keep_ok(int id) {
    MKEngine::Impl::Parked & e = I.parked.at(id);
    const size_t d2h = D2H, h2d = H2D, ktb = I.kv_token_bytes(); // (the copies the other checks count: not these)
    const int a = (int) (RNG() % (unsigned) e.top), b = a + 1 + (int) (RNG() % (unsigned) (e.top - a));
    const std::string want = kept(a, b);
    std::string buf(want.size() + 1, 'x');
    const int cap = (int) want.size();
    for (int k : {id, 0}) {
        std::fill(buf.begin(), buf.end(), 'x');
        if (E.keep_rows(k, a, b, &buf[0], cap) != cap || buf != want + "x") return ERR = "keep_rows: other bytes", false;
        if (!throws([&] { E.keep_rows(k, a, b, &buf[0], cap - 1); }) || !throws([&] { E.keep_rows(k, a, e.top + 1, &buf[0], INT_MAX); }) ||
            !throws([&] { E.keep_rows(k, -1, b, &buf[0], INT_MAX); }) || !throws([&] { E.keep_rows(k, b, b, &buf[0], INT_MAX); }))
            return ERR = "keep_rows: a range or a buffer that does not fit was taken", false;
    }
    for (const auto & c : e.cks) {
        const std::string ck = ck_bytes(c.slot);
        for (int k : {id, 0}) {
            std::string got(ck.size() + 1, 'x');
            int n = 0, mtp = -1;
            for (const auto & o : e.cks) n += o.pos == c.pos;
            for (const auto & o : I.ck) n += o.pos == c.pos;
            if (n != 2) continue; // (the harness saves two at one position: which one is asked for is not defined)
            if (E.keep_ck(k, c.pos, &got[0], (int) ck.size(), &mtp) != (int) ck.size() || got != ck + "x")
                return ERR = "keep_ck: other bytes", false;
            if (!throws([&] { E.keep_ck(k, c.pos, &got[0], (int) ck.size() - 1, &mtp); }) || !throws([&] { E.keep_ck(k, -1, &got[0], INT_MAX, &mtp); }))
                return ERR = "keep_ck: a position or a buffer that does not fit was taken", false;
            // exact reuse: the rows before lend_end - 1 are a prompt's
            int & end = k ? e.book.lend_end : I.lend_end;
            const int end0 = end;
            I.exact = true;
            end = c.pos + 1;
            const bool inside = !throws([&] { E.keep_ck(k, c.pos, &got[0], (int) ck.size(), &mtp); });
            end = c.pos;
            const bool behind = throws([&] { E.keep_ck(k, c.pos, &got[0], (int) ck.size(), &mtp); });
            I.exact = false, end = end0;
            if (!inside || !behind) return ERR = "keep_ck: a checkpoint behind a reply was taken, or one of the prompt refused", false;
        }
    }
    // back into an engine without a sequence, in two files of which the first counts to `cut` only
    const int T = e.top, m = 1 + (int) (RNG() % (unsigned) T), cut = 1 + (int) (RNG() % (unsigned) m);
    const std::string all = rows(0, T), one = kept(0, m), two = kept(cut, T);
    const std::vector<int> seq = I.seq;
    const int lo = I.kw_lo, hi = I.kw_hi, on = I.sw_on;
    const size_t past = (size_t) (I.hb.ctx - T);
    const std::string rest = past ? rows(T, I.hb.ctx) : "";
    if (!on) {
        if (!throws([&] { E.keep_put_rows(0, m, m, one.data(), (int) one.size()); })) return ERR = "keep_put_rows over a sequence", false;
        I.seq.clear();
        for (const Arr & x : arrays()) memset(x.row0, 0, (size_t) std::min(T, held_rows()) * x.rb);
        if (const int n = I.hb.kvn; I.hb.kvq8 && n < m) { // (an engine of a larger context would read those rows)
            I.hb.kvn = I.hb.ctx;
            const bool no = throws([&] { E.keep_put_rows(0, m, m, one.data(), (int) one.size()); });
            I.hb.kvn = n;
            if (!no) return ERR = "keep_put_rows: rows a smaller context kept in its rings only were taken", false;
        }
        E.keep_put_rows(0, m, cut, one.data(), (int) one.size());
        if (!throws([&] { E.keep_put_rows(cut + 1, T + 1, T + 1, two.data(), (int) two.size()); }) ||
            !throws([&] { E.keep_put_rows(0, m, m + 1, one.data(), (int) one.size()); }) ||
            !throws([&] { E.keep_put_rows(0, m, m, one.data(), (int) one.size() - 1); }) ||
            !throws([&] { E.keep_put_rows(0, I.ctx + 1, I.ctx + 1, one.data(), (int) (ktb * (size_t) (I.ctx + 1))); }))
            return ERR = "keep_put_rows: rows that do not fit were taken", false;
        if (cut < T) E.keep_put_rows(cut, T, T, two.data(), (int) two.size());
        if (I.keep_hi != T || rows(0, T) != all || (past && rows(T, I.hb.ctx) != rest)) return ERR = "keep_put_rows: other bytes", false;
        if (I.kw_lo != 0 || I.kw_hi < T) return ERR = "keep_put_rows: rows written and not noted", false;
        I.seq = seq, I.kw_lo = lo, I.kw_hi = hi; // (the same bytes as before)
    }
    D2H = d2h, H2D = h2d;
    return true;
}
// an entry just parked holds the device's bytes, piece by piece through its own layout
static bool entry_ok(int id) {
    MKEngine::Impl::Parked & e = I.parked.at(id);
    std::vector<char> t;
    auto chk = [&](const char * p, size_t off, size_t n) {
        t.resize(n);
        I.blob_at(e.blob, off, t.data(), n, false, true);
        return memcmp(t.data(), p, n) == 0;
    };
    for (const auto & p : I.kv_pieces(e.kv, 0, e.top))
        if (!chk(p.p, p.off, p.n)) return ERR = "entry: a KV piece differs from the device", false;
    for (const auto & p : I.live_pieces(e.live_off))
        if (!chk(p.p, p.off, p.n)) return ERR = "entry: a ring / state piece differs", false;
    for (const auto & c : e.cks) {
        if (!chk(static_cast<char *>(I.ck[c.slot].mem), c.off, I.ck_block_bytes())) return ERR = "entry: a checkpoint block differs", false;
        if (c.ring_ok && !chk(I.ck[c.slot].ring, c.off + I.ck_block_bytes(), I.ring_bytes_ck))
            return ERR = "entry: a checkpoint's rings differ", false;
    }
    size_t end = e.live_off + I.live_bytes();
    for (const auto & r : e.kv) end = std::max(end, r.off + I.kv_token_bytes() * (size_t) (r.b - r.a));
    for (const auto & c : e.cks) end = std::max(end, c.off + I.ck_item_bytes(c.ring_ok));
    if (end > e.blob.chunks.size() * I.hs_chunk) return ERR = "entry: a piece past its chunks", false;
    return I.sw_on || keep_ok(id);
}
static bool store_ok() { // every allocated chunk is a parked entry's, the side request's, the shadow's or free
    size_t n = I.hs_used() / I.hs_chunk + I.hs_free.size() + (I.shadow_on ? I.shadow.blob.chunks.size() : 0);
    if (n * I.hs_chunk != I.hs_alloc) return ERR = "store: chunks lost or counted twice", false;
    return true;
}

// a store of `chunk`-byte chunks (budget of them), KV q8 (bits per slot side) or fp16 over ctx rows, window rings (kvrc
// slots: 0 none), ncks checkpoint slots (with rings: exact; dmem: in device memory)
EXPORT void mkt_init(int q8, int ctx, int chunk, int budget, int kvrc, int exact, int ncks, int dmem) {
    for (auto & p : I.parked) I.hs_release(p.second.blob);
    I.parked.clear();
    I.shadow_drop();
    I.hs_release(I.sw_blob);
    for (char * c : I.hs_free) free(c);
    I = MKEngine::Impl{};
    E.p_ = &I;
    DEV.clear();
    DEV.reserve(256);
    SN.clear();
    ERR.clear();
    D2H = H2D = 0;
    NOTE = CKGEN = true;
    I.hs_chunk = (size_t) chunk, I.hs_budget = (size_t) chunk * budget;
    I.hb.ctx = I.hb.kvn = I.ctx = ctx, I.hb.kvq8 = q8;
    const int bits[2][N_ATT_SLOTS] = {{8, 5, 4}, {8, 6, 4}};
    if (q8) {
        size_t vb[2] = {0, 0};
        for (int w = 0; w < 2; w++)
            for (int s = 0; s < N_ATT_SLOTS; s++) I.hb.kvb[w][s] = bits[w][s], vb[w] += (size_t) NKV * ctx * HD * bits[w][s] / 8;
        I.hb.kc = dev(vb[0]), I.hb.vc = dev(vb[1]);
        size_t off[2] = {0, 0};
        for (int w = 0; w < 2; w++)
            for (int s = 0; s < N_ATT_SLOTS; s++) {
                I.hb.kvp[w][s] = reinterpret_cast<int8_t *>(static_cast<char *>(w ? I.hb.vc : I.hb.kc) + off[w]);
                off[w] += (size_t) NKV * ctx * HD * bits[w][s] / 8;
                I.hb.kvs[w][s] = reinterpret_cast<__half *>(dev((size_t) NKV * ctx * (HD / 32) * sizeof(__half)));
            }
    } else {
        I.hb.kc = dev((size_t) N_ATT_SLOTS * NKV * ctx * HD * sizeof(__half));
        I.hb.vc = dev((size_t) N_ATT_SLOTS * NKV * ctx * HD * sizeof(__half));
    }
    if (kvrc > 0) {
        I.hb.kvwin = 1, I.hb.kvrc = kvrc;
        for (int s : {0, 2})
            for (int w = 0; w < 2; w++) {
                I.hb.kvrp[w][s] = reinterpret_cast<int8_t *>(dev(I.ring_vb()));
                I.hb.kvrs[w][s] = reinterpret_cast<__half *>(dev(I.ring_sb()));
            }
        if (exact) I.ring_bytes_ck = I.ring_bytes();
    }
    I.hb.dstate = reinterpret_cast<float *>(dev(Impl::CK_NS * 4));
    I.hb.conv = reinterpret_cast<float *>(dev(Impl::CK_NC * 4));
    I.hb.h_hist = reinterpret_cast<float *>(dev(Impl::CK_NH * 4));
    I.ck.resize(ncks);
    for (auto & c : I.ck) {
        c.mem = dev(I.ck_block_bytes());
        c.dmem = dmem != 0;
        if (I.ring_bytes_ck) c.ring = dev(I.ring_bytes_ck);
    }
}
EXPORT void mkt_main_rows(int n) { I.hb.kvn = n; }
EXPORT void mkt_keep_live(int on) { I.keep_live = on != 0; }
// T rows as this context saved them, or a longer one (whose main buffers held the rows that are zeros here), then the conversation as
// of position P: 0 taken, 1 refused for the longer context, 2 refused otherwise, 3 taken with other bookkeeping
EXPORT int mkt_takes(int exact, int longer, int T, int P) {
    I.seq.clear();
    I.exact = exact != 0, I.kv_ringed = true;
    std::string b;
    for (const Arr & x : arrays()) {
        std::string r((size_t) T * x.rb, 'r');
        if (!longer && T > held_rows()) std::fill(r.begin() + (size_t) held_rows() * x.rb, r.end(), '\0');
        b += r;
    }
    const std::string ck(I.ck_block_bytes() + I.ring_bytes_ck, 'c');
    try {
        E.keep_put_rows(0, T, T, b.data(), (int) b.size());
        E.keep_put(std::vector<int>((size_t) P, 1), {}, P, ck.data(), (int) ck.size());
    } catch (const std::runtime_error & e) {
        ERR = e.what();
        return strstr(e.what(), "larger context") ? 1 : 2;
    }
    return (int) I.seq.size() == P && I.lend_end == P + 1 ? 0 : 3;
}
EXPORT void mkt_seed(unsigned s) { RNG.seed(s), BYTE = s * 2654435761u + 1; }
EXPORT void mkt_note(int on) { NOTE = on != 0; }
EXPORT void mkt_ckgen(int on) { CKGEN = on != 0; }
EXPORT const char * mkt_err() { return ERR.c_str(); }
// a launch / prefill: rows a .. b + drafts - 1 written (sw_need, then the note, as launch and pf_run do), the sequence
// now b long, every ring slot and the recurrent state rewritten
EXPORT void mkt_write(int a, int b, int drafts) {
    const int w = std::min(b + drafts, I.hb.ctx);
    I.sw_need(w);
    if (NOTE) I.kv_note(a, w);
    if (const int m = std::min(w, held_rows()); m > a)
        for (const Arr & x : arrays()) fill(x.row0 + (size_t) a * x.rb, (size_t) (m - a) * x.rb);
    for (const auto & x : live()) fill(x.first, x.second);
    I.seq.assign((size_t) b, 7);
    I.kv_top = std::max(I.kv_top, w);
    I.hctl.dn_c = std::min(I.hctl.dn_c, a);
    I.hctl.dn_c = std::max(I.hctl.dn_c, b - 1);
}
EXPORT void mkt_rewind(int P) { // (a truncate / checkpoint restore: no KV row written)
    I.seq.resize(std::min(I.seq.size(), (size_t) P));
    I.kv_top = std::min(I.kv_top, P);
    I.hctl.dn_c = std::min(I.hctl.dn_c, P);
}
EXPORT void mkt_reset() { E.reset(); }
EXPORT int mkt_ck(int si, int pos, int pin) { // a checkpoint saved into slot si (ck_assign: a kept one goes aside first)
    if (I.sw_on && I.sw_ck_held(si) && !I.sw_ck_take(si)) return 0;
    MKEngine::Impl::CkSlot & c = I.ck[si];
    if (CKGEN) c.wgen = ++I.ck_wgen;
    fill(static_cast<char *>(c.mem), I.ck_block_bytes());
    c.ring_ok = c.ring != nullptr;
    if (c.ring_ok) fill(c.ring, I.ring_bytes_ck);
    c.pos = pos, c.pin = pin != 0;
    return 1;
}
static long ARM = 0; // (FAIL_NEW for the engine's call of mkt_park, mkt_unpark, mkt_need, mkt_take and the mkt_side_ calls)
static bool FIRED = false;
struct Failing {
    Failing() { FAIL_NEW = ARM; }
    ~Failing() { FIRED = ARM > 0 && FAIL_NEW == 0, FAIL_NEW = 0; }
};
EXPORT void mkt_arm(int n) { ARM = n; }
EXPORT int mkt_fired() { return FIRED; }
// park: its id (0 empty, -1 no room) after the checks (the entry holds the device's bytes, no more chunks than a fresh copy)
EXPORT int mkt_park(int k) {
    const size_t need = E.park_need(k);
    const Snap s = snap(I.park_cks(k));
    int id;
    try {
        const Failing f;
        id = E.park(k);
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
    if (id > 0) {
        if (!entry_ok(id)) return -2;
        if (I.parked.at(id).blob.chunks.size() * I.hs_chunk > need) return ERR = "park: more chunks than a fresh copy", -2;
        SN[id] = s;
    }
    return store_ok() ? id : -2;
}
EXPORT void mkt_live(int k) { I.live = k; } // (k >= 0: as if a parallel slot's state were in the Impl)
// after an MKCudaError the C API drops the side request, else resets the sequence (guarded); any other error changes nothing
static int cuda_error(const MKCudaError & x) {
    ERR = x.what();
    if (I.sw_on) E.side_drop();
    else E.reset();
    return -4;
}
// the live sequence is empty and the recurrent state zero, as a reset or side_begin leaves them
EXPORT int mkt_empty() {
    const char * d = reinterpret_cast<const char *>(I.hb.dstate);
    return I.seq.empty() && I.hctl.dn_c == 0 && I.kv_top == 0 && std::all_of(d, d + Impl::CK_NS * 4, [](char c) { return c == 0; });
}
// unpark id: 1 brought back as parked (and the rows past it untouched), 0 no such entry, -1 a check failed, -3 an error, -4 an
// MKCudaError
EXPORT int mkt_unpark(int id) {
    if (!SN.count(id)) return E.unpark(id) ? (ERR = "unpark: an unknown entry", -1) : 0;
    const Snap s = SN[id];
    const std::string above = rows(s.top, I.hb.ctx);
    try {
        const Failing f;
        if (!E.unpark(id)) return ERR = "unpark: refused", -1;
    } catch (const MKCudaError & x) {
        return cuda_error(x);
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
    SN.erase(id);
    if (!same(s, "unpark")) return -1;
    if (rows(s.top, I.hb.ctx) != above) return ERR = "unpark: wrote rows past the entry", -1;
    if (!I.shadow_on) return ERR = "unpark: no shadow", -1;
    return store_ok() ? 1 : -1;
}
EXPORT int mkt_drop(int id) {
    SN.erase(id);
    return E.park_drop(id);
}
static Snap KEPT;
EXPORT int mkt_side_begin() {
    KEPT = snap(held());
    try {
        const Failing f;
        return E.side_begin();
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
}
// (in a side request) what a launch that writes rows < w copies aside: 1, -3 an error
EXPORT int mkt_need(int w) {
    try {
        const Failing f;
        I.sw_need(w);
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
    return 1;
}
EXPORT int mkt_take(int i) { // the kept checkpoint in slot i goes aside: 1, 0 no room, -3 an error
    try {
        const Failing f;
        return I.sw_ck_take(i);
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
}
EXPORT void mkt_fail_wait(int what) { I.fail_wait = what; }
EXPORT int mkt_entries() { return (int) I.parked.size(); }
EXPORT int mkt_store_ok() { return store_ok(); }
EXPORT int mkt_side_unpark(int id) { // (right after side_begin) 1: the side request continues entry id; -3, -4: as mkt_unpark
    if (!SN.count(id)) return -1;
    const Snap s = SN[id];
    int r;
    try {
        const Failing f;
        r = E.side_unpark(id);
    } catch (const MKCudaError & x) {
        return cuda_error(x);
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
    if (r == 1) {
        SN.erase(id);
        if (!same(s, "side_unpark")) return -1;
    }
    return store_ok() ? r : -1;
}
// side_end (park < 0) or side_end_park(park): 1 the kept sequence came back (checked), 0 it was dropped; *id its own entry;
// -4: an MKCudaError, after which the C API drops the side request (side_drop)
EXPORT int mkt_side_end(int park, int * id) {
    *id = 0;
    const Snap own = snap(I.park_cks(std::max(park, 0)));
    int r;
    try {
        const Failing f;
        r = park < 0 ? E.side_end() : E.side_end_park(park, id);
    } catch (const MKCudaError & x) {
        return cuda_error(x);
    } catch (const std::exception & x) {
        return ERR = x.what(), -3;
    }
    if (*id > 0) SN[*id] = own;
    if (r == 1 && !same(KEPT, "side_end")) return -1; // (its checkpoints: those it still has)
    return store_ok() ? r : -1;
}
EXPORT void mkt_host(int allocs) { HOST_LEFT = allocs; }
EXPORT void mkt_later() { I.hs_again = {}; } // (HS_AGAIN is over since the last pinned allocation that failed)
EXPORT long long mkt_store(int what) { return (long long) (what == 0 ? I.hs_cap() : what == 1 ? I.hs_room() : I.hs_alloc) / I.hs_chunk; }
EXPORT void mkt_budget(int chunks) { E.store_budget(I.hs_chunk * (size_t) chunks); }
// [0] KV bytes copied to the host, [1] to the device, [2] the last park / unpark's bytes, [3] shadow on, [4] its gap's
// first row, [5] its gap's end, [6] its top, [7] store bytes in use, [8] allocated
EXPORT void mkt_stats(long long * o) {
    o[0] = (long long) D2H, o[1] = (long long) H2D, o[2] = (long long) I.hs_bytes, o[3] = I.shadow_on, o[4] = I.shadow.glo,
    o[5] = I.shadow.ghi, o[6] = I.shadow.top, o[7] = (long long) I.hs_used(), o[8] = (long long) I.hs_alloc;
    D2H = H2D = 0;
}
// the shadow's first range from row a on (no code makes such a one)
EXPORT void mkt_shadow_from(int a) { I.shadow.kv.at(0).off += I.kv_token_bytes() * (size_t) a, I.shadow.kv[0].a = a; }
EXPORT long long mkt_token_bytes() { return (long long) I.kv_token_bytes(); }
EXPORT long long mkt_live_bytes() { return (long long) I.live_bytes(); }
EXPORT long long mkt_ck_bytes() { return (long long) I.ck_item_bytes(I.ring_bytes_ck > 0); }
EXPORT int mkt_kept(int i) { return I.ck_kept(i); }

// what the random calls reached: [0] parks over the shadow, [1] fresh parks, [2] refused parks, [3] unparks that copied
// part of the rows, [4] all of them, [5] side requests, [6] their side_unparks, [7] side_end_parks, [8] dropped kept
// sequences, [9] parks that kept a checkpoint block of the shadow's, [10] unparks that left a block in its slot
static long long CNT[11];
EXPORT void mkt_counts(long long * o) { std::copy(CNT, CNT + 11, o); }
static int held_cks(const MKEngine::Impl::Parked & e) {
    int n = 0;
    for (const auto & c : e.cks) n += c.wgen != 0 && I.ck[c.slot].wgen == c.wgen;
    return n;
}
// random calls as a server makes them; 0, or the step that failed (ERR says what)
EXPORT int mkt_fuzz(unsigned seed, int steps, int ncks) {
    mkt_seed(seed);
    auto rnd = [](int n) { return n > 0 ? (int) (RNG() % (unsigned) n) : 0; };
    auto any = []() {
        auto it = SN.begin();
        std::advance(it, RNG() % SN.size());
        return it->first;
    };
    const int ctx = I.hb.ctx;
    for (int st = 1; st <= steps; st++) {
        const int T = (int) I.seq.size(), op = rnd(100);
        if (op < 40) { // a prefill or decode: from a little before the end (dn_c), or a rewound position
            const int a = rnd(4) ? std::max(0, T - rnd(6)) : rnd(T + 1);
            if (a < T) mkt_rewind(a);
            const int b = std::min(ctx - MAXD - 2, a + 1 + rnd(40));
            if (b > a) mkt_write(a, b, rnd(MAXD));
        } else if (op < 45) {
            mkt_rewind(rnd(T + 1));
        } else if (op < 50) {
            mkt_reset();
            mkt_write(0, 1 + rnd(60), rnd(3));
        } else if (op < 57) {
            if (T > 0) mkt_ck(rnd(ncks), 1 + rnd(T), rnd(6) == 0);
        } else if (op < 70) {
            if (T == 0) continue;
            const bool over = I.shadow_on;
            const int kept = over ? held_cks(I.shadow) : 0;
            const size_t kvb = I.kv_token_bytes() * (size_t) I.seq_top();
            D2H = 0;
            const int id = mkt_park(rnd(4));
            if (id == -2) return st;
            CNT[id < 0 ? 2 : over && D2H < kvb ? 0 : 1]++;
            CNT[9] += id > 0 && kept > 0 && !I.shadow_on;
        } else if (op < 84) {
            if (SN.empty()) continue;
            const int id = any();
            const size_t kvb = I.kv_token_bytes() * (size_t) SN[id].top;
            const int kept = held_cks(I.parked.at(id));
            H2D = 0;
            if (mkt_unpark(id) != 1) return st;
            CNT[H2D - I.live_bytes() < kvb ? 3 : 4]++;
            CNT[10] += kept > 0;
        } else if (op < 87) {
            if (!SN.empty()) mkt_drop(any());
        } else if (op < 97) { // a side request: maybe continuing a parked entry, a few writes, then back
            if (T == 0 || !mkt_side_begin()) continue;
            CNT[5]++;
            if (!SN.empty() && rnd(3) == 0) {
                const int r = mkt_side_unpark(any());
                if (r < 0) return st;
                CNT[6] += r == 1;
            }
            for (int k = rnd(4); k > 0; k--) {
                const int t = (int) I.seq.size(), a = std::max(0, t - rnd(4)), b = std::min(ctx - MAXD - 2, a + 1 + rnd(30));
                if (a < t) mkt_rewind(a);
                if (b > a) mkt_write(a, b, rnd(MAXD));
                if (rnd(4) == 0) mkt_ck(rnd(ncks), 1 + rnd(b), 0);
            }
            int id = 0;
            const int r = mkt_side_end(I.seq.empty() || rnd(2) ? -1 : rnd(3), &id);
            if (r < 0) return st;
            CNT[7] += id > 0;
            CNT[8] += r == 0;
        } else { // a budget of half a full-context entry to four of them
            const size_t ent = (I.live_bytes() + I.kv_token_bytes() * (size_t) ctx) / I.hs_chunk + 1;
            mkt_budget((int) (ent * (size_t) (1 + rnd(8)) / 2));
        }
        if (!store_ok()) return st;
    }
    return 0;
}
'''


def _cut(src, head, what):
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{what}: {head!r} not found: the source changed, update tests/test_park_copies.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{what}: {head!r}: no closing brace")


def _one(src, pattern, what):
    m = re.findall(pattern, src, re.M | re.S)
    if len(m) != 1:
        raise LookupError(f"engine_impl.h: {what}: {len(m)} matches: the source changed, update tests/test_park_copies.py")
    return m[0] if isinstance(m[0], str) else m[0][0]


STORE = ("char * MKEngine::Impl::hs_take() {", "char * MKEngine::Impl::hs_new() {", "void MKEngine::Impl::hs_release(Blob & b) {",
         "void MKEngine::Impl::hs_trim() {", "bool MKEngine::Impl::blob_put(Blob & b, const void * src, size_t n, bool host) {",
         "void MKEngine::Impl::blob_get(const Blob & b) {", "bool MKEngine::Impl::blob_room(Blob & b, size_t n) {",
         "void MKEngine::Impl::blob_at(Blob & b, size_t off, char * p, size_t n, bool put, bool host) {",
         "auto MKEngine::Impl::kv_pieces(", "auto MKEngine::Impl::live_pieces(", "void MKEngine::Impl::shadow_drop() {",
         "void MKEngine::Impl::kv_fold() {", "bool MKEngine::Impl::kv_put(Blob & bl, int a, int b) {",
         "bool MKEngine::Impl::ring_put(Blob & bl, int a, int b) {", "bool MKEngine::Impl::live_put(Blob & bl) {",
         "size_t MKEngine::Impl::kv_token_bytes() const {", "size_t MKEngine::Impl::ring_bytes() const {",
         "void MKEngine::Impl::sw_need(int X, bool rings_all) {", "bool MKEngine::Impl::sw_ck_take(int i) {",
         "size_t MKEngine::Impl::hs_used() const {", "std::vector<int> MKEngine::Impl::park_cks(int max_cks) const {",
         "int MKEngine::Impl::park_entry(int max_cks) {", "bool MKEngine::Impl::park_plan(",
         "size_t MKEngine::Impl::entry_get(Parked & e) {", "bool MKEngine::Impl::ck_kept(int i) const {",
         "void MKEngine::Impl::side_restore() {", "static double ms_since(",
         "void MKEngine::store_budget(size_t bytes) {", "bool MKEngine::side_begin() {", "int MKEngine::side_end() {",
         "int MKEngine::side_end_park(int max_checkpoints, int * id) {", "int MKEngine::side_unpark(int id) {",
         "void MKEngine::side_drop() {", "int MKEngine::park(int max_checkpoints) {", "bool MKEngine::unpark(int id) {",
         "bool MKEngine::park_drop(int id) {", "size_t MKEngine::park_need(int max_checkpoints) const {")


KEEP = ("auto MKEngine::Impl::keep_entry(int id) -> Parked * {", "char * MKEngine::Impl::keep_stage(size_t n) {",
        "int MKEngine::keep_rows(", "int MKEngine::keep_ck(", "void MKEngine::keep_put_rows(", "void MKEngine::keep_put(")


def _tu():
    store = (ROOT / "host_store.cu").read_text(encoding="utf-8")
    state = (ROOT / "state_files.cu").read_text(encoding="utf-8")
    impl = (ROOT / "engine_impl.h").read_text(encoding="utf-8")
    parts = {
        "@RINGVB@": _one(impl, r"^ *size_t ring_vb\(\) const \{[^\n]*\}$", "ring_vb"),
        "@RINGSB@": _one(impl, r"^ *size_t ring_sb\(\) const \{[^\n]*\}$", "ring_sb"),
        "@BLOB@": _one(impl, r"^(( *)struct Blob \{\n.*?^\2\};)", "struct Blob"),
        "@CAP@": "\n".join((_one(impl, r"^ *size_t hs_most = [^\n]*$", "hs_most"),
                            _one(impl, r"^ *static constexpr std::chrono::minutes HS_AGAIN[^\n]*$", "HS_AGAIN"),
                            _one(impl, r"^ *std::chrono::steady_clock::time_point hs_again[^\n]*$", "hs_again"),
                            _one(impl, r"^ *bool hs_short\(\) const \{[^\n]*$", "hs_short"),
                            _one(impl, r"^ *size_t hs_cap\(\) const \{[^\n]*$", "hs_cap"))),
        "@SWCK@": _one(impl, r"^(( *)struct SwCk \{\n.*?^\2\};)", "struct SwCk"),
        "@HELD@": _one(impl, r"^ *bool sw_ck_held\(int i\) const \{[^\n]*\}$", "sw_ck_held"),
        "@ROOM@": _one(impl, r"^(( *)size_t hs_room\(\) const \{\n.*?^\2\})", "hs_room"),
        "@KVRANGE@": _one(impl, r"^ *struct KvRange \{[^\n]*\};$", "struct KvRange"),
        "@PARKED@": _one(impl, r"^(( *)struct Parked \{\n.*?^\2\};)", "struct Parked"),
        "@TRACK@": _one(impl, r"^ *static constexpr bool KV_TRACK = [^\n]*;$", "KV_TRACK"),
        "@RANGES@": _one(impl, r"^ *static constexpr size_t PARK_RANGES = [^\n]*$", "PARK_RANGES"),
        "@NOTE@": _one(impl, r"^(( *)void kv_note\(int a, int b\) \{\n.*?^\2\})", "kv_note"),
        "@PIECE@": _one(impl, r"^ *struct HsPiece \{[^\n]*$", "struct HsPiece"),
        "@LIVEB@": _one(impl, r"^ *size_t live_bytes\(\) const \{[^\n]*\}$", "live_bytes"),
        "@CKITEM@": _one(impl, r"^ *size_t ck_item_bytes\(bool ring_ok\) const \{[^\n]*\}$", "ck_item_bytes"),
        "@OWNROWS@": _one(impl, r"^(( *)int own_rows_from\(int kvn\) const \{\n.*?^\2\})", "own_rows_from"),
        "@SEQTOP@": _one(impl, r"^ *int seq_top\(\) const \{[^\n]*\}$", "seq_top"),
        "@CKBLOCK@": _one(impl, r"^ *size_t ck_block_bytes\(\) const \{[^\n]*\}$", "ck_block_bytes"),
        "@AFTER@": _one(impl, r"^(( *)template <class F> static void after_launch\([^\n]*\{\n.*?^\2\})", "after_launch"),
        "@PINBUF@": _one(impl, r"^(( *)struct PinBuf \{\n.*?^\2\} keep_buf;)", "struct PinBuf"),
        "@STORE@": "\n".join([_cut(store, head, "host_store.cu") for head in STORE] +
                             [_cut(state, head, "state_files.cu") for head in KEEP]),
    }
    tu = TU
    for k, v in parts.items():
        tu = tu.replace(k, v)
    return tu


def _build(d, name, defines=()):
    cmd = compiler(d)
    if cmd is None:
        return None
    src = Path(d, name + ".cpp")
    src.write_text("".join(f"#define {x}\n" for x in defines) + _tu(), encoding="utf-8")
    lib = Path(d, name + (".dll" if os.name == "nt" else ".so"))
    r = subprocess.run(cmd(src.name, lib.name), cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
    L = ctypes.CDLL(str(lib))
    L.mkt_err.restype = ctypes.c_char_p
    L.mkt_token_bytes.restype = ctypes.c_longlong
    L.mkt_live_bytes.restype = ctypes.c_longlong
    L.mkt_ck_bytes.restype = ctypes.c_longlong
    return L


class _Case(unittest.TestCase):
    DEFINES = ()

    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-park-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cls.L = _build(cls.dir, "park", cls.DEFINES)
        if cls.L is None:
            raise unittest.SkipTest(NO_CXX)
        cls.addClassCleanup(unload, cls.L)

    def stats(self):
        o = (ctypes.c_longlong * 9)()
        self.L.mkt_stats(o)
        return dict(zip(("d2h", "h2d", "copied", "shadow", "glo", "ghi", "top", "used", "alloc"), list(o)))

    def err(self):
        return self.L.mkt_err().decode()

    def init(self, q8=1, ctx=400, chunk=256, budget=100000, kvrc=16, exact=1, ncks=4, dmem=0, live=1, main=0):
        self.L.mkt_init(q8, ctx, chunk, budget, kvrc, exact, ncks, dmem)
        if main:
            self.L.mkt_main_rows(main)
        self.L.mkt_keep_live(live)
        self.L.mkt_seed(1)
        self.ktb = self.L.mkt_token_bytes()
        self.ckb = self.L.mkt_ck_bytes()

    def park(self, k=2):
        pid = self.L.mkt_park(k)
        self.assertGreater(pid, 0, self.err())
        return pid

    def unpark(self, pid):
        self.assertEqual(self.L.mkt_unpark(pid), 1, self.err())


class ParkCopies(_Case):
    def test_random_calls_restore_what_a_full_copy_gives(self):
        # (q8 / fp16 KV, window rings with or without rings in the checkpoints, device checkpoints, chunks smaller than a
        # row's bytes and larger than an entry, budgets that evict the shadow and refuse parks)
        configs = [dict(), dict(q8=0), dict(kvrc=0, exact=0), dict(exact=0), dict(dmem=1, kvrc=0, exact=0, ncks=1),
                   dict(chunk=61), dict(chunk=4096), dict(main=60), dict(budget=500), dict(budget=1000, chunk=97), dict(live=0),
                   dict(live=0, kvrc=0, chunk=61), dict(live=0, budget=500)]
        total = [0] * 11
        for cfg in configs:
            for seed in range(1, 5):
                self.init(**cfg)
                step = self.L.mkt_fuzz(seed, 3000, cfg.get("ncks", 4))
                self.assertEqual(step, 0, f"{cfg} seed {seed}: step {step}: {self.err()}")
                c = (ctypes.c_longlong * 11)()
                self.L.mkt_counts(c)
                total = list(c)
        # (every path was reached: parks over the shadow, fresh and refused ones, partial and full unparks, side requests
        # with and without side_unpark / side_end_park, kept sequences dropped by a full store, checkpoint blocks kept by
        # a park over the shadow and left in their slots by an unpark)
        self.assertTrue(all(n > 20 for n in total), total)

    def test_a_longer_contexts_conversation_ends_before_the_last_partition(self):
        """main buffers of 160 rows and a window of one partition (32 here): from row 192 on a row depends on its context's length"""
        for exact, longer, P, want in ((1, 1, 160, 0), (1, 1, 192, 0), (1, 1, 224, 1), (1, 1, 384, 1), (1, 0, 224, 0), (1, 0, 384, 0), (0, 1, 384, 0)):
            self.init(main=160)
            self.assertEqual(self.L.mkt_takes(exact, longer, 384, P), want, (exact, longer, P, self.err()))
        self.init(main=160)  # (what the last conversation's rows were does not count for the next one)
        self.assertEqual([self.L.mkt_takes(1, longer, 384, 384) for longer in (1, 0, 1)], [1, 0, 1], self.err())
        self.init()  # (main buffers as long as the context: no row falls back)
        self.assertEqual(self.L.mkt_takes(1, 1, 384, 384), 0, self.err())

    def test_a_park_after_an_unpark_copies_only_the_rows_written_since(self):
        self.init()
        self.L.mkt_write(0, 300, 3)
        self.L.mkt_ck(0, 100, 1)
        pid = self.park()
        self.stats()
        self.unpark(pid)
        st = self.stats()
        self.assertEqual(st["h2d"], self.L.mkt_live_bytes(), st)  # (the device held every row: rings and state only)
        self.assertEqual(st["shadow"], 1, st)
        self.L.mkt_rewind(290)
        self.L.mkt_write(290, 320, 2)  # (a new turn from the end of the last one)
        self.park()
        st = self.stats()
        self.assertEqual(st["d2h"], self.L.mkt_live_bytes() + 32 * self.ktb, st)  # (rows 290 .. 321 and the state)
        self.assertEqual(st["shadow"], 0, st)  # (it became the entry)

    def test_without_the_live_state_only_rows_and_checkpoints_are_copied(self):
        self.init(live=0)
        self.L.mkt_write(0, 300, 0)
        self.L.mkt_ck(0, 200, 0)
        self.stats()
        a = self.park()
        self.assertEqual(self.stats()["copied"], 300 * self.ktb + self.ckb)
        self.unpark(a)
        self.assertEqual(self.stats()["copied"], 0)  # (the device and the slot held them)
        self.assertEqual(self.L.mkt_side_begin(), 1)
        self.assertEqual(self.stats()["used"], 256)  # (one chunk; rows go aside when the side request writes them)
        self.L.mkt_write(0, 50, 0)
        self.assertEqual(self.stats()["d2h"], 300 * self.ktb)  # (no window ring row)
        self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(ctypes.c_int())), 1, self.err())
        self.L.mkt_budget(0)
        self.assertEqual(self.L.mkt_side_begin(), 0)  # (no store: refused)

    def test_an_unpark_copies_only_the_rows_another_conversation_wrote(self):
        self.init()
        self.L.mkt_write(0, 300, 0)
        a = self.park()
        self.L.mkt_reset()
        self.L.mkt_write(0, 50, 2)  # (a short conversation in the same rows)
        self.park()
        self.stats()
        self.unpark(a)
        st = self.stats()
        self.assertEqual(st["h2d"], self.L.mkt_live_bytes() + 52 * self.ktb, st)
        self.assertEqual(st["copied"], st["h2d"], st)  # (store_info's last_bytes: the bytes copied)

    def test_a_park_right_after_an_unpark_copies_no_row(self):
        # (a new session that only shares a parked conversation's system prompt: unpark, park it again, resume at its pin)
        self.init()
        self.L.mkt_write(0, 300, 0)
        self.L.mkt_ck(1, 64, 1)
        a = self.park()
        self.L.mkt_reset()
        self.L.mkt_write(0, 40, 0)
        self.park()
        self.unpark(a)
        self.stats()
        b = self.park()
        st = self.stats()
        self.assertEqual(st["d2h"], self.L.mkt_live_bytes(), st)
        self.assertEqual(st["copied"], self.L.mkt_live_bytes(), st)  # (its pinned checkpoint's block stays too)
        self.L.mkt_rewind(64)
        self.L.mkt_write(64, 90, 0)  # (the new session from the pin)
        self.stats()
        self.unpark(b)
        self.assertEqual(self.stats()["h2d"], self.L.mkt_live_bytes() + 26 * self.ktb)

    def test_a_shadow_that_does_not_begin_at_row_0_is_not_built_on(self):
        self.init()
        self.L.mkt_write(0, 300, 0)
        self.unpark(self.park())
        self.L.mkt_shadow_from(5)
        self.stats()
        a = self.park()
        self.assertEqual(self.stats()["d2h"], self.L.mkt_live_bytes() + 300 * self.ktb)  # (a full copy)
        self.L.mkt_reset()
        self.L.mkt_write(0, 300, 0)
        self.unpark(a)

    def test_an_unpark_copies_only_the_checkpoints_their_slots_lost(self):
        self.init()
        self.L.mkt_write(0, 300, 0)
        self.L.mkt_ck(0, 100, 0)
        self.L.mkt_ck(1, 200, 0)
        a = self.park()
        self.L.mkt_reset()
        self.L.mkt_write(0, 50, 0)
        self.L.mkt_ck(2, 40, 0)  # (another conversation's checkpoint in a slot of its own)
        self.park()
        self.stats()
        self.unpark(a)
        self.assertEqual(self.stats()["copied"], self.L.mkt_live_bytes() + 50 * self.ktb)  # (no block copied)
        a = self.park()
        self.assertEqual(self.stats()["copied"], self.L.mkt_live_bytes())  # (again: nothing but the rings and state)
        self.L.mkt_reset()
        self.L.mkt_write(0, 50, 0)
        self.L.mkt_ck(1, 40, 0)  # (now over one of a's)
        self.park()
        self.stats()
        self.unpark(a)
        self.assertEqual(self.stats()["copied"], self.L.mkt_live_bytes() + 50 * self.ktb + self.ckb)

    def test_slots_holding_a_parked_block_are_known(self):
        # (ck_assign hands them out last: tests/test_ck_pool.py)
        self.init()
        self.L.mkt_write(0, 100, 0)
        self.L.mkt_ck(0, 30, 0)
        self.L.mkt_ck(1, 60, 0)
        a = self.park()
        self.assertEqual([self.L.mkt_kept(i) for i in range(4)], [1, 1, 0, 0])
        self.L.mkt_reset()
        self.L.mkt_write(0, 20, 0)
        self.L.mkt_ck(1, 10, 0)  # (slot 1 rewritten: a's block there is gone)
        self.assertEqual([self.L.mkt_kept(i) for i in range(4)], [1, 0, 0, 0])
        self.unpark(a)  # (the shadow's: both again)
        self.assertEqual([self.L.mkt_kept(i) for i in range(4)], [1, 1, 0, 0])

    def test_a_park_or_unpark_with_a_parallel_slot_live_is_refused(self):
        # (every caller puts a live slot away first: each slot call on return, the lazy swap-out's own_live)
        self.init()
        self.L.mkt_write(0, 100, 0)
        a = self.park()
        self.L.mkt_live(0)
        self.assertEqual(self.L.mkt_park(2), -3)
        self.assertIn("parallel slot", self.err())
        self.L.mkt_live(-1)
        self.L.mkt_reset()
        self.L.mkt_write(0, 40, 0)
        self.L.mkt_live(0)
        self.assertEqual(self.L.mkt_unpark(a), -4)
        self.assertIn("parallel slot", self.err())
        self.L.mkt_live(-1)
        self.L.mkt_write(0, 40, 0)  # (the refused unpark reset the live sequence: unpark's first step)
        self.unpark(a)  # (the entry is still there, and still right)

    @staticmethod
    def where(*pats):
        """{(file, enclosing MKEngine / Impl function): lines} of the host sources' code (comments cut) matching a pattern"""
        got = {}
        for f in sorted(list(ROOT.glob("*.cu")) + list(ROOT.glob("*.cpp")) + list(ROOT.glob("*.h"))):
            if f.name == "qwen38_mk.cu":  # (device code: cB, the view tables)
                continue
            fn = None
            for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                m = re.match(r"^(?:[\w:<>*&, ]+ )?MKEngine::(?:Impl::)?(?:ShareLend::)?(~?\w+)\(", ln)
                if m:
                    fn = m[1]
                code = ln.split("//")[0]
                if any(re.search(p, code) for p in pats):
                    got.setdefault((f.name, fn), []).append(i)
        return got

    def test_only_the_constructor_and_lane_swap_set_the_kv_buffers(self):
        # every store copy lives in the Impl and maps rows through hb: the own sequence's KV buffers (and their format,
        # row stride, rings) are set by the constructor and only exchanged by lane_swap (a slot's state in, then back)
        fields = r"(?:kc|vc|ksc|vsc|kvp|kvs|kvrp|kvrs|kvb|kvr|kvrv|kvrow|ctx|kvn|kvq8|kvwin|kvrc)"
        own = r"(?:^|[^\w.>])(?:(?:I|p|p_|this)(?:\.|->))?"
        got = self.where(own + r"hb\." + fields + r"\b(?:\[[^\]]*\])*\s*=(?!=)",
                         r"(?:^|[;{])\s*(?:(?:I|p|p_|this)(?:\.|->))?hb\s*=(?!=)",  # (the member as a whole, not a local hb)
                         r"swap\(\s*(?:(?:I|p|p_)(?:\.|->))?hb\b", r"memcpy\(\s*&\s*(?:(?:I|p|p_)(?:\.|->))?hb\b")
        self.assertEqual(sorted(got), [("lanes.cu", "lane_swap"), ("loader.cu", "Impl")], got)

    def test_the_checkpoint_pool_is_set_by_its_allocation_and_freed_with_the_engine(self):
        # a parked block refers to a slot of the engine's own pool: the pool (the vector ck) changes only in ck_alloc and
        # lane_swap (a slot's own pool in, then back), its slots' memory only there and in the parallel slots' own pools
        # (ck_new_slots); ck_alloc runs from the constructor only, ck_free from release only (with the store). share_take and
        # ShareLend change the pool of a parallel slot that a slot call has made live, never the engine's own
        own = r"(?:^|[^\w.>])(?:(?:I|p|p_|this)(?:\.|->))?"
        pool = self.where(own + r"ck\s*=(?!=)", own + r"ck\.(?:resize|erase|push_back|clear|assign|emplace\w*|insert|pop_back|swap)\(",
                          r"swap\(\s*(?:(?:I|p|p_)(?:\.|->))?ck\b")
        self.assertEqual(sorted(pool), [("ck_pool.cu", "ck_alloc"), ("lanes.cu", "ShareLend"), ("lanes.cu", "lane_swap"),
                                        ("lanes.cu", "share_take"), ("lanes.cu", "~ShareLend")], pool)
        users = self.where(r"\bshare_take\(", r"\bShareLend \w+\(")
        self.assertEqual(sorted(k for k in users if k[0] != "engine_impl.h"),
                         [("lanes.cu", "share_take"), ("lanes.cu", "slot_begin"), ("lanes.cu", "slot_prefill")], users)
        lanes = (ROOT / "lanes.cu").read_text(encoding="utf-8")
        for call, first in (("I.share_take(", "int MKEngine::slot_begin("), ("ShareLend lend(", "int MKEngine::slot_prefill(")):
            body = lanes[lanes.index(first):]
            self.assertLess(0, body.index("I.lane_in(slot);"))
            self.assertLess(body.index("I.lane_in(slot);"), body.index(call))
        mem = self.where(r"\.(?:mem|ring|dmem|hhist|hdev)\s*=(?!=)")
        self.assertEqual(sorted(mem), [("ck_pool.cu", "ck_alloc"), ("lanes.cu", "ck_new_slots")], mem)
        calls = {n: sorted(self.where(r"(?:^\s*|[;{}]\s*)(?:p->|I\.|this->)?" + n + r"\(\);")) for n in ("ck_alloc", "ck_free")}
        self.assertEqual(calls, {"ck_alloc": [("loader.cu", "Impl")], "ck_free": [("engine.cu", "release")]}, calls)

    def test_a_checkpoint_written_without_a_new_generation_is_caught(self):
        # the checks see what the generations guard: a block rewritten under the generation an entry recorded stays stale
        self.init()
        self.L.mkt_write(0, 100, 0)
        self.L.mkt_ck(0, 50, 0)
        self.unpark(self.park())
        self.L.mkt_ckgen(0)
        self.L.mkt_ck(0, 50, 0)
        self.L.mkt_ckgen(1)
        self.assertEqual(self.L.mkt_park(2), -2)
        self.assertIn("checkpoint block differs", self.err())

    def test_a_store_that_page_locked_memory_runs_out_for_keeps_what_it_has(self):
        self.init()
        self.addCleanup(self.L.mkt_host, -1)
        self.L.mkt_store.restype = ctypes.c_longlong
        self.L.mkt_write(0, 200, 0)
        a = self.park()
        n = self.L.mkt_store(2)
        self.assertEqual((self.L.mkt_store(0), self.L.mkt_store(1)), (100000, 100000 - n))
        self.L.mkt_host(3)  # (three more chunks)
        self.L.mkt_reset()
        self.L.mkt_write(0, 200, 0)
        self.assertEqual(self.L.mkt_park(1), -1, self.err())
        self.assertEqual([self.L.mkt_store(k) for k in range(3)], [n + 3, 3, n + 3])  # (the budget in effect, its room)
        self.L.mkt_drop(a)
        self.park(1)  # (within what it holds)
        self.L.mkt_host(-1)
        self.L.mkt_budget(100000)  # (a budget set again: it grows again)
        self.assertEqual(self.L.mkt_store(0), 100000)

    def test_a_capped_store_tries_page_locked_memory_again_later(self):
        self.init()
        self.addCleanup(self.L.mkt_host, -1)
        self.L.mkt_store.restype = ctypes.c_longlong
        self.L.mkt_write(0, 200, 0)
        a = self.park()
        n = self.L.mkt_store(2)
        self.L.mkt_host(0)
        self.assertEqual(self.L.mkt_park(1), -1, self.err())
        self.L.mkt_host(-1)  # (there is memory again)
        self.assertEqual((self.L.mkt_park(1), self.L.mkt_store(0)), (-1, n))  # (not tried at every call)
        self.L.mkt_later()
        self.assertEqual(self.L.mkt_store(0), 100000)  # (its callers count with the budget again)
        b = self.park(1)
        self.assertGreater(self.L.mkt_store(2), n)
        self.assertEqual(self.L.mkt_store(0), 100000)
        # a side request: a try that is due comes before it starts, and the cap that try finds holds while it runs
        n = self.L.mkt_store(2)
        self.L.mkt_host(0)
        self.assertEqual(self.L.mkt_side_begin(), 0)  # (no free chunk: refused)
        self.L.mkt_drop(a)
        self.L.mkt_drop(b)
        self.L.mkt_later()
        self.assertEqual((self.L.mkt_side_begin(), self.L.mkt_store(0)), (0, n))  # (the caller makes room within the cap)
        self.assertEqual(self.L.mkt_side_begin(), 1, self.err())
        self.L.mkt_later()
        self.assertEqual(self.L.mkt_store(0), n)
        self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(ctypes.c_int())), 1, self.err())
        self.L.mkt_host(-1)
        self.assertEqual((self.L.mkt_side_begin(), self.L.mkt_store(2)), (1, n + 1), self.err())
        self.assertEqual(self.L.mkt_store(0), 100000)

    def failing(self, start, call):
        """start(), then call() with its n-th host allocation failing, for n = 1, 2, .. until none does: yields (n, its result)"""
        for n in range(1, 500):
            start()
            self.L.mkt_arm(n)
            r = call()
            self.L.mkt_arm(0)
            if not self.L.mkt_fired():
                self.assertGreater(n, 5, "the failing allocation is not the library's: no fault was injected")
                return
            yield n, r
        self.fail("no end of the call's allocations")

    def test_a_park_that_runs_out_of_host_memory_changes_nothing(self):
        def start():
            self.init()
            self.L.mkt_write(0, 300, 0)
            self.L.mkt_ck(0, 100, 1)
            self.L.mkt_ck(1, 200, 0)
            self.unpark(self.park())  # (the next park goes over the shadow)
            self.L.mkt_rewind(290)
            self.L.mkt_write(290, 320, 0)

        for n, r in self.failing(start, lambda: self.L.mkt_park(2)):
            self.assertIn(r, (-1, -3), f"allocation {n}: {self.err()}")
            self.assertTrue(self.L.mkt_store_ok(), f"allocation {n}: {self.err()}")
            a = self.L.mkt_park(2)  # (again, with memory: whole, over the shadow or fresh)
            self.assertGreater(a, 0, f"allocation {n}: {self.err()}")
            self.L.mkt_reset()
            self.L.mkt_write(0, 330, 0)  # (another conversation in all of its rows)
            self.assertEqual(self.L.mkt_unpark(a), 1, f"allocation {n}: {self.err()}")

    def test_a_side_request_that_runs_out_of_host_memory_does_not_start(self):
        def start():
            self.init()
            self.L.mkt_write(0, 300, 0)
            self.L.mkt_ck(0, 100, 0)

        for n, r in self.failing(start, self.L.mkt_side_begin):
            self.assertIn(r, (0, -3), f"allocation {n}")
            self.assertTrue(self.L.mkt_store_ok(), f"allocation {n}: {self.err()}")
            self.assertGreater(self.L.mkt_park(1), 0, f"allocation {n}: {self.err()}")  # (no side request runs)
            self.assertEqual(self.L.mkt_side_begin(), 1, f"allocation {n}: {self.err()}")
            self.L.mkt_write(0, 60, 0)
            self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(ctypes.c_int())), 1, f"allocation {n}: {self.err()}")

    def test_copies_aside_that_run_out_of_host_memory_count_as_a_full_store(self):
        # (an item listed without its bytes would come back as other bytes: the kept sequence goes instead, and a kept
        # checkpoint stays in its slot, which the side request then leaves alone)
        def start(**kw):
            self.init(**kw)
            self.L.mkt_write(0, 300, 0)
            self.L.mkt_ck(0, 100, 0)
            self.assertEqual(self.L.mkt_side_begin(), 1, self.err())

        pid = ctypes.c_int()
        for n, r in self.failing(lambda: start(chunk=4096), lambda: self.L.mkt_need(60)):
            self.assertEqual(r, 1, f"allocation {n}: {self.err()}")  # (the side request goes on)
            self.L.mkt_write(0, 60, 0)
            self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(pid)), 0, f"allocation {n}: {self.err()}")
        for n, r in self.failing(start, lambda: self.L.mkt_take(0)):
            self.assertEqual(r, 0, f"allocation {n}: {self.err()}")
            self.L.mkt_write(0, 60, 0)
            self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(pid)), 1, f"allocation {n}: {self.err()}")

    def test_an_unpark_that_runs_out_of_host_memory_leaves_an_empty_sequence(self):
        # (the entry's recurrent state is on the device before the host has its sequence: reported as a failed device call,
        # or the next prompt would be fed from position 0 on that state)
        def start():
            self.init()
            self.L.mkt_write(0, 300, 0)
            self.L.mkt_ck(0, 100, 0)
            self.a = self.park()
            self.L.mkt_reset()
            self.L.mkt_write(0, 50, 0)

        for n, r in self.failing(start, lambda: self.L.mkt_unpark(self.a)):
            self.assertEqual(r, -4, f"allocation {n}: {self.err()}")
            self.assertIn("unpark stopped part way: ", self.err())
            self.assertTrue(self.L.mkt_empty(), f"allocation {n}")
            self.assertTrue(self.L.mkt_store_ok(), f"allocation {n}: {self.err()}")
            self.L.mkt_write(0, 40, 0)
            self.unpark(self.a)  # (the entry is still there, and still right)

    def test_a_side_unpark_that_runs_out_of_host_memory_leaves_the_side_request_empty(self):
        # (the kept sequence stays aside and comes back; the C API drops it only after an MKCudaError)
        def start():
            self.init(chunk=4096)
            self.L.mkt_write(0, 300, 0)
            self.L.mkt_ck(0, 100, 0)
            self.a = self.park()
            self.L.mkt_reset()
            self.L.mkt_write(0, 200, 0)
            self.L.mkt_ck(0, 150, 0)  # (the kept one's checkpoint in the slot of the entry's)
            self.assertEqual(self.L.mkt_side_begin(), 1, self.err())

        pid, seen = ctypes.c_int(), set()
        for n, r in self.failing(start, lambda: self.L.mkt_side_unpark(self.a)):
            self.assertIn(r, (1, -3), f"allocation {n}: {self.err()}")  # (1: it failed in the copies aside)
            self.assertEqual(self.L.mkt_empty(), r == -3, f"allocation {n}")
            self.L.mkt_write(0, 40, 0)  # (the side request goes on, from its start)
            end = self.L.mkt_side_end(-1, ctypes.byref(pid))
            self.assertIn(end, (0, 1) if r == 1 else (1,), f"allocation {n}: {self.err()}")
            seen.add((r, end))
            if r == -3:
                self.unpark(self.a)
        self.assertEqual(seen, {(1, 0), (1, 1), (-3, 1)})

    def test_a_side_request_whose_end_fails_leaves_no_entry(self):
        pid = ctypes.c_int()
        for fail, text in ((1, "a failed copy"), (2, "side_end_park stopped part way: no more (the sequence needs a reset)")):
            self.init()
            self.L.mkt_write(0, 300, 0)
            self.assertEqual(self.L.mkt_side_begin(), 1, self.err())
            self.L.mkt_write(0, 60, 0)
            self.L.mkt_fail_wait(fail)  # (the wait for the kept sequence's copies: the side request's entry is made by then)
            self.assertEqual(self.L.mkt_side_end(1, ctypes.byref(pid)), -4)
            self.L.mkt_fail_wait(0)
            self.assertEqual(self.err(), text)
            self.assertEqual((pid.value, self.L.mkt_entries()), (0, 0))  # (an entry nobody has the id of would stay)
            self.assertTrue(self.L.mkt_store_ok(), self.err())
            self.L.mkt_write(0, 40, 0)  # (both conversations are gone, the engine and its store work on)
            self.assertEqual(self.L.mkt_side_begin(), 1, self.err())
            self.L.mkt_write(0, 60, 0)
            self.assertEqual(self.L.mkt_side_end(1, ctypes.byref(pid)), 1, self.err())
            self.assertEqual(self.L.mkt_entries(), 1)

    def test_a_side_request_gives_the_shadow_back(self):
        self.init()
        self.L.mkt_write(0, 300, 0)
        self.unpark(self.park())
        self.assertEqual(self.L.mkt_side_begin(), 1)
        self.L.mkt_write(0, 30, 0)  # (the side request's own prompt over the kept rows)
        pid = ctypes.c_int()
        self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(pid)), 1, self.err())
        st = self.stats()
        self.assertEqual((st["shadow"], st["glo"], st["ghi"]), (1, 2**31 - 1, 0), st)  # (all its rows match again)
        self.L.mkt_write(300, 310, 0)
        self.park()
        self.assertEqual(self.stats()["d2h"], self.L.mkt_live_bytes() + 10 * self.ktb)

    def test_the_shadow_is_not_in_use_and_goes_first_when_the_store_is_full(self):
        self.init(chunk=1024, budget=0)
        self.L.mkt_write(0, 300, 0)
        self.L.mkt_budget(-(-(300 * self.ktb + self.L.mkt_live_bytes()) // 1024))  # (one entry's room)
        self.unpark(self.park())
        st = self.stats()
        self.assertEqual((st["shadow"], st["used"]), (1, 0), st)  # (in use: nothing; every chunk is the shadow's)
        self.assertEqual(self.L.mkt_side_begin(), 1)  # (its copies need chunks: the shadow's go)
        self.assertEqual(self.stats()["shadow"], 0)
        pid = ctypes.c_int()
        self.assertEqual(self.L.mkt_side_end(-1, ctypes.byref(pid)), 1, self.err())
        self.L.mkt_reset()
        self.L.mkt_write(0, 290, 0)
        self.park()  # (another conversation's park: no row of the shadow matches, its chunks are taken)

    def test_a_write_the_engine_does_not_note_is_caught(self):
        # the checks see what the notes guard: an unnoted write inside the shadow's rows leaves a stale row in the next
        # entry built over it
        self.init()
        self.L.mkt_write(0, 100, 0)
        self.unpark(self.park())
        self.L.mkt_note(0)
        self.L.mkt_write(10, 20, 0)
        self.L.mkt_note(1)
        self.L.mkt_write(20, 110, 0)
        self.assertEqual(self.L.mkt_park(2), -2)
        self.assertIn("KV piece differs", self.err())


class ParkCopiesFlip(_Case):
    """a -DMK_TEST_PARK_FLIP=1 build: a park over the shadow leaves one wrong byte in a row it kept, an unpark one in a row
    it left on the device, which the checks see (the GPU check of the same build: capi_checks' park cases FAIL)"""
    DEFINES = ("MK_TEST_PARK_FLIP 1",)

    def test_the_skipped_copies_are_caught(self):
        self.init()
        self.L.mkt_write(0, 300, 0)
        a = self.park()  # (fresh: nothing kept, nothing flipped)
        self.L.mkt_reset()
        self.L.mkt_write(0, 50, 0)
        self.park()
        self.assertEqual(self.L.mkt_unpark(a), -1)  # (rows 50 .. 299 left on the device: one flipped)
        self.assertIn("KV rows differ", self.err())
        self.init()
        self.L.mkt_write(0, 100, 0)
        a = self.park()
        self.L.mkt_reset()
        self.L.mkt_write(0, 100, 0)  # (every row rewritten: a full restore, nothing left, nothing flipped)
        self.park()
        self.unpark(a)
        self.L.mkt_write(100, 110, 0)
        self.assertEqual(self.L.mkt_park(2), -2)  # (rows 0 .. 99 kept from the shadow: one flipped in the entry)
        self.assertIn("KV piece differs", self.err())


class ParkCopiesKvEmu(_Case):
    """an MK_KV_EMU build (k_kv_demote rewrites rows it does not note): every park and unpark copies every row"""
    DEFINES = ("MK_KV_EMU 1",)

    def test_every_row_is_copied(self):
        self.init()
        self.L.mkt_write(0, 300, 0)
        a = self.park()
        self.unpark(a)
        self.assertEqual(self.stats()["h2d"], self.L.mkt_live_bytes() + 300 * self.ktb)
        self.L.mkt_note(0)
        self.L.mkt_write(10, 20, 0)  # (not noted: still restored right)
        self.L.mkt_note(1)
        b = self.park()
        self.assertEqual(self.stats()["d2h"], self.L.mkt_live_bytes() + 300 * self.ktb)
        self.unpark(b)
        for seed in range(1, 4):
            self.init()
            self.assertEqual(self.L.mkt_fuzz(seed, 2000, 4), 0, self.err())


if __name__ == "__main__":
    unittest.main()
