// MKEngine::Impl: the engine's host-side state and its members' declarations (definitions: engine.cu and the group
// files it lists). Host files only: the device TUs are reached through mk_launch.h.
#pragma once

#include <array>
#include <deque>
#include <exception>
#include <future>
#include "env_num.h"
#include "mk_shared.cuh"
#include "mk_launch.h"
#include "sketch.h"
#include "host_pin.h" // (every pinned host allocation: mk_host_alloc / mk_host_free)
#include "byte_ranges.h"
#include "copy_index.h"
#include "watchdog.h" // (before loader.cuh, which uses it inside namespace mk)

using namespace mk;

// test build (-DMK_TEST_PARK_FLIP=1): a park that keeps KV rows of the shadow flips one byte of such a row in its entry,
// an unpark that leaves rows on the device one byte of such a row there, so the restored state differs from a fresh
// prefill (scripts/capi_checks.py's park cases fail): the copies they skip are skipped
#ifndef MK_TEST_PARK_FLIP
#define MK_TEST_PARK_FLIP 0
#endif

// the loader's host helpers (types of Impl's members): one definition for every host file
namespace mk {
#include "loader.cuh"
#include "wv_host.cuh"
} // namespace mk

struct MKEngine::Impl {
    gguf::File file;
    LoadClock lc;                         // load phases (MK_LOADLOG=1 prints them)
    lclk::time_point t_load = lclk::now(); // (after the GGUF parse)
    ModelW hw{};
    Bufs hb{};
    std::vector<void *> allocs;
    void * embd_host = nullptr;
    int ctx;
    int nsm = 0;
    float smp_temp = 0.f, smp_top_p = 1.f, smp_min_p = 0.f; // sampling (temp 0: greedy)
    int smp_top_k = TOPK_MAX;
    unsigned long long smp_seed = 0;
    int ndraft;          // MTP drafts the next launch produces (at most; the gate may stop earlier)
    int nd_avail;        // drafts produced by the previous launch (verified by the next decode cycle)
    bool all_acc = true; // the last decode cycle accepted all of its drafts
    int last_acc = 0;    // drafts the last decode cycle accepted
    // After book_set (unpark, side_unpark, side_end) the device holds another sequence's decode-only state. stale_replay:
    // the DeltaNet replay rows of the drafts accepted since dn_c (kvgb) and the drafts' q' (dq), until the sequence's next
    // launch rewrites them; stale_pcnt: the response's penalty counts (pcnt), until its next prefill restarts them.
    // step_live refuses a step that would read them; a prefill rebuilds all of it (it refeeds from dn_c).
    bool stale_replay = false, stale_pcnt = false;
    // keep_live: the host copy of a parked or set-aside sequence holds its live recurrent state and window rings, so a
    // prefill can go on from its end. MK_EXACT with MK_STORE_LIVE=0: it does not, for a caller that resumes such a sequence
    // only at a checkpoint, whose restore overwrites both (the exact-reuse server). live_void: a sequence came back that
    // way (book_set), and the device's state and rings are not its own until rewind_to or reset; live_ok refuses what
    // would read them
    bool keep_live = true, live_void = false;
    void live_ok(const char * what) const {
        if (live_void)
            throw std::runtime_error(std::string(what) + ": this conversation came back without its recurrent state "
                                                         "(MK_STORE_LIVE=0): rewind to a checkpoint or reset first");
    }
    // draft-depth policy (MKEngine::set_policy). Default: up to n_draft drafts, the on-device gate on the running
    // product c_k of the MTP's own top-1 probabilities stops drafting after draft k >= 2 when c_k < 0.4 and drops
    // the deepest draft when its c_k < 0.4 (at depth 4: the 4th, the T = 5 verify row; thresholds tuned on replayed
    // decode logs); above depth 5 g7's gates (below) replace these; sampled drafts when sampling.
    // "depth=0,drop=0,stop=0,chain=0,h1=0": depth rule 0, no stop gates, top-1 drafts when sampling; the
    // one gate left drops the deepest draft when its own probability (chain=0, not the product) is below droplast 0.4.
    struct Policy {
        int depth = 1;       // 0: n_draft - 1 after a cycle with a rejection (at least 3), 1: always n_draft,
                             // 2: 1 + the accepted count of the last cycle (clamped to [dmin, n_draft])
        int dmin = 1;
        // generalised gate (any depth): stop after draft k >= 1 below 0.4, drop the deepest draft (k = n_draft - 1, the
        // T = n_draft + 1 verify row) below drop_last (at n_draft 4: the default gates above)
        static std::array<float, MAXD - 1> stop_init() {
            std::array<float, MAXD - 1> a{};
            for (int k = 1; k < MAXD - 1; k++) a[k] = 0.4f;
            return a;
        }
        std::array<float, MAXD - 1> gate_drop{}, gate_stop = stop_init();
        float drop_last = 0.4f;
        // context cap: from position dctx on, at most 4 drafts (T <= 5: at long context the wide pass's second
        // head-group pass over K / V costs more than drafts 5..7 gain)
        int dctx = INT_MAX;
        // g7 (default on): at depth > 5 (the wide tier T 6-8 costs the same per cycle, a draft there only its ~0.5 ms MTP
        // pass) the gates are stop after drafts 2-4 below 0.25, drop draft 5 below 0.3 (stay at T <= 5), stop after drafts
        // 5-6 below 0.3, never drop the deepest draft (greedy output is unchanged; values from a policy search on logged
        // drafts). Any explicit stop / drop key turns it off.
        int g7 = 1;
        float dstop = 0.5f, tier = 3.0f; // deep chain: g7's stop past draft 7; drafts 8.. verified if their chain sum >= tier
        int gate_chain = 1;
        int h1 = 1; // sampling: sampled drafts (Launch::spec_smp)
        // blk: sampled drafts of the engine's own sequence are verified as one block (Launch::blk). A late draft can then save
        // an earlier one, so chains pay longer than g7 lets them run, and two row counts are enough: 4 drafts always (5 rows),
        // and all n_draft (the 8-row pass) when the chain's confidence after draft 4 is bstop or more (-1: bstop_at, the
        // deeper the context the more a wide pass costs). Parallel slots: lblk
        int blk = 1;
        float bstop = -1.f;
        static float bstop_at(int pos) { return std::min(0.1f + 1.5e-6f * (float) pos, 0.45f); }
        int reuse = 1; // with blk: the rows behind a rejection help the next drafts (Launch::reuse)
        // lookup (copy) drafts (step_live, cp_plan): copy 1 proposes the tokens that followed the newest earlier occurrence
        // of the sequence's last cmin tokens (a lookup cycle accepting fewer than cmiss of them doubles that length, up to
        // cmax; one accepting all steps it back down); ctail: the MTP drafts kept at the tail of a lookup cycle whose
        // source goes on; cwide 0: lookup cycles verify at most 8 rows
        int copy = 0, cmin = 16, cmiss = 4, cmax = 36, ctail = 0, cwide = 1;
        // the draft vocabulary. newest: of a sequence with more than DV_WORDS words, those used last (0: the first); feed: in a
        // sampled reply also the best `feed` words of each verified row (0: none)
        int newest = 1, feed = 8;
        // forms of the decode kernel's phases that give the same bits (ModelW::tune, mix8, mix5). 8-row launches gain from
        // about 27k positions on, launches of up to 5 rows at no context
        int tune = TUNE_ALL, mix8 = 28672, mix5 = INT_MAX;
        // mtp1: in contexts of dlfrom positions and more the draft head's passes run one row from the attention on, the same drafts
        // (ModelW::mtp1). With it, dlist: the draft steps after a launch's first read this many blocks of 32 positions, those that
        // weighed most in the first one, and the newest 1,024 positions (0: every position); 266 fill the attention's 80 items
        // evenly. Below about 11k positions the list costs more than it saves
        int mtp1 = 1, dlist = 266, dlfrom = 12288;
        // two parallel slots draft up to n_draft under g7's gates and take the wide pass when their first three confidences promise
        // LWIDE_MIN tokens more there than at 4 rows each (lanes_T, lanes_gates; other drafts, the same distribution)
        int lwide = 0;
        static constexpr float LWIDE_MIN = 1.f;
        // launches of this many slots or more verify sampled drafts as one block, blk's rule at their own row counts (5: never)
        int lblk = 5;
        int dsk = 1; // the draft head on the 1-bit sketch (0: on the rows themselves or their Q4_K copy)
        int msk = 1; // the main head on it (MK_HEAD_SK); 2: beside the full pass, every row compared
        int loud = 1; // decode keeps the loud channel out of its int8 rounding, where the load made its columns (LayerW::dattn; other bits)
    } pol;
    // set_policy's text -> the policy, and dq4 (-1: not named); a malformed or out-of-range value throws
    static Policy policy_parse(const std::string & spec, int & dq4);
    int sk_on(const Policy & p) const { return p.dsk && sk_rows ? sk_rows : 0; } // ModelW::sk_draft
    int sk_main_on(const Policy & p) const { return head_sk ? p.msk : 0; }       // ModelW::sk_main
    void sk_report();                                                            // the counters of cB.skm, to stderr (msk=2, MK_VERBOSE)
    void set_tune(const Policy & p); // p's forms of the kernel (tune .. dlfrom, dsk, msk) to the device, from the next launch on
    // the policy's draft depth at position pos: n_draft, or at most 4 from Policy::dctx on
    int depth_top(int pos) const { return pos >= pol.dctx ? std::min(n_draft_max, 4) : n_draft_max; }
#if MK_SPEC_LOG
    FILE * slog = nullptr;               // MK_SPEC_LOG_FILE: one JSON line per decode cycle
    std::vector<float2> slog_q;          // dlog of the drafts the next cycle verifies
    void slog_drafts();
#endif
    std::vector<int> seq; // the sequence so far: prompt(s) and emitted tokens (position = index)
    // Lookup (copy) drafts (Policy::copy; the engine's own sequence only, never a parallel slot). cix: seq's lookup state,
    // cut or cleared wherever seq shrinks or is replaced, swapped with a lane's; cp_orc: MK_COPY_ORACLE's sequences (the
    // source instead of seq's own text); cp_k: the lookup drafts the last decode step verified (0: the MTP's)
    CopyIndex cix;
    std::vector<std::vector<int>> cp_orc;
    int cp_k = 0;
    int * cp_pin = nullptr; // cp_put's pinned staging: [0, MAXD - 1) tok[1 ..], [MAXD] 0 (dsmp)
    // the most lookup drafts a cycle at position n verifies: the current depth (depth_top: n_draft, 4 from dctx on), and
    // more than 7 (the 16-row pass) only when the engine was also built with -d 8 or more (deep_why held at its load, the
    // partials exist; cwide), more than 4 only when the depth is (the q8 cache and the grid were checked at load); each
    // only where all of its rows lie in one attention partition
    int cp_kmax(int n) const;
    // the cycle's lookup drafts into d (k 0: none, the cycle verifies the MTP's). The choice reads committed tokens and
    // the accept counts of finished cycles only, never a probability, so a sampled request keeps its distribution
    CopyPlan cp_plan(int n, int * d);
    // d[0, k) become tok[1 .. k] of the next launch, the padding rows' slots after them the last draft (every slot a padded
    // pass reads holds a valid id), dsmp 0 (point masses): the device's ctl on stream 0, and hctl
    void cp_put(const int * d, int k);
    // Images (MKEngine::MKImage): spans of positions whose input is an embedding row, with M-RoPE positions. llama.cpp's
    // layout for Qwen-VL (mtmd, IMROPE): the span's rope base r is the position after the text before it; raster row q
    // has (t, h, w) = (r, r + q / nx, r + q % nx), RoPE frequency i takes t, h, w for i % 3 = 0, 1, 2 (sections 11 / 11 /
    // 10 of the 32 pairs); the text after the span continues at r + max(nx, ny), so each span shifts the rope position of
    // everything after it down by nx * ny - max(nx, ny). Attention stays causal in sequence order (llama.cpp's 2D mask
    // over (t, h, w) orders a span's rows by raster position, which is their sequence order). Only hb.rope changes: its
    // row n holds the (cos, sin) of position n's rope angles, so the decode and prefill kernels index it by sequence
    // position (as for text). rope_base is the plain table (row p = position p; the load's, made again for the first image):
    // every rewritten row is a gather from it.
    struct Span {
        int pos, nx, ny;
        bool operator==(const Span & o) const { return pos == o.pos && nx == o.nx && ny == o.ny; }
        int n() const { return nx * ny; }
    };
    std::vector<Span> spans;      // the images in seq (ascending, disjoint)
    std::vector<Span> rope_spans; // the spans hb.rope's rows reflect (an empty one: its rows from pos on are undefined)
    std::vector<float2> rope_base;
    // the plain RoPE table of `rows` positions: row p, pair i = (cos, sin) of the double angle p * ROPE_BASE^(-2i / 64).
    // The 32 frequencies once (pow at run time, as per element), the rows on the loader's threads: the same values.
    static std::vector<float2> rope_table(int rows);
    // MK_ROPE_WIN: the device holds only ROWS rows of the table, from row lo on (1 MiB; the whole table takes 256 bytes per
    // position of the context), and hb.rope points as far before them as row 0 would lie. The engine's own sequence only (a
    // parallel slot reads a table of its own). rope_base stays on the host
    struct RopeWin {
        static constexpr int ROWS = 4096;
        bool on = false;
        float2 * dev = nullptr, * pin = nullptr; // (pin: two staging copies of the window, used in turns)
        int lo = 0, hi = 0;                      // the rows the device holds
        int turn = 0;
        cudaEvent_t ev[2] = {};                  // the copy out of a staging half is done
    } rope_win;
    // before a launch whose new rows lie at positions a .. b - 1: hb.rope has their rows (behind stream 0's work so far)
    void rope_cover(int a, int b);
    void rope_rows(int a, int n, float2 * out) const; // rows a .. a + n - 1 as `spans` have them
    float * emb_host = nullptr;   // the prefill's image rows: pinned, mapped (cP.emb = its device alias), a ring of two
                                  // chunks' rows (emb_reserve): pf_run stages each chunk's rows from emb_src
    size_t emb_cap = 0;           // (floats)
    std::vector<const float *> emb_src; // the running prefill's image rows: row r's floats (the caller's MKImage rows)
    volatile int * err_host = nullptr; // cB.err's host side
    volatile Ctl * ctl_eg_host = nullptr; // cB.ctl_eg's host side
    bool bar_live = false;                // the cB.bar counts run on from the previous launch (zeroed once, and after bench launches)
    // ctl after a decode launch: the kernel's mapped mirror (a device-to-host copy without one)
    void ctl_fetch(Ctl & c);
    bool err_mtp_warned = false;
#if MK_TEST_NAN
    int test_nan_at = mkenv::env_int("MK_TEST_NAN_AT", 0), test_nan_n = 0;
#endif
    void launch_failed();
    // Rewrites hb.rope's rows from the first position where `spans` and `rope_spans` differ (none: no copy). Text rows are
    // rope_base rows shifted by the images before them, image rows per-frequency gathers; pageable host-to-device copies
    // on the legacy stream, ordered after every kernel that read the old rows.
    void rope_sync();
    // images on the engine's own sequence (a prefill, score_logits, an unpark): refused before anything changes while the
    // parallel slots read the engine's table (slots_open: their positions fit it), since rope_sync writes them into it
    void rope_own_check() const {
        if (!rope_win.on && !lanes.empty() && lanes[0].hb.rope == hb.rope)
            throw std::runtime_error("images on the engine's own sequence: the parallel slots read its RoPE table, which images "
                                     "rewrite (slots of more positions than the engine's own context have a table of their own)");
    }
    // the sequence goes back to `len` positions (reset, rewind, truncate): the images from there on are dropped; one cut
    // by `len` stays (its rows before len are processed; a prefill continuing inside it must supply it again)
    void spans_cut(int len);
    // DeltaNet checkpoints: the state after position pos - 1 (recurrent state, conv ring, h ring, ctl), which lets a
    // caller rewind to pos (KV rows before it are never rewritten) and prefill from there. A pool of MK_CK_SLOTS
    // (default 8) checkpoints of 0.17 GB each in pinned host memory (MK_CK_DEVICE=1: one, in device memory); when it
    // is full, ck_assign evicts by coverage. Saving never waits on the host and adds no VRAM:
    // - Inside a prefill (pf_run, Snap): at position P of a chunk, each DeltaNet layer's scan is split at P and its
    //   first part writes the state at P into a staging slot in hp.xm (idle until the chunk's MTP part), next to the
    //   conv ring at P (pk_ck_conv); a device-to-host copy on ck_sv moves the staging slot into the checkpoint while
    //   the next layers run. The h ring at P goes straight into the mapped host buffer (pk_ck_hist). Stream 0 waits
    //   (on the device) only before reusing a staging slot and before the MTP part. The scan is split only at points
    //   of its 32-token grid, which changes no arithmetic: saving a checkpoint never changes what the prefill computes.
    //   A position off the grid (the exact ck_at of a chat turn) is saved by a side scan from the grid point before
    //   it (the state a prefill ending there computes).
    // - At the end of a prompt (ck_save_end): a device-to-device snapshot into the idle batched-prefill scratch
    //   on stream 0 (~0.4 ms), then the device-to-host copy on ck_sv, which runs under the first decode launch.
    // - Restore: the host-to-device copy runs on ck_st in CK_NG groups of DeltaNet layers, issued once the next
    //   prefill has uploaded its tokens (ck_issue_restore: nothing on stream 0 then queues behind it on the copy
    //   engine); stream 0 waits for a group's event only before the first kernel that reads that group's state
    //   (pf_run: dn_prep of the group's first layer). Same bytes, same order of use: bit-identical.
    // If the scratch is too small for the end snapshot (MK_PF_CAP below 640; with every gate / up pair fused below 768,
    // below 896 with MK_EXACT), the end save copies straight from the state and stream 0 waits for it before the state is
    // next modified; below 384 there are too few staging slots too: only ck_exact is saved inside a prompt, by two
    // pf_runs around it (MK_EXACT: no checkpoint inside it).
    static constexpr size_t CK_SL = (size_t) NVH * 128 * 128, CK_CL = (size_t) CONV_RING * QKV; // floats per DeltaNet layer
    static constexpr size_t CK_NS = 48 * CK_SL, CK_NC = 48 * CK_CL, CK_NH = (size_t) H_RING * D;
    static constexpr int CK_NG = 5;
    static constexpr int ck_gb[CK_NG + 1] = {0, 1, 4, 12, 24, 48}; // restore group g: DeltaNet layers [ck_gb[g], ck_gb[g + 1])
    struct CkSlot {
        void * mem = nullptr;                                       // pinned host block (device memory: MK_CK_DEVICE)
        bool dmem = false;                                          // mem is device memory (ck_alloc; a lane's: never)
        float *dstate = nullptr, *conv = nullptr, *hhist = nullptr; // in it
        float * hdev = nullptr;                                     // hhist as kernels address it
        Ctl ctl{};
        int pos = -1;                                               // -1: free
        cudaEvent_t ev = nullptr;                                   // the copies into this slot (ck_sv) are done
        bool pending = false;                                       // ... may still be running
        char * ring = nullptr;                                      // MK_EXACT + MK_KV_WIN: the q8 window rings at pos
        bool ring_ok = false;                                       // ring holds this checkpoint's rings
        bool pin = false;                                           // pinned (pin_set; meaningful while pos >= 0)
        unsigned pin_t = 0;                                         // ... by the request with this stamp
        unsigned long long wgen = 0;                                // ck_wgen when its block / rings last changed
    };
    struct Snap { int pos, slot; };
    // every change of a slot's block or rings takes a new ck_wgen first (ck_assign: the slots a save writes; a store
    // restore): a host copy made when the slot held its wgen still equals the slot while the wgen is the same
    unsigned long long ck_wgen = 0;
    std::vector<CkSlot> ck;
    // MK_EXACT=1 (exact reuse): every result of a prefill row is independent of how the sequence was cut into prefill
    // calls and chunks, so a prefill continued from a checkpoint computes bit for bit what a prefill from 0 computes:
    // - the prefill attention takes no chunk-relative split: pk_attn9's EXA form cuts a row's keys into absolute segments
    //   (MK_EXACT_SEG) folded in segment order, however its work is split (ex_plan); pk_attn2 runs one online softmax per
    //   row over absolute tiles (no a2_plan tail split),
    // - the MK_KV_WIN ring / main split is taken per query tile (PBufs::wsrow), as decode takes it per row,
    // - checkpoints sit on the absolute 32-token scan grid (ck_exact is snapped like the others; callers restore only
    //   checkpoints of a prefill that started on the grid, which every restore and a prefill from 0 do) and are only
    //   saved inside the batched prefill, where a cancelled one stopped or where a slot's prompt starts at its last grid
    //   point (no end-of-prompt save: the prompt's last row runs through the megakernel),
    // - with MK_KV_WIN, a checkpoint also keeps the q8 window rings as of its position (a restore then needs no
    //   lossy refill from the low-bit main buffer); pinned host, ~NKV * kvrc * 272 B per ring side and slot.
    // The caller (mk_server --exact-reuse) never appends to decoded rows: it restores the last checkpoint at or
    // before the divergence and prefills from there (the reply's rows were written by the decode kernels).
    bool exact = false;
    bool exact_off_grid = false; // a batched prefill started off the grid (warned once)
    struct RingSide { int8_t * q; __half * s; size_t off; }; // device ring values / scales, offset in CkSlot::ring
    std::vector<RingSide> rsides[N_ATT_SLOTS];
    size_t ring_bytes_ck = 0;          // per checkpoint
    cudaEvent_t rs_ev[N_ATT_SLOTS] = {}; // pf_run: a chunk's whole-ring copies of slot s were issued (ck_sv)
    cudaEvent_t rs_ev_pf = nullptr, rs_ev_done = nullptr;
    bool rs_busy = false;              // ring copies on ck_sv may still read rings stream 0 will overwrite
    size_t ring_vb() const { return (size_t) NKV * hb.kvrc * HD; }
    size_t ring_sb() const { return (size_t) NKV * hb.kvrc * (HD / 32) * sizeof(__half); }
    double ck_ms = 0;             // last save / restore enqueue time (MK_MEMLOG)
    cudaStream_t ck_st = nullptr; // restores
    cudaStream_t ck_sv = nullptr; // saves
    cudaEvent_t ck_ev_src = nullptr, ck_ev_sv = nullptr, ck_ev_scr = nullptr, ck_ev_grp[CK_NG] = {};
    bool ck_scr_busy = false; // a save copy on ck_sv may still read the prefill scratch (ck_ev_scr)
    int ck_direct = -1;       // slot of an end save that reads the live state directly: stream 0 waits before modifying it
    int ck_rs_slot = -1;      // slot of a restore whose copies are not issued yet (ck_issue_restore)
    int ck_rs_src = -1;       // slot of the last restore (its copies may be running until its prefill waited for them)
    int ck_rs_next = CK_NG;   // first restore group stream 0 has not waited for (CK_NG: no restore pending)
    struct CkChunk { char * dev; char * scr; size_t off, n; };
    std::vector<CkChunk> ck_plan; // end save: state -> prefill scratch (stream 0) -> slot byte offset off (ck_sv)
    // staging slots of in-prefill saves (pf_stg): one DeltaNet layer's state + conv ring each
    static constexpr size_t STG_F = (CK_SL + CK_CL + 63) & ~(size_t) 63;
    static constexpr int STG_MAX = 16;
    int stg_n = 0, stg_next = 0, stg_last = -1;
    cudaEvent_t stg_ev[STG_MAX] = {};
    bool stg_busy[STG_MAX] = {};

    // Allocated at construction: cudaHostAlloc of 0.17 GB takes 0.1-0.5 s under WSL2, which would otherwise land
    // in the first prompt's time. A pinned slot that fails to allocate ends the pool there (the first: one device slot).
    void ck_alloc();
    // the first slot's pinned block, ahead of ck_alloc, which takes it. false: there is no pinned memory for it, so that
    // slot will be in device memory (the KV fit check counts it)
    void * ck_first = nullptr;
    bool ck_pin_first();
    void ck_free();
    // end-save snapshot plan over the prefill scratch buffers (after pf_init; empty when they are too small) and
    // the staging slots in hp.xm
    void ck_make_plan();
    // stream 0: before overwriting the prefill scratch, wait for an end save's copy still reading it
    void ck_scr_guard();
    // stream 0: before modifying the live state, wait for an end save that reads it directly (no snapshot)
    void ck_guard_state();
    // MK_EXACT + MK_KV_WIN, pf_run chunk n .. n + T - 1 with checkpoints sp[0 .. sn) in slots ss: a checkpoint's rings as
    // of its position P = the rings before the chunk stores its K / V rows (positions P - kvrc .. n - 1: whole-ring
    // copies, issued at the chunk start) with the rows of positions n .. P - 1 laid over them after the slot's
    // pk_attn_prep (ring_snap_rows). All copies on ck_sv; stream 0 waits (rs_ev[s]) before slot s's prep overwrites
    // its rings, and (ring_snap_guard) before a later chunk or launch could overwrite rows a copy still reads.
    int ring_grp[N_ATT_SLOTS] = {}; // restore group after whose wait stream 0 first touches slot s's rings
    void ring_snap_begin(int sn, const int * ss);
    void ring_snap_rows(int s, int n, int sn, const int * sp, const int * ss);
    void ring_snap_guard();
    // Issues a due restore's host-to-device copies on ck_st (5 groups, an event after each). Deferred from ck_restore
    // to just after the next prefill's token upload: a host-to-device copy on stream 0 (ctl, token ids, draft
    // vocabulary rows) queued behind the 0.17 GB on the copy engine would stall the host for the whole restore.
    void ck_issue_restore();
    // stream 0: wait for the restore groups up to the one holding DeltaNet layer dl (-1: all of them)
    void ck_wait_restore(int dl = -1);
    // checkpoint at the end of a prompt into slot si (prefill read ctl back after its last launch: hctl is the device's);
    // rings (MK_EXACT, a batched part that stopped: MKEngine::cancel): with the KV window rings as they are
    void ck_save_end(int si, bool rings = false);
    void ck_restore(int si);
    // MK_KV_WIN: the sequence goes back to position P (checkpoint restore, truncate). The abandoned positions P .. kv_top - 1
    // (kv_top: every launch's rows, draft rows included) occupied the ring slots of the window rows P - kvrc .. kv_top - kvrc - 1,
    // so exactly those rows are refilled from the main buffer (they stay at its precision until they age out of the window;
    // a fresh prefill of the same text has them at q8). Positions >= P are rewritten before they are read.
    int kv_top = 0;
    void ring_rewind(int P);
    int ck_find(int pos) const;
    // Pinned checkpoints (MKEngine::ck_pin): the caller's checkpoint at the end of a prompt's shared prefix (a client's
    // system prompt and tools), kept against ck_assign's thinning and carried by every park of the sequence, so a new
    // session of the same client resumes there however long the conversation grew. A request for position P pins the
    // checkpoint at the last position in (P - 32, P] (where ck_positions moves P, whatever the chunk start); at most
    // pin_max (min(2, slots / 4)) are pinned, more release the least recently requested ones. The flag goes with its
    // checkpoint (side requests hide it with the kept sequence, parks carry it, a rewind before it or a reset drops it
    // with the checkpoint), so a pin always covers a prefix of the live sequence.
    int pin_max = 0;
    unsigned pin_clock = 0, pin_stamp = 0; // the requests' stamps; the last ck_pin's
    std::vector<int> pin_req;              // pins for the next prefill to save (ck_pin; that prefill clears them)
    int pin_count() const;
    // the slot of the checkpoint a pin request for P covers (-1: none)
    int pin_slot(int P) const;
    // pins slot si for the request stamped t; beyond pin_max the least recently requested other pin is released
    void pin_set(int si, unsigned t);
    // Slots for checkpoints at the new positions `want` (ascending): free ones, else evicting by coverage. While
    // there are more checkpoints (existing + new) than slots, one is dropped (not `keep`; the slot of a restore whose
    // copies are still to run only if nothing else but the last new one is left: a save into it waits for them,
    // stg_flush and ring_snap_begin; that last one only if nothing else at all is).
    // With nr = min(4, slots / 2), the last E / (slots - nr + 1) positions are the recent part: there the one dropped
    // leaves the smallest gap relative to its distance from the end E, (next - prev) / (E - prev), so they stay dense
    // near the end. Before it the one dropped leaves the smallest gap, next - prev, so those stay evenly spaced. The
    // older part gives one up while it holds more than slots - nr (more when the recent part has fewer than nr), else
    // the recent part does; checkpoints age into the older part as E grows. A prompt that diverges deep in a long
    // sequence so resumes within about E / (slots - nr + 1) positions of the divergence. Returns the slot of each new
    // position (-1: dropped); evicted slots become free.
    // A side request (sw_on) takes free slots that hold none of the kept sequence's checkpoints first (one holding a
    // kept pinned checkpoint last); a slot that does gets its block saved to the host store before it is handed out
    // (sw_ck_take; no room: no checkpoint there). Pinned checkpoints and the new positions wpin marks (pin requests) are
    // never dropped.
    std::vector<int> ck_assign(const std::vector<int> & want, int keep, int E, const std::vector<char> & wpin = {});
    // staging slot for one DeltaNet layer's piece of an in-prefill checkpoint (stream 0 waits for its previous copy)
    float * pf_stg = nullptr; // (hp.xm, or a lent scratch's own buffer: pf_carve)
    float * stg_state(int s) { return pf_stg + (size_t) s * STG_F; }
    float * stg_conv(int s) { return stg_state(s) + CK_SL; }
    int stg_take();
    // copies DeltaNet layer dl's staged pieces (staging slots sg[j] -> checkpoint slots ss[j]) on ck_sv
    void stg_flush(int dl, int sn, const int * sg, const int * ss);
    // stream 0, before pf_stg is used again (a chunk's MTP part): every staged copy has finished (ck_sv is in order)
    void stg_drain();
    // draft vocabulary: ids of head_d rows (base list + tokens added from the sequence)
    std::vector<int> dv_ids;
    std::vector<uint8_t> dv_in;
    int dv_base = 0;
    // A prefill, rewind or truncate builds the list from the sequence's text alone (dv_rebuild), so a reused prefix drafts
    // (and samples) exactly as the same prompt sent fresh; a reply's tokens join it as they come (dv_reply). It has room for
    // DV_WORDS words beside the base list: all of the sequence's, in the order of their first use, while they fit. Past
    // that, those used last, DV_FREE short of full so that the reply's fit too; a reply that fills the list all the same
    // has it picked again (Policy::newest 0: the first DV_WORDS words, and none after them)
    static constexpr int DV_WORDS = DV_EXTRA - 1, DV_FREE = 512;
    bool dv_told = false; // (the console line about a sequence past DV_WORDS)
    // Policy::feed: the main model's best words in the rows of a sampled decode launch join the list too (dv_reply): a word
    // it rated highly is often one it writes soon. Row i of a launch at position m was computed from the drafts of the
    // positions up to m + i, and a position drafted again draws the same random number (draft_sample): a list that shows what
    // came of the first draw would bias the reply. So a row's words wait in dv_wait until the next launch begins at an
    // n >= m + i - 1: its drafts start at n + 2. They leave with the reply (dv_fed: those listed, in their order): the next
    // prefill's list is the text's alone
    struct DvWord { int at, id; };
    std::vector<DvWord> dv_wait;
    std::vector<int> dv_fed;
    float2 * cand_pin = nullptr; // the last launch's rows of cB.cand, pinned; cand_rows: how many it has (0: not fetched)
    int cand_rows = 0;
    int * dv_pin = nullptr; // dv_add's pinned staging: the ids (dv_base + DV_EXTRA), then [dv_base + DV_EXTRA] the row count
    // Every sequence has a draft vocabulary of its own (a parallel slot's: the base list, then its own conversation's
    // tokens; every dv_ member but dv_base and dv_told goes with lane_swap): dv_dev its ids on the device (the engine's own
    // sequence's: the load's draft id buffer), dv_nw the device word a batched launch reads its row count from (a slot's:
    // LANE_DV_OFF past its Ctl; the own sequence's: none). hw.draft_ids / hw.head_d.N mirror cW's, the list a solo
    // launch drafts from: dv_point makes it the live sequence's.
    int * dv_dev = nullptr;
    int * dv_nw = nullptr;

    // Adds the tokens not yet in the draft head's vocabulary (appends their ids); false: the list is full, some are missing.
    bool dv_add(const int * toks, size_t n);
    // after a decode launch: its tokens, once they are in seq, and the words its T verify rows (cand; null: a greedy one's)
    // and the ones before it have for the next launch's list
    void dv_reply(const int * toks, size_t n, const float2 * cand, int T);
    // behind a sampled decode launch, before the host waits for it: its rows' candidates
    void cand_fetch(int rows);
    // before a solo launch: cW's draft list is the live sequence's (its ids, its row count); nothing to do while it is
    void dv_point();
    void dv_reset();
    // dv as a fresh prefill of seq[0, n) with image spans sp builds it (positions inside an image hold placeholder ids:
    // skipped, as prefill skips them). full: inside a reply, the newest dv_fed stay too, and DV_FREE rows are left
    void dv_rebuild(int n, const std::vector<Span> & sp, bool full = false);
    // back to the first n ids (n >= dv_base, even)
    void dv_truncate(size_t n);
    Ctl hctl{};

    // Watchdog. The run-time waits for the device's work go through wait_device(), wait_event() or wait_all(), which
    // record an event and poll it with a deadline (MK_WATCHDOG: seconds per decode launch, default 60; prefill chunks,
    // checkpoint, park and side request copies get at least 120 s, wd_long(); 0 = the runtime's plain blocking waits).
    // The CUDA runtime's own waits never time out: after a GPU / driver fault the WSL2 guest is not told about (nvlddmkm
    // event 153 on the Windows side, no error in the guest) the host thread would spin indefinitely with an idle GPU.
    // The watchdog turns that into a message and exit code 3. Its seconds are those the wait polled for (mkwd::WaitClock):
    // time this process was stopped or the PC slept does not count. The first wd_spin_s of a wait spin (a decode launch
    // finishes in 20-35 ms, so no latency is added); after that it sleeps between polls. No limit (the runtime's blocking
    // waits): the load outside its weight uploads (Uploader::wait_done has one), teardown, a failed park's or side
    // request's copies (park_entry, side_drop), a failed slots_open, the test and debug helpers, MK_KV_EMU builds, the
    // state-file warm-up (MK_STATE_WARM_MS long) and the short synchronous copies of control words and ids.
    cudaEvent_t wd_ev = nullptr;
    double wd_limit = mkwd::LIMIT, wd_spin_s = 0.25;
    int wd_T = 0, wd_mode = -1;
    // the limit of the waits for work that may take longer than a decode launch: MK_WATCHDOG, at least 120 s (0: none)
    double wd_long() const { return mkwd::limit_long(wd_limit); }
    void wait_device(const char * what, double limit);
    // the same deadline for an event recorded elsewhere (the checkpoint copy stream)
    void wait_event(cudaEvent_t ev, const char * what, double limit);
    // the work of every engine stream so far (stream 0, ck_sv, ck_st, pf_s2, pf_s3) with the deadline limit each, then
    // cudaDeviceSynchronize, which also waits for other streams' work (the keep-warm load stops before engine calls)
    void wait_all(const char * what, double limit);

    // MK_MEMLOG=1: device memory accounting. Each mark prints the bytes dalloc'd since the previous mark
    // and the drop of cudaMemGetInfo's free memory over the same span (the difference is allocation
    // granularity, module code, local memory or another process).
    const bool memlog = mkenv::env_int("MK_MEMLOG", 0) != 0;
    size_t alloc_bytes = 0, mark_alloc = 0, mark_free = 0;
    long launches_seen = 0, pf_runs_seen = 0;
    void mem_mark(const char * tag);
    // (loader.cu) the local-memory reservation (stack limit stack_res, mk_cycle's frame) at the context and the kernels'
    // lazy loads before the KV cache is sized, which is then checked against what is really left (it refuses with the -c
    // that fits); vram_check warns at load end and after the first launch if the device is full
    size_t stack_res = 0;
    void vram_check(const char * where);

    size_t wbytes = 0;
    bool profiling = false;
    bool prof_seq = false; // MK_PROFILE_SEQ (with MK_PROFILE, read with it)
    long prof_dump_at = 0, prof_dump_n = 1; // MK_PROF_DUMP, MK_PROF_DUMP_N (the same: a bad value refuses the load)
    std::vector<double> ph_ns = std::vector<double>(PH_COUNT, 0.0);
    std::vector<long> ph_n = std::vector<long>(PH_COUNT, 0);
    double launch_ns = 0;
    long launches = 0;
    // min over launches of each barrier-to-barrier interval (its phase, time and fill), keyed by the launch's shape (B, its
    // barrier count) and the barrier index. B = T; lookup cycles (cp_k) at T + MAXD + 1 (their MTP tail differs, so a
    // barrier index is another phase there); launches of one T differ in barrier count too (the MTP's K / V-only catch-up
    // pass), and only launches of one shape line their barriers up
    struct ProfMin {
        std::vector<double> ns, fill;
        std::vector<int> tag;
        long n = 0; // (launches)
    };
    std::map<std::pair<int, int>, ProfMin> best_min;
    // MK_PROFILE_ALT (with MK_PROFILE): decode launches of one sequence run these arms in turns, each round in a new random
    // order: an arm's tune, mix8 and mix5. alt_seq: the launches in their order; print_profile compares the arms (alt_print)
    struct ProfArm {
        std::string name;
        Policy pol;
    };
    std::vector<ProfArm> alt;
    std::vector<int> alt_order; // the arms left of this round
    int alt_i = -1;             // the running launch's arm (-1: none)
    unsigned alt_rng = 1;
    struct ProfLaunch { int T, arm; std::vector<float> ms; }; // (6 and 7 rows count as 8, whose code they run; ms: [PH_COUNT])
    std::vector<ProfLaunch> alt_seq;
    void alt_parse(const char * s);
    void alt_next();
    void alt_print() const;
    std::vector<double> arr_first = std::vector<double>(PH_COUNT, 0.0), arr_med = std::vector<double>(PH_COUNT, 0.0),
                        arr_last = std::vector<double>(PH_COUNT, 0.0);
    std::vector<long> arr_n = std::vector<long>(PH_COUNT, 0);

    // Device buffers come from the default memory pool (stream-ordered allocator, never trimmed): it packs the
    // allocations, where cudaMalloc rounds each one up to whole 2 MiB pages (~0.5 GB over the ~900 weight tensors).
    // A device without memory pools: plain cudaMalloc.
    bool pool_init = false, use_pool = true;
    int cuda_dev = 0;    // the device current at construction (a caller's cudaSetDevice)
    double dalloc_s = 0; // time in dalloc (load report)
    // MK_POISON=1 (test runs, read-before-write check): every device allocation is filled with 0xFF bytes (NaN in fp32 /
    // fp16, -1 in integers) instead of zeros, the weight buffers too (their padding), except DA_INIT0 buffers, whose zeros
    // are their initial value (arrival counters). An output that differs from a normal run's read memory nothing wrote.
    // MK_POISON_SKIP=i,j,..: allocations number i, j zero-filled instead (bisecting); MK_POISON_LOG=1 lists every one.
    static constexpr int DA_INIT0 = 2; // dalloc fill: zeros that are the buffer's initial value (kept under MK_POISON)
    bool poison = false;               // (read on the first dalloc)
    bool poison_log = false;           // MK_POISON_LOG (with MK_POISON, read with it)
    std::vector<long> poison_skip;
    long n_dalloc = 0;
    template <class T> T * dalloc(size_t n, int zero = 1) {
        void * p;
        if (!pool_init) {
            pool_init = true;
            poison = mkenv::env_int("MK_POISON", 0) != 0;
            if (poison) {
                poison_log = mkenv::env_int("MK_POISON_LOG", 0) != 0;
                for (const char * s = getenv("MK_POISON_SKIP"); s && *s; s = strchr(s, ',') ? strchr(s, ',') + 1 : "") {
                    const char * c = strchr(s, ',');
                    const std::string item = c ? std::string(s, c) : std::string(s);
                    if (const auto v = mkenv::parse_int("MK_POISON_SKIP", item.c_str(), LONG_MIN, LONG_MAX)) poison_skip.push_back((long) *v);
                }
                fprintf(stderr, "[mk] MK_POISON=1: device allocations filled with 0xFF bytes (test mode; %zu skipped)\n", poison_skip.size());
            }
            int ok = 0;
            cudaDeviceGetAttribute(&ok, cudaDevAttrMemoryPoolsSupported, cuda_dev);
            use_pool = ok != 0;
            if (use_pool) {
                cudaMemPool_t pool;
                CK(cudaDeviceGetDefaultMemPool(&pool, cuda_dev));
                unsigned long long thr = ~0ull; // keep freed memory in the pool (release() hands it back to the driver)
                CK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
            }
        }
        const auto ta = lclk::now();
        if (use_pool) {
            CK(cudaMallocAsync(&p, n * sizeof(T) + 16, 0));
            CK(cudaStreamSynchronize(0));
        } else {
            CK(cudaMalloc(&p, n * sizeof(T) + 16));
        }
        try { // (before the fill: a buffer whose fill fails is freed with the others)
            allocs.push_back(p);
        } catch (...) {
            use_pool ? cudaFreeAsync(p, 0) : cudaFree(p);
            throw;
        }
        alloc_bytes += n * sizeof(T) + 16;
        if (poison) {
            const bool skip = zero == DA_INIT0 || std::find(poison_skip.begin(), poison_skip.end(), n_dalloc) != poison_skip.end();
            CK(cudaMemset(p, skip ? 0 : 0xff, n * sizeof(T) + 16));
            CK(cudaStreamSynchronize(0)); // (before an upload on another stream writes the buffer)
            if (poison_log) fprintf(stderr, "[mk-poison] #%ld %zu bytes%s\n", n_dalloc, n * sizeof(T), skip ? " zeroed" : "");
        } else if (zero) {
            CK(cudaMemset(p, 0, n * sizeof(T) + 16));
        }
        n_dalloc++;
        dalloc_s += lsec(ta);
        if (wrec_on) wrec.push_back({p, n * sizeof(T)});
        return (T *) p;
    }

    // A tensor of the file in a type the kernels read. Q4_0 is re-encoded as Q8_0, exactly: every weight is a small
    // integer times an fp16 scale in both (checked bit for bit against ggml's dequantization of the source row).
    // `to == T_F32` dequantizes (ssm_alpha / ssm_beta, which are folded into fp32 rows).
    struct Src {
        uint32_t type = 0;
        std::vector<uint64_t> ne;
        const uint8_t * data = nullptr;
        uint64_t nbytes = 0;
        std::vector<uint8_t> own; // the re-encoded copy, when there is one
    };
    // a tensor's shape is [k, n] (any further dimensions 1): its bytes are exactly n rows of k (gguf::shape_is)
    static bool shape2(const std::vector<uint64_t> & ne, uint64_t k, uint64_t n) { return gguf::shape_is(ne, {k, n}); }
    int n_conv = 0;
    double conv_s = 0;
    // The MTP draft block's (blk.64 + nextn.eh_proj) matrices of any type but Q4_K and IQ4_XS (UD-Q4_K_XL: all of them,
    // Q4_K_M: eh, v, ffn_down) are re-quantised to Q4_K at load (ggml_quantize_chunk, no
    // imatrix): the MTP block's kernels read none of those types. Lossy, but only the drafts can change: they are verified by
    // the exact main model, so the output (greedy ids, the sampled distribution) is unchanged and only acceptance moves.
    // Each MTP pass streams ~0.1 GB less.
    bool req_q4 = false; // want(): re-quantise the current tensor to Q4_K (set while the MTP block loads)
    int n_req = 0;
    double req_s = 0;

    // MK_DRAFT_Q4 (default 1): the draft head's base rows (the draft vocabulary, --draft-vocab) re-quantised from lm_head's
    // Q6_K to a Q4_K copy (ggml_quantize_chunk, no imatrix; +94 MB of VRAM), at load when the head has no sketch: each draft streams 0.69x the head's
    // bytes. Lossy, but only the drafts can change (they are verified by the exact main head), so the output (greedy ids,
    // the sampled distribution) is unchanged and only acceptance moves. MK_DRAFT_Q4=0: off. Policy key dq4=0|1 switches it.
    bool draft_q4 = true;
    bool draft_q4_env = false; // MK_DRAFT_Q4 given explicitly (only then is a missing draft vocabulary worth a note)
    int dq4_rows = 0; // rows of the copy (0: none)
    void set_draft_q4(int on);

    // the loud channel (LayerW::hmix, hffn; MK_LOUD): the residual channel that the file's norms name, -1: none; per layer the split's
    // {dattn, dpost, hmix, hffn}, which set_loud puts into cW
    int loud_channel();
    void loud_layer(int i);
    bool set_loud(bool on); // (hw only) true: it changed
    std::vector<std::array<const float *, 4>> loud_p;
    // MK_DRAFT_SK (default 1): the draft head screens the draft vocabulary with a 1-bit sketch of its rows (sketch.cu, sketch.cuh;
    // 11 MiB) and scores the best 8 rows of each block with lm_head's own, an eighth of the Q4_K copy's bytes per draft. Only the
    // drafts can change. Batched launches whose lists need more than SKD_CAP_B estimates a block score every row (mtp_pass_b).
    // Policy key dsk=0|1 switches it.
    bool draft_sk = true;
    int sk_rows = 0; // rows of the table the draft head screens (0: none)
    // MK_HEAD_SK: the main head of decode launches reads the sketch of the whole output layer (165 MiB; the draft
    // vocabulary's rows come first in it) and scores exactly only the words that can still matter: the same tokens but for a
    // proven chance below 1e-12 per row (docs/SKETCH.md). Policy key msk=0|1 switches it.
    bool head_sk = false;
    // MK_HEAD_SK unset: the main head gets its table when the KV fit check, after it has picked the prefill chunk, finds the
    // margin still free beside it (sk_fits), and slots that need the memory take it back (slots_open)
    bool head_auto = false;
    static constexpr size_t SK_MAIN_B = (size_t) SK_NT * SK_TILE + SKM_BYTES + (size_t) SK_ROTN * 2;
    static bool sk_fits(long long left, long long margin) { return left - (long long) SK_MAIN_B >= margin; }
    uint8_t * sk_mem = nullptr; // its table, hand-over buffer and rotations: one allocation, outside the pool
    bool sk_main_alloc(bool must); // false (not must): no memory for it, nothing changed
    void sk_main_drop(); // (no kernel may be running)
    std::future<SketchHost> sk_bg; // (the load's: the host's part of the tables, beside the uploads)
    const gguf::Tensor * head_src() const;
    void sk_alloc();
    void sk_make();

    int n_nat = 0; // Q3_K / IQ3_S tensors repacked to their native layouts
    double nat_s = 0;
    bool iq3s_grid_up = false;

    // The MTP block's source: the model file; a second GGUF (MKEngine's mtp argument: --mtp FILE, MK_MTP=FILE),
    // whose blk.<NL>.* tensors replace the model file's (its token_embd / output copies are not used: the MTP block shares
    // the model's embedding and lm_head); or none (a file without the MTP layer, or --no-mtp / MK_NO_MTP=1): plain
    // decoding at depth 0, no MTP weights, no MTP KV slot, no draft head.
    std::unique_ptr<gguf::File> mtpf;
    bool has_mtp = true;
    std::string mtp_desc = "model"; // (state-file key) "model", "none" or the --mtp file's identity
    int kv_slots = N_ATT_SLOTS;     // KV slots allocated (N_ATT_SLOTS - 1 without the MTP block: its slot is the last)
    bool kv_ringed = false;         // every side of them has a window ring: the main buffers end where the last window starts (Bufs::kvn)
    static bool is_mtp_name(const std::string & n);
    const gguf::File & src_of(const std::string & name) const { return mtpf && is_mtp_name(name) ? *mtpf : file; }

    // The GGUF tensor `name`, its bytes read in (Prefetch, MK_LOAD_IO)
    std::unique_ptr<Prefetch> pfx, pfx_mtp;
    const gguf::Tensor & tget(const std::string & name);
    // the MTP block's re-quantisation of one tensor's rows to Q4_K (rs_to bytes per row into out)
    static void requant_q4k(const gguf::Tensor & t, uint8_t * out);
    static bool requant_type(uint32_t t) {
        return t == gguf::Q5_K || t == gguf::Q6_K || t == gguf::Q8_0 || t == gguf::Q4_0 || t == gguf::IQ4_NL || t == gguf::Q3_K || t == gguf::IQ3_S;
    }
    // The MTP block's re-quantisation (~2.5 s of CPU on UD-Q4_K_XL) runs on a background thread from early in the load
    // (rq_start); want() takes its results (a tensor without one it re-quantises itself). Same rows, same calls, same bytes.
    // Then the same thread makes MK_DRAFT_Q4's copy of rq_dq4_ids (rq_start's dq4_ids: the padded draft vocabulary; empty:
    // none) into rq_dq4, which the load takes at the draft head (without it, it makes the copy itself: dq4_make either way).
    std::map<std::string, std::vector<uint8_t>> rq_res;
    double rq_s = 0; // the background thread's own time (the MTP block's part)
    std::mutex rq_m; // rq_mtp_done: the MTP block's part is over (want() waits for it, not for the thread's end)
    std::condition_variable rq_cv;
    bool rq_mtp_done = false;
    std::vector<int> rq_dq4_ids;
    std::vector<uint8_t> rq_dq4;
    double rq_dq4_s = 0;
    struct Joiner {
        std::thread t;
        ~Joiner() {
            if (t.joinable()) t.join();
        }
    } rq_th;
    Joiner trim_th; // (Windows: takes the file's pages out of the working set after the load; joined before file unmaps)
    bool rq_bg = false;
    void rq_start(const std::vector<int> & dq4_ids);
    // MK_DRAFT_Q4's copy: row r = row ids[r] of the lm_head tensor t, dequantised and re-quantised to Q4_K (DQ4_RB bytes
    // per row into out)
    static void dq4_make(const gguf::Tensor & t, const std::vector<int> & ids, uint8_t * out);

    Src want(const std::string & name, int to = -1);

    // ---- weight upload ----
    // Every weight goes up through `upl` (loader.cuh Uploader: a worker thread). Tensors the
    // kernels read as stored are copied straight from the GGUF mapping; repacked ones are built in one of two reused host
    // buffer sets (hset), so the next tensor is prepared while the previous one is copied. Reusing a set changes
    // no uploaded byte (the repacks write every byte they upload).
    struct HSet {
        HBuf q, m, o, om;
        uint64_t seq = 0; // last upload reading this set
    };
    HSet hs[2];
    int hs_i = 0;
    Uploader upl;
    HSet & hset();
    // an upload of n bytes whose source is the file's mapping (or own_keep) needs no buffer set, so nothing else holds the
    // loader back: once more than UPL_LEAD bytes of them are queued it waits for the oldest. The pages they read were
    // brought in ahead of the loader (Prefetch's 3 GiB window) and must be copied before memory pressure evicts them
    static constexpr size_t UPL_LEAD = (size_t) 1 << 30;
    std::deque<std::pair<uint64_t, size_t>> lead_q; // (its number in upl, its bytes)
    size_t lead_n = 0;                              // (their sum)
    void lead(uint64_t seq, size_t n);
    void put(void * d, const void * s, size_t n, HSet * S = nullptr);
    // device buffer of n bytes holding s (the weight allocations are recorded for MK_WDIGEST)
    template <class T> T * dput(const void * s, size_t n_elem, HSet * S = nullptr) {
        T * d = dalloc<T>(n_elem, false);
        put(d, s, n_elem * sizeof(T), S);
        return d;
    }

    const float * up_f32(const std::string & name, size_t expect);

    Mat up_mat(const std::string & name, int K, int N, int to = -1);
    std::vector<std::vector<uint8_t>> own_keep; // want()'s copies, until the uploads are done (freed after the load)

    // the matrices of the main layers (set while they load) of the wv types are re-laid-out on the host before the upload
    // (wv_fd while a main layer's ffn_down loads: its Q6_K / Q3_K / IQ3_S too)
    bool wv_lay = false, wv_fd = false;
    int wv_n = 0;
    double wv_s = 0;
    size_t wv_relay(Mat & m, const uint8_t * w, const uint8_t * meta, size_t meta_n, uint8_t * out, uint8_t * out_meta);
    // The wv layout made on the device (mkl::wv_dev_launch, on the upload worker: the pre-wv bytes go to a staging buffer,
    // a kernel writes them re-laid into the matrix's buffer); a layout / size the device path does not take: wv_relayout on
    // the host. Same bytes either way.
    std::map<int, WvProbe> wv_probes;
    uint8_t * stg_d = nullptr;   // device staging (cudaMalloc, freed after the weights)
    size_t stg_cap = 0;
    uint64_t relay_seq = 0;      // the last device re-layout queued
    std::vector<void *> wv_tabs; // the probes' gather tables (cudaMalloc)
    int wv_dev_n = 0;
    // (S: the buffer set that w and meta are in; null: they stay valid until the load ends, and only a re-layout on the
    // host takes a set)
    void wv_place(Mat & m, const uint8_t * w, size_t wn, const uint8_t * meta, size_t meta_n, HSet * S);
    // after the weights: the staging buffer and the gather tables go back (before the KV cache is allocated)
    void wv_dev_done();

    QBuf qbuf(int U, int meta_fill = 1); // (meta_fill: dalloc's fill of the scales and the sums of squares)

    // MK_FAULT=cuda:<n> | sticky:<n> | last:<n> (tests of the error path only): the n-th prefill (1-based) fails half-way
    // through the batched layers, with a rejected CUDA call (non-sticky: an invalid memcpy direction; the state is
    // left half-updated) or a trapping kernel (sticky: the context is lost). last: with the rejected call, in the last attention
    // layer while its view is moved (attn_last; the first prefill from the n-th on that moves it)
    int fault_kind = 0, fault_at = 0, fault_seen = 0;
    bool fault_now = false;
    void fault_inject();

    int n_draft_max;
    int n_draft_cap; // the depth given at construction (set_n_draft: at most this)
    int kv_mode; // KV cache format: 0 fp16, 1 q8_0, -1 auto (q8_0 when fp16 does not fit)
    // A --mtp file must hold the MTP layer of this model: same architecture and shapes, its MTP block at layer index NL
    // (block_count NLA), the same vocabulary; every tensor of the block present (shapes: up_mat / up_f32 as they load)
    void check_mtp_file(const gguf::File & m, const std::string & mp) const;
    // the state-file identity of a file: real path, size, mtime, hash of its first and last 4 MiB
    static std::string file_ident(const std::string & p, const gguf::File & f);

    Impl(const std::string & path, int ctx_, int ndraft_, const std::string & draft_vocab, int kv_mode_, const std::string & mtp_);

    // one line of load phases (MK_LOADLOG=1: every phase on its own line)
    void load_report(double pf_wait, size_t pf_bytes);

    // MK_WDIGEST=1 (load gates): a 64-bit hash over every buffer allocated while the weights load (dalloc, in allocation
    // order: size + device bytes) and the mapped token_embd table. Slow (reads ~17 GB back); test runs only.
    bool wrec_on = false;
    std::vector<std::pair<const void *, size_t>> wrec;
    void weights_digest();

#if MK_SPEC_LOG
    // one JSON line per decode cycle: start position n, T, accepted a, the verified drafts d, the verify
    // rows' targets tg, per draft its MTP [lse, best logit, (logit, id) x TOPK_MAX], and when sampling the
    // main rows' candidates p [(logit, id) x TOPK_MAX]
    void slog_cycle(int n0, int T, const int * drafts, const Ctl & c);
    // after a prefill: the whole sequence (its last id is the first output token) and where the fed part began
    void slog_prompt(int n0);
#endif

    ~Impl();
    // the device and pinned resources: ~Impl, and a constructor that throws part way (~Impl does not run then). Every
    // handle starts null or empty, so a half-built engine frees what it got; no CUDA call when nothing was made.
    void release() noexcept;

    // The default pool keeps what is freed into it, and what a failed allocation grew it by before failing: back to the
    // device (after the stream-ordered frees). No CUDA call without the pool.
    void pool_trim() noexcept;

    // the most positions a sequence may have: the model's context length (2^20 without the key)
    int ctx_limit() const;

    // emb_host holding its ring, 2 x hp.cap rows (pinned, mapped; cP.emb follows it)
    void emb_reserve();
    // a prefill chunk's image rows (er[t]: token t's row in emb_src, -1 none) into ring half `half` of emb_host, token t's
    // at row half * hp.cap + t; ix[t] that row, -1 for a token_embd row
    void emb_stage(const int * er, int T, int half, int * ix);

    // mtp_only (decode, ndraft 0): Launch::ndraft -1, the MTP catch-up rows without a draft (a lookup cycle's tail)
    void launch(int mode, int T, int last, int score = 0, bool mtp_only = false);
    void launch_start(int mode, int T, int last, int score, bool mtp_only);
    // the wait for that launch (recorded: on wd_ev, recorded behind it already) and what must follow it
    void launch_end(bool recorded = false);

    // MK_PROFILE: one decode launch's barrier stamps (T: its rows; 0 = a batched launch)
    void prof_collect(int T);

    void print_profile();

    // grid barrier cost. MK_GSB=N: launches of N barriers with no work (and of 0 barriers: the launch cost) for
    // every gsync form (gs_arrive_wait) at nsm and nsm / 2 blocks, round-robin over the configurations so clock drift hits
    // them alike; per barrier = (median t(N) - median t(0)) / N. MK_GSB_REPS (default 15) rounds; 1.5 s GPU warm-up first.
    void gsync_bench_host(int N);

    void bench();

    // ---------------- batched prefill (prefill.cuh) ----------------
    PBufs hp{};
    bool pf_ready = false;
    // the host enqueues prefill chunk k + 1 before it waits for chunk k (pf_cev); MK_PF_SYNC=1: the token upload of every
    // chunk is synchronous and the host waits for each chunk's trunk before its MTP part (the GPU idles for the host's wake-up
    // and launches at both points). MK_PF_GAPS=1: report the GPU's idle time at those points per prefill run.
    bool pf_sync = false, pf_gaps = false;
    // MKEngine::cancel: pf_run reads pf_cancel (set from any thread) at each chunk boundary and stops there (pf_cancelled)
    std::atomic<int> pf_cancel{0};
    bool pf_cancelled = false;
    int pf_stop = 0; // (the position it stopped at)
    bool pf_dirty = false; // MKEngine::prefill has begun to change the sequence's state (its error handler reads it)
    // MKEngine::prefill_progress (read from any thread): the batched part of the running prefill() covers positions
    // pf_from .. pf_to - 1; pf_run moves pf_pos past each chunk once the GPU finished it. Host counters only.
    std::atomic<int> pf_from{0}, pf_to{0}, pf_pos{0};
    cudaEvent_t pf_cev[2] = {};
    std::vector<cudaEvent_t> pf_gev; // MK_PF_GAPS: timing events, 4 per chunk (start, trunk end, MTP part start, end)

    void pf_init();
    int pf_cap_req() const;                   // tokens per prefill chunk as requested (MK_PF_CAP), before pf_init's ring clamp
    int pf_cap_eff(bool ring_ck, int kvrc) const; // after it: what pf_init allocates for (and the fit check counts)
    int pf_cap_def = 2048; // pf_cap_req without MK_PF_CAP: what the KV fit check sets (pf_cap_fit)
    // pf_cap_def as the KV fit check picks it (set: MK_PF_CAP, which pf_cap_req reads instead). fits(c, more): c tokens'
    // scratch leaves the margin and `more` bytes beside the cache. The first that fits of 2048, 1024, 768, else 512, so
    // that a cache that fits only beside the smallest scratch still loads (the check refuses when 512 does not fit either).
    // 2048 reads a prompt 0.2 to 0.45% faster than 1024 on 82 SMs, 3% on 128, and takes 0.26 GB more: with MK_EXACT, whose
    // rows do not depend on the chunk, it has to leave another GiB for the programs beside the engine.
    // A window-ring cache above 96k positions fills the card, and MK_EXACT runs its prefill attention in pieces that end at
    // multiples of ATT_BUCKET: 1280 = 2 ATT_BUCKET reads a prompt from a bucket's start in whole ones (~2.4% faster
    // prefill at 258k than 1024), and so does 640, where 512 cuts every bucket in two. On 100 SMs or more 1920 = 3
    // ATT_BUCKET: at 1280 the weight products' last wave of blocks is half empty there (an estimated 5% slower than at 1024)
    template <class Fits> static int pf_cap_fit(bool set, int ctx, bool ex, bool rings, int nsm, Fits fits) {
        if (set) return 2048;
        if (ex && rings && ctx > 96000) {
            for (const int c : {nsm >= 100 ? 1920 : 1280, 1024, 640})
                if (fits(c, 0)) return c;
        } else {
            if (fits(2048, ex && !rings ? 1ll << 30 : 0)) return 2048;
            for (const int c : {1024, 768})
                if (fits(c, 0)) return c;
        }
        return 512;
    }
    void pf_kernel_attrs();                   // the prefill GEMMs' attributes (pf_init; before the KV cache too)
    size_t pf_scratch_bytes(int cap, bool ex); // the device bytes pf_init's scratch takes (the KV fit check)

    // MK_PF_HEAD (exact mode): the scratch lies in the first bytes of the output layer's rows (hw.head.w), which no prefill
    // kernel reads but a scoring run's (pf_use), so it takes no device memory of its own; `lent_host` holds these bytes in
    // page-locked memory. Exact mode only: an end-of-prompt checkpoint (ck_save_end, not made there) uses the scratch after
    // the output layer was read. pf_run lists in `lent` what a chunk writes before it launches any of it, and its last chunk
    // gives each buffer back once its kernels are done with it (lent_back, on lent_st), so nearly all copies run beside the
    // prefill. Whatever launches mk_cycle calls lent_ready first: it gives back the rest, and stream 0 goes on behind the
    // copies. 0: off, 2: on, and lent_ready compares the bytes on the device with lent_host (tests)
    int pf_head = 0;
    bool pf_own = false;            // hp is a scratch of its own (pf_use), hp_other the lent one
    bool pf_apart = false;          // MK_PF_HEAD=0, read at every prefill: one load can time both
    PBufs hp_other{};               // (cap 0: not allocated)
    float * stg_other = nullptr;    // (pf_stg that goes with it)
    uint8_t * lent_host = nullptr;
    size_t lent_n = 0;
    ByteRanges lent;                // the bytes that hold scratch
    size_t lent_moved = 0;          // (the bytes this pf_run gave back: MK_PF_GAPS)
    cudaStream_t lent_st = nullptr;
    cudaEvent_t lent_ev = nullptr, lent_done = nullptr, lent_t = nullptr;
    bool lent_busy = false;         // copies on lent_st that stream 0 has not waited for
    uint8_t * lent_dev() const { return const_cast<uint8_t *>(hw.head.w); }
    size_t lent_off(const void * p) const { return static_cast<const uint8_t *>(p) - lent_dev(); }
    bool pf_lends() const { return pf_head && !pf_own; }
    bool lent_pin(size_t n); // lent_host's page-locked memory (false: there is none)
    void lent_fill();        // lent_host <- the device's bytes, once the weights are up
    // stream 0's next kernels write the n bytes at p (call it before their launch)
    void lent_write(const void * p, size_t n);
    // nothing reads or writes the scratch in the n bytes at p any more once lent_st gets here: the weights come back
    void lent_back(const void * p, size_t n);
    void lent_back_but(const ByteRanges & keep, const void * p, const void * end); // ... in [p, end) except `keep`
    void lent_after(); // lent_st goes on behind stream 0's work so far
    void lent_wait();  // stream 0 goes on behind lent_st's copies
    void lent_ready();
    // the scratch's layout at base for chunks of cap tokens: its bytes. h (the MTP part's input) lies in xh2, which the last
    // ffn_down has read by then, and xm in h, whose last reader is pk_mtp_in; the staging slots have memory of their own
    size_t pf_carve(PBufs & b, float *& stg, uint8_t * base, int cap, bool ex);
    void pf_y_floats(int cap, bool ex, size_t & y0, size_t & y1);
    // own: pf_run works in a scratch of its own, allocated by the first run that needs it (a scoring run, whose GEMMs read
    // the output layer; pf_apart)
    void pf_use(bool own);
    // what a chunk of T rows writes of the scratch, as bytes from lent_dev() (cks: it saves checkpoints), without the
    // attention's partial sums; those of attention slot `slot` for a chunk at n (late: ex_plan's)
    ByteRanges lent_rows(int T, bool cks) const;
    // xh2 with rows rows of a T-row chunk, or h's T + 1 rows there
    static size_t lent_xh2(int T, int rows) { return std::max((size_t) rows * FF * 2, (size_t) (T + 1) * D * 4); }
    void lent_parts(ByteRanges & w, int T, int n, int slot, bool late);
    // The last attention layer on prompt rows (exact mode): only the draft head reads its result there, so a row reads its newest
    // pf_lastw .. pf_lastw + G - 1 positions instead of all (other drafts, the same tokens; 0: all). Where a row's keys begin
    // depends on its position alone, so its result is the same however the sequence was cut into prefills. G: the ring's length,
    // so that a position's ring row stays the same counted from there, or a key segment without a ring
    int pf_lastw = 0; // (last_window() as pf_switches found it)
    int last_window() const { // MK_PF_LASTW
        const int w = (int) mkenv::env_ll("MK_PF_LASTW", 16384, 0, 1 << 24) / 32 * 32;
        return exact && hb.kvq8 ? w : 0;
    }
    struct LastPiece { int b, st; }; // rows a .. b - 1 of the chunk read the keys from position st on
    LastPiece last_piece(int n, int a, int T, int slot) const;
    // Rows from here on depend on the length of their context, whose main buffers hold kvn rows: in its last partition last_piece may
    // read everything. A context of another length does not take them over
    int own_rows_from(int kvn) const {
        return kv_ringed && last_window() > 0 ? kvn + (hb.kvwin + ATT_BUCKET - 1) / ATT_BUCKET * ATT_BUCKET : INT_MAX;
    }
    void attn_last(int T, int n, int slot, const LayerW & W);
    int pf_piece(int n, int a, int T) const { // the end of the piece from row a of a chunk of T rows at n (rings: pf_run)
        return std::min(T, ((n + a) / ATT_BUCKET + 1) * ATT_BUCKET - n);
    }

    // causal attention of the chunk's T queries (positions n ..) over the cache of attention slot `slot` -> y2
    int a2_slots = 0;
    size_t y1_floats = 0; // hp.y1 in floats (pf_init: cap x FF, or cap x VD in MK_EXACT mode with every gate / up fused)
    size_t y0_floats = 0; // hp.y0 in floats (pf_init: cap x FF, or cap x QG with every gate / up fused)
    // the slot's main buffer holds K q6 / V q5 (the D / D-prime presets) or K q5 / V q5 (preset F, K rotated or not):
    // pk_attn9's compile-time-format instantiations
    bool kv_k6v5(int slot) const { return hb.kvb[0][slot] == 6 && hb.kvb[1][slot] == 5; }
    bool kv_k5v5(int slot) const { return hb.kvb[0][slot] == 5 && hb.kvb[1][slot] == 5; }
    bool attn_split = true; // a2_plan's tail split (MK_EXACT: off; the EXA form splits by absolute segments, ex_plan)
    int attn_s8 = 1;
    // MK_EXACT: key tiles per absolute attention segment (pk_attn9 EXA). 4096 positions (long-context prefills, fresh or
    // after a restore, are faster than with 8192 or 16384)
    int ex_segt = 128;
    // The number of the host's rules for a prompt row's bits: raise it when a change here gives the same prompt other rows (ex_segt,
    // the last layer's window in last_piece, the pieces of a chunk, the ring's length). Saved conversations of another number are not
    // used (keep_desc); the kernels' own changes are in the key by the device code's digest
    static constexpr int ROW_RULES = 1;
    // EXA partials: two buffers that hold nothing while an attention layer's queries run. First xh2 (the ffn_down input),
    // xh (dead after the q / k / v GEMMs until pk_attn_out) and dq (delta-net layers only), one block (pf_init); then y1,
    // whose k / v are dead after pk_attn_prep. A slot with a KV window ring runs its chunk in pieces (pf_run), and the next
    // pieces still read their k / v there: only what lies behind the chunk's rows. MK_PF_SLOTS=0: y1 (pieces: xh2), then xh
    std::pair<float *, float *> ex_part(bool pieces) {
        if (!pf_slots) return {pieces ? reinterpret_cast<float *>(hp.xh2) : hp.y1, reinterpret_cast<float *>(hp.xh)};
        return {reinterpret_cast<float *>(hp.xh2), hp.y1 + (pieces ? (size_t) hp.cap * 2 * KVD : 0)};
    }
    std::pair<size_t, size_t> ex_cap(bool pieces) const { // (partial slots)
        const size_t cap = hp.cap;
        if (!pf_slots) return {(pieces ? cap * FF / 2 : y1_floats) / A2_PART, cap * D / A2_PART};
        return {cap * (FF / 2 + D + QKV / 2) / A2_PART, (y1_floats - (pieces ? cap * 2 * KVD : 0)) / A2_PART};
    }
    bool pf_slots = true; // MK_PF_SLOTS
    void pf_switches();
    // MK_EXACT work split (pk_attn9 EXA): numerically free (every split gives the same rows), so this only balances.
    // The last N - nfull items (blockIdx order) are split into a head unit (segments 0 .. h - 1, folded in registers ->
    // partial slot 0) and single-segment units (segment h + u - 1 -> slot u), launched interleaved (every head, then
    // every item's segment h, ..) so that the CTA scheduler fills the tail evenly; S = 1 + (most segments of a split item)
    // - h units and partial slots per split item (ex_part). The plan minimises a list-scheduling estimate (a unit
    // takes its key tiles + a per-CTA overhead; the CTAs start in blockIdx order on a2_slots resident slots) over
    // nsplit in {the last partial wave, + one full wave} x h; memoised per (T, n0, capacity). The first nA split items'
    // slots go to the first partial buffer, the others to the second. MK_EXACT_SPLIT=0: whole items only.
    struct ExPlan { int nfull, S, h, nA; };
    std::map<std::tuple<int, int, size_t, size_t, bool>, ExPlan> ex_memo;
    bool ex_split = true;
    // late: a lent scratch, the last attention layer: each partial slot also has to come back before the first launch, so a
    // plan pays for the slots whose copies do not fit beside the layer's FFN and the MTP part
    ExPlan ex_plan(int T, int n0, std::pair<size_t, size_t> cap, bool late = false);
    bool pf_late = false; // (pf_run: the attention it launches is that one)
    void ex_extent(const ExPlan & p, int T, size_t (&n)[2]) const; // a plan's partial sums for T queries: bytes in each buffer
    // (r0: the queries are chunk rows r0 .. r0 + T - 1 at positions n ..: MK_EXACT with KV window rings, see pf_run)
    void attn(int T, int n, int slot, int r0 = 0);

    // GEMM token tile (pf::mmh NB): every NB gives bit-identical results, so this is a pure speed choice.
    // At 128 a short prompt pads to 128 columns and the CTA is tensor-pipe bound on the padding (42 tokens: 2.1 us
    // per 64-K stage, 86 of 128 columns wasted); 32 / 64 cut the MMA work and add CTAs.
    // The choice is a small cost model over waves of CTAs (nrt row tiles x token tiles) on the nsm SMs, with the
    // per-stage time of a lone CTA at NB = 32 / 64 / 128 (0.80 / 0.95 / 1.44, relative; the model's Q4_K .. Q8_0
    // shapes, microbenchmark). NB 64 / 128 run one CTA per SM (shared memory), NB 32 two (a
    // pair takes 1.77x as long as one CTA). It picks 32 for <= 32 tokens; up to 64 tokens 64, or 32 when the GEMM is
    // narrow (40 row tiles x 2 token tiles still fit one wave); up to 128 tokens 128, or 64 when narrow; above that
    // mostly 128. Chunks of more than 384 tokens always use 128.
    int pf_bn_force = 0; // MK_PF_BN
    int pf_nb(int ntok, int nrt) const;
    // MK_PF_PARTS: a GEMM as up to two launches. A chunk whose last token tile holds a few rows pays for a whole tile, and
    // often for one more wave of CTAs that leaves most SMs idle; its first 128 m rows at NB 128 and the rest at a small NB
    // do not. The parts write disjoint rows of the output, and every NB gives the same bits. 0: pf_nb's one launch; 1: the
    // GEMMs that run alone; 2: also those with another GEMM beside them on a side stream (pf_beside), which itself always
    // stays whole, so that the last kernel to finish is stream 0's
    struct PfPart { int rows, nb; };
    int pf_part_lvl = 2;
    bool pf_beside = false; // (pf_run: a side stream's GEMM runs next to the ones it launches)
    int pf_parts(int ntok, int nrt, bool whole, PfPart (&part)[2]) const; // the parts used
    template <class F> void pf_part_run(int ntok, int nrt, const pf::Out & O, cudaStream_t st, F launch) {
        PfPart part[2];
        const int n = pf_parts(ntok, nrt, st != 0 || pf_part_lvl < (pf_beside ? 2 : 1), part);
        for (int i = 0, t0 = 0; i < n; t0 += part[i++].rows) {
            pf::Out o = O;
            if (o.y) o.y += (size_t) t0 * o.ldy;
            if (o.yh) o.yh += (size_t) t0 * o.ldy;
            launch(part[i], t0, o);
        }
    }
    template <int TYPE, bool GLU, int LAY = 0> void mmh_attr() { mkl::pf_mmh_attr<TYPE, GLU, LAY>(); }
    // nrt row tiles (CTAs along N) x token tiles (pf_parts); LAY 1: the matrix is in the wv layout
    template <int TYPE, bool GLU, int LAY = 0>
    void mmh_launch(int nrt, const pf::WMat & W, const __half * X, int ntok, const pf::Out & O, const uint8_t * W2 = nullptr,
                    cudaStream_t st = 0) {
        pf_part_run(ntok, nrt, O, st, [&](const PfPart & p, int t0, const pf::Out & o) {
            mkl::pf_mmh<TYPE, GLU, LAY>(p.nb, nrt, &W, X + (size_t) t0 * W.K, p.rows, &o, W2, st);
        });
    }

    // pf::mmh's shapes: K in pairs of BK-wide stages (the pipelined loop steps two stages; fp16 sums span two), N in whole
    // tiles of `rows` (BM; the fused gate / up: BM / 2 of each). Another shape would skip rows or columns silently.
    static void pf_shape_check(const Mat & m, int rows);
    static_assert(D % (2 * pf::BK) == 0 && 2 * D % (2 * pf::BK) == 0 && FF % (2 * pf::BK) == 0 && VD % (2 * pf::BK) == 0, "prefill GEMM: K");
    static_assert(D % pf::BM == 0 && FF % pf::BM == 0 && VD % pf::BM == 0 && QG % pf::BM == 0 && KVD % pf::BM == 0 && QKV % pf::BM == 0 &&
                      VOCAB % pf::BM == 0,
                  "prefill GEMM: N");
#if MK_PF_INFCHK
    // MK_PF_INFCHK builds: the (layer, site) the counters charge from the next launch on (stream-ordered; < 0: unchanged)
    void chk_set(int layer, int site);
    void chk_mat(const Mat & m);
    // prints the counts of the prefill that just finished (device synchronised) and clears them
    void chk_report(int npos);
#endif
    // y[t][row] (+)= W x_t for the first ntok fp16 rows of xh (token offset t0), on stream st
    void gemm(const Mat & m, int ntok, float * y, int ldy, int mode, int t0 = 0, const __half * xin = nullptr, cudaStream_t st = 0);
    // pf_fork (MK_PFX bit 1 clear): a layer's independent GEMMs run side by side, so their CTAs share one partial last wave
    // instead of one each (DN: gate on pf_s2 next to qkv; attention: v on pf_s2 next to k and q; joined by pf_e1 /
    // pf_e2 before their outputs are read). Launch placement only: the same kernels on the same data.
    int pfx_bits = 0;
    bool pf_fork = false;
    cudaStream_t pf_s3 = nullptr;
    cudaEvent_t pf_e2 = nullptr;

    // xh2[t] = silu(Wg x) * (Wu x), x = row t0 + t of xh, for t < ntok: one fused GEMM when gate and
    // up share a type with in-row scales, else two GEMMs into y0 / y1 and pk_glu
    static bool glu_fused(const Mat & g, const Mat & u);
    void gemm_glu(const Mat & g, const Mat & u, int ntok, int t0 = 0);
    // V2: a gate / up pair of different types (or layouts) as one mixed-type fused launch, pf::mmh<TG, true, NB, LG, TU, LU>
    // (warps 0-3 gate rows, 4-7 up rows, each half its own type): the same products, sums and silu * up as the two GEMMs +
    // pk_glu, so bit-identical, without the fp32 y0 / y1 round trip (y1 can then shrink, pf_init).
    // The pairs of UD-Q4_K_XL (gate / up; main layers are in the wv layout except Q3_K); any other pair takes the two-GEMM
    // path.
    template <int TG, int LG, int TU, int LU> void mmh_attr_mix() { mkl::pf_mmh_mix_attr<TG, LG, TU, LU>(); }
    template <int TG, int LG, int TU, int LU> void mmh_launch_mix(int nrt, const pf::WMat & Wg, const pf::WMat & Wu, const __half * X, int ntok, const pf::Out & O) {
        pf_part_run(ntok, nrt, O, 0, [&](const PfPart & p, int t0, const pf::Out & o) {
            mkl::pf_mmh_mix<TG, LG, TU, LU>(p.nb, nrt, &Wg, &Wu, X + (size_t) t0 * Wg.K, p.rows, &o);
        });
    }
    void glu_mix_attr();
    // ntok > 0: launch it if the pair has an instantiation; ntok = 0: only whether it has one
    bool glu_mix(const Mat & g, const Mat & u, int ntok, int t0 = 0);

    // MK_PF_PROFILE=1: per-category GPU time of the batched prefill (events around each launch, and the launch's rows)
    struct PfEv { const char * cat; cudaEvent_t a, b; int rows; };
    std::vector<PfEv> pf_ev;
    int pf_rows = 0; // the prefill chunk's rows (pf_run): what pf_time records unless told otherwise
    int pf_prof_lvl = mkenv::env_int("MK_PF_PROFILE", 0); // (read once: the process may change its environment)
    bool pf_prof = pf_prof_lvl != 0;
    bool pf_prof2 = pf_prof_lvl == 2;
    // MK_K8 bit 1 (read at init): pk_ab2 on pf_s2 (after pf_e0 = the layer's pk_norm_quant1; pk_dn_prep_t waits for
    // pf_e1 = pk_ab2)
    bool k8_ab = false;
    cudaStream_t pf_s2 = nullptr;
    cudaEvent_t pf_e0 = nullptr, pf_e1 = nullptr;
    // pf_run's guard: an exception between a side stream's launch and its join leaves that stream's kernels running, and
    // nothing later waits for them (reset, the next prefill, which writes the same scratch). It makes up the join: stream 0
    // goes on behind them. (No host wait; an error of its own calls is dropped, the exception tells what failed)
    struct SideJoin {
        Impl & p;
        const int n0 = std::uncaught_exceptions();
        ~SideJoin() {
            if (std::uncaught_exceptions() <= n0) return;
            const std::pair<cudaStream_t, cudaEvent_t> side[] = {{p.pf_s2, p.pf_e1}, {p.pf_s3, p.pf_e2}};
            for (const auto & q : side)
                if (q.first && (cudaEventRecord(q.second, q.first) != cudaSuccess || cudaStreamWaitEvent(0, q.second, 0) != cudaSuccess))
                    cudaGetLastError();
        }
    };
    // pk_norm_quant1 / pk_dn_prep_t over the chunk's T rows
    void pf_norm_quant(const float * src, const float * w, int T);
    void pf_dn_prep(int T, int n, int dl, const LayerW & W);
    template <class F> void pf_time(const char * cat, F f, int rows = -1) {
        if (!pf_prof) { f(); return; }
        // MK_PF_PROFILE=2: idempotent kernels are timed alone (5 repeats, min)
        static const char * idem[] = {"attn_prep", "attn_out", "dn_out", "norm_quant", "dn_ab", "attn", "embed", "gemm_ffn_gu", "gemm_ffn_gum", "gemm_ffn_gu2", "gemm_dn_in", "gemm_attn_q", "gemm_attn_kv"};
        if (pf_prof2 && std::any_of(std::begin(idem), std::end(idem), [&](const char * c) { return !strcmp(c, cat); })) {
            float best = 1e30f;
            for (int r = 0; r < 5; r++) {
                cudaEvent_t a, b;
                CK(cudaEventCreate(&a));
                CK(cudaEventCreate(&b));
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(a));
                f();
                CK(cudaEventRecord(b));
                CK(cudaEventSynchronize(b));
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                best = std::min(best, ms);
                cudaEventDestroy(a);
                cudaEventDestroy(b);
            }
            pf_iso[cat] += best;
            return;
        }
        PfEv e{cat, nullptr, nullptr, rows < 0 ? pf_rows : rows};
        CK(cudaEventCreate(&e.a));
        CK(cudaEventCreate(&e.b));
        CK(cudaEventRecord(e.a));
        f();
        CK(cudaEventRecord(e.b));
        pf_ev.push_back(e);
    }
    std::map<std::string, double> pf_iso;
    void pf_report();

    // Runs positions n0 .. n0 + toks.size() - 1 through the trunk (and the MTP block's K/V).
    // score: instead of MTP, greedy argmax of every position -> pred, and / or the logits of the
    // positions >= first -> sink.
    // snaps: checkpoints to save on the way (positions n0 < P <= n0 + toks.size(), ascending, slots from ck_assign;
    // at most stg_n per chunk: ck_positions); complete when pf_run returns.
    // erow (images, aligned with toks): each token's image row (its emb_src index), -1 for a token_embd row; a chunk with an
    // image row stages them in emb_host's ring half (chunk index & 1: the chunk two before, which used it, is finished)
    // and runs pk_embed_img / pk_mtp_in<true>, the others the text kernels.
    void pf_run(const std::vector<int> & toks, int n0, std::vector<int> * pred, const MKEngine::LogitSink * sink = nullptr,
                int first = 0, const std::vector<Snap> * snaps = nullptr, const int * erow = nullptr);

    // Checkpoint positions for a batched part n0 .. hend - 1 (pf_run chunks of hp.cap from n0): the requested P with
    // n0 < P <= hend, and `exact` in cks or not: as it is (saved by a side scan), every other one moved down onto the
    // DeltaNet scan's 32-token grid from its chunk's start; ascending, without duplicates or existing checkpoints, at most
    // stg_n per chunk (one less with `exact`, whose side scan may need a staging slot; dropping the earliest).
    // pins: pin requests (pin_req) to save too, dropped only from a chunk that has nothing else left to drop; *vpin marks
    // their positions in the result.
    std::vector<int> ck_positions(const std::vector<int> & cks, int exact, int n0, int hend, const std::vector<int> & pins = {},
                                  std::vector<char> * vpin = nullptr);

    // cB.logits ([MAXT][VOCAB] fp32, LOGITS_BYTES): only scoring launches (Launch::score == 2) write it; allocated by the
    // first one, counted by the KV fit check
    static constexpr size_t LOGITS_BYTES = (size_t) MAXT * VOCAB * sizeof(float);
    void logits_alloc();

    // presence / frequency penalty (Launch::pres / freq): the response's token counts (cB.pcnt, allocated at load), zeroed
    // by the next prefill once a penalised launch has counted into them
    float pen_pres = 0.f, pen_freq = 0.f;
    bool pcnt_dirty = false;
    int resp0 = 0; // the position of the running response's first token
    // the engine's own sequence: rows before lend_end - 1 came from batched prefills that began at the text's start or behind such
    // rows, so slots may copy them (seq_ref). Behind a reply, off the scan grid or by the megakernel, a prompt's rows do not count
    int lend_end = 0;
    void lend_fed(int n0, int end, bool batched); // a prefill of positions n0 .. end - 1, its last one by the megakernel
    // MK_KV_EMU_SPEC / set_kv_emu (MK_KV_EMU builds): comma-separated <K|V|*><slot>=<bits>[flags] and sink=N. slot
    // 0..15 (attention layer 4 slot + 3), 16 (MTP) or * / empty (all). Flags (kv_store_emu): r Hadamard rotation,
    // s random signs + rotation, a q4_0-style scale, l Lloyd-Max codebook with rms scale (bits 2..6), n one scale per
    // 256-value row (else per 32). "8" without flags = plain q8. sink=N: positions < N stay q8.
    void kv_emu_parse(const std::string & s);
    void set_kv_emu(const std::string & spec);
    int demoted = 0; // recent-window emulation: positions < demoted have been demoted to their slot's mode
    void kv_demote_to(int upto);
    void set_penalty(float pres, float freq);
    void pcnt_clear();
    void pcnt_recount(); // the counts <- the response's tokens as seq has them (seq[resp0 ..]), once a launch counted into them

    // ---- post-prefill state files (MKEngine::prefill_state) ----
    // A file holds what a batched prefill of positions 0 .. hend - 1 leaves for the megakernel launch of the prompt's last
    // token: every attention slot's K / V rows < hend (values + scales, or fp16), the MK_KV_WIN rings, the DeltaNet states,
    // conv rings and the h ring; nothing else of the sequence state is read before it is rewritten (the restore runs no
    // checkpoint, and prefill() then sets ctl / seq / the draft vocabulary as after the batched part). Named by a hash of
    // the key text (stored in the file and compared on load): the binary's bytes, the model file, ctx, the KV format, the
    // prefill chunk cap and every MK_* variable not known to be decode-only or diagnostic.
    std::string st_dir, model_path;
    int st_how = 0;
    double st_s = 0;
    static unsigned long long file_hash(const std::string & path);
    // the object file holding this code (the CLI binary, or libqwen38mk.so under the server), from /proc/self/maps
    static unsigned long long self_hash();
    static std::string hex64(unsigned long long v);
    void st_name(const std::vector<int> & head, std::string & path, std::string & key);
    // the device regions of the state after a batched prefill of 0 .. hend - 1 (pointer, bytes), in file order
    std::vector<std::pair<char *, size_t>> st_regions(int hend);
    // file: magic "MKSTATE2" | u64 key bytes | key | u64 hend | u64 regions | u64 bytes of each region | the regions' bytes |
    // u64 checksum of the regions' bytes (verified before any reaches the device; written durably before the rename)
    void st_save(const std::string & path, const std::string & key, int hend);
    bool st_load(const std::string & path, const std::string & key, int hend);
    // ---- a conversation's state in the caller's buffers (MKEngine::keep_*) ----
    // A buffer of rows a .. b - 1 is laid out as kv_pieces({{a, b, 0}}), a checkpoint's as its block, then its rings.
    struct Parked;
    Parked * keep_entry(int id); // (nullptr: the own sequence; throws for no such entry, and while a side request runs)
    struct PinBuf {
        char * p = nullptr;
        size_t n = 0;
        ~PinBuf() { mk_host_free(p); }
    } keep_buf; // the copies' page-locked staging
    char * keep_stage(size_t n); // (nullptr: no page-locked memory)
    int keep_hi = 0;             // rows 0 .. keep_hi - 1 are in (keep_put_rows)
    bool keep_longer = false;    // they come from a longer context: its main buffers held the first row that this one's do not
    // ---- conversation state in host memory (MKEngine::side_begin / park) ----
    // Host store: pinned host chunks of hs_chunk bytes (MK_STORE_CHUNK_MIB, default 32), allocated on first use and kept in
    // a free list (cudaHostAlloc runs at ~1 GB/s under WSL2, a first touch of pageable memory about as slow: a chunk is
    // paid for once), at most hs_budget bytes (MKEngine::store_budget; 0: no store). A Blob lays items (bytes of device or
    // host memory) end to end over its chunks; blob_get copies each item back to where it came from. A parked entry places
    // its pieces by byte offset instead (Parked; blob_room, blob_at).
    size_t hs_chunk = (size_t) std::max(1, mkenv::env_int("MK_STORE_CHUNK_MIB", 32)) << 20;
    size_t hs_budget = 0, hs_alloc = 0;
    // hs_most: the bytes the store held when a pinned allocation failed (SIZE_MAX: none did, or one worked since). It takes no
    // more until hs_again, HS_AGAIN later (store_budget: at once), and not while a side request runs, whose caller made room
    // within that (side_begin makes a try that is due first)
    size_t hs_most = SIZE_MAX;
    static constexpr std::chrono::minutes HS_AGAIN{5};
    std::chrono::steady_clock::time_point hs_again{};
    bool hs_short() const { return hs_most != SIZE_MAX && (sw_on || std::chrono::steady_clock::now() < hs_again); }
    size_t hs_cap() const { return hs_short() ? std::min(hs_budget, hs_most) : hs_budget; } // the budget in effect
    std::vector<char *> hs_free;
    double hs_ms = 0;      // the last side / park operation: wall time
    size_t hs_bytes = 0;   // ... bytes it copied
    struct Blob {
        struct Item {
            char * at; // device memory (async copies on stream 0), or host memory (memcpy)
            size_t n;
            bool host;
        };
        std::vector<char *> chunks;
        std::vector<Item> items;
        size_t used = 0;
    };
    char * hs_take();
    char * hs_new();
    void hs_release(Blob & b);
    void hs_trim();
    // appends n bytes at src (device memory: a device-to-host copy on stream 0, which the caller waits for; host memory:
    // memcpy now) to b; false: the store is full (b then holds a partial item: the caller releases it)
    bool blob_put(Blob & b, const void * src, size_t n, bool host);
    // copies every item of b back (device items first, as host-to-device copies on stream 0 that the caller waits for, so
    // that the host items' memcpy runs meanwhile)
    void blob_get(const Blob & b);
    // b's chunks hold at least n bytes (false: the store is full)
    bool blob_room(Blob & b, size_t n);
    // bytes off .. off + n - 1 of b and n bytes at p: put (p -> b) or back (b -> p); host memory by memcpy, device memory by
    // copies on stream 0 that the caller waits for
    void blob_at(Blob & b, size_t off, char * p, size_t n, bool put, bool host);
    // the sequence's KV rows a .. b - 1 of every slot (values + scales, or fp16), K and V, each kv head
    bool kv_put(Blob & bl, int a, int b);
    // ring slots a .. b - 1 (of kvrc) of every MK_KV_WIN ring side, each kv head
    bool ring_put(Blob & bl, int a, int b);
    // the recurrent state: DeltaNet states, conv rings, h ring (what a checkpoint holds; not kvgb, dq or pcnt: the next
    // prefill refeeds every position from dn_c on, stale_replay)
    bool live_put(Blob & bl);
    size_t kv_token_bytes() const;
    size_t ring_bytes() const;
    // the host side of a sequence: everything a continuation reads besides the device state above
    struct Book {
        std::vector<int> seq, dv;
        Ctl ctl{};
        std::vector<Span> spans;
        int kv_top = 0, nd_avail = 0, ndraft = 0, last_acc = 0, demoted = 0;
        int resp0 = 0, lend_end = 0;
        bool all_acc = true;
    };
    Book book_get() const;
    void book_set(const Book & k);
    // the draft vocabulary as `ids` (a dv_ids saved by book_get: the base list, then the sequence's additions in order)
    void dv_set(const std::vector<int> & ids);
    // no copy of a checkpoint save or restore in flight, nothing on the device still reading or writing the state
    void hs_quiesce();
    // Side request (MKEngine::side_begin): the kept sequence's rows main_top = sw_top and its window ring; sw_hi rows and
    // sw_rhi ring slots are in sw_blob. Every launch / prefill that writes rows < X calls sw_need(X) first (rings_all:
    // every ring slot, for side_unpark, a state file's load and a restore of a checkpoint's rings). The checkpoint pool
    // serves the side request: the kept sequence's checkpoints are hidden (sw_ck: position, ctl, rings flag), and a slot
    // holding one has its block (and rings) copied into sw_blob before the side request writes it (sw_ck_take); side_end
    // copies them back with the rows.
    static constexpr int SW_BLK = 1024; // rows per copy-out step
    bool sw_on = false, sw_broken = false;
    int sw_top = 0, sw_hi = 0, sw_rhi = 0;
    Blob sw_blob;
    Book sw_book;
    struct SwCk {
        int pos;
        Ctl ctl;
        bool ring_ok, saved;
        bool pin;
        unsigned pin_t;
    };
    std::vector<SwCk> sw_ck;
    double sw_ms_out = 0;
    void sw_need(int X, bool rings_all = false);
    // slot i holds a checkpoint of the kept sequence that is not in sw_blob yet
    bool sw_ck_held(int i) const { return sw_on && !sw_broken && i < (int) sw_ck.size() && sw_ck[i].pos >= 0 && !sw_ck[i].saved; }
    // before the side request writes slot i: the kept checkpoint there goes to sw_blob (false: no room, nothing changed)
    bool sw_ck_take(int i);
    // bytes the store can still hand out (free chunks, the shadow's, then new ones within the budget)
    size_t hs_room() const {
        return (hs_free.size() + (shadow_on ? shadow.blob.chunks.size() : 0)) * hs_chunk +
               (hs_cap() > hs_alloc ? (hs_cap() - hs_alloc) / hs_chunk * hs_chunk : 0);
    }
    // Parked conversations (MKEngine::park): a snapshot of everything above, plus up to max_cks of the newest checkpoints
    // and the pinned ones, placed by byte offset in blob (its items unused): the window rings and the recurrent state at
    // live_off (live_pieces), each checkpoint's block (then its rings) at its off, the KV rows in ranges kv (kv_pieces:
    // ascending and contiguous from row 0). Rows 0 .. top - 1 are the sequence's (top <= kv.back().b). glo .. ghi - 1: the
    // hull of the device rows noted since the device's rows last equalled these (kv_fold; none: glo >= ghi)
    struct KvRange { int a, b; size_t off; };
    struct Parked {
        Blob blob;
        Book book;
        struct Ck {
            int slot, pos;
            Ctl ctl;
            bool ring_ok, pin;
            unsigned pin_t;
            size_t off;
            unsigned long long wgen; // the slot's wgen when this block equalled it
        };
        std::vector<Ck> cks;
        std::vector<KvRange> kv;
        size_t live_off = 0;
        int top = 0, glo = INT_MAX, ghi = 0;
    };
    std::map<int, Parked> parked;
    // The shadow: the entry an unpark restored, kept while its conversation is live (not in hs_used; hs_take, hs_trim and a
    // park that cannot use it free it first), so that the next park copies only what changed (park_entry). kv_note(a, b):
    // the engine's KV rows a .. b - 1 are about to be written (every launch, prefill run, state file load and store
    // restore notes them first); kv_fold adds the hull of the notes since the last fold to the gap of the shadow and of
    // every parked entry whose rows it reaches. MK_KV_EMU / MK_TEST_NAN builds write rows they do not note: every fold
    // there marks every row (every park and unpark copies all of them).
    static constexpr bool KV_TRACK = !MK_KV_EMU && !MK_TEST_NAN;
    static constexpr size_t PARK_RANGES = 8; // most KV ranges of an entry built over the shadow (else a fresh copy)
    Parked shadow;
    bool shadow_on = false;
    int kw_lo = INT_MAX, kw_hi = 0;
    int sw_glo = INT_MAX, sw_ghi = 0; // the shadow's gap at side_begin
    void kv_note(int a, int b) {
        kw_lo = std::min(kw_lo, a);
        kw_hi = std::max(kw_hi, b);
    }
    void kv_fold();
    void shadow_drop(); // (its chunks to the free list)
    struct HsPiece { char * p; size_t off, n; }; // memory at p, bytes off .. off + n - 1 of an entry
    // rows x .. y - 1 of every KV range of kv, as kv_put lays a range's rows (device address, offset, bytes)
    std::vector<HsPiece> kv_pieces(const std::vector<KvRange> & kv, int x, int y) const;
    // the window rings (each side's values, then its scales), then the recurrent state, from byte off (keep_live; else none)
    std::vector<HsPiece> live_pieces(size_t off) const;
    size_t live_bytes() const { return keep_live ? ring_bytes() + ck_block_bytes() : 0; }
    size_t ck_item_bytes(bool ring_ok) const { return ck_block_bytes() + (ring_ok ? ring_bytes_ck : 0); }
    // park_entry over the shadow: e's layout in the shadow's chunks (taken into e), in rows the KV rows to copy, in held
    // the checkpoints whose blocks the shadow holds as their slots do (not copied); false (nothing changed): the shadow
    // holds no row of the sequence, or e would take more chunks or ranges than a fresh copy
    bool park_plan(Parked & e, const std::vector<int> & cs, size_t fresh, std::vector<std::pair<int, int>> & rows, size_t & end,
                   std::vector<char> & held);
    // an unpark's copies: e's KV rows in its gap (below top), the rings, the state, the checkpoint blocks its slots do
    // not hold any more; the bytes copied
    size_t entry_get(Parked & e);
    // slot i (of the engine's own pool) holds a block a parked conversation or the shadow still matches (wgen): ck_assign
    // hands such a free slot out after the others, so that an unpark finds the block in place
    bool ck_kept(int i) const;
    int park_next = 1;
    size_t hs_used() const;
    int seq_top() const { return std::max({kv_top, (int) seq.size(), hctl.dn_c}); }
    std::vector<int> park_cks(int max_cks) const;
    size_t ck_block_bytes() const { return (CK_NS + CK_NC + CK_NH) * 4; }
    double hs_park_ms = 0;    // the last side_end_park: its park of the side request's conversation
    size_t hs_park_bytes = 0;
    // park(): a snapshot of the sequence (device copies quiesced by the caller) as a new entry: its id, -1 no room
    int park_entry(int max_cks);
    // side_end: the kept sequence comes back (rows, rings, recurrent state, its checkpoints' blocks, the bookkeeping)
    void side_restore();

    // ---- lanes (MKEngine::slots_*): sequences of their own, decoded together by batched launches ----
    // A lane holds a whole conversation: device state of its own (KV cache, recurrent state, rings, ctl), its host
    // bookkeeping, a small checkpoint pool. While a lane is live (lane_in) its state sits in the Impl's own members and
    // cView selects its full view, so every single-sequence path (prefill, rewind, truncate, a solo decode step) runs on it
    // unchanged; lane_out swaps it back. Batched launches (lanes_step) read every lane through its views at once. The
    // row buffers (x, qn, ..), the barrier words and the lm_head scratch are the engine's own, shared by all lanes.
    struct Lane {
        int ctx = 0;
        Bufs hb{};
        std::vector<int> seq;
        CopyIndex cix; // (swapped with seq; a lane never proposes lookup drafts)
        Ctl hctl{};
        int kv_top = 0, nd_avail = 0, ndraft = 0, last_acc = 0, demoted = 0;
        bool all_acc = true;
        bool stale_replay = false, stale_pcnt = false, live_void = false; // (never set for a lane: swapped so the own
                                                                          // sequence keeps its)
        float smp_temp = 0.f, smp_top_p = 1.f, smp_min_p = 0.f;
        int smp_top_k = TOPK_MAX;
        unsigned long long smp_seed = 0;
        float pen_pres = 0.f, pen_freq = 0.f; // (always 0: a lane has no penalty counts, hb.pcnt null)
        bool pcnt_dirty = false;
        int resp0 = 0, lend_end = 0;
        std::vector<Span> spans, rope_spans;
        volatile Ctl * ctl_eg_host = nullptr;
        std::vector<CkSlot> ck;
        std::vector<CkChunk> ck_plan;
        std::vector<RingSide> rsides[N_ATT_SLOTS]; // MK_EXACT + MK_KV_WIN: its window rings as its checkpoints copy them
        std::vector<int> prompt; // slot_begin's prompt (a cancelled call queues the rest again from it)
        std::vector<int> pend;   // prompt tokens slot_begin queued, not prefilled yet
        std::vector<int> dv_ids; // its draft vocabulary (swapped with Impl's dv_* by lane_swap, as hb)
        std::vector<uint8_t> dv_in;
        std::vector<DvWord> dv_wait;
        std::vector<int> dv_fed;
        int * dv_dev = nullptr, * dv_nw = nullptr, * dv_pin = nullptr;
        int save[2] = {0, 0};    // where slot_prefill saves shared checkpoints of the prompt: named, found (ShareCk; 0: none)
        int first = -1;          // the first token of the finished prefill: emitted by the next slots_step
        bool dead = false;       // a slot call on it failed (MKCudaError): state undefined until slot_begin resets it
        std::string dead_why;    // (that error, in the refusals)
        MKStats stats;           // its decode cycles, drafted and accepted tokens (slot_stats; not swapped by lane_in)
    };
    std::vector<Lane> lanes;
    int live = -1;          // the lane whose state the Impl's members hold (-1: the engine's own sequence)
    int live_view = 0;      // cView: view_full(live), or 0 (also with a lane live that lane_in(k, false) brought in)
    // the live sequence's view, which a solo launch takes as Launch::view (cView may differ: lane_in's view)
    int seq_view() const { return live >= 0 ? view_full(live) : 0; }
    // nothing hs_quiesce waits for (copy-stream work, checkpoint flags) was queued since the live lane's swap-in: only lone
    // steps (stream-0 work) or calls without device work ran on it, so lane_out swaps it out without hs_quiesce
    bool lane_quiet = false;
    // A slot call leaves its slot live for the next call on it (the public calls it makes on that slot meanwhile:
    // slot_depth > 0). A call that runs the engine's own sequence on the GPU puts the slot away first (own_live; a
    // failure marks that slot dead); a host-only one reads or sets the own sequence where the swap left it (own_seq,
    // OwnPeek), with no device work (the C API runs those without pausing the keep-warm load)
    int slot_depth = 0;
    bool own_parked() const { return live >= 0 && slot_depth == 0; }
    void own_live() noexcept {
        if (own_parked()) lane_out_nothrow();
    }
    const std::vector<int> & own_seq() const { return own_parked() ? lanes[live].seq : seq; }
    struct OwnPeek { // the own sequence in the Impl's members for the scope (lane_swap's host members, no device work)
        Impl & I;
        const int k;
        explicit OwnPeek(Impl & i) : I(i), k(i.own_parked() ? i.live : -1) {
            if (k >= 0) I.lane_swap(I.lanes[k]);
        }
        ~OwnPeek() {
            if (k >= 0) I.lane_swap(I.lanes[k]);
        }
    };
    bool par_wide = false;  // batched passes up to RMAX rows (MK_PAR_WIDE build, the model's matrices and the GPU allow them)
    // slot_prefill's chunks before the prompt's last: every row in the batched prefill (no megakernel row, no output
    // token, no checkpoint at the chunk's end), so in MK_EXACT mode the rows are those of the whole prompt's prefill
    bool pf_mid = false;
    void lane_swap(Lane & l);
    // dv_reply of lane l while another sequence is live (after a batched launch)
    void dv_lane_reply(Lane & l, const int * toks, size_t n, const float2 * cand, int T);
    void set_cview(int v);
    // lane k live. view false: cView stays as it is, for a caller that launches mk_cycle alone (a lone step: Launch::view)
    // or nothing; every other kernel reads cView
    void lane_in(int k, bool view = true);
    void lane_out();
    // ~LaneOut's lane_out: never throws. A failed device call marks the lane dead and is retried once; failing again it
    // is taken as sticky (as in mk_cuda_fail: exit code 4), since unsynchronised or on a stale view the next sequence's
    // work would run on the wrong state
    void lane_out_nothrow() noexcept;
    // a slot call failed on lane k (MKCudaError, also the NaN check's): nothing runs on it until slot_begin resets it
    void lane_dead(int k, const std::string & why);
    // lane k for a call that continues its prompt or reply: refused when it does not exist or is dead
    Lane & lane_ok(int k);
    // a step of lane k (an existing one) decodes from its sequence's last token: refused (std::runtime_error) while its
    // prompt is not fully fed, as step_live refuses the own sequence (a batched launch would decode it from a partial
    // prompt)
    void lane_fed(int k) const;
    // the lanes of one step: each lane_ok and listed once (two rows of a batched launch would update one lane's KV cache);
    // so at most lanes.size() <= NSEQ of them, what Launch::ln holds
    void slots_ok(const std::vector<int> & slots);
    // a slot call's body f on lanes ks (the slot it leaves live stays so: own_live); an MKCudaError marks every lane in
    // ks dead on its way to the caller (MKCancelled does not: the prefill left a state the next one goes on from)
    template <class F> void lanes_call(const std::vector<int> & ks, F f) {
        try {
            f();
        } catch (const MKCudaError & e) {
            sticky_check();
            for (int k : ks) lane_dead(k, e.what());
            throw;
        }
    }
    // After a failed slot call: a device that refuses a new call too, twice with the error cleared before each, is lost, and
    // the process exits with code 4 as mk_cuda_fail's sticky errors (which it tells by their code; the reset after a failed
    // call on the own sequence finds the others, but no reset follows a slot's)
    void sticky_check() noexcept;
    // frees ck_new_slots' slots (events, pinned blocks, ring copies; nothing may still use them)
    void ck_slots_free(std::vector<CkSlot> & v) noexcept;
    static void ck_slot_free(CkSlot & s) noexcept;
    // slots_open failing part way (allocs had na entries, alloc_bytes ab): its lanes and every device / pinned
    // allocation it made go, lanes stay empty, the engine's own sequence is live (never throws: results ignored, the last
    // error cleared)
    void slots_undo(size_t na, size_t ab) noexcept;
    // n pinned checkpoint slots (as ck_alloc's: the streams and events are the engine's)
    std::vector<CkSlot> ck_new_slots(int n);

    // Shared checkpoints (MK_EXACT; MK_SLOT_SHARE of them, 0: slots share nothing): the state at the end of a beginning that
    // several prompts have in common (a client's system prompt and tools), where no slot's own checkpoint lies: those sit at the
    // ends of prompts. A prompt's row does not depend on who read it, so a slot whose prompt begins with the same tokens copies
    // the rows on the device from any sequence that holds them, takes the state and the window rings from the checkpoint
    // (the other sequence's live ones are further on) and prefills the rest as after a restore of its own. A slot's own
    // checkpoint serves the others in the same way (a fork of its conversation).
    struct ShareCk {
        CkSlot s;              // (pos -1: free)
        std::vector<int> toks; // the tokens before it
        bool named = false;    // at the position a caller named (share_len), not at one found by comparing prompts
        unsigned used = 0;     // share_clock when it was saved or last taken
    };
    std::vector<ShareCk> shares;
    unsigned share_clock = 0;
    // a shared checkpoint pays from this many tokens past the last one on (about 0.5 s of reading)
    static constexpr int SHARE_MIN = 1024;
    // sequence k (-1: the engine's own) wherever its state sits, and the positions whose rows a batched prefill made: a
    // decoded row's bits depend on the drafts of its cycle, so no other sequence takes one
    struct SeqRef {
        const std::vector<int> & seq;
        const std::vector<CkSlot> & ck;
        const Bufs & hb;
        int rows;
    };
    SeqRef seq_ref(int k) const;
    std::vector<unsigned long long> digest(); // MKEngine::state_digest of the live sequence
    // the position of slot k's own sequence where the prompt toks goes on: its end, a truncate's target, a checkpoint, or 0
    int slot_resume(int k, const std::vector<int> & toks) const;
    struct SharePick {
        int pos = 0;                // where the prompt can go on (0: nothing to share)
        const CkSlot * s = nullptr; // the checkpoint there
        int e = -1;                 // ... of the pool (-1: another sequence's own)
        int src = -1;               // the sequence whose rows are copied
        int own = 0;                // the rows slot k holds of the prompt itself
        int most = 0;               // the most rows of the prompt that a sequence holds
    };
    SharePick share_pick(int k, const std::vector<int> & toks) const;
    // the live slot goes on at p.pos of the prompt toks: rows, rings and state on stream 0 and ck_st, its other checkpoints and
    // its tokens as after a restore there
    void share_take(const SharePick & p, const std::vector<int> & toks);
    // rows a .. b - 1 of q's main buffers -> the live sequence's (the same formats, buffers of other lengths)
    void kv_copy(const Bufs & q, int a, int b);
    // the positions of slot k's prompt where slot_prefill saves shared checkpoints: the end of the beginning the caller
    // names (len, 0: none) and the point where the prompt leaves the other sequences (most), past `from`
    void share_plan(int k, int from, int len, int most);
    // the pool's place for the next checkpoint: a free one, else the longest unused, but not one of `lent` nor, while there
    // is another, the last used of the named ones (each prompt that a client edits would else push its system prompt out)
    int share_place(const std::vector<int> & lent) const;
    void shares_free() noexcept;
    // the pool's places for one slot_prefill call: they join the live slot's checkpoints, prefill saves at `at` (pinned, so
    // that nothing of its own makes room for them), and they go back with what was saved
    struct ShareLend {
        Impl & I;
        std::vector<int> at, ent; // positions, places in the pool
        // those of `save` in the chunk's rows a .. b - 1 (a checkpoint at b too)
        ShareLend(Impl & i, const std::vector<int> & prompt, const int (&save)[2], int a, int b);
        ~ShareLend();
    };
    // device bytes of one lane's KV cache of lctx positions in the engine's format (MK_KV bits per slot and side, fp16 scales,
    // the MK_KV_WIN q8 rings of the sides that have one)
    size_t lane_kv_bytes(int lctx) const;
    // the q8 KV cache's format for the console: "q8_0", or MK_KV's bits per side over the slots ("MK_KV K 5r V 5",
    // r: rotated; several widths: "6/8"), "+ q8_0 window" with MK_KV_WIN
    std::string kv_label() const;
    // device bytes of one lane of ctx positions (KV cache; state, rings, partials, ctl)
    size_t lane_bytes(int lctx) const;
    // Bufs::da_rec in floats for a context of `rows` rows: a recording pass writes NH of them for every tile up to its position's
    static size_t da_rec_n(int rows) { return (size_t) (rows / ATP + 1) * NH; }
    // floats of lm_head<16, true>'s logit lines: 32 per (row pair, warp), line k * nwarps + warp for a warp's k-th pair (~16 MB)
    size_t lmscr_n() const { return (size_t) (VOCAB / 2 + nsm * NW) * 32; }
    static constexpr size_t LMSCR_SK = (size_t) VOCAB * MAXT / sizeof(float); // the same where only skb_open<MAXT>'s bounds go there
    // a lane's Ctl allocation: the Ctl, then from LANE_DV_OFF on its draft vocabulary (the row count, then up to dv_base +
    // DV_EXTRA ids); the Ctl alone without a draft vocabulary
    size_t lane_ctl_bytes() const {
        return dv_in.empty() ? sizeof(Ctl) : LANE_DV_OFF + ((size_t) dv_base + DV_EXTRA + 1) * sizeof(int);
    }
    // MKEngine::slots_open: n lanes of lctx positions each (0: the most that fit beside slot_reserve()); returns lctx
    int slots_open(int n, int lctx);
    // the device memory that slots leave unoccupied, in bytes: MK_SLOT_RESERVE_MIB, else mkmem::slot_reserve_mib (nvml: NVML told
    // what is free). A Windows desktop that shares the card takes and gives back 500 MiB within an hour, and a card that runs over
    // into system memory decodes many times slower
    static size_t slot_reserve(bool nvml);
    // the main view of lane k for a batched launch: its rows start at row r0 of the pass
    Bufs lane_main_view(const Lane & l, int r0) const;
    static Bufs rows_view(const Bufs & b, int r0); // b with its row buffers from row r0
    std::string wide_why() const; // why the RMAX-row weight phases cannot run here ("": they can)
    std::string deep_why() const; // why the deep pass (n_draft > MAXT - 1) cannot run here ("": it can)
    float * apart_hi = nullptr;   // the deep pass's attention partials of rows MAXT .. (view_hi)
    float2 * aml_hi = nullptr;
    void set_view_hi();
    // The bytes of the last upload of each view a launch uploads again (lanes_step's view_main / view_mtp, set_view_hi's
    // view_hi): set_view_once skips an upload of the bytes cBs holds already (a lane's MTP view and the first lane's main
    // view stay the same from launch to launch). The other writer of those views (slots_open) clears their cbs_ok;
    // rows_view copies the padding too, so equal views compare equal (bytes that differ only cost the upload).
    Bufs cbs_last[NVIEW];
    bool cbs_ok[NVIEW] = {};
    void set_view_once(int view, const Bufs & v);
    // one batched decode launch of lanes ks (>= 2, none live, every one past its prefill): returns each lane's tokens
    // (empty: its context is full). Rows: lane i verifies T_i <= Tcap tokens (lanes_T; its drafts beyond are dropped, as
    // att_cap_T drops them) and drafts up to Tcap - 1 (lanes_tcap) for the next launch.
    std::vector<std::vector<int>> lanes_step(const std::vector<int> & ks);
    // its draft gates for nl lanes. None where the pass has rows for every draft (two lanes of up to 3 drafts, three lanes) or
    // lanes_T deals them to the best ones (four lanes): a gate would only remove drafts. pol's stop / drop, with droplast on
    // draft top - 1, for four lanes in a MAXT-row pass and for two that may take the wide one (lwide)
    void lanes_gates(Launch & L, int nl, int top) const;
    // The rows T that a decode step verifies on a sequence: its last token and the drafts made for it, fewer near a
    // partition boundary. The step emits at most T tokens (every draft accepted), and T is known before the launch
    // (slots_fit reads it). solo_T: a step alone, of the sequence with control block c and `drafts` drafts (mtp: the last
    // launch's, which was asked for `made` of them at temperature temp; else lookup drafts). lane_T: in a batch, at position
    // n with nda drafts and at most tcap rows, lanes_tcap of the batch's nl lanes
    int solo_T(const Ctl & c, int drafts, bool mtp, int made, float temp) const;
    static int lane_T(int n, int nda, int tcap);
    int lanes_tcap(int nl) const;
    // the rows of every slot of the batch ks (0: its context is full). Which drafts are verified may depend on a draft's
    // confidence, the head's best probability given the drafts before it, never on one behind it: that one knows the draft's
    // token, and choosing by it would favour some tokens
    std::vector<int> lanes_T(const std::vector<int> & ks) const;
    // Policy::g7's gates (depths above 5)
    static void gates_deep(Launch & L);
    // the tokens of slot k's queued prompt that slot_prefill(k, budget) feeds (some are queued, budget > 0)
    size_t slot_chunk(int k, int budget) const;
    // refused (std::runtime_error, nothing changed) when one of these slots can emit more tokens in the step that comes next
    // than the C API caller's buffer takes (per); pslot (-1: none) gets a chunk of budget tokens first
    void slots_fit(const std::vector<int> & slots, int pslot, int budget, int per) const;
    // one solo decode step of the live sequence: appends the emitted tokens to out and returns the launch's rows. Its two
    // halves are the launch, which throws std::runtime_error only before anything of the sequence or the device changed,
    // and the wait with the host's bookkeeping
    int step_live(std::vector<int> & out);
    void step_start();
    int step_end(std::vector<int> & out);
    // What step_end reads of its launch. on: the own sequence's next cycle was launched ahead (mk_step_ahead) and its
    // step_end is still to come: hctl, seq and the counters describe the cycle before it until then, and no other device
    // work may be queued (capi.cpp's gpu_engine ends it first)
    struct Run {
        bool on = false;
        int T = 0, nd = 0; // rows verified, drafts asked for
#if MK_SPEC_LOG
        int n0 = 0, drafts[MAXD] = {};
#endif
    } run;
    void step_run_on(); // a step_start's cycle runs on by itself: the watchdog's event behind it, and the driver is told to go
    // f, the host's part of a decode step once its launch has run (or a store restore: side_restore, unpark's): the device
    // is ahead of the host until f is done, so what fails in it (host memory) leaves the sequences undefined as a failed
    // device call does and is reported as one (the C API then resets the sequence, a slot call fails its slots)
    template <class F> static void after_launch(F f, const char * what = "decode step") {
        try {
            f();
        } catch (const MKCudaError &) {
            throw;
        } catch (const std::exception & e) {
            throw MKCudaError(std::string(what) + " stopped part way: " + e.what() + " (the sequence needs a reset)");
        }
    }

    void reset();
};

// n as the server's console writes numbers (120,000); printf has no portable grouping flag
inline std::string grouped(long long n) {
    std::string s = std::to_string(n < 0 ? 0ull - (unsigned long long) n : (unsigned long long) n); // (LLONG_MIN too)
    for (int i = (int) s.size() - 3; i > 0; i -= 3) s.insert((size_t) i, 1, ',');
    return n < 0 ? "-" + s : s;
}

// token ids outside the vocabulary would index host arrays and embedding rows: refused before anything changes
inline void check_ids(const std::vector<int> & toks, size_t pos0) {
    for (size_t i = 0; i < toks.size(); i++)
        if (toks[i] < 0 || toks[i] >= VOCAB)
            throw std::runtime_error("token id " + std::to_string(toks[i]) + " at position " + std::to_string(pos0 + i) +
                                     " out of range (vocabulary " + std::to_string(VOCAB) + ")");
}
