// MKEngine::Impl: lanes, sequences of their own decoded together by batched launches, and the slot API over them.

#include "engine_impl.h"
#include "card_mem.h"

void MKEngine::Impl::lane_swap(Lane & l) {
    std::swap(ctx, l.ctx);
    std::swap(hb, l.hb);
    std::swap(seq, l.seq);
    std::swap(cix, l.cix);
    std::swap(hctl, l.hctl);
    std::swap(kv_top, l.kv_top);
    std::swap(nd_avail, l.nd_avail);
    std::swap(ndraft, l.ndraft);
    std::swap(last_acc, l.last_acc);
    std::swap(demoted, l.demoted);
    std::swap(dv_ids, l.dv_ids); // (each sequence's draft vocabulary: dv_point points cW at the live one's)
    std::swap(dv_in, l.dv_in);
    std::swap(dv_wait, l.dv_wait);
    std::swap(dv_fed, l.dv_fed);
    std::swap(dv_dev, l.dv_dev);
    std::swap(dv_nw, l.dv_nw);
    std::swap(dv_pin, l.dv_pin);
    std::swap(all_acc, l.all_acc);
    std::swap(stale_replay, l.stale_replay);
    std::swap(stale_pcnt, l.stale_pcnt);
    std::swap(live_void, l.live_void);
    std::swap(smp_temp, l.smp_temp);
    std::swap(smp_top_p, l.smp_top_p);
    std::swap(smp_min_p, l.smp_min_p);
    std::swap(smp_top_k, l.smp_top_k);
    std::swap(smp_seed, l.smp_seed);
    std::swap(pen_pres, l.pen_pres); // (the own sequence's penalties and their counts never reach a lane)
    std::swap(pen_freq, l.pen_freq);
    std::swap(pcnt_dirty, l.pcnt_dirty);
    std::swap(resp0, l.resp0);
    std::swap(lend_end, l.lend_end);
    std::swap(spans, l.spans);
    std::swap(rope_spans, l.rope_spans);
    std::swap(ctl_eg_host, l.ctl_eg_host);
    std::swap(ck, l.ck);
    std::swap(ck_plan, l.ck_plan);
    std::swap(rsides, l.rsides);
}

void MKEngine::Impl::dv_lane_reply(Lane & l, const int * toks, size_t n, const float2 * cand, int T) {
    struct In { // (lane l's lists and text in the Impl's members for the call, as lane_swap puts them, and back, a throw too)
        Impl * p;
        Lane & l;
        void swap() {
            std::swap(p->seq, l.seq);
            std::swap(p->spans, l.spans);
            std::swap(p->dv_ids, l.dv_ids);
            std::swap(p->dv_in, l.dv_in);
            std::swap(p->dv_wait, l.dv_wait);
            std::swap(p->dv_fed, l.dv_fed);
            std::swap(p->dv_dev, l.dv_dev);
            std::swap(p->dv_nw, l.dv_nw);
            std::swap(p->dv_pin, l.dv_pin);
        }
        ~In() { swap(); }
    } in{this, l};
    in.swap();
    dv_reply(toks, n, cand, T);
}

void MKEngine::Impl::set_cview(int v) {
    if (v == live_view) return;
    CK(mkl::set_cView(&v, sizeof(int)));
    live_view = v;
}

void MKEngine::Impl::lane_in(int k, bool view) {
    if (k < 0 || k >= (int) lanes.size()) throw std::runtime_error("no slot " + std::to_string(k));
    if (live != k) {
        lane_out_nothrow(); // (the slot the last call left live: a failure marks it dead, not slot k)
        hs_quiesce();
        lane_swap(lanes[k]);
        live = k;
        lane_quiet = true;
    }
    if (view) {
        lane_quiet = false; // (its caller may queue copies on the copy streams: a prefill's checkpoint saves)
        set_cview(view_full(k));
    }
}

void MKEngine::Impl::lane_out() {
    if (live >= 0) {
        if (!lane_quiet) hs_quiesce();
        lane_quiet = false;
        lane_swap(lanes[live]);
        live = -1;
    }
    set_cview(0); // (also after a failed copy left the device on a lane's view)
}

void MKEngine::Impl::lane_out_nothrow() noexcept {
    const int k = live;
    for (int i = 0;; i++) {
        std::string why = "unknown exception";
        try {
            lane_out();
            return;
        } catch (const std::exception & e) {
            why = e.what();
        } catch (...) {
        }
        lane_dead(k, why);
        if (i > 0) {
            fprintf(stderr, "[mk] the CUDA error repeats while a slot is put away (sticky): exiting with code 4\n");
            fflush(stdout);
            fflush(stderr);
            _exit(4);
        }
    }
}

void MKEngine::Impl::lane_dead(int k, const std::string & why) {
    if (k < 0 || k >= (int) lanes.size()) return;
    Lane & l = lanes[k];
    l.dead = true;
    l.dead_why = why;
    l.pend.clear();
    l.first = -1;
}

void MKEngine::Impl::sticky_check() noexcept {
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < 2; i++) {
        cudaGetLastError();
        e = cudaStreamQuery(0);
        if (e == cudaSuccess || e == cudaErrorNotReady) {
            cudaGetLastError();
            return;
        }
    }
    fprintf(stderr, "[mk] the CUDA error is sticky (every call fails: %s): exiting with code 4\n", cudaGetErrorString(e));
    fflush(stdout);
    fflush(stderr);
    _exit(4);
}

auto MKEngine::Impl::lane_ok(int k) -> Lane & {
    if (k < 0 || k >= (int) lanes.size()) throw std::runtime_error("no slot " + std::to_string(k));
    if (lanes[k].dead)
        throw std::runtime_error("slot " + std::to_string(k) + " failed (" + lanes[k].dead_why +
                                 "): begin a new prompt");
    return lanes[k];
}

void MKEngine::Impl::lane_fed(int k) const {
    // a step decodes from the sequence's last token, as step_live's test (the live lane's state is the Impl's members)
    const Lane & l = lanes[k];
    const bool on = live == k;
    const Ctl & c = on ? hctl : l.hctl;
    if (!l.pend.empty() || (on ? seq.size() : l.seq.size()) != (size_t) c.n + 1 || c.dn_c > c.n)
        throw std::runtime_error("slot " + std::to_string(k) + ": its prompt is not fully prefilled (slot_begin, then "
                                 "slot_prefill until it returns 0)");
}

void MKEngine::Impl::slots_ok(const std::vector<int> & slots) {
    std::vector<char> seen(lanes.size(), 0);
    for (int s : slots) {
        lane_ok(s);
        if (seen[s]) throw std::runtime_error("slot " + std::to_string(s) + " is listed twice");
        seen[s] = 1;
    }
}

void MKEngine::Impl::ck_slot_free(CkSlot & s) noexcept {
    if (s.ev) cudaEventDestroy(s.ev);
    if (s.mem && !s.dmem) mk_host_free(s.mem); // (release: a live lane leaves the engine's own slots here)
    if (s.ring) mk_host_free(s.ring);
}

void MKEngine::Impl::ck_slots_free(std::vector<CkSlot> & v) noexcept {
    for (CkSlot & s : v) ck_slot_free(s);
    v.clear();
}

void MKEngine::Impl::shares_free() noexcept {
    for (ShareCk & e : shares) ck_slot_free(e.s);
    shares.clear();
}

void MKEngine::Impl::slots_undo(size_t na, size_t ab) noexcept {
    lane_out_nothrow();
    cudaDeviceSynchronize();
    for (Lane & l : lanes) {
        ck_slots_free(l.ck);
        if (l.ctl_eg_host) mk_host_free(const_cast<Ctl *>(l.ctl_eg_host));
        if (l.dv_pin) mk_host_free(l.dv_pin);
    }
    lanes.clear();
    mkl::slots_unload();
    shares_free();
    for (size_t i = na; i < allocs.size(); i++) use_pool ? cudaFreeAsync(allocs[i], 0) : cudaFree(allocs[i]);
    allocs.resize(na);
    alloc_bytes = ab;
    // trimmed: what the lanes held, and what a failed allocation left reserved (several GB after a large one failed
    // part way, outside the VRAM), go back to the device: an open reusing that remainder at once can fail with out of
    // memory, which the context then keeps reporting.
    pool_trim();
    if (MAXD <= MAXT && hb.lmscr) { // (slots_open's; nothing reads it without slots)
        hb.lmscr = nullptr;
        mkl::set_cBs(&hb.lmscr, sizeof(hb.lmscr), offsetof(Bufs, lmscr));
    }
    cudaGetLastError();
}

auto MKEngine::Impl::ck_new_slots(int n) -> std::vector<CkSlot> {
    std::vector<CkSlot> v;
    const size_t nf = CK_NS + CK_NC + CK_NH;
    for (int i = 0; i < n; i++) {
        CkSlot s;
        if (mk_host_alloc(&s.mem, nf * 4, cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            fprintf(stderr, "[mk] warning: no pinned host memory for slot checkpoint %d: keeping %d\n", i + 1, i);
            break;
        }
        s.dstate = static_cast<float *>(s.mem);
        s.conv = s.dstate + CK_NS;
        s.hhist = s.conv + CK_NC;
        try {
            CK(cudaHostGetDevicePointer(reinterpret_cast<void **>(&s.hdev), s.hhist, 0));
            CK(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming));
        } catch (...) { // (the slots made so far go with it)
            v.push_back(s);
            ck_slots_free(v);
            throw;
        }
        if (ring_bytes_ck > 0 && mk_host_alloc(reinterpret_cast<void **>(&s.ring), ring_bytes_ck, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError(); // (as ck_alloc's: a checkpoint without its rings would not restore exactly, so it goes)
            fprintf(stderr, "[mk] warning: no pinned host memory for slot checkpoint %d's KV window rings: keeping %d\n", i + 1, i);
            cudaEventDestroy(s.ev);
            mk_host_free(s.mem);
            break;
        }
        v.push_back(s);
    }
    return v;
}

// ---- shared beginnings (ShareCk) ----

auto MKEngine::Impl::seq_ref(int k) const -> SeqRef {
    // (the live slot's state is in the Impl's members, the engine's own then in that slot's Lane)
    const Lane * const l = k == live ? nullptr : &lanes[k >= 0 ? k : live];
    const std::vector<int> & s = l ? l->seq : seq;
    int rows = 0;
    if (k >= 0) {
        const Lane & p = lanes[k];
        if (!p.dead && !p.prompt.empty()) rows = (int) std::min(s.size(), p.prompt.size() - 1);
    } else {
        const std::vector<Span> & sp = l ? l->spans : spans;
        rows = std::max(0, std::min((int) s.size(), (l ? l->lend_end : lend_end) - 1));
        if (!sp.empty()) rows = std::min(rows, sp[0].pos); // (a slot's prompt is text)
    }
    return {s, l ? l->ck : ck, l ? l->hb : hb, rows};
}

void MKEngine::Impl::lend_fed(int n0, int end, bool batched) {
    const bool clean = batched && n0 % 32 == 0 && (n0 == 0 || n0 < lend_end);
    lend_end = clean ? end : std::min(lend_end, n0 + 1);
}

int MKEngine::Impl::slot_resume(int k, const std::vector<int> & toks) const {
    const Lane & l = lanes[k];
    if (l.dead) return 0;
    const std::vector<int> & s = live == k ? seq : l.seq;
    size_t c = 0;
    while (c < s.size() && c < toks.size() && s[c] == toks[c]) c++;
    // MK_EXACT: the last prompt's last row and every row after it came from the megakernel (they depend on the draft
    // schedule): a prompt reaching them goes back into the last prompt, as slot_begin(slot, that prompt) first would
    if (exact && !l.prompt.empty() && c >= l.prompt.size()) c = l.prompt.size() - 1;
    if (c == s.size() && c < toks.size()) return (int) c;
    // back to a position <= c from which at least the prompt's last token is fed: a truncate (emitted tokens past
    // the committed position), else the newest checkpoint there, else from scratch
    const int target = (int) std::min(c, toks.size() - 1);
    if (target >= (live == k ? hctl : l.hctl).dn_c) return target;
    int best = 0;
    for (const CkSlot & q : live == k ? ck : l.ck)
        if (q.pos <= target) best = std::max(best, q.pos);
    return best;
}

auto MKEngine::Impl::share_pick(int k, const std::vector<int> & toks) const -> SharePick {
    SharePick r;
    if (shares.empty() || toks.empty()) return r;
    const int nl = (int) lanes.size(), end = (int) toks.size() - 1, kvn = seq_ref(k).hb.kvn; // (the last token is always fed)
    const auto same = [&](const std::vector<int> & v, int n) {
        return (int) (std::mismatch(v.begin(), v.begin() + n, toks.begin()).first - v.begin());
    };
    std::vector<int> m(nl + 1);
    for (int j = -1; j < nl; j++) {
        const SeqRef q = seq_ref(j);
        int n = same(q.seq, std::min(q.rows, end));
        if (q.hb.kvn < kvn) n = std::min(n, q.hb.kvn); // (rows from there on are in its rings only: kv_main_rows)
        if (q.hb.kvn > kvn) n = std::min(n, own_rows_from(kvn));
        m[j + 1] = n;
        if (j == k) r.own = n;
        if (n > r.most || (n == r.most && j == k)) r.most = n, r.src = j;
    }
    const auto take = [&](const CkSlot & s, int e) {
        if (ring_bytes_ck > 0 && !s.ring_ok) return;
        r.pos = s.pos;
        r.s = &s;
        r.e = e;
    };
    for (int j = -1; j < nl; j++)
        if (j != k)
            for (const CkSlot & s : seq_ref(j).ck)
                if (s.pos > r.pos && s.pos <= m[j + 1]) take(s, -1);
    for (int e = 0; e < (int) shares.size(); e++) {
        const ShareCk & E = shares[e];
        if (E.s.pos > r.pos && E.s.pos <= r.most && same(E.toks, E.s.pos) == E.s.pos) take(E.s, e);
    }
    return r;
}

void MKEngine::Impl::kv_copy(const Bufs & q, int a, int b) {
    b = std::min(b, hb.kvn); // (rows past the main buffers are read from the rings)
    if (a >= b) return;
    const auto copy = [&](void * to, const void * from, size_t row) {
        CK(cudaMemcpy2DAsync(static_cast<char *>(to) + a * row, hb.kvn * row, static_cast<const char *>(from) + a * row, q.kvn * row,
                             (b - a) * row, NKV, cudaMemcpyDeviceToDevice, 0));
    };
    for (int s = 0; s < kv_slots; s++)
        for (int w = 0; w < 2; w++) {
            copy(hb.kvp[w][s], q.kvp[w][s], (size_t) HD * hb.kvb[w][s] / 8);
            copy(hb.kvs[w][s], q.kvs[w][s], (HD / 32) * sizeof(__half));
        }
}

void MKEngine::Impl::share_take(const SharePick & p, const std::vector<int> & toks) {
    const CkSlot s = *p.s;
    std::vector<int> head(toks.begin(), toks.begin() + p.pos);
    try {
        ck_rs_slot = -1; // (what reset ends: nothing earlier still writes or reads the slot's state and rings)
        ck_wait_restore();
        ck_guard_state();
        stg_drain();
        ring_snap_guard();
        if (p.pos > p.own) kv_copy(seq_ref(p.src).hb, p.own, p.pos);
        for (CkSlot & o : ck)
            if (o.pos > p.own) o.pos = -1; // (of the slot's last sequence, past what the prompt shares with it)
        seq.swap(head);
        cix.clear();
        {
            // `s` belongs to another slot or the pool: left in this slot's list by an error, its block would have two owners
            struct Lent {
                Impl & I;
                const size_t n;
                ~Lent() {
                    I.ck.erase(I.ck.begin() + (std::ptrdiff_t) n, I.ck.end());
                    I.ck_rs_slot = -1;
                }
            } lent{*this, ck.size()};
            ck.push_back(s);
            ck_restore((int) lent.n);
            ck_issue_restore(); // (its copies read `s`; the next prefill waits for their events)
        }
        kv_top = p.pos;
        dv_rebuild(p.pos, spans);
    } catch (const std::exception & e) { // (any error, not only CUDA's as in lanes_call: the slot's rows and its tokens may disagree)
        lane_dead(live, e.what());
        throw;
    }
    if (p.e >= 0) shares[p.e].used = ++share_clock;
    if (memlog) fprintf(stderr, "[mk-mem] slot %d starts at %d: rows from %d on copied from sequence %d\n", live, p.pos, p.own, p.src);
}

void MKEngine::Impl::share_plan(int k, int from, int len, int most) {
    Lane & l = lanes[k];
    l.save[0] = l.save[1] = 0;
    if (shares.empty()) return;
    const int end = ((int) l.prompt.size() - 1) / 32 * 32; // (the slot's own checkpoint of this prompt)
    const int at[2] = {std::max(0, std::min(len, end)) / 32 * 32, most / 32 * 32};
    int last = from;
    for (int i : {at[1] < at[0] ? 1 : 0, at[1] < at[0] ? 0 : 1}) {
        const int P = at[i];
        if (P - last < SHARE_MIN || P >= end) continue;
        last = P;
        const auto held = [&](const ShareCk & e) { return e.s.pos == P && std::equal(e.toks.begin(), e.toks.end(), l.prompt.begin()); };
        if (std::none_of(shares.begin(), shares.end(), held)) l.save[i] = P;
    }
}

int MKEngine::Impl::share_place(const std::vector<int> & lent) const {
    int keep = -1, best = -1;
    const auto out = [&](int e) { return std::find(lent.begin(), lent.end(), e) != lent.end(); };
    for (int e = 0; e < (int) shares.size(); e++) {
        if (out(e)) continue;
        if (shares[e].s.pos < 0) return e;
        if (shares[e].named && (keep < 0 || shares[e].used > shares[keep].used)) keep = e;
    }
    for (int e = 0; e < (int) shares.size(); e++)
        if (!out(e) && e != keep && (best < 0 || shares[e].used < shares[best].used)) best = e;
    return best >= 0 ? best : keep;
}

MKEngine::Impl::ShareLend::ShareLend(Impl & i, const std::vector<int> & prompt, const int (&save)[2], int a, int b) : I(i) {
    for (int k = 0; k < 2; k++) {
        const int P = save[k];
        if (P <= a || P > b || I.ck_find(P) >= 0) continue; // (the slot's own checkpoint there serves the others too)
        const int e = I.share_place(ent);
        if (e < 0) break;
        ShareCk & E = I.shares[e];
        E.s.pos = -1;
        E.toks.assign(prompt.begin(), prompt.begin() + P);
        E.named = k == 0;
        at.push_back(P);
        ent.push_back(e);
    }
    if (at.empty()) return;
    I.pin_req = at;
    I.pin_stamp = ++I.pin_clock;
    I.ck.reserve(I.ck.size() + at.size());
    for (int e : ent) I.ck.push_back(I.shares[e].s); // (from here on nothing throws: ~ShareLend takes them out again)
}

MKEngine::Impl::ShareLend::~ShareLend() {
    for (size_t i = at.size(); i-- > 0;) {
        // the place with the checkpoint, or a free one when the call did not save it (cancelled, failed). A place is only
        // its host memory and event, so the slot may keep another than it had
        const int f = I.ck_find(at[i]);
        int k = f;
        for (int j = 0; j < (int) I.ck.size() && k < 0; j++)
            if (I.ck[j].pos < 0) k = j;
        if (k >= 0) std::swap(I.ck[k], I.ck.back());
        ShareCk & E = I.shares[ent[i]];
        E.s = I.ck.back();
        I.ck.pop_back();
        E.s.pos = f >= 0 ? at[i] : -1;
        E.s.pin = false;
        E.s.ctl = Ctl{};
        E.s.ctl.n = E.s.ctl.dn_c = E.s.ctl.mtp_valid = at[i];
        E.used = ++I.share_clock;
    }
}

size_t MKEngine::Impl::lane_kv_bytes(int lctx) const { // (+ dalloc's 16 B per buffer: kc, vc, ksc, vsc, 2 per ring)
    const size_t srows = (size_t) NKV * (kv_ringed ? kv_main_rows(kv_rows(lctx), hb.kvwin) : kv_rows(lctx));
    size_t b = 4 * 16;
    for (int w = 0; w < 2; w++)
        for (int sl = 0; sl < kv_slots; sl++) {
            b += srows * ((size_t) HD * hb.kvb[w][sl] / 8 + (HD / 32) * sizeof(__half));
            if (hb.kvrp[w][sl]) b += (size_t) NKV * hb.kvrc * (HD + (HD / 32) * sizeof(__half)) + 2 * 16;
        }
    return b;
}

size_t MKEngine::Impl::lane_bytes(int lctx) const { // (slots_open's device buffers of a lane, + 16 B each)
    return lane_kv_bytes(lctx) + sizeof(float) * ((size_t) 48 * CONV_RING * QKV + (size_t) 48 * KV_RING * KVGB +
           (size_t) 48 * NVH * 128 * 128 + (size_t) NKV * MAX_CH * AR * 256 + (size_t) NKV * MAX_CH * AR * 2 +
           (size_t) H_RING * D + D) + sizeof(float2) * (size_t) MAXD * (2 * TOPK_MAX + 1) + lane_ctl_bytes() + 10 * 16;
}

size_t MKEngine::Impl::slot_reserve(bool nvml) {
    return (size_t) mkenv::env_ll("MK_SLOT_RESERVE_MIB", mkmem::slot_reserve_mib(nvml, mkmem::with_desktop()), 0, 1 << 24) << 20; // (2^24 MiB: past any device)
}

int MKEngine::Impl::slots_open(int n, int lctx) {
    if (!lanes.empty()) throw std::runtime_error("slots are open already");
    if (sw_on) throw std::runtime_error("slots: a side request is running"); // (side_begin refuses open slots likewise)
    if (n < 1 || n > NSEQ) throw std::runtime_error("slots: 1 .. " + std::to_string(NSEQ));
    if (MK_DEV) throw std::runtime_error("parallel slots: not in a developer build (MK_DEV=1)");
    // (2+ lanes run batched passes of MAXT rows, two lanes always: embed_prologue skips the rows past a smaller grid)
    if (n >= 2 && nsm < mk_min_grid(MAXT))
        throw std::runtime_error("parallel slots: " + std::to_string(n) + " slots need a GPU with at least " +
                                 std::to_string(mk_min_grid(MAXT)) + " SMs (batched passes of " + std::to_string(MAXT) +
                                 " rows); this one has " + std::to_string(nsm) + " (1 slot runs)");
    // a slot's positions: at most the model's context length, also for "the most that fit"; checked before anything is
    // allocated (100,000,000 positions would otherwise build a 26 GB host RoPE table first)
    const int lmax = ctx_limit();
    if (lctx > lmax)
        throw std::runtime_error("parallel slots: " + std::to_string(lctx) + " positions per slot exceed the model's context length (" +
                                 std::to_string(lmax) + ", qwen35.context_length)");
    lane_out();
    // (any MK_KV / MK_KV_WIN preset: every lane gets the engine's per-slot formats and window rings of its own; every
    // device path reads them through the lane's views, the host's per-sequence ring state is in the Lane)
    if (!hb.kvq8) throw std::runtime_error("parallel slots need the q8 KV cache (--kv q8; MK_KV / MK_KV_WIN presets are fine)");
#if MK_KV_EMU
    for (int w = 0; w < 2; w++)
        for (int sl = 0; sl < N_ATT_SLOTS; sl++)
            if (hb.kvemu[w][sl]) throw std::runtime_error("parallel slots: no MK_KV_EMU_SPEC (emulated formats)");
#endif
    for (int L = 0; L < NL; L++)
        if (!hw.L[L].attn && !(hw.L[L].qkv.fm && hw.L[L].gate.fm))
            throw std::runtime_error("parallel slots: this model's delta-net projections are not all in the wv layout (types the batched launch does not serve)");
    if (!spans.empty()) throw std::runtime_error("parallel slots: the engine's own sequence holds images (reset it first)");
    // a failure from here on: slots_undo frees what this call allocated, lanes stay empty (a call while slots are
    // open throws above, before any change, so lanes it did not build are never undone)
    struct Undo {
        Impl * p;
        size_t na, ab;
        bool done;
        ~Undo() {
            if (!done) p->slots_undo(na, ab);
        }
    } undo{this, allocs.size(), alloc_bytes, false};
    par_wide = false;
#if MK_PAR_WIDE
    {
        // the RMAX-row pass (wv.cuh "batched passes wider than MAXT rows") runs every main matrix but ffn_gate / ffn_up in
        // the wv layout, and one item per warp in every weight phase
        std::string why = wide_why();
        if (const auto r = mkenv::opt_int("MK_PAR_RMAX"); r && *r <= MAXT) why = "MK_PAR_RMAX";
        par_wide = why.empty();
        if (mk_verbose())
            fprintf(stderr, "[mk] parallel slots: batched passes of %s\n", par_wide ? (std::to_string(RMAX) + " rows").c_str()
                                                                               : (std::to_string(MAXT) + " rows (" + why + ")").c_str());
    }
#endif
    wait_all("the work before the slots open", wd_long());
    if (n > 1) CK(mkl::slots_load(stack_res)); // (before the free memory is counted; one slot runs on the other kernel)
    if (n > 1 && hb.mtp_win > 0) fprintf(stderr, "[mk] parallel slots draft over the whole MTP cache: MK_MTP_WIN is for the engine's own sequence\n");
    // lm_head<16, true>'s logit lines: the passes of more than MAXT rows (two slots' too: the policy can change later)
    const bool scr = par_wide && !hb.lmscr && n >= 2;
    // without such passes, with the output layer's sketch: room for a batched pass's bounds (skb_open)
    const bool skb = !scr && !hb.lmscr && n >= 2 && sk_mem;
    // the slots' device bytes at c positions each: the lanes, those lines, + the RoPE rows and the draft head's record when the
    // engine's own do not serve them
    auto slots_need = [&](int c) {
        const size_t rope = rope_win.on || kv_rows(c) > hb.ctx ? (size_t) kv_rows(c) * 32 * sizeof(float2) + 16 : 0;
        const size_t rec = n > 1 ? (size_t) n * (da_rec_n(kv_rows(c)) * sizeof(float) + MA_TILES * sizeof(short) + MA_PICK * sizeof(int) + 3 * 16)
                           : kv_rows(c) > hb.ctx ? da_rec_n(kv_rows(c)) * sizeof(float) + 16 : 0;
        const size_t lm = scr ? lmscr_n() : skb ? LMSCR_SK : 0;
        return (size_t) n * lane_bytes(c) + rope + rec + (lm ? lm * sizeof(float) + 16 : 0);
    };
    // the device's free memory (card_mem.h) + what the allocation pool holds unused
    bool nvml = false;
    auto free_mem = [&] {
        size_t free_b = 0, total_b = 0;
        CK(mkmem::device_free(free_b, total_b, nvml));
        if (use_pool) {
            cudaMemPool_t pool;
            unsigned long long res = 0, used = 0;
            if (cudaDeviceGetMemPool(&pool, cuda_dev) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess && res > used)
                free_b += res - used;
            cudaGetLastError();
        }
        return free_b;
    };
    // The output layer's sketch stays beside the slots (their launches read it too), also when their size is the most that fits. It goes only
    // for a size given by hand that has no room beside it and has some without
    if (head_auto && sk_mem && lctx > 0) {
        const size_t free_b = free_mem(), need = slots_need(lctx) + slot_reserve(nvml);
        if (need > free_b && need <= free_b + SK_MAIN_B) {
            sk_main_drop();
            fprintf(stderr, "[mk] parallel slots: they take the memory of the output layer's sketch (MK_HEAD_SK=1 keeps it)\n");
        }
    }
    const size_t free_b = free_mem(), reserve = slot_reserve(nvml); // (one reading for the size and the check: a second one could refuse the size)
    if (mk_verbose())
        fprintf(stderr, "[mk] parallel slots: %zu MiB of device memory are free by %s, %zu MiB of them stay free (MK_SLOT_RESERVE_MIB)\n", free_b >> 20,
                nvml ? "the smaller of CUDA's and NVML's number" : "CUDA's number (NVML does not answer)", reserve >> 20);
    if (lctx <= 0) {
        const size_t avail = free_b > reserve ? free_b - reserve : 0;
        int lo = 0, hi = lmax;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (slots_need(mid) <= avail) lo = mid;
            else hi = mid - 1;
        }
        lctx = lo / ATT_BUCKET * ATT_BUCKET;
        if (lctx < 2 * ATT_BUCKET) throw std::runtime_error("parallel slots: not enough free device memory");
    }
    // the slots' device memory and the reserve against the free memory, before any of it is allocated: past it a driver with the
    // CUDA sysmem fallback (Windows and WSL2, on by default) does not fail but puts the rest in system memory, charged to
    // Windows commit, and the KV cache is then read over PCIe.
    // MK_SLOT_SPILL=1: no check (the driver decides).
    if (mkenv::env_int("MK_SLOT_SPILL", 0) == 0) {
        const size_t need = slots_need(lctx);
        if (need + reserve > free_b) {
            char msg[512];
            snprintf(msg, sizeof msg,
                     "parallel slots: %d x %d positions need %.2f GB of device memory and %.2f GB kept free beside them "
                     "(MK_SLOT_RESERVE_MIB), %.2f GB is free (fewer or shorter slots, or 0 positions: the most that fit; "
                     "MK_SLOT_SPILL=1 lets a driver's system-memory fallback take the rest)",
                     n, lctx, need / 1e9, reserve / 1e9, free_b / 1e9);
            throw std::runtime_error(msg);
        }
    }
    if (scr || (skb && sk_mem)) { // (before the lanes copy hb; sk_mem: the table may have made room for the slots)
        hb.lmscr = dalloc<float>(scr ? lmscr_n() : LMSCR_SK);
        CK(mkl::set_cBs(&hb.lmscr, sizeof(hb.lmscr), offsetof(Bufs, lmscr)));
    }
    // RoPE rows for the lanes (plain positions; the engine's own table when it is whole and long enough)
    float2 * rope = const_cast<float2 *>(hb.rope);
    if (rope_win.on || kv_rows(lctx) > hb.ctx) {
        const std::vector<float2> rt = rope_table(kv_rows(lctx));
        rope = dalloc<float2>(rt.size(), false);
        CK(cudaMemcpy(rope, rt.data(), rt.size() * sizeof(float2), cudaMemcpyHostToDevice));
    }
    const int nck = std::max(1, std::min(64, mkenv::env_int("MK_SLOT_CK", 2))); // (1-64, as MK_CK_SLOTS)
    lanes.resize(n);
    for (int k = 0; k < n; k++) {
        Lane & l = lanes[k];
        l.ctx = lctx;
        l.hb = hb;
        Bufs & b = l.hb;
        if (n > 1) b.mtp_win = 0; // (a window starts at its pass's first row, and the slots' rows share a pass)
        b.ctx = kv_rows(lctx);
        b.kvn = kv_ringed ? kv_main_rows(b.ctx, hb.kvwin) : b.ctx;
        // the KV cache in the engine's layout (the constructor's): per slot and side its MK_KV bits (kvb, kvr / kvrv rotation
        // as hb's), slots packed in order (all-q8: [slot][kv head][ctx][HD]), fp16 scales [slot][kv head][ctx][HD / 32];
        // a q8 window ring of its own for every side the engine keeps one for (MK_KV_WIN, kvwin / kvrc as hb's)
        const size_t srows = (size_t) NKV * b.kvn;
        size_t vbytes[2] = {0, 0};
        for (int w = 0; w < 2; w++)
            for (int sl = 0; sl < kv_slots; sl++) vbytes[w] += srows * HD * hb.kvb[w][sl] / 8;
        b.kc = dalloc<int8_t>(vbytes[0]);
        b.vc = dalloc<int8_t>(vbytes[1]);
        b.ksc = dalloc<__half>((size_t) kv_slots * srows * (HD / 32));
        b.vsc = dalloc<__half>((size_t) kv_slots * srows * (HD / 32));
        size_t off[2] = {0, 0};
        for (int sl = 0; sl < N_ATT_SLOTS; sl++)
            for (int w = 0; w < 2; w++) {
                b.kvrp[w][sl] = nullptr;
                b.kvrs[w][sl] = nullptr;
                if (sl >= kv_slots) {
                    b.kvp[w][sl] = nullptr;
                    b.kvs[w][sl] = nullptr;
                    continue;
                }
                b.kvp[w][sl] = static_cast<int8_t *>(w ? b.vc : b.kc) + off[w];
                b.kvs[w][sl] = (w ? b.vsc : b.ksc) + (size_t) sl * srows * (HD / 32);
                off[w] += srows * HD * hb.kvb[w][sl] / 8;
                if (hb.kvrp[w][sl]) {
                    b.kvrp[w][sl] = dalloc<int8_t>((size_t) NKV * hb.kvrc * HD);
                    b.kvrs[w][sl] = dalloc<__half>((size_t) NKV * hb.kvrc * (HD / 32));
                }
            }
        for (int sl = 0; sl < N_ATT_SLOTS; sl++) { // (ck_alloc's ring sides, offsets and order: the lane's rings)
            l.rsides[sl].clear();
            for (const RingSide & r : rsides[sl])
                for (int w = 0; w < 2; w++)
                    if (r.q == hb.kvrp[w][sl]) l.rsides[sl].push_back({b.kvrp[w][sl], b.kvrs[w][sl], r.off});
        }
        b.conv = dalloc<float>((size_t) 48 * CONV_RING * QKV);
        b.kvgb = dalloc<float>((size_t) 48 * KV_RING * KVGB);
        b.dstate = dalloc<float>((size_t) 48 * NVH * 128 * 128);
        b.apart = dalloc<float>((size_t) NKV * MAX_CH * AR * 256);
        b.aml = dalloc<float2>((size_t) NKV * MAX_CH * AR);
        b.h_hist = dalloc<float>((size_t) H_RING * D);
        b.hm = dalloc<float>(D);
        b.dlog = dalloc<float2>((size_t) MAXD * (TOPK_MAX + 1));
        b.dq = dalloc<float2>((size_t) MAXD * TOPK_MAX);
        {
            // the Ctl, then from LANE_DV_OFF on the slot's draft vocabulary (its row count, then its ids): the base list
            // (the engine's own list's first dv_base rows), then its own conversation's tokens (dv_add on its lists)
            char * const cb = dalloc<char>(lane_ctl_bytes());
            b.ctl = reinterpret_cast<Ctl *>(cb);
            if (!dv_in.empty()) {
                l.dv_nw = reinterpret_cast<int *>(cb + LANE_DV_OFF);
                l.dv_dev = l.dv_nw + 1;
                l.dv_ids.assign(dv_ids.begin(), dv_ids.begin() + dv_base);
                l.dv_in.assign(VOCAB, 0);
                for (int t : l.dv_ids) l.dv_in[t] = 1;
                CK(cudaMemcpy(l.dv_dev, dv_dev, (size_t) dv_base * sizeof(int), cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(l.dv_nw, &dv_base, sizeof(int), cudaMemcpyHostToDevice));
                if (mk_host_alloc(reinterpret_cast<void **>(&l.dv_pin), ((size_t) dv_base + DV_EXTRA + 1) * sizeof(int),
                                  cudaHostAllocDefault) != cudaSuccess) {
                    cudaGetLastError();
                    l.dv_pin = nullptr; // (synchronous copies, as the engine's own list without pinned staging)
                }
            }
        }
        b.pcnt = nullptr;
        b.logits = nullptr;
        b.rope = rope;
        // the draft head's record over the slot's positions, its scores and its list: a batched launch makes and reads them for every
        // lane at once (a slot alone: the engine's own, unless its context is longer than their record)
        if (n > 1 || kv_rows(lctx) > hb.ctx) b.da_rec = dalloc<float>(da_rec_n(kv_rows(lctx)));
        if (n > 1) {
            b.da_sc = dalloc<unsigned short>(MA_TILES);
            b.da_ls = dalloc<int>(MA_PICK);
        }
        {
            Ctl * ce = nullptr;
            CK(mk_host_alloc(reinterpret_cast<void **>(&ce), sizeof(Ctl), cudaHostAllocMapped));
            memset(ce, 0, sizeof(Ctl));
            l.ctl_eg_host = ce;
            CK(cudaHostGetDevicePointer(reinterpret_cast<void **>(&b.ctl_eg), ce, 0));
        }
        l.ck = ck_new_slots(nck);
        l.ck.reserve(l.ck.size() + 2); // (ShareLend's)
        cbs_ok[view_main(k)] = cbs_ok[view_mtp(k)] = false; // (written here, not by set_view_once)
        CK(mkl::set_cBs(&b, sizeof(Bufs), view_full(k) * sizeof(Bufs)));
        CK(mkl::set_cBs(&b, sizeof(Bufs), view_main(k) * sizeof(Bufs)));
        {
            const Bufs vm = lane_main_view(l, k); // (batched MTP: lane k's rows at row k)
            CK(mkl::set_cBs(&vm, sizeof(Bufs), view_mtp(k) * sizeof(Bufs)));
        }
        lane_in(k);
        ck_make_plan();
        reset();
        seq.clear();
        cix.clear();
        lane_out();
#if MK_TEST_SLOTS_FAIL
        if (const auto f = mkenv::opt_int("MK_TEST_SLOTS_FAIL_AT"); f && *f == k) {
            fprintf(stderr, "[mk] MK_TEST_SLOTS_FAIL: slots_open fails after lane %d\n", k);
            throw MKCudaError("MK_TEST_SLOTS_FAIL: slots_open failed after lane " + std::to_string(k));
        }
#endif
    }
    set_tune(pol); // (the draft head's list: its score table may end before a slot's context)
    if (const int ns = std::max(0, std::min(16, mkenv::env_int("MK_SLOT_SHARE", 2))); exact && ns > 0) {
        shares.reserve((size_t) ns);
        for (const CkSlot & s : ck_new_slots(ns)) {
            shares.emplace_back();
            shares.back().s = s;
        }
    }
    undo.done = true;
    int ck_rings = 0;
    for (const CkSlot & c : lanes[0].ck) ck_rings += c.ring != nullptr;
    fprintf(stderr, "[mk] KV cache %s, %.2f GB for each of %d parallel slots of %s positions (%.2f GB with its state",
            kv_label().c_str(), lane_kv_bytes(lctx) / 1e9, n, grouped(lctx).c_str(), lane_bytes(lctx) / 1e9);
    if (mk_verbose()) {
        fprintf(stderr, "; %zu checkpoints each, %zu shared", lanes[0].ck.size(), shares.size());
        if (ring_bytes_ck > 0) fprintf(stderr, ", %d with the window rings, %.1f MiB pinned host each", ck_rings, ring_bytes_ck / 1048576.0);
    }
    fprintf(stderr, ")\n");
    return lctx;
}

#if MK_PAR_WIDE
std::string MKEngine::Impl::wide_why() const {
    std::string why;
    for (int L = 0; L < NL && why.empty(); L++) {
        const LayerW & W = hw.L[L];
        if (W.attn && !(W.q.fm && W.k.fm && W.v.fm && W.o.fm)) why = "an attention q / k / v / out matrix of a type outside the wv layout";
        if (!W.attn && !W.sout.fm) why = "a delta-net ssm_out matrix of a type outside the wv layout";
        if (!W.fd.fm) why = "an ffn_down matrix outside the wv layout";
    }
    const int G = nsm / WV_S;
    if (why.empty() && ((D / 16 + G - 1) / std::max(G, 1) > NW || (FF / 16 / WV_S + G - 1) / std::max(G, 1) > NW ||
                        (QKV / 16 + VD / 16 + nsm - 1) / nsm > NW || QG / 16 + 4 * (KVD / 16) > nsm * NW))
        why = "a GPU with fewer SMs than one item per warp needs";
    return why;
}
#endif

#if MK_MAXD > 8
std::string MKEngine::Impl::deep_why() const {
    if (!hb.kvq8) return "the q8 KV cache (--kv q8)";
    for (int w = 0; w < 2; w++)
        for (int sl = 0; sl < std::min(kv_slots, N_ATT_SLOTS - 1); sl++)
            if (hb.kvb[w][sl] != 8) return "8-bit K / V in every attention layer (no low-bit MK_KV preset)";
    if (hb.kvwin > 0) return "no MK_KV_WIN rings";
    for (int L = 0; L < NL; L++)
        if (!hw.L[L].attn && !(hw.L[L].qkv.fm && hw.L[L].gate.fm)) return "delta-net projections in the wv layout";
    if (nsm < mk_min_grid(MAXT)) return "a GPU with at least " + std::to_string(mk_min_grid(MAXT)) + " SMs";
    const std::string why = wide_why();
    return why.empty() ? why : "the RMAX-row weight phases: " + why;
}

void MKEngine::Impl::set_view_hi() {
    Bufs v = rows_view(hb, MAXT);
    v.apart = apart_hi;
    v.aml = aml_hi;
    set_view_once(view_hi(), v);
}
#endif

void MKEngine::Impl::set_view_once(int view, const Bufs & v) {
    if (cbs_ok[view] && memcmp(&cbs_last[view], &v, sizeof(Bufs)) == 0) return; // (cBs[view] holds these bytes)
    cbs_ok[view] = false;
    CK(view == view_hi() ? mkl::set_cBs_async(&v, sizeof(Bufs), view * sizeof(Bufs), cudaMemcpyHostToDevice, 0)
                         : mkl::set_slot_view_async(&v, sizeof(Bufs), view * sizeof(Bufs), 0));
    memcpy(&cbs_last[view], &v, sizeof(Bufs));
    cbs_ok[view] = true;
}

Bufs MKEngine::Impl::lane_main_view(const Lane & l, int r0) const { return rows_view(l.hb, r0); }

Bufs MKEngine::Impl::rows_view(const Bufs & b, int r0) {
    Bufs v;
    memcpy(&v, &b, sizeof(Bufs)); // (its padding bytes too: set_view_once compares the bytes)
    v.x += (size_t) r0 * D;
    v.xm += (size_t) r0 * D;
    auto qoff = [&](QBuf & q) {
        q.xa += (size_t) r0 * q.U * 16;
        q.xb += (size_t) r0 * q.U * 16;
        q.meta += (size_t) r0 * q.U;
        q.ssq += (size_t) r0 * q.U;
    };
    qoff(v.qn);
    qoff(v.qo);
    qoff(v.qa);
    qoff(v.qe);
    v.z += (size_t) r0 * VD;
    v.ab += (size_t) r0 * 2 * NVH;
    v.qbuf += (size_t) r0 * QG;
    v.kbuf += (size_t) r0 * KVD;
    v.vbuf += (size_t) r0 * KVD;
    v.cand += (size_t) r0 * TOPK_MAX;
    return v;
}

void MKEngine::Impl::lanes_gates(Launch & L, int nl, int top) const {
    const bool deep = nl == 2 && top >= MAXT / 2; // (lwide)
    const bool on = deep || (nl > 3 && !par_wide);
    for (int k = 0; k < MAXD - 1; k++) {
        L.gate_drop[k] = on ? pol.gate_drop[k] : 0.f;
        L.gate_stop[k] = on ? pol.gate_stop[k] : 0.f;
    }
    if (deep && pol.g7 && top > 5) gates_deep(L);
    else if (on && top >= 1) L.gate_drop[top - 1] = std::max(L.gate_drop[top - 1], pol.drop_last);
}

void MKEngine::Impl::gates_deep(Launch & L) {
    for (int k = 1; k <= 3; k++) L.gate_stop[k] = 0.25f;
    L.gate_stop[4] = L.gate_stop[5] = 0.3f;
    L.gate_drop[4] = 0.3f;
}

int MKEngine::Impl::lanes_tcap(int nl) const {
    // rows per lane: the lanes' slots (lane_slot: T <= 5, or 8 rows) share RMAX rows (par_wide) or MAXT. Two lanes: both in
    // one MAXT-row pass (3 drafts each), or deeper drafts in the wide one (lwide). More than the pass holds: lanes_T deals
    const int rmax = par_wide ? RMAX : MAXT;
    if (nl == 2) return par_wide && pol.lwide ? MAXT : MAXT / 2;
    return rmax / nl >= MAXT ? MAXT : par_wide ? 5 : std::min(5, rmax / nl);
}

std::vector<int> MKEngine::Impl::lanes_T(const std::vector<int> & ks) const {
    const int nl = (int) ks.size(), tcap = lanes_tcap(nl);
    std::vector<int> T(nl, 0);
    std::vector<const Ctl *> c(nl);
    const auto at = [&](int i, int cap) { return lane_T(c[i]->n, ks[i] == live ? nd_avail : lanes[ks[i]].nd_avail, cap); };
    const auto chance = [&](int i, int k) { // that slot i's first k drafts are all accepted, as its draft head sees it
        float p = 1.f;
        for (int j = 0; j < k; j++) p *= c[i]->dconf[j];
        return p;
    };
    int rows = 0;
    float gain = 0.f; // the tokens that drafts behind the third bring (about 3 p^2, p the first three's chance)
    for (int i = 0; i < nl; i++) {
        const Lane & l = lanes[ks[i]];
        const bool on = live == ks[i];
        c[i] = on ? &hctl : &l.hctl;
        if (c[i]->n + MAXD + 2 >= (on ? ctx : l.ctx)) continue; // (context full: no tokens; step_live's test, for the one lane left)
        T[i] = at(i, tcap);
        rows += lane_slot(T[i]);
        if (T[i] > MAXT / 2) gain += 3.f * chance(i, 3) * chance(i, 3);
    }
    if (nl == 2 && gain < Policy::LWIDE_MIN)
        for (int i = 0; i < nl; i++)
            if (T[i] > MAXT / 2) T[i] = at(i, MAXT / 2);
    if (nl > 2)
        for (const int most = par_wide ? RMAX : MAXT; rows > most; rows--) { // (slots of up to 5 rows: the least likely draft goes)
            int d = -1;
            float p = 0.f;
            for (int i = 0; i < nl; i++)
                if (T[i] > 1) {
                    const float q = chance(i, T[i] - 1);
                    if (d < 0 || q < p || (q == p && T[i] > T[d])) d = i, p = q;
                }
            T[d]--;
        }
    return T;
}

int MKEngine::Impl::lane_T(int n, int nda, int tcap) {
    const int T = att_cap_T(n, std::min(tcap, 1 + nda));
    return T > 5 && att_cap_T(n, MAXT) < MAXT ? 5 : T; // (an 8-row slot lies in one attention partition, as solo_T's)
}

std::vector<std::vector<int>> MKEngine::Impl::lanes_step(const std::vector<int> & ks) {
    lane_out_nothrow(); // (the slot the last call left live: a failure marks it dead)
    const int nl = (int) ks.size();
    std::vector<std::vector<int>> out(nl);
    const int tcap = lanes_tcap(nl);
    const std::vector<int> Ti = lanes_T(ks);
    Launch L{};
    L.mode = MODE_DECODE;
    L.nl = 0;
    int rows = 0, top = 0;
    std::vector<int> li(nl, -1), nd(nl, 0);
    for (int i = 0; i < nl; i++) {
        Lane & l = lanes[ks[i]];
        const Ctl & c = l.hctl;
        const int T = Ti[i];
        if (T == 0) continue; // (context full)
        int d = std::min(depth_top(c.n), tcap - 1);
        if (pol.depth == 0) d = (!l.all_acc && d > 3) ? d - 1 : d;
        else if (pol.depth == 2) d = std::min(d, std::max(std::min(pol.dmin, d), 1 + l.last_acc));
        Launch::Lane & q = L.ln[L.nl];
        q.lane = ks[i];
        q.T = T;
        q.r0 = rows;
        q.nd = d;
        q.top_k = l.smp_top_k;
        q.spec_smp = l.smp_temp > 0.f && pol.h1;
        q.temp = l.smp_temp;
        q.top_p = l.smp_top_p;
        q.min_p = l.smp_min_p;
        q.seed = l.smp_seed;
        li[i] = L.nl++;
        nd[i] = d;
        rows += lane_slot(T);
        top = std::max(top, d);
    }
    if (L.nl == 0) return out;
    if (L.nl == 1) { // (the others are full: a solo step)
        int k = -1;
        for (int i = 0; i < nl; i++)
            if (li[i] >= 0) k = i;
        lane_in(ks[k]);
        std::vector<int> o;
        const int T = step_live(o);
        MKStats & st = lanes[ks[k]].stats;
        st.cycles++;
        st.drafted += T - 1;
        st.accepted += hctl.n_acc;
        out[k] = std::move(o);
        lane_out();
        return out;
    }
    L.T = rows <= 5 ? rows : rows <= MAXT ? MAXT : RMAX;
    L.mtpb = !MK_KV_EMU; // (such a build has no batched MTP pass, mtp_batch)
    // (without mtpb the lanes' MTP passes run one after the other through the solo draft head, which reads cW's list: its
    // first dv_base rows, the base list every slot's list starts with; the next solo launch's dv_point restores it)
    if (!L.mtpb && !dv_in.empty() && hw.head_d.N != dv_base) {
        hw.head_d.N = dv_base;
        CK(mkl::set_cW(&hw.head_d.N, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N)));
    }
    L.ndraft = top;
    lanes_gates(L, nl, top);
    L.gate_chain = pol.gate_chain;
    // (lanes_T's rule for the next launch, on the device once three drafts are made: those behind them would be made for nothing)
    L.wide_min = nl == 2 && top >= MAXT / 2 && L.gate_chain == 1 ? Policy::LWIDE_MIN : 0.f;
    L.spec_smp = 0;
    for (int i = 0; i < L.nl; i++) L.spec_smp |= L.ln[i].spec_smp;
    L.blk = L.spec_smp && pol.blk && L.nl >= pol.lblk;
    if (L.gate_chain == 2 && L.spec_smp)
        for (int k = 0; k < MAXD - 1; k++) L.gate_drop[k] = 0.f;
    for (int i = 0; i < nl; i++) {
        if (li[i] < 0) continue;
        Lane & l = lanes[ks[i]];
        l.kv_top = std::max(l.kv_top, l.hctl.n + std::max(lane_slot(Ti[i]), Ti[i] + nd[i])); // (padding rows too: launch's)
        set_view_once(view_main(ks[i]), lane_main_view(l, L.ln[li[i]].r0));
        if (L.mtpb) // (the lane's MTP view: its buffers as they are now, rows at row ks[i])
            set_view_once(view_mtp(ks[i]), lane_main_view(l, ks[i]));
    }
    void * args[] = {&L};
    lent_ready();
    ck_wait_restore();
    ck_guard_state();
    ring_snap_guard();
    if (!bar_live) {
        CK(cudaMemsetAsync(hb.bar, 0, C1_WORDS * 4));
        bar_live = true;
    }
    if (profiling) CK(cudaMemsetAsync(hb.prof, 0, (4096 + 1024 * 128) * 8));
#if !MK_DEV // (slots_open refuses such a build, which has no second module)
    CK(cudaLaunchCooperativeKernel(mks::k_mk_cycle, dim3(nsm), dim3(NT), args, SM_TOTAL, 0));
#endif
    cand_rows = 0;
    if (std::any_of(L.ln, L.ln + L.nl, [](const Launch::Lane & q) { return q.temp > 0.f; })) cand_fetch(rows);
    wd_T = L.T;
    wd_mode = MODE_DECODE;
    wait_device("a batched decode launch", wd_limit);
    if (err_host[0] | err_host[1]) launch_failed();
    launches_seen++;
    if (profiling) after_launch([&] { prof_collect(0); }); // (as launch)
    after_launch([&] { // (a lane whose turn did not come would step on from its old tokens: every lane of the call fails)
        for (int i = 0; i < nl; i++) {
            if (li[i] < 0) continue;
            Lane & l = lanes[ks[i]];
            Ctl & c = l.hctl;
            memcpy(&c, const_cast<const Ctl *>(l.ctl_eg_host), sizeof(Ctl));
            l.nd_avail = nd[i] > 0 ? std::min(nd[i], c.nd_prod) : 0;
            l.ndraft = nd[i];
            out[i].assign(c.out, c.out + c.n_out);
            l.seq.insert(l.seq.end(), c.out, c.out + c.n_out);
            const Launch::Lane & q = L.ln[li[i]];
            dv_lane_reply(l, c.out, (size_t) c.n_out, q.temp > 0.f && cand_rows > 0 ? cand_pin + (size_t) q.r0 * TOPK_MAX : nullptr, q.T);
            l.all_acc = c.n_acc == Ti[i] - 1;
            l.last_acc = c.n_acc;
            l.stats.cycles++;
            l.stats.drafted += Ti[i] - 1;
            l.stats.accepted += c.n_acc;
        }
    });
    return out;
}

size_t MKEngine::Impl::slot_chunk(int k, int budget) const {
    const Lane & l = lanes[k];
    const bool on = live == k; // (then its state is the Impl's members)
    const size_t left = l.pend.size();
    size_t n = std::min(left, (size_t) budget);
    // MK_EXACT: a chunk before the last ends on the 32-token scan grid (the next grid point if the budget reaches none)
    if (exact && n < left) {
        const size_t s = on ? seq.size() : l.seq.size(), e = (s + n) / 32 * 32;
        n = e > s ? e - s : std::min(left, (s / 32 + 1) * 32 - s);
        // a last chunk of <= 32 tokens from a grid point would save no checkpoint (ck_positions snaps it down onto the
        // chunk's start): this one takes the rest, up to 32 over the budget (fed from the grid, batched: the same rows)
        const char * mode = getenv("MK_PREFILL");
        if (left - n <= 32 && (on ? hctl : l.hctl).dn_c % 32 == 0 && !(mode && std::string(mode) == "mk")) n = left;
    }
    return n;
}

void MKEngine::Impl::slots_fit(const std::vector<int> & slots, int pslot, int budget, int per) const {
    if (per >= MAXD) return; // (no step emits more)
    int most = 0;
    std::vector<int> ks; // the slots that decode, as slots_step hands them on
    for (int s : slots) {
        const Lane & l = lanes[s];
        if (s == pslot && !l.pend.empty()) { // (its chunk comes first: it emits its first token if that ends the prompt)
            if (budget > 0 && slot_chunk(s, budget) == l.pend.size()) most = std::max(most, 1);
        } else if (l.first >= 0) {
            most = std::max(most, 1);
        } else {
            ks.push_back(s);
        }
    }
    // one slot alone, or the one of several whose context is not full, steps solo; else each takes its share of a batch
    const auto full = [&](int k) { return (live == k ? hctl.n : lanes[k].hctl.n) + MAXD + 2 >= (live == k ? ctx : lanes[k].ctx); };
    const int run = (int) ks.size() - (int) std::count_if(ks.begin(), ks.end(), full);
    if (run > 1)
        for (int T : lanes_T(ks)) most = std::max(most, T);
    for (int k : ks) {
        if (run > 1 || full(k)) continue; // (full: no tokens)
        const Lane & l = lanes[k];
        const bool on = live == k;
        const Ctl & c = on ? hctl : l.hctl;
        const int nda = on ? nd_avail : l.nd_avail;
        most = std::max(most, solo_T(c, nda, true, on ? ndraft : l.ndraft, on ? smp_temp : l.smp_temp));
    }
    if (most > per)
        throw std::runtime_error("a slot can emit " + std::to_string(most) + " tokens in this step, the buffer holds " +
                                 std::to_string(per) + " per slot: nothing has run (n_draft + 1 per slot are always enough)");
}

// ---- parallel slots (open-jet's slot API over lanes, see Impl::Lane) ----
// A slot call leaves its slot live for the next call on it; a call on the engine's own sequence puts it away first
// (Impl::own_live), so the single-sequence API is unaffected between them. A slot call that fails puts it away at once.
// An MKCudaError in one marks the lanes it ran on dead (Impl::lanes_call): refused until slot_begin starts them afresh.
#define MK_LANE_OUT()                                                                \
    struct LaneOut {                                                                 \
        Impl * p;                                                                    \
        const int n0;                                                                \
        explicit LaneOut(Impl * q) : p(q), n0(std::uncaught_exceptions()) {          \
            p->slot_depth++;                                                         \
        }                                                                            \
        ~LaneOut() {                                                                 \
            p->slot_depth--;                                                         \
            if (std::uncaught_exceptions() > n0) p->lane_out_nothrow();              \
        }                                                                            \
    } lane_out_guard{p_}

int MKEngine::slots_open(int n, int ctx, int /*seg_tokens*/) { return p_->slots_open(n, ctx); }

int MKEngine::slot_begin(int slot, const std::vector<int> & toks, float temp, float top_p, int top_k, float min_p,
                         unsigned long long seed, int share_len, bool /*pin*/) {
    Impl & I = *p_;
    MK_LANE_OUT();
    if (toks.empty()) throw std::runtime_error("empty prompt");
    check_ids(toks, 0);
    int reused = 0;
    I.lanes_call({slot}, [&] {
        I.lane_in(slot);
        // (refused before anything of the slot changes: its reply goes on, its first token still to come included)
        if (toks.size() + 8 > (size_t) I.ctx) throw std::runtime_error("prompt exceeds the slot's context");
        set_sampling(temp, top_p, top_k, min_p, seed);
        Impl::Lane & L = I.lanes[slot];
        L.first = -1;
        L.pend.clear();
        if (L.dead) { // (a failed call left its state undefined: from scratch, nothing reused)
            reset();
            L.dead = false;
            L.dead_why.clear();
        }
        const int at = I.slot_resume(slot, toks);
        const Impl::SharePick sh = I.share_pick(slot, toks);
        if (sh.pos > at) I.share_take(sh, toks);
        else if (at < (int) I.seq.size()) {
            if (at >= I.hctl.dn_c) truncate(at);
            else if (at == 0 || !rewind_to(at)) reset();
        }
        reused = (int) I.seq.size();
        // MK_EXACT: a prefill saves nothing where it starts, and a lent checkpoint goes with its owner's next prompt
        if (I.exact && reused > 0 && reused == ((int) toks.size() - 1) / 32 * 32 && I.ck_find(reused) < 0) {
            const int si = I.ck_assign({reused}, reused, reused)[0];
            if (si >= 0) I.ck_save_end(si, true);
        }
        L.prompt = toks;
        I.share_plan(slot, reused, share_len, sh.most);
        L.pend.assign(toks.begin() + reused, toks.end());
    });
    return reused;
}

int MKEngine::slot_match(int slot, const std::vector<int> & toks) const {
    if (slot < 0 || slot >= (int) p_->lanes.size()) throw std::runtime_error("no slot " + std::to_string(slot));
    if (toks.empty()) throw std::runtime_error("empty prompt");
    return std::max(p_->slot_resume(slot, toks), p_->share_pick(slot, toks).pos);
}

namespace mkfeed { // (engine.cu)
const std::vector<int> *& toks();
int & len();
} // namespace mkfeed

int MKEngine::slot_prefill(int slot, int budget) {
    Impl & I = *p_;
    struct ClearCancel { // (MKEngine::cancel is for this call, also when it refuses the slot or has nothing to feed)
        Impl * p;
        ~ClearCancel() { p->pf_cancel.store(0); }
    } clear_cancel{p_};
    MK_LANE_OUT();
    Impl::Lane & L = I.lane_ok(slot);
    int left = 0;
    if (const std::vector<int> * toks = mkfeed::toks()) { // (mk_slot_feed: tokens for the slot's running reply)
        if (L.first >= 0) throw std::runtime_error("slot " + std::to_string(slot) + ": its first token is still to come");
        I.lane_fed(slot);
        I.lanes_call({slot}, [&] {
            I.lane_in(slot);
            truncate(mkfeed::len());
            L.first = prefill(*toks);
        });
        return 0;
    }
    I.lanes_call({slot}, [&] {
        I.lane_in(slot);
        if (budget <= 0) { // (abandoned: the sequence keeps what was prefilled)
            L.pend.clear();
            return;
        }
        if (L.pend.empty()) return;
        const size_t n = I.slot_chunk(slot, budget);
        // (it stays queued until it is read: an error that changed nothing, such as std::bad_alloc before the prefill began, loses no token)
        const std::vector<int> chunk(L.pend.begin(), L.pend.begin() + n);
        const bool last = n == L.pend.size();
        const int from = (int) I.seq.size(), end = from + (int) chunk.size();
        Impl::ShareLend lend(I, L.prompt, L.save, from, last ? end - 1 : end);
        std::vector<int> cks = lend.at;
        try {
            if (last) { // the prompt's last chunk: its first token, a checkpoint before the prompt's last token
                cks.push_back(end - 1);
                L.first = prefill(chunk, cks, end - 1);
            } else { // a chunk before the last: batched rows only (with MK_PREFILL=mk its last row samples a token: dropped)
                struct Mid {
                    Impl * p;
                    ~Mid() { p->pf_mid = false; }
                } mid{p_};
                I.pf_mid = true;
                if (prefill(chunk, cks, -1) >= 0) truncate((int) I.seq.size() - 1);
            }
        } catch (const MKCancelled &) {
            // the sequence keeps the chunks that were done (MK_EXACT), or went back to a checkpoint before this call or was
            // reset: a prefix of the prompt, whose rest is pending again (the next slot_prefill continues there)
            const size_t s = I.seq.size();
            if (s <= L.prompt.size() && std::equal(I.seq.begin(), I.seq.end(), L.prompt.begin()))
                L.pend.assign(L.prompt.begin() + s, L.prompt.end());
            else
                L.pend.clear(); // (not a prefix: nothing queued, the next slot_begin matches again)
            throw;
        }
        L.pend.erase(L.pend.begin(), L.pend.begin() + n);
        left = (int) L.pend.size();
    });
    return left;
}

std::vector<std::vector<int>> MKEngine::slots_step(const std::vector<int> & slots, int per) {
    Impl & I = *p_;
    MK_LANE_OUT();
    I.slots_ok(slots); // (every slot before any of them changes)
    std::vector<std::vector<int>> out(slots.size());
    std::vector<int> ks, at, firsts;
    for (size_t i = 0; i < slots.size(); i++) {
        Impl::Lane & L = I.lanes[slots[i]];
        if (L.first >= 0) { // (its prefill's token first: this call only emits it)
            out[i].push_back(L.first);
            firsts.push_back(slots[i]);
            continue;
        }
        I.lane_fed(slots[i]); // (before anything runs)
        ks.push_back(slots[i]);
        at.push_back((int) i);
    }
    I.slots_fit(slots, -1, 0, per);
    I.lanes_call(ks, [&] {
        if (ks.size() == 1) {
            I.lane_in(ks[0], false); // (step_live launches mk_cycle alone, on its Launch::view)
            std::vector<int> o;
            const Ctl & c = I.hctl;
            if (c.n + MAXD + 2 < I.ctx) { // (else full: no tokens)
                const bool quiet = I.lane_quiet;
                I.lane_quiet = false; // (a failed step goes out through hs_quiesce)
                const int T = I.step_live(o); // (the slot's counters only: stats are the engine's own sequence's)
                I.lane_quiet = quiet; // (step_live queues work on stream 0 only, none on the copy streams)
                MKStats & st = I.lanes[ks[0]].stats;
                st.cycles++;
                st.drafted += T - 1;
                st.accepted += c.n_acc;
            }
            out[at[0]] = std::move(o);
        } else if (ks.size() >= 2) {
            auto r = I.lanes_step(ks); // (a failure there: every lane in ks, the batched launch wrote them all)
            for (size_t j = 0; j < ks.size(); j++) out[at[j]] = std::move(r[j]);
        }
    });
    for (int s : firsts) I.lanes[s].first = -1; // (taken only now: a throw above leaves the token for the next call)
    return out;
}

// the next chunk of slot pslot's prompt, then the step (separate launches; the chunk first: a failure in it leaves the
// decoding slots unstepped, so no emitted token is lost with the call's error). pslot listed in slots steps too once its
// prompt is fed, and emits nothing before that. remain is set as soon as the chunk is in
std::vector<std::vector<int>> MKEngine::slots_step_mixed(int pslot, int budget, const std::vector<int> & slots, int & remain, int per) {
    p_->lane_ok(pslot); // (a dead slot, or one listed twice, fails the call before anything changes)
    p_->slots_ok(slots);
    for (int s : slots) // (another listed slot whose prompt is not fed fails it before pslot's chunk too)
        if (s != pslot && p_->lanes[s].first < 0) p_->lane_fed(s);
    p_->slots_fit(slots, pslot, budget, per);
    remain = slot_prefill(pslot, budget);
    const size_t at = std::find(slots.begin(), slots.end(), pslot) - slots.begin();
    if (remain == 0 || at == slots.size()) return slots_step(slots, per);
    std::vector<std::vector<int>> out(slots.size());
    std::vector<int> rest = slots;
    rest.erase(rest.begin() + at);
    std::vector<std::vector<int>> r = slots_step(rest, per);
    for (size_t i = 0; i < r.size(); i++) out[i + (i >= at)] = std::move(r[i]);
    return out;
}

std::vector<int> MKEngine::slot_sequence(int slot) {
    MK_LANE_OUT();
    p_->lane_in(slot, false); // (no device work)
    return p_->seq;
}

std::vector<unsigned long long> MKEngine::slot_digest(int slot) {
    MK_LANE_OUT();
    p_->lane_ok(slot);
    p_->lane_in(slot, false); // (copies only)
    return p_->digest();
}

MKStats MKEngine::slot_stats(int slot) const {
    if (slot < 0 || slot >= (int) p_->lanes.size()) throw std::runtime_error("no slot " + std::to_string(slot));
    return p_->lanes[slot].stats;
}
