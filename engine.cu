// The engine's host side: MKEngine's API and MKEngine::Impl's core (launches, decode steps, policy, buffers). Impl's
// other member groups (and their API): ck_pool.cu, loader.cu, prefill_host.cu, state_files.cu, host_store.cu, lanes.cu.

#include "engine_impl.h"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <limits>

static std::atomic<int> g_verbose{-1}; // -1: MK_VERBOSE decides, at the first call

bool mk_verbose() {
    int v = g_verbose.load();
    if (v < 0) {
        const char * e = getenv("MK_VERBOSE");
        v = e && *e && strcmp(e, "0") != 0;
        g_verbose.store(v);
    }
    return v == 1;
}

void mk_set_verbose(bool on) { g_verbose.store(on ? 1 : 0); }

#if MK_SPEC_LOG
void MKEngine::Impl::slog_drafts() {
    if (!slog) return;
    slog_q.resize((size_t) MAXD * (TOPK_MAX + 1));
    CK(cudaMemcpy(slog_q.data(), hb.dlog, slog_q.size() * sizeof(float2), cudaMemcpyDeviceToHost));
}
#endif
void MKEngine::Impl::ctl_fetch(Ctl & c) {
    if (ctl_eg_host) memcpy(&c, const_cast<const Ctl *>(ctl_eg_host), sizeof(Ctl));
    else CK(cudaMemcpy(&c, hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
}

void MKEngine::Impl::launch_failed() {
    const int bad = err_host[0], mtp = err_host[1];
    err_host[0] = err_host[1] = 0;
    if (mtp && !err_mtp_warned) {
        err_mtp_warned = true;
        fprintf(stderr, "[mk] warning: MTP catch-up out of range near position %d (drafts only, output unaffected)\n", hctl.n);
    }
    if (bad == ERR_KERNEL) throw MKCudaError("a decode launch reached the kernel of the other kind (one sequence / parallel slots): an engine bug; the sequence is reset");
    if (bad) {
        // a batched pass also computes the rows that no slot owns, from the activations (qo, and qn in front of the output head)
        // an earlier pass left there: they go back to zero, or a NaN of this launch would fail the next ones with it
        // (ssq: the norm scale comes from it, and 0 x NaN is NaN)
        for (const QBuf * q : {&hb.qo, &hb.qn}) {
            CK(cudaMemset(q->meta, 0, (size_t) RMAX * q->U * sizeof(uint2)));
            CK(cudaMemset(q->ssq, 0, (size_t) RMAX * q->U * sizeof(float)));
        }
        throw MKCudaError("no finite logit in the output head (NaN / inf model state); the sequence is reset (a parallel "
                          "slot's when it begins its next prompt)");
    }
}

void MKEngine::Impl::rope_sync() {
    if (spans == rope_spans) return;
    if (rope_base.empty()) rope_base = rope_table(hb.ctx); // (score_logits' first image; prefill makes it before it changes anything)
    size_t k = 0;
    while (k < spans.size() && k < rope_spans.size() && spans[k] == rope_spans[k]) k++;
    const int nr = hb.ctx; // the table's rows (KV_PAD past ctx)
    int from = nr, shift = 0;
    if (k < spans.size()) from = std::min(from, spans[k].pos);
    if (k < rope_spans.size()) from = std::min(from, rope_spans[k].pos);
    for (size_t j = 0; j < k; j++) shift += spans[j].n() - std::max(spans[j].nx, spans[j].ny);
    if (rope_win.on && live < 0) { // (rope_cover brings the rows from there on)
        rope_win.hi = std::max(rope_win.lo, std::min(rope_win.hi, from));
        rope_spans = spans;
        return;
    }
    float2 * dst = const_cast<float2 *>(hb.rope);
    // while the copies run, rope_spans ends in an empty span at `from` (equal to no image): one that fails leaves it there,
    // and the next rope_sync rewrites the rows from there on
    rope_spans.resize(k);
    rope_spans.push_back({from, 0, 0});
    std::vector<float2> rows;
    size_t j = k;
    for (int p = from; p < nr;) {
        const int next = j < spans.size() ? spans[j].pos : nr;
        if (p < next) { // text rows p .. next - 1
            CK(cudaMemcpy(dst + (size_t) p * 32, rope_base.data() + (size_t) (p - shift) * 32, (size_t) (next - p) * 32 * sizeof(float2),
                          cudaMemcpyHostToDevice));
            p = next;
            continue;
        }
        const Span & s = spans[j++];
        const int r = p - shift, n = std::min(s.n(), nr - p);
        rows.resize((size_t) n * 32);
        for (int q = 0; q < n; q++) {
            const int pos3[3] = {r, r + q / s.nx, r + q % s.nx};
            for (int i = 0; i < 32; i++) rows[(size_t) q * 32 + i] = rope_base[(size_t) pos3[i % 3] * 32 + i];
        }
        CK(cudaMemcpy(dst + (size_t) p * 32, rows.data(), rows.size() * sizeof(float2), cudaMemcpyHostToDevice));
        shift += s.n() - std::max(s.nx, s.ny);
        p += s.n();
    }
    rope_spans = spans;
}

void MKEngine::Impl::rope_rows(int a, int n, float2 * out) const {
    size_t j = 0;
    int shift = 0;
    for (int p = a; p < a + n;) {
        for (; j < spans.size() && spans[j].pos + spans[j].n() <= p; j++) shift += spans[j].n() - std::max(spans[j].nx, spans[j].ny);
        float2 * const o = out + (size_t) (p - a) * 32;
        if (j == spans.size() || p < spans[j].pos) { // text up to the next image
            const int e = j == spans.size() ? a + n : std::min(a + n, spans[j].pos);
            memcpy(o, rope_base.data() + (size_t) (p - shift) * 32, (size_t) (e - p) * 32 * sizeof(float2));
            p = e;
            continue;
        }
        const Span & s = spans[j];
        const int r = s.pos - shift, q = p - s.pos, pos3[3] = {r, r + q / s.nx, r + q % s.nx};
        for (int i = 0; i < 32; i++) o[i] = rope_base[(size_t) pos3[i % 3] * 32 + i];
        p++;
    }
}

void MKEngine::Impl::rope_cover(int a, int b) {
    RopeWin & w = rope_win;
    b = std::min(b, hb.ctx);
    if (!w.on || live >= 0 || (a >= w.lo && b <= w.hi)) return;
    a = std::max(0, std::max(a, b - RopeWin::ROWS));
    const int n = std::min(RopeWin::ROWS, hb.ctx - a), h = w.turn;
    float2 * const p = w.pin + (size_t) h * RopeWin::ROWS * 32;
    wait_event(w.ev[h], "a copy of RoPE rows", wd_long());
    rope_rows(a, n, p);
    w.lo = w.hi = 0;
    CK(cudaMemcpyAsync(w.dev, p, (size_t) n * 32 * sizeof(float2), cudaMemcpyHostToDevice, 0));
    CK(cudaEventRecord(w.ev[h], 0));
    w.turn = 1 - h;
    hb.rope = reinterpret_cast<const float2 *>(reinterpret_cast<uintptr_t>(w.dev) - (size_t) a * 32 * sizeof(float2));
    CK(mkl::set_cBs_async(&hb.rope, sizeof(hb.rope), offsetof(Bufs, rope), cudaMemcpyHostToDevice, 0));
    w.lo = a, w.hi = a + n;
}

void MKEngine::Impl::spans_cut(int len) {
    while (!spans.empty() && spans.back().pos >= len) spans.pop_back();
    rope_sync();
}

bool MKEngine::Impl::dv_add(const int * toks, size_t n) {
    if (dv_in.empty()) return true; // full-vocabulary draft head
    // the previous add's pad (a duplicate of the id before it; only past the base list, whose rows the Q4_K copy holds by
    // position) gives its slot to the first new id: the copies below start there
    const bool pad = (int) dv_ids.size() - 2 >= dv_base && dv_ids.back() == dv_ids[dv_ids.size() - 2];
    if (pad) dv_ids.pop_back();
    const int n0 = (int) dv_ids.size();
    bool all = true;
    for (size_t i = 0; i < n && all; i++)
        if (!dv_in[toks[i]]) {
            if ((all = (int) dv_ids.size() < dv_base + DV_WORDS)) {
                dv_ids.push_back(toks[i]);
                dv_in[toks[i]] = 1; // (after what can throw: dv_truncate clears the marks of listed ids only)
            }
        }
    if ((int) dv_ids.size() == n0) {
        if (pad) dv_ids.push_back(dv_ids.back()); // (nothing new: the pad stays, as on the device)
        return all;
    }
    if (dv_ids.size() & 1) dv_ids.push_back(dv_ids.back()); // the draft lm_head takes rows in pairs
    const int k = (int) dv_ids.size() - n0;
    // the ids to this list's device copy; its row count to cW's head_d.N while cW's draft list is this one (cur: the
    // solo draft head reads it), and to its count word (dv_nw: a parallel slot's, which its batched launches read)
    const bool cur = hw.draft_ids == dv_dev;
    const int rows = (int) dv_ids.size();
    if (cur) hw.draft_ids = nullptr; // (as dv_point: no list's until the copies are in)
    if (dv_pin) {
        // asynchronous on the launch stream (ordered before the next launch). The staged ids [n0, n0 + k) are not
        // rewritten before a later synchronisation: appends go past them (a pad's slot is restaged by the next dv_add,
        // after the host wait below that separates any two), and dv_truncate's synchronous row-count copy
        // waits for every copy queued before it (the next dv_add after it may restage the same ids; a truncate of a list
        // with no copy to make, neither cW's nor a slot's, lets an earlier copy read restaged ids: rows the later copy,
        // queued after it, writes the same, or rows past the list's count). The staged row
        // count (dv_pin[dv_base + DV_EXTRA]) is rewritten by every dv_add: a host wait separates any two (the launch's
        // wait_device after a step's or a prefill's dv_add, dv_truncate's copy in dv_rebuild)
        memcpy(dv_pin + n0, dv_ids.data() + n0, k * 4);
        dv_pin[dv_base + DV_EXTRA] = rows;
        CK(cudaMemcpyAsync(dv_dev + n0, dv_pin + n0, k * 4, cudaMemcpyHostToDevice, 0));
        if (cur)
            CK(mkl::set_cW_async(dv_pin + dv_base + DV_EXTRA, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N),
                                 cudaMemcpyHostToDevice, 0));
        if (dv_nw) CK(cudaMemcpyAsync(dv_nw, dv_pin + dv_base + DV_EXTRA, sizeof(int), cudaMemcpyHostToDevice, 0));
    } else {
        CK(cudaMemcpy(dv_dev + n0, dv_ids.data() + n0, k * 4, cudaMemcpyHostToDevice));
        if (dv_nw) CK(cudaMemcpy(dv_nw, &rows, sizeof(int), cudaMemcpyHostToDevice));
        if (cur) CK(mkl::set_cW(&rows, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N)));
    }
    if (cur) {
        hw.draft_ids = dv_dev;
        hw.head_d.N = rows;
    }
    return all;
}

void MKEngine::Impl::dv_reply(const int * toks, size_t n, const float2 * cand, int T) {
    if (dv_in.empty()) return;
    std::vector<int> v(toks, toks + n);
    const int next = (int) seq.size() - 1, m = next - (int) n; // where the next launch begins, and where this one did
    for (int i = 0; cand && i < T; i++)
        for (int k = 0; k < pol.feed; k++) {
            int id;
            memcpy(&id, &cand[i * TOPK_MAX + k].y, sizeof id);
            if (id >= 0 && id < VOCAB && !dv_in[id]) dv_wait.push_back({m + i, id});
        }
    size_t left = 0;
    for (const DvWord w : dv_wait) {
        if (w.at > next + 1) {
            dv_wait[left++] = w;
        } else if (!dv_in[w.id] && std::find(v.begin(), v.end(), w.id) == v.end()) {
            v.push_back(w.id);
            dv_fed.push_back(w.id);
        }
    }
    dv_wait.resize(left);
    if (!dv_add(v.data(), v.size()) && pol.newest) dv_rebuild((int) seq.size(), spans, true);
}

void MKEngine::Impl::cand_fetch(int rows) {
    if (pol.feed <= 0 || n_draft_max <= 0 || dv_in.empty() || !cand_pin) return; // (no draft would read them)
    CK(cudaMemcpyAsync(cand_pin, hb.cand, (size_t) rows * TOPK_MAX * sizeof(float2), cudaMemcpyDeviceToHost, 0));
    cand_rows = rows;
}

void MKEngine::Impl::dv_point() {
    if (dv_in.empty() || (hw.draft_ids == dv_dev && hw.head_d.N == (int) dv_ids.size())) return;
    const int rows = (int) dv_ids.size();
    hw.draft_ids = nullptr; // (no list's until both copies are in: after one that fails the next call makes them again)
    CK(mkl::set_cW(&dv_dev, sizeof(dv_dev), offsetof(ModelW, draft_ids)));
    CK(mkl::set_cW(&rows, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N)));
    hw.draft_ids = dv_dev;
    hw.head_d.N = rows;
}

void MKEngine::Impl::dv_reset() {
    dv_truncate(dv_base);
    dv_wait.clear();
    dv_fed.clear();
}

// text becomes the words in it that `in` does not mark, each once: in the order of their first use or, when they are more
// than `most`, the `keep` used last, in the order of their last use (true)
static bool dv_pick(std::vector<int> & text, std::vector<uint8_t> in, size_t most, size_t keep) {
    std::vector<int> v;
    const auto take = [&](int t) {
        if (in[t]) return;
        in[t] = 1;
        v.push_back(t);
    };
    for (int t : text) take(t);
    const bool over = v.size() > most;
    if (over) {
        for (int t : v) in[t] = 0;
        v.clear();
        for (size_t i = text.size(); i-- > 0 && v.size() < keep;) take(text[i]);
        std::reverse(v.begin(), v.end());
    }
    text = std::move(v);
    return over;
}

void MKEngine::Impl::dv_rebuild(int n, const std::vector<Span> & sp, bool full) {
    std::vector<int> fed;
    std::vector<DvWord> wait;
    if (full) {
        fed.assign(dv_fed.end() - std::min(dv_fed.size(), (size_t) DV_FREE / 2), dv_fed.end());
        wait.swap(dv_wait);
    }
    dv_reset();
    if (dv_in.empty()) return;
    std::vector<int> text;
    text.reserve((size_t) n);
    size_t k = 0;
    for (int q = 0; q < n; q++) {
        while (k < sp.size() && sp[k].pos + sp[k].n() <= q) k++;
        if (k == sp.size() || q < sp[k].pos) text.push_back(seq[q]);
    }
    const int keep = DV_WORDS - DV_FREE - (int) fed.size();
    bool over = pol.newest && dv_pick(text, dv_in, full ? keep : DV_WORDS, keep);
    text.insert(text.end(), fed.begin(), fed.end());
    dv_fed.swap(fed);
    dv_wait.swap(wait);
    over |= !dv_add(text.data(), text.size());
    if (over && !dv_told) {
        dv_told = true;
        fprintf(stderr, "[mk] draft vocabulary: its %d rows for a conversation's own words are full; it holds the words used %s\n",
                DV_WORDS, pol.newest ? "last" : "first");
    }
}

void MKEngine::Impl::dv_truncate(size_t n) {
    if (dv_in.empty() || dv_ids.size() <= n) return;
    for (size_t i = n; i < dv_ids.size(); i++) dv_in[dv_ids[i]] = 0;
    for (size_t i = 0; i < n; i++) dv_in[dv_ids[i]] = 1; // a padding duplicate may have been cleared
    dv_ids.resize(n);
    if (dv_nw) {
        const int rows = (int) n;
        CK(cudaMemcpy(dv_nw, &rows, sizeof(int), cudaMemcpyHostToDevice));
    }
    if (hw.draft_ids == dv_dev) { // (cW's list: as dv_add)
        const int rows = (int) n;
        hw.draft_ids = nullptr;
        CK(mkl::set_cW(&rows, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N)));
        hw.draft_ids = dv_dev;
        hw.head_d.N = rows;
    }
}

void MKEngine::Impl::wait_device(const char * what, double limit) {
    if (limit <= 0.0 || !wd_ev) {
        CK(cudaStreamSynchronize(0));
        return;
    }
    CK(cudaEventRecord(wd_ev, 0));
    wait_event(wd_ev, what, limit);
}

void MKEngine::Impl::wait_event(cudaEvent_t ev, const char * what, double limit) {
    if (limit <= 0.0) {
        CK(cudaEventSynchronize(ev));
        return;
    }
    mkwd::WaitClock wc(limit);
    for (;;) {
        const bool over = wc.over(); // (before the query: one made earlier may be older than a stop of this process)
        const cudaError_t e = cudaEventQuery(ev);
        if (e == cudaSuccess) return;
        if (e != cudaErrorNotReady) mk_cuda_fail(e, (std::string("(the GPU work of ") + what + ")").c_str(), __FILE__, __LINE__);
        if (over) {
            const cudaError_t le = cudaPeekAtLastError();
            fprintf(stderr,
                    "[mk] watchdog: the GPU did not finish %s within %g s (mode %d, T %d, position %d, committed %d, "
                    "launches %ld, last CUDA error: %s). The device or its driver is stuck: exiting with code 3.\n",
                    what, limit, wd_mode, wd_T, hctl.n, hctl.dn_c, launches_seen, cudaGetErrorString(le));
            fflush(stdout); // (as mk_cuda_fail's exit: the CLI's output so far)
            fflush(stderr);
            _exit(3);
        }
        const double el = wc.poll();
#ifdef _WIN32
        // (sleep_for(100 us) is Sleep(1) there: until the next timer tick, 15.6 ms unless the timer resolution was raised)
        if (el > wd_spin_s) mk_win_sleep_us(el > 2.0 ? 2000 : 100);
#else
        if (el > wd_spin_s) std::this_thread::sleep_for(std::chrono::microseconds(el > 2.0 ? 2000 : 100));
#endif
    }
}

void MKEngine::Impl::wait_all(const char * what, double limit) {
    if (limit > 0.0 && wd_ev) {
        wait_device(what, limit);
        for (cudaStream_t s : {ck_sv, ck_st, pf_s2, pf_s3, lent_st}) // (null: not made, e.g. pf_s3 without pf_fork)
            if (s) {
                CK(cudaEventRecord(wd_ev, s));
                wait_event(wd_ev, what, limit);
            }
    }
    CK(cudaDeviceSynchronize());
}

void MKEngine::Impl::mem_mark(const char * tag) {
    if (!memlog) return;
    CK(cudaDeviceSynchronize());
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    if (mark_free)
        fprintf(stderr, "[mk-mem] %-26s alloc %9.2f MiB   free drop %9.2f MiB   (free %9.1f MiB)\n", tag,
                (alloc_bytes - mark_alloc) / 1048576.0, ((double) mark_free - (double) fr) / 1048576.0, fr / 1048576.0);
    else
        fprintf(stderr, "[mk-mem] %-26s free %.1f MiB of %.1f MiB\n", tag, fr / 1048576.0, tot / 1048576.0);
    mark_free = fr;
    mark_alloc = alloc_bytes;
}

// At load end and after the first launch: a full device (cudaMemGetInfo's free ~0) means the CUDA sysmem fallback (Windows,
// WSL2) may have put part of this process's memory in system memory; a stack limit above the one reserved at load means a
// kernel's frame was reserved late
void MKEngine::Impl::vram_check(const char * where) {
    size_t fr = 0, tot = 0, stk = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    CK(cudaDeviceGetLimit(&stk, cudaLimitStackSize));
    if (stk > stack_res)
        fprintf(stderr, "[mk] warning: %s: the stack limit grew to %zu B per thread (%zu reserved at load): a kernel's local memory was "
                        "reserved late\n", where, stk, stack_res);
    if (fr < ((size_t) 1 << 20))
        fprintf(stderr, "[mk] warning: %s: the device memory is full (%.2f MiB free): with the CUDA sysmem fallback (Windows, WSL2) part of "
                        "this process's memory may now sit in system memory (slower decode, varying per process); a smaller context "
                        "(-c) or a larger MK_VRAM_MARGIN avoids it\n", where, fr / 1048576.0);
}
#if MK_SPEC_LOG
void MKEngine::Impl::slog_cycle(int n0, int T, const int * drafts, const Ctl & c) {
    if (!slog) return;
    const bool smp = smp_temp > 0.f;
    std::vector<float2> cand;
    if (smp) {
        cand.resize((size_t) T * TOPK_MAX);
        CK(cudaMemcpy(cand.data(), hb.cand, cand.size() * sizeof(float2), cudaMemcpyDeviceToHost));
    }
    auto id_of = [](float y) { int v; memcpy(&v, &y, 4); return v; };
    // (cp > 0: the cycle verified lookup drafts, and its q entries are the MTP's, not theirs)
    fprintf(slog, "{\"n\":%d,\"T\":%d,\"a\":%d,\"nd\":%d,\"cp\":%d,\"d\":[", n0, T, c.n_acc, nd_avail, cp_k);
    for (int i = 1; i < T; i++) fprintf(slog, "%s%d", i > 1 ? "," : "", drafts[i]);
    fprintf(slog, "],\"tg\":[");
    for (int i = 0; i < T; i++) fprintf(slog, "%s%d", i ? "," : "", c.tgt[i]);
    fprintf(slog, "],\"o\":[");
    for (int i = 0; i < c.n_out; i++) fprintf(slog, "%s%d", i ? "," : "", c.out[i]);
    fprintf(slog, "],\"q\":[");
    for (int i = 0; i + 1 < T; i++) {
        const float2 * q = slog_q.data() + (size_t) i * (TOPK_MAX + 1);
        fprintf(slog, "%s[%.7g,%.7g", i ? "," : "", q[TOPK_MAX].x, q[TOPK_MAX].y);
        for (int j = 0; j < TOPK_MAX; j++) fprintf(slog, ",%.7g,%d", q[j].x, id_of(q[j].y));
        fprintf(slog, "]");
    }
    fprintf(slog, "]");
    if (smp) {
        fprintf(slog, ",\"p\":[");
        for (int i = 0; i < T; i++) {
            fprintf(slog, "%s[", i ? "," : "");
            for (int j = 0; j < TOPK_MAX; j++)
                fprintf(slog, "%s%.7g,%d", j ? "," : "", cand[(size_t) i * TOPK_MAX + j].x, id_of(cand[(size_t) i * TOPK_MAX + j].y));
            fprintf(slog, "]");
        }
        fprintf(slog, "]");
    }
    fprintf(slog, "}\n");
    fflush(slog);
    slog_drafts(); // the drafts this launch produced, verified by the next cycle
}

void MKEngine::Impl::slog_prompt(int n0) {
    if (!slog) return;
    fprintf(slog, "{\"prompt\":%zu,\"n0\":%d,\"ids\":[", seq.size(), n0);
    for (size_t i = 0; i < seq.size(); i++) fprintf(slog, "%s%d", i ? "," : "", seq[i]);
    fprintf(slog, "]}\n");
    fflush(slog);
}
#endif
MKEngine::Impl::~Impl() {
#if MK_SPEC_LOG
    if (slog) fclose(slog);
#endif
    try { // (CK throws; a destructor must not)
        if (live >= 0) lane_out(); // (a slot the last slot call left live)
        print_profile();
        if (hw.sk_main == 2 || (hw.sk_main && mk_verbose())) sk_report();
        mem_mark("at exit");
        ck_wait_restore();
    } catch (const std::exception & e) {
        fprintf(stderr, "[mk] teardown: %s\n", e.what());
    }
    release();
}

void MKEngine::Impl::release() noexcept {
    if (!allocs.empty()) cudaDeviceSynchronize(); // (a non-blocking stream's work may still use them)
    if (lanes.size() > 1) mkl::slots_unload(); // (a load that fails beside an engine with slots leaves that one's module alone)
    ck_free(); // (checkpoint copies may still read or write device buffers)
    if (ck_first) mk_host_free(ck_first); // (a load that stopped before ck_alloc)
    for (auto & l : lanes) { // (a live lane's resources are in Impl's members, the engine's own ones in its Lane)
        ck_slots_free(l.ck);
        if (l.ctl_eg_host) mk_host_free(const_cast<Ctl *>(l.ctl_eg_host));
        if (l.dv_pin) mk_host_free(l.dv_pin);
    }
    shares_free();
    for (auto & p : parked)
        for (char * c : p.second.blob.chunks) mk_host_free(c);
    for (char * c : shadow.blob.chunks) mk_host_free(c);
    for (char * c : sw_blob.chunks) mk_host_free(c);
    for (char * c : hs_free) mk_host_free(c);
    for (cudaStream_t s : {pf_s2, pf_s3, lent_st}) // (MK_K8 bit 1, pf_fork, pf_head)
        if (s) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
        }
    for (cudaEvent_t e : {pf_e0, pf_e1, pf_e2, pf_cev[0], pf_cev[1], wd_ev, lent_ev, lent_done, lent_t, rope_win.ev[0], rope_win.ev[1]})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : pf_gev) cudaEventDestroy(e);
    for (void * p : allocs) use_pool ? cudaFreeAsync(p, 0) : cudaFree(p);
    if (!allocs.empty()) pool_trim(); // (a caller's retry finds the VRAM free)
    // a constructor that threw while the weights loaded: wv_dev_done did not give back the staging buffer (192 MiB) and
    // the gather tables (cudaMalloc, outside allocs)
    if (stg_d) cudaFree(stg_d);
    if (sk_mem) cudaFree(sk_mem);
    for (void * t : wv_tabs) cudaFree(t);
    stg_d = nullptr;
    wv_tabs.clear();
    if (embd_host) mk_host_free(embd_host);
    if (emb_host) mk_host_free(emb_host);
    if (err_host) mk_host_free(const_cast<int *>(err_host));
    if (ctl_eg_host) mk_host_free(const_cast<Ctl *>(ctl_eg_host));
    if (dv_pin) mk_host_free(dv_pin);
    if (cp_pin) mk_host_free(cp_pin);
    if (cand_pin) mk_host_free(cand_pin);
    if (lent_host) mk_host_free(lent_host);
    if (rope_win.pin) mk_host_free(rope_win.pin);
}

void MKEngine::Impl::pool_trim() noexcept {
    if (!use_pool) return;
    cudaStreamSynchronize(0);
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, cuda_dev) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
}

int MKEngine::Impl::ctx_limit() const {
    const auto cl = file.ints.find("qwen35.context_length");
    return (int) std::min<uint64_t>(cl != file.ints.end() && cl->second > 0 ? cl->second : 1u << 20, 1u << 20);
}

void MKEngine::Impl::emb_reserve() {
    pf_init();
    const size_t floats = (size_t) 2 * hp.cap * D;
    if (floats <= emb_cap) return;
    wait_all("the work queued before an image prompt", wd_long()); // (no kernel still reads the old rows)
    if (emb_host) CK(mk_host_free(emb_host));
    emb_host = nullptr;
    emb_cap = 0;
    // (none left refuses the image prompt, before anything of the sequence changes; a CUDA error would reset the sequence)
    if (mk_host_alloc(reinterpret_cast<void **>(&emb_host), floats * sizeof(float), cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        emb_host = nullptr;
        throw std::runtime_error("no page-locked host memory for the image rows (" + std::to_string((floats * sizeof(float)) >> 20) + " MiB)");
    }
    float * dev = nullptr;
    CK(cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), emb_host, 0));
    hp.emb = dev;
    CK(mkl::set_cP(&hp, sizeof(PBufs)));
    emb_cap = floats; // (last: after a call above failed, the next image prompt allocates again)
}

void MKEngine::Impl::launch(int mode, int T, int last, int score, bool mtp_only) {
    launch_start(mode, T, last, score, mtp_only);
    launch_end();
}

void MKEngine::Impl::launch_start(int mode, int T, int last, int score, bool mtp_only) {
    if (score == 2 && T > MAXT_PF) // (the wide passes have no full lm_head: they would leave no logits and no error)
        throw std::runtime_error("a launch with logits takes at most " + std::to_string(MAXT_PF) + " rows, not " + std::to_string(T));
    // the rows this launch writes, from hctl.n: the verify rows with a padded pass's padding rows (T 6 / 7 run MAXT rows,
    // T > MAXT run MAXD), and the MTP's rows past the verify rows (its draft rows; catch-up only: the bonus position's).
    // Nothing the kernel stores may lie at or past `wrote`: a side request saves, and a park or unpark copies, only the
    // rows noted here, so a kernel that writes further needs a larger one
    const int rows = T > MAXT ? MAXD : T > 5 ? MAXT : T, wrote = hctl.n + std::max(rows, T + (mtp_only ? 1 : ndraft));
    sw_need(wrote); // (side request: the kept sequence's rows there go to the host store first)
    kv_note(std::min(hctl.n, hctl.mtp_valid), wrote); // (park copies; the MTP catch-up rows start at mtp_valid)
    kv_top = std::max(kv_top, wrote); // (ring_rewind: the window rows these rows' ring slots held)
    Launch L{mode, T, last, mtp_only ? -1 : ndraft, score, smp_temp, smp_top_p, smp_min_p, smp_top_k, seq_view(), smp_seed};
    for (int k = 0; k < MAXD - 1; k++) {
        L.gate_drop[k] = pol.gate_drop[k];
        L.gate_stop[k] = pol.gate_stop[k];
    }
    const int top = depth_top(hctl.n); // drop_last: the deepest draft of this position's policy depth
    if (pol.g7 && top > 5) gates_deep(L);
    else if (top >= 1) L.gate_drop[top - 1] = std::max(L.gate_drop[top - 1], pol.drop_last);
#if MK_MAXD > 8
    if (pol.g7 && top > MAXT - 1)
        for (int k = MAXT - 1; k < MAXD - 1; k++) L.gate_stop[k] = pol.dstop;
#endif
    L.gate_chain = pol.gate_chain;
    L.spec_smp = smp_temp > 0.f && pol.h1;
    L.blk = L.spec_smp && pol.blk && live < 0;
    L.reuse = L.blk && pol.reuse;
    if (L.blk && pol.g7) {
        for (int k = 0; k < MAXD - 1; k++) L.gate_drop[k] = L.gate_stop[k] = 0.f;
        L.gate_stop[3] = pol.bstop >= 0.f ? pol.bstop : Policy::bstop_at(hctl.n);
#if MK_MAXD > 8
        for (int k = MAXT - 1; k < MAXD - 1; k++) L.gate_stop[k] = pol.dstop;
#endif
    }
    // chain=2 with sampled drafts: the chain holds the drafted token's own q' probability, so a drop gate on it would
    // pick which drafts get verified by their value (biased output: tests/spec_rng_sim.py); stop gates only
    if (L.gate_chain == 2 && L.spec_smp)
        for (int k = 0; k < MAXD - 1; k++) L.gate_drop[k] = 0.f;
    if (!score && (pen_pres != 0.f || pen_freq != 0.f)) {
        L.pres = pen_pres;
        L.freq = pen_freq;
        pcnt_dirty = true;
    }
    rope_cover(std::min(hctl.n, hctl.mtp_valid), hctl.n + 2 * MAXD); // (the MTP's catch-up rows .. its draft rows)
#if MK_MAXD > 8
    if (mode == MODE_DECODE && T > MAXT) set_view_hi(); // (behind rope_cover: the view has a copy of hb.rope)
#endif
    dv_point(); // (the draft head drafts from the live sequence's vocabulary: a host compare unless parallel slots switch it)
    if (!alt.empty()) {
        alt_i = -1;
        if (mode == MODE_DECODE) alt_next();
    }
    void * args[] = {&L};
    lent_ready();      // (the output layer's rows are back: nothing to do unless a prefill ran since the last launch)
    ck_wait_restore(); // (cheap no-ops unless a checkpoint copy is pending on ck_st)
    ck_guard_state();
    ring_snap_guard();
#if MK_TEST_NAN
    if (mode == MODE_DECODE && test_nan_at > 0 && ++test_nan_n == test_nan_at) {
        __half * ks = hb.kvs[0][0] ? hb.kvs[0][0] : hb.ksc;
        if (ks) CK(cudaMemset(ks, 0xff, (size_t) NKV * (hb.kvq8 ? hb.kvn : hb.ctx) * (HD / 32) * sizeof(__half)));
        fprintf(stderr, "[mk] MK_TEST_NAN: NaN K scales before decode launch %d\n", test_nan_n);
    }
#endif
    if (!bar_live) { // (the counts run on from the previous launch's BAR_BASE / C1_BASE: zeroed once, and after bench launches)
        CK(cudaMemsetAsync(hb.bar, 0, C1_WORDS * 4));
        bar_live = true;
    }
    if (profiling) CK(cudaMemsetAsync(hb.prof, 0, (4096 + 1024 * 128) * 8));
    CK(cudaLaunchCooperativeKernel(mkl::k_mk_cycle, dim3(nsm), dim3(NT), args, SM_TOTAL, 0));
    cand_rows = 0;
    if (mode == MODE_DECODE && smp_temp > 0.f) cand_fetch(T);
    wd_T = T;
    wd_mode = mode;
}

void MKEngine::Impl::launch_end(bool recorded) {
    const int mode = wd_mode, T = wd_T;
    const char * const what = mode == MODE_DECODE ? "a decode launch" : "a prefill launch";
    if (recorded) wait_event(wd_ev, what, wd_limit);
    else wait_device(what, wd_limit);
    if (err_host[0] | err_host[1]) launch_failed();
    launches_seen++;
    if (memlog && launches_seen == 1) mem_mark("first mk_cycle launch");
    if (launches_seen == 1) vram_check("first mk_cycle launch");
    if (profiling && mode == MODE_DECODE) after_launch([&] { prof_collect(T); }); // (its tables take host memory)
}

static const char * const kPhName[PH_COUNT] = {
    "embed", "attn_proj", "attn_core", "attn_comb", "resid_o", "dn_proj", "dn_core", "resid_sout", "ffn_gu", "ffn_down",
    "lm_head", "mtp_m0", "mtp_eh", "mtp_attn_proj", "mtp_attn_core", "mtp_attn_comb", "mtp_resid_o", "mtp_ffn_gu",
    "mtp_ffn_down", "mtp_lm_head", "mtp_kv_m0", "mtp_kv_eh", "mtp_kv_proj", "mtp_rot",
    "lm_rot", "lm_sketch"};

// MK_PROF_DUMP: one launch's raw stamps, times in ns (56-bit globaltimer, wrap-safe like prof_collect): per barrier its
// phase, end (after the launch start), duration, fill mark and every block's arrival (after the phase start; -1: none,
// barriers >= 1024 keep no arrivals). MK_PROF_DUMP_N = k > 1: launches MK_PROF_DUMP .. + k - 1, each to MK_PROF_DUMP_FILE.<n>
// (a phase's minimum over several launches filters the occasional whole-GPU pause). %p in MK_PROF_DUMP_FILE becomes the
// process id: Nsight Compute's application replay runs the program once per pass, and each pass keeps its own stamps
static void prof_dump(const std::vector<unsigned long long> & pr, long n, int T, int nsm, bool multi) {
    const unsigned long long M = (1ull << 56) - 1;
    const char * env = getenv("MK_PROF_DUMP_FILE");
    std::string ps = env ? env : "";
    const std::string pid = std::to_string((long) getpid());
    for (size_t i = ps.find("%p"); i != std::string::npos; i = ps.find("%p", i + pid.size())) ps.replace(i, 2, pid);
    if (env && multi) ps += "." + std::to_string(n);
    const char * path = env ? ps.c_str() : nullptr;
    FILE * f = path ? fopen(path, "w") : stderr;
    if (!f) {
        fprintf(stderr, "[mk] MK_PROF_DUMP: cannot write %s\n", path);
        return;
    }
    const unsigned long long t0 = pr[0] >> 8;
    int K = 1;
    while (K < 2048 && pr[K]) K++;
    fprintf(f, "# mk_prof_dump launch %ld T %d nsm %d t0_ns %llu barriers %d\n", n, T, nsm, t0, K - 1);
    fprintf(f, "# k phase t_end_ns dt_ns fill_ns arrival_ns[block 0 .. nsm - 1]\n");
    unsigned long long prev = t0;
    for (int k = 1; k < K; k++) {
        const unsigned long long t = pr[k] >> 8, mark = pr[2048 + k] & M;
        const int tag = (int) (pr[k] & 0xff);
        fprintf(f, "%d %s %llu %llu %llu", k, tag < PH_COUNT ? kPhName[tag] : "?", (t - t0) & M, (t - prev) & M,
                mark ? (mark - prev) & M : 0ull);
        for (int b = 0; b < nsm; b++) {
            const unsigned long long a = k < 1024 ? pr[4096 + k * 128 + b] & M : 0;
            if (a) fprintf(f, " %llu", (a - prev) & M);
            else fputs(" -1", f);
        }
        fputc('\n', f);
#if MK_PROFILE
        if (k < 1024 && nsm <= 120 && pr[4096 + k * 128 + 120]) { // the last block's sub-stamps 0..3 (sub_stamp), after the phase start
            fprintf(f, "# sub %d", k);
            for (int i = 0; i < 4; i++) {
                const unsigned long long a = pr[4096 + k * 128 + 120 + i] & M;
                if (a) fprintf(f, " %llu", (a - prev) & M);
                else fputs(" -1", f);
            }
            fputc('\n', f);
        }
#endif
        prev = t;
    }
    if (path) fclose(f);
    fprintf(stderr, "[mk] MK_PROF_DUMP: launch %ld (T=%d, %d barriers) -> %s\n", n, T, K - 1, path ? path : "stderr");
}

#if MK_PROFILE
// -DMK_PROFILE=1: the last block's serial section per (T, phase) from its sub-stamps (sub_stamp): sums of ticket -> merged,
// -> sampled, -> control done, -> the barrier's end (ns) and their count
static double g_sub[MAXD + 1][PH_COUNT][4];
static long g_sub_n[MAXD + 1][PH_COUNT];
#endif

// "arm;arm;...": an arm is a list of policy keys (tune, mix8, mix5, mtp1, dlist, dlfrom), "" the engine as it runs without it
void MKEngine::Impl::alt_parse(const char * s) {
    std::istringstream in(std::string(s) + ";");
    for (std::string a; std::getline(in, a, ';');) {
        ProfArm arm;
        arm.name = a.empty() ? "served" : a;
        int dq4 = -1;
        arm.pol = policy_parse(a, dq4);
        alt.push_back(arm);
    }
}

void MKEngine::Impl::alt_next() {
    if (alt_order.empty()) {
        for (int i = 0; i < (int) alt.size(); i++) alt_order.push_back(i);
        for (size_t i = alt_order.size(); i > 1; i--) {
            alt_rng = alt_rng * 1664525u + 1013904223u;
            std::swap(alt_order[i - 1], alt_order[(alt_rng >> 8) % i]);
        }
    }
    alt_i = alt_order.back();
    alt_order.pop_back();
    set_tune(alt[alt_i].pol);
}

// The arms' differences from the first one, main pass and phase by phase, +- one standard error (from the quartiles): per row
// count in us, then over all launches in %. MK_PROFILE_ALT_FILE: the launches as CSV (ms per phase)
void MKEngine::Impl::alt_print() const {
    // The clocks drift during a run by more than the arms differ. So a launch counts by its neighbours: a phase's time over
    // the median of the launches with as many rows, less the median of that ratio over the launches around it, whatever
    // their arm and rows. Not over itself: it would be its own median once in 17 times, and those zeros pull a small
    // difference towards 0. And each neighbour less its own arm's effect, since without the launch its arm is the rarer
    // one around it; the effects come out of the pass before.
    constexpr int NEAR = 8, PASSES = 4;
    const int n = (int) alt_seq.size();
    const auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t k = v.size();
        return !k ? 0.0 : k % 2 ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
    };
    const auto ms = [&](int i, int ph) {
        const auto & m = alt_seq[i].ms;
        double x = 0;
        for (int k = ph < PH_COUNT ? ph : 0; k <= (ph < PH_COUNT ? ph : (int) PH_LMHEAD); k++) x += m[k];
        // (a head on the sketch has phases of its own: an arm with it and one without compare by the whole head)
        if (ph == PH_LMHEAD || ph == PH_COUNT) x += m[PH_LM_ROT] + m[PH_LM_SK];
        if (ph == PH_MTP_LMHEAD) x += m[PH_MTP_ROT];
        return x;
    };
    if (const char * f = getenv("MK_PROFILE_ALT_FILE"); f && *f) {
        FILE * o = fopen(f, "w");
        if (!o) fprintf(stderr, "[mk] MK_PROFILE_ALT_FILE: cannot write %s\n", f);
        else {
            fprintf(o, "launch,rows,arm");
            for (int ph = 0; ph < PH_COUNT; ph++) fprintf(o, ",%s", kPhName[ph]);
            for (int i = 0; i < n; i++) {
                fprintf(o, "\n%d,%d,%d", i, alt_seq[i].T, alt_seq[i].arm);
                for (int ph = 0; ph < PH_COUNT; ph++) fprintf(o, ",%.4f", alt_seq[i].ms[ph]);
            }
            fprintf(o, "\n");
            fclose(o);
        }
    }
    struct Stat { size_t n; double med, se; };
    std::vector<std::vector<double>> mid(PH_COUNT + 1), rel(PH_COUNT + 1); // [phase][T], [phase][launch]
    for (int ph = 0; ph <= PH_COUNT; ph++) {
        std::vector<std::vector<double>> by(MAXD + 1);
        for (int i = 0; i < n; i++) by[alt_seq[i].T].push_back(ms(i, ph));
        for (const auto & v : by) mid[ph].push_back(med(v));
        std::vector<double> r(n, NAN);
        for (int i = 0; i < n; i++)
            if (const double m = mid[ph][alt_seq[i].T]; m > 0) r[i] = ms(i, ph) / m - 1;
        rel[ph].assign(n, NAN);
        std::vector<double> eff(alt.size(), 0.0);
        for (int pass = 0; pass < PASSES; pass++) {
            for (int i = 0; i < n; i++) {
                std::vector<double> w;
                for (int k = std::max(0, i - NEAR); k <= std::min(n - 1, i + NEAR); k++)
                    if (k != i && !std::isnan(r[k])) w.push_back(r[k] - eff[alt_seq[k].arm]);
                rel[ph][i] = w.empty() ? NAN : r[i] - med(w);
            }
            double mean = 0;
            for (size_t a = 0; a < alt.size(); a++) {
                std::vector<double> v;
                for (int i = 0; i < n; i++)
                    if (alt_seq[i].arm == (int) a && !std::isnan(rel[ph][i])) v.push_back(rel[ph][i]);
                eff[a] = med(v);
                mean += eff[a] / alt.size();
            }
            for (double & e : eff) e -= mean;
        }
    }
    const auto stat = [&](int ph, int T, int arm) { // (T 0: every launch)
        std::vector<double> v;
        for (int i = 0; i < n; i++)
            if (alt_seq[i].arm == arm && (!T || alt_seq[i].T == T) && !std::isnan(rel[ph][i])) v.push_back(rel[ph][i]);
        std::sort(v.begin(), v.end());
        const size_t k = v.size();
        return Stat{k, med(v), k < 8 ? 0.0 : 1.2533 * (v[k * 3 / 4] - v[k / 4]) / 1.349 / std::sqrt((double) k)};
    };
    for (int T = 1; T <= MAXD + 1; T++) {
        const int t = T <= MAXD ? T : 0;
        const size_t n0 = stat(PH_COUNT, t, 0).n;
        if (n0 < 8) continue;
        if (t) fprintf(stderr, "[mk-alt] T=%d: median ms per launch, and each arm's difference from \"%s\" (%zu launches) in us\n", t, alt[0].name.c_str(), n0);
        else fprintf(stderr, "[mk-alt] all rows: each arm's difference from \"%s\" (%zu launches) in %%\n", alt[0].name.c_str(), n0);
        fprintf(stderr, "  phase                 ms");
        for (size_t a = 1; a < alt.size(); a++) fprintf(stderr, "  %17.17s", alt[a].name.c_str());
        fprintf(stderr, "\n");
        for (int k = -1; k < PH_COUNT; k++) {
            const int ph = k < 0 ? PH_COUNT : k;
            const Stat s0 = stat(ph, t, 0);
            if (s0.n < 8) continue;
            if (t) fprintf(stderr, "  %-16s %8.3f", k < 0 ? "main pass" : kPhName[ph], mid[ph][t]);
            else fprintf(stderr, "  %-16s %8s", k < 0 ? "main pass" : kPhName[ph], "");
            for (size_t a = 1; a < alt.size(); a++) {
                const Stat s = stat(ph, t, (int) a);
                const double u = t ? 1e3 * mid[ph][t] : 100.0;
                if (s.n < 8) fprintf(stderr, "  %17s", "-");
                else fprintf(stderr, t ? "  %+9.1f +-%5.1f" : "  %+9.3f +-%5.3f", (s.med - s0.med) * u, std::hypot(s.se, s0.se) * u);
            }
            fprintf(stderr, "\n");
        }
    }
}
void MKEngine::Impl::prof_collect(int T) {
    std::vector<unsigned long long> pr(4096 + 1024 * 128);
    CK(cudaMemcpy(pr.data(), hb.prof, pr.size() * 8, cudaMemcpyDeviceToHost));
    if (prof_dump_at > 0 && launches_seen >= prof_dump_at && launches_seen - prof_dump_at < prof_dump_n)
        prof_dump(pr, launches_seen, T, nsm, prof_dump_n > 1);
    unsigned long long prev = pr[0] >> 8;
    const int B = T > 0 && cp_k > 0 ? T + MAXD + 1 : T; // (a lookup cycle's tables)
    std::vector<float> ph_ms(alt_i >= 0 ? PH_COUNT : 0, 0.f);
    int nbar = 0; // (stamps in pr[0, 2048), each one's fill mark 2048 further on: prof_dump's layout)
    while (nbar + 1 < 2048 && pr[nbar + 1]) nbar++;
    ProfMin & pm = best_min[{B, nbar}];
    pm.n++;
    auto & bn = pm.ns;
    auto & bt = pm.tag;
    auto & bf = pm.fill;
    for (int k = 1; k <= nbar; k++) {
        const unsigned long long t = pr[k] >> 8;
        const int tag = (int) (pr[k] & 0xff);
        if (tag >= PH_COUNT) { // (a stamp no phase wrote: prof_dump prints it as ?)
            prev = t;
            continue;
        }
        const double dt = (double) (t - prev);
        ph_ns[tag] += dt;
        ph_n[tag]++;
        if (alt_i >= 0) ph_ms[tag] += (float) (dt / 1e6);
        launch_ns += dt;
        prev = t;
        const unsigned long long mark = pr[2048 + k] & ((1ull << 56) - 1);
        const double fill = mark ? (double) ((mark - (t - (unsigned long long) dt)) & ((1ull << 56) - 1)) : 0.0;
        if ((int) bn.size() < k) { bn.resize(k, 1e30); bt.resize(k, -1); bf.resize(k, 0.0); }
        if (k < 1024) {
            std::vector<double> arr;
            const unsigned long long t0 = t - (unsigned long long) dt;
            for (int b = 0; b < nsm; b++) {
                const unsigned long long a = pr[4096 + k * 128 + b];
                if (a) arr.push_back((double) (((a & ((1ull << 56) - 1)) - t0) & ((1ull << 56) - 1)));
            }
            if (arr.size() == (size_t) nsm) {
                std::sort(arr.begin(), arr.end());
                arr_first[tag] += arr.front();
                arr_med[tag] += arr[arr.size() / 2];
                arr_last[tag] += arr.back();
                arr_n[tag]++;
            }
        }
#if MK_PROFILE
        if (k < 1024 && nsm <= 120 && T >= 0 && T <= MAXD) {
            const unsigned long long M = (1ull << 56) - 1, * sb = &pr[4096 + k * 128 + 120];
            if (sb[0] && sb[1] && sb[2] && sb[3]) {
                g_sub[T][tag][0] += (double) (((sb[1] & M) - (sb[0] & M)) & M);
                g_sub[T][tag][1] += (double) (((sb[2] & M) - (sb[1] & M)) & M);
                g_sub[T][tag][2] += (double) (((sb[3] & M) - (sb[2] & M)) & M);
                g_sub[T][tag][3] += (double) ((t - (sb[3] & M)) & M);
                g_sub_n[T][tag]++;
            }
        }
#endif
        if (bt[k - 1] != tag) { bt[k - 1] = tag; bn[k - 1] = dt; bf[k - 1] = fill; } // sequence changed
        else if (dt < bn[k - 1]) { bn[k - 1] = dt; bf[k - 1] = fill; }
    }
    if (alt_i >= 0 && T > 0) alt_seq.push_back({T > 5 && T <= MAXT ? MAXT : T, alt_i, std::move(ph_ms)});
    launches++;
}

void MKEngine::Impl::print_profile() {
    if (!profiling || !launches) return;
    const char * const * names = kPhName;
    alt_print();
    fprintf(stderr, "[mk-profile] %ld decode launches, mean %.3f ms in barriers-to-barrier phases\n", launches,
            launch_ns / launches / 1e6);
    for (int i = 0; i < PH_COUNT; i++) {
        if (!ph_n[i]) continue;
        fprintf(stderr, "  %-16s total/launch %8.3f ms   per call %8.2f us   calls/launch %6.1f\n", names[i],
                ph_ns[i] / launches / 1e6, ph_ns[i] / ph_n[i] / 1e3, (double) ph_n[i] / launches);
    }
#if MK_PROFILE
    fprintf(stderr, "[mk-profile] last block's serial section (us, mean): ticket -> merged | -> sampled | -> control done | -> barrier end\n");
    for (int T = 0; T <= MAXD; T++)
        for (int i = 0; i < PH_COUNT; i++)
            if (const long n = g_sub_n[T][i])
                fprintf(stderr, "  T=%d %-16s %7.2f %7.2f %7.2f %7.2f  (x%ld)\n", T, names[i], g_sub[T][i][0] / n / 1e3,
                        g_sub[T][i][1] / n / 1e3, g_sub[T][i][2] / n / 1e3, g_sub[T][i][3] / n / 1e3, n);
#endif
    fprintf(stderr, "[mk-profile] block arrival at barrier (us after phase start; mean over launches): first / median / last\n");
    for (int i = 0; i < PH_COUNT; i++)
        if (arr_n[i])
            fprintf(stderr, "  %-16s %8.2f %8.2f %8.2f\n", names[i], arr_first[i] / arr_n[i] / 1e3, arr_med[i] / arr_n[i] / 1e3,
                    arr_last[i] / arr_n[i] / 1e3);
    // (T = 0: batched launches; B > MAXD: lookup cycles of T = B - MAXD - 1; one table per barrier count)
    for (const auto & [shape, pm] : best_min) {
        const int B = shape.first;
        if (pm.ns.empty()) continue;
        const int T = B % (MAXD + 1);
        const char * lk = B > MAXD ? " lookup" : "";
        std::vector<double> tot(PH_COUNT, 0.0), fil(PH_COUNT, 0.0);
        std::vector<int> cnt(PH_COUNT, 0);
        double all = 0;
        for (size_t k = 0; k < pm.ns.size(); k++) {
            if (pm.tag[k] < 0) continue;
            tot[pm.tag[k]] += pm.ns[k];
            fil[pm.tag[k]] += pm.fill[k];
            cnt[pm.tag[k]]++;
            all += pm.ns[k];
        }
        fprintf(stderr, "[mk-profile] T=%d%s min-composed launch %.3f ms (interference-free estimate; %d barriers, %ld "
                        "launches)\n", T, lk, all / 1e6, shape.second, pm.n);
        for (int i = 0; i < PH_COUNT; i++)
            if (cnt[i])
                fprintf(stderr, "  %-16s %8.3f ms  %8.2f us/call (fill %5.2f us)  x%d\n", names[i], tot[i] / 1e6,
                        tot[i] / cnt[i] / 1e3, fil[i] / cnt[i] / 1e3, cnt[i]);
        if (prof_seq) // every barrier position: its phase and min time (per-layer phase costs)
            for (size_t k = 0; k < pm.ns.size(); k++)
                if (pm.tag[k] >= 0)
                    fprintf(stderr, "[mk-seq] T=%d%s k=%zu %s %.2f fill %.2f\n", T, lk, k, names[pm.tag[k]], pm.ns[k] / 1e3,
                            pm.fill[k] / 1e3);
    }
}

void MKEngine::Impl::gsync_bench_host(int N) {
    bar_live = false; // (these launches zero the barrier words themselves and leave no BAR_BASE)
    const int reps = std::max(3, mkenv::env_int("MK_GSB_REPS", 15));
    mkl::st_warm(nsm * 4, (unsigned long long) 1500 * 1000000ull);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const int nbs[2] = {nsm, nsm / 2};
    std::vector<float> t[2][4][2]; // [blocks][form][N or 0] ms
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int r = 0; r < reps; r++)
        for (int bi = 0; bi < 2; bi++)
            for (int f = 0; f < 4; f++)
                for (int z = 0; z < 2; z++) {
                    Launch L{MODE_BENCH, 1, 3, z ? 0 : N, f};
                    void * args[] = {&L};
                    CK(cudaMemsetAsync(hb.bar, 0, 2 * GS_GO * 4));
                    CK(cudaEventRecord(a));
                    CK(cudaLaunchCooperativeKernel(mkl::k_mk_cycle, dim3(nbs[bi]), dim3(NT), args, SM_TOTAL, 0));
                    CK(cudaEventRecord(b));
                    CK(cudaEventSynchronize(b));
                    float ms = 0.f;
                    CK(cudaEventElapsedTime(&ms, a, b));
                    t[bi][f][z].push_back(ms);
                }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    auto med = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return (double) v[v.size() / 2];
    };
    static const char * fn[4] = {"0 upstream (red.release, acquire polls)", "1 flag broadcast, relaxed polls",
                                 "2 flag broadcast, acquire polls", "3 upstream arrival, relaxed polls"};
    for (int bi = 0; bi < 2; bi++)
        for (int f = 0; f < 4; f++) {
            const double mn = med(t[bi][f][0]), m0 = med(t[bi][f][1]);
            const double best = *std::min_element(t[bi][f][0].begin(), t[bi][f][0].end());
            const double b0 = *std::min_element(t[bi][f][1].begin(), t[bi][f][1].end());
            fprintf(stderr, "[mk-gsb] blocks %2d form %s: %.3f us per barrier (median; min %.3f), N %d, launch %.1f us, %d reps\n",
                    nbs[bi], fn[f], (mn - m0) * 1e3 / N, (best - b0) * 1e3 / N, N, m0 * 1e3, reps);
        }
    fprintf(stderr, "[mk-gsb] the engine's gsync is form 0\n");
}

void MKEngine::Impl::bench() {
    if (MK_DEV) throw std::runtime_error("the bench launches are not in a developer build (MK_DEV=1)");
    lent_ready();
    bar_live = false; // (these launches zero the barrier words themselves and leave no BAR_BASE)
    if (const auto g = mkenv::opt_int("MK_GSB")) {
        gsync_bench_host(std::max(1, *g));
        return;
    }
    const char * names[3] = {"ffn_gu", "ffn_down", "dn_proj"};
    if (profiling) {
        // i-cache test: 4 back-to-back iterations of one phase inside one launch
        for (int which = 0; which < 3; which++) {
            std::vector<double> best(5, 1e30);
            for (int rep = 0; rep < 60; rep++) {
                Launch L{MODE_BENCH, 4, which, which == 2 ? 0 : 1, 0};
                void * args[] = {&L};
                CK(cudaMemsetAsync(hb.bar, 0, 2 * GS_GO * 4));
                CK(cudaMemsetAsync(hb.prof, 0, 4096 * 8));
                CK(cudaLaunchCooperativeKernel(mkl::k_mk_cycle, dim3(nsm), dim3(NT), args, SM_TOTAL, 0));
                std::vector<unsigned long long> pr(8);
                CK(cudaMemcpy(pr.data(), hb.prof, 8 * 8, cudaMemcpyDeviceToHost));
                for (int k = 1; k <= 4; k++) best[k] = std::min(best[k], (double) ((pr[k] >> 8) - (pr[k - 1] >> 8)));
            }
            fprintf(stderr, "[mk-bench] %-8s T=4 back-to-back iterations: %.1f / %.1f / %.1f / %.1f us\n", names[which],
                    best[1] / 1e3, best[2] / 1e3, best[3] / 1e3, best[4] / 1e3);
        }
        return;
    }
    for (int which = 0; which < 3; which++)
        for (int T : {1, 4}) {
            float best = 1e30f;
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            for (int rep = 0; rep < 400; rep++) {
                CK(cudaEventRecord(a));
                Launch L{MODE_BENCH, T, which, which == 2 ? 0 : (rep % 16), 0};
                void * args[] = {&L};
                CK(cudaMemsetAsync(hb.bar, 0, 2 * GS_GO * 4));
                CK(cudaLaunchCooperativeKernel(mkl::k_mk_cycle, dim3(nsm), dim3(NT), args, SM_TOTAL, 0));
                CK(cudaEventRecord(b));
                CK(cudaEventSynchronize(b));
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                best = std::min(best, ms);
            }
            CK(cudaEventDestroy(a));
            CK(cudaEventDestroy(b));
            fprintf(stderr, "[mk-bench] %-8s T=%d: %.1f us/launch (1 layer + barrier + launch overhead)\n", names[which], T, best * 1000);
        }
    err_host[0] = err_host[1] = 0; // (bench launches run on synthetic state)
}

void MKEngine::Impl::logits_alloc() {
    if (hb.logits) return;
    // (hb.logits only after the kernels' copy, as set_penalty's counts: a failed copy leaves both unset)
    decltype(hb.logits) lg = dalloc<float>((size_t) MAXT * VOCAB);
    CK(mkl::set_cBs(&lg, sizeof(lg), live_view * sizeof(Bufs) + offsetof(Bufs, logits)));
    hb.logits = lg;
    mem_mark("scoring logits");
}

void MKEngine::Impl::kv_emu_parse(const std::string & s) {
#if MK_KV_EMU
    for (int w = 0; w < 2; w++)
        for (int q = 0; q < N_ATT_SLOTS; q++) hb.kvemu[w][q] = 0;
    hb.kvemu_sink = 0;
    hb.kvemu_win = 0;
    demoted = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string tok = s.substr(i, j - i);
        i = j + 1;
        if (tok.empty()) continue;
        if (tok.compare(0, 5, "sink=") == 0) {
            hb.kvemu_sink = std::stoi(tok.substr(5));
            continue;
        }
        if (tok.compare(0, 4, "win=") == 0) {
            hb.kvemu_win = std::stoi(tok.substr(4));
            continue;
        }
        const size_t e = tok.find('=');
        if (e == std::string::npos || e == 0 || !strchr("KV*", tok[0])) throw std::runtime_error("MK_KV_EMU_SPEC: bad item " + tok);
        const std::string sl = tok.substr(1, e - 1), md = tok.substr(e + 1);
        int bits = 0, mode = 0;
        size_t k = 0;
        while (k < md.size() && isdigit((unsigned char) md[k])) bits = 10 * bits + (md[k++] - '0');
        for (; k < md.size(); k++) {
            if (md[k] == 'r') mode |= 16;
            else if (md[k] == 'a') mode |= 32;
            else if (md[k] == 'l') mode |= 64;
            else if (md[k] == 'n') mode |= 128;
            else if (md[k] == 's') mode |= 256 | 16;
            else if (md[k] == 't') mode |= 2048 | 256 | 16;
            else if (md[k] == 'T') mode |= 4096 | 256 | 16;
            else throw std::runtime_error("MK_KV_EMU_SPEC: bad mode " + md);
        }
        if (bits < 2 || bits > 8) throw std::runtime_error("MK_KV_EMU_SPEC: bits must be 2..8 in " + tok);
        if ((mode & 64) && (bits > 6 || (mode & 32))) throw std::runtime_error("MK_KV_EMU_SPEC: l needs 2..6 bits and no a: " + tok);
        if ((mode & (2048 | 4096)) && (mode & (32 | 64 | 128))) throw std::runtime_error("MK_KV_EMU_SPEC: t / T take no a, l, n: " + tok);
        mode |= bits;
        const bool all = sl.empty() || sl == "*";
        const int slot = all ? -1 : std::stoi(sl);
        if (!all && (slot < 0 || slot >= N_ATT_SLOTS)) throw std::runtime_error("MK_KV_EMU_SPEC: bad slot in " + tok);
        for (int w = 0; w < 2; w++)
            if (tok[0] == '*' || tok[0] == "KV"[w])
                for (int q = 0; q < kv_slots; q++) // (no MTP block: its slot stays 0, not allocated)
                    if (all || q == slot) hb.kvemu[w][q] = mode == 8 ? 0 : mode;
    }
    fprintf(stderr, "[mk] MK_KV_EMU_SPEC %s: K", s.c_str());
    for (int q = 0; q < N_ATT_SLOTS; q++) fprintf(stderr, " %d", hb.kvemu[0][q]);
    fprintf(stderr, " | V");
    for (int q = 0; q < N_ATT_SLOTS; q++) fprintf(stderr, " %d", hb.kvemu[1][q]);
    fprintf(stderr, " | sink %d win %d\n", hb.kvemu_sink, hb.kvemu_win);
    if (!hb.kvq8) throw std::runtime_error("MK_KV_EMU_SPEC needs the q8 KV cache (--kv q8)");
    for (int w = 0; w < 2; w++)
        for (int q = 0; q < N_ATT_SLOTS; q++)
            if (hb.kvb[w][q] != 8 || hb.kvr[q] || hb.kvrv[q] || hb.kvrp[w][q]) // (kv_store_emu writes no MK_KV_WIN ring rows)
                throw std::runtime_error("MK_KV_EMU_SPEC needs an all-q8 cache (no MK_KV, no MK_KV_WIN rings)");
#else
    (void) s;
    throw std::runtime_error("MK_KV_EMU_SPEC needs a build with -DMK_KV_EMU=1");
#endif
}

void MKEngine::Impl::set_kv_emu(const std::string & spec) { // between sequences (no kernel in flight): new spec, cB re-uploaded
    kv_emu_parse(spec);
#if MK_KV_EMU
    CK(cudaDeviceSynchronize());
    CK(mkl::set_cBs(&hb, sizeof(Bufs), live_view * sizeof(Bufs)));
#endif
}

void MKEngine::Impl::kv_demote_to(int upto) { // demote everything older than `upto` (positions demoted .. upto - 1)
#if MK_KV_EMU
    if (hb.kvemu_win <= 0 || upto <= demoted) return;
    CK(cudaDeviceSynchronize());
    mkl::k_kv_demote(demoted, upto);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    demoted = upto;
#else
    (void) upto;
#endif
}

void MKEngine::Impl::set_penalty(float pres, float freq) {
    // (|value| <= 1e30: freq times a token's count, up to 65535, stays a finite fp32 shift of its logit)
    if (!(std::fabs(pres) <= 1e30f) || !(std::fabs(freq) <= 1e30f))
        throw std::runtime_error("penalties must be finite numbers of at most 1e30");
    if ((pres != 0.f || freq != 0.f) && !hb.pcnt) { // (a sequence without counts: the load allocates the engine's own)
        // (hb.pcnt only after the kernels' copy: a failed copy leaves both unset, and the next call retries)
        decltype(hb.pcnt) pc = dalloc<unsigned short>(VOCAB, DA_INIT0); // (the first response's counts: these zeros)
        CK(mkl::set_cBs(&pc, sizeof(pc), live_view * sizeof(Bufs) + offsetof(Bufs, pcnt)));
        hb.pcnt = pc;
        mem_mark("penalty counts");
    }
    pen_pres = pres;
    pen_freq = freq;
}

void MKEngine::Impl::pcnt_clear() {
    if (!pcnt_dirty) return;
    CK(cudaMemsetAsync(hb.pcnt, 0, (size_t) VOCAB * sizeof(unsigned short)));
    pcnt_dirty = false;
}

void MKEngine::Impl::pcnt_recount() {
    if (!pcnt_dirty) return;
    std::vector<unsigned short> n(VOCAB, 0);
    for (size_t i = (size_t) std::max(resp0, 0); i < seq.size(); i++)
        if (n[seq[i]] < 0xffff) n[seq[i]]++;
    CK(cudaMemcpy(hb.pcnt, n.data(), n.size() * sizeof(unsigned short), cudaMemcpyHostToDevice));
}

void MKEngine::Impl::reset() {
    ck_rs_slot = -1;   // (a restore not issued yet is moot)
    ck_wait_restore(); // (an issued one still writes the state)
    ck_guard_state();
    // (a prefill cut short by an error leaves staged checkpoint copies reading hp.xm and ring snapshots reading the KV
    // window rings on ck_sv, which an end save's scratch copies and a state file's load do not wait for)
    stg_drain();
    ring_snap_guard();
    kv_top = 0; // (MK_KV_WIN: every position is rewritten before it is read; the ring needs nothing)
    CK(cudaMemset(hb.dstate, 0, sizeof(float) * (size_t) 48 * NVH * 128 * 128));
    CK(cudaMemset(hb.h_hist, 0, sizeof(float) * (size_t) H_RING * D));
    memset(&hctl, 0, sizeof(hctl));
    CK(cudaMemcpy(hb.ctl, &hctl, sizeof(Ctl), cudaMemcpyHostToDevice));
    CK(cudaMemset(hb.cnt, 0, 16));
    stale_replay = stale_pcnt = live_void = false;
}


MKEngine::MKEngine(const std::string & path, int ctx, int n_draft, const std::string & draft_vocab, int kv_mode,
                   const std::string & mtp)
    : p_(nullptr), n_draft_(n_draft) {
    if (n_draft < 0 || n_draft > MAXD - 1) throw std::runtime_error("n_draft must be in [0, " + std::to_string(MAXD - 1) + "]");
    if (ctx < 1) throw std::runtime_error("context of " + std::to_string(ctx) + " positions (-c): expected at least 1");
    if (mkl::abi_sig() != mk_abi_sig())
        throw std::runtime_error("engine build: a device object (qwen38_mk.cu, qwen38_slots.cu) was compiled with other settings than the host files: rebuild all");
    const char * pol = getenv("MK_POLICY");
    int dq4 = -1;
    try { // (a typing error is refused here, before the weights load)
        if (pol) Impl::policy_parse(pol, dq4);
    } catch (const std::runtime_error & e) {
        throw std::runtime_error(std::string("MK_POLICY: ") + e.what());
    }
    p_ = new Impl(path, ctx, n_draft, draft_vocab, kv_mode, mtp);
    struct DeleteOnThrow { // (~MKEngine does not run for a constructor that throws: a CUDA error, a bad MK_COPY_ORACLE)
        Impl *& p;
        int n0;
        ~DeleteOnThrow() {
            if (std::uncaught_exceptions() <= n0) return;
            delete p;
            p = nullptr;
        }
    } delete_on_throw{p_, std::uncaught_exceptions()};
    n_draft = n_draft_ = p_->n_draft_cap; // (0 without an MTP block)
#if MK_MAXD > 8
    if (n_draft > MAXT - 1) {
        const std::string why = p_->deep_why();
        if (!why.empty()) throw std::runtime_error("n_draft > " + std::to_string(MAXT - 1) + " (the deep pass) needs " + why);
    }
#endif
    // the wide pass (T >= 6) runs the pipelined q8-cache decode attention only (attn_core<T > 5>: attn_core_w48q, or
    // attn_core_w48m for the low-bit MK_KV sides)
    if (n_draft > 4 && !p_->hb.kvq8) throw std::runtime_error("n_draft > 4 needs the q8 KV cache (--kv q8)");
    reset();
    if (pol) set_policy(pol);
    if (const char * f = getenv("MK_COPY_ORACLE"); f && *f) p_->cp_orc = copy_oracle_load(f, VOCAB);
#if MK_SPEC_LOG
    if (const char * f = getenv("MK_SPEC_LOG_FILE")) p_->slog = fopen(f, "a");
#endif
}

// set_policy's values: the whole value (spaces after it aside) a base-10 integer / a finite number in [lo, hi], else an
// error naming the item and what it takes
static bool pol_end_ok(const char * s, const char * end) {
    if (end == s) return false;
    for (; *end; end++)
        if (!isspace((unsigned char) *end)) return false;
    return true;
}
static int pol_int(const std::string & k, const std::string & v, long lo, long hi, const char * takes) {
    errno = 0;
    char * end = nullptr;
    const long x = strtol(v.c_str(), &end, 10);
    if (!pol_end_ok(v.c_str(), end) || errno == ERANGE || x < lo || x > hi)
        throw std::runtime_error("policy: " + k + "=" + v + ": expected " + takes);
    return (int) x;
}
static float pol_num(const std::string & k, const std::string & v, float lo, float hi, const char * takes) {
    errno = 0;
    char * end = nullptr;
    const float x = strtof(v.c_str(), &end); // (as std::stof)
    if (!pol_end_ok(v.c_str(), end) || errno == ERANGE || !(x >= lo && x <= hi))
        throw std::runtime_error("policy: " + k + "=" + v + ": expected " + takes);
    return x;
}

// "key=value,...": depth=0|1|2 (see Impl::Policy), dmin=N; on-device early stop (Launch::gate_*): drop=F,
// stop=F (every draft), dropK=F / stopK=F (draft K = 1 .. MAXD - 1), chain=0|1; h1=0|1 (sampled drafts when
// sampling); dq4=0|1 (the draft head without the sketch reads lm_head / its Q4_K copy, made at the first 1; kept until changed);
// droplast=F (the deepest draft), dctx=N (from position N on at most 4 drafts),
// chain=2 (sampled drafts: the chain multiplies each drafted token's probability under q' instead of the top-1's);
// g7=0|1 (the depth > 5 gates, Impl::Policy); dstop=F, tier=F (the deep chain's, Impl::Policy);
// blk=0|1, bstop=F, reuse=0|1 (block verification of sampled drafts, its one gate, its rejected rows, Impl::Policy);
// lookup drafts: copy=0|1, cmin=N (4 .. 64), cmiss=N (0 .. 16), cmax=N (4 .. 256), ctail=N (0 .. MAXD - 1), cwide=0|1;
// draft vocabulary: newest=0|1, feed=N (0 .. 32), see Impl::Policy;
// parallel slots: lwide=0|1, lblk=2|3|4|5, see Impl::Policy;
// forms of the decode kernel with the same bits: tune=N (the sum of TUNE_* bits), mix8=N, mix5=N (all-q8 K / V layers past
// position N run the low-bit layers' attention: 8-row launches, launches of up to 5 rows), mtp1=0|1 (the draft head's passes
// run one row from the attention on);
// the draft head's attention (other drafts, the same output; needs mtp1): dlist=N (0 .. MA_PICK), dlfrom=N, see Impl::Policy;
// dsk=0|1, msk=0|1: the draft head, the main head without / with the 1-bit sketch of output.weight (other drafts, the same replies);
// msk=2: the main head with it and without, every row compared (the counts to stderr when msk changes and at the end);
// loud=0|1: decode rounds the loud channel with its neighbours, or keeps it exact (other bits; with MK_LOUD's columns only);
// "" = defaults. A malformed or out-of-range value is refused, with nothing applied (dq4 too)
void MKEngine::set_policy(const std::string & spec) {
    int dq4 = -1; // (applied once every item is read)
    const Impl::Policy pol = Impl::policy_parse(spec, dq4);
    if (p_->hb.att_i8 && ((pol.mix8 != INT_MAX && pol.mix8 != Impl::Policy{}.mix8) || pol.mix5 != INT_MAX))
        throw std::runtime_error("policy mix8 / mix5: not with MK_ATT_I8");
    if (dq4 >= 0) p_->set_draft_q4(dq4);
    p_->set_tune(pol);
    p_->pol = pol;
}

void MKEngine::Impl::set_tune(const Policy & p) {
    // mtp_attn reads the quantized cache with fp16 queries, whole or by its list; the score table holds MA_TILES tiles, and a
    // list needs its tiles in front of the newest MA_NEW positions
    int rows = hb.ctx, win = hb.mtp_win; // (a slot alone in a launch drafts by the list too; the window: the own sequence's)
    for (const Lane & l : lanes) rows = std::max(rows, l.hb.ctx), win = std::max(win, l.hb.mtp_win);
    const int mtp1 = p.mtp1 && hb.kvq8 && !hb.att_i8 && win <= 0 && !MK_KV_EMU;
    const int dl_n = mtp1 && rows <= MA_TILES * ATP ? p.dlist : 0, dl_from = std::max(p.dlfrom, dl_n ? dl_n * ATP + MA_NEW : 0);
    if (const int sd = sk_on(p); sd != hw.sk_draft) {
        hw.sk_draft = sd;
        CK(mkl::set_cW(&hw.sk_draft, sizeof(int), offsetof(ModelW, sk_draft)));
    }
    if (const int sm = sk_main_on(p); sm != hw.sk_main) {
        if (hw.sk_main == 2) sk_report();
        hw.sk_main = sm;
        CK(mkl::set_cW(&hw.sk_main, sizeof(int), offsetof(ModelW, sk_main)));
    }
    if (set_loud(p.loud)) CK(mkl::set_cW(&hw.L, sizeof(hw.L), offsetof(ModelW, L)));
    // (MK_ATT_I8's int8 queries give other bits than the low-bit layers' attention: there the default is off)
    const int mix8 = hb.att_i8 && p.mix8 == Policy{}.mix8 ? INT_MAX : p.mix8;
    if (p.tune == hw.tune && mix8 == hw.mix8 && p.mix5 == hw.mix5 && mtp1 == hw.mtp1 && dl_n == hw.dl_n && dl_from == hw.dl_from) return;
    hw.tune = p.tune, hw.mix8 = mix8, hw.mix5 = p.mix5;
    hw.mtp1 = mtp1, hw.dl_n = dl_n, hw.dl_from = dl_from;
    static_assert(offsetof(ModelW, dl_from) == offsetof(ModelW, tune) + 5 * sizeof(int), "one copy of the six");
    CK(mkl::set_cW(&hw.tune, 6 * sizeof(int), offsetof(ModelW, tune)));
}

auto MKEngine::Impl::policy_parse(const std::string & spec, int & dq4) -> Policy {
    Policy pol;
    float dk[MAXD - 1], sk[MAXD - 1]; // per-draft overrides
    for (int j = 0; j < MAXD - 1; j++) dk[j] = sk[j] = -1.f;
    const auto gate = [](const std::string & k, const std::string & v) {
        return pol_num(k, v, 0.f, std::numeric_limits<float>::max(), "a number >= 0");
    };
    auto draft_key = [](const std::string & k) { // dropK / stopK: K (1 .. MAXD - 1), else 0
        if (k.size() < 5 || k.size() > 6 || (k.compare(0, 4, "drop") != 0 && k.compare(0, 4, "stop") != 0)) return 0;
        int K = 0;
        for (size_t i = 4; i < k.size(); i++) {
            if (k[i] < '0' || k[i] > '9') return 0;
            K = 10 * K + (k[i] - '0');
        }
        return K >= 1 && K <= MAXD - 1 ? K : 0;
    };
    size_t i = 0;
    while (i < spec.size()) {
        size_t j = spec.find(',', i);
        if (j == std::string::npos) j = spec.size();
        const std::string kv = spec.substr(i, j - i);
        i = j + 1;
        if (kv.empty()) continue;
        const size_t e = kv.find('=');
        if (e == std::string::npos) throw std::runtime_error("policy: expected key=value, got " + kv);
        const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
        const int dkey = draft_key(k);
        if (k == "drop" || k == "stop" || dkey)
            pol.g7 = 0; // explicit gates replace the depth > 5 defaults
        if (k == "depth") pol.depth = pol_int(k, v, 0, 2, "0, 1 or 2");
        else if (k == "dmin") pol.dmin = pol_int(k, v, 0, INT_MAX, "an integer >= 0");
        else if (k == "drop") for (float & x : pol.gate_drop) x = gate(k, v);
        else if (k == "stop") for (float & x : pol.gate_stop) x = gate(k, v);
        else if (dkey) // dropK / stopK: draft K alone (e.g. drop4: the T = 5 verify row)
            (k[0] == 'd' ? dk : sk)[dkey - 1] = gate(k, v);
        else if (k == "droplast") pol.drop_last = gate(k, v), pol.g7 = 0; // the deepest draft (k = n_draft - 1)
        else if (k == "g7") pol.g7 = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "dstop") pol.dstop = gate(k, v); // (deep chain: g7's stop past draft 7)
        else if (k == "tier") pol.tier = gate(k, v);   // (deep chain: Policy::tier, 0 = always verify every draft)
        else if (k == "dctx") pol.dctx = pol_int(k, v, 0, INT_MAX, "a position >= 0"); // from position dctx on: at most 4 drafts
        else if (k == "chain") pol.gate_chain = pol_int(k, v, 0, 2, "0, 1 or 2");
        else if (k == "h1") pol.h1 = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "blk") pol.blk = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "bstop") pol.bstop = gate(k, v);
        else if (k == "reuse") pol.reuse = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "mtpq") throw std::runtime_error("policy mtpq was removed: the MTP block is always re-quantised to Q4_K");
        else if (k == "dq4") dq4 = pol_int(k, v, 0, 1, "0 or 1"); // from the next launch
        else if (k == "copy") pol.copy = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "cmin") pol.cmin = pol_int(k, v, 4, 64, "an integer from 4 to 64");
        else if (k == "cmiss") pol.cmiss = pol_int(k, v, 0, 16, "an integer from 0 to 16");
        else if (k == "cmax") pol.cmax = pol_int(k, v, 4, 256, "an integer from 4 to 256");
        else if (k == "ctail")
            pol.ctail = pol_int(k, v, 0, MAXD - 1, MAXD > MAXT ? "an integer from 0 to 15" : "an integer from 0 to 7");
        else if (k == "cwide") pol.cwide = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "newest") pol.newest = pol_int(k, v, 0, 1, "0 or 1"); // (from the next prefill)
        else if (k == "feed") pol.feed = pol_int(k, v, 0, TOPK_MAX, "an integer from 0 to 32");
        else if (k == "lwide") pol.lwide = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "lblk") pol.lblk = pol_int(k, v, 2, 5, "an integer from 2 to 5");
        else if (k == "dsk") pol.dsk = pol_int(k, v, 0, 1, "0 or 1"); // (without a sketch, MK_DRAFT_SK=0 or no draft vocabulary: no effect)
        else if (k == "msk") pol.msk = pol_int(k, v, 0, 2, "0, 1 or 2"); // (no effect while the head has no table)
        else if (k == "loud") pol.loud = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "tune") pol.tune = pol_int(k, v, 0, TUNE_ALL, "an integer from 0 to 7");
        else if (k == "mix8") pol.mix8 = pol_int(k, v, 0, INT_MAX, "a position >= 0");
        else if (k == "mix5") pol.mix5 = pol_int(k, v, 0, INT_MAX, "a position >= 0");
        else if (k == "mtp1") pol.mtp1 = pol_int(k, v, 0, 1, "0 or 1");
        else if (k == "dlist") pol.dlist = pol_int(k, v, 0, MA_PICK, "an integer from 0 to 606");
        else if (k == "dlfrom") pol.dlfrom = pol_int(k, v, 0, INT_MAX, "a position >= 0");
        else throw std::runtime_error("policy: unknown key " + k);
    }
    for (int j = 0; j < MAXD - 1; j++) {
        if (dk[j] >= 0.f) pol.gate_drop[j] = dk[j];
        if (sk[j] >= 0.f) pol.gate_stop[j] = sk[j];
    }
    return pol;
}

MKEngine::~MKEngine() { delete p_; }

void MKEngine::bench_phases() {
    p_->own_live();
    p_->bench();
}

void MKEngine::set_penalty(float presence, float frequency) {
    p_->own_live();
    p_->set_penalty(presence, frequency);
}

void MKEngine::set_kv_emu(const std::string & spec) {
    p_->own_live();
    p_->set_kv_emu(spec);
}

void MKEngine::reset() {
    p_->own_live();
    p_->pcnt_clear();
    p_->reset();
    p_->demoted = 0;
    p_->seq.clear();
    p_->cix.clear();
    p_->spans_cut(0);
    for (auto & k : p_->ck) k.pos = -1;
    p_->dv_reset();
    if (p_->live < 0) stats = MKStats(); // (the own sequence's: a slot's reset, in slot_begin, leaves them)
}

void MKEngine::cancel(bool on) { p_->pf_cancel.store(on ? 1 : 0); }

void MKEngine::prefill_progress(int * done, int * total) const {
    const int a = p_->pf_from.load(), b = p_->pf_to.load(), q = p_->pf_pos.load();
    *total = std::max(b - a, 0);
    *done = std::min(std::max(q - a, 0), *total);
}

int MKEngine::position() const {
    const Impl::OwnPeek own(*p_);
    return p_->hctl.n;
}

void MKEngine::set_n_draft(int n) {
    p_->own_live();
    if (!p_->has_mtp && n > 0) { // (no MTP block: depth 0, a notice once)
        static std::atomic<bool> told{false};
        if (!told.exchange(true) && mk_verbose()) fprintf(stderr, "[mk] n_draft %d -> 0 (no MTP layer)\n", n);
        n = 0;
    }
    if (n < 0 || n > p_->n_draft_cap)
        throw std::runtime_error("set_n_draft: 0 .. " + std::to_string(p_->n_draft_cap) + " (the engine's construction depth)");
    p_->n_draft_max = p_->ndraft = n;
    p_->nd_avail = std::min(p_->nd_avail, n); // (the drafts the last launch made, not more: tok[] / dq past them are stale)
    n_draft_ = n;
}

int MKEngine::prefill_state(const std::vector<int> & tokens, const std::string & dir, int * how) {
    p_->own_live();
    if (dir.empty()) throw std::runtime_error("prefill_state: no directory");
    struct Clear {
        Impl * p;
        ~Clear() { p->st_dir.clear(); }
    } clear{p_};
    p_->st_dir = dir;
    p_->st_how = 0;
    const int r = prefill(tokens);
    if (how) *how = p_->st_how;
    return r;
}

// The tokens a C API call feeds into a running reply (mk_feed, mk_slot_feed), null for every other call. capi.cpp and
// lanes.cu declare them too: as an argument of prefill they would be in qwen38_mk.h, which the device object is built from.
// len: the positions of the sequence a slot's feed goes on from (the own sequence's is truncated by the call)
namespace mkfeed {
const std::vector<int> *& toks() {
    thread_local const std::vector<int> * v = nullptr;
    return v;
}
int & len() {
    thread_local int v = 0;
    return v;
}
} // namespace mkfeed

int MKEngine::prefill(const std::vector<int> & tokens, int ck_at) {
    p_->own_live();
    return prefill(tokens, ck_at >= 0 ? std::vector<int>{ck_at} : std::vector<int>{}, ck_at);
}

int MKEngine::prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact) {
    p_->own_live();
    return prefill(tokens, cks_in, ck_exact, {});
}

int MKEngine::prefill(const std::vector<int> & tokens, const std::vector<int> & cks_in, int ck_exact,
                      const std::vector<MKImage> & images_in) try {
    p_->own_live();
    struct ClearCancel { // (MKEngine::cancel is for this call, also when it refuses the prompt)
        Impl * p;
        ~ClearCancel() { p->pf_cancel.store(0); }
    } clear_cancel{p_};
    p_->pf_dirty = false;
    struct PinClear { // (ck_pin's requests are for this call only, whatever happens to it)
        Impl * p;
        ~PinClear() { p->pin_req.clear(); }
    } pin_clear{p_};
    if (tokens.empty()) throw std::runtime_error("empty prompt");
    p_->live_ok("prefill");
    check_ids(tokens, p_->seq.size());
    std::vector<int> cks = cks_in;
    if (p_->exact && ck_exact >= 0) { // MK_EXACT: on the scan grid like the others (a side scan's state is not on it)
        cks.push_back(ck_exact);
        ck_exact = -1;
    }
    Ctl & c = p_->hctl;
    CK(cudaMemcpy(&c, p_->hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
    std::vector<int> & seq = p_->seq;
    if (seq.size() + tokens.size() + 8 > (size_t) p_->ctx) throw std::runtime_error("prompt exceeds context");
    // Everything from the committed delta-net position on is fed: on a continued sequence that is
    // the last emitted token (not yet processed) and any accepted drafts not yet folded into the
    // recurrent state, followed by the new tokens.  Their KV / MTP rows are simply rewritten.
    const int n0 = c.dn_c;
    const int s0 = (int) seq.size(), end = s0 + (int) tokens.size(); // this prompt's positions: s0 .. end - 1
    const char * mode = getenv("MK_PREFILL");
    // a feed goes on in the running reply: the megakernel's rows, whose bits do not depend on where they start (the
    // committed position, which follows from the drafts the last cycle accepted), the reply's penalty counts, no checkpoint
    const bool feeds = mkfeed::toks() != nullptr;
    const bool batched = !feeds && !(mode && std::string(mode) == "mk");
    const bool rows_only = p_->pf_mid && batched; // (returns -1: no output token)
    // Images, checked before anything changes. The spans after this prompt: the earlier ones before n0, then these.
    // An earlier span cut by n0 (a rewind to a checkpoint inside it) must come again (same position and grid): its rows
    // from n0 on are fed from it.
    using Span = Impl::Span;
    std::vector<Span> nsp;
    const Span * cut = nullptr;
    for (const Span & s : p_->spans)
        if (s.pos + s.n() <= n0) nsp.push_back(s);
        else if (s.pos < n0) cut = &s;
    std::vector<MKImage> images = images_in;
    std::sort(images.begin(), images.end(), [](const MKImage & a, const MKImage & b) { return a.pos < b.pos; });
    std::vector<int> erow; // the batched part's image rows (positions n0 .. end - 2): emb_src indices, -1: token_embd
    struct EmbClear { // (emb_src points into the caller's images: for this call only)
        Impl * p;
        ~EmbClear() { p->emb_src.clear(); }
    } emb_clear{p_};
    if (!images.empty() || cut) {
        if (!batched || end - n0 < 2 || !p_->st_dir.empty())
            throw std::runtime_error("images need the batched prefill (not MK_PREFILL=mk, not prefill_state)");
        p_->rope_own_check();
        bool cut_ok = false;
        int prev = nsp.empty() ? 0 : nsp.back().pos + nsp.back().n();
        size_t rows = 0;
        for (const MKImage & m : images) {
            if (m.nx <= 0 || m.ny <= 0 || !m.embd) throw std::runtime_error("image: empty grid or no embedding rows");
            if (m.pos < prev) throw std::runtime_error("images overlap, or one starts inside an earlier one");
            if (m.pos + (long long) m.nx * m.ny > end - 1)
                throw std::runtime_error("an image must end before the prompt's last token");
            const int n = m.nx * m.ny; // (no overflow: checked against the prompt's end)
            if (m.pos < s0) { // continues the span cut by n0
                if (!cut || cut->pos != m.pos || cut->nx != m.nx || cut->ny != m.ny)
                    throw std::runtime_error("image at " + std::to_string(m.pos) + " starts before this prompt (" + std::to_string(s0) +
                                             ") and is not the image the sequence was rewound into");
                cut_ok = true;
            }
            nsp.push_back({m.pos, m.nx, m.ny});
            rows += (size_t) (m.pos + n - std::max(m.pos, n0));
            prev = m.pos + n;
        }
        if (cut && !cut_ok)
            throw std::runtime_error("the sequence was rewound to " + std::to_string(n0) + ", inside the image at " +
                                     std::to_string(cut->pos) + ": pass that image again");
        // (the first image: 29-64 MiB that text alone never needs. No memory for them refuses this prompt; in rope_sync,
        // below, it would cost the sequence)
        if (p_->rope_base.empty()) p_->rope_base = Impl::rope_table(p_->hb.ctx);
        p_->emb_reserve();
        p_->emb_src.assign(rows, nullptr);
        erow.assign((size_t) (end - (rows_only ? 0 : 1) - n0), -1); // (a row per position of the batched part)
        size_t r = 0;
        for (const MKImage & m : images) {
            const int a = std::max(m.pos, n0), n = m.pos + m.nx * m.ny - a;
            for (int q = 0; q < n; q++) {
                p_->emb_src[r + q] = m.embd + (size_t) (a - m.pos + q) * D;
                erow[(size_t) (a - n0 + q)] = (int) (r + q);
            }
            r += n;
        }
    }
    // the checkpoints the batched part saves on its way: their positions, pool slots (-1: dropped) and pin requests
    std::vector<int> want, slot;
    std::vector<char> wpin;
    auto cks_saved = [&](int upto) { // (those at positions <= upto are complete: the state after position want[k] - 1)
        for (size_t k = 0; k < want.size(); k++) {
            if (slot[k] < 0 || want[k] > upto) continue;
            Impl::CkSlot & s = p_->ck[slot[k]];
            s.ctl = c;
            s.ctl.dn_c = s.ctl.mtp_valid = want[k];
            s.pos = want[k];
            s.pin = false;
            if (wpin[k]) p_->pin_set(slot[k], p_->pin_stamp);
        }
    };
    // MKEngine::cancel: the batched part stopped at a chunk boundary (pf_stop), its chunks before that are done.
    // MK_EXACT, from the scan grid: the device holds what a prefill of the positions before pf_stop leaves (the same
    // launches), so they stay as after rows_only's end, with the checkpoints up to there and one at pf_stop, where a prompt
    // that continues them resumes (a parallel slot goes on from its state: none).
    // Otherwise the rows depend on where their prefill ends, so nothing of this call may count as processed. The
    // checkpoints it saved or evicted are dropped, the last earlier one is restored (KV rows before it were never
    // rewritten; without one: a reset), the draft vocabulary and the image spans go back to their state before the call.
    const std::vector<Span> spans0 = p_->spans;
    std::vector<int> ck0;
    for (const auto & k : p_->ck) ck0.push_back(k.pos);
    auto stop_if_cancelled = [&] {
        if (!p_->pf_cancelled) return;
        p_->pf_cancelled = false;
        const std::string what = "prefill of positions " + std::to_string(n0) + ".." + std::to_string(end - 1) + " cancelled at " +
                                 std::to_string(p_->pf_stop) + "; the sequence ";
        if (p_->exact && p_->pf_stop % 32 == 0) {
            const int at = p_->pf_stop;
            cks_saved(at);
            seq.resize((size_t) at);
            p_->cix.cut(at);
            p_->spans_cut(at);
            p_->dv_rebuild(at, p_->spans); // (as a fresh prefill of seq[0, at) has it)
            c.n = c.dn_c = c.mtp_valid = at;
            CK(cudaMemcpy(p_->hb.ctl, &c, sizeof(Ctl), cudaMemcpyHostToDevice));
            if (p_->live < 0 && p_->ck_find(at) < 0) {
                const int si = p_->ck_assign({at}, at, at)[0];
                if (si >= 0) p_->ck_save_end(si, true);
            }
            throw MKCancelled(what + "keeps the positions before that");
        }
        int best = -1;
        for (size_t k = 0; k < p_->ck.size(); k++) {
            Impl::CkSlot & s = p_->ck[k];
            if (s.pos != ck0[k]) s.pos = -1;
            else if (s.pos >= 0 && (best < 0 || s.pos > p_->ck[best].pos)) best = (int) k;
        }
        p_->spans = spans0;
        const int back = best >= 0 ? p_->ck[best].pos : 0;
        if (best >= 0) {
            p_->ck_restore(best);
            p_->spans_cut(back);
            p_->dv_rebuild(back, p_->spans); // (as a fresh prefill of seq[0, back) has it)
        } else {
            reset();
        }
        throw MKCancelled(what + "is back at position " + std::to_string(back));
    };
    if (!feeds) p_->pcnt_clear(); // a new response: the penalties count its generated tokens only
    if (p_->fault_at && ++p_->fault_seen == p_->fault_at) p_->fault_now = true;
    p_->pf_dirty = true;
    seq.insert(seq.end(), tokens.begin(), tokens.end());
    if (feeds) p_->pcnt_recount(); // (the launches counted the tokens the truncate dropped, and not the ones fed)
    else p_->resp0 = end;
    p_->lend_fed(n0, end, batched);
    p_->dv_rebuild(end, nsp);
    p_->spans = nsp;
    p_->rope_sync();
    const int * er = erow.empty() ? nullptr : erow.data();
    const std::vector<int> feed(seq.begin() + n0, seq.end());
    c.mtp_valid = std::min(c.mtp_valid, n0);
    size_t i = 0;
    // a checkpoint at the end of the prompt, unless ck_exact is inside the batched part or ends it
    bool end_save = !p_->exact && !feeds;
    { // prefill_progress: this call's batched part (an empty range while it is set: total 0)
        const int to = rows_only ? n0 + (int) feed.size() : batched && feed.size() >= 2 ? n0 + (int) feed.size() - 1 : n0;
        p_->pf_to.store(n0);
        p_->pf_from.store(n0);
        p_->pf_pos.store(n0);
        p_->pf_to.store(to);
    }
    if (batched && (feed.size() >= 2 || rows_only)) {
        if (p_->exact && n0 % 32 != 0 && !p_->exact_off_grid) {
            p_->exact_off_grid = true;
            fprintf(stderr, "[mk] warning: MK_EXACT: a prefill from position %d, off the 32-token scan grid: its rows depend on "
                            "where it starts (not exact)\n", n0);
        }
        // all but the last token in batched kernels; the last one goes through the megakernel,
        // which produces the first output token and the MTP drafts (rows_only: every token in batched kernels)
        const std::vector<int> head(feed.begin(), feed.end() - (rows_only ? 0 : 1));
        const int hend = n0 + (int) head.size(); // the batched part: positions n0 .. hend - 1
        end_save = !p_->exact && !(ck_exact > n0 && ck_exact < hend); // (MK_EXACT: no megakernel state in checkpoints)
        // post-prefill state file (prefill_state): the batched part's result restored from the file, or computed and saved
        const bool st = !p_->st_dir.empty() && n0 == 0 && cks.empty() && ck_exact < 0;
        std::string st_path, st_key;
        if (st) p_->st_name(head, st_path, st_key);
        if (st && p_->st_load(st_path, st_key, hend)) {
            p_->st_how = 1;
        } else {
        // too few staging slots (MK_PF_CAP below 384): two pf_runs around ck_exact, other positions ignored (MK_EXACT:
        // its ck_exact joined cks, so no checkpoint is saved inside the prompt)
        if (p_->stg_n < 2) {
            if (ck_exact > n0 && ck_exact < hend) {
                p_->pf_run(std::vector<int>(head.begin(), head.begin() + (ck_exact - n0)), n0, nullptr, nullptr, 0, nullptr, er);
                stop_if_cancelled();
                c.dn_c = ck_exact;
                c.mtp_valid = c.dn_c;
                CK(cudaMemcpy(p_->hb.ctl, &c, sizeof(Ctl), cudaMemcpyHostToDevice));
                const int si = p_->ck_assign({ck_exact}, ck_exact, (int) seq.size())[0];
                if (si >= 0) p_->ck_save_end(si);
                p_->pf_run(std::vector<int>(head.begin() + (ck_exact - n0), head.end()), ck_exact, nullptr, nullptr, 0, nullptr,
                           er ? er + (ck_exact - n0) : nullptr);
                stop_if_cancelled();
            } else {
                p_->pf_run(head, n0, nullptr, nullptr, 0, nullptr, er);
                stop_if_cancelled();
            }
        } else {
            std::vector<int> pins; // (pin requests no checkpoint covers yet: this prefill saves them)
            for (int P : p_->pin_req)
                if (p_->pin_slot(P) < 0) pins.push_back(P);
            want = p_->ck_positions(cks, ck_exact, n0, hend, pins, &wpin);
            slot = p_->ck_assign(want, ck_exact, (int) seq.size(), wpin);
            std::vector<Impl::Snap> snaps;
            for (size_t k = 0; k < want.size(); k++)
                if (slot[k] >= 0) snaps.push_back({want[k], slot[k]});
            const auto t0 = std::chrono::steady_clock::now();
            p_->pf_run(head, n0, nullptr, nullptr, 0, &snaps, er);
            stop_if_cancelled();
            cks_saved(hend);
            if (p_->memlog && !snaps.empty()) {
                fprintf(stderr, "[mk-mem] prefill %d..%d with %zu checkpoints (", n0, hend, snaps.size());
                for (const auto & q : snaps) fprintf(stderr, " %d%s", q.pos, p_->ck[q.slot].pin ? " (pinned)" : "");
                fprintf(stderr, " ) in %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        if (st) {
            p_->st_save(st_path, st_key, hend);
            p_->st_how = 2;
        }
        }
        i = head.size();
        c.dn_c = hend;
        c.mtp_valid = c.dn_c;
        // a ck_exact at the batched part's end (a slot prompt's last chunk asks for end - 1) is saved there: the end save
        // one position later would take a second slot for the same prompt (with too few staging slots it was not saved,
        // and the end save stays)
        if (end_save && ck_exact == hend && p_->ck_find(hend) >= 0) end_save = false;
    }
    if (rows_only) { // (the next chunk continues from here: its prefill reads the control block back)
        c.n = c.dn_c;
        CK(cudaMemcpy(p_->hb.ctl, &c, sizeof(Ctl), cudaMemcpyHostToDevice));
        CK(cudaGetLastError());
        return -1;
    }
    while (i < feed.size()) {
        const int T = att_cap_T(c.dn_c, (int) std::min<size_t>(MAXT_PF, feed.size() - i));
        const bool last = i + T == feed.size();
        c.n = c.dn_c;
        for (int k = 0; k < T; k++) c.tok[k] = feed[i + k];
        CK(cudaMemcpy(p_->hb.ctl, &c, sizeof(Ctl), cudaMemcpyHostToDevice));
        p_->ndraft = p_->depth_top(c.n);
        p_->launch(MODE_PREFILL, T, last ? 1 : 0);
        CK(cudaMemcpy(&c, p_->hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
        i += T;
    }
    p_->nd_avail = p_->ndraft > 0 ? std::min(p_->ndraft, c.nd_prod) : 0;
    p_->all_acc = true;
    p_->last_acc = p_->nd_avail;
    p_->cix.lvl = 0; // (lookup drafts: every reply starts at cmin, as on the same prompt sent fresh)
    p_->stale_replay = p_->stale_pcnt = false;
    CK(cudaGetLastError());
#if MK_SPEC_LOG
    p_->slog_drafts();
#endif
    if (end_save && !p_->pf_mid && p_->ck_find(c.dn_c) < 0) {
        const int si = p_->ck_assign({c.dn_c}, c.dn_c, c.dn_c)[0];
        if (si >= 0) p_->ck_save_end(si);
    }
    seq.push_back(c.out[0]);
#if MK_SPEC_LOG
    p_->slog_prompt(n0);
#endif
    return c.out[0];
} catch (const MKCancelled &) { // (the sequence and its state agree: stop_if_cancelled)
    throw;
} catch (const MKCudaError &) {
    throw;
} catch (const std::exception & e) {
    // another failure (std::bad_alloc, a check in pf_run) once the sequence, the draft vocabulary, the image spans, the
    // checkpoints or the device state began to change: the sequence is undefined as after a CUDA error, so it is reported
    // as one (the C API then resets it, a slot call fails its slot); before that the call changed nothing
    if (!p_->pf_dirty) throw;
    throw MKCudaError(std::string("prefill stopped part way: ") + e.what() + " (the sequence needs a reset)");
}

void MKEngine::set_sampling(float temp, float top_p, int top_k, float min_p, unsigned long long seed) {
    const Impl::OwnPeek own(*p_);
    if (!std::isfinite(temp) || !std::isfinite(top_p) || !std::isfinite(min_p))
        throw std::runtime_error("sampling: temperature, top_p and min_p must be finite");
    if (temp > 0.f && (top_k <= 0 || top_k > TOPK_MAX))
        throw std::runtime_error("sampling needs 1 <= top_k <= " + std::to_string(TOPK_MAX));
    p_->smp_temp = temp;
    p_->smp_top_p = top_p;
    p_->smp_top_k = top_k;
    p_->smp_min_p = min_p;
    p_->smp_seed = seed;
}

const std::vector<int> & MKEngine::sequence() const { return p_->own_seq(); }
int MKEngine::committed() const {
    const Impl::OwnPeek own(*p_);
    return p_->hctl.dn_c;
}
std::vector<int> MKEngine::checkpoints() const {
    const Impl::OwnPeek own(*p_);
    std::vector<int> v;
    for (const auto & k : p_->ck)
        if (k.pos >= 0) v.push_back(k.pos);
    std::sort(v.begin(), v.end());
    return v;
}
int MKEngine::checkpoint_pos() const {
    const std::vector<int> v = checkpoints();
    return v.empty() ? -1 : v.back();
}
bool MKEngine::rewind_to(int pos) {
    p_->own_live();
    const int si = p_->ck_find(pos);
    if (si < 0 || pos > (int) p_->seq.size()) return false;
    p_->ck_restore(si);
    p_->spans_cut(pos);
    p_->dv_rebuild(pos, p_->spans); // (the abandoned continuation's tokens leave the draft vocabulary)
    return true;
}
bool MKEngine::rewind_to_checkpoint() {
    p_->own_live();
    return rewind_to(checkpoint_pos());
}

int MKEngine::ck_pin(const std::vector<int> & positions) {
    const Impl::OwnPeek own(*p_);
    Impl & I = *p_;
    I.pin_req.clear();
    if (I.pin_max <= 0) return 0;
    const unsigned t = I.pin_stamp = ++I.pin_clock;
    int n = 0;
    for (size_t k = 0; k < positions.size() && (int) k < I.pin_max; k++) {
        const int si = I.pin_slot(positions[k]);
        if (si >= 0) {
            I.pin_set(si, t);
            n++;
        } else if (positions[k] > 0) {
            I.pin_req.push_back(positions[k]);
        }
    }
    return n;
}

std::vector<int> MKEngine::ck_pinned() const {
    const Impl::OwnPeek own(*p_);
    std::vector<int> v;
    for (const auto & k : p_->ck)
        if (k.pos >= 0 && k.pin) v.push_back(k.pos);
    std::sort(v.begin(), v.end());
    return v;
}

void MKEngine::truncate(int len) {
    p_->own_live();
    std::vector<int> & seq = p_->seq;
    if (len < p_->hctl.dn_c || len > (int) seq.size())
        throw std::runtime_error("truncate: can only drop tokens emitted after the committed position");
    if (const std::vector<int> * f = mkfeed::toks()) { // (tokens prefill would refuse: before the reply is cut for them)
        check_ids(*f, len);
        if (len + f->size() + 8 > (size_t) p_->ctx) throw std::runtime_error("the tokens to feed exceed the context");
    }
    p_->ring_rewind(len); // MK_KV_WIN: the dropped positions' ring slots held window rows
    seq.resize(len);
    p_->cix.cut(len);
    p_->spans_cut(len);
    p_->dv_rebuild(len, p_->spans);
}

std::vector<int> MKEngine::score(const std::vector<int> & tokens) {
    p_->own_live();
    if (tokens.empty()) throw std::runtime_error("score: no tokens");
    if (tokens.size() + 8 > (size_t) p_->ctx) throw std::runtime_error("sequence exceeds context");
    check_ids(tokens, 0);
    reset();
    std::vector<int> pred;
    const char * mode = getenv("MK_PREFILL");
    if (!(mode && std::string(mode) == "mk")) {
        p_->pf_run(tokens, 0, &pred);
        reset();
        return pred;
    }
    Ctl & c = p_->hctl;
    CK(cudaMemcpy(&c, p_->hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
    size_t i = 0;
    while (i < tokens.size()) {
        const int T = att_cap_T((int) i, (int) std::min<size_t>(MAXT_PF, tokens.size() - i));
        c.n = (int) i;
        for (int k = 0; k < T; k++) c.tok[k] = tokens[i + k];
        CK(cudaMemcpy(p_->hb.ctl, &c, sizeof(Ctl), cudaMemcpyHostToDevice));
        p_->launch(MODE_PREFILL, T, 0, 1);
        CK(cudaMemcpy(&c, p_->hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
        for (int k = 0; k < T; k++) pred.push_back(c.tgt[k]);
        i += T;
    }
    reset(); // (as the batched branch: the launches moved the device's position, the sequence holds none of it)
    return pred;
}

int MKEngine::n_vocab() { return VOCAB; }
int MKEngine::n_embd() { return D; }
int MKEngine::maxd() { return MAXD; }
int MKEngine::warm_launch(void * stream, const unsigned * stop, double ms, int blocks, int threads, int spin) {
    // (ms <= 1e12: its nanoseconds fit the kernel's 64-bit count)
    if (blocks < 1 || threads < 1 || threads > 1024 || !(ms > 0.0 && ms <= 1e12)) return (int) cudaErrorInvalidValue;
    mkl::kw_warm(blocks, threads, stop, (unsigned long long) (ms * 1e6), spin, (cudaStream_t) stream);
    return (int) cudaGetLastError();
}

void MKEngine::score_logits(const std::vector<int> & tokens, int mk_from, int first, const LogitSink & sink) {
    p_->own_live();
    score_logits(tokens, mk_from, first, sink, {});
}

void MKEngine::score_logits(const std::vector<int> & tokens, int mk_from, int first, const LogitSink & sink,
                            const std::vector<MKImage> & images) {
    p_->own_live();
    if (tokens.size() + 8 > (size_t) p_->ctx) throw std::runtime_error("sequence exceeds context");
    const int N = (int) tokens.size();
    check_ids(tokens, 0);
    if (!images.empty()) p_->rope_own_check();
    reset();
    p_->logits_alloc();
    mk_from = std::min(std::max(mk_from, 0), N);
    std::vector<int> erow;
    struct EmbClear { // (emb_src points into the caller's images: for this call only)
        Impl * p;
        ~EmbClear() { p->emb_src.clear(); }
    } emb_clear{p_};
    if (!images.empty()) { // (the batched part's rows, as prefill stages them)
        size_t rows = 0;
        int prev = 0;
        std::vector<MKImage> im = images;
        std::sort(im.begin(), im.end(), [](const MKImage & a, const MKImage & b) { return a.pos < b.pos; });
        for (const MKImage & m : im) { // (every image checked before any span is taken)
            if (m.nx <= 0 || m.ny <= 0 || !m.embd || m.pos < prev || m.pos + (long long) m.nx * m.ny > mk_from)
                throw std::runtime_error("score_logits: images must be disjoint, inside the batched part (mk_from)");
            prev = m.pos + m.nx * m.ny;
            rows += (size_t) m.nx * m.ny;
        }
        for (const MKImage & m : im) p_->spans.push_back({m.pos, m.nx, m.ny});
        p_->rope_sync();
        p_->emb_reserve();
        p_->emb_src.assign(rows, nullptr);
        erow.assign((size_t) mk_from, -1);
        size_t r = 0;
        for (const MKImage & m : im) {
            const int n = m.nx * m.ny;
            for (int q = 0; q < n; q++) {
                p_->emb_src[r + q] = m.embd + (size_t) q * D;
                erow[(size_t) m.pos + q] = (int) (r + q);
            }
            r += n;
        }
    }
    if (mk_from > 0)
        p_->pf_run(std::vector<int>(tokens.begin(), tokens.begin() + mk_from), 0, nullptr, first < mk_from ? &sink : nullptr, first,
                   nullptr, erow.empty() ? nullptr : erow.data());
    // (MKEngine::cancel, which pf_run obeys without a sink: the rows below need all of these; no pf_run: an earlier call's)
    if (mk_from > 0 && p_->pf_cancelled) {
        p_->pf_cancelled = false;
        p_->pf_cancel.store(0);
        reset();
        throw MKCancelled("score_logits cancelled at " + std::to_string(p_->pf_stop) + "; the sequence is empty");
    }
    Ctl & c = p_->hctl;
    CK(cudaMemcpy(&c, p_->hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
    c.dn_c = mk_from;
    std::vector<float> rows((size_t) MAXT * VOCAB);
    for (int i = mk_from; i < N;) {
        const int T = att_cap_T(i, std::min(MAXT_PF, N - i));
#if MK_KV_EMU
        p_->kv_demote_to(i - p_->hb.kvemu_win); // recent-window emulation
#endif
        c.n = i;
        for (int k = 0; k < T; k++) c.tok[k] = tokens[i + k];
        CK(cudaMemcpy(p_->hb.ctl, &c, sizeof(Ctl), cudaMemcpyHostToDevice));
        p_->launch(MODE_PREFILL, T, 0, 2);
        CK(cudaMemcpy(&c, p_->hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
        const int s = std::max(0, first - i);
        if (s < T) {
            CK(cudaMemcpy(rows.data(), p_->hb.logits + (size_t) s * VOCAB, (size_t) (T - s) * VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
            sink(i + s, T - s, rows.data());
        }
        i += T;
    }
    reset();
}

// What step does in the C API call that runs on this thread. STEP: one cycle, or the rest of the one that runs. START
// (mk_step_ahead): the next cycle's launch alone; it runs while the caller hands out the last one's tokens. DRAIN: the end
// of the cycle that runs; its tokens stay in the sequence, uncounted and in nobody's reply, as those behind a reply's limit
// do. As an argument it would be in qwen38_mk.h, which the device object is built from
namespace mkstep {
enum { STEP, START, DRAIN };
int & op() {
    thread_local int v = STEP;
    return v;
}
} // namespace mkstep

int MKEngine::step(std::vector<int> & out) {
    p_->own_live();
    const int op = mkstep::op();
    if (op == mkstep::START) {
        p_->step_start();
        p_->step_run_on();
        return 0;
    }
    if (!p_->run.on) {
        if (op == mkstep::DRAIN) return 0;
        p_->step_start();
    }
    const int T = p_->step_end(out);
    const Ctl & c = p_->hctl;
    if (op == mkstep::DRAIN) return c.n_out;
    stats.cycles++;
    stats.drafted += T - 1;
    stats.accepted += c.n_acc;
    stats.wide += T > MAXT;
    if (p_->cp_k > 0) {
        stats.cp_cycles++;
        stats.cp_drafted += p_->cp_k;
        stats.cp_accepted += c.n_acc;
    }
    stats.last_T = T;
    stats.last_nd = p_->nd_avail;
    stats.last_acc = c.n_acc;
    return c.n_out;
}

int MKEngine::Impl::solo_T(const Ctl & c, int drafts, bool mtp, int made, float temp) const {
    // verify the previous launch's drafts, minus any that would put this launch's rows across an
    // attention-partition boundary (once per ATT_BUCKET positions; keeps greedy output depth-independent)
    // T >= 6 runs as one MAXT-row pass (padding rows): the whole n + 1 .. n + MAXT must lie in one partition, else at most 5
    int T = att_cap_T(c.n, 1 + drafts);
#if MK_MAXD > 8
    if (T > MAXT && pol.tier > 0.f && mtp) { // the deep pass only when MTP drafts MAXT.. are worth it (Policy::tier)
        float cp = 1.f, e = 0.f;
        if (c.dsmp && temp > 0.f) {
            // sampled drafts, sampled verify: dconf[k >= MAXT] (pass k is fed draft k) and the draft count follow
            // draft MAXT's own value, and verifying drafts MAXT.. by them biases the output (as chain=2's drop gates:
            // launch). Only what was fixed before draft MAXT was drawn: dconf[0 .. MAXT - 1], the last repeated up to
            // the drafting launch's depth
            for (int k = 0; k < MAXT; k++) cp *= c.dconf[k];
            for (int k = MAXT - 1; k < made; k++, cp *= c.dconf[MAXT - 1]) e += cp;
        } else {
            for (int k = 0; k < T - 1; k++) {
                cp *= c.dconf[k];
                if (k >= MAXT - 1) e += cp;
            }
        }
        if (!(e >= pol.tier)) T = MAXT; // (a NaN draft confidence: no deep pass)
    }
#else
    (void) mtp, (void) made, (void) temp;
#endif
    if (T > MAXT && att_cap_T(c.n, MAXD) < MAXD) T = MAXT; // (the deep pass: n + 1 .. n + MAXD in one partition)
    if (T > 5 && att_cap_T(c.n, MAXT) < MAXT) T = 5;
    return T;
}

int MKEngine::Impl::step_live(std::vector<int> & out) {
    step_start();
    return step_end(out);
}

void MKEngine::Impl::step_start() {
    Ctl & c = hctl;
    if (c.n + MAXD + 2 >= ctx) throw std::runtime_error("context full"); // (rows past ctx: KV_PAD)
    live_ok("step");
    // (after book_set: kvgb is read for accepted drafts not folded in, dq to verify sampled drafts, pcnt for penalties)
    if ((stale_replay && (c.dn_c < c.n || (nd_avail > 0 && c.dsmp && smp_temp > 0.f))) ||
        (stale_pcnt && (pen_pres != 0.f || pen_freq != 0.f)))
        throw std::runtime_error("step: the sequence was brought back (unpark / side_end) without the state this "
                                 "step reads (DeltaNet replay rows, the drafts' q', penalty counts): prefill first");
    // a step continues where a prefill or step left the device: the sequence's last token at position c.n, not yet
    // processed (truncate, rewind_to, reset and a cancelled prefill leave other positions until the next prefill)
    if (seq.size() != (size_t) c.n + 1 || c.dn_c > c.n)
        throw std::runtime_error("step: the sequence does not end where the device decodes next (a truncate, rewind, reset "
                                 "or cancelled prefill since the last prefill or step): prefill first");
    // (lookup drafts, cp_plan, replace the previous launch's when there are any)
    int lkd[MAXD];
    const CopyPlan lk = cp_plan(c.n, lkd);
    const int T = solo_T(c, lk.k > 0 ? lk.k : nd_avail, lk.k == 0, ndraft, smp_temp);
    // Draft depth (an upper bound: the on-device gate may stop drafting earlier), by Policy::depth (default 1: the
    // full depth). Depth 0: after a cycle that rejected a draft, draft one token less (but at least 3), since a deeper
    // draft is then unlikely to be accepted; the full depth again after a fully accepted cycle.
    const int top = depth_top(c.n); // n_draft (at most 4 from Policy::dctx on)
    int nd = top;
    if (pol.depth == 0) nd = (!all_acc && top > 3) ? top - 1 : top;
    else if (pol.depth == 2) nd = std::min(top, std::max(std::min(pol.dmin, top), 1 + last_acc));
    // A lookup cycle whose source goes on is likely followed by another: at most ctail MTP drafts at its tail. With none
    // the launch still runs the MTP's catch-up rows (mtp_only), so its KV rows stay those of a run without lookup.
    cp_k = lk.k > 0 ? T - 1 : 0;
    if (cp_k > 0 && lk.cont) nd = std::min(nd, pol.ctail);
    if (cp_k > 0) cp_put(lkd, cp_k);
    ndraft = nd;
    run.T = T;
    run.nd = nd;
#if MK_SPEC_LOG
    run.n0 = c.n;
    for (int i = 1; i < T; i++) run.drafts[i] = c.tok[i];
#endif
    launch_start(MODE_DECODE, T, 0, 0, cp_k > 0 && nd == 0 && top > 0);
}

void MKEngine::Impl::step_run_on() {
    if (wd_limit > 0.0 && wd_ev) CK(cudaEventRecord(wd_ev, 0));
    run.on = true;
    // (one query: Windows may hold a launch back until a call asks after it. One that finds the kernel running is no error)
    const cudaError_t before = cudaPeekAtLastError();
    if (cudaStreamQuery(0) == cudaErrorNotReady && before == cudaSuccess) cudaGetLastError();
}

int MKEngine::Impl::step_end(std::vector<int> & out) {
    Ctl & c = hctl;
    const int T = run.T, nd = run.nd;
    const bool recorded = run.on && wd_limit > 0.0 && wd_ev;
    run.on = false;
    launch_end(recorded);
    after_launch([&] {
        ctl_fetch(c);
        stale_replay = false; // (this launch wrote the replay rows and q' the next one reads)
        // (after a launch without a draft pass, mtp_only included, ctl's tok[1 ..], nd_prod, dconf, dchain, nd_stop and
        // dsmp are the previous tail's: nd_avail 0 keeps the next T, the tier rule and the spec log off them)
        nd_avail = nd > 0 ? std::min(nd, c.nd_prod) : 0;
#if MK_SPEC_LOG
        slog_cycle(run.n0, T, run.drafts, c);
#endif
        for (int i = 0; i < c.n_out; i++) out.push_back(c.out[i]);
        seq.insert(seq.end(), c.out, c.out + c.n_out);
        dv_reply(c.out, c.n_out, cand_rows > 0 ? cand_pin : nullptr, T);
        all_acc = c.n_acc == T - 1;
        last_acc = c.n_acc;
        if (cp_k > 0) cix.backoff(cp_k, c.n_acc, pol.cmin, pol.cmiss, pol.cmax);
    });
    return T;
}

int MKEngine::Impl::cp_kmax(int n) const {
    const int dmax = depth_top(n); // (the current depth: a step emits at most n_draft + 1 tokens, mk_step's buffer)
#if MK_MAXD > 8
    if (pol.cwide && dmax > MAXT - 1 && n_draft_cap > MAXT - 1 && att_cap_T(n, MAXD) == MAXD) return dmax;
#endif
    if (dmax > 4 && att_cap_T(n, MAXT) == MAXT) return std::min(dmax, MAXT - 1);
    return std::min(dmax, att_cap_T(n, 5) - 1);
}

CopyPlan MKEngine::Impl::cp_plan(int n, int * d) {
    if (!pol.copy || live >= 0) return {};
    const int kmax = cp_kmax(n);
    if (kmax <= 0) return {};
    CopyPlan p;
    if (!cp_orc.empty()) {
        p = cix.oracle(cp_orc, seq, kmax, d);
    } else {
        cix.sync(seq, spans, pol.cmin, ctx);
        p = cix.plan(cix.need(pol.cmin, pol.cmax), kmax, d);
    }
    for (int i = 0; i < p.k; i++) // (an id outside the vocabulary ends the drafts: they index embedding and lm_head rows)
        if (d[i] < 0 || d[i] >= VOCAB) p.k = i, p.cont = false;
    return p;
}

void MKEngine::Impl::cp_put(const int * d, int k) {
    if (!cp_pin) CK(mk_host_alloc(&cp_pin, (size_t) (MAXD + 1) * sizeof(int), cudaHostAllocDefault));
    for (int i = 0; i < MAXD - 1; i++) cp_pin[i] = d[std::min(i, k - 1)]; // (the padding rows' slots: the last draft)
    cp_pin[MAXD] = 0;
    std::copy(cp_pin, cp_pin + MAXD - 1, hctl.tok + 1);
    hctl.dsmp = 0;
    // (stream 0, before the launch; the host waits for that launch before it writes cp_pin again)
    char * const dc = reinterpret_cast<char *>(hb.ctl);
    const size_t nb = (size_t) (MAXD - 1) * sizeof(int);
    CK(cudaMemcpyAsync(dc + offsetof(Ctl, tok) + sizeof(int), cp_pin, nb, cudaMemcpyHostToDevice, 0));
    // (dsmp 0 on every lookup cycle: sample_targets verifies the drafts as point masses, not by the last tail's q')
    CK(cudaMemcpyAsync(dc + offsetof(Ctl, dsmp), cp_pin + MAXD, sizeof(int), cudaMemcpyHostToDevice, 0));
}

std::vector<float> MKEngine::last_hidden() {
    p_->own_live();
    p_->live_ok("last_hidden");
    const int pos = p_->hctl.dn_c - 1;
    if (pos < 0) throw std::runtime_error("last_hidden: no position processed yet");
    std::vector<float> h(D);
    p_->ck_wait_restore();
    CK(cudaMemcpy(h.data(), p_->hb.h_hist + (size_t) (pos % H_RING) * D, D * 4, cudaMemcpyDeviceToHost));
    return h;
}

bool MKEngine::exact() const { return p_->exact; }

std::vector<int> MKEngine::draft_vocab() {
    p_->own_live();
    p_->dv_point(); // (cW's list: the live sequence's, as its next launch drafts from it)
    const Impl & I = *p_;
    if (I.dv_in.empty()) return {};
    int n = 0;
    CK(mkl::get_cW(&n, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N)));
    std::vector<int> v((size_t) std::max(n, 0));
    if (n > 0) CK(cudaMemcpy(v.data(), I.hw.draft_ids, (size_t) n * sizeof(int), cudaMemcpyDeviceToHost));
    if (v != I.dv_ids || I.hw.head_d.N != n) throw std::runtime_error("draft vocabulary: the device's rows differ from the host's list");
    return v;
}

void MKEngine::last_cycle(int * info, float * conf, float * rows, float * props) {
    p_->own_live();
    p_->live_ok("last_cycle");
    const Ctl & c = p_->hctl;
    static_assert(MAXD <= 16, "info's and conf's room");
    const int T = c.n_out > 0 && p_->wd_mode == MODE_DECODE ? p_->run.T : 0, nd = p_->nd_avail;
    std::fill(info, info + 37, 0);
    info[0] = T, info[1] = c.n_acc, info[2] = nd, info[3] = c.n, info[4] = c.dsmp;
    std::copy(c.tok, c.tok + MAXD, info + 5);
    std::copy(c.tgt, c.tgt + MAXD, info + 21);
    if (conf) std::copy(c.dconf, c.dconf + MAXD, conf);
    const int lists = T > 0 ? T : c.n_out > 0 && p_->wd_mode == MODE_PREFILL ? 1 : 0; // (a prompt's last row alone has one)
    if (rows && lists > 0) CK(cudaMemcpy(rows, p_->hb.cand, (size_t) lists * TOPK_MAX * sizeof(float2), cudaMemcpyDeviceToHost));
    if (props && nd > 0) CK(cudaMemcpy(props, p_->hb.dq, (size_t) nd * TOPK_MAX * sizeof(float2), cudaMemcpyDeviceToHost));
}

bool MKEngine::has_mtp() const { return p_->has_mtp; }

// state_digest (test helper for the exact-reuse probes; slow, host-side hashing): 64-bit words
//   [0] 0x4d4b444701, [1] n = committed position (dn_c), [2] mtp_valid, [3] kvrc (0: no MK_KV_WIN ring),
//   [4] ring_lo = max(0, n - kvrc), [5] N_ATT_SLOTS, [6] NKV, [7] H_RING; then
//   per (slot, w = K / V, kv head g, position p < n): its row in the main buffer (values + scales; 0: a row only the ring holds);
//   per (slot, w, g, position ring_lo <= p < n): its q8 ring row (0: the side has no ring);
//   48 DeltaNet states, 48 conv rings, H_RING h ring rows (ring index order).
static unsigned long long dg_hash(const void * p, size_t nb, unsigned long long h = 0xcbf29ce484222325ULL) {
    const unsigned char * b = static_cast<const unsigned char *>(p);
    size_t i = 0;
    for (; i + 8 <= nb; i += 8) {
        unsigned long long w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ULL;
        h ^= h >> 31;
    }
    for (; i < nb; i++) h = (h ^ b[i]) * 0x100000001b3ULL;
    return h;
}
std::vector<unsigned long long> MKEngine::state_digest() {
    p_->own_live();
    p_->live_ok("state_digest");
    return p_->digest();
}
std::vector<unsigned long long> MKEngine::Impl::digest() {
    Impl & I = *this;
    I.ck_wait_restore();
    I.ring_snap_guard();
    CK(cudaDeviceSynchronize());
    Ctl c;
    CK(cudaMemcpy(&c, I.hb.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost));
    typedef unsigned long long u64;
    const int n = c.dn_c, rc = I.hb.kvwin > 0 ? I.hb.kvrc : 0, rlo = rc ? std::max(0, n - rc) : n;
    std::vector<u64> out = {0x4d4b444701ULL, (u64) n, (u64) c.mtp_valid, (u64) rc, (u64) rlo, (u64) I.kv_slots, (u64) NKV, (u64) H_RING};
    const size_t ctx = (size_t) (I.hb.kvq8 ? I.hb.kvn : I.hb.ctx), sbq = (HD / 32) * sizeof(__half); // (row stride per kv head)
    const int nm = std::min(n, (int) ctx);                                                             // (rows the main buffers hold)
    std::vector<unsigned char> vb, sb;
    auto d2h = [&](std::vector<unsigned char> & dst, const void * src, size_t nb) {
        dst.resize(std::max<size_t>(1, nb));
        if (nb) CK(cudaMemcpy(dst.data(), src, nb, cudaMemcpyDeviceToHost));
    };
    for (int s = 0; s < I.kv_slots; s++)
        for (int w = 0; w < 2; w++)
            for (int g = 0; g < NKV; g++) {
                size_t rb, srb = 0;
                if (I.hb.kvq8) {
                    rb = (size_t) HD * I.hb.kvb[w][s] / 8;
                    d2h(vb, I.hb.kvp[w][s] + (size_t) g * ctx * rb, nm * rb);
                    srb = sbq;
                    d2h(sb, I.hb.kvs[w][s] + (size_t) g * ctx * (HD / 32), nm * srb);
                } else {
                    rb = (size_t) HD * sizeof(__half);
                    d2h(vb, static_cast<const __half *>(w ? I.hb.vc : I.hb.kc) + ((size_t) s * NKV + g) * ctx * HD, n * rb);
                }
                for (int p = 0; p < nm; p++) out.push_back(dg_hash(sb.data() + p * srb, srb, dg_hash(vb.data() + p * rb, rb)));
                out.insert(out.end(), n - nm, 0ULL);
            }
    for (int s = 0; s < I.kv_slots; s++)
        for (int w = 0; w < 2; w++)
            for (int g = 0; g < NKV; g++) {
                if (!rc || !I.hb.kvrp[w][s]) {
                    out.insert(out.end(), n - rlo, 0ULL);
                    continue;
                }
                d2h(vb, I.hb.kvrp[w][s] + (size_t) g * rc * HD, (size_t) rc * HD);
                d2h(sb, I.hb.kvrs[w][s] + (size_t) g * rc * (HD / 32), (size_t) rc * sbq);
                for (int p = rlo; p < n; p++) {
                    const size_t r = p % rc;
                    out.push_back(dg_hash(sb.data() + r * sbq, sbq, dg_hash(vb.data() + r * HD, HD)));
                }
            }
    for (int l = 0; l < 48; l++) {
        d2h(vb, I.hb.dstate + l * Impl::CK_SL, Impl::CK_SL * 4);
        out.push_back(dg_hash(vb.data(), Impl::CK_SL * 4));
    }
    for (int l = 0; l < 48; l++) {
        d2h(vb, I.hb.conv + l * Impl::CK_CL, Impl::CK_CL * 4);
        out.push_back(dg_hash(vb.data(), Impl::CK_CL * 4));
    }
    for (int r = 0; r < H_RING; r++) {
        d2h(vb, I.hb.h_hist + (size_t) r * D, (size_t) D * 4);
        out.push_back(dg_hash(vb.data(), (size_t) D * 4));
    }
    return out;
}
