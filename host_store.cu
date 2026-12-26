// MKEngine::Impl: conversation state in host memory (side requests, parked conversations) and its MKEngine API.

#include "engine_impl.h"

char * MKEngine::Impl::hs_take() { // a chunk: from the free list, else a new one within the budget, else the shadow's (nullptr: none)
    if (hs_free.empty()) {
        if (char * c = hs_new()) return c;
        shadow_drop();
        if (hs_free.empty()) return nullptr;
    }
    char * c = hs_free.back();
    hs_free.pop_back();
    return c;
}

char * MKEngine::Impl::hs_new() {
    if (hs_alloc + hs_chunk > hs_cap()) return nullptr;
    hs_free.reserve(hs_alloc / hs_chunk + 1); // (room for every chunk of the store: giving chunks back allocates nothing)
    char * c = nullptr;
    if (mk_host_alloc(reinterpret_cast<void **>(&c), hs_chunk, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        hs_most = hs_alloc; // (callers make room within it meanwhile, instead of failing at every copy)
        hs_again = std::chrono::steady_clock::now() + HS_AGAIN;
        fprintf(stderr, "[mk] warning: no more page-locked host memory for parked conversations and side requests: the store "
                        "stays at %.0f MiB of its budget of %.0f MiB (it tries again in %d minutes)\n", hs_alloc / 1048576.0,
                hs_budget / 1048576.0, (int) HS_AGAIN.count());
        return nullptr;
    }
    hs_most = SIZE_MAX;
    hs_alloc += hs_chunk;
    return c;
}

void MKEngine::Impl::hs_release(Blob & b) {
    for (char * c : b.chunks) hs_free.push_back(c);
    b = Blob();
    hs_trim();
}

void MKEngine::Impl::hs_trim() { // (free chunks above the budget: after a budget cut; the shadow's first)
    if (hs_alloc > hs_budget) shadow_drop();
    while (hs_alloc > hs_budget && !hs_free.empty()) {
        mk_host_free(hs_free.back());
        hs_free.pop_back();
        hs_alloc -= hs_chunk;
    }
}

bool MKEngine::Impl::blob_put(Blob & b, const void * src, size_t n, bool host) {
    const char * s = static_cast<const char *>(src);
    b.items.push_back({const_cast<char *>(s), n, host});
    b.chunks.reserve((b.used + n + hs_chunk - 1) / hs_chunk); // (a chunk taken always has its place)
    for (size_t done = 0; done < n;) {
        const size_t ci = b.used / hs_chunk, off = b.used % hs_chunk;
        if (ci == b.chunks.size()) {
            char * c = hs_take();
            if (!c) return false;
            b.chunks.push_back(c);
        }
        const size_t k = std::min(n - done, hs_chunk - off);
        if (host) memcpy(b.chunks[ci] + off, s + done, k);
        else CK(cudaMemcpyAsync(b.chunks[ci] + off, s + done, k, cudaMemcpyDeviceToHost, 0));
        done += k;
        b.used += k;
    }
    return true;
}

void MKEngine::Impl::blob_get(const Blob & b) {
    for (int pass = 0; pass < 2; pass++) {
        size_t pos = 0;
        for (const auto & it : b.items) {
            if (it.host == (pass == 0)) {
                pos += it.n;
                continue;
            }
            for (size_t done = 0; done < it.n;) {
                const size_t ci = pos / hs_chunk, off = pos % hs_chunk, k = std::min(it.n - done, hs_chunk - off);
                if (it.host) memcpy(it.at + done, b.chunks[ci] + off, k);
                else CK(cudaMemcpyAsync(it.at + done, b.chunks[ci] + off, k, cudaMemcpyHostToDevice, 0));
                done += k;
                pos += k;
            }
        }
    }
}

bool MKEngine::Impl::blob_room(Blob & b, size_t n) {
    b.chunks.reserve((n + hs_chunk - 1) / hs_chunk); // (as blob_put)
    while (b.chunks.size() * hs_chunk < n) {
        char * c = hs_take();
        if (!c) return false;
        b.chunks.push_back(c);
    }
    return true;
}

void MKEngine::Impl::blob_at(Blob & b, size_t off, char * p, size_t n, bool put, bool host) {
    for (size_t done = 0; done < n;) {
        const size_t pos = off + done, k = std::min(n - done, hs_chunk - pos % hs_chunk);
        char * c = b.chunks.at(pos / hs_chunk) + pos % hs_chunk; // (blob_room gave the chunks)
        if (host) memcpy(put ? c : p + done, put ? p + done : c, k);
        else CK(cudaMemcpyAsync(put ? c : p + done, put ? p + done : c, k, put ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, 0));
        done += k;
    }
}

auto MKEngine::Impl::kv_pieces(const std::vector<KvRange> & kv, int x, int y) const -> std::vector<HsPiece> {
    std::vector<HsPiece> v;
    const size_t cx = (size_t) (hb.kvq8 ? hb.kvn : hb.ctx);
    for (const KvRange & r : kv) {
        const int x0 = std::max(x, r.a), y0 = std::min({y, r.b, (int) cx}); // (what is read of the rows past them is in the rings)
        size_t off = r.off;
        auto add = [&](char * row0, size_t rb) { // (one kv_put item: rows r.a .. r.b - 1 of an array, row0 its row 0)
            if (x0 < y0) v.push_back({row0 + (size_t) x0 * rb, off + (size_t) (x0 - r.a) * rb, (size_t) (y0 - x0) * rb});
            off += (size_t) (r.b - r.a) * rb;
        };
        for (int s = 0; s < kv_slots; s++)
            for (int w = 0; w < 2; w++)
                for (int g = 0; g < NKV; g++) {
                    if (hb.kvq8) {
                        const size_t rb = (size_t) HD * hb.kvb[w][s] / 8;
                        add(reinterpret_cast<char *>(hb.kvp[w][s]) + (size_t) g * cx * rb, rb);
                        add(reinterpret_cast<char *>(hb.kvs[w][s] + (size_t) g * cx * (HD / 32)), (HD / 32) * sizeof(__half));
                    } else {
                        add(reinterpret_cast<char *>(static_cast<__half *>(w ? hb.vc : hb.kc) + ((size_t) s * NKV + g) * cx * HD),
                            HD * sizeof(__half));
                    }
                }
    }
    return v;
}

auto MKEngine::Impl::live_pieces(size_t off) const -> std::vector<HsPiece> {
    std::vector<HsPiece> v;
    if (!keep_live) return v;
    auto add = [&](void * p, size_t n) {
        v.push_back({static_cast<char *>(p), off, n});
        off += n;
    };
    if (hb.kvwin > 0)
        for (int s = 0; s < kv_slots; s++)
            for (int w = 0; w < 2; w++)
                if (hb.kvrp[w][s]) {
                    add(hb.kvrp[w][s], ring_vb());
                    add(hb.kvrs[w][s], ring_sb());
                }
    add(hb.dstate, CK_NS * 4);
    add(hb.conv, CK_NC * 4);
    add(hb.h_hist, CK_NH * 4);
    return v;
}

void MKEngine::Impl::shadow_drop() {
    if (!shadow_on) return;
    shadow_on = false;
    hs_free.insert(hs_free.end(), shadow.blob.chunks.begin(), shadow.blob.chunks.end());
    shadow = Parked();
}

void MKEngine::Impl::kv_fold() {
    if constexpr (!KV_TRACK) {
        kw_lo = 0;
        kw_hi = INT_MAX;
    }
    if (kw_lo < kw_hi) {
        auto gap = [&](Parked & e) {
            if (kw_lo >= e.top) return; // (rows past its own: not a row of it)
            e.glo = std::min(e.glo, kw_lo);
            e.ghi = std::max(e.ghi, kw_hi);
        };
        for (auto & p : parked) gap(p.second);
        if (shadow_on) gap(shadow);
    }
    kw_lo = INT_MAX;
    kw_hi = 0;
}

bool MKEngine::Impl::kv_put(Blob & bl, int a, int b) {
    const size_t cx = (size_t) (hb.kvq8 ? hb.kvn : hb.ctx);
    b = std::min(b, (int) cx);
    if (b <= a) return true;
    const size_t n = (size_t) (b - a);
    for (int s = 0; s < kv_slots; s++)
        for (int w = 0; w < 2; w++)
            for (int g = 0; g < NKV; g++) {
                if (hb.kvq8) {
                    const size_t rb = (size_t) HD * hb.kvb[w][s] / 8;
                    if (!blob_put(bl, reinterpret_cast<char *>(hb.kvp[w][s]) + ((size_t) g * cx + a) * rb, n * rb, false) ||
                        !blob_put(bl, hb.kvs[w][s] + ((size_t) g * cx + a) * (HD / 32), n * (HD / 32) * sizeof(__half), false))
                        return false;
                } else {
                    __half * r = static_cast<__half *>(w ? hb.vc : hb.kc) + (((size_t) s * NKV + g) * cx + a) * HD;
                    if (!blob_put(bl, r, n * HD * sizeof(__half), false)) return false;
                }
            }
    return true;
}

bool MKEngine::Impl::ring_put(Blob & bl, int a, int b) {
    if (hb.kvwin <= 0 || b <= a) return true;
    const size_t rc = hb.kvrc, n = (size_t) (b - a);
    for (int s = 0; s < kv_slots; s++)
        for (int w = 0; w < 2; w++)
            if (hb.kvrp[w][s])
                for (int g = 0; g < NKV; g++)
                    if (!blob_put(bl, hb.kvrp[w][s] + ((size_t) g * rc + a) * HD, n * HD, false) ||
                        !blob_put(bl, hb.kvrs[w][s] + ((size_t) g * rc + a) * (HD / 32), n * (HD / 32) * sizeof(__half), false))
                        return false;
    return true;
}

bool MKEngine::Impl::live_put(Blob & bl) {
    return blob_put(bl, hb.dstate, CK_NS * 4, false) && blob_put(bl, hb.conv, CK_NC * 4, false) &&
           blob_put(bl, hb.h_hist, CK_NH * 4, false);
}

size_t MKEngine::Impl::kv_token_bytes() const {
    size_t t = 0;
    for (int s = 0; s < kv_slots; s++)
        for (int w = 0; w < 2; w++) t += NKV * (hb.kvq8 ? (size_t) HD * hb.kvb[w][s] / 8 + (HD / 32) * sizeof(__half) : HD * sizeof(__half));
    return t;
}

size_t MKEngine::Impl::ring_bytes() const {
    size_t t = 0;
    if (hb.kvwin > 0)
        for (int s = 0; s < kv_slots; s++)
            for (int w = 0; w < 2; w++)
                if (hb.kvrp[w][s]) t += ring_vb() + ring_sb();
    return t;
}

auto MKEngine::Impl::book_get() const -> Book {
    Book k;
    k.seq = seq;
    k.dv = dv_ids;
    k.ctl = hctl;
    k.spans = spans;
    k.kv_top = kv_top;
    k.nd_avail = nd_avail;
    k.ndraft = ndraft;
    k.last_acc = last_acc;
    k.demoted = demoted;
    k.resp0 = resp0;
    k.lend_end = lend_end;
    k.all_acc = all_acc;
    return k;
}

void MKEngine::Impl::book_set(const Book & k) {
    seq = k.seq;
    cix.clear(); // (rebuilt from seq when a lookup next needs it)
    dv_set(k.dv);
    hctl = k.ctl;
    CK(cudaMemcpy(hb.ctl, &hctl, sizeof(Ctl), cudaMemcpyHostToDevice));
    spans = k.spans;
    rope_sync();
    kv_top = k.kv_top;
    nd_avail = k.nd_avail;
    ndraft = k.ndraft;
    last_acc = k.last_acc;
    demoted = k.demoted;
    resp0 = k.resp0;
    lend_end = k.lend_end;
    all_acc = k.all_acc;
    stale_replay = stale_pcnt = true; // (kvgb, dq, pcnt are not part of a Book: the next prefill rebuilds them)
    live_void = !keep_live;           // (nor, then, of the copy: the state and the rings)
}

void MKEngine::Impl::dv_set(const std::vector<int> & ids) {
    if (dv_in.empty()) return;
    dv_reset();
    for (size_t i = dv_base; i < ids.size(); i++) {
        dv_ids.push_back(ids[i]);
        dv_in[ids[i]] = 1;
    }
    if (dv_ids.size() & 1) dv_ids.push_back(dv_ids.back()); // (rows in pairs, as dv_add: a Book's list has its pad)
    const int k = (int) dv_ids.size() - dv_base;
    if (k > 0) CK(cudaMemcpy(dv_dev + dv_base, dv_ids.data() + dv_base, k * 4, cudaMemcpyHostToDevice));
    const int rows = (int) dv_ids.size();
    if (dv_nw) CK(cudaMemcpy(dv_nw, &rows, sizeof(int), cudaMemcpyHostToDevice));
    if (hw.draft_ids == dv_dev) { // (cW's list: as dv_add)
        hw.draft_ids = nullptr;
        CK(mkl::set_cW(&rows, sizeof(int), offsetof(ModelW, head_d) + offsetof(Mat, N)));
        hw.draft_ids = dv_dev;
        hw.head_d.N = rows;
    }
}

void MKEngine::Impl::hs_quiesce() {
    ck_wait_restore();
    ring_snap_guard();
    ck_guard_state();
    wait_all("the copies before a park or side request", wd_long());
    for (auto & k : ck) k.pending = false;
    ck_scr_busy = false;
    ck_rs_src = -1;
}

void MKEngine::Impl::sw_need(int X, bool rings_all) {
    if (!sw_on || sw_broken) return;
    const int up = X > 0 ? (X + MAXD + SW_BLK - 1) / SW_BLK * SW_BLK : 0; // (X 0: a writer of ring slots only)
    const int want = std::max(sw_hi, std::min(sw_top, up)),
              rwant = hb.kvwin > 0 && keep_live ? std::max(sw_rhi, rings_all ? hb.kvrc : std::min(hb.kvrc, up)) : 0;
    if (want <= sw_hi && rwant <= sw_rhi) return;
    const auto t0 = std::chrono::steady_clock::now();
    // (nothing still writing those rows; the copies then run before the next kernel)
    wait_all("the work before side request copies", wd_long());
    const size_t u0 = sw_blob.used;
    bool ok = false;
    try {
        ok = kv_put(sw_blob, sw_hi, want) && ring_put(sw_blob, sw_rhi, rwant);
    } catch (const std::bad_alloc &) { // (no host memory for the blob's lists: as a full store)
    }
    wait_device("side request copies", wd_long());
    sw_hi = want;
    sw_rhi = rwant;
    sw_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        sw_broken = true;
        fprintf(stderr, "[mk] side request: the host store is full at row %d: the kept sequence is dropped (a full prefill when it comes back)\n", X);
    } else if (memlog) {
        fprintf(stderr, "[mk-mem] side request: kept rows < %d, ring slots < %d (+%.1f MB)\n", sw_hi, sw_rhi, (sw_blob.used - u0) / 1e6);
    }
}

bool MKEngine::Impl::sw_ck_take(int i) {
    if (!sw_ck_held(i)) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t items = sw_blob.items.size(), used = sw_blob.used;
    bool ok = false;
    try {
        ok = blob_put(sw_blob, ck[i].mem, ck_block_bytes(), !ck[i].dmem) &&
             (!sw_ck[i].ring_ok || blob_put(sw_blob, ck[i].ring, ring_bytes_ck, true));
    } catch (const std::bad_alloc &) { // (as sw_need)
    }
    if (ck[i].dmem) wait_device("side request copies", wd_long()); // (device block: copies on stream 0)
    sw_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) { // (the partial item goes; its chunks stay with the blob)
        sw_blob.items.resize(items);
        sw_blob.used = used;
        return false;
    }
    sw_ck[i].saved = true;
    return true;
}

size_t MKEngine::Impl::hs_used() const { // bytes of the store in use (parked entries, the side request's copies)
    size_t n = sw_blob.chunks.size();
    for (const auto & p : parked) n += p.second.blob.chunks.size();
    return n * hs_chunk;
}

std::vector<int> MKEngine::Impl::park_cks(int max_cks) const { // slots of the newest checkpoints, newest first, then the pinned ones
    std::vector<int> v;
    for (int i = 0; i < (int) ck.size(); i++)
        if (ck[i].pos >= 0) v.push_back(i);
    std::sort(v.begin(), v.end(), [&](int a, int b) { return ck[a].pos > ck[b].pos; });
    const size_t n = std::min(v.size(), (size_t) std::max(0, max_cks));
    std::vector<int> out(v.begin(), v.begin() + n);
    for (size_t k = n; k < v.size() && max_cks > 0; k++)
        if (ck[v[k]].pin) out.push_back(v[k]);
    return out;
}

int MKEngine::Impl::park_entry(int max_cks) {
    const auto t0 = std::chrono::steady_clock::now();
    Parked e;
    struct Rel { // (the entry's chunks go back unless it is kept, also on an exception)
        Impl & I;
        Blob & b;
        bool keep = false;
        ~Rel() {
            if (keep) return;
            if (cudaStreamSynchronize(0) != cudaSuccess) cudaGetLastError(); // (no copy into its chunks still in flight)
            I.hs_release(b);
        }
    } rel{*this, e.blob};
    if (live >= 0) throw std::runtime_error("park: a parallel slot's state is in the engine, not its own sequence's");
    kv_fold();
    e.book = book_get();
    e.top = seq_top();
    const std::vector<int> cs = park_cks(max_cks);
    size_t fresh = live_bytes() + kv_token_bytes() * (size_t) e.top; // (a copy of everything: park_need's bytes)
    for (int si : cs) fresh += ck_item_bytes(ck[si].ring_ok);
    std::vector<std::pair<int, int>> rows; // the KV rows to copy
    std::vector<char> held;                // the checkpoints whose blocks the entry holds already
    size_t end = 0;
    // (a side request parks its own conversation: the shadow is the kept sequence's)
    const bool over = !sw_on && shadow_on && park_plan(e, cs, fresh, rows, end, held);
    if (!over) { // everything: the rings and the state, the checkpoints, the KV rows
        if (!sw_on) shadow_drop(); // (its chunks to this entry first)
        end = live_bytes();
        for (int si : cs) {
            const CkSlot & s = ck[si];
            e.cks.push_back({si, s.pos, s.ctl, s.ring_ok, s.pin, s.pin_t, end, s.wgen});
            end += ck_item_bytes(s.ring_ok);
        }
        e.kv = {{0, e.top, end}};
        end += kv_token_bytes() * (size_t) e.top;
        rows = {{0, e.top}};
        held.assign(cs.size(), 0);
    }
    // device state first (copies on stream 0), then the checkpoint blocks (pinned host: memcpy while those run)
    const bool ok = blob_room(e.blob, end);
    size_t n = 0, kvn = 0;
    if (ok) {
        for (const HsPiece & p : live_pieces(e.live_off)) blob_at(e.blob, p.off, p.p, p.n, true, false), n += p.n;
        for (const auto & r : rows)
            for (const HsPiece & p : kv_pieces(e.kv, r.first, r.second)) blob_at(e.blob, p.off, p.p, p.n, true, false), kvn += p.n;
        for (size_t k = 0; k < e.cks.size(); k++) // (MK_CK_DEVICE: a device block, with the rows)
            if (!held[k] && ck[e.cks[k].slot].dmem)
                blob_at(e.blob, e.cks[k].off, static_cast<char *>(ck[e.cks[k].slot].mem), ck_block_bytes(), true, false);
        for (size_t k = 0; k < e.cks.size(); k++) {
            if (held[k]) continue;
            const Parked::Ck & c = e.cks[k];
            const CkSlot & s = ck[c.slot];
            if (!s.dmem) blob_at(e.blob, c.off, static_cast<char *>(s.mem), ck_block_bytes(), true, true);
            if (c.ring_ok) blob_at(e.blob, c.off + ck_block_bytes(), s.ring, ring_bytes_ck, true, true);
            n += ck_item_bytes(c.ring_ok);
        }
    }
    wait_device("park copies", wd_long());
    if (!ok) return -1;
    if constexpr (MK_TEST_PARK_FLIP != 0)
        if (over) { // (test build: the first row kept from the shadow, one byte of it flipped in the entry)
            int p = 0;
            for (const auto & r : rows)
                if (r.first <= p) p = std::max(p, r.second);
            if (p < std::min(e.top, hb.kvq8 ? hb.kvn : hb.ctx)) {
                const HsPiece q = kv_pieces(e.kv, p, p + 1)[0];
                char b;
                blob_at(e.blob, q.off, &b, 1, false, true);
                b ^= 1;
                blob_at(e.blob, q.off, &b, 1, true, true);
                fprintf(stderr, "[mk] MK_TEST_PARK_FLIP: the park kept row %d from its unpark: one byte of it flipped\n", p);
            }
        }
    e.blob.used = end;
    const int id = park_next++;
    hs_bytes = n + kvn;
    hs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (memlog)
        fprintf(stderr, "[mk-mem] park: %d positions, KV rows %.1f of %.1f MB copied (%s)\n", e.top, kvn / 1e6,
                kv_token_bytes() * (double) e.top / 1e6, over ? "the rest kept from its unpark" : "all");
    parked.try_emplace(id).first->second = std::move(e); // (its node first: what throws leaves the chunks to rel)
    rel.keep = true;
    return id;
}

bool MKEngine::Impl::park_plan(Parked & e, const std::vector<int> & cs, size_t fresh, std::vector<std::pair<int, int>> & rows,
                               size_t & end, std::vector<char> & held) {
    Parked & s = shadow;
    const int T = e.top;
    // the rows below T the shadow does not hold as the device does: its gap, and its top on
    std::vector<std::pair<int, int>> cp;
    if (s.glo < s.ghi && s.glo < T) cp.push_back({s.glo, std::min(s.ghi, T)});
    if (s.top < T) {
        if (!cp.empty() && cp.back().second >= s.top) cp.back().second = T;
        else cp.push_back({s.top, T});
    }
    int nc = 0;
    for (const auto & r : cp) nc += r.second - r.first;
    if (nc >= T) return false;
    // in place: the state, the shadow's ranges below T (rows from T on unused), a position of its own size for each
    // checkpoint; past the end of those (tail): the other checkpoints, then the rows from the last range's end to T
    const size_t ktb = kv_token_bytes();
    std::vector<KvRange> kv;
    for (const KvRange & r : s.kv)
        if (r.a < T) kv.push_back(r);
    if (kv.empty() || kv[0].a != 0) return false; // (every row below T needs its place: the ranges begin at row 0)
    size_t tail = s.live_off + live_bytes();
    for (const KvRange & r : kv) tail = std::max(tail, r.off + ktb * (size_t) (r.b - r.a));
    const size_t none = ~(size_t) 0;
    std::vector<char> taken(s.cks.size(), 0);
    std::vector<size_t> at(cs.size(), none);
    held.assign(cs.size(), 0);
    for (size_t k = 0; k < cs.size(); k++) // (a block the shadow holds as its slot does: it stays where it is)
        for (size_t j = 0; j < s.cks.size() && at[k] == none; j++)
            if (!taken[j] && s.cks[j].slot == cs[k] && s.cks[j].wgen != 0 && s.cks[j].wgen == ck[cs[k]].wgen &&
                s.cks[j].ring_ok == ck[cs[k]].ring_ok) {
                taken[j] = held[k] = 1;
                at[k] = s.cks[j].off;
                tail = std::max(tail, at[k] + ck_item_bytes(s.cks[j].ring_ok));
            }
    for (size_t k = 0; k < cs.size(); k++) {
        const size_t need = ck_item_bytes(ck[cs[k]].ring_ok);
        for (size_t j = 0; j < s.cks.size() && at[k] == none; j++)
            if (!taken[j] && ck_item_bytes(s.cks[j].ring_ok) == need) {
                taken[j] = 1;
                at[k] = s.cks[j].off;
                tail = std::max(tail, at[k] + need);
            }
    }
    for (size_t k = 0; k < cs.size(); k++)
        if (at[k] == none) {
            at[k] = tail;
            tail += ck_item_bytes(ck[cs[k]].ring_ok);
        }
    const int cap = kv.back().b;
    if (cap < T) {
        kv.push_back({cap, T, tail});
        tail += ktb * (size_t) (T - cap);
    }
    const auto chunks = [&](size_t b) { return (b + hs_chunk - 1) / hs_chunk; };
    if (kv.size() > PARK_RANGES || chunks(tail) > chunks(fresh)) return false;
    // (every allocation before the shadow's chunks move into e: one that throws leaves the shadow whole)
    e.kv = kv;
    for (size_t k = 0; k < cs.size(); k++) {
        const CkSlot & c = ck[cs[k]];
        e.cks.push_back({cs[k], c.pos, c.ctl, c.ring_ok, c.pin, c.pin_t, at[k], c.wgen});
    }
    rows = cp;
    end = tail;
    e.live_off = s.live_off;
    e.blob = std::move(s.blob);
    while (e.blob.chunks.size() > chunks(tail)) { // (past the end: back to the free list, which has room: hs_new)
        hs_free.push_back(e.blob.chunks.back());
        e.blob.chunks.pop_back();
    }
    e.blob.items.clear();
    e.blob.used = 0;
    shadow_on = false;
    shadow = Parked();
    return true;
}

size_t MKEngine::Impl::entry_get(Parked & e) {
    if (live >= 0) throw std::runtime_error("unpark: a parallel slot's state is in the engine, not its own sequence's");
    kv_fold();
    const int x = std::min(e.glo, e.top), y = e.glo < e.ghi ? std::min(e.ghi, e.top) : x; // (its gap's rows below top)
    if (x < y) kv_note(x, y);
    size_t n = 0, kvn = 0;
    for (const HsPiece & p : live_pieces(e.live_off)) blob_at(e.blob, p.off, p.p, p.n, false, false), n += p.n;
    for (const HsPiece & p : kv_pieces(e.kv, x, y)) blob_at(e.blob, p.off, p.p, p.n, false, false), kvn += p.n;
    std::vector<char> held(e.cks.size(), 0); // (a block its slot has held since the entry's copy: not copied)
    for (size_t k = 0; k < e.cks.size(); k++) held[k] = e.cks[k].wgen != 0 && ck[e.cks[k].slot].wgen == e.cks[k].wgen;
    for (size_t k = 0; k < e.cks.size(); k++)
        if (!held[k] && ck[e.cks[k].slot].dmem)
            blob_at(e.blob, e.cks[k].off, static_cast<char *>(ck[e.cks[k].slot].mem), ck_block_bytes(), false, false);
    for (size_t k = 0; k < e.cks.size(); k++) {
        if (held[k]) continue;
        Parked::Ck & c = e.cks[k];
        CkSlot & s = ck[c.slot];
        if (!s.dmem) blob_at(e.blob, c.off, static_cast<char *>(s.mem), ck_block_bytes(), false, true);
        if (c.ring_ok) blob_at(e.blob, c.off + ck_block_bytes(), s.ring, ring_bytes_ck, false, true);
        s.wgen = c.wgen = ++ck_wgen; // (the slot holds this block now)
        n += ck_item_bytes(c.ring_ok);
    }
    wait_device("unpark copies", wd_long());
    if constexpr (MK_TEST_PARK_FLIP != 0) {
        const int p = x > 0 ? 0 : y < e.top ? y : -1; // (test build: a row left on the device, one byte of it flipped there)
        if (p >= 0 && p < (hb.kvq8 ? hb.kvn : hb.ctx)) {
            const HsPiece q = kv_pieces(e.kv, p, p + 1)[0];
            char b;
            CK(cudaMemcpy(&b, q.p, 1, cudaMemcpyDeviceToHost));
            b ^= 1;
            CK(cudaMemcpy(q.p, &b, 1, cudaMemcpyHostToDevice));
            fprintf(stderr, "[mk] MK_TEST_PARK_FLIP: the unpark left row %d on the device: one byte of it flipped\n", p);
        }
    }
    kv_fold(); // (the rows just written: in the other entries' gaps)
    if (memlog)
        fprintf(stderr, "[mk-mem] unpark: %d positions, KV rows %.1f of %.1f MB copied (positions %d .. %d)\n", e.top, kvn / 1e6,
                kv_token_bytes() * (double) e.top / 1e6, x, y);
    return n + kvn;
}

bool MKEngine::Impl::ck_kept(int i) const {
    if (live >= 0) return false; // (a parallel slot's pool: no parked copy refers to it)
    auto has = [&](const Parked & e) {
        for (const auto & c : e.cks)
            if (c.slot == i && c.wgen != 0 && c.wgen == ck[i].wgen) return true;
        return false;
    };
    if (shadow_on && has(shadow)) return true;
    for (const auto & p : parked)
        if (has(p.second)) return true;
    return false;
}

void MKEngine::Impl::side_restore() {
    kv_note(0, sw_hi); // (blob_get writes the kept rows back)
    blob_get(sw_blob);
    wait_device("side request copies", wd_long());
    kv_fold();
    if (shadow_on) { // the kept rows below sw_top are back as side_begin found them: so is the shadow's gap, there
        shadow.glo = sw_top < shadow.top ? std::min(sw_glo, sw_top) : sw_glo;
        shadow.ghi = sw_top < shadow.top ? INT_MAX : sw_ghi;
    }
    book_set(sw_book);
    for (size_t k = 0; k < ck.size(); k++) {
        if (sw_ck[k].saved) ck[k].wgen = ++ck_wgen; // (blob_get wrote its block back)
        ck[k].pos = sw_ck[k].pos;
        ck[k].ctl = sw_ck[k].ctl;
        ck[k].ring_ok = sw_ck[k].ring_ok;
        ck[k].pin = sw_ck[k].pin;
        ck[k].pin_t = sw_ck[k].pin_t;
        ck[k].pending = false;
    }
    sw_on = false;
    hs_bytes = sw_blob.used;
    hs_release(sw_blob);
}

// ---- conversation state in host memory: side requests, parked conversations; Impl "host store" ----
static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void MKEngine::store_budget(size_t bytes) {
    p_->hs_budget = bytes;
    p_->hs_most = SIZE_MAX;
    p_->hs_trim();
}

void MKEngine::store_reserve(size_t bytes) {
    Impl & I = *p_;
    while (I.hs_free.size() * I.hs_chunk < bytes) {
        char * c = I.hs_new();
        if (!c) break;
        I.hs_free.push_back(c);
    }
}

MKEngine::StoreInfo MKEngine::store_info() const {
    StoreInfo s;
    s.budget = p_->hs_cap();
    s.allocated = p_->hs_alloc;
    s.used = p_->hs_used();
    s.parked = (int) p_->parked.size();
    s.last_ms = p_->hs_ms;
    s.last_bytes = p_->hs_bytes;
    s.side_ms = p_->sw_ms_out;
    s.side_park_ms = p_->hs_park_ms;
    s.side_park_bytes = p_->hs_park_bytes;
    return s;
}

void MKEngine::kv_sizes(size_t * per_token, size_t * rings, size_t * state, size_t * checkpoint) const {
    *per_token = p_->kv_token_bytes();
    *rings = p_->ring_bytes();
    *state = p_->ck_block_bytes();
    *checkpoint = p_->ck_block_bytes() + p_->ring_bytes_ck;
}

bool MKEngine::side_begin() {
    Impl & I = *p_;
    if (I.sw_on) throw std::runtime_error("side_begin: a side request is already running");
    // (a slot call swaps a lane's rows and checkpoints in, which the side request would keep aside as its own)
    if (!I.lanes.empty()) throw std::runtime_error("side_begin: parallel slots are open");
    // a capped store whose next try is due: here, where the caller can still make room for the copies within the cap (the
    // side request's own copies would drop the kept sequence when it fails)
    if (I.hs_most != SIZE_MAX && !I.hs_short() && I.hs_alloc + I.hs_chunk <= I.hs_budget) {
        char * c = I.hs_new();
        if (!c) return false;
        I.hs_free.push_back(c);
    }
    const auto t0 = std::chrono::steady_clock::now();
    I.hs_quiesce();
    I.kv_fold(); // (the shadow's gap as the side request finds it, which side_restore gives it back)
    I.sw_glo = I.shadow.glo;
    I.sw_ghi = I.shadow.ghi;
    I.sw_book = I.book_get();
    I.sw_ck.clear();
    for (const auto & k : I.ck) I.sw_ck.push_back({k.pos, k.ctl, k.ring_ok, false, k.pin, k.pin_t});
    I.sw_top = I.seq_top();
    I.sw_hi = I.sw_rhi = 0;
    I.sw_broken = false;
    I.sw_on = true; // (from here a CUDA error drops the kept sequence: the C API calls side_drop)
    bool ok = false;
    try {
        // (no live state to copy: the first chunk of sw_need's copies, so that a store without room refuses here)
        ok = I.keep_live ? I.live_put(I.sw_blob) : I.blob_room(I.sw_blob, 1);
    } catch (const std::bad_alloc &) { // (no host memory for the blob's lists: as a full store)
    }
    I.wait_device("side request copies", I.wd_long());
    if (!ok) { // (the store is full: nothing changed)
        I.sw_on = false;
        I.hs_release(I.sw_blob);
        return false;
    }
    for (auto & k : I.ck) k.pos = -1;
    reset();
    I.sw_ms_out = ms_since(t0);
    return true;
}

int MKEngine::side_end() {
    Impl & I = *p_;
    if (!I.sw_on) throw std::runtime_error("side_end: no side request is running");
    const auto t0 = std::chrono::steady_clock::now();
    I.hs_quiesce();
    if (I.sw_broken) {
        side_drop();
        return 0;
    }
    Impl::after_launch([&] { I.side_restore(); }, "side_end");
    I.hs_ms = ms_since(t0);
    return 1;
}

int MKEngine::side_end_park(int max_checkpoints, int * id) {
    Impl & I = *p_;
    if (!I.sw_on) throw std::runtime_error("side_end_park: no side request is running");
    *id = 0;
    I.hs_park_ms = 0;
    I.hs_park_bytes = 0;
    auto t0 = std::chrono::steady_clock::now();
    I.hs_quiesce();
    if (I.sw_broken) { // (the kept sequence is lost: the side request's conversation stays, with its checkpoints)
        I.sw_on = false;
        I.hs_release(I.sw_blob);
        return 0;
    }
    if (!I.seq.empty()) {
        const int pid = I.park_entry(max_checkpoints); // (before side_restore writes the kept sequence's rows and blocks back)
        if (pid > 0) {
            *id = pid;
            I.hs_park_bytes = I.hs_bytes;
            I.hs_park_ms = ms_since(t0);
        }
        t0 = std::chrono::steady_clock::now();
    }
    try {
        Impl::after_launch([&] { I.side_restore(); }, "side_end_park");
    } catch (...) { // (the caller gets no id with an error: the entry would stay in the store for good)
        park_drop(*id);
        *id = 0;
        throw;
    }
    I.hs_ms = ms_since(t0);
    return 1;
}

int MKEngine::side_unpark(int id) {
    Impl & I = *p_;
    if (!I.sw_on) throw std::runtime_error("side_unpark: no side request is running");
    if (!I.seq.empty()) throw std::runtime_error("side_unpark: the side request has a sequence already");
    auto it = I.parked.find(id);
    if (it == I.parked.end()) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    I.hs_quiesce();
    Impl::Parked & e = it->second;
    const int top = std::max({e.book.kv_top, (int) e.book.seq.size(), e.book.ctl.dn_c});
    if (!I.sw_broken) { // room for what the kept sequence moves out first (else nothing changes)
        const int rows = std::min(I.sw_top, (top + MAXD + Impl::SW_BLK - 1) / Impl::SW_BLK * Impl::SW_BLK) - I.sw_hi;
        size_t need = I.kv_token_bytes() * (size_t) std::max(0, rows) + 2 * I.hs_chunk; // (+ the last chunks' slack)
        if (I.hb.kvwin > 0 && I.keep_live) need += I.ring_bytes() / I.hb.kvrc * (size_t) (I.hb.kvrc - I.sw_rhi);
        for (const auto & c : e.cks)
            if (I.sw_ck_held(c.slot)) need += I.ck_block_bytes() + (I.sw_ck[c.slot].ring_ok ? I.ring_bytes_ck : 0);
        if (need > I.hs_room()) return 0;
    }
    I.sw_need(top, true); // (the entry's rows, every ring slot)
    for (const auto & c : e.cks)
        if (!I.sw_ck_take(c.slot)) I.sw_ck[c.slot].pos = -1; // (no room after all: the kept sequence loses that checkpoint)
    try {
        I.hs_bytes = I.entry_get(e);
        I.book_set(e.book);
    } catch (const MKCudaError &) {
        throw;
    } catch (...) {
        // no host memory part way, the entry's state on the device: the side request is empty again, as side_begin left it
        // (the kept sequence stays aside, the entry parked)
        reset();
        throw;
    }
    for (const auto & c : e.cks) {
        Impl::CkSlot & s = I.ck[c.slot];
        s.pos = c.pos;
        s.ctl = c.ctl;
        s.ring_ok = c.ring_ok;
        s.pin = c.pin;
        s.pin_t = c.pin_t;
        s.pending = false;
    }
    I.hs_ms = ms_since(t0);
    I.hs_release(e.blob);
    I.parked.erase(it);
    return 1;
}

void MKEngine::side_drop() {
    Impl & I = *p_;
    if (!I.sw_on) return;
    I.sw_on = false;
    if (cudaStreamSynchronize(0) != cudaSuccess) cudaGetLastError(); // (a failed call's copies into sw_blob land first)
    I.hs_release(I.sw_blob);
    reset();
}

bool MKEngine::side_active() const { return p_->sw_on; }

int MKEngine::park(int max_checkpoints) {
    p_->own_live();
    Impl & I = *p_;
    if (I.sw_on) throw std::runtime_error("park: a side request is running");
    if (I.seq.empty()) return 0;
    I.hs_quiesce();
    return I.park_entry(max_checkpoints);
}

bool MKEngine::unpark(int id) {
    p_->own_live();
    Impl & I = *p_;
    if (I.sw_on) throw std::runtime_error("unpark: a side request is running");
    auto it = I.parked.find(id);
    if (it == I.parked.end()) return false;
    if (!it->second.book.spans.empty()) I.rope_own_check(); // (an entry with images: before anything changes)
    const auto t0 = std::chrono::steady_clock::now();
    reset(); // (the live sequence and its checkpoints go)
    I.hs_quiesce();
    I.shadow_drop(); // (and the shadow of it: the device takes this entry's rows)
    Impl::Parked & e = it->second;
    Impl::after_launch([&] { // (the device has the entry's state before the host has its sequence)
        I.hs_bytes = I.entry_get(e);
        I.book_set(e.book);
    }, "unpark");
    for (const auto & c : e.cks) {
        Impl::CkSlot & s = I.ck[c.slot];
        s.pos = c.pos;
        s.ctl = c.ctl;
        s.ring_ok = c.ring_ok;
        s.pin = c.pin;
        s.pin_t = c.pin_t;
        s.pending = false;
    }
    I.hs_ms = ms_since(t0);
    // the entry stays as the shadow: the device holds every row of it now
    e.glo = INT_MAX;
    e.ghi = 0;
    I.shadow = std::move(e);
    I.shadow_on = true;
    I.parked.erase(it);
    return true;
}

bool MKEngine::park_drop(int id) {
    Impl & I = *p_;
    auto it = I.parked.find(id);
    if (it == I.parked.end()) return false;
    I.hs_release(it->second.blob);
    I.parked.erase(it);
    return true;
}

size_t MKEngine::park_need(int max_checkpoints) const {
    const Impl::OwnPeek own(*p_);
    const Impl & I = *p_;
    if (I.seq.empty()) return 0;
    size_t n = I.kv_token_bytes() * (size_t) I.seq_top() + I.live_bytes();
    for (int si : I.park_cks(max_checkpoints)) n += I.ck_block_bytes() + (I.ck[si].ring_ok ? I.ring_bytes_ck : 0);
    return (n + I.hs_chunk - 1) / I.hs_chunk * I.hs_chunk;
}
