// MKEngine::Impl: the batched prefill's host side (chunks, the GEMM / attention launches, checkpoints on the way).

#include "engine_impl.h"

namespace {

// Host: work split for a chunk of T queries at n0 on `slots` resident CTAs.  The items of the last, partial
// wave (the highest q tiles of the last kv heads) are split into S tile ranges when that shortens the tail;
// S = 1 / nfull = all items: no split.  part_floats: capacity of the partials buffer.
inline void a2_plan(int T, int n0, int slots, size_t part_floats, int & nfull, int & S) {
    const int nqt = (T + A2_Q - 1) / A2_Q, N = nqt * NKV, rem = slots > 0 ? N % slots : 0;
    nfull = N;
    S = 1;
    if (rem == 0) return;
    const int qt = (N - rem) % nqt; // smallest tail item
    const int ntile_min = (n0 + qt * A2_Q + std::min(A2_Q, T - qt * A2_Q) - 1) / A2_K + 1;
    const int smax = std::min(std::min(32, ntile_min / 2), (int) std::min<size_t>(1024, part_floats / ((size_t) A2_PART * rem)));
    double best = 1.0; // tail length in item times
    for (int s = 2; s <= smax; s++) {
        const double t = (double) ((rem * s + slots - 1) / slots) / s;
        if (t < best - 0.02) {
            best = t;
            S = s;
        }
    }
    if (S > 1) nfull = N - rem;
}

// pk_attn_prep for chunk rows 0 .. T - 1 at n0, in launches of at most kvrc rows when the slots have MK_KV_WIN rings
// (kvrc > 0): within one launch, rows t and t + kvrc would store their q8 copies to the same ring row with nothing ordering
// the two blocks, and the ring must end up holding the later row. (A chunk is longer than the ring only with MK_EXACT=0
// and a small window: MK_EXACT lowers the cap to kvrc, pf_cap_eff.)
inline void attn_prep_rows(int T, int n0, int slot, const float * qn, const float * kn, int do_q, int kvrc) {
    const int step = kvrc > 0 ? kvrc : T;
    for (int a = 0; a < T; a += step) mkl::pk_attn_prep(std::min(step, T - a), n0, slot, qn, kn, do_q, a);
}

} // namespace

// MK_PF_CAP: tokens per prefill chunk (multiple of 128); scratch 0.25 MB per token (MK_EXACT, every gate / up pair fused)
// to 0.32 MB (a pair not fused): pf_scratch_bytes. Unset: pf_cap_def (2048, or the KV fit check's pf_cap_fit)
int MKEngine::Impl::pf_cap_req() const {
    const std::optional<int> e = mkenv::opt_int("MK_PF_CAP");
    return e ? std::max(128, std::min(2048, *e / 128 * 128)) : pf_cap_def;
}

// the chunk pf_init allocates for: pf_cap_req, but no longer than the KV window rings (kvrc rows) when MK_EXACT checkpoints
// keep them (ring_ck), whose ring_snap_rows runs after a whole chunk, which must not wrap a ring
int MKEngine::Impl::pf_cap_eff(bool ring_ck, int kvrc) const {
    const int cap = pf_cap_req();
    return ring_ck && cap > kvrc ? kvrc / 128 * 128 : cap;
}

// pf_init's scratch in bytes at `cap` tokens (ex: MK_EXACT), dalloc's 16-byte pads included: keep in step with pf_init (the
// loader compares the two after pf_init)
size_t MKEngine::Impl::pf_scratch_bytes(int cap, bool ex) {
    const size_t c = cap;
    if (pf_head) return 4 * (c * 4 + 16); // (rs, tok, erow, amax)
    size_t y0 = 0, y1 = 0;
    pf_y_floats(cap, ex, y0, y1);
    return c * D * 4 * 2 + c * 4 + c * (FF + 2 * D + QKV) * 2 + y0 * 4 + y1 * 4 + c * VD * 4 + c * 2 * NVH * 4 +
           (size_t) 8 * c * 2 * NVH * 4 + (c + 1) * D * 4 + c * NH * HD * 2 + 3 * c * 4 + 14 * 16;
}

// y0: [cap][FF] for the two-GEMM gate / up path (gate's output); every pair fused: QG, the most its other users need.
// y1: [cap][FF] for that path (up's fp32 output) and as a2_plan's tail-split partials (non-exact mode: its capacity bounds
// the split count, i.e. the numerics, so it stays FF there). In MK_EXACT mode with every gate / up pair fused (same-type or
// V2 mixed), y1's other users need VD floats per token (DeltaNet z; attention k / v, 2 KVD; EXA partials, whose split is
// numerically free): 45 KB less per token. MK_PF_Y1=1: always FF.
void MKEngine::Impl::pf_y_floats(int cap, bool ex, size_t & y0, size_t & y1) {
    bool all_fused = true;
    for (int L = 0; L < NL; L++) all_fused &= glu_fused(hw.L[L].fg, hw.L[L].fu) || glu_mix(hw.L[L].fg, hw.L[L].fu, 0);
    y0 = (size_t) cap * (all_fused ? QG : FF);
    y1 = (size_t) cap * (ex && all_fused && mkenv::env_int("MK_PF_Y1", 0) != 1 ? VD : FF);
}

size_t MKEngine::Impl::pf_carve(PBufs & b, float *& stg, uint8_t * base, int cap_, bool ex) {
    const size_t cap = cap_;
    size_t y0 = 0, y1 = 0, at = 0;
    pf_y_floats(cap_, ex, y0, y1);
    const auto take = [&](auto *& p, size_t n) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(reinterpret_cast<uintptr_t>(base) + at);
        at = (at + n * sizeof(*p) + 511) & ~(size_t) 511;
    };
    b.cap = cap_;
    take(b.ab, (size_t) 8 * cap * 2 * NVH);
    take(b.gb, cap * 2 * NVH);
    take(stg, cap * D);
    take(b.y0, y0);
    take(b.y2, cap * VD);
    take(b.qh, cap * NH * HD);
    take(b.y1, y1);
    take(b.xh2, cap * (FF + 2 * D + QKV));
    b.xh = b.xh2 + cap * FF;
    b.dq = b.xh + cap * 2 * D;
    static_assert(129 * D * sizeof(float) <= 128 * FF * sizeof(__half), "cap + 1 rows of h in cap rows of xh2");
    b.h = reinterpret_cast<float *>(b.xh2);
    b.xm = b.h;
    take(b.x, cap * D);
    return at;
}

void MKEngine::Impl::pf_kernel_attrs() {
    mmh_attr<pf::TQ4K, false>();
    mmh_attr<pf::TQ5K, false>();
    mmh_attr<pf::TQ6K, false>();
    mmh_attr<pf::TQ80, false>();
    mmh_attr<pf::TIQ4, false>();
    mmh_attr<pf::TIQ4NL, false>();
    mmh_attr<pf::TQ3K, false>();
    mmh_attr<pf::TIQ3S, false>();
    mmh_attr<pf::TQ4K, true>();
    mmh_attr<pf::TQ5K, true>();
    mmh_attr<pf::TIQ4, true>();
    mmh_attr<pf::TQ4K, false, 1>();
    mmh_attr<pf::TQ5K, false, 1>();
    mmh_attr<pf::TQ80, false, 1>();
    mmh_attr<pf::TIQ4, false, 1>();
    mmh_attr<pf::TIQ4NL, false, 1>();
    mmh_attr<pf::TQ4K, true, 1>();
    mmh_attr<pf::TQ5K, true, 1>();
    mmh_attr<pf::TIQ4, true, 1>();
    mmh_attr<pf::TQ6K, false, 1>();
    mmh_attr<pf::TQ3K, false, 1>();
    mmh_attr<pf::TIQ3S, false, 1>();
    glu_mix_attr();
}

void MKEngine::Impl::pf_init() {
    if (pf_ready) return;
    const int req = pf_cap_req(), cap = pf_cap_eff(ring_bytes_ck > 0, hb.kvrc);
    if (const auto e = mkenv::opt_int("MK_PF_CAP"); e && *e != req)
        fprintf(stderr, "[mk] MK_PF_CAP %d -> %d (a multiple of 128, 128 .. 2048)\n", *e, req);
    if (cap != req)
        fprintf(stderr, "[mk] MK_PF_CAP %d -> %d: MK_EXACT checkpoints keep the KV window rings, %d rows (MK_KV_WIN=%d), and a "
                        "prefill chunk must not wrap them\n", req, cap, hb.kvrc, hb.kvwin);
    if (mk_verbose()) fprintf(stderr, "[mk] prefill chunk: %d tokens (MK_PF_CAP %d)\n", cap, req);
    hp.cap = cap;
    mem_mark("before prefill scratch");
    pf_y_floats(cap, exact, y0_floats, y1_floats);
    if (pf_head) {
        pf_carve(hp, pf_stg, lent_dev(), cap, exact); // (its bytes: lent_n)
        CK(cudaStreamCreateWithFlags(&lent_st, cudaStreamNonBlocking));
        for (cudaEvent_t * e : {&lent_ev, &lent_done}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        CK(cudaEventCreate(&lent_t));
    } else {
        hp.x = dalloc<float>((size_t) cap * D);
        pf_stg = hp.xm = dalloc<float>((size_t) cap * D);
        // one block, which takes the attention's partial sums as a whole (ex_part): xh2, the ffn_down input; xh, the other
        // GEMMs' inputs, K = D, VD (attention / delta-net out) or 2 D (MTP eh); dq, a delta-net layer's q / k / v
        hp.xh2 = dalloc<__half>((size_t) cap * (FF + 2 * D + QKV));
        hp.xh = hp.xh2 + (size_t) cap * FF;
        hp.dq = hp.xh + (size_t) cap * 2 * D;
        hp.y0 = dalloc<float>(y0_floats);
        hp.y1 = dalloc<float>(y1_floats);
        hp.y2 = dalloc<float>((size_t) cap * VD);
        hp.gb = dalloc<float>((size_t) cap * 2 * NVH);
        hp.ab = dalloc<float>((size_t) 8 * cap * 2 * NVH);
        hp.h = dalloc<float>((size_t) (cap + 1) * D);
        hp.qh = dalloc<__half>((size_t) cap * NH * HD);
    }
    hp.rs = dalloc<float>(cap);
    hp.tok = dalloc<int>(cap);
    hp.erow = dalloc<int>(cap);
    hp.amax = dalloc<int>(cap);
    hp.emb = nullptr; // (emb_reserve)
    hp.wsrow = exact ? 1 : 0;
    mem_mark("prefill scratch");
    CK(mkl::set_cP(&hp, sizeof(PBufs)));
    pf_kernel_attrs();
    if (const auto e = mkenv::opt_int("MK_PF_BN")) { // force one GEMM token tile (tuning / tests); 0 = by prompt size
        pf_bn_force = *e;
        if (pf_bn_force != 0 && pf_bn_force != 32 && pf_bn_force != 64 && pf_bn_force != 128)
            throw std::runtime_error("MK_PF_BN: 0, 32, 64 or 128");
    }
    mkl::pk_attn_attr();
    int dev = 0, nsm = 0, occ = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    mkl::pk_attn2_occupancy(&occ);
    a2_slots = nsm * occ;
    // MK_ATTN_S8 (q8 cache): 1 = int8 Q K^T, Q scales per 32-dim block (pk_attn9); 0 = off (pk_attn2)
    if (const auto e = mkenv::opt_int("MK_ATTN_S8")) {
        if (*e != 0 && *e != 1) throw std::runtime_error("MK_ATTN_S8: 0 or 1");
        attn_s8 = *e;
    }
    if (attn_s8) {
        int occ8 = 0;
        mkl::pk_attn9_occupancy(&occ8);
        if (occ8 != occ) { // the split plan assumes pk_attn2's residency
            fprintf(stderr, "[mk] prefill attention: pk_attn9 runs %d blocks per SM here, pk_attn2 %d, which the split plan "
                            "assumes: MK_ATTN_S8 %d -> 0 (fp16 Q K^T, slower)\n", occ8, occ, attn_s8);
            attn_s8 = 0;
        }
    }
    // MK_EXACT: pk_attn9's EXA form (absolute key segments of MK_EXACT_SEG positions, default 4096); other prefill
    // attention kernels run unsplit (one online softmax per row over absolute tiles)
    if (exact) {
        attn_split = false;
        if (const auto e = mkenv::opt_int("MK_EXACT_SEG")) ex_segt = std::max(1, *e / A2_K);
        for (int s = 0; s < N_ATT_SLOTS; s++)
            if (hb.kvrow[s]) ex_segt = std::max(2, ex_segt / 2 * 2); // (pk_attn9r takes two key tiles per step)
        if (const auto e = mkenv::opt_int("MK_EXACT_SPLIT")) ex_split = *e != 0;
        mkl::pk_attn9_exa_attr();
    }
    // MK_PFX (bits, each a non-default launch order): 1 pf_fork off, 4 pk_ab2 after the DN in-projection join (not
    // before it), 8 attention k on pf_s2 and v on pf_s3 next to q (not k then q on stream 0, v on pf_s2); other bits are
    // ignored (the kernels they selected are not in the build)
    if (const char * e = getenv("MK_PFX")) {
        pfx_bits = (int) mkenv::parse_int("MK_PFX", e, INT_MIN, INT_MAX).value_or(0);
        if (pfx_bits & ~(1 | 4 | 8)) fprintf(stderr, "[mk] warning: MK_PFX=%s: only bits 1, 4 and 8 are read\n", e);
        pfx_bits &= 1 | 4 | 8;
    }
    pf_fork = !(pfx_bits & 1);
#if MK_PF_INFCHK
    pf_fork = false; // (chk_set's site / layer are stream-ordered on stream 0)
#endif
    if (k8_ab || pf_fork) { // MK_K8 bit 1: pk_ab2's stream; pf_fork: the side GEMMs' (non-blocking: ordered by events)
        CK(cudaStreamCreateWithFlags(&pf_s2, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&pf_e0, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&pf_e1, cudaEventDisableTiming));
    }
    if (pf_fork) {
        CK(cudaStreamCreateWithFlags(&pf_s3, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&pf_e2, cudaEventDisableTiming));
    }
    if (const auto e = mkenv::opt_int("MK_PF_SYNC")) pf_sync = *e != 0;
    if (const auto e = mkenv::opt_int("MK_PF_GAPS")) pf_gaps = *e != 0;
    for (cudaEvent_t & e : pf_cev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    mem_mark("prefill kernel attributes");
    pf_ready = true;
}

// The settings that only place work, read for every prefill run, so that one load can time both arms
void MKEngine::Impl::pf_switches() {
    pf_slots = mkenv::env_ll("MK_PF_SLOTS", 1, 0, 1) != 0;
    pf_part_lvl = (int) mkenv::env_ll("MK_PF_PARTS", 2, 0, 2);
    pf_apart = pf_head && mkenv::env_ll("MK_PF_HEAD", 1, 0, 2) == 0;
    pf_lastw = last_window();
}

auto MKEngine::Impl::ex_plan(int T, int n0, std::pair<size_t, size_t> cap, bool late) -> ExPlan {
    const int nqt = (T + A2_Q - 1) / A2_Q, N = nqt * NKV, P = std::max(1, a2_slots), segt = ex_segt;
    if (!ex_split) return {N, 1, 0, 0};
    const auto key = std::make_tuple(T, n0, cap.first, cap.second, late);
    const auto f = ex_memo.find(key);
    if (f != ex_memo.end()) return f->second;
    if (ex_memo.size() > 4096) ex_memo.clear();
    // costs in key tiles (~2.6 us of one CTA): c0 per CTA (Q fragments, pipeline fill); cf per fold of a segment into R
    // (R.o read + write, 192 KB at a resident CTA's share of DRAM bandwidth); cw per partial slot written; cc per slot
    // read by pk_attn9_combx (the whole GPU's bandwidth, after the attention kernel)
    const double c0 = 2.0, cf = 4.0, cw = 3.0, cc = 0.04;
    std::vector<int> nt(N); // key tiles of each item
    for (int i = 0; i < N; i++) {
        const int t0 = i % nqt * A2_Q;
        nt[i] = (n0 + t0 + std::min(A2_Q, T - t0) - 1) / A2_K + 1;
    }
    std::vector<double> fr; // the slots' busy-until times (min-heap)
    auto sim = [&](int nfull, int S, int h) {
        fr.assign(P, 0.0);
        auto run = [&](double d) {
            std::pop_heap(fr.begin(), fr.end(), std::greater<double>());
            fr.back() += d;
            std::push_heap(fr.begin(), fr.end(), std::greater<double>());
        };
        for (int i = 0; i < nfull; i++) run(nt[i] + c0 + cf * ((nt[i] - 1) / segt));
        const int ns = N - nfull;
        for (int u = 0; u < (ns > 0 ? S : 0); u++)
            for (int j = 0; j < ns; j++) {
                const int t = nt[nfull + j], k0 = u == 0 ? 0 : h + u - 1, k1 = u == 0 ? h : k0 + 1;
                if (k0 * segt >= t) {
                    run(0.1); // (idle unit)
                    continue;
                }
                const int e = std::min(t, k1 * segt);
                run(e - k0 * segt + c0 + cw + (u == 0 ? cf * ((e - 1) / segt) : 0.0));
            }
        // + pk_attn9_combx: one more launch, reads S partial slots per split item. late: a slot's 99 KB take 1.5 tiles of the
        // bus, and about 130 + T of them fit beside the kernels that follow
        return *std::max_element(fr.begin(), fr.end()) + (ns > 0 ? c0 + cc * ns * S : 0.0) +
               (late ? 1.5 * std::max(0, ns * S - (130 + T)) : 0.0);
    };
    ExPlan best{N, 1, 0, 0};
    double bt = sim(N, 1, 0);
    const int rem = N % P;
    for (const int ns : {rem, rem + P}) {
        if (ns <= 0 || ns > N) continue;
        int mx = 0; // the most segments of a split item
        for (int j = N - ns; j < N; j++) mx = std::max(mx, (nt[j] + segt - 1) / segt);
        for (int h = 1; h < mx; h++) {
            const int S = 1 + mx - h;
            const size_t na = cap.first / S; // (split items whose slots fit the first buffer)
            if ((size_t) ns > na + cap.second / S) continue;
            const double t = sim(N - ns, S, h);
            if (t < bt) bt = t, best = {N - ns, S, h, (int) std::min<size_t>(na, ns)};
        }
    }
    ex_memo[key] = best;
    return best;
}

void MKEngine::Impl::attn(int T, int n, int slot, int r0) {
    const int kb = hb.kvb[0][slot], vb = hb.kvb[1][slot];
    const bool rowf = hb.kvrow[slot]; // (pk_attn9r is the one prefill kernel that reads the row format)
    if (exact && hb.kvq8 && (attn_s8 == 1 || rowf)) { // MK_EXACT: pk_attn9's EXA form
        const int N = (T + A2_Q - 1) / A2_Q * NKV;
        const bool pcs = hb.kvrp[0][slot] || hb.kvrp[1][slot]; // (the chunk runs in pieces: pf_run)
        const ExPlan p = ex_plan(T, n, ex_cap(pcs), pf_late);
        const auto pt = ex_part(pcs);
        if (pf_lends()) {
            size_t k[2];
            ex_extent(p, T, k);
            lent_write(pt.first, k[0]);
            lent_write(pt.second, k[1]);
        }
        const int grid = p.nfull + (N - p.nfull) * p.S;
        if (rowf) mkl::pk_attn9r(kb, vb, true, grid, T, n, slot, p.nfull, p.S, pt.first, r0, ex_segt, p.h, pt.second, p.nA);
#if KV_OLD
        else if (kv_k6v5(slot))
            mkl::pk_attn9<true, true, 6, 5>(grid, T, n, slot, p.nfull, p.S, pt.first, r0, ex_segt, p.h, pt.second, p.nA);
        else if (kv_k5v5(slot))
            mkl::pk_attn9<true, true, 5, 5>(grid, T, n, slot, p.nfull, p.S, pt.first, r0, ex_segt, p.h, pt.second, p.nA);
        else if (hb.kvb[0][slot] != 8)
            mkl::pk_attn9<true, true>(grid, T, n, slot, p.nfull, p.S, pt.first, r0, ex_segt, p.h, pt.second, p.nA);
        else if (hb.kvb[1][slot] == 8) mkl::pk_attn9<false, true, 0, 8>(grid, T, n, slot, p.nfull, p.S, pt.first, r0, ex_segt, p.h, pt.second, p.nA);
        else mkl::pk_attn9<false, true>(grid, T, n, slot, p.nfull, p.S, pt.first, r0, ex_segt, p.h, pt.second, p.nA);
#endif
        if (N > p.nfull) mkl::pk_attn9_combx(N - p.nfull, T, n, p.nfull, p.S, ex_segt, p.h, r0, pt.first, pt.second, p.nA);
        return;
    }
    // y1 (k, v of the layer) is free between pk_attn_prep and the FFN: partials of split items
    const int N = (T + A2_Q - 1) / A2_Q * NKV;
    int nfull = N, S = 1;
    if (attn_split) a2_plan(T, n, a2_slots, y1_floats, nfull, S);
    if (r0 && N > nfull) // (r0 != 0 only with MK_EXACT, which runs unsplit)
        throw std::runtime_error("prefill attention: the split merge (pk_attn2_comb) has no row offset");
    const int grid = nfull + (N - nfull) * S;
    if (hb.kvq8) {
        // pk_attn9 reads K in any MK_KV format (low-bit tiles are expanded to int8 in its staging) and any V format
        // (a9_cv converts). Rotated K too: pk_attn_prep rotates Q (fp32 fwht256) before its fp16 store to qh, so the
        // int8 Q fragments are rotated as well; pk_attn_out un-rotates a rotated V's output for every kernel. MK_ATTN_S8=0
        // keeps pk_attn2 (fp16 Q) for comparison.
        const bool kl = hb.kvb[0][slot] != 8; // low-bit K: the expanding instantiation (q8 K: the plain kernel)
        if (rowf) {
            mkl::pk_attn9r(kb, vb, false, grid, T, n, slot, nfull, S, hp.y1, r0, 0, 0, nullptr, 0);
        }
#if KV_OLD
        else if (attn_s8 == 1) {
            if (kv_k6v5(slot)) mkl::pk_attn9<true, false, 6, 5>(grid, T, n, slot, nfull, S, hp.y1, r0);
            else if (kv_k5v5(slot)) mkl::pk_attn9<true, false, 5, 5>(grid, T, n, slot, nfull, S, hp.y1, r0);
            else if (kl) mkl::pk_attn9<true>(grid, T, n, slot, nfull, S, hp.y1, r0);
            else if (hb.kvb[1][slot] == 8) mkl::pk_attn9<false, false, 0, 8>(grid, T, n, slot, nfull, S, hp.y1, r0);
            else mkl::pk_attn9<false>(grid, T, n, slot, nfull, S, hp.y1, r0);
        }
        else mkl::pk_attn2<true>(grid, T, n, slot, nfull, S, hp.y1, r0);
#endif
    } else {
        mkl::pk_attn2<false>(grid, T, n, slot, nfull, S, hp.y1, r0);
    }
    if (N > nfull) mkl::pk_attn2_comb(dim3(N - nfull, 6 * A2_Q / 8), T, nfull, S, hp.y1); // (a row per warp)
}

auto MKEngine::Impl::last_piece(int n, int a, int T, int slot) const -> LastPiece {
    const bool ring = hb.kvrp[0][slot] || hb.kvrp[1][slot];
    const int p = n + a, G = ring ? hb.kvrc : ex_segt * A2_K, st = p < pf_lastw ? 0 : (p - pf_lastw) / G * G;
    const int b = std::min(T, pf_lastw + st + G - n);
    if (!ring) return {b, st};
    // (a launch's rows share the ring / main split of their partition, which is counted from st too)
    const int e = (p - st) / ATT_BUCKET + 1, wb = (hb.kvwin + ATT_BUCKET - 1) / ATT_BUCKET;
    // Counted from st the window can start up to a partition later than counted from 0, and the main buffers end where the
    // latest window counted from 0 starts (kv_main_rows): there a row reads everything
    if (st + (e - 1 - wb) * ATT_BUCKET > hb.kvn) return {pf_piece(n, a, T), 0};
    return {std::min(b, st + e * ATT_BUCKET - n), st};
}

void MKEngine::Impl::attn_last(int T, int n, int slot, const LayerW & W) {
    const bool ring = hb.kvrp[0][slot] || hb.kvrp[1][slot];
    struct Ptrs { int8_t * p[2][N_ATT_SLOTS]; __half * s[2][N_ATT_SLOTS]; };
    static_assert(offsetof(Bufs, kvs) == offsetof(Bufs, kvp) + sizeof(Ptrs::p), "Bufs: kvp, kvs");
    // the kernel counts positions from st: it sees main buffers that begin there
    const auto view = [&](int st) {
        Ptrs v;
        memcpy(v.p, hb.kvp, sizeof v.p);
        memcpy(v.s, hb.kvs, sizeof v.s);
        for (int w = 0; w < 2; w++) {
            v.p[w][slot] += (size_t) st * (HD * hb.kvb[w][slot] / 8);
            v.s[w][slot] += (size_t) st * (HD / 32);
        }
        CK(mkl::set_cBs_async(&v, sizeof v, live_view * sizeof(Bufs) + offsetof(Bufs, kvp), cudaMemcpyHostToDevice, 0));
    };
    int cur = 0; // the position the device's view begins at
    // Nothing else uploads these pointers again: left moved by an exception, every later row of this layer would be stored and read
    // cur rows off while the host's copies (park, slots, saved conversations) go to the right place: wrong replies without an error
    struct Back {
        const decltype(view) & to;
        const int & cur;
        ~Back() {
            for (int i = 0; cur && i < 2; i++) {
                try {
                    to(0);
                    return;
                } catch (...) {
                    cudaGetLastError();
                }
            }
            if (!cur) return;
            fprintf(stderr, "[mk] the CUDA error repeats while the last attention layer's view is put back: exiting with code 4\n");
            fflush(stdout);
            fflush(stderr);
            _exit(4);
        }
    } back{view, cur};
    if (!ring) pf_time("attn_prep", [&] { mkl::pk_attn_prep(T, n, slot, W.qn, W.kn, 1, 0); }); // (the partial sums may take k / v's place)
    for (int a = 0; a < T;) {
        const LastPiece q = last_piece(n, a, T, slot);
        const int rows = q.b - a;
        if (ring) {
            if (cur) view(0), cur = 0; // (the prep stores the rows at their positions)
            pf_time("attn_prep", [&] { mkl::pk_attn_prep(rows, n, slot, W.qn, W.kn, 1, a); }, rows);
        }
        if (q.st != cur) view(cur = q.st);
        if (cur && fault_now && fault_kind == 3) fault_inject();
        pf_time("attn", [&] { attn(rows, n + a - q.st, slot, a); }, rows);
        a = q.b;
    }
    if (cur) view(0), cur = 0;
}

int MKEngine::Impl::pf_nb(int ntok, int nrt) const {
    if (pf_bn_force) return pf_bn_force;
    if (ntok > 384) return 128;
    const int n32 = nrt * ((ntok + 31) / 32), n64 = nrt * ((ntok + 63) / 64), n128 = nrt * ((ntok + 127) / 128);
    const double t32 = 0.80 * (n32 <= nsm ? 1.0 : 1.77 * ((n32 + 2 * nsm - 1) / (2 * nsm)));
    const double t64 = 0.95 * ((n64 + nsm - 1) / nsm), t128 = 1.44 * ((n128 + nsm - 1) / nsm);
    return t32 <= t64 && t32 <= t128 ? 32 : t64 <= t128 ? 64 : 128;
}

int MKEngine::Impl::pf_parts(int ntok, int nrt, bool whole, PfPart (&part)[2]) const {
    part[0] = {ntok, pf_nb(ntok, nrt)};
    if (whole || pf_bn_force) return 1;
    // the time of a launch in waves of nsm CTAs at NB 128, by what a wave takes at each NB on the model's large matrices
    // (NB 32: two CTAs share an SM once there are more of them than SMs)
    const auto waves = [&](int rows, int nb) {
        const int n = nrt * ((rows + nb - 1) / nb), w = (n + nsm - 1) / nsm;
        return nb == 128 ? 1.0 * w : nb == 64 ? 0.56 * w : n <= nsm ? 0.38 : 0.66 * ((n + 2 * nsm - 1) / (2 * nsm));
    };
    int n = 1;
    double best = waves(ntok, part[0].nb) - 0.1; // (less than a tenth of a wave: not worth another plan)
    for (const int nb : {128, 64, 32})
        if (const double t = waves(ntok, nb); t < best) best = t, part[0] = {ntok, nb};
    for (int a = 128; a < ntok; a += 128)
        for (const int nb : {128, 64, 32})
            if (const double t = waves(a, 128) + waves(ntok - a, nb) + 0.03; t < best) // (+ the second launch)
                best = t, n = 2, part[0] = {a, 128}, part[1] = {ntok - a, nb};
    return n;
}

void MKEngine::Impl::pf_shape_check(const Mat & m, int rows) {
    if (m.K % (2 * pf::BK) != 0 || m.N % rows != 0)
        throw std::runtime_error("prefill GEMM: unsupported matrix shape K " + std::to_string(m.K) + " x N " + std::to_string(m.N) +
                                 " (needs K % " + std::to_string(2 * pf::BK) + " == 0 and N % " + std::to_string(rows) + " == 0)");
}
#if MK_PF_INFCHK
void MKEngine::Impl::chk_set(int layer, int site) {
    if (layer >= 0) CK(mkl::set_chk_layer_async(&layer, sizeof(int), 0, cudaMemcpyHostToDevice, 0));
    if (site >= 0) CK(mkl::set_chk_site_async(&site, sizeof(int), 0, cudaMemcpyHostToDevice, 0));
}

void MKEngine::Impl::chk_mat(const Mat & m) { // a GEMM's site and layer, from its matrix
    for (int l = 0; l < NLA; l++) {
        const LayerW & W = hw.L[l];
        const Mat * ms[10] = {&W.q, &W.k, &W.v, &W.o, &W.qkv, &W.gate, &W.sout, &W.fg, &W.fu, &W.fd}; // (pf::CHK_Q ..)
        for (int i = 0; i < 10; i++)
            if (m.w && ms[i]->w == m.w) return chk_set(l, i);
    }
    if (m.w == hw.eh.w) chk_set(NL, pf::CHK_EH);
    else chk_set(pf::CHK_LAYERS - 1, pf::CHK_HEAD);
}

void MKEngine::Impl::chk_report(int npos) {
    static const char * const nm[pf::CHK_SITES] = {"attn_q", "attn_k", "attn_v", "attn_o", "dn_qkv", "dn_gate", "dn_out", "ffn_gate",
                                                  "ffn_up", "ffn_down", "mtp_eh", "head", "in norm_quant", "in dn_out", "in mtp_in",
                                                  "in attn_gate", "in silu*up", "dn_scan S", "dn_scan K S", "dn_scan U", "dn_scan U d"};
    constexpr int NL_ = pf::CHK_LAYERS, NS = pf::CHK_SITES;
    std::vector<unsigned long long> c((size_t) NL_ * NS * 2);
    CK(mkl::get_chk_cnt(c.data(), c.size() * sizeof(unsigned long long)));
    unsigned long long t[3][2] = {{0, 0}, {0, 0}, {0, 0}}; // [GEMM | input | DeltaNet scan operand][kind]
    for (int l = 0; l < NL_; l++)
        for (int s = 0; s < NS; s++)
            for (int k = 0; k < 2; k++) t[(s >= pf::CHK_IN_NORM) + (s >= pf::CHK_DN_S)][k] += c[((size_t) l * NS + s) * 2 + k];
    fprintf(stderr, "[mk] MK_PF_INFCHK prefill of %d positions: GEMM fp16 partial sums inf/NaN %llu, non-finite GEMM outputs %llu;"
                    " fp16 GEMM inputs clamped (|v| > 65504) %llu, NaN (stored as -65504) %llu; DeltaNet scan fp16 operands |v| > 65504"
                    " (not clamped: inf from 65520) %llu, NaN %llu\n", npos, t[0][0], t[0][1], t[1][0], t[1][1], t[2][0], t[2][1]);
    for (int s = 0; s < NS; s++) {
        unsigned long long a[2] = {0, 0};
        std::string where;
        for (int l = 0; l < NL_; l++) {
            const unsigned long long x = c[((size_t) l * NS + s) * 2], y = c[((size_t) l * NS + s) * 2 + 1];
            a[0] += x, a[1] += y;
            if ((x || y) && where.size() < 120) where += " L" + std::to_string(l) + ":" + std::to_string(x) + "/" + std::to_string(y);
        }
        if (a[0] || a[1])
            fprintf(stderr, "[mk]   %-14s %s %llu, %s %llu  (layer:counts%s)\n", nm[s], s < pf::CHK_IN_NORM ? "partials" : "> 65504", a[0],
                    s < pf::CHK_IN_NORM ? "outputs" : "NaN", a[1], where.c_str());
    }
    std::fill(c.begin(), c.end(), 0ull);
    CK(mkl::set_chk_cnt(c.data(), c.size() * sizeof(unsigned long long)));
}
#endif
void MKEngine::Impl::gemm(const Mat & m, int ntok, float * y, int ldy, int mode, int t0, const __half * xin, cudaStream_t st) {
    pf_shape_check(m, pf::BM);
#if MK_PF_INFCHK
    chk_mat(m);
#endif
    const pf::WMat W{m.w, m.d, m.type, m.K, m.N, m.rb, m.nd};
    const __half * X = (xin ? xin : hp.xh) + (size_t) t0 * m.K;
    const pf::Out O{y, ldy, mode, nullptr};
    const int nrt = m.N / pf::BM;
    if (m.fm) {
        switch (m.type) {
            case T_Q4K: mmh_launch<pf::TQ4K, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_Q5K: mmh_launch<pf::TQ5K, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_Q8_0: mmh_launch<pf::TQ80, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_IQ4X: mmh_launch<pf::TIQ4, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_IQ4NL: mmh_launch<pf::TIQ4NL, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_Q6K: mmh_launch<pf::TQ6K, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_Q3K: mmh_launch<pf::TQ3K, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            case T_IQ3S: mmh_launch<pf::TIQ3S, false, 1>(nrt, W, X, ntok, O, nullptr, st); return;
            default: throw std::runtime_error("gemm: unsupported weight type in the wv layout");
        }
    }
    switch (m.type) {
        case T_Q4K: mmh_launch<pf::TQ4K, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_Q5K: mmh_launch<pf::TQ5K, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_Q6K: mmh_launch<pf::TQ6K, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_Q8_0: mmh_launch<pf::TQ80, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_IQ4X: mmh_launch<pf::TIQ4, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_IQ4NL: mmh_launch<pf::TIQ4NL, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_Q3K: mmh_launch<pf::TQ3K, false>(nrt, W, X, ntok, O, nullptr, st); break;
        case T_IQ3S: mmh_launch<pf::TIQ3S, false>(nrt, W, X, ntok, O, nullptr, st); break;
        default: throw std::runtime_error("gemm: unsupported weight type");
    }
}

bool MKEngine::Impl::glu_fused(const Mat & g, const Mat & u) {
    if (g.fm != u.fm) return false;
    return g.type == u.type && g.rb == u.rb && (g.type == T_Q4K || g.type == T_Q5K || g.type == T_IQ4X);
}

void MKEngine::Impl::gemm_glu(const Mat & g, const Mat & u, int ntok, int t0) {
    pf_shape_check(g, pf::BM / 2);
    pf_shape_check(u, pf::BM / 2);
#if MK_PF_INFCHK
    chk_mat(g); // (the fused launches; two GEMMs + pk_glu set their own)
#endif
    const pf::WMat W{g.w, g.d, g.type, g.K, g.N, g.rb, g.nd};
    const pf::Out O{nullptr, g.N, pf::OUT_STORE, hp.xh2};
    const __half * const X = hp.xh + (size_t) t0 * g.K;
    const int nrt = g.N / (pf::BM / 2);
    if (glu_fused(g, u) && g.fm) {
        switch (g.type) {
            case T_Q4K: mmh_launch<pf::TQ4K, true, 1>(nrt, W, X, ntok, O, u.w); return;
            case T_Q5K: mmh_launch<pf::TQ5K, true, 1>(nrt, W, X, ntok, O, u.w); return;
            case T_IQ4X: mmh_launch<pf::TIQ4, true, 1>(nrt, W, X, ntok, O, u.w); return;
            default: break;
        }
    }
    if (glu_fused(g, u)) {
        switch (g.type) {
            case T_Q4K: mmh_launch<pf::TQ4K, true>(nrt, W, X, ntok, O, u.w); return;
            case T_Q5K: mmh_launch<pf::TQ5K, true>(nrt, W, X, ntok, O, u.w); return;
            case T_IQ4X: mmh_launch<pf::TIQ4, true>(nrt, W, X, ntok, O, u.w); return;
            default: break;
        }
    }
    if (glu_mix(g, u, ntok, t0)) return;
    gemm(g, ntok, hp.y0, g.N, pf::OUT_STORE, t0);
    gemm(u, ntok, hp.y1, u.N, pf::OUT_STORE, t0);
    mkl::pk_glu(ntok, hp.y0, hp.y1, hp.xh2, g.N);
}

void MKEngine::Impl::glu_mix_attr() {
#define MK_GLU_ATTR(TG, LG, TU, LU) mmh_attr_mix<TG, LG, TU, LU>();
    MK_GLU_MIX_PAIRS(MK_GLU_ATTR)
#undef MK_GLU_ATTR
}

bool MKEngine::Impl::glu_mix(const Mat & g, const Mat & u, int ntok, int t0) {
    if (glu_fused(g, u) || g.K != u.K || g.N != u.N) return false;
    const pf::WMat Wg{g.w, g.d, g.type, g.K, g.N, g.rb, g.nd}, Wu{u.w, u.d, u.type, u.K, u.N, u.rb, u.nd};
    const pf::Out O{nullptr, g.N, pf::OUT_STORE, hp.xh2};
    const int nrt = g.N / (pf::BM / 2), gl = g.fm, ul = u.fm;
#define MK_GLU_GO(TG, LG, TU, LU)                                                                                          \
if (g.type == TG && gl == LG && u.type == TU && ul == LU) {                                                            \
    if (ntok > 0) mmh_launch_mix<TG, LG, TU, LU>(nrt, Wg, Wu, hp.xh + (size_t) t0 * g.K, ntok, O);                         \
    return true;                                                                                                       \
}
    MK_GLU_MIX_PAIRS(MK_GLU_GO)
#undef MK_GLU_GO
    return false;
}

bool MKEngine::Impl::lent_pin(size_t n) {
    if (lent_host && lent_n == n) return true;
    if (lent_host) mk_host_free(lent_host);
    lent_host = nullptr;
    lent_n = 0;
    if (mk_host_alloc(reinterpret_cast<void **>(&lent_host), n, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        lent_host = nullptr;
        return false;
    }
    lent_n = n;
    return true;
}

void MKEngine::Impl::lent_fill() {
    if (pf_head) CK(cudaMemcpy(lent_host, lent_dev(), lent_n, cudaMemcpyDeviceToHost));
}

void MKEngine::Impl::lent_after() {
    CK(cudaEventRecord(lent_ev, 0));
    CK(cudaStreamWaitEvent(lent_st, lent_ev, 0));
}

void MKEngine::Impl::lent_back(const void * p, size_t n) {
    for (const auto & r : lent.within(lent_off(p), lent_off(p) + n)) {
        lent_busy = true;
        CK(cudaMemcpyAsync(lent_dev() + r.first, lent_host + r.first, r.second - r.first, cudaMemcpyHostToDevice, lent_st));
        lent.cut(r.first, r.second);
        lent_moved += r.second - r.first;
    }
}

void MKEngine::Impl::lent_back_but(const ByteRanges & keep, const void * p, const void * end) {
    for (const auto & g : keep.gaps(lent_off(p), lent_off(end))) lent_back(lent_dev() + g.first, g.second - g.first);
}

void MKEngine::Impl::lent_wait() {
    if (!lent_busy) return;
    CK(cudaEventRecord(lent_done, lent_st));
    CK(cudaStreamWaitEvent(0, lent_done, 0));
    lent_busy = false;
}

void MKEngine::Impl::lent_ready() {
    if (lent.empty() && !lent_busy) return;
    if (!lent.empty()) {
        lent_after(); // (a prefill that was cancelled or failed: its kernels may still write)
        lent_back(lent_dev(), lent_n);
    }
    lent_wait();
    if (pf_head < 2) return;
    std::vector<uint8_t> v(lent_n);
    CK(cudaMemcpy(v.data(), lent_dev(), lent_n, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < lent_n; i++)
        if (v[i] != lent_host[i])
            throw std::runtime_error("MK_PF_HEAD=2: byte " + std::to_string(i) + " of the output layer is not back");
}

void MKEngine::Impl::lent_write(const void * p, size_t n) {
    const size_t a = lent_off(p);
    if (lent.gaps(a, a + n).empty()) return;
    lent_wait(); // (copies on lent_st may still bring these bytes back)
    lent.add(a, a + n);
}

void MKEngine::Impl::pf_use(bool own) {
    if (!pf_head || own == pf_own) return;
    if (own) lent_ready();
    if (own && !hp_other.cap) {
        PBufs b = hp; // (rs, tok, erow and amax are both's)
        const size_t n = pf_carve(b, stg_other, nullptr, hp.cap, exact);
        size_t fr = 0, tt = 0;
        CK(cudaMemGetInfo(&fr, &tt));
        if (n > fr) // (a driver with the CUDA sysmem fallback would put it in system memory)
            throw std::runtime_error("scoring a text (or MK_PF_HEAD=0 after the load) needs " + std::to_string(n >> 20) +
                                     " MiB of device memory beside the cache, " + std::to_string(fr >> 20) +
                                     " are free: a smaller context (-c), or MK_PF_HEAD=0 at the load");
        pf_carve(b, stg_other, dalloc<uint8_t>(n), hp.cap, exact);
        hp_other = b;
        mem_mark("prefill scratch of its own");
    }
    hp_other.emb = hp.emb;
    std::swap(hp, hp_other);
    std::swap(pf_stg, stg_other);
    pf_own = own;
    CK(mkl::set_cP(&hp, sizeof(PBufs)));
}

void MKEngine::Impl::ex_extent(const ExPlan & p, int T, size_t (&n)[2]) const {
    const int ns = (T + A2_Q - 1) / A2_Q * NKV - p.nfull;
    n[0] = (size_t) std::min(ns, p.nA) * p.S * A2_PART * sizeof(float);
    n[1] = (size_t) std::max(0, ns - p.nA) * p.S * A2_PART * sizeof(float);
}

void MKEngine::Impl::lent_parts(ByteRanges & w, int T, int n, int slot, bool late) {
    if (!hb.kvq8 || (attn_s8 != 1 && !hb.kvrow[slot])) return; // (exact mode: only pk_attn9 and pk_attn9r split)
    const bool pcs = hb.kvrp[0][slot] || hb.kvrp[1][slot];
    const auto pt = ex_part(pcs);
    const size_t o[2] = {lent_off(pt.first), lent_off(pt.second)};
    const bool last = pf_lastw > 0 && slot == NL / 4 - 1; // (attn_last)
    for (int a = 0, b; a < T; a = b) {
        const LastPiece q = last ? last_piece(n, a, T, slot) : LastPiece{pcs ? pf_piece(n, a, T) : T, 0};
        b = q.b;
        size_t k[2];
        ex_extent(ex_plan(b - a, n + a - q.st, ex_cap(pcs), late), b - a, k);
        for (int i = 0; i < 2; i++) w.add(o[i], o[i] + k[i]);
    }
}

ByteRanges MKEngine::Impl::lent_rows(int T, bool cks) const {
    ByteRanges w;
    const size_t cap = hp.cap, t = T, t32 = (t + 31) / 32 * 32; // (pk_dn_tri writes whole 32-row chunks into y0)
    const auto add = [&](const void * p, size_t bytes) { w.add(lent_off(p), lent_off(p) + bytes); };
    add(hp.x, t * D * 4);
    add(hp.xh2, lent_xh2(T, T));
    add(hp.xh, t * 2 * D * 2);
    add(hp.dq, t * QKV * 2);
    add(hp.y0, t32 * (y0_floats / cap) * 4);
    add(hp.y1, t * (y1_floats / cap) * 4);
    add(hp.y2, t * VD * 4);
    add(hp.qh, t * NH * HD * 2);
    add(hp.gb, t * 2 * NVH * 4);
    add(hp.ab, (size_t) 8 * cap * 2 * NVH * 4);
    if (cks) add(pf_stg, (size_t) stg_n * STG_F * 4);
    return w;
}

void MKEngine::Impl::pf_norm_quant(const float * src, const float * w, int T) { mkl::pk_norm_quant1(T, src, w); }

void MKEngine::Impl::pf_dn_prep(int T, int n, int dl, const LayerW & W) {
    mkl::pk_dn_prep_t<4>(T, n, dl, W.conv, W.dt, W.A);
}

void MKEngine::Impl::pf_report() {
    if (!pf_prof || pf_ev.empty()) return;
    CK(cudaDeviceSynchronize());
    // per category: sum, and median-per-launch x launches (robust to time-slicing by other GPU users), taken over the
    // launches of one row count at a time (one population each: a prompt's last chunk, MK_EXACT's ring pieces), so a
    // label whose launches differ in size gets its sizes' terms added up ("N sizes" after its launch count). Rows by sum,
    // its share last (tools read a row's "median-based" and "sum" values as the token after each name).
    std::vector<std::string> cats;
    std::vector<std::map<int, std::vector<float>>> ts; // (per label: its launches' times by row count)
    for (auto & e : pf_ev) {
        float ms;
        CK(cudaEventElapsedTime(&ms, e.a, e.b));
        auto it = std::find(cats.begin(), cats.end(), std::string(e.cat));
        if (it == cats.end()) { cats.push_back(e.cat); ts.push_back({}); it = cats.end() - 1; }
        ts[it - cats.begin()][e.rows].push_back(ms);
        cudaEventDestroy(e.a);
        cudaEventDestroy(e.b);
    }
    pf_ev.clear();
    double all = 0, all_med = 0;
    std::vector<std::tuple<double, double, std::string, size_t, size_t>> rows;
    for (size_t i = 0; i < cats.size(); i++) {
        double sum = 0, med = 0;
        size_t n = 0;
        for (auto & g : ts[i]) {
            auto & v = g.second;
            for (float x : v) sum += x;
            std::sort(v.begin(), v.end());
            med += (double) v[v.size() / 2] * v.size();
            n += v.size();
        }
        rows.emplace_back(sum, med, cats[i], n, ts[i].size());
        all += sum;
        all_med += med;
    }
    for (auto & kv : pf_iso) fprintf(stderr, "  [isolated] %-12s %8.1f ms\n", kv.first.c_str(), kv.second);
    pf_iso.clear();
    std::sort(rows.rbegin(), rows.rend());
    fprintf(stderr, "[mk-prefill-profile] %.1f ms in kernels (median-based %.1f ms), profile order (side streams off); "
                    "median-based: median x launches per label and row count, added up\n", all, all_med);
    for (auto & r : rows) {
        const std::string sizes = std::get<4>(r) > 1 ? " (" + std::to_string(std::get<4>(r)) + " sizes)" : "";
        fprintf(stderr, "  %-14s median-based %8.1f ms %5.1f%%   sum %8.1f ms   x%zu%s   %5.1f%% of the sum\n", std::get<2>(r).c_str(),
                std::get<1>(r), 100 * std::get<1>(r) / all_med, std::get<0>(r), std::get<3>(r), sizes.c_str(),
                100 * std::get<0>(r) / all);
    }
}

void MKEngine::Impl::pf_run(const std::vector<int> & toks, int n0, std::vector<int> * pred, const MKEngine::LogitSink * sink,
            int first, const std::vector<Snap> * snaps, const int * erow) {
    pf_init();
    pf_switches();
    pf_use(pred || sink || pf_apart);
    pf_beside = pf_late = false;
    lent_moved = 0;
    if (poison && pf_lends()) { // (the scratch starts as 0xFF bytes, as one of its own does)
        lent_write(lent_dev(), lent_n);
        CK(cudaMemsetAsync(lent_dev(), 0xff, lent_n, 0));
    }
    const int kv_top0 = kv_top;
    sw_need(n0 + (int) toks.size()); // (side request)
    kv_note(n0, n0 + (int) toks.size()); // (park copies)
    kv_top = std::max(kv_top, n0 + (int) toks.size()); // (ring_rewind)
    pf_cancelled = false;
    ck_scr_guard(); // the scratch may still be the source of an end save's copy
    ck_guard_state();
    const int N = (int) toks.size(), cap = hp.cap;
    // chunk c's GPU work is enqueued before the host waits for chunk c - 1 (its pf_cev event), so the GPU does not
    // idle while the host wakes up and launches; the scoring paths (pred / sink) read results back per chunk
    const bool ahead = !pf_sync && !pred && !sink;
    const int nch = (N + cap - 1) / cap;
    if (pf_gaps) // 4 timing events per chunk: start, trunk end, MTP part start, end
        while (pf_gev.size() < (size_t) 4 * nch) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            pf_gev.push_back(e);
        }
    auto gap_mark = [&](int c, int k) {
        if (pf_gaps) CK(cudaEventRecord(pf_gev[4 * c + k], 0));
    };
    SideJoin side_join{*this};
    std::vector<int> eix(erow ? (size_t) 2 * cap : 0); // (a chunk's image rows in emb_host's ring: emb_stage, a half per parity)
    for (int c0 = 0; c0 < N; c0 += cap) {
        // MKEngine::cancel: stop at this chunk boundary (a host flag, no device sync; the chunks already enqueued finish
        // in the tail wait below). The caller (MKEngine::prefill) keeps what they computed under MK_EXACT, else discards it.
        if (c0 > 0 && !pred && !sink && pf_cancel.load(std::memory_order_relaxed)) {
            pf_cancelled = true;
            pf_stop = n0 + c0;
            kv_top = std::max(kv_top0, n0 + c0); // (rows of the chunks never enqueued were not written)
            break;
        }
#if MK_KV_EMU
        kv_demote_to(n0 + c0 - hb.kvemu_win); // recent-window emulation: rows older than the window before this chunk
#endif
        const int T = std::min(cap, N - c0), n = n0 + c0, ci = c0 / cap;
        pf_rows = T; // (MK_PF_PROFILE: the rows of this chunk's launches)
        int sn = 0, sp[STG_MAX], ss[STG_MAX]; // this chunk's checkpoints (n < P <= n + T) and their slots
        if (snaps && !pred && !sink)
            for (const Snap & q : *snaps)
                if (q.pos > n && q.pos <= n + T && sn < stg_n) sp[sn] = q.pos, ss[sn++] = q.slot;
        const bool img = erow && std::any_of(erow + c0, erow + c0 + T, [](int r) { return r >= 0; });
        // the chunk's image rows into ring half ci & 1, which chunk ci - 2 read: finished (ahead: waited for at the end of
        // chunk ci - 1; else chunk ci - 1's synchronous token upload waited for the stream)
        int * const ix = img ? eix.data() + (size_t) (ci & 1) * cap : nullptr;
        if (img) emb_stage(erow + c0, T, ci & 1, ix);
        if (ahead) { // stream-ordered behind the previous chunk (pageable source: staged at the call, no device wait)
            CK(cudaMemcpyAsync(hp.tok, toks.data() + c0, T * sizeof(int), cudaMemcpyHostToDevice, 0));
            if (img) CK(cudaMemcpyAsync(hp.erow, ix, T * sizeof(int), cudaMemcpyHostToDevice, 0));
        } else {
            CK(cudaMemcpy(hp.tok, toks.data() + c0, T * sizeof(int), cudaMemcpyHostToDevice));
            if (img) CK(cudaMemcpy(hp.erow, ix, T * sizeof(int), cudaMemcpyHostToDevice));
        }
        rope_cover(n, n + T); // (ahead of the restore: a host copy on stream 0 behind it on the copy engine waits for all of it)
        ck_issue_restore(); // a due checkpoint restore streams in from here on (waited for per layer group below)
        ring_snap_guard();  // (MK_EXACT: a previous chunk's ring row copies, before this chunk's preps)
        const bool rsnap = sn > 0 && ring_bytes_ck > 0; // MK_EXACT + MK_KV_WIN: the checkpoints keep the rings
        // a lent scratch: what this chunk's rows take of it; the run's last chunk gives each part back when it is done with it
        // (a slot prompt's earlier chunk only if a reply of another slot runs: else such a chunk comes next)
        const bool gives = pf_lends() && c0 + cap >= N &&
                           (!pf_mid || std::any_of(lanes.begin(), lanes.end(), [&](const Lane & l) {
                                return &l != &lanes[live] && l.pend.empty() && !l.seq.empty() && !l.dead;
                            }));
        const bool late = gives && T <= cap / 4 * 3; // (above that the partial sums lie in rows the chunk writes anyway)
        bool stale = gives && !lent.empty();         // earlier chunks' partial sums and rows behind this chunk's
        ByteRanges rows;
        if (pf_lends()) {
            rows = lent_rows(T, sn > 0);
            for (const auto & r : rows.list()) lent_write(lent_dev() + r.first, r.second - r.first);
            if (stale) {
                lent_after();
                lent_back_but(rows, lent_dev(), hp.y1);
                lent_back_but(rows, hp.x, lent_dev() + lent_n);
            }
        }
        // (the buffers from y1 to dq: `keep` and the partial sums of the attention slots from s on stay)
        const auto give_mid = [&](ByteRanges keep, int s) {
            for (; s < NL / 4; s++) lent_parts(keep, T, n, s, late && s == NL / 4 - 1);
            lent_back_but(keep, hp.y1, hp.dq + (size_t) cap * QKV);
        };
        for (int j = 0; j < sn; j++) ck[ss[j]].ring_ok = false;
        if (rsnap) ring_snap_begin(sn, ss);
        gap_mark(ci, 0); // (after the token upload: MK_PF_SYNC's idle is before it)
        pf_time("embed", [&] { // (token_embd's type)
            if (hw.embd_t == T_Q6K) {
                if (img) mkl::pk_embed_img<T_Q6K>(T);
                else mkl::pk_embed<T_Q6K>(T);
            } else if (hw.embd_t == T_Q8_0) {
                if (img) mkl::pk_embed_img<T_Q8_0>(T);
                else mkl::pk_embed<T_Q8_0>(T);
            } else {
                if (img) mkl::pk_embed_img<T_Q4K>(T);
                else mkl::pk_embed<T_Q4K>(T);
            }
        });
        int dl = 0;
        for (int L = 0; L < NL; L++) {
            const LayerW & W = hw.L[L];
#if MK_PF_INFCHK
            chk_set(L, -1); // (this layer's input stores; its GEMMs set their own site)
#endif
            const bool end = gives && L == NL - 1, two = end && !glu_fused(W.fg, W.fu) && !glu_mix(W.fg, W.fu, 0); // (gemm_glu)
            // the last layer's FFN in two row ranges of whole tiles, the second one's ffn_down input in the first one's place: of
            // xh2, which can only come back behind ffn_down, 2 / 5 come back earlier (as many waves of blocks as in one range)
            const int cut = end && !two && T > 256 ? (T * 3 / 5 + 127) / 128 * 128 : T;
            if (stale && W.attn && L >= 4) { // (the plans take a while: not before the GPU has work)
                stale = false;
                lent_after();
                give_mid(rows, 0);
            }
            ByteRanges live_rows; // y1, xh2, xh: what the last layer and the MTP part use
            const auto uses = [&](const void * p, size_t bytes) { live_rows.add(lent_off(p), lent_off(p) + bytes); };
            if (end && W.attn) {
                uses(hp.y1, (size_t) T * (two ? FF : 2 * KVD) * 4);
                uses(hp.xh2, lent_xh2(T, cut));
                uses(hp.xh, (size_t) T * 2 * D * 2);
                lent_after();
                if (stg_last >= 0) CK(cudaStreamWaitEvent(lent_st, stg_ev[stg_last], 0));
                lent_back(lent_dev(), lent_off(hp.y0)); // (ab, gb, the staging slots)
                give_mid(live_rows, L / 4);
                pf_late = late;
            }
            if (fault_now && fault_kind != 3 && L == NL / 2) fault_inject();
            pf_time("norm_quant", [&] { pf_norm_quant(hp.x, W.attn_norm, T); });
            const bool fk = pf_fork && !pf_prof; // (MK_PF_PROFILE times every launch in order on stream 0)
            if (W.attn) {
                // k (y1 columns 0 .. KVD - 1), v (y1 columns KVD ..), q (y0) all read xh, which is final at pf_e0. pf_fork:
                // v on pf_s2 next to k then q on stream 0, so q's blocks finish last and on stream 0 and the join waits for
                // nothing (k / v on the side streams are dispatched behind q's blocks and finish last: their join costs
                // ~45 us of idle GPU per layer). MK_PFX bit 8: k on pf_s2, v on pf_s3, q on stream 0.
                const bool kq = fk && !(pfx_bits & 8);
                pf_beside = fk;
                if (fk) {
                    CK(cudaEventRecord(pf_e0, 0));
                    CK(cudaStreamWaitEvent(pf_s2, pf_e0, 0));
                    if (!kq) {
                        CK(cudaStreamWaitEvent(pf_s3, pf_e0, 0));
                        gemm(W.k, T, hp.y1, 2 * KVD, pf::OUT_STORE, 0, nullptr, pf_s2);
                    }
                    gemm(W.v, T, hp.y1 + KVD, 2 * KVD, pf::OUT_STORE, 0, nullptr, kq ? pf_s2 : pf_s3);
                    CK(cudaEventRecord(pf_e1, pf_s2));
                    if (!kq) CK(cudaEventRecord(pf_e2, pf_s3));
                }
                if (kq) gemm(W.k, T, hp.y1, 2 * KVD, pf::OUT_STORE);
                pf_time("gemm_attn_q", [&] { gemm(W.q, T, hp.y0, QG, pf::OUT_STORE); });
                if (fk) {
                    CK(cudaStreamWaitEvent(0, pf_e1, 0));
                    if (!kq) CK(cudaStreamWaitEvent(0, pf_e2, 0));
                } else {
                    pf_time("gemm_attn_kv", [&] { gemm(W.k, T, hp.y1, 2 * KVD, pf::OUT_STORE); gemm(W.v, T, hp.y1 + KVD, 2 * KVD, pf::OUT_STORE); });
                }
                pf_beside = false;
                const int sl = L / 4;
                if (rsnap) CK(cudaStreamWaitEvent(0, rs_ev[sl], 0)); // (the rings' whole copies are done)
                if (pf_lastw > 0 && L == NL - 1 && !pred && !sink) {
                    attn_last(T, n, sl, W);
                } else if (exact && (hb.kvrp[0][sl] || hb.kvrp[1][sl])) {
                    // MK_EXACT with a KV window ring: the chunk in pieces ending at multiples of ATT_BUCKET (as decode
                    // launches end): a piece's rows read the window of their bucket (PBufs::wsrow), which the ring
                    // (kvrc rows) still holds after the piece's own rows are stored; a whole chunk's rows would have
                    // overwritten the oldest window rows of its first queries
                    for (int a = 0; a < T;) {
                        const int b = pf_piece(n, a, T);
                        pf_time("attn_prep", [&] { mkl::pk_attn_prep(b - a, n, sl, W.qn, W.kn, 1, a); }, b - a);
                        pf_time("attn", [&] { attn(b - a, n + a, sl, a); }, b - a);
                        a = b;
                    }
                } else {
                    pf_time("attn_prep", [&] { attn_prep_rows(T, n, sl, W.qn, W.kn, 1, hb.kvrc); });
                    pf_time("attn", [&] { attn(T, n, sl); });
                }
                if (rsnap) ring_snap_rows(sl, n, sn, sp, ss);
                pf_late = false;
                pf_time("attn_out", [&] { mkl::pk_attn_out(T, L / 4); });
                if (end) {
                    lent_after();
                    lent_back(two ? hp.y2 : hp.y0, lent_off(hp.y1) - lent_off(two ? hp.y2 : hp.y0)); // (y0, y2, qh)
                    give_mid(live_rows, NL / 4);
                }
                pf_time("gemm_attn_o", [&] { gemm(W.o, T, hp.x, D, pf::OUT_ADD); });
            } else {
                // MK_K8 bit 1: pk_ab2 (reads x and rs, writes ab: only pk_dn_prep_t reads it) on pf_s2 next to the
                // GEMMs, which read xh; pk_dn_prep_t waits for it. (MK_PF_PROFILE: in order on stream 0, so it is
                // timed alone.) pf_fork: the gate GEMM (y1, read by pk_dn_out) on pf_s2 too, after pk_ab2 if that is
                // there, next to qkv (y0); pk_ab2 (unless MK_K8 bit 1) on stream 0 before the join (MK_PFX bit 4: after
                // it). The gate GEMM's blocks are dispatched behind qkv's and finish last; pk_ab2's blocks fill the
                // gate's last wave, else ~45 us of idle GPU per layer (the cross-stream event wait)
                const bool k8a = k8_ab && pf_s2 && !pf_prof;
                const bool abj = !k8a && !(pfx_bits & 4);
                pf_beside = fk;
                auto ab = [&](cudaStream_t st) { mkl::pk_ab2(W.ab, W.abq, W.abd, W.abh != 0, W.attn_norm, T, st); };
                if (k8a || fk) {
                    CK(cudaEventRecord(pf_e0, 0));
                    CK(cudaStreamWaitEvent(pf_s2, pf_e0, 0));
                    if (k8a) ab(pf_s2);
                    if (fk) gemm(W.gate, T, hp.y1, VD, pf::OUT_STORE, 0, nullptr, pf_s2);
                    CK(cudaEventRecord(pf_e1, pf_s2));
                }
                pf_time("gemm_dn_in", [&] {
                    gemm(W.qkv, T, hp.y0, QKV, pf::OUT_STORE);
                    if (!fk) gemm(W.gate, T, hp.y1, VD, pf::OUT_STORE);
                });
                if (abj) pf_time("dn_ab", [&] { ab(0); });
                if (k8a || fk) CK(cudaStreamWaitEvent(0, pf_e1, 0));
                pf_beside = false;
                if (!k8a && !abj) pf_time("dn_ab", [&] { ab(0); });
                ck_wait_restore(dl); // this layer's conv ring / state may still be arriving from the checkpoint
                int sg[STG_MAX], ta = -1; // staging slots of this layer's checkpoint pieces (+ a side scan's input)
                for (int j = 0; j < sn; j++) sg[j] = stg_take();
                for (int j = 0; j < sn; j++)
                    if ((sp[j] - n) % 32 && sp[j] - n > 32) ta = stg_take();
                pf_time("dn_prep", [&] {
                    pf_dn_prep(T, n, dl, W);
                    for (int j = 0; j < sn; j++) mkl::pk_ck_conv(n, sp[j], dl, stg_conv(sg[j]));
                    mkl::pk_conv_ring(T, n, dl);
                });
                pf_time("dn_scan", [&] {
                    // The scan is split only at points of its 32-token grid, which changes no arithmetic: the state
                    // at an on-grid checkpoint goes to its staging slot on the way. An off-grid one (the exact
                    // ck_at) is computed on the side: a scan of the rows from the grid point before it, from the
                    // state there, into its staging slot (= what a prefill ending at it computes); the main scan
                    // then rewrites those rows' y2.
                    // The per-chunk matrices that do not depend on the state come from pk_dn_tri (all chunks at
                    // once, into y0: free from pk_conv_ring to the next GEMM) and pk_dn_scan4 runs the state
                    // recurrence. Pieces on the 32-token grid ending at T only: the off-grid side scan pads its last
                    // chunk at te, so it keeps pk_dn_scan (same arithmetic either way).
                    float * live = hb.dstate + (size_t) dl * CK_SL;
                    const float * in = live;
                    __half * tri = reinterpret_cast<__half *>(hp.y0);
                    mkl::pk_dn_tri(T, tri);
                    auto scan = [&](int nt, int ts, const float * a, float * b) {
                        mkl::pk_dn_scan4(nt, ts, a, b, tri);
                    };
                    int t = 0;
                    for (int j = 0; j < sn; j++) {
                        const int te = sp[j] - n, tg = te / 32 * 32;
                        if (te == tg) {
                            scan(tg - t, t, in, stg_state(sg[j]));
                            in = stg_state(sg[j]);
                            t = tg;
                            continue;
                        }
                        if (tg > t) {
                            scan(tg - t, t, in, stg_state(ta));
                            in = stg_state(ta);
                            t = tg;
                        }
                        mkl::pk_dn_scan(te - tg, tg, in, stg_state(sg[j]));
                    }
                    scan(T - t, t, in, live);
                });
                if (sn) stg_flush(dl, sn, sg, ss);
                pf_time("dn_out", [&] { mkl::pk_dn_out(T, W.snorm); });
                pf_time("gemm_dn_out", [&] { gemm(W.sout, T, hp.x, D, pf::OUT_ADD); });
                dl++;
            }
            pf_time("norm_quant", [&] { pf_norm_quant(hp.x, W.post_norm, T); });
            // (profile: mixed-type fused gate / up pairs are reported as gemm_ffn_gum, pairs that run as two GEMMs +
            // pk_glu as gemm_ffn_gu2)
            const char * const gu = glu_fused(W.fg, W.fu) ? "gemm_ffn_gu" : glu_mix(W.fg, W.fu, 0) ? "gemm_ffn_gum" : "gemm_ffn_gu2";
            pf_time(gu, [&] { gemm_glu(W.fg, W.fu, cut); }, cut);
            pf_time("gemm_ffn_down", [&] { gemm(W.fd, cut, hp.x, D, pf::OUT_ADD, 0, hp.xh2); }, cut);
            if (cut < T) {
                pf_time(gu, [&] { gemm_glu(W.fg, W.fu, T - cut, cut); }, T - cut);
                pf_time("gemm_ffn_down", [&] { gemm(W.fd, T - cut, hp.x + (size_t) cut * D, D, pf::OUT_ADD, 0, hp.xh2); }, T - cut);
            }
            if (end) { // (behind h's rows)
                lent_after();
                const uint8_t * const h1 = reinterpret_cast<const uint8_t *>(hp.xh2) + (size_t) (T + 1) * D * 4;
                lent_back(h1, reinterpret_cast<const uint8_t *>(hp.xh) - h1);
            }
        }
        wd_T = T;
        wd_mode = MODE_PREFILL;
        gap_mark(ci, 1);
        if (!ahead) wait_device("a prefill chunk", wd_long());
        gap_mark(ci, 2);
        if (pred || sink) {
#if MK_PF_INFCHK
            chk_set(pf::CHK_LAYERS - 1, -1);
#endif
            pf_norm_quant(hp.x, hw.onorm, T);
            std::vector<float> rows;
            const int tile = (int) std::min<size_t>(128, y0_floats / VOCAB); // logits rows that fit in y0
            for (int s = 0; s < T; s += tile) {
                const int nt = std::min(tile, T - s);
                const int lo = std::max(s, first - n); // rows from lo on are at positions >= first
                if (!pred && lo >= s + nt) continue;
                gemm(hw.head, nt, hp.y0, VOCAB, pf::OUT_STORE, s);
                if (pred) mkl::pk_argmax(nt, s);
                if (sink && lo < s + nt) {
                    rows.resize((size_t) (s + nt - lo) * VOCAB);
                    CK(cudaMemcpy(rows.data(), hp.y0 + (size_t) (lo - s) * VOCAB, rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    (*sink)(n + lo, s + nt - lo, rows.data());
                }
            }
            if (pred) {
                std::vector<int> am(T);
                CK(cudaMemcpy(am.data(), hp.amax, T * sizeof(int), cudaMemcpyDeviceToHost));
                pred->insert(pred->end(), am.begin(), am.end());
            }
            continue;
        }
        // hp.h row 0: the hidden state before the chunk, read only by pk_mtp_in (after every restore wait)
        if (n == 0) CK(cudaMemsetAsync(hp.h, 0, D * sizeof(float), 0));
        else CK(cudaMemcpyAsync(hp.h, hb.h_hist + (size_t) ((n - 1) % H_RING) * D, D * sizeof(float), cudaMemcpyDeviceToDevice, 0));
        stg_drain(); // (the MTP part writes hp.xm)
        for (int j = 0; j < sn; j++) { // h ring at each checkpoint: positions before the chunk, from the ring now
            if (ck[ss[j]].pending) CK(cudaStreamWaitEvent(0, ck[ss[j]].ev, 0)); // (an earlier save into the slot)
            if (sp[j] - H_RING < n) mkl::pk_ck_hist(n - (sp[j] - H_RING), sp[j] - H_RING, n, 1, ck[ss[j]].hdev);
        }
        pf_time("mtp", [&] {
            mkl::pk_final_h(T, n);
            if (gives) {
                lent_after();
                lent_back(hp.x, (size_t) cap * D * 4);
            }
            for (int j = 0; j < sn; j++) { // ... and positions of the chunk, from its h rows
                const int lo = std::max(n, sp[j] - H_RING);
                mkl::pk_ck_hist(sp[j] - lo, lo, n, 0, ck[ss[j]].hdev);
            }
            if (!has_mtp) return; // (no MTP block: no MTP K / V rows)
#if MK_PF_INFCHK
            chk_set(NL, -1);
#endif
            if (hw.embd_t == T_Q6K) {
                if (img) mkl::pk_mtp_in<true, T_Q6K>(T);
                else mkl::pk_mtp_in<false, T_Q6K>(T);
            } else if (hw.embd_t == T_Q8_0) {
                if (img) mkl::pk_mtp_in<true, T_Q8_0>(T);
                else mkl::pk_mtp_in<false, T_Q8_0>(T);
            } else {
                if (img) mkl::pk_mtp_in<true, T_Q4K>(T);
                else mkl::pk_mtp_in<false, T_Q4K>(T);
            }
            if (rsnap) CK(cudaStreamWaitEvent(0, rs_ev[N_ATT_SLOTS - 1], 0));
            const LayerW & M = hw.L[NL];
            // a chunk that gives the scratch back runs in two row ranges of whole tiles, the second one in the first one's rows
            // of xm, xh and y1: the other rows come back beside it (T rows of the three would be 48 KB per token behind eh)
            const int half = gives && T > 256 ? ((T + 1) / 2 + 127) / 128 * 128 : T;
            if (gives) {
                const auto * const y = reinterpret_cast<const uint8_t *>(hp.y1 + (size_t) half * 2 * KVD);
                lent_after();
                lent_back(y, reinterpret_cast<const uint8_t *>(hp.xh2) - y);
                lent_back(hp.h + (size_t) half * D, (size_t) (T + 1 - half) * D * 4);
            }
            for (int a = 0, b = half; a < T; a = b, b = T) {
                const int nt = b - a;
                gemm(hw.eh, nt, hp.xm, D, pf::OUT_STORE, a);
                if (gives && a > 0) {
                    lent_after();
                    lent_back(hp.xh + (size_t) a * 2 * D, (size_t) nt * 2 * D * 2);
                }
                pf_norm_quant(hp.xm, M.attn_norm, nt);
                if (gives) { // (from here on xh holds rows of D values, in the first half of range 0's)
                    lent_after();
                    if (a == 0) lent_back(hp.xh + (size_t) nt * D, (size_t) nt * D * 2);
                    if (b == T) lent_back(hp.h, (size_t) (T + 1) * D * 4);
                }
                gemm(M.k, nt, hp.y1, 2 * KVD, pf::OUT_STORE);
                gemm(M.v, nt, hp.y1 + KVD, 2 * KVD, pf::OUT_STORE);
                attn_prep_rows(nt, n + a, 16, M.qn, M.kn, 0, hb.kvrc);
            }
            if (rsnap) ring_snap_rows(N_ATT_SLOTS - 1, n, sn, sp, ss);
        });
        gap_mark(ci, 3);
        if (gives) {
            lent_after();
            lent_back(lent_dev(), lent_n);
            if (pf_gaps) CK(cudaEventRecord(lent_t, lent_st));
        }
        if (ahead) { // (the watchdog still covers every chunk, one behind)
            CK(cudaEventRecord(pf_cev[ci & 1], 0));
            if (ci > 0) wait_event(pf_cev[(ci - 1) & 1], "a prefill chunk", wd_long());
        }
        pf_pos.store(n, std::memory_order_relaxed); // (the chunks before this one are done: waited for above)
    }
    if (snaps && !pred && !sink)
        for (const Snap & q : *snaps) { // (its last piece was copied before the last chunk's MTP part)
            CK(cudaEventRecord(ck[q.slot].ev, ck_sv));
            ck[q.slot].pending = true;
        }
    CK(cudaGetLastError());
    wait_device("the prefill tail", wd_long());
    if (!pf_cancelled) pf_pos.store(n0 + N, std::memory_order_relaxed);
    if (memlog && pf_runs_seen++ == 0) mem_mark("first prefill run");
    if (pf_gaps && !pred && !sink && !pf_cancelled) { // GPU idle at the host's points: before a chunk's first kernel, before its MTP part
        double g0 = 0, g1 = 0, wall = 0;
        float ms;
        for (int c = 0; c < nch; c++) {
            if (c > 0) {
                CK(cudaEventElapsedTime(&ms, pf_gev[4 * (c - 1) + 3], pf_gev[4 * c]));
                g0 += ms;
            }
            CK(cudaEventElapsedTime(&ms, pf_gev[4 * c + 1], pf_gev[4 * c + 2]));
            g1 += ms;
        }
        CK(cudaEventElapsedTime(&ms, pf_gev[0], pf_gev[4 * (nch - 1) + 3]));
        wall = ms;
        fprintf(stderr, "[mk] prefill gaps (%s): %d chunks, %.1f ms on the GPU; idle before chunks %.2f ms, before MTP parts %.2f ms\n",
                ahead ? "ahead" : "MK_PF_SYNC", nch, wall, g0, g1);
        if (lent_moved > 0 && lent.empty()) {
            CK(cudaEventSynchronize(lent_t));
            CK(cudaEventElapsedTime(&ms, pf_gev[4 * (nch - 1) + 3], lent_t));
            fprintf(stderr, "[mk] output layer: %.1f MiB of scratch given back, the last %.2f ms after the prefill's last kernel\n",
                    lent_moved / 1048576.0, ms);
        }
    }
#if MK_PF_INFCHK
    chk_report(N);
#endif
    pf_report();
}

void MKEngine::Impl::emb_stage(const int * er, int T, int half, int * ix) {
    const size_t row0 = (size_t) half * hp.cap;
    for (int t = 0; t < T;) {
        if (er[t] < 0) {
            ix[t++] = -1;
            continue;
        }
        int k = 1; // (a run of rows that follow each other in the same image: one copy)
        while (t + k < T && er[t + k] == er[t] + k && emb_src[(size_t) er[t] + k] == emb_src[er[t]] + (size_t) k * D) k++;
        memcpy(emb_host + (row0 + t) * D, emb_src[er[t]], (size_t) k * D * sizeof(float));
        for (int j = 0; j < k; j++) ix[t + j] = (int) (row0 + t + j);
        t += k;
    }
}

std::vector<int> MKEngine::Impl::ck_positions(const std::vector<int> & cks, int exact, int n0, int hend, const std::vector<int> & pins,
                              std::vector<char> * vpin) {
    const int cap = hp.cap;
    auto chunk = [&](int P) { return (P - n0 - 1) / cap; }; // the chunk P belongs to (n < P <= n + T)
    auto at = [&](int P) { // where P is saved (-1: outside this part or on an existing checkpoint)
        if (P <= n0 || P > hend) return -1;
        if (P != exact) {
            const int cs = n0 + chunk(P) * cap;
            P = cs + (P - cs) / 32 * 32;
            if (P <= n0) return -1;
        }
        return ck_find(P) < 0 ? P : -1;
    };
    std::vector<int> v, pv;
    for (int P : cks)
        if ((P = at(P)) >= 0) v.push_back(P);
    if (at(exact) >= 0) v.push_back(exact); // (listed in cks or not: its prefill makes no checkpoint at the prompt's end)
    for (int P : pins)
        if ((P = at(P)) >= 0) v.push_back(P), pv.push_back(P);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    auto kept = [&](int P) { return P == exact || std::find(pv.begin(), pv.end(), P) != pv.end(); };
    for (size_t i = 0; i < v.size();) { // per chunk: at most stg_n staging slots
        size_t j = i;
        while (j < v.size() && chunk(v[j]) == chunk(v[i])) j++;
        const bool ex = std::find(v.begin() + i, v.begin() + j, exact) != v.begin() + j;
        int extra = (int) (j - i) + (ex ? 1 : 0) - stg_n;
        for (int pass = 0; pass < 2; pass++) // (a pin only when nothing else is left)
            for (size_t k = i; k < j && extra > 0;)
                if (v[k] != exact && (pass || !kept(v[k]))) v.erase(v.begin() + k), j--, extra--;
                else k++;
        i = j;
    }
    if (vpin) {
        vpin->assign(v.size(), 0);
        for (size_t k = 0; k < v.size(); k++) (*vpin)[k] = std::find(pv.begin(), pv.end(), v[k]) != pv.end();
    }
    return v;
}
