// Lookup (copy) drafts: the host proposes tokens copied from the sequence's own context as the next decode cycle's
// drafts, and the device verifies them as it verifies the MTP's (as point masses when sampling: accepted with p(d), a
// rejection drawn from p without d), so the output (greedy ids, the sampled distribution) never depends on them. The
// per-sequence state and the proposal rules; pure C++, no CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// a cycle's lookup drafts: k of them (0: none), cont: the source has as many again after them (the next cycle copies on)
struct CopyPlan {
    int k = 0;
    bool cont = false;
};

// MK_COPY_ORACLE=FILE (measurement): token sequences, one per line, ids separated by blanks or commas (copy_client.py
// --record's file of greedy runs); ids outside [0, vocab) are refused, as a prompt's are
inline std::vector<std::vector<int>> copy_oracle_load(const char * path, int vocab) {
    std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path, "rb"), fclose);
    if (!f) throw std::runtime_error(std::string("MK_COPY_ORACLE: cannot open ") + path);
    std::vector<std::vector<int>> v(1);
    std::string num;
    for (;;) {
        const int c = fgetc(f.get());
        if (c >= '0' && c <= '9') {
            num += (char) c;
            continue;
        }
        if (!num.empty()) {
            const long x = num.size() <= 9 ? strtol(num.c_str(), nullptr, 10) : -1;
            if (x < 0 || x >= vocab)
                throw std::runtime_error(std::string("MK_COPY_ORACLE: ") + path + ": token id " + num +
                                         " out of range (vocabulary " + std::to_string(vocab) + ")");
            v.back().push_back((int) x);
            num.clear();
        }
        if (c == EOF) break;
        if (c == '\n') {
            if (!v.back().empty()) v.emplace_back();
        } else if (c != ' ' && c != ',' && c != '\t' && c != '\r') {
            throw std::runtime_error(std::string("MK_COPY_ORACLE: ") + path + ": expected token ids, found byte " +
                                     std::to_string(c));
        }
    }
    if (v.back().empty()) v.pop_back();
    if (v.empty()) throw std::runtime_error(std::string("MK_COPY_ORACLE: ") + path + ": no token sequence");
    return v;
}

// One sequence's lookup state. It describes the tokens the sequence holds: the engine cuts it wherever the sequence
// shrinks and clears it wherever the sequence is replaced; sync appends what the sequence gained since (lazily, before a
// lookup), and a cleared index is rebuilt there from the whole sequence (the same index: it depends on the tokens only).
// The index: a hash chain over every g-gram (g = cmin), head[bucket] the newest position whose gram ends there, prev[p]
// the next older one in p's bucket. A lookup walks the chain of the sequence's own last gram, newest first, and checks
// the whole required match against the tokens, so a hash collision costs one probe and nothing else. Per cycle: sync
// hashes the cycle's few new tokens (O(g) each), the walk stops after MAX_PROBES entries and compares at most L tokens
// per entry, the drafts copy at most 2 kmax: nothing depends on the length of the sequence. Memory: 8 bytes per
// position and 4 per bucket (one bucket per position of the context, at least 1024): ~3 MB at 262,144. (The constants'
// names avoid IN / OUT, which windows.h defines as macros.)
struct CopyIndex {
    static constexpr int MAX_PROBES = 256; // chain entries a lookup checks at most (a gram repeated thousands of times)
    static constexpr int CHAIN_END = -1;   // prev[p]: no older entry in p's bucket
    static constexpr int NO_GRAM = -2;     // prev[p]: p ends no indexed gram
    int g = 0;                             // the gram length the index is built for (0: none built)
    unsigned mask = 0;                     // buckets - 1
    std::vector<int> tok;                  // the tokens indexed (-1: an image row, which no match crosses)
    std::vector<int> prev;
    std::vector<int> head;
    int lvl = 0;              // backoff: the required match is cmin << lvl (need); 0 again after every prefill
    int orc = -1, orc_ok = 0; // MK_COPY_ORACLE: the file's sequence whose first orc_ok tokens are the sequence's (-1: none)

    int size() const { return (int) tok.size(); }
    void clear() {
        tok.clear();
        prev.clear();
        g = 0;
        lvl = 0;
        orc = -1;
        orc_ok = 0;
    }
    // the sequence goes back to its first len tokens: positions from len on leave their chains, newest first (each is its
    // bucket's head then, as when it was added)
    void cut(int len) {
        len = std::max(len, 0);
        orc_ok = std::min(orc_ok, len);
        for (int p = size() - 1; p >= len; p--)
            if (prev[(size_t) p] != NO_GRAM) head[bucket(p)] = prev[(size_t) p];
        if (len < size()) {
            tok.resize((size_t) len);
            prev.resize((size_t) len);
        }
    }
    // positions up to seq.size() - 1, the rows of the image spans (members pos and n(), ascending) as -1. gw: the gram
    // length (another one rebuilds the index), cap: the sequence's capacity (sizes the table)
    template <class Spans> void sync(const std::vector<int> & seq, const Spans & spans, int gw, int cap) {
        if (g != gw || head.empty()) {
            unsigned nb = 1024;
            while (nb < (unsigned) std::max(cap, 0) && nb < (1u << 22)) nb <<= 1;
            head.assign(nb, CHAIN_END);
            mask = nb - 1;
            tok.clear();
            prev.clear();
            tok.reserve((size_t) std::max(cap, 0));
            prev.reserve((size_t) std::max(cap, 0));
            g = gw;
        }
        const int n = (int) seq.size(), m = size();
        // (every site that shrinks or replaces the sequence cuts or clears the index; this only guards against one missed)
        if (m > n || (m > 0 && tok[(size_t) m - 1] >= 0 && tok[(size_t) m - 1] != seq[(size_t) m - 1])) cut(0);
        size_t s = 0;
        for (int p = size(); p < n; p++) {
            while (s < spans.size() && spans[s].pos + spans[s].n() <= p) s++;
            push(s < spans.size() && spans[s].pos <= p ? -1 : seq[(size_t) p]);
        }
    }
    // the required match length: cmin, doubled per backoff level, at most cmax (cmax below cmin: cmin)
    int need(int cmin, int cmax) const {
        int L = cmin;
        for (int i = 0; i < lvl && L < cmax; i++) L *= 2;
        return std::max(cmin, std::min(L, cmax));
    }
    // after a lookup cycle of k drafts that accepted a: all accepted steps the required match a level down, fewer than
    // cmiss a level up (while it is below cmax)
    void backoff(int k, int a, int cmin, int cmiss, int cmax) {
        if (a >= k) lvl = std::max(lvl - 1, 0);
        else if (a < cmiss && need(cmin, cmax) < cmax) lvl++;
    }
    // the cycle's drafts: the tokens after the newest earlier occurrence of the last L tokens, at most kmax, into d;
    // cont: the source has kmax more after them
    CopyPlan plan(int L, int kmax, int * d) const {
        CopyPlan p;
        const int e = kmax > 0 ? find(L) : -1;
        if (e < 0) return p;
        p.k = take(e, kmax, d);
        p.cont = p.k > 0 && run(e, p.k + kmax) == p.k + kmax;
        return p;
    }
    // the end e < size() - 1 of the newest earlier occurrence of the last L >= g tokens (it may overlap them), -1: none
    int find(int L) const {
        const int last = size() - 1;
        if (L < g || last < L || prev[(size_t) last] == NO_GRAM) return -1;
        for (int i = g; i < L; i++)
            if (tok[(size_t) (last - i)] < 0) return -1; // (an image row among them)
        int probes = 0;
        for (int e = prev[(size_t) last]; e >= L - 1 && probes < MAX_PROBES; e = prev[(size_t) e], probes++) {
            int i = 0;
            while (i < L && tok[(size_t) (e - i)] == tok[(size_t) (last - i)]) i++;
            if (i == L) return e;
        }
        return -1;
    }
    // the m tokens after end e into d, up to an image row: the indexed ones, then the drafts taken so far (a match that
    // overlaps its own suffix repeats with its period). Their count.
    int take(int e, int m, int * d) const {
        const int n = size();
        int j = 0;
        for (; j < m; j++) {
            const int s = e + 1 + j;
            const int t = s < n ? tok[(size_t) s] : d[s - n];
            if (t < 0) break;
            d[j] = t;
        }
        return j;
    }
    // how many of the m tokens after end e the source has (take's count, without writing them)
    int run(int e, int m) const {
        const int n = size();
        for (int j = 0; j < m; j++) {
            const int s = e + 1 + j;
            if (s >= n) return m;
            if (tok[(size_t) s] < 0) return j;
        }
        return m;
    }
    void push(int t) {
        const int p = size();
        tok.push_back(t);
        int pv = NO_GRAM;
        if (gram(p)) {
            const unsigned b = bucket(p);
            pv = head[b];
            head[b] = p;
        }
        prev.push_back(pv);
    }
    // p ends a gram the index holds: g tokens, no image row among them
    bool gram(int p) const {
        if (g <= 0 || p < g - 1) return false;
        for (int i = p - g + 1; i <= p; i++)
            if (tok[(size_t) i] < 0) return false;
        return true;
    }
    unsigned bucket(int p) const { // (FNV-1a over the gram's ids, then a 64-bit finaliser)
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = p - g + 1; i <= p; i++) h = (h ^ (uint32_t) tok[(size_t) i]) * 0x100000001b3ull;
        h ^= h >> 29;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 32;
        return (unsigned) h & mask;
    }

    // MK_COPY_ORACLE: the continuation of the file's sequence that seq is a prefix of, up to kmax tokens into d
    CopyPlan oracle(const std::vector<std::vector<int>> & seqs, const std::vector<int> & seq, int kmax, int * d) {
        const size_t n = seq.size();
        const auto agrees = [&](int s, size_t from) { // (seqs[s] holds seq and a token after it)
            const std::vector<int> & o = seqs[(size_t) s];
            const std::ptrdiff_t f = (std::ptrdiff_t) from;
            return o.size() > n && std::equal(seq.begin() + f, seq.end(), o.begin() + f);
        };
        // (the first orc_ok tokens were checked; a sequence shorter than that is checked from the start)
        if (orc < 0 || !agrees(orc, (size_t) orc_ok <= n ? (size_t) orc_ok : 0)) {
            orc = -1;
            for (size_t s = 0; s < seqs.size() && orc < 0; s++)
                if (agrees((int) s, 0)) orc = (int) s;
        }
        CopyPlan p;
        orc_ok = orc < 0 ? 0 : (int) n;
        if (orc < 0 || kmax <= 0) return p;
        const std::vector<int> & o = seqs[(size_t) orc];
        const size_t left = o.size() - n;
        p.k = (int) std::min(left, (size_t) kmax);
        std::copy(o.begin() + (std::ptrdiff_t) n, o.begin() + (std::ptrdiff_t) n + p.k, d);
        p.cont = left >= (size_t) p.k + (size_t) kmax;
        return p;
    }
};
