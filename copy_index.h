// Lookup (copy) drafts: the host proposes tokens copied from the sequence's own context as the next decode cycle's
// drafts, and the device verifies them as it verifies the MTP's (as point masses when sampling: accepted with p(d), a
// rejection drawn from p without d), so the output (greedy ids, the sampled distribution) never depends on them. The
// per-sequence state and the proposal rules; pure C++, no CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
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
                throw std::runtime_error(std::string("MK_COPY_ORACLE: ") + path + ": token id " + num + " out of range (vocabulary " +
                                         std::to_string(vocab) + ")");
            v.back().push_back((int) x);
            num.clear();
        }
        if (c == EOF) break;
        if (c == '\n') {
            if (!v.back().empty()) v.emplace_back();
        } else if (c != ' ' && c != ',' && c != '\t' && c != '\r') {
            throw std::runtime_error(std::string("MK_COPY_ORACLE: ") + path + ": expected token ids, found byte " + std::to_string(c));
        }
    }
    if (v.back().empty()) v.pop_back();
    if (v.empty()) throw std::runtime_error(std::string("MK_COPY_ORACLE: ") + path + ": no token sequence");
    return v;
}

// One sequence's lookup state. It describes the tokens the sequence holds: the engine cuts it wherever the sequence
// shrinks and clears it wherever the sequence is replaced.
struct CopyIndex {
    int orc = -1, orc_ok = 0; // MK_COPY_ORACLE: the file's sequence whose first orc_ok tokens are the sequence's (-1: none)

    void clear() {
        orc = -1;
        orc_ok = 0;
    }
    // the sequence goes back to its first len tokens
    void cut(int len) { orc_ok = std::min(orc_ok, std::max(len, 0)); }

    // MK_COPY_ORACLE: the continuation of the file's sequence that seq is a prefix of, up to kmax tokens into d
    CopyPlan oracle(const std::vector<std::vector<int>> & seqs, const std::vector<int> & seq, int kmax, int * d) {
        const size_t n = seq.size();
        const auto agrees = [&](int s, size_t from) { // (seqs[s] holds seq and a token after it)
            const std::vector<int> & o = seqs[(size_t) s];
            return o.size() > n && std::equal(seq.begin() + (std::ptrdiff_t) from, seq.end(), o.begin() + (std::ptrdiff_t) from);
        };
        if (orc < 0 || !agrees(orc, std::min((size_t) orc_ok, n))) {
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
