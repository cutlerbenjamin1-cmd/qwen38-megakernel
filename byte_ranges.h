// A set of byte ranges: which bytes of the output layer hold prefill scratch instead of weights (MKEngine::Impl::lent).
// Pure C++, no CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

class ByteRanges {
  public:
    using R = std::pair<size_t, size_t>; // [first, second)
    const std::vector<R> & list() const { return r; } // ascending; ranges that overlap or touch are one
    bool empty() const { return r.empty(); }
    void add(size_t a, size_t b) {
        if (a >= b) return;
        const auto i = std::lower_bound(r.begin(), r.end(), a, [](const R & x, size_t v) { return x.second < v; });
        auto j = i;
        for (; j != r.end() && j->first <= b; ++j) a = std::min(a, j->first), b = std::max(b, j->second);
        if (i == j) r.insert(i, {a, b});
        else *i = {a, b}, r.erase(i + 1, j);
    }
    void cut(size_t a, size_t b) { // [a, b) leaves the set
        std::vector<R> v = gaps_of(r, a, b);
        r.swap(v);
    }
    std::vector<R> within(size_t a, size_t b) const { // its parts in [a, b)
        std::vector<R> v;
        for (const R & x : r)
            if (std::max(x.first, a) < std::min(x.second, b)) v.push_back({std::max(x.first, a), std::min(x.second, b)});
        return v;
    }
    std::vector<R> gaps(size_t a, size_t b) const { // the parts of [a, b) outside it
        std::vector<R> v;
        if (a < b) v.push_back({a, b});
        for (const R & x : r) v = gaps_of(v, x.first, x.second);
        return v;
    }

  private:
    std::vector<R> r;
    static std::vector<R> gaps_of(const std::vector<R> & from, size_t a, size_t b) { // `from` without [a, b)
        std::vector<R> v;
        for (const R & x : from) {
            if (a >= b || x.second <= a || x.first >= b) {
                v.push_back(x);
                continue;
            }
            if (x.first < a) v.push_back({x.first, a});
            if (x.second > b) v.push_back({b, x.second});
        }
        return v;
    }
};
