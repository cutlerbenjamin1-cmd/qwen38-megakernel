// The engine's numeric MK_* settings: one strict reader. An integer is an optional sign and decimal digits, a number a
// whole strtod parse that is finite; blanks around either are taken (a Windows `set X=60 ` keeps the blank), and an
// empty or blank value is the setting's default, as an unset one. Anything else ("O60", "abc", "2048x", "1.5" for an
// integer, an integer past the type's range, inf or nan) throws std::runtime_error naming the variable and its value.
// Host only (no CUDA), so tests/test_env_num.py builds it with the first C++17 compiler on PATH.
#pragma once

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

namespace mkenv {

inline bool blank(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

// s without the blanks around it
inline std::string trimmed(const char * s) {
    const char * a = s;
    while (*a && blank(*a)) a++;
    const char * b = a;
    while (*b) b++;
    while (b > a && blank(b[-1])) b--;
    return std::string(a, b);
}

// s, the value of `name`, as an integer in [lo, hi]; nullopt: empty or blank
inline std::optional<long long> parse_int(const char * name, const char * s, long long lo = LLONG_MIN, long long hi = LLONG_MAX) {
    const std::string t = trimmed(s);
    if (t.empty()) return std::nullopt;
    size_t i = t[0] == '+' || t[0] == '-' ? 1 : 0;
    bool ok = i < t.size();
    for (; i < t.size(); i++) ok = ok && t[i] >= '0' && t[i] <= '9';
    if (!ok) throw std::runtime_error(std::string(name) + "=" + s + ": expected an integer");
    errno = 0;
    const long long v = strtoll(t.c_str(), nullptr, 10);
    if (errno == ERANGE || v < lo || v > hi)
        throw std::runtime_error(std::string(name) + "=" + s + ": expected an integer from " + std::to_string(lo) + " to " + std::to_string(hi));
    return v;
}

// s, the value of `name`, as a finite number; nullopt: empty or blank. what: the message's text after "name=s: "
inline std::optional<double> parse_num(const char * name, const char * s, const char * what = "expected a finite number") {
    const std::string t = trimmed(s);
    if (t.empty()) return std::nullopt;
    char * end = nullptr;
    const double v = strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || !std::isfinite(v)) throw std::runtime_error(std::string(name) + "=" + s + ": " + what);
    return v;
}

// the environment's `name` through them (nullopt: unset, empty or blank)
inline std::optional<int> opt_int(const char * name) {
    const char * s = getenv(name);
    if (!s) return std::nullopt;
    const std::optional<long long> v = parse_int(name, s, INT_MIN, INT_MAX);
    if (!v) return std::nullopt;
    return (int) *v;
}
inline std::optional<long long> opt_ll(const char * name, long long lo = LLONG_MIN, long long hi = LLONG_MAX) {
    const char * s = getenv(name);
    if (!s) return std::nullopt;
    return parse_int(name, s, lo, hi);
}
inline std::optional<double> opt_num(const char * name, const char * what = "expected a finite number") {
    const char * s = getenv(name);
    if (!s) return std::nullopt;
    return parse_num(name, s, what);
}
inline int env_int(const char * name, int def) { return opt_int(name).value_or(def); }
inline long long env_ll(const char * name, long long def, long long lo = LLONG_MIN, long long hi = LLONG_MAX) {
    return opt_ll(name, lo, hi).value_or(def);
}
inline double env_num(const char * name, double def, const char * what = "expected a finite number") {
    return opt_num(name, what).value_or(def);
}

} // namespace mkenv
