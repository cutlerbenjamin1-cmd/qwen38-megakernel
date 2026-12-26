// Malformed-file test of gguf.h (CPU only, no CUDA): every file below must either parse or throw std::exception; a
// crash, a sanitizer report or a hang is a failure. Every file that parses has each tensor's bytes read in full and its
// shape-checked reads (File::get(name, dims)) tried, as the loader does; the loader's other checks (load_checks.h: the
// vocabulary's size, f32 keys, f32 counts, the draft vocabulary file) get files that pass and fail them. Build and run (Linux):
//   make tests/gguf_fuzz && tests/gguf_fuzz             (built with -fsanitize=address,undefined)
//   tests/gguf_fuzz --dump model.gguf                   (the parsed kvs and tensors, to compare two builds of gguf.h)
//   GGUF_FUZZ_ONLY="alignment 0" tests/gguf_fuzz      (one check)
#include "../gguf.h"
#include "../load_checks.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;

template <class T> void put(Bytes & b, T v) {
    const auto * p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}
void put_str(Bytes & b, const std::string & s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Spec { // a small, valid file; the tests change one field at a time
    uint32_t version = 3;
    uint64_t n_tensors_hdr = 2, n_kv_hdr = 5;
    uint32_t align = 32;
    uint64_t arr_n = 3, str_arr_n = 2, str_len = 5;
    uint32_t arr_type = 4;
    std::vector<uint32_t> arr_vals = {7, 8, 9}; // test.array's bytes
    uint32_t a_dims = 1, a_type = gguf::F32;
    uint64_t a_ne0 = 8, a_off = 0;
    uint64_t b_ne0 = 256, b_ne1 = 2, b_off = 32;
    std::vector<uint64_t> b_more; // further dimensions of b
    int b_data_rows = 2;          // rows of one Q4_K block written for b (the end of the file)
    uint32_t b_type = gguf::Q4_K;
    std::string b_name = "b";
    std::string str_arr_key = "test.strings"; // (tokenizer.ggml.tokens: a vocabulary of str_arr_n tokens)
    bool dup_key = false;
    bool i32_kv = false; // a sixth kv, test.i32 = -1 (with n_kv_hdr 6)
    int small_kv = -1;   // a sixth kv, test.small of type 1 (i8), 2 (u16) or 3 (i16) with every bit set (with n_kv_hdr 6)
};

Bytes build(const Spec & s) {
    Bytes b;
    b.insert(b.end(), {'G', 'G', 'U', 'F'});
    put<uint32_t>(b, s.version);
    put<uint64_t>(b, s.n_tensors_hdr);
    put<uint64_t>(b, s.n_kv_hdr);
    put_str(b, "general.architecture");
    put<uint32_t>(b, 8);
    put_str(b, "qwen35");
    put_str(b, s.dup_key ? "general.architecture" : "general.alignment");
    put<uint32_t>(b, 4);
    put<uint32_t>(b, s.align);
    put_str(b, "test.array");
    put<uint32_t>(b, 9);
    put<uint32_t>(b, s.arr_type);
    put<uint64_t>(b, s.arr_n);
    for (uint32_t v : s.arr_vals) put<uint32_t>(b, v);
    put_str(b, s.str_arr_key);
    put<uint32_t>(b, 9);
    put<uint32_t>(b, 8);
    put<uint64_t>(b, s.str_arr_n);
    put<uint64_t>(b, s.str_len);
    b.insert(b.end(), {'h', 'e', 'l', 'l', 'o'});
    put_str(b, "x");
    put_str(b, "test.float");
    put<uint32_t>(b, 6);
    put<float>(b, 2.5f);
    if (s.i32_kv) {
        put_str(b, "test.i32");
        put<uint32_t>(b, 5);
        put<int32_t>(b, -1);
    }
    if (s.small_kv >= 0) {
        put_str(b, "test.small");
        put<uint32_t>(b, (uint32_t) s.small_kv);
        if (s.small_kv == 1) put<int8_t>(b, -1);
        else if (s.small_kv == 12) put<double>(b, 1e-6);
        else put<uint16_t>(b, 0xffff);
    }
    // tensor infos
    put_str(b, "a");
    put<uint32_t>(b, s.a_dims);
    put<uint64_t>(b, s.a_ne0);
    for (uint32_t d = 1; d < s.a_dims && d < 8; d++) put<uint64_t>(b, 1);
    put<uint32_t>(b, s.a_type);
    put<uint64_t>(b, s.a_off);
    put_str(b, s.b_name);
    put<uint32_t>(b, 2 + (uint32_t) s.b_more.size());
    put<uint64_t>(b, s.b_ne0);
    put<uint64_t>(b, s.b_ne1);
    for (uint64_t n : s.b_more) put<uint64_t>(b, n);
    put<uint32_t>(b, s.b_type);
    put<uint64_t>(b, s.b_off);
    while (b.size() % 32) b.push_back(0);
    for (int i = 0; i < 8; i++) put<float>(b, 1.5f * i); // a: 8 f32 = 32 bytes at offset 0
    for (int i = 0; i < 144 * s.b_data_rows; i++) b.push_back((uint8_t) i); // b: rows of one Q4_K block at offset 32
    return b;
}

std::string g_path;
int g_fail = 0, g_n = 0;
unsigned g_sink = 0;

// 1: parsed, 0: threw; anything else (a crash) ends the process
int parse(const Bytes & b, std::string * err = nullptr) {
    FILE * f = fopen(g_path.c_str(), "wb");
    if (!f || (b.size() && fwrite(b.data(), 1, b.size(), f) != b.size())) {
        fprintf(stderr, "cannot write %s\n", g_path.c_str());
        exit(2);
    }
    fclose(f);
    try {
        gguf::File g(g_path);
        // the loader's reads: every byte of every tensor (inside the mapping, or a SIGSEGV / SIGBUS here), and the
        // shape-checked lookups (an exception is fine)
        unsigned x = 0;
        for (const auto & [name, t] : g.tensors)
            for (uint64_t i = 0; i < t.nbytes; i++) x += t.data[i];
        g_sink += x;
        for (const auto & [name, dims] : std::vector<std::pair<std::string, std::vector<uint64_t>>>{{"a", {8}}, {"b", {256, 2}}}) {
            try {
                const auto & t = g.get(name, dims);
                if (t.nbytes != gguf::type_row_bytes(t.type, dims[0]) * (dims.size() > 1 ? dims[1] : 1)) {
                    fprintf(stderr, "shape-checked %s: %llu bytes\n", name.c_str(), (unsigned long long) t.nbytes);
                    abort();
                }
            } catch (const std::exception &) {
            }
        }
        return 1;
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        return 0;
    }
}

bool selected(const char * what) {
    const char * only = getenv("GGUF_FUZZ_ONLY");
    return !only || std::string(only) == what;
}

// a shape-checked read of a file that parses: File::get(name, dims) returns (1) or throws (0)
void expect_get(const char * what, const Bytes & b, const std::string & name, const std::vector<uint64_t> & dims, int want) {
    if (!selected(what)) return;
    g_n++;
    if (parse(b) != 1) {
        g_fail++;
        printf("FAIL %s: the file does not parse\n", what);
        return;
    }
    std::string err;
    int got = 0;
    try {
        gguf::File g(g_path);
        g.get(name, dims);
        got = 1;
    } catch (const std::exception & e) {
        err = e.what();
    }
    if (got != want) {
        g_fail++;
        printf("FAIL %s: %s\n", what, got ? "read" : ("threw: " + err).c_str());
    } else {
        printf("ok   %s%s%s\n", what, got ? "" : ": ", err.c_str());
    }
}

// a check of the loader's (load_checks.h) on a file that parses: f returns (1) or throws (0; why: a part of the message)
void expect_load(const char * what, const Bytes & b, const std::function<void(const gguf::File &)> & f, int want,
                 const char * why = nullptr) {
    if (!selected(what)) return;
    g_n++;
    if (parse(b) != 1) {
        g_fail++;
        printf("FAIL %s: the file does not parse\n", what);
        return;
    }
    std::string err;
    int got = 0;
    try {
        gguf::File g(g_path);
        f(g);
        got = 1;
    } catch (const std::exception & e) {
        err = e.what();
    }
    if (got != want || (!got && why && err.find(why) == std::string::npos)) {
        g_fail++;
        printf("FAIL %s: %s%s%s\n", what, got ? "passed" : ("threw: " + err).c_str(), !got && why ? ", expected " : "", !got && why ? why : "");
    } else {
        printf("ok   %s%s%s\n", what, got ? "" : ": ", err.c_str());
    }
}

Bytes ids_bytes(const std::vector<int32_t> & ids) {
    Bytes b;
    for (int32_t v : ids) put<int32_t>(b, v);
    return b;
}

// a draft vocabulary file of these bytes, read for a vocabulary of `vocab` tokens: returns its ids (1, which must be
// `ids`) or throws (0)
void expect_draft(const char * what, const Bytes & b, int vocab, int want, const std::vector<int32_t> & ids = {}) {
    if (!selected(what)) return;
    g_n++;
    const std::string path = g_path + ".dv";
    FILE * f = fopen(path.c_str(), "wbx"); // (a new file each time: removed below)
    if (!f || (b.size() && fwrite(b.data(), 1, b.size(), f) != b.size())) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(2);
    }
    fclose(f);
    f = fopen(path.c_str(), "rb");
    std::string err;
    int got = 0;
    std::vector<int> v;
    try {
        v = mkload::read_draft_vocab(f, vocab, path);
        got = 1;
    } catch (const std::exception & e) {
        err = e.what();
    }
    fclose(f);
    std::remove(path.c_str());
    if (got != want || (got && v != std::vector<int>(ids.begin(), ids.end()))) {
        g_fail++;
        printf("FAIL %s: %s\n", what, got ? ("read " + std::to_string(v.size()) + " ids").c_str() : ("threw: " + err).c_str());
    } else {
        printf("ok   %s%s%s\n", what, got ? "" : ": ", err.substr(err.find(": ") == std::string::npos ? 0 : err.find(": ") + 2).c_str());
    }
}

// a file of these bytes parses (1) or throws (0); why: a part of the message it must throw with, i.e. which check refuses
// it (where another check refuses the same file too, that one would hide the first one's loss)
void expect(const char * what, const Bytes & b, int want, const char * why = nullptr) {
    if (!selected(what)) return;
    std::string err;
    const int got = parse(b, &err);
    g_n++;
    if (got != want || (!got && why && err.find(why) == std::string::npos)) {
        g_fail++;
        std::string seen = got ? "parsed" : "threw: " + err;
        if (!got && !want) seen += std::string(" (another check: expected \"") + why + "\")";
        printf("FAIL %s: %s\n", what, seen.c_str());
    } else {
        printf("ok   %s%s%s\n", what, got ? "" : ": ", got ? "" : err.substr(err.find("bad gguf") == std::string::npos ? 0 : err.find("bad gguf")).c_str());
    }
}

int dump(const char * path) {
    gguf::File g(path);
    printf("size %zu, %zu tensors, %zu ints, %zu strs\n", g.size, g.tensors.size(), g.ints.size(), g.strs.size());
    for (const auto & [k, v] : g.ints) printf("int %s = %" PRIu64 "\n", k.c_str(), v);
    for (const auto & [k, v] : g.strs) printf("str %s = %zu bytes, hash %zu\n", k.c_str(), v.size(), std::hash<std::string>()(v));
    for (const auto & [k, v] : g.floats) printf("float %s = %.9g\n", k.c_str(), v);
    for (const auto & [k, v] : g.iarrs) {
        printf("int array %s =", k.c_str());
        for (int64_t x : v) printf(" %" PRId64, x);
        printf("\n");
    }
    for (const auto & [k, t] : g.tensors) {
        printf("tensor %s type %u ne", k.c_str(), t.type);
        for (auto n : t.ne) printf(" %" PRIu64, n);
        printf(" offset %" PRIu64 " data %td nbytes %" PRIu64 "\n", t.offset, t.data - g.base, t.nbytes);
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dump") return dump(argv[2]);
    g_path = (std::filesystem::temp_directory_path() / ("gguf_fuzz_" + std::to_string((long long) std::random_device()()) + ".gguf")).string();
    if (FILE * f = fopen(g_path.c_str(), "wbx")) { // (created here: not a file or a link that was there before)
        fclose(f);
    } else {
        fprintf(stderr, "cannot create %s\n", g_path.c_str());
        return 2;
    }

    const Spec ok;
    const Bytes good = build(ok);
    expect("valid file", good, 1);
    if (selected("valid file contents")) {
        parse(good);
        gguf::File g(g_path);
        const auto & a = g.get("a");
        const auto & b = g.get("b");
        const bool same = g.strs["general.architecture"] == "qwen35" && g.ints["general.alignment"] == 32 &&
                          g.floats["test.float"] == 2.5f && g.iarrs["test.array"] == std::vector<int64_t>{7, 8, 9} && a.nbytes == 32 &&
                          b.nbytes == 288 && ((const float *) a.data)[3] == 4.5f && b.data[287] == (uint8_t) 287 &&
                          b.data == a.data + 32 && (size_t) (b.data + b.nbytes - g.base) == g.size;
        g_n++;
        if (!same) g_fail++;
        printf("%s valid file contents\n", same ? "ok  " : "FAIL");
    }
    // every truncation: the last tensor's data ends at the end of the file
    if (selected("every truncation")) {
        int trunc_bad = 0;
        for (size_t n = 0; n < good.size(); n++)
            if (parse(Bytes(good.begin(), good.begin() + n)) != 0) trunc_bad++;
        g_n++;
        if (trunc_bad) g_fail++;
        printf("%s every truncation (%zu lengths) throws%s\n", trunc_bad ? "FAIL" : "ok  ", good.size(), trunc_bad ? " (some parsed)" : "");
    }

    auto with = [&](auto f) { Spec s = ok; f(s); return build(s); };
    // short integer arrays (File::iarrs): read at their element width, signed types sign-extended; f32 / f64 arrays and
    // arrays of more than 16 elements are not kept
    if (selected("integer arrays")) {
        struct IA { uint32_t type; uint64_t n; std::vector<uint32_t> vals; std::vector<int64_t> want; bool kept; };
        const std::vector<uint32_t> w3 = {0xffffffffu, 11, 10}, w4 = {0xffffffffu, 0xffffffffu, 11, 0};
        const IA cases[] = {{4, 3, w3, {4294967295ll, 11, 10}, true}, {5, 3, w3, {-1, 11, 10}, true},
                            {2, 6, w3, {65535, 65535, 11, 0, 10, 0}, true}, {3, 6, w3, {-1, -1, 11, 0, 10, 0}, true},
                            {0, 12, w3, {255, 255, 255, 255, 11, 0, 0, 0, 10, 0, 0, 0}, true},
                            {1, 12, w3, {-1, -1, -1, -1, 11, 0, 0, 0, 10, 0, 0, 0}, true}, {7, 12, w3, {255, 255, 255, 255, 11, 0, 0, 0, 10, 0, 0, 0}, true},
                            {10, 2, w4, {-1, 11}, true}, {11, 2, w4, {-1, 11}, true}, {4, 0, {}, {}, true},
                            {6, 3, w3, {}, false}, {12, 2, w4, {}, false}, {4, 17, std::vector<uint32_t>(17, 1), {}, false}};
        int bad = 0;
        for (const IA & c : cases) {
            if (parse(with([&](Spec & s) { s.arr_type = c.type; s.arr_n = c.n; s.arr_vals = c.vals; })) != 1) {
                bad++;
                continue;
            }
            gguf::File g(g_path);
            const auto it = g.iarrs.find("test.array");
            if ((it != g.iarrs.end()) != c.kept || (c.kept && it->second != c.want)) bad++;
        }
        g_n++;
        if (bad) g_fail++;
        printf("%s integer arrays (%d of %zu cases wrong)\n", bad ? "FAIL" : "ok  ", bad, sizeof cases / sizeof cases[0]);
    }
    expect("alignment 0", with([](Spec & s) { s.align = 0; }), 0);
    expect("alignment 3", with([](Spec & s) { s.align = 3; }), 0, "is not a power of two");
    expect("alignment 2^31", with([](Spec & s) { s.align = 1u << 31; }), 0, "is not a power of two up to");
    expect("alignment 16 (offsets still aligned)", with([](Spec & s) { s.align = 16; }), 1);
    expect("version 1", with([](Spec & s) { s.version = 1; }), 0);
    expect("big-endian version", with([](Spec & s) { s.version = 3u << 24; }), 0);
    expect("2^62 kvs", with([](Spec & s) { s.n_kv_hdr = 1ull << 62; }), 0, "kvs do not fit the file");
    expect("2^62 tensors", with([](Spec & s) { s.n_tensors_hdr = 1ull << 62; }), 0, "tensors do not fit the file");
    expect("more kvs than written", with([](Spec & s) { s.n_kv_hdr = 6; }), 0);
    expect("array of 2^62 u32", with([](Spec & s) { s.arr_n = 1ull << 62; }), 0);
    expect("array of 2^61 + 1 u64 (byte count wraps)", with([](Spec & s) { s.arr_type = 10; s.arr_n = (1ull << 61) + 1; }), 0);
    expect("nested array", with([](Spec & s) { s.arr_type = 9; }), 0);
    expect("array of type 13", with([](Spec & s) { s.arr_type = 13; }), 0);
    expect("2^62 strings", with([](Spec & s) { s.str_arr_n = 1ull << 62; }), 0, "strings runs past the end");
    expect("string of 2^64 - 1 bytes", with([](Spec & s) { s.str_len = ~0ull; }), 0);
    expect("string past the end", with([](Spec & s) { s.str_len = 1ull << 40; }), 0);
    expect("duplicate key", with([](Spec & s) { s.dup_key = true; }), 0);
    expect("duplicate tensor", with([](Spec & s) { s.b_name = "a"; }), 0);
    expect("0 dimensions", with([](Spec & s) { s.a_dims = 0; }), 0);
    expect("5 dimensions", with([](Spec & s) { s.a_dims = 5; }), 0);
    expect("4 dimensions", with([](Spec & s) { s.a_dims = 4; }), 1);
    expect("dimension 2^63", with([](Spec & s) { s.b_ne1 = 1ull << 63; }), 0, "too many elements");
    expect("elements overflow int64", with([](Spec & s) { s.b_ne0 = 1ull << 40; s.b_ne1 = 1ull << 30; }), 0, "too many elements");
    expect("row bytes overflow", with([](Spec & s) { s.a_ne0 = (1ull << 62) + 8; }), 0);
    // (without their checks these parse: nbytes 4 x 2^62 and rows 2^62 x 4 wrap to 0)
    expect("rows x row bytes wraps to 0 (f32 [1, 2^62])", with([](Spec & s) { s.b_type = gguf::F32; s.b_ne0 = 1; s.b_ne1 = 1ull << 62; }), 0,
           "is larger than the file");
    expect("element count wraps (q4_k [256, 2^62, 4])", with([](Spec & s) { s.b_ne1 = 1ull << 62; s.b_more = {4}; }), 0,
           "too many elements");
    expect("unknown type", with([](Spec & s) { s.b_type = 99; }), 0);
    expect("row not whole blocks", with([](Spec & s) { s.b_ne0 = 300; }), 0);
    expect("tensor past the end", with([](Spec & s) { s.b_ne1 = 3; }), 0);
    expect("offset past the end", with([](Spec & s) { s.b_off = 1ull << 40; }), 0);
    expect("offset + size wraps", with([](Spec & s) { s.b_off = ~0ull - 31; }), 0);
    expect("unaligned offset", with([](Spec & s) { s.a_off = 4; }), 0);
    expect("not a gguf file", Bytes(64, 'x'), 0);
    expect("empty file", Bytes(), 0);
    expect("the first 16 bytes", Bytes(good.begin(), good.begin() + 16), 0, "not a gguf file (16 bytes)");
    // dimensions: none may be 0 (an empty tensor, nbytes 0, would pass as any shape that starts with its other dims)
    expect("dimension 0", with([](Spec & s) { s.b_ne1 = 0; }), 0);
    expect("dimension 0 in a third dimension", with([](Spec & s) { s.b_more = {0}; }), 0);
    expect("row of 0", with([](Spec & s) { s.a_ne0 = 0; }), 0);
    expect("third dimension 1", with([](Spec & s) { s.b_more = {1}; }), 1);
    // size lies: the bytes a tensor's dims declare must be in the file (the size is never taken from elsewhere)
    expect("size lie: one more row than the data", with([](Spec & s) { s.b_ne1 = 3; }), 0);
    expect("size lie: a wider row", with([](Spec & s) { s.b_ne0 = 512; }), 0);
    expect("size lie: a third dimension of 2", with([](Spec & s) { s.b_more = {2}; }), 0);
    // (a size lie that stays inside the file parses, like an overlap; the shape-checked read below refuses it)
    expect("size lie inside the file: a as 80 values over b", with([](Spec & s) { s.a_ne0 = 80; }), 1);
    // offset lies: offset + size inside the data section (an overlap stays inside the file: allowed here, harmless on a
    // read-only mapping; ggml's gguf.cpp refuses it, as it wants the tensors contiguous and in order)
    expect("offset lie: b one block later", with([](Spec & s) { s.b_off = 64; }), 0);
    expect("offset lie: b at 2^63", with([](Spec & s) { s.b_off = 1ull << 63; }), 0);
    expect("offset lie: b over a (overlap)", with([](Spec & s) { s.b_off = 0; }), 1);
    expect("offset lie: a at the end of the data", with([](Spec & s) { s.a_off = 320; }), 0);
    // the loader's shape-checked reads (File::get(name, dims)): a tensor of the right name and another shape is refused
    expect_get("get: the expected shape", good, "b", {256, 2}, 1);
    expect_get("get: 1-D a as [8]", good, "a", {8}, 1);
    expect_get("get: 1-D a as [8, 1]", good, "a", {8, 1}, 1);
    expect_get("get: fewer rows than expected", good, "b", {256, 3}, 0);
    expect_get("get: more rows than expected", good, "b", {256, 1}, 0);
    expect_get("get: same bytes, other row length", good, "b", {512, 1}, 0);
    expect_get("get: a as [4, 2]", good, "a", {4, 2}, 0);
    expect_get("get: [256, 2, 1] as [256, 2]", with([](Spec & s) { s.b_more = {1}; }), "b", {256, 2}, 1);
    expect_get("get: [256, 1, 2] as [256, 2]", with([](Spec & s) { s.b_ne1 = 1; s.b_more = {2}; }), "b", {256, 2}, 0);
    expect_get("get: [256, 2, 2] as [256, 2] (4 rows in the file)", with([](Spec & s) { s.b_more = {2}; s.b_data_rows = 4; }), "b",
               {256, 2}, 0);
    expect_get("get: a missing tensor", good, "c", {8}, 0);
    expect_get("get: a as 80 values over b, read as [8]", with([](Spec & s) { s.a_ne0 = 80; }), "a", {8}, 0);
    expect_get("get: [256, 2] as [2, 256] (transposed)", good, "b", {2, 256}, 0);
    // counts the loader compares: the 16-element edge of the kept integer arrays, a longer one's count only, a signed
    // scalar as its 64-bit pattern
    expect_load("count: an int array of 16 kept", with([](Spec & s) { s.arr_n = 16; s.arr_vals = std::vector<uint32_t>(16, 5); }),
                [](const gguf::File & g) {
                    if (g.iarrs.at("test.array") != std::vector<int64_t>(16, 5)) throw std::runtime_error("other values");
                }, 1);
    expect_load("count: an int array of 17, its count only", with([](Spec & s) { s.arr_n = 17; s.arr_vals = std::vector<uint32_t>(17, 5); }),
                [](const gguf::File & g) {
                    if (g.iarrs.count("test.array") || g.arrs.at("test.array") != 17) throw std::runtime_error("kept, or another count");
                }, 1);
    expect_load("count: an i32 kv of -1", with([](Spec & s) { s.i32_kv = true; s.n_kv_hdr = 6; }),
                [](const gguf::File & g) {
                    if (g.ints.at("test.i32") != ~0ull) throw std::runtime_error("another value");
                }, 1);
    // the narrower integer scalars as the wider ones: signed types sign-extended, u16 zero-extended
    for (const auto & [type, want, what] : std::vector<std::tuple<int, uint64_t, const char *>>{
             {1, ~0ull, "count: an i8 kv of -1"}, {2, 0xffffull, "count: a u16 kv of 65535"}, {3, ~0ull, "count: an i16 kv of -1"}}) {
        const uint64_t w = want;
        expect_load(what, with([t = type](Spec & s) { s.small_kv = t; s.n_kv_hdr = 6; }),
                    [w](const gguf::File & g) {
                        const auto it = g.ints.find("test.small");
                        if (it == g.ints.end() || it->second != w) throw std::runtime_error("not kept, or another value");
                    }, 1);
    }
    // the vocabulary: tokenizer.ggml.tokens must hold the kernel's VOCAB tokens (here 2 or 3); none is 0 tokens
    const auto vocab_of = [&](uint64_t n) { return with([n](Spec & s) { s.str_arr_key = "tokenizer.ggml.tokens"; s.str_arr_n = n; }); };
    expect_load("vocab: 2 tokens, built for 2", vocab_of(2), [](const gguf::File & g) { mkload::check_vocab(g, 2); }, 1);
    expect_load("vocab: 2 tokens, built for 3", vocab_of(2), [](const gguf::File & g) { mkload::check_vocab(g, 3); }, 0);
    expect_load("vocab: 2 tokens, built for 1", vocab_of(2), [](const gguf::File & g) { mkload::check_vocab(g, 1); }, 0);
    expect_load("vocab: no tokenizer.ggml.tokens", good, [](const gguf::File & g) { mkload::check_vocab(g, 2); }, 0);
    // f32 vectors (up_f32): the expected count, never 0, and type F32
    const auto float_key = [](const char * key, float want, bool there) {
        return [=](const gguf::File & g) {
            if (mkload::float_is(g, key, want) != there) throw std::runtime_error("the wrong answer");
        };
    };
    expect_load("float key: 2.5, built for 2.5", good, float_key("test.float", 2.5f, true), 1);
    expect_load("float key: 2.5, built for 3", good, float_key("test.float", 3.f, true), 0, "is 2.5, this kernel is built for 3");
    expect_load("float key: an f64 of 1e-6, built for 1e-6f", with([](Spec & s) { s.small_kv = 12; s.n_kv_hdr = 6; }), float_key("test.small", 1e-6f, true), 1);
    expect_load("float key: none", good, float_key("test.none", 2.5f, false), 1);
    expect_load("float key: an integer", good, float_key("general.alignment", 32.f, true), 0, "is not a float");
    expect_load("float key: a string", good, float_key("general.architecture", 1.f, true), 0, "is not a float");
    expect_load("float key: an array of integers", good, float_key("test.array", 7.f, true), 0, "is not a float");
    expect_load("float key: an array of strings", good, float_key("test.strings", 7.f, true), 0, "is not a float");
    expect_load("f32: a as 8 values", good, [](const gguf::File & g) { mkload::f32_count(g.get("a"), "a", 8); }, 1);
    expect_load("f32: a as 7 values", good, [](const gguf::File & g) { mkload::f32_count(g.get("a"), "a", 7); }, 0);
    expect_load("f32: a as 9 values", good, [](const gguf::File & g) { mkload::f32_count(g.get("a"), "a", 9); }, 0);
    expect_load("f32: no expected count", good, [](const gguf::File & g) { mkload::f32_count(g.get("a"), "a", 0); }, 0);
    expect_load("f32: b is Q4_K", good, [](const gguf::File & g) { mkload::f32_count(g.get("b"), "b", 144); }, 0);
    // (its bytes / 4 are the expected count: only the type check refuses it)
    expect_load("f32: a is 16 f16 values, read as 8", with([](Spec & s) { s.a_type = gguf::F16; s.a_ne0 = 16; }),
                [](const gguf::File & g) { mkload::f32_count(g.get("a"), "a", 8); }, 0, "a not f32");
    expect_load("f32: a [8, 1] as 8 values", with([](Spec & s) { s.a_dims = 2; }),
                [](const gguf::File & g) { mkload::f32_count(g.get("a"), "a", 8); }, 1); // (the count only, as up_f32 reads it)
    // the draft vocabulary file (--draft-vocab): 2 .. vocab int32 ids in [0, vocab), nothing after the last whole id
    expect_draft("draft vocab: empty", Bytes(), 10, 0);
    expect_draft("draft vocab: 3 bytes", Bytes(3, 0), 10, 0);
    expect_draft("draft vocab: 1 id", ids_bytes({4}), 10, 0);
    expect_draft("draft vocab: 2 ids", ids_bytes({4, 0}), 10, 1, {4, 0});
    expect_draft("draft vocab: 3 ids", ids_bytes({4, 0, 9}), 10, 1, {4, 0, 9});
    expect_draft("draft vocab: 2 ids and 1 byte", [] { Bytes b = ids_bytes({4, 0}); b.push_back(7); return b; }(), 10, 0);
    expect_draft("draft vocab: 2 ids and 3 bytes", [] { Bytes b = ids_bytes({4, 0}); b.resize(11, 7); return b; }(), 10, 0);
    expect_draft("draft vocab: id = vocab", ids_bytes({4, 10}), 10, 0);
    expect_draft("draft vocab: id -1", ids_bytes({-1, 4}), 10, 0);
    expect_draft("draft vocab: id 2^31 - 1", ids_bytes({4, INT32_MAX}), 10, 0);
    expect_draft("draft vocab: all of the vocabulary", ids_bytes({0, 1, 2, 3}), 4, 1, {0, 1, 2, 3});
    expect_draft("draft vocab: more ids than the vocabulary", ids_bytes({0, 1, 2, 3, 0}), 4, 0);
    // a stream whose reads fail (a directory, where fopen opens one: Linux)
    if (selected("draft vocab: a read error")) {
        g_n++;
        const std::string dir = std::filesystem::temp_directory_path().string();
        if (FILE * f = fopen(dir.c_str(), "rb")) {
            std::string err;
            try {
                mkload::read_draft_vocab(f, 10, dir);
            } catch (const std::exception & e) {
                err = e.what();
            }
            fclose(f);
            const bool ok = err.find(": read error") != std::string::npos;
            if (!ok) g_fail++;
            printf("%s draft vocab: a read error%s%s\n", ok ? "ok  " : "FAIL", ok ? "" : ": ", ok ? "" : (err.empty() ? "read" : err.c_str()));
        } else {
            printf("ok   draft vocab: a read error (not run: this C library does not open a directory)\n");
        }
    }

    // boundary values (0, 1, small ones, 2^31 +- 1, 2^32, 2^63, 2^64 - 1, the bytes left after the field and fractions of
    // them) written as u32 and as u64 at every byte offset of the metadata (header, kvs, tensor infos), one at a time:
    // anything may happen except a crash, as below, but a size check a change loosens shows here for certain
    if (selected("boundary values")) {
        const size_t meta_end = good.size() - 32 - 144 * (size_t) ok.b_data_rows; // (the data: a's 32 bytes, b's rows)
        long files = 0, parsed_bv = 0;
        for (size_t p = 0; p < meta_end; p++)
            for (size_t w : {(size_t) 4, (size_t) 8}) {
                if (p + w > good.size()) continue;
                const uint64_t left = good.size() - p, size = good.size();
                const std::set<uint64_t> vs = {0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 31, 32, 33, 255, 256, 257, 4096,
                                               1u << 20, (1u << 20) + 1, 0x7fffffffull, 0x80000000ull, 0xffffffffull,
                                               0x100000000ull, 0x7fffffffffffffffull, 0x8000000000000000ull,
                                               0xfffffffffffffff0ull, 0xffffffffffffffffull, left, left + 1, left - 1, left / 8,
                                               left / 8 + 1, left / 13 + 1, left / 32 + 1, size, size + 1};
                for (uint64_t v : vs) {
                    Bytes b = good;
                    memcpy(&b[p], &v, w); // (little-endian: w = 4 writes the value's low half)
                    parsed_bv += parse(b);
                    files++;
                }
            }
        g_n++;
        printf("ok   boundary values at every metadata offset: %ld files, %ld parsed, no crash\n", files, parsed_bv);
    }

    // random corruption of the valid file: anything may happen except a crash (sanitizers catch out-of-bounds reads)
    std::mt19937_64 rng(1234);
    const int iters = !selected("random") ? 0 : argc > 1 ? atoi(argv[1]) : 20000;
    int parsed = 0;
    for (int it = 0; it < iters; it++) {
        Bytes b = good;
        const int k = 1 + (int) (rng() % 4);
        for (int j = 0; j < k; j++) {
            const size_t p = rng() % b.size();
            switch (rng() % 4) {
                case 0: b[p] ^= (uint8_t) (1u << (rng() % 8)); break;
                case 1: b[p] = (uint8_t) rng(); break;
                case 2: { const uint64_t v = (rng() % 2) ? rng() : (1ull << (rng() % 64)) - (rng() % 3);
                          memcpy(&b[p], &v, std::min<size_t>(8, b.size() - p)); break; }
                default: b.resize(p); break;
            }
            if (b.empty()) break;
        }
        parsed += parse(b);
    }
    if (iters) printf("ok   %d random corruptions: %d parsed, %d threw, no crash\n", iters, parsed, iters - parsed);
    std::remove(g_path.c_str());
    printf("%s: %d of %d checks failed\n", g_fail ? "FAILED" : "PASSED", g_fail, g_n);
    return g_fail ? 1 : 0;
}
