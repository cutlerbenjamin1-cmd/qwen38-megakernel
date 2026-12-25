// The model load's checks of what a file declares that are not tensor shapes (gguf.h's File::get / shape_is): the
// vocabulary's size, an f32 key, an f32 vector's count, a draft vocabulary file, F32 alpha / beta rows that are bf16; and
// what two refusals advise (ctx_hint, draft_hint). CPU only, so tests/gguf_fuzz.cpp runs them on crafted files
// (tests/test_ab_bf16.py: the alpha / beta rows; tests/test_vram_fit.py: the advice); loader.cu calls them with the
// compiled sizes.
#pragma once

#include "gguf.h"

namespace mkload {

// tokenizer.ggml.tokens (the vocabulary libllama loads) must hold exactly `vocab` tokens, the rows of token_embd /
// output.weight: the engine emits ids below vocab and the tokenizer turns them into text (no array: 0 tokens)
inline void check_vocab(const gguf::File & f, uint64_t vocab) {
    const auto it = f.arrs.find("tokenizer.ggml.tokens");
    const uint64_t n = it == f.arrs.end() ? 0 : it->second;
    if (n != vocab)
        throw std::runtime_error("the model's vocabulary has " + std::to_string(n) + " tokens (tokenizer.ggml.tokens), this kernel is built for " +
                                 std::to_string(vocab));
}

// the f32 value of `key`, which must be `want` (compiled into the kernels); false: the file has no such key. One stored as
// an integer, a string or an array is refused like another value (an f64, which gguf.h does not keep, counts as no key)
inline bool float_is(const gguf::File & f, const std::string & key, float want) {
    char w[32], v[32];
    snprintf(w, sizeof w, "%g", want);
    const auto it = f.floats.find(key);
    if (it == f.floats.end()) {
        if (!f.ints.count(key) && !f.strs.count(key) && !f.arrs.count(key)) return false;
        throw std::runtime_error("the model's " + key + " is not a 32-bit float, this kernel is built for " + w);
    }
    if (it->second == want) return true;
    snprintf(v, sizeof v, "%g", it->second);
    throw std::runtime_error("the model's " + key + " is " + v + ", this kernel is built for " + w);
}

// the values of an f32 tensor that must hold exactly `expect` of them (0: a reader without a size, refused)
inline size_t f32_count(const gguf::Tensor & t, const std::string & name, size_t expect) {
    if (t.type != gguf::F32) throw std::runtime_error(name + " not f32");
    const size_t n = (size_t) (t.nbytes / 4);
    if (expect == 0 || n != expect)
        throw std::runtime_error(name + " has " + std::to_string(n) + " values, expected " + std::to_string(expect));
    return n;
}

// a draft vocabulary (--draft-vocab): int32 token ids in [0, vocab), at least 2 (the draft head's rows: with none it
// reads an id it never wrote), at most vocab of them, and no bytes past the last whole id (a truncated file)
inline std::vector<int> read_draft_vocab(FILE * f, int vocab, const std::string & path) {
    std::vector<int> ids;
    for (;;) {
        int32_t id;
        const size_t got = fread(&id, 1, 4, f);
        if (got == 0) break;
        if (got != 4)
            throw std::runtime_error("draft vocab " + path + ": " + std::to_string(got) + " byte" + (got > 1 ? "s" : "") +
                                     " after its last whole id (4-byte token ids; a truncated file?)");
        if (id < 0 || id >= vocab)
            throw std::runtime_error("draft vocab " + path + ": id " + std::to_string(id) + " (entry " + std::to_string(ids.size()) +
                                     ") is not a token id (0 .. " + std::to_string(vocab - 1) + ")");
        if (ids.size() == (size_t) vocab)
            throw std::runtime_error("draft vocab " + path + ": more than the vocabulary's " + std::to_string(vocab) + " ids");
        ids.push_back(id);
    }
    if (ferror(f)) throw std::runtime_error("draft vocab " + path + ": read error");
    if (ids.size() < 2)
        throw std::runtime_error("draft vocab " + path + ": " + std::to_string(ids.size()) + " token id" + (ids.size() == 1 ? "" : "s") +
                                 ", at least 2 needed");
    return ids;
}

// The advice in two refusals, for both ways in: -c / -d of the server and the CLI, and the launchers, which take the context
// as their second argument and the drafts from MK_DRAFT.
// The KV cache does not fit: the context that does. kv, win: MK_KV and MK_KV_WIN as this load had them; a launcher sets a
// preset itself only above 176,000 positions, so at a smaller context it must be told the same cache
inline std::string ctx_hint(long long ctx, const std::string & kv, const std::string & win) {
    if (ctx < 1024) return "no context fits next to the weights";
#ifdef _WIN32
    const std::string launcher = "scripts\\serve.bat";
#else
    const std::string launcher = "scripts/serve.sh";
#endif
    const std::string n = std::to_string(ctx);
    return "-c " + n + " fits (with the launcher: " + launcher + " 8080 " + n +
           (kv.empty() || ctx > 176000 ? "" : ", with MK_KV=" + kv + (win.empty() ? "" : " and MK_KV_WIN=" + win) + " set") + ")";
}

// The GPU has fewer SMs than the drafts' launches need: whether it runs with up to `drafts` drafts, which need `few`
inline std::string draft_hint(int sms, int few, int drafts) {
    const std::string d = std::to_string(drafts);
    if (sms < few) return "; with up to " + d + " drafts it needs " + std::to_string(few);
    return ". With up to " + d + " drafts it runs on this GPU: -d " + d + ", or MK_DRAFT=" + d + " for the launchers";
}

// F32 ssm_alpha / ssm_beta whose every value is bf16-exact (its low 16 bits 0; Qwen3.8's are): their bf16 halves, the
// n alpha values then the n beta values, into out (2 n); false (out partly written) at the first value that is not.
// The kernels multiply them by attn_norm as they read them (LayerW::abh): the loader's folded fp32 product, bit for bit
inline bool ab_bf16_rows(const float * a, const float * b, size_t n, uint16_t * out) {
    for (size_t i = 0; i < n; i++) {
        uint32_t x, y;
        memcpy(&x, a + i, 4);
        memcpy(&y, b + i, 4);
        if ((x | y) & 0xffffu) return false;
        out[i] = (uint16_t) (x >> 16);
        out[n + i] = (uint16_t) (y >> 16);
    }
    return true;
}

} // namespace mkload
