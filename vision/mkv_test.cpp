// Checks of the vision library's C API (mk_vision.h) on the CPU, with a tiny qwen3vl_merger tower that the test writes
// itself (no model files, no GPU; the cpu backend, so x86-64 with AVX2 + FMA): images and frames refused from their
// size before any decode (MK_IMAGE_MAX_PIXELS, an aspect ratio over 200), sizes at the limits accepted, files past the
// decoder's limits refused (decode_limits.h: a JPEG of too many scans, a GIF whose LZW data expands past its frame, a
// PNG that inflates past its header's size) beside valid ones, an mmproj whose tensors lie past its end refused before
// they are allocated, transparent areas on white (or black behind white ink, or dropped), a lone video frame encoded as the still image of its pixels, frame pairs, rows independent of the
// thread count, the default thread count from the CPUs the process may run on (Linux). Prints one line per check and a
// hash of each encode's rows.
// Build (after `make vision`, with the same llama.cpp), from the repo root, as one line:
//   g++ -O2 -std=c++17 -Ivision -I$LLAMA/ggml/include vision/mkv_test.cpp -L. -lqwen38vision -Wl,-rpath,'$ORIGIN/..'
//       -L$LLAMA/build/bin -lggml-base -Wl,-rpath,$LLAMA/build/bin -o tools/mkv_test
// Run: tools/mkv_test [scratch dir for the tower's GGUF, default /tmp]; exit 0 when every check passed.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

#include "ggml.h"
#include "gguf.h"
#include "mk_vision.h"

namespace {

int g_fails = 0;

void check(bool ok, const std::string & what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fflush(stdout);
    g_fails += !ok;
}

uint32_t g_rng = 12345;
float urand() { // (-1, 1)
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float) ((g_rng >> 8) & 0xffffff) / (float) (1 << 23) - 1.0f;
}

// the tiny tower: 2 heads of 72 (D 144), 2 blocks, FF 96, a 4 x 4 position grid, rows of 32; F32 tensors, random.
// odd: "deepstack" adds a deepstack layer's tensor (without the key that names it), "audio" an audio encoder's key,
// "wide" declares a feed-forward width past the backend's limit, "huge" writes the header alone (no tensor data), with a
// v.patch_embd.weight of 512 MiB
bool write_tower(const std::string & path, const std::string & odd = "") {
    const int D = 144, FF = 96, nL = 2, out = 32, S = 4;
    const bool meta = odd == "huge";
    ggml_init_params ip = {meta ? 1u << 20 : 64u << 20, nullptr, meta};
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_vision_encoder", true);
    if (odd == "audio") gguf_set_val_bool(g, "clip.has_audio_encoder", true);
    gguf_set_val_str(g, "clip.projector_type", "qwen3vl_merger");
    gguf_set_val_u32(g, "clip.vision.embedding_length", D);
    gguf_set_val_u32(g, "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(g, "clip.vision.feed_forward_length", odd == "wide" ? (1 << 14) + 1 : FF);
    gguf_set_val_u32(g, "clip.vision.block_count", nL);
    gguf_set_val_u32(g, "clip.vision.patch_size", 16);
    gguf_set_val_u32(g, "clip.vision.projection_dim", out);
    gguf_set_val_u32(g, "clip.vision.spatial_merge_size", 2);
    gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);
    auto add = [&](const std::string & name, int64_t n, float scale, float offset = 0.0f) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(t, name.c_str());
        float * v = static_cast<float *>(t->data);
        for (int64_t i = 0; !meta && i < n; i++) v[i] = offset + scale * urand();
        gguf_add_tensor(g, t);
    };
    add("v.patch_embd.weight", meta ? (int64_t) 1 << 27 : (int64_t) D * 768, 0.03f);
    add("v.patch_embd.weight.1", (int64_t) D * 768, 0.03f);
    add("v.patch_embd.bias", D, 0.1f);
    add("v.position_embd.weight", (int64_t) S * S * D, 0.5f);
    for (int l = 0; l < nL; l++) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add(p + "attn_qkv.weight", (int64_t) 3 * D * D, 0.08f), add(p + "attn_qkv.bias", 3 * D, 0.1f);
        add(p + "attn_out.weight", (int64_t) D * D, 0.08f), add(p + "attn_out.bias", D, 0.1f);
        add(p + "ffn_up.weight", (int64_t) FF * D, 0.08f), add(p + "ffn_up.bias", FF, 0.1f);
        add(p + "ffn_down.weight", (int64_t) D * FF, 0.1f), add(p + "ffn_down.bias", D, 0.1f);
        add(p + "ln1.weight", D, 0.1f, 1.0f), add(p + "ln1.bias", D, 0.1f);
        add(p + "ln2.weight", D, 0.1f, 1.0f), add(p + "ln2.bias", D, 0.1f);
    }
    add("v.post_ln.weight", D, 0.1f, 1.0f), add("v.post_ln.bias", D, 0.1f);
    add("mm.0.weight", (int64_t) 4 * D * 4 * D, 0.04f), add("mm.0.bias", 4 * D, 0.1f);
    add("mm.2.weight", (int64_t) out * 4 * D, 0.05f), add("mm.2.bias", out, 0.1f);
    if (odd == "deepstack") add("v.deepstack.0.fc1.weight", (int64_t) 4 * D * 4 * D, 0.04f);
    const bool ok = gguf_write_to_file(g, path.c_str(), meta);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// RGB8 w x h, every pixel different from its neighbours
std::vector<unsigned char> pixels(int w, int h, uint32_t seed) {
    std::vector<unsigned char> p((size_t) w * h * 3);
    uint32_t r = seed;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) {
                r = r * 1664525u + 1013904223u;
                p[((size_t) y * w + x) * 3 + c] = (unsigned char) ((x * 3 + y * 5 + c * 85) / 2 + (r >> 26));
            }
    return p;
}

// a 24-bit BMP of the pixels; rgb empty: the header of a w x h image only (no pixel data)
std::vector<unsigned char> bmp(int w, int h, const std::vector<unsigned char> & rgb) {
    const size_t row = ((size_t) w * 3 + 3) / 4 * 4, data = rgb.empty() ? 0 : row * h;
    std::vector<unsigned char> b(54 + data, 0);
    auto le = [&](size_t at, uint32_t v, int n) {
        for (int i = 0; i < n; i++) b[at + i] = (unsigned char) (v >> (8 * i));
    };
    b[0] = 'B', b[1] = 'M';
    le(2, (uint32_t) (54 + row * h), 4);
    le(10, 54, 4);
    le(14, 40, 4);
    le(18, (uint32_t) w, 4);
    le(22, (uint32_t) h, 4);
    le(26, 1, 2);
    le(28, 24, 2);
    le(34, (uint32_t) (row * h), 4);
    for (size_t y = 0; data && y < (size_t) h; y++) // (bottom-up, BGR)
        for (size_t x = 0; x < (size_t) w; x++)
            for (int c = 0; c < 3; c++) b[54 + ((size_t) h - 1 - y) * row + x * 3 + c] = rgb[(y * w + x) * 3 + 2 - c];
    return b;
}

std::string size_str(int w, int h) { return std::to_string(w) + " x " + std::to_string(h); }

void be16(std::vector<unsigned char> & b, int v) {
    b.push_back((unsigned char) (v >> 8));
    b.push_back((unsigned char) v);
}

// a progressive JPEG of w x h pixels and comps components whose scans (every component's DC, then refinements of it;
// anew: each codes it from scratch) carry no data
std::vector<unsigned char> jpeg_scans(int w, int h, int comps, int scans, bool anew = false) {
    std::vector<unsigned char> b = {0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0};
    b.insert(b.end(), 64, 1);
    b.insert(b.end(), {0xFF, 0xC2});
    be16(b, 8 + 3 * comps);
    b.push_back(8);
    be16(b, h);
    be16(b, w);
    b.push_back((unsigned char) comps);
    for (int c = 0; c < comps; c++) b.insert(b.end(), {(unsigned char) (c + 1), 0x11, 0});
    b.insert(b.end(), {0xFF, 0xC4, 0, 38}); // (DC and AC table 0: one code of one bit, for symbol 0)
    for (int t : {0x00, 0x10}) {
        b.insert(b.end(), {(unsigned char) t, 1});
        b.insert(b.end(), 15, 0);
        b.push_back(0);
    }
    for (int s = 0; s < scans; s++) {
        b.insert(b.end(), {0xFF, 0xDA});
        be16(b, 6 + 2 * comps);
        b.push_back((unsigned char) comps);
        for (int c = 0; c < comps; c++) b.insert(b.end(), {(unsigned char) (c + 1), 0});
        b.insert(b.end(), {0, 0, (unsigned char) (anew ? 0 : s ? 0x10 : 0x01)});
    }
    b.insert(b.end(), {0xFF, 0xD9});
    return b;
}

// a baseline grey JPEG whose DC table has 255 codes of 8 bits and one of 9, and whose first code is the 9-bit one: its
// index, 255, is the value stb_image's fast table uses for "not here"
std::vector<unsigned char> jpeg_index_255() {
    std::vector<unsigned char> b = {0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, 0xFF, 0xC4};
    be16(b, 2 + 17 + 256);
    b.push_back(0);
    for (int bits = 1; bits <= 16; bits++) b.push_back(bits == 8 ? 255 : bits == 9 ? 1 : 0);
    for (int i = 0; i < 256; i++) b.push_back((unsigned char) i);
    b.insert(b.end(), {0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0, 0xFF, 0, 0, 0, 0, 0xFF, 0xD9});
    return b;
}

// bits least significant first (GIF's LZW codes, deflate's fields); huff: a Huffman code, most significant bit first
struct Bits {
    std::vector<unsigned char> b;
    uint32_t acc = 0;
    int n = 0;
    void put(uint32_t v, int k) {
        acc |= v << n;
        for (n += k; n >= 8; n -= 8, acc >>= 8) b.push_back((unsigned char) acc);
    }
    void huff(uint32_t code, int k) {
        for (int i = k - 1; i >= 0; i--) put((code >> i) & 1, 1);
    }
    std::vector<unsigned char> done() {
        if (n) b.push_back((unsigned char) acc);
        return b;
    }
};

// a GIF of w x h pixels, 4 colours, LZW of minimum code size 2. bomb: after each clear code, every code is the string
// the decoder makes next (2, 3, ... pixels), then the longest one until the table is full (each code costs its whole
// string), for at least `bytes` of data; else the pixels (x + y) % 4, a clear code before every two (a valid stream)
std::vector<unsigned char> gif(int w, int h, bool bomb, size_t bytes = 0) {
    Bits d;
    int size = 3;
    if (bomb) {
        while (d.b.size() < bytes) {
            d.put(4, size);
            size = 3;
            d.put(0, size);
            for (int avail = 6; avail < 8192;) {
                d.put((uint32_t) std::min(avail, 4095), size);
                if ((++avail & ((1 << size) - 1)) == 0 && avail <= 0x0FFF) size++;
            }
        }
    } else {
        for (int i = 0; i < w * h; i++) {
            if (i % 2 == 0) d.put(4, 3);
            d.put((uint32_t) ((i % w + i / w) % 4), 3);
        }
    }
    d.put(5, size);
    const std::vector<unsigned char> lzw = d.done();
    std::vector<unsigned char> b = {'G', 'I', 'F', '8', '9', 'a', (unsigned char) w, (unsigned char) (w >> 8), (unsigned char) h,
                                    (unsigned char) (h >> 8), 0x81, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 0};
    b.insert(b.end(), {0x2C, 0, 0, 0, 0, (unsigned char) w, (unsigned char) (w >> 8), (unsigned char) h, (unsigned char) (h >> 8), 0, 2});
    for (size_t i = 0; i < lzw.size(); i += 255) {
        const size_t k = std::min<size_t>(255, lzw.size() - i);
        b.push_back((unsigned char) k);
        b.insert(b.end(), lzw.begin() + (long) i, lzw.begin() + (long) (i + k));
    }
    b.insert(b.end(), {0, 0x3B});
    return b;
}

// a PNG file: its header (8 bits a sample, colour type `type`), the chunks pre, one IDAT (z, a zlib stream)
using Chunks = std::vector<std::pair<const char *, std::vector<unsigned char>>>;
std::vector<unsigned char> png_file(int w, int h, int type, const Chunks & pre, const std::vector<unsigned char> & z) {
    std::vector<unsigned char> b = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A}, ihdr;
    auto chunk = [&](const char * t, const std::vector<unsigned char> & d) { // (stb_image does not check the CRCs)
        for (int s : {24, 16, 8, 0}) b.push_back((unsigned char) (d.size() >> s));
        b.insert(b.end(), t, t + 4);
        b.insert(b.end(), d.begin(), d.end());
        b.insert(b.end(), 4, 0);
    };
    for (int v : {w, h})
        for (int s : {24, 16, 8, 0}) ihdr.push_back((unsigned char) (v >> s));
    ihdr.insert(ihdr.end(), {8, (unsigned char) type, 0, 0, 0});
    chunk("IHDR", ihdr);
    for (const auto & c : pre) chunk(c.first, c.second);
    chunk("IDAT", z);
    chunk("IEND", {});
    return b;
}

// a PNG of colour type `type` (8 bits a sample) from its samples, rows from the top; pre: the PLTE and tRNS chunks
std::vector<unsigned char> png_of(int w, int h, int type, const std::vector<unsigned char> & px, const Chunks & pre = {}) {
    const size_t row = px.size() / h;
    std::vector<unsigned char> raw, z = {0x78, 0x01};
    for (int y = 0; y < h; y++) {
        raw.push_back(0);
        raw.insert(raw.end(), px.begin() + (long) (y * row), px.begin() + (long) ((y + 1) * row));
    }
    for (size_t i = 0; i < raw.size(); i += 65535) { // (stored blocks)
        const size_t n = std::min<size_t>(65535, raw.size() - i);
        z.insert(z.end(), {(unsigned char) (i + n == raw.size()), (unsigned char) n, (unsigned char) (n >> 8), (unsigned char) ~n,
                           (unsigned char) (~n >> 8)});
        z.insert(z.end(), raw.begin() + (long) i, raw.begin() + (long) (i + n));
    }
    return png_file(w, h, type, pre, z);
}

// an RGB8 PNG of w x h pixels; zeros > 0: its zlib stream inflates to that many zero bytes (one fixed-Huffman block:
// a literal 0, then copies of 258 bytes at distance 1), whatever the header's size
std::vector<unsigned char> png(int w, int h, size_t zeros = 0) {
    if (!zeros) return png_of(w, h, 2, pixels(w, h, 3));
    std::vector<unsigned char> z = {0x78, 0x01};
    Bits d;
    d.put(1, 1);
    d.put(1, 2);
    d.huff(0x30, 8);
    for (size_t k = 1; k < zeros; k += 258) d.huff(0xC5, 8), d.huff(0, 5);
    d.huff(0, 7);
    const std::vector<unsigned char> s = d.done();
    z.insert(z.end(), s.begin(), s.end());
    return png_file(w, h, 2, {}, z);
}

uint64_t fnv(const float * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const auto * b = reinterpret_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n * sizeof(float); i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// encodes and frees im; its rows (empty on an error)
std::vector<float> rows_of(mkv_ctx * c, mkv_image * im) {
    std::vector<float> r;
    if (im && mkv_image_encode(c, im) == 0) {
        const int n = mkv_image_grid(im, nullptr, nullptr);
        r.assign(mkv_image_rows(im), mkv_image_rows(im) + (size_t) n * mkv_n_embd(c));
    }
    mkv_image_free(im);
    return r;
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

bool refused(mkv_image * im, const char * part) {
    const bool r = im == nullptr && strstr(mkv_last_error(), part) != nullptr;
    if (!r) printf("     (got %s: %s)\n", im ? "an image" : "NULL", mkv_last_error());
    mkv_image_free(im);
    return r;
}

} // namespace

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp";
#ifdef __linux__
    const std::string tower = dir + "/mkv_test_tower." + std::to_string((long) getpid()) + ".gguf";
#else
    const std::string tower = dir + "/mkv_test_tower.gguf";
#endif
    if (!write_tower(tower)) {
        fprintf(stderr, "cannot write %s\n", tower.c_str());
        return 2;
    }
    mkv_params p = mkv_params_default();
    p.backend = MKV_BACKEND_CPU;
    p.n_threads = 3;
    mkv_ctx * c = mkv_new(tower.c_str(), "", p);
    if (!c) {
        fprintf(stderr, "mkv_new: %s\n", mkv_last_error());
        remove(tower.c_str());
        return 2;
    }
    check(mkv_n_embd(c) == 32 && mkv_n_threads(c) == 3, "the tower loads on the cpu backend (rows of 32, 3 threads)");
    for (const char * odd : {"deepstack", "audio"}) { // (towers the cpu backend does not implement are refused)
        const std::string t2 = tower + "." + odd;
        mkv_ctx * c2 = write_tower(t2, odd) ? mkv_new(t2.c_str(), "", p) : nullptr;
        check(!c2 && strstr(mkv_last_error(), odd), std::string("a tower with ") + odd + " is refused (" + mkv_last_error() + ")");
        mkv_free(c2);
        remove(t2.c_str());
    }
    { // (a feed-forward width no tower has: the encoder's scratch grows with it)
        const std::string t2 = tower + ".wide";
        mkv_ctx * c2 = write_tower(t2, "wide") ? mkv_new(t2.c_str(), "", p) : nullptr;
        check(!c2 && strstr(mkv_last_error(), "bad vision hyperparameters"), std::string("a tower of FF 16385 is refused (") + mkv_last_error() + ")");
        mkv_free(c2);
        remove(t2.c_str());
    }
    { // (a header declaring tensors the file does not hold: refused before they are allocated)
        const std::string t2 = tower + ".huge";
        mkv_ctx * c2 = write_tower(t2, "huge") ? mkv_new(t2.c_str(), "", p) : nullptr;
        check(!c2 && strstr(mkv_last_error(), "past the end of the file"),
              std::string("an mmproj declaring 512 MiB it does not hold is refused (") + mkv_last_error() + ")");
        mkv_free(c2);
        remove(t2.c_str());
    }

    // refused from the header alone (no pixel data in these files): over 200:1, either side
    for (auto wh : {std::pair<int, int>{1, 201}, {201, 1}, {3, 601}, {1, 100000}, {100000, 7}}) {
        const std::vector<unsigned char> b = bmp(wh.first, wh.second, {});
        check(refused(mkv_image_load(c, b.data(), b.size()), "aspect ratio"), "image " + size_str(wh.first, wh.second) + " refused (aspect ratio)");
    }
    {
        const std::vector<unsigned char> b = bmp(20000, 20000, {});
        check(refused(mkv_image_load(c, b.data(), b.size()), "MK_IMAGE_MAX_PIXELS"), "image 20000 x 20000 refused (MK_IMAGE_MAX_PIXELS)");
    }
    // the decoder's limits: files whose decode costs more than their size allows are refused, before or while they
    // decode (each in milliseconds); valid files beside them decode
    {
        std::vector<unsigned char> b = jpeg_scans(8192, 8192, 3, 41);
        check(refused(mkv_image_load(c, b.data(), b.size()), "more than 40 scans"), "JPEG 8192 x 8192 of 41 empty scans refused");
        b = jpeg_scans(256, 256, 3, 40);
        check(rows_of(c, mkv_image_load(c, b.data(), b.size())).size() == 64 * 32, "JPEG 256 x 256 of 40 scans decoded");
        b = jpeg_scans(8192, 8192, 3, 2, true);
        check(refused(mkv_image_load(c, b.data(), b.size()), "same coefficients twice"), "JPEG 8192 x 8192 coded twice refused");
        // a progressive JPEG has its pixels at its end marker only: without it (the last two bytes gone, or junk in their
        // place) it is refused, with junk after it decoded. A baseline one is decoded without it too, to the same rows
        const std::vector<unsigned char> whole = jpeg_scans(256, 256, 3, 2), junk = {'j', 'u', 'n', 'k'};
        b.assign(whole.begin(), whole.end() - 2);
        check(refused(mkv_image_load(c, b.data(), b.size()), "cut off"), "progressive JPEG without its last two bytes refused");
        b.insert(b.end(), junk.begin(), junk.end());
        check(refused(mkv_image_load(c, b.data(), b.size()), "cut off"), "progressive JPEG with junk for an end marker refused");
        b = whole;
        b.insert(b.end(), junk.begin(), junk.end());
        check(rows_of(c, mkv_image_load(c, b.data(), b.size())).size() == 64 * 32, "progressive JPEG with junk after its end marker decoded");
        b = jpeg_scans(256, 256, 3, 1, true);
        b[72] = 0xC0; // (its frame header, behind SOI and the quantization table: SOF2 -> SOF0)
        const std::vector<float> rows = rows_of(c, mkv_image_load(c, b.data(), b.size()));
        b.resize(b.size() - 2);
        check(rows.size() == 64 * 32 && rows == rows_of(c, mkv_image_load(c, b.data(), b.size())), "baseline JPEG without its last two bytes decoded");
        b = jpeg_index_255();
        mkv_image * im = mkv_image_load(c, b.data(), b.size());
        check(im || *mkv_last_error(), "JPEG of " + std::to_string(b.size()) + " bytes with a code of index 255: decoded or refused");
        mkv_image_free(im);
        b = gif(16, 16, true, 11000);
        check(refused(mkv_image_load(c, b.data(), b.size()), "LZW data"), "GIF 16 x 16 whose LZW codes expand to ~25M pixels refused (" +
                                                                          std::to_string(b.size()) + " bytes)");
        b = gif(37, 23, false);
        check(rows_of(c, mkv_image_load(c, b.data(), b.size())).size() > 0, "GIF 37 x 23 decoded");
        b = png(1, 1, 24u << 20);
        check(refused(mkv_image_load(c, b.data(), b.size()), "expands past"),
              "PNG 1 x 1 inflating to 24 MiB refused (" + std::to_string(b.size()) + " bytes)");
        b = png(37, 23);
        check(rows_of(c, mkv_image_load(c, b.data(), b.size())).size() > 0, "PNG 37 x 23 decoded");
    }
    { // a BMP stored top-down (a negative height, rows from the top) decodes to the pixels of the same image bottom-up
        const int w = 40, h = 24;
        const std::vector<unsigned char> px = pixels(w, h, 5), up = bmp(w, h, px);
        std::vector<unsigned char> down = up;
        const size_t row = (size_t) w * 3;
        for (int y = 0; y < h; y++) std::copy_n(up.begin() + 54 + (h - 1 - y) * row, row, down.begin() + 54 + y * row);
        for (int i = 0; i < 4; i++) down[22 + i] = (unsigned char) ((uint32_t) -h >> (8 * i));
        const std::vector<float> a = rows_of(c, mkv_image_load(c, up.data(), up.size()));
        check(!a.empty() && a == rows_of(c, mkv_image_load(c, down.data(), down.size())), "BMP 40 x 24 stored top-down: the rows of the bottom-up one");
    }
    { // transparent areas: the rows of the same picture on white (each pixel blended by its alpha, rounded to nearest)
        const int w = 96, h = 64;
        const size_t n = (size_t) w * h;
        const std::vector<unsigned char> px = pixels(w, h, 9);
        const unsigned char alphas[] = {0, 1, 100, 128, 254, 255};
        // (rgb with the alpha of every pixel, over the background bg)
        auto over = [&](const std::vector<unsigned char> & rgb, const std::vector<unsigned char> & a, int bg) {
            std::vector<unsigned char> o(3 * n);
            for (size_t i = 0; i < 3 * n; i++) o[i] = (unsigned char) ((rgb[i] * a[i / 3] + bg * (255 - a[i / 3]) + 127) / 255);
            return o;
        };
        auto load = [&](mkv_ctx * k, const std::vector<unsigned char> & f) { return rows_of(k, mkv_image_load(k, f.data(), f.size())); };
        auto on = [&](const std::vector<unsigned char> & rgb) { return load(c, bmp(w, h, rgb)); };
        std::vector<unsigned char> a(n), a01(n), rgba, dark = px, light = px, grey, greys, idx(n), pal, trns, keyed = px, ka(n);
        for (size_t i = 0; i < n; i++) a[i] = alphas[(i / w / 11 + i % w / 7) % 6], a01[i] = i % 5 ? 255 : 0;
        for (unsigned char & v : dark) v = (unsigned char) (v / 3);
        for (unsigned char & v : light) v = (unsigned char) (225 + v / 9);
        auto with = [&](const std::vector<unsigned char> & rgb) {
            std::vector<unsigned char> o;
            for (size_t i = 0; i < n; i++) o.insert(o.end(), {rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], a[i]});
            return o;
        };
        check(load(c, png_of(w, h, 6, with(dark))) == on(over(dark, a, 255)), "RGBA PNG, dark ink: its rows on white");
        check(load(c, png_of(w, h, 6, with(light))) == on(over(light, a, 0)), "RGBA PNG, nearly white ink: its rows on black");
        for (size_t i = 0; i < n; i++) grey.insert(grey.end(), {dark[3 * i], a[i]}), greys.insert(greys.end(), 3, dark[3 * i]);
        check(load(c, png_of(w, h, 4, grey)) == on(over(greys, a, 255)), "grey PNG with alpha: its rows on white");
        // (a palette of 4 with alphas 0, 90, 255 and none given; a colour that means transparent)
        const std::vector<unsigned char> colours = {10, 20, 30, 200, 0, 0, 0, 90, 0, 5, 5, 120}, pa = {0, 90, 255};
        std::vector<unsigned char> prgb(3 * n), palpha(n);
        for (size_t i = 0; i < n; i++) {
            idx[i] = (unsigned char) (px[3 * i] % 4);
            for (int k = 0; k < 3; k++) prgb[3 * i + k] = colours[idx[i] * 3 + k];
            palpha[i] = idx[i] < 3 ? pa[idx[i]] : 255;
            if (i % 7 == 0) keyed[3 * i] = 0, keyed[3 * i + 1] = 1, keyed[3 * i + 2] = 2;
            ka[i] = keyed[3 * i] == 0 && keyed[3 * i + 1] == 1 && keyed[3 * i + 2] == 2 ? 0 : 255;
        }
        check(load(c, png_of(w, h, 3, idx, {{"PLTE", colours}, {"tRNS", pa}})) == on(over(prgb, palpha, 255)), "palette PNG with tRNS: its rows on white");
        check(load(c, png_of(w, h, 2, keyed, {{"tRNS", {0, 0, 0, 1, 0, 2}}})) == on(over(keyed, ka, 255)), "RGB PNG with a transparent colour: its rows on white");
        // (nothing visible: white; opaque: the file's own values, whatever its brightness)
        std::vector<unsigned char> none = with(dark), full = with(light);
        for (size_t i = 0; i < n; i++) none[4 * i + 3] = 0, full[4 * i + 3] = 255;
        check(load(c, png_of(w, h, 6, none)) == on(std::vector<unsigned char>(3 * n, 255)), "a PNG with nothing visible: white");
        check(load(c, png_of(w, h, 6, full)) == on(light), "an opaque RGBA PNG: the rows of its RGB");
        // (a GIF: colour 1 of its 4 marked transparent by a graphic control extension)
        std::vector<unsigned char> g = gif(w, h, false);
        const std::vector<float> plain = load(c, g);
        std::vector<unsigned char> grgb(3 * n), galpha(n);
        for (size_t i = 0; i < n; i++) {
            const int k = (int) ((i % w + i / w) % 4);
            for (int m = 0; m < 3; m++) grgb[3 * i + m] = g[13 + 3 * k + m];
            galpha[i] = k == 1 ? 0 : 255;
        }
        check(!plain.empty() && plain == on(grgb), "an opaque GIF: the rows of its colours");
        const unsigned char gce[] = {0x21, 0xF9, 4, 1, 0, 0, 1, 0};
        g.insert(g.begin() + 25, gce, gce + sizeof gce);
        check(load(c, g) == on(over(grgb, galpha, 255)), "a GIF with a transparent colour: its rows on white");
        // MK_IMAGE_ALPHA=drop: the colours under the transparent areas
        set_env("MK_IMAGE_ALPHA", "drop ");           // (with the blank a Windows `set` keeps)
        set_env("MK_IMAGE_MAX_PIXELS", " 100000000 "); // (the server strips it, so this library must take it)
        mkv_ctx * cd = mkv_new(tower.c_str(), "", p);
        check(cd && load(cd, png_of(w, h, 6, with(dark))) == on(dark), "MK_IMAGE_ALPHA=drop: the rows without the alpha channel (settings with blanks around them)");
        set_env("MK_IMAGE_MAX_PIXELS", "");
        mkv_free(cd);
        set_env("MK_IMAGE_ALPHA", "blue");
        cd = mkv_new(tower.c_str(), "", p);
        check(!cd && strstr(mkv_last_error(), "MK_IMAGE_ALPHA: expected white or drop"), "MK_IMAGE_ALPHA=blue refused");
        mkv_free(cd);
        set_env("MK_IMAGE_ALPHA", "");
        // damaged files: 6,000 of the ones above cut short or with bytes changed (no CRC stops stb_image): each is decoded
        // or refused with a message
        const std::vector<unsigned char> seeds[] = {png_of(w, h, 6, with(dark)), png_of(w, h, 4, grey), g,
                                                    png_of(w, h, 3, idx, {{"PLTE", colours}, {"tRNS", pa}})};
        uint32_t r = 77;
        auto rnd = [&](size_t k) { return (size_t) ((r = r * 1664525u + 1013904223u) >> 8) % k; };
        int decoded = 0, silent = 0;
        for (int i = 0; i < 6000; i++) {
            std::vector<unsigned char> f = seeds[i % 4];
            if (i % 3 == 0) f.resize(1 + rnd(f.size()));
            for (size_t k = i % 3 == 0 ? 0 : 1 + rnd(4); k > 0; k--) f[i % 2 ? rnd(f.size()) : rnd(std::min<size_t>(f.size(), 120))] = (unsigned char) rnd(256);
            mkv_image * im = mkv_image_load(c, f.data(), f.size());
            decoded += im != nullptr;
            silent += im == nullptr && !*mkv_last_error();
            mkv_image_free(im);
        }
        check(decoded > 500 && decoded < 5500 && silent == 0, "6000 damaged PNG and GIF files with transparent areas: " + std::to_string(decoded) + " decoded, the others refused");
    }
    // at the limit: decoded and encoded
    for (auto wh : {std::pair<int, int>{1, 200}, {200, 1}, {3, 600}, {600, 3}}) {
        const std::vector<unsigned char> px = pixels(wh.first, wh.second, 7), b = bmp(wh.first, wh.second, px);
        mkv_image * im = mkv_image_load(c, b.data(), b.size());
        const int n = mkv_image_grid(im, nullptr, nullptr);
        const std::vector<float> r = rows_of(c, im);
        check(n > 0 && r.size() == (size_t) n * 32, "image " + size_str(wh.first, wh.second) + " accepted, " + std::to_string(n) + " tokens");
    }
    // video frames: the same limits
    {
        const std::vector<unsigned char> a = pixels(2, 401, 1), b = pixels(2, 401, 2);
        check(refused(mkv_frames_load(c, a.data(), b.data(), 2, 401, 0), "aspect ratio"), "frame pair 2 x 401 refused (aspect ratio)");
        check(refused(mkv_frames_load(c, a.data(), nullptr, 401, 2, 0), "aspect ratio"), "frame 401 x 2 refused (aspect ratio)");
        const std::vector<unsigned char> a2 = pixels(2, 400, 1), b2 = pixels(2, 400, 2);
        const std::vector<float> r = rows_of(c, mkv_frames_load(c, a2.data(), b2.data(), 2, 400, 0));
        check(!r.empty(), "frame pair 2 x 400 accepted");
    }

    // a lone video frame is encoded as the still image of its pixels; rows do not depend on the thread count
    p.n_threads = 1;
    p.max_tokens = 256;
    mkv_ctx * c1 = mkv_new(tower.c_str(), "", p);
    p.n_threads = 7;
    mkv_ctx * c7 = mkv_new(tower.c_str(), "", p);
    check(c1 && c7, "contexts of 1 and 7 threads with max_tokens 256");
    const std::pair<int, int> sizes[] = {{64, 64}, {333, 277}, {50, 40}, {1000, 37}, {1500, 1100}, {37, 1000}};
    uint32_t seed = 100;
    for (auto wh : sizes) {
        const int w = wh.first, h = wh.second;
        const std::vector<unsigned char> px = pixels(w, h, seed++), b = bmp(w, h, px);
        int gx = 0, gy = 0;
        mkv_image * im = mkv_image_load(c, b.data(), b.size());
        mkv_image_grid(im, &gx, &gy);
        const std::vector<float> still = rows_of(c, im), frame = rows_of(c, mkv_frames_load(c, px.data(), nullptr, w, h, 0));
        check(!still.empty() && still == frame, "image " + size_str(w, h) + " (" + size_str(gx, gy) + " tokens): a lone frame's rows equal the still image's");
        printf("     rows %s: %016llx\n", size_str(w, h).c_str(), (unsigned long long) fnv(still.data(), still.size()));
        if (c1 && c7) {
            const std::vector<float> r1 = rows_of(c1, mkv_image_load(c1, b.data(), b.size()));
            const std::vector<float> r7 = rows_of(c7, mkv_image_load(c7, b.data(), b.size()));
            check(!r1.empty() && r1 == r7, "image " + size_str(w, h) + " at max_tokens 256: the same rows with 1 and 7 threads");
            printf("     rows %s at 256: %016llx\n", size_str(w, h).c_str(), (unsigned long long) fnv(r1.data(), r1.size()));
        }
    }
    {
        const std::vector<unsigned char> a = pixels(333, 277, 1), b = pixels(333, 277, 2);
        const std::vector<float> r = rows_of(c, mkv_frames_load(c, a.data(), b.data(), 333, 277, 0));
        check(!r.empty(), "frame pair 333 x 277 encoded");
        printf("     rows pair 333 x 277: %016llx\n", (unsigned long long) fnv(r.data(), r.size()));
    }
    mkv_free(c1);
    mkv_free(c7);

#ifdef __linux__
    // the default thread count: every CPU the process may run on but two (8 or more; else all but one); e.g. under
    // taskset -c 0-5: 5
    {
        cpu_set_t cs;
        if (sched_getaffinity(0, sizeof cs, &cs) == 0) {
            const int k = CPU_COUNT(&cs), want = k >= 8 ? k - 2 : std::max(1, k - 1);
            p.n_threads = 0;
            p.max_tokens = 0;
            mkv_ctx * c0 = mkv_new(tower.c_str(), "", p);
            check(c0 && mkv_n_threads(c0) == want, "default threads " + std::to_string(c0 ? mkv_n_threads(c0) : -1) + " for " +
                                                         std::to_string(k) + " allowed CPUs (want " + std::to_string(want) + ")");
            mkv_free(c0);
        }
    }
#endif
    mkv_free(c);
    remove(tower.c_str());
    printf("%s: %d failed\n", g_fails ? "FAIL" : "PASS", g_fails);
    return g_fails ? 1 : 0;
}
