// CPU vision encoder (see mk_vision.h). Two backends:
// - cpu (vit_cpu.cpp, x86-64 with AVX2 + FMA): libmtmd's Qwen-VL preprocessing bit for bit (llama.cpp v1.0.0's, as
//   Hugging Face's processor), then the tower in fp32 with hand-written kernels; faster than libmtmd's and ~1000x closer
//   to an fp64 forward of the checkpoint
// - mtmd: libmtmd's own encoder (any CPU llama.cpp builds for)
#include "mk_vision.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include "decode_limits.h"
#ifndef MKV_NO_VIT
#include "vit_cpu.h"
#endif
#ifdef _WIN32
#include "win32.h"
#endif
#ifdef __linux__
#include <sched.h>
#endif

// image decoding for both backends: llama.cpp's vendored stb_image (llama-server's decode: stbi_load_from_memory, 3
// channels) with PNG, JPEG, GIF and BMP only; its TGA / HDR / PIC loaders have unfixed bugs (GHSL-2023-147 / -149).
// GIF: the first frame only (stbi_load_from_memory: no previous frames to dispose of; animated GIFs are videos, which
// ffmpeg decodes), never stbi_load_gif_from_memory, the multi-frame path of CVE-2026-5185 (stb_image 2.30, still the
// vendored version in llama.cpp v1.0.0). stb's own limit of a side (2^24 pixels) applies; at the default pixel cap the
// header checks (the cap, an aspect ratio of at most 200) refuse any side over ~141,000 pixels before it. Its
// allocations go through decode_limits' (the memory budget of a decode). Its asserts are off: a crafted JPEG fails one
// (a Huffman code of index 255, which the fast table reads as "not here"), and abort() would end the server.
// Transparent areas are not llama-server's (it drops the alpha channel): on_background
#define MKV_MAX_PIXELS_DEFAULT 100000000
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_MALLOC(sz) decode_limits::alloc(sz)
#define STBI_REALLOC(p, newsz) decode_limits::grow(p, newsz)
#define STBI_FREE(p) decode_limits::release(p)
#define STBI_ASSERT(x) ((void) 0)
#include "stb/stb_image.h"

namespace {
thread_local std::string g_err;

bool g_verbose = false;
void log_filtered(ggml_log_level level, const char * text, void *) {
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// an environment value without the blanks around it (a Windows `set X=1 ` keeps the blank), empty when unset (NULL)
std::string env_word(const char * v) {
    const std::string s = v ? v : "";
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// MK_IMAGE_MAX_PIXELS: the largest image (width x height) mkv_image_load decodes. Larger ones are refused from the
// file's header, before any pixel is decoded: a PNG of a few hundred KB can declare 20000 x 20000 pixels, whose
// decode allocates ~2.4 GB. 100 megapixels covers phone cameras; the encoder resizes to at most 4096 tokens (~4 MP).
long long max_pixels_env() {
    const std::string s = env_word(getenv("MK_IMAGE_MAX_PIXELS"));
    if (s.empty()) return MKV_MAX_PIXELS_DEFAULT;
    char * end = nullptr;
    const long long v = strtoll(s.c_str(), &end, 10);
    if (*end || v <= 0) throw std::runtime_error("MK_IMAGE_MAX_PIXELS: expected a positive number, not " + s);
    return v;
}

// the encoder's default thread count: every logical CPU but two (8 or more; else all but one); on Linux of the CPUs the
// process may run on (its affinity mask: taskset, a container's cpuset). The cpu backend's workers are pinned and meet
// at a barrier after every step, so a single other busy thread on one of their CPUs (e.g. the server's keep-warm load)
// about doubles the encode time, while an idle machine encodes as fast with two CPUs fewer. The rows do not depend on
// the thread count.
int default_threads() {
    int hw = (int) std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
    cpu_set_t cs;
    if (sched_getaffinity(0, sizeof cs, &cs) == 0 && CPU_COUNT(&cs) > 0) hw = CPU_COUNT(&cs);
#endif
    return hw >= 8 ? hw - 2 : std::max(1, hw - 1);
}

// the image tokens of libmtmd's smart resize of a w x h image (mtmd-image.cpp calc_size_preserved_ratio as it runs for
// Qwen-VL: float arithmetic as there, rounding half to even; 32 x 32 pixels per token). Past an aspect ratio of its
// max tokens its clamp of the short side to 32 gives more (1,000,000 x 1 -> 64,000 tokens of 4096, hours of encoding),
// so the mtmd backend refuses those images and frames; the cpu backend cuts them to fit (Vit::target_size).
long long mtmd_resize_tokens(int width, int height, long long min_pixels, long long max_pixels) {
    const int f = 32;
    auto round_by = [f](float x) { return static_cast<int>(std::nearbyint(x / static_cast<float>(f))) * f; };
    auto ceil_by = [f](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
    auto floor_by = [f](float x) { return static_cast<int>(std::floor(x / static_cast<float>(f))) * f; };
    int h_bar = std::max(f, round_by((float) height));
    int w_bar = std::max(f, round_by((float) width));
    if ((long long) h_bar * w_bar > max_pixels) {
        const auto beta = std::sqrt(static_cast<float>((long long) height * width) / max_pixels);
        h_bar = std::max(f, floor_by(height / beta));
        w_bar = std::max(f, floor_by(width / beta));
    } else if ((long long) h_bar * w_bar < min_pixels) {
        const auto beta = std::sqrt(static_cast<float>(min_pixels) / ((long long) height * width));
        h_bar = ceil_by(height * beta);
        w_bar = ceil_by(width * beta);
    }
    return (long long) (h_bar / f) * (w_bar / f);
}

// both backends' check of an image or frame size, from the size alone (an empty string: fine): Hugging Face's Qwen-VL
// smart_resize refuses an absolute aspect ratio over 200 (image_processing_qwen2_vl.py, the video processor too); it
// runs before any pixel is decoded or resized, as the resize's memory grows with the long side, not with the pixel
// count (a 1 x 100,000,000 PNG of ~400 KB: ~14 GB in the cpu backend's bicubic passes)
std::string aspect_error(const char * what, int w, int h) {
    const int lo = std::min(w, h), hi = std::max(w, h);
    if ((long long) hi <= 200LL * lo) return "";
    char ratio[32];
    snprintf(ratio, sizeof ratio, "%.10g", (double) hi / lo);
    return std::string(what) + " of " + std::to_string(w) + " x " + std::to_string(h) + " pixels: aspect ratio " + ratio +
           ", over the limit of 200 (as Hugging Face's Qwen-VL processor)";
}

// both backends' check of an image file against the decoder's limits of work (decode_limits.h), before it decodes (an
// empty string: fine): a JPEG of more than MAX_JPEG_SCANS scans, a GIF whose first frame's data expands to more pixels
// than its size allows. And a progressive JPEG that is cut off, which stb_image decodes to a flat picture without an error
std::string decode_limit_error(const unsigned char * data, size_t len) {
    if (data[0] == 0xFF) { // (a JPEG: no other format read here starts with it)
        const long long most = decode_limits::MAX_JPEG_SCANS;
        bool twice = false, cut = false;
        if (decode_limits::jpeg_scans(data, len, most, &twice, &cut) > most)
            return "JPEG image of more than " + std::to_string(most) + " scans: over the decoder's limit of " + std::to_string(most) +
                   " (encoders write at most about 20; each scan decodes the whole image again)";
        if (twice) return "JPEG image whose scans code the same coefficients twice (corrupt or hostile data)";
        if (cut) return "JPEG image that is cut off: it is progressive and ends before its end marker (an incomplete download or upload?)";
    } else if (len >= 4 && memcmp(data, "GIF8", 4) == 0) {
        long long px = 0;
        const long long steps = decode_limits::gif_lzw_steps(data, len, &px), most = decode_limits::gif_steps_limit(px);
        if (steps > most)
            return "GIF image whose first frame of " + std::to_string(px) + " pixels expands to more than " + std::to_string(most) +
                   " (its LZW data is corrupt or hostile: a valid frame's expands to its pixels)";
    }
    return "";
}

// MK_IMAGE_ALPHA: what shows through the transparent areas of a PNG or GIF: white (default, on_background), or drop: the
// colour the file has under them, mostly black (llama-server's pixels)
bool alpha_env() {
    const std::string s = env_word(getenv("MK_IMAGE_ALPHA"));
    if (s.empty() || s == "white") return true;
    if (s == "drop") return false;
    throw std::runtime_error("MK_IMAGE_ALPHA: expected white or drop, not " + s);
}

// n RGBA pixels -> RGB in place, over white, as Qwen's own preprocessing (qwen_vl_utils' to_rgb, Pillow's paste: the same
// rounding), Hugging Face's and vLLM's have it: a dark drawing on a clear background stays a drawing. Over black when what
// is visible is itself nearly white (a mean brightness over 215 of 255, by alpha), as a white icon would vanish
void on_background(unsigned char * px, size_t n) {
    uint64_t alpha = 0, light = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char * p = px + 4 * i;
        alpha += p[3];
        light += (uint64_t) p[3] * (299u * p[0] + 587u * p[1] + 114u * p[2]);
    }
    const unsigned bg = light > alpha * 215000 ? 0 : 255;
    for (size_t i = 0; i < n; i++) {
        const unsigned a = px[4 * i + 3];
        for (size_t c = 0; c < 3; c++) px[3 * i + c] = (unsigned char) ((px[4 * i + c] * a + bg * (255 - a) + 127) / 255);
    }
}

// stb_image's decode of a file whose header passed the checks (w x h pixels, comp channels) to RGB, within the memory a
// valid image of that size needs (decode_limits::budget_bytes); NULL when it fails, with g_err set if over that budget.
// alpha: transparent areas go on a background (every GIF has comp 4; an opaque pixel keeps its value). Not a BMP's: what
// writes its fourth byte often leaves it undefined
unsigned char * decode_rgb(const unsigned char * data, size_t len, int w, int h, int comp, bool alpha, int & nx, int & ny) {
    decode_limits::Budget budget(decode_limits::budget_bytes((long long) w * h, len));
    const bool blend = alpha && (comp == 2 || comp == 4) && data[0] != 'B';
    int nc = 0;
    unsigned char * rgb = stbi_load_from_memory(data, (int) len, &nx, &ny, &nc, blend ? 4 : 3);
    if (rgb && blend) on_background(rgb, (size_t) nx * ny);
    if (!rgb && budget.hit)
        g_err = "cannot decode the image: its data expands past the " + std::to_string(budget.most >> 20) + " MiB that an image of " +
                std::to_string(w) + " x " + std::to_string(h) + " pixels needs at most (corrupt or hostile data)";
    return rgb;
}

// the mtmd backend's check of an image or frame size (an empty string: fine)
std::string mtmd_size_error(const char * what, int w, int h, long long min_pixels, long long max_pixels) {
    const long long n = mtmd_resize_tokens(w, h, min_pixels, max_pixels), max_tokens = max_pixels / (32 * 32);
    if (n <= max_tokens) return "";
    return std::string(what) + " of " + std::to_string(w) + " x " + std::to_string(h) + " pixels: its aspect ratio gives " +
           std::to_string(n) + " image tokens with the mtmd vision backend, over the limit of " + std::to_string(max_tokens) +
           " (the cpu backend cuts such images to fit)";
}

bool cpu_has_avx2_fma() {
#if defined(_WIN32) && defined(_M_X64)
    return mkv_win::avx2_fma();
#elif defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

// only the Qwen3.x projector reaches libmtmd (others trust file sizes: llama.cpp #27166), read as libmtmd reads it;
// returns libmtmd's row width for it (n_mmproj_embd: mm.2.bias times 1 + deepstack layers, which are refused) and
// sets the mmproj's clip.vision.image_min_pixels / image_max_pixels in min_px / max_px (left alone when absent)
int check_mtmd_projector(const char * mmproj, long long & min_px, long long & max_px) {
    ggml_context * meta = nullptr;
    gguf_init_params gp = {true, &meta};
    std::unique_ptr<gguf_context, void (*)(gguf_context *)> g(gguf_init_from_file(mmproj, gp), gguf_free);
    std::unique_ptr<ggml_context, void (*)(ggml_context *)> m(meta, ggml_free);
    if (!g || !m) throw std::runtime_error(std::string("cannot read the mmproj's metadata: ") + mmproj);
    auto find = [&](const char * k, gguf_type t) {
        const int64_t i = gguf_find_key(g.get(), k);
        if (i >= 0 && gguf_get_kv_type(g.get(), i) != t) throw std::runtime_error(std::string("mmproj: ") + k + " has an unexpected type");
        return i;
    };
    const int64_t hv = find("clip.has_vision_encoder", GGUF_TYPE_BOOL), ha = find("clip.has_audio_encoder", GGUF_TYPE_BOOL);
    if (hv < 0 || !gguf_get_val_bool(g.get(), hv)) throw std::runtime_error("the mmproj has no vision encoder");
    if (ha >= 0 && gguf_get_val_bool(g.get(), ha)) throw std::runtime_error("the mmproj has an audio encoder (only a vision-only qwen3vl_merger mmproj is supported)");
    std::string type;
    for (const char * k : {"clip.projector_type", "clip.vision.projector_type"}) {
        const int64_t i = find(k, GGUF_TYPE_STRING);
        if (i >= 0) type = gguf_get_val_str(g.get(), i);
        if (!type.empty()) break;
    }
    if (type != "qwen3vl_merger") throw std::runtime_error("mmproj projector \"" + type + "\": only qwen3vl_merger (Qwen3.x vision) is supported");
    for (ggml_tensor * t = ggml_get_first_tensor(m.get()); t; t = ggml_get_next_tensor(m.get(), t))
        if (strncmp(ggml_get_name(t), "v.deepstack.", 12) == 0) throw std::runtime_error("the mmproj has deepstack layers (not supported)");
    // the vision tower's shape as the cpu backend requires it: clip.cpp fills its M-RoPE positions from these unchecked
    // (a merge size of 0 never ends its loop; 1 wrote past the buffer before llama.cpp cf24317be)
    const int64_t ms = find("clip.vision.spatial_merge_size", GGUF_TYPE_UINT32), ps = find("clip.vision.patch_size", GGUF_TYPE_UINT32);
    if ((ms >= 0 && gguf_get_val_u32(g.get(), ms) != 2) || ps < 0 || gguf_get_val_u32(g.get(), ps) != 16)
        throw std::runtime_error("mmproj: expected clip.vision.patch_size 16 and spatial_merge_size 2 (Qwen3.x vision)");
    const ggml_tensor * b = ggml_get_tensor(m.get(), "mm.2.bias");
    const int64_t pd = find("clip.vision.projection_dim", GGUF_TYPE_UINT32);
    if (!b || ggml_n_dims(b) != 1 || b->ne[0] < 1 || b->ne[0] > (1 << 16) || pd < 0 || b->ne[0] != (int64_t) gguf_get_val_u32(g.get(), pd))
        throw std::runtime_error("mmproj: mm.2.bias does not match clip.vision.projection_dim");
    for (const char * k : {"clip.vision.image_min_pixels", "clip.vision.image_max_pixels"}) {
        const int64_t i = find(k, GGUF_TYPE_UINT32);
        if (i < 0) continue;
        const long long v = gguf_get_val_u32(g.get(), i);
        const bool is_min = strstr(k, "_min_") != nullptr;
        if (v <= 0 || v > INT32_MAX || (!is_min && v < 32 * 32)) throw std::runtime_error(std::string("mmproj: bad ") + k);
        (is_min ? min_px : max_px) = v;
    }
    return (int) b->ne[0];
}
} // namespace

struct mkv_ctx {
    int backend = 0; // MKV_BACKEND_CPU or MKV_BACKEND_MTMD
    long long max_pixels = 0; // MK_IMAGE_MAX_PIXELS
    bool alpha = true;        // MK_IMAGE_ALPHA
    long long min_px = 8 * 1024, max_px = 4096 * 1024; // mtmd: the resize's limits in pixels (mtmd_size_error)
    int n_embd = 0;
    int n_threads = 0;
    // mtmd
    llama_model * vocab = nullptr; // the text model, vocabulary only (mtmd reads its special tokens and RoPE type)
    mtmd_context * mt = nullptr;
#ifndef MKV_NO_VIT
    std::unique_ptr<mkv::Vit> vit;
#endif
};

struct mkv_image {
    int nx = 0, ny = 0, n = 0;
    mtmd_input_chunk * chunk = nullptr; // mtmd: the image chunk of mtmd_tokenize (owned copy)
    std::vector<uint8_t> f0, f1;        // cpu: the resized image or frame(s), u8 HWC (normalized at encode: 1/4 the memory)
    int tw = 0, th = 0;
    std::vector<float> rows;
    double encode_ms = 0;
};

extern "C" {

struct mkv_params mkv_params_default(void) {
    mkv_params p;
    p.n_threads = 0;
    p.min_tokens = 0;
    p.max_tokens = 0;
    p.flash_attn = -1;
    p.verbose = 0;
    p.backend = MKV_BACKEND_AUTO;
    return p;
}

const char * mkv_last_error(void) { return g_err.c_str(); }

// (the C API's functions that do work end in a function-try-block: an exception that none of their own handlers takes,
// e.g. a bad_alloc outside them or one not from std::exception, is their error instead of crossing into C / ctypes)
mkv_ctx * mkv_new(const char * mmproj, const char * text_model, struct mkv_params params) try {
    g_err.clear();
    auto * c = new mkv_ctx;
    try {
        c->max_pixels = max_pixels_env();
        c->alpha = alpha_env();
        g_verbose = params.verbose != 0;
        const int threads = params.n_threads > 0 ? params.n_threads : default_threads();
        std::string why_not_cpu;
#ifndef MKV_NO_VIT
        if (params.backend != MKV_BACKEND_MTMD) {
            if (!cpu_has_avx2_fma()) {
                why_not_cpu = "the CPU has no AVX2 + FMA";
            } else {
                // (an mmproj the cpu backend refuses is an error, not handed to libmtmd, whose loader checks less)
                try {
                    mkv::Vit::Params vp;
                    vp.n_threads = threads; // (logical CPUs: SMT siblings hide the kernels' latencies)
                    vp.min_tokens = params.min_tokens;
                    vp.max_tokens = params.max_tokens;
                    c->vit.reset(new mkv::Vit(mmproj, vp));
                } catch (const std::exception & e) {
                    throw std::runtime_error(std::string("cpu backend: ") + e.what());
                }
                c->backend = MKV_BACKEND_CPU;
                c->n_embd = c->vit->n_embd();
                c->n_threads = c->vit->n_threads();
                return c;
            }
            if (params.backend == MKV_BACKEND_CPU) throw std::runtime_error("cpu backend: " + why_not_cpu);
            fprintf(stderr, "mk_vision: cpu backend unavailable (%s), using libmtmd\n", why_not_cpu.c_str());
        }
#else
        if (params.backend == MKV_BACKEND_CPU) throw std::runtime_error("built without the cpu backend (MKV_NO_VIT)");
#endif
        c->backend = MKV_BACKEND_MTMD;
        c->n_embd = check_mtmd_projector(mmproj, c->min_px, c->max_px); // (the projector's 8 / 4096 tokens, or its own)
        mtmd_helper_log_set(log_filtered, nullptr);
        llama_log_set(log_filtered, nullptr);
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        c->vocab = llama_model_load_from_file(text_model, mp);
        llama_log_set(nullptr, nullptr); // (back to libllama's default for the engine's own logging)
        if (!c->vocab) throw std::runtime_error(std::string("cannot load the text model's vocabulary: ") + text_model);
        mtmd_context_params cp = mtmd_context_params_default();
        cp.use_gpu = false;
        cp.print_timings = params.verbose != 0;
        c->n_threads = threads;
        cp.n_threads = threads;
        cp.flash_attn_type = params.flash_attn < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO
                             : params.flash_attn  ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                                  : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.warmup = false; // (the first encode pays the graph allocation, ~10 ms)
        cp.image_min_tokens = params.min_tokens > 0 ? params.min_tokens : -1;
        cp.image_max_tokens = params.max_tokens > 0 ? params.max_tokens : -1;
        if (params.min_tokens > 0) c->min_px = (long long) params.min_tokens * 1024; // (custom limits win, as in libmtmd)
        if (params.max_tokens > 0) c->max_px = (long long) params.max_tokens * 1024;
        c->mt = mtmd_init_from_file(mmproj, c->vocab, cp);
        if (!c->mt) throw std::runtime_error(std::string("cannot load the mmproj: ") + mmproj);
        if (!mtmd_support_vision(c->mt)) throw std::runtime_error("the mmproj has no vision encoder");
        if (!mtmd_decode_use_mrope(c->mt)) throw std::runtime_error("the text model does not use M-RoPE positions (not a Qwen3.x model)");
        return c;
    } catch (const std::exception & e) {
        g_err = e.what();
        mkv_free(c);
        return nullptr;
    } catch (...) {
        g_err = "unknown error";
        mkv_free(c);
        return nullptr;
    }
} catch (const std::exception & e) {
    g_err = e.what();
    return nullptr;
} catch (...) {
    g_err = "unknown error";
    return nullptr;
}

void mkv_free(mkv_ctx * c) {
    if (!c) return;
    if (c->mt) mtmd_free(c->mt);
    if (c->vocab) llama_model_free(c->vocab);
    delete c;
}

int mkv_n_embd(const mkv_ctx * c) { return c->n_embd; }
int mkv_n_threads(const mkv_ctx * c) { return c->n_threads; }
int mkv_backend(const mkv_ctx * c) { return c->backend; }

mkv_image * mkv_image_load(mkv_ctx * c, const unsigned char * data, size_t len) try {
    g_err.clear();
    // the header first (both backends decode with stb_image): an image over MK_IMAGE_MAX_PIXELS or with an aspect ratio
    // over 200 is refused undecoded
    int w = 0, h = 0, comp = 0;
    if (!data || len == 0 || len > (size_t) INT_MAX || !stbi_info_from_memory(data, (int) len, &w, &h, &comp)) {
        g_err = len > (size_t) INT_MAX ? "cannot decode the image (over 2 GB)" : "cannot decode the image (PNG, JPEG, GIF or BMP)";
        return nullptr;
    }
    if (h < 0 && h != INT_MIN && data[0] == 'B') h = -h; // (a BMP stored top-down: its header's height is negative)
    if (w <= 0 || h <= 0 || (long long) w * h > c->max_pixels) {
        g_err = "image of " + std::to_string(w) + " x " + std::to_string(h) + " pixels: over the limit of " +
                std::to_string(c->max_pixels) + " pixels (MK_IMAGE_MAX_PIXELS)";
        return nullptr;
    }
    g_err = aspect_error("image", w, h);
    if (!g_err.empty()) return nullptr;
    g_err = decode_limit_error(data, len);
    if (!g_err.empty()) return nullptr;
#ifndef MKV_NO_VIT
    if (c->backend == MKV_BACKEND_CPU) {
        int nx = 0, ny = 0;
        unsigned char * rgb = decode_rgb(data, len, w, h, comp, c->alpha, nx, ny);
        if (!rgb || nx <= 0 || ny <= 0 || (long long) nx * ny > c->max_pixels) {
            if (rgb) stbi_image_free(rgb);
            if (g_err.empty()) g_err = "cannot decode the image";
            return nullptr;
        }
        auto * im = new mkv_image;
        try {
            c->vit->resize(rgb, nx, ny, im->f0, im->tw, im->th); // (Vit::preprocess's resize; its normalize at encode)
        } catch (const std::exception & e) {
            g_err = e.what();
            stbi_image_free(rgb);
            delete im;
            return nullptr;
        } catch (...) {
            g_err = "unknown error";
            stbi_image_free(rgb);
            delete im;
            return nullptr;
        }
        stbi_image_free(rgb);
        im->nx = im->tw / 32;
        im->ny = im->th / 32;
        im->n = im->nx * im->ny;
        return im;
    }
#endif
    g_err = mtmd_size_error("image", w, h, c->min_px, c->max_px);
    if (!g_err.empty()) return nullptr;
    // (not mtmd_helper_bitmap_init_from_buf: its stb has every loader, and a failed decode goes to an ffmpeg on PATH)
    int nx = 0, ny = 0;
    unsigned char * rgb = decode_rgb(data, len, w, h, comp, c->alpha, nx, ny);
    if (!rgb || nx <= 0 || ny <= 0 || (long long) nx * ny > c->max_pixels) {
        if (rgb) stbi_image_free(rgb);
        if (g_err.empty()) g_err = "cannot decode the image";
        return nullptr;
    }
    mtmd_bitmap * bm = mtmd_bitmap_init((uint32_t) nx, (uint32_t) ny, rgb);
    stbi_image_free(rgb);
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const char * marker = mtmd_default_marker();
    mtmd_input_text txt = {marker, strlen(marker), false, true};
    const mtmd_bitmap * bms[1] = {bm};
    const int32_t r = mtmd_tokenize(c->mt, chunks, &txt, bms, 1);
    mtmd_bitmap_free(bm);
    mkv_image * im = nullptr;
    if (r != 0) {
        g_err = "image preprocessing failed (mtmd_tokenize " + std::to_string(r) + ")";
    } else {
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
            const size_t n = mtmd_image_tokens_get_n_tokens(it);
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n - 1);
            im = new mkv_image;
            im->chunk = mtmd_input_chunk_copy(ch);
            im->nx = (int) last.x + 1; // (pos_0 = 0: the last raster row's x / y are nx - 1 / ny - 1)
            im->ny = (int) last.y + 1;
            im->n = (int) n;
            if ((size_t) im->nx * im->ny != n) {
                g_err = "unexpected image token layout";
                mkv_image_free(im);
                im = nullptr;
            }
            break;
        }
        if (!im && g_err.empty()) g_err = "no image chunk";
    }
    mtmd_input_chunks_free(chunks);
    return im;
} catch (const std::exception & e) {
    g_err = e.what();
    return nullptr;
} catch (...) {
    g_err = "unknown error";
    return nullptr;
}

// mtmd backend: libmtmd's own merge of consecutive same-size mergeable bitmaps (mtmd_tokenize, [QWEN_VIDEO]) into one
// image chunk (not marked is_video: libmtmd would then only snap them to the grid, without the token limits)
static mkv_image * frames_mtmd(mkv_ctx * c, const unsigned char * rgb0, const unsigned char * rgb1, int nx, int ny) {
    mtmd_bitmap * bm[2] = {mtmd_bitmap_init((uint32_t) nx, (uint32_t) ny, rgb0), rgb1 ? mtmd_bitmap_init((uint32_t) nx, (uint32_t) ny, rgb1) : nullptr};
    const int nb = rgb1 ? 2 : 1;
    for (mtmd_bitmap * b : bm)
        if (b) mtmd_bitmap_set_mergeable(b, true);
    std::string text;
    for (int i = 0; i < nb; i++) text += mtmd_default_marker();
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text txt = {text.c_str(), text.size(), false, true};
    const mtmd_bitmap * bms[2] = {bm[0], bm[1]};
    const int32_t r = mtmd_tokenize(c->mt, chunks, &txt, bms, (size_t) nb);
    for (mtmd_bitmap * b : bm)
        if (b) mtmd_bitmap_free(b);
    mkv_image * im = nullptr;
    size_t n_img = 0;
    if (r != 0) g_err = "frame preprocessing failed (mtmd_tokenize " + std::to_string(r) + ")";
    for (size_t i = 0; r == 0 && i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (n_img++) break; // (two chunks: libmtmd did not merge the frames)
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        const size_t n = mtmd_image_tokens_get_n_tokens(it);
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n - 1);
        im = new mkv_image;
        im->chunk = mtmd_input_chunk_copy(ch);
        im->nx = (int) last.x + 1;
        im->ny = (int) last.y + 1;
        im->n = (int) n;
    }
    mtmd_input_chunks_free(chunks);
    if (im && (n_img != 1 || (size_t) im->nx * im->ny != (size_t) im->n)) {
        g_err = n_img != 1 ? "libmtmd did not merge the frame pair" : "unexpected frame token layout";
        mkv_image_free(im);
        im = nullptr;
    }
    if (!im && g_err.empty()) g_err = "no image chunk";
    return im;
}

mkv_image * mkv_frames_load(mkv_ctx * c, const unsigned char * rgb0, const unsigned char * rgb1, int nx, int ny, int max_tokens) try {
    g_err.clear();
    if (!rgb0 || nx <= 0 || ny <= 0 || (long long) nx * ny > c->max_pixels) {
        g_err = !rgb0 || nx <= 0 || ny <= 0 ? "no frame"
                                           : "frame of " + std::to_string(nx) + " x " + std::to_string(ny) + " pixels: over the limit of " +
                                                 std::to_string(c->max_pixels) + " pixels (MK_IMAGE_MAX_PIXELS)";
        return nullptr;
    }
    g_err = aspect_error("frame", nx, ny);
    if (!g_err.empty()) return nullptr;
#ifndef MKV_NO_VIT
    if (c->backend == MKV_BACKEND_CPU) {
        auto * im = new mkv_image;
        try {
            int tw1 = 0, th1 = 0;
            c->vit->resize(rgb0, nx, ny, im->f0, im->tw, im->th, max_tokens);
            if (rgb1) c->vit->resize(rgb1, nx, ny, im->f1, tw1, th1, max_tokens);
        } catch (const std::exception & e) {
            g_err = e.what();
            delete im;
            return nullptr;
        } catch (...) {
            g_err = "unknown error";
            delete im;
            return nullptr;
        }
        im->nx = im->tw / 32;
        im->ny = im->th / 32;
        im->n = im->nx * im->ny;
        return im;
    }
#endif
    if (max_tokens > 0) {
        g_err = "the mtmd backend resizes video frames with the image token limit only (no per-frame max_tokens)";
        return nullptr;
    }
    g_err = mtmd_size_error("frame", nx, ny, c->min_px, c->max_px);
    if (!g_err.empty()) return nullptr;
    try {
        return frames_mtmd(c, rgb0, rgb1, nx, ny);
    } catch (const std::exception & e) {
        g_err = e.what();
        return nullptr;
    }
} catch (const std::exception & e) {
    g_err = e.what();
    return nullptr;
} catch (...) {
    g_err = "unknown error";
    return nullptr;
}

int mkv_image_grid(const mkv_image * im, int * nx, int * ny) {
    if (nx) *nx = im ? im->nx : 0;
    if (ny) *ny = im ? im->ny : 0;
    return im ? im->n : 0;
}

int mkv_image_encode(mkv_ctx * c, mkv_image * im) try {
    g_err.clear();
    if (!im) {
        g_err = "no image";
        return -1;
    }
    if (!im->rows.empty()) return 0;
    const double t0 = now_ms();
#ifndef MKV_NO_VIT
    if (c->backend == MKV_BACKEND_CPU) {
        try {
            im->rows.resize((size_t) im->n * c->n_embd);
            // the image or frame(s) normalized now (as preprocess does)
            std::vector<float> p0(im->f0.size()), p1(im->f1.size());
            c->vit->normalize(im->f0.data(), im->f0.size(), p0.data());
            if (!im->f1.empty()) {
                c->vit->normalize(im->f1.data(), im->f1.size(), p1.data());
                c->vit->encode_pair(p0.data(), p1.data(), im->tw, im->th, im->rows.data());
            } else {
                c->vit->encode(p0.data(), im->tw, im->th, im->rows.data());
            }
        } catch (const std::exception & e) {
            std::vector<float>().swap(im->rows); // (the caller's cache counts no rows of a failed image)
            g_err = e.what();
            return -1;
        }
        std::vector<uint8_t>().swap(im->f0); // (not needed again)
        std::vector<uint8_t>().swap(im->f1);
        im->encode_ms = now_ms() - t0;
        return 0;
    }
#endif
    if (mtmd_encode_chunk(c->mt, im->chunk) != 0) {
        g_err = "image encode failed";
        return -1;
    }
    const float * e = mtmd_get_output_embd(c->mt); // n rows of the projection size
    im->rows.assign(e, e + (size_t) im->n * c->n_embd);
    im->encode_ms = now_ms() - t0;
    return 0;
} catch (const std::exception & e) {
    g_err = e.what();
    return -1;
} catch (...) {
    g_err = "unknown error";
    return -1;
}

const float * mkv_image_rows(const mkv_image * im) { return !im || im->rows.empty() ? nullptr : im->rows.data(); }
double mkv_image_encode_ms(const mkv_image * im) { return im ? im->encode_ms : 0; }

void mkv_image_free(mkv_image * im) {
    if (!im) return;
    if (im->chunk) mtmd_input_chunk_free(im->chunk);
    delete im;
}

} // extern "C"
