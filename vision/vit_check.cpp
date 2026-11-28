// Test tool (not part of the library): the CPU encoder (vit_cpu) against libmtmd on the same images.
//   vit_check -m model.gguf --mmproj mmproj.gguf [-t threads] [-r reps] [--dump prefix] [--max-tokens n] [--pair]
//             [--pixels] image...
// Per image: (a) libmtmd's own path (decode, preprocess, encode: what llama-server feeds), (b) libmtmd's encoder on
// vit_cpu's preprocessed pixels (a == b bit for bit means the preprocessing is llama.cpp's), (c) vit_cpu; and vit_cpu's
// pixels against libmtmd's Qwen3-VL preprocessor itself. Reports the differences and times; --dump writes
// <prefix>.<i>.{img,mtmd,vit}.f32 (+ .txt dims) for the fp64 reference (vit_ref.py). Uses libmtmd's internal headers
// (mtmd-model.h, mtmd-subcontext.h, mtmd-image.h: its model loader, encoder and preprocessor): a test, nothing ships it.
// --pair: the images two at a time as video frame pairs (same size): (a) libmtmd's merged pair (mtmd_tokenize of two
// mergeable bitmaps), (b) libmtmd's encoder on vit_cpu's two preprocessed frames as one batch, (c) vit_cpu encode_pair;
// --dump adds <prefix>.<i>.img2.f32 (the second frame). --pixels: the pixel comparison only (no encodes).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd-image.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"
#include "mtmd.h"
#include "vit_cpu.h"

#include <chrono>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

static std::vector<unsigned char> read_file(const char * p) {
    std::vector<unsigned char> b;
    FILE * f = fopen(p, "rb");
    if (!f) return b;
    fseek(f, 0, SEEK_END);
    b.resize((size_t) ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(b.data(), 1, b.size(), f) != b.size()) b.clear();
    fclose(f);
    return b;
}

static void dump(const std::string & path, const float * p, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(p, sizeof(float), n, f) != n) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
}

struct Diff {
    double rel = 0, maxabs = 0, mincos = 1;
};
static Diff compare(const float * a, const float * b, int rows, int ne) {
    Diff d;
    double num = 0, den = 0;
    for (int r = 0; r < rows; r++) {
        double dot = 0, na = 0, nb = 0;
        for (int e = 0; e < ne; e++) {
            const double x = a[(size_t) r * ne + e], y = b[(size_t) r * ne + e];
            num += (x - y) * (x - y);
            den += x * x;
            dot += x * y, na += x * x, nb += y * y;
            d.maxabs = std::max(d.maxabs, std::fabs(x - y));
        }
        d.mincos = std::min(d.mincos, dot / std::sqrt(na * nb + 1e-300));
    }
    d.rel = std::sqrt(num / (den + 1e-300));
    return d;
}

// libmtmd's encoder and its Qwen3-VL preprocessor, outside an mtmd_context (as mtmd_context's init sets them up)
struct Mtmd {
    mtmd_models models;
    std::unique_ptr<mtmd_backends> backends;
    std::unique_ptr<mtmd_subcontext> sub;
    std::unique_ptr<mtmd_image_preprocessor_qwen3vl> pre;
    Mtmd(const char * mmproj, int threads, int max_tok) {
        mtmd_model_params mp;
        mp.image_max_tokens = max_tok > 0 ? max_tok : -1;
        models = mtmd_model_load(mmproj, mp, ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)));
        if (!models.v || models.v->proj_type != PROJECTOR_TYPE_QWEN3VL) throw std::runtime_error("not a qwen3vl_merger mmproj");
        backends.reset(new mtmd_backends(nullptr, threads, models.v->max_nodes, nullptr, nullptr));
        sub.reset(new mtmd_subcontext(*models.v, *backends, mtmd_subctx_params{MTMD_FLASH_ATTN_TYPE_AUTO, false}));
        pre.reset(new mtmd_image_preprocessor_qwen3vl(models.v.get()));
    }
    // libmtmd's preprocessed image of these RGB8 pixels (normalized, HWC)
    std::vector<float> preprocess(const unsigned char * rgb, int nx, int ny, int & tw, int & th) const {
        mtmd_image_u8 u8;
        u8.set_size({nx, ny}, false);
        u8.cpy_buf(std::vector<uint8_t>(rgb, rgb + (size_t) nx * ny * 3));
        const mtmd_image_preproc_out po = pre->preprocess(u8);
        if (po.entries.size() != 1) throw std::runtime_error("libmtmd's preprocessor made other than one image");
        tw = po.entries[0].nx(), th = po.entries[0].ny();
        return po.entries[0].get_ro_buf();
    }
};

// vit_cpu's pixels against libmtmd's preprocessor; true when identical
static bool check_pixels(const Mtmd & mt, const unsigned char * rgb, int nx, int ny, const std::vector<float> & pix, int tw, int th) {
    int rw = 0, rh = 0;
    std::vector<float> ref;
    try {
        ref = mt.preprocess(rgb, nx, ny, rw, rh);
    } catch (const std::exception & e) {
        printf("   pixels vs libmtmd's preprocessor: it failed (%s)\n", e.what());
        return false;
    }
    size_t bad = 0, first = SIZE_MAX;
    if (rw == tw && rh == th)
        for (size_t i = 0; i < ref.size(); i++)
            if (ref[i] != pix[i]) bad++, first = std::min(first, i);
    printf("   pixels vs libmtmd's preprocessor (%d x %d", rw, rh);
    if (rw != tw || rh != th) {
        printf(", vit_cpu %d x %d): SIZE DIFFERS\n", tw, th);
        return false;
    }
    printf("): %zu of %zu differ", bad, ref.size());
    if (bad) printf(" (first at x %zu y %zu c %zu: %.6f vs %.6f)", first / 3 % tw, first / 3 / tw, first % 3, ref[first], pix[first]);
    printf("\n");
    return bad == 0;
}

int main(int argc, char ** argv) {
    const char * model = nullptr, * mmproj = nullptr, * prefix = nullptr;
    int threads = 0, reps = 1, max_tok = 0;
    bool pair = false, pixels_only = false;
    std::vector<const char *> imgs;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) exit(1); return argv[++i]; };
        if (a == "-m") model = next();
        else if (a == "--mmproj") mmproj = next();
        else if (a == "-t") threads = atoi(next());
        else if (a == "-r") reps = atoi(next());
        else if (a == "--dump") prefix = next();
        else if (a == "--max-tokens") max_tok = atoi(next());
        else if (a == "--pair") pair = true;
        else if (a == "--pixels") pixels_only = true;
        else imgs.push_back(argv[i]);
    }
    if (!model || !mmproj || imgs.empty()) {
        fprintf(stderr, "usage: vit_check -m model --mmproj mmproj [-t threads] [-r reps] [--dump prefix] [--max-tokens n] [--pair] "
                        "[--pixels] image...\n");
        return 1;
    }
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * lm = llama_model_load_from_file(model, mp);
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.print_timings = false;
    cp.warmup = false;
    cp.n_threads = threads > 0 ? threads : 32;
    cp.image_max_tokens = max_tok > 0 ? max_tok : -1;
    mtmd_context * mt = mtmd_init_from_file(mmproj, lm, cp);
    std::unique_ptr<Mtmd> mm;
    try {
        mm.reset(new Mtmd(mmproj, cp.n_threads, max_tok));
    } catch (const std::exception & e) {
        fprintf(stderr, "libmtmd: %s\n", e.what());
    }
    if (!lm || !mt || !mm) {
        fprintf(stderr, "load failed\n");
        return 2;
    }
    mkv::Vit::Params vp;
    vp.n_threads = threads;
    vp.max_tokens = max_tok;
    const double tl = now_ms();
    mkv::Vit vit(mmproj, vp);
    printf("vit_cpu: %d threads, loaded in %.0f ms\n", vit.n_threads(), now_ms() - tl);
    const int ne = vit.n_embd();
    int n_bad_pixels = 0;
    for (size_t k = 0; pair && k + 1 < imgs.size(); k += 2) {
        mtmd_helper_bitmap_wrapper bw[2];
        for (int f = 0; f < 2; f++) {
            const std::vector<unsigned char> b = read_file(imgs[k + f]);
            bw[f] = mtmd_helper_bitmap_init_from_buf(mt, b.data(), b.size(), false, mtmd_helper_init_opt_default());
            if (!bw[f].bitmap) {
                fprintf(stderr, "%s: cannot decode\n", imgs[k + f]);
                return 3;
            }
            mtmd_bitmap_set_mergeable(bw[f].bitmap, true); // (video frames: libmtmd merges mergeable neighbours only)
        }
        const int nx = (int) mtmd_bitmap_get_nx(bw[0].bitmap), ny = (int) mtmd_bitmap_get_ny(bw[0].bitmap);
        if ((int) mtmd_bitmap_get_nx(bw[1].bitmap) != nx || (int) mtmd_bitmap_get_ny(bw[1].bitmap) != ny) {
            fprintf(stderr, "%s / %s: frames of different sizes\n", imgs[k], imgs[k + 1]);
            return 3;
        }
        // vit_cpu's preprocessing of each frame
        std::vector<float> pix[2];
        int tw = 0, th = 0;
        for (int f = 0; f < 2; f++) vit.preprocess(mtmd_bitmap_get_data(bw[f].bitmap), nx, ny, pix[f], tw, th);
        const int nv = (tw / 32) * (th / 32);
        printf("pair %s + %s: %d x %d -> %d x %d px (vit %d tokens)\n", imgs[k], imgs[k + 1], nx, ny, tw, th, nv);
        for (int f = 0; f < 2; f++)
            n_bad_pixels += !check_pixels(*mm, mtmd_bitmap_get_data(bw[f].bitmap), nx, ny, pix[f], tw, th);
        if (pixels_only) {
            for (auto & w : bw) mtmd_bitmap_free(w.bitmap);
            continue;
        }
        // (a) libmtmd: two consecutive markers, the bitmaps merged into one chunk
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const std::string two = std::string(mtmd_default_marker()) + mtmd_default_marker();
        mtmd_input_text txt = {two.c_str(), two.size(), false, true};
        const mtmd_bitmap * bms[2] = {bw[0].bitmap, bw[1].bitmap};
        if (mtmd_tokenize(mt, chunks, &txt, bms, 2) != 0) return 4;
        const mtmd_input_chunk * img = nullptr;
        int n_img = 0;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++)
            if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) img = mtmd_input_chunks_get(chunks, i), n_img++;
        if (n_img != 1) {
            fprintf(stderr, "libmtmd made %d image chunks of the pair (expected 1)\n", n_img);
            return 4;
        }
        const size_t nt = mtmd_image_tokens_get_n_tokens(mtmd_input_chunk_get_tokens_image(img));
        double ta = 1e30;
        for (int r = 0; r < reps; r++) {
            const double t0 = now_ms();
            if (mtmd_encode_chunk(mt, img) != 0) return 5;
            ta = std::min(ta, now_ms() - t0);
        }
        std::vector<float> ra(mtmd_get_output_embd(mt), mtmd_get_output_embd(mt) + nt * ne);
        // (b) libmtmd's encoder on those pixels, the two frames as its batch (= temporal) dimension
        mtmd_image_f32_batch batch;
        for (int f = 0; f < 2; f++) {
            mtmd_image_f32 cim;
            cim.set_size({tw, th}, false, false);
            cim.cpy_buf(pix[f]);
            batch.entries.push_back(std::move(cim));
        }
        std::vector<float> rb(nt * ne);
        if (!mm->sub->encode_batch(cp.n_threads, &batch, rb)) return 6;
        // (c) vit_cpu
        std::vector<float> rc((size_t) nv * ne);
        double tc = 1e30, ph[5] = {};
        for (int r = 0; r < reps; r++) {
            vit.encode_pair(pix[0].data(), pix[1].data(), tw, th, rc.data());
            if (vit.ms[4] < tc) {
                tc = vit.ms[4];
                memcpy(ph, vit.ms, sizeof(ph));
            }
        }
        printf("   %zu tokens from libmtmd\n", nt);
        if ((size_t) nv != nt || rb.size() != nt * ne) {
            printf("   TOKEN COUNT MISMATCH\n");
            return 7;
        }
        const Diff ab = compare(ra.data(), rb.data(), (int) nt, ne), ac = compare(ra.data(), rc.data(), (int) nt, ne);
        printf("   preprocessing: mtmd pair path vs mtmd encoder on vit_cpu pixels: %s (rel %.3g, max |d| %.3g)\n",
               ab.maxabs == 0 ? "IDENTICAL" : "differ", ab.rel, ab.maxabs);
        printf("   vit_cpu pair vs mtmd pair: rel L2 %.4g, max |d| %.4g, min row cosine %.6f\n", ac.rel, ac.maxabs, ac.mincos);
        {   // control: the pair against the first frame encoded as a still (the second kernel matters)
            std::vector<float> rs((size_t) nv * ne);
            vit.encode(pix[0].data(), tw, th, rs.data());
            const Diff s = compare(ra.data(), rs.data(), (int) nt, ne);
            printf("   control: vit_cpu still of frame 1 vs mtmd pair: rel L2 %.4g, min row cosine %.6f\n", s.rel, s.mincos);
        }
        printf("   time: mtmd %.0f ms (%d threads), vit_cpu %.0f ms (%d threads: patch %.0f, gemm %.0f, attn %.0f, merger %.0f)\n",
               ta, cp.n_threads, tc, vit.n_threads(), ph[0], ph[1], ph[2], ph[3]);
        if (prefix) {
            const std::string p = std::string(prefix) + "." + std::to_string(k / 2);
            dump(p + ".img.f32", pix[0].data(), pix[0].size());
            dump(p + ".img2.f32", pix[1].data(), pix[1].size());
            dump(p + ".mtmd.f32", ra.data(), ra.size());
            dump(p + ".vit.f32", rc.data(), rc.size());
            FILE * f = fopen((p + ".txt").c_str(), "w");
            if (!f || fprintf(f, "%d %d %zu %d\n", tw, th, nt, ne) < 0) {
                fprintf(stderr, "cannot write %s.txt\n", p.c_str());
                exit(1);
            }
            fclose(f);
        }
        fflush(stdout);
        mtmd_input_chunks_free(chunks);
        for (auto & w : bw) mtmd_bitmap_free(w.bitmap);
    }
    for (size_t k = 0; !pair && k < imgs.size(); k++) {
        const std::vector<unsigned char> b = read_file(imgs[k]);
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_buf(mt, b.data(), b.size(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) {
            fprintf(stderr, "%s: cannot decode\n", imgs[k]);
            return 3;
        }
        const int nx = (int) mtmd_bitmap_get_nx(bw.bitmap), ny = (int) mtmd_bitmap_get_ny(bw.bitmap);
        // vit_cpu's preprocessing
        std::vector<float> pix;
        int tw, th;
        vit.preprocess(mtmd_bitmap_get_data(bw.bitmap), nx, ny, pix, tw, th);
        const int nv = (tw / 32) * (th / 32);
        printf("%s: %d x %d -> %d x %d px (vit %d tokens)\n", imgs[k], nx, ny, tw, th, nv);
        n_bad_pixels += !check_pixels(*mm, mtmd_bitmap_get_data(bw.bitmap), nx, ny, pix, tw, th);
        if (pixels_only) {
            mtmd_bitmap_free(bw.bitmap);
            fflush(stdout);
            continue;
        }
        // (a) libmtmd's own path
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text txt = {mtmd_default_marker(), strlen(mtmd_default_marker()), false, true};
        const mtmd_bitmap * bms[1] = {bw.bitmap};
        if (mtmd_tokenize(mt, chunks, &txt, bms, 1) != 0) return 4;
        const mtmd_input_chunk * img = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++)
            if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) img = mtmd_input_chunks_get(chunks, i);
        const size_t nt = mtmd_image_tokens_get_n_tokens(mtmd_input_chunk_get_tokens_image(img));
        double ta = 1e30;
        std::vector<float> ra;
        for (int r = 0; r < reps; r++) {
            const double t0 = now_ms();
            if (mtmd_encode_chunk(mt, img) != 0) return 5;
            ta = std::min(ta, now_ms() - t0);
        }
        ra.assign(mtmd_get_output_embd(mt), mtmd_get_output_embd(mt) + nt * ne);
        // (b) libmtmd's encoder on those pixels
        mtmd_image_f32 cim;
        cim.set_size({tw, th}, false, false);
        cim.cpy_buf(pix);
        std::vector<float> rb(nt * ne); // (sized by the caller)
        if (!mm->sub->encode_image(cp.n_threads, &cim, rb)) return 6;
        // (c) vit_cpu
        std::vector<float> rc((size_t) nv * ne);
        double tc = 1e30, ph[5] = {};
        for (int r = 0; r < reps; r++) {
            vit.encode(pix.data(), tw, th, rc.data());
            if (vit.ms[4] < tc) {
                tc = vit.ms[4];
                memcpy(ph, vit.ms, sizeof(ph));
            }
        }
        printf("   %zu tokens from libmtmd\n", nt);
        if ((size_t) nv != nt || rb.size() != nt * ne) {
            printf("   TOKEN COUNT MISMATCH\n");
            return 7;
        }
        const Diff ab = compare(ra.data(), rb.data(), (int) nt, ne), ac = compare(ra.data(), rc.data(), (int) nt, ne);
        printf("   preprocessing: mtmd path vs mtmd encoder on vit_cpu pixels: %s (rel %.3g, max |d| %.3g)\n",
               ab.maxabs == 0 ? "IDENTICAL" : "differ", ab.rel, ab.maxabs);
        printf("   vit_cpu vs mtmd: rel L2 %.4g, max |d| %.4g, min row cosine %.6f\n", ac.rel, ac.maxabs, ac.mincos);
        printf("   time: mtmd %.0f ms (%d threads), vit_cpu %.0f ms (%d threads: patch %.0f, gemm %.0f, attn %.0f, merger %.0f)\n",
               ta, cp.n_threads, tc, vit.n_threads(), ph[0], ph[1], ph[2], ph[3]);
        if (prefix) {
            const std::string p = std::string(prefix) + "." + std::to_string(k);
            dump(p + ".img.f32", pix.data(), pix.size());
            dump(p + ".mtmd.f32", ra.data(), ra.size());
            dump(p + ".vit.f32", rc.data(), rc.size());
            FILE * f = fopen((p + ".txt").c_str(), "w");
            if (!f || fprintf(f, "%d %d %zu %d\n", tw, th, nt, ne) < 0) {
                fprintf(stderr, "cannot write %s.txt\n", p.c_str());
                exit(1);
            }
            fclose(f);
        }
        fflush(stdout);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
    }
    printf("pixels: %d image(s) differ from libmtmd's preprocessing\n", n_bad_pixels);
    mm.reset();
    mtmd_free(mt);
    llama_model_free(lm);
    return n_bad_pixels ? 8 : 0;
}
