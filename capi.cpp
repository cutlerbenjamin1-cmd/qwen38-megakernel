// C API over MKEngine plus libllama's tokenizer (vocab only), for the HTTP server (server/mk_server.py). Every export is
// declared in qwen38_mk_c.h, the public header (a definition here that differs from it does not compile).
#include <algorithm>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include "card_mem.h"
#include "host_pin.h" // (the pinned host allocations: cudaHostAlloc / cudaFreeHost, counted)

#include "compat_win32.h" // (mk_win_sleep_us)
#include "env_num.h"
#include "llama.h"
#include "qwen38_mk.h"
#include "qwen38_mk_c.h"
#include "watchdog.h"

// the build's commit and engine flags for mk_build_info: written by the build into its output directory (Makefile:
// build/, build.ps1: build_win\), which it puts on the include path of this file
#if defined(__has_include)
#if __has_include("mk_build_info.h")
#include "mk_build_info.h"
#endif
#endif
#ifndef MK_BUILD_COMMIT
#define MK_BUILD_COMMIT "unknown"
#endif
#ifndef MK_BUILD_FLAGS
#define MK_BUILD_FLAGS "unknown"
#endif
#define MK_STR2(...) #__VA_ARGS__
#define MK_STR(...) MK_STR2(__VA_ARGS__)

namespace mkstep { // (engine.cu: which part of a step this thread's MKEngine::step call runs)
enum { STEP, START, DRAIN };
int & op();
}
namespace mkfeed { // (engine.cu: the tokens this thread's call feeds into a running reply)
const std::vector<int> *& toks();
int & len();
}

namespace {
thread_local std::string g_err; // mk_last_error's text

// Every C API call that runs engine or libllama code ends in a catch (...) (guarded, vocab_call, caught or a try of its
// own): nothing may cross into the caller, ctypes, where a throw ends the process. So nothing here throws either. (Windows:
// build.ps1 compiles this file with /EHc-, without which MSVC drops the catches around libllama's extern "C" calls)
// f(what() of the exception being handled)
template <class F> void exc_what(F f) noexcept {
    try {
        throw;
    } catch (const std::exception & e) {
        f(e.what());
    } catch (...) {
        f("unknown exception");
    }
}
// mk_last_error's text <- what; when there is no memory for it, a text that fits in the string itself
void set_err(const char * what) noexcept {
    try {
        g_err = what;
    } catch (...) {
        g_err = "out of memory";
    }
}
void set_err() noexcept { exc_what([](const char * w) { set_err(w); }); }

// libllama's log during mk_new's vocabulary load: warnings and errors as they come; the rest (the GGUF's keys and token
// lists, ~110 lines) with MK_VERBOSE only, or after a failed load (the load runs on a thread of its own: m orders it
// against any ggml log line of the engine's load meanwhile)
struct VocabLog {
    std::mutex m;
    std::string held;
    ggml_log_level last = GGML_LOG_LEVEL_INFO;
};

void vocab_log(ggml_log_level level, const char * text, void * ud) {
    VocabLog & v = *static_cast<VocabLog *>(ud);
    std::lock_guard<std::mutex> lk(v.m);
    if (level == GGML_LOG_LEVEL_CONT) level = v.last;
    else v.last = level;
    if (level >= GGML_LOG_LEVEL_WARN || mk_verbose()) {
        fputs(text, stderr);
        fflush(stderr);
    } else {
        v.held += text;
    }
}

// ---- keep-warm (MK_KEEP_WARM_S) ----
// A few seconds without GPU work and the driver drops the clocks (P8); a reply that starts there runs its first ~2 s at
// ramping clocks. mk_keep_warm(h, 1), which the server calls once ready
// and after every request, keeps a light load on the GPU for MK_KEEP_WARM_S seconds (default 120; 0 = off), then lets
// the card idle. The driver's power settings stay as they are. Every C API call that runs GPU work stops the load
// first: the kernel polls a host-mapped stop word and ends within microseconds, so it never runs next to an engine
// launch (mk_cycle is a cooperative launch over every SM; a missed stop could only delay it, each warm kernel ends by
// itself), and it touches no engine memory. Programs that never call mk_keep_warm (the CLI, benchmarks, tests) never
// warm. MK_KEEP_WARM_LOAD = "blocks,threads,on_ms,off_ms,spin" (measurements): kernels of on_ms each (far below WDDM's
// 2 s timeout) with off_ms without a kernel between them; spin 1 = every thread busy-loops, 0 = one polling thread.
// On an RTX 3090 the driver keys the P-state to utilization, so only a continuous load holds P2 (a 50% duty
// cycle sits at P5 with 810 MHz memory, 20% stays at P8), and at P2 it runs full boost whatever the load: the default
// (one polling thread) draws ~165 W against ~30 W idle, one block spinning ~166 W, every SM ~268 W.
struct WarmLoad {
    int blocks = 1, threads = 32, spin = 0;
    double on_ms = 50.0, off_ms = 0.0;
};

// "blocks,threads,on_ms,off_ms,spin" (missing fields keep their defaults); false on a malformed or out-of-range spec
bool parse_load(const char * s, WarmLoad & w) {
    WarmLoad v;
    if (s && *s) {
        int spin = v.spin;
        const int n = sscanf(s, "%d,%d,%lf,%lf,%d", &v.blocks, &v.threads, &v.on_ms, &v.off_ms, &spin);
        v.spin = spin;
        if (n < 1 || v.blocks < 1 || v.blocks > 1024 || v.threads < 1 || v.threads > 1024 || !(v.on_ms > 0.0) ||
            v.on_ms > 1000.0 || !(v.off_ms >= 0.0) || v.off_ms > 10000.0 || (v.spin != 0 && v.spin != 1))
            return false;
    }
    w = v;
    return true;
}

class Warmer {
    using Clock = std::chrono::steady_clock;

  public:
    // (a window over 1e9 s, inf included, is 1e9 s: about 31 years, which steady_clock's nanoseconds hold). limit: the
    // engine's watchdog for long waits (mkwd::limit_long; 0: none)
    Warmer(double seconds, const WarmLoad & load, double limit) : seconds_(std::min(seconds, 1e9)), load_(load), limit_(limit) {}
    ~Warmer() {
        {
            std::lock_guard<std::mutex> lk(m_);
            quit_ = true;
            armed_ = false;
            if (inflight_) *stop_h_ = 1;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        if (ev_) cudaEventDestroy(ev_);
        if (st_) cudaStreamDestroy(st_);
        if (stop_h_) mk_host_free((void *) stop_h_);
    }
    double seconds() const { return seconds_; }
    const WarmLoad & load() const { return load_; }
    // false once the load could not start or a launch of it failed (it stays off then)
    bool on() {
        std::lock_guard<std::mutex> lk(m_);
        return !failed_;
    }

    // (re)starts the window: the load runs until seconds() from now, or until pause()
    void arm() {
        std::lock_guard<std::mutex> lk(m_);
        if (failed_ || (!th_.joinable() && !start())) return;
        armed_ = true;
        until_ = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds_));
        cv_.notify_all();
    }

    // stops the load; returns once no warm kernel runs (the wait in microseconds). Every GPU call of the C API comes through
    // here first, so a device that does not finish the kernel ends the process here (wait_kernel), not in the engine's waits
    double pause() {
        std::unique_lock<std::mutex> lk(m_);
        armed_ = false;
        if (!inflight_) return 0.0;
        *stop_h_ = 1;
        const cudaEvent_t ev = ev_;
        lk.unlock();
        // spin on the event (the warm thread itself sleeps between its polls): no OS wake-up latency here. A query
        // that finds the kernel running is not an engine error: clear it, unless an error was already pending.
        const auto t0 = Clock::now();
        const cudaError_t before = cudaPeekAtLastError();
        wait_kernel(ev, 0.25, 0.0);
        if (before == cudaSuccess) cudaGetLastError();
        return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    }

  private:
    // Polls until the warm kernel recorded in ev has ended. After limit_ seconds the device or its driver is stuck (a
    // kernel takes on_ms at most): the watchdog's message and exit code 3, as Impl::wait_event. Past the first spin_s
    // seconds it sleeps between polls: 0.2 ms, or half of what is left of the kernel's ms (at most 5 ms)
    void wait_kernel(cudaEvent_t ev, double spin_s, double ms) {
        mkwd::WaitClock wc(limit_);
        for (;;) {
            const bool over = limit_ > 0.0 && wc.over(); // (before the query, as Impl::wait_event)
            if (cudaEventQuery(ev) != cudaErrorNotReady) return;
            if (over) {
                fprintf(stderr,
                        "[mk] watchdog: the GPU did not finish a keep-warm kernel within %g s. The device or its driver is stuck: "
                        "exiting with code 3.\n",
                        limit_);
                fflush(stdout);
                fflush(stderr);
                std::_Exit(3);
            }
            const double s = wc.poll();
            if (limit_ <= 0.0 || s <= spin_s) continue;
            const unsigned us = (unsigned) (1000.0 * std::max(0.2, std::min(5.0, (ms - 1000.0 * s) / 2.0)));
#ifdef _WIN32
            mk_win_sleep_us(us);
#else
            std::this_thread::sleep_for(std::chrono::microseconds(us));
#endif
        }
    }

    // CUDA resources and the thread, on the first arm (under m_); on a failure the warmer stays off
    bool start() {
        const cudaError_t before = cudaPeekAtLastError();
        int dev = 0;
        void * p = nullptr;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = mk_host_alloc(&p, sizeof(unsigned), cudaHostAllocMapped);
        if (e == cudaSuccess) {
            stop_h_ = static_cast<volatile unsigned *>(p);
            *stop_h_ = 0;
            e = cudaHostGetDevicePointer(reinterpret_cast<void **>(&stop_d_), p, 0);
        }
        if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming | cudaEventBlockingSync);
        if (e != cudaSuccess) {
            fprintf(stderr, "[mk] keep-warm: off (%s)\n", cudaGetErrorString(e));
            if (before == cudaSuccess) cudaGetLastError(); // (not an engine error)
            failed_ = true;
            return false;
        }
        try {
            th_ = std::thread([this, dev] { run(dev); });
        } catch (...) { // (no thread to be had: this runs inside a C API call, nothing may escape it)
            exc_what([](const char * w) { fprintf(stderr, "[mk] keep-warm: off (%s)\n", w); });
            failed_ = true;
            return false;
        }
        return true;
    }

    void run(int dev) {
        cudaSetDevice(dev);
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || armed_; });
            if (quit_) return;
            const auto now = Clock::now();
            if (now >= until_) { // the window is over: idle until the next arm
                armed_ = false;
                continue;
            }
            const double left = std::chrono::duration<double, std::milli>(until_ - now).count(), ms = std::min(load_.on_ms, left);
            *stop_h_ = 0;
            int e = MKEngine::warm_launch(st_, stop_d_, ms, load_.blocks, load_.threads, load_.spin);
            if (e == 0) e = (int) cudaEventRecord(ev_, st_);
            if (e != 0) {
                fprintf(stderr, "[mk] keep-warm: off (%s)\n", cudaGetErrorString((cudaError_t) e));
                failed_ = true;
                armed_ = false;
                return;
            }
            inflight_ = true; // (launched and recorded under m_: pause() either sees this or stops the next launch)
            lk.unlock();
            if (limit_ > 0.0) {
                wait_kernel(ev_, 0.0, ms);
                if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError(); // (a poll's: the next launch reports its own)
            } else {
                cudaEventSynchronize(ev_);
            }
            lk.lock();
            inflight_ = false;
            if (load_.off_ms > 0.0)
                cv_.wait_for(lk, std::chrono::duration<double, std::milli>(load_.off_ms), [&] { return quit_ || !armed_; });
        }
    }

    const double seconds_;
    const WarmLoad load_;
    const double limit_;
    std::mutex m_;
    std::condition_variable cv_;
    std::thread th_;
    bool quit_ = false, armed_ = false, inflight_ = false, failed_ = false;
    Clock::time_point until_{};
    volatile unsigned * stop_h_ = nullptr; // host-mapped stop word (stop_d_: its device address)
    unsigned * stop_d_ = nullptr;
    cudaStream_t st_ = nullptr;
    cudaEvent_t ev_ = nullptr;
};

struct Handle {
    MKEngine * eng = nullptr;
    llama_model * lm = nullptr;
    const llama_vocab * vocab = nullptr;
    Warmer * warm = nullptr; // MK_KEEP_WARM_S > 0
    // mk_step_ahead launched the cycle after the one whose tokens it returned: it runs (or has ended by itself) until the
    // next step takes its tokens or ahead_end drains it. ahead_bad: that launch failed, with ahead_err, and the sequence is
    // undefined: the caller had its tokens, so the next call reports it
    bool ahead = false, ahead_bad = false;
    std::string ahead_err;
};

// a part of a step alone, for the scope
struct StepOp {
    explicit StepOp(int op) { mkstep::op() = op; }
    ~StepOp() { mkstep::op() = mkstep::STEP; }
};

// The reset after a CUDA error failed too: the error repeats after it was cleared (mk_cuda_fail's test for a sticky
// one), and a later retry would run calls a caller planned against the pre-error sequence() on an emptied engine.
[[noreturn]] void reset_failed(const char * why) {
    fprintf(stderr, "[mk] the reset after a CUDA error failed too (%s): exiting with code 4\n", why);
    fflush(stdout);
    fflush(stderr);
    std::_Exit(4);
}

// after a CUDA error on the engine's own sequence, which it leaves undefined: the next prompt is prefilled in full
void own_reset(Handle * h) {
    try {
        if (h->eng->side_active()) h->eng->side_drop(); // (a side request's kept sequence goes too: never restored over an undefined state)
        else h->eng->reset();
    } catch (const std::exception & e) {
        reset_failed(e.what());
    } catch (...) {
        reset_failed("unknown exception");
    }
}

// the end of the cycle that runs ahead (h->ahead): its tokens join the sequence, uncounted. A failure resets the sequence
// here (not every caller runs under guarded) and is the caller's error
void ahead_end(Handle * h) {
    const bool bad = h->ahead_bad;
    h->ahead = h->ahead_bad = false;
    try {
        if (bad) throw MKCudaError(h->ahead_err);
        const StepOp drain(mkstep::DRAIN);
        std::vector<int> v;
        h->eng->step(v);
    } catch (...) {
        own_reset(h);
        throw;
    }
}

// the engine of hp, after stopping the keep-warm load
MKEngine * cool_engine(void * hp) {
    auto * h = static_cast<Handle *>(hp);
    if (h->warm) h->warm->pause();
    return h->eng;
}

// the engine of hp with the GPU idle: every call that runs GPU work gets it through here (a step itself: cool_engine)
MKEngine * gpu_engine(void * hp) {
    MKEngine * e = cool_engine(hp);
    auto * h = static_cast<Handle *>(hp);
    if (h->ahead) ahead_end(h);
    return e;
}

// Runs an engine call; an exception becomes -1 with mk_last_error(). A CUDA failure (MKCudaError: the engine
// threw instead of exiting) leaves the sequence state undefined, so the engine is reset: the next prompt is
// prefilled in full. (Sticky CUDA errors never get here: the engine exits with code 4, as when that reset fails.)
template <class F> int guarded(void * hp, F f, MKEngine * (*engine)(void *) = gpu_engine) {
    try {
        return f(engine(hp));
    } catch (const MKCudaError & e) {
        set_err(e.what());
        own_reset(static_cast<Handle *>(hp));
        return -1;
    } catch (const MKCancelled & e) { // (mk_cancel; the engine's sequence and state agree: no reset)
        set_err(e.what());
        return -2;
    } catch (...) {
        set_err();
        return -1;
    }
}

// guarded for a call that prefills: mk_cancel's flag ends with the call, also when its arguments are refused before the
// engine's prefill, which clears it too, runs
template <class F> int guarded_prefill(void * hp, F f) {
    return guarded(hp, [&](MKEngine * e) {
        struct ClearCancel {
            MKEngine * e;
            ~ClearCancel() { e->cancel(false); }
        } clear_cancel{e};
        return f(e);
    });
}

// before a call that only reads what a cycle moves (the sequence, its committed position): the cycle that runs ahead, if
// any, ends. False: it failed and the sequence is reset (mk_last_error)
bool settled(void * hp) {
    return !static_cast<Handle *>(hp)->ahead || guarded(hp, [](MKEngine *) { return 0; }) == 0;
}

// guarded for a call that only copies: the keep-warm load goes on beside it (a cycle that runs ahead ends first)
template <class F> int beside_warm(void * hp, F f) {
    if (!settled(hp)) return -1;
    try {
        return f(static_cast<Handle *>(hp)->eng);
    } catch (...) {
        return guarded(hp, [](MKEngine *) -> int { throw; });
    }
}

// a caller's array of n ints (n <= 0: none; a null array of n > 0 is refused)
std::vector<int> vec(const int * p, int n) {
    if (n > 0 && !p) throw std::runtime_error("a null array of " + std::to_string(n) + " items");
    return n > 0 ? std::vector<int>(p, p + n) : std::vector<int>();
}

// a caller's array for the n values a call gives back (n <= 0: none): a null one is refused before the call does anything,
// as what the engine did would be lost
void need(const void * p, int n, const char * what) {
    if (n > 0 && !p) throw std::runtime_error(std::string("a null array for ") + what);
}

// tokens fed into a running reply, from position len on, for the engine's prefill
struct Feed {
    Feed(const std::vector<int> & v, int len) {
        if (v.empty()) throw std::runtime_error("no tokens to feed");
        mkfeed::toks() = &v;
        mkfeed::len() = len;
    }
    ~Feed() { mkfeed::toks() = nullptr; }
};

// f()'s result; an exception (bad_alloc of a result, a mutex's system_error, ...) becomes `fail` with mk_last_error
template <class R, class F> R caught(R fail, F f) {
    try {
        return f();
    } catch (...) {
        set_err();
        return fail;
    }
}

// libllama's tokenizer calls throw (std::out_of_range for an id outside the vocabulary, bad_alloc): INT_MIN, which is
// also llama_tokenize's own error value, with mk_last_error
template <class F> int vocab_call(F f) {
    try {
        return f();
    } catch (...) {
        set_err();
        return INT_MIN;
    }
}
}

extern "C" {

const char * mk_last_error() { return g_err.c_str(); }

// mtp: the MTP layer's source (MKEngine's mtp): NULL / "" the model file (or MK_NO_MTP / MK_MTP), a GGUF path, "none"
void * mk_new_mtp(const char * model, int ctx, int n_draft, const char * draft_vocab, int kv_mode, const char * mtp) {
    Handle * h = nullptr;
    VocabLog vlog; // (outside the try: a load that throws shows what it logged too)
    try {
        if (!model) throw std::runtime_error("mk_new: a null model path");
        h = new Handle;
        {
            struct Restore {
                ~Restore() { llama_log_set(nullptr, nullptr); } // (libllama's default logger after the load)
            } restore;
            // the tokenizer (libllama, vocab only) loads on a thread next to the engine, as the CLI's (MK_VOCAB_SERIAL=1:
            // before it); the thread ends before the logger goes back or the engine's error leaves (vj before restore)
            struct VJoin {
                std::thread t;
                ~VJoin() {
                    if (t.joinable()) t.join();
                }
            } vj;
            llama_log_set(vocab_log, &vlog);
            auto load_vocab = [h, model] {
                llama_backend_init();
                llama_model_params mp = llama_model_default_params();
                mp.vocab_only = true;
                h->lm = llama_model_load_from_file(model, mp);
            };
            if (mkenv::env_int("MK_VOCAB_SERIAL", 0) != 0) {
                load_vocab();
                if (!h->lm) throw std::runtime_error("failed to load the vocabulary");
            } else {
                vj.t = std::thread(load_vocab);
            }
            h->eng = new MKEngine(model, ctx, n_draft, draft_vocab ? draft_vocab : "", kv_mode, mtp ? mtp : "");
        }
        if (!h->lm) throw std::runtime_error("failed to load the vocabulary");
        h->vocab = llama_model_get_vocab(h->lm);
        // keep-warm (MK_KEEP_WARM_S seconds, default 120; 0 = off): armed by mk_keep_warm only
        const char * ks = getenv("MK_KEEP_WARM_S");
        const double sec = mkenv::env_num("MK_KEEP_WARM_S", 120.0);
        WarmLoad load;
        if (!parse_load(getenv("MK_KEEP_WARM_LOAD"), load))
            fprintf(stderr, "[mk] keep-warm: MK_KEEP_WARM_LOAD '%s' ignored (blocks,threads,on_ms,off_ms,spin)\n",
                    getenv("MK_KEEP_WARM_LOAD"));
        if (sec > 0.0) {
            h->warm = new Warmer(sec, load, mkwd::limit_long(mkwd::limit_env())); // (the engine's wd_long)
            if (mk_verbose())
                fprintf(stderr, "[mk] keep-warm: %g s after each request (MK_KEEP_WARM_S; 0 = off), %d x %d threads, %g ms on / %g ms off%s\n",
                        h->warm->seconds(), load.blocks, load.threads, load.on_ms, load.off_ms, load.spin ? ", spinning" : "");
        } else if (mk_verbose()) {
            fprintf(stderr, "[mk] keep-warm: off (MK_KEEP_WARM_S=%s)\n", ks);
        }
        return h;
    } catch (...) {
        set_err();
        if (!h || !h->lm) fputs(vlog.held.c_str(), stderr); // (the vocabulary load failed: its whole log)
        if (h) { // (what was made before the failure, in mk_free's order)
            delete h->warm;
            delete h->eng;
            if (h->lm) llama_model_free(h->lm);
            delete h;
        }
        return nullptr;
    }
}

void * mk_new(const char * model, int ctx, int n_draft, const char * draft_vocab, int kv_mode) {
    return mk_new_mtp(model, ctx, n_draft, draft_vocab, kv_mode, nullptr);
}

// open-jet's mk_new2: kv_ctx > 0 = the engine's own sequence's positions (parallel slots hold their own; ctx then only
// bounds what the caller expects of a slot)
void * mk_new2(const char * model, int ctx, int n_draft, const char * draft_vocab, int kv_mode, int kv_ctx) {
    return mk_new_mtp(model, kv_ctx > 0 ? kv_ctx : ctx, n_draft, draft_vocab, kv_mode, nullptr);
}

// ---- parallel slots (open-jet's slot API; MKEngine::slots_open) ----
// A CUDA error (-1) fails the slots the call ran on: mk_slot_prefill / mk_slots_step(_mixed) refuse them (-1) until
// mk_slot_begin2 starts them from scratch (reused 0); the engine's own sequence is not reset.
// n slots of ctx positions each (0: the most that fit); returns ctx (a slot's positions), or -1
int mk_slots_open2(void * hp, int n, int ctx, int seg_tokens) {
    try {
        return gpu_engine(hp)->slots_open(n, ctx, seg_tokens);
    } catch (...) {
        set_err();
        return -1;
    }
}
int mk_slots_open(void * hp, int n, int ctx) { return mk_slots_open2(hp, n, ctx, 0); }

// slot <- the prompt (temp 0: greedy), reusing what it can: returns the reused count (or -1); mk_slot_prefill feeds the rest.
// share_len: how many of its tokens other prompts begin with too (0: not known), pin: ignored
// (MK_EXACT: a bit-exact follow-up needs two calls, see MKEngine::slot_begin in qwen38_mk.h)
int mk_slot_begin2(void * hp, int slot, const int * toks, int n, float temp, float top_p, int top_k, float min_p, unsigned long long seed,
                   int share_len, int pin) {
    try {
        return gpu_engine(hp)->slot_begin(slot, vec(toks, n), temp, top_p, top_k, min_p, seed, share_len, pin != 0);
    } catch (...) {
        set_err();
        return -1;
    }
}
int mk_slot_begin(void * hp, int slot, const int * toks, int n, float temp, float top_p, int top_k, float min_p, unsigned long long seed) {
    return mk_slot_begin2(hp, slot, toks, n, temp, top_p, top_k, min_p, seed, 0, 0);
}

// what mk_slot_begin2 would reuse of this prompt in the slot (or -1): host state only, no device work
int mk_slot_match(void * hp, int slot, const int * toks, int n) {
    try {
        return static_cast<Handle *>(hp)->eng->slot_match(slot, vec(toks, n));
    } catch (...) {
        set_err();
        return -1;
    }
}

// feeds up to budget prompt tokens: returns how many remain (0: ready to step; -1: error; -2: mk_cancel stopped it, the
// rest from the sequence's end on is queued again)
int mk_slot_prefill(void * hp, int slot, int budget) {
    try {
        return gpu_engine(hp)->slot_prefill(slot, budget);
    } catch (const MKCancelled & e) {
        set_err(e.what());
        return -2;
    } catch (...) {
        set_err();
        return -1;
    }
}

// mk_feed for the slot's running reply; its next token comes from the next mk_slots_step, as a prompt's first one: 0, or -1
int mk_slot_feed(void * hp, int slot, int len, const int * toks, int n) {
    try {
        const std::vector<int> v = vec(toks, n);
        const Feed feed(v, len);
        return gpu_engine(hp)->slot_prefill(slot, n);
    } catch (...) {
        set_err();
        return -1;
    }
}

// one step of the n slots: out[i * per + j] = the j-th token slot i emitted, counts[i] how many (0: its context is full);
// a slot listed twice, or one that could emit more than per tokens, fails the call (-1) before anything runs
static void slots_out(const std::vector<std::vector<int>> & em, int n, int * out, int per, int * counts) {
    for (int i = 0; i < n; i++) // (the engine refuses such a step before it runs, Impl::slots_fit: a last check before the copy)
        if ((int) em[i].size() > per)
            throw std::runtime_error("mk_slots_step: a slot emitted " + std::to_string(em[i].size()) + " tokens, the buffer holds " +
                                     std::to_string(per) + " per slot");
    for (int i = 0; i < n; i++) {
        counts[i] = (int) em[i].size();
        for (int j = 0; j < counts[i]; j++) out[i * per + j] = em[i][j];
    }
}
int mk_slots_step(void * hp, const int * slots, int n, int * out, int per, int * counts) {
    try {
        need(out, n, "the slots' tokens");
        need(counts, n, "the slots' counts");
        slots_out(gpu_engine(hp)->slots_step(vec(slots, n), per), n, out, per, counts);
        return 0;
    } catch (...) {
        set_err();
        return -1;
    }
}

// the next budget tokens of slot pslot's prompt, then mk_slots_step (a failed chunk steps nothing); *remain <- the
// prompt tokens left (-1: the chunk was refused, failed or stopped by mk_cancel, which may leave a part of it fed), whether
// the step after the chunk works or not
int mk_slots_step_mixed(void * hp, int pslot, int budget, const int * slots, int n, int * out, int per, int * counts, int * remain) {
    int rem = -1, r = 0;
    try {
        need(out, n, "the slots' tokens");
        need(counts, n, "the slots' counts");
        slots_out(gpu_engine(hp)->slots_step_mixed(pslot, budget, vec(slots, n), rem, per), n, out, per, counts);
    } catch (...) {
        set_err();
        r = -1;
        if (rem < 0) static_cast<Handle *>(hp)->eng->cancel(false); // (no chunk: mk_cancel's flag was for this one)
    }
    if (remain) *remain = rem;
    return r;
}

// the slot's decode cycles, drafted and accepted tokens since mk_slots_open2 (0, or -1 for no such slot or a null counter;
// long: 32 bits on Windows)
int mk_slot_stats(void * hp, int slot, long * cycles, long * drafted, long * accepted) {
    try {
        for (const long * p : {cycles, drafted, accepted}) need(p, 1, "a slot's counter");
        const MKStats s = static_cast<Handle *>(hp)->eng->slot_stats(slot); // (host counters: no GPU work)
        *cycles = (long) s.cycles;
        *drafted = (long) s.drafted;
        *accepted = (long) s.accepted;
        return 0;
    } catch (...) {
        set_err();
        return -1;
    }
}

// the slot's sequence -> out (up to cap); returns its length (the server reads it after a cancelled mk_slot_prefill)
int mk_slot_sequence(void * hp, int slot, int * out, int cap) {
    try {
        const auto s = gpu_engine(hp)->slot_sequence(slot); // (lane_in may put another slot away: device waits)
        if (out)
            for (int i = 0; i < std::min(cap, (int) s.size()); i++) out[i] = s[i];
        return (int) s.size();
    } catch (...) {
        set_err();
        return -1;
    }
}

// 1: the engine has an MTP layer (drafting), 0: plain decoding (depth 0)
int mk_has_mtp(void * hp) {
    return caught(-1, [&] { return static_cast<Handle *>(hp)->eng->has_mtp() ? 1 : 0; });
}

// (NULL: nothing, as free(NULL))
void mk_free(void * hp) {
    if (!hp) return;
    caught(0, [&] {
        auto * h = static_cast<Handle *>(hp);
        delete h->warm; // (stops its thread before the engine goes)
        delete h->eng;  // (the destructor does not throw)
        llama_model_free(h->lm);
        delete h;
        return 0;
    });
}

// chat template stored in the GGUF (tokenizer.chat_template); returns its length, copies up to cap (-1: none, or an
// error with mk_last_error)
int mk_chat_template(void * hp, char * buf, int cap) {
    try {
        auto * h = static_cast<Handle *>(hp);
        const char * t = llama_model_chat_template(h->lm, nullptr);
        if (!t) return -1;
        const int n = (int) strlen(t);
        if (buf && cap > 0) memcpy(buf, t, std::min(n, cap));
        return n;
    } catch (...) {
        set_err();
        return -1;
    }
}

// text -> token ids (special tokens such as <|im_start|> parsed); returns the count (negative: -needed; INT_MIN: error)
int mk_tokenize(void * hp, const char * text, int len, int * out, int cap) {
    auto * h = static_cast<Handle *>(hp);
    return vocab_call([&] {
        need(text, len, "the text");
        need(out, cap, "the tokens");
        return llama_tokenize(h->vocab, text, len, out, cap, false, true);
    });
}

// mk_tokenize with llama_tokenize's flags: add_special: the vocabulary's BOS / EOS where it adds them; parse_special: the
// text of control tokens (<|im_start|>, <|im_end|>, ...) becomes those tokens, else it is plain text (user-defined tokens
// such as <think> are matched either way, as in llama.cpp and Hugging Face tokenizers)
int mk_tokenize2(void * hp, const char * text, int len, int * out, int cap, int add_special, int parse_special) {
    auto * h = static_cast<Handle *>(hp);
    return vocab_call([&] {
        need(text, len, "the text");
        need(out, cap, "the tokens");
        return llama_tokenize(h->vocab, text, len, out, cap, add_special != 0, parse_special != 0);
    });
}

// a token's llama_token_attr bits (LLAMA_TOKEN_ATTR_CONTROL 8, _USER_DEFINED 16, _UNKNOWN 1, ...; the control and unknown
// ones are what parse_special decides on); -1 for an id outside the vocabulary
int mk_token_attr(void * hp, int tok) {
    return caught(-1, [&] {
        const llama_vocab * vocab = static_cast<Handle *>(hp)->vocab;
        if (tok < 0 || tok >= llama_vocab_n_tokens(vocab)) return -1;
        return (int) llama_vocab_get_attr(vocab, tok);
    });
}

// token -> its bytes (special tokens rendered as text); returns the byte count (INT_MIN: an id outside the vocabulary)
int mk_piece(void * hp, int tok, char * buf, int cap) {
    auto * h = static_cast<Handle *>(hp);
    return vocab_call([&] {
        need(buf, cap, "the token's bytes");
        return llama_token_to_piece(h->vocab, tok, buf, cap, 0, true);
    });
}

int mk_is_eog(void * hp, int tok) {
    return caught(-1, [&] { return llama_vocab_is_eog(static_cast<Handle *>(hp)->vocab, tok) ? 1 : 0; });
}

// the vocabulary's size: valid token ids are 0 .. n - 1
int mk_n_vocab(void * hp) {
    return caught(-1, [&] { return (int) llama_vocab_n_tokens(static_cast<Handle *>(hp)->vocab); });
}

int mk_set_sampling(void * hp, float temp, float top_p, int top_k, float min_p, unsigned long long seed) {
    try {
        static_cast<Handle *>(hp)->eng->set_sampling(temp, top_p, top_k, min_p, seed);
        return 0;
    } catch (...) {
        set_err();
        return -1;
    }
}

// presence / frequency penalty (MKEngine::set_penalty: the engine's own sequence, never the slots); returns 0, or -1
int mk_set_penalty(void * hp, float presence, float frequency) {
    try {
        gpu_engine(hp)->set_penalty(presence, frequency); // (its counts are allocated at load)
        return 0;
    } catch (...) {
        set_err();
        return -1;
    }
}

// draft-depth policy "key=value,..." (MKEngine::set_policy); returns 0, or -1 on a bad spec
int mk_set_policy(void * hp, const char * spec) {
    try { // (dq4= copies to the draft head's constants: drafts only, the sequence needs no reset after a failure)
        gpu_engine(hp)->set_policy(spec ? spec : "");
        return 0;
    } catch (...) {
        set_err();
        return -1;
    }
}

// appends tokens to the sequence; returns the first generated token (negative on error)
int mk_prefill(void * hp, const int * toks, int n) {
    return guarded_prefill(hp, [&](MKEngine * e) { return e->prefill(vec(toks, n)); });
}

// mk_prefill with the rewind checkpoint saved at absolute position ck_at (inside this prompt) instead of its end
int mk_prefill_ck(void * hp, const int * toks, int n, int ck_at) {
    return guarded_prefill(hp, [&](MKEngine * e) { return e->prefill(vec(toks, n), ck_at); });
}

// mk_prefill with checkpoints at the absolute positions cks[0..ncks) (ck_exact: the one kept exact, or -1;
// MKEngine::prefill(tokens, cks, ck_exact))
int mk_prefill_cks(void * hp, const int * toks, int n, const int * cks, int ncks, int ck_exact) {
    return guarded_prefill(hp, [&](MKEngine * e) {
        return e->prefill(vec(toks, n), vec(cks, ncks), ck_exact);
    });
}

// mk_prefill_cks with nimg images: image i covers the absolute positions pos[i] .. pos[i] + nx[i] * ny[i] - 1 with the
// rows embd[i] ([nx[i] * ny[i]][mk_n_embd()] fp32); MKEngine::prefill(tokens, cks, ck_exact, images)
int mk_prefill_img(void * hp, const int * toks, int n, const int * cks, int ncks, int ck_exact, const int * pos,
                   const int * nx, const int * ny, const float * const * embd, int nimg) {
    return guarded_prefill(hp, [&](MKEngine * e) {
        if (nimg > 0 && (!pos || !nx || !ny || !embd)) throw std::runtime_error("mk_prefill_img: a null image array");
        std::vector<MKImage> im;
        for (int i = 0; i < nimg; i++) im.push_back({pos[i], nx[i], ny[i], embd[i]});
        return e->prefill(vec(toks, n), vec(cks, ncks), ck_exact, im);
    });
}

// goes on in the running reply with the caller's tokens in place of the model's: drops what was emitted past len positions
// (as mk_truncate), appends toks and returns the token the model goes on with. Not a new prompt: the decode kernel's rows
// (the same bits at every draft depth), the reply's penalty counts, no checkpoint
int mk_feed(void * hp, int len, const int * toks, int n) {
    return guarded_prefill(hp, [&](MKEngine * e) {
        const std::vector<int> v = vec(toks, n);
        const Feed feed(v, len);
        e->truncate(len);
        return e->prefill(v);
    });
}

// width of an image row (the model's embedding size)
int mk_n_embd() { return MKEngine::n_embd(); }

// on 1: a prefill running on another thread (or the next one) stops at its next chunk boundary and returns -2, with the
// sequence at that boundary under MK_EXACT (from the scan grid), else back at the newest checkpoint it neither saved nor evicted
// (MKEngine::cancel; a host flag, no GPU work, never waits); 0 clears it (every prefill clears it when it returns). The
// server calls it when the client disconnects during a long prompt.
int mk_cancel(void * hp, int on) {
    return caught(-1, [&] {
        static_cast<Handle *>(hp)->eng->cancel(on != 0);
        return 0;
    });
}

// progress of a prefill running on another thread: *done of the *total prompt positions of its batched part
// (MKEngine::prefill_progress; host counters, never waits). The server shows it while a long prompt is processed.
void mk_prefill_progress(void * hp, int * done, int * total) {
    caught(0, [&] {
        int d = 0, t = 0;
        static_cast<Handle *>(hp)->eng->prefill_progress(&d, &t);
        if (done) *done = d;
        if (total) *total = t;
        return 0;
    });
}

// mk_step, and with left > 0 the launch of the next cycle behind it, for a reply that may still take `left` tokens: only
// when this one leaves room for more and none of its tokens ends the reply. Nothing of that launch is an error of this call,
// whose tokens the caller gets: one that cannot be made is met again by the next step, a CUDA error is thrown there
int mk_step_ahead(void * hp, int * out, int cap, int left) {
    return guarded(hp, [&](MKEngine * e) {
        auto * h = static_cast<Handle *>(hp);
        need(out, 1, "the step's tokens");
        if (cap < e->n_draft() + 1)
            throw std::runtime_error("mk_step: the buffer holds " + std::to_string(cap) + " tokens, a step writes up to n_draft + 1 = " +
                                     std::to_string(e->n_draft() + 1));
        if (h->ahead_bad) ahead_end(h); // (throws)
        h->ahead = false;
        std::vector<int> v;
        e->step(v); // (the cycle that runs ahead, else one from here)
        const int n = (int) v.size();
        if (n > cap) throw std::runtime_error("mk_step: " + std::to_string(n) + " tokens, the buffer holds " + std::to_string(cap));
        for (int i = 0; i < n; i++) out[i] = v[i];
        if (n >= left || std::any_of(v.begin(), v.end(), [&](int t) { return llama_vocab_is_eog(h->vocab, t); })) return n;
        try {
            const StepOp start(mkstep::START);
            e->step(v);
            h->ahead = true;
        } catch (const MKCudaError & x) {
            h->ahead = h->ahead_bad = true;
            try {
                h->ahead_err = x.what();
            } catch (...) { // (no memory for the text)
                h->ahead_err.clear();
            }
        } catch (...) { // (nothing was launched: the context is full, no host memory)
        }
        return n;
    }, cool_engine);
}

// one decode cycle; writes 1..n_draft+1 tokens; returns the count (negative on error; a smaller cap: before the step runs)
int mk_step(void * hp, int * out, int cap) { return mk_step_ahead(hp, out, cap, 0); }

// the cycle mk_step_ahead left running ends, its tokens in the sequence but in no reply: 0 (also when none runs), or -1:
// it failed, and the sequence is reset
int mk_step_finish(void * hp) { return settled(hp) ? 0 : -1; }

// (an error is only visible through mk_last_error)
void mk_reset(void * hp) {
    guarded(hp, [](MKEngine * e) {
        e->reset();
        return 0;
    });
}

int mk_truncate(void * hp, int len) {
    return guarded(hp, [&](MKEngine * e) {
        e->truncate(len);
        return 0;
    });
}

// copies the sequence so far (up to cap tokens); returns its length (-1: error)
int mk_sequence(void * hp, int * out, int cap) {
    if (!settled(hp)) return -1;
    return caught(-1, [&] {
        const auto & s = static_cast<Handle *>(hp)->eng->sequence();
        const int n = (int) s.size();
        if (out)
            for (int i = 0; i < std::min(n, cap); i++) out[i] = s[i];
        return n;
    });
}

int mk_committed(void * hp) {
    if (!settled(hp)) return -1;
    return caught(-1, [&] { return static_cast<Handle *>(hp)->eng->committed(); });
}
int mk_checkpoint_pos(void * hp) {
    return caught(-1, [&] { return static_cast<Handle *>(hp)->eng->checkpoint_pos(); });
}
int mk_rewind_to_checkpoint(void * hp) {
    return guarded(hp, [](MKEngine * e) { return e->rewind_to_checkpoint() ? 0 : -1; });
}
// positions of the checkpoints (ascending, up to cap); returns their count (-1: error)
int mk_checkpoints(void * hp, int * out, int cap) {
    return caught(-1, [&] {
        const auto v = static_cast<Handle *>(hp)->eng->checkpoints();
        if (out)
            for (int i = 0; i < std::min((int) v.size(), cap); i++) out[i] = v[i];
        return (int) v.size();
    });
}
// restores the checkpoint at pos: 0, or -1 (none there)
int mk_rewind_to(void * hp, int pos) {
    return guarded(hp, [&](MKEngine * e) { return e->rewind_to(pos) ? 0 : -1; });
}
// pins the checkpoints at the positions pos[0..n) (each: the last one in (P - 32, P], now or as the next prefill saves
// it; MKEngine::ck_pin): never evicted, parked with the sequence; n = 0 pins nothing new. Returns how many were pinned
// now (-1 error)
int mk_ck_pin(void * hp, const int * pos, int n) {
    try { // (host bookkeeping only: no GPU work)
        return static_cast<Handle *>(hp)->eng->ck_pin(vec(pos, n));
    } catch (...) {
        set_err();
        return -1;
    }
}
// positions of the pinned checkpoints (ascending, up to cap); returns their count (-1: error)
int mk_ck_pinned(void * hp, int * out, int cap) {
    return caught(-1, [&] {
        const auto v = static_cast<Handle *>(hp)->eng->ck_pinned();
        if (out)
            for (int i = 0; i < std::min((int) v.size(), cap); i++) out[i] = v[i];
        return (int) v.size();
    });
}
// 1 if the engine runs MK_EXACT (exact reuse: restore a checkpoint instead of appending to decoded rows)
int mk_exact(void * hp) {
    return caught(-1, [&] { return static_cast<Handle *>(hp)->eng->exact() ? 1 : 0; });
}
// test helper: MKEngine::state_digest into out (up to cap words); returns the word count (negative on error)
int mk_state_digest(void * hp, unsigned long long * out, int cap) {
    return guarded(hp, [&](MKEngine * e) {
        const auto v = e->state_digest();
        if (out)
            for (int i = 0; i < std::min((int) v.size(), cap); i++) out[i] = v[i];
        return (int) v.size();
    });
}

// test helper: mk_state_digest of a parallel slot's sequence
int mk_slot_digest(void * hp, int slot, unsigned long long * out, int cap) {
    return guarded(hp, [&](MKEngine * e) {
        const auto v = e->slot_digest(slot);
        if (out)
            for (int i = 0; i < std::min((int) v.size(), cap); i++) out[i] = v[i];
        return (int) v.size();
    });
}

// test helper: the draft vocabulary the engine's next launch drafts from (MKEngine::draft_vocab, which fails when the
// device's rows are not the host's), into out (up to cap ids); returns the id count (0: a full-vocabulary draft head)
int mk_draft_vocab(void * hp, int * out, int cap) {
    return guarded(hp, [&](MKEngine * e) {
        const auto v = e->draft_vocab();
        if (out)
            for (int i = 0; i < std::min((int) v.size(), cap); i++) out[i] = v[i];
        return (int) v.size();
    });
}

// test helper: MKEngine::last_cycle (info: 37 words; conf, rows, props may be null); returns 0
int mk_last_cycle(void * hp, int * info, float * conf, float * rows, float * props) {
    return guarded(hp, [&](MKEngine * e) {
        e->last_cycle(info, conf, rows, props);
        return 0;
    });
}

// ---- conversation state in host memory (MKEngine::store_budget, side_begin, park; see qwen38_mk.h) ----
// host store budget in bytes (0: off; the default); returns 0
int mk_store_budget(void * hp, long long bytes) {
    return guarded(hp, [&](MKEngine * e) {
        e->store_budget((size_t) std::max(bytes, 0LL));
        return 0;
    });
}
// allocates host-store chunks now until `bytes` are free (within the budget); returns 0
int mk_store_reserve(void * hp, long long bytes) {
    return guarded(hp, [&](MKEngine * e) {
        e->store_reserve((size_t) std::max(bytes, 0LL));
        return 0;
    });
}
// out[0..9]: budget, allocated, used bytes, parked entries, the last side_end / park / unpark's bytes and microseconds,
// the side request's copy-out microseconds, bytes per KV token, the last side_end_park's park of the side request's
// conversation: bytes and microseconds; returns the count written (up to cap)
int mk_store_info(void * hp, long long * out, int cap) {
    return caught(-1, [&] {
        const MKEngine * e = static_cast<Handle *>(hp)->eng;
        const MKEngine::StoreInfo s = e->store_info();
        size_t pt, rings, state, ck;
        e->kv_sizes(&pt, &rings, &state, &ck);
        const long long v[] = {(long long) s.budget, (long long) s.allocated, (long long) s.used, s.parked, (long long) s.last_bytes,
                               (long long) (s.last_ms * 1000.0), (long long) (s.side_ms * 1000.0), (long long) pt,
                               (long long) s.side_park_bytes, (long long) (s.side_park_ms * 1000.0)};
        const int n = out ? std::max(0, std::min(cap, (int) (sizeof v / sizeof v[0]))) : 0;
        for (int i = 0; i < n; i++) out[i] = v[i];
        return n;
    });
}
// bytes: per KV token, the window rings, the recurrent state, one checkpoint (MKEngine::kv_sizes)
void mk_kv_sizes(void * hp, long long * per_token, long long * rings, long long * state, long long * checkpoint) {
    caught(0, [&] {
        size_t a, b, c, d;
        static_cast<Handle *>(hp)->eng->kv_sizes(&a, &b, &c, &d);
        if (per_token) *per_token = (long long) a;
        if (rings) *rings = (long long) b;
        if (state) *state = (long long) c;
        if (checkpoint) *checkpoint = (long long) d;
        return 0;
    });
}
// side request: 0 started, 1 no room in the host store (nothing changed), -1 error
int mk_side_begin(void * hp) {
    return guarded(hp, [](MKEngine * e) { return e->side_begin() ? 0 : 1; });
}
// 1 the kept sequence is back, 0 it was dropped (the store ran full; the engine is reset), -1 error (dropped too).
// Then (as after mk_side_unpark, mk_unpark) continue with a prefill: mk_step right away only where qwen38_mk.h
// says (park)
int mk_side_end(void * hp) {
    return guarded(hp, [](MKEngine * e) { return e->side_end(); });
}
// mk_side_end, with the side request's own conversation parked first (as mk_park(max_checkpoints)): *id its entry (0:
// not parked: empty, or no room). 1 the kept sequence is back; 0 it was lost (the store ran full during the side
// request): the side request's conversation stays as the engine's sequence; -1 error (a CUDA error drops both)
int mk_side_end_park(void * hp, int max_checkpoints, int * id) {
    int pid = 0; // (id may be null: the entry's id is then not wanted)
    const int r = guarded(hp, [&](MKEngine * e) { return e->side_end_park(max_checkpoints, &pid); });
    if (id) *id = pid;
    return r;
}
// right after mk_side_begin: the side request continues parked conversation id (the engine becomes it, the entry is
// freed; the kept sequence stays aside): 0, 1 (no room in the store: nothing changed), -1 (no such entry / error: the side
// request is still empty; a CUDA error drops both)
int mk_side_unpark(void * hp, int id) {
    return guarded(hp, [&](MKEngine * e) {
        const int r = e->side_unpark(id);
        if (r < 0) g_err = "no parked conversation " + std::to_string(id);
        return r < 0 ? -1 : r == 1 ? 0 : 1;
    });
}
int mk_side_drop(void * hp) {
    return guarded(hp, [](MKEngine * e) {
        e->side_drop();
        return 0;
    });
}
int mk_side_active(void * hp) {
    return caught(-1, [&] { return static_cast<Handle *>(hp)->eng->side_active() ? 1 : 0; });
}
// parks a snapshot of the sequence (its newest max_checkpoints checkpoints and, if max_checkpoints > 0, the pinned ones):
// its id (> 0), 0 (empty sequence), -3 (no room in the store), -1 error
int mk_park(void * hp, int max_checkpoints) {
    return guarded(hp, [&](MKEngine * e) {
        const int id = e->park(max_checkpoints);
        return id < 0 ? -3 : id;
    });
}
// the engine becomes parked conversation id (entry freed): 0, or -1 (no such entry / error); then a prefill
// (mk_side_end)
int mk_unpark(void * hp, int id) {
    return guarded(hp, [&](MKEngine * e) {
        if (e->unpark(id)) return 0;
        g_err = "no parked conversation " + std::to_string(id);
        return -1;
    });
}
int mk_park_drop(void * hp, int id) {
    return guarded(hp, [&](MKEngine * e) { return e->park_drop(id) ? 0 : -1; });
}
// (-1: error)
long long mk_park_need(void * hp, int max_checkpoints) {
    if (!settled(hp)) return -1;
    return caught(-1LL, [&] { return (long long) static_cast<Handle *>(hp)->eng->park_need(max_checkpoints); });
}

// ---- a conversation's state in the caller's buffers (qwen38_mk_c.h; MKEngine::keep_*) ----
int mk_keep_desc(void * hp, char * buf, int cap) {
    return beside_warm(hp, [&](MKEngine * e) {
        const std::string s = e->keep_desc();
        if (buf && cap > 0) memcpy(buf, s.data(), std::min(s.size(), (size_t) cap));
        return (int) s.size();
    });
}
int mk_keep_rows(void * hp, int id, int a, int b, char * buf, int cap) {
    return beside_warm(hp, [&](MKEngine * e) { return e->keep_rows(id, a, b, buf, cap); });
}
int mk_keep_ck(void * hp, int id, int pos, char * buf, int cap, int * mtp_valid) {
    return beside_warm(hp, [&](MKEngine * e) { return e->keep_ck(id, pos, buf, cap, mtp_valid); });
}
int mk_keep_spans(void * hp, int id, int * out, int cap) {
    return beside_warm(hp, [&](MKEngine * e) {
        const auto v = e->keep_spans(id);
        if (out)
            for (int i = 0; i < std::min((int) v.size(), cap); i++) out[i] = v[i];
        return (int) v.size();
    });
}
int mk_keep_put_rows(void * hp, int a, int b, int upto, const char * buf, int n) {
    return guarded(hp, [&](MKEngine * e) {
        e->keep_put_rows(a, b, upto, buf, n);
        return 0;
    });
}
int mk_keep_put(void * hp, const int * toks, int n, const int * spans, int nspans, int mtp_valid, const char * ck, int nck) {
    return guarded(hp, [&](MKEngine * e) {
        if (nspans < 0 || nspans > INT_MAX / 3) throw std::runtime_error("mk_keep_put: the number of images");
        e->keep_put(vec(toks, n), vec(spans, 3 * nspans), mtp_valid, ck, nck);
        return 0;
    });
}

// the GPU's memory, every program's use counted: 0, or -1
int mk_device_mem(void * hp, long long * free_bytes, long long * total_bytes) {
    (void) hp;
    return caught(-1, [&] {
        size_t fr = 0, tot = 0;
        bool nvml = false;
        const cudaError_t e = mkmem::device_free(fr, tot, nvml);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if (free_bytes) *free_bytes = (long long) fr;
        if (total_bytes) *total_bytes = (long long) tot;
        return 0;
    });
}
// the GPU's name (cudaDeviceProp): its length, up to cap bytes copied (-1: error)
int mk_device_name(void * hp, char * buf, int cap) {
    (void) hp;
    return caught(-1, [&] {
        int dev = 0;
        cudaDeviceProp prop;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaGetDeviceProperties(&prop, dev);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        const int n = (int) strlen(prop.name);
        if (buf && cap > 0) memcpy(buf, prop.name, std::min(n, cap));
        return n;
    });
}

// keep-warm (MK_KEEP_WARM_S): on 1 (re)starts the window now (the server: once ready and after every request), 0 stops
// the load now. Returns the window in seconds (0: off, also when the load could not start or failed).
double mk_keep_warm(void * hp, int on) {
    return caught(0.0, [&] {
        auto * h = static_cast<Handle *>(hp);
        if (!h->warm) return 0.0;
        if (on) settled(hp); // (else the load's first call would meet, and take for its own, an error of the cycle that runs)
        if (on) h->warm->arm();
        else h->warm->pause();
        return h->warm->on() ? h->warm->seconds() : 0.0;
    });
}

// (each may be null: not wanted; long: 32 bits on Windows; mk_stats2 has the 64-bit counts)
void mk_stats(void * hp, long * cycles, long * drafted, long * accepted) {
    caught(0, [&] {
        const auto & s = static_cast<Handle *>(hp)->eng->stats;
        if (cycles) *cycles = (long) s.cycles;
        if (drafted) *drafted = (long) s.drafted;
        if (accepted) *accepted = (long) s.accepted;
        return 0;
    });
}

// out[0..10]: the engine's own sequence's decode cycles, drafted tokens, accepted drafts, the last step's tokens verified,
// its drafts for the next step, its accepted drafts, the page-locked host bytes of the process (mk_host_pinned), the
// lookup cycles, their drafts, those accepted, the cycles that verified more than 8 tokens; returns the count written (up
// to cap). Host values only, no GPU work and no wait: callable from any thread (the server's /props reads it from an
// HTTP thread), the counters then as a step running meanwhile has them. A cycle that runs ahead (mk_step_ahead) is not
// ended here: it is not in the counters before a step hands out its tokens
int mk_stats2(void * hp, long long * out, int cap) {
    return caught(-1, [&] {
        const MKStats & s = static_cast<Handle *>(hp)->eng->stats;
        const long long v[] = {s.cycles, s.drafted, s.accepted, s.last_T, s.last_nd, s.last_acc, (long long) mk_host_pinned(),
                               s.cp_cycles, s.cp_drafted, s.cp_accepted, s.wide};
        const int n = out ? std::max(0, std::min(cap, (int) (sizeof v / sizeof v[0]))) : 0;
        for (int i = 0; i < n; i++) out[i] = v[i];
        return n;
    });
}

// the library's build as JSON: {"commit", "flags" (the engine's MKFLAGS), "cuda" (the runtime it was built against),
// "maxd" (a number: MKEngine::maxd, the most tokens of one decode verify pass, which the server's reply reserve follows),
// "arch" (nvcc's GPU architectures, when nvcc says)} for the server's /props; commit and flags are "unknown" when the
// build did not write mk_build_info.h
const char * mk_build_info() {
    return caught(static_cast<const char *>("{}"), [] { // ("{}": the string could not be made)
        static const std::string s = [] {
            std::string j = "{\"commit\": \"" MK_BUILD_COMMIT "\", \"flags\": \"" MK_BUILD_FLAGS "\", \"cuda\": \"" +
                            std::to_string(CUDART_VERSION / 1000) + "." + std::to_string(CUDART_VERSION % 1000 / 10) + "\"";
            j += ", \"maxd\": " + std::to_string(MKEngine::maxd());
#ifdef __CUDA_ARCH_LIST__
            j += ", \"arch\": \"" MK_STR(__CUDA_ARCH_LIST__) "\"";
#endif
            return j + "}";
        }();
        return s.c_str();
    });
}

// QWEN38_MK_API_VERSION of qwen38_mk_c.h as this library was built (the server refuses another one)
int mk_api_version() { return QWEN38_MK_API_VERSION; }

} // extern "C"
