"""The decode steps' error paths without a GPU, cut out of the sources into a small library (a C++ compiler on PATH) around the
Impl members they use. A host failure after a launch (no memory for the sequence or a draft list) is an MKCudaError, so the
C API resets the sequence and a batched step fails every slot it ran on, the ones whose turn did not come too (engine_impl.h's
after_launch and lanes_call, the ends of step_end and lanes_step). MKEngine::slot_begin refuses a prompt that does not fit, or
bad sampling values, before anything of the slot changes. A launch without a finite logit clears the activations' scales,
which a later batched pass reads for the rows that no slot owns (launch_failed). An exception that leaves pf_run between a
side stream's launch and its join puts stream 0 behind that stream (SideJoin). A slot call that fails on a device which
refuses new calls too ends the process with code 4 (sticky_check)."""
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
constexpr int MAXD = 8, RMAX = 16, TOPK_MAX = 32, MODE_DECODE = 0;
struct float2 { float x, y; };
struct uint2 { unsigned x, y; };
struct MKCudaError : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKCancelled : std::runtime_error { using std::runtime_error::runtime_error; };
struct MKStats { long long cycles = 0, drafted = 0, accepted = 0; };
struct Ctl { int n = 0, dn_c = 0, n_out = 0, out[MAXD] = {}, n_acc = 0, nd_prod = 0; };
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorNotReady = 600 };
static int dev_errs = 0, busy = 0, queries = 0; // (the next calls' errors; the stream has work left; cudaStreamQuery calls)
static cudaError_t last_err = 0;
static cudaError_t cudaStreamQuery(int) {
    queries++;
    if (dev_errs > 0) return dev_errs--, last_err = 999;
    return last_err = busy ? cudaErrorNotReady : cudaSuccess;
}
static cudaError_t cudaGetLastError() {
    const cudaError_t e = last_err;
    last_err = 0;
    return e;
}
typedef int cudaStream_t, cudaEvent_t;
static std::string calls; // (the event calls: "r<event>@<stream>", "w<event>@<stream>")
static cudaError_t ev_call(char what, cudaEvent_t e, cudaStream_t s) {
    calls += what + std::to_string(e) + "@" + std::to_string(s) + " ";
    return last_err = dev_errs > 0 ? dev_errs--, 999 : cudaSuccess;
}
static cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { return ev_call('r', e, s); }
static cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) { return ev_call('w', e, s); }
static const char * cudaGetErrorString(cudaError_t) { return "unknown"; }
static cudaError_t cudaMemset(void * p, int v, size_t n) { return memset(p, v, n), cudaSuccess; }
#define CK(x) do { if ((x) != 0) throw MKCudaError("a failed call"); } while (0)
@ERRS@
struct Exit { int code; };
[[noreturn]] static void mkt_exit(int code) { throw Exit{code}; }
static void check_ids(const std::vector<int> &, size_t) {}
@FEED@
struct MKEngine {
    struct Impl {
        struct CkSlot { int pos = -1; };
        struct Lane {
            std::vector<int> seq, prompt, pend;
            Ctl hctl{};
            Ctl eg{};
            Ctl * ctl_eg_host = nullptr;
            int nd_avail = 0, ndraft = 0, last_acc = 0, first = -1;
            bool all_acc = false, dead = false;
            int save[2] = {0, 0};
            std::vector<CkSlot> ck;
            std::string dead_why;
            MKStats stats;
        };
        std::vector<Lane> lanes;
        std::vector<CkSlot> ck;
        std::vector<int> seq;
        Ctl hctl{};
        int ctx = 100, slot_depth = 0, cp_k = 0, nd_avail = 0, last_acc = 0;
        bool exact = true, all_acc = false, stale_replay = false, err_mtp_warned = false;
        float temp = 0.f;
        int err_host[2] = {0, 0};
        struct QBuf { uint2 * meta; float * ssq; int U; };
        struct { QBuf qo, qn; } hb{};
        struct { int cmin = 0, cmiss = 0, cmax = 0; } pol;
        struct { void backoff(int, int, int, int, int) {} } cix;
        float2 * cand_pin = nullptr;
        int cand_rows = 0;
        int fail_at = 0, adds = 0; // (dv_reply's call that has no memory)
        void dv_reply(const int *, size_t, const float2 *, int) {
            if (++adds == fail_at) throw std::bad_alloc();
        }
        void dv_lane_reply(Lane &, const int * t, size_t n, const float2 * c, int T) { dv_reply(t, n, c, T); }
        void ctl_fetch(Ctl & c) { c = next; }
        Ctl next{};
        void lane_in(int k) {
            if (k < 0 || k >= (int) lanes.size()) throw std::runtime_error("no slot");
        }
        Lane & lane_ok(int k) {
            if (k < 0 || k >= (int) lanes.size() || lanes[k].dead) throw std::runtime_error("no such slot, or it failed");
            return lanes[k];
        }
        struct { int v = 0; void store(int x) { v = x; } } pf_cancel; // (no atomic: mkt_open assigns the Impl)
        bool pf_mid = false;
        int fill_fail = 0; // (a chunk's prefill: 1 no memory before it, 2 no memory before it changed anything, 3 it fails on the device)
        int live = -1; // (every slot's state is in its Lane here)
        size_t slot_chunk(int k, int budget) const;
        int slot_resume(int k, const std::vector<int> & toks) const;
        struct SharePick { int pos = 0, most = 0; } lent; // (which one: tests/test_slot_share.py)
        SharePick share_pick(int, const std::vector<int> &) const { return lent; }
        void share_take(const SharePick & p, const std::vector<int> & toks) { seq.assign(toks.begin(), toks.begin() + p.pos), hctl.dn_c = p.pos; }
        int save_fail = 0; // (the start's own checkpoint: 1 no memory for its place, 2 its copies fail, 3 the slot has no place)
        int ck_find(int pos) const {
            for (size_t i = 0; i < ck.size(); i++)
                if (ck[i].pos == pos) return (int) i;
            return -1;
        }
        std::vector<int> ck_assign(const std::vector<int> & want, int keep, int E) {
            if (save_fail == 1) throw std::bad_alloc();
            if (want.size() != 1 || want[0] != keep || keep != E || hctl.dn_c != keep) abort();
            if (save_fail == 3) return {-1};
            ck.push_back({});
            return {(int) ck.size() - 1};
        }
        void ck_save_end(int si, bool rings) {
            if (!rings) abort();
            if (save_fail == 2) throw MKCudaError("the save");
            ck.at(si).pos = hctl.dn_c;
        }
        void share_plan(int, int, int, int) {}
        struct ShareLend {
            std::vector<int> at;
            ShareLend(Impl & I, const std::vector<int> &, const int (&)[2], int, int) {
                if (I.fill_fail == 1) throw std::bad_alloc();
            }
        };
        void lane_fed(int k) const {
            if (!lanes[k].pend.empty()) throw std::runtime_error("its prompt is not fully prefilled");
        }
        void lane_out_nothrow() noexcept {}
        void lane_dead(int k, const std::string & why);
        void launch_failed();
        void sticky_check();
        cudaStream_t pf_s2 = 0, pf_s3 = 0;
        cudaEvent_t pf_e1 = 11, pf_e2 = 12;
@SIDE@;
@CALL@
@AFTER@
        // the ends of step_end (a launch of T rows that asked for nd drafts has run) and of lanes_step (lanes ks)
        void solo_end(std::vector<int> & out, int T, int nd) {
            Ctl & c = hctl;
@SOLO@);
        }
        std::vector<std::vector<int>> lanes_end(const std::vector<int> & ks) {
            const int nl = (int) ks.size();
            std::vector<std::vector<int>> out(nl);
            const std::vector<int> li(nl, 0), nd(nl, 3), Ti(nl, 4);
            struct Launch {
                struct Lane { int T = 4, r0 = 0; float temp = 0.f; } ln[1];
            } L;
@BATCH@);
            return out;
        }
        // launch's and lanes_step's MK_PROFILE lines, once their launch has run, with no memory for the stamps
        bool profiling = true;
        void prof_collect(int) { throw std::bad_alloc(); }
        void prof_solo(int mode, int T) {
@PROFS@
        }
        void prof_batch() {
@PROFB@
        }
    };
    Impl * p_;
    int slot_begin(int slot, const std::vector<int> & toks, float temp, float top_p, int top_k, float min_p, unsigned long long seed,
                   int share_len, bool pin);
    int slot_prefill(int slot, int budget);
    int prefill(const std::vector<int> & toks, int = -1) { return p_->seq.insert(p_->seq.end(), toks.begin(), toks.end()), 5; }
    int prefill(const std::vector<int> & toks, const std::vector<int> &, int ck_exact) {
        if (p_->fill_fail == 2) throw std::bad_alloc();
        if (p_->fill_fail == 3) throw MKCudaError("the prefill");
        return prefill(toks, ck_exact);
    }
    void set_sampling(float temp, float, int top_k, float, unsigned long long) {
        if (temp > 0.f && top_k <= 0) throw std::runtime_error("sampling needs 1 <= top_k");
        p_->temp = temp;
    }
    void reset() { p_->seq.clear(), p_->hctl = Ctl{}; }
    void truncate(int len) { p_->seq.resize(len); }
    bool rewind_to(int pos) { return truncate(pos), true; }
};
@DEAD@
@FAILED@
@STICKY@
@GUARD@
@BEGIN@
@FILL@
static MKEngine::Impl I;
static MKEngine E{&I};
static std::string msg;
static std::vector<uint2> META;
// f's end: 0 returned, 1 std::runtime_error, 2 MKCudaError, 3 std::bad_alloc, 100 + the exit code
template <class F> static int run(F f) {
    try {
        f();
        return 0;
    } catch (const Exit & e) {
        return 100 + e.code;
    } catch (const MKCudaError & e) {
        return msg = e.what(), 2;
    } catch (const std::bad_alloc &) {
        return 3;
    } catch (const std::runtime_error & e) {
        return msg = e.what(), 1;
    }
}
EXPORT const char * mkt_msg() { return msg.c_str(); }
// n lanes after their prompts (10 tokens, committed to 10, the first token still to be emitted), 3 tokens queued on each
EXPORT void mkt_open(int n) {
    I = MKEngine::Impl{};
    I.lanes.resize(n);
    for (auto & l : I.lanes) {
        l.seq.assign(11, 5), l.prompt.assign(10, 5), l.pend.assign(3, 6), l.first = 42;
        l.hctl.n = l.hctl.dn_c = 10;
        l.eg = l.hctl;
        l.eg.n = 12, l.eg.n_out = 2, l.eg.out[0] = 7, l.eg.out[1] = 8, l.eg.n_acc = 1, l.eg.nd_prod = 3;
        l.ctl_eg_host = &l.eg;
    }
    dev_errs = busy = queries = last_err = 0;
}
// the end of a step (solo; lanes: a batched one of the n lanes) whose dv_reply number fail_at has no memory (0: none)
EXPORT int mkt_solo(int fail_at) {
    I.fail_at = fail_at, I.adds = 0;
    I.next = Ctl{}, I.next.n_out = 1;
    std::vector<int> out;
    return run([&] { I.solo_end(out, 4, 3); });
}
EXPORT int mkt_batch(int n, int fail_at) {
    I.fail_at = fail_at, I.adds = 0;
    std::vector<int> ks;
    for (int k = 0; k < n; k++) ks.push_back(k);
    return run([&] { I.lanes_call(ks, [&] { I.lanes_end(ks); }); });
}
EXPORT int mkt_prof(int batch) { return run([&] { batch ? I.prof_batch() : I.prof_solo(MODE_DECODE, 4); }); }
EXPORT int mkt_call(int cuda, int errs, int stream_busy) { // a slot call that throws, on a device whose next errs calls fail
    dev_errs = errs, busy = stream_busy, queries = 0;
    return run([&] {
        I.lanes_call({0}, [&] {
            if (cuda) throw MKCudaError("the call");
            throw std::runtime_error("the call");
        });
    });
}
// pf_run's guard over a call that returns (fail 0) or throws, on a device whose next errs calls fail
EXPORT int mkt_side(int s2, int s3, int fail, int errs) {
    I = MKEngine::Impl{};
    I.pf_s2 = s2, I.pf_s3 = s3, dev_errs = errs, last_err = 0;
    calls.clear();
    return run([&] {
        MKEngine::Impl::SideJoin side_join{I};
        if (fail) throw std::bad_alloc();
    });
}
EXPORT const char * mkt_calls() { return calls.c_str(); }
EXPORT int mkt_queries() { return queries; }
EXPORT int mkt_last_err() { return last_err; }
EXPORT int mkt_begin(int slot, int n, float temp, int top_k) {
    I.seq = slot < (int) I.lanes.size() ? I.lanes[slot].seq : std::vector<int>();
    return run([&] { E.slot_begin(slot, std::vector<int>(n, 5), temp, 1.f, top_k, 0.f, 0, 0, false); });
}
// slot 0, whose sequence is the first `have` tokens of its prompt so far (as a cancelled prefill leaves it), begins one of n tokens; a
// checkpoint lent at `lent` (0: none), the slot's own at `own` (0: none): its end; *at: the slot's newest checkpoint, *left: tokens queued
EXPORT int mkt_start(int have, int n, int lent, int own, int exact, int fail, int * at, int * left) {
    mkt_open(1);
    auto & l = I.lanes[0];
    l.seq.assign(have, 5), l.prompt.assign(92, 5), l.hctl.n = l.hctl.dn_c = have;
    I.seq = l.seq, I.hctl = l.hctl;
    if (own) l.ck.push_back({own}), I.ck.push_back({own});
    I.lent.pos = lent, I.exact = exact, I.save_fail = fail;
    const int r = run([&] { E.slot_begin(0, std::vector<int>(n, 5), 0.f, 1.f, 0, 0.f, 0, 0, false); });
    *at = -1;
    for (const auto & c : I.ck) *at = std::max(*at, c.pos);
    *left = (int) l.pend.size();
    return r;
}
// slot_prefill with the cancel flag set before it: its end, or -1 when the flag is still set
EXPORT int mkt_fill(int slot, int budget) {
    I.pf_cancel.store(1);
    const int r = run([&] { E.slot_prefill(slot, budget); });
    return I.pf_cancel.v ? -1 : r;
}
// a chunk of slot 0's prompt whose prefill fails (Impl::fill_fail)
EXPORT int mkt_chunk(int budget, int fail) {
    I.fill_fail = fail;
    const int r = run([&] { E.slot_prefill(0, budget); });
    I.fill_fail = 0;
    return r;
}
// mk_slot_feed's slot_prefill: two tokens from position len on, once the prompt is fed and its first token handed out
EXPORT int mkt_feed(int slot, int len, int fed, int first) {
    auto & l = I.lanes[slot];
    if (fed) l.pend.clear();
    l.first = first;
    I.seq = l.seq;
    const std::vector<int> v(2, 9);
    mkfeed::toks() = &v, mkfeed::len() = len;
    const int r = run([&] { E.slot_prefill(slot, 2); });
    mkfeed::toks() = nullptr;
    return r ? r : 1000 * (int) I.seq.size() + l.first;
}
// lane k: 0 dead, 1 its first token, 2 queued tokens, 3 sequence length, 4 hctl.n, 5 the sampling temperature (x 100)
EXPORT int mkt_lane(int k, int what) {
    const auto & l = I.lanes[k];
    const int v[] = {l.dead, l.first, (int) l.pend.size(), (int) l.seq.size(), l.hctl.n, (int) (I.temp * 100)};
    return v[what];
}
// a launch's flags (err_host) with qo's and qn's scales and sums of squares all NaN: launch_failed's end; *left: those that are not zero
EXPORT int mkt_failed(int bad, int mtp, int * left) {
    META.assign((size_t) RMAX * (12 + 5), uint2{~0u, ~0u});
    std::vector<float> ssq(META.size(), NAN);
    I.hb.qo = {META.data(), ssq.data(), 12}, I.hb.qn = {META.data() + (size_t) RMAX * 12, ssq.data() + (size_t) RMAX * 12, 5};
    I.err_mtp_warned = true;
    I.err_host[0] = bad, I.err_host[1] = mtp;
    const int r = run([&] { I.launch_failed(); });
    *left = 0;
    for (const uint2 & m : META) *left += m.x || m.y;
    for (float s : ssq) *left += s != 0.f;
    return I.err_host[0] || I.err_host[1] ? -1 : r;
}
'''


def _src(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _cut(path, head, start=0):
    """the definition (or block) starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = _src(path)
    i = src.find("\n" + head, start)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_step_errors.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _macro(path, head):
    m = re.search(r"^" + re.escape(head) + r"(?:.*\\\n)*.*$", _src(path), re.M)
    if not m:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_step_errors.py")
    return m.group(0)


def _line(path, pattern):
    m = re.findall(pattern, _src(path), re.M)
    if len(m) != 1:
        raise LookupError(f"{path}: {pattern!r}: {len(m)} matches: update tests/test_step_errors.py")
    return m[0]


def _after(path, func):
    """the after_launch call at the end of func: `    after_launch([&] { ... }` without its closing parenthesis"""
    src = _src(path)
    i = src.index("\n" + func)
    if src.count("\n    after_launch([&] {", i, src.index("\n}\n", i)) != 1:
        raise LookupError(f"{path}: {func!r} has not one after_launch: update tests/test_step_errors.py")
    return _cut(path, "    after_launch([&] {", i)


def _tu():
    cuts = {
        "@CALL@": _cut("engine_impl.h", "    template <class F> void lanes_call("),
        "@SIDE@": _cut("engine_impl.h", "    struct SideJoin {"),
        "@AFTER@": _cut("engine_impl.h", "    template <class F> static void after_launch("),
        "@SOLO@": _after("engine.cu", "int MKEngine::Impl::step_end("),
        "@BATCH@": _after("lanes.cu", "std::vector<std::vector<int>> MKEngine::Impl::lanes_step("),
        "@PROFS@": _line("engine.cu", r"^    if \(profiling\b.*\bprof_collect\(T\).*$"),
        "@PROFB@": _line("lanes.cu", r"^    if \(profiling\b.*\bprof_collect\(0\).*$"),
        "@FEED@": _cut("engine.cu", "namespace mkfeed {"),
        "@DEAD@": _cut("lanes.cu", "void MKEngine::Impl::lane_dead("),
        "@FAILED@": _cut("engine.cu", "void MKEngine::Impl::launch_failed() {"),
        "@ERRS@": _line("mk_shared.cuh", r"^enum \{ ERR_LOGIT = .*$"),
        # (noexcept in the engine: the stand-in for the process's end is an exception)
        "@STICKY@": "#define _exit mkt_exit\n" + _cut("lanes.cu", "void MKEngine::Impl::sticky_check() ").replace(" noexcept {", " {", 1),
        "@GUARD@": _macro("lanes.cu", "#define MK_LANE_OUT()"),
        "@BEGIN@": _cut("lanes.cu", "int MKEngine::Impl::slot_resume(") + "\n" + _cut("lanes.cu", "int MKEngine::slot_begin("),
        "@FILL@": (_cut("lanes.cu", "size_t MKEngine::Impl::slot_chunk(") + "\n" + _cut("lanes.cu", "int MKEngine::slot_prefill(")),
    }
    t = TU
    for k, v in cuts.items():
        t = t.replace(k, v)
    return t


RUNTIME, CUDA, BAD_ALLOC, EXIT4 = 1, 2, 3, 104


class StepErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-steperr-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        src = Path(cls.dir, "steperr.cpp")
        src.write_text(_tu(), encoding="utf-8")
        lib = Path(cls.dir, "steperr.dll" if os.name == "nt" else "steperr.so")
        r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
        cls.L = ctypes.CDLL(str(lib))
        cls.addClassCleanup(unload, cls.L)
        cls.L.mkt_msg.restype = ctypes.c_char_p
        cls.L.mkt_calls.restype = ctypes.c_char_p
        cls.L.mkt_begin.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]

    def lane(self, k):
        return dict(zip(("dead", "first", "pend", "seq", "n", "temp"), (self.L.mkt_lane(k, w) for w in range(6))))

    # ---- after a launch ----
    def test_no_host_memory_after_a_launch_is_reported_as_a_failed_device_call(self):
        self.L.mkt_open(1)
        self.assertEqual(self.L.mkt_solo(0), 0)
        self.assertEqual(self.L.mkt_solo(1), CUDA)
        self.assertIn("needs a reset", self.L.mkt_msg().decode())

    def test_a_batched_step_that_fails_part_way_fails_every_slot(self):
        self.L.mkt_open(3)
        self.assertEqual(self.L.mkt_batch(3, 0), 0)
        self.assertEqual([self.lane(k)["dead"] for k in range(3)], [0, 0, 0])
        self.assertEqual([self.lane(k)["seq"] for k in range(3)], [13, 13, 13])
        for at in (1, 2, 3):
            self.L.mkt_open(3)
            self.assertEqual(self.L.mkt_batch(3, at), CUDA)
            self.assertEqual([self.lane(k)["dead"] for k in range(3)], [1, 1, 1], f"no memory at slot {at - 1}")

    def test_a_profiled_launch_without_memory_for_its_stamps_fails_as_one(self):
        self.L.mkt_open(1)
        self.assertEqual([self.L.mkt_prof(b) for b in (0, 1)], [CUDA, CUDA])

    # ---- slot_begin ----
    def test_a_refused_prompt_leaves_the_slot_as_it_was(self):
        for n, temp, top_k, what in ((93, 0.0, 0, "exceeds the slot's context"), (20, 0.5, 0, "top_k"), (93, 0.5, 0, "exceeds")):
            self.L.mkt_open(2)
            before = self.lane(1)
            self.assertEqual(self.L.mkt_begin(1, n, temp, top_k), RUNTIME)
            self.assertIn(what, self.L.mkt_msg().decode())
            self.assertEqual(self.lane(1), before)
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_begin(1, 92, 0.5, 4), 0)  # (the longest prompt that fits)
        self.assertEqual(self.lane(1), {"dead": 0, "first": -1, "pend": 92, "seq": 11, "n": 10, "temp": 50})

    def start(self, have, n, lent=0, own=0, exact=1, fail=0):
        at, left = ctypes.c_int(), ctypes.c_int()
        r = self.L.mkt_start(have, n, lent, own, exact, fail, ctypes.byref(at), ctypes.byref(left))
        return r, at.value, left.value

    def test_a_prompt_that_starts_at_its_last_grid_point_has_a_checkpoint_there(self):
        """its prefill saves none where it starts, and a lent one goes with its owner's next prompt"""
        self.assertEqual(self.start(0, 70, lent=64), (0, 64, 6))
        self.assertEqual(self.start(0, 65, lent=64), (0, 64, 1))
        self.assertEqual(self.start(64, 70), (0, 64, 6))  # (where a cancelled prefill stopped)
        self.assertEqual(self.start(64, 70, own=64), (0, 64, 6))
        self.assertEqual(self.start(0, 70, lent=32), (0, -1, 38))  # (the prefill passes 64 and saves it)
        self.assertEqual(self.start(64, 64), (0, -1, 64))  # (the last token is always fed, and the state is past the 32nd)
        self.assertEqual(self.start(0, 20), (0, -1, 20))
        self.assertEqual(self.start(64, 70, exact=0), (0, -1, 6))

    def test_a_start_whose_checkpoint_fails(self):
        self.assertEqual(self.start(0, 70, lent=64, fail=3), (0, -1, 6))  # (MK_SLOT_CK's memory ran out: none)
        self.assertEqual((self.start(0, 70, lent=64, fail=2)[0], self.lane(0)["dead"]), (CUDA, 1))
        self.assertEqual((self.start(0, 70, lent=64, fail=1)[0], self.lane(0)["dead"]), (BAD_ALLOC, 0))

    # ---- slot_prefill ----
    def test_a_cancel_ends_with_a_slot_prefill_that_feeds_nothing(self):
        self.L.mkt_open(2)
        self.assertEqual(self.L.mkt_fill(7, 5), RUNTIME)  # (no such slot)
        self.assertEqual(self.L.mkt_call(1, 0, 0), CUDA)  # (slot 0 fails)
        self.assertEqual(self.L.mkt_fill(0, 5), RUNTIME)
        self.assertEqual((self.lane(1)["pend"], self.L.mkt_fill(1, 0), self.lane(1)["pend"]), (3, 0, 0))  # (abandoned)
        self.assertEqual(self.L.mkt_fill(1, 5), 0)  # (nothing queued)

    def test_a_chunk_that_was_not_read_stays_queued(self):
        self.L.mkt_open(1)
        self.assertEqual(self.L.mkt_begin(0, 90, 0.0, 0), 0)
        n = self.lane(0)["pend"]
        for fail in (1, 2):
            self.assertEqual((self.L.mkt_chunk(32, fail), self.lane(0)["pend"], self.lane(0)["dead"]), (BAD_ALLOC, n, 0))
        self.assertEqual((self.L.mkt_chunk(32, 0), self.lane(0)["pend"] < n), (0, True))
        n = self.lane(0)["pend"]
        self.assertEqual((self.L.mkt_chunk(90, 2), self.lane(0)["pend"], self.lane(0)["first"]), (BAD_ALLOC, n, -1))  # (the last one)
        self.assertEqual((self.L.mkt_chunk(90, 0), self.lane(0)["pend"], self.lane(0)["first"]), (0, 0, 5))
        self.assertEqual(self.L.mkt_begin(0, 90, 0.0, 0), 0)
        self.assertEqual((self.L.mkt_chunk(32, 3), self.lane(0)["dead"]), (CUDA, 1))  # (the slot failed: its next prompt starts over)

    # ---- a feed into a slot's reply ----
    def test_a_feed_waits_for_the_prompt_and_its_first_token(self):
        self.L.mkt_open(1)
        self.assertEqual(self.L.mkt_feed(0, 8, 0, -1), RUNTIME)  # (tokens of the prompt still queued)
        self.assertIn(b"not fully prefilled", self.L.mkt_msg())
        self.assertEqual(self.L.mkt_feed(0, 8, 1, 42), RUNTIME)
        self.assertIn(b"first token is still to come", self.L.mkt_msg())
        self.assertEqual(self.L.mkt_feed(0, 8, 1, -1), 1000 * 10 + 5)  # (8 kept, 2 fed; the next step hands out its token)

    # ---- launch_failed ----
    def test_a_launch_without_a_finite_logit_clears_the_scales(self):
        left = ctypes.c_int()
        self.assertEqual(self.L.mkt_failed(1, 0, ctypes.byref(left)), CUDA)
        self.assertEqual(left.value, 0)
        self.assertEqual(self.L.mkt_failed(1, 1, ctypes.byref(left)), CUDA)
        self.assertEqual(left.value, 0)
        self.assertEqual(self.L.mkt_failed(0, 1, ctypes.byref(left)), 0)  # (the MTP's flag alone: a warning)
        self.assertEqual(left.value, 2 * 16 * (12 + 5))

    def test_a_launch_that_reached_the_other_kernel_is_named(self):
        left = ctypes.c_int()
        self.assertEqual(self.L.mkt_failed(2, 0, ctypes.byref(left)), CUDA)
        self.assertIn(b"the kernel of the other kind", self.L.mkt_msg())
        self.assertEqual(left.value, 2 * 16 * (12 + 5))  # (it ran nothing: nothing to clear)

    def test_the_scales_start_at_zero(self):
        # (MK_POISON fills every buffer with NaNs but those whose zeros are their initial value)
        for line in (r"hb\.qo = qbuf\(U_VD, DA_INIT0\);", r"hb\.qn = qbuf\(U_D, DA_INIT0\);",
                     r"q\.meta = dalloc<uint2>\(\(size_t\) RMAX \* U, meta_fill\);", r"q\.ssq = dalloc<float>\(\(size_t\) RMAX \* U, meta_fill\);"):
            self.assertRegex(_src("loader.cu"), r"(?m)^ *" + line)

    # ---- pf_run's side streams ----
    def test_an_exception_joins_the_prefills_side_streams(self):
        for s2, s3, want in ((2, 3, "r11@2 w11@0 r12@3 w12@0 "), (2, 0, "r11@2 w11@0 "), (0, 0, "")):
            self.assertEqual(self.L.mkt_side(s2, s3, 1, 0), BAD_ALLOC)
            self.assertEqual(self.L.mkt_calls().decode(), want)
            self.assertEqual(self.L.mkt_side(s2, s3, 0, 0), 0)  # (a prefill that ends has joined them)
            self.assertEqual(self.L.mkt_calls().decode(), "")
        self.assertEqual(self.L.mkt_side(2, 3, 1, 1000), BAD_ALLOC)  # (the first failure is the one that is reported)
        self.assertEqual(self.L.mkt_last_err(), 0)

    def test_the_guard_covers_every_side_launch(self):
        run = _cut("prefill_host.cu", "void MKEngine::Impl::pf_run(")
        self.assertEqual(run.count("\n    SideJoin side_join{*this};\n"), 1)
        self.assertLess(run.index("SideJoin side_join"), run.index("pf_s2"))

    # ---- sticky_check ----
    def test_a_device_that_refuses_every_call_ends_the_process(self):
        self.L.mkt_open(1)
        self.assertEqual(self.L.mkt_call(1, 1000, 0), EXIT4)

    def test_a_device_that_works_keeps_the_process(self):
        for errs, busy, queries in ((0, 0, 1), (0, 1, 1), (1, 0, 2), (1, 1, 2)):  # (errs 1: a late error of the failed call)
            self.L.mkt_open(1)
            self.assertEqual(self.L.mkt_call(1, errs, busy), CUDA)
            self.assertEqual(self.L.mkt_queries(), queries)
            self.assertEqual(self.L.mkt_last_err(), 0)
            self.assertEqual(self.lane(0)["dead"], 1)
        self.L.mkt_open(1)
        self.assertEqual(self.L.mkt_call(0, 1000, 0), RUNTIME)  # (a refusal: no device call)
        self.assertEqual((self.L.mkt_queries(), self.lane(0)["dead"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
