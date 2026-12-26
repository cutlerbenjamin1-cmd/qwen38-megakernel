"""The slot steps' check of the caller's buffer without a GPU: lanes.cu's slots_fit (mk_slots_step's per) with slots_step,
slots_step_mixed, slot_chunk, lane_fed and the rows a step verifies (lanes_T, lanes_tcap, lane_T, engine.cu's solo_T), cut out of the
sources into a small library (a C++ compiler on PATH) around the Impl members they read and a stand-in launch that accepts
every draft, the most a step can emit. A step is refused exactly when its buffer is smaller than that, before anything
changes, and the same call with a larger buffer then gives what it would have given: over random slots (drafts left,
partition boundaries, full contexts, first tokens still to come, a slot's state in the engine or in its lane, the deep
build), alone, batched and with a prompt chunk before the step. The rows are the ones the step rules give (the model here)."""
import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAXT, RMAX, BUCKET, NONE = 8, 16, 40, 2 ** 31 - 1  # (BUCKET: a short attention partition, so that many steps meet its end)

TU = EXPORT + r'''
#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#define MK_MAXD @MAXD@
constexpr int MAXT = @MAXT@, MAXD = MK_MAXD, RMAX = @RMAX@, ATT_BUCKET = @BUCKET@;
enum { TUNE_FDISC = 1, TUNE_ADISC = 2, TUNE_ALL = 7, LNF_BLOCK = 32, LNF_ALL = 63 }; // (Policy's default names them)
@CAP@
#define __host__
#define __device__
@SLOT@
struct Ctl { int n = 0, dn_c = 0, n_acc = 0, dsmp = 0; float dconf[MAXD] = {}; };
struct MKStats { long long cycles = 0, drafted = 0, accepted = 0; };
struct MKEngine {
    struct Impl {
        struct Lane {
            int ctx = 0, nd_avail = 0, ndraft = 0, first = -1;
            Ctl hctl{};
            std::vector<int> seq, pend;
            float smp_temp = 0.f;
            MKStats stats;
        };
@POL@ pol;
        std::vector<Lane> lanes;
        int live = -1, ctx = 1000, nd_avail = 9, ndraft = 9, slot_depth = 0; // (the own sequence's: a wrong lane's shows)
        Ctl hctl{};
        std::vector<int> seq;
        float smp_temp = 0.f;
        bool par_wide = false, exact = false, lane_quiet = false;
        int solo_T(const Ctl & c, int drafts, bool mtp, int made, float temp) const;
        static int lane_T(int n, int nda, int tcap);
        int lanes_tcap(int nl) const;
        std::vector<int> lanes_T(const std::vector<int> & ks) const;
        size_t slot_chunk(int k, int budget) const;
        void slots_fit(const std::vector<int> & slots, int pslot, int budget, int per) const;
        void lane_fed(int k) const;
        void lane_ok(int k) const { if (k < 0 || k >= (int) lanes.size()) throw std::runtime_error("no slot"); }
        void slots_ok(const std::vector<int> & s) const { for (int k : s) lane_ok(k); }
        template <class F> void lanes_call(const std::vector<int> &, F f) { f(); }
        void swap(Lane & l) {
            std::swap(ctx, l.ctx), std::swap(nd_avail, l.nd_avail), std::swap(ndraft, l.ndraft), std::swap(hctl, l.hctl);
            std::swap(seq, l.seq), std::swap(smp_temp, l.smp_temp);
        }
        void lane_out_nothrow() noexcept {
            if (live >= 0) swap(lanes[live]);
            live = -1;
        }
        void lane_in(int k, bool = true) {
            if (live == k) return;
            lane_out_nothrow();
            swap(lanes[k]);
            live = k;
        }
        // the launches: T rows verified, every draft accepted
        static std::vector<int> emit(Ctl & c, std::vector<int> & s, int T) {
            c.n_acc = T - 1, c.dn_c = c.n + 1, c.n += T;
            s.insert(s.end(), (size_t) T, 7);
            return std::vector<int>((size_t) T, 7);
        }
        int step_live(std::vector<int> & out) {
            const int T = solo_T(hctl, nd_avail, true, ndraft, smp_temp);
            out = emit(hctl, seq, T);
            return T;
        }
        std::vector<std::vector<int>> lanes_step(const std::vector<int> & ks) {
            lane_out_nothrow();
            std::vector<std::vector<int>> out(ks.size());
            std::vector<size_t> go;
            for (size_t i = 0; i < ks.size(); i++)
                if (lanes[ks[i]].hctl.n + MAXD + 2 < lanes[ks[i]].ctx) go.push_back(i);
            if (go.size() == 1) {
                lane_in(ks[go[0]]);
                step_live(out[go[0]]);
                return out;
            }
            const std::vector<int> T = lanes_T(ks);
            int rows = 0;
            for (int t : T) rows += lane_slot(t);
            if (rows > (par_wide ? RMAX : MAXT)) abort(); // (more than the pass holds)
            for (size_t i : go) {
                Lane & l = lanes[ks[i]];
                out[i] = emit(l.hctl, l.seq, T[i]);
            }
            return out;
        }
    };
    Impl * p_;
    int slot_prefill(int k, int budget) { // (as the engine's: a chunk of the queued prompt, the first token at its end)
        Impl & I = *p_;
        I.lane_in(k);
        Impl::Lane & L = I.lanes[k];
        if (budget <= 0) L.pend.clear();
        if (L.pend.empty()) return 0;
        const size_t n = I.slot_chunk(k, budget);
        L.pend.erase(L.pend.begin(), L.pend.begin() + n);
        I.seq.insert(I.seq.end(), n, 7);
        I.hctl.n = I.hctl.dn_c = (int) I.seq.size();
        if (L.pend.empty()) L.first = 5, I.seq.push_back(5);
        return (int) L.pend.size();
    }
    std::vector<std::vector<int>> slots_step(const std::vector<int> & slots, int per);
    std::vector<std::vector<int>> slots_step_mixed(int pslot, int budget, const std::vector<int> & slots, int & remain, int per);
};
@FUNCS@
static MKEngine::Impl I;
static MKEngine E{&I};
static std::string msg, text;
EXPORT void mkt_open(int n, int par_wide, int exact, float tier) {
    I = MKEngine::Impl{};
    I.lanes.resize((size_t) n);
    I.par_wide = par_wide != 0, I.exact = exact != 0, I.pol.tier = tier;
}
// slot k at position n of ctx with nda drafts from a launch asked for nd, temperature temp, dsmp and dconf as the last launch
// left them; first: the prompt's token still to be emitted; pend: prompt tokens queued (then n of them are fed)
EXPORT void mkt_slot(int k, int n, int ctx, int nda, int nd, int first, int pend, float temp, int dsmp, const float * dconf) {
    auto & l = I.lanes[k];
    l.ctx = ctx, l.nd_avail = nda, l.ndraft = nd, l.first = first, l.smp_temp = temp;
    l.hctl.n = n, l.hctl.dn_c = n, l.hctl.dsmp = dsmp;
    std::copy(dconf, dconf + MAXD, l.hctl.dconf);
    l.seq.assign((size_t) n + (pend ? 0 : 1), 3);
    l.pend.assign((size_t) pend, 4);
}
EXPORT void mkt_rows(int ldeal, int lwide, float lwmin) { I.pol.ldeal = ldeal, I.pol.lwide = lwide, I.pol.lwmin = lwmin; }
EXPORT void mkt_live(int k) { k < 0 ? I.lane_out_nothrow() : I.lane_in(k); }
// every slot's state, wherever it is now
EXPORT const char * mkt_state() {
    text.clear();
    for (int k = 0; k < (int) I.lanes.size(); k++) {
        const auto & l = I.lanes[k];
        const bool on = I.live == k;
        const Ctl & c = on ? I.hctl : l.hctl;
        for (int v : {c.n, c.dn_c, (int) (on ? I.seq : l.seq).size(), on ? I.nd_avail : l.nd_avail, (int) l.pend.size(), l.first, (int) l.stats.cycles})
            text += std::to_string(v) + " ";
        text += "| ";
    }
    return text.c_str();
}
// slots_step (pslot < 0) or slots_step_mixed with room for per tokens a slot: counts[i] <- slot i's; 0, or 1 an error (msg)
EXPORT int mkt_step(int pslot, int budget, const int * slots, int n, int per, int * counts, int * remain) {
    *remain = -1;
    int r = 0;
    try {
        const std::vector<int> s(slots, slots + n);
        const auto em = pslot < 0 ? E.slots_step(s, per) : E.slots_step_mixed(pslot, budget, s, *remain, per);
        for (int i = 0; i < n; i++) counts[i] = (int) em[i].size();
    } catch (const std::runtime_error & e) {
        msg = e.what(), r = 1;
    }
    return r;
}
EXPORT const char * mkt_msg() { return msg.c_str(); }
'''


def _cut(path, head):
    """the definition starting at the line `head` begins in ROOT / path, through its body's closing brace"""
    src = (ROOT / path).read_text(encoding="utf-8")
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_slot_buffers.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{path}: {head!r}: no closing brace")


def _macro(path, head):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    i = next((i for i, ln in enumerate(lines) if ln.startswith(head)), None)
    if i is None:
        raise LookupError(f"{path}: {head!r} not found: the source changed, update tests/test_slot_buffers.py")
    j = i
    while lines[j].rstrip().endswith("\\"):
        j += 1
    return "\n".join(lines[i:j + 1])


STEP = "std::vector<std::vector<int>> MKEngine::slots_step("
MIXED = "std::vector<std::vector<int>> MKEngine::slots_step_mixed("


def _tu(maxd):
    funcs = [_cut("engine.cu", "int MKEngine::Impl::solo_T(")]
    funcs += [_cut("lanes.cu", h) for h in ("int MKEngine::Impl::lanes_tcap(", "int MKEngine::Impl::lane_T(",
                                            "std::vector<int> MKEngine::Impl::lanes_T(", "void MKEngine::Impl::lane_fed(",
                                            "size_t MKEngine::Impl::slot_chunk(", "void MKEngine::Impl::slots_fit(")]
    funcs += [_macro("lanes.cu", "#define MK_LANE_OUT()"), _cut("lanes.cu", STEP), _cut("lanes.cu", MIXED)]
    return (TU.replace("@MAXD@", str(maxd)).replace("@MAXT@", str(MAXT)).replace("@RMAX@", str(RMAX)).replace("@BUCKET@", str(BUCKET))
            .replace("@CAP@", _cut("mk_shared.cuh", "inline int att_cap_T("))
            .replace("@SLOT@", _cut("mk_shared.cuh", "__host__ __device__ constexpr int lane_slot("))
            .replace("@POL@", _cut("engine_impl.h", "    struct Policy {"))
            .replace("@FUNCS@", "\n".join(funcs)))


# ---- the step rules (every draft accepted: a slot emits as many tokens as its launch verifies) ----
def cap(n, t):
    return min(t, BUCKET * ((n + BUCKET) // BUCKET) - n)


def solo_rows(maxd, tier, s):
    t = cap(s["n"], 1 + s["nda"])
    if maxd > MAXT and t > MAXT and tier > 0:
        p, e = 1.0, 0.0
        if s["dsmp"] and s["temp"] > 0:
            for k in range(MAXT):
                p *= s["dconf"][k]
            for _ in range(MAXT - 1, s["nd"]):
                e += p
                p *= s["dconf"][MAXT - 1]
        else:
            for k in range(t - 1):
                p *= s["dconf"][k]
                e += p if k >= MAXT - 1 else 0.0
        t = t if e >= tier else MAXT
    if t > MAXT and cap(s["n"], maxd) < maxd:
        t = MAXT
    return 5 if t > 5 and cap(s["n"], MAXT) < MAXT else t


def tokens(maxd, wide, tier, slots, listed, deal=0, deep=0, least=1.0):
    """{slot: the most tokens it can emit} of a step of the listed slots (none with prompt tokens queued). deal, deep, least:
    the policy's ldeal, lwide, lwmin"""
    out = {k: 1 for k in listed if slots[k]["first"] >= 0}
    dec = [k for k in listed if slots[k]["first"] < 0]
    go = [k for k in dec if slots[k]["n"] + maxd + 2 < slots[k]["ctx"]]
    if len(go) == 1:
        out[go[0]] = solo_rows(maxd, tier, slots[go[0]])
    elif go:
        rmax, nl = RMAX if wide else MAXT, len(dec)
        share = MAXT // 2 if nl == 2 else MAXT if rmax // nl >= MAXT else min(5, rmax // nl)

        def fit(k, share):
            t = cap(slots[k]["n"], min(share, 1 + slots[k]["nda"]))
            return 5 if t > 5 and cap(slots[k]["n"], MAXT) < MAXT else t

        def chance(k, drafts):
            return math.prod(slots[k]["dconf"][:drafts])
        rows = {k: fit(k, share) for k in go}
        if nl == 2 and wide and deep:
            big = {k: fit(k, MAXT) for k in go}
            if deep == 2 or sum(3 * chance(k, 3) ** 2 for k in go if big[k] > 4) >= least:
                rows = big
        elif nl > 2 and wide and deal:  # (the drafts by falling chance, as many as the pass has rows left)
            drafts = sorted((-chance(k, d), d, -i) for i, k in enumerate(go) for d in range(1, fit(k, 5)))
            rows = {k: 1 for k in go}
            for _, d, i in drafts[:rmax - len(go)]:
                rows[go[-i]] += 1
        out.update(rows)
    return [out.get(k, 0) for k in listed]


class SlotBuffers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-slotbuf-")
        cls.addClassCleanup(shutil.rmtree, cls.dir, True)
        cmd = compiler(cls.dir)
        if cmd is None:
            raise unittest.SkipTest(NO_CXX)
        cls.libs = {}
        for maxd in (8, 16):  # (the served build, the deep one)
            src = Path(cls.dir, f"slotbuf{maxd}.cpp")
            src.write_text(_tu(maxd), encoding="utf-8")
            lib = Path(cls.dir, f"slotbuf{maxd}" + (".dll" if os.name == "nt" else ".so"))
            r = subprocess.run(cmd(src.name, lib.name), cwd=cls.dir, capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
            L = cls.libs[maxd] = ctypes.CDLL(str(lib))
            cls.addClassCleanup(unload, L)
            L.mkt_state.restype = L.mkt_msg.restype = ctypes.c_char_p
            L.mkt_open.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float]
            L.mkt_rows.argtypes = [ctypes.c_int] * 2 + [ctypes.c_float]
            L.mkt_slot.argtypes = [ctypes.c_int] * 7 + [ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]

    def setup(self, maxd, slots, live=-1, wide=1, exact=0, tier=3.0, deal=0, deep=0, least=1.0):
        self.L, self.maxd = self.libs[maxd], maxd
        self.L.mkt_open(len(slots), wide, exact, tier)
        self.L.mkt_rows(deal, deep, least)
        for k, s in enumerate(slots):
            self.L.mkt_slot(k, s["n"], s["ctx"], s["nda"], s["nd"], s["first"], s["pend"], s["temp"], s["dsmp"],
                            (ctypes.c_float * maxd)(*s["dconf"][:maxd]))
        self.L.mkt_live(live)

    def step(self, listed, per=NONE, pslot=-1, budget=0):
        """(the tokens of each listed slot, or None: refused; *remain)"""
        counts, left = (ctypes.c_int * max(1, len(listed)))(), ctypes.c_int()
        r = self.L.mkt_step(pslot, budget, (ctypes.c_int * max(1, len(listed)))(*listed), len(listed), per, counts, ctypes.byref(left))
        return (None if r else list(counts[:len(listed)])), left.value

    @staticmethod
    def slot(n=20, ctx=1000, nda=0, nd=7, first=-1, pend=0, temp=0.0, dsmp=0, dconf=(1.0,) * 16):
        return dict(n=n, ctx=ctx, nda=nda, nd=nd, first=first, pend=pend, temp=temp, dsmp=dsmp, dconf=list(dconf))

    def check(self, maxd, slots, listed, want, pslot=-1, budget=0, **kw):
        """the step emits `want`; with each buffer: refused when it is smaller than that, and nothing changed then"""
        for per in [*range(-1, maxd + 2), NONE]:
            self.setup(maxd, slots, **kw)
            before = self.L.mkt_state()
            got, left = self.step(listed, per, pslot, budget)
            what = (maxd, slots, listed, pslot, budget, kw, per)
            if max([0, *want]) <= per:
                self.assertEqual(got, want, (what, self.L.mkt_msg()))
                continue
            self.assertEqual((got, left, self.L.mkt_state()), (None, -1, before), what)
            self.assertIn(b"nothing has run", self.L.mkt_msg())
            if per % 3 == 0:  # (the call again, with room)
                self.assertEqual(self.step(listed, max(want), pslot, budget)[0], want, (what, self.L.mkt_msg()))

    def test_a_buffer_of_one_token_is_enough_without_drafts(self):
        for maxd in (8, 16):  # (built for 7 or 15 drafts, none left: the call works as it always has)
            s = self.slot(nda=0)
            self.check(maxd, [s, s], [0], [1])
            self.check(maxd, [s, s], [1, 0], [1, 1], live=1)
            self.check(maxd, [self.slot(nda=7, first=5), s], [0], [1])  # (its prompt's first token: its drafts wait)

    def test_a_batched_slot_needs_its_share_only(self):
        s = self.slot(nda=7)
        self.check(8, [s] * 4, [2], [8])
        self.check(8, [s] * 4, [0, 1], [4, 4])
        self.check(8, [s] * 4, [0, 1, 2], [5, 5, 5])
        self.check(8, [s] * 4, [3, 1, 2, 0], [4] * 4)
        self.check(8, [s] * 4, [3, 1, 2, 0], [2] * 4, wide=0)
        full = self.slot(n=990)  # (n + MAXD + 2 = ctx: no tokens; the other slot then steps alone, with all of its drafts)
        self.check(8, [s, full], [1, 0], [0, 8])
        self.check(8, [full, full], [0, 1], [0, 0])

    def test_four_slots_with_the_rows_dealt(self):
        sure, half = self.slot(nda=4), self.slot(nda=4, dconf=[1.0, 0.5, 0.5] + [1.0] * 13)
        self.check(8, [sure] * 4, [0, 1, 2, 3], [4, 4, 4, 4], deal=1)  # (12 of 16 equal ones)
        self.check(8, [half, sure, half, sure], [0, 1, 2, 3], [3, 5, 3, 5], deal=1)
        self.check(8, [half, sure, half, sure], [0, 1, 2, 3], [4, 4, 4, 4])
        self.check(8, [half, sure, half, sure], [0, 1, 2, 3], [2] * 4, wide=0, deal=1)
        few = self.slot(nda=1)
        self.check(8, [sure, few, few, sure], [0, 1, 2, 3], [5, 2, 2, 5], deal=1)
        self.check(8, [sure] * 4, [0, 1, 2], [5, 5, 5], deal=1)  # (three slots have rows for all of them)
        self.check(8, [sure] * 4, [0, 1], [4, 4], deal=1)

    def test_two_slots_that_take_the_wide_pass(self):
        sure, half = self.slot(nda=7), self.slot(nda=7, dconf=[0.5] * 16)
        self.check(8, [sure, sure], [0, 1], [8, 8], deep=1)
        self.check(8, [half, half], [0, 1], [4, 4], deep=1)
        self.check(8, [half, half], [0, 1], [8, 8], deep=2)
        self.check(8, [half, sure], [0, 1], [8, 8], deep=1)  # (one of them pays for it)
        self.check(8, [half, sure], [0, 1], [4, 4], deep=1, least=3.5)
        self.check(8, [half, self.slot(nda=3)], [0, 1], [4, 4], deep=1)  # (the sure one has no more drafts)
        self.check(8, [sure, sure], [0, 1], [4, 4], deep=1, wide=0)
        self.check(8, [sure] * 4, [0, 1, 2], [5, 5, 5], deep=1)

    def test_the_rows_never_depend_on_a_later_confidence(self):
        """a draft's row may hang on its own confidence (it knows the drafts before it) and on the other slots', not on one behind it:
        that one knows the draft's token"""
        rng = random.Random(3)
        for deal, deep, n in ((1, 0, 4), (0, 1, 2)):
            for _ in range(1500):
                slots = [self.slot(n=rng.randint(0, 119), nda=rng.randint(0, 7), dconf=[rng.random() for _ in range(16)]) for _ in range(n)]
                k, d = rng.randrange(n), rng.randint(1, 7)

                def rows():
                    self.setup(8, slots, deal=deal, deep=deep, least=0.7)
                    return self.step(list(range(n)))[0][k]
                a = rows()
                slots[k]["dconf"][d:] = [rng.random() for _ in range(16 - d)]  # (draft d + 1 and later: another token at d)
                b = rows()
                self.assertEqual(min(a, d + 1), min(b, d + 1), (deal, deep, slots, k, d))

    def random_slot(self, rng, maxd):
        nd = rng.randint(0, maxd - 1)
        # (confidences whose products and sums are exact in fp32)
        return self.slot(n=rng.randint(0, 119), ctx=120, nda=rng.randint(0, nd), nd=nd, first=5 if rng.random() < 0.2 else -1,
                         temp=rng.choice((0.0, 0.7)), dsmp=rng.randint(0, 1), dconf=[rng.choice((1.0, 1.0, 0.5)) for _ in range(16)])

    def test_random_steps(self):
        rng = random.Random(1)
        for maxd in (8, 16):
            for _ in range(400):
                slots = [self.random_slot(rng, maxd) for _ in range(4)]
                listed = rng.sample(range(4), rng.randint(1, 4))
                kw = dict(live=rng.randint(-1, 3), wide=rng.randint(0, 1), tier=rng.choice((0.0, 0.5, 3.0)))
                rule = dict(deal=rng.randint(0, 1), deep=rng.randint(0, 2), least=rng.choice((0.5, 1.0, 3.5)))
                self.check(maxd, slots, listed, tokens(maxd, kw["wide"], kw["tier"], slots, listed, **rule), **kw, **rule)

    def test_random_mixed_steps(self):
        # (a chunk of slot p's prompt first. Listed too, p emits its first token when the chunk ends the prompt; MK_EXACT's
        # chunks end on the 32-token grid, and one that would leave 32 tokens or fewer takes them)
        rng, ends = random.Random(2), [0, 0]
        for maxd in (8, 16):
            for _ in range(400):
                slots = [self.random_slot(rng, maxd) for _ in range(4)]
                p, exact = rng.randrange(4), rng.randint(0, 1)
                pend, budget, at = rng.randint(1, 100), rng.choice((1, 16, 40, 64, 1000)), rng.choice((0, 32, 64))
                slots[p] = self.slot(n=at, pend=pend)
                chunk = min(pend, budget)
                if exact and chunk < pend:
                    chunk = chunk // 32 * 32 or min(pend, 32)
                    chunk = pend if pend - chunk <= 32 else chunk
                listed = rng.sample(range(4), rng.randint(1, 4))
                others = [k for k in listed if k != p]
                kw = dict(live=rng.randint(-1, 3), wide=rng.randint(0, 1), tier=rng.choice((0.0, 3.0)), exact=exact)
                most = dict(zip(others, tokens(maxd, kw["wide"], kw["tier"], slots, others)))
                most[p] = int(chunk == pend)
                ends[most[p]] += p in listed
                self.check(maxd, slots, listed, [most[k] for k in listed], pslot=p, budget=budget, **kw)
        self.assertGreater(min(ends), 50)  # (both kinds)

    def test_a_chunk_for_a_slot_without_a_prompt_changes_nothing_about_the_step(self):
        s = self.slot(nda=7)
        self.check(8, [s, s], [0, 1], [4, 4], pslot=0, budget=64)
        self.check(8, [self.slot(nda=7, first=5), s], [0, 1], [1, 8], pslot=0, budget=64)


class Wiring(unittest.TestCase):
    """the launches take their rows from the functions the check calls"""

    def test_the_steps_use_the_same_rows(self):
        solo = _cut("engine.cu", "void MKEngine::Impl::step_start(")
        self.assertIn("const int T = solo_T(c, lk.k > 0 ? lk.k : nd_avail, lk.k == 0, ndraft, smp_temp);", solo)
        self.assertLess(solo.index("solo_T("), solo.index("ndraft = nd;"))  # (the last launch's depth, not this one's)
        batch = _cut("lanes.cu", "std::vector<std::vector<int>> MKEngine::Impl::lanes_step(")
        self.assertIn("const std::vector<int> Ti = lanes_T(ks);", batch)
        self.assertIn("const int T = Ti[i];", batch)
        self.assertIn("lanes_T(ks)", _cut("lanes.cu", "void MKEngine::Impl::slots_fit("))
        for body in (solo, batch):
            self.assertNotIn("att_cap_T(", body)
        self.assertIn("const size_t n = I.slot_chunk(slot, budget);", _cut("lanes.cu", "int MKEngine::slot_prefill("))


if __name__ == "__main__":
    unittest.main()
