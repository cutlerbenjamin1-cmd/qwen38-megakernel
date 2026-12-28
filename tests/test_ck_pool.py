"""The checkpoint pool's host logic without a GPU: ck_pool.cu's ck_assign and ck_find and prefill_host.cu's ck_positions,
cut out of the sources into a small library (a C++ compiler on PATH) around the Impl members they use, against the
contracts their comments in engine_impl.h state, and through a long conversation fed as engine.cu's prefill feeds them
(positions every CK_EVERY tokens and the generation prompt's, then the slots)."""
import ctypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_probe import EXPORT, NO_CXX, compiler, unload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

TU = EXPORT + r'''
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
struct Ctl {};
struct MKEngine { struct Impl {
    struct CkSlot { int pos = -1; bool pin = false; unsigned long long wgen = 0; };
    unsigned long long ck_wgen = 0;
    struct SwCk { int pos; Ctl ctl; bool ring_ok, saved; bool pin; unsigned pin_t; };
    struct { int cap = 0; } hp;
    std::vector<CkSlot> ck;
    bool sw_on = false, sw_broken = false;
    std::vector<SwCk> sw_ck;
    int ck_rs_slot = -1, ck_rs_src = -1, stg_n = 0;
    std::vector<int> taken; // (sw_ck_take's calls)
    std::vector<char> kept; // (slots ck_kept reports: a parked conversation's block still in them)
    bool ck_kept(int i) const { return i < (int) kept.size() && kept[i]; }
@HELD@
    bool sw_ck_take(int i) { taken.push_back(i); return true; }
    int ck_find(int pos) const;
    std::vector<int> ck_assign(const std::vector<int> & want, int keep, int E, const std::vector<char> & wpin = {});
    std::vector<int> ck_positions(const std::vector<int> & cks, int exact, int n0, int hend, const std::vector<int> & pins = {},
                                  std::vector<char> * vpin = nullptr);
}; };
@FIND@
@ASSIGN@
@POSITIONS@
static MKEngine::Impl I;
EXPORT void mkt_pool(int n) {
    I.ck.assign(n, {});
    I.sw_on = false;
    I.sw_ck.clear();
    I.taken.clear();
    I.kept.clear();
    I.ck_rs_src = I.ck_rs_slot = -1;
}
EXPORT void mkt_kept(int i) {
    if ((int) I.kept.size() <= i) I.kept.resize(i + 1, 0);
    I.kept[i] = 1;
}
EXPORT void mkt_set(int i, int pos, int pin) { I.ck[i].pos = pos, I.ck[i].pin = pin; }
EXPORT int mkt_pos(int i) { return I.ck[i].pos; }
EXPORT long long mkt_wgen(int i) { return (long long) I.ck[i].wgen; }
EXPORT int mkt_find(int pos) { return I.ck_find(pos); }
EXPORT int mkt_pin(int i) { return I.ck[i].pin; }
EXPORT void mkt_rs(int src, int slot) { I.ck_rs_src = src, I.ck_rs_slot = slot; }
EXPORT void mkt_side(const int * pos, const int * pin, int n) { // (a side request keeps checkpoints pos[i] in slot i)
    I.sw_on = true;
    I.sw_ck.clear();
    for (int i = 0; i < n; i++) I.sw_ck.push_back({pos[i], Ctl{}, false, false, pin[i] != 0, 0});
}
EXPORT int mkt_taken(int * out) {
    std::copy(I.taken.begin(), I.taken.end(), out);
    return (int) I.taken.size();
}
EXPORT void mkt_assign(const int * want, int nw, int keep, int E, const char * wpin, int * out) {
    const auto r = I.ck_assign(std::vector<int>(want, want + nw), keep, E, std::vector<char>(wpin, wpin + nw));
    std::copy(r.begin(), r.end(), out);
}
EXPORT int mkt_positions(const int * cks, int nc, int exact, int n0, int hend, const int * pins, int np, int cap, int stg_n,
                         int * out, char * vpin) {
    I.hp.cap = cap;
    I.stg_n = stg_n;
    std::vector<char> vp;
    const auto r = I.ck_positions(std::vector<int>(cks, cks + nc), exact, n0, hend, std::vector<int>(pins, pins + np), &vp);
    std::copy(r.begin(), r.end(), out);
    std::copy(vp.begin(), vp.end(), vpin);
    return (int) r.size();
}
'''


def _cut(src, head, what):
    i = src.find("\n" + head)
    if i < 0:
        raise LookupError(f"{what}: {head!r} not found: the source changed, update tests/test_ck_pool.py")
    j, depth = src.index("{", i), 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i + 1:k + 1]
    raise LookupError(f"{what}: {head!r}: no closing brace")


def _tu():
    pool = (ROOT / "ck_pool.cu").read_text(encoding="utf-8")
    pre = (ROOT / "prefill_host.cu").read_text(encoding="utf-8")
    impl = (ROOT / "engine_impl.h").read_text(encoding="utf-8")
    held = re.findall(r"^ *bool sw_ck_held\(int i\) const \{.*\}$", impl, re.M)
    if len(held) != 1:
        raise LookupError("engine_impl.h: sw_ck_held's line not found: update tests/test_ck_pool.py")
    return (TU.replace("@HELD@", held[0])
            .replace("@FIND@", _cut(pool, "int MKEngine::Impl::ck_find(int pos) const {", "ck_pool.cu"))
            .replace("@ASSIGN@", _cut(pool, "std::vector<int> MKEngine::Impl::ck_assign(", "ck_pool.cu"))
            .replace("@POSITIONS@", _cut(pre, "std::vector<int> MKEngine::Impl::ck_positions(", "prefill_host.cu")))


def _build(d):
    """the cut-out code as a shared library (None: no usable compiler on PATH)"""
    cmd = compiler(d)
    if cmd is None:
        return None
    src = Path(d, "ckpool.cpp")
    src.write_text(_tu(), encoding="utf-8")
    lib = Path(d, "ckpool.dll" if os.name == "nt" else "ckpool.so")
    r = subprocess.run(cmd(src.name, lib.name), cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd(src.name, lib.name))} failed:\n{r.stdout}{r.stderr}")
    L = ctypes.CDLL(str(lib))
    L.mkt_pos.restype = L.mkt_pin.restype = L.mkt_taken.restype = L.mkt_positions.restype = L.mkt_find.restype = ctypes.c_int
    L.mkt_wgen.restype = ctypes.c_longlong
    return L


def _ints(v):
    return (ctypes.c_int * max(1, len(v)))(*v)


class CkPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = tempfile.mkdtemp(prefix="mk-ckpool-")
        try:
            cls.L = _build(cls.dir)
        except BaseException:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise
        if cls.L is None:
            shutil.rmtree(cls.dir, ignore_errors=True)
            raise unittest.SkipTest(NO_CXX)

    @classmethod
    def tearDownClass(cls) -> None:
        unload(cls.L)
        shutil.rmtree(cls.dir, ignore_errors=True)

    # ---- the library's calls ----
    def pool(self, n, have=(), pins=()):
        self.n = n
        self.L.mkt_pool(n)
        for i, p in enumerate(have):
            self.L.mkt_set(i, p, int(p in pins))

    def held(self):
        return sorted(self.L.mkt_pos(i) for i in range(self.n) if self.L.mkt_pos(i) >= 0)

    def assign(self, want, keep=-1, E=None, wpin=()):
        """ck_assign, then the caller's part (engine.cu: each assigned slot gets its position)"""
        E = max(want, default=0) + 1 if E is None else E
        out = (ctypes.c_int * max(1, len(want)))()
        wp = (ctypes.c_char * max(1, len(want)))(*[bytes([1 if w in wpin else 0]) for w in want])
        self.L.mkt_assign(_ints(want), len(want), keep, E, wp, out)
        slots = list(out)[:len(want)]
        got = [s for s in slots if s >= 0]
        self.assertEqual(len(got), len(set(got)), f"a slot handed out twice: {slots}")
        for i, (p, s) in enumerate(zip(want, slots)):
            if s >= 0:
                self.assertEqual(self.L.mkt_pos(s), -1, f"slot {s} for {p} still holds a checkpoint")
                self.L.mkt_set(s, p, int(p in wpin))
        return slots

    def positions(self, cks, exact=-1, n0=0, hend=10 ** 6, pins=(), cap=1024, stg_n=4):
        out = (ctypes.c_int * (len(cks) + len(pins) + 1))()
        vp = (ctypes.c_char * (len(cks) + len(pins) + 1))()
        k = self.L.mkt_positions(_ints(cks), len(cks), exact, n0, hend, _ints(pins), len(pins), cap, stg_n, out, vp)
        return list(out)[:k], [p for p, v in zip(list(out)[:k], vp.raw[:k]) if v]

    # ---- ck_find ----
    def test_find_takes_held_positions_only(self):
        # a free slot's pos is -1: a search for -1 (no checkpoint) finds none, however many slots are free
        self.pool(4, have=(100, 200))
        self.assertEqual([self.L.mkt_find(p) for p in (100, 200, 300, -1)], [0, 1, -1, -1])

    # ---- ck_assign ----
    def test_free_slots_first_in_order_nothing_evicted(self):
        self.pool(8, have=(100, 200))
        self.assertEqual(self.assign([300, 400, 500]), [2, 3, 4])
        self.assertEqual(self.held(), [100, 200, 300, 400, 500])

    def test_a_slot_holding_a_parked_block_is_handed_out_after_the_free_ones(self):
        self.pool(8, have=(100, 200))
        for i in (2, 3):
            self.L.mkt_kept(i)
        self.assertEqual(self.assign([300, 400, 500]), [4, 5, 6])
        self.assertEqual(self.assign([600, 700, 800]), [7, 2, 3])  # (then those, in order)

    def test_a_slot_handed_out_takes_a_new_generation(self):
        # (a host copy of a slot's block is still the slot's while its generation is: park / unpark skip such a block)
        self.pool(4, have=(100, 200))
        before = [self.L.mkt_wgen(i) for i in range(4)]
        slots = self.assign([300, 400])
        after = [self.L.mkt_wgen(i) for i in range(4)]
        self.assertEqual([i for i in range(4) if after[i] != before[i]], sorted(slots))
        self.assertTrue(all(after[s] > max(before) for s in slots) and after[slots[0]] != after[slots[1]], after)

    def test_a_full_pool_drops_one_per_extra_never_keep_or_a_pin(self):
        self.pool(4, have=(1000, 2000, 3000, 4000), pins=(1000,))
        slots = self.assign([5000, 6000], keep=6000, E=6001)
        self.assertGreaterEqual(slots[1], 0)  # (keep)
        held = self.held()
        self.assertEqual(len(held), 4)
        self.assertIn(1000, held)  # (pinned)
        self.assertIn(6000, held)

    def test_the_recent_part_stays_dense_near_the_end(self):
        # 8 slots, E 10000: the recent part is after 8000 (nr 4); it holds 5 with the new one and the older part 4, so the
        # recent part gives one up: the smallest gap relative to the distance from the end, (next - prev) / (E - prev),
        # is 8100's (2000 / 3000), not the newest's (100 / 100) that the plain gap would pick
        self.pool(8, have=(1000, 3000, 5000, 7000, 8100, 9000, 9500, 9900))
        self.assertGreaterEqual(self.assign([9990], E=10000)[0], 0)
        self.assertEqual(self.held(), [1000, 3000, 5000, 7000, 9000, 9500, 9900, 9990])

    def test_the_older_part_stays_evenly_spaced(self):
        # the older part holds 5, more than 8 - 4: it gives one up, the one leaving the smallest plain gap (6400: 7000 -
        # 5000), where the relative gap would take the oldest (1000)
        self.pool(8, have=(1000, 2500, 5000, 6400, 7000, 8500, 9000, 9500))
        self.assertGreaterEqual(self.assign([9900], E=10000)[0], 0)
        self.assertEqual(self.held(), [1000, 2500, 5000, 7000, 8500, 9000, 9500, 9900])

    def test_a_pin_request_is_never_dropped(self):
        self.pool(4, have=(1000, 2000, 3000, 4000))
        slots = self.assign([4100, 4200, 4300], wpin=(4100,), E=4301)
        self.assertGreaterEqual(slots[0], 0)
        self.assertIn(4100, self.held())
        self.assertEqual(self.L.mkt_pin(slots[0]), 1)

    def test_a_restore_source_goes_only_when_nothing_else_can(self):
        # the slot whose checkpoint would be dropped is the one a restore reads from: another one goes
        self.pool(4, have=(1000, 1100, 3000, 6000))
        self.assign([8000], E=8001)
        first = set((1000, 1100, 3000, 6000)) - set(self.held())
        self.assertEqual(len(first), 1)
        victim = first.pop()
        self.pool(4, have=(1000, 1100, 3000, 6000))
        si = (1000, 1100, 3000, 6000).index(victim)
        self.L.mkt_rs(si, -1)
        self.assign([8000], E=8001)
        self.assertIn(victim, self.held())
        self.pool(4, have=(1000, 1100, 3000, 6000))
        self.L.mkt_rs(-1, si)
        self.assign([8000], E=8001)
        self.assertIn(victim, self.held())
        # every other one pinned and the new one kept: the restore's slot is the only one left to drop
        self.pool(4, have=(1000, 1100, 3000, 6000), pins=tuple(p for p in (1000, 1100, 3000, 6000) if p != victim))
        self.L.mkt_rs(si, -1)
        self.assign([8000], keep=8000, E=8001)
        self.assertNotIn(victim, self.held())
        self.assertIn(8000, self.held())

    def test_the_last_new_one_goes_only_when_nothing_else_can(self):
        # the restored slot is spared, so the last new one would be the only recent one left: the restored one goes
        self.pool(2, have=(2976, 14976))
        self.L.mkt_rs(-1, 1)  # (ck_restore's, before the copies are issued)
        self.assertEqual(self.assign([16480], E=16500), [1])
        self.assertEqual(self.held(), [2976, 16480])
        self.pool(2, have=(2976, 14976))
        self.L.mkt_rs(1, -1)  # (and while they run)
        self.assertEqual(self.assign([16480], E=16500), [1])
        # one slot (a device checkpoint), the restored one in the older part
        self.pool(1, have=(3000,))
        self.L.mkt_rs(-1, 0)
        self.assertEqual(self.assign([9984], E=10000), [0])
        # the recent ones pinned: an older one goes
        self.pool(4, have=(500, 8000, 8100, 1000), pins=(8000, 8100))
        self.assertGreaterEqual(self.assign([9984], E=10000)[0], 0)
        self.assertEqual(len({8000, 8100, 9984} & set(self.held())), 3)
        # everything else pinned: it goes
        self.pool(2, have=(3000, 14976), pins=(3000, 14976))
        self.assertEqual(self.assign([16480], E=16500), [-1])

    def test_a_slots_two_checkpoints_follow_the_conversation(self):
        # MK_EXACT, two slots (a parallel slot's pool): every turn resumes at the newest checkpoint and saves one before its
        # last token, so a turn feeds what is new
        for steps in ([3000, 12000] + [1500] * 12, [5000] + [1500] * 12, [40, 40, 90000] + [700] * 9):
            with self.subTest(steps=steps):
                self.pool(2)
                n = 0
                for d in steps:
                    at = max(self.L.mkt_pos(i) for i in range(2))
                    self.L.mkt_rs(-1, [self.L.mkt_pos(i) for i in range(2)].index(at) if at >= 0 else -1)
                    self.assertLess(n - max(at, 0), 64, "more than the last turn's end is fed again")
                    n += d
                    g = (n - 1) // 32 * 32
                    self.assertGreaterEqual(self.assign([g], E=n)[0], 0)
                    self.L.mkt_rs(-1, -1)

    def test_other_choices_are_those_of_the_two_passes(self):
        # against the rule without the exception above: pools of 1 to 12 slots, pins, a restored slot, one to three new
        # positions. They differ only where that rule drops the last new one while an unpinned older one is there
        def plain(have, pins, rs, want, keep, E, n):
            c = sorted([(p, p in pins, p == rs, False) for p in have] + [(w, w == keep, False, w == want[-1]) for w in want])
            nr, hit = min(4, n // 2), False
            bound = E - E / (n - nr + 1)
            while len(c) > n:
                nrec = sum(p > bound for p, *_ in c)
                old_first = len(c) - nrec > n - min(nrec, nr)
                best = None
                for spare in (True, False):
                    for old in (old_first, not old_first):
                        s = []
                        for i, (p, held, restored, _) in enumerate(c):
                            if (p <= bound) != old or held or (spare and restored):
                                continue
                            prev, nxt = c[i - 1][0] if i else 0, c[i + 1][0] if i + 1 < len(c) else E
                            s.append(((nxt - prev) / (1 if old else max(1.0, E - prev)), i))
                        if s and best is None:
                            best = min(s)[1]
                if best is None:
                    break
                hit |= c[best][3] and any(not held for i, (_, held, _, _) in enumerate(c) if i != best)
                del c[best]
            return [p for p, *_ in c], hit

        rnd, hits = random.Random(11), {n: 0 for n in (1, 2, 4, 8, 12)}
        for _ in range(6000):
            n = rnd.choice(list(hits))
            E = rnd.randint(2000, 200000)
            k = rnd.randint(1, 3)
            ps = sorted(rnd.sample(range(1, E), min(n, rnd.randint(1, n + 3)) + k))
            have, want = ps[:-k], ps[-k:]
            pins = set(rnd.sample(have, min(len(have), rnd.randint(0, n // 4))))
            rs = have[-1] if rnd.random() < 0.8 else rnd.choice(have)
            keep = want[-1] if rnd.random() < 0.3 else -1
            self.pool(n, have=tuple(have), pins=pins)
            self.L.mkt_rs(-1, have.index(rs))
            self.assign(want, keep=keep, E=E)
            held, hit = plain(have, pins, rs, want, keep, E, n)
            hits[n] += hit
            if hit:
                self.assertIn(want[-1], self.held())
            else:
                self.assertEqual(self.held(), held)
        self.assertGreater(hits[2], 100)
        self.assertEqual((hits[8], hits[12]), (0, 0))  # (the engine's own pool: no choice changes)

    def test_a_side_request_takes_slots_without_kept_checkpoints_first(self):
        # slot 0 holds a kept checkpoint, slot 1 a kept pinned one, slots 2 and 3 none: a new checkpoint goes to 2, the
        # next to 3, then 0 (its block saved first: sw_ck_take), then 1
        self.pool(4)
        self.L.mkt_side(_ints([500, 900, -1, -1]), _ints([0, 1, 0, 0]), 4)
        self.assertEqual(self.assign([100, 200, 300, 400], E=401), [2, 3, 0, 1])
        taken = (ctypes.c_int * 8)()
        k = self.L.mkt_taken(taken)
        self.assertEqual(list(taken)[:k], [2, 3, 0, 1])

    def test_a_long_conversation_keeps_its_contracts(self):
        # engine.cu's prefill per turn: ck_positions over the new part (CK_EVERY multiples and the generation prompt's
        # position, which is `keep`), then ck_assign; one pin request early on
        for n, every, seed in ((2, 2048, 1), (8, 4096, 2), (12, 2048, 3), (12, 2048, 4)):
            with self.subTest(slots=n, every=every, seed=seed):
                rnd = random.Random(seed)
                self.pool(n)
                E, pin_at, pin_pos = 0, 15000, None
                nr = min(4, n // 2)
                for _ in range(80):
                    n0, E = E, E + rnd.randint(300, 4000)
                    hend, at = E - 1, E - 1
                    cks = list(range((n0 // every + 1) * every, hend + 1, every)) + [at]
                    pins = [pin_at] if n >= 4 and pin_pos is None and n0 < pin_at <= hend else []
                    want, wp = self.positions(cks, exact=at, n0=n0, hend=hend, pins=pins, cap=1024, stg_n=4)
                    self.assertIn(at, want)
                    self.assertEqual(len(wp), len(pins))
                    slots = self.assign(want, keep=at, E=E, wpin=wp)
                    self.assertGreaterEqual(slots[want.index(at)], 0, "the generation prompt's checkpoint was dropped")
                    pin_pos = wp[0] if wp else pin_pos
                    held = self.held()
                    self.assertLessEqual(len(held), n)
                    self.assertIn(at, held)
                    if pin_pos is not None:
                        self.assertIn(pin_pos, held, "the pinned checkpoint was dropped")
                    E += rnd.randint(50, 800)  # (the reply)
                if n >= 4:
                    self.assertIsNotNone(pin_pos)
                self.assertEqual(len(held), n)
                bound = E - E / (n - nr + 1)
                self.assertGreaterEqual(sum(p > bound for p in held), nr, f"the recent part of {held} (after {bound:.0f})")

    def test_a_long_first_message_loses_none_of_the_server_s_points(self):
        # Server.ck_positions thins the multiples of --ck-every so that they fit the pool beside the points CK_TAILS before the
        # message's end, the generation prompt's and the message starts: the engine evicts none, so another question behind
        # the text, a short one or a long one, finds the point before it
        import server_modules
        mk = server_modules.load()
        for slots, every in ((8, 4096), (10, 4096), (12, 2048)):
            for text in (4700, 11_520, 38_053, 101_588, 230_001):
                for before in (0, 9000):
                    with self.subTest(slots=slots, every=every, text=text, before=before):
                        srv = object.__new__(mk.Server)
                        srv.im_start, srv.args = 1, mock.Mock(ck_every=every, ck_msgs=1)
                        toks = [1] * bool(before) + [4] * max(0, before - 1) + [1] + [5] * (text + 60)
                        gen, E = len(toks), len(toks) + 7
                        with mock.patch.dict(os.environ, {"MK_CK_SLOTS": str(slots)}):
                            cks = srv.ck_positions(toks + [1] + [9] * 6, 0, gen, True)
                        self.pool(slots)
                        want, _ = self.positions([*cks, gen], n0=0, hend=E - 1, cap=1280, stg_n=7)
                        self.assertEqual(want, sorted({p // 32 * 32 for p in cks}))
                        self.assign(want, E=E)
                        self.assertEqual(self.held(), want)

    # ---- ck_positions ----
    def test_positions_snap_down_to_the_grid_from_the_chunks_start(self):
        # chunks of 1024 from n0 = 1000 start at 1000 and 2024 (P in n < P <= n + 1024): 1100 -> 1096, 2024 stays (the
        # first chunk's end), 2100 -> 2088; `exact` as it is; ascending
        self.pool(4)
        got, _ = self.positions([3000, 2100, 1100, 2024, 2100], exact=3000, n0=1000, hend=5000, cap=1024)
        self.assertEqual(got, [1096, 2024, 2088, 3000])

    def test_positions_hold_exact_when_cks_does_not_list_it(self):
        # (ck_exact alone keeps the prompt's end from being saved, so it must be saved itself)
        self.pool(4, have=(2500,))
        for cks, exact, want in (([1024, 2048], 1500, [1024, 1500, 2048]), ([], 1500, [1500]), ([1500], 1500, [1500]), ([], 4000, [4000]),
                                 ([1024], 4001, [1024]), ([1024], 0, [1024]), ([1024], -1, [1024]), ([1024], 2500, [1024])):
            self.assertEqual(self.positions(cks, exact=exact, n0=0, hend=4000)[0], want, (cks, exact))

    def test_positions_outside_the_part_or_on_a_checkpoint_are_left_out(self):
        self.pool(4, have=(2024,))
        got, _ = self.positions([1000, 900, 2030, 5001, 1010], n0=1000, hend=5000)
        self.assertEqual(got, [])  # (<= n0; 2030 snaps onto the existing 2024; > hend; 1010 snaps onto n0)

    def test_positions_per_chunk_at_most_the_staging_slots_dropping_the_earliest(self):
        self.pool(4)
        cks = [32 * k for k in range(1, 9)]  # (8 in the first chunk of 1024 from 0)
        got, _ = self.positions(cks, n0=0, hend=4000, stg_n=3)
        self.assertEqual(got, cks[-3:])
        got, _ = self.positions(cks + [200], exact=200, n0=0, hend=4000, stg_n=3)  # (one less with exact: its side scan)
        self.assertEqual(got, [200, 256])
        got, _ = self.positions(cks + [1100], n0=0, hend=4000, stg_n=3)  # (per chunk: 1100 is in the second)
        self.assertEqual(got, cks[-3:] + [1088])

    def test_positions_pins_are_marked_and_dropped_last(self):
        self.pool(4)
        cks = [32 * k for k in range(2, 9)]
        got, pv = self.positions(cks, n0=0, hend=4000, pins=[33], stg_n=3)
        self.assertEqual((got, pv), ([32, 224, 256], [32]))
        got, pv = self.positions([], n0=0, hend=4000, pins=[40, 70, 100, 130], stg_n=2)  # (only pins: the earliest go)
        self.assertEqual((got, pv), ([96, 128], [96, 128]))


if __name__ == "__main__":
    unittest.main()
