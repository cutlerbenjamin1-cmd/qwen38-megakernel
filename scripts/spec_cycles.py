#!/usr/bin/env python3
"""Every cycle of sampled replies against a second copy of the verify rules. The engine hands out what each step verified and
drafted (mk_last_cycle): the rows' candidate lists, the drafts' proposals, the drafts, the targets. From the lists, the seed
and the positions alone, token_ref (the per-token rule) and block_ref (block verification, policy blk=1) say how many drafts
are accepted and which token follows; draft_ref says which drafts the proposals give. All have to be what the device did.

usage: spec_cycles.py LIB MODEL DRAFT_VOCAB [--ctx N] [--drafts N] [--ids FILE] [--prefix N] [--tokens N] [--seeds N]
                      [--policy SPEC]... [--temp F] [--top-k N] [--top-p F] [--min-p F] [--presence F] [--save FILE]
--ids: a prompt as token ids in a text file; without it, a short built-in one. Each --policy (default: blk=0 and blk=1)
runs the same seeds from the same prompt. --save keeps the cycles (token ids and numbers) for a replay.
Exit code 1: a cycle differs, or a proposal is no distribution. Lists are compared in double precision: a number within 1e-6 of
its threshold is counted apart."""
import argparse
import ctypes
import json
import math
import os
import signal
import struct
import sys

TOPK_MAX, MAXD = 32, 16
M64 = (1 << 64) - 1
EPS = 1e-6
SUM_EPS = 1e-5  # what fp32 may leave between 1 and the sum of a list's 32 quotients


def urand(seed, ctr):
    z = (seed + (ctr + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    return (z >> 40) / 16777216.0


def salt(n):
    return ((n + 1) * 0xD6E8FEB86659FD93) & M64


def pack(row, end=False):
    """[(token id, value)] as the device holds a list: 32 (value, id) pairs, the rest unfilled (end: a proposal's end mark)"""
    b = b"".join(struct.pack("fi", v, t) for t, v in row)
    return b + struct.pack("fi", 0.0 if end else -math.inf, -1) * (TOPK_MAX - len(row))


def unpack(raw, end=False):
    """pack's inverse"""
    out = []
    for v, t in struct.iter_unpack("fi", raw):
        if t < 0 or not end and v == -math.inf:
            break
        out.append((t, v))
    return out


def probs(row, top_k, temp, top_p, min_p):
    """a row's sampling distribution [(token id, probability)] from its candidates [(token id, logit)], best first"""
    row = row[:top_k if 0 < top_k < TOPK_MAX else TOPK_MAX]
    e = [math.exp(z - row[0][1]) for _, z in row]
    k = len(row)
    if top_p < 1:
        s, cum = sum(e), 0.0
        for j, x in enumerate(e):
            cum += x / s
            if cum >= top_p:
                k = j + 1
                break
    if min_p > 0:
        k = max(1, sum(x >= min_p * e[0] for x in e[:k]))
    e = [math.exp((z - row[0][1]) / temp) for _, z in row[:k]]
    return [(t, x / sum(e)) for (t, _), x in zip(row, e)]


def mass(dist, t):
    return sum(x for i, x in dist if i == t)


def flaw(q, conf):
    """why a draft's proposal is none that a draft can be drawn from; None: it is one"""
    s = sum(x for _, x in q)
    if any(not x >= 0 for _, x in q) or not abs(s - 1) <= SUM_EPS:  # (not: NaN is a flaw)
        return f"no distribution: {sum(x != x for _, x in q)} NaN, {sum(x < 0 for _, x in q)} negative of {len(q)}, sum {s:.6g}"
    return None if conf > 0 else f"confidence {conf}"


class Close(Exception):
    """a number too near its threshold for the two precisions to agree"""


def below(u, x):
    if abs(u - x) < EPS and x < 1 - 1e-12:
        raise Close
    return u < x


def pick(weights, u):
    """the token whose part of the summed weights u falls into, in the lists' order"""
    s = sum(w for _, w in weights)
    x, last = u * s, None
    for t, w in weights:
        if w <= 0:
            continue
        if abs(x - w) < EPS * s and (t, w) != [z for z in weights if z[1] > 0][-1]:
            raise Close
        last = t
        x -= w
        if x < 0:
            break
    return last


def token_ref(p, q, d, seed, n):
    """(accepted drafts, the token after them) of the per-token rule: rows p[0 .. T - 1], proposals q and drafts d of T - 1 drafts"""
    for i, t in enumerate(d):
        pd, qd = mass(p[i], t), mass(q[i], t)
        if not below(urand(seed, 2 * (n + i)), min(1.0, pd / qd) if qd > 0 else float(qd == 0 and pd > 0)):
            return i, pick([(x, max(0.0, a - mass(q[i], x))) for x, a in p[i]], urand(seed, 2 * (n + i) + 1))
    return len(d), pick(p[len(d)], urand(seed, 2 * (n + len(d)) + 1))


def block_ref(p, q, d, seed, n):
    """the same of block verification, as the paper writes it (arXiv 2403.10444): every row's threshold, the last row below its own"""
    g = len(d)
    w = [1.0]
    for i, t in enumerate(d):
        qd = mass(q[i], t)
        w.append(min(1.0, w[i] * mass(p[i], t) / qd) if qd > 0 else 0.0)  # (0 for a NaN, as on the device)
    es, tau = seed ^ salt(n), 0
    for i in range(1, g + 1):
        if i < g:
            left = w[i] - sum(min(w[i] * a, mass(q[i], x)) for x, a in p[i])
            h = 1.0 if w[i] == 1 else left / (left + 1 - w[i])
        else:
            h = w[g]
        if below(urand(es, 2 * (n + i - 1)), h):
            tau = i
    u = urand(seed, 2 * (n + tau) + 1)
    if tau == g:
        return g, pick(p[g], u)
    return tau, pick([(x, max(0.0, w[tau] * a - mass(q[tau], x))) for x, a in p[tau]], u)


def draft_ref(q, seed, n, salted):
    """the drafts a launch at position n verifies, from their proposals"""
    s = seed ^ 0xD1B54A32D192ED03 ^ (salt(n) if salted else 0)
    return [pick(r, urand(s, n + 1 + k)) for k, r in enumerate(q)]


class Tap:
    """mk_last_cycle's buffers"""

    def __init__(self, lib, h):
        self.f, self.h = lib.mk_last_cycle, h
        self.f.restype = ctypes.c_int
        self.f.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)] + [ctypes.POINTER(ctypes.c_float)] * 3
        self.info = (ctypes.c_int * 37)()
        self.conf = (ctypes.c_float * MAXD)()
        self.rows = (ctypes.c_float * (MAXD * TOPK_MAX * 2))()
        self.props = (ctypes.c_float * (MAXD * TOPK_MAX * 2))()

    def read(self):
        if self.f(self.h, self.info, self.conf, self.rows, self.props) != 0:
            raise RuntimeError("mk_last_cycle failed")
        i, nb = list(self.info), TOPK_MAX * 8
        rows, props = bytes(self.rows), bytes(self.props)
        return dict(T=i[0], acc=i[1], nd=i[2], n=i[3], drawn=i[4], tok=i[5:21], tgt=i[21:37], conf=list(self.conf),
                    rows=[rows[k * nb:(k + 1) * nb] for k in range(i[0])], props=[props[k * nb:(k + 1) * nb] for k in range(i[2])])


def check(prev, cur, seed, smp):
    """what differs in the cycle cur, whose drafts and proposals prev made; None: nothing. Raises Close"""
    T, n = cur["T"], prev["n"]
    q = [unpack(r, end=True) for r in prev["props"]]
    d = prev["tok"][1:1 + prev["nd"]]
    for k, r in enumerate(q):
        why = flaw(r, prev["conf"][k])
        if why:
            return f"draft {k + 1}'s proposal: {why}"
    want = draft_ref(q, seed, n, prev["drawn"] == 2)
    if d != want:
        return f"drafts {d}, the copy {want}"
    p = [probs(unpack(r), **smp) for r in cur["rows"]]
    ref = block_ref if prev["drawn"] == 2 and T > 1 else token_ref
    a, t = ref(p, q[:T - 1], d[:T - 1], seed, n)
    got = (cur["acc"], cur["tok"][0])
    if got != (a, t):
        return f"T {T} accepted {got[0]} then {got[1]}, the copy {a} then {t}"
    if cur["n"] != n + a + 1:
        return f"the next step starts at {cur['n']}, not {n + a + 1}"
    return None


def play(L, h, tap, seed, smp, tokens):
    """decodes a reply (to its end token at the latest) behind the prefill the caller has done, every cycle checked: (its
    cycles as (made by, verified in) pairs of Tap.read, what differs [(position, text)], cycles too close to call)"""
    out = (ctypes.c_int * (MAXD + 1))()
    L.mk_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int]
    prev, got, cycles, wrong, close = tap.read(), 1, [], [], 0
    while got < tokens:
        n = L.mk_step(h, out, len(out))
        if n < 0:
            raise RuntimeError(L.mk_last_error().decode(errors="replace"))
        cur = tap.read()
        try:
            err = check(prev, cur, seed, smp)
            if err:
                wrong.append((prev["n"], err))
        except Close:
            close += 1
        cycles.append((prev, cur))
        got, prev = got + n, cur
        if any(L.mk_is_eog(h, t) for t in out[:n]):
            break
    return cycles, wrong, close


def sampler(temp, top_k, top_p, min_p):
    """the request's values as the device holds them"""
    f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # noqa: E731
    return dict(top_k=top_k, temp=f32(temp), top_p=f32(top_p), min_p=f32(min_p))


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("lib")
    ap.add_argument("model")
    ap.add_argument("draft_vocab")
    ap.add_argument("--ctx", type=int, default=0, help="default: what the run needs")
    ap.add_argument("--drafts", type=int, default=7)
    ap.add_argument("--ids")
    ap.add_argument("--prefix", type=int, default=0, help="only the first N ids of the prompt")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--policy", action="append")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence", type=float, default=0.0)
    ap.add_argument("--save")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))
    import mk_engine
    smp = sampler(a.temp, a.top_k, a.top_p, a.min_p)
    ids = [int(x) for x in open(a.ids).read().split()] if a.ids else None
    ctx = a.ctx or ((len(ids) if ids else 64) + a.tokens + 1024 + 1023) // 1024 * 1024
    eng = mk_engine.Engine(a.lib, a.model, ctx, a.drafts, a.draft_vocab, 1)  # (q8_0, unless MK_KV says otherwise)
    L, h = eng.L, eng.h
    if ids is None:
        ids = list(eng.tokenize("Write a short story about a lighthouse keeper who finds a message in a bottle.\n\n"))
    if a.prefix:
        ids = ids[:a.prefix]
    L.mk_set_policy.restype, L.mk_set_policy.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]
    tap = Tap(L, h)

    def ok(r):
        if r < 0:
            raise RuntimeError(L.mk_last_error().decode(errors="replace"))
        return r

    def prompt(again):
        """the prompt on the device; again: from its checkpoint, a few positions before its end"""
        at = L.mk_committed(h) if again and L.mk_rewind_to_checkpoint(h) == 0 else 0
        if not 0 < at < len(ids):
            L.mk_reset(h)
            at = 0
        rest = (ctypes.c_int * (len(ids) - at))(*ids[at:])
        ok(L.mk_prefill_ck(h, rest, len(rest), (len(ids) - 1) // 16 * 16))
    saved = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:  # (a run that is stopped keeps the replies it has finished)
        return 1 if replies(a, L, h, tap, smp, prompt, ok, saved) else 0
    finally:
        if a.save:
            save(a.save, saved, len(ids))


def replies(a, L, h, tap, smp, prompt, ok, saved):
    """the runs --policy, --seeds and --tokens ask for, their cycles into saved: how many cycles differ"""
    bad = runs = 0
    for pol in a.policy or ["blk=0", "blk=1"]:
        ok(L.mk_set_policy(h, pol.encode()))
        cyc = tok = made = near = differ = 0
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            ok(L.mk_set_sampling(h, a.temp, a.top_p, a.top_k, a.min_p, seed))
            if a.presence:
                ok(L.mk_set_penalty(h, a.presence, 0.0))
            prompt(again=runs > 0)
            runs += 1
            cycles, wrong, close = play(L, h, tap, seed, smp, a.tokens)
            for at, err in wrong[:max(0, 5 - differ)]:
                print(f"  DIFFERS policy {pol!r} seed {seed} position {at}: {err}", flush=True)
            if a.save:
                saved += [(pol, seed, u, c) for u, c in cycles]
            cyc, near, differ = cyc + len(cycles), near + close, differ + len(wrong)
            tok, made = tok + sum(c["acc"] + 1 for _, c in cycles), made + sum(u["nd"] for u, _ in cycles)
        bad += differ
        print(f"{'FAIL' if differ else 'PASS'} policy {pol!r}: {cyc} cycles, {differ} differ, {near} too close to call; "
              f"{tok / max(cyc, 1):.3f} tokens and {made / max(cyc, 1):.2f} drafts per cycle", flush=True)
    return bad


def save(path, cycles, prompt):
    """a JSON line (policies, prompt length, counts), then little-endian arrays: per cycle 7 int64 (its policy's index, seed, start
    n, rows T, drafts made, accepted, how they were drawn), tok and tgt 16 int32 each, conf 16 floats; then the rows' and the
    proposals' lists of all cycles, 32 (float value, int32 id) each"""
    pols = sorted({c[0] for c in cycles})
    with open(path, "wb") as f:
        f.write(json.dumps(dict(policies=pols, prompt=prompt, cycles=len(cycles), rows=sum(len(c["rows"]) for _, _, _, c in cycles),
                                props=sum(len(u["props"]) for _, _, u, _ in cycles))).encode() + b"\n")
        for p, s, u, c in cycles:
            f.write(struct.pack("<7q", pols.index(p), s, u["n"], c["T"], u["nd"], c["acc"], u["drawn"]))
        for w, k, fmt in ((2, "tok", "<16i"), (3, "tgt", "<16i"), (2, "conf", "<16f")):
            for c in cycles:
                f.write(struct.pack(fmt, *c[w][k]))
        for w, k in ((3, "rows"), (2, "props")):
            for c in cycles:
                f.write(b"".join(c[w][k]))


if __name__ == "__main__":
    sys.exit(main())
