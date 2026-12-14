#!/usr/bin/env python3
"""Extend a draft vocabulary (int32 token ids, as tools/vocab_freq writes it) with the K tokens the model itself emits most
often outside it, counted over MK_SPEC_LOG captures (MK_SPEC_LOG_FILE of a -DMK_SPEC_LOG=1 build: a {"prompt"} line per
request, then a {"n"} line per decode cycle whose "o" lists the tokens it emitted).

  python3 tools/vocab_outputs.py BASE.bin OUT.bin K FAMILY=LOG.jsonl [FAMILY=LOG.jsonl ...] [--min-prompts N]

Each FAMILY=LOG names the traffic a capture holds (several captures may share a family). Every family weighs the same:
an id's score is the sum, over the families, of its share of that family's emitted tokens. Ids emitted in at least N
distinct prompts (default 2) rank before the others, so one prompt's identifiers do not crowd out the common tokens;
ties go to the larger raw count, then the smaller id. OUT.bin is BASE.bin unchanged, then the first K ids in rank order
(fewer when fewer qualify; K and the count written are even: the draft head reads rows in pairs).
"""
import argparse
import collections
import hashlib
import json
import struct
import sys


def read_ids(path):
    raw = open(path, "rb").read()
    if len(raw) % 4:
        raise SystemExit(f"{path}: {len(raw)} bytes, not whole 4-byte ids")
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def requests(path):
    """(prompt key, emitted ids) per request of a spec log"""
    key, out = None, None
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b'{"prompt"'):
                if out:
                    yield key, out
                ids = json.loads(line)["ids"]
                key, out = hashlib.sha1(struct.pack(f"<{len(ids)}i", *ids)).digest(), []
            elif line.startswith(b'{"n"') and out is not None:
                # (the cycle line's "o" list, as slog_cycle writes it; its "q" / "p" lists are long: not parsed)
                i0 = line.find(b'"o":[')
                if i0 < 0:
                    raise SystemExit(f"{path}: a cycle line without \"o\"")
                i1 = line.index(b"]", i0)
                out.extend(int(x) for x in line[i0 + 5:i1].split(b",") if x.strip())
    if out:
        yield key, out


def rank(base, captures, min_prompts):
    """the ids outside base emitted in the captures [(family, path)], best first"""
    inb = set(base)
    cnt, prompts = collections.Counter(), collections.defaultdict(set)
    fam_cnt, fam_tot = collections.defaultdict(collections.Counter), collections.Counter()
    for fam, path in captures:
        for key, out in requests(path):
            fam_tot[fam] += len(out)
            for t in out:
                if t in inb:
                    continue
                cnt[t] += 1
                fam_cnt[fam][t] += 1
                prompts[t].add(key)
    score = collections.Counter()
    for fam, c in fam_cnt.items():
        for t, n in c.items():
            score[t] += n / fam_tot[fam]
    return sorted(cnt, key=lambda t: (len(prompts[t]) < min_prompts, -score[t], -cnt[t], t))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("k", type=int)
    ap.add_argument("captures", nargs="+", metavar="FAMILY=LOG.jsonl")
    ap.add_argument("--min-prompts", type=int, default=2)
    a = ap.parse_args()
    if a.k < 0 or a.k % 2:
        raise SystemExit(f"K = {a.k}: an even count of rows (the draft head reads rows in pairs)")
    caps = []
    for c in a.captures:
        fam, sep, path = c.partition("=")
        if not sep or not fam or not path:
            raise SystemExit(f"{c!r}: FAMILY=LOG.jsonl")
        caps.append((fam, path))
    base = read_ids(a.base)
    add = rank(base, caps, a.min_prompts)[:a.k]
    add = add[:len(add) // 2 * 2]
    ids = base + add
    with open(a.out, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    print(f"{a.out}: {len(base)} base ids + {len(add)} model-output ids = {len(ids)}", file=sys.stderr)


if __name__ == "__main__":
    main()
