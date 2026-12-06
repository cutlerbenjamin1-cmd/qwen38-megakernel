"""Copy suite: decode on replies that copy their prompt (the workload of lookup drafts), over the C API.
usage: python -I bench/suite/copy_client.py MODEL --label L --out copy.jsonl [--lib LIB] [--draft 7] [--ctx 49152]
                                            [--policy SPEC] [--tests verbatim,edit,quote,revert,short,long] [--reps 1]
                                            [--record FILE] [--digest] [--draft-vocab FILE] [--gpu N|none]
       python -I bench/suite/copy_client.py --table copy.jsonl [more.jsonl ...]
Requests (greedy, thinking off, each on a fresh sequence: mk_reset, mk_prefill, then mk_step until an end-of-generation
token or the request's token limit), the documents cut from prompts/pf38k.txt (hash-checked against items.json):
  verbatim: its first ~25k tokens, then "reproduce the first 60 lines" (~1,080 tokens out)
  edit:     two files of ~1,024 tokens, each returned in full with one line inserted
  quote:    a ~7.5k-token file, then "quote the function main_control verbatim, then explain it"
  revert:   a ~1,024-token file after a three-hunk change, the change as a unified diff, then "return the file as it was
            before" (both sides of the diff are near-identical text: the case for the lookup's backoff)
  short:    the speed client's four short prompts (512 tokens; the regression rows, no copying)
  long:     pf38k.txt (~38k tokens), then the speed client's question (256 tokens)
One JSON line per request in --out: prompt tokens, prefill seconds, the reply's tokens and decode seconds (the mk_step
calls' wall time), its cycles, drafted and accepted tokens, the cycles that verified more than 8 tokens (the deep pass of
a -DMK_MAXD=16 build), the lookup cycles with their drafts and accepted drafts (a library with lookup: mk_stats2 values
7-9), and the sha256 of the reply's token ids. --policy goes to mk_set_policy (MK_POLICY keys, e.g. copy=1,ctail=0).
--record FILE appends each request's whole sequence (prompt and reply ids, spaces between) as one line: the file
MK_COPY_ORACLE reads, run with MK_COPY_ORACLE=FILE and copy=1 on the same tests for the ceiling of a perfect lookup.
--digest (slow, for exactness runs): after each request, a hash per attention slot (the MTP layer's last) of the KV rows
of the prompt and the reply's first DIGEST_ROWS positions (mk_state_digest's row hashes).
--table: per label and test the token-weighted tok/s (all decode tokens over all decode seconds), tokens per cycle, ms per
cycle, draft acceptance, the share of wide cycles and of lookup cycles with their acceptance; then whether every label
gave each request the same token ids and, with --digest, the same KV rows (greedy: the lookup changes which drafts are
verified, never the output or the state).
Needs libqwen38mk.so (or qwen38mk.dll) built from this tree, and a context of at least 40,000 tokens for long."""
import argparse
import ctypes
import difflib
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from speed_client import PROMPTS  # noqa: E402

REPO = os.path.dirname(os.path.dirname(C.HERE))
TESTS = ["verbatim", "edit", "quote", "revert", "short", "long"]
WIDE_T = 8  # cycles verifying more tokens than this ran the deep pass
DIGEST_ROWS = 128  # --digest: the reply's positions whose KV rows are compared (fewer than every test's reply has)


def wrap(t):  # one user turn, thinking off (the chat template's shape)
    return f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def fence(lines, lang="cpp"):
    return f"```{lang}\n" + "\n".join(lines) + "\n```"


def line_slice(lines, start, nbytes):
    """lines[start:end], end the first line at which the slice holds nbytes (newlines counted)"""
    end, size = start, 0
    while end < len(lines) and size < nbytes:
        size += len(lines[end]) + 1
        end += 1
    return lines[start:end]


def revert_case(r):
    """r with three hunks changed (from the bottom up: a number at ~80% raised by one, a comment line inserted after the
    line at ~50%, the line at ~20% deleted), and the change as a unified diff"""
    m = list(r)
    nb = [j for j, ln in enumerate(m) if ln.strip()]
    a, b, c = nb[len(nb) // 5], nb[len(nb) // 2], nb[4 * len(nb) // 5]
    k = next(j for j in range(c, len(m)) if re.search(r"\b\d+\b", m[j]))
    m[k] = re.sub(r"\b(\d+)\b", lambda x: str(int(x.group(1)) + 1), m[k], count=1)
    m.insert(b + 1, re.match(r"\s*", m[b]).group(0) + "// NOTE: hot path")
    del m[a]
    diff = list(difflib.unified_diff(r, m, "a/kernel.cu", "b/kernel.cu", lineterm=""))
    return m, diff


def workloads(src, tests):
    """[(test, item, prompt text, token limit)] in run order"""
    lines = src.split("\n")
    w = []
    if "verbatim" in tests:
        doc = line_slice(lines, 0, 65700)  # (~25k tokens: pf38k.txt has 2.63 bytes per token)
        w.append(("verbatim", 0, f"Here is a source file:\n\n{fence(doc)}\n\nReproduce the first 60 lines of this file exactly "
                                 "as they are, in one code block, and write nothing else.", 1536))
    if "edit" in tests:
        for i, start in enumerate((700, 1119)):
            f = line_slice(lines, start, 2700)
            body = [ln.strip() for ln in f]
            j = next(j for j in range(len(f) // 2, len(f)) if body[j] and body.count(body[j]) == 1)
            w.append(("edit", i, f"Here is a source file:\n\n{fence(f)}\n\nReturn the complete file with exactly one change: "
                                 f"insert the line `// TODO: review` directly before the line `{body[j]}`. Reply with the "
                                 "whole file in one code block and nothing else.", 1536))
    if "quote" in tests:
        q = next(i for i, ln in enumerate(lines) if ln.startswith("__device__ void main_control("))
        w.append(("quote", 0, f"Here is a source file:\n\n{fence(lines[q - 300:q + 200])}\n\nQuote the function `main_control` "
                              "from this file verbatim in one code block, then explain what it does, step by step.", 1536))
    if "revert" in tests:
        r = line_slice(lines, 1336, 2700)
        m, diff = revert_case(r)
        w.append(("revert", 0, f"Here is a source file after a change:\n\n{fence(m)}\n\nThis is the change, as a unified "
                               f"diff:\n\n{fence(diff, 'diff')}\n\nRevert the change: reply with the complete file as it was "
                               "before the change, in one code block, and nothing else.", 1536))
    if "short" in tests:
        w += [("short", i, p, 512) for i, p in enumerate(PROMPTS)]
    if "long" in tests:
        w.append(("long", 0, src + "\n\nWhat is the main purpose of the code above? Answer in detail.", 256))
    return w


class Eng:
    def __init__(self, lib, model, ctx, n_draft, dv):
        L = self.L = ctypes.CDLL(lib)
        vp, ip, cp, i32 = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int
        sig = {
            "mk_new": (vp, [cp, i32, i32, cp, i32]),
            "mk_last_error": (cp, []),
            "mk_build_info": (cp, []),
            "mk_tokenize": (i32, [vp, cp, i32, ip, i32]),
            "mk_set_policy": (i32, [vp, cp]),
            "mk_set_sampling": (i32, [vp, ctypes.c_float, ctypes.c_float, i32, ctypes.c_float, ctypes.c_ulonglong]),
            "mk_prefill": (i32, [vp, ip, i32]),
            "mk_step": (i32, [vp, ip, i32]),
            "mk_reset": (None, [vp]),
            "mk_sequence": (i32, [vp, ip, i32]),
            "mk_is_eog": (i32, [vp, i32]),
            "mk_stats2": (i32, [vp, ctypes.POINTER(ctypes.c_longlong), i32]),
            "mk_state_digest": (i32, [vp, ctypes.POINTER(ctypes.c_ulonglong), i32]),
            "mk_free": (None, [vp]),
        }
        for name, (res, args) in sig.items():
            if not hasattr(L, name):
                raise SystemExit(f"{lib}: no {name} (a library built from an older tree)")
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        self.h = L.mk_new(model.encode(), ctx, n_draft, dv.encode() if dv else None, 1)  # (the q8_0 KV cache)
        if not self.h:
            raise SystemExit(f"mk_new: {self.err()}")
        self.check(L.mk_set_sampling(self.h, 0.0, 1.0, 1, 0.0, 0), "mk_set_sampling")
        self.build = json.loads((L.mk_build_info() or b"{}").decode())
        self.buf = (ctypes.c_int * 64)()

    def err(self):
        return (self.L.mk_last_error() or b"").decode()

    def check(self, r, what):
        if r < 0:
            raise SystemExit(f"{what}: {self.err()}")
        return r

    def tokenize(self, text):
        b = text.encode()
        out = (ctypes.c_int * (len(b) + 16))()
        return list(out[:self.check(self.L.mk_tokenize(self.h, b, len(b), out, len(b) + 16), "mk_tokenize")])

    def stats(self, cap=11):
        """mk_stats2's values (cycles, drafted, accepted, last T, ..., [7..9] lookup cycles, drafts, accepted ones)"""
        out = (ctypes.c_longlong * cap)()
        n = self.L.mk_stats2(self.h, out, cap)
        if n < 4:
            raise SystemExit(f"mk_stats2: {self.err() or f'{n} values'}")
        return list(out[:n])

    def sequence(self):
        n = self.check(self.L.mk_sequence(self.h, None, 0), "mk_sequence")
        out = (ctypes.c_int * max(n, 1))()
        return list(out[:self.check(self.L.mk_sequence(self.h, out, n), "mk_sequence")])

    def kv_rows(self, upto):
        """per attention slot (the MTP layer's last), the sha256 of its K / V row hashes at positions < upto (None: the
        sequence has not committed that far). mk_state_digest: 8 header words ([1] committed n, [5] slots, [6] kv heads),
        then n row hashes per (slot, K / V, kv head)"""
        m = self.check(self.L.mk_state_digest(self.h, None, 0), "mk_state_digest")
        w = (ctypes.c_ulonglong * m)()
        self.check(self.L.mk_state_digest(self.h, w, m), "mk_state_digest")
        n, slots, heads = w[1], w[5], w[6]
        if n < upto:
            return None
        out = []
        for s in range(slots):
            h = hashlib.sha256()
            for b in range(2 * heads):
                at = 8 + (s * 2 * heads + b) * n
                h.update(b"".join(x.to_bytes(8, "little") for x in w[at:at + upto]))
            out.append(h.hexdigest())
        return out

    def run(self, toks, limit):
        """one request on a fresh sequence: (reply ids, prefill s, decode s, cycles, wide cycles, stats before, after)"""
        self.L.mk_reset(self.h)
        arr = (ctypes.c_int * len(toks))(*toks)
        t0 = time.perf_counter()
        first = self.check(self.L.mk_prefill(self.h, arr, len(toks)), "mk_prefill")
        pf = time.perf_counter() - t0
        s0, out, dec, cyc, wide = self.stats(), [first], 0.0, 0, 0
        done = bool(self.L.mk_is_eog(self.h, first))
        while not done and len(out) < limit:
            t = time.perf_counter()
            n = self.check(self.L.mk_step(self.h, self.buf, len(self.buf)), "mk_step")
            dec += time.perf_counter() - t
            cyc += 1
            wide += self.stats(4)[3] > WIDE_T
            if n == 0:
                break
            for j in range(n):
                out.append(self.buf[j])
                if self.L.mk_is_eog(self.h, self.buf[j]) or len(out) >= limit:
                    done = True
                    break
        return out, pf, dec, cyc, wide, s0, self.stats()


class Client:
    def __init__(self, a):
        self.label, self.gpu, self.policy, self.digest = a.label, C.Gpu(a.gpu), a.policy, a.digest
        self.out = open(a.out, "a", encoding="utf-8")
        self.rec = open(a.record, "a", encoding="utf-8") if a.record else None
        self.e = Eng(a.lib, a.model, a.ctx, a.draft, a.draft_vocab or None)
        if a.policy is not None:
            self.e.check(self.e.L.mk_set_policy(self.e.h, a.policy.encode()), "mk_set_policy")
        self.meta = {"draft": a.draft, "ctx": a.ctx, "policy": a.policy, "maxd": self.e.build.get("maxd")}

    def write(self, rec):
        self.out.write(json.dumps(rec) + "\n")
        self.out.flush()

    def gpu_state(self, tag):  # (as the speed client: clocks and temperature move whole sessions)
        v = self.gpu.query("temperature.gpu,clocks.sm,clocks.mem,fan.speed,power.draw,power.limit")
        if v is None:
            return
        t, sm, mem, fan, pw, lim = v
        self.write({"label": self.label, "test": f"gpu_{tag}", "temp_c": t, "sm_mhz": sm, "mem_mhz": mem, "fan_pct": fan,
                    "power_w": pw, "power_limit_w": lim})
        print(f"== {self.label}: GPU {tag}: {t} C, SM {sm} MHz, mem {mem} MHz, fan {fan}%, {pw} W of {lim} W", flush=True)

    def req(self, test, item, text, limit, rep=0, record=True):
        toks = self.e.tokenize(wrap(text))
        out, pf, dec, cyc, wide, s0, s1 = self.e.run(toks, limit)
        d = [b - a for a, b in zip(s0, s1)]
        cp = d[7:10] if len(d) >= 10 else [None] * 3
        n = len(out) - 1  # (decode tokens: the first one comes from the prefill)
        finish = "eog" if self.e.L.mk_is_eog(self.e.h, out[-1]) else "length"
        rec = {"label": self.label, "test": test, "item": item, "rep": rep, "prompt_tokens": len(toks), "prefill_s": round(pf, 4),
               "n": n, "dec_s": round(dec, 5), "cycles": cyc, "drafted": d[1], "accepted": d[2], "wide": wide,
               "cp_cycles": cp[0], "cp_drafted": cp[1], "cp_accepted": cp[2], "finish": finish,
               "ids_sha": hashlib.sha256(" ".join(map(str, out)).encode()).hexdigest(), **self.meta}
        if self.digest:
            rec["kv_sha"] = self.e.kv_rows(len(toks) + DIGEST_ROWS)
        if record:
            self.write(rec)
            if self.rec:
                self.rec.write(" ".join(map(str, self.e.sequence())) + "\n")
                self.rec.flush()
        tps = n / dec if dec > 0 else 0.0
        print(f"{self.label:10s} {test:8s} {item} prompt {len(toks):6d} | {n:5d} tok {tps:7.1f} tok/s, "
              f"{n / max(cyc, 1):5.2f} tok/cycle, {1e3 * dec / max(cyc, 1):6.2f} ms/cycle, wide {wide}/{cyc}"
              + (f", lookup {cp[0]}/{cyc} ({cp[2]}/{cp[1]} accepted)" if cp[0] is not None else "") + f" | {finish}",
              flush=True)


def table(paths):
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            recs += [r for r in map(json.loads, f) if "cycles" in r]
    labels = list(dict.fromkeys(r["label"] for r in recs))
    print(f"{'label':12s} {'test':8s} {'tok/s':>8s} {'tok/cyc':>8s} {'ms/cyc':>7s} {'acc':>6s} {'wide':>6s} {'lookup':>7s} "
          f"{'lk acc':>7s} {'reqs':>4s}")
    for lab in labels:
        for t in TESTS:
            rs = [r for r in recs if r["label"] == lab and r["test"] == t]
            if not rs:
                continue
            n, s, cyc = sum(r["n"] for r in rs), sum(r["dec_s"] for r in rs), sum(r["cycles"] for r in rs)
            dr, ac, wd = sum(r["drafted"] for r in rs), sum(r["accepted"] for r in rs), sum(r["wide"] for r in rs)
            has_cp = all(r.get("cp_cycles") is not None for r in rs)
            cc = sum(r["cp_cycles"] for r in rs) if has_cp else None
            cd = sum(r["cp_drafted"] for r in rs) if has_cp else None
            ca = sum(r["cp_accepted"] for r in rs) if has_cp else None
            pct = lambda x, y: f"{100 * x / y:5.1f}%" if x is not None and y else "     -"  # noqa: E731
            print(f"{lab:12s} {t:8s} {n / s if s else 0:8.1f} {n / cyc if cyc else 0:8.2f} {1e3 * s / cyc if cyc else 0:7.2f} "
                  f"{pct(ac, dr):>6s} {pct(wd, cyc):>6s} {pct(cc, cyc):>7s} {pct(ca, cd):>7s} {len(rs):4d}")
    # greedy: every label's reply to a request must be the same ids, and its KV rows (--digest) the same rows
    first, kv, bad, kvn = {}, {}, 0, 0
    for r in recs:
        k = (r["test"], r["item"], r.get("rep", 0))
        first.setdefault(k, (r["label"], r["ids_sha"]))
        if r["ids_sha"] != first[k][1]:
            bad += 1
            print(f"DIFFER: {r['test']} {r['item']} rep {r.get('rep', 0)}: {r['label']} against {first[k][0]}")
        if r.get("kv_sha"):
            kvn += 1
            kv.setdefault(k, (r["label"], r["kv_sha"]))
            slots = [s for s, (a, b) in enumerate(zip(r["kv_sha"], kv[k][1])) if a != b]
            if slots:
                bad += 1
                print(f"KV ROWS DIFFER: {r['test']} {r['item']} rep {r.get('rep', 0)}: {r['label']} against {kv[k][0]}, "
                      f"slots {slots} (the last: the MTP layer's)")
    print(f"replies: {len(first)} requests, {kvn} with KV row digests, "
          f"{'every label gave the same ids and rows' if not bad else f'{bad} differ'}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?", help="the GGUF (not with --table)")
    ap.add_argument("--table", nargs="+", metavar="JSONL", help="print the tables of these results files and exit")
    ap.add_argument("--label", help="label written into every record (one per configuration)")
    ap.add_argument("--out", help="results file (JSON lines, appended)")
    ap.add_argument("--lib", default=os.path.join(REPO, "qwen38mk.dll" if os.name == "nt" else "libqwen38mk.so"))
    ap.add_argument("--draft-vocab", default=os.path.join(REPO, "draft_vocab_32k.bin"), help="'' = none")
    ap.add_argument("--draft", type=int, default=7, help="MTP drafts per cycle (15: a -DMK_MAXD=16 build's deep pass)")
    ap.add_argument("--ctx", type=int, default=49152, help="context positions (long needs ~38.5k)")
    ap.add_argument("--policy", help="MK_POLICY keys for mk_set_policy (default: the engine's, MK_POLICY included)")
    ap.add_argument("--tests", default=",".join(TESTS), help="comma-separated, from " + ",".join(TESTS))
    ap.add_argument("--reps", type=int, default=1, help="runs of each request")
    ap.add_argument("--record", help="append each request's whole sequence (ids) to this file: MK_COPY_ORACLE's input")
    ap.add_argument("--digest", action="store_true", help="record a digest of each request's KV rows (slow; exactness runs)")
    ap.add_argument("--gpu", default="0", help="nvidia-smi GPU index for clock / power records, or none (default 0)")
    a = ap.parse_args()
    if a.table:
        sys.exit(table(a.table))
    if not (a.model and a.label and a.out):
        ap.error("MODEL, --label and --out are needed (or --table)")
    tests = [t for t in a.tests.split(",") if t]
    if any(t not in TESTS for t in tests):
        ap.error(f"--tests: from {','.join(TESTS)}")
    work = workloads(C.load_prompt(C.DATA, "pf38k"), tests)  # (pf38k.txt is in the repository: no data directory)
    c = Client(a)
    print(f"== {c.label}: build {c.e.build}, {a.draft} drafts, ctx {a.ctx}, policy {a.policy!r}", flush=True)
    # a card that idles at low clocks while the model loads would slow the first timed requests: ~3 s of decode first
    c.req("warmup", 0, PROMPTS[2], 512, record=False)
    c.gpu_state("start")
    for rep in range(a.reps):
        for test, item, text, limit in work:
            c.req(test, item, text, limit, rep)
    c.gpu_state("end")
    print("CLIENT_DONE", flush=True)


if __name__ == "__main__":
    main()
