#!/usr/bin/env python3
"""How far decode and the KV caches are from the engine's own most exact path, on replies the model writes itself."""
import argparse
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
from array import array

import exactness as ex  # (the presets, a run's environment, the build's and the model file's ids)

DESCRIPTION = """\
Mean KL divergence of the engine's paths from its batched prefill on the fp16 KV cache, over the tokens of replies.
That path keeps the activations of every matrix product in fp16, where decode, like llama.cpp, first rounds them to 8
bits: it is the closest to exact arithmetic the engine has, and the reference here. (A reference on an 8-bit cache would
favour whatever reads the same rounded rows.) One run:
  1. the engine writes a sampled reply (temperature 1.0, top_p 0.95, top_k 20) to each prompt of TEXTS, all from this
     repository: short ones, and questions behind 4k to 38k tokens of code
  2. the reference path scores every reply token (exact.ref: the 256 most likely tokens of each position)
  3. each path of --runs scores the same tokens: decode:<cache> (the prompt read by prefill, the reply's rows by the
     decode kernel, as a server runs) or prefill:<cache>, on q8, D or F; kl.json keeps every row's KL
The intervals are 95% bootstraps over blocks of 32 rows. On the short texts every position is inside the presets' 8-bit
window: D and F read the same 8-bit rows there, q8's.
Two builds are compared on one text against one reference, never against each other: --ref DIR takes both from an
earlier run's --out and adds the difference of each path to that run's, row by row. Needs the GPU to itself."""

REF_K = 256
REC = struct.Struct(f"<2f{REF_K}i{REF_K}f")  # logit_stats.h's Rec: log p(next token), the mass outside the list, ids, log p
BLOCK = 32
CODE = os.path.join(ex.HERE, "bench", "suite", "prompts", "pf38k.txt")
# (name, bytes of CODE before the question, thinking, the question)
TEXTS = (
    ("prime", 0, False, "Write a Python function that checks whether a number is prime, with a docstring and a few doctests."),
    ("hash map", 0, False, "Explain how a hash map works internally, including collision handling and resizing, for a junior developer."),
    ("story", 0, False, ex.PROMPTS["story"]),
    ("migration", 0, True, "Give me a step-by-step plan for migrating a Flask REST API to FastAPI, including testing and deployment."),
    ("header", 0, True, ex.PROMPTS["code"]),
    ("essay", 0, True, ex.ESSAY),
    ("code 4k, what it does", 11000, False, "Explain what this file does, section by section, for somebody who has never seen it."),
    ("code 4k, a bug", 11000, True, "Which function here is the most likely to hold a bug? Show the lines and a test that would find it."),
    ("code 12k, a review", 32000, True, "Review this file for a colleague who will maintain it: what is clear, what is risky, what to change first."),
    ("code 38k, a port", 100000, True, "Plan a port of this file to a GPU with half the memory: what stays, what goes, in which order."),
)
GROUPS = (("short prompts", lambda t: not t[1]), ("behind 4k to 38k tokens", lambda t: t[1] > 0))


def user_text(size, ask):
    if not size:
        return ask
    with open(CODE, "rb") as f:
        code = f.read(size)
    return code[:code.rindex(b"\n")].decode("utf-8", "replace") + "\n\n" + ask


def write_replies(a):
    """(a process of its own, which gives the VRAM back) the prompts' and their sampled replies' ids to a.seqs"""
    sys.path.insert(0, os.path.join(ex.HERE, "server"))
    import mk_engine
    eng = mk_engine.Engine(a.lib, a.model, 49152, 7, a.draft_vocab, 1)
    seqs = []
    for k, (name, size, think, ask) in enumerate(TEXTS):
        prompt = eng.tokenize(f"<|im_start|>user\n{user_text(size, ask)}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                              + ("" if think else "\n</think>\n\n"))
        eng.reset()
        eng.set_sampling(1.0, 0.95, 20, 0.0, 7 + k)
        reply = [eng.prefill(prompt)]
        while len(reply) < a.n and not any(map(eng.is_eog, reply)):
            reply += eng.step()
        end = next((i + 1 for i, t in enumerate(reply) if eng.is_eog(t)), a.n)
        seqs.append({"name": name, "prompt": prompt, "reply": reply[:min(end, a.n)]})
        print(f"     {name}: {len(prompt):,} tokens, a reply of {len(seqs[-1]['reply'])}", flush=True)
    with open(a.seqs, "w", encoding="utf-8") as f:
        json.dump({"n_vocab": eng.L.mk_n_vocab(eng.h), "seqs": seqs}, f)
    sys.stdout.flush()
    os._exit(0)  # (no interpreter teardown beside a live engine)


def write_ref(path, n_vocab, seqs):
    """a reference file (logit_stats.h) that asks for these sequences' reply rows; its distributions are placeholders"""
    row = REC.pack(-1.0, 0.0, *range(REF_K), *[-math.log(REF_K)] * REF_K)
    with open(path, "wb") as f:
        f.write(b"MKREF01\0" + struct.pack("<3i", n_vocab, REF_K, len(seqs)))
        for s in seqs:
            toks = s["prompt"] + s["reply"]
            f.write(struct.pack("<2i", len(toks), len(s["prompt"]) - 1) + array("i", toks).tobytes())
        for s in seqs:
            f.write(row * len(s["reply"]))


def read_ref(path):
    """[(sequence, its first scored position, [record])] of a reference file"""
    with open(path, "rb") as f:
        if f.read(8) != b"MKREF01\0":
            raise ValueError(f"{path}: not a reference file")
        _, k, n = struct.unpack("<3i", f.read(12))
        if k != REF_K:
            raise ValueError(f"{path}: lists of {k} tokens")
        seqs = []
        for _ in range(n):
            length, first = struct.unpack("<2i", f.read(8))
            seqs.append((array("i", f.read(4 * length)), first))
        return [(t, first, [REC.unpack(f.read(REC.size)) for _ in range(len(t) - 1 - first)]) for t, first in seqs]


def row_kl(p, q):
    """KL(p || q) of two records over p's list, the rest as one bucket, as logit_stats.h's compare. A token q does not list
    counts with q's last listed probability, which it cannot exceed: that row's KL is a lower bound"""
    known, floor = dict(zip(q[2:2 + REF_K], q[2 + REF_K:])), q[-1]
    kl = mass = 0.0
    for i, lp in zip(p[2:2 + REF_K], p[2 + REF_K:]):
        lq = known.get(i, floor)
        kl += math.exp(lp) * (lp - lq)
        mass += math.exp(lq)
    if p[1] > 0:
        kl += p[1] * (math.log(p[1]) - math.log(max(1.0 - mass, 1e-12)))
    return kl


def interval(seqs, reps=2000):
    """the 95% interval of the mean of the rows in seqs [[value]], by a bootstrap over blocks of BLOCK rows"""
    blocks = [(sum(b), len(b)) for s in seqs for b in (s[i:i + BLOCK] for i in range(0, len(s), BLOCK))]
    rng, means = random.Random(3), []
    for _ in range(reps):
        pick = rng.choices(blocks, k=len(blocks))
        means.append(sum(x for x, _ in pick) / sum(n for _, n in pick))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def mean(seqs):
    return sum(map(sum, seqs)) / sum(map(len, seqs))


def nats(x, sign=""):
    return f"{round(x, 6) + 0.0:{sign}.6f}"  # (+ 0.0: a KL a rounding error below 0 is not "-0.000000")


REFERENCE = "prefill:f16"  # (path:cache; a kl.json that names none was scored against prefill on q8_0 rows, prefill:q8)


def score(a, name, ref, path, preset, out):
    """one CLI run: the rows of ref scored by a path on a cache, its records to out; the mean KL it reports"""
    cmd = [a.bin, "-m", a.model, "-c", str(a.ctx), "--kv", "f16" if preset == "f16" else "q8", "--kld", ref, "--ref-out", out, "--score-path", path]
    log = os.path.join(a.out, re.sub(r"\W+", "_", name))
    with open(log + ".out", "wb") as o, open(log + ".err", "wb") as e:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=o, stderr=e, env={**ex.run_env(), "MK_VERBOSE": "1", **ex.PRESETS["q8" if preset == "f16" else preset]}).returncode
    with open(log + ".err", encoding="utf-8", errors="replace") as f:
        err = f.read()
    if rc or (preset not in ("q8", "f16") and not re.search(ex.WINDOW_ON, err)):
        raise SystemExit(f"FAIL {name}: exit {rc}" + ("" if rc else ", and no KV window in its log") + f"\n{ex.tail(log + '.err')}")
    with open(log + ".out", encoding="utf-8", errors="replace") as f:
        return float(re.search(r"^KL\(ref \|\| this\) +mean (\S+)", f.read(), re.M)[1])


def compare_rows(exact, run, name, reported):
    """each sequence's row KLs and how many top tokens agree; the CLI's own mean, over the full vocabulary, must match"""
    kls, top = [], 0
    for (toks, first, p), (toks2, first2, q) in zip(exact, run, strict=True):
        if toks != toks2 or first != first2:
            raise SystemExit(f"FAIL {name}: it scored other sequences than the reference's")
        kls.append([row_kl(x, y) for x, y in zip(p, q, strict=True)])
        top += sum(x[2] == y[2] for x, y in zip(p, q))
    if abs(mean(kls) - reported) > 0.02 * reported + 2e-6:
        raise SystemExit(f"FAIL {name}: mean KL {mean(kls):.3g} from its records, {reported:.3g} in its report")
    return kls, top


def main():
    dll = ("qwen38_mk.exe", "qwen38mk.dll") if ex.WIN else ("qwen38_mk", "libqwen38mk.so")
    ap = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", default=os.environ.get("MK_MODEL"), help="the GGUF (default: MK_MODEL)")
    ap.add_argument("--out", default="kl-out", help="output directory (default kl-out)")
    ap.add_argument("--ref", metavar="DIR", help="an earlier run's --out: its replies, its exact.ref, and a comparison with it")
    ap.add_argument("--runs", default="decode:q8,decode:D,decode:F,prefill:q8,prefill:D,prefill:F", help="paths and caches to score (default %(default)s)")
    ap.add_argument("-n", type=int, default=384, help="tokens per reply, at most (default 384)")
    ap.add_argument("--bin", default=os.path.join(ex.HERE, dll[0]), help="the CLI")
    ap.add_argument("--lib", default=os.path.join(ex.HERE, dll[1]), help="the library that writes the replies")
    ap.add_argument("--draft-vocab", default=os.path.join(ex.HERE, "draft_vocab_32k.bin"), help="(default: draft_vocab_32k.bin)")
    ap.add_argument("--seqs", help=argparse.SUPPRESS)  # (write_replies' process)
    a = ap.parse_args()
    if not a.model or not os.path.isfile(a.model):
        ap.error(f"no model file {a.model!r} (-m or MK_MODEL)")
    if a.seqs:
        write_replies(a)
    runs = [tuple(r.split(":")) for r in a.runs.split(",")]
    if any(len(r) != 2 or r[0] not in ("decode", "prefill") or r[1] not in ex.PRESETS for r in runs):
        ap.error("--runs: decode:<cache> or prefill:<cache>, the caches " + ", ".join(ex.PRESETS))
    for f in (a.bin, a.lib):
        if not os.path.isfile(f):
            ap.error(f"no {f}: build it (make / build.ps1), or pass --bin and --lib")
    os.makedirs(a.out, exist_ok=True)
    seq_file, exact_ref = (os.path.join(a.ref or a.out, f) for f in ("seqs.json", "exact.ref"))
    old = None
    if a.ref and not os.path.isfile(exact_ref):
        ap.error(f"--ref {a.ref}: no exact.ref there (a run made with --ref has none of its own: give the one it was scored against)")
    if a.ref:
        with open(os.path.join(a.ref, "kl.json"), encoding="utf-8") as f:
            old = json.load(f)
        if old["model_id"] != ex.file_id(a.model):
            raise SystemExit(f"FAIL {a.ref} ran another model file")
    else:
        print("== the replies", flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "-m", a.model, "--lib", a.lib, "--draft-vocab", a.draft_vocab, "-n", str(a.n),
                            "--seqs", seq_file], stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**ex.run_env(), **ex.PRESETS["q8"]})
        if r.returncode:
            raise SystemExit(f"FAIL the replies: exit {r.returncode}\n" + r.stderr.decode(errors="replace")[-2000:])
    with open(seq_file, encoding="utf-8") as f:
        d = json.load(f)
    seqs = d["seqs"]
    a.ctx = max(len(s["prompt"]) + len(s["reply"]) for s in seqs) // 1024 * 1024 + 2048
    if not a.ref:
        print("== the reference: " + REFERENCE, flush=True)
        ask = os.path.join(a.out, "ask.ref")
        write_ref(ask, d["n_vocab"], seqs)
        score(a, "reference", ask, *REFERENCE.split(":"), exact_ref)
        os.remove(ask)
    exact = read_ref(exact_ref)
    reference = old.get("reference", "prefill:q8") if a.ref else REFERENCE
    result = {"reference": reference, "model": os.path.basename(a.model), "model_id": ex.file_id(a.model), "build": ex.build_info(), "platform": sys.platform,
              "names": [s["name"] for s in seqs], "rows": [len(s["reply"]) for s in seqs], "kl": {}, "top": {}}
    if a.ref:  # (this build's own reference path against the earlier run's: 0 while the prefill kernels are the same)
        own = tuple(reference.split(":"))
        runs = [own] + [r for r in runs if r != own]
    for path, cache in runs:
        name = f"{path}:{cache}"
        print(f"== {name}", flush=True)
        out = os.path.join(a.out, name.replace(":", "_") + ".ref")
        said = score(a, name, exact_ref, "mixed" if path == "decode" else "prefill", cache, out)
        result["kl"][name], result["top"][name] = compare_rows(exact, read_ref(out), name, said)
        os.remove(out)
    with open(os.path.join(a.out, "kl.json"), "w", encoding="utf-8") as f:
        json.dump(result, f)
    show(result, old, a.ref)
    return 0


def show(result, old=None, ref=None):
    """the table: a path per line, the mean KL [95% interval] of each group of texts, and with an earlier run the
    difference to it (this run's minus the earlier one's)"""
    group = {t[0]: g for g, (_, member) in enumerate(GROUPS) for t in TEXTS if member(t)}
    picks = [[i for i, n in enumerate(result["names"]) if group.get(n, 0) == g] for g in range(len(GROUPS))]
    rows = [sum(result["rows"][i] for i in p) for p in picks]
    print(f"\n{result['model']}, {result['build']}, {result['platform']}: KL to {result['reference']}, nats")
    print("| path | " + " | ".join(f"{name}, {n:,} rows" for (name, _), n in zip(GROUPS, rows)) + " | top token agrees |")
    print("|---" * (len(GROUPS) + 2) + "|")
    for name, kls in result["kl"].items():
        cells = []
        for p in picks:
            part = [kls[i] for i in p]
            lo, hi = interval(part)
            cells.append(f"{nats(mean(part))} [{nats(lo)}, {nats(hi)}]")
        print(f"| {name} | " + " | ".join(cells) + f" | {100 * result['top'][name] / sum(rows):.3f}% |")
    if not old:
        return
    print(f"\nagainst {ref} ({old['build']}, {old['platform']}): the difference on the same rows")
    for name, kls in result["kl"].items():
        was = old["kl"].get(name) or ([[0.0] * n for n in old["rows"]] if name == result["reference"] else None)
        if was is None:
            print(f"| {name} | not in it |")
            continue
        cells = []
        for p in picks:
            diff = [[x - y for x, y in zip(kls[i], was[i], strict=True)] for i in p]
            lo, hi = interval(diff)
            cells.append(f"{nats(mean(diff), '+')} [{nats(lo, '+')}, {nats(hi, '+')}]")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    sys.exit(main())
