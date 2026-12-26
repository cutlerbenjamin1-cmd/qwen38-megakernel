#!/usr/bin/env python3
"""bench/attn_bench.cu keeps copies of the engine's device helpers (KV formats, window ring, tile sources, the MMA / cp.async
wrappers) and of the host launch plan a2_plan. This checks that each copy is the engine's current text (comments and
whitespace aside), so the bench never tests a stale copy. Exit status 1 on a difference or a definition not found.
  python3 bench/attn_copies.py [repo]"""
import os
import re
import sys

repo = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# name -> the engine file that defines it
COPIES = {n: "qwen38_mk.cu" for n in ("cp_async16 mma16816 kv_ws kv_wsm KvFmt kv_fmt kv_ring_tile kv_tile_src kv_src kv_hi kv_hi4 "
                                      "kv_spread4 kv_rows_expand kv_tile_expand wsum wmax").split()}
COPIES.update({n: "prefill_gemm.cuh" for n in "cpa_commit cpa_wait ldsm_x4 hmma16 hmma16z u2h".split()})
COPIES["a2_plan"] = "prefill_host.cu"


def definition(text, name):
    """the first definition of name at column 0 (with a bare template line before it), braces balanced; None if none"""
    lines = text.split("\n")
    pat = re.compile(r"^(?:template <[^\n]*?>\s*)?(?:__device__ |inline |static )[^\n]*?\b" + name + r"\s*\(|^struct " + name + r"\b")
    for i, ln in enumerate(lines):
        if not pat.match(ln):
            continue
        s = i - 1 if i > 0 and lines[i - 1].startswith("template") and "(" not in lines[i - 1] else i
        depth, j, opened = 0, i, False
        while j < len(lines):
            code = lines[j].split("//")[0]
            depth += code.count("{") - code.count("}")
            opened = opened or "{" in code
            if opened and depth == 0:
                return "\n".join(lines[s:j + 1])
            j += 1
    return None


def norm(t):
    t = re.sub(r"/\*.*?\*/", " ", t, flags=re.S)
    t = "\n".join(ln.split("//")[0] for ln in t.split("\n"))
    return " ".join(t.split())


bench = open(os.path.join(repo, "bench", "attn_bench.cu"), encoding="utf-8").read()
texts = {}
bad = []
for name, f in COPIES.items():
    if f not in texts:
        texts[f] = open(os.path.join(repo, f), encoding="utf-8").read()
    e, b = definition(texts[f], name), definition(bench, name)
    if e is None or b is None:
        bad.append(f"{name}: no definition in {f if e is None else 'bench/attn_bench.cu'}")
    elif norm(e) != norm(b):
        bad.append(f"{name}: bench/attn_bench.cu's copy differs from {f}'s")
for m in bad:
    print("attn_copies:", m)
if bad:
    sys.exit(1)
print(f"attn_copies: {len(COPIES)} copies in bench/attn_bench.cu are the engine's text")
