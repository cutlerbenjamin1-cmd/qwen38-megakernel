#!/usr/bin/env python3
"""Lists where ptxas may choose a rounding in the engine's kernels: a float add or sub without a rounding modifier that takes
the result of a mul without one. nvcc's default (-fmad=true) lets ptxas make one fused operation of such a pair or leave it as
two, which gives other last bits, and it decides for each function by itself; but a row must have the same bits whatever the
number of rows in the launch and whichever device module computes it. One modifier on either of the two is enough to keep them
apart: __fmul_rn, __fadd_rn, __fsub_rn, __fmaf_rn, and fma2 / fms2 of qwen38_mk.cu for a sum of two products.
  python3 scripts/ptx_rounding.py [-v] [FILE ...]
FILE: a .ptx, or an object or library of the default build, which holds its PTX (cuobjdump takes it out; RELEASE=1 and DEV
builds hold none). Default: this tree's qwen38_mk.o and qwen38_slots.o. CPU only, about 10 s for both. The functions of NO_ROWS
may have such places; -v lists theirs too. A build with LINEINFO=1 gives the source lines.
Not seen: a product that goes through memory or a call (the functions that return floats are __noinline__), and what the front
end itself fuses, which is in the PTX as fma.rn.
Exit 0: no such place outside NO_ROWS; 1: some; 2: nothing to check."""
import collections
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from cubin_cmp import cuobjdump  # noqa: E402

# the sketches' functions: they choose which rows are multiplied. What they write into served bits is spelt out: sk_rotate's second
# digits (digits_at, digit2: tests/test_output_digits.py) and the norm scale
NO_ROWS = ("sk_rotate", "sd_rotate", "sk_head_open", "skb_open")
HEAD = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)")
INS = re.compile(r"^(?:@!?%\w+\s+)?([a-z][\w.]*)\s+(.*);")
FREE = re.compile(r"^(mul|add|sub)(?:\.ftz|\.sat)*\.f(?:16|32|64)(?:x2)?$")
COPY = re.compile(r"^(?:mov|neg|abs|selp)(?:\.ftz)?\.[bf](?:16|32|64)(?:x2)?$")
REG = re.compile(r"%\w+")
LOC = re.compile(r"^\.loc\s+(\d+)\s+(\d+)")


def function_name(mangled):
    """the last name of a mangled one (_ZN<unit><namespace>7lm_headILi2E..: lm_head), or the name as it is"""
    m = re.match(r"_ZN?K?L?", mangled)
    if not m:
        return mangled
    i, name = m.end(), mangled
    while (n := re.match(r"\d+", mangled[i:])):
        i += n.end()
        name = mangled[i:i + int(n.group())]
        i += int(n.group())
    return name


def functions(lines):
    """(mangled name, body lines) of each function that a PTX text defines"""
    name, depth, body = None, 0, []
    for ln in lines:
        if not depth:
            m = HEAD.match(ln)
            if m:
                name, body = m.group(1), []
        if name is None:
            continue
        t = ln.split("//")[0].strip()
        if not depth and t.endswith(";"):  # a declaration
            name = None
            continue
        was = depth
        depth += t.count("{") - t.count("}")
        if was and depth:
            body.append(t)
        elif was:
            yield name, body
            name = None


def places(body):
    """[(operation, (file number, line) or None)] of the adds that may be fused with a product. The order of the code is not
    looked at: a register is a product when any of its definitions is one, also through copies, negations and selections"""
    product, copies, adds, loc = set(), collections.defaultdict(set), [], None
    for t in body:
        at = LOC.match(t)
        if at:
            loc = int(at.group(1)), int(at.group(2))
            continue
        m = INS.match(t)
        if not m:
            continue
        op, args = m.groups()
        f = FREE.match(op)
        if not f and not COPY.match(op):
            continue
        to, *regs = REG.findall(args)
        if not f:
            copies[to].update(regs)
        elif f.group(1) == "mul":
            product.add(to)
        else:
            adds.append((op, regs, loc))

    def is_product(r):
        seen, todo = {r}, [r]
        while todo:
            r = todo.pop()
            if r in product:
                return True
            new = copies.get(r, set()) - seen
            seen |= new
            todo += new
        return False

    return [(op, at) for op, regs, at in adds if any(is_product(r) for r in regs)]


def ptx_texts(path, tmp):
    """the PTX texts of a file: itself, or what cuobjdump finds in it"""
    if path.endswith(".ptx"):
        return [path]
    exe = cuobjdump()
    if exe is None:
        raise ValueError(f"{path}: cuobjdump is needed to take out its PTX (not on PATH, CUDA_PATH or /usr/local/cuda)")
    d = tempfile.mkdtemp(dir=tmp)
    r = subprocess.run([exe, "-xptx", "all", os.path.abspath(path)], cwd=d, capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"{path}: cuobjdump -xptx all failed: {(r.stderr or r.stdout).strip()}")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".ptx"))


def check(path):
    """({function: Counter of (operation, "file:line" or "")}, how many functions the PTX file defines)"""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    files = {int(m.group(1)): os.path.basename(m.group(2)) for m in
             (re.match(r'\s*\.file\s+(\d+)\s+"([^"]+)"', ln) for ln in lines if ".file" in ln) if m}
    found, n = collections.defaultdict(collections.Counter), 0
    for mangled, body in functions(lines):
        n += 1
        for op, at in places(body):
            found[function_name(mangled)][op, f"{files.get(at[0], '?')}:{at[1]}" if at else ""] += 1
    return found, n


def main(argv):
    verbose = "-v" in argv
    paths = [a for a in argv if a != "-v"] or [os.path.join(ROOT, f) for f in ("qwen38_mk.o", "qwen38_slots.o")]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in paths:
            try:
                results = [check(t) for t in ptx_texts(path, tmp)]
            except (OSError, ValueError) as e:
                print(f"ptx_rounding: {e}", file=sys.stderr)
                return 2
            total, rows = sum(n for _, n in results), 0
            if not total:
                print(f"ptx_rounding: {path}: no function in PTX (RELEASE=1 and DEV builds hold machine code only)", file=sys.stderr)
                return 2
            for found, _ in results:
                for name, c in sorted(found.items()):
                    exempt = name in NO_ROWS
                    rows += 0 if exempt else sum(c.values())
                    if verbose or not exempt:
                        print(f"{name}{' (writes no row)' if exempt else ''}: "
                              + ", ".join(f"{k} x {op}{' at ' + at if at else ''}" for (op, at), k in sorted(c.items())))
            print(f"{path}: {total} functions, {rows} places where ptxas may choose the rounding of a row")
            bad += rows
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
