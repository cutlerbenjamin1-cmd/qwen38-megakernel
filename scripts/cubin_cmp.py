#!/usr/bin/env python3
"""Compares the device code of two builds of the engine: the machine code of each function (its .text section in the
cubins) and the constants it reads (tables, literals, switch targets, initialised variables), byte for byte. ptxas -v's
report lists registers, stack and spills of the entry functions only, so two builds can agree there while a callee
differs (another register allocation, one spill more); this compare sees that. CPU only; use it for a Windows build
against a Linux one, or a release against the build that was gated.
  python3 scripts/cubin_cmp.py A B
A and B: a cubin, a directory of cubins (`cuobjdump -xelf all <library>` writes one per compiled file), or a library /
executable, whose cubins cuobjdump extracts (on PATH, else in CUDA_PATH or /usr/local/cuda). Names are matched with what
differs between two builds of the same source set aside: the anonymous namespace's per-path hash, and `long` against
`long long` in mangled parameter types (an int64_t is `long` under g++, `long long` under MSVC), which pairs a function
missing from one side with the other side's function of that name. Exit 0 when every function and constant section is on
both sides with identical bytes, 1 when one differs or is on one side only, 2 when an input is not a cubin, a directory or
a binary."""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ANON = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_")
# constant2.<function>: its literals and switch targets; constant3: __constant__ variables; constant4: addresses;
# global.init: initialised __device__ variables. Not constant0: the arguments, which a launch fills in
CONSTANTS = re.compile(r"\.nv\.(?:constant[1-9]\d*|global\.init)(?:\.|$)")


def sections(data, what):
    """{section name: bytes} of an ELF64 little-endian cubin (SHT_NOBITS: empty)"""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"{what}: not a 64-bit little-endian ELF file (a cubin)")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shoff + shnum * shentsize > len(data) or shstrndx >= shnum:
        raise ValueError(f"{what}: its section table lies outside the file")
    hdr = [struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)]
    so, ss = hdr[shstrndx][4], hdr[shstrndx][5]
    names = data[so:so + ss]
    out = {}
    for name, typ, _, _, off, size in hdr:
        n = names[name:names.index(b"\0", name)].decode("ascii", "replace")
        out[n] = b"" if typ == 8 else data[off:off + size]
    return out


def cuobjdump():
    found = shutil.which("cuobjdump")
    if found:
        return found
    for root in (os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        for exe in ("cuobjdump.exe", "cuobjdump"):
            p = os.path.join(root or "", "bin", exe)
            if root and os.path.isfile(p):
                return p
    return None


def cubins(path, tmp):
    """the cubin files of path, in their order in the binary (cuobjdump numbers them)"""
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".cubin")]
    else:
        with open(path, "rb") as f:
            if f.read(4) == b"\x7fELF" and path.endswith(".cubin"):
                return [path]
        exe = cuobjdump()
        if exe is None:
            raise ValueError(f"{path}: cuobjdump is needed to extract its cubins (not on PATH, CUDA_PATH or /usr/local/cuda)")
        d = tempfile.mkdtemp(dir=tmp)
        r = subprocess.run([exe, "-xelf", "all", os.path.abspath(path)], cwd=d, capture_output=True, text=True)
        if r.returncode:
            raise ValueError(f"{path}: cuobjdump -xelf all failed: {(r.stderr or r.stdout).strip()}")
        files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".cubin")]
    if not files:
        raise ValueError(f"{path}: no cubin")
    return sorted(files, key=lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(f))])


def device(path, tmp):
    """({normalised function name: machine code}, {normalised section name: constants}) over every cubin of path (a name
    met again: #2, #3, ...)"""
    code, const = {}, {}
    for f in cubins(path, tmp):
        with open(f, "rb") as fh:
            secs = sections(fh.read(), f)
        for n, b in secs.items():
            if n.startswith(".text."):
                out, n = code, n[6:]
            elif CONSTANTS.match(n):
                out = const
            else:
                continue
            k, i = ANON.sub("_GLOBAL__N__#_", n), 1
            while (k if i == 1 else f"{k} #{i}") in out:
                i += 1
            out[k if i == 1 else f"{k} #{i}"] = b
    return code, const


def widened(name):
    """the name with every l / m read as x / y (long, unsigned long as long long, unsigned long long): a key that pairs
    the two spellings of an int64_t parameter (it maps identifier letters too, the same way on both sides)"""
    return name.translate(str.maketrans("lm", "xy"))


def compare(a, b, unit=16, units="instructions"):
    """(lines of the report, how many are identical, how many there are) for maps {name: bytes} a and b"""
    lines = []
    pairs = [(k, k) for k in a if k in b]
    oa, ob = [k for k in a if k not in b], [k for k in b if k not in a]
    wa, wb = {}, {}
    for k in oa:
        wa.setdefault(widened(k), []).append(k)
    for k in ob:
        wb.setdefault(widened(k), []).append(k)
    for w, ks in wa.items():
        if len(ks) == 1 and len(wb.get(w, ())) == 1:
            pairs.append((ks[0], wb[w][0]))
    paired_a, paired_b = {x for x, _ in pairs}, {y for _, y in pairs}
    same = 0
    for x, y in sorted(pairs):
        tag = "" if x == y else f" (named {y} on the other side: long / long long)"
        if a[x] == b[y]:
            same += 1
            if tag:
                lines.append(f"same      {x}{tag}")
            continue
        if len(a[x]) != len(b[y]):
            lines.append(f"DIFFERS   {x}{tag}: {len(a[x])} / {len(b[y])} bytes")
        else:
            differ = [i for i in range(0, len(a[x]), unit) if a[x][i:i + unit] != b[y][i:i + unit]]
            lines.append(f"DIFFERS   {x}{tag}: {len(a[x])} bytes, {len(differ)} of {-(-len(a[x]) // unit)} {units}, "
                         f"the first at +{differ[0]:#x}")
    lines += [f"ONLY IN A {k} ({len(a[k])} bytes)" for k in sorted(set(a) - paired_a)]
    lines += [f"ONLY IN B {k} ({len(b[k])} bytes)" for k in sorted(set(b) - paired_b)]
    return lines, same, len(set(a) | paired_a) + len(set(b) - paired_b)


def report(a, b):
    """(lines of the report, exit status) for device()'s two results"""
    size = lambda m: sum(map(len, m.values()))  # noqa: E731
    lines, same, total = compare(a[0], b[0])
    if not total:
        return ["NOTHING COMPARED: neither file holds a function"], 1
    more, csame, ctotal = compare(a[1], b[1], 4, "words")
    bad = same < total or csame < ctotal
    lines += more
    lines.append(f"{'DIFFERENT' if bad else 'IDENTICAL'}: {same} of {total} functions byte-identical "
                 f"({size(a[0])} / {size(b[0])} bytes of machine code), {csame} of {ctotal} constant sections "
                 f"({size(a[1])} / {size(b[1])} bytes)")
    return lines, 1 if bad else 0


def main(argv):
    if len(argv) != 2 or argv[0] in ("-h", "--help"):
        print(__doc__.split("\n  ")[0] + "\n  usage: cubin_cmp.py A B", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        try:
            a, b = (device(p, tmp) for p in argv)
        except (OSError, ValueError, struct.error) as e:
            print(f"cubin_cmp: {e}", file=sys.stderr)
            return 2
    lines, rc = report(a, b)
    print("\n".join(lines))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
