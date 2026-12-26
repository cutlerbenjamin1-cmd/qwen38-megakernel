"""Tests of the build and launch scripts without a GPU or a compiler: the Makefile's engine command lines (make -n, no
nvidia-smi: ARCH is given or a stub answers), scripts/gate.sh's KL parse and --out guard (a stub tree, no leg that runs
anything), scripts/serve.sh's number check (refused before any file is looked at), scripts/package_release.sh on a stub
tree (stub toolchain, empty binaries), scripts/cubin_cmp.py on cubins made here."""
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (not on native Windows: its bash.exe is WSL's, which gets the Windows paths as mangled Linux ones)
POSIX = os.name != "nt"
BASH = shutil.which("bash") if POSIX else None
MAKE = shutil.which("make") if POSIX else None


def clean_env(**kw):
    env = {k: v for k, v in os.environ.items() if k not in ("ARCH", "RELEASE", "DEV", "MKFLAGS", "NVCC", "LLAMA") and not k.startswith("MK_")}
    env.update(kw)
    return env


def stub(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@unittest.skipUnless(MAKE and BASH, "needs make and a POSIX shell (not native Windows)")
class MakefileFlags(unittest.TestCase):
    """make -n -B prints the commands without running one; the engine's object and link lines carry the flags."""

    def make_n(self, *args, path=None):
        env = clean_env(**({"PATH": path} if path else {}))
        r = subprocess.run([MAKE, "-n", "-B", *args, "qwen38_mk.o", "qwen38_mk", "libqwen38mk.so"], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [l for l in r.stdout.splitlines() if re.search(r"nvcc .*(-c qwen38_mk\.cu|main\.cu|capi\.cpp)", l)]
        self.assertEqual(len(lines), 3, r.stdout)
        return lines

    def test_default_build_keeps_ptx(self):
        for l in self.make_n("ARCH=sm_86"):
            self.assertIn(" -arch=sm_86 ", l)
            self.assertNotIn("-gencode", l)
            self.assertNotIn("-lineinfo", l)

    def test_line_tables_on_request_and_never_in_a_release(self):
        for args, want in ((("LINEINFO=1",), True), (("LINEINFO=1", "DEV=1"), True), (("LINEINFO=1", "RELEASE=1"), False), ((), False)):
            out = self.make_all(*args)
            compiles = re.findall(r"nvcc .* -c \w+\.cu ", out)
            self.assertGreater(len(compiles), 5)
            for l in compiles:
                self.assertEqual("-lineinfo" in l, want, (args, l))

    def test_the_slots_kernel_is_a_module_of_its_own(self):
        for args, two in (((), True), (("RELEASE=1",), True), (("DEV=1",), False), (("DEV=bits",), False)):
            out = self.make_all(*args)
            self.assertEqual(len(re.findall(r"nvcc .* -c qwen38_slots\.cu -o qwen38_slots\.o 2> ptxas_slots\.log", out)), int(two), args)
            for src in ("main.cu", "capi.cpp"):
                objs = re.search(r"nvcc .* " + re.escape(src) + r" ([^\n]*)", out)[1].split()
                self.assertEqual([o for o in objs if o in ("qwen38_mk.o", "qwen38_slots.o")],
                                 ["qwen38_mk.o", "qwen38_slots.o"] if two else ["qwen38_mk.o"], (args, src))

    def test_relocatable_modules_are_device_linked_one_by_one(self):
        # (the constants of both modules together pass the 64 KB of one module's bank)
        out = self.make_all("MK_RDC=-rdc=true")
        self.assertEqual(sorted(re.findall(r"nvcc .* -dlink (\S+) -o (\S+)", out)),
                         [("qwen38_mk.o", "qwen38_mk_dl.o"), ("qwen38_slots.o", "qwen38_slots_dl.o")])
        for src in ("main.cu", "capi.cpp"):
            self.assertRegex(out, re.escape(src) + r" qwen38_mk\.o qwen38_slots\.o -nodlink qwen38_mk_dl\.o qwen38_slots_dl\.o ")
        self.assertNotIn("dlink", self.make_all())

    def test_release_build_is_machine_code_only(self):
        for l in self.make_n("ARCH=sm_86", "RELEASE=1"):
            self.assertIn(" -gencode arch=compute_86,code=sm_86 ", l)
            self.assertNotIn("-lineinfo", l)
            self.assertNotIn("-arch=", l)

    def test_arch_number_on_the_command_line(self):
        for l in self.make_n("ARCH=89"):
            self.assertIn(" -arch=sm_89 ", l)

    def test_arch_falls_back_when_nvidia_smi_prints_no_number(self):
        with tempfile.TemporaryDirectory() as d:
            stub(os.path.join(d, "nvidia-smi"), "#!/bin/sh\necho \"NVIDIA-SMI has failed because it couldn't communicate "
                                                "with the NVIDIA driver.\"\nexit 9\n")
            for l in self.make_n(path=d + os.pathsep + os.environ.get("PATH", "")):
                self.assertIn(" -arch=sm_86 ", l)

    def test_a_developer_build_says_so(self):
        for args in (("dev",), ("DEV=1", "qwen38_mk", "libqwen38mk.so"), ("dev", "MKFLAGS=-DMK_SPEC_LOG=1")):
            out = self.make_all(*args, targets=())
            for src in ("-c qwen38_mk.cu", "-c engine.cu", "-c loader.cu"):  # (both sides: mk_abi_sig compares them)
                self.assertRegex(out, r"nvcc .* -DMK_DEV=1 .*" + re.escape(src))
            self.assertEqual("-DMK_SPEC_LOG=1 -DMK_DEV=1" in out, len(args) > 1 and args[0] == "dev", args)
            self.assertRegex(out, r'MK_BUILD_FLAGS[^\n]*\n[^\n]*\n\s*"[^"]*-DMK_DEV=1"')  # (what the package scripts read)
            self.assertNotIn("-rdc=true", out)

    def test_the_bits_build_is_relocatable_and_says_so(self):
        out = self.make_all("dev-bits", targets=())
        self.assertRegex(out, r"nvcc .* -DMK_DEV=1 -DMK_DEV_BITS=1 .*-rdc=true .*-c qwen38_mk\.cu")
        self.assertRegex(out, r"nvcc .* -DMK_DEV=1 -DMK_DEV_BITS=1 .*-c engine\.cu")

    def make_all(self, *args, targets=("qwen38_mk", "libqwen38mk.so")):
        r = subprocess.run([MAKE, "-n", "-B", "ARCH=sm_86", *args, *targets], cwd=ROOT, env=clean_env(), capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.replace("\\\n", "\n")

    def test_the_vision_library_test_has_a_target(self):
        # (vision/mkv_test.cpp, which the gate's benches leg runs: built against the tree's library, not a stale copy)
        r = subprocess.run([MAKE, "-n", "-B", "ARCH=sm_86", "tools/mkv_test"], cwd=ROOT, env=clean_env(), capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout.replace("\\\n", " "), r"(?m)^g\+\+ .* vision/mkv_test\.cpp -L\. -lqwen38vision .*-o tools/mkv_test$")

    def test_the_library_link_takes_the_version_script(self):
        for target, script in (("libqwen38mk.so", True), ("qwen38_mk", False)):
            r = subprocess.run([MAKE, "-n", "-B", "ARCH=sm_86", target], cwd=ROOT, env=clean_env(), capture_output=True,
                               text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = re.search(r"\s-Xlinker --version-script=libqwen38mk\.map\s", r.stdout)
            self.assertEqual(got is not None, script, target + ": " + r.stdout)


@unittest.skipUnless(POSIX and all(shutil.which(t) for t in ("g++", "ar", "nm")), "needs g++, ar and nm (not native Windows)")
class LibraryExports(unittest.TestCase):
    """libqwen38mk.map, the version script of libqwen38mk.so's link, on a small library of the same kinds of symbols: the
    C API (extern "C" mk_*), C++ code (a template instance too), a C function of another name and a static archive's"""
    API = r'''
extern "C" int cudaStub(int);
namespace eng { int helper(int x) { return cudaStub(x) * 2; } }
template <class T> T twice(T x) { return x + x; }
int mk_cpp(int x) { return twice(x); }
extern "C" int other_c(int x) { return x + 3; }
extern "C" int mk_version(void) { return eng::helper(1); }
extern "C" int mk_step(int x) { return other_c(mk_cpp(x)); }
'''

    def exports(self, d, *link):
        r = subprocess.run(["g++", "-shared", "-fPIC", "api.cpp", "-L.", "-lrtstub", *link, "-o", "lib.so"], cwd=d,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run(["nm", "-D", "--defined-only", "lib.so"], cwd=d, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return {l.split()[-1] for l in r.stdout.splitlines() if l.strip()}

    def test_only_the_c_api_is_exported(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "rt.cpp"), "w") as f:
                f.write('extern "C" int cudaStub(int x) { return x + 1; }\n')
            with open(os.path.join(d, "api.cpp"), "w") as f:
                f.write(self.API)
            for cmd in (["g++", "-c", "-fPIC", "rt.cpp", "-o", "rt.o"], ["ar", "rcs", "librtstub.a", "rt.o"]):
                r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stderr)
            # (without it the archive's function and the C++ code are exported too)
            self.assertLessEqual({"cudaStub", "other_c", "_Z6mk_cppi", "mk_step"}, self.exports(d))
            # the link's form: nvcc hands -Xlinker on to g++
            got = self.exports(d, "-Xlinker", "--version-script=" + os.path.join(ROOT, "libqwen38mk.map"))
            self.assertEqual(got, {"mk_version", "mk_step"})


class CliManifest(unittest.TestCase):
    """build.ps1's application manifest of qwen38_mk.exe and tools\\*.exe, as text and XML (that Windows applies it is a
    check of a build: mt.exe -inputresource and a run with a non-ASCII path)"""

    def test_utf8_code_page_and_long_paths(self):
        with open(os.path.join(ROOT, "build.ps1"), encoding="utf-8") as f:
            text = f.read()
        m = re.search(r'Set-Content -Encoding ascii "build_win\\exe\.manifest" @\((.*?)\)\r?\n', text, re.S)
        self.assertIsNotNone(m, "build.ps1 writes no build_win\\exe.manifest")
        root = ET.fromstring("\n".join(re.findall(r"'([^']*)'", m.group(1))).encode())
        v1, v3 = "{urn:schemas-microsoft-com:asm.v1}", "{urn:schemas-microsoft-com:asm.v3}"
        self.assertEqual((root.tag, root.get("manifestVersion")), (v1 + "assembly", "1.0"))
        ws = root.find(f"{v3}application/{v3}windowsSettings")
        self.assertIsNotNone(ws)
        self.assertEqual(ws.findtext("{http://schemas.microsoft.com/SMI/2019/WindowsSettings}activeCodePage"), "UTF-8")
        self.assertEqual(ws.findtext("{http://schemas.microsoft.com/SMI/2016/WindowsSettings}longPathAware"), "true")
        self.assertIn('$exeManifest = @("/MANIFEST:EMBED", "/MANIFESTINPUT:build_win\\exe.manifest")', text)
        # every executable's link embeds it, the DLLs' do not (a code page belongs to the process: python.exe's)
        runs = {re.search(r'"-o", "([^"]+)"|/Fe([^"]+)"', r).group(0): r for r in re.split(r"\n\s*(?=Run )", text)
                if r.startswith("Run ") and re.search(r'"-o", "[^"]+"|/Fe[^"]+"', r)}
        for out, want in (('"-o", "qwen38_mk.exe"', '"-Xlinker", $exeManifest[0], "-Xlinker", $exeManifest[1]'),
                          ('/Fetools\\$t.exe"', '"/link") + $exeManifest + $llLib'),
                          ('/Fetools\\mkv_cli.exe"', '"/link") + $exeManifest +'),
                          ('/Fetools\\vision_ref.exe"', '"/link") + $exeManifest +'),
                          ('"-o", "qwen38mk.dll"', None), ('/Feqwen38vision.dll"', None)):
            self.assertIn(out, runs)
            if want:
                self.assertIn(want, runs[out])
            else:
                self.assertNotIn("exeManifest", runs[out])
        self.assertEqual(text.count("/MANIFESTINPUT:"), 1)


class PowerShellReleaseGuards(unittest.TestCase):
    """build.ps1 -Release and scripts/package_release.ps1, which no test runs (CI parses them on Windows): the lines that
    keep a package machine code only, read as text"""

    def read(self, rel):
        with open(os.path.join(ROOT, *rel.split("/")), encoding="utf-8") as f:
            return f.read()

    def test_a_release_build_compiles_machine_code_only(self):
        m = re.search(r"^\$linkArch = if \(\$Release\) \{ (.*?) \} else \{ (.*?) \}\r?$", self.read("build.ps1"), re.M)
        self.assertIsNotNone(m, "build.ps1: no $linkArch line")
        self.assertEqual(m[1], '@("-gencode", "arch=compute_$($Arch -replace \'^sm_\', \'\'),code=$Arch")')
        self.assertEqual(m[2], '@("-arch=$Arch")')
        self.assertRegex(self.read("build.ps1"),
                         r'(?m)^\$nvArch = if \(\$LineInfo -and -not \$Release\) \{ \$linkArch \+ "-lineinfo" \} else \{ \$linkArch \}\r?$')

    def test_the_windows_package_refuses_a_build_with_ptx(self):
        text = self.read("scripts/package_release.ps1")
        m = re.search(r'foreach \(\$f in "qwen38mk\.dll", "qwen38_mk\.exe"\) \{\s*if \(@\(& \$cuobjdump --list-ptx \$f \| '
                      r'Where-Object \{ \$_ -match "\^PTX file" \}\)\.Count\) \{\s*throw "\$f holds PTX', text)
        self.assertIsNotNone(m, "package_release.ps1: the PTX refusal for qwen38mk.dll and qwen38_mk.exe is not there")


class PowerShellBuildLog(unittest.TestCase):
    """build.ps1's compile log (ptxas.log): UTF-8 like make's, without the Windows-only unused-local warnings; the Run
    function itself runs where Windows PowerShell is (native Windows), on a fake compiler"""

    def read(self):
        with open(os.path.join(ROOT, "build.ps1"), encoding="utf-8") as f:
            return f.read()

    def test_the_engine_compile_leaves_out_the_unused_local_warnings(self):
        m = re.search(r"(?ms)^    \$nvBase = (.*?)\r?\n    #", self.read())
        self.assertIsNotNone(m, "build.ps1: no $nvBase line")
        self.assertIn('@("-Xcudafe", "--diag_suppress=177", "-Xcudafe", "--diag_suppress=550")', m[1])
        # (nvcc splits an -X<tool> value at its commas: "--diag_suppress=177,550" reaches cudafe as two arguments, and
        # the compile stops with "too many arguments on command line"; -Xcompiler's list of host flags means it)
        values = re.findall(r'"-X(\w+)", ("[^"]*"|\$\w+)', m[1])
        self.assertEqual([v for tool, v in values if tool != "compiler" and "," in v], [], values)

    def test_the_slots_kernel_is_a_module_of_its_own(self):
        s = self.read()
        self.assertRegex(s, r"\$slots = if \(-not \$Dev\) \{ Build-Cu \"qwen38_slots\.cu\" .*\"ptxas_slots\.log\" -Behind \}")
        self.assertRegex(s, r"\$engineObj = @\(\"build_win\\qwen38_mk\.obj\"\) \+ \$\(if \(-not \$Dev\) \{ \"build_win\\qwen38_slots\.obj\" \}\)")

    def run_function(self):
        run = re.search(r"(?ms)^function Run\(.*?^}\r?$", self.read())
        self.assertIsNotNone(run, "build.ps1: no Run function")
        return run[0]

    def test_the_log_is_written_as_utf8_without_a_bom(self):
        run = self.run_function()
        self.assertNotRegex(run, r"@a \*>")  # (Windows PowerShell 5.1 writes a redirected stream as UTF-16)
        self.assertIn("New-Object System.Text.UTF8Encoding($false)", run)

    # (defined on native Windows only: the Linux CI job fails on any skip, and the Windows job runs it)
    if os.name == "nt":
        def test_the_run_function_writes_the_log_as_utf8_on_windows_powershell(self):
            run = self.run_function()
            ps = shutil.which("powershell")
            if not ps:
                self.skipTest("the Run function itself: needs Windows PowerShell")
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "fake.cmd"), "w", newline="\r\n") as f:
                    f.write("@echo off\necho ptxas info    : Compiling entry function 'mk_cycle'\n"
                            "echo ptxas info    : Used 128 registers, 0 bytes spill stores 1>&2\nexit /b %1\n")
                with open(os.path.join(d, "check.ps1"), "w", encoding="utf-8") as f:
                    f.write(run + "\nSet-Location $args[0]\nRun (Join-Path $args[0] 'fake.cmd') @('0') 'ptxas.log'\n"
                            "try { Run (Join-Path $args[0] 'fake.cmd') @('3') 'bad.log'; 'no throw' } catch { 'threw' }\n")
                r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(d, "check.ps1"), d],
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual(r.stdout.splitlines()[-1], "threw", r.stdout)  # (a failing exit code still stops the build)
                with open(os.path.join(d, "ptxas.log"), "rb") as f:
                    log = f.read()
            self.assertFalse(log.startswith((b"\xef\xbb\xbf", b"\xff\xfe")), log[:4])
            self.assertEqual([ln.rstrip() for ln in log.decode("utf-8").splitlines()],
                             ["ptxas info    : Compiling entry function 'mk_cycle'",
                              "ptxas info    : Used 128 registers, 0 bytes spill stores"])


@unittest.skipUnless(BASH and shutil.which("sed"), "needs a POSIX shell and sed (not native Windows)")
class GateScript(unittest.TestCase):
    GATE = os.path.join(ROOT, "scripts", "gate.sh")

    def test_kld_mean_in_exponent_form(self):
        # the kld leg's sed script, taken from gate.sh, on logit_stats' report line (%.3g: exponent form below 1e-4)
        with open(self.GATE) as f:
            m = re.search(r"kl=\$\(sed -n '([^']*)' \"\$d/\$k\.out\"\)", f.read())
        self.assertIsNotNone(m, "no kl= line in gate.sh")
        for mean in ("0.00115", "9.5e-05", "1.2e-10"):
            line = (f"KL(ref || this)    mean {mean}  median 0.000221  p99 0.0213  max 1.5 nats (reference mass outside "
                    "its top 32: mean 1.2e-05)\n")
            r = subprocess.run(["sed", "-n", m.group(1)], input=line, capture_output=True, text=True, timeout=10)
            self.assertEqual(r.stdout.strip(), mean)

    def run_gate(self, out, cuobjdump=None, cli="#!/bin/sh\nexit 0\n", args=(), **env):
        """gate.sh copied into a stub tree (empty engine files, a stub nvidia-smi and, given its script, cuobjdump), only
        the kld leg, which skips without --kld-ref (args: more options; env: more environment for the stubs)"""
        tree = os.path.join(self.tmp, "repo")
        os.makedirs(os.path.join(tree, "scripts"), exist_ok=True)
        shutil.copy(self.GATE, os.path.join(tree, "scripts", "gate.sh"))
        for f in ("libqwen38mk.so", "draft_vocab_32k.bin", "scripts/capi_checks.py", "model.gguf"):
            open(os.path.join(tree, f), "w").close()
        stub(os.path.join(tree, "qwen38_mk"), cli)
        bin_dir = os.path.join(self.tmp, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        stub(os.path.join(bin_dir, "nvidia-smi"), "#!/bin/sh\nexit 0\n")
        if cuobjdump:
            stub(os.path.join(bin_dir, "cuobjdump"), cuobjdump)
        env = clean_env(PATH=bin_dir + os.pathsep + os.environ.get("PATH", ""), **env)
        return subprocess.run([BASH, os.path.join(tree, "scripts", "gate.sh"), "-m", os.path.join(tree, "model.gguf"),
                               "--out", out, "--legs", "kld", *args], env=env, capture_output=True, text=True, timeout=120)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    EXACTNESS = r"""import json, os, sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
os.makedirs(out)
with open(os.path.join(out, "exactness.json"), "w") as f:
    json.dump(a, f)
print("PASS one check")
"""

    def gate_with_files(self, out, *args, model=b"model A", model2=b"model B", words=b"words", names=("model.gguf", "second.gguf")):
        """a gate run of the exactness leg on a stub scripts/exactness.py that records its options; (exit status, output, the
        options of each of its runs)"""
        tree = os.path.join(self.tmp, "repo")
        os.makedirs(os.path.join(tree, "scripts"), exist_ok=True)
        os.makedirs(os.path.join(tree, "bench"), exist_ok=True)
        bin_dir = os.path.join(self.tmp, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        shutil.copy(self.GATE, os.path.join(tree, "scripts", "gate.sh"))
        for f, data in ((names[0], model), (names[1], model2), ("draft_vocab_32k.bin", words), ("scripts/exactness.py", self.EXACTNESS.encode()),
                        ("scripts/capi_checks.py", b""), ("libqwen38mk.so", b"")):
            with open(os.path.join(tree, f), "wb") as g:
                g.write(data)
        stub(os.path.join(tree, "qwen38_mk"), "#!/bin/sh\nexit 0\n")
        stub(os.path.join(bin_dir, "nvidia-smi"), "#!/bin/sh\nexit 0\n")
        r = subprocess.run([BASH, os.path.join(tree, "scripts", "gate.sh"), "-m", os.path.join(tree, names[0]), "--legs", "exactness", "--python",
                            sys.executable, *(a.replace("SECOND", os.path.join(tree, names[1])) for a in args)],
                           env=clean_env(PATH=bin_dir + os.pathsep + os.environ.get("PATH", "")), capture_output=True, text=True, timeout=120)
        runs = {}
        for run in ("run", "run_m2"):
            f = os.path.join(out, "exactness", run, "exactness.json")
            if os.path.exists(f):
                with open(f) as g:
                    a = json.load(g)
                runs[run] = {k: v for k, v in zip(a, a[1:]) if k.startswith("-")}
        return r.returncode, r.stdout + r.stderr, runs

    def test_the_second_model_gets_the_short_set_and_its_own_reference(self):
        ref, out = os.path.join(self.tmp, "ref"), os.path.join(self.tmp, "out")
        rc, text, runs = self.gate_with_files(ref, "--record", ref, "--model2", "SECOND")
        self.assertEqual(rc, 0, text)
        self.assertNotIn("--legs", runs["run"])
        self.assertEqual((runs["run_m2"]["--legs"], runs["run_m2"]["--presets"]), ("depth,chunks,server,agents2", "q8,F"))
        self.assertTrue(runs["run_m2"]["-m"].endswith("second.gguf"))
        for r in runs.values():
            self.assertTrue(r["--draft-vocab"].endswith("repo/draft_vocab_32k.bin"))
        # the same files under other names: the reference holds, and each model is compared with its own results
        rc, text, runs = self.gate_with_files(out, "--ref", ref, "--out", out, "--model2", "SECOND", names=("renamed.gguf", "other name.gguf"))
        self.assertEqual(rc, 0, text)
        self.assertEqual([runs[k]["--compare"] for k in ("run", "run_m2")], [os.path.join(ref, "exactness", k) for k in ("run", "run_m2")])
        rc, text, runs = self.gate_with_files(out, "--ref", ref, "--out", out)
        self.assertEqual(rc, 0, text)
        self.assertIn("skip exactness m2: no --model2", text)

    def test_a_reference_of_other_file_contents_is_refused(self):
        ref, out = os.path.join(self.tmp, "ref"), os.path.join(self.tmp, "out")
        self.assertEqual(self.gate_with_files(ref, "--record", ref, "--model2", "SECOND")[0], 0)
        for change, what in (({"model": b"model Z"}, "model"), ({"model2": b"model Z"}, "model2"), ({"words": b"wordz"}, "draft_vocab")):
            rc, text, _ = self.gate_with_files(out, "--ref", ref, "--out", out, "--model2", "SECOND", **change)
            self.assertEqual(rc, 2, text)
            self.assertIn(f"the reference was recorded with another {what} (", text)
        # (a reference whose MANIFEST names no word list: said, not refused)
        with open(os.path.join(ref, "MANIFEST")) as f:
            lines = [ln for ln in f if not ln.startswith("draft_vocab:")]
        with open(os.path.join(ref, "MANIFEST"), "w") as f:
            f.writelines(lines)
        rc, text, _ = self.gate_with_files(out, "--ref", ref, "--out", out, "--model2", "SECOND", words=b"wordz")
        self.assertEqual(rc, 0, text)
        self.assertIn("NOTE: the reference does not say which draft word list it ran", text)

    def test_out_refuses_a_directory_that_is_no_gate_run(self):
        out = os.path.join(self.tmp, "data")
        os.makedirs(os.path.join(out, "kld"))
        keep = os.path.join(out, "kld", "reference.bin")
        open(keep, "w").close()
        r = self.run_gate(out)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("holds no gate run", r.stderr)
        self.assertTrue(os.path.exists(keep), "the gate deleted a folder of a directory it did not make")

    def test_a_stale_vision_library_is_refused(self):
        # (exactness's image leg and tools/mkv_test load it: a library older than its sources is not this tree's)
        vision = os.path.join(self.tmp, "repo", "vision")
        os.makedirs(vision)
        for f in ("mk_vision.cpp", "decode_limits.h", "mkv_test.cpp"):
            open(os.path.join(vision, f), "w").close()
        lib = os.path.join(self.tmp, "repo", "libqwen38vision.so")
        open(lib, "w").close()
        os.utime(os.path.join(vision, "mkv_test.cpp"), (2e9, 2e9))  # (a test's source: not the library's)
        r = self.run_gate(os.path.join(self.tmp, "fresh"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)  # (it ran, with nothing to check)
        for f in ("mk_vision.cpp", "decode_limits.h"):
            src = os.path.join(vision, f)
            was = os.stat(src).st_mtime_ns  # (as a float it rounds, up to past the library's)
            os.utime(src, (2e9, 2e9))
            r = self.run_gate(os.path.join(self.tmp, "stale"))
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn(f"libqwen38vision.so is older than {f} - run make vision", r.stderr)
            os.utime(src, ns=(was, was))

    def test_out_takes_an_earlier_gate_run_and_a_new_directory(self):
        earlier = os.path.join(self.tmp, "gate-out")
        os.makedirs(os.path.join(earlier, "kld"))
        open(os.path.join(earlier, "gate.log"), "w").close()
        for out in (earlier, os.path.join(self.tmp, "new")):
            r = self.run_gate(out)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("skip kld: no --kld-ref", r.stdout)
            with open(os.path.join(out, "gate.log")) as f:
                self.assertIn("GATE FAIL: nothing was checked", f.read())

    def test_manifest_records_the_kind_of_build(self):
        # cuobjdump --list-elf --list-ptx of the library: machine code only (make RELEASE=1), with PTX (the default
        # build), or a file it cannot read (the gate goes on: unknown)
        elf = 'echo "ELF file    1: libqwen38mk.1.sm_86.cubin"\n'
        for n, script, kind in (("release", "#!/bin/sh\n" + elf, "release (machine code only)"),
                                ("default", "#!/bin/sh\n" + elf + 'echo "PTX file    1: qwen38_mk.sm_86.ptx"\n',
                                 "default (PTX + line tables)"),
                                ("unreadable", "#!/bin/sh\necho 'cuobjdump fatal' >&2\nexit 1\n",
                                 "unknown (cuobjdump could not read libqwen38mk.so)")):
            out = os.path.join(self.tmp, "out_" + n)
            r = self.run_gate(out, cuobjdump=script)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)  # (nothing to check)
            with open(os.path.join(out, "MANIFEST.run")) as f:
                manifest = f.read()
            self.assertIn(f"build kind: {kind}\n", manifest)
            empty = hashlib.sha256(b"").hexdigest()  # (the stub library)
            self.assertRegex(manifest, rf"(?m)^binaries: [0-9a-f]{{64}} qwen38_mk {empty} libqwen38mk\.so$")

    # qwen38_mk --kld for the kld leg: logit_stats' two report lines (STUB_TOP / STUB_KL), past a 640-position window (D640,
    # F640) the window's line and a report of its own
    KLD_CLI = r'''#!/bin/sh
echo "top token agrees at 13127 of 13299 positions (${STUB_TOP:-98.70}%)"
echo "KL(ref || this)    mean ${STUB_KL:-0.00115}  median 0.000221  p99 0.0213  max 1.5 nats"
if [ "$MK_KV_WIN" = 640 ]; then
    echo "[mk] KV recent window: the last 641..1280 positions of 32 low-bit sides stay q8" >&2
    echo "low-bit rows: $MK_KV"
fi
'''

    def test_the_kld_leg_holds_both_bounds(self):
        ref = os.path.join(self.tmp, "ref.bin")
        open(ref, "w").close()
        r = self.run_gate(os.path.join(self.tmp, "ok"), cli=self.KLD_CLI, args=("--kld-ref", ref))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("ok   kld: top token agrees 98.70% / mean KL 0.00115 (bounds >= 98.0% / <= 0.002)", r.stdout)
        self.assertIn("ok   kld F640: past the window", r.stdout)
        for n, top, kl in (("kl", "99.50", "0.0031"), ("top", "97.90", "0.0011")):
            r = self.run_gate(os.path.join(self.tmp, n), cli=self.KLD_CLI, args=("--kld-ref", ref), STUB_TOP=top, STUB_KL=kl)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn(f"FAIL kld: top token agrees {top}% / mean KL {kl}: outside >= 98.0% / <= 0.002", r.stdout)

    # qwen38_mk for the pfcap leg: a prompt of (its bytes / STUB_BPT, default 2) tokens, the window's line (MK_VERBOSE with
    # MK_KV_WIN), the cap-256 warning, the same digest and ids at every cap
    PFCAP_CLI = r'''#!/bin/sh
prev=; for a in "$@"; do [ "$prev" = -f ] && f=$a; prev=$a; done
echo "" >&2
echo "[mk] prompt $(( $(wc -c < "$f") / ${STUB_BPT:-2} )) tok in 0.500 s (1000.0 tok/s)" >&2
if [ -n "$MK_KV_WIN" ] && [ -n "$MK_VERBOSE" ]; then
    echo "[mk] KV recent window: the last 2561..3200 positions of 32 low-bit sides stay q8 (MK_KV_WIN=2048; rings of 3200 rows)" >&2
fi
[ "$MK_PF_CAP" = 256 ] && echo "[mk] warning: MK_EXACT with MK_PF_CAP 256: no staging slots" >&2
echo "[mk] state digest after the prefill: 0123456789abcdef (9 words)" >&2
echo "IDS: 1 2 3"
'''

    def test_the_pfcap_leg_reads_low_bit_rows_on_the_presets(self):
        os.makedirs(os.path.join(self.tmp, "repo", "bench", "suite", "prompts"))
        with open(os.path.join(self.tmp, "repo", "bench", "suite", "prompts", "pf38k.txt"), "w") as f:
            f.write("".join(f"line {i} of the prompt\n" for i in range(2000)))
        r = self.run_gate(os.path.join(self.tmp, "ok"), cli=self.PFCAP_CLI, args=("--legs", "pfcap"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for k in ("q8", "D", "F", "D_long", "F_long"):
            self.assertIn(f"ok   pfcap {k}: MK_EXACT state digest and ids at prefill cap 256 == the default cap", r.stdout)
        # a prompt inside the 8-bit window on the long runs: nothing past it is read, a FAIL
        r = self.run_gate(os.path.join(self.tmp, "short"), cli=self.PFCAP_CLI, args=("--legs", "pfcap"), STUB_BPT="8")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"FAIL pfcap D_long: a prompt of \d+ tokens against an 8-bit window of the last 3200 positions")
        self.assertIn("FAIL pfcap F_long: ", r.stdout)
        self.assertIn("ok   pfcap F: ", r.stdout)

    def test_the_gate_runs_every_leg_and_every_bench_check(self):
        # (a leg or a bench run dropped in an edit would leave the gate passing with fewer checks: an edit that means it
        # changes this list too)
        with open(self.GATE) as f:
            self.assertIn('\nLEGS_ALL="benches exactness pfcap cli tinv slots capi kld"\n', f.read())
        with open(os.path.join(ROOT, "Makefile")) as f:
            m = re.search(r"^check: (.*)\n((?:\t.*\n)+)", f.read(), re.M)
        self.assertIsNotNone(m)
        self.assertEqual(m[1].split(), ["bench/wvgemm_bench", "bench/kvattn_tinv", "bench/kvrow_bench", "bench/mtp_attn_bench", "bench/mmq_bench",
                                        "bench/attn_bench"])
        self.assertEqual([ln.strip() for ln in m[2].splitlines()], [
            "bench/wvgemm_bench check", "bench/mmq_bench check", "bench/kvattn_tinv tinv",
            "bench/kvrow_bench check", "bench/mtp_attn_bench check",
            "for f in F D q8 Vl any45 RF RD R8; do bench/attn_bench $$f 16384 0 1024:0 17:2040 777:2047 1024:2600 1024:6000 || exit 1; done",
            "EXA=1 bench/attn_bench F 16384 0 1024:6000", "EXA=2 bench/attn_bench D 16384 0 1024:6000",
            "EXA=3 bench/attn_bench F 16384 0 1024:6000", "EXA=3 bench/attn_bench F 65536 0 1024:40000",
            "EXA=1 bench/attn_bench RF 16384 0 1024:6000", "EXA=2 bench/attn_bench RD 16384 0 1024:6000",
            "EXA=3 bench/attn_bench RF 65536 0 1024:40000",
            "for f in f16 q8 F; do A2=1 bench/attn_bench $$f 16384 0 1024:0 17:2040 777:2047 1024:2600 1024:6000 || exit 1; done"])


@unittest.skipUnless(BASH and all(shutil.which(t) for t in ("git", "tar", "gzip", "sha256sum", "sed")),
                     "needs a POSIX shell, git, tar, gzip, sha256sum and sed (not native Windows)")
class PackageScript(unittest.TestCase):
    """scripts/package_release.sh in a stub tree: a git repository of the packaged text files whose commit has a fixed
    time, empty files for the binaries, a stub llama.cpp folder and stubs for nvcc, cuobjdump, patchelf, ldd, objdump and
    g++ (nothing is compiled or patched)"""
    DATE = "2026-11-20T10:00:00+01:00"
    NAME = "qwen38-megakernel-vtest-linux-x64-sm86"
    STUBS = {
        "nvcc": 'echo "nvcc: NVIDIA (R) Cuda compiler driver"\necho "Cuda compilation tools, release 13.2, V13.2.78"\n'
                'echo "Build cuda_13.2.r13.2/compiler.0_0"\n',
        "cuobjdump": 'case "$1" in\n--list-elf) echo "ELF file    1: x.1.sm_86.cubin" ;;\n--list-ptx) ;;\n'
                     '-xelf) echo cubin > x.1.sm_86.cubin ;;\nesac\n',
        "patchelf": "exit 0\n",
        "ldd": 'printf "\\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0)\\n"\n',
        "objdump": 'echo "0 DF *UND* 0 GLIBC_2.38 memcpy"\necho "0 DF *UND* 0 GLIBCXX_3.4.32 _Znwm"\n',
        "g++": 'echo "g++ (stub) 13.3.0"\n',
    }

    def put(self, path, text="x\n"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = self._tmp.name
        self.tree, self.llama, self.bin, self.out = (os.path.join(tmp, n) for n in ("repo", "llama.cpp", "bin", "dist"))
        self.home = os.path.join(tmp, "home")
        os.makedirs(self.home)
        for f in ("server/mk_server.py", "scripts/serve.sh", "scripts/exactness.py", "scripts/l2_sweep.py", "docs/BUILDING.md",
                  "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "requirements.txt", "draft_vocab_32k.bin",
                  "qwen38_mk_c.h"):
            self.put(os.path.join(self.tree, f))
        shutil.copy(os.path.join(ROOT, "scripts", "package_release.sh"), os.path.join(self.tree, "scripts"))
        env = clean_env(HOME=self.home, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
                        GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid", GIT_AUTHOR_DATE=self.DATE,
                        GIT_COMMITTER_DATE=self.DATE)
        for cmd in (["init", "-q"], ["add", "-A"], ["-c", "commit.gpgsign=false", "commit", "-q", "-m", "stub"]):
            subprocess.run(["git", *cmd], cwd=self.tree, env=env, check=True, capture_output=True, timeout=30)
        self.commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=self.tree, env=env, check=True,
                                     capture_output=True, text=True, timeout=30).stdout.strip()
        for f in ("qwen38_mk", "libqwen38mk.so", "libqwen38vision.so", "tools/llama_ref", "tools/vocab_freq", "tools/mkv_cli",
                  "tools/vision_ref"):
            self.put(os.path.join(self.tree, f), "elf\n")
        for l in ("libllama", "libggml", "libggml-base", "libggml-cpu", "libmtmd"):
            self.put(os.path.join(self.llama, "build", "bin", l + ".so.0"), "elf\n")
        self.put(os.path.join(self.llama, "LICENSE"), "MIT\n")
        self.put(os.path.join(self.llama, "licenses", "LICENSE-x"), "MIT\n")
        self.put(os.path.join(self.llama, "vendor", "stb", "stb_image.h"), "code\nThis software is available under 2 licenses\n")
        self.put(os.path.join(self.llama, "vendor", "miniaudio", "miniaudio.h"),
                 "code\nThis software is available as a choice of the following licenses\n")
        self.put(os.path.join(self.llama, "ggml", "src", "ggml-cpu", "llamafile", "sgemm.cpp"),
                 "// Copyright 2024 Mozilla Foundation\n// SOFTWARE.\ncode\n")
        self.put(os.path.join(self.llama, "build", "CMakeCache.txt"), "GGML_CUDA:BOOL=OFF\nGGML_NATIVE:BOOL=OFF\n")
        os.makedirs(self.bin)
        for n, text in self.STUBS.items():
            stub(os.path.join(self.bin, n), "#!/bin/sh\n" + text)

    def run_package(self, flags=""):
        self.put(os.path.join(self.tree, "build", "mk_build_info.h"),
                 f'#define MK_BUILD_COMMIT "{self.commit}"\n#define MK_BUILD_FLAGS "{flags}"\n')
        env = clean_env(PATH=self.bin + os.pathsep + os.environ.get("PATH", ""), NVCC=os.path.join(self.bin, "nvcc"),
                        HOME=self.home, GIT_CONFIG_NOSYSTEM="1")
        return subprocess.run([BASH, os.path.join(self.tree, "scripts", "package_release.sh"), "--version", "vtest", "--llama",
                               self.llama, "--out", self.out], env=env, capture_output=True, text=True, timeout=120)

    def package(self, flags):
        """the tarball of a build with MKFLAGS flags (the script must succeed)"""
        r = self.run_package(flags)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return os.path.join(self.out, self.NAME + ".tar.gz")

    def test_a_default_build_with_ptx_is_refused(self):
        stub(os.path.join(self.bin, "cuobjdump"), "#!/bin/sh\n" + self.STUBS["cuobjdump"].replace(
            "--list-ptx) ;;", '--list-ptx) echo "PTX file    1: x.sm_86.ptx" ;;'))
        r = self.run_package()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("holds PTX (a default build): package a make RELEASE=1 build", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.NAME + ".tar.gz")))

    def test_a_developer_build_is_refused(self):
        r = self.run_package("-DMK_SPEC_LOG=1 -DMK_DEV=1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("a developer build (make dev) is never packaged", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.NAME + ".tar.gz")))

    def test_a_cli_built_for_another_gpu_is_refused(self):
        stub(os.path.join(self.bin, "cuobjdump"), "#!/bin/sh\n" + self.STUBS["cuobjdump"].replace(
            '--list-elf) echo "ELF file    1: x.1.sm_86.cubin" ;;',
            '--list-elf) case "$2" in *qwen38_mk) echo "ELF file    1: x.1.sm_89.cubin" ;; *) echo "ELF file    1: x.1.sm_86.cubin" ;; esac ;;'))
        r = self.run_package()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("qwen38_mk is built for 'sm_89', libqwen38mk.so for 'sm_86'", r.stderr)

    def test_the_packages_own_libraries_come_before_ld_library_path(self):
        log = os.path.join(self._tmp.name, "patchelf.log")
        stub(os.path.join(self.bin, "patchelf"), f'#!/bin/sh\necho "$*" >> "{log}"\n')
        self.package("")
        with open(log) as f:
            lines = f.read().splitlines()
        self.assertEqual(len(lines), 12, lines)  # (3 binaries of its own, 4 tools, 5 libraries of llama.cpp)
        for ln in lines:  # (an RPATH; a RUNPATH is searched after LD_LIBRARY_PATH)
            self.assertRegex(ln, r"^--force-rpath --set-rpath \$ORIGIN(/\.\.)? ")

    def test_a_native_llama_cpp_is_refused(self):
        cache = os.path.join(self.llama, "build", "CMakeCache.txt")
        for v, refused in (("ON", True), ("on", True), ("1", True), ("OFF", False), ("false", False), ("", False)):
            self.put(cache, f"GGML_CUDA:BOOL=OFF\nGGML_NATIVE:BOOL={v}\n")
            r = self.run_package()
            self.assertEqual(r.returncode, 1 if refused else 0, f"GGML_NATIVE={v}: " + r.stdout + r.stderr)
            if refused:
                self.assertIn(f"is a GGML_NATIVE={v} build, compiled for this machine's CPU only", r.stderr)
        os.remove(cache)  # (no CMake cache: nothing to check, as package_release.ps1)
        self.assertEqual(self.run_package().returncode, 0)

    def test_l2_sweep_only_in_an_l2_tuning_package(self):
        for flags, l2 in (("", False), ("-DMK_SPEC_LOG=1", False), ("-DMK_L2_TUNE=1", True),
                          ("-DMK_SPEC_LOG=1 -DMK_L2_TUNE=1", True)):
            with tarfile.open(self.package(flags)) as t:
                names = set(t.getnames())
            self.assertIn(self.NAME + "/scripts/exactness.py", names)
            self.assertEqual(self.NAME + "/scripts/l2_sweep.py" in names, l2, flags)

    def test_the_commits_time_in_build_info_and_on_every_entry(self):
        when = int(datetime.datetime.fromisoformat(self.DATE).timestamp())
        tgz = self.package("")
        with open(tgz, "rb") as f:
            first = hashlib.sha256(f.read()).hexdigest()
        with tarfile.open(tgz) as t:
            self.assertEqual({m.name: m.mtime for m in t.getmembers() if m.mtime != when}, {})
            info = t.extractfile(self.NAME + "/BUILD_INFO.txt").read().decode()
        self.assertIn(f"\nbuilt      {self.DATE}\n", info)
        # the same commit and build packed again: the same bytes
        with open(self.package(""), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), first)


def cubin(secs):
    """a minimal ELF64 cubin holding the sections {name: bytes} (PROGBITS) and its section-name table"""
    names = list(secs) + [".shstrtab"]
    strtab, offs = b"\0", {}
    for n in names:
        offs[n] = len(strtab)
        strtab += n.encode() + b"\0"
    hdrs, blobs, cur = [bytes(64)], [], 64
    for n, b in list(secs.items()) + [(".shstrtab", strtab)]:
        hdrs.append(struct.pack("<IIQQQQIIQQ", offs[n], 3 if n == ".shstrtab" else 1, 0, 0, cur, len(b), 0, 0, 1, 0))
        blobs.append(b)
        cur += len(b)
    ehdr = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, cur, 0, 64, 0, 0, 64,
                                                                   len(hdrs), len(hdrs) - 1)
    return ehdr + b"".join(blobs) + b"".join(hdrs)


class DocsFollowTheScripts(unittest.TestCase):
    """facts of the scripts that text elsewhere repeats"""

    def read(self, name):
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            return f.read()

    def test_the_quickstarts_name_the_launchers_preset_f_threshold(self):
        sh = re.search(r'\[ "\$CTX" -gt (\d+)000 \] && \[ -z "\$\{MK_KV:-\}" \]', self.read("scripts/serve.sh"))[1]
        bat = re.search(r"if %CTX% GTR (\d+)000 if not defined MK_KV \(", self.read("scripts/serve.bat"))[1]
        self.assertEqual(sh, bat)
        for name in ("scripts/package_release.sh", "scripts/package_release.ps1"):
            self.assertEqual(re.findall(r"above (\d+)k", self.read(name)), [sh], name)

    def test_the_quickstarts_leave_nothing_to_set(self):
        # (the .venv the launchers look for, and the model and projector where they look for them: a reader who follows
        # the lines needs no variable, in the next terminal either)
        for launcher, venv, home, home_name in (
                ("scripts/serve.sh", r'\$HERE/(\.venv/bin)/python"', r'MODEL="\$\{MK_MODEL:-\$HOME/(\w+)/([^}]+)\}"', "~"),
                ("scripts/serve.bat", r'%HERE%\\(\.venv\\Scripts)\\python\.exe"',
                 r'"MK_MODEL=%USERPROFILE%\\(\w+)\\([^"]+)"', "%USERPROFILE%")):
            src = self.read(launcher)
            bin_, (folder, model) = re.search(venv, src)[1], re.search(home, src).groups()
            sep, package = ("/", ".sh") if home_name == "~" else ("\\", ".ps1")
            text = self.read("scripts/package_release" + package).split("QUICKSTART.txt")[1]
            self.assertIn(f"{bin_}{sep}hf download unsloth/Qwen3.8-27B-GGUF {model} mmproj-BF16.gguf "
                          f"--local-dir {home_name}{sep}{folder}", text)
            self.assertIn(f"{bin_}{sep}pip install -r requirements.txt", text)
            self.assertIn("mmproj-BF16.gguf", src)
            self.assertNotIn("MK_PYTHON", text)

    def test_the_docs_count_the_policies_of_the_policy_check(self):
        n = len(re.findall(r'\("[^"]+", "[^"]*"\)', re.search(r"^POLICIES = \((.*?)\)\n#", self.read("scripts/exactness.py"), re.S | re.M)[1]))
        word = {11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen"}
        self.assertIn(f"under {word[n]} draft policies", self.read("docs/BUILDING.md"))
        self.assertIn(f"and {word[n - 1]} `MK_POLICY` settings", self.read("docs/BUILDING.md"))
        self.assertIn(f"the script's has {word[n]}:", self.read("docs/BENCHMARKS.md"))


class CubinCompare(unittest.TestCase):
    """scripts/cubin_cmp.py on cubins made here: the device code of two builds, function by function"""
    ANON = "_ZN45_GLOBAL__N__{}_12_qwen38_mk_cu_f2ddb0198mk_cycleENS_6LaunchE"
    I64 = "_ZN45_GLOBAL__N__{}_12_qwen38_mk_cu_f2ddb0199wv_tm_devEPKjPj{}iix"

    def run_cmp(self, a, b):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for side, files in (("a", a), ("b", b)):
                os.makedirs(os.path.join(d, side))
                for k, secs in enumerate(files, 1):
                    with open(os.path.join(d, side, f"lib.{k}.sm_86.cubin"), "wb") as f:
                        f.write(secs if isinstance(secs, bytes) else cubin(secs))
                paths.append(os.path.join(d, side))
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "cubin_cmp.py"), *paths], capture_output=True,
                               text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def test_builds_of_one_source_on_two_paths_and_compilers_compare_identical(self):
        code = bytes(range(64))
        # (the anonymous namespace's hash differs per path; an int64_t parameter is l under g++, x under MSVC)
        a = [{".text." + self.ANON.format("1a2b3c4d"): code, ".text." + self.I64.format("1a2b3c4d", "l"): code[:32],
              ".nv.info": b"x"}, {".text.small": b"\1" * 16}]
        b = [{".text." + self.ANON.format("9f8e7d6c"): code, ".text." + self.I64.format("9f8e7d6c", "x"): code[:32],
              ".nv.info": b"y"}, {".text.small": b"\1" * 16}]
        rc, out = self.run_cmp(a, b)
        self.assertEqual(rc, 0, out)
        self.assertIn("IDENTICAL: 3 of 3 functions byte-identical", out)
        self.assertIn("long / long long", out)

    def test_one_instruction_or_one_function_more_is_a_difference(self):
        code = bytes(range(64))
        other = code[:16] + b"\xff" * 16 + code[32:]
        rc, out = self.run_cmp([{".text.f": code, ".text.g": code}], [{".text.f": other, ".text.g": code, ".text.h": code}])
        self.assertEqual(rc, 1, out)
        self.assertIn("DIFFERS   f: 64 bytes, 1 of 4 instructions, the first at +0x10", out)
        self.assertIn("ONLY IN B h (64 bytes)", out)
        self.assertIn("DIFFERENT: 1 of 3 functions byte-identical", out)
        rc, out = self.run_cmp([{".text.f": code}], [{".text.f": code + code}])
        self.assertEqual(rc, 1, out)
        self.assertIn("DIFFERS   f: 64 / 128 bytes", out)

    def test_a_constant_that_differs_is_a_difference_in_equal_machine_code(self):
        fn = self.ANON
        code, table = bytes(range(64)), bytes(range(32))
        base = {".text." + fn.format("1a2b3c4d"): code, ".nv.constant0." + fn.format("1a2b3c4d"): b"\0" * 16,
                ".nv.constant2." + fn.format("1a2b3c4d"): b"\7" * 8, ".nv.constant3": table, ".nv.global.init": b"\5" * 4}
        there = {k.replace("1a2b3c4d", "9f8e7d6c"): v for k, v in base.items()}
        rc, out = self.run_cmp([base], [{**there, ".nv.constant0." + fn.format("9f8e7d6c"): b"\1" * 24}])  # (the arguments)
        self.assertEqual(rc, 0, out)
        self.assertIn("IDENTICAL: 1 of 1 functions byte-identical", out)
        self.assertIn("3 of 3 constant sections", out)
        for sec, line in ((".nv.constant2." + fn.format("9f8e7d6c"), ": 8 bytes, 1 of 2 words, the first at +0x4"),
                          (".nv.constant3", ": 32 bytes, 1 of 8 words, the first at +0x1c"),
                          (".nv.global.init", ": 4 bytes, 1 of 1 words, the first at +0x0")):
            rc, out = self.run_cmp([base], [{**there, sec: there[sec][:-1] + b"\xff"}])
            self.assertEqual(rc, 1, out)
            self.assertIn("DIFFERS   " + sec.replace("9f8e7d6c_", "#_") + line, out)
            self.assertIn("DIFFERENT: 1 of 1 functions byte-identical", out)
            self.assertIn("2 of 3 constant sections", out)
            rc, out = self.run_cmp([base], [{k: v for k, v in there.items() if k != sec}])
            self.assertEqual(rc, 1, out)
            self.assertIn("ONLY IN A " + sec.replace("9f8e7d6c_", "#_"), out)

    def test_cubins_without_a_function_are_no_match(self):
        rc, out = self.run_cmp([{".nv.info": b"x"}], [{".nv.info": b"x"}])
        self.assertEqual(rc, 1, out)
        self.assertIn("NOTHING COMPARED: neither file holds a function", out)

    def test_a_file_that_is_no_cubin_is_refused(self):
        rc, out = self.run_cmp([b"not an ELF file"], [{".text.f": b""}])
        self.assertEqual(rc, 2, out)
        self.assertIn("not a 64-bit little-endian ELF file", out)


@unittest.skipUnless(BASH, "needs a POSIX shell (not native Windows)")
class ServeScript(unittest.TestCase):
    def test_non_numbers_are_refused_before_anything_starts(self):
        with tempfile.TemporaryDirectory() as d:
            marker = os.path.join(d, "python-ran")
            py = os.path.join(d, "python")
            stub(py, f"#!/bin/sh\n: > '{marker}'\n")
            env = clean_env(MK_PYTHON=py, MK_MODEL=os.path.join(d, "no-model.gguf"))
            for args, extra in (([ "abc"], {}), (["8080", "12x"], {}), ([], {"MK_DRAFT": "x"})):
                r = subprocess.run([BASH, os.path.join(ROOT, "scripts", "serve.sh"), *args], env={**env, **extra},
                                   capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn("must be whole numbers", r.stderr)
            self.assertFalse(os.path.exists(marker))


if __name__ == "__main__":
    unittest.main()
