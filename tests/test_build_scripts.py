"""Tests of the build and launch scripts without a GPU or a compiler: the Makefile's engine command lines (make -n, no
nvidia-smi: ARCH is given or a stub answers), scripts/gate.sh's KL parse and --out guard (a stub tree, no leg that runs
anything), scripts/serve.sh's number check (refused before any file is looked at)."""
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (not on native Windows: its bash.exe is WSL's, which gets the Windows paths as mangled Linux ones)
POSIX = os.name != "nt"
BASH = shutil.which("bash") if POSIX else None
MAKE = shutil.which("make") if POSIX else None


def clean_env(**kw):
    env = {k: v for k, v in os.environ.items() if k not in ("ARCH", "RELEASE", "MKFLAGS", "NVCC", "LLAMA") and not k.startswith("MK_")}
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

    def test_default_build_keeps_ptx_and_lineinfo(self):
        obj, cli, lib = self.make_n("ARCH=sm_86")
        self.assertIn(" -arch=sm_86 -lineinfo ", obj)
        for l in (cli, lib):
            self.assertIn(" -arch=sm_86 ", l)
            self.assertNotIn("-gencode", l)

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

    def run_gate(self, out, cuobjdump=None):
        """gate.sh copied into a stub tree (empty engine files, a stub nvidia-smi and, given its script, cuobjdump), only
        the kld leg, which skips without --kld-ref"""
        tree = os.path.join(self.tmp, "repo")
        os.makedirs(os.path.join(tree, "scripts"), exist_ok=True)
        shutil.copy(self.GATE, os.path.join(tree, "scripts", "gate.sh"))
        for f in ("libqwen38mk.so", "draft_vocab_32k.bin", "scripts/capi_checks.py", "model.gguf"):
            open(os.path.join(tree, f), "w").close()
        stub(os.path.join(tree, "qwen38_mk"), "#!/bin/sh\nexit 0\n")
        bin_dir = os.path.join(self.tmp, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        stub(os.path.join(bin_dir, "nvidia-smi"), "#!/bin/sh\nexit 0\n")
        if cuobjdump:
            stub(os.path.join(bin_dir, "cuobjdump"), cuobjdump)
        env = clean_env(PATH=bin_dir + os.pathsep + os.environ.get("PATH", ""))
        return subprocess.run([BASH, os.path.join(tree, "scripts", "gate.sh"), "-m", os.path.join(tree, "model.gguf"),
                               "--out", out, "--legs", "kld"], env=env, capture_output=True, text=True, timeout=120)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_out_refuses_a_directory_that_is_no_gate_run(self):
        out = os.path.join(self.tmp, "data")
        os.makedirs(os.path.join(out, "kld"))
        keep = os.path.join(out, "kld", "reference.bin")
        open(keep, "w").close()
        r = self.run_gate(out)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("holds no gate run", r.stderr)
        self.assertTrue(os.path.exists(keep), "the gate deleted a folder of a directory it did not make")

    def test_out_takes_an_earlier_gate_run_and_a_new_directory(self):
        earlier = os.path.join(self.tmp, "gate-out")
        os.makedirs(os.path.join(earlier, "kld"))
        open(os.path.join(earlier, "gate.log"), "w").close()
        for out in (earlier, os.path.join(self.tmp, "new")):
            r = self.run_gate(out)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("skip kld: no --kld-ref", r.stdout)
            with open(os.path.join(out, "gate.log")) as f:
                self.assertIn("GATE PASS", f.read())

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
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(os.path.join(out, "MANIFEST.run")) as f:
                self.assertIn(f"build kind: {kind}\n", f.read())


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
