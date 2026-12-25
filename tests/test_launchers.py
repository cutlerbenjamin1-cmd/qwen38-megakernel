"""scripts/serve.sh and scripts/serve.bat decide the served configuration (the KV cache, the drafts, exact reuse, the
prefill chunk by context and cache, preset F above 176k, on Windows the draft head with your own MK_KV above 240k,
images): each runs here from a copy of scripts/ beside a stand-in server/mk_server.py that prints the command line and
the MK_* environment it gets, which must be today's (README.md's defaults, CONFIGURATION.md's launcher table). The
interpreter is this Python, given by its full path (no PATH search). serve.sh needs bash (skipped on Windows);
serve.bat runs on Windows only."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = r'''import json, os, sys
print("STUB " + json.dumps({"argv": sys.argv, "env": {k: v for k, v in os.environ.items() if k.startswith("MK_")},
                          "prefix": sys.prefix}))
sys.exit(int(os.environ.get("STUB_EXIT", "0")))
'''

# serve.bat's lines that set or test what the server gets (the validity checks, the interpreter's PATH search, the
# banner and the console log left out), as ServeBatTests last ran them on Windows: a change here needs that run again
BAT_VARS = ("PORT", "CTX", "MK_MODEL", "MK_HOST", "MK_DRAFT", "MK_KV", "MK_KV_WIN", "MK_PF_CAP", "MK_DRAFT_Q4", "KVF", "KVW", "PFA",
            "XR", "MK_EXACT_REUSE", "MK_MMPROJ", "VA", "CT", "SA")
BAT_BANNER = ("DQ", "KVT", "KVS", "PFC", "XS", "VS", "CTS")
BAT_CONFIG = [
    'set "PORT=%~1"',
    'if "%PORT%"=="" set PORT=8080',
    'set "CTX=%~2"',
    'if "%CTX%"=="" set CTX=120000',
    r'if not defined MK_MODEL set "MK_MODEL=%USERPROFILE%\models\Qwen3.8-27B-UD-Q4_K_XL.gguf"',
    'if not defined MK_HOST set "MK_HOST=127.0.0.1"',
    'if not defined MK_DRAFT set "MK_DRAFT=7"',
    'for /f "tokens=* delims=0" %%A in ("%CTX%") do set "CTX=%%A"',
    'if not defined CTX set "CTX=0"',
    'set "KVF="',
    'if %CTX% GTR 176000 if not defined MK_KV (',
    'set "MK_KV=K*=5r,V*=5"',
    'if not defined MK_KV_WIN set "MK_KV_WIN=2048"',
    'set "KVF=1"',
    'set "PFA="',
    'set "KVW="',
    'if defined MK_KV_WIN for /f "tokens=* delims=0+ " %%A in ("%MK_KV_WIN%") do set "KVW=%%A"',
    'if defined KVW if "%KVW:~0,1%"=="-" set "KVW="',
    'if defined MK_KV if defined KVW if not "%MK_EXACT_REUSE%"=="0" set "PFA=1"',
    'if %CTX% GTR 240000 if not defined KVF if not defined PFA if not defined MK_PF_CAP set "MK_PF_CAP=512"',
    'if %CTX% GTR 240000 if not defined KVF if not defined MK_DRAFT_Q4 set "MK_DRAFT_Q4=0"',
    'if %CTX% GTR 96000 if not defined PFA if not defined MK_PF_CAP set "MK_PF_CAP=1024"',
    'set "XR=--exact-reuse"',
    'if "%MK_EXACT_REUSE%"=="0" (',
    'set "XR="',
    'if not defined MK_MMPROJ for %%M in ("%MK_MODEL%") do set "MK_MMPROJ=%%~dpMmmproj-BF16.gguf"',
    'set "VA="',
    r'if /i not "%MK_MMPROJ%"=="off" if exist "%MK_MMPROJ%" if exist "%HERE%\qwen38vision.dll" (',
    'set VA=--mmproj "%MK_MMPROJ%" --image-cache 32',
    'if defined VA if defined MK_IMAGE_MAX_TOKENS set VA=%VA% --image-max-tokens "%MK_IMAGE_MAX_TOKENS%"',
    'if defined VA if defined MK_VIDEO_FPS set VA=%VA% --video-fps "%MK_VIDEO_FPS%"',
    'if defined VA if defined MK_VIDEO_MAX_TOKENS set VA=%VA% --video-max-tokens "%MK_VIDEO_MAX_TOKENS%"',
    'set "CT="',
    'if defined MK_CHAT_TEMPLATE_FILE set CT=--chat-template-file "%MK_CHAT_TEMPLATE_FILE%"',
    'set "SA="',
    'if defined MK_TEMP set SA=%SA% --temp "%MK_TEMP%"',
    'if defined MK_TOP_P set SA=%SA% --top-p "%MK_TOP_P%"',
    'if defined MK_TOP_K set SA=%SA% --top-k "%MK_TOP_K%"',
    'if defined MK_MIN_P set SA=%SA% --min-p "%MK_MIN_P%"',
    r'"%MK_PYTHON%" "%HERE%\server\mk_server.py" -m "%MK_MODEL%" --host "%MK_HOST%" --port %PORT% -c %CTX% --kv q8 -d '
    '%MK_DRAFT% %XR% %VA% %CT%%SA%',
]


def bat_config(text):
    """serve.bat's lines of BAT_VARS, stripped"""
    var, banner = "|".join(BAT_VARS), "|".join(BAT_BANNER)
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if (not s or re.match(r"(@?rem\b|::|echo\b|if not exist\b)", s, re.I) or s.startswith('for /f "delims=0123456789"')
                or re.search(r'\bset "?(' + banner + ')=', s)):
            continue
        if re.search(r'(\bset\s+"?|\bdefined\s+|%)(' + var + r')(?=[=%\s"])', s):
            out.append(s)
    return out


class Launcher:
    """a copy of the launcher in a tree of its own: <tmp>/mk/scripts/<name>, the stand-in server, the engine library;
    the model in <tmp>/models"""
    NAME = LIB = VISION = ""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.root, self.models, self.home = d / "mk", d / "models", d / "home"
        for p in (self.root / "scripts", self.root / "server", self.models, self.home):
            p.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts" / self.NAME, self.root / "scripts" / self.NAME)
        (self.root / "server" / "mk_server.py").write_text(STUB, encoding="utf-8")
        (self.root / self.LIB).write_bytes(b"")
        self.model = self.models / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.server = str(self.root / "server" / "mk_server.py")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def vision(self, mmproj=True, lib=True):
        if mmproj:
            (self.models / "mmproj-BF16.gguf").write_bytes(b"GGUF")
        if lib:
            (self.root / self.VISION).write_bytes(b"")
        return str(self.models / "mmproj-BF16.gguf")

    def start(self, *args, **env):
        """(argv after the interpreter, the server's MK_* environment) of the launcher run with args and env"""
        r = subprocess.run(self.command(args), capture_output=True, text=True, timeout=60, env=self.environ(env),
                           stdin=subprocess.DEVNULL)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("STUB ")), None)
        self.assertEqual((r.returncode, line is not None), (0, True), r.stdout + r.stderr)
        got = json.loads(line[5:])
        argv = got["argv"]
        self.assertEqual(os.path.normpath(argv[0]), os.path.normpath(self.server), argv)
        return argv[1:], got["env"]

    def flags(self, argv, name):
        """the value after flag name in argv, None without it"""
        return argv[argv.index(name) + 1] if name in argv else None

    def check_venv(self):
        """without MK_PYTHON the server runs on the .venv beside scripts/ (the quick start's), MK_PYTHON goes first, and
        a .venv without an interpreter is passed over"""
        env = self.environ({})
        env.pop("MK_PYTHON")
        env["PATH"] = os.pathsep.join([os.path.dirname(sys.executable), env["PATH"]])
        (self.root / ".venv").mkdir()

        def prefix(**more):
            r = subprocess.run(self.command(()), capture_output=True, text=True, timeout=60, env={**env, **more},
                               stdin=subprocess.DEVNULL)
            line = next((ln for ln in r.stdout.splitlines() if ln.startswith("STUB ")), None)
            self.assertIsNotNone(line, r.stdout + r.stderr)
            return os.path.realpath(json.loads(line[5:])["prefix"])
        self.assertNotEqual(prefix(), os.path.realpath(self.root / ".venv"))
        venv.create(self.root / ".venv", with_pip=False, symlinks=os.name != "nt")
        self.assertEqual(prefix(), os.path.realpath(self.root / ".venv"))
        self.assertEqual(prefix(MK_PYTHON=sys.executable), os.path.realpath(sys.prefix))

    def check_windows(self):
        """the launcher leaves the chunk to the engine exactly when the engine opens a window (loader.cu: a number above 0)"""
        for win, cap in (("2048", None), ("02048", None), ("+640", None), (" 2048 ", None), ("0", "1024"), ("00", "1024"),
                         ("-1", "1024")):
            env = self.start("8080", "120000", MK_KV="K*=6,V*=5", MK_KV_WIN=win)[1]
            self.assertEqual((env["MK_KV_WIN"], env.get("MK_PF_CAP")), (win, cap))


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "serve.sh: bash (Linux / WSL2 / macOS)")
class ServeShTests(Launcher, unittest.TestCase):
    NAME, LIB, VISION = "serve.sh", "libqwen38mk.so", "libqwen38vision.so"

    def command(self, args):
        return ["bash", str(self.root / "scripts" / self.NAME), *args]

    def environ(self, env):
        return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.home), "MK_MODEL": str(self.model),
                "MK_PYTHON": sys.executable, **env}

    def test_the_defaults(self) -> None:
        argv, env = self.start()
        self.assertEqual(argv, ["-m", str(self.model), "--host", "127.0.0.1", "--port", "8080", "-c", "120000", "--kv", "q8",
                                "-d", "7", "--exact-reuse"])
        self.assertEqual(env, {"MK_MODEL": str(self.model), "MK_PYTHON": sys.executable, "MK_PF_CAP": "1024"})

    def test_the_prefill_chunk_by_context(self) -> None:
        for ctx, cap in (("96000", None), ("96001", "1024"), ("176000", "1024")):
            argv, env = self.start("8080", ctx)
            self.assertEqual((self.flags(argv, "-c"), env.get("MK_PF_CAP"), "MK_KV" in env), (ctx, cap, False))
        self.assertEqual(self.start("8080", "120000", MK_PF_CAP="2048")[1]["MK_PF_CAP"], "2048")
        self.assertEqual(self.start("8080", "32768", MK_PF_CAP="768")[1]["MK_PF_CAP"], "768")

    def test_preset_f_above_176k(self) -> None:
        # (the chunk unset: the engine picks it for a window cache with exact reuse)
        for ctx in ("176001", "262144"):
            argv, env = self.start("8080", ctx)
            self.assertEqual((self.flags(argv, "--kv"), env.get("MK_KV"), env.get("MK_KV_WIN"), env.get("MK_PF_CAP"),
                              "MK_DRAFT_Q4" in env), ("q8", "K*=5r,V*=5", "2048", None, False), ctx)
        env = self.start("8080", "262144", MK_KV_WIN="4096", MK_PF_CAP="2048")[1]
        self.assertEqual((env["MK_KV"], env["MK_KV_WIN"], env["MK_PF_CAP"]), ("K*=5r,V*=5", "4096", "2048"))
        env = self.start("8080", "262144", MK_EXACT_REUSE="0")[1]  # (no MK_EXACT: the launcher's 1024)
        self.assertEqual((env["MK_KV"], env.get("MK_PF_CAP")), ("K*=5r,V*=5", "1024"))

    def test_your_own_preset(self) -> None:
        # (passed as set; with a window the engine picks the chunk above 96k, without one the launcher's 1024)
        argv, env = self.start("8080", "262144", MK_KV="K*=6,V*=5", MK_KV_WIN="2048")
        self.assertEqual((self.flags(argv, "--kv"), env["MK_KV"], env["MK_KV_WIN"], env.get("MK_PF_CAP"), "MK_DRAFT_Q4" in env),
                         ("q8", "K*=6,V*=5", "2048", None, False))
        env = self.start("8080", "120000", MK_KV="K*=6,V*=5")[1]
        self.assertEqual((env["MK_KV"], "MK_KV_WIN" in env, env.get("MK_PF_CAP")), ("K*=6,V*=5", False, "1024"))
        env = self.start("8080", "120000", MK_KV="K*=6,V*=5", MK_KV_WIN="0")[1]
        self.assertEqual(env.get("MK_PF_CAP"), "1024")
        env = self.start("8080", "120000", MK_KV="K*=6,V*=5", MK_KV_WIN="2048", MK_PF_CAP="1024")[1]
        self.assertEqual(env.get("MK_PF_CAP"), "1024")

    def test_a_window_is_a_number_above_0(self) -> None:
        self.check_windows()

    def test_exact_reuse(self) -> None:
        self.assertNotIn("--exact-reuse", self.start(MK_EXACT_REUSE="0")[0])
        self.assertIn("--exact-reuse", self.start(MK_EXACT_REUSE="1")[0])
        self.assertIn("--exact-reuse", self.start(MK_EXACT_REUSE="")[0])

    def test_port_host_drafts_sampling_and_template(self) -> None:
        argv, _ = self.start("9000", "32768", MK_HOST="0.0.0.0", MK_DRAFT="4", MK_TEMP="0.6", MK_TOP_P="0.9", MK_TOP_K="40",
                             MK_MIN_P="0.05", MK_CHAT_TEMPLATE_FILE="/x/t.jinja")
        self.assertEqual(argv, ["-m", str(self.model), "--host", "0.0.0.0", "--port", "9000", "-c", "32768", "--kv", "q8",
                                "-d", "4", "--exact-reuse", "--chat-template-file", "/x/t.jinja", "--temp", "0.6",
                                "--top-p", "0.9", "--top-k", "40", "--min-p", "0.05"])

    def test_images(self) -> None:
        self.assertNotIn("--mmproj", self.start()[0])  # (no mmproj, no vision library)
        mm = self.vision(lib=False)
        self.assertNotIn("--mmproj", self.start()[0])
        self.vision()
        argv, _ = self.start()  # (--image-cache: as many images as one request may carry, MK_MAX_IMAGES' 32)
        self.assertEqual(argv[argv.index("--mmproj"):], ["--mmproj", mm, "--image-cache", "32"])
        argv, _ = self.start(MK_IMAGE_MAX_TOKENS="1024", MK_VIDEO_FPS="1", MK_VIDEO_MAX_TOKENS="512")
        self.assertEqual(argv[argv.index("--mmproj"):], ["--mmproj", mm, "--image-cache", "32", "--image-max-tokens", "1024",
                                                         "--video-fps", "1", "--video-max-tokens", "512"])
        self.assertNotIn("--mmproj", self.start(MK_MMPROJ="")[0])
        other = self.home / "other.gguf"
        other.write_bytes(b"GGUF")
        self.assertEqual(self.flags(self.start(MK_MMPROJ=str(other))[0], "--mmproj"), str(other))
        (self.models / "mmproj-BF16.gguf").unlink()  # (then ~/models)
        (self.home / "models").mkdir()
        (self.home / "models" / "mmproj-Qwen3.8-27B-BF16.gguf").write_bytes(b"GGUF")
        self.assertEqual(self.flags(self.start()[0], "--mmproj"), str(self.home / "models" / "mmproj-Qwen3.8-27B-BF16.gguf"))

    def test_a_missing_library_or_model_is_refused(self) -> None:
        r = subprocess.run(self.command(()), capture_output=True, text=True, timeout=60,
                           env=self.environ({"MK_MODEL": str(self.models / "none.gguf")}))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("missing model", r.stderr)
        (self.root / self.LIB).unlink()
        r = subprocess.run(self.command(()), capture_output=True, text=True, timeout=60, env=self.environ({}))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("libqwen38mk.so: run make", r.stderr)

    def test_the_venv_beside_the_scripts(self) -> None:
        self.check_venv()


class ServeBatTests(Launcher, unittest.TestCase):
    """(cmd.exe: defined on Windows only, below; elsewhere ServeBatSourceTests holds serve.bat to the lines these runs
    checked)"""
    NAME, LIB, VISION = "serve.bat", "qwen38mk.dll", "qwen38vision.dll"

    def command(self, args):
        return [os.environ.get("ComSpec", "cmd.exe"), "/d", "/c", str(self.root / "scripts" / self.NAME), *args]

    def environ(self, env):
        base = {k: v for k, v in os.environ.items() if not k.upper().startswith("MK_")}
        self.log = str(Path(self.tmp.name, "console.log"))
        return {**base, "MK_MODEL": str(self.model), "MK_PYTHON": sys.executable, "MK_CONSOLE_LOG": self.log, **env}

    def own(self, **extra):
        """the environment the server gets with nothing else set: ours, and serve.bat's own defaults"""
        return {"MK_MODEL": str(self.model), "MK_PYTHON": sys.executable, "MK_CONSOLE_LOG": self.log, "MK_HOST": "127.0.0.1",
                "MK_DRAFT": "7", "MK_MMPROJ": str(self.models / "mmproj-BF16.gguf"), **extra}

    def test_the_defaults(self) -> None:
        argv, env = self.start()
        self.assertEqual(argv, ["-m", str(self.model), "--host", "127.0.0.1", "--port", "8080", "-c", "120000", "--kv", "q8",
                                "-d", "7", "--exact-reuse"])
        self.assertEqual(env, self.own(MK_PF_CAP="1024"))

    def test_the_prefill_chunk_by_context(self) -> None:
        for ctx, cap in (("96000", None), ("96001", "1024"), ("176000", "1024")):
            argv, env = self.start("8080", ctx)
            self.assertEqual((self.flags(argv, "-c"), env.get("MK_PF_CAP"), "MK_KV" in env), (ctx, cap, False))
        self.assertEqual(self.start("8080", "120000", MK_PF_CAP="2048")[1]["MK_PF_CAP"], "2048")

    def test_preset_f_above_176k(self) -> None:
        # (the chunk unset: the engine picks it for a window cache with exact reuse)
        for ctx in ("176001", "240001", "262144"):
            argv, env = self.start("8080", ctx)
            self.assertEqual(self.flags(argv, "--kv"), "q8")
            self.assertEqual(env, self.own(MK_KV="K*=5r,V*=5", MK_KV_WIN="2048"), ctx)
        env = self.start("8080", "262144", MK_KV_WIN="4096", MK_PF_CAP="2048")[1]
        self.assertEqual((env["MK_KV"], env["MK_KV_WIN"], env["MK_PF_CAP"]), ("K*=5r,V*=5", "4096", "2048"))
        env = self.start("8080", "262144", MK_EXACT_REUSE="0")[1]  # (no MK_EXACT: the launcher's 1024)
        self.assertEqual(env, self.own(MK_KV="K*=5r,V*=5", MK_KV_WIN="2048", MK_PF_CAP="1024", MK_EXACT_REUSE="0"))
        argv, env = self.start("8080", "0176001")  # (a leading zero: still decimal, not octal)
        self.assertEqual((self.flags(argv, "-c"), env.get("MK_KV")), ("176001", "K*=5r,V*=5"))

    def test_your_own_preset_above_240k(self) -> None:
        # (the draft head on lm_head unless set; without a window a 512-token chunk, with one the engine picks it)
        env = self.start("8080", "262144", MK_KV="K*=6,V*=5")[1]
        self.assertEqual(env, self.own(MK_KV="K*=6,V*=5", MK_PF_CAP="512", MK_DRAFT_Q4="0"))
        env = self.start("8080", "262144", MK_KV="K*=6,V*=5", MK_KV_WIN="2048")[1]
        self.assertEqual(env, self.own(MK_KV="K*=6,V*=5", MK_KV_WIN="2048", MK_DRAFT_Q4="0"))
        env = self.start("8080", "262144", MK_KV="K*=6,V*=5", MK_KV_WIN="0")[1]
        self.assertEqual(env, self.own(MK_KV="K*=6,V*=5", MK_KV_WIN="0", MK_PF_CAP="512", MK_DRAFT_Q4="0"))
        env = self.start("8080", "262144", MK_KV="K*=6,V*=5", MK_KV_WIN="2048", MK_EXACT_REUSE="0")[1]
        self.assertEqual((env["MK_PF_CAP"], env["MK_DRAFT_Q4"]), ("512", "0"))
        env = self.start("8080", "262144", MK_KV="K*=6,V*=5", MK_KV_WIN="2048", MK_PF_CAP="1024", MK_DRAFT_Q4="1")[1]
        self.assertEqual((env["MK_KV_WIN"], env["MK_PF_CAP"], env["MK_DRAFT_Q4"]), ("2048", "1024", "1"))
        env = self.start("8080", "120000", MK_KV="K*=6,V*=5")[1]  # (240k and below: as set, the usual chunk)
        self.assertEqual(env, self.own(MK_KV="K*=6,V*=5", MK_PF_CAP="1024"))
        env = self.start("8080", "120000", MK_KV="K*=6,V*=5", MK_KV_WIN="2048")[1]
        self.assertEqual(env, self.own(MK_KV="K*=6,V*=5", MK_KV_WIN="2048"))

    def test_a_window_is_a_number_above_0(self) -> None:
        self.check_windows()

    def test_a_quote_in_a_compared_setting_is_refused(self) -> None:
        for name in ("MK_KV_WIN", "MK_EXACT_REUSE", "MK_DRAFT_Q4"):
            r = subprocess.run(self.command(("8080",)), capture_output=True, text=True, timeout=60,
                               env=self.environ({name: '0" & echo ran & "'}), stdin=subprocess.DEVNULL)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn(f"{name} holds a quote character", r.stdout)
            self.assertNotIn("ran", r.stdout.split())

    def test_exact_reuse(self) -> None:
        self.assertNotIn("--exact-reuse", self.start(MK_EXACT_REUSE="0")[0])
        self.assertIn("--exact-reuse", self.start(MK_EXACT_REUSE="1")[0])

    def test_port_host_drafts_sampling_and_template(self) -> None:
        argv, _ = self.start("9000", "32768", MK_HOST="0.0.0.0", MK_DRAFT="4", MK_TEMP="0.6", MK_TOP_P="0.9", MK_TOP_K="40",
                             MK_MIN_P="0.05", MK_CHAT_TEMPLATE_FILE=r"C:\x\t.jinja")
        self.assertEqual(argv, ["-m", str(self.model), "--host", "0.0.0.0", "--port", "9000", "-c", "32768", "--kv", "q8",
                                "-d", "4", "--exact-reuse", "--chat-template-file", r"C:\x\t.jinja", "--temp", "0.6",
                                "--top-p", "0.9", "--top-k", "40", "--min-p", "0.05"])

    def test_the_venv_beside_the_scripts(self) -> None:
        self.check_venv()

    def test_images(self) -> None:
        self.assertNotIn("--mmproj", self.start()[0])
        mm = self.vision(lib=False)
        self.assertNotIn("--mmproj", self.start()[0])
        self.vision()
        argv, _ = self.start()
        self.assertEqual(argv[argv.index("--mmproj"):], ["--mmproj", mm, "--image-cache", "32"])
        argv, _ = self.start(MK_IMAGE_MAX_TOKENS="1024", MK_VIDEO_FPS="1", MK_VIDEO_MAX_TOKENS="512")
        self.assertEqual(argv[argv.index("--mmproj"):], ["--mmproj", mm, "--image-cache", "32", "--image-max-tokens", "1024",
                                                         "--video-fps", "1", "--video-max-tokens", "512"])
        self.assertNotIn("--mmproj", self.start(MK_MMPROJ="off")[0])

    def test_a_number_that_is_not_one_is_refused(self) -> None:
        for args in (("80a0",), ("8080", "12e4")):
            r = subprocess.run(self.command(args), capture_output=True, text=True, timeout=60, env=self.environ({}),
                               stdin=subprocess.DEVNULL)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("must be whole numbers", r.stdout)

    def clicked(self, line, **env):
        """(exit code, output) of cmd.exe started with this command line, its input not a console"""
        r = subprocess.run(f'"{os.environ.get("ComSpec", "cmd.exe")}" /c {line}', capture_output=True, text=True, timeout=60,
                           env=self.environ(env), stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout

    def test_an_error_after_a_double_click_waits_for_a_key(self) -> None:
        # (Explorer's command line; the wait itself needs a console: without one it returns at once, or this test would
        # stop here for 10 minutes)
        bat = str(self.root / "scripts" / self.NAME)
        self.model.unlink()
        rc, out = self.clicked(f'""{bat}" "')
        self.assertEqual(rc, 1, out)
        self.assertIn("missing model", out)
        self.assertIn("ended with an error (exit code 1)", out)
        self.model.write_bytes(b"GGUF")
        rc, out = self.clicked(f'""{bat}" "', STUB_EXIT="3")
        self.assertEqual((rc, "ended with an error (exit code 3)" in out), (3, True), out)
        rc, out = self.clicked(f'""{bat}" "')
        self.assertEqual((rc, "STUB" in out, "ended with an error" in out), (0, True, False), out)

    def test_an_error_of_a_program_s_start_does_not_wait(self) -> None:
        bat = str(self.root / "scripts" / self.NAME)
        self.model.unlink()
        for line in (f'""{bat}""', f'"{bat}"', f'""{bat}" 8080"', f'""{bat}" 8080 120000"', f'call "{bat}"'):
            rc, out = self.clicked(line)
            self.assertEqual((rc, "missing model" in out, "ended with an error" in out), (1, True, False), line + out)
        r = subprocess.run([bat], capture_output=True, text=True, timeout=60, env=self.environ({}), stdin=subprocess.DEVNULL)
        self.assertEqual((r.returncode, "ended with an error" in r.stdout), (1, False), r.stdout)

    def test_a_console_log_you_named_is_kept(self) -> None:
        log = Path(self.tmp.name, "mine.log")
        log.write_text("the engine's last lines\n", encoding="utf-8")
        rc, out = self.clicked(f'""{self.root / "scripts" / self.NAME}" 8080"', MK_CONSOLE_LOG=str(log), STUB_EXIT="1")
        self.assertEqual((rc, "the engine's last lines" in out, log.exists()), (1, True, True), out)


if os.name != "nt":
    del ServeBatTests


class ServeBatSourceTests(unittest.TestCase):
    def test_the_configuration_lines_are_the_ones_last_run(self) -> None:
        self.maxDiff = None
        got = bat_config((ROOT / "scripts" / "serve.bat").read_text(encoding="utf-8"))
        self.assertEqual(got, BAT_CONFIG, "scripts/serve.bat's configuration lines changed: run tests/test_launchers.py on "
                         "Windows (ServeBatTests: what the server gets), then put the new lines in BAT_CONFIG")


if __name__ == "__main__":
    unittest.main()
