# Building

The same sources build on Linux / WSL2 (g++ + nvcc, `make`) and natively on Windows (MSVC + nvcc, `build.ps1`), and the
two builds give the same output bit for bit ([BENCHMARKS.md](BENCHMARKS.md#windows-and-linux)). Every build setting
named here is described in [CONFIGURATION.md](CONFIGURATION.md).

Contents: [prebuilt packages](#prebuilt-packages) - [requirements](#requirements) - [Linux and WSL2](#linux-and-wsl2) -
[Windows](#windows) - [experimental builds](#experimental-builds) - [model files](#model-files) -
[checking a build](#checking-a-build) - [files](#files).

## Prebuilt packages

Each [release](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/releases) has a Windows x64 zip and a Linux
x86-64 tarball of the served configuration, built from the tagged commit. Each holds the engine library, the CLI, the
vision library, the tools, llama.cpp v1.0.0's libraries (CPU only: the engine uses its tokenizer and image library),
the server, the launcher, the docs, the licenses (`THIRD_PARTY_NOTICES.md`), `BUILD_INFO.txt` (commit, flags,
toolchain) and `QUICKSTART.txt`. They need:

- **GPU:** the engine is compiled for sm_86 (RTX 30-series; tested on an RTX 3090) and needs at least 80 SMs for more
  than 4 drafts. Compute capability 8.9 GPUs (RTX 40-series) run sm_86 code: an RTX 4090's owner ran a sm_86 build
  24 times with the same tokens each time, 176 tok/s on short prompts (2026-11-06, [issue
  1](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/issues/1)). RTX 50-series
  (sm_120) and other architectures need a source build.
- **Driver:** one that supports CUDA 13.2 (`nvidia-smi` shows "CUDA Version: 13.2" or higher). The CUDA runtime is
  linked into the engine; nothing else from CUDA is needed.
- **CPU:** x86-64 with AVX2 (llama.cpp's libraries in the packages use it).
- **Python** 3.10+ with the packages of `requirements.txt`, for the server, and `huggingface_hub` for the `hf` command
  that downloads the model: in a virtual environment, as in the [quick start](../README.md#quick-start) (Ubuntu 24.04
  and Debian 12 refuse a `pip install` into the system Python).
- **Linux:** x86-64 with glibc 2.38 or newer and GCC 13's libstdc++ (built on Ubuntu 24.04: Ubuntu 24.04, Debian 13,
  Fedora 39 and newer qualify). Under WSL2 the Windows driver provides CUDA.
- **Windows:** 10 / 11 x64. The Visual C++ runtime is included.

The model is not included: download it as under [model files](#model-files), then follow `QUICKSTART.txt` (the same
steps as the README's quick start, without the build).

To check a download, save the release's `SHA256SUMS.txt` next to it and run, in that folder:

```bash
sha256sum -c --ignore-missing SHA256SUMS.txt          # Linux: "<package>: OK"
```
```powershell
# Windows (PowerShell): "<package>: OK"
Get-Content SHA256SUMS.txt | ForEach-Object { $h, $f = -split $_; if (Test-Path $f) { "${f}: " + $(if ((Get-FileHash $f -Algorithm SHA256).Hash -eq $h) { "OK" } else { "FAILED" }) } }
```

Anything but OK means the file is not the one released: download it again. The packages are not signed.

The packages are made with `scripts/package_release.sh` (after `make RELEASE=1`, against a llama.cpp built CPU-only
and without `-march=native`, its source paths mapped so that its libraries do not name your folders: in the llama.cpp
folder, `cmake -B build -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON
-DGGML_F16C=ON -DGGML_OPENMP=OFF "-DCMAKE_C_FLAGS=-ffile-prefix-map=$PWD=llama.cpp"
"-DCMAKE_CXX_FLAGS=-ffile-prefix-map=$PWD=llama.cpp"`; it needs `patchelf`, which re-points the binaries at their own
folder, and refuses a package in which a file, or the engine's device code, names your home folder, this tree or the
llama.cpp tree) and `scripts\package_release.ps1` (after `build.ps1 -Release`, against a llama.cpp built as below; it
bundles the Visual C++ runtime from Visual Studio 2022's redistributable folder, makes the same checks, with `dumpbin`
for the DLLs' imports, and refuses llama.cpp DLLs that are not its build's). Both refuse a build that is not a release
build, text files that are not the commit's and a llama.cpp whose `build/CMakeCache.txt` has `GGML_NATIVE` on.
`BUILD_INFO.txt`'s `built` time and every entry of the tarball or zip are the commit's time, so that a package of the
same commit and build is the same bytes. `scripts/l2_sweep.py` is in a package only when its build's `MKFLAGS` has
`-DMK_L2_TUNE=1` ([L2 prefetch budgets](EXPERIMENTAL.md#l2-prefetch-budgets)). Each writes its package's line into
`SHA256SUMS.txt` in the output folder (both into the same file when they share it); upload it with the packages. A
release packages the build it gated (the release build under [Linux and WSL2](#linux-and-wsl2)).

The Windows packages' llama.cpp (v1.0.0) is portable too, for AVX2 rather than this PC's instruction set, and its source
paths are trimmed from its DLLs (`/d1trimfile`). Configure it afresh (an earlier cache would keep its instruction-set
settings) in PowerShell from an "x64 Native Tools" prompt for VS 2022, in the llama.cpp folder (a path without spaces),
then run `build.ps1 -Release` again, which copies its DLLs:

```powershell
cmake --fresh -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON "-DCMAKE_C_FLAGS=/DWIN32 /D_WINDOWS /d1trimfile:$PWD" "-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /d1trimfile:$PWD"
cmake --build build --target llama mtmd
```

`/DWIN32 /D_WINDOWS` and `/EHsc` are CMake's own MSVC defaults, which flags given on the command line replace. With
MSVC, `/arch:AVX2` brings FMA and F16C (`GGML_FMA` and `GGML_F16C` are options of the other compilers only).

## Requirements

- **GPU:** NVIDIA Ampere or newer (the kernels use sm_80 features) with 24 GB of VRAM. The persistent kernel runs one
  block per SM and needs at least 80 SMs for more than 4 drafts, 50 for up to 4; the engine checks this at load and
  names the shortfall. Tuned and tested on an RTX 3090 (sm_86, 82 SMs). `make` builds for the installed GPU's
  architecture (sm_89 or sm_120 too), but only sm_86 is tested.
- **CUDA:** 13.2; older 12.x versions are untested. The Windows build needs a driver that supports
  CUDA 13.2; it links the CUDA runtime statically, so at run time only the driver is needed.
- **OS:** Linux, WSL2, or Windows 10 / 11 x64.
- **RAM to compile:** most of the build is ptxas on the two decode kernels, one thread each: the one for one sequence
  (`qwen38_mk.cu`, 9.5 minutes, 18.5 GiB) and the parallel slots' (`qwen38_slots.cu`, 7 minutes, 11.5 GiB; served
  configuration, Linux / WSL2). `make -j2` compiles them side by side: about 11 minutes and 30 GiB. Plain `make` takes
  one after the other: about 19 minutes and 18.5 GiB (Windows: `build.ps1`, and `build.ps1 -Serial`; expect about the
  same). Builds that also have the attention kernels for a scale per 32 values (`-DMK_KV_OLD=1`, the [deep-pass
  build](EXPERIMENTAL.md#the-deep-pass), [int8 decode attention](EXPERIMENTAL.md#int8-decode-attention)) need more: a
  plain `make` with `-DMK_KV_OLD=1` peaks at 27.5 GiB. A change to the host side alone (`engine.cu`, `engine_impl.h` and
  the other host files) recompiles neither: `make -j2` rebuilds and links in about 10 s for one host file and 30 s for
  `engine_impl.h` (all seven), with under 0.5 GB per compile.
- **RAM at run time:** parked conversations and side requests use page-locked host memory, up to `--park-mib` /
  `MK_PARK_MIB` (default 9344 MiB; 1024 MiB for side requests alone when parking is off), allocated as it is needed and
  kept until the server exits. The token embedding table also stays in page-locked host memory instead of VRAM, and with
  exact reuse so does a copy of the output layer's rows that a prefill's scratch covers (450 MiB at the 2,048-token
  chunk, 282 at a window preset's 1,280). With images on, the cpu image encoder takes host memory too
  ([SERVER.md](SERVER.md#images)).
- **llama.cpp v1.0.0** (b12359), built next to this repository (`../llama.cpp`). The engine uses its tokenizer
  (libllama, loaded for the vocabulary only); the image library uses libmtmd as its fallback encoder, and the reference
  tools use both.
- **Python 3.10+** with jinja2 3.1.6 or later (`requirements.txt`) for the server; pytest for the tests (and for all of
  them [below](#checking-a-build): ffmpeg, numpy, a C++ compiler and the `openai` / `anthropic` SDKs). With an older
  jinja2 the server starts but warns: its sandbox, which runs the GGUF's chat template, has known escapes. `pip install
  -r requirements.txt` does not upgrade one already installed: `pip install -U "jinja2>=3.1.6"` (in the virtual
  environment; a system Python under PEP 668, as Ubuntu's, refuses both).
- **CPU for the fast image encoder:** x86-64 with AVX2 + FMA (x86-64-v3: Zen 2+, Haswell+). The encoder is compiled for
  it in its own object, so the library still loads on older CPUs, which then use libmtmd.
- **ffmpeg** for video input and WebP pictures (optional): on `PATH`, named by `MK_FFMPEG` / `--ffmpeg`, or the one
  bundled with `pip install imageio-ffmpeg`. Without it the server answers both with a 400. The server lets it use a
  short list of its decoders only ([SERVER.md](SERVER.md#video-decoders)); AV1 needs a build with libdav1d or libaom-av1
  (Ubuntu's ffmpeg and imageio-ffmpeg's Windows one have one).

## Linux and WSL2

```sh
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && git -C ../llama.cpp checkout v1.0.0
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF
cmake --build ../llama.cpp/build --target llama mtmd -j4
make            # (-j2: faster, more RAM) qwen38_mk (CLI), libqwen38mk.so (server), tools/, libqwen38vision.so
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt huggingface_hub
```

- **llama.cpp:** a CPU-only build of libllama and libmtmd is enough: the engine uses only its tokenizer and, for
  images, libmtmd's CPU encoder. `-DGGML_CUDA=ON` (and all its targets) only makes `tools/llama_ref`'s and
  `tools/vision_ref`'s reference runs use the GPU.
- **Python:** the virtual environment holds the server's packages (Ubuntu 24.04 and Debian 12 refuse a `pip install`
  into the system Python; there `python3 -m venv` needs `sudo apt install python3-venv`). `scripts/serve.sh` and
  `scripts\serve.bat` use a `.venv` in this folder by themselves; `MK_PYTHON` names a Python elsewhere.

What `make` builds:
- `qwen38_mk`: the command-line engine (benchmarks, accuracy checks, `--ids`).
- `libqwen38mk.so`: the engine and tokenizer behind a C API (`capi.cpp`), loaded by `server/mk_server.py`. It exports
  the API's `mk_*` functions and nothing else (`libqwen38mk.map`): the engine's C++ symbols stay its own.
- `tools/vocab_freq` (builds a draft vocabulary) and `tools/llama_ref` (llama.cpp's next-token distributions for the
  accuracy check).
- `libqwen38vision.so`, `tools/mkv_cli` and `tools/vision_ref` (the CPU image encoder and its tools), when
  `../llama.cpp/build/bin/libmtmd.so` exists, which is llama.cpp's default; `make vision` builds them explicitly.

Build settings:
- **The served configuration** needs no flags: `MKFLAGS` is empty by default and takes the debug and experiment flags
  of [CONFIGURATION.md](CONFIGURATION.md#engine--d-flags), e.g. `make MKFLAGS=-DMK_SPEC_LOG=1`.
- **Developer build:** `make dev` (or `DEV=1` on any target; Windows: `build.ps1 -Dev`) compiles decode for one sequence
  and prefill, with the weight types of `Qwen3.8-27B-UD-Q4_K_XL` v3.1 only. It is for the first tests of a kernel
  change: no parallel slots, other model files are refused at load, and the package scripts refuse it. On a quiet
  machine ptxas takes 3.5 minutes and 8 GiB for it.
- **Developer build for bits only:** `make dev-bits` (Linux / WSL2) compiles the same source as relocatable device code:
  40 s of ptxas in under 1 GiB. It gives the same tokens, but every call in the kernel saves registers in memory, so its
  speed says nothing. `make MK_RDC=-rdc=true` does the same with the whole source, parallel slots and all weight types
  included: 3.5 minutes for the build with its host files, 1.5 GiB. Never time or package either.
- **In active development, opt-in:** the deep pass (`-DMK_MAXD=16`, not in this version) and int8 decode attention
  (`-DMK_ATT_I8=1`), alone or together: [EXPERIMENTAL.md](EXPERIMENTAL.md).
- **Architecture:** `make` asks `nvidia-smi` for the first GPU's compute capability (sm_86 if it is missing); override
  it with `ARCH=sm_89` (or `ARCH=89`) or similar.
- **Release build:** `make RELEASE=1` builds the engine's machine code only, and a release gates the build it ships:
  `make RELEASE=1 all`, `scripts/gate.sh` on that tree (or `make gate RELEASE=1`), then `scripts/package_release.sh`
  on the same tree (Windows: `build.ps1 -Release`, then `scripts\package_release.ps1`). The default build, for
  development and profiling, also embeds the device code as PTX (which the driver never compiles: the engine
  refuses a GPU its machine code cannot run on); it names this tree's files. The two
  builds' machine code is the same (`cuobjdump -sass`), worth checking again after a CUDA toolkit change.
- **Huge pages:** the Makefile sets `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, which lets ptxas's heap use transparent
  huge pages and runs it ~20% faster with the same machine code (glibc 2.35+; it needs THP in `madvise` or `always`
  mode, `/sys/kernel/mm/transparent_hugepage/enabled`; nothing changes where THP is off).
- **Line tables:** `LINEINFO=1` (`build.ps1 -LineInfo`) adds them for a profiler's source view (ncu); they cost compile
  time.
- **Reports:** `ptxas.log` and `ptxas_slots.log` list registers and spills for every function. `build/mk_build_info.h`
  records the commit and the engine flags, which the server reports in `/props`.

Under WSL2, keep the model on the Linux filesystem: GGUF files on `/mnt/c` (or any Windows drive) load several times
slower. With the model on ext4 the server is ready in about 12 s. WSL2's memory comes out of the same pool as
Windows', so a compile on one side and a loaded model on the other can exhaust it: a native ptxas fails with a memory
allocation error while a WSL2 GPU job holds ~20 GB.

## Windows

Requirements on top of the list above:
- **Compiler:** Visual Studio 2022 Build Tools with the C++ x64 tools (MSVC v143). CUDA 13.2 does not accept VS 2026's
  compiler.
- **CUDA 13.2:** the installer, or NVIDIA's redistributable archives (`cuda_nvcc`, `cuda_cudart`, `cuda_cccl`,
  `cuda_crt`, `libnvvm`; `cuda_cuobjdump` for the checks) unpacked into one folder.
- **Tools:** CMake and Ninja for llama.cpp, and Python 3.10+.

Build, in PowerShell, from an "x64 Native Tools" prompt for VS 2022 (or after `vcvars64.bat`), with llama.cpp next to
this repository:

```powershell
git clone https://github.com/ggml-org/llama.cpp ..\llama.cpp; git -C ..\llama.cpp checkout v1.0.0
cmake -S ..\llama.cpp -B ..\llama.cpp\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF
cmake --build ..\llama.cpp\build --target llama mtmd
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Cuda "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"   # the default is $env:CUDA_PATH
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt huggingface_hub
```

- **`build.ps1`** runs through `powershell -ExecutionPolicy Bypass -File` because Windows' default execution policy
  (Restricted) refuses scripts; under a policy that allows local scripts (`Set-ExecutionPolicy -Scope CurrentUser
  RemoteSigned`, for a git clone) `.\build.ps1` runs as it is.
- **llama.cpp:** a CPU-only build is enough here: the engine uses only its tokenizer and, for images, libmtmd.
- **What `build.ps1` builds:** `qwen38mk.dll` (the server's engine), `qwen38_mk.exe` (CLI), `qwen38vision.dll` and
  `tools\*.exe`, with the Makefile's nvcc flags and `MKFLAGS`. It writes `ptxas.log` and `ptxas_slots.log` and copies
  llama.cpp's DLLs next to the outputs. It finds Visual Studio 2022 itself (vswhere) and sets up its environment.
- **The executables' manifest:** `qwen38_mk.exe` and `tools\*.exe` run in the UTF-8 code page (Windows 10 1903 or
  later), so that model and image paths, `-p` prompts and other arguments with any characters reach them intact, and
  take paths longer than 260 characters where Windows allows them (`LongPathsEnabled`).
- **Parameters:** `-MkFlags` sets `MKFLAGS`; `-Targets engine|vision|tools` builds one part (`vision`
  needs no CUDA compile); `-Arch sm_86` overrides the GPU architecture (default: the first GPU's); `-Llama` points at
  another llama.cpp build; `-Cuda` at the toolkit; `-Release` is the packages' build (as `make RELEASE=1`, and source
  file names without this folder or llama.cpp's). An engine object that is newer than the sources and was built with
  the same flags and nvcc version is reused.
- **The Windows-only files** are `compat_win32.h` / `.cpp` and `vision/win32.h` / `.cpp` (POSIX / Win32 shims); the
  Linux build does not compile them.

Run (cmd):

```bat
set MK_MODEL=D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf
:: http://127.0.0.1:8080, 120k context, q8_0 KV, 7 drafts
scripts\serve.bat
```

`scripts\serve.bat` takes the same settings as `scripts/serve.sh` ([CONFIGURATION.md](CONFIGURATION.md)). Images are
on when `mmproj-BF16.gguf` sits next to the model or `MK_MMPROJ` names it (`MK_MMPROJ=off` turns them off). From an
NVMe disk the server is ready in about 7 s.

## Experimental builds

Two opt-in source builds are in active development: the deep pass (`MKFLAGS=-DMK_MAXD=16`, which this version does not
build ([why](EXPERIMENTAL.md#the-deep-pass)), up to 15 drafts, q8_0 KV cache only for now) and int8 decode attention
(`MKFLAGS=-DMK_ATT_I8=1`). How to build and use them, what they need, their exactness and speed:
[EXPERIMENTAL.md](EXPERIMENTAL.md).

## Model files

The engine reads Qwen3.8-27B GGUFs (llama.cpp architecture `qwen35`) with its own parser and loader, and checks every
tensor's type and shape at load.

```sh
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir ~/models
```

`hf` is `huggingface_hub`'s command: `.venv/bin/hf` (Windows `.venv\Scripts\hf`) in the virtual environment above.

| file | status |
|---|---|
| unsloth's `Qwen3.8-27B-UD-Q4_K_XL.gguf` (17.7 GB) | the default, for the best replies; the engine is tuned on it |
| unsloth's `Qwen3.8-27B-UD-Q4_K_M.gguf` (16.6 GB) | runs on the same engine; 1.1 GB less for a tighter card or more context, and further from the full model: 0.0094 nats of KL on reply tokens against 0.0063 for `UD-Q4_K_XL` (both against the Q8_0 file) |
| unsloth's older `Qwen3.8-27B-Q4_K_M.gguf` | runs on the same engine ([numbers](BENCHMARKS.md#q4_k_m-and-upstreams-scripts)); no longer in unsloth's repository |
| another quantizer's Qwen3.8-27B Q4_K_M | runs when every tensor's type is supported; untested |
| fine-tunes of Qwen3.8-27B (abliterated or uncensored conversions, ...) | run when every tensor's type is supported |
| a file without the MTP layer | runs without drafting, or with `--mtp` and a separate MTP file |
| any other quantization | refused at load, naming the first tensor it cannot read (use llama.cpp) |

- **Tensor types:** every projection of the trunk and the MTP layer can be Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, Q3_K, IQ3_S
  or IQ4_NL; `token_embd` Q4_K, Q6_K or Q8_0; `output` Q6_K, Q8_0 or Q4_0. How each is read, and the few other cases:
  [ENGINE.md](ENGINE.md#the-gguf).
- **The MTP layer** (`blk.64`) is what the engine drafts with. Some conversions drop it. Without one the engine loads
  with a notice and decodes without drafting (depth 0, about a third of the drafted speed), with no MTP weights and no
  MTP KV slot; `--no-mtp` (`MK_NO_MTP=1`) does the same for a file that has one. `--mtp FILE` (`MK_MTP=FILE` in the
  environment) takes the MTP layer from another GGUF of the same model, such as a separate `mtp-*.gguf`; the engine
  checks that it belongs to the model (architecture, sizes, vocabulary) and re-quantizes its matrices to Q4_K like the
  built-in layer's. The MTP layer only proposes drafts, which the main model verifies: the output is the same with any
  MTP layer or none (greedy bit for bit), only the acceptance rate, and with it the speed, changes.
- **The vision projector:** use `mmproj-BF16.gguf`. The encoder widens any file to fp32, so a Q8_0 projector is no
  faster and is less accurate.
- **Chat template:** the one stored in the GGUF; `--chat-template-file` (`MK_CHAT_TEMPLATE_FILE` in the launchers)
  replaces it, as in llama-server ([SERVER.md](SERVER.md)).

## Checking a build

- **Every GPU check in one run:** `scripts/gate.sh -m <gguf> --record <dir>` on a build you trust keeps its outputs in
  `<dir>` as a reference; `scripts/gate.sh -m <gguf> --ref <dir>` on the next build runs the same checks and requires
  every output to equal the reference's (`make gate MK_MODEL=<gguf> GATE_ARGS="--ref <dir>"` builds first). It runs
  `make check` (and `tools/mkv_test` when the vision library is built), the exactness checks below, MK_EXACT=1 with a
  prefill cap below two staging slots on q8_0, D and F (D and F also past their 8-bit window: the engine's window line
  and the prompt's length must show it), sampled CLI runs at 0 and 7 drafts (with a presence penalty and a draft-chain
  policy), the four bench prompts' greedy ids at 0, 4 and 7 drafts (the drafted runs must draft; with `--model2` on it
  too), parallel slots against solo runs (`bench/slots_bench.py`: 4 and 2 slots with a prefix reuse that must reuse, 4
  slots as `--agents` runs them on 3.8k-5.7k-token prompts with `MK_MTP_WIN` set, a 5.7k-token prompt prefilled in
  256-token chunks between the others' steps on q8_0 and on preset F, 2 slots on preset F with its window as
  `--agents 2` serves it) and their sampled outputs, the C API checks (`scripts/capi_checks.py`: errors, roll-backs, a
  prefill stopped by `mk_cancel` (the engine's own, text and an image, and a slot's) that keeps its chunks and, fed on,
  leaves the state of a fresh prefill, out-of-memory kept inside the free VRAM, the state after a resume, a branch, a
  park and a side request, bitwise against a fresh prefill on q8_0, D, F and with `MK_KV_WIN=1024`, a step right after a
  restore from a park or a side request refused until a prefill, a conversation copied to the caller's buffers and put
  back, an `MK_EXACT` slot's prompt fed in short chunks keeping its checkpoint, the rows a reply writes at 0, 4 and 7
  drafts bit for bit the same, a prompt tokenized in pieces with the ids of the whole text, and at least one check of
  every exported call), and with `--kld-ref <file>` the KL reports against llama.cpp within bounds (q8_0; D inside its
  window, which must be F's report; D and F past a 640-position window); `--model2 <gguf>` adds a second model: the
  exactness script's `depth`, `chunks`, `server` and `agents2` checks on q8_0 and F, the bench prompts' ids at each
  draft depth and 4 slots. Each check prints ok / FAIL / skip (the C API leg skips when none of its cases can run); the
  exit status is 1 if one failed, 2 for bad arguments, a stale build or an `--out` that holds a recorded reference. A
  reference is kept only if all its own checks passed, and holds for the GPU, driver, model files, draft word list and
  `MK_*` environment it was recorded with (the manifest names them, `MK_MODEL` and `MK_API_KEY` aside): another model or
  word list is refused (by content: a renamed file is the same file), another environment is a FAIL, and a check the
  reference did not run is a skip with a NOTE. Linux or WSL2, the GPU to itself, about 95 minutes on an RTX 3090, most
  of it the exactness checks. Not in it: the sampled distribution tests ([BENCHMARKS.md](BENCHMARKS.md#speculation):
  one-off runs), a client leaving the server during a prefill (the engine's side of it is the C API check above), and
  Windows against Linux (below).
- **Kernels without a model:** `make check` builds and runs the benches' self-checks. `bench/wvgemm_bench check`, built
  with the engine's weight layout, tests its own tensor-core verify kernel (a counterpart of `wv.cuh`, not the engine's
  code) on bytes that must equal the engine's load-time re-layout (`wv_host.cuh` itself) for bit-identical output at
  every token count up to 8 (each must launch), the engine's dp4a GEMVs (copied from `mk_shared.cuh` and `qwen38_mk.cu`
  by `bench/wv_extract.py` first) likewise at 1 to 8 tokens, and both against fp64 within error bounds (rms 1e-5 and max
  1e-4 of the rows' rms; |wv - dp4a| at most 1e-4; a NaN fails). `bench/kvattn_tinv tinv` tests the engine's decode
  attention kernels (cut out of `qwen38_mk.cu` by `bench/kvattn_gen.py` first) for token-count invariance: every row of
  a 2- to 8-row launch bit for bit a 1-row launch's, on q8_0, D, E, F, K8 / V5 with the window and the fp16 cache, at 0
  to 40k positions, dispatched as the engine does (the one-tile kernel below 640 positions, 6 and 7 rows in the 8-row
  kernel). `bench/mmq_bench check` tests the engine's own prefill GEMM kernels (`prefill_gemm.cuh`, on random data in
  the engine's layouts) against a scalar fp64 reference (relative error at most 3e-3), and every form the engine
  launches (each type and layout, the fused and the mixed gate / up pairs) at token tiles of 64 and 32 bit for bit
  against its 128-token tile. `bench/mtp_attn_bench check` tests the draft head's one-row attention (`mtp_attn.cuh`)
  against the decode attention, bit for bit, on every cache format, and the list of context blocks it reads against a
  host sort. `bench/kvrow_bench check` tests the decode attention of the row format (`attn_row.cuh`: q8, D and F) on
  rows its own writer stored: against fp64 attention on their decoded values, and row by row bit for bit against 1-row
  launches. `bench/attn_bench` tests the engine's prefill attention kernels (`prefill_attn.cuh`, `prefill_row.cuh`, on
  random data in the engine's KV layouts, past the q8 window) against a host fp64 attention over the stored bytes,
  within a bound built from the kernel's fp16 / int8 arithmetic (3 rows of every 16-row query tile, every head), every
  output element written and none NaN, the instances it runs for q8_0, D and F bit for bit against its instances that
  read the formats at run time, and `MK_EXACT`'s form bit for bit whether split or not (the split items' partials in one
  buffer or two) and whether the chunk runs whole or in pieces; `pk_attn2`, the prefill attention of `MK_ATTN_S8=0` and
  of the fp16 cache, against the same reference; its `HASH` lines let `scripts/gate.sh --ref` compare its outputs with
  the reference build's. Each exits 1 on a failure.
- **Server tests:** `python -m pytest -q tests` runs without a GPU, against fake engines (the CI runs it on Linux with
  Python 3.10 to 3.14 and on Windows with 3.12). A test whose tool is missing skips (ffmpeg, numpy, a C++ compiler, the
  `openai` / `anthropic` SDKs, a POSIX shell for the scripts' stubs); the Linux CI installs them all and sets
  `MK_TESTS_NO_SKIP=1`, under which a skip fails (`tests/conftest.py`). On Windows the tests that need a POSIX shell
  or file system, a pseudo-terminal, `select.poll` or ffmpeg skip (each skip's reason is in the log), and the job first
  parses `build.ps1` and `scripts\package_release.ps1` in Windows PowerShell 5.1 and PowerShell 7. With the GGUF
  parser's check that is all the CI runs: nothing there touches a GPU.
- **Weight layouts:** `tests/test_quant_layouts.py` (in the same run; it needs numpy and a C++ compiler on PATH, else it
  skips, all but the check that the transcribed kernel functions are unchanged) checks the eight weight types without a
  GPU: the loader's repacks and the wv re-layout, compiled from `loader.cu` / `wv_host.cuh` themselves, and numpy
  transcriptions of the kernels' readers (`rows_*`, `wv.cuh`'s loads, the device re-layout) give ggml's integer, scale
  and min for every element of random blocks. When a transcribed kernel function changes, its check fails until its
  model in the test is updated.
- **GGUF parser:** `make tests/gguf_fuzz && tests/gguf_fuzz` feeds `gguf.h` malformed and randomly corrupted files under
  AddressSanitizer and UBSan (CPU only, Linux; the CI runs it as the `gguf-fuzz` job).
- **Exactness:** `python3 scripts/exactness.py -m <gguf>` (or `make exactness MK_MODEL=<gguf>`; Windows:
  `python scripts\exactness.py -m <gguf>`) checks the README's [exact output](../README.md#exact-output) claims on the
  GPU: greedy ids identical at 0, 4 and 7 drafts, without the MTP layer and with the main head on the sketch of the
  output layer (`MK_HEAD_SK=1`, every decoded row beside the full pass), over up to 2,048 tokens at no drafts and 7, and
  under fifteen draft policies (the defaults, with `MK_POLICY` empty whatever the caller set,
  and fourteen `MK_POLICY` settings); the exact-reuse state digest and ids independent of the prefill chunk size (the
  engine's `MK_VERBOSE` line must name each size it runs); a window of 8-bit rows beside the 8-bit cache
  (`MK_KV_WIN_ALL=1`: the presets' ring paths, on rows that make no difference) giving the plain cache's ids and
  replies, over enough tokens that the window moves; a warm server's follow-up, edited and sampled replies equal to a
  fresh server's, at 32k and at ~100k with the launchers' settings (there also the first reply without drafts); parked
  conversations, a side request and resumed sessions equal to a fresh server's; a follow-up at ~255k on preset F; with
  `--agents 1` a prompt fed in slot prefill chunks of 100 tokens (the server's line must name them) getting the greedy
  reply it gets fed whole; and with `--agents 2` two requests at once, one prefilled between the other's steps and both
  then decoding in one batched pass (`GET /slots` must show both decoding), each getting the greedy reply it gets alone,
  and the same with `--agents 3` and three. With thinking on, a warm server's follow-up over `/v1/messages` and over
  `/v1/responses` equal to a fresh server's; with a vision projector (`--mmproj`, found as `scripts/serve.sh` finds it;
  without one the check is a SKIP), an image turn's follow-up, an edit right after the image and the turn with another
  image equal to a fresh server's. That fresh server is one reference server per cache and context, made to start over
  before each request: one that reused a prompt token fails. Each per-cache check runs on q8_0 and on presets D and F
  (`--presets`; E by hand), past their 8-bit window, and so do the MTP-layer check and, on F, the draft policies and the
  `--agents` checks. A check whose runs drafted nothing, reused nothing, stopped short of 1,000 tokens, never parked or
  never thought fails: it would prove nothing. It needs the GPU to itself (about 70 minutes on an RTX 3090; `--legs`
  narrows it), prints PASS / FAIL per check, exits 1 on a failure and writes every result to
  `exactness-out/exactness.json`. A shell's `MK_*` settings that change results (`MK_EXACT`, `MK_PF_CAP`, `MK_POLICY`,
  ...: [the script's row](CONFIGURATION.md#tools-and-benchmarks)) reach no run; it names the ones it left out.
- **Accuracy against llama.cpp:** `tools/llama_ref` writes a reference file, and
  `./qwen38_mk -m <gguf> --kld <ref> --score-path mixed --kv q8` scores the engine against it
  ([BENCHMARKS.md](BENCHMARKS.md#against-llamacpp) has the full recipe and the expected numbers).
- **Accuracy against the engine's own exact path:** `python3 scripts/kl_exact.py -m <gguf>` scores decode and the
  presets' caches on replies against the batched prefill on the fp16 cache; with `--ref <an earlier run>` a build is
  compared with another row by row ([what the numbers mean](BENCHMARKS.md#against-the-engines-own-exact-path)).
- **Images:** `make tools/mkv_test && tools/mkv_test` checks the vision library's C API on the CPU with a tiny tower it
  writes itself (no model files): sizes refused before a decode, frames, rows the same at any thread count.
  `tools/mkv_cli` encodes images and writes their rows. `tools/vision_ref` writes llama.cpp's reference for
  an image prompt plus the rows it fed, and `qwen38_mk --kld <ref> --kld-images <rows>` scores it.
- **Speed:** `python3 bench/bench.py mk --draft 4 -n 512 --draft-vocab draft_vocab_32k.bin --model <gguf>` (4 chat
  prompts through one CLI process after a warm-up prompt, on the q8_0 KV cache, so up to 7 drafts). `bench/*.cu` are
  kernel microbenchmarks.
- **Windows against Linux:** run the exactness checks on both builds of the same commit, the second with
  `--compare <the first's output directory>`: every token id, state digest, server reply and draft count must be
  identical (`--new-drafts` for a build meant to draft differently), and so should the `--kld` report.
  `python3 scripts/cubin_cmp.py libqwen38mk.so qwen38mk.dll` (CPU only; cuobjdump on PATH, or the directories of cubins
  `cuobjdump -xelf all` writes) compares the two builds' machine code function by function, byte for byte, and the
  constants it reads (tables, literals, switch targets); `ptxas.log` lists registers and spills of the entry functions
  only, so it cannot show a difference inside a callee. Release packages include `scripts/exactness.py`, so a downloaded
  package can be checked the same way, also against the previous release.
- **Rounding, after a change of a kernel or of the CUDA toolkit:** `python3 scripts/ptx_rounding.py` in the tree of a
  default build (CPU only, about 10 s; a `RELEASE=1` or `DEV` build holds no PTX to read) lists every float add that
  ptxas may or may not fuse with the product it takes. A row's bits would then depend on the function that computes it,
  and with that on the number of drafts and slots. It must list none; `fma2`, `fms2` and `__fmul_rn` / `__fadd_rn` spell
  a sum out.

## Files

- `qwen38_mk.cu`, `qwen38_slots.cu`, `attn_row.cuh`, `kvrow.cuh`, `mtp_attn.cuh`, `prefill*.cuh`, `sketch.cuh`,
  `wv.cuh`, `wv_dev.cuh`: the engine's device code; `engine.cu`, `engine_impl.h` and the other host files of the
  Makefile's `HOST_SRC`, `loader.cuh`, `wv_host.cuh`: its host side; `mk_shared.cuh`, `mk_launch.h`, `qwen38_mk.h` (the
  API), `gguf.h`: shared ([ENGINE.md](ENGINE.md#files) has what each file holds)
- `capi.cpp`: the C API of `libqwen38mk.so` / `qwen38mk.dll` (and the keep-warm thread); `qwen38_mk_c.h`: its public
  header ([ENGINE.md](ENGINE.md#the-c-api)); `libqwen38mk.map`: the library's exports (a linker version script)
- `main.cu`: the `qwen38_mk` CLI; `logit_stats.h`: the accuracy comparison shared by the CLI and the tools
- `server/mk_server.py`: the HTTP server's entry point; the other `server/mk_*.py`: the rest of it
  ([ENGINE.md](ENGINE.md#files) has what each file holds)
- `scripts/serve.sh`, `scripts/serve.bat`: the launchers (Linux / WSL2, Windows)
- `Makefile`; `build.ps1`, `compat_win32.h` / `.cpp`, `vision/win32.h` / `.cpp`: the Windows build and its POSIX / Win32
  shims (compiled only on Windows)
- `vision/`: the CPU image encoder (`libqwen38vision.so`), its CLI and its checks
- `tools/`: llama.cpp reference tools and the draft-vocabulary builders
- `bench/`: benchmarks (upstream's scripts and kernel microbenchmarks)
- `tests/`: server tests, the GGUF fuzzer, the sampling replica (`spec_rng_sim.py`) and chat templates
- `draft_vocab_32k.bin`: the MTP draft head's token subset
- `docs/`: this documentation
