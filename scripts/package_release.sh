#!/usr/bin/env bash
# Package a Linux release (tarball + sha256, its line in the output folder's SHA256SUMS.txt) from a finished
# `make RELEASE=1` of this tree.
#   scripts/package_release.sh --version v2026.10.22 [--llama ../llama.cpp] [--out dist]
# The llama.cpp build should be CPU-only and portable (docs/BUILDING.md, "Prebuilt packages"). Needs patchelf
# (`pip install patchelf`): the binaries are re-pointed at their own directory ($ORIGIN) instead of the build tree.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="$ROOT/../llama.cpp" OUT="$ROOT/dist" VERSION=""
while [ $# -gt 0 ]; do
    case "$1" in
        --llama) LLAMA="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
cd "$ROOT"
LLAMA="$(cd "$LLAMA" && pwd)"
OUT="$(mkdir -p "$OUT" && cd "$OUT" && pwd)"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
[ -n "$VERSION" ] || VERSION="$(git describe --tags --exact-match 2>/dev/null || echo "dev-$(git rev-parse --short=12 HEAD)")"
command -v patchelf > /dev/null || { echo "patchelf not found (pip install patchelf)" >&2; exit 1; }

ELF_ROOT=(qwen38_mk libqwen38mk.so libqwen38vision.so)
ELF_TOOLS=(tools/llama_ref tools/vocab_freq tools/mkv_cli tools/vision_ref)
for f in "${ELF_ROOT[@]}" "${ELF_TOOLS[@]}"; do [ -f "$f" ] || { echo "missing $f: run make (with the vision library) first" >&2; exit 1; }; done
COMMIT="$(sed -n 's/^#define MK_BUILD_COMMIT "\(.*\)"/\1/p' build/mk_build_info.h)"
FLAGS="$(sed -n 's/^#define MK_BUILD_FLAGS "\(.*\)"/\1/p' build/mk_build_info.h)"
[ "$COMMIT" = "$(git rev-parse --short=12 HEAD)" ] || { echo "the build is of '$COMMIT', HEAD is $(git rev-parse --short=12 HEAD): run make again" >&2; exit 1; }
case " $FLAGS " in *" -DMK_DEV=1 "*) echo "a developer build (make dev) is never packaged: it has one model file's weight types and no parallel slots" >&2; exit 1 ;; esac
# scripts/l2_sweep.py times the L2 prefetch budgets, which only a -DMK_L2_TUNE=1 build reads: in that build's package only
L2=()
case " $FLAGS " in *" -DMK_L2_TUNE=1 "*) L2=(scripts/l2_sweep.py) ;; esac
# the text files below are copied from the working tree: each must be the commit's (not edited since, and no untracked
# or ignored file among them)
SRC=('server/*.py' scripts/serve.sh scripts/exactness.py "${L2[@]}" docs README.md LICENSE THIRD_PARTY_NOTICES.md
     requirements.txt draft_vocab_32k.bin qwen38_mk_c.h)
DIFF="$(git status --porcelain --untracked-files=all --ignored -- "${SRC[@]}")"
[ -z "$DIFF" ] || { echo "files to package are not the commit's (git status):" >&2; echo "$DIFF" >&2; exit 1; }
# llama.cpp's libraries run on other machines: a GGML_NATIVE build is compiled for this machine's CPU (docs/BUILDING.md,
# "Prebuilt packages", has the portable configure line)
NATIVE="$({ sed -n 's/^GGML_NATIVE:[A-Za-z]*=//p' "$LLAMA/build/CMakeCache.txt" 2> /dev/null || true; } | head -n1 | tr -d '[:space:]')"
# (CMake's false constants, in any case; any other value is true)
if [ -n "$NATIVE" ] && ! [[ ${NATIVE^^} =~ ^(0|OFF|NO|FALSE|N|IGNORE|NOTFOUND|.*-NOTFOUND)$ ]]; then
    echo "llama.cpp in $LLAMA is a GGML_NATIVE=$NATIVE build, compiled for this machine's CPU only: configure it portable" \
         "and build it again (docs/BUILDING.md, Prebuilt packages)" >&2
    exit 1
fi

# the GPU code the build holds (Makefile ARCH: the first GPU's, unless given)
CUOBJDUMP="$(dirname "$NVCC")/cuobjdump"
archs() { "$CUOBJDUMP" --list-elf "$1" | grep -oE 'sm_[0-9]+[a-z]?' | sort -u | paste -sd- - || true; }
ARCHS="$(archs libqwen38mk.so)"
[ -n "$ARCHS" ] || { echo "no GPU code found in libqwen38mk.so (cuobjdump --list-elf)" >&2; exit 1; }
[ "$(archs qwen38_mk)" = "$ARCHS" ] || { echo "qwen38_mk is built for '$(archs qwen38_mk)', libqwen38mk.so for '$ARCHS': run make again" >&2; exit 1; }
# machine code only (make RELEASE=1): the default build's PTX copy of the device code, never compiled for a GPU the
# engine accepts, adds 63 MB and names this tree's files inside the compressed fatbinary
for f in qwen38_mk libqwen38mk.so; do
    n="$("$CUOBJDUMP" --list-ptx "$f" 2>/dev/null | grep -c '^PTX file' || true)"
    [ "$n" = 0 ] || { echo "$f holds PTX (a default build): package a make RELEASE=1 build" >&2; exit 1; }
done
GPU_NOTE=""
[ "$ARCHS" = sm_86 ] && GPU_NOTE=" (compute capability 8.6; 8.9 runs it, tried on an RTX 4090)"

NAME="qwen38-megakernel-$VERSION-linux-x64-${ARCHS//_/}"
STAGE="$OUT/$NAME"
rm -rf "$STAGE"; mkdir -p "$STAGE/tools" "$STAGE/licenses" "$STAGE/server" "$STAGE/scripts"
cp "${ELF_ROOT[@]}" "$STAGE/"
cp "${ELF_TOOLS[@]}" "$STAGE/tools/"
# llama.cpp's libraries under the names the binaries ask for (their SONAMEs)
LIBS=()
for l in libllama libggml libggml-base libggml-cpu libmtmd; do
    f=$(ls "$LLAMA/build/bin/$l.so."[0-9] 2>/dev/null | head -n1 || true)
    [ -n "$f" ] || { echo "missing $LLAMA/build/bin/$l.so.N" >&2; exit 1; }
    cp -L "$f" "$STAGE/"; LIBS+=("$(basename "$f")")
done
# (an RPATH, not a RUNPATH: an LD_LIBRARY_PATH with another llama.cpp does not replace the package's libraries)
for f in "${ELF_ROOT[@]}" "${LIBS[@]}"; do patchelf --force-rpath --set-rpath '$ORIGIN' "$STAGE/$f"; done
for f in "${ELF_TOOLS[@]}"; do patchelf --force-rpath --set-rpath '$ORIGIN/..' "$STAGE/$f"; done

cp server/*.py "$STAGE/server/"
cp scripts/serve.sh scripts/exactness.py "${L2[@]}" "$STAGE/scripts/"
cp -r docs "$STAGE/"
cp README.md LICENSE THIRD_PARTY_NOTICES.md requirements.txt draft_vocab_32k.bin qwen38_mk_c.h "$STAGE/"
cp "$LLAMA/LICENSE" "$STAGE/licenses/llama.cpp-LICENSE"
for f in "$LLAMA"/licenses/*; do [ -f "$f" ] && cp "$f" "$STAGE/licenses/llama.cpp-$(basename "$f")"; done
sed -n '/^This software is available under 2 licenses/,$p' "$LLAMA/vendor/stb/stb_image.h" > "$STAGE/licenses/stb_image-LICENSE"
sed -n '/^This software is available as a choice of the following licenses/,$p' "$LLAMA/vendor/miniaudio/miniaudio.h" > "$STAGE/licenses/miniaudio-LICENSE"
# llamafile's tinyBLAS, compiled into libggml-cpu: its MIT notice is the comment at the top of sgemm.cpp
sed -n '1,/^\/\/ SOFTWARE\.$/{s|^// \{0,1\}||;p}' "$LLAMA/ggml/src/ggml-cpu/llamafile/sgemm.cpp" > "$STAGE/licenses/llamafile-sgemm-LICENSE"
grep -q '^Copyright .*Mozilla Foundation' "$STAGE/licenses/llamafile-sgemm-LICENSE" || { echo "no copyright notice at the top of sgemm.cpp" >&2; exit 1; }
for f in "$STAGE"/licenses/*; do [ -s "$f" ] || { echo "empty license file $f" >&2; exit 1; }; done

# every library a binary needs is in the package or a system library; nothing points back into a build tree
fail=0
while IFS= read -r f; do
    while IFS= read -r line; do
        case "$line" in
            *"not found"*) echo "$f: $line" >&2; fail=1 ;;
            *"=> $STAGE/"*|*"=> /lib/"*|*"=> /usr/lib/"*|*"=> /lib64/"*|*linux-vdso*|*ld-linux*|"") ;;
            *) echo "$f: outside the package: $line" >&2; fail=1 ;;
        esac
    done < <(env -u LD_LIBRARY_PATH ldd "$f" | sed 's/^[[:space:]]*//')
done < <(find "$STAGE" -type f \( -name '*.so*' -o -name qwen38_mk -o -path '*/tools/*' \))
[ $fail = 0 ] || { echo "dependency check failed" >&2; exit 1; }
GLIBC=$(find "$STAGE" -type f \( -name '*.so*' -o -name qwen38_mk -o -path '*/tools/*' \) -exec objdump -T {} \; |
        grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -n1)
GLIBCXX=$(find "$STAGE" -type f \( -name '*.so*' -o -name qwen38_mk -o -path '*/tools/*' \) -exec objdump -T {} \; |
          grep -oE 'GLIBCXX_[0-9.]+' | sort -Vu | tail -n1)

# the driver needs to support the toolkit's CUDA version (the runtime is linked statically)
CUDA_VER="$("$NVCC" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\),.*/\1/p')"
[ -n "$CUDA_VER" ] || { echo "no CUDA version in $NVCC --version" >&2; exit 1; }
# (built: the commit's time, as on the tarball's entries, so that a package of the same commit and build is the same bytes)
cat > "$STAGE/BUILD_INFO.txt" << EOF
qwen38-megakernel $VERSION, Linux x86-64
commit     $COMMIT (https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/tree/$COMMIT)
MKFLAGS    $FLAGS
GPU code   ${ARCHS//-/, }$GPU_NOTE
CUDA       $("$NVCC" --version | tail -n1)
compiler   $(g++ --version | head -n1)
llama.cpp  $(git -C "$LLAMA" describe --tags 2>/dev/null) (https://github.com/ggml-org/llama.cpp/tree/$(git -C "$LLAMA" describe --tags 2>/dev/null)), $(grep -E '^(GGML_(CUDA|NATIVE|AVX2|AVX512|OPENMP)):' "$LLAMA/build/CMakeCache.txt" | sed 's/:BOOL//' | tr '\n' ' ')
needs      $GLIBC, $GLIBCXX (libstdc++), an NVIDIA driver with CUDA $CUDA_VER support, an x86-64 CPU with AVX2
built      $(git log -1 --format=%cI HEAD)
EOF
cat > "$STAGE/QUICKSTART.txt" << 'EOF'
qwen38-megakernel: Qwen3.8-27B on one 24 GB NVIDIA GPU, with an OpenAI / Anthropic / OpenAI Responses compatible server.

1. Python 3.10+:   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt huggingface_hub
                   (Debian / Ubuntu: sudo apt install python3-venv first)
2. The model:      .venv/bin/hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir ~/models
3. Run:            scripts/serve.sh                     # http://127.0.0.1:8080, 120k context
                   scripts/serve.sh 8080 64000          # port, context
                   scripts/serve.sh 8080 262144         # the full 262k context (preset F above 176k)
                   MK_MODEL=/path/to/model.gguf scripts/serve.sh

Under WSL2 keep the model on the Linux filesystem (not /mnt/c). Client settings: docs/CLIENTS.md. Every setting:
docs/CONFIGURATION.md. What is in this package and what it needs: BUILD_INFO.txt, THIRD_PARTY_NOTICES.md.
EOF

# no file names the build machine's folders (llama.cpp's own __FILE__ strings need its cmake run with
# -ffile-prefix-map, docs/BUILDING.md "Prebuilt packages"), the engine binaries' device code included: it sits
# compressed in their fatbinary, so it is extracted (cuobjdump -xelf) and searched too
DEV="$(mktemp -d)"
trap 'rm -rf "$DEV"' EXIT
for f in qwen38_mk libqwen38mk.so; do
    mkdir "$DEV/$f"
    (cd "$DEV/$f" && "$CUOBJDUMP" -xelf all "$STAGE/$f" > /dev/null) || { echo "cuobjdump -xelf all $f failed" >&2; exit 1; }
    [ -n "$(ls -A "$DEV/$f")" ] || { echo "no device code extracted from $f" >&2; exit 1; }
done
leak=0
for p in "${HOME:-}" "$ROOT" "$LLAMA"; do
    [ "${#p}" -gt 1 ] || continue
    while IFS= read -r f; do echo "${f#"$STAGE/"} names $p" >&2; leak=1; done < <(grep -rlF -- "$p/" "$STAGE" || true)
    while IFS= read -r f; do echo "the device code of ${f#"$DEV/"} names $p" >&2; leak=1; done < <(grep -rlF -- "$p" "$DEV" || true)
done
[ $leak = 0 ] || { echo "build paths in the package" >&2; exit 1; }

# owner root, entries by name, the commit's time on every entry, no time stamp in the gzip header: the tarball holds
# nothing of the builder's account, and the same files give the same bytes
MTIME="$(git log -1 --format=%ct HEAD)"
tar -C "$OUT" --owner=0 --group=0 --numeric-owner --sort=name --mtime="@$MTIME" -cf - "$NAME" | gzip -n > "$OUT/$NAME.tar.gz"
(cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
# one checksum file for the release's packages (package_release.ps1 adds the zip's line to the same file)
SUMS="$OUT/SHA256SUMS.txt"
{ [ ! -f "$SUMS" ] || awk -v f="$NAME.tar.gz" '$2 != f' "$SUMS"; cat "$OUT/$NAME.tar.gz.sha256"; } | sort -k2 > "$SUMS.tmp"
mv "$SUMS.tmp" "$SUMS"
echo "$OUT/$NAME.tar.gz ($(du -h "$OUT/$NAME.tar.gz" | cut -f1)), needs $GLIBC / $GLIBCXX"
