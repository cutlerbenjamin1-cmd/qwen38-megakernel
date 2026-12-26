LLAMA ?= ../llama.cpp
NVCC ?= /usr/local/cuda/bin/nvcc
# the first GPU's architecture (sm_86 RTX 30, sm_89 RTX 40, sm_120 RTX 50); sm_86 if nvidia-smi is missing or reports no
# number. ARCH=89 and ARCH=sm_89 both work, on the command line as in the environment.
ARCH ?= $(or $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ' | grep -xE '[0-9]+'),86)
override ARCH := sm_$(patsubst sm_%,%,$(ARCH))
# the engine's extra -D flags: none for the served build; debug / experiment builds, e.g. MKFLAGS=-DMK_SPEC_LOG=1; the
# opt-in builds in development: MKFLAGS=-DMK_MAXD=16 (the deep pass), -DMK_ATT_I8=1 (int8 decode attention),
# -DMK_L2_TUNE=1 (the L2 prefetch budgets from the environment).
MKFLAGS ?=
# DEV=1 (make dev): the developer build, for a kernel change's first tests. One device module, the one-sequence decode
# kernel and the prefill kernels, with the weight types of UD-Q4_K_XL v3.1 only: no parallel slots, other model files
# refused at load, scripts/package_release.sh refuses it.
# DEV=bits (make dev-bits): the same source as relocatable device code: ptxas compiles each function alone, in 40 s and 0.8 GB
# instead of 3.5 minutes and 8 GB. The same bits, but calls save registers in memory: never time it.
# MK_RDC=-rdc=true without DEV: the whole source that way, parallel slots and every weight type, for bits only too.
ifneq ($(filter 1 bits,$(DEV)),)
override MKFLAGS := $(strip $(MKFLAGS) -DMK_DEV=1 $(if $(filter bits,$(DEV)),-DMK_DEV_BITS=1))
MK_RDC = $(if $(filter bits,$(DEV)),-rdc=true)
endif
# RELEASE=1: the packages' build (scripts/package_release.sh refuses any other), machine code for ARCH only. The default
# build also holds the device code as PTX, which the driver would compile for a GPU without machine code (the loader
# refuses such a GPU first); it names the build tree's files. A release gates and packages this build; its machine code is
# the default build's (cuobjdump -sass of the two, worth checking again after a CUDA toolkit change).
# LINEINFO=1: line tables for a profiler's source view (ncu), which cost compile time; not in a release.
ifneq ($(filter 1,$(RELEASE))$(filter 1 bits,$(DEV)),)
NVARCH = -gencode arch=compute_$(patsubst sm_%,%,$(ARCH)),code=$(ARCH)
LINKARCH = $(NVARCH)
else
NVARCH = -arch=$(ARCH)
LINKARCH = $(NVARCH)
endif
LINETAB = $(if $(filter 1,$(RELEASE)),,$(if $(filter 1,$(LINEINFO)),-lineinfo))
# ptxas / host options as single tokens (-Xptxas=a,b): ccache does not know that nvcc's -Xptxas takes the next word, so
# with "-Xptxas -v" it moves -v out of its pair and its `nvcc -E` fails ("Unknown option '-fPIC'"): no caching at all.
NVFLAGS = -O3 -std=c++17 $(NVARCH) $(LINETAB) -Xptxas=-dlcm=cg,-v -Xcompiler=-fPIC $(MKFLAGS)
# With NVCC="ccache nvcc": depend mode (keys = the whole command line + the -MD header list). ccache's default fallback
# hashes `nvcc -E`, which is only the device-side preprocessing, without the -D flags: a -D that changes only host-side
# code (#ifndef __CUDA_ARCH__, e.g. in the CUDA headers) would get the other build's object back. No effect without ccache.
export CCACHE_DEPEND ?= 1
# Most of the build is ptxas on the two decode kernels (one thread each). It runs ~20% faster when glibc's malloc asks
# for transparent huge pages, which this tunable does (glibc 2.35+; nothing changes where THP is off). Same machine code.
export GLIBC_TUNABLES ?= glibc.malloc.hugetlb=1
# g++ writes llama.cpp's header paths (asserts' __FILE__) as llama.cpp/..., not the tree's absolute path under the
# builder's home; the engine's links give nvcc llama.cpp's folder through -Xlinker, since nvlink records its own -L
# list in the binary
LLAMA_MAP = -ffile-prefix-map=$(abspath $(LLAMA))=llama.cpp

all: qwen38_mk libqwen38mk.so tools/vocab_freq tools/llama_ref $(if $(wildcard $(LLAMA)/build/bin/libmtmd.so),vision)

# CPU vision encoder (no CUDA, no GPU memory) for server/mk_server.py --mmproj: vision/mk_vision.cpp (C API, image
# decoding, libmtmd backend) + on x86-64 vision/vit_cpu.cpp (the AVX2 / FMA backend, compiled for x86-64-v3 in its
# own object so that the library still loads on older CPUs, which then use libmtmd; -mtune=znver3 only schedules its
# instructions for Zen 3, any x86-64-v3 CPU runs them; -ffp-contract=off keeps the preprocessing's arithmetic exactly
# llama.cpp's). Built when llama.cpp's build has libmtmd (LLAMA_BUILD_TOOLS, its default); `make vision` builds it
# explicitly.
vision: libqwen38vision.so tools/mkv_cli tools/vision_ref
VISION_INC = -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd -I$(LLAMA)/vendor $(LLAMA_MAP)
VISION_LIBS = -L$(LLAMA)/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$(abspath $(LLAMA)/build/bin)
ifeq ($(shell uname -m),x86_64)
VIT_OBJ = vision/vit_cpu.o
VIT_DEF =
else
VIT_OBJ =
VIT_DEF = -DMKV_NO_VIT
endif

vision/vit_cpu.o: vision/vit_cpu.cpp vision/vit_cpu.h
	g++ -O3 -std=c++17 -fPIC -march=x86-64-v3 -mtune=znver3 -ffp-contract=off -pthread $(VISION_INC) -c $< -o $@

libqwen38vision.so: vision/mk_vision.cpp vision/mk_vision.h vision/decode_limits.h $(VIT_OBJ)
	g++ -O2 -std=c++17 -shared -fPIC -pthread $(VIT_DEF) $(VISION_INC) vision/mk_vision.cpp $(VIT_OBJ) $(VISION_LIBS) -o $@

tools/mkv_cli: vision/mkv_cli.cpp vision/mk_vision.h libqwen38vision.so
	g++ -O2 -std=c++17 -Ivision $< -L. -lqwen38vision -Wl,-rpath,'$$ORIGIN/..' $(VISION_LIBS) -o $@

# test: the vision library's C API on the CPU (vision/mkv_test.cpp: sizes refused before a decode, frames, rows the same
# at any thread count), with a tiny tower it writes itself, no model files; `tools/mkv_test [scratch dir]`, exit 0 when
# every check passed (scripts/gate.sh's benches leg runs it when the vision library is built)
tools/mkv_test: vision/mkv_test.cpp vision/mk_vision.h libqwen38vision.so
	g++ -O2 -std=c++17 -Ivision -I$(LLAMA)/ggml/include $< -L. -lqwen38vision -Wl,-rpath,'$$ORIGIN/..' -L$(LLAMA)/build/bin \
		-lggml-base -Wl,-rpath,$(abspath $(LLAMA)/build/bin) -o $@

# test: vit_cpu against libmtmd (pixels, rows, time) on images; uses libmtmd's internal headers (its model loader,
# encoder and preprocessor: mtmd-model.h, mtmd-subcontext.h, mtmd-image.h; not shipped)
tools/vit_check: vision/vit_check.cpp vision/vit_cpu.o
	g++ -O2 -std=c++17 -pthread $(VISION_INC) -Ivision $< vision/vit_cpu.o $(VISION_LIBS) -o $@

# llama.cpp's next-token distributions for an image prompt + the image rows it fed (qwen38_mk --kld ... --kld-images)
tools/vision_ref: tools/vision_ref.cpp logit_stats.h
	g++ -O2 -std=c++17 -pthread $(VISION_INC) $< $(VISION_LIBS) -o $@

# the engine's compile flags and nvcc's version, rewritten only when they change: another MKFLAGS, ARCH or toolkit
# rebuilds the engine's objects
build/nvflags: FORCE
	@mkdir -p build
	@v=$$($(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\),.*/\1 \2/p'); set -- $$v; \
		[ $$# != 2 ] || [ $$1 -gt 13 ] || { [ $$1 = 13 ] && [ $$2 -ge 2 ]; } || \
		echo "warning: $(NVCC) is CUDA $$1.$$2; the engine is built and tested with CUDA 13.2 (docs/BUILDING.md)" >&2
	@{ echo '$(NVCC) $(NVFLAGS)$(if $(MK_RDC), $(MK_RDC))'; $(NVCC) --version 2>/dev/null | tail -n1; } > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv $@.tmp $@

# the device code and its launchers; ptxas register / spill report for every phase function goes to ptxas.log
GPU_HDR = mk_shared.cuh mk_launch.h qwen38_mk.h gguf.h wv.cuh sketch.cuh kvrow.cuh attn_row.cuh mtp_attn.cuh
qwen38_mk.o: qwen38_mk.cu $(GPU_HDR) prefill.cuh prefill_gemm.cuh prefill_attn.cuh prefill_row.cuh wv_dev.cuh build/nvflags
	$(NVCC) $(NVFLAGS) $(MK_RDC) -I$(LLAMA)/ggml/include -MD -MF $@.d -c qwen38_mk.cu -o $@ 2> ptxas.log || (cat ptxas.log; false)
# the second device module: the decode kernel of the parallel slots (its report: ptxas_slots.log). A developer build has none
MK_OBJ = qwen38_mk.o $(if $(filter 1 bits,$(DEV)),,qwen38_slots.o)
qwen38_slots.o: qwen38_slots.cu qwen38_mk.cu $(GPU_HDR) build/nvflags
	$(NVCC) $(NVFLAGS) $(MK_RDC) -I$(LLAMA)/ggml/include -MD -MF $@.d -c qwen38_slots.cu -o $@ 2> ptxas_slots.log || (cat ptxas_slots.log; false)
# relocatable device code (MK_RDC) is device-linked per module: the constants of both do not fit into one module's bank
MK_DLINK = $(if $(MK_RDC),$(MK_OBJ:.o=_dl.o))
%_dl.o: %.o
	$(NVCC) $(LINKARCH) -Xcompiler=-fPIC -dlink $< -o $@

# the host side (no device code but sketch.cu's small load-time kernels: a change here rebuilds no device module); the same
# flags, so the shared definitions agree
HOST_SRC = engine.cu ck_pool.cu loader.cu prefill_host.cu state_files.cu host_store.cu lanes.cu sketch.cu
HOST_HDR = sketch.h engine_impl.h env_num.h mk_shared.cuh mk_launch.h qwen38_mk.h gguf.h load_checks.h loader.cuh wv_host.cuh host_pin.h \
           byte_ranges.h copy_index.h watchdog.h card_mem.h
HOST_OBJ = $(HOST_SRC:.cu=.o)
$(HOST_OBJ): %.o: %.cu $(HOST_HDR) build/nvflags
	$(NVCC) $(NVFLAGS) -I$(LLAMA)/ggml/include -MD -MF $@.d -c $< -o $@

qwen38_mk: $(MK_OBJ) $(MK_DLINK) $(HOST_OBJ) main.cu env_num.h logit_stats.h
	$(NVCC) -O3 -std=c++17 $(LINKARCH) -I$(LLAMA)/include -I$(LLAMA)/ggml/include main.cu $(MK_OBJ) $(if $(MK_RDC),-nodlink $(MK_DLINK)) $(HOST_OBJ) \
		-Xlinker -L$(LLAMA)/build/bin -lllama -lggml-base -Xlinker -rpath -Xlinker $(abspath $(LLAMA)/build/bin) -o $@

# the build's commit and engine flags (capi.cpp mk_build_info, the server's /props); rewritten only when they change
build/mk_build_info.h: FORCE
	@mkdir -p build
	@printf '#define MK_BUILD_COMMIT "%s"\n#define MK_BUILD_FLAGS "%s"\n' \
		"$$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)$$(git rev-parse -q --verify HEAD > /dev/null 2>&1 && ! git diff --quiet HEAD -- 2>/dev/null && echo -dirty)" \
		"$(strip $(MKFLAGS))" > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv $@.tmp $@

# libqwen38mk.so exports the C API's mk_* functions and nothing else (libqwen38mk.map, a linker version script)
libqwen38mk.so: libqwen38mk.map
# engine + tokenizer as a shared library with a C API (capi.cpp), used by server/mk_server.py
libqwen38mk.so: $(MK_OBJ) $(MK_DLINK) $(HOST_OBJ) capi.cpp env_num.h watchdog.h qwen38_mk.h qwen38_mk_c.h host_pin.h card_mem.h build/mk_build_info.h
	$(NVCC) -O3 -std=c++17 $(LINKARCH) -shared -Xcompiler -fPIC -Ibuild -I$(LLAMA)/include -I$(LLAMA)/ggml/include capi.cpp $(MK_OBJ) $(if $(MK_RDC),-nodlink $(MK_DLINK)) $(HOST_OBJ) \
		-Xlinker -L$(LLAMA)/build/bin -lllama -lggml-base -Xlinker -rpath -Xlinker $(abspath $(LLAMA)/build/bin) \
		-Xlinker --version-script=libqwen38mk.map -o $@

# the developer builds (DEV above): the engine and its library, in place of the tree's
dev:
	$(MAKE) DEV=1 qwen38_mk libqwen38mk.so
dev-bits:
	$(MAKE) DEV=bits qwen38_mk libqwen38mk.so

tools/vocab_freq: tools/vocab_freq.cpp
	g++ -O2 -std=c++17 $(LLAMA_MAP) -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< -L$(LLAMA)/build/bin -lllama \
		-Wl,-rpath,$(abspath $(LLAMA)/build/bin) -o $@

# llama.cpp's next-token distributions for the accuracy check (see "Correctness" in README.md)
tools/llama_ref: tools/llama_ref.cpp logit_stats.h
	g++ -O2 -std=c++17 -pthread $(LLAMA_MAP) -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< -L$(LLAMA)/build/bin -lllama \
		-Wl,-rpath,$(abspath $(LLAMA)/build/bin) -o $@

# test: the GGUF parser (gguf.h) on malformed files under AddressSanitizer / UBSan, CPU only: tests/gguf_fuzz
tests/gguf_fuzz: tests/gguf_fuzz.cpp gguf.h load_checks.h
	g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=undefined $< -o $@

# README's exact-output claims on this build (scripts/exactness.py; the GPU to itself): make exactness MK_MODEL=<gguf>
exactness: qwen38_mk libqwen38mk.so
	python3 scripts/exactness.py $(if $(MK_MODEL),-m $(MK_MODEL)) $(EXACTNESS_ARGS)

# The benches' GPU self-checks without a model (the GPU to itself). wvgemm_bench check, built with the engine's weight
# layout: its own tensor-core verify kernel (a counterpart of wv.cuh, not the engine's code) on bytes that must equal the
# engine's load-time re-layout (wv_host.cuh, the file itself), bit-identical at every T <= 8 (each must launch), the
# engine's dp4a GEMVs bit-identical at every T that launches (1..8), both within error bounds of fp64; wv_ref.cuh, its
# copy of the engine's dp4a code, is regenerated from mk_shared.cuh + qwen38_mk.cu every time and rewritten only when it
# changes. kvattn_tinv tinv: the engine's decode attention kernels (cut out of qwen38_mk.cu by bench/kvattn_gen.py every
# time, rewritten only when they change) T-invariant: each row of a T-row launch (T 2..8) equal to a 1-row launch's, on
# q8_0, D, F and K8 / V5 with the window.
bench/wv_ref.cuh: FORCE
	@python3 bench/wv_extract.py qwen38_mk.cu $@.tmp > /dev/null
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv $@.tmp $@

bench/wvgemm_bench: bench/wvgemm_bench.cu bench/wv_ref.cuh wv_host.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-dlcm=cg -lineinfo -DWV_TILEMAJ=2 -DWV_PF=0 -DWV_Q6FM=4 -DWV_Q6HP=1 $< -o $@

# kvattn_bench with both of its cuts the working tree's (its A/B use is by hand: the top of the file)
build/kvattn/kvattn_new.inc: FORCE
	@mkdir -p build/kvattn
	@python3 bench/kvattn_gen.py . WORK $@.tmp > /dev/null
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv $@.tmp $@

build/kvattn/kvattn_old.inc: build/kvattn/kvattn_new.inc
	@cp $< $@

bench/kvattn_tinv: bench/kvattn_bench.cu build/kvattn/kvattn_new.inc build/kvattn/kvattn_old.inc mk_shared.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-dlcm=cg -I. -Ibench/stub -Ibuild/kvattn $< -o $@

# mtp_attn_bench check: the draft head's one-row attention (mtp_attn.cuh) against the decode attention above, bit for bit, and
# its list of tiles against a host sort
bench/mtp_attn_bench: bench/mtp_attn_bench.cu mtp_attn.cuh kvrow.cuh attn_row.cuh build/kvattn/kvattn_new.inc mk_shared.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-dlcm=cg -DMK_KV_OLD=1 -I. -Ibench/stub -Ibuild/kvattn $< -o $@

# mmq_bench check: the prefill GEMM kernels (prefill_gemm.cuh) against a scalar reference on the engine's layouts
bench/mmq_bench: bench/mmq_bench.cu prefill_gemm.cuh mk_shared.cuh mk_launch.h wv_host.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xptxas=-dlcm=cg -Ibench/stub $(MMQFLAGS) $< -o $@

# attn_bench: pk_attn9 (prefill_attn.cuh, the engine's own kernel) on random data in the engine's KV layouts, past the q8
# window, against a host fp64 attention within a bound from its fp16 / int8 arithmetic, every element written, as the engine
# runs it for q8 / D / F bit for bit against its run-time-format instances, MK_EXACT's form bit for bit split or not (the
# split items' partials in one buffer or two) and whole or in pieces; pk_attn2 (MK_ATTN_S8=0 on q8 / F, the fp16 cache's
# prefill attention: f16) against the same reference; its copies of the engine's helpers must be the engine's text
# (bench/attn_copies.py)
bench/attn_bench: bench/attn_bench.cu prefill_attn.cuh prefill_row.cuh kvrow.cuh mk_shared.cuh qwen38_mk.cu prefill_gemm.cuh prefill_host.cu bench/attn_copies.py
	@python3 bench/attn_copies.py
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xptxas=-dlcm=cg -Ibench/stub $< -o $@

# kvrow_bench check: the row format's decode attention (attn_row.cuh) on rows its writer stored, against fp64 and against one-row
# launches (KVB_NOOLD: without the other formats' kernels, which only `time` runs)
bench/kvrow_bench: bench/kvrow_bench.cu build/kvattn/kvattn_new.inc kvrow.cuh attn_row.cuh mk_shared.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-dlcm=cg -DKVB_NOOLD -I. -Ibench/stub -Ibuild/kvattn $< -o $@

check: bench/wvgemm_bench bench/kvattn_tinv bench/kvrow_bench bench/mtp_attn_bench bench/mmq_bench bench/attn_bench
	bench/wvgemm_bench check
	bench/mmq_bench check
	bench/kvattn_tinv tinv
	bench/kvrow_bench check
	bench/mtp_attn_bench check
	for f in F D q8 Vl any45 RF RD R8; do bench/attn_bench $$f 16384 0 1024:0 17:2040 777:2047 1024:2600 1024:6000 || exit 1; done
	EXA=1 bench/attn_bench F 16384 0 1024:6000
	EXA=2 bench/attn_bench D 16384 0 1024:6000
	EXA=3 bench/attn_bench F 16384 0 1024:6000
	EXA=3 bench/attn_bench F 65536 0 1024:40000
	EXA=1 bench/attn_bench RF 16384 0 1024:6000
	EXA=2 bench/attn_bench RD 16384 0 1024:6000
	EXA=3 bench/attn_bench RF 65536 0 1024:40000
	for f in f16 q8 F; do A2=1 bench/attn_bench $$f 16384 0 1024:0 17:2040 777:2047 1024:2600 1024:6000 || exit 1; done

# every GPU check of a build in one run (scripts/gate.sh; the GPU to itself, ~85 min on an RTX 3090):
#   make gate MK_MODEL=<gguf> GATE_ARGS="--record DIR"   (a reference)   or   GATE_ARGS="--ref DIR"
# (a release build: make gate RELEASE=1 ..., else its prerequisites are rebuilt as a default build)
gate: qwen38_mk libqwen38mk.so
	scripts/gate.sh $(if $(MK_MODEL),-m $(MK_MODEL)) $(GATE_ARGS)

clean:
	rm -f qwen38_mk libqwen38mk.so qwen38_mk.o qwen38_slots.o qwen38_mk_dl.o qwen38_slots_dl.o $(HOST_OBJ) qwen38_mk.o.d qwen38_slots.o.d $(HOST_OBJ:=.d) ptxas.log ptxas_slots.log tools/vocab_freq tools/llama_ref libqwen38vision.so tools/mkv_cli tools/vision_ref tools/vit_check tools/mkv_test vision/vit_cpu.o tests/gguf_fuzz \
		bench/wvgemm_bench bench/mmq_bench bench/attn_bench bench/kvattn_tinv bench/kvrow_bench bench/mtp_attn_bench bench/wv_ref.cuh.tmp build/nvflags build/mk_build_info.h
	rm -rf build/kvattn

.PHONY: all dev dev-bits vision clean exactness check gate FORCE
# a recipe that fails after writing to its target leaves no half-made file that the next make would take as built
.DELETE_ON_ERROR:
