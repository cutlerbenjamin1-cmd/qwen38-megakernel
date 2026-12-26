// The second device module (namespace mks of mk_launch.h): mk_cycle for launches of one sequence, qwen38_mk.cu without the
// parallel slots' passes, the bench launches and the prefill kernels, its buffers at constant addresses instead of behind the
// view index. The engine launches it for every sequence that decodes alone (engine_impl.h: solo) and qwen38_mk.cu's kernel
// for the rest; both give the same bits.
#define MK_SOLO_TU 1
#include "qwen38_mk.cu"
