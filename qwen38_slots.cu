// The device module of batched launches (parallel slots): qwen38_mk.cu with the passes of two and more lanes in its mk_cycle,
// and without the other kernels and launchers (namespace mks of mk_launch.h).
#define MK_SLOTS_TU 1
#include "qwen38_mk.cu"
