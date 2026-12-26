// The 1-bit sketch of output.weight, host side (sketch.cu; the layout in mk_shared.cuh, the kernels that read it in sketch.cuh).
#pragma once

#include "mk_shared.cuh"

namespace mk {
// the SK_NB random rotations, 256 x 256 each, R[input][output] (the same numbers on every system; ~0.1 s)
std::vector<double> sk_rotations();
// the head's mean row (over every 16th row), in the activation buffers' order; head: a Mat in device memory
std::vector<float> sk_mean(const void * head);
// the SK_J directions taken out of every row (sketch_dirs.h), orthonormal, natural order
std::vector<float> sk_dirs();
// ModelW::sk_rot's bytes (SK_ROTN fp16 words) and the turned directions for sk_build. dirs: sk_dirs(), or null (none)
void sk_tables(const std::vector<double> & rot, const float * mean, const float * dirs, std::vector<uint16_t> & tab, std::vector<float> & ur);
// the tiles of rows ids[0 .. n) (null: rows 0 .. n - 1; ~id: a row the main head skips, its id is in the table already) of the head into out ((n + 15) / 16 x SK_TILE bytes); ids, rot (sk_tables'
// table) and out in device memory, r = sk_rotations(). Returns the largest factor g of the table, a little rounded up
float sk_build(const void * head, const int * ids, int n, const void * rot, const std::vector<double> & r, const std::vector<float> & ur, uint8_t * out);
} // namespace mk
