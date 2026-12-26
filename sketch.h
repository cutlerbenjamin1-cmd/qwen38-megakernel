// The 1-bit sketches of output.weight, host side (sketch.cu; the layouts in mk_shared.cuh, the kernels that read them in sketch.cuh).
#pragma once

#include "mk_shared.cuh"

namespace mk {
// the head's mean row (over every 16th row), in the activation buffers' order; head: a Mat in device memory
std::vector<float> sk_mean(const void * head);
// the main head's sketch of every row into device memory: rot (SK_ROTN fp16 words), out (SK_NT x SK_TILE bytes). Returns the largest
// factor g of the table, a little rounded up
float sk_build(const void * head, const float * mean, void * rot, uint8_t * out);
// the draft head's sketch of rows ids[..] into device memory: tab (SD_TAB bytes), out ((ids.size() + 15) / 16 x SD_TILE bytes)
void sd_build(const void * head, const std::vector<int> & ids, const float * mean, uint8_t * tab, uint8_t * out);
} // namespace mk
