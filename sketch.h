// The 1-bit sketches of output.weight, host side (sketch.cu; the layouts in mk_shared.cuh, the kernels that read them in sketch.cuh).
#pragma once

#include "mk_shared.cuh"

namespace mk {
// what the host computes for the tables, from the GGUF's rows alone: the load does it beside the uploads
struct SketchHost {
    std::vector<uint8_t> sd_tab;  // the draft head's: ModelW::sd_rot's bytes
    std::vector<double> rot;      // the main head's: the SK_NB rotations, R[input][output],
    std::vector<uint16_t> sk_tab; // ModelW::sk_rot's words,
    std::vector<float> sk_ur;     // and its directions turned
};
// rows, type: output.weight in the GGUF; ids: the draft vocabulary (empty: no draft head's table); all: the main head's too
SketchHost sk_host(const uint8_t * rows, int type, const std::vector<int> & ids, bool all);
// head: a Mat in device memory. The main head's sketch of every row: rot (SK_ROTN fp16 words) and out (SK_NT x SK_TILE bytes) in device
// memory. Returns the largest factor g of the table and the largest norm of a row, both a little rounded up
struct SkMax { float g, w; };
SkMax sk_build(const void * head, const SketchHost & h, void * rot, uint8_t * out);
// the draft head's sketch of rows ids[..]: tab (SD_TAB bytes), out ((ids.size() + 15) / 16 x SD_TILE bytes) in device memory
void sd_build(const void * head, const SketchHost & h, const std::vector<int> & ids, uint8_t * tab, uint8_t * out);
} // namespace mk
