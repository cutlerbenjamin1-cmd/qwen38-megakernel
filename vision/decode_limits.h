// The image decoder's limits on work and memory (mk_vision.cpp, both backends): stb_image 2.30 bounds neither by the
// header's size it reports. Checked before or while an image decodes, so that a file of a few KB cannot hold the vision
// encoder (and the engine's lock, which the server's decodes run under) for minutes or allocate gigabytes:
// - JPEG: each scan is a pass over every block of the image, also a scan without coded data (stb_image decodes the rest
//   of a scan whose data ended as zeros). At 100 megapixels a ~10-byte scan costs ~25-150 ms, or up to 3.7 s when it
//   codes coefficients anew. jpeg_scans counts them and finds coefficients coded anew twice, which no valid file does.
// - GIF: each LZW code costs the length of its string, also once the frame is full (stb_image walks every string
//   back to its first pixel and only then drops pixels outside the frame), so ~2,000 string steps a byte are possible
//   (a 1 MB 16 x 16 GIF: 5 s). gif_lzw_steps counts them for the first frame, the only one stb_image decodes here.
// - memory: a PNG's zlib buffer doubles for as long as the stream produces data, past what the header implies (a
//   400 KB 64 x 64 PNG inflates to 400 MB). stb_image allocates through alloc / grow / release (STBI_MALLOC /
//   STBI_REALLOC / STBI_FREE), which hold a decode to the Budget in scope, budget_bytes of its header's size.
// Each limit sits far above what any valid file needs (the constants' comments), so no valid image is refused.
// Depends on the C++ standard library only (tests/test_mk_vision_limits.py builds it alone).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace decode_limits {

// a JPEG of more scans is refused undecoded. Encoders write 1 (baseline, interleaved) to 4 (one per component) scans,
// or about 10 progressive ones: libjpeg's script writes 10 for colour, 6 for greyscale, 18 for CMYK; mozjpeg and
// jpegli choose among similar scripts. Each scan past them costs a pass over the image
constexpr long long MAX_JPEG_SCANS = 40;

// a GIF whose first frame's LZW codes expand to more string steps than this is refused undecoded: a valid stream
// expands to the frame's pixels, once each, and ends
inline long long gif_steps_limit(long long frame_pixels) { return 2 * frame_pixels + (1LL << 20); }

// An upper bound of the scans stb_image decodes of a JPEG (data starting with 0xFF): the SOS markers up to the first
// EOI, walking the marker segments by their lengths and the bytes between them as entropy-coded data (stuffed FF 00,
// fill bytes and RSTn skipped). stb_image reads the same markers, or stops earlier (a segment it does not know, a bad
// length, junk where it expects a marker), so it never decodes more scans than this counts. Counting stops past most.
// A second picture behind one without EOI is not walked: its SOI ends stb_image's decode too.
// *twice (optional): whether a scan codes a coefficient of a component anew (Ah = 0; every scan of a file that is not
// progressive: all 64) that an earlier scan coded. The format allows it once; later scans may only refine it (Ah > 0)
// *cut (optional): a progressive file without an EOI. stb_image turns its coefficients into pixels at the EOI only and
// reports the decode that ends before it as a success: a flat picture. (A baseline file has the pixels of every block it
// decoded.) stb_image reaches no EOI that this walk does not, so no file that it finishes is one
inline long long jpeg_scans(const unsigned char * p, size_t n, long long most, bool * twice = nullptr, bool * cut = nullptr) {
    uint64_t coded[256] = {}; // by component id, a bit per coefficient
    int frame = 0;            // the first frame header's marker (stb_image's: SOF0, SOF1 or SOF2)
    bool progressive = false, eoi = false;
    if (twice) *twice = false;
    long long scans = 0;
    size_t i = 0;
    while (i < n) {
        if (p[i] != 0xFF) {
            i++;
            continue;
        }
        size_t j = i + 1;
        while (j < n && p[j] == 0xFF) j++; // (fill bytes)
        if (j >= n) break;
        const unsigned char m = p[j];
        i = j + 1;
        eoi = m == 0xD9;
        if (eoi || (m == 0xD8 && scans > 0)) break; // EOI, or a second picture's SOI: stb_image's decode ends here
        if (m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD8)) continue; // stuffed byte, TEM, RSTn, SOI: no length
        if (n - i < 2) break;
        const size_t len = (size_t) p[i] << 8 | p[i + 1];
        if (len < 2) break; // (stb_image refuses such a segment of every kind)
        if (m == 0xDA && ++scans > most) break;
        if (!frame && m >= 0xC0 && m <= 0xC2) frame = m, progressive = m == 0xC2;
        const size_t ns = m == 0xDA && len > 2 && n - i > 2 ? p[i + 2] : 0;
        if (twice && ns && ns <= 4 && len >= 6 + 2 * ns && n - i >= 6 + 2 * ns) {
            const unsigned char * q = p + i + 3 + 2 * ns; // (after the components' ids and tables: Ss, Se, Ah / Al)
            const int ss = progressive ? q[0] & 63 : 0, se = progressive ? q[1] & 63 : 63;
            if ((!progressive || q[2] >> 4 == 0) && ss <= se) {
                const uint64_t bits = (~0ULL >> (63 - (se - ss))) << ss;
                for (size_t k = 0; k < ns; k++) {
                    uint64_t & c = coded[p[i + 3 + 2 * k]];
                    if (c & bits) *twice = true;
                    c |= bits;
                }
            }
        }
        i += len < n - i ? len : n - i; // the segment (SOS: its header; its entropy-coded data follows)
    }
    if (cut) *cut = progressive && !eoi;
    return scans;
}

namespace detail {

// a memory buffer read as stb_image reads one (stbi__get8 / stbi__get16le / stbi__skip): past its end bytes read 0
struct Bytes {
    const unsigned char * p;
    size_t n, i;
    int u8() { return i < n ? p[i++] : 0; }
    int u16() {
        const int lo = u8();
        return lo + (u8() << 8);
    }
    void skip(long long k) {
        if (k > 0) i = i < n && (unsigned long long) k < n - i ? i + (size_t) k : n;
    }
};

// stb_image's LZW decode of a GIF frame (stbi__process_gif_raster) without its pixels: the string steps its codes cost
// (stbi__out_gif_code's recursion), up to the end of the stream, an error that stops stb_image, or past most
inline long long lzw_steps(Bytes & s, long long most) {
    const int lzw_cs = s.u8();
    if (lzw_cs > 12) return 0;
    const int clear = 1 << lzw_cs;
    std::vector<int32_t> len(8192, 0); // each code's string length (stb_image's codes[8192])
    for (int c = 0; c < clear; c++) len[c] = 1;
    int codesize = lzw_cs + 1, codemask = (1 << codesize) - 1, avail = clear + 2, oldcode = -1, valid_bits = 0, block = 0;
    int32_t bits = 0;
    bool first = true;
    long long steps = 0;
    for (;;) {
        if (valid_bits < codesize) {
            if (block == 0) {
                block = s.u8(); // (the next sub-block; 0: the end)
                if (block == 0) return steps;
            }
            --block;
            bits |= (int32_t) s.u8() << valid_bits;
            valid_bits += 8;
            continue;
        }
        const int code = bits & codemask;
        bits >>= codesize;
        valid_bits -= codesize;
        if (code == clear) {
            codesize = lzw_cs + 1;
            codemask = (1 << codesize) - 1;
            avail = clear + 2;
            oldcode = -1;
            first = false;
        } else if (code == clear + 1 || code > avail || first) {
            return steps; // (the end code, or an error)
        } else {
            if (oldcode >= 0) {
                if (avail + 1 > 8192) return steps;
                len[avail++] = len[oldcode] + 1;
            } else if (code == avail) {
                return steps;
            }
            steps += len[code];
            if (steps > most) return steps;
            if ((avail & codemask) == 0 && avail <= 0x0FFF) {
                codesize++;
                codemask = (1 << codesize) - 1;
            }
            oldcode = code;
        }
    }
}

} // namespace detail

// The string steps stb_image's decode of a GIF's first frame costs (stbi__gif_load_next: the header, the global colour
// table, extensions up to the first image descriptor, its local colour table, its LZW data), parsed as stb_image
// parses them; frame_pixels: that frame's width x height (0 when there is none). Counting stops past
// gif_steps_limit(frame_pixels).
inline long long gif_lzw_steps(const unsigned char * p, size_t n, long long * frame_pixels) {
    detail::Bytes s{p, n, 0};
    *frame_pixels = 0;
    if (s.u8() != 'G' || s.u8() != 'I' || s.u8() != 'F' || s.u8() != '8') return 0;
    const int version = s.u8();
    if ((version != '7' && version != '9') || s.u8() != 'a') return 0;
    const long long w = s.u16(), h = s.u16();
    const int flags = s.u8();
    s.u8(); // (background colour, aspect ratio)
    s.u8();
    if (flags & 0x80) s.skip(3LL * (2 << (flags & 7)));
    for (;;) {
        const int tag = s.u8();
        if (tag == 0x21) { // an extension: its sub-blocks (a graphic control extension of another length: that many bytes)
            if (s.u8() == 0xF9) {
                const int len = s.u8();
                s.skip(len == 4 ? 4 : len);
                if (len != 4) continue;
            }
            for (int len; (len = s.u8()) != 0;) s.skip(len);
            continue;
        }
        if (tag != 0x2C) return 0; // (the end of the stream, or a corrupt one: no frame)
        const long long x = s.u16(), y = s.u16(), fw = s.u16(), fh = s.u16();
        if (x + fw > w || y + fh > h) return 0;
        const int lflags = s.u8();
        if (lflags & 0x80) s.skip(3LL * (2 << (lflags & 7)));
        else if (!(flags & 0x80)) return 0;
        *frame_pixels = fw * fh;
        return detail::lzw_steps(s, gif_steps_limit(fw * fh));
    }
}

// The most memory stb_image needs to decode (3 channels) a valid image of this many pixels (its header's) from a file
// of len bytes, with room to spare: ~28 bytes a pixel for the costliest, a 16-bit RGBA interlaced PNG (its zlib buffer
// once doubled past the size the header implies, the image, the largest de-interlacing pass), 32 here; its compressed
// data gathered (under twice the file); 16 MiB for the decoders' own tables and rows.
inline size_t budget_bytes(long long pixels, size_t len) {
    const unsigned long long px = pixels > 0 ? (unsigned long long) pixels : 0, fixed = 16ULL << 20;
    if (px > (SIZE_MAX - fixed) / 64 || len > (SIZE_MAX - fixed) / 4) return SIZE_MAX;
    return (size_t) (32 * px + 2 * (unsigned long long) len + fixed);
}

struct Budget;

namespace detail {

struct alignas(std::max_align_t) Head { // before each block: its size, and the Budget that counts it (its id; 0: none)
    size_t size;
    unsigned long long owner;
};
static_assert(sizeof(Head) % alignof(std::max_align_t) == 0, "the block after it keeps malloc's alignment");

struct State {
    Budget * cur = nullptr;
    unsigned long long ids = 0;
};
inline State & state() {
    thread_local State s;
    return s;
}

} // namespace detail

// While in scope, this thread's allocations through alloc / grow may hold at most `most` bytes in all (the blocks
// allocated in its scope, until they are released); one past that fails (returns NULL; stb_image: out of memory, the
// decode stops) and sets hit. peak: the most they held at a time.
struct Budget {
    explicit Budget(size_t most) : most(most), id(++detail::state().ids), prev(detail::state().cur) { detail::state().cur = this; }
    ~Budget() { detail::state().cur = prev; }
    Budget(const Budget &) = delete;
    Budget & operator=(const Budget &) = delete;
    size_t most, live = 0, peak = 0;
    bool hit = false;
    unsigned long long id;
    Budget * prev;
};

// zeroed: a JPEG scan that ends early is a success to stb_image, and the blocks it never reached are pixels too
inline void * alloc(size_t n) {
    Budget * b = detail::state().cur;
    if (n > SIZE_MAX - sizeof(detail::Head)) return nullptr;
    if (b && n > b->most - b->live) {
        b->hit = true;
        return nullptr;
    }
    auto * h = static_cast<detail::Head *>(calloc(1, sizeof(detail::Head) + n));
    if (!h) return nullptr;
    h->size = n;
    h->owner = b ? b->id : 0;
    if (b && (b->live += n) > b->peak) b->peak = b->live;
    return h + 1;
}

inline void * grow(void * p, size_t n) {
    if (!p) return alloc(n);
    Budget * b = detail::state().cur;
    detail::Head * h = static_cast<detail::Head *>(p) - 1;
    const size_t had = b && h->owner == b->id ? h->size : 0;
    if (n > SIZE_MAX - sizeof(detail::Head)) return nullptr;
    if (b && n > had && n - had > b->most - b->live) {
        b->hit = true;
        return nullptr; // (the block stays as it was, as when realloc fails)
    }
    auto * q = static_cast<detail::Head *>(realloc(h, sizeof(detail::Head) + n));
    if (!q) return nullptr;
    q->size = n;
    q->owner = b ? b->id : 0;
    if (b && (b->live = b->live - had + n) > b->peak) b->peak = b->live;
    return q + 1;
}

inline void release(void * p) {
    if (!p) return;
    detail::Head * h = static_cast<detail::Head *>(p) - 1;
    Budget * b = detail::state().cur;
    if (b && h->owner == b->id) b->live -= h->size;
    free(h);
}

} // namespace decode_limits
