// CPU-only, little-endian like the pool. Frame headers need not be word aligned.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace maya::ds4::part {

inline uint16_t prefill_bf16(uint32_t bits) {
    // Round finite values to nearest, ties to even. Keep infinities and quiet NaNs
    // (including signaling NaNs with the entire payload in the discarded bits).
    if ((bits & 0x7fffffffU) > 0x7f800000U) return (uint16_t) ((bits >> 16) | 0x40U);
    return (uint16_t) ((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// Only h, in place, after D2H has completed. The round control sends the same
// values widened to FP32, so both runs give the next layer identical inputs.
inline size_t pack_prefill_h(uint8_t* h, size_t count, bool compress) {
    size_t nonfinite = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, h + 4*i, 4);
        const uint16_t b = prefill_bf16(bits);
        nonfinite += (b & 0x7f80U) == 0x7f80U;
        if (compress) std::memcpy(h + 2*i, &b, 2);
        else {
            bits = (uint32_t) b << 16;
            std::memcpy(h + 4*i, &bits, 4);
        }
    }
    return nonfinite;
}

inline void unpack_prefill_h(uint8_t* dst, const uint8_t* src, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint16_t b;
        std::memcpy(&b, src + 2*i, 2);
        const uint32_t bits = (uint32_t) b << 16;
        std::memcpy(dst + 4*i, &bits, 4);
    }
}

}  // namespace maya::ds4::part
