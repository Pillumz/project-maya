// Text-only three-stage pilot: one immutable start per live chain. No disk slots.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

struct ChainPrefix {
    enum class Use { none, keep, take };
    // Leave 16 MiB of the 384 MiB ceiling for IDs (<= 1 MiB per vector),
    // wire buffers and temporary token history during a restore. No second
    // snapshot is staged: a different start never evicts the first one.
    static constexpr size_t max_bytes = size_t{368} << 20;
    static constexpr int64_t max_tokens = 1 << 18;
    static bool valid(int64_t n) { return n >= 1024 && n <= max_tokens; }

    std::vector<int32_t> ids;
    std::vector<uint8_t> state;

    Use plan(const std::vector<int>& prompt, int64_t shared, bool cold) const {
        if (cold || !valid(shared) || (size_t) shared >= prompt.size()) return Use::none;
        if (ids.empty()) return Use::keep;
        return ids.size() == (size_t) shared && std::equal(ids.begin(), ids.end(), prompt.begin())
                   ? Use::take : Use::none;
    }
};

}  // namespace maya::ds4
