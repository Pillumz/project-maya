// Stage-local SSD <-> pinned RAM policy for one strict-adaptive DS4 chain stage.
// No CUDA or filesystem dependencies: only the engine's copy worker touches the pack.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4 {

// This limit is for the adaptive policy only. The mask fixes the actual size.
// A larger desktop reserve requires an explicit per-process MiB setting.
inline uint64_t ssd_tier_limit(int stage, const char* mib = nullptr) {
    if (stage < 1 || stage > 3) return 0;
    if (!mib) return stage == 3 ? uint64_t{4} << 30 : uint64_t{2} << 30;
    const uint64_t maximum = stage == 1 ? 10240 : (stage == 2 ? 6144 : 4096);
    uint64_t value = 0;
    for (; *mib; ++mib) {
        if (*mib < '0' || *mib > '9') return 0;
        value = value * 10 + (*mib - '0');
        if (value > maximum) return 0;
    }
    return value << 20;
}

inline bool ssd_tier_allowed(int stage, bool strict, bool adapt, bool fixed, bool replay, bool skips) {
    return ssd_tier_limit(stage) && adapt && !strict && !fixed && !replay && !skips;
}

struct SsdMove {
    int layer = -1, in = -1, out = -1, slot = -1, victim = -1;
    uint32_t seen = 0;   // victim's routing count before the read
    uint64_t epoch = 0;
};

// Only the between-windows owner mutates this reservation or queues GPU moves.
// A queued GPU writer keeps its pending flag through its stream fence. A disk
// writer keeps this separate lease through completion, including failed reads.
class SsdReservation {
    SsdMove active;
    uint64_t serial = 0;
public:
    bool busy() const { return active.layer >= 0; }
    bool owns(int layer) const { return busy() && active.layer == layer; }
    bool reserve(SsdMove& move, bool gpu_pending) {
        if (busy() || gpu_pending || move.layer < 0) return false;
        move.epoch = ++serial;
        active = move;
        return true;
    }
    bool matches(const SsdMove& m) const {
        return owns(m.layer) && m.epoch == active.epoch && m.slot == active.slot &&
               m.in == active.in && m.out == active.out && m.victim == active.victim && m.seen == active.seen;
    }
    void release() { active = {}; }
};

// Copy the three complete matrices into one verified NUMA spare (NH=1). The
// packed-file strides and the padded host offsets need not equal matrix lengths.
template<class Layer, class Size, class Read>
bool ssd_read(const Layer& l, int e, uint8_t* dst, const std::array<size_t, 4>& layout, Size bytes, Read read) {
    if (!dst || e < 0 || e >= l.n_exp) return false;
    for (int r = 0; r < 3; ++r) {
        const size_t n = bytes(r);
        if (!n || layout[r + 1] < layout[r] || layout[r + 1] > layout[3] || n > layout[r + 1] - layout[r])
            return false;
        const uint64_t off = l.mx_off[r] + (uint64_t) e * l.mx_stride[r];
        if (!read(l.mx_file[r], off, n, dst + layout[r])) return false;
    }
    return true;
}

// Validate both before scheduling and immediately before publication. The same
// layer owns the spare and the victim, so all three matrices have identical sizes.
inline bool ssd_move_ok(const SsdMove& m, const std::string& mask, const std::vector<int>& gpu,
                        const std::vector<int>& ram, int spare, size_t slots) {
    return m.layer >= 0 && mask.size() == gpu.size() && mask.size() == ram.size() && (size_t) m.in < mask.size() &&
           (size_t) m.out < mask.size() && mask[m.in] == 'S' && mask[m.out] == 'R' &&
           gpu[m.in] == -1 && gpu[m.out] == -1 && ram[m.in] == -1 && ram[m.out] == m.victim &&
           (size_t) m.victim < slots && (size_t) spare < slots && m.slot == spare && m.victim != spare &&
           std::count(ram.begin(), ram.end(), m.victim) == 1 && std::find(ram.begin(), ram.end(), spare) == ram.end();
}

// A failed/obsolete read may have overwritten the spare. It must never replace
// either live mapping. Only the window owner calls this, after all readers finish.
inline bool ssd_publish(const SsdMove& m, bool complete, uint32_t victim_count, std::string& mask,
                        const std::vector<int>& gpu, std::vector<int>& ram, int& spare, size_t slots) {
    if (!complete || m.seen != victim_count || !ssd_move_ok(m, mask, gpu, ram, spare, slots)) return false;
    mask[m.in] = 'R';
    mask[m.out] = 'S';
    ram[m.in] = spare;
    ram[m.out] = -1;
    spare = m.victim;
    return true;
}

struct SsdChoice {
    SsdMove move;
    float gain = 0;
};

// A separate history for the RAM boundary: chunked prompt counts do not swamp
// later decode hits. Seed the baseline counters with the loaded profile so no
// promotion can be triggered just by a previous session. Reconsider only IDs
// actually picked since the last observation; no predictive SSD traffic.
class SsdHistory {
    std::vector<uint32_t> prev;
    std::vector<float> heat;
    int elapsed = 0;
    float decay = 1;

public:
    void reset(const std::vector<uint32_t>& profile) {
        prev = profile;
        heat.assign(prev.size(), 0);
        elapsed = 0;
    }
    // At most one promotion per stage per eight positions, one per long prefill.
    bool tick(int tokens, bool prompt) {
        elapsed += std::min(tokens, 256);
        if (elapsed < 8) return false;
        decay = prompt ? 0.75f : std::pow(0.90f, (float) elapsed / 256.0f);
        elapsed = 0;
        return true;
    }
    void observe(int il, size_t base, const std::vector<uint32_t>& counts, bool prompt,
                 const std::string& mask, const std::vector<int>& ram, const std::vector<float>& gpu_heat,
                 int spare, SsdChoice& best) {
        int in = -1, out = -1;
        for (size_t j = 0; j < mask.size(); ++j) {
            const size_t k = base + j;
            const uint32_t hits = counts[k] - prev[k];
            prev[k] = counts[k];
            heat[k] = heat[k] * decay + (prompt ? 0.25f * std::min(hits, 4u) : (float) hits);
            if (spare < 0) continue;   // busy layer: still age its counters
            if (mask[j] == 'S') {
                if (hits && heat[k] >= 1.5f && (in < 0 || heat[k] > heat[base + in])) in = (int) j;
            } else if (ram[j] >= 0 && !hits &&
                       (out < 0 || heat[k] < heat[base + out] ||
                        (heat[k] == heat[base + out] && gpu_heat[j] < gpu_heat[out]))) {
                out = (int) j;
            }
        }
        if (in < 0 || out < 0) return;
        const float gain = heat[base + in] - 1.25f * heat[base + out] - 1.0f;
        if (gain > best.gain) {
            best.gain = gain;
            best.move = {il, in, out, spare, ram[out], counts[base + out]};
        }
    }
};

}  // namespace maya::ds4
