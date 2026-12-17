// src/ds4/ds4_strict_resident.hpp - MAYA_DS4_STRICT_RESIDENT=1: strict expert residency for a DS4 GGUF.
//
// The CPU lane's experts all copied into RAM at the load and their chunks CUDA-pinned, so nothing a routed expert
// needs is read from the SSD at run time.  It builds on DS4_REQUIRE_ALL_RAM=1 (ds4_model.cu's strict_ram: every CPU
// expert copied, no disk fallback) and requires --mmap-experts off, fixed or adaptive placement, no RAM store (--ssd-cache /
// DS4_STORE_GB), no copy swap (MAYA_DS4_COPY_SWAP / DS4_COPY_SWAP), no RAM tier (MAYA_DS4_RAM_TIER - it leaves the
// rest of the CPU lane on the SSD) and pinning on (DS4_COPY_PIN not 0).  After the load's pinning (cp_pin, in the
// cp_pin_last order or not) the state is verified: every CPU-lane expert has its local copy and every chunk holding
// those copies is pinned.  An all-VRAM run needs no host copies. The caller rejects helper GPU ownership.
//
// The rules below are the pure decisions - ds4_model.cu reads the environment and the options, fills the counts and
// the chunk states in, and reports what they return - so tests/ds4_strict_resident_test.cpp runs them without a
// GPU or a model.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <string>
#include <vector>

namespace maya::ds4 {

/// Whether MAYA_DS4_STRICT_RESIDENT is on: set, non-empty and non-zero.
inline bool strict_resident_on(const char* v) {
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

// A stage-local placement record: one row per layer in ascending order. The column is the expert ID.
// Require the full range and reject trailing records, including a plan from a stage with a different cut.
inline bool read_placement(std::istream& in, int lo, int hi, int experts, std::vector<std::string>& masks,
                           bool cold = false) {
    if (lo < 0 || hi <= lo || experts <= 0) return false;
    std::vector<std::string> parsed((size_t) hi);
    for (int il = lo; il < hi; ++il) {
        std::string row;
        const std::string prefix = std::to_string(il) + " ";
        if (!std::getline(in, row) || row.size() != prefix.size() + (size_t) experts ||
            row.compare(0, prefix.size(), prefix) != 0 || row.find_first_not_of(cold ? "RS" : "GR", prefix.size()) != std::string::npos)
            return false;
        parsed[(size_t) il] = row.substr(prefix.size());
    }
    if (in.peek() != std::istream::traits_type::eof() || in.bad()) return false;
    masks.swap(parsed);
    return true;
}

// Explicit file ownership is a separate policy. Never quietly extend a strict run.
inline bool cold_stage_ok(int stage, bool strict, bool adapt, bool replay) {
    return stage == 3 && !strict && adapt && !replay;
}

struct ColdBudget {
    uint64_t limit = uint64_t{4} << 30;   // fixed allowlists never override this
    uint64_t bytes = 0;
    size_t count = 0;
    bool add(uint64_t n, bool occupied) {
        if (occupied || !n || bytes > limit || n > limit - bytes) return false;
        bytes += n;
        ++count;
        return true;
    }
};

/// The start-up settings strict residency requires (ds4_model.cu fills them from the environment and the options).
struct StrictResidentConfig {
    bool gguf = false;            ///< a GGUF pack (the only kind the option covers)
    bool require_all_ram = false; ///< DS4_REQUIRE_ALL_RAM=1
    int mmap_experts = -1;        ///< 0: --mmap-experts off
    bool expert_cache = true;     ///< false: --no-expert-cache
    bool ssd_store = false;       ///< the RAM store is on (--ssd-cache or DS4_STORE_GB)
    bool copy_swap = false;       ///< the copy swap is on (MAYA_DS4_COPY_SWAP / DS4_COPY_SWAP)
    bool ram_tier = false;        ///< the RAM tier is on (MAYA_DS4_RAM_TIER): the rest of the lane stays on the SSD
    bool adapt = false;           ///< opt-in local cache with pinned, reversible exchanges
    bool copy_pin_off = false;    ///< DS4_COPY_PIN=0: the copies are not pinned
};

/// Whether the settings meet every requirement; `why` names the first one they do not when they do not.
inline bool strict_resident_config_ok(const StrictResidentConfig& c, std::string& why) {
    if (!c.gguf) {
        why = "GGUF packs only";
        return false;
    }
    if (!c.require_all_ram) {
        why = "requires DS4_REQUIRE_ALL_RAM=1";
        return false;
    }
    if (c.mmap_experts != 0) {
        why = "requires --mmap-experts off";
        return false;
    }
    if (c.expert_cache != c.adapt) {
        why = c.adapt ? "strict adaptation requires the expert cache" : "requires --no-expert-cache (or explicit strict adaptation)";
        return false;
    }
    if (c.ssd_store) {
        why = "requires the RAM store off (--ssd-cache off and no DS4_STORE_GB)";
        return false;
    }
    if (c.copy_swap) {
        why = "requires the copy swap off (MAYA_DS4_COPY_SWAP / DS4_COPY_SWAP unset or 0)";
        return false;
    }
    if (c.ram_tier) {
        why = "requires the RAM tier off (MAYA_DS4_RAM_TIER unset or 0)";
        return false;
    }
    if (c.copy_pin_off) {
        why = "requires the copies pinned (DS4_COPY_PIN=0 disables pinning)";
        return false;
    }
    return true;
}

// apply_slots reserves one slot for a partial layer with at least two slots. A
// full arena has no spare, so n-1 active experts cannot be replayed adaptively.
inline int resident_plan_slots(int active, int experts, bool adapt) {
    if (active < 0 || active > experts) return -1;
    if (!adapt || active == 0 || active == experts) return active;
    return active + 1 < experts ? active + 1 : -1;
}

// Only the two exclusive spares may be written before the next table update. The
// active GPU and RAM slots remain readable while the cache worker runs.
inline bool resident_exchange_ok(int in_gpu, int in_ram, int out_gpu, int out_ram,
                                 int spare_gpu, int spare_ram, int gpu_slots, size_t ram_slots) {
    return in_gpu == -1 && out_ram == -1 && in_ram >= 0 && (size_t) in_ram < ram_slots &&
           out_gpu >= 0 && out_gpu < gpu_slots && spare_gpu >= 0 && spare_gpu < gpu_slots &&
           spare_ram >= 0 && (size_t) spare_ram < ram_slots && in_ram != spare_ram && out_gpu != spare_gpu;
}

// Queue both directions, then fence even a partially submitted operation. Publishing
// only one side of a swap would turn its evicted expert into a file-backed one.
template<class Upload, class Download, class Fence>
bool resident_exchange(Upload up, Download down, Fence fence) {
    bool ok = true;
    for (int r = 0; r < 3 && ok; ++r) ok = up(r);
    for (int r = 0; r < 3 && ok; ++r) ok = down(r);
    return fence() && ok;
}

/// The loaded state: how many of the CPU lane's experts there are and how many of them have their local copy
/// (their bytes summed), and per chunk of the copies' arena whether it holds a copy and whether it is pinned
/// for CUDA.
struct StrictResidentTiers {
    size_t cpu = 0;           ///< local experts outside VRAM
    double cpu_bytes = 0;
    size_t copied = 0;        ///< of them the ones with a local RAM copy
    double copied_bytes = 0;
};

struct StrictResidentChunks {
    std::vector<char> holds;      ///< chunk -> it holds at least one copy
    std::vector<char> pinned;     ///< chunk -> pinned for CUDA (the engine's zc_chunk)
    std::vector<size_t> bytes;    ///< chunk -> its bytes (ram_chunk_bytes)
};

struct StrictResidentResult {
    bool ok = false;
    bool need_pin = false;  ///< false: no CPU-lane expert at all - the pinning is not required
    std::string why;        ///< what failed (empty when ok)
    size_t n_chunks = 0;    ///< the chunks holding copies
    size_t n_pinned = 0;    ///< of them the pinned ones
    double chunk_gb = 0;    ///< the copies' chunks' bytes in GB
    double pinned_gb = 0;   ///< the pinned ones' bytes in GB
};

/// The post-load check: no CPU-lane expert without its local copy, and every chunk holding those copies pinned.
/// No CPU-lane expert at all: nothing to pin, ok without the pinning.
inline StrictResidentResult strict_resident_check(const StrictResidentTiers& t, const StrictResidentChunks& ch) {
    StrictResidentResult r;
    if (t.copied < t.cpu) {
        char gb[128];
        std::snprintf(gb, sizeof gb, "%.1f", (t.cpu_bytes - t.copied_bytes) / 1e9);
        r.why = std::to_string(t.cpu - t.copied) + " of " + std::to_string(t.cpu) + " CPU-lane experts (" + gb +
                " GB) have no local copy";
        return r;
    }
    if (t.cpu == 0) {
        r.ok = true;   // (no local CPU experts: the pinning is not required)
        return r;
    }
    r.need_pin = true;
    const size_t nc = ch.holds.size();
    for (size_t c = 0; c < nc; ++c) {
        if (!ch.holds[c]) continue;
        ++r.n_chunks;
        const double b = c < ch.bytes.size() ? (double) ch.bytes[c] : 0.0;
        r.chunk_gb += b / 1e9;
        if (c < ch.pinned.size() && ch.pinned[c]) {
            ++r.n_pinned;
            r.pinned_gb += b / 1e9;
        }
    }
    if (r.n_chunks == 0) {
        r.why = "no chunk of the copies' arena holds a CPU-lane expert copy";
        return r;
    }
    if (r.n_pinned < r.n_chunks) {
        char a[64], b[64];
        std::snprintf(a, sizeof a, "%.1f", r.pinned_gb);
        std::snprintf(b, sizeof b, "%.1f", r.chunk_gb);
        r.why = "incomplete CUDA pinning: " + std::to_string(r.n_chunks - r.n_pinned) + " of " +
                std::to_string(r.n_chunks) + " chunks holding the CPU lane's copies are not pinned (" + a + " of " +
                b + " GB pinned): a pin failed, DS4_COPY_PIN=0 disabled it, or this run never pins them";
        return r;
    }
    r.ok = true;
    return r;
}

}  // namespace maya::ds4