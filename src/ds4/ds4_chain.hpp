// Optional three-stage variant of the DS4 pool. One independent TCP link per boundary.
#pragma once

#include "ds4_part_net.hpp"
#include "ds4_prefill_h.hpp"
#include "ds4_chain_prefix.hpp"
#include <chrono>
#include <filesystem>
#include <thread>

namespace maya::ds4::part {

struct Chain {
    int first = 0, second = 0, stage = 0;   // stages 1..3; 0 preserves the original two-peer protocol
    bool lookup = false;
    bool prefix = false;   // v7/v8/v9: one RAM prefix on each stage
    bool dspark = false;   // v6/v9: only the tail holds MTP weights, all three stages verify
    bool draft_prefix() const { return dspark && prefix; }
    bool verifies() const { return lookup || dspark; }
    bool draft_owner() const { return dspark && stage == 3; }
    static constexpr int draft_block = 5;
    bool enabled() const { return stage != 0; }
    int image_token = -1;   // v4/v5: the tower stays on the front, image row tags follow the tokens
    bool vision() const { return enabled() && image_token >= 0; }
    uint32_t version() const {
        if (!enabled()) return 1u;
        if (dspark) return prefix ? 9u : 6u;
        return (prefix ? 7u : vision() ? 4u : 2u) + (lookup ? 1u : 0u);
    }
    // The low byte still describes the base protocol (v2..v9). Neither a legacy
    // peer nor a different experiment may acknowledge a lossy session.
    enum class PrefillH : uint32_t { fp32, bf16, round };
    PrefillH prefill_h = PrefillH::fp32;
    bool lossy() const { return prefill_h != PrefillH::fp32; }
    bool compressed() const { return prefill_h == PrefillH::bf16; }
    const char* prefill_name() const { return compressed() ? "bf16" : lossy() ? "round" : "fp32"; }
    uint32_t wire_version() const { return version() | ((uint32_t) prefill_h << 8); }
    bool configure_prefill(const char* mode, std::string& err) {
        if (!mode || !std::strcmp(mode, "fp32")) prefill_h = PrefillH::fp32;
        else if (enabled() && !std::strcmp(mode, "bf16")) prefill_h = PrefillH::bf16;
        else if (enabled() && !std::strcmp(mode, "round")) prefill_h = PrefillH::round;
        else {
            err = "MAYA_DS4_CHAIN_PREFILL_H expects fp32 (default), or bf16/round with MAYA_DS4_CHAIN";
            return false;
        }
        return true;
    }
    bool set_image_token(const char* s, int vocab, std::string& err) {
        if (!s || !*s) return true;
        if (dspark || prefix) {
            err = "DSpark and prefix modes cannot carry image tags";
            return false;
        }
        int64_t id = 0;
        while (*s >= '0' && *s <= '9' && id < vocab) id = id * 10 + (*s++ - '0');
        if (*s || id <= 0 || id >= vocab || !enabled()) {
            err = "MAYA_DS4_CHAIN_IMAGE_TOKEN needs a valid image token ID and MAYA_DS4_CHAIN";
            return false;
        }
        image_token = (int) id;
        return true;
    }
    bool relay() const { return stage == 2; }
    int end(int nl) const { return stage == 1 ? first : relay() ? second : nl; }

    bool configure(const char* cuts, int nl, int from, bool outgoing, bool dspark, int seqs,
                   bool mixed_front, std::string& err, const char* opt_in = nullptr) {
        if (opt_in && (std::strcmp(opt_in, "1") || !cuts || !*cuts || !dspark)) {
            err = "MAYA_DS4_CHAIN_DSPARK needs 1, MAYA_DS4_CHAIN and --dspark on";
            return false;
        }
        if (!cuts || !*cuts) {
            if (!from || !outgoing) return true;
            err = "--part-from with --remote-part requires MAYA_DS4_CHAIN=K1,K2";
            return false;
        }
        auto number = [&cuts]() {
            int x = 0;
            while (*cuts >= '0' && *cuts <= '9' && x < 1000) x = 10*x + (*cuts++ - '0');
            return x;
        };
        first = number();
        if (*cuts == ',') { ++cuts; second = number(); }
        if (*cuts || first <= 0 || first >= second || second >= nl) {
            err = "MAYA_DS4_CHAIN expects two increasing layer numbers inside the trunk, e.g. 15,30";
            return false;
        }
        if ((dspark && !opt_in) || seqs != 1 || mixed_front) {
            err = "MAYA_DS4_CHAIN needs --dspark none (or opt in to chain DSpark), --parallel 1 and no MAYA_MIXED_FRONT";
            return false;
        }
        if (from == 0 && outgoing) stage = 1;
        else if (from == first && outgoing) stage = 2;
        else if (from == second && !outgoing) stage = 3;
        else {
            err = "MAYA_DS4_CHAIN disagrees with --part-from or --remote-part";
            return false;
        }
        this->dspark = dspark;
        return true;
    }

    // v6 deliberately covers one known geometry. Only the tail may load the three blocks;
    // all of the layers tapped to seed their rings must be on that same stage.
    template<class Geometry>
    bool draft_geometry(const Geometry& g) const {
        return g.nl == 40 && g.dim == 5120 && g.vocab == 129280 && g.n_exp == 384 && g.k_exp == 6 &&
               g.d_block == draft_block && g.d_noise == 128799 && g.d_rank == 256 && g.d_n_exp == 128 && g.d_k == 3 &&
               g.d_targets == std::vector<int>{37, 38, 39} && second <= 37 && g.n_mtp == (draft_owner() ? 3 : 0);
    }

    // A drafter block must never enter the trunk's adaptive RAM/SSD masks.
    static bool draft_slots(int n, int slots, int spare, const std::vector<int>& ids) {
        if (n != 128 || slots != n || spare >= 0 || ids.size() != (size_t) n) return false;
        bool seen[128]{};
        for (int slot : ids) {
            if (slot < 0 || slot >= n || seen[slot]) return false;
            seen[slot] = true;
        }
        return true;
    }

    bool configure_prefix(const char* setting, bool vision, bool ablation, std::string& err,
                          const char* combined = nullptr) {
        prefix = false;
        // Do not silently turn an old, invalid pair of flags into a new protocol.
        const bool v9 = combined && std::strcmp(combined, "0") != 0;
        if (v9 && (std::strcmp(combined, "1") || !setting || std::strcmp(setting, "1") || !dspark || lookup)) {
            err = "MAYA_DS4_CHAIN_DSPARK_PREFIX=1 needs both chain DSpark and prefix, --suffix-draft 0";
            return false;
        }
        if (!setting || std::strcmp(setting, "0") == 0) return true;
        if (std::strcmp(setting, "1") || !enabled() || dspark != v9 || this->vision() || vision || ablation) {
            err = "MAYA_DS4_CHAIN_PREFIX=1 needs --vision off, no ablation and explicit v9 for DSpark";
            return false;
        }
        prefix = true;
        return true;
    }

    // All Layer windows are copied by the slot and checkpoint paths. A v9 tail
    // needs all three MTP rings in that same array; no upstream stage owns one.
    template<class Geometry, class Layers>
    bool draft_prefix_layout(const Geometry& g, const Layers& layers, int chunk, int taps) const {
        if (!draft_prefix()) return true;
        if (!draft_geometry(g) || g.win != 128 || layers.size() != (size_t) (g.nl + g.n_mtp) ||
            (chunk && (chunk < 2 * g.win || taps < g.win))) return false;
        for (size_t i = 0; i < layers.size(); ++i)
            if (layers[i].mtp != (i >= (size_t) g.nl) || (layers[i].mtp && !layers[i].win)) return false;
        return true;
    }

    // Only the last chunk supplies taps. For long reads, rounding the chunk
    // width up can otherwise leave less than one window in that chunk.
    void fit_draft_window(std::vector<int>& ends, int win) const {
        if (draft_prefix() && ends.size() > 1) {
            int& split = ends[ends.size() - 2];
            if (ends.back() - split < win) split = ends.back() - win;
        }
    }

    // Optional local barrier after weight load. A listening SSH forward is
    // not evidence that the remote stage is ready. Do not probe it with a
    // sacrificial connection, retry a failed hello or change the wire protocol.
    bool await_downstream(const char* path, std::string& err,
                          std::chrono::milliseconds limit = std::chrono::seconds(420)) const {
        if (!path) return true;
        namespace fs = std::filesystem;
        if ((stage != 1 && stage != 2) || !fs::path(path).is_absolute()) {
            err = "MAYA_DS4_CHAIN_READY requires an absolute marker path on a chain front or relay";
            return false;
        }
        const auto until = std::chrono::steady_clock::now() + limit;
        while (std::chrono::steady_clock::now() < until) {
            std::error_code ec;
            const auto status = fs::symlink_status(path, ec);
            if (!ec && fs::is_regular_file(status)) return true;
            if (status.type() != fs::file_type::not_found) {
                err = "MAYA_DS4_CHAIN_READY: invalid downstream marker";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        err = "MAYA_DS4_CHAIN_READY: downstream stage timed out";
        return false;
    }

    // Extend both hello and acknowledgement. A v1 server may ignore trailing fields;
    // require a positive acknowledgement before submitting any tokens to it.
    void write(Writer& w) const {
        if (!enabled()) return;
        w.put<int32_t>(first);
        w.put<int32_t>(second);
        w.put<int32_t>(stage);
        if (vision()) w.put<int32_t>(image_token);
        if (dspark) w.put<int32_t>(lookup ? 1 : 0);
        if (prefix) w.put<uint32_t>(version());   // require an explicit v7/v8/v9 acknowledgement
        if (lossy()) w.put<uint32_t>(wire_version());   // explicit mode in both hello and ack
    }
    bool matches(Reader& r, int direction) const {
        if (!enabled()) return true;
        const int a = r.get<int32_t>(), b = r.get<int32_t>(), peer = r.get<int32_t>();
        if (vision() && r.get<int32_t>() != image_token) return false;
        if (dspark && r.get<int32_t>() != (lookup ? 1 : 0)) return false;
        if (prefix && r.get<uint32_t>() != version()) return false;
        if (lossy() && r.get<uint32_t>() != wire_version()) return false;
        if (r.at != r.n) return false;
        return !r.bad && a == first && b == second && peer == stage + direction;
    }
};

}  // namespace maya::ds4::part
