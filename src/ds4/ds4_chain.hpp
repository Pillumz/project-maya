// Optional three-stage variant of the DS4 pool. One independent TCP link per boundary.
#pragma once

#include "ds4_part_net.hpp"

namespace maya::ds4::part {

struct Chain {
    int first = 0, second = 0, stage = 0;   // stages 1..3; 0 preserves the original two-peer protocol
    bool lookup = false;
    bool dspark = false;   // v6: only the tail holds MTP weights, all three stages verify
    bool verifies() const { return lookup || dspark; }
    bool draft_owner() const { return dspark && stage == 3; }
    static constexpr int draft_block = 5;
    bool enabled() const { return stage != 0; }
    uint32_t version() const { return !enabled() ? 1u : dspark ? 6u : lookup ? 3u : 2u; }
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

    // Extend both hello and acknowledgement. A v1 server may ignore trailing fields;
    // require a positive acknowledgement before submitting any tokens to it.
    void write(Writer& w) const {
        if (!enabled()) return;
        w.put<int32_t>(first);
        w.put<int32_t>(second);
        w.put<int32_t>(stage);
        if (dspark) w.put<int32_t>(lookup ? 1 : 0);
    }
    bool matches(Reader& r, int direction) const {
        if (!enabled()) return true;
        const int a = r.get<int32_t>(), b = r.get<int32_t>(), peer = r.get<int32_t>();
        if (dspark && (r.get<int32_t>() != (lookup ? 1 : 0) || r.at != r.n)) return false;
        return !r.bad && a == first && b == second && peer == stage + direction;
    }
};

}  // namespace maya::ds4::part
