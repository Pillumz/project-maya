// Optional three-stage variant of the DS4 pool. One independent TCP link per boundary.
#pragma once

#include "ds4_part_net.hpp"
#include <chrono>
#include <filesystem>
#include <thread>

namespace maya::ds4::part {

struct Chain {
    int first = 0, second = 0, stage = 0;   // stages 1..3; 0 preserves the original two-peer protocol
    bool lookup = false;   // suffix lookup: all stages must reserve rollback buffers
    bool enabled() const { return stage != 0; }
    int image_token = -1;   // v4/v5: the tower stays on the front, image row tags follow the tokens
    bool vision() const { return enabled() && image_token >= 0; }
    uint32_t version() const { return !enabled() ? 1u : (vision() ? 4u : 2u) + (lookup ? 1u : 0u); }
    bool set_image_token(const char* s, int vocab, std::string& err) {
        if (!s || !*s) return true;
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
                   bool mixed_front, std::string& err) {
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
        if (dspark || seqs != 1 || mixed_front) {
            err = "MAYA_DS4_CHAIN needs --dspark none, --parallel 1 and no MAYA_MIXED_FRONT";
            return false;
        }
        if (from == 0 && outgoing) stage = 1;
        else if (from == first && outgoing) stage = 2;
        else if (from == second && !outgoing) stage = 3;
        else {
            err = "MAYA_DS4_CHAIN disagrees with --part-from or --remote-part";
            return false;
        }
        return true;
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
    }
    bool matches(Reader& r, int direction) const {
        if (!enabled()) return true;
        const int a = r.get<int32_t>(), b = r.get<int32_t>(), peer = r.get<int32_t>();
        if (vision() && r.get<int32_t>() != image_token) return false;
        return !r.bad && a == first && b == second && peer == stage + direction;
    }
};

}  // namespace maya::ds4::part
