// Project Maya - NemoChonk. A single tower for local GENI and private forwarded requests.
#pragma once
#include "nc_vision.h"
#include <list>
#include <mutex>
#include <memory>

namespace nc {

class shared_vision {
  public:
    shared_vision(const mmproj & proj, int threads, int device, bool cache);
    vision_output encode(const rgb_image & pic, const vision_hooks * hooks);

  private:
    struct entry {
        rgb_image image;
        vision_output out;
        size_t bytes;
    };
    const mmproj & proj_;
    vision_options options_;
    bool cache_;
    std::timed_mutex gate_;
    std::unique_ptr<vision_tower> tower_;
    std::list<entry> recent_;
    size_t bytes_ = 0;
};

} // namespace nc
