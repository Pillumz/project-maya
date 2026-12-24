// Project Maya - NemoChonk
#include "nc_shared_vision.h"
#include <chrono>
#include <stdexcept>

namespace nc {

shared_vision::shared_vision(const mmproj & proj, int threads, int device, bool cache)
    : proj_(proj), options_{threads, device, true}, cache_(cache) {
    if (device < 0) { throw std::runtime_error("shared vision needs a GPU"); }
}

vision_output shared_vision::encode(const rgb_image & pic, const vision_hooks * hooks) {
    auto check = [&] {
        if (hooks && hooks->cancel && hooks->cancel()) { throw vision_cancelled(); }
    };
    // Never allocate a second set of image buffers. A waiting GENI still responds to STOP.
    std::unique_lock<std::timed_mutex> lock(gate_, std::defer_lock);
    while (!lock.try_lock_for(std::chrono::milliseconds(100))) {
        check();
        if (hooks && hooks->progress) { hooks->progress(0, 30, "waiting for vision"); }
    }
    check();
    for (auto it = recent_.begin(); it != recent_.end(); ++it) {
        const auto & key = it->image;
        if (key.width == pic.width && key.height == pic.height && key.rgb == pic.rgb) {
            recent_.splice(recent_.begin(), recent_, it);
            return recent_.front().out;
        }
    }
    if (!tower_) { tower_.reset(new vision_tower(proj_, options_)); }
    auto guarded = hooks ? *hooks : vision_hooks{};
    guarded.shared_gpu = true;
    auto out = tower_->encode(pic, 0, &guarded);
    check();
    // A session's text position, separators and KV never enter this cache. Count the RGB key too.
    const size_t bytes = pic.rgb.size() + out.embd.size() * sizeof(float) + out.pos.size() * sizeof(int32_t);
    const size_t limit = size_t(512) << 20;
    if (cache_ && bytes <= limit) {
        while (recent_.size() >= 64 || bytes_ > limit - bytes) {
            bytes_ -= recent_.back().bytes;
            recent_.pop_back();
        }
        recent_.push_front({pic, out, bytes});
        bytes_ += bytes;
    }
    return out;
}

} // namespace nc
