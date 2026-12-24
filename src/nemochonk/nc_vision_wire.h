// Project Maya - nemochonk
//
// Private, one-request-per-connection transport for the shared Nano vision tower.
#pragma once

#include "nc_vision.h"

#include <functional>
#include <memory>
#include <string>

namespace nc {

class vision_listener {
  public:
    vision_listener(const std::string & path,
                    std::function<vision_output(const rgb_image &, const vision_hooks *)> encode);
    ~vision_listener();

    vision_listener(const vision_listener &) = delete;
    vision_listener & operator=(const vision_listener &) = delete;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// Sends one original RGB8 image to the listener at path and reconstructs the
// vision_output metadata which is not part of the wire protocol.
vision_output vision_request(const std::string & path, const rgb_image & image, const vision_hooks * hooks);

}  // namespace nc
