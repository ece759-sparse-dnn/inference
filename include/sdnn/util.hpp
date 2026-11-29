#pragma once

#include <stdexcept>

namespace sdnn {

struct not_implemented : std::logic_error {
  using std::logic_error::logic_error;
};

} // namespace sdnn
