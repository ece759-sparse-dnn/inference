#include "sdnn/backend.hpp"

#include <string_view>

namespace sdnn {

std::span<const Backend> backends() {
  static constexpr Backend all[] = {
      {"serial", infer_serial},
      {"openmp", infer_openmp},
#ifdef CUDA_ENABLED
      {"cuda", infer_cuda, "cuda"},
      {"cuda_compact8", infer_cuda, "cuda", {.cuda = {.compact_after = 8}}},
#endif
  };
  return all;
}

bool accepts(const Backend &backend, std::string_view key) {
  return !backend.option_group.empty() &&
         key.substr(0, key.find('.')) == backend.option_group;
}

} // namespace sdnn
