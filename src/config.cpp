#include "sdnn/config.hpp"
#include "sdnn/util.hpp"

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace sdnn {

namespace {

[[noreturn]] void malformed(std::string_view key, std::string_view expected,
                            std::string_view value) {
  throw std::invalid_argument("option " + std::string(key) + " expects " +
                              std::string(expected) + ", got '" +
                              std::string(value) + "'");
}

int parse_int(std::string_view key, std::string_view value, int min) {
  int result = 0;
  const auto *end = value.data() + value.size();
  const auto [ptr, ec] = std::from_chars(value.data(), end, result);
  if (ec != std::errc{} || ptr != end) {
    malformed(key, "an integer", value);
  }
  if (result < min) {
    malformed(key, "an integer >= " + std::to_string(min), value);
  }
  return result;
}

bool parse_bool(std::string_view key, std::string_view value) {
  if (value == "1" || value == "true" || value == "on") {
    return true;
  }
  if (value == "0" || value == "false" || value == "off") {
    return false;
  }
  malformed(key, "0|1", value);
}

Where parse_where(std::string_view key, std::string_view value) {
  if (value == "host") {
    return Where::host;
  }
  if (value == "gpu") {
    return Where::gpu;
  }
  malformed(key, "host|gpu", value);
}

/// "1|2|4|8", from `kImagesPerThread`
std::string images_per_thread_choices() {
  std::string choices;
  for (const int k : kImagesPerThread) {
    choices += (choices.empty() ? "" : "|") + std::to_string(k);
  }
  return choices;
}

CudaKernel parse_kernel(std::string_view key, std::string_view value) {
  if (value == "ell") {
    return CudaKernel::ell;
  }
  if (value == "tiled") {
    return CudaKernel::tiled;
  }
  malformed(key, "ell|tiled", value);
}

/**
 * Rejects option values that parse but that the CUDA backend doesn't
 * implement yet, so a run is never labeled with an option it ignored.
 * Delete an option's line when its optimization lands.
 */
void require_implemented(const CudaOptions &cuda, std::string_view key,
                         std::string_view value) {
  const bool pending = cuda.stream_weights; // B3 (#26)
  if (pending) {
    throw not_implemented(std::string(key) + "=" + std::string(value) +
                          " is not implemented yet");
  }
}

} // namespace

void set_option(InferOptions &options, std::string_view key,
                std::string_view value) {
  auto &cuda = options.cuda;
  if (key == "cuda.setup") {
    cuda.setup = parse_where(key, value);
  } else if (key == "cuda.batch") {
    cuda.batch = parse_int(key, value, 0);
  } else if (key == "cuda.stream_weights") {
    cuda.stream_weights = parse_bool(key, value);
  } else if (key == "cuda.kernel") {
    cuda.kernel = parse_kernel(key, value);
  } else if (key == "cuda.tiled_min_blocks") {
    cuda.tiled_min_blocks = parse_int(key, value, 0);
  } else if (key == "cuda.images_per_thread") {
    cuda.images_per_thread = parse_int(key, value, 1);
    if (!supported_images_per_thread(cuda.images_per_thread)) {
      malformed(key, images_per_thread_choices(), value);
    }
  } else if (key == "cuda.compact_after") {
    cuda.compact_after = parse_int(key, value, 0);
  } else if (key == "cuda.compact_every") {
    cuda.compact_every = parse_int(key, value, 0);
  } else if (key == "cuda.compact_on") {
    cuda.compact_on = parse_where(key, value);
  } else if (key == "cuda.dedup_every") {
    cuda.dedup_every = parse_int(key, value, 0);
  } else if (key == "cuda.dedup_backoff") {
    cuda.dedup_backoff = parse_bool(key, value);
  } else if (key == "cuda.warp_rows") {
    cuda.warp_rows = parse_int(key, value, 0);
  } else {
    throw std::invalid_argument("unknown option '" + std::string(key) + "'");
  }
  require_implemented(cuda, key, value);
}

void validate(const CudaOptions &cuda, int layers) {
  const auto fail = [](const std::string &rule) {
    throw std::invalid_argument(rule);
  };
  if (cuda.batch < 0) {
    fail("batch must not be negative");
  }
  if (!supported_images_per_thread(cuda.images_per_thread)) {
    fail("images_per_thread must be one of " + images_per_thread_choices());
  }
  if (cuda.compact_after < 0 ||
      (cuda.compact_after > 0 && cuda.compact_after >= layers)) {
    fail("compaction must precede the final layer");
  }
  if (cuda.compact_every < 0 ||
      (cuda.compact_every > 0 && cuda.compact_after == 0)) {
    fail("compact_every needs compact_after");
  }
  if (cuda.tiled_min_blocks < 0) {
    fail("tiled_min_blocks must not be negative");
  }
  if (cuda.dedup_every < 0) {
    fail("dedup_every must not be negative");
  }
  if (cuda.warp_rows < 0 || cuda.warp_rows > kMaxWarpRows) {
    fail("warp_rows must be between 0 and " + std::to_string(kMaxWarpRows));
  }
}

} // namespace sdnn
