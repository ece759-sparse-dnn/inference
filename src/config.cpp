#include "sdnn/config.hpp"

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace sdnn {

namespace {

int parse_int(std::string_view key, std::string_view value) {
  int result = 0;
  const auto *end = value.data() + value.size();
  const auto [ptr, ec] = std::from_chars(value.data(), end, result);
  if (ec != std::errc{} || ptr != end) {
    throw std::invalid_argument("option " + std::string(key) +
                                " expects an integer, got '" +
                                std::string(value) + "'");
  }
  return result;
}

} // namespace

void set_option(InferOptions &options, std::string_view key,
                std::string_view value) {
  if (key == "cuda.compact_after") {
    options.cuda.compact_after = parse_int(key, value);
  } else {
    throw std::invalid_argument("unknown option '" + std::string(key) + "'");
  }
}

} // namespace sdnn
