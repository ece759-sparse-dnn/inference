/**
 * The generic interface that backends implement
 * - backends also have configurable runtime options
 */

#pragma once

#include "sdnn/config.hpp"
#include "sdnn/dataset.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace sdnn {

using InferFn = std::vector<std::int32_t> (*)(const Dataset &, int,
                                              const InferOptions &);

struct Backend {
  std::string_view name;
  InferFn infer;
  std::string_view option_group{}; /**< Prefix of the option key */
  InferOptions preset{};
};

std::vector<std::int32_t> infer_serial(const Dataset &dataset, int layers,
                                       const InferOptions &options);
std::vector<std::int32_t> infer_openmp(const Dataset &dataset, int layers,
                                       const InferOptions &options);
#ifdef CUDA_ENABLED
std::vector<std::int32_t> infer_cuda(const Dataset &dataset, int layers,
                                     const InferOptions &options);
#endif

std::span<const Backend> backends();

/**
 * @returns whether `key` belongs to `backend.option_group`
 */
bool accepts(const Backend &backend, std::string_view key);

} // namespace sdnn
