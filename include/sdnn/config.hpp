/**
 * Runtime configuration structures for all backends
 */

#pragma once

#include <string_view>

namespace sdnn {

struct CudaOptions {
  /// Layer after which row compaction occurs,
  /// 0 if disabled
  int compact_after = 0;
};

struct PhaseTimes; // sdnn/phases.hpp

struct InferOptions {
  /// Runtime configuration for CUDA backends
  CudaOptions cuda;

  /// Output, not configuration: if non-null, the backend records how long
  /// each of its phases took (setup, transfers, kernels). Set by sdnn_run
  /// --phases, never by --set. Backends that record nothing just ignore it.
  PhaseTimes *phases = nullptr;
};

/**
 * Sets the option named by a dotted key, e.g. "cuda.compact_after".
 *
 * @throws `std::invalid_argument` if `key` is unknown or `value` is malformed
 */
void set_option(InferOptions &options, std::string_view key,
                std::string_view value);

} // namespace sdnn
