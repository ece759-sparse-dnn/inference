/**
 * Per-phase timings that a backend reports through `InferOptions::phases`
 */

#pragma once

#include "sdnn/config.hpp"

#include <string>
#include <utility>
#include <vector>

namespace sdnn {

struct Phase {
  std::string name; /**< e.g. "convert", "upload", "layers" */
  double ms = 0;    /**< Elapsed milliseconds */
};

struct PhaseTimes {
  std::vector<Phase> phases; /**< In the order they were recorded */

  void add(std::string name, double ms) {
    phases.push_back({std::move(name), ms});
  }
};

/**
 * Records a phase if the caller asked for timings, and does nothing otherwise.
 *
 * `options` is const but `options.phases` is a pointer, and const applies to
 * the pointer, not to what it points at, so backends can still add to it.
 */
inline void record_phase(const InferOptions &options, std::string name,
                         double ms) {
  if (options.phases) {
    options.phases->add(std::move(name), ms);
  }
}

} // namespace sdnn
