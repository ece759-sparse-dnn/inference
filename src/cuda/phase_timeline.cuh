/**
 * Per-phase timing of a backend on the GPU's own clock
 */

#pragma once

#include "check.cuh"

#include <sdnn/config.hpp>
#include <sdnn/phases.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace sdnn::cuda {

/**
 * Splits a stretch of work into consecutive named phases timed with CUDA
 * events, and records them into `InferOptions::phases`.
 *
 * Why events: a kernel launch returns as soon as the launch is queued, so a
 * host clock around launches measures only the queueing. An event is a
 * timestamp the GPU writes when it reaches that point of the stream, in order
 * with the kernels, so the gap between two events is the time the GPU took
 * to get from one to the other. Blocking host work between two marks
 * (`cudaMalloc`, `cudaMemcpy`, CPU loops) is counted too, because the GPU
 * cannot reach the next event before the host has issued it.
 *
 * Marks go on the default stream unless given another. Put every mark of one
 * timeline on the same stream (the one running the layer kernels): the gap
 * between events on different streams says nothing about either stream.
 * Copies overlapped on other streams show up only as time they add to it.
 *
 * Does nothing unless `options.phases` is set, so untimed runs create no
 * events and never synchronize.
 */
class PhaseTimeline {
public:
  explicit PhaseTimeline(const InferOptions &options) : options_{options} {}

  PhaseTimeline(const PhaseTimeline &) = delete;
  auto operator=(const PhaseTimeline &) -> PhaseTimeline & = delete;

  ~PhaseTimeline() { release(); }

  /**
   * Ends the current phase, if any, and starts `name`. A name may be marked
   * more than once; its times are summed.
   *
   * @param `stream`  the stream to record on, the default stream if omitted
   * @throws if creating or recording the event fails
   */
  auto mark(std::string name, cudaStream_t stream = nullptr) -> void {
    if (!options_.phases) {
      return;
    }
    // Added before creating the event so release() destroys it even if
    // recording fails.
    marks_.push_back({std::move(name), nullptr});
    check(cudaEventCreate(&marks_.back().event));
    check(cudaEventRecord(marks_.back().event, stream));
  }

  /**
   * Ends the last phase, waits for the GPU to reach it, and records the
   * total time of each phase in the order the phases first appeared.
   *
   * @param `stream`  the stream the other marks were recorded on
   * @throws if waiting or reading an event fails
   */
  auto finish(cudaStream_t stream = nullptr) -> void {
    if (!options_.phases || marks_.empty()) {
      return;
    }
    mark("", stream);
    check(cudaEventSynchronize(marks_.back().event));

    std::vector<Phase> totals;
    for (std::size_t i = 0; i + 1 < marks_.size(); ++i) {
      float ms = 0;
      check(cudaEventElapsedTime(&ms, marks_[i].event, marks_[i + 1].event));
      const auto &name = marks_[i].name;
      const auto it = std::ranges::find(totals, name, &Phase::name);
      if (it == totals.end()) {
        totals.push_back({name, ms});
      } else {
        it->ms += ms;
      }
    }
    for (auto &[name, ms] : totals) {
      options_.phases->add(std::move(name), ms);
    }
    release();
  }

private:
  struct Mark {
    std::string name;   /**< The phase this event starts */
    cudaEvent_t event;  /**< Recorded when the phase starts */
  };

  auto release() -> void {
    for (const auto &m : marks_) {
      if (m.event) {
        cudaEventDestroy(m.event);
      }
    }
    marks_.clear();
  }

  const InferOptions &options_; /**< Where the phases are recorded */
  std::vector<Mark> marks_;     /**< Phase starts, in order */
};

} // namespace sdnn::cuda
