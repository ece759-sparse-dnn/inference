/**
 * Weight streaming (`cuda.stream_weights=1`): only two layers' weights are on
 * the device, and the next layer is copied (and, with `cuda.setup=gpu`,
 * converted) on a separate stream while the current layer computes.
 */

#pragma once

#include "check.cuh"
#include "device_buffer.cuh"
#include "device_views.cuh"
#include "setup.cuh"

#include <sdnn/config.hpp>
#include <sdnn/csr.hpp>
#include <sdnn/ell.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace sdnn::cuda {

/**
 * Page-locked host memory, which `cudaMemcpyAsync` can copy from without
 * blocking the host.
 */
template <typename T> class PinnedBuffer {
public:
  /// @throws if `cudaMallocHost` fails
  explicit PinnedBuffer(std::size_t size) : size_{size} {
    void *ptr = nullptr;
    check(cudaMallocHost(&ptr, sizeof(T) * size_));
    ptr_ = static_cast<T *>(ptr);
  }

  PinnedBuffer(const PinnedBuffer &) = delete;
  auto operator=(const PinnedBuffer &) -> PinnedBuffer & = delete;

  ~PinnedBuffer() { cudaFreeHost(ptr_); }

  auto span() -> std::span<T> { return {ptr_, size_}; }

private:
  T *ptr_ = nullptr;
  std::size_t size_ = 0;
};

/**
 * A CUDA event used for ordering only (no timing).
 */
class OrderEvent {
public:
  /// @throws if creation fails
  OrderEvent() {
    check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
  }

  OrderEvent(const OrderEvent &) = delete;
  auto operator=(const OrderEvent &) -> OrderEvent & = delete;

  ~OrderEvent() { cudaEventDestroy(event_); }

  auto get() const -> cudaEvent_t { return event_; }

private:
  cudaEvent_t event_ = nullptr;
};

/**
 * Streams layer weights through two device slots. Layer l uses slot l % 2:
 *
 * - `ready`  is recorded on the copy stream once the slot holds layer l; the
 *            compute (default) stream waits on it before layer l.
 * - `free`   is recorded on the compute stream after layer l's kernel; the
 *            copy stream waits on it before overwriting the slot with l + 2.
 * - `staged` is recorded on the copy stream once the host staging buffer
 *            has been copied out; the host waits on it before refilling it.
 *
 * Events never recorded count as complete, so the first two layers wait on
 * nothing. Usage per batch: `begin()`, then `layer(l)` / `done(l)` around
 * each layer's launch, in order.
 */
class WeightStream {
public:
  /**
   * @param `layers`      the network
   * @param `num_layers`  how many of its layers inference runs
   * @param `setup`       where each layer is converted to ELL
   * @throws `std::invalid_argument` if the layers aren't ELL-shaped or
   * `num_layers` is too large, or if allocation fails
   */
  WeightStream(const CsrLayers &layers, std::size_t num_layers, Where setup)
      : layers_{layers}, num_layers_{checked(layers, num_layers)},
        on_gpu_{setup == Where::gpu}, width_{EllBuilder::width_of(layers)},
        layer_size_{static_cast<std::size_t>(layers.neurons) *
                    static_cast<std::size_t>(width_)},
        slots_{std::make_unique<Slot>(staging_ints(), layer_size_),
               std::make_unique<Slot>(staging_ints(), layer_size_)} {
    if (on_gpu_) {
      builder_.emplace(layers, 1);
    }
    // Non-blocking: the legacy default stream, which computes, doesn't wait
    // for it implicitly, so copies overlap layers.
    check(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
  }

  WeightStream(const WeightStream &) = delete;
  auto operator=(const WeightStream &) -> WeightStream & = delete;

  ~WeightStream() {
    // Copies may still be in flight into buffers about to be freed.
    cudaStreamSynchronize(copy_);
    cudaStreamDestroy(copy_);
  }

  /// Starts copying the first two layers for a new pass.
  auto begin() -> void {
    for (std::size_t l = 0; l < std::min<std::size_t>(2, num_layers_); ++l) {
      enqueue(l);
    }
  }

  /**
   * Makes the compute stream wait until layer `l` is resident.
   *
   * @returns a view of layer `l`'s weights
   */
  auto layer(std::size_t l) -> EllView {
    auto &slot = *slots_[l % 2];
    check(cudaStreamWaitEvent(nullptr, slot.ready.get(), 0));
    return {.rows = layers_.neurons,
            .width = width_,
            .indices = slot.idx.span(),
            .values = slot.val.span()};
  }

  /// Marks layer `l`'s slot free once its kernel finishes, and starts
  /// copying layer `l + 2` into it.
  auto done(std::size_t l) -> void {
    check(cudaEventRecord(slots_[l % 2]->free.get(), nullptr));
    if (l + 2 < num_layers_) {
      enqueue(l + 2);
    }
  }

  /// Waits for outstanding copies. @throws `std::invalid_argument` if a
  /// layer converted on the device was malformed
  auto check_valid() -> void {
    check(cudaStreamSynchronize(copy_));
    if (builder_) {
      builder_->check_valid();
    }
  }

private:
  struct Slot {
    Slot(std::size_t staging_ints, std::size_t layer_size)
        : idx{layer_size}, val{layer_size}, ints{staging_ints},
          floats{layer_size} {}

    DeviceBuffer<std::int32_t> idx; /**< The layer's ELL indices */
    DeviceBuffer<float> val;        /**< The layer's ELL values */
    PinnedBuffer<std::int32_t> ints; /**< Host staging: CSR indptr + indices,
                                          or ELL indices */
    PinnedBuffer<float> floats;      /**< Host staging: values */
    OrderEvent ready;
    OrderEvent free;
    OrderEvent staged;
  };

  static auto checked(const CsrLayers &layers, std::size_t num_layers)
      -> std::size_t {
    if (num_layers > static_cast<std::size_t>(layers.num_layers)) {
      throw std::invalid_argument("requested more layers than available");
    }
    return num_layers;
  }

  /// Staged ints per layer: CSR indptr + indices (GPU), or ELL indices (host)
  auto staging_ints() const -> std::size_t {
    return on_gpu_ ? static_cast<std::size_t>(layers_.neurons) + 1 +
                         static_cast<std::size_t>(layers_.nnz_per_layer)
                   : layer_size_;
  }

  /// Fills the host staging for layer `l`, then copies it into its slot on
  /// the copy stream.
  auto enqueue(std::size_t l) -> void {
    auto &slot = *slots_[l % 2];
    const auto ints = slot.ints.span();
    const auto floats = slot.floats.span();
    // The staging may still be the source of an earlier copy.
    check(cudaEventSynchronize(slot.staged.get()));

    if (on_gpu_) {
      const auto indptr = layers_.layer_indptr(l);
      const auto indices = layers_.layer_indices(l);
      const auto values = layers_.layer_values(l);
      std::ranges::copy(indptr, ints.begin());
      std::ranges::copy(indices, ints.begin() + indptr.size());
      std::ranges::copy(values, floats.begin());
      builder_->upload(ints.first(indptr.size()),
                       ints.subspan(indptr.size(), indices.size()),
                       floats.first(values.size()), 1, copy_);
      check(cudaEventRecord(slot.staged.get(), copy_));
      check(cudaStreamWaitEvent(copy_, slot.free.get(), 0));
      // A malformed layer leaves slots unwritten and is only reported by
      // check_valid() after the run; zeroed indices keep the layers that
      // already used it reading in bounds.
      check(cudaMemsetAsync(slot.idx.data(), 0,
                            sizeof(std::int32_t) * layer_size_, copy_));
      builder_->convert(1, slot.idx.data(), slot.val.data(), copy_);
    } else {
      ell::emplace_from_transpose(layers_.layer(l), ints, floats);
      check(cudaStreamWaitEvent(copy_, slot.free.get(), 0));
      check(cudaMemcpyAsync(slot.idx.data(), ints.data(),
                            sizeof(std::int32_t) * layer_size_,
                            cudaMemcpyHostToDevice, copy_));
      check(cudaMemcpyAsync(slot.val.data(), floats.data(),
                            sizeof(float) * layer_size_,
                            cudaMemcpyHostToDevice, copy_));
      check(cudaEventRecord(slot.staged.get(), copy_));
    }
    check(cudaEventRecord(slot.ready.get(), copy_));
  }

  const CsrLayers &layers_;
  std::size_t num_layers_;
  bool on_gpu_;
  std::int32_t width_;
  std::size_t layer_size_;
  std::array<std::unique_ptr<Slot>, 2> slots_;
  std::optional<EllBuilder> builder_;
  cudaStream_t copy_ = nullptr;
};

} // namespace sdnn::cuda
