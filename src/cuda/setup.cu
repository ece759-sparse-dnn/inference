/**
 * GPU-side setup (`cuda.setup=gpu`): CSR is uploaded as is and converted on
 * the device, so the host does no conversion and uploads less for images.
 */

#include "setup.cuh"

#include "check.cuh"
#include "device_buffer.cuh"
#include "kernels.cuh"

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace sdnn::cuda {

namespace {

/// Nonzeros converted per weights chunk, which bounds the temporary memory
/// (about 32 B per nonzero plus CUB's sort storage).
constexpr std::size_t kChunkNonzeros = std::size_t{1} << 24;


/**
 * One block per row: writes row r's nonzeros into dense row r, which must be
 * zeroed beforehand. `indptr` holds absolute offsets; `base` is the offset of
 * the first row, where `indices` and `values` start.
 */
__global__ auto scatter_rows_kernel(std::int32_t rows, std::int32_t cols,
                                    const std::int32_t *indptr,
                                    std::int64_t base, std::int64_t nnz,
                                    const std::int32_t *indices,
                                    const float *values, float *dense,
                                    int *error) -> void {
  const auto row = static_cast<std::int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const auto start = indptr[row] - base;
  const auto end = indptr[row + 1] - base;
  if (start < 0 || end < start || end > nnz) {
    if (threadIdx.x == 0) {
      *error = 1;
    }
    return;
  }
  const auto out = row * cols;
  for (auto j = start + threadIdx.x; j < end; j += blockDim.x) {
    const auto col = indices[j];
    if (col < 0 || col >= cols) {
      *error = 1;
      continue;
    }
    dense[out + col] = values[j];
  }
}

/**
 * One thread per (layer, row) of a chunk of layers: for each of the row's
 * nonzeros j, `keys[j] = layer * neurons + column` and `row_of[j] = row`.
 * `indptr` has `neurons + 1` entries per layer, relative to the layer.
 */
__global__ auto layer_keys_kernel(std::int32_t layers, std::int32_t neurons,
                                  std::int32_t nnz_per_layer,
                                  const std::int32_t *indptr,
                                  const std::int32_t *indices,
                                  std::uint32_t *keys, std::int32_t *row_of,
                                  int *error) -> void {
  const auto t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                 threadIdx.x;
  if (t >= static_cast<std::int64_t>(layers) * neurons) {
    return;
  }
  const auto layer = static_cast<std::int32_t>(t / neurons);
  const auto row = static_cast<std::int32_t>(t % neurons);
  const auto *ptr = indptr + static_cast<std::int64_t>(layer) * (neurons + 1);
  const auto start = ptr[row];
  const auto end = ptr[row + 1];
  // With the ends pinned and every row's range ordered, the rows cover each
  // nonzero exactly once.
  if (start < 0 || end < start || end > nnz_per_layer ||
      (row == 0 && start != 0) ||
      (row == neurons - 1 && end != nnz_per_layer)) {
    *error = 1;
    return;
  }
  const auto base = static_cast<std::int64_t>(layer) * nnz_per_layer;
  const auto key_base = static_cast<std::uint32_t>(layer) *
                        static_cast<std::uint32_t>(neurons);
  for (auto j = base + start; j < base + end; ++j) {
    const auto col = indices[j];
    if (col < 0 || col >= neurons) {
      *error = 1;
      return;
    }
    keys[j] = key_base + static_cast<std::uint32_t>(col);
    row_of[j] = row;
  }
}

/**
 * One thread per position p of the nonzeros sorted by (layer, column). With
 * `width` nonzeros in every column, position p is entry `p % width` of
 * column group `p / width`; anything else is an irregular layer. Writes the
 * entry's row and value to ELL slot `column + neurons * entry` of its layer.
 */
__global__ auto ell_scatter_kernel(std::int64_t n, std::int32_t neurons,
                                   std::int32_t width,
                                   const std::uint32_t *sorted_keys,
                                   const std::int32_t *order,
                                   const std::int32_t *row_of,
                                   const float *values, std::int32_t *ell_idx,
                                   float *ell_val, int *error) -> void {
  const auto p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                 threadIdx.x;
  if (p >= n) {
    return;
  }
  const auto group = p / width;
  if (static_cast<std::int64_t>(sorted_keys[p]) != group) {
    *error = 1;
    return;
  }
  const auto entry = p % width;
  const auto layer = group / neurons;
  const auto col = group % neurons;
  const auto slot = layer * neurons * width + col + neurons * entry;
  const auto j = order[p];
  ell_idx[slot] = row_of[j];
  ell_val[slot] = values[j];
}

} // namespace

ErrorFlag::ErrorFlag() { check(cudaMemset(flag_.data(), 0, sizeof(int))); }

auto ErrorFlag::throw_if_set(const char *what) const -> void {
  int set = 0;
  flag_.download(std::span(&set, 1));
  if (set != 0) {
    throw std::invalid_argument(what);
  }
}

auto EllBuilder::width_of(const CsrLayers &layers) -> std::int32_t {
  const auto neurons = layers.neurons;
  const auto nnz = layers.nnz_per_layer;
  if (neurons <= 0 || nnz < 0 || nnz % neurons != 0) {
    throw std::invalid_argument(
        "malformed input: nnz_per_layer is not a multiple of neurons");
  }
  return nnz / neurons;
}

EllBuilder::EllBuilder(const CsrLayers &layers, std::size_t max_layers)
    : neurons_{layers.neurons}, width_{width_of(layers)},
      layer_nnz_{static_cast<std::size_t>(layers.nnz_per_layer)},
      // Keys are layer * neurons + column, which must fit in 32 bits.
      max_layers_{std::max<std::size_t>(
          1, std::min(max_layers, (std::size_t{1} << 31) /
                                      static_cast<std::size_t>(neurons_)))},
      indptr_{max_layers_ * (static_cast<std::size_t>(neurons_) + 1)},
      indices_{max_layers_ * layer_nnz_}, values_{max_layers_ * layer_nnz_},
      keys_{max_layers_ * layer_nnz_}, sorted_keys_{max_layers_ * layer_nnz_},
      iota_{max_layers_ * layer_nnz_}, order_{max_layers_ * layer_nnz_},
      row_of_{max_layers_ * layer_nnz_} {
  const auto n = max_layers_ * layer_nnz_;
  if (n == 0) {
    return;
  }
  iota_kernel<<<blocks_for(n), kBlockSize>>>(static_cast<std::int32_t>(n),
                                             iota_.span());
  check(cudaGetLastError());
  check(cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes_, keys_.data(), sorted_keys_.data(), iota_.data(),
      order_.data(), static_cast<int>(n), 0, end_bit(max_layers_)));
  temp_ = DeviceBuffer<unsigned char>(temp_bytes_);
  // The iota fill runs on the default stream; later work may be on another.
  check(cudaDeviceSynchronize());
}

auto EllBuilder::end_bit(std::size_t count) const -> int {
  return static_cast<int>(
      std::bit_width(count * static_cast<std::size_t>(neurons_)));
}

auto EllBuilder::upload(std::span<const std::int32_t> indptr,
                        std::span<const std::int32_t> indices,
                        std::span<const float> values, std::size_t count,
                        cudaStream_t stream) -> void {
  const auto stride = static_cast<std::size_t>(neurons_) + 1;
  if (count > max_layers_ || indptr.size() != count * stride ||
      indices.size() != count * layer_nnz_ ||
      values.size() != count * layer_nnz_) {
    throw std::invalid_argument("EllBuilder::upload: bad layer count");
  }
  check(cudaMemcpyAsync(indptr_.data(), indptr.data(),
                        sizeof(std::int32_t) * indptr.size(),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(indices_.data(), indices.data(),
                        sizeof(std::int32_t) * indices.size(),
                        cudaMemcpyHostToDevice, stream));
  check(cudaMemcpyAsync(values_.data(), values.data(),
                        sizeof(float) * values.size(), cudaMemcpyHostToDevice,
                        stream));
}

auto EllBuilder::convert(std::size_t count, std::int32_t *idx, float *val,
                         cudaStream_t stream) -> void {
  const auto n = count * layer_nnz_;
  if (count > max_layers_) {
    throw std::invalid_argument("EllBuilder::convert: bad layer count");
  }
  if (n == 0) {
    return;
  }
  layer_keys_kernel<<<blocks_for(count * static_cast<std::size_t>(neurons_)),
                      kBlockSize, 0, stream>>>(
      static_cast<std::int32_t>(count), neurons_,
      static_cast<std::int32_t>(layer_nnz_), indptr_.data(), indices_.data(),
      keys_.data(), row_of_.data(), error_.get());
  check(cudaGetLastError());
  // Radix sort is stable, so each column keeps its nonzeros in row order,
  // the order ell::from_transpose fills them in.
  check(cub::DeviceRadixSort::SortPairs(
      temp_.data(), temp_bytes_, keys_.data(), sorted_keys_.data(),
      iota_.data(), order_.data(), static_cast<int>(n), 0, end_bit(count),
      stream));
  ell_scatter_kernel<<<blocks_for(n), kBlockSize, 0, stream>>>(
      static_cast<std::int64_t>(n), neurons_, width_, sorted_keys_.data(),
      order_.data(), row_of_.data(), values_.data(), idx, val, error_.get());
  check(cudaGetLastError());
}

auto EllBuilder::check_valid() const -> void {
  error_.throw_if_set("malformed input: irregular layer");
}

auto weights_on_gpu(const CsrLayers &layers, std::size_t num_layers,
                    PhaseTimeline &timeline) -> DeviceEllLayers {
  if (num_layers > static_cast<std::size_t>(layers.num_layers)) {
    throw std::invalid_argument("requested more layers than available");
  }
  const auto width = EllBuilder::width_of(layers);

  timeline.mark("upload");
  DeviceEllLayers weights(layers.neurons, width,
                          static_cast<std::int32_t>(num_layers));
  const auto layer_nnz = static_cast<std::size_t>(layers.nnz_per_layer);
  if (num_layers == 0 || layer_nnz == 0) {
    return weights;
  }

  EllBuilder builder(layers,
                     std::min(num_layers, std::max<std::size_t>(
                                              1, kChunkNonzeros / layer_nnz)));
  const auto chunk = builder.max_layers();
  const auto stride = static_cast<std::size_t>(layers.neurons) + 1;
  for (std::size_t first = 0; first < num_layers; first += chunk) {
    const auto count = std::min(chunk, num_layers - first);
    const auto n = count * layer_nnz;

    timeline.mark("upload");
    builder.upload(
        std::span(layers.indptr).subspan(first * stride, count * stride),
        std::span(layers.indices).subspan(first * layer_nnz, n),
        std::span(layers.values).subspan(first * layer_nnz, n), count,
        nullptr);

    timeline.mark("convert");
    const auto out = first * weights.layer_size();
    builder.convert(count, weights.indices.data() + out,
                    weights.values.data() + out, nullptr);
  }
  builder.check_valid();
  return weights;
}

auto load_images_on_gpu(CsrView images, DeviceActivations &acts,
                        PhaseTimeline &timeline) -> void {
  const auto rows = static_cast<std::size_t>(images.rows);
  if (images.rows < 0 || images.indptr.size() != rows + 1) {
    throw std::invalid_argument("malformed input: inconsistent dimensions");
  }
  if (images.cols != acts.in().cols) {
    throw std::invalid_argument("image width must match activations");
  }
  const auto base = images.indptr.front();
  const auto end = images.indptr.back();
  if (base < 0 || end < base ||
      static_cast<std::size_t>(end) > images.indices.size() ||
      static_cast<std::size_t>(end) > images.values.size()) {
    throw std::invalid_argument("malformed input: bad indptr");
  }
  const auto nnz = static_cast<std::size_t>(end - base);

  timeline.mark("upload");
  const auto dense = acts.reset(images.rows);
  DeviceBuffer<std::int32_t> indptr(rows + 1);
  DeviceBuffer<std::int32_t> indices(nnz);
  DeviceBuffer<float> values(nnz);
  indptr.upload(images.indptr);
  indices.upload(images.indices.subspan(static_cast<std::size_t>(base), nnz));
  values.upload(images.values.subspan(static_cast<std::size_t>(base), nnz));

  timeline.mark("convert");
  if (rows == 0) {
    return;
  }
  ErrorFlag error;
  check(cudaMemsetAsync(dense.values.data(), 0,
                        sizeof(float) * dense.values.size()));
  scatter_rows_kernel<<<static_cast<unsigned>(rows), kBlockSize>>>(
      images.rows, images.cols, indptr.data(), base,
      static_cast<std::int64_t>(nnz), indices.data(), values.data(),
      dense.values.data(), error.get());
  check(cudaGetLastError());
  error.throw_if_set("malformed input: bad image CSR");
}

} // namespace sdnn::cuda
