#include "kernels.cuh"

#include "check.cuh"

#include <stdexcept>
#include <string>

namespace sdnn::cuda {

namespace {

/**
 * @param `x`   the neuron input
 * @param `mx`  the ceiling to clip at
 * @returns ReLU
 */
__device__ auto relu(float x, float mx) -> float {
  return fmaxf(0.0f, fminf(x, mx));
}

/// SplitMix64 finalizer
__device__ auto mix64(std::uint64_t x) -> std::uint64_t {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

/**
 * The layer output for pre-activation `sum`. Every layer kernel must use
 * this, so all of them agree with the reference bit for bit.
 *
 * @returns `sum` plus `bias` through ReLU, or 0 if `sum` is not positive
 */
__device__ auto activate(float sum, float bias, float ymax) -> float {
  return sum > 0.0f ? relu(sum + bias, ymax) : 0.0f;
}

/**
 * A row's dedup hash is the sum of this over its entries, so it doesn't
 * depend on the order the entries are computed in.
 *
 * @returns the hash of output entry (`neuron`, `v`)
 */
__device__ auto entry_hash(std::int64_t neuron, float v) -> std::uint64_t {
  return mix64((static_cast<std::uint64_t>(neuron) << 32) |
               __float_as_uint(v));
}

/// Sums `v` over the warp; the result is valid in lane 0.
__device__ auto warp_sum(std::uint64_t v) -> std::uint64_t {
  for (int offset = 16; offset > 0; offset /= 2) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

} // namespace

/// Minimum resident blocks per SM. The hash variant is capped at 64 registers;
/// capping the others makes K = 8 spill.
template <RowSummary S>
inline constexpr int kMinBlocksPerSm = S == RowSummary::hash ? 4 : 1;

template <int K, RowSummary S>
__global__ auto __launch_bounds__(kBlockSize, kMinBlocksPerSm<S>)
    ell_relu_kernel(float ymax, float bias, EllView layer, ActivationsView yin,
                    ::cuda::std::span<const std::int32_t> in_rows,
                    ActivationsRef yout,
                    ::cuda::std::span<std::uint64_t> hashes,
                    ::cuda::std::span<std::int32_t> active) -> void {
  const auto rows = static_cast<std::int64_t>(yout.rows);
  const auto first = static_cast<std::int64_t>(blockIdx.y) * K;
  if (first >= rows) {
    return; // uniform across the block
  }
  const auto neuron =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  // Threads past the last neuron still reach the barrier below.
  const bool computes = neuron < layer.rows;

  // Slots past the last row re-read the group's first row and are not
  // written.
  std::int64_t in[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const auto r = first + k < rows ? first + k : first;
    const std::int64_t src = in_rows.empty() ? r : in_rows[r];
    in[k] = src * yin.cols;
  }

  float sum[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    sum[k] = 0.0f;
  }
  if (computes) {
    for (std::int32_t t = 0; t < layer.width; ++t) {
      const auto i = static_cast<std::int64_t>(t) * layer.rows + neuron;
      const float w = layer.values[i];
      const std::int64_t col = layer.indices[i];
#pragma unroll
      for (int k = 0; k < K; ++k) {
        sum[k] += w * yin.values[in[k] + col];
      }
    }
  }

  // Summary: reduce per warp, then per block, then one flag store and one
  // hash atomic per block and row.
  [[maybe_unused]] __shared__ int any_nonzero[S == RowSummary::none ? 1 : K]
                                             [32];
  [[maybe_unused]] __shared__ std::uint64_t
      partial[S == RowSummary::hash ? K : 1][32];
  [[maybe_unused]] const unsigned lane = threadIdx.x % 32;
  [[maybe_unused]] const unsigned warp = threadIdx.x / 32;
  [[maybe_unused]] const unsigned warps = blockDim.x / 32;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const bool writes = computes && first + k < rows;
    const float v = activate(sum[k], bias, ymax);
    if (writes) {
      yout.values[(first + k) * yout.cols + neuron] = v;
    }
    if constexpr (S != RowSummary::none) {
      const bool any = __any_sync(0xffffffffu, writes && v != 0.0f);
      if (lane == 0) {
        any_nonzero[k][warp] = any;
      }
    }
    if constexpr (S == RowSummary::hash) {
      const auto s = warp_sum(writes ? entry_hash(neuron, v) : 0);
      if (lane == 0) {
        partial[k][warp] = s;
      }
    }
  }

  if constexpr (S != RowSummary::none) {
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const bool any =
            __any_sync(0xffffffffu, lane < warps && any_nonzero[k][lane]);
        if (lane == 0 && first + k < rows && any) {
          active[first + k] = 1;
        }
        if constexpr (S == RowSummary::hash) {
          const auto s = warp_sum(lane < warps ? partial[k][lane] : 0);
          if (lane == 0 && first + k < rows) {
            atomicAdd(
                reinterpret_cast<unsigned long long *>(&hashes[first + k]),
                static_cast<unsigned long long>(s));
          }
        }
      }
    }
  }
}

namespace {

template <int K>
auto launch_k(RowSummary summary, dim3 grid, float ymax, float bias,
              EllView layer, ActivationsView yin,
              ::cuda::std::span<const std::int32_t> in_rows,
              ActivationsRef yout, ::cuda::std::span<std::uint64_t> hashes,
              ::cuda::std::span<std::int32_t> active) -> void {
  const dim3 block(kBlockSize);
  switch (summary) {
  case RowSummary::none:
    ell_relu_kernel<K, RowSummary::none><<<grid, block>>>(
        ymax, bias, layer, yin, in_rows, yout, hashes, active);
    break;
  case RowSummary::active:
    ell_relu_kernel<K, RowSummary::active><<<grid, block>>>(
        ymax, bias, layer, yin, in_rows, yout, hashes, active);
    break;
  case RowSummary::hash:
    ell_relu_kernel<K, RowSummary::hash><<<grid, block>>>(
        ymax, bias, layer, yin, in_rows, yout, hashes, active);
    break;
  }
}

} // namespace

auto launch_ell_relu(int k, RowSummary summary, unsigned neuron_blocks,
                     float ymax, float bias, EllView layer, ActivationsView yin,
                     ::cuda::std::span<const std::int32_t> in_rows,
                     ActivationsRef yout,
                     ::cuda::std::span<std::uint64_t> hashes,
                     ::cuda::std::span<std::int32_t> active) -> void {
  // Checked again here: the switch below would silently launch nothing.
  if (!supported_images_per_thread(k)) {
    throw std::invalid_argument("launch_ell_relu: unsupported k");
  }
  if (yout.rows > max_rows_per_launch(k)) {
    throw std::invalid_argument("launch_ell_relu: too many rows");
  }
  const dim3 grid(neuron_blocks,
                  static_cast<unsigned>((yout.rows + k - 1) / k));
  switch (k) {
  case 1:
    launch_k<1>(summary, grid, ymax, bias, layer, yin, in_rows, yout, hashes,
                active);
    break;
  case 2:
    launch_k<2>(summary, grid, ymax, bias, layer, yin, in_rows, yout, hashes,
                active);
    break;
  case 4:
    launch_k<4>(summary, grid, ymax, bias, layer, yin, in_rows, yout, hashes,
                active);
    break;
  case 8:
    launch_k<8>(summary, grid, ymax, bias, layer, yin, in_rows, yout, hashes,
                active);
    break;
  }
  check(cudaGetLastError());
}

/// Warps per block in `ell_relu_tiled_kernel`
inline constexpr unsigned kTiledWarps = kTiledBlockSize / 32;
static_assert(kTiledBlockSize % 32 == 0 && kTiledWarps <= 32,
              "the tiled summary reduces one value per warp in one warp");

/**
 * One layer for the K rows `first`..`first + K - 1` (those below `rows`)
 * whose input rows are staged in `tile` (row k at `tile + k * cols`). The
 * block's threads stride over the neurons; every thread of the block must
 * call this. Entries are summed in the same order as `ell_relu_kernel`, so
 * the output is bitwise identical to it.
 *
 * A `__device__` function rather than the kernel body so that a fused
 * multi-layer kernel (#30) can call it once per layer.
 */
template <int K, RowSummary S>
__device__ auto tiled_layer(float ymax, float bias, EllView layer,
                            const float *tile, std::int64_t cols,
                            std::int64_t first, std::int64_t rows,
                            ActivationsRef yout,
                            ::cuda::std::span<std::uint64_t> hashes,
                            ::cuda::std::span<std::int32_t> active) -> void {
  // Per-thread summaries over the neurons this thread computed
  [[maybe_unused]] bool any[K];
  [[maybe_unused]] std::uint64_t hash[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    any[k] = false;
    hash[k] = 0;
  }

  for (auto neuron = static_cast<std::int64_t>(threadIdx.x);
       neuron < layer.rows; neuron += blockDim.x) {
    float sum[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      sum[k] = 0.0f;
    }
    for (std::int32_t t = 0; t < layer.width; ++t) {
      // Neighboring threads read neighboring entries: coalesced.
      const auto i = static_cast<std::int64_t>(t) * layer.rows + neuron;
      const float w = layer.values[i];
      const std::int64_t col = layer.indices[i];
#pragma unroll
      for (int k = 0; k < K; ++k) {
        sum[k] += w * tile[k * cols + col];
      }
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
      if (first + k < rows) { // uniform across the block
        const float v = activate(sum[k], bias, ymax);
        yout.values[(first + k) * yout.cols + neuron] = v;
        if constexpr (S != RowSummary::none) {
          any[k] = any[k] || v != 0.0f;
        }
        if constexpr (S == RowSummary::hash) {
          hash[k] += entry_hash(neuron, v);
        }
      }
    }
  }

  // The block owns its rows entirely, so it stores each summary directly
  // instead of combining with other blocks through atomics.
  if constexpr (S != RowSummary::none) {
    __shared__ int any_warp[K][kTiledWarps];
    [[maybe_unused]] __shared__ std::uint64_t
        hash_warp[S == RowSummary::hash ? K : 1][kTiledWarps];
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const bool a = __any_sync(0xffffffffu, any[k]);
      if (lane == 0) {
        any_warp[k][warp] = a;
      }
      if constexpr (S == RowSummary::hash) {
        const auto s = warp_sum(hash[k]);
        if (lane == 0) {
          hash_warp[k][warp] = s;
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int k = 0; k < K; ++k) {
        if (first + k < rows) { // uniform across the warp
          const bool a =
              __any_sync(0xffffffffu, lane < kTiledWarps && any_warp[k][lane]);
          if (lane == 0 && a) {
            active[first + k] = 1;
          }
          if constexpr (S == RowSummary::hash) {
            const auto s = warp_sum(lane < kTiledWarps ? hash_warp[k][lane] : 0);
            if (lane == 0) {
              hashes[first + k] = s;
            }
          }
        }
      }
    }
  }
}

/**
 * Block b computes rows bK..bK + K - 1: it copies their K input rows into
 * dynamic shared memory (K × `yin.cols` floats), then computes every neuron
 * for them with `tiled_layer`, so the random activation gathers hit shared
 * memory instead of L2/DRAM.
 */
template <int K, RowSummary S>
__global__ auto __launch_bounds__(kTiledBlockSize)
    ell_relu_tiled_kernel(float ymax, float bias, EllView layer,
                          ActivationsView yin,
                          ::cuda::std::span<const std::int32_t> in_rows,
                          ActivationsRef yout,
                          ::cuda::std::span<std::uint64_t> hashes,
                          ::cuda::std::span<std::int32_t> active) -> void {
  extern __shared__ float tile[];
  const auto rows = static_cast<std::int64_t>(yout.rows);
  const auto first = static_cast<std::int64_t>(blockIdx.x) * K; // < rows
  const auto cols = static_cast<std::int64_t>(yin.cols);

  // Slots past the last row re-load the group's first row (as in
  // `ell_relu_kernel`), so no thread reads uninitialized shared memory.
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const auto r = first + k < rows ? first + k : first;
    const std::int64_t src = in_rows.empty() ? r : in_rows[r];
    const float *from = yin.values.data() + src * cols;
    for (auto c = static_cast<std::int64_t>(threadIdx.x); c < cols;
         c += blockDim.x) {
      tile[k * cols + c] = from[c];
    }
  }
  __syncthreads();

  tiled_layer<K, S>(ymax, bias, layer, tile, cols, first, rows, yout, hashes,
                    active);
}

namespace {

/// The current device's per-block shared memory limit (with opt-in)
auto max_shared_optin() -> std::size_t {
  int device = 0;
  check(cudaGetDevice(&device));
  int bytes = 0;
  check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               device));
  return static_cast<std::size_t>(bytes);
}

/// The dynamic shared memory `ell_relu_tiled_kernel<K, S>` may use
template <int K, RowSummary S>
auto tiled_dynamic_limit() -> std::size_t {
  cudaFuncAttributes attributes{};
  check(cudaFuncGetAttributes(&attributes, ell_relu_tiled_kernel<K, S>));
  return max_shared_optin() - attributes.sharedSizeBytes;
}

template <int K, RowSummary S>
auto launch_tiled_ks(std::size_t bytes, float ymax, float bias, EllView layer,
                     ActivationsView yin,
                     ::cuda::std::span<const std::int32_t> in_rows,
                     ActivationsRef yout,
                     ::cuda::std::span<std::uint64_t> hashes,
                     ::cuda::std::span<std::int32_t> active) -> void {
  // Above 48 KB a kernel must opt in to more dynamic shared memory. Opt in
  // to the device maximum once per instantiation rather than every layer.
  static const std::size_t limit = [] {
    const auto most = tiled_dynamic_limit<K, S>();
    check(cudaFuncSetAttribute(ell_relu_tiled_kernel<K, S>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(most)));
    return most;
  }();
  if (bytes > limit) {
    throw std::invalid_argument("launch_ell_relu_tiled: tile too large");
  }
  const auto groups = (static_cast<unsigned>(yout.rows) + K - 1) / K;
  ell_relu_tiled_kernel<K, S><<<groups, kTiledBlockSize, bytes>>>(
      ymax, bias, layer, yin, in_rows, yout, hashes, active);
}

template <int K>
auto launch_tiled_k(RowSummary summary, std::size_t bytes, float ymax,
                    float bias, EllView layer, ActivationsView yin,
                    ::cuda::std::span<const std::int32_t> in_rows,
                    ActivationsRef yout,
                    ::cuda::std::span<std::uint64_t> hashes,
                    ::cuda::std::span<std::int32_t> active) -> void {
  switch (summary) {
  case RowSummary::none:
    launch_tiled_ks<K, RowSummary::none>(bytes, ymax, bias, layer, yin,
                                         in_rows, yout, hashes, active);
    break;
  case RowSummary::active:
    launch_tiled_ks<K, RowSummary::active>(bytes, ymax, bias, layer, yin,
                                           in_rows, yout, hashes, active);
    break;
  case RowSummary::hash:
    launch_tiled_ks<K, RowSummary::hash>(bytes, ymax, bias, layer, yin,
                                         in_rows, yout, hashes, active);
    break;
  }
}

/// `tiled_dynamic_limit` for the variant with the most static shared memory
auto tiled_limit_for(int k) -> std::size_t {
  switch (k) {
  case 1:
    return tiled_dynamic_limit<1, RowSummary::hash>();
  case 2:
    return tiled_dynamic_limit<2, RowSummary::hash>();
  case 4:
    return tiled_dynamic_limit<4, RowSummary::hash>();
  case 8:
    return tiled_dynamic_limit<8, RowSummary::hash>();
  default:
    throw std::invalid_argument("tiled kernel: unsupported k");
  }
}

} // namespace

auto check_tiled_fits(int k, std::int32_t neurons) -> void {
  const auto needed = tiled_shared_bytes(k, neurons);
  const auto limit = tiled_limit_for(k);
  if (needed > limit) {
    throw std::invalid_argument(
        "cuda.kernel=tiled: " + std::to_string(k) + " image(s) x " +
        std::to_string(neurons) + " neurons need " +
        std::to_string(needed / 1024) + " KB of shared memory per block, but " +
        "this GPU allows " + std::to_string(limit / 1024) +
        " KB; lower cuda.images_per_thread or use cuda.kernel=ell");
  }
}

auto launch_ell_relu_tiled(int k, RowSummary summary, float ymax, float bias,
                           EllView layer, ActivationsView yin,
                           ::cuda::std::span<const std::int32_t> in_rows,
                           ActivationsRef yout,
                           ::cuda::std::span<std::uint64_t> hashes,
                           ::cuda::std::span<std::int32_t> active) -> void {
  if (yout.rows == 0) {
    return;
  }
  const auto bytes = tiled_shared_bytes(k, yin.cols);
  switch (k) {
  case 1:
    launch_tiled_k<1>(summary, bytes, ymax, bias, layer, yin, in_rows, yout,
                      hashes, active);
    break;
  case 2:
    launch_tiled_k<2>(summary, bytes, ymax, bias, layer, yin, in_rows, yout,
                      hashes, active);
    break;
  case 4:
    launch_tiled_k<4>(summary, bytes, ymax, bias, layer, yin, in_rows, yout,
                      hashes, active);
    break;
  case 8:
    launch_tiled_k<8>(summary, bytes, ymax, bias, layer, yin, in_rows, yout,
                      hashes, active);
    break;
  default:
    // The switch would otherwise silently launch nothing.
    throw std::invalid_argument("launch_ell_relu_tiled: unsupported k");
  }
  check(cudaGetLastError());
}

/// Neurons per block in `ell_relu_warp_kernel`, one per warp
inline constexpr unsigned kWarpsPerBlock = kBlockSize / 32;

template <RowSummary S>
__global__ auto __launch_bounds__(kBlockSize)
    ell_relu_warp_kernel(float ymax, float bias, EllView layer,
                         ActivationsView yin,
                         ::cuda::std::span<const std::int32_t> in_rows,
                         ActivationsRef yout,
                         ::cuda::std::span<std::uint64_t> hashes,
                         ::cuda::std::span<std::int32_t> active) -> void {
  const auto row = static_cast<std::int64_t>(blockIdx.y);
  const unsigned lane = threadIdx.x % 32;
  const unsigned warp = threadIdx.x / 32;
  const auto neuron =
      static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  const bool computes = neuron < layer.rows; // uniform across the warp
  const std::int64_t in = (in_rows.empty() ? row : in_rows[row]) *
                          static_cast<std::int64_t>(yin.cols);

  // Lane j sums entries j, j + 32, ..., then a tree reduction gives every
  // lane the total.
  float sum = 0.0f;
  if (computes) {
    for (auto t = static_cast<std::int32_t>(lane); t < layer.width; t += 32) {
      const auto i = static_cast<std::int64_t>(t) * layer.rows + neuron;
      sum += layer.values[i] * yin.values[in + layer.indices[i]];
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
  }
  const float v = activate(sum, bias, ymax);
  if (computes && lane == 0) {
    yout.values[row * yout.cols + neuron] = v;
  }

  if constexpr (S != RowSummary::none) {
    __shared__ int any_nonzero[kWarpsPerBlock];
    [[maybe_unused]] __shared__ std::uint64_t
        partial[S == RowSummary::hash ? kWarpsPerBlock : 1];
    if (lane == 0) {
      any_nonzero[warp] = computes && v != 0.0f;
      if constexpr (S == RowSummary::hash) {
        partial[warp] = computes ? entry_hash(neuron, v) : 0;
      }
    }
    __syncthreads();
    if (warp == 0) {
      const bool any =
          __any_sync(0xffffffffu, lane < kWarpsPerBlock && any_nonzero[lane]);
      if (lane == 0 && any) {
        active[row] = 1;
      }
      if constexpr (S == RowSummary::hash) {
        const auto s = warp_sum(lane < kWarpsPerBlock ? partial[lane] : 0);
        if (lane == 0) {
          atomicAdd(reinterpret_cast<unsigned long long *>(&hashes[row]),
                    static_cast<unsigned long long>(s));
        }
      }
    }
  }
}

auto launch_ell_relu_warp(RowSummary summary, float ymax, float bias,
                          EllView layer, ActivationsView yin,
                          ::cuda::std::span<const std::int32_t> in_rows,
                          ActivationsRef yout,
                          ::cuda::std::span<std::uint64_t> hashes,
                          ::cuda::std::span<std::int32_t> active) -> void {
  if (yout.rows > kMaxWarpRows) {
    throw std::invalid_argument("launch_ell_relu_warp: too many rows");
  }
  if (yout.rows == 0) {
    return;
  }
  const dim3 grid((static_cast<unsigned>(layer.rows) + kWarpsPerBlock - 1) /
                      kWarpsPerBlock,
                  static_cast<unsigned>(yout.rows));
  const dim3 block(kBlockSize);
  switch (summary) {
  case RowSummary::none:
    ell_relu_warp_kernel<RowSummary::none><<<grid, block>>>(
        ymax, bias, layer, yin, in_rows, yout, hashes, active);
    break;
  case RowSummary::active:
    ell_relu_warp_kernel<RowSummary::active><<<grid, block>>>(
        ymax, bias, layer, yin, in_rows, yout, hashes, active);
    break;
  case RowSummary::hash:
    ell_relu_warp_kernel<RowSummary::hash><<<grid, block>>>(
        ymax, bias, layer, yin, in_rows, yout, hashes, active);
    break;
  }
  check(cudaGetLastError());
}

__global__ auto active_images_kernel(ActivationsView y,
                                     ::cuda::std::span<std::int32_t> active)
    -> void {
  const auto img = static_cast<std::int64_t>(blockIdx.x);
  if (img >= y.rows) {
    return;
  }

  const auto base = img * y.cols;
  int any = 0;
  for (auto col = static_cast<std::int64_t>(threadIdx.x); col < y.cols;
       col += blockDim.x) {
    any |= y.values[base + col] != 0.0f;
  }

  any = __syncthreads_or(any);
  if (threadIdx.x == 0) {
    active[img] = any != 0;
  }
}

__global__ auto
rows_equal_kernel(ActivationsView y,
                  ::cuda::std::span<const std::int32_t> candidates,
                  ::cuda::std::span<std::int32_t> equal) -> void {
  const auto row = static_cast<std::int64_t>(blockIdx.x);
  if (row >= y.rows) {
    return;
  }
  const auto other = static_cast<std::int64_t>(candidates[row]);
  if (other < 0 || other == row) {
    if (threadIdx.x == 0) {
      equal[row] = other == row;
    }
    return;
  }

  const auto a = row * y.cols;
  const auto b = other * y.cols;
  int differ = 0;
  for (auto col = static_cast<std::int64_t>(threadIdx.x); col < y.cols;
       col += blockDim.x) {
    differ |= __float_as_uint(y.values[a + col]) !=
              __float_as_uint(y.values[b + col]);
  }
  differ = __syncthreads_or(differ);
  if (threadIdx.x == 0) {
    equal[row] = !differ;
  }
}

namespace {

/// The element this thread handles in the element-wise helpers
__device__ auto element() -> std::int64_t {
  return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

} // namespace

__global__ auto iota_kernel(std::int32_t n, ::cuda::std::span<std::int32_t> out)
    -> void {
  if (const auto i = element(); i < n) {
    out[i] = static_cast<std::int32_t>(i);
  }
}

__global__ auto run_starts_kernel(std::int32_t n,
                                  ::cuda::std::span<const std::uint64_t> hashes,
                                  ::cuda::std::span<std::int32_t> start)
    -> void {
  if (const auto i = element(); i < n) {
    start[i] = (i == 0 || hashes[i] != hashes[i - 1])
                   ? static_cast<std::int32_t>(i)
                   : 0;
  }
}

__global__ auto
scatter_candidates_kernel(std::int32_t n,
                          ::cuda::std::span<const std::int32_t> rows,
                          ::cuda::std::span<const std::int32_t> run_start,
                          ::cuda::std::span<const std::int32_t> active,
                          ::cuda::std::span<std::int32_t> candidates) -> void {
  if (const auto i = element(); i < n) {
    const auto row = rows[i];
    candidates[row] = active[row] ? rows[run_start[i]] : -1;
  }
}

__global__ auto
dedup_heads_kernel(std::int32_t n, ::cuda::std::span<const std::int32_t> active,
                   ::cuda::std::span<const std::int32_t> candidates,
                   ::cuda::std::span<const std::int32_t> equal,
                   ::cuda::std::span<std::int32_t> heads) -> void {
  if (const auto r = element(); r < n) {
    heads[r] = active[r] && (candidates[r] == r || !equal[r]);
  }
}

__global__ auto
reduction_kernel(std::int32_t n, ::cuda::std::span<const std::int32_t> heads,
                 ::cuda::std::span<const std::int32_t> position,
                 ::cuda::std::span<const std::int32_t> candidates,
                 ::cuda::std::span<std::int32_t> keep,
                 ::cuda::std::span<std::int32_t> remap) -> void {
  const auto r = element();
  if (r >= n) {
    return;
  }
  if (heads[r]) {
    const auto to = position[r] - 1;
    keep[to] = static_cast<std::int32_t>(r);
    remap[r] = to;
    return;
  }
  // A merged row's candidate is always a head.
  const auto c = candidates.empty() ? -1 : candidates[r];
  remap[r] = c >= 0 ? position[c] - 1 : -1;
}

__global__ auto
compose_rows_kernel(std::int32_t n,
                    ::cuda::std::span<std::int32_t> row_of_image,
                    ::cuda::std::span<const std::int32_t> remap) -> void {
  if (const auto i = element(); i < n) {
    const auto row = row_of_image[i];
    row_of_image[i] = row >= 0 ? remap[row] : -1;
  }
}

} // namespace sdnn::cuda
