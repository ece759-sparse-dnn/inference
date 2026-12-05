#include "sdnn/backend.hpp"

#include <string_view>

namespace sdnn {

#ifdef CUDA_ENABLED
namespace {

/// `cuda_coarse_dedup`: every row optimization, with host setup
constexpr CudaOptions kCoarseDedup{.images_per_thread = 8,
                                   .compact_on = Where::gpu,
                                   .dedup_every = 1,
                                   .dedup_backoff = true,
                                   .warp_rows = 8};

constexpr auto with_gpu_setup(CudaOptions cuda) -> CudaOptions {
  cuda.setup = Where::gpu;
  return cuda;
}

} // namespace
#endif

std::span<const Backend> backends() {
  static constexpr Backend all[] = {
      {"serial", infer_serial},
      {"openmp", infer_openmp},
#ifdef CUDA_ENABLED
      {"cuda", infer_cuda, "cuda"},
      {"cuda_compact8", infer_cuda, "cuda", {.cuda = {.compact_after = 8}}},
      {"cuda_coarse", infer_cuda, "cuda", {.cuda = {.images_per_thread = 4}}},
      {"cuda_gpu_setup", infer_cuda, "cuda", {.cuda = {.setup = Where::gpu}}},
      {"cuda_dedup_auto",
       infer_cuda,
       "cuda",
       {.cuda = {.dedup_every = 1, .dedup_backoff = true}}},
      {"cuda_coarse_dedup", infer_cuda, "cuda", {.cuda = kCoarseDedup}},
      {"cuda_best", infer_cuda, "cuda", {.cuda = with_gpu_setup(kCoarseDedup)}},
      {"cuda_tiled", infer_cuda, "cuda", {.cuda = {.kernel = CudaKernel::tiled}}},
      {"cuda_tiled_dedup",
       infer_cuda,
       "cuda",
       {.cuda = {.kernel = CudaKernel::tiled,
                 .images_per_thread = 2,
                 .compact_on = Where::gpu,
                 .dedup_every = 1,
                 .dedup_backoff = true,
                 .warp_rows = 8}}},
#endif
  };
  return all;
}

bool accepts(const Backend &backend, std::string_view key) {
  return !backend.option_group.empty() &&
         key.substr(0, key.find('.')) == backend.option_group;
}

} // namespace sdnn
