#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sdnn/backend.hpp"
#include "sdnn/config.hpp"
#include "sdnn/util.hpp"

class BackendTest : public testing::TestWithParam<sdnn::Backend> {
protected:
  static inline std::optional<sdnn::Dataset> dataset;

  static void SetUpTestSuite() {
    const char *env = std::getenv("SDNN_DATA_DIR");
    const std::filesystem::path root = env ? env : SDNN_DEFAULT_DATA_DIR;
    const auto dir = root / "bin" / "neuron1024";
    if (!std::filesystem::exists(dir / ".done")) {
      return;
    }
    dataset = sdnn::load_dataset(dir);
  }

  static void TearDownTestSuite() { dataset.reset(); }

  void SetUp() override {
    if (!dataset.has_value()) {
      GTEST_SKIP() << "no converted dataset";
    }
  }
};

INSTANTIATE_TEST_SUITE_P(
    AllBackends, BackendTest, testing::ValuesIn(sdnn::backends()),
    [](const testing::TestParamInfo<BackendTest::ParamType> &info) {
      return std::string(info.param.name);
    });

TEST_P(BackendTest, MatchesTruth) {
  const auto &backend = GetParam();
  const auto &truth = dataset->categories.at(120);

  try {
    auto result = backend.infer(*dataset, 120, backend.preset);
    ASSERT_EQ(result.size(), truth.size());
    EXPECT_EQ(result, truth);
  } catch (const sdnn::not_implemented &e) {
    GTEST_SKIP() << e.what();
  }
}

#ifdef CUDA_ENABLED
TEST(CudaCompaction, PreservesOriginalIdsAsRowsDie) {
  sdnn::Dataset d;
  d.bias = -1;
  d.ymax = 32;
  d.images = {5, 1, {0, 0, 1, 2, 2, 3}, {0, 0, 0}, {11, 9, 13}};
  auto &w = d.layers;
  w.neurons = w.nnz_per_layer = 1;
  w.num_layers = 13;
  for (int l = 0; l < w.num_layers; ++l) {
    w.indptr.insert(w.indptr.end(), {0, 1});
    w.indices.push_back(0);
    w.values.push_back(1);
  }
  const auto compact = [&d](int layers, int after) {
    return sdnn::infer_cuda(d, layers, {.cuda = {.compact_after = after}});
  };
  const std::vector<std::int32_t> both{1, 4}, last{4};
  EXPECT_EQ(compact(10, 8), both);
  EXPECT_EQ(compact(11, 10), last);
  EXPECT_TRUE(compact(13, 8).empty());

  d.images = {2, 1, {0, 1, 2}, {0, 0}, {9, 11}};
  EXPECT_EQ(compact(10, 8), (std::vector<std::int32_t>{1}));
  EXPECT_TRUE(compact(13, 12).empty());

  EXPECT_THROW(compact(10, 10), std::invalid_argument);
}

TEST(CudaCompaction, RepeatedCompactionComposesIds) {
  // As above: images 1, 2 and 4 hold 11, 9 and 13; 0 and 3 are blank.
  sdnn::Dataset d;
  d.bias = -1;
  d.ymax = 32;
  d.images = {5, 1, {0, 0, 1, 2, 2, 3}, {0, 0, 0}, {11, 9, 13}};
  auto &w = d.layers;
  w.neurons = w.nnz_per_layer = 1;
  w.num_layers = 13;
  for (int l = 0; l < w.num_layers; ++l) {
    w.indptr.insert(w.indptr.end(), {0, 1});
    w.indices.push_back(0);
    w.values.push_back(1);
  }
  for (const auto where : {sdnn::Where::host, sdnn::Where::gpu}) {
    SCOPED_TRACE(where == sdnn::Where::gpu ? "compact_on=gpu" : "host");
    const auto compact = [&d, where](int layers, int after, int every) {
      return sdnn::infer_cuda(d, layers,
                              {.cuda = {.compact_after = after,
                                        .compact_every = every,
                                        .compact_on = where}});
    };
    const std::vector<std::int32_t> both{1, 4}, last{4};
    EXPECT_EQ(compact(10, 2, 3), both); // compacts after 2, 5 and 8 layers
    EXPECT_EQ(compact(11, 2, 4), last); // the 9 is dropped at layer 10
    EXPECT_EQ(compact(10, 8, 0), both);
    EXPECT_TRUE(compact(13, 4, 2).empty());
    EXPECT_TRUE(compact(13, 12, 0).empty());
    EXPECT_THROW(compact(10, 0, 2), std::invalid_argument);
  }
}

// One neuron, weight 1, bias -1: an image with value v loses 1 per layer and
// is active after L layers iff v > L (capped at ymax first).
TEST(CudaDedup, MergedRowsKeepEveryImage) {
  sdnn::Dataset d;
  d.bias = -1;
  d.ymax = 32;
  // Image 0 is blank; 1 and 3 are duplicates (11), as are 2 and 5 (9).
  d.images = {6, 1, {0, 0, 1, 2, 3, 4, 5}, {0, 0, 0, 0, 0}, {11, 9, 11, 13, 9}};
  auto &w = d.layers;
  w.neurons = w.nnz_per_layer = 1;
  w.num_layers = 13;
  for (int l = 0; l < w.num_layers; ++l) {
    w.indptr.insert(w.indptr.end(), {0, 1});
    w.indices.push_back(0);
    w.values.push_back(1);
  }
  for (const auto where : {sdnn::Where::host, sdnn::Where::gpu}) {
    SCOPED_TRACE(where == sdnn::Where::gpu ? "compact_on=gpu" : "host");
    const auto run = [&d, where](int layers, int every, int compact = 0) {
      return sdnn::infer_cuda(d, layers,
                              {.cuda = {.compact_after = compact,
                                        .compact_on = where,
                                        .dedup_every = every}});
    };
    const std::vector<std::int32_t> eleven_up{1, 3, 4}, thirteen{4};
    EXPECT_EQ(run(10, 1), eleven_up);
    EXPECT_EQ(run(11, 1), thirteen);
    EXPECT_TRUE(run(13, 1).empty());
    EXPECT_EQ(run(9, 3), eleven_up); // the 9s die exactly at layer 9
    EXPECT_EQ(run(12, 4, 2), thirteen);
    EXPECT_EQ(run(10, 20), eleven_up); // never reaches a dedup point

    EXPECT_THROW(run(10, -1), std::invalid_argument);

    // Backoff: the rows stay distinct, so the interval keeps doubling.
    const auto backoff = [&d, where](int layers, int every) {
      return sdnn::infer_cuda(d, layers,
                              {.cuda = {.compact_on = where,
                                        .dedup_every = every,
                                        .dedup_backoff = true}});
    };
    EXPECT_EQ(backoff(10, 1), eleven_up);
    EXPECT_EQ(backoff(11, 1), thirteen);
    EXPECT_TRUE(backoff(13, 1).empty());
    EXPECT_EQ(backoff(12, 3), thirteen);
  }
}

TEST(CudaDedup, RowsThatBecomeEqualAreMerged) {
  // ymax 10 clamps images 0 and 1 to the same value after one layer.
  sdnn::Dataset d;
  d.bias = -1;
  d.ymax = 10;
  d.images = {3, 1, {0, 1, 2, 3}, {0, 0, 0}, {11, 12, 5}};
  auto &w = d.layers;
  w.neurons = w.nnz_per_layer = 1;
  w.num_layers = 12;
  for (int l = 0; l < w.num_layers; ++l) {
    w.indptr.insert(w.indptr.end(), {0, 1});
    w.indices.push_back(0);
    w.values.push_back(1);
  }
  for (const auto where : {sdnn::Where::host, sdnn::Where::gpu}) {
    for (const bool backoff : {false, true}) {
      SCOPED_TRACE(std::string(where == sdnn::Where::gpu ? "gpu" : "host") +
                   (backoff ? ", backoff" : ", fixed"));
      const auto run = [&d, where, backoff](int layers) {
        return sdnn::infer_cuda(d, layers,
                                {.cuda = {.compact_on = where,
                                          .dedup_every = 2,
                                          .dedup_backoff = backoff}});
      };
      EXPECT_EQ(run(4), (std::vector<std::int32_t>{0, 1, 2}));
      EXPECT_EQ(run(10), (std::vector<std::int32_t>{0, 1}));
      // With backoff, dedup stops at one row, which must still die.
      EXPECT_TRUE(run(11).empty());
    }
  }
}
#endif

namespace {

constexpr sdnn::Backend kGpuLike{"gpu_like", nullptr, "cuda"};
constexpr sdnn::Backend kNoOptions{"no_options", nullptr};

} // namespace

TEST(SetOption, ParsesInteger) {
  sdnn::InferOptions options;
  sdnn::set_option(options, "cuda.compact_after", "7");
  EXPECT_EQ(options.cuda.compact_after, 7);
  sdnn::set_option(options, "cuda.compact_every", "4");
  EXPECT_EQ(options.cuda.compact_every, 4);
  sdnn::set_option(options, "cuda.images_per_thread", "8");
  EXPECT_EQ(options.cuda.images_per_thread, 8);
  sdnn::set_option(options, "cuda.dedup_every", "2");
  EXPECT_EQ(options.cuda.dedup_every, 2);
  sdnn::set_option(options, "cuda.dedup_backoff", "on");
  EXPECT_TRUE(options.cuda.dedup_backoff);
  sdnn::set_option(options, "cuda.warp_rows", "64");
  EXPECT_EQ(options.cuda.warp_rows, 64);
}

TEST(SetOption, ImagesPerThreadMustBeInstantiated) {
  sdnn::InferOptions options;
  for (const char *k : {"3", "16"}) {
    EXPECT_THROW(sdnn::set_option(options, "cuda.images_per_thread", k),
                 std::invalid_argument)
        << k;
  }
}

TEST(SetOption, UnknownKeyThrows) {
  sdnn::InferOptions options;
  EXPECT_THROW(sdnn::set_option(options, "cuda.nope", "1"),
               std::invalid_argument);
}

TEST(SetOption, MalformedValueThrows) {
  sdnn::InferOptions options;
  EXPECT_THROW(sdnn::set_option(options, "cuda.compact_after", "8x"),
               std::invalid_argument);
  EXPECT_THROW(sdnn::set_option(options, "cuda.compact_after", ""),
               std::invalid_argument);
}

TEST(SetOption, OutOfRangeIntegerThrows) {
  sdnn::InferOptions options;
  EXPECT_THROW(sdnn::set_option(options, "cuda.compact_after", "-1"),
               std::invalid_argument);
  EXPECT_THROW(sdnn::set_option(options, "cuda.images_per_thread", "0"),
               std::invalid_argument);
  EXPECT_THROW(sdnn::set_option(options, "cuda.batch", "-1"),
               std::invalid_argument);
}

TEST(SetOption, MalformedEnumThrows) {
  sdnn::InferOptions options;
  EXPECT_THROW(sdnn::set_option(options, "cuda.setup", "cpu"),
               std::invalid_argument);
  EXPECT_THROW(sdnn::set_option(options, "cuda.kernel", ""),
               std::invalid_argument);
  EXPECT_THROW(sdnn::set_option(options, "cuda.stream_weights", "yes"),
               std::invalid_argument);
}

// Every key accepts its default value, so sweeps can spell out the baseline.
TEST(SetOption, DefaultsAreAccepted) {
  sdnn::InferOptions options;
  sdnn::set_option(options, "cuda.setup", "host");
  sdnn::set_option(options, "cuda.batch", "0");
  sdnn::set_option(options, "cuda.stream_weights", "off");
  sdnn::set_option(options, "cuda.kernel", "ell");
  sdnn::set_option(options, "cuda.images_per_thread", "1");
  sdnn::set_option(options, "cuda.compact_every", "0");
  sdnn::set_option(options, "cuda.compact_on", "host");
  sdnn::set_option(options, "cuda.dedup_every", "0");
  sdnn::set_option(options, "cuda.dedup_backoff", "0");
  sdnn::set_option(options, "cuda.warp_rows", "0");
  sdnn::set_option(options, "cuda.tiled_min_blocks", "0");
  EXPECT_EQ(options.cuda.setup, sdnn::Where::host);
  EXPECT_EQ(options.cuda.kernel, sdnn::CudaKernel::ell);
  EXPECT_FALSE(options.cuda.stream_weights);
}

TEST(SetOption, SelectsTiledKernel) {
  sdnn::InferOptions options;
  sdnn::set_option(options, "cuda.kernel", "tiled");
  EXPECT_EQ(options.cuda.kernel, sdnn::CudaKernel::tiled);
}

// Remove a key from this list when its optimization lands.
TEST(SetOption, PendingOptimizationsAreRejected) {
  const std::pair<const char *, const char *> pending[] = {
      {"cuda.stream_weights", "1"},
  };
  for (const auto &[key, value] : pending) {
    sdnn::InferOptions options;
    EXPECT_THROW(sdnn::set_option(options, key, value), sdnn::not_implemented)
        << key << '=' << value;
  }
}

TEST(Validate, AcceptsDefaultsAndEveryPreset) {
  EXPECT_NO_THROW(sdnn::validate({}, 0));
  EXPECT_NO_THROW(sdnn::validate({.compact_after = 8, .compact_every = 4}, 9));
  for (const auto &backend : sdnn::backends()) {
    EXPECT_NO_THROW(sdnn::validate(backend.preset.cuda, 120)) << backend.name;
  }
}

// One case per rule; each breaks only that rule.
TEST(Validate, RejectsEachRule) {
  struct Case {
    const char *rule;
    sdnn::CudaOptions cuda;
    int layers;
  };
  const Case cases[] = {
      {"negative batch", {.batch = -1}, 10},
      {"images_per_thread 3", {.images_per_thread = 3}, 10},
      {"images_per_thread 0", {.images_per_thread = 0}, 10},
      {"negative compact_after", {.compact_after = -1}, 10},
      {"compact_after at the last layer", {.compact_after = 10}, 10},
      {"compact_after past the last layer", {.compact_after = 11}, 10},
      {"compact_every without compact_after", {.compact_every = 2}, 10},
      {"negative compact_every",
       {.compact_after = 2, .compact_every = -1},
       10},
      {"negative dedup_every", {.dedup_every = -1}, 10},
      {"negative warp_rows", {.warp_rows = -1}, 10},
      {"warp_rows past one grid", {.warp_rows = sdnn::kMaxWarpRows + 1}, 10},
  };
  for (const auto &c : cases) {
    EXPECT_THROW(sdnn::validate(c.cuda, c.layers), std::invalid_argument)
        << c.rule;
  }
}

TEST(Accepts, MatchesOptionGroup) {
  EXPECT_TRUE(sdnn::accepts(kGpuLike, "cuda.compact_after"));
  EXPECT_FALSE(sdnn::accepts(kGpuLike, "cudax.compact_after"));
  EXPECT_FALSE(sdnn::accepts(kNoOptions, "cuda.compact_after"));
}

TEST(Accepts, RegisteredCpuBackendsRejectGpuOptions) {
  for (const auto &backend : sdnn::backends()) {
    if (backend.option_group.empty()) {
      EXPECT_FALSE(sdnn::accepts(backend, "cuda.compact_after"))
          << backend.name;
    }
  }
}

TEST(Backends, PresetNamesAreUnique) {
  const auto all = sdnn::backends();
  for (std::size_t i = 0; i < all.size(); ++i) {
    for (std::size_t j = i + 1; j < all.size(); ++j) {
      EXPECT_NE(all[i].name, all[j].name);
    }
  }
}
