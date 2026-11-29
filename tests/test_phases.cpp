#include <gtest/gtest.h>

#include "sdnn/config.hpp"
#include "sdnn/phases.hpp"

TEST(Phases, RecordWithoutTimesIsANoOp) {
  const sdnn::InferOptions options;
  EXPECT_EQ(options.phases, nullptr);
  sdnn::record_phase(options, "upload", 1.0); // must not crash
}

TEST(Phases, RecordAppendsInOrderThroughConstOptions) {
  sdnn::PhaseTimes times;
  sdnn::InferOptions options;
  options.phases = &times;
  const sdnn::InferOptions &as_backend_sees_it = options;

  sdnn::record_phase(as_backend_sees_it, "upload", 1.5);
  sdnn::record_phase(as_backend_sees_it, "layers", 20.0);

  ASSERT_EQ(times.phases.size(), 2u);
  EXPECT_EQ(times.phases[0].name, "upload");
  EXPECT_DOUBLE_EQ(times.phases[0].ms, 1.5);
  EXPECT_EQ(times.phases[1].name, "layers");
  EXPECT_DOUBLE_EQ(times.phases[1].ms, 20.0);
}
