/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"
#include "reduce.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/strided_reduction.cuh>
#include <raft/matrix/init.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <type_traits>
#include <vector>

namespace raft {
namespace linalg {

template <typename T>
struct stridedReductionInputs {
  T tolerance;
  int rows, cols;
  unsigned long long int seed;
};

template <typename T>
void stridedReductionLaunch(
  const raft::resources& handle, T* dots, const T* data, int cols, int rows, bool inplace)
{
  auto dots_view = raft::make_device_vector_view(dots, cols);
  auto data_view = raft::make_device_matrix_view(data, rows, cols);
  strided_reduction(handle, data_view, dots_view, (T)0, inplace, raft::sq_op{});
}

template <typename T>
class stridedReductionTest : public ::testing::TestWithParam<stridedReductionInputs<T>> {
 public:
  stridedReductionTest()
    : params(::testing::TestWithParam<stridedReductionInputs<T>>::GetParam()),
      stream(resource::get_cuda_stream(handle).get()),
      data(params.rows * params.cols, stream),
      dots_exp(params.cols, stream),  // expected dot products (from test)
      dots_act(params.cols, stream)   // actual dot products (from prim)
  {
  }

 protected:
  void SetUp() override
  {
    raft::random::RngState r(params.seed);
    int rows = params.rows, cols = params.cols;
    int len = rows * cols;
    uniform(handle, r, data.data(), len, T(-1.0), T(1.0));  // initialize matrix to random

    // Perform reduction with default inplace = false first and inplace = true next

    naiveStridedReduction(dots_exp.data(),
                          data.data(),
                          cols,
                          rows,
                          stream,
                          T(0),
                          false,
                          raft::sq_op{},
                          raft::add_op{},
                          raft::identity_op{});
    naiveStridedReduction(dots_exp.data(),
                          data.data(),
                          cols,
                          rows,
                          stream,
                          T(0),
                          true,
                          raft::sq_op{},
                          raft::add_op{},
                          raft::identity_op{});
    raft::execute_with_dry_run_check(
      handle,
      [&](raft::resources const& h) {
        stridedReductionLaunch(h, dots_act.data(), data.data(), cols, rows, false);
        stridedReductionLaunch(h, dots_act.data(), data.data(), cols, rows, true);
      },
      raft::alloc_behavior::NO_ALLOCATIONS);
    resource::sync_stream(handle, stream);
  }

 protected:
  raft::resources handle;
  cudaStream_t stream;

  stridedReductionInputs<T> params;
  rmm::device_uvector<T> data, dots_exp, dots_act;
};

const std::vector<stridedReductionInputs<float>> inputsf = {{0.00001f, 1024, 32, 1234ULL},
                                                            {0.00001f, 1024, 64, 1234ULL},
                                                            {0.00001f, 1024, 128, 1234ULL},
                                                            {0.00001f, 1024, 256, 1234ULL}};

const std::vector<stridedReductionInputs<double>> inputsd = {{0.000000001, 1024, 32, 1234ULL},
                                                             {0.000000001, 1024, 64, 1234ULL},
                                                             {0.000000001, 1024, 128, 1234ULL},
                                                             {0.000000001, 1024, 256, 1234ULL}};

typedef stridedReductionTest<float> stridedReductionTestF;
TEST_P(stridedReductionTestF, Result)
{
  ASSERT_TRUE(devArrMatch(
    dots_exp.data(), dots_act.data(), params.cols, raft::CompareApprox<float>(params.tolerance)));
}

typedef stridedReductionTest<double> stridedReductionTestD;
TEST_P(stridedReductionTestD, Result)
{
  ASSERT_TRUE(devArrMatch(
    dots_exp.data(), dots_act.data(), params.cols, raft::CompareApprox<double>(params.tolerance)));
}

INSTANTIATE_TEST_CASE_P(stridedReductionTests, stridedReductionTestF, ::testing::ValuesIn(inputsf));

INSTANTIATE_TEST_CASE_P(stridedReductionTests, stridedReductionTestD, ::testing::ValuesIn(inputsd));

/*
 * The reduced dimension is mapped onto the y dimension of the grid, which CUDA limits to 65535
 * blocks. That is far fewer blocks than the number of rows a caller may reduce along, so the grid
 * must be bounded and the kernels must stride over the remaining rows.
 */
TEST(stridedReductionTest, LargeReducedDimension)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);
  // More rows than the largest grid the kernels are launched with can cover one row per thread.
  constexpr int64_t kRows = 8'400'000;
  constexpr int64_t kCols = 2;

  auto data = raft::make_device_matrix<float, int64_t>(handle, kRows, kCols);
  raft::matrix::fill(handle, data.view(), 1.0f);
  auto data_view = raft::make_const_mdspan(data.view());

  // Summing into the input type takes the compensated-summation path.
  auto sums_same_type = raft::make_device_vector<float, int64_t>(handle, kCols);
  strided_reduction(handle, data_view, sums_same_type.view(), 0.0f);

  // Summing into a wider type takes the generic path, which handles an arbitrary reduce operation.
  auto sums_wider_type = raft::make_device_vector<double, int64_t>(handle, kCols);
  strided_reduction(handle, data_view, sums_wider_type.view(), 0.0, false, raft::cast_op<double>{});

  resource::sync_stream(handle, stream);

  ASSERT_TRUE(devArrMatch(static_cast<float>(kRows),
                          sums_same_type.data_handle(),
                          kCols,
                          raft::CompareApprox<float>(1e-6f),
                          stream.get()));
  ASSERT_TRUE(devArrMatch(static_cast<double>(kRows),
                          sums_wider_type.data_handle(),
                          kCols,
                          raft::CompareApprox<double>(1e-12),
                          stream.get()));
}

struct ValuePlusRowIndexOp {
  template <typename RowIdx>
  __device__ double operator()(float val, RowIdx& row) const
  {
    static_assert(std::is_same_v<RowIdx, int>,
                  "stridedReduction must pass IdxType lvalue to main_op");
    return val != 0.0f ? static_cast<double>(val) + static_cast<double>(row) : 0.0;
  }
};

/*
 * Regression test for 32-bit index overflow when individual dimensions (N, D) fit in int32
 * (the default IdxType), but linear offsets colStart + j * D exceed INT_MAX (N * D - 1 > INT_MAX),
 * or loop increments j += stride overflow near INT_MAX.
 */
TEST(stridedReductionTest, LargeInt32LinearIndex)
{
  size_t free_bytes  = 0;
  size_t total_bytes = 0;
  RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  constexpr size_t kRequiredFreeBytes = 10ULL << 30;
  if (free_bytes < kRequiredFreeBytes) {
    GTEST_SKIP() << "Skipping test: requires at least 10 GiB of free device memory";
  }

  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);

  constexpr int kCols          = 27;
  constexpr int kOverflowRow   = std::numeric_limits<int>::max() / kCols + 1;
  constexpr int kRows          = kOverflowRow + 2;
  constexpr size_t kTotalElems = static_cast<size_t>(kRows) * static_cast<size_t>(kCols);
  static_assert(kTotalElems >= static_cast<size_t>(std::numeric_limits<int>::max()));

  rmm::device_uvector<float> data(kTotalElems, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(data.data(), 0, kTotalElems * sizeof(float), stream.get()));

  // Row kOverflowRow - 1 straddles the addition-overflow boundary (col 11 reaches INT_MAX + 1);
  // row kOverflowRow is the first row where j * kCols itself exceeds INT_MAX.
  const std::vector<size_t> sentinel_rows = {0, kOverflowRow - 1, kOverflowRow, kRows - 1};
  const std::vector<float> row_weights    = {1.0f, 2.0f, 4.0f, 8.0f};
  std::vector<std::vector<float>> sentinel_bufs(sentinel_rows.size(), std::vector<float>(kCols));
  for (size_t s = 0; s < sentinel_rows.size(); ++s) {
    for (int c = 0; c < kCols; ++c) {
      sentinel_bufs[s][c] = row_weights[s] * static_cast<float>(c + 1);
    }
    raft::update_device(data.data() + sentinel_rows[s] * static_cast<size_t>(kCols),
                        sentinel_bufs[s].data(),
                        kCols,
                        stream);
  }

  // Use the pointer-based stridedReduction overload because kRows * kCols exceeds INT_MAX,
  // which violates the int-indexed mdspan layout_right precondition on required_span_size().
  // Path 1: compensated summation kernel (stridedSummationKernel, float -> float)
  auto sums_same_type = raft::make_device_vector<float, int>(handle, kCols);
  stridedReduction<float, float, int>(
    sums_same_type.data_handle(), data.data(), kCols, kRows, 0.0f, stream.get());

  // Path 2: generic reduction kernel (stridedReductionKernel, float -> double) combined with
  // exact int lvalue row-index verification past the INT_MAX boundary
  auto sums_with_row_idx = raft::make_device_vector<double, int>(handle, kCols);
  stridedReduction<float, double, int>(sums_with_row_idx.data_handle(),
                                       data.data(),
                                       kCols,
                                       kRows,
                                       0.0,
                                       stream.get(),
                                       false,
                                       ValuePlusRowIndexOp{});

  const double expected_row_sum = static_cast<double>(kOverflowRow - 1) +
                                  static_cast<double>(kOverflowRow) +
                                  static_cast<double>(kRows - 1);
  std::vector<float> expected_f(kCols);
  std::vector<double> expected_d(kCols);
  for (int c = 0; c < kCols; ++c) {
    expected_f[c] = 15.0f * static_cast<float>(c + 1);
    expected_d[c] = 15.0 * static_cast<double>(c + 1) + expected_row_sum;
  }
  rmm::device_uvector<float> d_expected_f(kCols, stream);
  rmm::device_uvector<double> d_expected_d(kCols, stream);
  raft::update_device(d_expected_f.data(), expected_f.data(), kCols, stream);
  raft::update_device(d_expected_d.data(), expected_d.data(), kCols, stream);

  resource::sync_stream(handle, stream);

  ASSERT_TRUE(devArrMatch(d_expected_f.data(),
                          sums_same_type.data_handle(),
                          kCols,
                          raft::CompareApprox<float>(1e-6f),
                          stream.get()));
  ASSERT_TRUE(devArrMatch(d_expected_d.data(),
                          sums_with_row_idx.data_handle(),
                          kCols,
                          raft::CompareApprox<double>(1e-12),
                          stream.get()));

  // Path 3: verify j += stride terminates without signed int32 overflow when N == INT_MAX (D == 1)
  const std::vector<float> zero_row(kCols, 0.0f);
  for (size_t row : sentinel_rows) {
    raft::update_device(
      data.data() + row * static_cast<size_t>(kCols), zero_row.data(), kCols, stream);
  }
  constexpr int kMaxIntRows = std::numeric_limits<int>::max();
  const float first_val     = 1.0f;
  const float last_val      = 2.0f;
  raft::update_device(data.data(), &first_val, 1, stream);
  raft::update_device(data.data() + static_cast<size_t>(kMaxIntRows - 1), &last_val, 1, stream);

  auto max_rows_view = raft::make_device_matrix_view<const float, int>(data.data(), kMaxIntRows, 1);
  auto max_sum_f     = raft::make_device_vector<float, int>(handle, 1);
  auto max_sum_d     = raft::make_device_vector<double, int>(handle, 1);
  strided_reduction(handle, max_rows_view, max_sum_f.view(), 0.0f);
  strided_reduction(handle, max_rows_view, max_sum_d.view(), 0.0, false, raft::cast_op<double>{});

  resource::sync_stream(handle, stream);

  ASSERT_TRUE(
    devArrMatch(3.0f, max_sum_f.data_handle(), 1, raft::CompareApprox<float>(1e-6f), stream.get()));
  ASSERT_TRUE(
    devArrMatch(3.0, max_sum_d.data_handle(), 1, raft::CompareApprox<double>(1e-12), stream.get()));
}

}  // end namespace linalg
}  // end namespace raft
