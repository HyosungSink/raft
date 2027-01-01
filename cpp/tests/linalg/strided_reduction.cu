/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"
#include "reduce.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/strided_reduction.cuh>
#include <raft/matrix/init.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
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

void fillLargeNonUniformMatrix(const raft::resources& handle,
                               raft::device_matrix_view<float, int64_t> data,
                               int64_t rows,
                               int64_t cols)
{
  // Populate non-uniform values across both rows and columns, including row (rows - 1) whose
  // linear offsets all lie strictly above INT_MAX, while keeping column sums exact in float32.
  raft::linalg::map_offset(handle, data, [rows, cols] __device__(int64_t offset) {
    const int64_t row = offset / cols;
    const int64_t col = offset % cols;
    if (row == rows - 1) { return static_cast<float>(col + 10); }
    return (((row + col) & 3) == 0) ? 1.0f : 0.0f;
  });
}

/*
 * When rows and cols each fit in signed 32-bit int but rows * cols exceeds INT_MAX, internal offset
 * arithmetic must widen to 64-bit so strided element indexing does not overflow.
 */
TEST(stridedReductionTest, LargeTotalElementCountInt32Index)
{
  constexpr int kRows = (1 << 23) + 1;
  constexpr int kCols = 256;
  constexpr std::size_t kRequiredBytes =
    static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kCols) * sizeof(float) +
    (std::size_t{2} << 30);

  std::size_t free_bytes  = 0;
  std::size_t total_bytes = 0;
  RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  if (free_bytes < kRequiredBytes) { GTEST_SKIP() << "needs ~10 GiB of free device memory"; }

  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);

  auto data = raft::make_device_matrix<float, int64_t>(
    handle, static_cast<int64_t>(kRows), static_cast<int64_t>(kCols));

  fillLargeNonUniformMatrix(handle, data.view(), kRows, kCols);

  std::vector<float> expected_host_f(kCols);
  std::vector<double> expected_host_d(kCols);
  for (int col = 0; col < kCols; ++col) {
    const int64_t sum    = (int64_t{1} << 21) + col + 10;
    expected_host_f[col] = static_cast<float>(sum);
    expected_host_d[col] = static_cast<double>(sum);
  }
  auto expected_f = raft::make_device_vector<float, int64_t>(handle, kCols);
  auto expected_d = raft::make_device_vector<double, int64_t>(handle, kCols);
  raft::copy(expected_f.data_handle(), expected_host_f.data(), kCols, stream);
  raft::copy(expected_d.data_handle(), expected_host_d.data(), kCols, stream);

  // Pointer-based stridedReduction defaults IdxType = int (whereas make_device_matrix_view defaults
  // to std::uint32_t and requires extents.size() to fit in its index_type).
  auto sums_same_type_i32 = raft::make_device_vector<float, int>(handle, kCols);
  raft::linalg::stridedReduction<float, float, int>(
    sums_same_type_i32.data_handle(), data.data_handle(), kCols, kRows, 0.0f, stream.get());

  auto sums_wider_type_i32 = raft::make_device_vector<double, int>(handle, kCols);
  raft::linalg::stridedReduction<float, double, int>(sums_wider_type_i32.data_handle(),
                                                     data.data_handle(),
                                                     kCols,
                                                     kRows,
                                                     0.0,
                                                     stream.get(),
                                                     false,
                                                     raft::cast_op<double>{});

  // 64-bit int64_t index path via mdspan control
  auto data_view_i64      = raft::make_const_mdspan(data.view());
  auto sums_same_type_i64 = raft::make_device_vector<float, int64_t>(handle, kCols);
  strided_reduction(handle, data_view_i64, sums_same_type_i64.view(), 0.0f);

  ASSERT_TRUE(devArrMatch(expected_f.data_handle(),
                          sums_same_type_i32.data_handle(),
                          kCols,
                          raft::CompareApprox<float>(0.0f),
                          stream.get()));
  ASSERT_TRUE(devArrMatch(expected_d.data_handle(),
                          sums_wider_type_i32.data_handle(),
                          kCols,
                          raft::CompareApprox<double>(1e-12),
                          stream.get()));
  ASSERT_TRUE(devArrMatch(expected_f.data_handle(),
                          sums_same_type_i64.data_handle(),
                          kCols,
                          raft::CompareApprox<float>(0.0f),
                          stream.get()));
}

template <typename IdxType>
void verifyIndexAwareMainLambda()
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle);

  constexpr int kRows = 17;
  constexpr int kCols = 5;

  std::vector<float> host_data(kRows * kCols);
  std::vector<float> expected_f(kCols, 0.0f);
  std::vector<double> expected_d(kCols, 0.0);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const float val          = static_cast<float>((r + 1) * 3 + c);
      host_data[r * kCols + c] = val;
      expected_f[c] += val * static_cast<float>(r + 1);
      expected_d[c] += static_cast<double>(val) * static_cast<double>(r + 1);
    }
  }

  auto data = raft::make_device_matrix<float, IdxType>(
    handle, static_cast<IdxType>(kRows), static_cast<IdxType>(kCols));
  raft::copy(data.data_handle(), host_data.data(), host_data.size(), stream);

  auto expected_dev_f =
    raft::make_device_vector<float, IdxType>(handle, static_cast<IdxType>(kCols));
  auto expected_dev_d =
    raft::make_device_vector<double, IdxType>(handle, static_cast<IdxType>(kCols));
  raft::copy(expected_dev_f.data_handle(), expected_f.data(), kCols, stream);
  raft::copy(expected_dev_d.data_handle(), expected_d.data(), kCols, stream);

  auto weighted_f = [] __device__(float val, auto row_idx) {
    static_assert(std::is_same_v<decltype(row_idx), IdxType>);
    return val * static_cast<float>(row_idx + 1);
  };
  auto weighted_d = [] __device__(float val, auto row_idx) {
    static_assert(std::is_same_v<decltype(row_idx), IdxType>);
    return static_cast<double>(val) * static_cast<double>(row_idx + 1);
  };

  auto out_f = raft::make_device_vector<float, IdxType>(handle, static_cast<IdxType>(kCols));
  auto out_d = raft::make_device_vector<double, IdxType>(handle, static_cast<IdxType>(kCols));

  if constexpr (std::is_same_v<IdxType, int>) {
    raft::linalg::stridedReduction<float, float, int>(out_f.data_handle(),
                                                      data.data_handle(),
                                                      static_cast<int>(kCols),
                                                      static_cast<int>(kRows),
                                                      0.0f,
                                                      stream.get(),
                                                      false,
                                                      weighted_f);
    raft::linalg::stridedReduction<float, double, int>(out_d.data_handle(),
                                                       data.data_handle(),
                                                       static_cast<int>(kCols),
                                                       static_cast<int>(kRows),
                                                       0.0,
                                                       stream.get(),
                                                       false,
                                                       weighted_d);
  } else {
    auto data_view = raft::make_const_mdspan(data.view());
    strided_reduction(handle, data_view, out_f.view(), 0.0f, false, weighted_f);
    strided_reduction(handle, data_view, out_d.view(), 0.0, false, weighted_d);
  }

  ASSERT_TRUE(devArrMatch(expected_dev_f.data_handle(),
                          out_f.data_handle(),
                          kCols,
                          raft::CompareApprox<float>(1e-6f),
                          stream.get()));
  ASSERT_TRUE(devArrMatch(expected_dev_d.data_handle(),
                          out_d.data_handle(),
                          kCols,
                          raft::CompareApprox<double>(1e-12),
                          stream.get()));
}

TEST(stridedReductionTest, IndexAwareFunctorPassesRowIndex)
{
  verifyIndexAwareMainLambda<int>();
  verifyIndexAwareMainLambda<int64_t>();
}

}  // end namespace linalg
}  // end namespace raft
