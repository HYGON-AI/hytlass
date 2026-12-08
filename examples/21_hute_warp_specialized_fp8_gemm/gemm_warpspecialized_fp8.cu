/***************************************************************************************************
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "hute/tensor.hpp"

#include "collective/builder.hpp"
#include "collective/gfx938_warpspecialized_epilogue.hpp"
#include "device/gemm_universal_adapter.h"
#include "kernel/gfx938_kernel_warpspecialized.hpp"

#include "hytlass/epilogue/thread/linear_combination.h"
#include "hytlass/conv/convolution.h"
#include "hytlass/gemm/collective/collective_builder.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/matrix_coord.h"
#include "hytlass/gemm/kernel/gfx928_gemm.hpp"
#include "hytlass/util/command_line.h"
#include "hytlass/util/packed_stride.hpp"
#include "hytlass/util/reference/host/tensor_compare.h"
#include "hytlass/util/reference/host/tensor_copy.h"
#include "hytlass/util/reference/host/tensor_fill.h"
#include "hytlass/util/host_tensor.h"
#include "hytlass/util/reference/device/gett.hpp"

namespace {

using namespace hute;

using ElementA = float_e4m3_t;
using ElementB = float_e4m3_t;
using ElementAccumulator = float;
using ElementC = hytlass::bfloat16_t;
using ElementD = ElementC;

using LayoutA = hytlass::layout::RowMajor;
using LayoutB = hytlass::layout::ColumnMajor;
using TileShape = Shape<_256, _256, _128>;
using WarpShape = Shape<_1, _8, _1>;
using InstructionShape = Shape<_16, _16, _32>;
using ClusterShape = Shape<_1, _1, _1>;

using LayoutC = hytlass::layout::RowMajor;
using LayoutD = hytlass::layout::RowMajor;
using CollectiveEpilogue =
    typename hytlass::epilogue::collective::CollectiveBuilder<
        hytlass::arch::Gfx938,
        hytlass::arch::OpClassTensorOp,
        TileShape, ClusterShape,
        hytlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, float,
        ElementC, LayoutC, 8,
        ElementD, LayoutD, 8,
        hytlass::gemm::EpilogueGfx938WarpSpecialized>::CollectiveOp;

using CollectiveMainloop =
    typename hytlass::gemm::collective::CollectiveBuilder<
        hytlass::arch::Gfx938,
        hytlass::arch::OpClassTensorOp,
        ElementA, LayoutA, 16,
        ElementB, LayoutB, 16,
        ElementAccumulator,
        TileShape, WarpShape, InstructionShape, ClusterShape,
        hytlass::gemm::collective::StageCount<2>,
        hytlass::gemm::KernelGfx938WarpSpecialized>::CollectiveOp;

using StrideA = typename CollectiveMainloop::StrideA;
using StrideB = typename CollectiveMainloop::StrideB;
using StrideC = typename CollectiveEpilogue::StrideC;
using StrideD = typename CollectiveEpilogue::StrideD;
using ElementScalar = typename CollectiveEpilogue::ElementScalar;
using ProblemShape = Shape<int, int, int, int>;
using GemmKernel = hytlass::gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = hytlass::gemm::device::
    GemmUniversalAdapterWarpSpecialized<GemmKernel>;

static_assert(GemmKernel::MaxThreadsPerBlock == 96*size(WarpShape{}));
static_assert(GemmKernel::SharedStorageSize <= 65536);

struct Result {
  double runtime_ms = 0.0;
  double gflops = 0.0;
  hytlass::Status status = hytlass::Status::kErrorInternal;
  hipError_t error = hipSuccess;
  bool reference_executed = false;
  bool passed = false;
};

struct Options {
  bool help = false;
  hytlass::gemm::GemmCoord problem_size{8192, 8192, 2048};
  int batch_count = 1;
  bool reference_check = false;
  int iterations = 50;
  float alpha = 1.f;
  float beta = 0.f;

  bool valid() const {
    return problem_size.m() > 0 && problem_size.n() > 0 &&
           problem_size.k() > 0 && batch_count > 0 &&
           iterations > 0 && std::isfinite(alpha) && std::isfinite(beta);
  }

  void parse(int argc, char const** argv) {
    hytlass::CommandLine cmd(argc, argv);
    help = cmd.check_cmd_line_flag("help");
    cmd.get_cmd_line_argument("m", problem_size.m());
    cmd.get_cmd_line_argument("n", problem_size.n());
    cmd.get_cmd_line_argument("k", problem_size.k());
    cmd.get_cmd_line_argument("batch_count", batch_count);
    cmd.get_cmd_line_argument("reference_check", reference_check);
    cmd.get_cmd_line_argument("iterations", iterations);
    cmd.get_cmd_line_argument("alpha", alpha);
    cmd.get_cmd_line_argument("beta", beta);
  }

  std::ostream& usage(std::ostream& out) const {
    return out << "gfx938 HuTe WarpSpecialized FP8 GEMM\n\n"
        << "--m --n --k --batch_count: MNKL dimensions\n"
        << "--alpha --beta: epilogue scalars\n"
        << "--reference_check --iterations: validation and GPU timing\n";
  }

  double gflops(double runtime_ms) const {
    return runtime_ms > 0
        ? 2.0 * double(problem_size.m()) * problem_size.n() *
              problem_size.k() * batch_count / (runtime_ms * 1.0e6)
        : 0.0;
  }
};

using LayoutTagA = hytlass::detail::StrideToLayoutTagA_t<StrideA>;
using LayoutTagB = hytlass::detail::StrideToLayoutTagB_t<StrideB>;
using LayoutTagC = hytlass::detail::StrideToLayoutTagA_t<StrideC>;
using LayoutTagD = hytlass::detail::StrideToLayoutTagA_t<StrideD>;

Result run(Options const& options) {
  Result result;
  int m = options.problem_size.m();
  int n = options.problem_size.n();
  int k = options.problem_size.k();
  int batch_count = options.batch_count;
  float alpha = options.alpha;
  float beta = options.beta;

  StrideA stride_a = hytlass::make_hute_packed_stride(
      StrideA{}, hute::make_shape(m, k, batch_count));
  StrideB stride_b = hytlass::make_hute_packed_stride(
      StrideB{}, hute::make_shape(n, k, batch_count));
  StrideC stride_c = hytlass::make_hute_packed_stride(
      StrideC{}, hute::make_shape(m, n, batch_count));
  StrideD stride_d = hytlass::make_hute_packed_stride(
      StrideD{}, hute::make_shape(m, n, batch_count));
  auto a_coord = hytlass::make_Coord(m * batch_count, k);
  auto b_coord = hytlass::make_Coord(k, n * batch_count);
  auto c_coord = hytlass::make_Coord(m * batch_count, n);

  typename LayoutTagA::Stride stride_factor_A;
  typename LayoutTagB::Stride stride_factor_B;
  typename LayoutTagC::Stride stride_factor_C;
  typename LayoutTagD::Stride stride_factor_D;
  hytlass::HostTensor<ElementA, LayoutTagA> tensor_A;
  hytlass::HostTensor<ElementB, LayoutTagB> tensor_B;
  hytlass::HostTensor<ElementC, LayoutTagC> tensor_C;
  hytlass::HostTensor<ElementD, LayoutTagD> tensor_D;
  hytlass::HostTensor<ElementD, LayoutTagD> reference_D;
  ProblemShape problem_size{m, n, k, batch_count};

  tensor_A.resize(a_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagA>::layout_factory(
          a_coord, stride_factor_A));
  tensor_B.resize(b_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagB>::layout_factory(
          b_coord, stride_factor_B));
  tensor_C.resize(c_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagC>::layout_factory(
          c_coord, stride_factor_C));
  tensor_D.resize(c_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagD>::layout_factory(
          c_coord, stride_factor_D));
  reference_D.resize(c_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagD>::layout_factory(
          c_coord, stride_factor_D));

  auto A = hute::make_tensor(tensor_A.host_data(),
      hute::make_layout(hute::make_shape(m, k, batch_count), stride_a));
  auto B = hute::make_tensor(tensor_B.host_data(),
      hute::make_layout(hute::make_shape(n, k, batch_count), stride_b));
  auto C = hute::make_tensor(tensor_C.host_data(),
      hute::make_layout(hute::make_shape(m, n, batch_count), stride_c));
  auto D = hute::make_tensor(reference_D.host_data(),
      hute::make_layout(hute::make_shape(m, n, batch_count), stride_d));

  hytlass::reference::host::TensorFillRandomUniform(
      tensor_A.host_view(), 6118, ElementA(5), ElementA(-5), 0);
  hytlass::reference::host::TensorFillRandomUniform(
      tensor_B.host_view(), 6117, ElementB(5), ElementB(-5), 0);
  hytlass::reference::host::TensorFillRandomUniform(
      tensor_C.host_view(), 6116, ElementC(5), ElementC(-5), 0);
  hytlass::reference::host::TensorFill(tensor_D.host_view());
  hytlass::reference::host::TensorFill(reference_D.host_view());
  hytlass::reference::host::TensorCopy(
      reference_D.host_view(), tensor_C.host_view());
  (void)A;
  (void)B;
  (void)C;
  (void)D;
  tensor_A.sync_device();
  tensor_B.sync_device();
  tensor_C.sync_device();
  tensor_D.sync_device();
  if ((result.error = hipDeviceSynchronize()) != hipSuccess) return result;

  auto arguments = typename Gemm::Arguments{
      batch_count == 1 ? hytlass::gemm::GemmUniversalMode::kGemm
                       : hytlass::gemm::GemmUniversalMode::kBatched,
      problem_size,
      {tensor_A.device_data(), stride_a,
       tensor_B.device_data(), stride_b},
      {{hytlass::from_real<ElementScalar>(alpha),
        hytlass::from_real<ElementScalar>(beta)},
       tensor_C.device_data(), stride_c,
       tensor_D.device_data(), stride_d}};
  hytlass::device_memory::allocation<uint8_t> workspace(
      Gemm::get_workspace_size(arguments));
  Gemm gemm;
  result.status = Gemm::can_implement(arguments);
  if (result.status != hytlass::Status::kSuccess) return result;
  result.status = gemm.initialize(arguments, workspace.get());
  if (result.status != hytlass::Status::kSuccess) return result;
  result.status = gemm.run();
  if (result.status != hytlass::Status::kSuccess ||
      (result.error = hipDeviceSynchronize()) != hipSuccess) return result;

  if (options.reference_check) {
    hytlass::reference::device::gett<
        ProblemShape, ElementA, StrideA, ElementB, StrideB,
        ElementAccumulator, ElementC, StrideC, ElementD, StrideD, float>(
        problem_size, tensor_A.device_data(), stride_a,
        tensor_B.device_data(), stride_b, ElementAccumulator(0),
        tensor_C.device_data(), stride_c,
        reference_D.device_data(), stride_d, alpha, beta);
    if ((result.error = hipGetLastError()) != hipSuccess ||
        (result.error = hipDeviceSynchronize()) != hipSuccess)
      return result;
    tensor_D.sync_host();
    reference_D.sync_host();
    result.reference_executed = true;
    result.passed = hytlass::reference::host::TensorEquals(
        reference_D.host_view(), tensor_D.host_view());
    std::cout << "Reference: " << (result.passed ? "PASS" : "FAIL") << '\n';    if (!result.passed) return result;
  } else {
    std::cout << "Reference: SKIPPED\n";
  }

  for (int i = 0; i < 20; ++i) {
    result.status = gemm();
    if (result.status != hytlass::Status::kSuccess) return result;
  }
  if ((result.error = hipDeviceSynchronize()) != hipSuccess) return result;
  std::vector<hipEvent_t> starts(size_t(options.iterations));
  std::vector<hipEvent_t> stops(size_t(options.iterations));
  for (int i = 0; i < options.iterations; ++i) {
    if ((result.error = hipEventCreate(&starts[size_t(i)])) != hipSuccess ||
        (result.error = hipEventCreate(&stops[size_t(i)])) != hipSuccess)
      return result;
  }
  for (int i = 0; i < options.iterations; ++i) {
    if ((result.error = hipEventRecord(starts[size_t(i)])) != hipSuccess)
      return result;
    result.status = gemm();
    if (result.status != hytlass::Status::kSuccess) return result;
    if ((result.error = hipEventRecord(stops[size_t(i)])) != hipSuccess)
      return result;
  }
  if ((result.error = hipEventSynchronize(stops.back())) != hipSuccess)
    return result;
  std::vector<float> samples;
  samples.reserve(size_t(options.iterations));
  for (int i = 0; i < options.iterations; ++i) {
    float elapsed = 0.f;
    if ((result.error = hipEventElapsedTime(
             &elapsed, starts[size_t(i)], stops[size_t(i)])) != hipSuccess)
      return result;
    samples.push_back(elapsed);
    (void)hipEventDestroy(starts[size_t(i)]);
    (void)hipEventDestroy(stops[size_t(i)]);
  }
  std::sort(samples.begin(), samples.end());
  result.runtime_ms = options.iterations % 2
      ? samples[size_t(options.iterations / 2)]
      : 0.5 * (samples[size_t(options.iterations / 2 - 1)] +
               samples[size_t(options.iterations / 2)]);
  result.gflops = options.gflops(result.runtime_ms);
  std::cout << "Runtime: " << result.runtime_ms << " ms\n"
            << "GFLOPs: " << result.gflops << '\n';
  return result;
}

}  // namespace

int main(int argc, char const** argv) {
  Options options;
  options.parse(argc, argv);
  if (options.help) { options.usage(std::cout); return 0; }
  if (!options.valid()) {
    std::cerr << "Invalid command-line options.\n";
    return -1;
  }
  std::cout << options.problem_size.m() << " x "
            << options.problem_size.n() << " x "
            << options.problem_size.k() << " batch=" << options.batch_count
            << " layout=TN type=F8 output=BF16 tile=256x256x128 "
               "warp=1x8x1 roles=4P+4C+4C-prime stages=2\n";
  try {
    Result result = run(options);
    if (result.error != hipSuccess)
      std::cerr << "HIP error: " << hipGetErrorString(result.error) << '\n';
    if (result.status != hytlass::Status::kSuccess)
      std::cerr << "GEMM status: " << int(result.status) << '\n';
    return result.status == hytlass::Status::kSuccess &&
           result.error == hipSuccess &&
           (!result.reference_executed || result.passed) ? 0 : -1;
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return -1;
  }
}
