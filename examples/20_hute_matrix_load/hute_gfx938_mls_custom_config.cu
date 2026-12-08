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

#include <iostream>

#include "hytlass/hytlass.h"

#include "hute/tensor.hpp"
#include "hute/layout.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/atom/copy_traits_gfx938.hpp"

#include "hytlass/gemm/collective/collective_mma.hpp"
#include "hytlass/gemm/collective/mma_mls_multistage.hpp"
#include "hytlass/gemm/device/gemm_universal_adapter.h"
#include "hytlass/gemm/dispatch_policy.hpp"
#include "hytlass/gemm/kernel/gemm_universal.hpp"

#include "hytlass/epilogue/collective/default_vectorized_epilogue.hpp"
#include "hytlass/epilogue/thread/linear_combination.h"

#include "hytlass/util/command_line.h"
#include "hytlass/util/host_tensor.h"
#include "hytlass/util/packed_stride.hpp"
#include "hytlass/util/reference/device/gett.hpp"
#include "hytlass/util/reference/host/tensor_compare.h"
#include "hytlass/util/reference/host/tensor_copy.h"
#include "hytlass/util/reference/host/tensor_fill.h"

#include "../common/helper.h"

using namespace hute;

struct Result
{
  double runtime_ms;
  double gflops;
  hytlass::Status status;
  hipError_t error;
  bool passed;

  Result(
      double runtime_ms = 0,
      double gflops = 0,
      hytlass::Status status = hytlass::Status::kSuccess,
      hipError_t error = hipSuccess)
      : runtime_ms(runtime_ms),
        gflops(gflops),
        status(status),
        error(error),
        passed(true)
  {}
};

struct Options
{
  bool help;
  hytlass::gemm::GemmCoord problem_size;
  int batch_count;
  float alpha;
  float beta;
  bool reference_check;
  int iterations;

  Options()
      : help(false),
        problem_size({8192, 8192, 2048}),
        batch_count(1),
        alpha(1.f),
        beta(0.f),
        reference_check(true),
        iterations(10)
  {}

  bool
  valid() const
  {
    return problem_size.m() > 0 &&
           problem_size.n() > 0 &&
           problem_size.k() > 0 &&
           batch_count > 0 &&
           iterations > 0;
  }

  void
  parse(int argc, char const** argv)
  {
    hytlass::CommandLine cmd(argc, argv);
    help = cmd.check_cmd_line_flag("help");
    cmd.get_cmd_line_argument("m", problem_size.m());
    cmd.get_cmd_line_argument("n", problem_size.n());
    cmd.get_cmd_line_argument("k", problem_size.k());
    cmd.get_cmd_line_argument("batch_count", batch_count);
    cmd.get_cmd_line_argument("alpha", alpha);
    cmd.get_cmd_line_argument("beta", beta);
    cmd.get_cmd_line_argument("reference_check", reference_check);
    cmd.get_cmd_line_argument("iterations", iterations);
  }

  std::ostream&
  print_usage(std::ostream& out) const
  {
    out << "20_hute_matrix_load custom-config example\n\n"
        << "BF16 NN GEMM using a 128x128x32 CTA, four warps, native "
           "16x16x16 MMAC, matrix_load 32x32, matching standard S2R fragments, "
           "and two stages.\n\n"
        << "Options:\n\n"
        << "  --help                      Display this usage statement.\n"
        << "  --m=<int>                   GEMM M dimension.\n"
        << "  --n=<int>                   GEMM N dimension.\n"
        << "  --k=<int>                   GEMM K dimension.\n"
        << "  --batch_count=<int>         Number of GEMMs.\n"
        << "  --alpha=<f32>               Epilogue scalar alpha.\n"
        << "  --beta=<f32>                Epilogue scalar beta.\n"
        << "  --reference_check=<bool>    Enable device-reference checking.\n"
        << "  --iterations=<int>          Number of profiling iterations.\n\n"
        << "Example:\n\n"
        << "$ ./examples/20_hute_matrix_load/"
           "hute_gfx938_mls_custom_config --m=1024 --n=1024 --k=1024 "
           "--batch_count=1 --reference_check=true\n";
    return out;
  }

  double
  gflops(double runtime_s) const
  {
    return 2.0 * double(problem_size.product() * batch_count) /
           1.0e9 / runtime_s;
  }
};

using ElementA = hytlass::bfloat16_t;
using LayoutA = hytlass::layout::ColumnMajor;
using ElementB = hytlass::bfloat16_t;
using LayoutB = hytlass::layout::ColumnMajor;
using ElementC = hytlass::bfloat16_t;
using LayoutC = hytlass::layout::ColumnMajor;
using ElementAccumulator = float;

// Define every mainloop component explicitly instead of using
// CollectiveBuilder to infer the instructions, LDS layouts, and stage count.
struct CustomConfig
{
  using TileShape = Shape<_128, _128, _32>;
  using AtomLayoutMNK = Layout<Shape<_2, _2, _1>>;
  using ClusterShape = Shape<_1, _1, _1>;

  using StrideA = hytlass::gemm::TagToStrideA_t<LayoutA>;
  using StrideB = hytlass::gemm::TagToStrideB_t<LayoutB>;

  // One native MMAC atom consumes an M16xK16 A fragment and an N16xK16 B
  // fragment. The permutation exposes the complete standard FORMAT and
  // TRANS_FORMAT register transactions used by the NN operands below.
  using MmaOp = GFX938_16x16x16_F32BF16BF16F32_NT_LIT;
  using MmaPermutation = Tile<
      Layout<Shape<_16, Shape<_2, _2>>,
             Stride<_1, Stride<_32, _16>>>,
      Layout<_16>,
      Layout<_32>>;
  using TiledMma = TiledMMA<
      MMA_Atom<MmaOp>, AtomLayoutMNK, MmaPermutation>;

  // Native MMAC uses the NonInterleave producer layout. A is M-major, so t=0
  // writes FORMAT LDS. B is K-major, so t=1 writes TRANS_FORMAT LDS.
  using GmemTiledCopyA = GFX938_MATRIX_LOAD_32x32_B16<
      0, Gfx938MlsInterleave::NonInterleave>;
  using GmemTiledCopyB = GFX938_MATRIX_LOAD_32x32_B16<
      1, Gfx938MlsInterleave::NonInterleave>;

  using SmemLayoutAtomA = decltype(
      make_gfx938_mls_smem_layout_atom(GmemTiledCopyA{}));
  using SmemLayoutAtomB = decltype(
      make_gfx938_mls_smem_layout_atom(GmemTiledCopyB{}));
  // Native MMAC requires the matching standard register-fragment layouts.
  using SmemCopyAtomA = Copy_Atom<
      GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16, ElementA>;

  using SmemCopyAtomB = Copy_Atom<
      GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x16_B16, ElementB>;

  using DispatchPolicy = hytlass::gemm::MainloopGfx938Mls<
      2, hytlass::gemm::KernelGfx938MlsMultistage>;
  using CollectiveMainloop = hytlass::gemm::collective::CollectiveMma<
      DispatchPolicy,
      TileShape,
      ElementA,
      StrideA,
      ElementB,
      StrideB,
      TiledMma,
      GmemTiledCopyA,
      SmemLayoutAtomA,
      SmemCopyAtomA,
      identity,
      GmemTiledCopyB,
      SmemLayoutAtomB,
      SmemCopyAtomB,
      identity>;

  using R2GAlignmentType = hute::uint_byte_t<sizeof(ElementC)>;
  using CollectiveEpilogue =
      hytlass::epilogue::collective::DefaultVectorizedEpilogue<
      hytlass::gemm::TagToStrideC_t<LayoutC>,
      hytlass::gemm::TagToStrideC_t<LayoutC>,
      hytlass::epilogue::thread::LinearCombination<
          ElementC, 1, ElementAccumulator, ElementAccumulator>,
      void,
      Copy_Atom<DefaultCopy, ElementAccumulator>,
      void,
      Copy_Atom<UniversalCopy<R2GAlignmentType>, ElementC>>;
};

using GemmKernel = hytlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CustomConfig::CollectiveMainloop,
    CustomConfig::CollectiveEpilogue>;
using Gemm = hytlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename GemmKernel::StrideA;
using StrideB = typename GemmKernel::StrideB;
using StrideC = typename GemmKernel::StrideC;
using StrideD = typename GemmKernel::StrideD;
using ElementD = typename GemmKernel::ElementD;
using ProblemShape = typename GemmKernel::ProblemShape;
using ElementScalar = typename Gemm::EpilogueOutputOp::ElementScalar;
using LayoutTagA = hytlass::detail::StrideToLayoutTagA_t<StrideA>;
using LayoutTagB = hytlass::detail::StrideToLayoutTagB_t<StrideB>;
using LayoutTagC = hytlass::detail::StrideToLayoutTagA_t<StrideC>;
using LayoutTagD = hytlass::detail::StrideToLayoutTagA_t<StrideD>;

int
aligned_mls_leading_extent(int extent)
{
  // The gfx938 matrix_load descriptor pitch is four-byte aligned. A B16
  // leading extent therefore needs to be even.
  constexpr int kMlsAlignment = 4 / sizeof(ElementA);
  return ((extent + kMlsAlignment - 1) / kMlsAlignment) * kMlsAlignment;
}

int
run(Options& options)
{
  int const m = options.problem_size.m();
  int const n = options.problem_size.n();
  int const k = options.problem_size.k();
  int const l = options.batch_count;
  constexpr bool kKMajorA = hytlass::gemm::detail::is_k_major<StrideA>();
  constexpr bool kKMajorB = hytlass::gemm::detail::is_k_major<StrideB>();

  int const physical_m_a =
      kKMajorA ? m : aligned_mls_leading_extent(m);
  int const physical_k_a =
      kKMajorA ? aligned_mls_leading_extent(k) : k;
  int const physical_n_b =
      kKMajorB ? n : aligned_mls_leading_extent(n);
  int const physical_k_b =
      kKMajorB ? aligned_mls_leading_extent(k) : k;

  StrideA stride_a = hytlass::make_hute_packed_stride(
      StrideA{}, make_shape(physical_m_a, physical_k_a, l));
  StrideB stride_b = hytlass::make_hute_packed_stride(
      StrideB{}, make_shape(physical_n_b, physical_k_b, l));
  StrideC stride_c = hytlass::make_hute_packed_stride(
      StrideC{}, make_shape(m, n, l));
  StrideD stride_d = hytlass::make_hute_packed_stride(
      StrideD{}, make_shape(m, n, l));

  auto a_coord = hytlass::make_Coord(
      kKMajorA ? physical_m_a * l : physical_m_a,
      kKMajorA ? physical_k_a : physical_k_a * l);
  auto b_coord = hytlass::make_Coord(
      kKMajorB ? physical_k_b : physical_k_b * l,
      kKMajorB ? physical_n_b * l : physical_n_b);
  auto c_coord = hytlass::make_Coord(m, n * l);

  typename LayoutTagA::Stride stride_factor_a;
  typename LayoutTagB::Stride stride_factor_b;
  typename LayoutTagC::Stride stride_factor_c;
  typename LayoutTagD::Stride stride_factor_d;

  hytlass::HostTensor<ElementA, LayoutTagA> tensor_a;
  hytlass::HostTensor<ElementB, LayoutTagB> tensor_b;
  hytlass::HostTensor<ElementC, LayoutTagC> tensor_c;
  hytlass::HostTensor<ElementD, LayoutTagD> tensor_d;
  hytlass::HostTensor<ElementD, LayoutTagD> reference_d;

  tensor_a.resize(
      a_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagA>::layout_factory(
          a_coord, stride_factor_a));
  tensor_b.resize(
      b_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagB>::layout_factory(
          b_coord, stride_factor_b));
  tensor_c.resize(
      c_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagC>::layout_factory(
          c_coord, stride_factor_c));
  tensor_d.resize(
      c_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagD>::layout_factory(
          c_coord, stride_factor_d));
  reference_d.resize(
      c_coord,
      hytlass::layout::Affine2Layout_Factory<LayoutTagD>::layout_factory(
          c_coord, stride_factor_d));

  // Clear physical padding first, then initialize the logical matrices.
  hytlass::reference::host::TensorFill(tensor_a.host_view());
  hytlass::reference::host::TensorFill(tensor_b.host_view());
  hytlass::TensorView<ElementA, LayoutTagA> logical_a(
      tensor_a.host_data(), tensor_a.layout(), hytlass::make_Coord(m, k));
  hytlass::TensorView<ElementB, LayoutTagB> logical_b(
      tensor_b.host_data(), tensor_b.layout(), hytlass::make_Coord(k, n));
  hytlass::reference::host::TensorFillRandomUniform(
      logical_a, 6118, 5, -5, 0);
  hytlass::reference::host::TensorFillRandomUniform(
      logical_b, 6117, 5, -5, 0);
  hytlass::reference::host::TensorFillRandomUniform(
      tensor_c.host_view(), 6116, 5, -5, 0);
  hytlass::reference::host::TensorFill(tensor_d.host_view());
  hytlass::reference::host::TensorFill(reference_d.host_view());
  hytlass::reference::host::TensorCopy(
      reference_d.host_view(), tensor_c.host_view());

  tensor_a.sync_device();
  tensor_b.sync_device();
  tensor_c.sync_device();
  tensor_d.sync_device();

  ProblemShape problem_shape{m, n, k, l};
  typename Gemm::Arguments arguments{
      hytlass::gemm::GemmUniversalMode::kGemm,
      problem_shape,
      {
          tensor_a.device_data(), stride_a,
          tensor_b.device_data(), stride_b
      },
      {
          {
              hytlass::from_real<ElementScalar>(options.alpha),
              hytlass::from_real<ElementScalar>(options.beta)
          },
          tensor_c.device_data(), stride_c,
          tensor_d.device_data(), stride_d
      }};

  hytlass::device_memory::allocation<uint8_t> workspace(
      Gemm::get_workspace_size(arguments));
  Gemm gemm;
  Result result;
  result.status = gemm.can_implement(arguments);
  HYTLASS_CHECK(result.status);
  result.status = gemm.initialize(arguments, workspace.get());
  HYTLASS_CHECK(result.status);
  result.status = gemm.run();
  HYTLASS_CHECK(result.status);
  result.error = hipDeviceSynchronize();
  HIP_CHECK(result.error);

  if (options.reference_check) {
    hytlass::reference::device::gett<
        ProblemShape,
        ElementA,
        StrideA,
        ElementB,
        StrideB,
        ElementAccumulator,
        ElementC,
        StrideC,
        ElementD,
        StrideD,
        ElementScalar>(
            problem_shape,
            tensor_a.device_data(),
            stride_a,
            tensor_b.device_data(),
            stride_b,
            ElementAccumulator(0),
            tensor_c.device_data(),
            stride_c,
            reference_d.device_data(),
            stride_d,
            options.alpha,
            options.beta);
    tensor_d.sync_host();
    reference_d.sync_host();
    result.passed = hytlass::reference::host::TensorRelativelyEquals(
        reference_d.host_view(),
        tensor_d.host_view(),
        ElementD(1.0e-2f),
        ElementD(1.0e-2f));
    if (!result.passed) {
      std::cerr << "Reference check failed.\n";
      return -1;
    }
    std::cout << "Reference check passed.\n";
  }

  for (int i = 0; i < 3; ++i) {
    result.status = gemm(arguments, workspace.get());
    HYTLASS_CHECK(result.status);
  }
  result.error = hipDeviceSynchronize();
  HIP_CHECK(result.error);

  hipEvent_t events[2];
  result.error = hipEventCreate(&events[0]);
  HIP_CHECK(result.error);
  result.error = hipEventCreate(&events[1]);
  HIP_CHECK(result.error);
  result.error = hipEventRecord(events[0]);
  HIP_CHECK(result.error);
  for (int i = 0; i < options.iterations; ++i) {
    result.status = gemm(arguments, workspace.get());
    HYTLASS_CHECK(result.status);
  }
  result.error = hipEventRecord(events[1]);
  HIP_CHECK(result.error);
  result.error = hipEventSynchronize(events[1]);
  HIP_CHECK(result.error);

  float elapsed_ms = 0.f;
  result.error = hipEventElapsedTime(&elapsed_ms, events[0], events[1]);
  HIP_CHECK(result.error);
  result.error = hipEventDestroy(events[0]);
  HIP_CHECK(result.error);
  result.error = hipEventDestroy(events[1]);
  HIP_CHECK(result.error);

  result.runtime_ms = double(elapsed_ms) / options.iterations;
  result.gflops = options.gflops(result.runtime_ms / 1000.0);
  std::cout << "Runtime: " << result.runtime_ms << " ms\n"
            << "GFLOPs: " << result.gflops << "\n";
  return 0;
}

int
main(int argc, char const** argv)
{
  Options options;
  options.parse(argc, argv);
  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }
  if (!options.valid()) {
    std::cerr << "Invalid command line options.\n";
    return -1;
  }

  std::cout << options.problem_size.m() << " x "
            << options.problem_size.n() << " x "
            << options.problem_size.k()
            << " batch=" << options.batch_count
            << " layout=NN type=BF16 tileshape=128x128x32 warpshape=2x2x1 "
               "instructionshape=16x16x16 mls=32x32 stages=2\n";
  return run(options);
}
