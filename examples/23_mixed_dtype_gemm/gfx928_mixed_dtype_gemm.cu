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

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#include "helper.h"
#include "hute/tensor.hpp"
#include "hytlass/epilogue/collective/collective_builder.hpp"
#include "hytlass/gemm/collective/collective_builder.hpp"
#include "hytlass/gemm/device/gemm_universal_adapter.h"
#include "hytlass/gemm/kernel/gemm_universal.hpp"
#include "hytlass/util/mixed_dtype_utils.hpp"
#include "hytlass/util/packed_stride.hpp"
#include "hytlass/util/reference/device/tensor_compare.h"
#include "mixed_dtype_utils.hpp"

namespace {

using namespace hute;
using namespace hytlass;

// GEMM kernel configurations
using MmaType = half_t;
using QuantType = float_e4m3_t;
constexpr int TileShapeK = 128 * 8 / hytlass::sizeof_bits<MmaType>::value;

using ElementA = MmaType;
using LayoutA = layout::RowMajor;
constexpr int AlignmentA = 128 / hytlass::sizeof_bits<ElementA>::value;

using ElementB = QuantType;
using LayoutB = layout::ColumnMajor;
constexpr int AlignmentB = 128 / hytlass::sizeof_bits<ElementB>::value;

using ElementZero = MmaType;
using ElementScale = MmaType;
using LayoutScale = layout::RowMajor;

using ElementC = half_t;
using LayoutC = layout::RowMajor;
constexpr int AlignmentC = 128 / hytlass::sizeof_bits<ElementC>::value;

using ElementD = ElementC;
using LayoutD = LayoutC;
constexpr int AlignmentD = 128 / hytlass::sizeof_bits<ElementD>::value;

using ElementAccumulator = float;
using ElementCompute = float;
using ArchTag = arch::Gfx928;
using OperatorClass = arch::OpClassTensorOp;
using TileShape = Shape<_64, _64, Int<TileShapeK>>;
using WarpShape = Shape<_2, _2, _1>;
using InstructionShape = Shape<_16, _16, _16>;
using ClusterShape = Shape<_1, _1, _1>;
using KernelSchedule = gemm::KernelMultistage;
using EpilogueSchedule = epilogue::NoSmemWarpSpecialized;
using EpilogueTileType = epilogue::collective::EpilogueTileAuto;

// The no-LDS epilogue built by the Gfx928 specialization also serves MLS.
using CollectiveEpilogue = typename epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, TileShape, ClusterShape, EpilogueTileType,
    ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD, EpilogueSchedule>::CollectiveOp;

// Convert B to the MMA input type.
using CollectiveMainloopConvertOnly = typename gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB, ElementAccumulator,
    TileShape, WarpShape, InstructionShape, ClusterShape,
    gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule>::CollectiveOp;

using GemmKernelConvertOnly = gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloopConvertOnly, CollectiveEpilogue>;
using GemmConvertOnly = gemm::device::GemmUniversalAdapter<GemmKernelConvertOnly>;

// Attach scale to operand B.
using CollectiveMainloopScaleOnly = typename gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, LayoutA, AlignmentA,
    tuple<ElementB, ElementScale>, LayoutB, AlignmentB, ElementAccumulator,
    TileShape, WarpShape, InstructionShape, ClusterShape,
    gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule>::CollectiveOp;

using GemmKernelScaleOnly = gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloopScaleOnly, CollectiveEpilogue>;
using GemmScaleOnly = gemm::device::GemmUniversalAdapter<GemmKernelScaleOnly>;

// Apply scale and then add the zero point to B.
using CollectiveMainloopScaleWithZeroPoint =
    typename gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass, ElementA, LayoutA, AlignmentA,
        tuple<ElementB, ElementScale, ElementZero>, LayoutB, AlignmentB,
        ElementAccumulator, TileShape, WarpShape, InstructionShape, ClusterShape,
        gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        KernelSchedule>::CollectiveOp;

using GemmKernelScaleWithZeroPoint = gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloopScaleWithZeroPoint,
    CollectiveEpilogue>;
using GemmScaleWithZeroPoint =
    gemm::device::GemmUniversalAdapter<GemmKernelScaleWithZeroPoint>;

using StrideA = gemm::TagToStrideA_t<LayoutA>;
using StrideB = gemm::TagToStrideB_t<LayoutB>;
using StrideC = typename GemmKernelScaleWithZeroPoint::StrideC;
using StrideD = typename GemmKernelScaleWithZeroPoint::StrideD;
using StrideC_ref = gemm::TagToStrideC_t<LayoutC>;
using StrideD_ref = gemm::TagToStrideC_t<LayoutD>;

StrideA stride_A;
StrideB stride_B;
StrideC stride_C;
StrideC_ref stride_C_ref;
StrideD stride_D;
StrideD_ref stride_D_ref;
uint64_t seed = 0;

using StrideS = typename CollectiveMainloopScaleWithZeroPoint::StrideScale;
using StrideS_ref = gemm::TagToStrideB_t<LayoutScale>;
StrideS stride_S;
StrideS_ref stride_S_ref;

DeviceAllocation<ElementA> block_A;
DeviceAllocation<ElementB> block_B;
DeviceAllocation<ElementA> block_B_dq;
DeviceAllocation<ElementScale> block_scale;
DeviceAllocation<ElementZero> block_zero;
DeviceAllocation<ElementC> block_C;
DeviceAllocation<typename GemmScaleWithZeroPoint::EpilogueOutputOp::ElementOutput>
    block_D;
DeviceAllocation<typename GemmScaleWithZeroPoint::EpilogueOutputOp::ElementOutput>
    block_ref_D;

enum MixedDtypeGemmMode { ConvertOnly, ScaleOnly, ScaleWithZeroPoint };

void initialize(MixedDtypeOptions const& options) {
  bool const scaled = options.mode != MixedDtypeGemmMode::ConvertOnly;
  bool const has_zero = options.mode == MixedDtypeGemmMode::ScaleWithZeroPoint;

  auto shape_A = make_shape(options.m, options.k, options.l);
  auto shape_B = make_shape(options.n, options.k, options.l);
  auto shape_C = make_shape(options.m, options.n, options.l);
  int const scale_k = scaled ? 1 + (options.k - 1) / options.g : 0;
  auto shape_scale_zero = make_shape(options.n, scale_k, options.l);

  stride_A = make_hute_packed_stride(StrideA{}, shape_A);
  stride_B = make_hute_packed_stride(StrideB{}, shape_B);
  stride_C = make_hute_packed_stride(StrideC{}, shape_C);
  stride_C_ref = make_hute_packed_stride(StrideC_ref{}, shape_C);
  stride_D = make_hute_packed_stride(StrideD{}, shape_C);
  stride_D_ref = make_hute_packed_stride(StrideD_ref{}, shape_C);

  block_A.reset(int64_t(options.m) * options.k * options.l);
  block_B.reset(int64_t(options.n) * options.k * options.l);
  block_B_dq.reset(block_B.size());
  block_C.reset(int64_t(options.m) * options.n * options.l);
  block_D.reset(block_C.size());
  block_ref_D.reset(block_C.size());

  block_scale.reset();
  block_zero.reset();
  int64_t const scale_elements = int64_t(options.n) * scale_k * options.l;
  if (scaled) {
    block_scale.reset(scale_elements);
  }
  if (has_zero) {
    block_zero.reset(scale_elements);
  }

  if (!initialize_tensor(block_A, seed + 2022) ||
      !initialize_tensor(block_B, seed + 2021) ||
      !initialize_tensor(block_C, seed + 2020) ||
      (scaled && !initialize_scale(block_scale, options)) ||
      (has_zero && !initialize_zero(block_zero, options))) {
    throw std::runtime_error("Failed to initialize GEMM tensors.");
  }

  auto layout_B = make_layout(shape_B, stride_B);
  stride_S = make_hute_packed_stride(StrideS{}, shape_scale_zero);
  stride_S_ref = make_hute_packed_stride(StrideS_ref{}, shape_scale_zero);
  auto layout_scale_zero = make_layout(shape_scale_zero, stride_S_ref);

  hipStream_t stream = nullptr;
  HIP_CHECK(hytlass::dequantize(block_B_dq.get(), block_B.get(), layout_B,
                              block_scale.get(), block_zero.get(),
                              layout_scale_zero, options.g, stream));
}

template <class Args>
Args args_from_options(MixedDtypeOptions const& options) {
  // HYTLASS accepts A, B and the problem shape in their original order.
  if constexpr (std::is_same_v<Args, GemmConvertOnly::Arguments>) {
    return Args{
        gemm::GemmUniversalMode::kGemm,
        {options.m, options.n, options.k, options.l},
        {block_A.get(), stride_A, block_B.get(), stride_B},
        {{options.alpha, options.beta}, block_C.get(), stride_C,
         block_D.get(), stride_D}};
  } else if constexpr (std::is_same_v<Args, GemmScaleOnly::Arguments>) {
    return Args{
        gemm::GemmUniversalMode::kGemm,
        {options.m, options.n, options.k, options.l},
        {block_A.get(), stride_A, block_B.get(), stride_B,
         block_scale.get(), stride_S, options.g},
        {{options.alpha, options.beta}, block_C.get(), stride_C,
         block_D.get(), stride_D}};
  } else {
    static_assert(std::is_same_v<Args, GemmScaleWithZeroPoint::Arguments>);
    return Args{
        gemm::GemmUniversalMode::kGemm,
        {options.m, options.n, options.k, options.l},
        {block_A.get(), stride_A, block_B.get(), stride_B,
         block_scale.get(), stride_S, options.g, block_zero.get()},
        {{options.alpha, options.beta}, block_C.get(), stride_C,
         block_D.get(), stride_D}};
  }
}

bool verify(MixedDtypeOptions const& options) {
  // The reference uses regular FP16 GEMM and the separately dequantized B.
  using ScheduleRef = gemm::collective::KernelScheduleAuto;
  using CollectiveMainloopRef = typename gemm::collective::CollectiveBuilder<
      ArchTag, OperatorClass, MmaType, LayoutA, AlignmentA,
      MmaType, LayoutB, AlignmentA, ElementAccumulator,
      TileShape, WarpShape, InstructionShape, ClusterShape,
      gemm::collective::StageCountAuto, ScheduleRef>::CollectiveOp;
  using CollectiveEpilogueRef = typename epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, TileShape, ClusterShape, EpilogueTileType,
      ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC,
      ElementD, LayoutD, AlignmentD, EpilogueSchedule>::CollectiveOp;
  using GemmKernelRef = gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloopRef, CollectiveEpilogueRef>;
  using GemmRef = gemm::device::GemmUniversalAdapter<GemmKernelRef>;

  typename GemmRef::Arguments arguments{
      gemm::GemmUniversalMode::kGemm,
      {options.m, options.n, options.k, options.l},
      {block_A.get(), stride_A, block_B_dq.get(), stride_B},
      {{options.alpha, options.beta}, block_C.get(), stride_C_ref,
       block_ref_D.get(), stride_D_ref}};

  GemmRef gemm_ref;
  size_t workspace_size = GemmRef::get_workspace_size(arguments);
  device_memory::allocation<uint8_t> workspace(workspace_size);
  HYTLASS_CHECK(gemm_ref.can_implement(arguments));
  HYTLASS_CHECK(gemm_ref.initialize(arguments, workspace.get()));
  HYTLASS_CHECK(gemm_ref.run());
  HIP_CHECK(hipDeviceSynchronize());

  ElementD const epsilon(1e-2f);
  ElementD const non_zero_floor(1e-4f);
  return reference::device::BlockCompareRelativelyEqual(
      block_ref_D.get(), block_D.get(), block_D.size(), epsilon, non_zero_floor);
}

template <class Gemm>
int run(MixedDtypeOptions& options) {
  initialize(options);

  Gemm gemm;
  auto arguments = args_from_options<typename Gemm::Arguments>(options);
  size_t workspace_size = Gemm::get_workspace_size(arguments);
  device_memory::allocation<uint8_t> workspace(workspace_size);

  HYTLASS_CHECK(gemm.can_implement(arguments));
  HYTLASS_CHECK(gemm.initialize(arguments, workspace.get()));
  HYTLASS_CHECK(gemm.run());
  HIP_CHECK(hipDeviceSynchronize());

  MixedDtypeResult result;
  result.passed = verify(options);
  mixed_dtype_profiling(gemm, options, result);
  HYTLASS_CHECK(result.status);
  HIP_CHECK(result.error);

  std::cout << "  Disposition: " << (result.passed ? "Passed" : "Failed") << '\n';
  return result.passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

int main(int argc, char const** args) {
  try {
    MixedDtypeOptions options;
    options.parse(argc, args);
    if (options.help) {
      options.print_usage(std::cout) << '\n';
      return EXIT_SUCCESS;
    }

    if (options.mode == MixedDtypeGemmMode::ConvertOnly) {
      std::cout << "Running in no scale mode.\n";
      return run<GemmConvertOnly>(options);
    } else if (options.mode == MixedDtypeGemmMode::ScaleOnly) {
      std::cout << (options.g == options.k ? "Running in per-column scale mode.\n"
                                          : "Running in group scale mode.\n");
      return run<GemmScaleOnly>(options);
    } else if (options.mode == MixedDtypeGemmMode::ScaleWithZeroPoint) {
      std::cout << (options.g == options.k
                        ? "Running in per-column scale and zero mode.\n"
                        : "Running in group scale and zero mode.\n");
      return run<GemmScaleWithZeroPoint>(options);
    }

    std::cerr << "Invalid mode " << options.mode << ". Must be 0, 1 or 2.\n";
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
  }
  return EXIT_FAILURE;
}
