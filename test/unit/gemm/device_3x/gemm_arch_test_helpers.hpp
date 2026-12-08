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

#pragma once

#include <cstdint>
#include <type_traits>

#include "hute/tensor.hpp"
#include "hytlass/gemm/device/gemm_universal_adapter.h"
#include "hytlass/gemm/kernel/gemm_universal.hpp"
#include "hytlass/epilogue/collective/collective_builder.hpp"
#include "hytlass/epilogue/collective/default_vectorized_epilogue.hpp"
#include "hytlass/epilogue/thread/linear_combination.h"
#include "hytlass/gemm/collective/collective_builder.hpp"
#include "hytlass/layout/vector.h"
#include "hytlass/numeric_conversion.h"

#include "gemm_testbed_3x.hpp"

namespace test::gemm::device::detail {

using namespace hute;

using RowMajor = hytlass::layout::RowMajor;
using ColumnMajor = hytlass::layout::ColumnMajor;
using ClusterShape = Shape<_1, _1, _1>;
using ProblemShape = Shape<int, int, int, int>;

template <class Kernel, int AlignmentA, int AlignmentB>
struct GemmTestAdapter : hytlass::gemm::device::GemmUniversalAdapter<Kernel> {
  using Base = hytlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using typename Base::Arguments;

  // TestAll chooses problem extents from these alignments. MLS derives its
  // hardware alignment from the selected opcode instead of the builder input.
  static constexpr int kAlignmentA = AlignmentA;
  static constexpr int kAlignmentB = AlignmentB;

  static hytlass::Status can_implement(const Arguments& args) {
    auto const status = Base::can_implement(args);
    EXPECT_EQ(status, hytlass::Status::kSuccess)
        << "problem " << get<0>(args.problem_shape) << "x"
        << get<1>(args.problem_shape) << "x" << get<2>(args.problem_shape)
        << ", batch " << get<3>(args.problem_shape);
    return status;
  }
};

template <class ElementC, class Accumulator, class TileShape, int AlignmentC>
using BuiltEpilogue =
    typename hytlass::epilogue::collective::CollectiveBuilder<
        hytlass::arch::Gfx928, hytlass::arch::OpClassTensorOp, TileShape,
        ClusterShape, hytlass::epilogue::collective::EpilogueTileAuto,
        Accumulator, Accumulator, ElementC, ColumnMajor, AlignmentC, ElementC,
        ColumnMajor, AlignmentC,
        hytlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

template <class Arch, class ElementA, class LayoutA, int AlignmentA,
          class ElementB, class LayoutB, int AlignmentB, class Accumulator,
          class TileShape, class WarpShape, class InstructionShape>
using BuiltMainloop = typename hytlass::gemm::collective::CollectiveBuilder<
    Arch, hytlass::arch::OpClassTensorOp, ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB, Accumulator, TileShape, WarpShape,
    InstructionShape, ClusterShape, hytlass::gemm::collective::StageCount<2>,
    hytlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

template <class Element, class Accumulator, class LayoutA, class LayoutB,
          class TileShape, class WarpShape, class InstructionShape,
          int Alignment>
struct Gfx938GemmConfig {
  // The shared two-stage builder supplies the 32-bit loads on gfx938.
  using Arch = std::conditional_t<sizeof(Element) == 4, hytlass::arch::Gfx928,
                                  hytlass::arch::Gfx938>;
  using CollectiveMma =
      BuiltMainloop<Arch, Element, LayoutA, Alignment, Element, LayoutB,
                    Alignment, Accumulator, TileShape, WarpShape,
                    InstructionShape>;
  using CollectiveEpilogue =
      BuiltEpilogue<Element, Accumulator, TileShape, Alignment>;
  using GemmKernel = hytlass::gemm::kernel::GemmUniversal<
      ProblemShape, CollectiveMma, CollectiveEpilogue>;
  using Gemm = GemmTestAdapter<GemmKernel, Alignment, Alignment>;
};

}  // namespace test::gemm::device::detail
