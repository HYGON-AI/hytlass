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

#include "gemm_arch_test_helpers.hpp"
#include "gemm_mixed_input_testbed.hpp"

namespace test::gemm::device::detail {

template <class Arch, class ElementA, class LayoutA, class LayoutB,
          class TileShape, class WarpShape, class InstructionShape>
struct MixedInputGemmConfig {
  using ElementB = hytlass::bfloat16_t;
  using ElementC = ElementA;
  using Accumulator = float;
  using Scale = float;
  using Zero = Scale;
  static constexpr int kAlignmentA = 128 / sizeof_bits_v<ElementA>;
  static constexpr int kAlignmentB = 128 / sizeof_bits_v<ElementB>;
  static constexpr int kAlignmentC = 128 / sizeof_bits_v<ElementC>;

  template <class OperandA>
  using CollectiveMainloop = BuiltMainloop<
      Arch, OperandA, LayoutA, kAlignmentA, ElementB, LayoutB, kAlignmentB,
      Accumulator, TileShape, WarpShape, InstructionShape>;

  // The builders select their native BF16 path for the unscaled BF16 pair.
  using CollectiveMainloopConvertOnly = CollectiveMainloop<tuple<ElementA>>;
  using CollectiveMainloopScaleOnly = CollectiveMainloop<tuple<ElementA, Scale>>;
  using CollectiveMainloopScaleWithZeroPoint =
      CollectiveMainloop<tuple<ElementA, Scale, Zero>>;
  static_assert(CollectiveMainloopScaleOnly::kScaleA &&
                !CollectiveMainloopScaleOnly::kHasZero);
  static_assert(CollectiveMainloopScaleWithZeroPoint::kScaleA &&
                CollectiveMainloopScaleWithZeroPoint::kHasZero);
  static_assert([] {
    if constexpr (std::is_same_v<ElementA, ElementB>) {
      return true;
    } else {
      return !CollectiveMainloopConvertOnly::kHasScale &&
             !CollectiveMainloopConvertOnly::kHasZero;
    }
  }());

  using CollectiveEpilogue =
      BuiltEpilogue<ElementC, Accumulator, TileShape, kAlignmentC>;

  template <class Mainloop>
  using GemmKernel = hytlass::gemm::kernel::GemmUniversal<
      ProblemShape, Mainloop, CollectiveEpilogue>;

  template <class Mainloop>
  using Gemm = GemmTestAdapter<GemmKernel<Mainloop>, kAlignmentA, kAlignmentB>;

  using GemmConvertOnly = Gemm<CollectiveMainloopConvertOnly>;
  using GemmScaleOnly = Gemm<CollectiveMainloopScaleOnly>;
  using GemmScaleWithZeroPoint = Gemm<CollectiveMainloopScaleWithZeroPoint>;
};

}  // namespace test::gemm::device::detail
