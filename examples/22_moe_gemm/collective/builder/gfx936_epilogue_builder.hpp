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

#include "../epilogue/direct_store_epilogue.hpp"
#include "hytlass/epilogue/collective/collective_builder.hpp"

namespace hytlass::epilogue::collective {

namespace moe_builder = hytlass::example::moe::collective;

template <class TileShape, class ClusterShape, class EpilogueTile,
          class ElementC, class LayoutC, int AlignmentC, int AlignmentD, class FusionOp>
struct CollectiveBuilder<
    arch::Gfx936, arch::OpClassTensorOp, TileShape, ClusterShape, EpilogueTile,
    int32_t, float, ElementC, LayoutC, AlignmentC, hute::bfloat16_t,
    layout::RowMajor, AlignmentD, moe_builder::EpilogueDirectStorePreload,
    FusionOp,
    hute::enable_if_t<
        hytlass::example::moe::detail::is_row_column_fusion_v<FusionOp> &&
        ((hute::is_same_v<ElementC, hute::bfloat16_t> &&
          hute::is_same_v<LayoutC, layout::RowMajor>) ||
         (!FusionOp::IsSourceSupported && hute::is_void_v<ElementC> &&
          (hute::is_void_v<LayoutC> || hute::is_same_v<LayoutC, layout::RowMajor>)))>> {
  static_assert(hute::is_same_v<ClusterShape,
                                hute::Shape<hute::_1, hute::_1, hute::_1>> &&
                    hute::is_same_v<EpilogueTile, EpilogueTileAuto>,
                "gfx936 RegisterK64 output requires one CTA and the automatic "
                "output tile.");
  static_assert(hute::is_same_v<typename FusionOp::ElementOutput, hute::bfloat16_t> &&
                    hute::is_same_v<typename FusionOp::ElementCompute, float> &&
                    FusionOp::ThreadOp::kSupportedTypes,
                "gfx936 RegisterK64 requires FP32 scaling and BF16 output.");
  static constexpr bool compatible_source_or_scale() {
    if constexpr (FusionOp::IsSourceSupported) {
      return hute::is_same_v<typename FusionOp::ElementSource, hute::bfloat16_t>;
    } else {
      using ChannelStride = typename FusionOp::ChannelStride;
      return hute::is_same_v<ChannelStride, hute::Stride<hute::_1, int64_t>> ||
             hute::is_same_v<ChannelStride, hute::Stride<int64_t, int64_t>>;
    }
  }
  static_assert(compatible_source_or_scale(),
                "gfx936 RegisterK64 requires BF16 C and contiguous column scales.");
  using CopyBinding = hytlass::example::moe::detail::EpilogueCopyBinding<
      FusionOp, ElementC, LayoutC, AlignmentC,
      hute::bfloat16_t, layout::RowMajor, AlignmentD, 4>;
  using CopyAtomR2G = typename CopyBinding::CopyAtomR2G;
  using CopyAtomG2R = typename CopyBinding::CopyAtomG2R;
  using StrideC = typename CopyBinding::StrideC;
  using StrideD = typename CopyBinding::StrideD;
  using CollectiveOp = CollectiveEpilogue<
      moe_builder::EpilogueDispatch<arch::Gfx936,
                                    moe_builder::EpilogueDirectStorePreload>,
      TileShape, ElementC, StrideC, hute::bfloat16_t, StrideD,
      CopyAtomG2R, CopyAtomR2G, void, void, FusionOp>;
};

}  // namespace hytlass::epilogue::collective
