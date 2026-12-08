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
#include "../epilogue/lds_exchange_epilogue.hpp"
#include "../epilogue/wasp_handoff_epilogue.hpp"
#include "../dispatch_policy.hpp"
#include "../fusion_operation.hpp"
#include "hytlass/arch/mma.h"
#include "hytlass/detail/layout.hpp"
#include "hytlass/epilogue/collective/collective_builder.hpp"
#include "hytlass/epilogue/collective/collective_epilogue.hpp"

namespace hytlass::example::moe::collective::detail {

template <class Schedule>
inline constexpr bool registered_epilogue_schedule_v =
    hute::is_same_v<Schedule, EpilogueDirectStore> ||
    hute::is_same_v<Schedule, EpilogueDirectStorePreload> ||
    hute::is_same_v<Schedule, EpilogueDirectStoreDeferred> ||
    hute::is_same_v<Schedule, EpilogueDirectStoreNPair> ||
    hute::is_same_v<Schedule, EpilogueLdsExchange> ||
    hute::is_same_v<Schedule, EpilogueLdsExchangeDeferred> ||
    hute::is_same_v<Schedule, EpilogueDirectStoreLaneN8> ||
    hute::is_same_v<Schedule, EpilogueDirectStoreLaneN8Deferred> ||
    hute::is_same_v<Schedule, EpilogueLdsExchangeSignal> ||
    hute::is_same_v<Schedule, EpilogueWaspHandoffVector8>;

template <class Schedule>
struct EpilogueScheduleTraits {
  static constexpr bool kLdsExchange =
      hute::is_same_v<Schedule, EpilogueLdsExchange> ||
      hute::is_same_v<Schedule, EpilogueLdsExchangeDeferred> ||
      hute::is_same_v<Schedule, EpilogueLdsExchangeSignal>;
  static constexpr bool kWasp =
      hute::is_same_v<EpilogueWaspHandoffVector8, Schedule>;
  static constexpr bool kNPair =
      hute::is_same_v<EpilogueDirectStoreNPair, Schedule>;
  static constexpr bool kLaneN8 =
      hute::is_same_v<Schedule, EpilogueDirectStoreLaneN8> ||
      hute::is_same_v<Schedule, EpilogueDirectStoreLaneN8Deferred>;
  static constexpr int MaxStoreElements = kLdsExchange || kWasp || kLaneN8 ? 8
                                          : kNPair              ? 2
                                                                : 4;
};

template <class Schedule, class TileShape, class ElementAccumulator, class ElementD, class StageC,
          bool Exchange = EpilogueScheduleTraits<Schedule>::kLdsExchange>
struct EpilogueStorageSelector {
  using type = void;
};

template <class Schedule, class TileShape, class ElementAccumulator, class ElementD, class StageC>
struct EpilogueStorageSelector<Schedule, TileShape, ElementAccumulator, ElementD, StageC, true> {
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static_assert(BM > 0 && BM % 16 == 0 && BN > 0 && BN % 8 == 0,
                "LDS exchange stages whole M16 rows with an N8-aligned pitch.");
  // The padding places R2S rows of an M16 owner on distinct LDS banks.
  template <int Rows>
  using StagingLayout = hute::Layout<hute::Shape<hute::Int<Rows>, hute::Int<BN>>,
                                     hute::Stride<hute::Int<BN + 8>, hute::_1>>;
  template <int Rows>
  static constexpr bool fits =
      BM % Rows == 0 &&
      sizeof(LdsExchangeStorage<ElementD, StagingLayout<Rows>, BM, BN, StageC>) <= 65536;
  // Amortize deferred INT8 exchanges over larger stages on long M tiles.
  static constexpr bool BatchStages =
      hute::is_same_v<Schedule, EpilogueLdsExchangeDeferred> &&
      hute::is_same_v<ElementAccumulator, int32_t> && BM / 64 >= 4;
  static constexpr int StageRows = BatchStages && fits<64> ? 64 : fits<32> ? 32 : 16;
  static_assert(fits<StageRows>, "A whole M16 output stage must fit in LDS.");
  using type = StagingLayout<StageRows>;
};

template <class Stride>
inline constexpr bool row_major_output_v =
    hute::rank(Stride{}) == 3 &&
    hute::is_same_v<hute::remove_cvref_t<decltype(hute::get<1>(Stride{}))>,
                    hute::_1>;

template <class ArchTag, class Schedule, class TileShape, class ClusterShape,
          class EpilogueTile, class ElementAccumulator, class ElementCompute,
          class ElementC, class LayoutC, int AlignmentC, class ElementD,
          class LayoutD, int AlignmentD, class FusionOp>
struct MoeEpilogueBuilder {
  static_assert(hute::is_same_v<ArchTag, hytlass::arch::Gfx938>,
                "Unregistered MoE epilogue architecture.");
  using Traits = EpilogueScheduleTraits<Schedule>;
  using CopyBinding = hytlass::example::moe::detail::EpilogueCopyBinding<
      FusionOp, ElementC, LayoutC, AlignmentC, ElementD, LayoutD, AlignmentD,
      Traits::MaxStoreElements, Traits::kNPair ? 2 : 1>;
  using StrideC = typename CopyBinding::StrideC;
  using StrideD = typename CopyBinding::StrideD;
  static_assert(
      hute::is_same_v<ClusterShape, hute::Shape<hute::_1, hute::_1, hute::_1>>,
      "MoE output requires a single-CTA cluster.");
  static_assert(
      hute::is_same_v<EpilogueTile,
                      hytlass::epilogue::collective::EpilogueTileAuto>,
      "MoE output requires the automatic output tile.");
  // Accumulator type support follows the implemented output protocols.
  static constexpr bool SignedInt8Output =
      hute::is_same_v<Schedule, EpilogueDirectStorePreload> ||
      hute::is_same_v<Schedule, EpilogueDirectStoreDeferred> ||
      hute::is_same_v<Schedule, EpilogueLdsExchange> ||
      hute::is_same_v<Schedule, EpilogueLdsExchangeDeferred> ||
      hute::is_same_v<Schedule, EpilogueWaspHandoffVector8> || Traits::kLaneN8;
  static_assert(
      (hute::is_same_v<ElementAccumulator, float> ||
       (hute::is_same_v<ElementAccumulator, int32_t> && SignedInt8Output)),
      "MoE output requires FP32 compute and a supported accumulator type.");
  static_assert(sizeof(ElementD) == 2, "MoE output requires 16-bit D.");
  static_assert(hytlass::example::moe::detail::is_row_column_fusion_v<FusionOp>,
                "MoE output requires a row/column scale fusion.");

  static constexpr bool valid_fusion_types() {
    if constexpr (
        !hytlass::example::moe::detail::is_row_column_fusion_v<FusionOp>) {
      return false;
    } else {
      constexpr bool common =
          hute::is_same_v<typename FusionOp::ElementCompute, ElementCompute> &&
          hute::is_same_v<typename FusionOp::ElementOutput, ElementD> &&
          (hute::is_same_v<Schedule, EpilogueDirectStore> ||
           hute::is_same_v<ElementD, hute::bfloat16_t>) &&
          FusionOp::IsPerRowScaleSupported && FusionOp::IsPerColScaleSupported &&
          FusionOp::ThreadOp::kSupportedTypes;
      if constexpr (FusionOp::IsSourceSupported) {
        return common &&
               hute::is_same_v<typename FusionOp::ElementSource, ElementC>;
      } else {
        using ChannelStride = typename FusionOp::ChannelStride;
        return common &&
               (hute::is_same_v<ChannelStride, hute::Stride<hute::_1, int64_t>> ||
                hute::is_same_v<ChannelStride, hute::Stride<int64_t, int64_t>> ||
                (!Traits::kNPair &&
                 hute::is_same_v<ChannelStride, hute::Stride<hute::_0, int64_t>>));
      }
    }
  }
  static_assert(
      valid_fusion_types(),
      "Fusion element types or scale stride do not match the MoE epilogue.");
  static_assert(!FusionOp::IsSourceSupported ||
                    row_major_output_v<StrideC>,
                "MoE epilogues with C require row-major C.");
  static_assert(row_major_output_v<StrideD>,
                "MoE output requires row-major D.");

  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  using CopyAtomR2G = typename CopyBinding::CopyAtomR2G;
  using CopyAtomG2R = typename CopyBinding::CopyAtomG2R;
  using StageC = hute::conditional_t<
      (hytlass::example::moe::detail::source_packet_width_v<CopyAtomG2R> > 1),
      typename CopyBinding::SourceElement, void>;
  using SmemLayout = typename EpilogueStorageSelector<
      Schedule, TileShape, ElementAccumulator, ElementD, StageC>::type;
  using CopyAtomR2S = hute::conditional_t<
      Traits::kLdsExchange,
      hute::Copy_Atom<hute::UniversalCopy<ElementD>, ElementD>, void>;
  using CollectiveOp = hytlass::epilogue::collective::CollectiveEpilogue<
      EpilogueDispatch<ArchTag, Schedule>, TileShape,
      ElementC, StrideC,
      ElementD, StrideD, CopyAtomG2R, CopyAtomR2G, SmemLayout, CopyAtomR2S,
      FusionOp>;
};

}  // namespace hytlass::example::moe::collective::detail

namespace hytlass::epilogue::collective {
namespace moe_builder = hytlass::example::moe::collective;

template <class TileShape, class ClusterShape, class EpilogueTile,
          class ElementAccumulator, class ElementCompute, class ElementC,
          class LayoutC, int AlignmentC, class ElementD, class LayoutD,
          int AlignmentD, class Schedule, class FusionOp>
struct CollectiveBuilder<
    arch::Gfx938, arch::OpClassTensorOp, TileShape, ClusterShape, EpilogueTile,
    ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC, ElementD,
    LayoutD, AlignmentD, Schedule, FusionOp,
    hute::enable_if_t<
        moe_builder::detail::registered_epilogue_schedule_v<Schedule>>>
    : moe_builder::detail::MoeEpilogueBuilder<
          arch::Gfx938, Schedule, TileShape, ClusterShape, EpilogueTile,
          ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC,
          ElementD, LayoutD, AlignmentD, FusionOp> {};

}  // namespace hytlass::epilogue::collective
