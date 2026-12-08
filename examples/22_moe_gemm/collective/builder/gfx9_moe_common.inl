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

#include "../packet_width.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/tensor.hpp"
#include "hytlass/detail/layout.hpp"
#include "hytlass/gemm/collective/collective_builder.hpp"

namespace hytlass::example::moe::collective::detail {

template <class Element, int Alignment, int MinElements = 1>
constexpr int byte_transaction_width() {
  static_assert(sizeof(Element) == 1, "MoE input transactions use byte elements.");
  return hytlass::example::moe::detail::select_packet_elements<
      Element, Alignment, MinElements, 16>();
}

template <class Element, int Alignment>
struct GlobalTransaction {
  static constexpr int Bytes = byte_transaction_width<Element, Alignment>();
  using Atom = hute::Copy_Atom<
      hute::UniversalCopy<hute::uint_bit_t<8 * Bytes>>, Element>;
};

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          int AlignmentB, class ElementAccumulator, class TileShape,
          class WarpShape, class InstructionShape, class ClusterShape,
          class Stages>
constexpr bool check_moe_builder_arguments() {
  constexpr int BM = hute::size<0>(TileShape{});
  constexpr int BN = hute::size<1>(TileShape{});
  constexpr int BK = hute::size<2>(TileShape{});
  constexpr int WM = hute::size<0>(WarpShape{});
  constexpr int WN = hute::size<1>(WarpShape{});
  constexpr bool IsInt8 = hute::is_same_v<ElementA, int8_t> &&
                          hute::is_same_v<ElementB, int8_t> &&
                          hute::is_same_v<ElementAccumulator, int32_t>;
  constexpr bool IsFP8 = hute::is_same_v<ElementA, hute::float_e4m3_t> &&
                           hute::is_same_v<ElementB, hute::float_e4m3_t> &&
                           hute::is_same_v<ElementAccumulator, float>;
  static_assert(
      hute::is_same_v<ClusterShape, hute::Shape<hute::_1, hute::_1, hute::_1>>,
      "MoE requires a single-CTA cluster.");
  static_assert(hute::is_same_v<InstructionShape,
                                hute::Shape<hute::_16, hute::_16, hute::_32>>,
                "MoE requires a 16x16x32 instruction shape.");
  static_assert(IsInt8 || IsFP8,
                "MoE requires E4M3/E4M3/FP32 or signed I8/I8/I32.");
  static_assert(hute::is_same_v<LayoutA, hytlass::layout::RowMajor>,
                "MoE requires RowMajor A.");
  static_assert(
      hute::is_same_v<Stages, hytlass::gemm::collective::StageCount<2>>,
      "MoE requires explicit StageCount<2>.");
  static_assert(BM > 0 && BN > 0 && BK > 0,
                "MoE tile dimensions must be positive.");
  static_assert(
      WM > 0 && WN > 0 && hute::size<2>(WarpShape{}) == 1 &&
          int64_t(WM) * WN <= 16,
      "MoE requires positive M/N warps, one K warp, and at most 1024 threads.");
  static_assert(AlignmentA > 0 && AlignmentB > 0,
                "MoE input alignments must be positive.");
  return true;
}

template <class TileShape, class WarpShape, int WarpNSpan>
constexpr bool whole_warp_tiles() {
  static_assert(
      hute::size<0>(TileShape{}) % (16 * hute::size<0>(WarpShape{})) == 0 &&
          hute::size<1>(TileShape{}) %
                  (WarpNSpan * hute::size<1>(WarpShape{})) ==
              0 &&
          hute::size<2>(TileShape{}) % 64 == 0,
      "MoE tile must contain whole warp M/N tiles and K windows.");
  return true;
}

template <class LayoutB, class PackedLayout, class PackedStride>
struct BStride {
  static_assert(hute::is_same_v<LayoutB, PackedLayout> ||
                    hute::is_same_v<LayoutB, hytlass::layout::ColumnMajor>,
                "The selected MoE schedule requires its packed B format or "
                "ColumnMajor B.");
  using type = hute::conditional_t<
      hute::is_same_v<LayoutB, PackedLayout>, PackedStride,
      hytlass::detail::TagToStrideB_t<hytlass::layout::ColumnMajor>>;
};

template <class TileShape>
struct RegisterK64MmaPermutation {
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  // The two K32 instructions consume the same K64 register slot.
  using K = hute::Layout<hute::Shape<hute::_8, hute::_4, hute::_2>,
                         hute::Stride<hute::_1, hute::_16, hute::_8>>;
  using type =
      hute::Tile<hute::Layout<hute::Int<BM>>, hute::Layout<hute::Int<BN>>, K>;
};

template <class Atom>
HUTE_HOST_DEVICE constexpr auto make_register_k64_raw_copy(Atom atom) {
  // Each lane reads one K16 interval. The two subsequent word exchanges
  // consume separate halves of that byte interval in MMA order.
  return hute::make_tiled_copy(
      atom,
      hute::Layout<hute::Shape<hute::_16, hute::_4>,
                   hute::Stride<hute::_4, hute::_1>>{},
      hute::Layout<hute::Shape<hute::_1, hute::_16>>{});
}

using RegisterK64ShuffleA = decltype(hute::make_tiled_copy(
    hute::Copy_Atom<hute::WARP64_SHUFFLE_B32<hute::Warp64ShuffleTranspose16x4>,
                    uint32_t>{},
    hute::Layout<hute::Shape<hute::_64, hute::_1>>{},
    hute::Layout<hute::Shape<hute::_1, hute::_2>>{}));

}  // namespace hytlass::example::moe::collective::detail
