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

#include "hute/tensor.hpp"

#include "hute/arch/copy_gfx936.hpp"
#include "hute/arch/copy_gfx928.hpp"
#include "hute/arch/mma_gfx938.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/atom/copy_traits_gfx936.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hute/swizzle_layout.hpp"

#include "hytlass/arch/arch.h"
#include "hytlass/arch/mma.h"
#include "hytlass/detail/layout.hpp"
#include "hytlass/epilogue/collective/collective_builder.hpp"
#include "hytlass/epilogue/thread/linear_combination.h"
#include "hytlass/gemm/collective/collective_builder.hpp"

#include "dispatch_policy_extra.hpp"
#include "gfx938_mma_warpspecialized.hpp"
#include "gfx938_warpspecialized_epilogue.hpp"

namespace hytlass::gemm::collective {


namespace detail {

template <class TileShape, int Bytes>
HUTE_HOST_DEVICE constexpr auto make_wasp_smem_layout_atom_a() {
  using namespace hute;
  constexpr int BM = size<0>(TileShape{}), BK = size<2>(TileShape{});
  using BankSwizzle = Swizzle<Bytes == 16 ? 3 : 2, 4, Bytes <= 4 ? 2 : 3>;
  if constexpr (BK == 128 && BM % 64 == 0) {
    return composition(BankSwizzle{},
                       Layout<Shape<_64, _128>, Stride<_128, _1>>{});
  } else if constexpr (has_single_bit(BK)) {
    return composition(BankSwizzle{},
                       Layout<Shape<Int<BM>, Int<BK>>, Stride<Int<BK>, _1>>{});
  } else {
    return composition(BankSwizzle{},
                       Layout<Shape<_16, _64>, Stride<_64, _1>>{});
  }
}

template <class TileShape, class WarpShape, class Element, int Alignment,
          class SmemLayoutAtomA>
HUTE_HOST_DEVICE constexpr auto make_wasp_gmem_tiled_copy_a(SmemLayoutAtomA smem_layout_atom_a) {
  using namespace hute;
  constexpr int BM = size<0>(TileShape{}), BK = size<2>(TileShape{}),
                producers = size(WarpShape{}) / 2;
  constexpr int bytes = Alignment * sizeof(Element);
  // A narrow direct transaction uses one LDS dword per lane in each plane.
  constexpr int chunk = hute::max(bytes, int(sizeof(uint32_t)));
  constexpr int panel = 64 * chunk;
  constexpr int panels = BM * BK / (panel * producers);
  auto smem_layout_a = tile_to_shape(smem_layout_atom_a,
                                    Shape<Int<BM>, Int<BK>, _2>{});
  auto smem_stage = smem_layout_a(_, _, _0{});
  // For non-power-of-two BK, interleave producers by LDS panels.
  constexpr bool blocked = !has_single_bit(BK);
  using TV = Layout<
      Shape<Shape<_64, Int<producers>>, Shape<Int<chunk>, Int<panels>>>,
      Stride<Stride<Int<chunk>, Int<blocked ? panel : panels * panel>>,
             Stride<_1, Int<blocked ? panel * producers : panel>>>>;
  if constexpr (bytes >= sizeof(uint32_t)) {
    constexpr int count = panel % BK == 0 ? hute::gcd(panels, 8) : 1;
    using LaneLayout = decltype(composition(
        upcast<chunk>(smem_layout_atom_a.layout_a()), Layout<_64>{}));
    using Atom = Copy_Atom<
        Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<bytes, count>, LaneLayout>,
        Element>;
    return make_cotiled_copy(Atom{}, TV{}, smem_stage.layout_b());
  } else {
    using Op = GFX936_GLOBAL_DIRECT_TO_LDS<uint_bit_t<bytes * 8>, uint32_t>;
    using Atom = Copy_Atom<Copy_Traits<Op, MubufBoundSource>, Element>;
    return make_cotiled_copy(Atom{}, TV{}, smem_stage.layout_b());
  }
}

template <class TileShape, class Element, int Alignment>
HUTE_HOST_DEVICE constexpr auto make_wasp_gmem_copy_atom_b() {
  using namespace hute;
  constexpr int bytes = Alignment * sizeof(Element);
  if constexpr (bytes < 4) {
    static_assert(bytes == 1 || bytes == 2);
    using Pattern = conditional_t<bytes == 1,
        MubufOperandPattern<seq<0, 0, 0, 0>, seq<0, 1, 2, 3>>,
        MubufOperandPattern<seq<0, 0>, seq<0, 2>>>;
    return Copy_Atom<Copy_Traits<MUBUF_LOAD_SEQUENCE<bytes, Pattern>, Int<bytes>>,
                     Element>{};
  } else {
    constexpr int half_panels = size<2>(TileShape{}) / 64;
    constexpr int count = bytes == 16
        ? (half_panels % 2 == 0 ? 4 : (half_panels == 1 ? 2 : 1)) : 1;
    if constexpr (count == 4) {
      using Pattern = MubufPair64Pattern;
      using Step = Int<int(get<1>(typename Pattern::ByteOffsets{}))>;
      return Copy_Atom<Copy_Traits<MUBUF_LOAD_SEQUENCE<bytes, Pattern>, Step>,
                       Element>{};
    } else {
      using Pattern = conditional_t<count == 2,
          MubufOperandPattern<seq<0, 1>, seq<0, 0>>,
          MubufOperandPattern<seq<0>, seq<0>>>;
      return Copy_Atom<MUBUF_LOAD_SEQUENCE<bytes, Pattern>, Element>{};
    }
  }
}

template <class TileShape, class WarpShape, class Element, int Alignment>
HUTE_HOST_DEVICE constexpr auto make_wasp_gmem_tiled_copy_b() {
  using namespace hute;
  constexpr int BN = size<1>(TileShape{}), BK = size<2>(TileShape{});
  constexpr int WM = size<0>(WarpShape{}), WN = size<1>(WarpShape{}),
                RN = BN / (16 * WN);
  using TV = conditional_t<
      WM == 1,
      Layout<Shape<Shape<_16, _4, Int<WN>>, Shape<_16, Int<BK / 64>, Int<RN>>>,
             Stride<Stride<_1, Int<16 * BN>, Int<BN / WN>>,
                    Stride<Int<BN>, Int<64 * BN>, _16>>>,
      Layout<Shape<Shape<_16, _4, Int<WM>, Int<WN>>,
                   Shape<_16, Int<BK / 64>, Int<RN>>>,
             Stride<Stride<_1, Int<16 * BN>, _0, Int<BN / WN>>,
                    Stride<Int<BN>, Int<64 * BN>, _16>>>>;
  return make_tiled_copy_impl(
      make_wasp_gmem_copy_atom_b<TileShape, Element, Alignment>(), TV{},
      Shape<Int<BN>, Int<BK>>{});
}

} // namespace detail

template <
    class ElementA,
    class GmemLayoutA,
    int AlignmentA,
    class ElementB,
    class GmemLayoutB,
    int AlignmentB,
    class ElementAccumulator,
    class TileShape_MNK,
    class WarpShape_MNK,
    class InstructionShape_MNK,
    class ClusterShape_MNK,
    int Stages>
struct CollectiveBuilder<
    arch::Gfx938,
    arch::OpClassTensorOp,
    ElementA,
    GmemLayoutA,
    AlignmentA,
    ElementB,
    GmemLayoutB,
    AlignmentB,
    ElementAccumulator,
    TileShape_MNK,
    WarpShape_MNK,
    InstructionShape_MNK,
    ClusterShape_MNK,
    StageCount<Stages>,
    KernelGfx938WarpSpecialized,
    void> {
  static_assert(hute::is_same_v<ElementA, hute::float_e4m3_t> &&
                    hute::is_same_v<ElementB, hute::float_e4m3_t>,
                "gfx938 WarpSpecialized supports F8 x F8 only.");
  static_assert(hute::is_same_v<ElementAccumulator, float>,
                "gfx938 WarpSpecialized requires FP32 accumulation.");
  static_assert(hute::is_same_v<GmemLayoutA, layout::RowMajor> &&
                    hute::is_same_v<GmemLayoutB, layout::ColumnMajor>,
                "gfx938 WarpSpecialized supports native TN operands only.");
  static_assert(hute::has_single_bit(uint32_t(AlignmentA)) && AlignmentA <= 16 &&
                hute::has_single_bit(uint32_t(AlignmentB)) && AlignmentB <= 16,
                "WASP supports MUBUF transactions of 1, 2, 4, 8 or 16 bytes.");
  static constexpr int BM=hute::size<0>(TileShape_MNK{}), BN=hute::size<1>(TileShape_MNK{});
  static constexpr int BK=hute::size<2>(TileShape_MNK{});
  static constexpr int WM=hute::size<0>(WarpShape_MNK{}), WN=hute::size<1>(WarpShape_MNK{});
  static constexpr int Consumers=WM*WN, Producers=Consumers/2;
  static_assert(hute::is_static<TileShape_MNK>::value && hute::is_static<WarpShape_MNK>::value);
  static_assert(BM>0 && BN>0 && BK>0 && WM>0 && WN>0);
  static_assert(hute::size<2>(WarpShape_MNK{})==1 && (WM&(WM-1))==0 && (WN&(WN-1))==0);
  static_assert(Consumers==2 || Consumers==4 || Consumers==8);
  static_assert(BM%(32*WM)==0 && BN%(32*WN)==0 && BK%64==0);
  static_assert(BM*BK%(1024*Producers)==0);
  static_assert(hute::is_same_v<
                    InstructionShape_MNK,
                    hute::Shape<hute::_16, hute::_16, hute::_32>>,
                "gfx938 WarpSpecialized requires InstructionShape 16x16x32.");
  static_assert(hute::is_same_v<
                    ClusterShape_MNK,
                    hute::Shape<hute::_1, hute::_1, hute::_1>>,
                "gfx938 WarpSpecialized requires ClusterShape 1x1x1.");

  static_assert(Stages == 2,
                "gfx938 WarpSpecialized supports StageCount<2> only.");

  using StrideA = TagToStrideA_t<GmemLayoutA>;
  using StrideB = TagToStrideB_t<GmemLayoutB>;

  static constexpr int MmaMRepeats = BM / (16 * WM);
  static constexpr int MmaNRepeats = BN / (16 * WN);
  using PermM = hute::conditional_t<
      WM == 1, hute::Layout<hute::Int<BM>>,
      hute::Layout<hute::Shape<hute::_16, hute::Int<WM>, hute::Int<MmaMRepeats>>,
                   hute::Stride<hute::_1, hute::Int<16 * MmaMRepeats>, hute::_16>>>;
  using PermN = hute::Layout<
      hute::Shape<hute::_16, hute::Int<WN>, hute::Int<MmaNRepeats>>,
      hute::Stride<hute::_1, hute::Int<16 * MmaNRepeats>, hute::_16>>;
  using PermK = hute::Layout<hute::Shape<hute::_8, hute::_4, hute::_2, hute::Int<BK / 64>>,
                            hute::Stride<hute::_1, hute::_16, hute::_8, hute::_64>>;
  using TiledMma = hute::TiledMMA<
      hute::MMA_Atom<hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT>,
      hute::Layout<WarpShape_MNK>, hute::Tile<PermM, PermN, PermK>>;
  using SmemLayoutAtomA = decltype(detail::make_wasp_smem_layout_atom_a<
      TileShape_MNK, AlignmentA * sizeof(ElementA)>());
  using SmemCopyAtomA = hute::Copy_Atom<hute::UniversalCopy<hute::conditional_t<
      (BK / 64) % 2 == 0, hute::uint128_t, uint64_t>>, ElementA>;
  using GmemTiledCopyA = decltype(detail::make_wasp_gmem_tiled_copy_a<
      TileShape_MNK, WarpShape_MNK, ElementA, AlignmentA>(SmemLayoutAtomA{}));
  using GmemTiledCopyB = decltype(detail::make_wasp_gmem_tiled_copy_b<
      TileShape_MNK, WarpShape_MNK, ElementB, AlignmentB>());
  using SmemLayoutA = decltype(hute::tile_to_shape(SmemLayoutAtomA{},
      hute::make_shape(hute::Int<BM>{},hute::Int<BK>{},hute::Int<Stages>{})));

  using DispatchPolicy = MainloopGfx938WarpSpecialized<
      Stages,
      arch::Gfx938,
      ClusterShape_MNK,
      KernelGfx938WarpSpecialized>;

  using CollectiveOp = CollectiveMma<
      DispatchPolicy,
      TileShape_MNK,
      ElementA,
      StrideA,
      ElementB,
      StrideB,
      TiledMma,
      GmemTiledCopyA,
      SmemLayoutAtomA,
      SmemCopyAtomA,
      hute::identity,
      GmemTiledCopyB,
      void,
      void,
      hute::identity>;
  static_assert(CollectiveOp::kAlignmentA == AlignmentA &&
                CollectiveOp::kAlignmentB == AlignmentB,
                "The mainloop Copy types must preserve the requested A/B alignments.");
  static_assert(hute::is_same_v<SmemLayoutA, typename CollectiveOp::SmemLayoutA>,
                "A copy factory and Collective must use the same two-stage layout.");
};

} // namespace hytlass::gemm::collective

namespace hytlass::epilogue::collective {

template <
    class TileShape_MNK,
    class ClusterShape_MNK,
    class EpilogueTileType,
    class ElementAccumulator,
    class ElementCompute,
    class ElementC,
    class GmemLayoutTagC,
    int AlignmentC,
    class ElementD,
    class GmemLayoutTagD,
    int AlignmentD,
    FloatRoundStyle RoundStyle>
struct CollectiveBuilder<
    arch::Gfx938,
    arch::OpClassTensorOp,
    TileShape_MNK,
    ClusterShape_MNK,
    EpilogueTileType,
    ElementAccumulator,
    ElementCompute,
    ElementC,
    GmemLayoutTagC,
    AlignmentC,
    ElementD,
    GmemLayoutTagD,
    AlignmentD,
    gemm::EpilogueGfx938WarpSpecialized,
    fusion::LinearCombination<ElementD, ElementCompute, ElementC, ElementCompute, RoundStyle>> {
  static_assert(hute::is_same_v<ClusterShape_MNK, hute::Shape<hute::_1, hute::_1, hute::_1>>,
                "gfx938 WarpSpecialized requires ClusterShape 1x1x1.");
  static_assert(hute::is_static<TileShape_MNK>::value &&
                    hute::rank(TileShape_MNK{}) == 3);
  static_assert(hute::is_same_v<GmemLayoutTagC, hytlass::layout::RowMajor> &&
                    hute::is_same_v<GmemLayoutTagD, hytlass::layout::RowMajor>,
                "gfx938 WarpSpecialized epilogue supports row-major C/D only.");
  static_assert(hute::is_same_v<ElementC, hytlass::bfloat16_t> &&
                    hute::is_same_v<ElementD, hytlass::bfloat16_t>,
                "gfx938 WarpSpecialized epilogue supports BF16 C/D only.");
  static_assert(hute::has_single_bit(uint32_t(AlignmentC)) && AlignmentC <= 8 &&
                hute::has_single_bit(uint32_t(AlignmentD)) && AlignmentD <= 8,
                "WASP supports BF16 epilogue alignments of 1, 2, 4 or 8 elements.");

  static constexpr int BlockM = hute::size<0>(TileShape_MNK{});
  static constexpr int BlockN = hute::size<1>(TileShape_MNK{});
  using CtaEpilogueTile = hute::Shape<hute::Int<BlockM / Gfx938EpilogueMChunks>,
                                     hute::Int<BlockN>>;
  using EpilogueTile = hute::conditional_t<hute::is_same_v<EpilogueTileType, EpilogueTileAuto>,
                                           CtaEpilogueTile, EpilogueTileType>;
  static_assert(BlockM > 0 && BlockM % Gfx938EpilogueMChunks == 0 && BlockN > 0);
  static_assert(hute::is_static<EpilogueTile>::value && hute::rank(EpilogueTile{}) == 2);
  static_assert(hute::size<0>(EpilogueTile{}) == BlockM / Gfx938EpilogueMChunks &&
                hute::size<1>(EpilogueTile{}) == BlockN,
                "The WASP epilogue tile must cover one CTA M chunk and all CTA columns.");
  using StrideC = hytlass::detail::TagToStrideC_t<GmemLayoutTagC>;
  using StrideD = hytlass::detail::TagToStrideC_t<GmemLayoutTagD>;
  using ThreadOp = thread::LinearCombination<
      ElementD, 2, ElementAccumulator, ElementCompute,
      thread::ScaleType::Default, RoundStyle, ElementC>;
  // One MMA lane owns four consecutive C columns.
  using CStorage = hute::uint_byte_t<hute::min(AlignmentC, 4) * sizeof(ElementC)>;
  using DStorage = hute::uint_byte_t<AlignmentD * sizeof(ElementD)>;
  using CopyAtomG2R = hute::Copy_Atom<hute::UniversalCopy<CStorage>, ElementC>;
  // R2S writes accumulator pairs; S2R reloads 4 elements per lane so that a
  // lane holds 8 contiguous columns for one 16-byte global store.
  using CopyAtomR2S = hute::Copy_Atom<hute::UniversalCopy<uint32_t>, ElementD>;
  using CopyAtomS2R = hute::Copy_Atom<hute::UniversalCopy<uint64_t>, ElementD>;
  using TiledCopyS2R = decltype(hute::make_tiled_copy(
      CopyAtomS2R{},
      hute::Layout<hute::Shape<hute::_16, hute::_4>, hute::Stride<hute::_4, hute::_1>>{},
      hute::Layout<hute::Shape<hute::_1, hute::_8>>{}));
  using CopyAtomR2G = hute::Copy_Atom<hute::UniversalCopy<DStorage>, ElementD>;

  using CollectiveOp = Gfx938WarpSpecializedEpilogue<
      TileShape_MNK,
      EpilogueTile,
      StrideC,
      StrideD,
      ThreadOp,
      CopyAtomG2R,
      CopyAtomR2S,
      TiledCopyS2R,
      CopyAtomR2G>;
};

} // namespace hytlass::epilogue::collective
