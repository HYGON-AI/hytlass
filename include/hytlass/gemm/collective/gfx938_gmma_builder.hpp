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

#include <type_traits>

#include "hytlass/arch/mma.h"
#include "hytlass/detail/collective.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/gemm/dispatch_policy.hpp"
#include "hytlass/gemm/collective/mma_mls_multistage_mixed_input.hpp"

#include "hute/atom/copy_traits_gfx938.hpp"
#include "hute/atom/mma_atom.hpp"

namespace hytlass::gemm::collective
{

namespace detail
{

template <
  class StageCountType, class TileShape,
  class ElementA, class ElementB,
  class SmemLayoutAtomA, class SmemLayoutAtomB>
struct Gfx938MlsStageCount;

template <
  int Stages, class TileShape,
  class ElementA, class ElementB,
  class SmemLayoutAtomA, class SmemLayoutAtomB>
struct Gfx938MlsStageCount<
    StageCount<Stages>, TileShape,
    ElementA, ElementB, SmemLayoutAtomA, SmemLayoutAtomB>
{
  static constexpr int value = Stages;
};

template <
  int Carveout, class TileShape,
  class ElementA, class ElementB,
  class SmemLayoutAtomA, class SmemLayoutAtomB>
struct Gfx938MlsStageCount<
    StageCountAutoCarveout<Carveout>, TileShape,
    ElementA, ElementB, SmemLayoutAtomA, SmemLayoutAtomB>
{
  static constexpr int kLdsCapacity = 64 * 1024;
  static_assert(Carveout >= 0 && Carveout < kLdsCapacity);
  static constexpr int kTileM = hute::size<0>(TileShape{});
  static constexpr int kTileN = hute::size<1>(TileShape{});
  static constexpr int kTileK = hute::size<2>(TileShape{});

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{}, make_shape(Int<kTileM>{}, Int<kTileK>{}, _1{}),
      Step<_2, _1, _3>{}));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{}, make_shape(Int<kTileN>{}, Int<kTileK>{}, _1{}),
      Step<_2, _1, _3>{}));
  static constexpr int kBytesPerStage =
      cosize_v<SmemLayoutA> * static_cast<int>(sizeof(ElementA)) +
      cosize_v<SmemLayoutB> * static_cast<int>(sizeof(ElementB));
  static_assert(kBytesPerStage > 0,
                "gfx938 MLS stage footprint must be positive.");
  static constexpr int kMaxFit = (kLdsCapacity - Carveout) / kBytesPerStage;
  static_assert(kMaxFit >= 2,
                "At least two gfx938 MLS stages must fit in LDS.");
  static constexpr int value = hute::min(kMaxFit, 5);
};

template <class InstructionShape>
HUTE_HOST_DEVICE constexpr auto
mmac_selector_i8()
{
  constexpr int kM = hute::size<0>(InstructionShape{});
  constexpr int kN = hute::size<1>(InstructionShape{});
  constexpr int kK = hute::size<2>(InstructionShape{});
  if constexpr (kM == 32 && kN == 32 && kK == 32) {
    return hute::GFX938_32x32x32_I32I8I8I32_NT_LIT{};
  } else {
    static_assert(kM == 16 && kN == 16 && kK == 32,
                  "gfx938 MLS I8 requires 16x16x32 or 32x32x32.");
    return hute::GFX938_16x16x32_I32I8I8I32_NT_LIT{};
  }
}

template <class InstructionShape>
HUTE_HOST_DEVICE constexpr auto
mmac_selector_u8()
{
  constexpr int kM = hute::size<0>(InstructionShape{});
  constexpr int kN = hute::size<1>(InstructionShape{});
  constexpr int kK = hute::size<2>(InstructionShape{});
  if constexpr (kM == 32 && kN == 32 && kK == 32) {
    return hute::GFX938_32x32x32_I32U8U8I32_NT_LIT{};
  } else {
    static_assert(kM == 16 && kN == 16 && kK == 32,
                  "gfx938 MLS U8 requires 16x16x32 or 32x32x32.");
    return hute::GFX938_16x16x32_I32U8U8I32_NT_LIT{};
  }
}

template <class InstructionShape, class ElementA, class ElementB>
HUTE_HOST_DEVICE constexpr auto
mmac_selector_f8()
{
  constexpr int kM = hute::size<0>(InstructionShape{});
  constexpr int kN = hute::size<1>(InstructionShape{});
  constexpr int kK = hute::size<2>(InstructionShape{});
  constexpr bool kWide = kM == 32 && kN == 32 && kK == 32;
  static_assert(kWide || (kM == 16 && kN == 16 && kK == 32),
                "gfx938 MLS F8/BF8 requires 16x16x32 or 32x32x32.");
  if constexpr (hute::is_same_v<ElementA, hute::float_e4m3_t> &&
                hute::is_same_v<ElementB, hute::float_e4m3_t>) {
    if constexpr (kWide) {
      return hute::GFX938_32x32x32_F32F8F8F32E4M3E4M3_NT_LIT{};
    } else {
      return hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT{};
    }
  } else if constexpr (hute::is_same_v<ElementA, hute::float_e5m2_t> &&
                       hute::is_same_v<ElementB, hute::float_e5m2_t>) {
    if constexpr (kWide) {
      return hute::GFX938_32x32x32_F32F8F8F32E5M2E5M2_NT_LIT{};
    } else {
      return hute::GFX938_16x16x32_F32F8F8F32E5M2E5M2_NT_LIT{};
    }
  } else if constexpr (hute::is_same_v<ElementA, hute::float_e4m3_t>) {
    static_assert(hute::is_same_v<ElementB, hute::float_e5m2_t>);
    if constexpr (kWide) {
      return hute::GFX938_32x32x32_F32F8F8F32E4M3E5M2_NT_LIT{};
    } else {
      return hute::GFX938_16x16x32_F32F8F8F32E4M3E5M2_NT_LIT{};
    }
  } else {
    static_assert(hute::is_same_v<ElementA, hute::float_e5m2_t> &&
                  hute::is_same_v<ElementB, hute::float_e4m3_t>);
    if constexpr (kWide) {
      return hute::GFX938_32x32x32_F32F8F8F32E5M2E4M3_NT_LIT{};
    } else {
      return hute::GFX938_16x16x32_F32F8F8F32E5M2E4M3_NT_LIT{};
    }
  }
}

template <class InstructionShape>
HUTE_HOST_DEVICE constexpr auto
mmac_selector_f16()
{
  constexpr int kM = hute::size<0>(InstructionShape{});
  constexpr int kN = hute::size<1>(InstructionShape{});
  constexpr int kK = hute::size<2>(InstructionShape{});
  if constexpr (kM == 32 && kN == 32 && kK == 16) {
    return hute::GFX938_32x32x16_F32F16F16F32_NT_LIT{};
  } else {
    static_assert(kM == 16 && kN == 16 && kK == 16,
                  "gfx938 MLS F16 requires 16x16x16 or 32x32x16.");
    return hute::GFX938_16x16x16_F32F16F16F32_NT_LIT{};
  }
}

template <class InstructionShape>
HUTE_HOST_DEVICE constexpr auto
mmac_selector_bf16()
{
  constexpr int kM = hute::size<0>(InstructionShape{});
  constexpr int kN = hute::size<1>(InstructionShape{});
  constexpr int kK = hute::size<2>(InstructionShape{});
  if constexpr (kM == 32 && kN == 32 && kK == 16) {
    return hute::GFX938_32x32x16_F32BF16BF16F32_NT_LIT{};
  } else {
    static_assert(kM == 16 && kN == 16 && kK == 16,
                  "gfx938 MLS BF16 requires 16x16x16 or 32x32x16.");
    return hute::GFX938_16x16x16_F32BF16BF16F32_NT_LIT{};
  }
}

template <class InstructionShape, class ElementA, class ElementB>
HUTE_HOST_DEVICE constexpr auto
mmac_selector()
{
  if constexpr (hute::is_same_v<ElementA, int8_t>) {
    return mmac_selector_i8<InstructionShape>();
  } else if constexpr (hute::is_same_v<ElementA, uint8_t>) {
    return mmac_selector_u8<InstructionShape>();
  } else if constexpr (is_mixed_input_fp8_v<ElementA>) {
    return mmac_selector_f8<InstructionShape, ElementA, ElementB>();
  } else if constexpr (hute::is_same_v<ElementA, hute::tfloat32_t>) {
    using Tf32Shape = hute::Shape<hute::_16, hute::_16, hute::_8>;
    static_assert(hute::is_same_v<ElementB, hute::tfloat32_t> &&
                      hute::is_same_v<InstructionShape, Tf32Shape>,
                  "gfx938 MLS FP16/BF16 operands require a 16x16x8 TF32 instruction.");
    return hute::GFX938_16x16x8_F32TF32TF32F32_NT_LIT{};
  } else if constexpr (hute::is_same_v<ElementA, hute::half_t>) {
    return mmac_selector_f16<InstructionShape>();
  } else {
    static_assert(hute::is_same_v<ElementA, hute::bfloat16_t>);
    return mmac_selector_bf16<InstructionShape>();
  }
}

template <class MmaOp, class WarpShape_MNK,
          hute::Gfx938MlsInterleave Interleave,
          bool TransA, bool TransB>
HUTE_HOST_DEVICE constexpr auto
mma_permutation_selector()
{
  static_assert(hute::is_static<WarpShape_MNK>::value);
  static_assert(hute::rank(WarpShape_MNK{}) == 3);

  constexpr int kWarpM = hute::size<0>(WarpShape_MNK{});
  constexpr int kWarpN = hute::size<1>(WarpShape_MNK{});
  constexpr int kWarpK = hute::size<2>(WarpShape_MNK{});

  static_assert(kWarpM > 0 && kWarpN > 0 && kWarpK == 1);
  static_assert(kWarpM * kWarpN <= 16);
  static_assert(
      Interleave == hute::Gfx938MlsInterleave::NonInterleave ||
      Interleave == hute::Gfx938MlsInterleave::Interleave2,
      "gfx938 MLS builder supports NonInterleave and Interleave2 only.");
  using MmaAtom = hute::MMA_Atom<MmaOp>;
  using ElementA = typename MmaAtom::ValTypeA;
  if constexpr (Interleave == hute::Gfx938MlsInterleave::Interleave2 ||
                hute::is_same_v<ElementA, hute::tfloat32_t>) {
    return hute::Tile<
        hute::Underscore, hute::Underscore, hute::Underscore>{};
  } else {
    using AtomShape = typename MmaAtom::Shape_MNK;

    constexpr int kAtomM = hute::size<0>(AtomShape{});
    constexpr int kAtomN = hute::size<1>(AtomShape{});
    constexpr int kAtomK = hute::size<2>(AtomShape{});
    constexpr int kElementBits = hute::sizeof_bits<ElementA>::value;

    static_assert(kAtomM == 16 && kAtomN == 16);
    static_assert(
        (kElementBits == 16 && kAtomK == 16) ||
        (kElementBits == 8 && kAtomK == 32));

    // FORMAT packs two spatial atoms per DS transaction. TRANS_FORMAT packs
    // one spatial atom and two K atoms.
    constexpr int kPackM = TransA ? 1 : 2;
    constexpr int kPackN = TransB ? 1 : 2;
    constexpr int kTransactionM = kAtomM * kPackM;
    constexpr int kTransactionN = kAtomN * kPackN;

    using PermutationM = hute::conditional_t<
        (kWarpM == 1 || kPackM == 1),
        hute::Layout<hute::Int<kTransactionM>>,
        hute::Layout<
            hute::Shape<
                hute::Int<kAtomM>,
                hute::Shape<hute::Int<kWarpM>, hute::Int<kPackM>>>,
            hute::Stride<
                hute::_1,
                hute::Stride<
                    hute::Int<kTransactionM>, hute::Int<kAtomM>>>>>;

    using PermutationN = hute::conditional_t<
        (kWarpN == 1 || kPackN == 1),
        hute::Layout<hute::Int<kTransactionN>>,
        hute::Layout<
            hute::Shape<
                hute::Int<kAtomN>,
                hute::Shape<hute::Int<kWarpN>, hute::Int<kPackN>>>,
            hute::Stride<
                hute::_1,
                hute::Stride<
                    hute::Int<kTransactionN>, hute::Int<kAtomN>>>>>;

    constexpr int kS2RK = (TransA || TransB) ? 2 * kAtomK : kAtomK;
    constexpr int kPermutationK = kS2RK < 32 ? 32 : kS2RK;
    return hute::Tile<
        PermutationM,
        PermutationN,
        hute::Layout<hute::Int<kPermutationK>>>{};
  }
}

template <class Element, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
smem_layout_selector_b16()
{
  static_assert(
      Interleave == hute::Gfx938MlsInterleave::NonInterleave ||
      Interleave == hute::Gfx938MlsInterleave::Interleave2,
      "gfx938 B16 builder supports NonInterleave and Interleave2 only.");
  if constexpr (!Trans &&
                Interleave == hute::Gfx938MlsInterleave::Interleave2) {
    return hute::Copy_Atom<
        hute::GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16_ALT, Element>{};
  } else if constexpr (!Trans) {
    return hute::Copy_Atom<
        hute::GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16, Element>{};
  } else if constexpr (
      Interleave == hute::Gfx938MlsInterleave::Interleave2) {
    return hute::Copy_Atom<
        hute::GFX938_DS_READ_MATRIX_TRANS_FORMAT_16x32_B16_ALT2,
        Element>{};
  } else {
    return hute::Copy_Atom<
        hute::GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x16_B16,
        Element>{};
  }
}

template <class Element, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
smem_layout_selector_b8()
{
  static_assert(
      Interleave == hute::Gfx938MlsInterleave::NonInterleave ||
      Interleave == hute::Gfx938MlsInterleave::Interleave2,
      "gfx938 B8 builder supports NonInterleave and Interleave2 only.");
  if constexpr (Interleave == hute::Gfx938MlsInterleave::Interleave2) {
    using Op = hute::conditional_t<
        Trans,
        hute::GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x32_B8_ALT2,
        hute::GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8_ALT2>;
    return hute::Copy_Atom<Op, Element>{};
  } else if constexpr (Trans) {
    return hute::Copy_Atom<
        hute::GFX938_DS_READ_MATRIX_TRANS_FORMAT_64x16_B8, Element>{};
  } else {
    return hute::Copy_Atom<
        hute::GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8, Element>{};
  }
}

template <class Element, bool MatrixRead, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
tiled_smem_selector() {
  if constexpr (!MatrixRead) {
    return hute::Copy_Atom<hute::UniversalCopy<Element>, Element>{};
  } else if constexpr (hute::sizeof_bits_v<Element> == 16) {
    return smem_layout_selector_b16<
        Element, Trans, Interleave>();
  } else {
    static_assert(hute::sizeof_bits_v<Element> == 8);
    return smem_layout_selector_b8<Element, Trans, Interleave>();
  }
}

template <hute::MlsB16Shape MlsShape, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
matrix_load_op_selector_b16()
{
  static_assert(
      Interleave == hute::Gfx938MlsInterleave::NonInterleave ||
      Interleave == hute::Gfx938MlsInterleave::Interleave2,
      "gfx938 B16 builder supports NonInterleave and Interleave2 only.");
  if constexpr (MlsShape == hute::MlsB16Shape::Shape64x16) {
    return hute::GFX938_MATRIX_LOAD_64x16_B16<
        Trans ? 1 : 0, Interleave>{};
  } else if constexpr (MlsShape == hute::MlsB16Shape::Shape32x32) {
    return hute::GFX938_MATRIX_LOAD_32x32_B16<
        Trans ? 1 : 0, Interleave>{};
  } else {
    return hute::GFX938_MATRIX_LOAD_32x16_B16<
        Trans ? 1 : 0, Interleave>{};
  }
}

template <int TileMN, int TileK, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
matrix_load_op_selector_b16()
{
  // A wide, transposed Interleave2 transaction leaves room for the adjacent
  // spatial panel. Tiling a second transaction along K fills that same gap,
  // so use square transactions when K spans more than one wide transaction.
  constexpr bool kWidePreservesReadPanels =
      !Trans || Interleave != hute::Gfx938MlsInterleave::Interleave2 || TileK == 64;
  constexpr bool kWideDividesOperand =
      kWidePreservesReadPanels && TileMN % (Trans ? 16 : 64) == 0 &&
      TileK % (Trans ? 64 : 16) == 0;
  constexpr bool kSquareDividesOperand =
      TileMN % 32 == 0 && TileK % 32 == 0;
  if constexpr (kWideDividesOperand && TileK % 64 == 0) {
    return matrix_load_op_selector_b16<
        hute::MlsB16Shape::Shape64x16, Trans, Interleave>();
  } else if constexpr (kSquareDividesOperand) {
    return matrix_load_op_selector_b16<
        hute::MlsB16Shape::Shape32x32, Trans, Interleave>();
  } else if constexpr (kWideDividesOperand) {
    return matrix_load_op_selector_b16<
        hute::MlsB16Shape::Shape64x16, Trans, Interleave>();
  } else {
    return matrix_load_op_selector_b16<
        hute::MlsB16Shape::Shape32x16, Trans, Interleave>();
  }
}

template <hute::MlsB8Shape MlsShape, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
matrix_load_op_selector_b8()
{
  static_assert(
      !Trans || Interleave != hute::Gfx938MlsInterleave::Interleave4,
      "GFX938 matrix_load B8 T=1 does not support Interleave4.");
  if constexpr (MlsShape == hute::MlsB8Shape::Shape128x16) {
    return hute::GFX938_MATRIX_LOAD_128x16_B8<
        Trans ? 1 : 0, Interleave>{};
  } else if constexpr (MlsShape == hute::MlsB8Shape::Shape64x32) {
    return hute::GFX938_MATRIX_LOAD_64x32_B8<
        Trans ? 1 : 0, Interleave>{};
  } else {
    return hute::GFX938_MATRIX_LOAD_64x16_B8<
        Trans ? 1 : 0, Interleave>{};
  }
}

template <int TileMN, int TileK, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
matrix_load_op_selector_b8()
{
  static_assert(
      Interleave == hute::Gfx938MlsInterleave::NonInterleave ||
      Interleave == hute::Gfx938MlsInterleave::Interleave2,
      "gfx938 B8 builder supports NonInterleave and Interleave2 only.");
  // As with B16, a transposed wide Interleave2 transaction shares its LDS
  // address range with the adjacent spatial panel, not the next K panel.
  constexpr bool kWidePreservesReadPanels =
      !Trans || Interleave != hute::Gfx938MlsInterleave::Interleave2 || TileK == 128;
  constexpr bool k128x16DividesOperand =
      kWidePreservesReadPanels && TileMN % (Trans ? 16 : 128) == 0 &&
      TileK % (Trans ? 128 : 16) == 0;
  constexpr bool k64x32DividesOperand =
      TileMN % (Trans ? 32 : 64) == 0 &&
      TileK % (Trans ? 64 : 32) == 0;
  constexpr bool k64x16DividesOperand =
      TileMN % (Trans ? 16 : 64) == 0 &&
      TileK % (Trans ? 64 : 16) == 0;
  if constexpr (k128x16DividesOperand && TileK % 128 == 0) {
    return matrix_load_op_selector_b8<
        hute::MlsB8Shape::Shape128x16, Trans, Interleave>();
  } else if constexpr (k64x32DividesOperand) {
    return matrix_load_op_selector_b8<
        hute::MlsB8Shape::Shape64x32, Trans, Interleave>();
  } else if constexpr (k128x16DividesOperand) {
    return matrix_load_op_selector_b8<
        hute::MlsB8Shape::Shape128x16, Trans, Interleave>();
  } else {
    static_assert(k64x16DividesOperand,
                  "No gfx938 B8 matrix_load shape evenly divides the operand tile.");
    return matrix_load_op_selector_b8<
        hute::MlsB8Shape::Shape64x16, Trans, Interleave>();
  }
}

template <class Element, int TileMN, int TileK, bool Trans,
          hute::Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
tiled_gmem_selector() {
  if constexpr (hute::sizeof_bits<Element>::value == 16) {
    return matrix_load_op_selector_b16<
        TileMN, TileK, Trans, Interleave>();
  } else {
    static_assert(hute::sizeof_bits<Element>::value == 8);
    return matrix_load_op_selector_b8<
        TileMN, TileK, Trans, Interleave>();
  }
}

} // namespace detail

template <
  class ElementA_,
  class GmemLayoutA,
  int AlignmentA,
  class ElementB_,
  class GmemLayoutB,
  int AlignmentB,
  class ElementAccumulator,
  class TileShape_MNK,
  class WarpShape_MNK,
  class InstructionShape_MNK,
  class ClusterShape_MNK,
  class StageCountType,
  class KernelScheduleType
>
struct CollectiveBuilder<
    arch::Gfx938,
    arch::OpClassTensorOp,
    ElementA_,
    GmemLayoutA,
    AlignmentA,
    ElementB_,
    GmemLayoutB,
    AlignmentB,
    ElementAccumulator,
    TileShape_MNK,
    WarpShape_MNK,
    InstructionShape_MNK,
    ClusterShape_MNK,
    StageCountType,
    KernelScheduleType,
    hute::enable_if_t<
        hute::is_base_of_v<KernelGfx938MlsMultistageBase, KernelScheduleType> ||
        hute::is_same_v<KernelScheduleType, KernelPtrArraySpecialized>>>
{
  static_assert(is_static<TileShape_MNK>::value && rank(TileShape_MNK{}) == 3);
  static_assert(is_static<InstructionShape_MNK>::value &&
                rank(InstructionShape_MNK{}) == 3);
  static_assert(is_static<ClusterShape_MNK>::value &&
                rank(ClusterShape_MNK{}) == 3 && size(ClusterShape_MNK{}) == 1,
                "gfx938 MLS requires a 1x1x1 cluster.");
  static_assert(AlignmentA > 0 && AlignmentB > 0);

  using OperandTupleA = conditional_t<is_tuple<ElementA_>::value, ElementA_,
                                      tuple<ElementA_>>;
  using OperandTupleB = conditional_t<is_tuple<ElementB_>::value, ElementB_,
                                      tuple<ElementB_>>;
  static_assert(tuple_size_v<OperandTupleA> >= 1 && tuple_size_v<OperandTupleA> <= 3 &&
                tuple_size_v<OperandTupleB> >= 1 && tuple_size_v<OperandTupleB> <= 3,
                "An operand tuple holds the raw type and optional scale and zero.");
  static_assert(!(is_tuple<ElementA_>::value && is_tuple<ElementB_>::value),
                "At most one GEMM operand can be an element tuple.");
  using ElementA = detail::deduce_mixed_width_dtype_t<0, ElementA_>;
  using ElementB = detail::deduce_mixed_width_dtype_t<0, ElementB_>;
  using ScaleA = detail::deduce_mixed_width_dtype_t<1, ElementA_>;
  using ScaleB = detail::deduce_mixed_width_dtype_t<1, ElementB_>;
  using ZeroA = detail::deduce_mixed_width_dtype_t<2, ElementA_>;
  using ZeroB = detail::deduce_mixed_width_dtype_t<2, ElementB_>;
  static_assert(is_void_v<ZeroA> || is_same_v<ZeroA, ScaleA>,
                "An additive zero requires a scale of the same type.");
  static_assert(is_void_v<ZeroB> || is_same_v<ZeroB, ScaleB>,
                "An additive zero requires a scale of the same type.");

  static constexpr bool HasScale = !is_void_v<ScaleA> || !is_void_v<ScaleB>;
  static constexpr bool NativeInteger = !HasScale && is_same_v<ElementA, ElementB> &&
      detail::is_mixed_input_integer_v<ElementA> && is_same_v<ElementAccumulator, int32_t>;
  static constexpr bool NativeFp8 = !HasScale &&
      detail::is_mixed_input_fp8_v<ElementA> && detail::is_mixed_input_fp8_v<ElementB>;
  static_assert(NativeInteger || is_same_v<ElementAccumulator, float>,
                "INT32 accumulation requires matching raw int8 or uint8 "
                "operands without scale. Floating MMA requires FP32 accumulation.");

  static constexpr bool HasBf16 =
      is_same_v<ElementA, bfloat16_t> || is_same_v<ElementB, bfloat16_t>;
  static constexpr bool UseTf32 =
      HasBf16 && (is_same_v<ElementA, half_t> || is_same_v<ElementB, half_t>);
  static_assert(detail::is_gfx938_mls_element_v<ElementA> &&
                detail::is_gfx938_mls_element_v<ElementB>,
                "gfx938 MLS requires b8/b16 raw operand types.");
  using ElementMma = conditional_t<NativeInteger, ElementA,
      conditional_t<UseTf32, tfloat32_t, conditional_t<HasBf16, bfloat16_t, half_t>>>;
  using ElementAMma = conditional_t<NativeFp8, ElementA, ElementMma>;
  using ElementBMma = conditional_t<NativeFp8, ElementB, ElementMma>;
  static constexpr bool IsMixedInput = HasScale ||
      !is_same_v<ElementA, ElementAMma> || !is_same_v<ElementB, ElementBMma>;

  using StrideA = TagToStrideA_t<GmemLayoutA>;
  using StrideB = TagToStrideB_t<GmemLayoutB>;
  using UnderlyingStrideA = remove_pointer_t<StrideA>;
  using UnderlyingStrideB = remove_pointer_t<StrideB>;
  static constexpr bool IsArrayOfPointersGemm = hute::is_same_v<KernelScheduleType, KernelPtrArraySpecialized>;

  static constexpr bool kPredicated =
      !is_same_v<KernelScheduleType, KernelGfx938MlsMultistageUnpredicated>;
  using Schedule = conditional_t<
      IsArrayOfPointersGemm, KernelGfx938MlsPtrArray,
      conditional_t<
          kPredicated, 
              KernelGfx938MlsMultistage,
              KernelGfx938MlsMultistageUnpredicated>>;

  static constexpr int kTileM = size<0>(TileShape_MNK{});
  static constexpr int kTileN = size<1>(TileShape_MNK{});
  static constexpr int kTileK = size<2>(TileShape_MNK{});
  static constexpr bool kTransA = gemm::detail::is_k_major<UnderlyingStrideA>();
  static constexpr bool kTransB = gemm::detail::is_k_major<UnderlyingStrideB>();
  static constexpr auto kMlsInterleave = size<0>(InstructionShape_MNK{}) == 32
      ? Gfx938MlsInterleave::Interleave2 : Gfx938MlsInterleave::NonInterleave;
  static constexpr bool kMatrixReadA = sizeof_bits_v<ElementA> == sizeof_bits_v<ElementAMma>;
  static constexpr bool kMatrixReadB = sizeof_bits_v<ElementB> == sizeof_bits_v<ElementBMma>;
  // Per-element LDS views use non-interleaved transactions.
  static constexpr auto kInterleaveA =
      kMatrixReadA ? kMlsInterleave : Gfx938MlsInterleave::NonInterleave;
  static constexpr auto kInterleaveB =
      kMatrixReadB ? kMlsInterleave : Gfx938MlsInterleave::NonInterleave;

  using MlsCopyOpA = decltype(detail::tiled_gmem_selector<
      ElementA, kTileM, kTileK, kTransA, kInterleaveA>());
  using MlsCopyOpB = decltype(detail::tiled_gmem_selector<
      ElementB, kTileN, kTileK, kTransB, kInterleaveB>());
  static_assert(AlignmentA * sizeof(ElementA) % MlsCopyOpA::kGmemAlignmentBytes == 0 &&
                AlignmentB * sizeof(ElementB) % MlsCopyOpB::kGmemAlignmentBytes == 0,
                "AlignmentA/B must satisfy the selected matrix_load CopyOps.");

  using SmemLayoutAtomA = decltype(make_gfx938_mls_smem_layout_atom(MlsCopyOpA{}));
  using SmemLayoutAtomB = decltype(make_gfx938_mls_smem_layout_atom(MlsCopyOpB{}));
  using SmemCopyAtomA = decltype(detail::tiled_smem_selector<
      ElementA, kMatrixReadA, kTransA, kInterleaveA>());
  using SmemCopyAtomB = decltype(detail::tiled_smem_selector<
      ElementB, kMatrixReadB, kTransB, kInterleaveB>());

  using MmaOp = decltype(detail::mmac_selector<
      InstructionShape_MNK, ElementAMma, ElementBMma>());
  using AtomLayoutMNK = Layout<WarpShape_MNK>;
  using MmaPermutation = decltype(detail::mma_permutation_selector<
      MmaOp, WarpShape_MNK, kMlsInterleave, kTransA, kTransB>());
  using TiledMma = TiledMMA<MMA_Atom<MmaOp>, AtomLayoutMNK, MmaPermutation>;
  static_assert(is_same_v<typename TiledMma::ValTypeA, ElementAMma> &&
                is_same_v<typename TiledMma::ValTypeB, ElementBMma> &&
                is_same_v<typename TiledMma::ValTypeC, ElementAccumulator> &&
                is_same_v<typename TiledMma::AtomShape_MNK, InstructionShape_MNK>);

  static constexpr int kStages = detail::Gfx938MlsStageCount<
      StageCountType, TileShape_MNK, ElementA, ElementB,
      SmemLayoutAtomA, SmemLayoutAtomB>::value;
  static_assert(kStages >= 2, "gfx938 MLS requires at least two pipeline stages.");

  using DispatchPolicy = conditional_t<
      IsMixedInput,
      MainloopGfx938MlsMixedInput<kStages, Schedule>,
      conditional_t<
        kPredicated, MainloopGfx938Mls<kStages, Schedule>,
            MainloopGfx938MlsUnpredicated<kStages, Schedule>>>;
  using CollectiveOp = CollectiveMma<
      DispatchPolicy,
      TileShape_MNK,
      conditional_t<IsMixedInput, ElementA_, ElementA>,
      StrideA,
      conditional_t<IsMixedInput, ElementB_, ElementB>,
      StrideB,
      TiledMma,
      MlsCopyOpA,
      SmemLayoutAtomA,
      SmemCopyAtomA,
      hute::identity,
      MlsCopyOpB,
      SmemLayoutAtomB,
      SmemCopyAtomB,
      hute::identity>;
};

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
  class StageCountType
>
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
    StageCountType,
    KernelScheduleAuto>
{
  using CollectiveOp = typename CollectiveBuilder<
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
      StageCountType,
      KernelGfx938MlsMultistage>::CollectiveOp;
};

} // namespace hytlass::gemm::collective
