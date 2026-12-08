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

#include "../../layout/moe_weight.hpp"
#include "../mainloop/gfx938_mma_register_ab_k64.hpp"
#include "../mainloop/mma_buffer_lds_a_register_bn.hpp"
#include "../mainloop/mma_direct_lds_a.hpp"
#include "../mainloop/mma_direct_lds_a_cooperative.hpp"
#include "../mainloop/mma_direct_lds_a_cooperative_dual_m.hpp"
#include "../mainloop/mma_mls_a.hpp"
#include "../mainloop/mma_mls_a_m16_pingpong.hpp"
#include "../mainloop/mma_warp_specialized.hpp"
#include "gfx9_moe_common.inl"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hytlass/detail/layout.hpp"
#include "hytlass/gemm/collective/collective_builder.hpp"

namespace hytlass::example::moe::collective::detail {

template <class TileShape, class WarpShape>
struct Gfx938MlsMmaPermutation {
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr int WM = hute::size<0>(WarpShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  using M = hute::conditional_t<
      WM == 1, hute::Layout<hute::Int<BM>>,
      hute::Layout<
          hute::Shape<hute::_16, hute::Int<WM>, hute::Int<BM / (16 * WM)>>,
          hute::Stride<hute::_1, hute::Int<BM / WM>, hute::_16>>>;
  using N = hute::Layout<
      hute::Shape<hute::_16, hute::Int<WN>, hute::Int<BN / (16 * WN)>>,
      hute::Stride<hute::_1, hute::Int<BN / WN>, hute::_16>>;
  using K = hute::Layout<
      hute::Shape<hute::_8, hute::_4, hute::_2, hute::Int<BK / 64>>,
      hute::Stride<hute::_1, hute::_16, hute::_8, hute::_64>>;
  using type = hute::Tile<M, N, K>;
};

template <class TileShape, class WarpShape>
struct PackedK64N32MmaPermutation {
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  // The two N16 instructions consume the even and odd PackedK64N32 planes.
  // LIT=0 maps accumulator n=g+4*v to logical n=8*g+2*v+plane.
  using N = hute::Layout<hute::Shape<hute::_4, hute::_4, hute::Int<WN>,
                                     hute::_2, hute::Int<BN / (32 * WN)>>,
                         hute::Stride<hute::_8, hute::_2, hute::_32, hute::_1,
                                      hute::Int<32 * WN>>>;
  using K = hute::Layout<hute::Shape<hute::_8, hute::_4, hute::_2>,
                         hute::Stride<hute::_1, hute::_16, hute::_8>>;
  using type = hute::Tile<hute::Layout<hute::Int<BM>>, N, K>;
};

template <class Element, int Alignment, int MinElements = 1>
struct BufferTransaction {
  static constexpr int Bytes = byte_transaction_width<Element, Alignment, MinElements>();
  using Operation = hute::conditional_t<
      Bytes == 16, hute::BUFFER_LOAD<hute::uint128_t, hute::uint32x4_t>,
      hute::conditional_t<
          Bytes == 8, hute::BUFFER_LOAD<uint64_t>,
          hute::conditional_t<
              Bytes == 4, hute::BUFFER_LOAD<uint32_t>,
              hute::conditional_t<Bytes == 2, hute::BUFFER_LOAD<uint16_t>,
                                  hute::BUFFER_LOAD<uint8_t>>>>>;
  using Atom = hute::Copy_Atom<Operation, Element>;
};

using RowLdsTransaction = hute::GFX936_MUBUF_TO_LDS_SEQUENCE<16, 1>;

template <class ElementA, int BM, int StageK, int RowLoaders>
constexpr bool row_lds_sequence_fits() {
  constexpr int SlabBytes = RowLoaders * RowLdsTransaction::kLdsTransactionStrideBytes;
  constexpr int StageBytes = BM * StageK * sizeof(ElementA);
  constexpr int Transactions = StageBytes / SlabBytes;
  return StageK == 128 && sizeof(ElementA) == 1 && StageBytes % SlabBytes == 0 &&
         hute::has_single_bit(unsigned(Transactions)) && Transactions <= 8;
}

template <class ElementA, int BM, int StageK, int RowLoaders>
struct CooperativeRowDirectToLds {
  static constexpr int TransactionBytes = RowLdsTransaction::kTransactionBytes;
  static constexpr int TransactionStride = RowLdsTransaction::kLdsTransactionStrideBytes;
  static constexpr int RowTransactions = BM * StageK / (TransactionStride * RowLoaders);
  static_assert(row_lds_sequence_fits<ElementA, BM, StageK, RowLoaders>(),
                "Row DirectToLds requires a supported sequence of whole loader slabs.");

  // Each warp's DirectToLds copy writes eight K128 rows (16 bytes per lane).
  // The lane permutation supplies the chunk swizzle for the destination row.
  using SmemLayoutAtomA = decltype(hute::tile_to_shape(
      hute::composition(
          hute::Swizzle<3, 4, 3>{},
          hute::Layout<hute::Shape<hute::_8, hute::Int<StageK>>,
                       hute::Stride<hute::Int<StageK>, hute::_1>>{}),
      hute::Shape<hute::Int<BM>, hute::Int<StageK>>{}));
  using GmemCopyAtomA = hute::Copy_Atom<
      hute::Copy_Traits<hute::GFX936_MUBUF_TO_LDS_SEQUENCE<TransactionBytes, RowTransactions>,
                        decltype(hute::composition(hute::Swizzle<3, 0, 3>{},
                                                   hute::Layout<hute::_64>{}))>,
      ElementA>;
  using AtomAddress = typename GmemCopyAtomA::ValLayoutDst;
  using LoaderAddress =
      hute::Layout<hute::Int<RowLoaders>, hute::Int<RowTransactions * TransactionStride>>;
  using AddressTV = decltype(hute::make_layout(
      hute::make_layout(hute::layout<0>(AtomAddress{}), LoaderAddress{}),
      hute::layout<1>(AtomAddress{})));
  using GmemTiledCopyA = decltype(hute::make_cotiled_copy(
      GmemCopyAtomA{}, AddressTV{}, SmemLayoutAtomA{}.layout_b()));

  template <int Loader, int Transaction>
  static constexpr bool check_row_slots() {
    using ThrID = typename GmemTiledCopyA::AtomThrID;
    constexpr auto physical = GmemTiledCopyA::tidfrg_D(SmemLayoutAtomA{});
    constexpr auto source = GmemTiledCopyA::tidfrg_S(hute::make_layout(
        hute::Shape<hute::Int<BM>, hute::Int<StageK>>{}, hute::LayoutRight{}));
    auto at = [](auto const& mapping, int thread, int value) {
      if constexpr (decltype(hute::rank(mapping))::value == 2)
        return int(mapping(thread, value));
      else
        return int(mapping(thread, value, 0));
    };
    static_assert(hute::size<0>(physical) == 64 * RowLoaders &&
                  hute::size<1>(physical) == TransactionBytes * RowTransactions);
    for (int lane = 0; lane < 64; ++lane) {
      int const thread = 64 * Loader + int(ThrID{}(lane));
      int const first = at(source, thread, 0);
      if (first / StageK / (BM / RowLoaders) != Loader ||
          first % TransactionBytes != 0) return false;
      int const value = Transaction * TransactionBytes;
      int const src = first + Transaction * TransactionStride;
      int const dst = (Loader * RowTransactions + Transaction) * TransactionStride +
                      lane * RowLdsTransaction::kLdsLaneStrideBytes;
      if (at(source, thread, value) != src ||
          at(source, thread, value + TransactionBytes - 1) != src + TransactionBytes - 1 ||
          at(physical, thread, value) != dst ||
          at(physical, thread, value + TransactionBytes - 1) != dst + TransactionBytes - 1)
        return false;
    }
    return true;
  }

  template <int Slot>
  static constexpr bool ValidRowSlots = check_row_slots<Slot / RowTransactions,
                                                        Slot % RowTransactions>();

  template <int... Slots>
  static constexpr bool row_copy_writes_lane_slots(hute::seq<Slots...>) {
    return (ValidRowSlots<Slots> && ...);
  }
  static_assert(row_copy_writes_lane_slots(hute::make_seq<RowLoaders * RowTransactions>{}),
                "Row copy must write each physical lane's DirectToLds slot.");
};

template <class ElementA, int BM, int StageK>
constexpr auto make_cooperative_a_copy() {
  if constexpr (row_lds_sequence_fits<ElementA, BM, StageK, 4>()) {
    using RowCopy = CooperativeRowDirectToLds<ElementA, BM, StageK, 4>;
    return hute::make_tuple(typename RowCopy::GmemTiledCopyA{},
                            typename RowCopy::SmemLayoutAtomA{});
  } else {
    constexpr int PanelsPerLoader = (BM / 16 + 1) / 2;
    constexpr int ASequence = BM % 32 != 0               ? 1
                              : PanelsPerLoader % 8 == 0 ? 8
                              : PanelsPerLoader % 4 == 0 ? 4
                              : PanelsPerLoader % 2 == 0 ? 2
                                                         : 1;
    using Atom =
        hute::Copy_Atom<hute::GFX936_MUBUF_TO_LDS_SEQUENCE<16, ASequence>,
                        ElementA>;
    using Layout = hute::Layout<
        hute::Shape<hute::Shape<hute::_16, hute::Int<BM / 16>>,
                    hute::Shape<hute::_16, hute::_4, hute::_2>>,
        hute::Stride<hute::Stride<hute::_16, hute::_1024>,
                     hute::Stride<hute::_1, hute::_256, hute::Int<BM * 64>>>>;
    return hute::make_tuple(
        hute::make_cotiled_copy(Atom{}, typename Atom::ValLayoutDst{}, Layout{}),
        Layout{});
  }
}

}  // namespace hytlass::example::moe::collective::detail

namespace hytlass::gemm::collective {
namespace moe_builder = hytlass::example::moe::collective;

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          class LayoutB, int AlignmentB, class ElementAccumulator,
          class TileShape, class WarpShape, class InstructionShape,
          class ClusterShape, class Stages, class Schedule>
struct CollectiveBuilder<
    arch::Gfx938, arch::OpClassTensorOp, ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB, ElementAccumulator, TileShape, WarpShape,
    InstructionShape, ClusterShape, Stages, Schedule,
    hute::enable_if_t<
        hute::is_same_v<Schedule, moe_builder::KernelMlsA> ||
        hute::is_same_v<Schedule, moe_builder::KernelMlsAM16PingPong>>> {
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                ElementA, LayoutA, AlignmentA, ElementB, AlignmentB,
                ElementAccumulator, TileShape, WarpShape, InstructionShape,
                ClusterShape, Stages>());
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr bool IsInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using StrideA = hytlass::detail::TagToStrideA_t<LayoutA>;
  static_assert(
      moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 16>());
  static constexpr bool IsM16 =
      hute::is_same_v<Schedule, moe_builder::KernelMlsAM16PingPong>;
  static_assert(!IsInt8 || IsM16,
                "Signed INT8 MLS uses the M16 ping-pong schedule.");
  using MmaTile = hute::conditional_t<
      IsM16, hute::Shape<hute::Int<BM>, hute::Int<BN>, hute::_64>, TileShape>;
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N16,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N16>>::type;
  using Operation =
      hute::conditional_t<IsInt8, hute::GFX938_16x16x32_I32I8I8I32_NT_LIT,
                          hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT>;
  using Permutation =
      typename moe_builder::detail::Gfx938MlsMmaPermutation<
          MmaTile, WarpShape>::type;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<Operation>{}, hute::Layout<WarpShape>{}, Permutation{}));
  using MlsOp = hute::conditional_t<!IsM16 && BK % 128 == 0,
                                    hute::GFX938_MATRIX_LOAD_128x16_B8<1>,
                                    hute::GFX938_MATRIX_LOAD_64x16_B8<1>>;
  static_assert((AlignmentA * sizeof(ElementA)) % MlsOp::kGmemAlignmentBytes == 0,
                "MLS AlignmentA must cover the matrix load's global alignment.");
  using GmemTiledCopyA = MlsOp;
  static_assert(BM % MlsOp::kLogicalMN == 0 && BK % MlsOp::kLogicalK == 0,
                "The selected MLS operation must evenly divide the A tile.");
  using SmemLayoutAtomA = decltype(hute::make_gfx938_mls_smem_layout_atom(
      GmemTiledCopyA{}));
  using SmemCopyAtomA =
      hute::Copy_Atom<hute::UniversalCopy<hute::uint128_t>, ElementA>;
  using BTransaction =
      moe_builder::detail::BufferTransaction<ElementB, AlignmentB>;
  using BOperation = hute::conditional_t<
      IsM16 && BTransaction::Bytes == 16,
      hute::MUBUF_LOAD_SEQUENCE<
          BTransaction::Bytes,
          hute::MubufOperandPattern<hute::seq<0>, hute::seq<0>>>,
      typename BTransaction::Operation>;
  using BAtom = hute::Copy_Atom<BOperation, ElementB>;
  using GmemTiledCopyB =
      decltype(hute::make_tiled_copy_B_atom(BAtom{}, TiledMma{}));
  using MainloopSchedule = hute::conditional_t<
      IsM16, moe_builder::KernelMlsAM16PingPong, moe_builder::KernelMlsA>;
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, arch::Gfx938, ClusterShape,
                                    MainloopSchedule>;
  using CollectiveOp =
      CollectiveMma<DispatchPolicy, TileShape, ElementA, StrideA, ElementB,
                    StrideB, TiledMma, GmemTiledCopyA, SmemLayoutAtomA,
                    SmemCopyAtomA, hute::identity, GmemTiledCopyB, void, void,
                    hute::identity>;
};

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          class LayoutB, int AlignmentB, class ElementAccumulator,
          class TileShape, class WarpShape, class InstructionShape,
          class ClusterShape, class Stages>
struct CollectiveBuilder<arch::Gfx938, arch::OpClassTensorOp, ElementA, LayoutA,
                         AlignmentA, ElementB, LayoutB, AlignmentB,
                         ElementAccumulator, TileShape, WarpShape,
                         InstructionShape, ClusterShape, Stages,
                         moe_builder::KernelRegisterABK64, void> {
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                ElementA, LayoutA, AlignmentA, ElementB, AlignmentB,
                ElementAccumulator, TileShape, WarpShape, InstructionShape,
                ClusterShape, Stages>());
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr int WM = hute::size<0>(WarpShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  static constexpr bool IsInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using StrideA = hytlass::detail::TagToStrideA_t<LayoutA>;
  static_assert(
      moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 16>());
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N16,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N16>>::type;
  using Operation =
      hute::conditional_t<IsInt8, hute::GFX938_16x16x32_I32I8I8I32_NT_LIT,
                          hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT>;
  using Permutation =
      typename moe_builder::detail::RegisterK64MmaPermutation<TileShape>::type;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<Operation>{}, hute::Layout<WarpShape>{}, Permutation{}));
  struct GmemTiledCopyA {
    using RawCopy = decltype(moe_builder::detail::make_register_k64_raw_copy(
        typename moe_builder::detail::BufferTransaction<ElementA,
                                                        AlignmentA>::Atom{}));
    using ShuffleCopy = moe_builder::detail::RegisterK64ShuffleA;
  };
  using SmemLayoutAtomA = void;
  using SmemCopyAtomA = void;
  using BAtom =
      typename moe_builder::detail::BufferTransaction<ElementB,
                                                      AlignmentB>::Atom;
  using GmemTiledCopyB =
      decltype(hute::make_tiled_copy_B_atom(BAtom{}, TiledMma{}));
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, arch::Gfx938, ClusterShape,
                                    moe_builder::KernelRegisterABK64>;
  using CollectiveOp =
      CollectiveMma<DispatchPolicy, TileShape, ElementA, StrideA, ElementB,
                    StrideB, TiledMma, GmemTiledCopyA, SmemLayoutAtomA,
                    SmemCopyAtomA, hute::identity, GmemTiledCopyB, void, void,
                    hute::identity>;
};

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          class LayoutB, int AlignmentB, class ElementAccumulator,
          class TileShape, class WarpShape, class InstructionShape,
          class ClusterShape, class Stages>
struct CollectiveBuilder<arch::Gfx938, arch::OpClassTensorOp, ElementA, LayoutA,
                         AlignmentA, ElementB, LayoutB, AlignmentB,
                         ElementAccumulator, TileShape, WarpShape,
                         InstructionShape, ClusterShape, Stages,
                         moe_builder::KernelBufferLdsARegisterBN, void> {
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                ElementA, LayoutA, AlignmentA, ElementB, AlignmentB,
                ElementAccumulator, TileShape, WarpShape, InstructionShape,
                ClusterShape, Stages>());
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr int WM = hute::size<0>(WarpShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  static constexpr bool IsInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using StrideA = hytlass::detail::TagToStrideA_t<LayoutA>;
  static_assert(!IsInt8, "This gfx938 schedule has no signed INT8 binding.");
  static_assert(moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 32>());
  static_assert(BN % (64 * WN) == 0,
                "Each of the two N chunks must tile whole N32 warp pairs.");
  static_assert((BM / 16) % (WM * WN) == 0,
                "Partial waits require the same number of A panels per loader warp.");
  static_assert((AlignmentA * sizeof(ElementA)) % 16 == 0,
                "A uses the existing 16-byte DirectToLds transaction.");
  static_assert(2 * int64_t(BM) * 64 <= 65536,
                "The two K64 A stages must fit LDS.");
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N16,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N16>>::type;

  // One N32 pair per warp in each N128 chunk. Within a pair the two
  // instruction fragments hold even and odd columns in the same lanes.
  using N = hute::Layout<hute::Shape<hute::_16, hute::Int<WN>, hute::_2>,
                         hute::Stride<hute::_2, hute::_32, hute::_1>>;
  using K = hute::Layout<hute::Shape<hute::_8, hute::_4, hute::_2>,
                         hute::Stride<hute::_1, hute::_16, hute::_8>>;
  // Transpose the two M4 modes within each M16 panel so LIT=1 accumulator
  // rows match the output store lanes.
  using M = hute::Layout<hute::Shape<hute::_4, hute::_4, hute::Int<BM / 16>>,
                         hute::Stride<hute::_4, hute::_1, hute::_16>>;
  using Permutation = hute::Tile<M, N, K>;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_TRANSPOSED_LIT>{},
      hute::Layout<WarpShape>{}, Permutation{}));

  // The direct-to-LDS instruction writes lane*16 bytes within a warp's
  // M16 panel. Lane m+16*g owns (m,16*g + [0,16)) in that panel.
  using GmemCopyAtomA = hute::Copy_Atom<
      hute::Copy_Traits<hute::GFX936_GLOBAL_DIRECT_TO_LDS<hute::uint128_t>,
                        hute::MubufBoundSource>,
      ElementA>;
  using GmemTiledCopyA = decltype(hute::make_tiled_copy(
      GmemCopyAtomA{}, hute::Layout<hute::Shape<hute::_16, hute::_4>>{},
      hute::Layout<hute::Shape<hute::_1, hute::_16>>{}));
  using SmemLayoutAtomA =
      hute::Layout<hute::Shape<hute::Shape<hute::_16, hute::Int<BM / 16>>,
                               hute::Shape<hute::_16, hute::_4>>,
                   hute::Stride<hute::Stride<hute::_16, hute::_1024>,
                                hute::Stride<hute::_1, hute::_256>>>;
  using SmemCopyAtomA =
      hute::Copy_Atom<hute::UniversalCopy<hute::uint128_t>, ElementA>;
  // A B slot can cross a K-loop edge in flight. The backend
  // must track that load when assigning registers and inserting edge moves.
  using BAtom = hute::Copy_Atom<
      hute::MUBUF_LOAD_SEQUENCE<
          moe_builder::detail::byte_transaction_width<ElementB, AlignmentB>(),
          hute::MubufOperandPattern<hute::seq<0>, hute::seq<0>>>,
      ElementB>;
  using GmemTiledCopyB =
      decltype(hute::make_tiled_copy_B_atom(BAtom{}, TiledMma{}));
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, arch::Gfx938, ClusterShape,
                                    moe_builder::KernelBufferLdsARegisterBN>;
  using CollectiveOp =
      CollectiveMma<DispatchPolicy, TileShape, ElementA, StrideA, ElementB,
                    StrideB, TiledMma, GmemTiledCopyA, SmemLayoutAtomA,
                    SmemCopyAtomA, hute::identity, GmemTiledCopyB, void, void,
                    hute::identity>;
};

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          class LayoutB, int AlignmentB, class ElementAccumulator,
          class TileShape, class WarpShape, class InstructionShape,
          class ClusterShape, class Stages>
struct CollectiveBuilder<arch::Gfx938, arch::OpClassTensorOp, ElementA, LayoutA,
                         AlignmentA, ElementB, LayoutB, AlignmentB,
                         ElementAccumulator, TileShape, WarpShape,
                         InstructionShape, ClusterShape, Stages,
                         moe_builder::KernelDirectLdsA, void> {
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                ElementA, LayoutA, AlignmentA, ElementB, AlignmentB,
                ElementAccumulator, TileShape, WarpShape, InstructionShape,
                ClusterShape, Stages>());
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr int WM = hute::size<0>(WarpShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  static constexpr bool IsInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using StrideA = hytlass::detail::TagToStrideA_t<LayoutA>;
  static_assert(
      moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 32>());
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N32,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N32>>::type;
  using Operation =
      hute::conditional_t<IsInt8, hute::GFX938_16x16x32_I32I8I8I32_NT_LIT0,
                          hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT0>;
  using Permutation =
      typename moe_builder::detail::PackedK64N32MmaPermutation<TileShape,
                                                         WarpShape>::type;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<Operation>{}, hute::Layout<WarpShape>{}, Permutation{}));
  using SmemCopyAtomA =
      hute::Copy_Atom<hute::UniversalCopy<hute::uint128_t>, ElementA>;
  using BAtom =
      typename moe_builder::detail::BufferTransaction<ElementB,
                                                      AlignmentB>::Atom;
  using GmemTiledCopyB =
      decltype(hute::make_tiled_copy_B_atom(BAtom{}, TiledMma{}));
  static_assert((AlignmentA * sizeof(ElementA)) % 16 == 0,
                "DirectToLds A requires whole 16-byte transactions.");
  static_assert(2 * int64_t(BM) * BK <= 65536,
                "P64 A stages exceed 64 KiB LDS.");
  using GmemCopyAtomA = hute::Copy_Atom<
      hute::Copy_Traits<hute::GFX936_GLOBAL_DIRECT_TO_LDS<hute::uint128_t>,
                        hute::MubufBoundSource>,
      ElementA>;
  // A stage is M16 x K64 DirectToLds units, with consecutive K64 units in each
  // M16.
  using SmemLayoutAtomA = hute::Layout<
      hute::Shape<hute::Shape<hute::_16, hute::Int<BM / 16>>,
                  hute::Shape<hute::_16, hute::_4, hute::Int<BK / 64>>>,
      hute::Stride<hute::Stride<hute::_16, hute::Int<16 * BK>>,
                   hute::Stride<hute::_1, hute::_256, hute::_1024>>>;
  using CotiledCopyA = decltype(hute::make_cotiled_copy(
      GmemCopyAtomA{}, typename GmemCopyAtomA::ValLayoutDst{},
      SmemLayoutAtomA{}));
  using DirectToLdsTileShape =
      hute::Shape<decltype(hute::tile_size<0>(CotiledCopyA{})),
                  decltype(hute::tile_size<1>(CotiledCopyA{}))>;
  // Project the copy traversal into logical tile coordinates.
  // The P64 extent tiler keeps DirectToLds transactions grouped by K16.
  using DirectToLdsLogicalTile =
      decltype(hute::composition(hute::make_layout(DirectToLdsTileShape{}),
                                 typename CotiledCopyA::Tiler_MN{}));
  using DirectToLdsThreadValues = decltype(hute::coalesce(
      hute::composition(DirectToLdsLogicalTile{},
                        typename CotiledCopyA::TiledLayout_TV{}),
      hute::Shape<hute::_1, hute::_1>{}));
  using GmemTiledCopyA = hute::TiledCopy<GmemCopyAtomA, DirectToLdsThreadValues,
                                         DirectToLdsTileShape>;
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, arch::Gfx938, ClusterShape,
                                    moe_builder::KernelDirectLdsA>;
  using CollectiveOp =
      CollectiveMma<DispatchPolicy, TileShape, ElementA, StrideA, ElementB,
                    StrideB, TiledMma, GmemTiledCopyA, SmemLayoutAtomA,
                    SmemCopyAtomA, hute::identity, GmemTiledCopyB, void, void,
                    hute::identity>;
};

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          class LayoutB, int AlignmentB, class ElementAccumulator,
          class TileShape, class WarpShape, class InstructionShape,
          class ClusterShape, class Stages, class Schedule>
struct CollectiveBuilder<
    arch::Gfx938, arch::OpClassTensorOp, ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB, ElementAccumulator, TileShape, WarpShape,
    InstructionShape, ClusterShape, Stages, Schedule,
    hute::enable_if_t<
        hute::is_same_v<Schedule, moe_builder::KernelDirectLdsACooperative> ||
        hute::is_same_v<Schedule,
                        moe_builder::KernelDirectLdsACooperativeDualM>>> {
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                ElementA, LayoutA, AlignmentA, ElementB, AlignmentB,
                ElementAccumulator, TileShape, WarpShape, InstructionShape,
                ClusterShape, Stages>());
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr int WM = hute::size<0>(WarpShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  static constexpr bool IsInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using StrideA = hytlass::detail::TagToStrideA_t<LayoutA>;
  static_assert(
      moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 32>());
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N32,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N32>>::type;
  using Operation =
      hute::conditional_t<IsInt8, hute::GFX938_16x16x32_I32I8I8I32_NT_LIT0,
                          hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT0>;
  using Permutation =
      typename moe_builder::detail::PackedK64N32MmaPermutation<TileShape,
                                                         WarpShape>::type;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<Operation>{}, hute::Layout<WarpShape>{}, Permutation{}));
  using SmemCopyAtomA =
      hute::Copy_Atom<hute::UniversalCopy<hute::uint128_t>, ElementA>;
  using BAtom =
      typename moe_builder::detail::BufferTransaction<ElementB,
                                                      AlignmentB, 4>::Atom;
  using GmemTiledCopyB =
      decltype(hute::make_tiled_copy_B_atom(BAtom{}, TiledMma{}));
  static constexpr bool IsDualM =
      hute::is_same_v<Schedule, moe_builder::KernelDirectLdsACooperativeDualM>;
  static constexpr int StageK = 128;
  static constexpr int MWindows = (IsDualM ? 2 : 1);
  static constexpr int MPerWarp = 16 * MWindows * WM;
  static_assert(BK % StageK == 0, "Cooperative A requires whole K128 windows.");
  static_assert(
      (AlignmentA * sizeof(ElementA)) % 16 == 0,
      "Cooperative A requires whole 16-byte DirectToLds transactions.");
  static_assert(
      BM % MPerWarp == 0 && BM / MPerWarp >= 1,
      "Each cooperative M window requires whole, nonempty M16 panels.");
  static_assert(2 * int64_t(BM) * StageK <= 65536,
                "Cooperative A stages exceed 64 KiB LDS.");
  static_assert(WM * WN >= 4, "Cooperative A requires four loader warps.");
  using ACopyAndLayout = decltype(
      moe_builder::detail::make_cooperative_a_copy<ElementA, BM, StageK>());
  using GmemTiledCopyA = hute::tuple_element_t<0, ACopyAndLayout>;
  using SmemLayoutAtomA = hute::tuple_element_t<1, ACopyAndLayout>;
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, arch::Gfx938, ClusterShape, Schedule>;
  using CollectiveOp =
      CollectiveMma<DispatchPolicy, TileShape, ElementA, StrideA, ElementB,
                    StrideB, TiledMma, GmemTiledCopyA, SmemLayoutAtomA,
                    SmemCopyAtomA, hute::identity, GmemTiledCopyB, void, void,
                    hute::identity>;
};

template <class ElementA, class LayoutA, int AlignmentA, class ElementB,
          class LayoutB, int AlignmentB, class ElementAccumulator,
          class TileShape, class WarpShape, class InstructionShape,
          class ClusterShape, class Stages>
struct CollectiveBuilder<arch::Gfx938, arch::OpClassTensorOp, ElementA, LayoutA,
                         AlignmentA, ElementB, LayoutB, AlignmentB,
                         ElementAccumulator, TileShape, WarpShape,
                         InstructionShape, ClusterShape, Stages,
                         moe_builder::KernelWarpSpecialized, void> {
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                ElementA, LayoutA, AlignmentA, ElementB, AlignmentB,
                ElementAccumulator, TileShape, WarpShape, InstructionShape,
                ClusterShape, Stages>());
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static constexpr int WM = hute::size<0>(WarpShape{});
  static constexpr int WN = hute::size<1>(WarpShape{});
  static constexpr bool IsInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using StrideA = hytlass::detail::TagToStrideA_t<LayoutA>;
  static_assert(
      moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 32>());
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N32,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N32>>::type;
  using Operation =
      hute::conditional_t<IsInt8, hute::GFX938_16x16x32_I32I8I8I32_NT_LIT0,
                          hute::GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT0>;
  using Permutation =
      typename moe_builder::detail::PackedK64N32MmaPermutation<TileShape,
                                                         WarpShape>::type;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<Operation>{}, hute::Layout<WarpShape>{}, Permutation{}));
  using SmemCopyAtomA =
      hute::Copy_Atom<hute::UniversalCopy<hute::uint128_t>, ElementA>;
  using BAtom =
      typename moe_builder::detail::BufferTransaction<ElementB,
                                                      AlignmentB, 4>::Atom;
  using GmemTiledCopyB =
      decltype(hute::make_tiled_copy_B_atom(BAtom{}, TiledMma{}));
  static constexpr int StageK = 128;
  static constexpr int MWindows = 1;
  static constexpr int MPerWarp = 16 * MWindows * WM;
  static_assert(BK % StageK == 0, "Cooperative A requires whole K128 windows.");
  static_assert(
      (AlignmentA * sizeof(ElementA)) % 16 == 0,
      "Cooperative A requires whole 16-byte DirectToLds transactions.");
  static_assert(BM % MPerWarp == 0 && BM / MPerWarp >= 1,
                "Consumer M warps must own whole, nonempty M16 panels.");
  static_assert(2 * int64_t(BM) * StageK <= 65536,
                "The two producer A stages must fit LDS.");
  // The half-role boundary is between N warp groups, preserving every M
  // warp in both roles. Each role owns disjoint complete MMA C partitions.
  static_assert(WN % 2 == 0 && 256 + hute::size(TiledMma{}) <= 1024,
                "WASP needs two whole N roles and a legal full CTA size.");
  using SmemLayoutAtomA =
      typename moe_builder::detail::CooperativeRowDirectToLds<
          ElementA, BM, 128, 4>::SmemLayoutAtomA;
  using GmemTiledCopyA =
      typename moe_builder::detail::CooperativeRowDirectToLds<
          ElementA, BM, 128, 4>::GmemTiledCopyA;
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, arch::Gfx938, ClusterShape,
                                    moe_builder::KernelWarpSpecialized>;
  using CollectiveOp =
      CollectiveMma<DispatchPolicy, TileShape, ElementA, StrideA, ElementB,
                    StrideB, TiledMma, GmemTiledCopyA, SmemLayoutAtomA,
                    SmemCopyAtomA, hute::identity, GmemTiledCopyB, void, void,
                    hute::identity>;
};

}  // namespace hytlass::gemm::collective
