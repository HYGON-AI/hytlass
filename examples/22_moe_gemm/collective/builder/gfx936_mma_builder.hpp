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

#include "../mainloop/gfx936_mma_register_ab_k64.hpp"
#include "gfx9_moe_common.inl"
#include "hytlass/gemm/collective/collective_builder.hpp"

namespace hytlass::gemm::collective {
namespace moe_builder = hytlass::example::moe::collective;

template <int AlignmentA, class LayoutB, int AlignmentB,
          class TileShape, class WarpShape,
          class InstructionShape, class ClusterShape, class Stages>
struct CollectiveBuilder<arch::Gfx936, arch::OpClassTensorOp, int8_t,
                         layout::RowMajor, AlignmentA, int8_t, LayoutB, AlignmentB, int32_t,
                         TileShape, WarpShape, InstructionShape, ClusterShape,
                         Stages, moe_builder::KernelRegisterABK64, void> {
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  static_assert(moe_builder::detail::check_moe_builder_arguments<
                int8_t, layout::RowMajor, AlignmentA, int8_t, AlignmentB,
                int32_t, TileShape, WarpShape, InstructionShape, ClusterShape,
                Stages>());
  static_assert(moe_builder::detail::whole_warp_tiles<TileShape, WarpShape, 16>());

  using StrideA = hytlass::detail::TagToStrideA_t<hytlass::layout::RowMajor>;
  using StrideB = typename moe_builder::detail::BStride<
      LayoutB, hytlass::example::moe::layout::PackedK64N16Transpose,
      hytlass::example::moe::layout::PackedMoeWeightStride<
          hytlass::example::moe::layout::PackedK64N16Transpose>>::type;
  using K =
      typename moe_builder::detail::RegisterK64MmaPermutation<TileShape>::K;
  // Noninterleaved MMAC produces N=g+4*v in a lane with group g.
  // Transpose the N4 modes so the output copy owns N=4*g+v.
  using N = hute::Layout<hute::Shape<hute::_4, hute::_4, hute::Int<BN / 16>>,
                         hute::Stride<hute::_4, hute::_1, hute::_16>>;
  using Permutation = hute::Tile<hute::Layout<hute::Int<BM>>, N, K>;
  using TiledMma = decltype(hute::make_tiled_mma(
      hute::MMA_Atom<hute::GFX928_16x16x32_I32I8I8I32_NT>{},
      hute::Layout<WarpShape>{}, Permutation{}));

  // Use compiler-visible global vector loads for both operands.
  using LoadA = typename moe_builder::detail::GlobalTransaction<
      int8_t, AlignmentA>::Atom;
  using LoadB = typename moe_builder::detail::GlobalTransaction<
      int8_t, AlignmentB>::Atom;
  struct CopyA {
    using RawCopy =
        decltype(moe_builder::detail::make_register_k64_raw_copy(LoadA{}));
    using ShuffleCopy = moe_builder::detail::RegisterK64ShuffleA;
  };
  using CopyB = decltype(hute::make_tiled_copy_B_atom(LoadB{}, TiledMma{}));
  using DispatchPolicy =
      moe_builder::MainloopDispatch<2, hytlass::arch::Gfx936, ClusterShape,
                                    moe_builder::KernelRegisterABK64>;
  using CollectiveOp = hytlass::gemm::collective::CollectiveMma<
      DispatchPolicy, TileShape, int8_t, StrideA, int8_t, StrideB, TiledMma,
      CopyA, void, void, hute::identity, CopyB, void, void, hute::identity>;
};

}  // namespace hytlass::gemm::collective
