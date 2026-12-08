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
#include "hute/atom/copy_traits_gfx936.hpp"
#include "hytlass/gemm/collective/mma_direct_lds_multistage.hpp"

namespace test::gemm::device::detail {

// Match the physical lane order in LDS to the copy's contiguous GMEM mode.
template <class Element, int Alignment, int Threads, class Stride, class MN,
          class K, class CopyOp>
auto make_gfx936_gmem_copy() {
  if constexpr (hytlass::gemm::detail::is_k_major<Stride>()) {
    using AlongK = Int<K::value / Alignment>;
    using AlongMN = Int<Threads / AlongK::value>;
    return make_tiled_copy(
        Copy_Atom<CopyOp, Element>{},
        Layout<Shape<AlongMN, AlongK>, hute::Stride<AlongK, _1>>{},
        Layout<Shape<_1, Int<Alignment>>>{});
  } else {
    using AlongMN = Int<MN::value / Alignment>;
    using AlongK = Int<Threads / AlongMN::value>;
    return make_tiled_copy(
        Copy_Atom<CopyOp, Element>{},
        Layout<Shape<AlongMN, AlongK>, hute::Stride<_1, AlongMN>>{},
        Layout<Shape<Int<Alignment>, _1>>{});
  }
}

template <class Stride, class MN, class K>
using Gfx936SmemLayout = std::conditional_t<
    hytlass::gemm::detail::is_k_major<Stride>(),
    Layout<Shape<MN, K>, hute::Stride<K, _1>>,
    Layout<Shape<MN, K>, hute::Stride<_1, MN>>>;

template <class Element, class MmaOp, class LayoutA, class LayoutB,
          class TileShape, class WarpShape, int Alignment>
struct Gfx936GemmConfig {
  using TiledMma = TiledMMA<MMA_Atom<MmaOp>, Layout<WarpShape>>;
  using Accumulator = typename TiledMma::ValTypeC;
  using StrideA = hytlass::gemm::TagToStrideA_t<LayoutA>;
  using StrideB = hytlass::gemm::TagToStrideB_t<LayoutB>;
  using TileM = decltype(size<0>(TileShape{}));
  using TileN = decltype(size<1>(TileShape{}));
  using TileK = decltype(size<2>(TileShape{}));
  static constexpr int kThreads = size(TiledMma{});
  using AccessType = uint_byte_t<sizeof(Element) * Alignment>;

  // FP8 storage uses the two-stage conversion path and FP16 arithmetic.
  static constexpr bool kDirectToLds =
      std::is_same_v<Element, typename TiledMma::ValTypeA>;
  using DispatchPolicy = std::conditional_t<
      kDirectToLds, hytlass::gemm::MainloopGfx936DirectLds<2>,
      hytlass::gemm::MainloopTwoStageMixedInput<hytlass::gemm::KernelMultistage>>;
  using GmemCopyOp = std::conditional_t<
      kDirectToLds, GFX936_GLOBAL_DIRECT_TO_LDS<AccessType>,
      UniversalCopy<AccessType>>;
  using GmemTiledCopyA = decltype(make_gfx936_gmem_copy<
      Element, Alignment, kThreads, StrideA, TileM, TileK, GmemCopyOp>());
  using GmemTiledCopyB = decltype(make_gfx936_gmem_copy<
      Element, Alignment, kThreads, StrideB, TileN, TileK, GmemCopyOp>());
  using SmemLayoutA = Gfx936SmemLayout<StrideA, TileM, TileK>;
  using SmemLayoutB = Gfx936SmemLayout<StrideB, TileN, TileK>;
  using SmemCopyAtom = Copy_Atom<UniversalCopy<Element>, Element>;

  using CollectiveMma = hytlass::gemm::collective::CollectiveMma<
      DispatchPolicy, TileShape, Element, StrideA, Element, StrideB, TiledMma,
      GmemTiledCopyA, SmemLayoutA, SmemCopyAtom, identity, GmemTiledCopyB,
      SmemLayoutB, SmemCopyAtom, identity>;

  static constexpr int kEpilogueAlignment =
      hute::min(Alignment, 128 / sizeof_bits_v<Accumulator>);
  using StrideC = hytlass::gemm::TagToStrideC_t<ColumnMajor>;
  using OutputOp = hytlass::epilogue::thread::LinearCombination<
      Element, kEpilogueAlignment, Accumulator, Accumulator>;
  using StoreType = uint_byte_t<sizeof(Element) * kEpilogueAlignment>;
  using CollectiveEpilogue =
      hytlass::epilogue::collective::DefaultVectorizedEpilogue<
          StrideC, StrideC, OutputOp, void, Copy_Atom<DefaultCopy, Accumulator>,
          void, Copy_Atom<UniversalCopy<StoreType>, Element>>;
  using GemmKernel = hytlass::gemm::kernel::GemmUniversal<
      ProblemShape, CollectiveMma, CollectiveEpilogue>;
  using Gemm = GemmTestAdapter<GemmKernel, Alignment, Alignment>;
};

}  // namespace test::gemm::device::detail
