/***************************************************************************************************
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
 * Copyright (c) 2023 - 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "hytlass/detail/layout.hpp"

#include "hytlass/hytlass.h"
#include "hytlass/gemm/dispatch_policy.hpp"

#include "hute/algorithm/functional.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_traits_gfx936.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/tensor_predicate.hpp"
#include "hute/numeric/arithmetic_tuple.hpp"
#include "hute/util/type_traits.hpp"


/////////////////////////////////////////////////////////////////////////////////////////////////

namespace hytlass::gemm::collective {
using namespace hute;

namespace detail {

template<class Element, class TileShape_MNK, int ThreadCount>
static constexpr int ds_read_matrix_lgkm_waitcnt() {
  constexpr int tile_size = hute::get<0>(TileShape_MNK{}) * hute::get<2>(TileShape_MNK{}) +
    hute::get<1>(TileShape_MNK{}) * hute::get<2>(TileShape_MNK{});
  constexpr int access_size = WARP_SIZE_GPU * (128 / sizeof_bits_v<Element>);
  static_assert(tile_size % access_size == 0);
  return tile_size / access_size;
}

}

template <
  int Stages,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    MainloopGfx936DirectLdsUnpredicated<Stages>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopGfx936DirectLdsUnpredicated<Stages>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  static constexpr int kAlignmentA =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<
          GmemTiledCopyA, ElementA>();
  static constexpr int kAlignmentB =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<
          GmemTiledCopyB, ElementB>();
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  static constexpr int wait_lgkmcnt =
    detail::ds_read_matrix_lgkm_waitcnt<ElementA, TileShape, hute::size(TiledMma{})>();

  struct SharedStorage
  {
    hute::array_aligned<ElementA, hute::cosize_v<SmemLayoutA>> smem_a;
    hute::array_aligned<ElementB, hute::cosize_v<SmemLayoutB>> smem_b;
  };

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
  };

  // Device side kernel params
  using Params = Arguments;

  //
  // Methods
  //

  CollectiveMma() = default;

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem_shape,
                            Arguments const& args) {
    auto [m, n, k, l] = append<4>(problem_shape, _1{});

    return args.ptr_A && args.ptr_B &&
           hytlass::detail::check_tileshape(problem_shape, TileShape{}) &&
           hytlass::detail::check_alignment<kAlignmentA>(
               make_shape(m, k, l), args.dA) &&
           hytlass::detail::check_alignment<kAlignmentB>(
               make_shape(n, k, l), args.dB);
  }

  /// Perform a collective-scoped matrix multiply-accumulate
  template <
    class FrgTensorD,
    class TensorA,
    class TensorB,
    class FrgTensorC,
    class KTileIterator,
    class ResidueMNK
  >
  HYTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      TensorA gA,
      TensorB gB,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char *smem_buf)
  {
    using namespace hute;
    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_mubuf<typename TensorA::engine_type>::value &&
                      is_mubuf<typename TensorB::engine_type>::value,
                  "A and B tensors must carry their CTA's MUBUF srsrc.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopMultistage must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopMultistage must have a pipeline mode in the smem layout.");

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    HUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    HUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    HUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    HUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    HUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    HUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    HUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    GmemTiledCopyA gmem_tiled_copy_a;
    GmemTiledCopyB gmem_tiled_copy_b;
    auto copy_a_thr = gmem_tiled_copy_a.get_slice(thread_idx);
    auto copy_b_thr = gmem_tiled_copy_b.get_slice(thread_idx);

    Tensor tAgA = copy_a_thr.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = copy_a_thr.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = copy_b_thr.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = copy_b_thr.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    //
    // PREDICATES
    //

    (void) residue_mnk;

    //
    // PREFETCH
    //

    // Start async loads for all pipes but the last
    HYTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages-1; ++k_pipe) {
      auto const k_coord = make_coord(_, _, _, *k_tile_iter);
      copy(gmem_tiled_copy_a, uniform_slice_mubuf(tAgA, k_coord),
           tAsA(_, _, _, k_pipe));
      copy(gmem_tiled_copy_b, uniform_slice_mubuf(tBgB, k_coord),
           tBsB(_, _, _, k_pipe));
      hute::asyncmark();
      --k_tile_count;
      if (k_tile_count > 0) { ++k_tile_iter; }
    }

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)

    HUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    HUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    HUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    HUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    HUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K
    HUTE_STATIC_ASSERT_V(size(gmem_tiled_copy_a) == size(tiled_mma));
    HUTE_STATIC_ASSERT_V(size(gmem_tiled_copy_b) == size(tiled_mma));

    //
    // Copy Atom retiling
    //

    auto s2r_tiled_copy_a = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto thr_copy_A   = s2r_tiled_copy_a.get_thread_slice(thread_idx);
    Tensor tCsA            = thr_copy_A.partition_S(sA);                  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    HUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    HUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto s2r_tiled_copy_b = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto thr_copy_B   = s2r_tiled_copy_b.get_thread_slice(thread_idx);
    Tensor tCsB            = thr_copy_B.partition_S(sB);                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    HUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    HUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read  = 0;
    // Current pipe index in smem to write to
    int smem_pipe_write = DispatchPolicy::Stages-1;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

    // Size of the register pipeline
    constexpr int K_BLOCK_MAX = decltype(size<2>(tCrA))::value;

    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
      // Wait until our first prefetched tile is loaded in
      hute::wait_asyncmark<Stages - 2>();
      hute::s_barrier();

      // Prefetch the first rmem from the first k-tile
      copy(s2r_tiled_copy_a, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
      copy(s2r_tiled_copy_b, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
    }


    constexpr int kDrainWithPending =
        hute::max(0, Stages - (K_BLOCK_MAX > 1 ? 3 : 2));
    constexpr int kLastBoundary = Stages > 2 ? kDrainWithPending + 1 : 0;

    // Share the tile body and use a separate wait for each drain count.
    HYTLASS_PRAGMA_UNROLL
    for (int boundary = 0; boundary <= kLastBoundary; ++boundary) {
      int const k_tile_end = boundary == kLastBoundary ? 1 - Stages : -boundary;
      HYTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > k_tile_end;) {
        HYTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
          if (k_block == K_BLOCK_MAX - 1) {
            tCsA_p = tCsA(_, _, _, smem_pipe_read);
            tCsB_p = tCsB(_, _, _, smem_pipe_read);

            hute::wait_asyncmark<Stages - 2>();
            hute::s_barrier();
          }

          // Read the next K block into the register pipeline.
          int const k_block_next = (k_block + 1) % K_BLOCK_MAX;
          copy(s2r_tiled_copy_a, tCsA_p(_, _, k_block_next),
               tCrA_copy_view(_, _, k_block_next));
          copy(s2r_tiled_copy_b, tCsB_p(_, _, k_block_next),
               tCrB_copy_view(_, _, k_block_next));

          if (k_block == 0) {
            if (boundary == 0 && k_tile_count > 0) {
              auto const k_coord = make_coord(_, _, _, *k_tile_iter);
              copy(gmem_tiled_copy_a, uniform_slice_mubuf(tAgA, k_coord),
                   tAsA(_, _, _, smem_pipe_write));
              copy(gmem_tiled_copy_b, uniform_slice_mubuf(tBgB, k_coord),
                   tBsB(_, _, _, smem_pipe_write));
              ++k_tile_iter;
            }
            // Commit an empty group when the pipeline is draining.
            hute::asyncmark();
            --k_tile_count;

            smem_pipe_write = smem_pipe_read;
            ++smem_pipe_read;
            smem_pipe_read = (smem_pipe_read == Stages) ? 0 : smem_pipe_read;
          }

          hute::wait_lgkmcnt<0>();
          hute::transform(tCrA(_, _, k_block), TransformA{});
          hute::transform(tCrB(_, _, k_block), TransformB{});
          hute::gemm(tiled_mma, accum, tCrA(_, _, k_block),
                     tCrB(_, _, k_block), src_accum);
        }
      }
    }
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  int Stages,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    MainloopGfx936DirectLds<Stages>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopGfx936DirectLds<Stages>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  static constexpr int kAlignmentA =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<
          GmemTiledCopyA, ElementA>();
  static constexpr int kAlignmentB =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<
          GmemTiledCopyB, ElementB>();
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");
  static constexpr int wait_lgkmcnt =
    detail::ds_read_matrix_lgkm_waitcnt<ElementA, TileShape, hute::size(TiledMma{})>();

  struct SharedStorage
  {
    hute::array_aligned<ElementA, hute::cosize_v<SmemLayoutA>> smem_a;
    hute::array_aligned<ElementB, hute::cosize_v<SmemLayoutB>> smem_b;
  };

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
  };

  // Device side kernel params
  using Params = Arguments;

  //
  // Methods
  //

  CollectiveMma() = default;

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem_shape,
                            Arguments const& args) {
    auto [m, n, k, l] = append<4>(problem_shape, _1{});

    return args.ptr_A && args.ptr_B &&
           hytlass::detail::check_alignment<kAlignmentA>(
               make_shape(m, k, l), args.dA) &&
           hytlass::detail::check_alignment<kAlignmentB>(
               make_shape(n, k, l), args.dB);
  }

  /// Perform a collective-scoped matrix multiply-accumulate.
  template <class FrgTensorD, class TensorA, class TensorB, class FrgTensorC,
            class KTileIterator, class ResidueMNK>
  HYTLASS_DEVICE void operator()(
      FrgTensorD& accum, TensorA gA, TensorB gB,
      FrgTensorC const& src_accum, KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk, int thread_idx, char* smem_buf) {
    using namespace hute;
    static_assert(is_mubuf<typename TensorA::engine_type>::value &&
                      is_mubuf<typename TensorB::engine_type>::value,
                  "A and B tensors must carry their CTA's MUBUF srsrc.");
    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3, "Smem layout must be rank 3.");
    static_assert(rank(SmemLayoutB{}) == 3, "Smem layout must be rank 3.");

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    HUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    HUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    HUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    HUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    HUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    HUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    HUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    GmemTiledCopyA gmem_tiled_copy_a;
    GmemTiledCopyB gmem_tiled_copy_b;
    using CopyTileA = typename GmemTiledCopyA::Tiler_MN;
    using CopyTileB = typename GmemTiledCopyB::Tiler_MN;
    static_assert(size<0>(TileShape{}) % size<0>(CopyTileA{}) == 0 &&
                      size<2>(TileShape{}) % size<1>(CopyTileA{}) == 0,
                  "A copy tile must evenly divide the CTA's (M,K) tile.");
    static_assert(size<1>(TileShape{}) % size<0>(CopyTileB{}) == 0 &&
                      size<2>(TileShape{}) % size<1>(CopyTileB{}) == 0,
                  "B copy tile must evenly divide the CTA's (N,K) tile.");
    auto copy_a_thr = gmem_tiled_copy_a.get_slice(thread_idx);
    auto copy_b_thr = gmem_tiled_copy_b.get_slice(thread_idx);

    Tensor tAgA = copy_a_thr.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = copy_a_thr.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = copy_b_thr.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = copy_b_thr.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    //
    // PREDICATES
    //

    // Allocate predicate tensors for m and n
    Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA), size<2>(tAsA)), Stride<_1,_0>{});
    Tensor tBpB = make_tensor<bool>(make_shape(size<1>(tBsB), size<2>(tBsB)), Stride<_1,_0>{});

    // Construct identity layout for sA and sB
    Tensor cA = make_identity_tensor(make_shape(size<0>(sA), size<1>(sA)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor cB = make_identity_tensor(make_shape(size<0>(sB), size<1>(sB)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)

    // Repeat the partitioning with identity layouts
    Tensor tAcA = copy_a_thr.partition_S(cA);                             // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor tBcB = copy_b_thr.partition_S(cB);                             // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)

    // Set predicates for m bounds
    HYTLASS_PRAGMA_UNROLL
    for (int m = 0; m < size<0>(tApA); ++m) {
      tApA(m,0) = get<0>(tAcA(0,m,0)) < get<0>(residue_mnk);  // blk_m coord < residue_m
    }
    // Set predicates for n bounds
    HYTLASS_PRAGMA_UNROLL
    for (int n = 0; n < size<0>(tBpB); ++n) {
      tBpB(n,0) = get<0>(tBcB(0,n,0)) < get<1>(residue_mnk);  // blk_n coord < residue_n
    }

    //
    // PREFETCH
    //

    // Clear the smem tiles to account for predicated off loads
    clear(tAsA);
    clear(tBsB);

    // Start async loads for 0th k-tile, where we take care of the k residue
    {
      constexpr int k_pipe = 0;
      int valid_residue_k = size<2>(TileShape{}) + get<2>(residue_mnk);
      auto const k_coord = make_coord(_, _, _, *k_tile_iter);

      Tensor tAgAk = uniform_slice_mubuf(tAgA, k_coord);
      HYTLASS_PRAGMA_UNROLL
      for (int k = 0; k < size<2>(tAsA); ++k) {
        if (get<1>(tAcA(0,0,k)) < valid_residue_k) {
          copy_if(gmem_tiled_copy_a, tApA(_,k), tAgAk(_,_,k), tAsA(_,_,k,k_pipe));
        }
      }
      Tensor tBgBk = uniform_slice_mubuf(tBgB, k_coord);
      HYTLASS_PRAGMA_UNROLL
      for (int k = 0; k < size<2>(tBsB); ++k) {
        if (get<1>(tBcB(0,0,k)) < valid_residue_k) {
          copy_if(gmem_tiled_copy_b, tBpB(_,k), tBgBk(_,_,k), tBsB(_,_,k,k_pipe));
        }
      }
      hute::asyncmark();
      --k_tile_count;

      // The remainder is a prefix. Advance the scalar origin to its end.
      tAgA.data() = tAgA.data().add_uniform_elements(int64_t(valid_residue_k) * stride<1>(gA));
      tBgB.data() = tBgB.data().add_uniform_elements(int64_t(valid_residue_k) * stride<1>(gB));
    }

    // Start async loads for 1st k-tile onwards, no k-residue handling needed
    HYTLASS_PRAGMA_UNROLL
    for (int k_pipe = 1; k_pipe < DispatchPolicy::Stages-1; ++k_pipe) {
      if (k_tile_count <= 0) {
        clear(tApA);
        clear(tBpB);
      }
      auto const k_coord = make_coord(_, _, _, *k_tile_iter);
      copy_if(gmem_tiled_copy_a, tApA, uniform_slice_mubuf(tAgA, k_coord), tAsA(_, _, _, k_pipe));
      copy_if(gmem_tiled_copy_b, tBpB, uniform_slice_mubuf(tBgB, k_coord), tBsB(_, _, _, k_pipe));
      hute::asyncmark();
      ++k_tile_iter;
      --k_tile_count;
    }

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA  = thr_mma.partition_fragment_A(sA(_,_,0));                    // (MMA,MMA_M,MMA_K)
    Tensor tCrB  = thr_mma.partition_fragment_B(sB(_,_,0));                    // (MMA,MMA_N,MMA_K)

    HUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    HUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    HUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    HUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    HUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    //
    // Copy Atom retiling
    //

    auto s2r_tiled_copy_a   = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto thr_copy_A     = s2r_tiled_copy_a.get_thread_slice(thread_idx);
    Tensor tCsA           = thr_copy_A.partition_S(sA);                   // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view = thr_copy_A.retile_D(tCrA);                    // (CPY,CPY_M,CPY_K)
    HUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    HUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto s2r_tiled_copy_b = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto thr_copy_B   = s2r_tiled_copy_b.get_thread_slice(thread_idx);
    Tensor tCsB              = thr_copy_B.partition_S(sB);                // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view    = thr_copy_B.retile_D(tCrB);                 // (CPY,CPY_N,CPY_K)
    HUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    HUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read  = 0;
    // Current pipe index in smem to write to
    int smem_pipe_write = DispatchPolicy::Stages-1;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

    // Size of the register pipeline
    constexpr int K_BLOCK_MAX = decltype(size<2>(tCrA))::value;

    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
      // Wait until our first prefetched tile is loaded in
      hute::wait_asyncmark<Stages - 2>();
      hute::s_barrier();

      // Prefetch the first rmem from the first k-tile
      copy(s2r_tiled_copy_a, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
      copy(s2r_tiled_copy_b, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
    }


    constexpr int kDrainWithPending =
        hute::max(0, Stages - (K_BLOCK_MAX > 1 ? 3 : 2));
    constexpr int kLastBoundary = Stages > 2 ? kDrainWithPending + 1 : 0;

    // Share the tile body and use a separate wait for each drain count.
    HYTLASS_PRAGMA_UNROLL
    for (int boundary = 0; boundary <= kLastBoundary; ++boundary) {
      int const k_tile_end = boundary == kLastBoundary ? 1 - Stages : -boundary;
      HYTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > k_tile_end;) {
        HYTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
          if (k_block == K_BLOCK_MAX - 1) {
            tCsA_p = tCsA(_, _, _, smem_pipe_read);
            tCsB_p = tCsB(_, _, _, smem_pipe_read);

            hute::wait_asyncmark<Stages - 2>();
            hute::s_barrier();
          }

          // Read the next K block into the register pipeline.
          int const k_block_next = (k_block + 1) % K_BLOCK_MAX;
          copy(s2r_tiled_copy_a, tCsA_p(_, _, k_block_next),
               tCrA_copy_view(_, _, k_block_next));
          copy(s2r_tiled_copy_b, tCsB_p(_, _, k_block_next),
               tCrB_copy_view(_, _, k_block_next));

          if (k_block == 0) {
            if (boundary == 0 && k_tile_count > 0) {
              auto const k_coord = make_coord(_, _, _, *k_tile_iter);
              copy_if(gmem_tiled_copy_a, tApA, uniform_slice_mubuf(tAgA, k_coord),
                      tAsA(_, _, _, smem_pipe_write));
              copy_if(gmem_tiled_copy_b, tBpB, uniform_slice_mubuf(tBgB, k_coord),
                      tBsB(_, _, _, smem_pipe_write));
              ++k_tile_iter;
            }
            // Commit an empty group when the pipeline is draining.
            hute::asyncmark();
            --k_tile_count;

            smem_pipe_write = smem_pipe_read;
            ++smem_pipe_read;
            smem_pipe_read = (smem_pipe_read == Stages) ? 0 : smem_pipe_read;
          }

          hute::wait_lgkmcnt<0>();
          hute::transform(tCrA(_, _, k_block), TransformA{});
          hute::transform(tCrB(_, _, k_block), TransformB{});
          hute::gemm(tiled_mma, accum, tCrA(_, _, k_block),
                     tCrB(_, _, k_block), src_accum);
        }
      }
    }
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace hytlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
