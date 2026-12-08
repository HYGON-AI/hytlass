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

#include "hute/arch/copy_srsrc.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/tensor.hpp"
#include "hytlass/gemm/dispatch_policy.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/hytlass.h"
#include "hytlass/kernel_hardware_info.hpp"

namespace hytlass::gemm::kernel {

template <class ProblemShape_, 
          class CollectiveMainloop_,
          class CollectiveEpilogue_, 
          class TileScheduler_>
class GemmUniversal<
    ProblemShape_, 
    CollectiveMainloop_, 
    CollectiveEpilogue_, 
    TileScheduler_,
    hute::enable_if_t<hytlass::detail::is_kernel_tag_of_v<
                          typename CollectiveMainloop_::DispatchPolicy,
                          MainloopGfx936DirectLds> ||
                      hytlass::detail::is_kernel_tag_of_v<
                          typename CollectiveMainloop_::DispatchPolicy,
                          MainloopGfx936DirectLdsUnpredicated>>> {
 public:
  using ProblemShape = ProblemShape_;
  static_assert(hute::rank(ProblemShape{}) == 3 ||
                    hute::rank(ProblemShape{}) == 4,
                "ProblemShape must be (M,N,K) or (M,N,K,L).");

  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma = typename CollectiveMainloop::TiledMma;
  using ArchTag = typename CollectiveMainloop::ArchTag;
  using ElementA = typename CollectiveMainloop::ElementA;
  using StrideA = typename CollectiveMainloop::StrideA;
  using ElementB = typename CollectiveMainloop::ElementB;
  using StrideB = typename CollectiveMainloop::StrideB;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  static_assert(hute::rank(StrideA{}) == 3 && hute::depth(StrideA{}) == 1,
                "StrideA must be flat (M,K,L).");
  static_assert(hute::rank(StrideB{}) == 3 && hute::depth(StrideB{}) == 1,
                "StrideB must be flat (N,K,L).");
  static_assert(hute::sizeof_bits_v<ElementA> == 8 * sizeof(ElementA) &&
                    hute::sizeof_bits_v<ElementB> == 8 * sizeof(ElementB),
                "CTA srsrc requires byte-addressable A and B elements.");
  static_assert(hute::is_same_v<ArchTag, arch::Gfx936>);
  static_assert(hute::size(ClusterShape{}) == 1,
                "gfx936 direct-to-LDS supports ClusterShape 1x1x1 only.");
  static_assert(
      hute::is_void_v<TileScheduler_> ||
          hute::is_same_v<TileScheduler_, RegularScheduler>,
      "gfx936 direct-to-LDS supports the regular tile scheduler only.");

  using TileSchedulerTag = TileScheduler_;
  using TileScheduler = typename detail::TileSchedulerSelector<
      TileSchedulerTag, ArchTag, TileShape, ClusterShape>::Scheduler;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;

  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD = typename CollectiveEpilogue::StrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;
  static_assert(
      hute::is_same_v<ElementAccumulator,
                      typename CollectiveEpilogue::ElementAccumulator>,
      "Mainloop and epilogue accumulator types must match.");

  static constexpr int SmemEpilogue = static_cast<int>(hute::max(
      sizeof(typename CollectiveEpilogue::SharedStorage),
      hute::tile_size<0>(TiledMma{}) * hute::tile_size<1>(TiledMma{}) *
          sizeof(ElementAccumulator)));
  static constexpr int SharedStorageSize = static_cast<int>(hute::max(
      sizeof(typename CollectiveMainloop::SharedStorage), SmemEpilogue));
  static constexpr uint32_t MaxThreadsPerBlock =
      HUTE_STATIC_V(hute::size(TiledMma{}));
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;

  struct Arguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
  };

  struct Params {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    TileSchedulerParams scheduler{};
    void* workspace{};
  };

  static Params to_underlying_arguments(Arguments const& args,
                                        void* workspace) {
    auto problem_shape_MNKL = hute::append<4>(args.problem_shape, hute::_1{});
    return {
        args.mode,
        args.problem_shape,
        CollectiveMainloop::to_underlying_arguments(args.problem_shape,
                                                    args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.problem_shape,
                                                    args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(problem_shape_MNKL, TileShape{},
                                               ClusterShape{}, args.scheduler),
        workspace};
  }

  static bool can_implement(Arguments const& args) {
    using namespace hute;
    if ((args.mode != GemmUniversalMode::kGemm &&
         (args.mode != GemmUniversalMode::kBatched ||
          rank(ProblemShape{}) != 4)) ||
        !CollectiveMainloop::can_implement(args.problem_shape, args.mainloop) ||
        !CollectiveEpilogue::can_implement(args.problem_shape, args.epilogue)) {
      return false;
    }

    auto problem_shape_MNKL = append<4>(args.problem_shape, Int<1>{});
    auto [M, N, K, L] = problem_shape_MNKL;
    if (M < 0 || N < 0 || K < 0 || L < 0) {
      return false;
    }
    if (M == 0 || N == 0 || K == 0 || L == 0) {
      return true;
    }

    return can_implement_srsrc(args.mainloop.ptr_A, args.mainloop.dA, M, K, L,
                               size<0>(TileShape{})) &&
           can_implement_srsrc(args.mainloop.ptr_B, args.mainloop.dB, N, K, L,
                               size<1>(TileShape{}));
  }

  static size_t get_workspace_size(Arguments const&) { return 0; }

  static hytlass::Status initialize_workspace(Arguments const& args,
                                              void* = nullptr,
                                              hipStream_t = nullptr,
                                              HipHostAdapter* = nullptr) {
    return can_implement(args) ? Status::kSuccess
                               : Status::kErrorInvalidProblem;
  }

  static dim3 get_grid_shape(Params const& params) {
    TileSchedulerArguments args{};
    if constexpr (!std::is_const_v<decltype(args.max_swizzle_size)>) {
      args.max_swizzle_size = params.scheduler.swizzle_size_;
    }
    auto problem_shape_MNKL = hute::append<4>(params.problem_shape, hute::_1{});
    return TileScheduler::get_grid_shape(problem_shape_MNKL, TileShape{},
                                         ClusterShape{}, args);
  }

  static dim3 get_block_shape() { 
    return dim3(MaxThreadsPerBlock, 1, 1); 
  }

  HYTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
    using namespace hute;
    using X = Underscore;

    static_assert(is_static<TileShape>::value);
    static_assert(rank(StrideC{}) == 3, "StrideC must be rank-3 (M,N,L).");
    static_assert(rank(StrideD{}) == 3, "StrideD must be rank-3 (M,N,L).");

    auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
    auto [M, N, K, L] = problem_shape_MNKL;
    int const thread_idx = static_cast<int>(threadIdx.x);
    auto blk_shape = TileShape{};

    TileScheduler scheduler{params.scheduler};
    auto [m_coord, n_coord, l_coord, is_valid_tile] =
        scheduler.get_current_work();
    if (!is_valid_tile) {
      return;
    }

    auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
    auto widen_stride = [](auto s) {
      using S = decltype(s);
      return static_cast<conditional_t<is_static<S>::value, S, int64_t>>(s);
    };
    Tensor mA_mkl = make_tensor(make_gmem_ptr(params.mainloop.ptr_A),
                                make_shape(M, int64_t(K), L),
                                hute::transform(params.mainloop.dA, widen_stride));
    Tensor mB_nkl = make_tensor(make_gmem_ptr(params.mainloop.ptr_B),
                                make_shape(N, int64_t(K), L),
                                hute::transform(params.mainloop.dB, widen_stride));
    Tensor mA_mk = mA_mkl(_, _, l_coord);
    Tensor mB_nk = mB_nkl(_, _, l_coord);
    Tensor gA = local_tile(mA_mk, blk_shape, take<0, 3>(blk_coord_mnkl),
                           Step<_1, X, _1>{});
    Tensor gB = local_tile(mB_nk, blk_shape, take<0, 3>(blk_coord_mnkl),
                           Step<X, _1, _1>{});

    auto m_max_coord = M - size<0>(gA) * m_coord;
    auto n_max_coord = N - size<0>(gB) * n_coord;
    int const k_tile_count = size<2>(gA);
    int const k_residue =
        static_cast<int>(int64_t(K) - int64_t(size<1>(gA)) * k_tile_count);
    auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

    TiledMma tiled_mma;
    Tensor accumulators =
        partition_fragment_C(tiled_mma, take<0, 2>(blk_shape));
    clear(accumulators);

    uint64_t const m_last = min(m_max_coord, size<0>(gA)) - 1;
    uint64_t const n_last = min(n_max_coord, size<0>(gB)) - 1;
    uint64_t const k_last = uint64_t(K) - 1;
    uint32_t const extent_a =
        uint32_t((m_last * stride<0>(gA) + k_last * stride<1>(gA) + 1) *
                 sizeof(ElementA));
    uint32_t const extent_b =
        uint32_t((n_last * stride<0>(gB) + k_last * stride<1>(gB) + 1) *
                 sizeof(ElementB));
    auto const srsrc_a =
        make_mubuf_srsrc(raw_pointer_cast(gA.data()), extent_a);
    auto const srsrc_b =
        make_mubuf_srsrc(raw_pointer_cast(gB.data()), extent_b);
    Tensor gA_bound =
        make_tensor(make_mubuf_ptr<ElementA const>(srsrc_a), gA.layout());
    Tensor gB_bound =
        make_tensor(make_mubuf_ptr<ElementB const>(srsrc_b), gB.layout());
    auto k_tile_iter = make_coord_iterator(shape<2>(gA));
    CollectiveMainloop collective_mma;
    collective_mma(
      accumulators, 
      gA_bound, 
      gB_bound, 
      accumulators, 
      k_tile_iter,
      k_tile_count, 
      residue_mnk, 
      thread_idx, 
      smem_buf
    );

    CollectiveEpilogue epilogue{params.epilogue};
    epilogue(
      problem_shape_MNKL, 
      blk_shape, 
      blk_coord_mnkl, 
      accumulators,
      tiled_mma, 
      residue_mnk, 
      thread_idx, 
      smem_buf
    );
  }

 private:
  template <class Element, class Stride>
  static bool can_implement_srsrc(Element const* ptr, Stride const& stride,
                                  uint64_t rows, uint64_t K, uint64_t L,
                                  uint64_t tile_rows) {
    using namespace hute;
    constexpr uint64_t element_bytes = sizeof(Element);
    constexpr uint64_t limit = MubufSrsrc::kMaxExtentBytes / element_bytes;
    constexpr uint64_t max_base = MubufSrsrc::kMaxBaseAddressBytes;
    constexpr uint64_t tile_k = size<2>(TileShape{});
    uint64_t const base = reinterpret_cast<uintptr_t>(ptr);
    uint64_t const row_step = uint64_t(get<0>(stride));
    uint64_t const k_step = uint64_t(get<1>(stride));
    uint64_t const k_tiles = (K - 1) / tile_k + 1;
    uint64_t const columns =
        max(k_tiles, uint64_t(DispatchPolicy::Stages - 1)) * tile_k;

    // Bound V and S for a full tile, including the copies masked in a short
    // prologue.
    if (base > max_base ||
        row_step > (limit - 1) / max(tile_rows - 1, uint64_t{1})) {
      return false;
    }
    uint64_t const row_offset = (tile_rows - 1) * row_step;
    if (k_step > limit / tile_k ||
        k_step > (limit - 1 - row_offset) / max(columns - 1, uint64_t{1})) {
      return false;
    }

    // Check the last valid element across CTAs and the extreme batch offsets.
    uint64_t const capacity = (max_base - base + 1) / element_bytes;
    uint64_t const k_span = (K - 1) * k_step + 1;
    if (k_span > capacity ||
        (rows > 1 && row_step > (capacity - k_span) / (rows - 1))) {
      return false;
    }
    if (L == 1) {
      return true;
    }
    auto const batch_step = get<2>(stride);
    uint64_t const matrix_span = (rows - 1) * row_step + k_span;
    return batch_step < 0
               ? uint64_t{0} - uint64_t(batch_step) <=
                     base / element_bytes / (L - 1)
               : uint64_t(batch_step) <= (capacity - matrix_span) / (L - 1);
  }
};

}  // namespace hytlass::gemm::kernel
