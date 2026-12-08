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

#include "hytlass/hytlass.h"
#include "hytlass/kernel_hardware_info.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/gemm/dispatch_policy.hpp"

#include "hute/tensor.hpp"

namespace hytlass::gemm::kernel {

template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_
>
class GemmUniversal<
  ProblemShape_,
  CollectiveMainloop_,
  CollectiveEpilogue_,
  TileScheduler_,
  hute::enable_if_t<hute::is_base_of_v<
      KernelGfx938MlsMultistageBase,
      typename CollectiveMainloop_::DispatchPolicy::Schedule>>>
{
public:
  using ProblemShape = ProblemShape_;
  static_assert(rank(ProblemShape{}) == 3 || rank(ProblemShape{}) == 4,
                "ProblemShape must be (M,N,K) or (M,N,K,L).");

  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma = typename CollectiveMainloop::TiledMma;
  using ArchTag = typename CollectiveMainloop::ArchTag;
  using ElementA = typename CollectiveMainloop::ElementA;
  using StrideA = typename CollectiveMainloop::StrideA;
  using ElementB = typename CollectiveMainloop::ElementB;
  using StrideB = typename CollectiveMainloop::StrideB;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  static_assert(hute::is_same_v<ArchTag, arch::Gfx938>);
  static_assert(hute::size(ClusterShape{}) == 1,
                "gfx938 MLS currently supports ClusterShape 1x1x1 only.");
  static_assert(
      hute::is_void_v<TileScheduler_> ||
          hute::is_same_v<TileScheduler_, RegularScheduler>,
      "gfx938 MLS supports the regular tile scheduler only.");

  using TileSchedulerTag = TileScheduler_;
  using TileScheduler = typename detail::TileSchedulerSelector<
      TileScheduler_, ArchTag, TileShape,
      hute::Shape<hute::Int<1>, hute::Int<1>, hute::Int<1>>>::Scheduler;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;

  static_assert(
      std::is_same_v<TileScheduler, detail::RegularTileScheduler>,
      "gfx938 MLS requires RegularTileScheduler.");

  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD = typename CollectiveEpilogue::StrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  static_assert(
      hute::is_same_v<
          ElementAccumulator,
          typename CollectiveEpilogue::ElementAccumulator>,
      "Mainloop and epilogue accumulator types must match.");

  static constexpr int SmemEpilogue = static_cast<int>(hute::max(
      sizeof(typename CollectiveEpilogue::SharedStorage),
      hute::tile_size<0>(TiledMma{}) *
          hute::tile_size<1>(TiledMma{}) *
          sizeof(ElementAccumulator)));
  static constexpr int SharedStorageSize = static_cast<int>(hute::max(
      sizeof(typename CollectiveMainloop::SharedStorage),
      SmemEpilogue));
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

  static Params
  to_underlying_arguments(Arguments const& args, void* workspace)
  {
    return {
      args.mode,
      args.problem_shape,
      CollectiveMainloop::to_underlying_arguments(
          args.problem_shape, args.mainloop, workspace),
      CollectiveEpilogue::to_underlying_arguments(
          args.problem_shape, args.epilogue, workspace),
      TileScheduler::to_underlying_arguments(
          args.problem_shape, TileShape{}, ClusterShape{}, args.scheduler),
      workspace
    };
  }

  static bool
  can_implement(Arguments const& args)
  {
    bool const mode_supported =
        args.mode == GemmUniversalMode::kGemm ||
        (args.mode == GemmUniversalMode::kBatched &&
         rank(ProblemShape{}) == 4);
    return mode_supported &&
           CollectiveMainloop::can_implement(
               args.problem_shape, args.mainloop) &&
           CollectiveEpilogue::can_implement(
               args.problem_shape, args.epilogue);
  }

  static size_t
  get_workspace_size(Arguments const&)
  {
    return 0;
  }

  static hytlass::Status
  initialize_workspace(
      Arguments const&,
      void* = nullptr,
      hipStream_t = nullptr,
      HipHostAdapter* = nullptr)
  {
    return Status::kSuccess;
  }

  static dim3
  get_grid_shape(Params const& params)
  {
    TileSchedulerArguments args{};
    if constexpr (!std::is_const_v<decltype(args.max_swizzle_size)>) {
      args.max_swizzle_size = params.scheduler.swizzle_size_;
    }
    return TileScheduler::get_grid_shape(
        params.problem_shape,
        TileShape{},
        Shape<_1, _1, _1>{},
        args);
  }

  static dim3
  get_block_shape()
  {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  HYTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf)
  {
    using namespace hute;

    HUTE_STATIC_ASSERT(is_static<TileShape>::value);
    static_assert(rank(StrideA{}) == 3,
                  "StrideA must be rank-3 (M,K,L).");
    static_assert(rank(StrideB{}) == 3,
                  "StrideB must be rank-3 (N,K,L).");
    static_assert(rank(StrideC{}) == 3,
                  "StrideC must be rank-3 (M,N,L).");
    static_assert(rank(StrideD{}) == 3,
                  "StrideD must be rank-3 (M,N,L).");

    auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
    auto [M, N, K, L] = problem_shape_MNKL;

    int const thread_idx = static_cast<int>(threadIdx.x);
    TileScheduler scheduler{params.scheduler};
    auto [m_coord, n_coord, l_coord, is_valid_tile] =
        scheduler.get_current_work();
    if (!is_valid_tile) {
      return;
    }

    auto blk_shape = TileShape{};
    auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);

    auto mA_mkl = make_identity_tensor(make_shape(M, K, L));
    auto mB_nkl = make_identity_tensor(make_shape(N, K, L));
    auto mA_mk = mA_mkl(_, _, l_coord);
    auto mB_nk = mB_nkl(_, _, l_coord);
    auto gA = local_tile(
        mA_mk, blk_shape, make_coord(m_coord, _, _), Step<_1, X, _1>{});
    auto gB = local_tile(
        mB_nk, blk_shape, make_coord(_, n_coord, _), Step<X, _1, _1>{});

    auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl);
    auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl);
    int const k_tile_count = size<2>(gA);
    auto k_residue = K - size<1>(gA) * k_tile_count;
    auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

    TiledMma tiled_mma;
    auto accumulators =
        partition_fragment_C(tiled_mma, take<0, 2>(blk_shape));
    clear(accumulators);

    auto k_tile_iter = hute::make_coord_iterator(k_tile_count);

    CollectiveMainloop collective_mma;
    if constexpr (is_same_v<DispatchPolicy, MainloopGfx938MlsMixedInput<
                                                DispatchPolicy::Stages,
                                                typename DispatchPolicy::Schedule>>) {
      collective_mma(
        accumulators,
        gA,
        gB,
        accumulators,
        k_tile_iter,
        k_tile_count,
        residue_mnk,
        thread_idx,
        smem_buf,
        params.mainloop,
        blk_coord_mnkl);
    } else {
      collective_mma(
        accumulators,
        gA,
        gB,
        accumulators,
        k_tile_iter,
        k_tile_count,
        residue_mnk,
        thread_idx,
        smem_buf,
        params.mainloop);
    }

    CollectiveEpilogue epilogue{params.epilogue};
    epilogue(
        problem_shape_MNKL,
        blk_shape,
        blk_coord_mnkl,
        accumulators,
        tiled_mma,
        residue_mnk,
        thread_idx,
        smem_buf);
  }
};

} // namespace hytlass::gemm::kernel
