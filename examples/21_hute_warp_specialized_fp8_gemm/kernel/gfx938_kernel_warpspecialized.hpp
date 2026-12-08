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

#include <cstddef>
#include <cstdint>

#include "hute/tensor.hpp"

#include "hute/algorithm/clear.hpp"
#include "hute/arch/synchronization.hpp"

#include "hytlass/gemm/gemm.h"
#include "hytlass/gemm/kernel/gemm_universal.hpp"
#include "hytlass/gemm/kernel/tile_scheduler.hpp"
#include "hytlass/kernel_hardware_info.hpp"

#include "../collective/dispatch_policy_extra.hpp"

namespace hytlass::gemm::kernel {

using hute::_1;

template <
    class ProblemShape_,
    class CollectiveMainloop_,
    class CollectiveEpilogue_,
    class TileScheduler_>
class GemmUniversal<
    ProblemShape_,
    CollectiveMainloop_,
    CollectiveEpilogue_,
    TileScheduler_,
    hute::enable_if_t<hute::is_same_v<
        typename CollectiveMainloop_::DispatchPolicy::Schedule,
        hytlass::gemm::KernelGfx938WarpSpecialized>>> {
public:
  using ProblemShape = ProblemShape_;
  using CollectiveMainloop = CollectiveMainloop_;
  using CollectiveEpilogue = CollectiveEpilogue_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma = typename CollectiveMainloop::TiledMma;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ArchTag = typename CollectiveMainloop::ArchTag;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using ElementA = typename CollectiveMainloop::ElementA;
  using ElementB = typename CollectiveMainloop::ElementB;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using StrideA = typename CollectiveMainloop::StrideA;
  using StrideB = typename CollectiveMainloop::StrideB;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideC = typename CollectiveEpilogue::StrideC;
  using StrideD = typename CollectiveEpilogue::StrideD;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  static_assert(hute::rank(ProblemShape{}) == 3 ||
                    hute::rank(ProblemShape{}) == 4,
                "ProblemShape must be (M,N,K) or (M,N,K,L).");
  static_assert(hute::is_same_v<ArchTag, hytlass::arch::Gfx938>);
  static_assert(hute::size(ClusterShape{}) == 1);
  static_assert(hute::is_void_v<TileScheduler_> ||
                    hute::is_same_v<TileScheduler_, RegularScheduler>,
                "gfx938 WarpSpecialized supports RegularScheduler only.");
  static_assert(hute::is_same_v<
      ElementAccumulator,
      typename CollectiveEpilogue::ElementAccumulator>);
  static_assert(hute::size<0>(TileShape{}) == CollectiveEpilogue::BlockM &&
                    hute::size<1>(TileShape{}) == CollectiveEpilogue::BlockN,
                "Mainloop and epilogue must cover the same CTA M/N tile.");
  static_assert(CollectiveEpilogue::template is_compatible_mma<TiledMma>(),
                "Mainloop accumulators must match the epilogue warp and chunk coordinates.");

  using TileSchedulerTag = TileScheduler_;
  using TileScheduler = typename detail::TileSchedulerSelector<
      TileScheduler_,
      ArchTag,
      TileShape,
      hute::Shape<_1, _1, _1>>::Scheduler;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;

  union SharedStorage {
    typename CollectiveMainloop::SharedStorage mainloop;
    typename CollectiveEpilogue::SharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = sizeof(SharedStorage);
  static constexpr uint32_t MaxThreadsPerBlock =
      CollectiveMainloop::ThreadCount;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr int kAlignmentA = CollectiveMainloop::kAlignmentA;
  static constexpr int kAlignmentB = CollectiveMainloop::kAlignmentB;
  static constexpr int kAlignmentC = CollectiveEpilogue::kAlignmentC;
  static constexpr int kAlignmentD = CollectiveEpilogue::kAlignmentD;

  static_assert(MaxThreadsPerBlock <= 1024);
  static_assert(SharedStorageSize <= 65536);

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
    void* workspace = nullptr;
  };

  static Params
  to_underlying_arguments(Arguments const& args, void* workspace)
  {
    using namespace hute;
    auto shape = append<4>(args.problem_shape, Int<1>{});
    bool const empty = int(get<0>(shape)) == 0 ||
        int(get<1>(shape)) == 0 || int(get<3>(shape)) == 0;
    TileSchedulerParams scheduler_params{};
    if (!empty) {
      scheduler_params = TileScheduler::to_underlying_arguments(
          args.problem_shape,
          TileShape{},
          ClusterShape{},
          args.scheduler,
          workspace);
    }
    return {
        args.mode,
        args.problem_shape,
        CollectiveMainloop::to_underlying_arguments(
            args.problem_shape, args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(
            args.problem_shape, args.epilogue, workspace),
        scheduler_params,
        workspace};
  }

  static bool
  can_implement(Arguments const& args)
  {
    bool const mode_supported =
        args.mode == GemmUniversalMode::kGemm ||
        (args.mode == GemmUniversalMode::kBatched &&
         hute::rank(ProblemShape{}) == 4);
    return mode_supported &&
        CollectiveMainloop::can_implement(
            args.problem_shape, args.mainloop) &&
        CollectiveEpilogue::can_implement(
            args.problem_shape, args.epilogue);
  }

  static size_t
  get_workspace_size(Arguments const& args)
  {
    return CollectiveEpilogue::get_workspace_size(
        args.problem_shape, args.epilogue);
  }

  static hytlass::Status
  initialize_workspace(
      Arguments const& args,
      void* workspace = nullptr,
      hipStream_t stream = nullptr,
      HipHostAdapter* hip_adapter = nullptr)
  {
    return CollectiveEpilogue::initialize_workspace(
        args.problem_shape,
        args.epilogue,
        workspace,
        stream,
        hip_adapter);
  }

private:
  static TileSchedulerArguments
  scheduler_arguments(TileSchedulerParams const& params)
  {
    TileSchedulerArguments args{};
    args.max_swizzle_size = params.swizzle_size_;
    using Raster = typename TileScheduler::RasterOrder;
    using Options = typename TileScheduler::RasterOrderOptions;
    switch (params.raster_order_) {
      case Raster::AlongN: args.raster_order = Options::AlongN; break;
      case Raster::AlongM: args.raster_order = Options::AlongM; break;
      case Raster::AlongAN: args.raster_order = Options::AlongAN; break;
      default: args.raster_order = Options::AlongAM; break;
    }
    return args;
  }

public:
  static dim3
  get_grid_shape(Params const& params)
  {
    using namespace hute;
    auto shape = append<4>(params.problem_shape, Int<1>{});
    if (int(get<0>(shape)) == 0 || int(get<1>(shape)) == 0 ||
        int(get<3>(shape)) == 0) {
      return dim3(0, 0, 0);
    }
    return TileScheduler::get_grid_shape(
        params.problem_shape,
        TileShape{},
        ClusterShape{},
        scheduler_arguments(params.scheduler));
  }

  static dim3
  get_block_shape()
  {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  static dim3
  get_aligned_grid_shape(Params const& params)
  {
    dim3 const grid = get_grid_shape(params);
    return dim3(grid.y, grid.x, grid.z);
  }

  static bool
  has_trivial_scheduler(Params const& params)
  {
    return params.scheduler.swizzle_size_ <= 1;
  }

  static bool
  has_aligned_mainloop_access(Params const& params)
  {
    return CollectiveMainloop::is_aligned_access(
        params.problem_shape, params.mainloop);
  }

  static bool
  has_identity_epilogue(Params const& params)
  {
    return CollectiveEpilogue::is_identity(params.epilogue);
  }

  static bool
  has_full_output_tiles(Params const& params)
  {
    using namespace hute;
    auto shape = append<4>(params.problem_shape, Int<1>{});
    int const m = int(get<0>(shape));
    int const n = int(get<1>(shape));
    return m % int(size<0>(TileShape{})) == 0 && n % int(size<1>(TileShape{})) == 0;
  }

  template <
      bool TrivialScheduler = false,
      bool AssumeAlignedMainloop = false,
      bool AssumeFullOutputTile = false,
      bool IdentityEpilogue = false>
  HYTLASS_DEVICE void
  run(Params const& params, char* smem_buf)
  {
    using namespace hute;
    auto problem_shape_mnkl = append<4>(params.problem_shape, Int<1>{});
    int const M = int(get<0>(problem_shape_mnkl));
    int const N = int(get<1>(problem_shape_mnkl));
    int const K = int(get<2>(problem_shape_mnkl));
    int const L = int(get<3>(problem_shape_mnkl));

    int m_coord;
    int n_coord;
    int l_coord;
    bool valid_tile;
    if constexpr (TrivialScheduler) {
      m_coord = int(blockIdx.y);
      n_coord = int(blockIdx.x);
      l_coord = int(blockIdx.z);
      valid_tile = true;
    } else {
      TileScheduler scheduler{params.scheduler};
      auto work = scheduler.get_current_work();
      m_coord = int(work.M_idx);
      n_coord = int(work.N_idx);
      l_coord = int(work.L_idx);
      valid_tile = work.is_valid_tile;
    }
    if constexpr (!TrivialScheduler) {
      bool const real_tile = valid_tile &&
          m_coord >= 0 && n_coord >= 0 && l_coord >= 0 &&
          m_coord * int(size<0>(TileShape{})) < M &&
          n_coord * int(size<1>(TileShape{})) < N && l_coord < L;
      if (!real_tile) {
        return;
      }
    }

    constexpr int WarpSize = CollectiveMainloop::WarpSize;
    int const thread_idx = int(threadIdx.x);
    int const warp_idx = __builtin_amdgcn_readfirstlane(thread_idx / WarpSize);
    int const lane_idx = thread_idx & (WarpSize - 1);
    int const m_origin = m_coord * int(size<0>(TileShape{}));
    int const n_origin = n_coord * int(size<1>(TileShape{}));
    int const k_tile_count = K / int(size<2>(TileShape{})) +
        (AssumeAlignedMainloop ? 0 : ((K % int(size<2>(TileShape{}))) != 0));
    // Valid extents of this CTA tile; the K residue is <= 0 and counts the
    // padding of the last K tile.
    int const residue_m = M - m_origin;
    int const residue_n = N - n_origin;
    int const residue_k = AssumeAlignedMainloop ? 0 :
        int(int64_t(K) - int64_t(k_tile_count) * int(size<2>(TileShape{})));
    auto residue_mnk = make_tuple(residue_m, residue_n, residue_k);
    auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
    // The scheduler check above (or the validated trivial grid) guarantees
    // nonnegative origins. Preserve their unsigned domain in raw addressing.
    auto raw_blk_coord_mnkl = make_coord(
        uint32_t(m_coord), uint32_t(n_coord), _, uint32_t(l_coord));

    if (warp_idx < CollectiveMainloop::ProducerCount) {
      if (K == 0) {
        return;
      }
      Tensor mA_mkl = make_tensor(
          make_gmem_ptr(params.mainloop.ptr_A),
          make_layout(make_shape(M, K, L), params.mainloop.dA));           // (m,k,l)
      Tensor mA_mk = mA_mkl(_, _, uint32_t(l_coord));                      // (m,k)
      Tensor gA = local_tile(
          mA_mk, TileShape{}, take<0, 3>(raw_blk_coord_mnkl),
          Step<hute::_1, X, hute::_1>{});                                  // (BLK_M,BLK_K,k)
      CollectiveMainloop::template producer<
          AssumeAlignedMainloop, AssumeFullOutputTile>(
          params.mainloop,
          gA,
          residue_mnk,
          k_tile_count,
          warp_idx,
          lane_idx,
          smem_buf);
      return;
    }

    int const consumer_warp = warp_idx - CollectiveMainloop::ProducerCount;
    if constexpr (!AssumeFullOutputTile) {
      constexpr int warp_m = CollectiveMainloop::WarpM;
      constexpr int warp_n = CollectiveMainloop::WarpN;
      constexpr int rows_per_warp = size<0>(TileShape{}) / warp_m;
      constexpr int cols_per_warp = size<1>(TileShape{}) / warp_n;
      if (consumer_warp % warp_m * rows_per_warp >= residue_m ||
          consumer_warp / warp_m * cols_per_warp >= residue_n) {
        // A warp with no output still participates in the producer's barriers.
        if (K > 0) {
#pragma unroll 1
          for (int stage = 0; stage <= k_tile_count; ++stage) {
            hute::s_barrier();
            hute::s_barrier();
          }
        }
        return;
      }
    }

    TiledMma tiled_mma;
    Tensor accumulators = partition_fragment_C(
        tiled_mma, take<0, 2>(TileShape{}));                               // (MMA,MMA_M,MMA_N)
    if (K > 0) {
      Tensor mB_nkl = make_tensor(
          make_gmem_ptr(params.mainloop.ptr_B),
          make_layout(make_shape(N, K, L), params.mainloop.dB));           // (n,k,l)
      Tensor mB_nk = mB_nkl(_, _, uint32_t(l_coord));                      // (n,k)
      Tensor gB = local_tile(
          mB_nk, TileShape{}, take<0, 3>(raw_blk_coord_mnkl),
          Step<X, hute::_1, hute::_1>{});                                  // (BLK_N,BLK_K,k)
      CollectiveMainloop::template consumer<
          AssumeAlignedMainloop>(
          params.mainloop,
          gB,
          residue_mnk,
          k_tile_count,
          consumer_warp,
          lane_idx,
          accumulators,
          smem_buf);
    } else {
      clear(accumulators);
    }

    int const consumer_thread_idx =
        thread_idx - CollectiveMainloop::ProducerCount * CollectiveMainloop::WarpSize;
    CollectiveEpilogue epilogue{params.epilogue};
    if (AssumeFullOutputTile ||
        (residue_m >= int(size<0>(TileShape{})) &&
         residue_n >= int(size<1>(TileShape{})))) {
      epilogue.template operator()<true, IdentityEpilogue>(
          problem_shape_mnkl, TileShape{}, blk_coord_mnkl, accumulators,
          tiled_mma, residue_mnk, consumer_thread_idx, smem_buf);
    } else if constexpr (!AssumeFullOutputTile) {
      epilogue.template operator()<false, IdentityEpilogue>(
          problem_shape_mnkl, TileShape{}, blk_coord_mnkl, accumulators,
          tiled_mma, residue_mnk, consumer_thread_idx, smem_buf);
    }
  }

};

} // namespace hytlass::gemm::kernel
