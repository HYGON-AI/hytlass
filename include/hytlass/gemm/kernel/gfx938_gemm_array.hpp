/***************************************************************************************************
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
 * Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "hute/tensor.hpp"
#include "hytlass/epilogue/dispatch_policy.hpp"
#include "hytlass/gemm/dispatch_policy.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/gemm/group_array_problem_shape.hpp"
#include "hytlass/kernel_hardware_info.hpp"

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
  hute::enable_if_t<hute::is_same_v<KernelGfx938MlsPtrArray,
      typename CollectiveMainloop_::DispatchPolicy::Schedule>>>
{
public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma  = typename CollectiveMainloop::TiledMma;
  using ArchTag   = typename CollectiveMainloop::ArchTag;
  using ElementA  = typename CollectiveMainloop::ElementA;
  using StrideA   = typename CollectiveMainloop::StrideA;
  using UnderlyingStrideA = typename CollectiveMainloop::UnderlyingStrideA;  
  using ElementB  = typename CollectiveMainloop::ElementB;
  using StrideB   = typename CollectiveMainloop::StrideB;
  using UnderlyingStrideB = typename CollectiveMainloop::UnderlyingStrideB;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  static constexpr bool IsGroupedGemmKernel = !hute::is_same_v<UnderlyingStrideA, StrideA>;

  static_assert(hute::rank(typename ProblemShape::UnderlyingProblemShape{}) ==
                    (IsGroupedGemmKernel ? 3 : 4),
                "Grouped MLS requires rank-3 problems and MLS kArray requires a rank-4 problem.");
  static_assert(hute::is_void_v<TileScheduler_> ||
                    hute::is_same_v<TileScheduler_, hute::conditional_t<
                        IsGroupedGemmKernel, GroupScheduler, PersistentScheduler>>,
                "Grouped MLS uses GroupScheduler and MLS kArray uses PersistentScheduler.");

  using TileSchedulerTag = TileScheduler_;

  using TileScheduler = hute::conditional_t<IsGroupedGemmKernel,
    typename detail::TileSchedulerSelector<
      GroupScheduler, ArchTag,
      TileShape, ClusterShape,
      ProblemShape>::Scheduler,
    typename detail::TileSchedulerSelector<
    PersistentScheduler, ArchTag, TileShape, ClusterShape>::Scheduler>;

  using TileSchedulerArguments = typename TileScheduler::Arguments;

  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using UnderlyingStrideC = typename CollectiveEpilogue::UnderlyingStrideC;  
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
  using UnderlyingStrideD = typename CollectiveEpilogue::UnderlyingStrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;
  static_assert(hute::is_same_v<ElementAccumulator, typename CollectiveEpilogue::ElementAccumulator>,
    "Mainloop and epilogue do not agree on accumulator value type.");

  static constexpr int SmemEpilogue =  static_cast<int>(hute::max(sizeof(typename CollectiveEpilogue::SharedStorage),  hute::tile_size<0>(TiledMma{}) * hute::tile_size<1>(TiledMma{}) * sizeof(ElementAccumulator)));

  static constexpr int SharedStorageSize = static_cast<int>(hute::max(
        sizeof(typename CollectiveMainloop::SharedStorage),
        SmemEpilogue));

  static_assert(SharedStorageSize <= 64 * 1024,
                "Pointer-array MLS exceeds the 64 KiB LDS capacity.");

  static constexpr uint32_t MaxThreadsPerBlock = HUTE_STATIC_V(hute::size(TiledMma{}));
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;

  // Device side arguments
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
    KernelHardwareInfo hw_info{};
    TileSchedulerParams scheduler{};
    void * workspace{nullptr};
  };

  //
  // Methods
  //

  static
  Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    uint8_t* workspace_ptr = reinterpret_cast<uint8_t*>(workspace);
    void* scheduler_workspace = workspace_ptr;
    ProblemShape problem_shapes = args.problem_shape;
    int sm_count = args.hw_info.sm_count;
    if (sm_count <= 0) {
      HYTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
          "  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
      sm_count = KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
    }

    HYTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

    KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};
    TileSchedulerParams scheduler;
    if constexpr (IsGroupedGemmKernel) {
      scheduler = TileScheduler::to_underlying_arguments(
      problem_shapes, TileShape{}, ClusterShape{}, hw_info, args.scheduler, scheduler_workspace);
    } else {
      scheduler = TileScheduler::to_underlying_arguments(
      problem_shapes.get_host_problem_shape(), TileShape{}, ClusterShape{}, hw_info, args.scheduler, scheduler_workspace);      
    }
    return {
      args.mode,
      problem_shapes,
      CollectiveMainloop::to_underlying_arguments(problem_shapes, args.mainloop, workspace_ptr),
      CollectiveEpilogue::to_underlying_arguments(problem_shapes, args.epilogue, workspace_ptr),
      hw_info,
      scheduler,
      workspace
    };
  }

  static bool
  can_implement(Arguments const& args) {
    if constexpr (IsGroupedGemmKernel) {
      auto const& shapes = args.problem_shape;
      if (args.mode != GemmUniversalMode::kGrouped ||
          hute::rank(typename ProblemShape::UnderlyingProblemShape{}) != 3 ||
          shapes.groups() <= 0 || !shapes.problem_shapes) {
        return false;
      }
      if (shapes.host_problem_shapes) {
        for (int g = 0; g < shapes.groups(); ++g) {
          auto [m, n, k] = shapes.get_host_problem_shape(g);
          if (hute::size(m) <= 0 || hute::size(n) <= 0 || hute::size(k) <= 0) {
            return false;
          }
        }
      }
      return CollectiveMainloop::can_implement(shapes, args.mainloop) &&
             CollectiveEpilogue::can_implement(shapes, args.epilogue) &&
             TileScheduler::can_implement(args.scheduler);
    } else {
      auto [m, n, k, l] = args.problem_shape.get_host_problem_shape();
      return args.mode == GemmUniversalMode::kArray &&
             hute::size(m) > 0 && hute::size(n) > 0 && hute::size(k) > 0 && hute::size(l) > 0 &&
             CollectiveMainloop::can_implement(args.problem_shape, args.mainloop) &&
             CollectiveEpilogue::can_implement(args.problem_shape, args.epilogue);
    }
  }

  static size_t 
  get_workspace_size(Arguments const& args) {
    size_t workspace_size = 0;
    return workspace_size;
  }

  static
  hytlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, hipStream_t stream = nullptr,
    HipHostAdapter* hip_adapter = nullptr) {
    hytlass::Status status = Status::kSuccess;
    return status;
  }

  static dim3
  get_grid_shape(Params const& params) {
    // The tile scheduler sizes the grid using the device CU count.
    TileSchedulerArguments args{};
    if constexpr (!std::is_const_v<decltype(args.max_swizzle_size)>) {
      args.max_swizzle_size = 1 << params.scheduler.log_swizzle_size_;
    }
    args.raster_order = params.scheduler.raster_order_ == TileScheduler::RasterOrder::AlongN ? TileScheduler::RasterOrderOptions::AlongN : TileScheduler::RasterOrderOptions::AlongM;
    dim3 grid_shape;
    
    if constexpr (IsGroupedGemmKernel) {
      grid_shape = TileScheduler::get_grid_shape(params.problem_shape, TileShape{}, ClusterShape{}, params.hw_info, args);
    } else {
      grid_shape = TileScheduler::get_grid_shape(params.problem_shape.get_host_problem_shape(), TileShape{}, ClusterShape{}, params.hw_info, args);
    } 
    return grid_shape;
  }

  static dim3
  get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  HYTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf) {
    using namespace hute;
    using X = Underscore;

    // Preconditions
    HUTE_STATIC_ASSERT(is_static<TileShape>::value);
    static_assert(hute::rank(UnderlyingStrideA{}) == 3,
                  "StrideA must be rank-3: [M, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(hute::rank(UnderlyingStrideB{}) == 3,
                  "StrideB must be rank-3: [N, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(hute::rank(UnderlyingStrideC{}) == 3,
                  "StrideC must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(hute::rank(UnderlyingStrideD{}) == 3,
                  "StrideD must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");

    TileScheduler scheduler{params.scheduler};
    auto work_tile_info = scheduler.get_current_work();
    if (!work_tile_info.is_valid_tile) {
      return;
    }

    TiledMma tiled_mma;
    auto blk_shape = TileShape{};
    auto accumulators = partition_fragment_C(tiled_mma, take<0, 2>(blk_shape));
    CollectiveMainloop collective_mma;
    
    int thread_idx = int(threadIdx.x);

    decltype(append<4>(params.problem_shape.get_problem_shape(0), _1{})) problem_shape_MNKL{};
    typename CollectiveMainloop::GroupParams group_params{};
    using TensorA = decltype(make_identity_tensor(
        make_shape(get<0>(problem_shape_MNKL), get<2>(problem_shape_MNKL), _1{})));
    using TensorB = decltype(make_identity_tensor(
        make_shape(get<1>(problem_shape_MNKL), get<2>(problem_shape_MNKL), _1{})));
    auto const all_tiles = make_coord(_, _, _);
    constexpr auto step_a = Step<_1, X, _1>{};
    constexpr auto step_b = Step<X, _1, _1>{};
    decltype(local_tile(TensorA{}(_, _, _0{}), blk_shape, all_tiles, step_a)) gA_mk{};
    decltype(local_tile(TensorB{}(_, _, _0{}), blk_shape, all_tiles, step_b)) gB_nk{};
    int current_batch = -1;
    while (work_tile_info.is_valid_tile) {
      int l_batch = int(work_tile_info.L_idx);
      if (l_batch != current_batch) {
        problem_shape_MNKL =
            append<4>(params.problem_shape.get_problem_shape(l_batch), _1{});
        auto const& [M, N, K, L] = problem_shape_MNKL;
        group_params = CollectiveMainloop::get_group_params(
            make_shape(M, N, K, _1{}), params.mainloop, l_batch);
        auto mA_mkl = make_identity_tensor(make_shape(M, K, _1{}));
        auto mB_nkl = make_identity_tensor(make_shape(N, K, _1{}));
        auto mA_mk = mA_mkl(_, _, _0{});
        auto mB_nk = mB_nkl(_, _, _0{});
        gA_mk = local_tile(mA_mk, blk_shape, all_tiles, step_a);
        gB_nk = local_tile(mB_nk, blk_shape, all_tiles, step_b);
        current_batch = l_batch;
      }

      auto const& [M, N, K, L] = problem_shape_MNKL;
      auto m_coord = idx2crd(work_tile_info.M_idx, shape<2>(gA_mk));
      auto n_coord = idx2crd(work_tile_info.N_idx, shape<2>(gB_nk));
      auto blk_coord = make_coord(m_coord, n_coord, _, current_batch);
      auto gA = gA_mk(_, _, m_coord, _);
      auto gB = gB_nk(_, _, n_coord, _);

      auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord);
      auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord);
      auto k_residue = int64_t(size(K)) - int64_t(size<1>(gA)) * size<2>(gA);
      auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

      auto k_tile_iter = hute::make_coord_iterator(shape<2>(gA));
      int const work_k_tile_count = size<2>(gA);

      clear(accumulators);
      if constexpr (is_same_v<DispatchPolicy, MainloopGfx938MlsMixedInput<
                                                  DispatchPolicy::Stages,
                                                  KernelGfx938MlsPtrArray>>) {
        collective_mma(
          accumulators,
          gA,
          gB,
          accumulators,
          k_tile_iter,
          work_k_tile_count,
          residue_mnk,
          thread_idx,
          smem_buf,
          group_params,
          make_coord(m_coord, n_coord, _, 0)
        );
      } else {
        collective_mma(
          accumulators,
          gA,
          gB,
          accumulators,
          k_tile_iter,
          work_k_tile_count,
          residue_mnk,
          thread_idx,
          smem_buf,
          group_params
        );
      }

      TileScheduler::template fixup<MaxThreadsPerBlock>(params.scheduler, work_tile_info, accumulators);
      
      // Epilogue and write to gD
      CollectiveEpilogue epilogue{params.epilogue};
      if (TileScheduler::compute_epilogue(work_tile_info)) {
        epilogue(
          problem_shape_MNKL,
          blk_shape,
          blk_coord,
          accumulators,
          tiled_mma,
          residue_mnk,
          thread_idx,
          smem_buf
        );
      }
      work_tile_info = fetch_next_work(work_tile_info, scheduler);
    }
  }

private:
  // Round up number of bytes to the nearest multiple of L2 cache line alignment
  HYTLASS_HOST_DEVICE
  static size_t
  round_up_to_l2_alignment(size_t bytes) {
    constexpr static size_t L2CacheLineSizeBytes = 128;
    return (bytes + L2CacheLineSizeBytes - 1) / L2CacheLineSizeBytes * L2CacheLineSizeBytes;
  }

  // Kernel helper function to get next work unit
  HYTLASS_DEVICE
  typename TileScheduler::WorkTileInfo
  fetch_next_work(
    typename TileScheduler::WorkTileInfo& work_tile_info,
    TileScheduler& scheduler) const {
    // Finish the current work tile before fetching another.
    if (scheduler.continue_current_work(work_tile_info)) {
      return work_tile_info;
    }

    // Get next work tile
    scheduler.advance_to_next_work();
    return scheduler.get_current_work();
  }
};

///////////////////////////////////////////////////////////////////////////////

} // namespace hytlass::gemm::kernel
