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

#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "hytlass/hytlass.h"
#include "hytlass/hip_host_adapter.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/tensor.hpp"
#include "hytlass/gemm/gemm_enumerated_types.h"
#include "hytlass/kernel_hardware_info.hpp"
#include "../collective/dispatch_policy.hpp"
#include "../moe_problem_shape.hpp"
#include "moe_tile_scheduler.hpp"
#include "hute/arch/util.hpp"

namespace hytlass::example::moe::kernel {

namespace detail {

template <class Component, class = void>
struct WarpIndependentWork : std::false_type {};

template <class Component>
struct WarpIndependentWork<
    Component, std::void_t<decltype(Component::kWorkIsWarpIndependent)>>
    : std::bool_constant<Component::kWorkIsWarpIndependent> {};

template <class Component, class = void>
struct SkipEmptyRows : std::false_type {};

template <class Component>
struct SkipEmptyRows<Component, std::void_t<decltype(Component::kSkipEmptyRows)>>
    : std::bool_constant<Component::kSkipEmptyRows> {};

}  // namespace detail


template <class ProblemShape_,
          class CollectiveMainloop_, class CollectiveEpilogue_,
          class TileSchedulerTag_>
class GemmUniversalBase {
 public:
  using ProblemShape = ProblemShape_;
  using CollectiveMainloop = CollectiveMainloop_;
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementA = typename CollectiveMainloop::ElementA;
  using ElementB = typename CollectiveMainloop::ElementB;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using StrideA = typename CollectiveMainloop::StrideA;
  using StrideB = typename CollectiveMainloop::StrideB;
  using StrideC = typename CollectiveEpilogue::StrideC;
  using StrideD = typename CollectiveEpilogue::StrideD;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ArchTag = typename DispatchPolicy::ArchTag;
  static_assert(hute::is_same_v<ArchTag, typename CollectiveEpilogue::DispatchPolicy::ArchTag>,
                "MoE mainloop and epilogue architectures must agree.");
  using TileShape = typename CollectiveMainloop::TileShape;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using TileSchedulerTag = TileSchedulerTag_;
  using TileScheduler = typename detail::TileSchedulerSelector<
      TileSchedulerTag, ArchTag, TileShape, ClusterShape, ProblemShape>::Scheduler;
  static_assert(is_moe_problem_shape_v<ProblemShape>, "Select a static MoE ProblemShape.");
  using TiledMma = typename CollectiveMainloop::TiledMma;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = decltype(CollectiveMainloop::to_underlying_arguments(
      std::declval<ProblemShape const&>(),
      std::declval<MainloopArguments const&>(), nullptr));
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;
  struct Arguments {
    hytlass::gemm::GemmUniversalMode mode = hytlass::gemm::GemmUniversalMode::kGrouped;
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    hytlass::KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
  };
  struct Params {
    // Raster holes can return from the scheduler header before fetching any
    // input/output binding. Keep it at the front of the kernel argument block.
    TileSchedulerParams scheduler;
    ProblemShape problem_shape;
    MainloopParams mainloop;
    EpilogueParams epilogue;
  };
  // The epilogue reuses the tensor arena after the mainloop retires.
  using EpilogueStorage = typename CollectiveEpilogue::SharedStorage;
  struct SharedStorage {
    union TensorStorage {
      typename CollectiveMainloop::SharedStorage mainloop;
      EpilogueStorage epilogue;
    } tensors;
    [[no_unique_address]] typename TileScheduler::SharedStorage scheduler;
  };
  static constexpr bool HasSharedStorage =
      !std::is_empty_v<typename CollectiveMainloop::SharedStorage> ||
      !std::is_empty_v<EpilogueStorage> ||
      !std::is_empty_v<typename TileScheduler::SharedStorage>;
  static constexpr size_t SharedStorageSize = HasSharedStorage ? sizeof(SharedStorage) : 0;
  static constexpr size_t SharedStorageAlignment = alignof(SharedStorage);
  static constexpr int kThreadCount = CollectiveMainloop::kThreadCount;
  static constexpr int MaxThreadsPerBlock = kThreadCount;
  static constexpr int MinBlocksPerMultiprocessor = 1;
  static_assert(SharedStorageSize <= 65536,
                "MoE combined shared storage exceeds 65536 bytes.");
  static_assert(kThreadCount <= 1024,
                "MoE combined thread count exceeds 1024.");
  static_assert(CollectiveMainloop::template SupportsProblemShape<ProblemShape> &&
                    CollectiveEpilogue::template SupportsProblemShape<ProblemShape>,
                "The selected components do not support this ProblemShape.");
  static_assert(hute::is_same_v<TileShape, typename CollectiveEpilogue::TileShape>,
                "Mainloop and Epilogue must use the same logical tile.");
  // Host-only: can this compiled kernel execute these Arguments? It reads no
  // device memory, launches nothing and is not called by initialize/update.
  static hytlass::Status can_implement(Arguments const& args) {
    if (args.mode != hytlass::gemm::GemmUniversalMode::kGrouped)
      return hytlass::Status::kErrorNotSupported;
    auto status = args.problem_shape.can_implement();
    if (status != hytlass::Status::kSuccess) return status;
    status = TileScheduler::can_implement(args.problem_shape, args.scheduler);
    if (status != hytlass::Status::kSuccess) return status;
    status = CollectiveMainloop::can_implement(args.problem_shape, args.mainloop);
    if (status != hytlass::Status::kSuccess) return status;
    status = CollectiveEpilogue::can_implement(args.problem_shape, args.epilogue);
    if (status != hytlass::Status::kSuccess) return status;
    // Mainloop and epilogue must use zero workspace.
    if (CollectiveMainloop::get_workspace_size(args.problem_shape, args.mainloop) != 0 ||
        CollectiveEpilogue::get_workspace_size(args.problem_shape, args.epilogue) != 0)
      return hytlass::Status::kErrorNotSupported;
    hytlass::KernelHardwareInfo hardware;
    return resolve_hardware(args, hardware, true);
  }
  static size_t get_workspace_size(Arguments const& args) {
    size_t workspace_size = 0;
    workspace_size += TileScheduler::get_workspace_size(args.problem_shape, args.scheduler);
    return workspace_size;
  }
  static hytlass::Status initialize_workspace(Arguments const& args,
                                              void* workspace = nullptr,
                                              hipStream_t stream = nullptr,
                                              hytlass::HipHostAdapter* = nullptr) {
    if (CollectiveMainloop::get_workspace_size(args.problem_shape, args.mainloop) != 0 ||
        CollectiveEpilogue::get_workspace_size(args.problem_shape, args.epilogue) != 0)
      return hytlass::Status::kErrorNotSupported;
    hytlass::KernelHardwareInfo hardware;
    auto status = resolve_hardware(args, hardware, true);
    if (status != hytlass::Status::kSuccess) return status;
    status = CollectiveMainloop::initialize_workspace(
        args.problem_shape, args.mainloop,
        workspace, stream);
    if (status != hytlass::Status::kSuccess) return status;
    status = CollectiveEpilogue::initialize_workspace(
        args.problem_shape, args.epilogue,
        workspace, stream);
    if (status != hytlass::Status::kSuccess) return status;
    return TileScheduler::initialize_workspace(
        args.problem_shape, args.scheduler,
        workspace, stream);
  }
  static Params to_underlying_arguments(Arguments const& args, void* workspace) {
    auto const hardware = resolved_hardware(args);
    // Preserve component lowering order independently of the argument layout.
    auto problem = args.problem_shape.to_underlying_arguments();
    auto mainloop = CollectiveMainloop::to_underlying_arguments(
        args.problem_shape, args.mainloop, workspace);
    auto epilogue = CollectiveEpilogue::to_underlying_arguments(
        args.problem_shape, args.epilogue, workspace);
    auto scheduler = TileScheduler::to_underlying_arguments(
        args.problem_shape, args.scheduler, hardware,
        workspace);
    return {std::move(scheduler), std::move(problem),
            std::move(mainloop), std::move(epilogue)};
  }
  static std::array<int64_t, 3> get_grid_dims(Arguments const& args) {
    return grid_dims(args, resolved_hardware(args));
  }
  static dim3 get_grid_shape(Arguments const& args) {
    auto const dims = get_grid_dims(args);
    return dim3(uint32_t(dims[0]), uint32_t(dims[1]), uint32_t(dims[2]));
  }
  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::get_grid_shape(params.scheduler);
  }
  static dim3 get_block_shape() { return dim3(kThreadCount); }
  HUTE_HOST_DEVICE static OperandPath active_path(Params const& params) {
    auto const& problem = params.problem_shape;
    if (!CollectiveMainloop::is_regular_access_problem(problem, params.mainloop)) {
      return OperandPath::GuardedAccess;
    }
    return OperandPath::RegularAccess;
  }


 protected:
  // The generic wrapper declares char[], whose IR alignment is only one.
  // Bind the same dynamic segment with the alignment required by this type.
  // The Adapter still allocates exactly SharedStorageSize bytes; no padding
  // or code-entry alignment is introduced here.
  HUTE_DEVICE static char* aligned_shared_storage() {
    extern __shared__ __align__(SharedStorageAlignment) char moe_shared_storage[];
    return moe_shared_storage;
  }

  template <class Inputs>
  HUTE_DEVICE static auto slice_cta_inputs(Inputs const& inputs, const WorkTile& work) {
    using namespace hute;
    auto coord = make_coord(work.tile_m, work.tile_n, _);
    return make_tuple(local_tile(get<0>(inputs), TileShape{}, coord, Step<_1, X, _1>{}),
                      local_tile(get<1>(inputs), TileShape{}, coord, Step<X, _1, _1>{}));
  }

 private:
  static hytlass::KernelHardwareInfo resolved_hardware(Arguments const& args) {
    hytlass::KernelHardwareInfo hardware;
    if (resolve_hardware(args, hardware, false) != hytlass::Status::kSuccess)
      throw std::runtime_error("MoE Kernel hardware information is unavailable");
    return hardware;
  }

  static std::array<int64_t, 3> grid_dims(
      Arguments const& args, hytlass::KernelHardwareInfo const& hardware) {
    return TileScheduler::get_grid_dims(args.problem_shape, args.scheduler, hardware);
  }

  // Host hardware resolution belongs to the Kernel. Positive CU information
  // is used as supplied; only missing persistent resources need completion.
  static hytlass::Status resolve_hardware(
      Arguments const& args, hytlass::KernelHardwareInfo& hardware,
      bool validate_resources) {
    hardware = args.hw_info;
    bool const needs_cu = TileScheduler::kIsPersistent && hardware.sm_count <= 0;
    if (!validate_resources && !needs_cu) return hytlass::Status::kSuccess;
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&properties, device) != hipSuccess)
      return hytlass::Status::kErrorInternal;
    if (needs_cu) {
      if (properties.multiProcessorCount <= 0)
        return hytlass::Status::kErrorInvalidProblem;
      hardware.device_id = device;
      hardware.sm_count = properties.multiProcessorCount;
    }
    if (validate_resources) {
      if (kThreadCount > properties.maxThreadsPerBlock ||
          kThreadCount > properties.maxThreadsDim[0] ||
          SharedStorageSize > properties.sharedMemPerBlock)
        return hytlass::Status::kErrorNotSupported;
      auto const dims = grid_dims(args, hardware);
      for (int i = 0; i < 3; ++i) {
        if (dims[i] < 0) return hytlass::Status::kErrorInvalidProblem;
        if (dims[i] > properties.maxGridSize[i])
          return hytlass::Status::kErrorNotSupported;
      }
    }
    return hytlass::Status::kSuccess;
  }


};

template <class ProblemShape_, class Mainloop_, class Epilogue_,
          class Scheduler_>
class GemmUniversalSync
    : public GemmUniversalBase<ProblemShape_, Mainloop_, Epilogue_, Scheduler_> {
 public:
  using Base = GemmUniversalBase<ProblemShape_, Mainloop_, Epilogue_, Scheduler_>;
  using CollectiveMainloop = Mainloop_;
  using CollectiveEpilogue = Epilogue_;
  using typename Base::TileScheduler;
  using typename Base::ProblemShape;
  using typename Base::Params;
  using typename Base::TiledMma;
  using typename Base::TileShape;
  using typename Base::SharedStorage;
  using Base::slice_cta_inputs;
  static_assert(!CollectiveEpilogue::kRequiresProducerHandoff,
                "Epilogue producer-handoff requirement does not match Schedule.");
  HUTE_DEVICE void operator()(Params const& params, char* shared_memory) {
    run(params, shared_memory);
  }

 private:
  HUTE_DEVICE void run(Params const& __restrict__ params, char* shared_memory) {
    using namespace hute;
    decltype(auto) problem =
        params.problem_shape.make_execution_problem();
    struct Empty {};
    std::conditional_t<Base::HasSharedStorage, Empty, SharedStorage> fallback;
    SharedStorage& shared = [&]() -> SharedStorage& {
      if constexpr (Base::HasSharedStorage) {
        return *reinterpret_cast<SharedStorage*>(Base::aligned_shared_storage());
      } else {
        return fallback;
      }
    }();
    int const thread_index = int(threadIdx.x);
    TileScheduler scheduler{params.scheduler, shared.scheduler, thread_index};
    auto execute_work = [&](WorkTile const& work) {
      // The scheduler's sole WorkTile has already passed is_valid(). Empty
      // work needs no operand-path selection or Collective parameter binding.
      if (Base::active_path(params) == OperandPath::RegularAccess)
        execute_tile<OperandPath::RegularAccess>(
            params, problem, shared, thread_index, work);
      else
        execute_tile<OperandPath::GuardedAccess>(
            params, problem, shared, thread_index, work);
    };
    if constexpr (TileScheduler::kIsPersistent) {
      while (true) {
        WorkTile const work = scheduler.get_current_work(problem);
        if (!work.is_valid()) break;
        execute_work(work);
        scheduler.advance_to_next_work();
      }
    } else {
      WorkTile const work = scheduler.get_current_work(problem);
      if constexpr (TileScheduler::kIsSingleWork) {
        if (!work.is_valid()) return;
      }
      execute_work(work);
    }
  }

  // A private Kernel execution helper borrows the same problem, arena and
  // WorkTile. Mainloop/Epilogue retain all operand and notification state.
  template <OperandPath Path, class ExecutionProblem>
  HUTE_DEVICE static void execute_tile(
      Params const& __restrict__ params, ExecutionProblem const& problem,
      SharedStorage& shared, int thread_index, WorkTile const& work) {
    using namespace hute;
    TiledMma tiled_mma;
    auto accumulator = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
    clear(accumulator);
    // Block indices and uniform metadata loads supply the work coordinates.
    auto problem_mnkl = make_shape(work.capacity, problem.n, problem.k, _1{});
    auto block_coord = make_coord(work.tile_m, work.tile_n, _, int32_t(0));
    constexpr int BK = hute::size<2>(TileShape{});
    int64_t const logical_k = problem.k;
    int32_t const k_tile_count = int32_t(hute::ceil_div(uint64_t(logical_k), uint64_t(BK)));
    auto residue_mnk = make_tuple(work.valid_rows, work.valid_cols, logical_k - int64_t(BK) * k_tile_count);
    auto compute = [&] {
      if constexpr (detail::SkipEmptyRows<CollectiveMainloop>::value) {
        if (work.valid_rows == 0) return;
      }
      CollectiveMainloop collective_mma;
      auto inputs = collective_mma.make_inputs(problem, params.mainloop, work);
      auto sliced = slice_cta_inputs(inputs, work);
      collective_mma.template operator()<Path>(
          accumulator, get<0>(sliced), get<1>(sliced), work, logical_k, k_tile_count,
          thread_index, shared.tensors.mainloop);
    };
    if constexpr (CollectiveEpilogue::kPreloadsOutput) {
      auto output_binding = CollectiveEpilogue::template bind_output<ProblemShape>(
          params.epilogue, work);
      auto execution = CollectiveEpilogue::preload(
          output_binding, problem_mnkl, TileShape{}, block_coord, tiled_mma,
          residue_mnk, thread_index);
      compute();
      execution(problem_mnkl, TileShape{}, block_coord, accumulator,
                tiled_mma, residue_mnk, thread_index, shared.tensors.epilogue);
    } else if constexpr (Path == OperandPath::RegularAccess) {
      // Regular keeps its work's output binding alive through the Mainloop
      // to preserve the register lifetimes of its output address state.
      auto output_binding = CollectiveEpilogue::template bind_output<ProblemShape>(
          params.epilogue, work);
      CollectiveEpilogue epilogue{output_binding};
      compute();
      epilogue(problem_mnkl, TileShape{}, block_coord, accumulator,
               tiled_mma, residue_mnk, thread_index, shared.tensors.epilogue);
    } else {
      compute();
      auto output_binding = CollectiveEpilogue::template bind_output<ProblemShape>(
          params.epilogue, work);
      CollectiveEpilogue epilogue{output_binding};
      epilogue(problem_mnkl, TileShape{}, block_coord, accumulator,
               tiled_mma, residue_mnk, thread_index, shared.tensors.epilogue);
    }
    // Independent warp work has disjoint output ownership and no shared
    // publication. Other compositions drain stores/LDS before CTA reuse.
    if constexpr (!(TileScheduler::kIsPersistent &&
                    detail::WarpIndependentWork<CollectiveMainloop>::value &&
                    detail::WarpIndependentWork<CollectiveEpilogue>::value &&
                    detail::WarpIndependentWork<TileScheduler>::value &&
                    !Base::HasSharedStorage)) {
      wait_vmcnt<0>();
      wait_lgkmcnt<0>();
      s_barrier();
    }
  }

};

template <class ProblemShape_, class Mainloop_, class Epilogue_,
          class Scheduler_>
class GemmUniversalWarpSpecialized
    : public GemmUniversalBase<ProblemShape_, Mainloop_, Epilogue_, Scheduler_> {
 public:
  using Base = GemmUniversalBase<ProblemShape_, Mainloop_, Epilogue_, Scheduler_>;
  using CollectiveMainloop = Mainloop_;
  using CollectiveEpilogue = Epilogue_;
  using typename Base::TileScheduler;
  using typename Base::ProblemShape;
  using typename Base::Params;
  using typename Base::TiledMma;
  using typename Base::TileShape;
  using typename Base::SharedStorage;
  using Base::slice_cta_inputs;
  static_assert(CollectiveEpilogue::kRequiresProducerHandoff,
                "Epilogue producer-handoff requirement does not match Schedule.");
  HUTE_DEVICE void operator()(Params const& params, char* shared_memory) {
    if (Base::active_path(params) == OperandPath::RegularAccess)
      run<OperandPath::RegularAccess>(params, shared_memory);
    else
      run<OperandPath::GuardedAccess>(params, shared_memory);
  }

 private:
  template <OperandPath Path>
  HUTE_DEVICE void run(Params const& __restrict__ params, char* shared_memory) {
    using namespace hute;
    decltype(auto) problem =
        params.problem_shape.make_execution_problem();
    struct Empty {};
    std::conditional_t<Base::HasSharedStorage, Empty, SharedStorage> fallback;
    SharedStorage& shared = [&]() -> SharedStorage& {
      if constexpr (Base::HasSharedStorage) {
        return *reinterpret_cast<SharedStorage*>(Base::aligned_shared_storage());
      } else {
        return fallback;
      }
    }();
    int const thread_index = int(threadIdx.x);
    TiledMma tiled_mma;
    TileScheduler scheduler{params.scheduler, shared.scheduler, thread_index};
    auto execute_work = [&](WorkTile const& work) {
      // All roles observe one work. Only consumers own MMA fragments.
      CollectiveMainloop collective_mma;
      collective_mma.initialize_pipeline(shared.tensors.mainloop, thread_index);
      auto inputs = collective_mma.make_inputs(
          problem, params.mainloop, work);
      auto sliced = slice_cta_inputs(inputs, work);
      constexpr int BK = hute::size<2>(TileShape{});
      int64_t const logical_k = problem.k;
      int32_t const k_tile_count = int32_t(hute::ceil_div(uint64_t(logical_k), uint64_t(BK)));
      if (thread_index < CollectiveMainloop::ProducerThreads) {
        typename CollectiveMainloop::ProducerState state{};
        collective_mma.template producer<Path>(
            get<0>(sliced), work, logical_k, k_tile_count, thread_index, state,
            shared.tensors.mainloop);
        collective_mma.producer_tail(state, shared.tensors.mainloop, thread_index);
        // Output addresses become live only after producer A retirement.
        auto output_binding =
            CollectiveEpilogue::template bind_output<ProblemShape>(
                params.epilogue, work);
        auto retired = CollectiveMainloop::get_retired_output_storage(
            shared.tensors.mainloop, problem.k);
        auto handoff = CollectiveEpilogue::bind_shared_output(retired);
        CollectiveEpilogue::publish_output_inputs(
            output_binding, work, handoff, thread_index,
            Int<CollectiveMainloop::ProducerThreads>{});
      } else {
        int const consumer_thread_index =
            thread_index - CollectiveMainloop::ProducerThreads;
        auto accumulator =
            partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
        clear(accumulator);
        typename CollectiveMainloop::ConsumerState state{};
        collective_mma.template consumer<Path>(
            accumulator, get<1>(sliced), work, logical_k, k_tile_count,
            thread_index, state, shared.tensors.mainloop);
        collective_mma.consumer_tail(accumulator, state, shared.tensors.mainloop,
                                     thread_index);
        // Keep consumer scale/output state out of the MMA live interval.
        auto output_binding =
            CollectiveEpilogue::template bind_output<ProblemShape>(
                params.epilogue, work);
        auto retired = CollectiveMainloop::get_retired_output_storage(
            shared.tensors.mainloop, problem.k);
        auto handoff = CollectiveEpilogue::bind_shared_output(retired);
        auto consumer_output =
            CollectiveEpilogue::template bind_consumer_output<TiledMma>(
                output_binding, handoff, consumer_thread_index);
        CollectiveEpilogue epilogue{consumer_output};
        auto problem_mnkl =
            make_shape(work.capacity, problem.n, problem.k, _1{});
        auto block_coord =
            make_coord(work.tile_m, work.tile_n, _, int32_t(0));
        epilogue(problem_mnkl, TileShape{}, block_coord, accumulator,
                 tiled_mma, make_tuple(work.valid_rows, work.valid_cols, logical_k - int64_t(BK) * k_tile_count), consumer_thread_index,
                 shared.tensors.epilogue);
      }
      // All roles release output arenas before another work can load A.
      wait_vmcnt<0>();
      wait_lgkmcnt<0>();
      s_barrier();
    };
    if constexpr (TileScheduler::kIsPersistent) {
      while (true) {
        WorkTile const work = scheduler.get_current_work(problem);
        if (!work.is_valid()) break;
        execute_work(work);
        scheduler.advance_to_next_work();
      }
    } else {
      WorkTile const work = scheduler.get_current_work(problem);
      if constexpr (TileScheduler::kIsSingleWork) {
        if (!work.is_valid()) return;
      }
      execute_work(work);
    }
  }

};

namespace detail {

template <class Schedule, class Problem, class Mainloop, class Epilogue, class Scheduler>
struct GemmScheduleSelector {
  static_assert(std::is_base_of_v<moe::collective::KernelSyncSchedule, Schedule> ||
                    std::is_base_of_v<moe::collective::KernelProducerConsumerSchedule, Schedule>,
                "Unsupported MoE Kernel Schedule.");
  using type = std::conditional_t<
      std::is_base_of_v<moe::collective::KernelProducerConsumerSchedule, Schedule>,
      GemmUniversalWarpSpecialized<Problem, Mainloop, Epilogue, Scheduler>,
      GemmUniversalSync<Problem, Mainloop, Epilogue, Scheduler>>;
};

}  // namespace detail

// The public entry remains four parameters; Schedule selects execution once.
template <class ProblemShape, class CollectiveMainloop,
          class CollectiveEpilogue, class TileSchedulerTag>
class GemmUniversal
    : public detail::GemmScheduleSelector<
          typename CollectiveMainloop::DispatchPolicy::Schedule, ProblemShape,
          CollectiveMainloop, CollectiveEpilogue, TileSchedulerTag>::type {};

}  // namespace hytlass::example::moe::kernel
