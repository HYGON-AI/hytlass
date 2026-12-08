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

#include "hute/tensor.hpp"

#include "hip/hip_runtime_api.h"
#include "hytlass/device_kernel.h"
#include "hytlass/hip_host_adapter.hpp"
#include "hytlass/hytlass.h"

namespace hytlass::gemm::device {

namespace detail {

template <class Kernel>
__global__ void
__attribute__((
    amdgpu_flat_work_group_size(1, Kernel::MaxThreadsPerBlock),
    amdgpu_waves_per_eu(1, 1)))
device_kernel_gfx938_warpspecialized(typename Kernel::Params params)
{
  extern __shared__ char smem[];
  Kernel{}.template run<false, false, false>(params, smem);
}

template <class Kernel>
__global__ void
__attribute__((
    amdgpu_flat_work_group_size(1, Kernel::MaxThreadsPerBlock),
    amdgpu_waves_per_eu(1, 1)))
device_kernel_gfx938_warpspecialized_aligned(typename Kernel::Params params)
{
  extern __shared__ char smem[];
  Kernel{}.template run<true, true, true>(params, smem);
}

template <class Kernel>
__global__ void
__attribute__((
    amdgpu_flat_work_group_size(1, Kernel::MaxThreadsPerBlock),
    amdgpu_waves_per_eu(1, 1)))
device_kernel_gfx938_warpspecialized_aligned_mainloop(
    typename Kernel::Params params)
{
  extern __shared__ char smem[];
  Kernel{}.template run<true, true, false>(params, smem);
}

template <class Kernel, bool Aligned, bool FullOutput>
__global__ void
__attribute__((
    amdgpu_flat_work_group_size(1, Kernel::MaxThreadsPerBlock),
    amdgpu_waves_per_eu(1, 1)))
device_kernel_gfx938_warpspecialized_identity(typename Kernel::Params params)
{
  extern __shared__ char smem[];
  Kernel{}.template run<Aligned, Aligned, FullOutput, true>(params, smem);
}

} // namespace detail

template <class GemmKernel_, class Enable = void>
class GemmUniversalAdapterWarpSpecialized {
public:
  using GemmKernel = GemmKernel_;
  using Arguments = typename GemmKernel::Arguments;
  using Params = typename GemmKernel::Params;

  static constexpr int kAlignmentA = GemmKernel::kAlignmentA;
  static constexpr int kAlignmentB = GemmKernel::kAlignmentB;
  static constexpr int kAlignmentC = GemmKernel::kAlignmentC;
  static constexpr int kAlignmentD = GemmKernel::kAlignmentD;

  Params const&
  params() const
  {
    return params_;
  }

  static hytlass::Status
  can_implement(Arguments const& args)
  {
    return GemmKernel::can_implement(args)
        ? hytlass::Status::kSuccess
        : hytlass::Status::kInvalid;
  }

  static size_t
  get_workspace_size(Arguments const& args)
  {
    return GemmKernel::get_workspace_size(args);
  }

  static dim3
  get_grid_shape(Arguments const& args, void* workspace = nullptr)
  {
    if (can_implement(args) != hytlass::Status::kSuccess) {
      return dim3(0, 0, 0);
    }
    return GemmKernel::get_grid_shape(
        GemmKernel::to_underlying_arguments(args, workspace));
  }

  static dim3
  get_grid_shape(Params const& params)
  {
    return GemmKernel::get_grid_shape(params);
  }

  static int
  maximum_active_blocks(int = -1)
  {
    int blocks = 0;
    hipError_t const result = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        detail::device_kernel_gfx938_warpspecialized_aligned<GemmKernel>,
        GemmKernel::MaxThreadsPerBlock,
        GemmKernel::SharedStorageSize);
    return result == hipSuccess ? blocks : 0;
  }

  hytlass::Status
  initialize(
      Arguments const& args,
      void* workspace = nullptr,
      hipStream_t stream = nullptr,
      HipHostAdapter* hip_adapter = nullptr)
  {
    hytlass::Status status = can_implement(args);
    if (status != hytlass::Status::kSuccess) {
      return status;
    }
    status = GemmKernel::initialize_workspace(
        args, workspace, stream, hip_adapter);
    if (status != hytlass::Status::kSuccess) {
      return status;
    }
    params_ = GemmKernel::to_underlying_arguments(args, workspace);
    hipError_t const result = hipFuncSetAttribute(
        reinterpret_cast<void const*>(
            detail::device_kernel_gfx938_warpspecialized<GemmKernel>),
        hipFuncAttributeMaxDynamicSharedMemorySize,
        GemmKernel::SharedStorageSize);
    hipError_t const aligned_result = hipFuncSetAttribute(
        reinterpret_cast<void const*>(
            detail::device_kernel_gfx938_warpspecialized_aligned<GemmKernel>),
        hipFuncAttributeMaxDynamicSharedMemorySize,
        GemmKernel::SharedStorageSize);
    hipError_t const aligned_mainloop_result = hipFuncSetAttribute(
        reinterpret_cast<void const*>(
            detail::
                device_kernel_gfx938_warpspecialized_aligned_mainloop<
                    GemmKernel>),
        hipFuncAttributeMaxDynamicSharedMemorySize,
        GemmKernel::SharedStorageSize);
    hipError_t const identity_result = hipFuncSetAttribute(
        reinterpret_cast<void const*>(detail::device_kernel_gfx938_warpspecialized_identity<GemmKernel,false,false>),
        hipFuncAttributeMaxDynamicSharedMemorySize,GemmKernel::SharedStorageSize);
    hipError_t const identity_aligned_result = hipFuncSetAttribute(
        reinterpret_cast<void const*>(detail::device_kernel_gfx938_warpspecialized_identity<GemmKernel,true,true>),
        hipFuncAttributeMaxDynamicSharedMemorySize,GemmKernel::SharedStorageSize);
    hipError_t const identity_mainloop_result = hipFuncSetAttribute(
        reinterpret_cast<void const*>(detail::device_kernel_gfx938_warpspecialized_identity<GemmKernel,true,false>),
        hipFuncAttributeMaxDynamicSharedMemorySize,GemmKernel::SharedStorageSize);
    return result == hipSuccess && aligned_result == hipSuccess &&
            aligned_mainloop_result == hipSuccess && identity_result == hipSuccess &&
            identity_aligned_result == hipSuccess && identity_mainloop_result == hipSuccess
        ? hytlass::Status::kSuccess
        : hytlass::Status::kErrorInternal;
  }

  hytlass::Status
  update(Arguments const& args, void* workspace = nullptr)
  {
    hytlass::Status const status = can_implement(args);
    if (status != hytlass::Status::kSuccess) {
      return status;
    }
    params_ = GemmKernel::to_underlying_arguments(args, workspace);
    return hytlass::Status::kSuccess;
  }

  static hytlass::Status
  run(
      Params& params,
      hipStream_t stream = nullptr,
      HipHostAdapter* = nullptr)
  {
    bool const use_aligned_mainloop =
        GemmKernel::has_trivial_scheduler(params) &&
        GemmKernel::has_aligned_mainloop_access(params);
    bool const use_full_output = GemmKernel::has_full_output_tiles(params);
    dim3 const grid = use_aligned_mainloop
        ? GemmKernel::get_aligned_grid_shape(params)
        : GemmKernel::get_grid_shape(params);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) {
      return hytlass::Status::kSuccess;
    }
    bool const identity_epilogue = GemmKernel::has_identity_epilogue(params);
    if (identity_epilogue) {
      if (use_aligned_mainloop && use_full_output) {
        detail::device_kernel_gfx938_warpspecialized_identity<GemmKernel,true,true>
            <<<grid,GemmKernel::get_block_shape(),GemmKernel::SharedStorageSize,stream>>>(params);
      } else if (use_aligned_mainloop) {
        detail::device_kernel_gfx938_warpspecialized_identity<GemmKernel,true,false>
            <<<grid,GemmKernel::get_block_shape(),GemmKernel::SharedStorageSize,stream>>>(params);
      } else {
        detail::device_kernel_gfx938_warpspecialized_identity<GemmKernel,false,false>
            <<<grid,GemmKernel::get_block_shape(),GemmKernel::SharedStorageSize,stream>>>(params);
      }
    } else if (use_aligned_mainloop && use_full_output) {
      detail::device_kernel_gfx938_warpspecialized_aligned<GemmKernel>
          <<<grid,
             GemmKernel::get_block_shape(),
             GemmKernel::SharedStorageSize,
             stream>>>(params);
    } else if (use_aligned_mainloop) {
      detail::device_kernel_gfx938_warpspecialized_aligned_mainloop<
          GemmKernel>
          <<<grid,
             GemmKernel::get_block_shape(),
             GemmKernel::SharedStorageSize,
             stream>>>(params);
    } else {
      detail::device_kernel_gfx938_warpspecialized<GemmKernel>
          <<<grid,
             GemmKernel::get_block_shape(),
             GemmKernel::SharedStorageSize,
             stream>>>(params);

    }
    return hipGetLastError() == hipSuccess
        ? hytlass::Status::kSuccess
        : hytlass::Status::kErrorInternal;
  }

  hytlass::Status
  run(
      Arguments const& args,
      void* workspace = nullptr,
      hipStream_t stream = nullptr,
      HipHostAdapter* hip_adapter = nullptr)
  {
    hytlass::Status const status = initialize(
        args, workspace, stream, hip_adapter);
    return status == hytlass::Status::kSuccess
        ? run(params_, stream, hip_adapter)
        : status;
  }

  hytlass::Status
  operator()(
      Arguments const& args,
      void* workspace = nullptr,
      hipStream_t stream = nullptr,
      HipHostAdapter* hip_adapter = nullptr)
  {
    return run(args, workspace, stream, hip_adapter);
  }

  hytlass::Status
  run(
      hipStream_t stream = nullptr,
      HipHostAdapter* hip_adapter = nullptr)
  {
    return run(params_, stream, hip_adapter);
  }

  hytlass::Status
  operator()(
      hipStream_t stream = nullptr,
      HipHostAdapter* hip_adapter = nullptr)
  {
    return run(params_, stream, hip_adapter);
  }

private:
  Params params_{};
};

} // namespace hytlass::gemm::device
