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

#include "../kernel/moe_gemm_kernel.hpp"
#include "hytlass/device_kernel.h"
#include "hytlass/hip_host_adapter.hpp"
#include "hytlass/hytlass.h"

namespace hytlass::example::moe::device {

// Allocation capacity, device/stream ordering and external function handles
// belong to the caller. Only the lowered kernel parameters persist here.
template <class GemmKernel_>
class GemmUniversalAdapter {
 public:
  using GemmKernel = GemmKernel_;
  using Arguments = typename GemmKernel::Arguments;
  using Params = typename GemmKernel::Params;
  using Status = hytlass::Status;

  Params const& params() const { return params_; }
  static Status can_implement(Arguments const& args) {
    return GemmKernel::can_implement(args);
  }
  static size_t get_workspace_size(Arguments const& args) {
    return GemmKernel::get_workspace_size(args);
  }
  static dim3 get_grid_shape(Arguments const& args, void* workspace = nullptr) {
    return GemmKernel::get_grid_shape(
        GemmKernel::to_underlying_arguments(args, workspace));
  }
  static dim3 get_grid_shape(Params const& params) {
    return GemmKernel::get_grid_shape(params);
  }
  Status initialize(Arguments const& args, void* workspace = nullptr,
                    hipStream_t stream = nullptr,
                    hytlass::HipHostAdapter* hip_adapter = nullptr) {
    auto status =
        GemmKernel::initialize_workspace(args, workspace, stream, hip_adapter);
    if (status != Status::kSuccess) return status;
    params_ = GemmKernel::to_underlying_arguments(args, workspace);
    if constexpr (HYTLASS_ENABLE_HIP_HOST_ADAPTER) {
      return hip_adapter ? Status::kSuccess : Status::kErrorInternal;
    } else {
      if (hip_adapter) return Status::kErrorNotSupported;
      if constexpr (GemmKernel::SharedStorageSize >= (48 << 10)) {
        if (hipFuncSetAttribute(reinterpret_cast<void const*>(
                                    hytlass::device_kernel<GemmKernel>),
                                hipFuncAttributeMaxDynamicSharedMemorySize,
                                int(GemmKernel::SharedStorageSize)) !=
            hipSuccess) {
          (void)hipGetLastError();
          return Status::kErrorInternal;
        }
      }
      return Status::kSuccess;
    }
  }
  // Conversion only: no initializer or signal reset, and no implicit reuse.
  Status update(Arguments const& args, void* workspace = nullptr) {
    if (get_workspace_size(args) > 0 && workspace == nullptr)
      return Status::kErrorWorkspaceNull;
    params_ = GemmKernel::to_underlying_arguments(args, workspace);
    return Status::kSuccess;
  }
  static Status run(Params& params, hipStream_t stream = nullptr,
                    hytlass::HipHostAdapter* hip_adapter = nullptr) {
    auto const grid = GemmKernel::get_grid_shape(params);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return Status::kSuccess;
    auto const block = GemmKernel::get_block_shape();
    auto const smem = GemmKernel::SharedStorageSize;
    Status result = Status::kSuccess;
    if constexpr (HYTLASS_ENABLE_HIP_HOST_ADAPTER) {
      if (!hip_adapter) return Status::kErrorInternal;
      void* kernel_params[] = {&params};
      result = hip_adapter->launch(grid, block, smem, stream, kernel_params, 0);
    } else {
      if (hip_adapter) return Status::kErrorNotSupported;
      hytlass::device_kernel<GemmKernel><<<grid, block, smem, stream>>>(params);
    }
    auto const launch_error = hipGetLastError();
    if (result != Status::kSuccess) return result;
    return launch_error == hipSuccess ? Status::kSuccess
                                      : Status::kErrorInternal;
  }
  Status run(Arguments const& args, void* workspace = nullptr,
             hipStream_t stream = nullptr,
             hytlass::HipHostAdapter* hip_adapter = nullptr) {
    auto const status = initialize(args, workspace, stream, hip_adapter);
    return status == Status::kSuccess ? run(params_, stream, hip_adapter)
                                      : status;
  }
  Status run(hipStream_t stream = nullptr,
             hytlass::HipHostAdapter* hip_adapter = nullptr) {
    return run(params_, stream, hip_adapter);
  }
  Status operator()(Arguments const& args, void* workspace = nullptr,
                    hipStream_t stream = nullptr,
                    hytlass::HipHostAdapter* hip_adapter = nullptr) {
    return run(args, workspace, stream, hip_adapter);
  }
  Status operator()(hipStream_t stream = nullptr,
                    hytlass::HipHostAdapter* hip_adapter = nullptr) {
    return run(params_, stream, hip_adapter);
  }

 private:
  Params params_{};
};

}  // namespace hytlass::example::moe::device
