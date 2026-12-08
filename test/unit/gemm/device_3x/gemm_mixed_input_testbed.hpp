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

#include <cstdint>
#include <type_traits>
#include <vector>

#include "gemm_testbed_3x.hpp"
#include "hytlass/util/device_memory.h"

namespace test::gemm::device::detail {

template <class Gemm>
using GemmMainloop = typename Gemm::GemmKernel::CollectiveMainloop;

template <class Schedule, class Gemm, class ElementA, class ElementB>
struct HostCollectiveMainloop<
    Schedule, Gemm, ElementA, ElementB,
    std::void_t<decltype(GemmMainloop<Gemm>::KernelConversionMode)>>
    : HostCollectiveMainloop<Schedule, Gemm, ElementA, ElementB,
                             std::false_type> {
  using Base = HostCollectiveMainloop<Schedule, Gemm, ElementA, ElementB,
                                      std::false_type>;
  using Mainloop = GemmMainloop<Gemm>;
  using typename Base::Arguments;
  using typename Base::ElementAccumulator;
  using typename Base::ProblemShapeType;
  using Base::Base;

  using MmaElementA = typename Mainloop::TiledMma::ValTypeA;
  using MmaElementB = typename Mainloop::TiledMma::ValTypeB;
  using Scale = std::conditional_t<Mainloop::kHasScale,
                                   typename Mainloop::ElementScale, float>;
  using Zero = std::conditional_t<Mainloop::kHasZero,
                                  typename Mainloop::ElementZero, float>;
  static constexpr bool kUnsignedA = std::is_same_v<ElementA, uint8_t>;

  std::vector<MmaElementA> converted_a;
  std::vector<MmaElementB> converted_b;
  hytlass::device_memory::allocation<Scale> d_scale;
  hytlass::device_memory::allocation<Zero> d_zero;
  int group_size = 0;
  int64_t scale_channels = 0;
  int64_t scale_batch_stride = 0;

  bool initialize(ProblemShapeType problem_size) {
    using namespace hute;
    if (!Base::template initialize<false>(problem_size)) {
      return false;
    }

    auto const [m, n, k, batches] = append<4>(problem_size, 1);
    auto a = make_tensor(this->tensor_A.host_data(), make_shape(m, k, batches),
                         this->stride_a);
    auto b = make_tensor(this->tensor_B.host_data(), make_shape(n, k, batches),
                         this->stride_b);
    converted_a.resize(size(a));
    converted_b.resize(size(b));
    auto mma_a = make_tensor(converted_a.data(), a.layout());
    auto mma_b = make_tensor(converted_b.data(), b.layout());

    group_size = Mainloop::kTileK;
    scale_channels = Mainloop::kScaleA ? m : n;
    int const groups = (k + group_size - 1) / group_size;
    scale_batch_stride = scale_channels * groups;
    std::vector<Scale> scale;
    std::vector<Zero> zero;
    if constexpr (Mainloop::kHasScale) {
      scale.resize(scale_batch_stride * batches);
      // Integral S8 results keep the mixed-input check independent of the
      // existing CPU and device FP32-to-S8 rounding difference.
      constexpr float kScaleStep = std::is_same_v<ElementA, int8_t> ? 1.0f : 0.5f;
      for (int64_t i = 0; i < scale_batch_stride * batches; ++i) {
        scale[i] = Scale(kScaleStep * (1 + i % 3));
      }
      d_scale.reset(scale.size());
      d_scale.copy_from_host(scale.data());
    }
    if constexpr (Mainloop::kHasZero) {
      zero.resize(scale_batch_stride * batches);
      for (int64_t i = 0; i < scale_batch_stride * batches; ++i) {
        zero[i] = Zero((i % 3) - (kUnsignedA ? 0 : 1));
      }
      d_zero.reset(zero.size());
      d_zero.copy_from_host(zero.data());
    }

    for (int batch = 0; batch < batches; ++batch) {
      for (int inner = 0; inner < k; ++inner) {
        int64_t const group_offset =
            batch * scale_batch_stride + inner / group_size * scale_channels;
        for (int row = 0; row < m; ++row) {
          int const pattern = row * 13 + inner * 7 + batch * 3;
          auto const raw = ElementA(kUnsignedA ? pattern % 3 : pattern % 5 - 2);
          a(row, inner, batch) = raw;
          mma_a(row, inner, batch) = convert<Mainloop::kScaleA, MmaElementA>(
              raw, group_offset + row, scale, zero);
        }
        for (int col = 0; col < n; ++col) {
          // Sparse B keeps the integer output cases inside their C/D range.
          int const pattern = col * 5 + inner * 3 + batch * 7;
          int const sign = kUnsignedA || (pattern % 2) ? 1 : -1;
          auto const raw = ElementB(pattern % 13 == 0 ? sign : 0);
          b(col, inner, batch) = raw;
          mma_b(col, inner, batch) = convert<Mainloop::kScaleB, MmaElementB>(
              raw, group_offset + col, scale, zero);
        }
      }
    }
    this->tensor_A.sync_device();
    this->tensor_B.sync_device();
    return true;
  }

  Arguments to_args() {
    auto args = Base::to_args();
    if constexpr (Mainloop::kHasScale) {
      args.ptr_S = d_scale.get();
      args.dS = hute::make_stride(hute::_1{}, scale_channels,
                                   scale_batch_stride);
      args.group_size = group_size;
    }
    if constexpr (Mainloop::kHasZero) {
      args.ptr_Z = d_zero.get();
    }
    return args;
  }

  auto to_host_args(ProblemShapeType problem_size) {
    using namespace hute;
    auto const [m, n, k, batches] = append<4>(problem_size, 1);
    auto a = make_tensor(converted_a.data(), make_shape(m, k, batches),
                         this->stride_a);
    auto b = make_tensor(converted_b.data(), make_shape(n, k, batches),
                         this->stride_b);
    hytlass::reference::host::GettMainloopParams<
        ElementAccumulator, decltype(a), decltype(b)> params{};
    params.A = a;
    params.B = b;
    params.transform_A = this->TransformA;
    params.transform_B = this->TransformB;
    return params;
  }

 private:
  template <bool HasScale, class Target, class Raw>
  static Target convert(Raw raw, int64_t index, const std::vector<Scale>& scale,
                        const std::vector<Zero>& zero) {
    if constexpr (HasScale) {
      // Match the intermediate scale type's rounding before adding zero.
      Scale converted = Scale(float(raw));
      Scale scaled = Scale(float(converted) * float(scale[index]));
      if constexpr (Mainloop::kHasZero) {
        scaled = Scale(float(scaled) + float(zero[index]));
      }
      return Target(float(scaled));
    } else {
      return Target(float(raw));
    }
  }
};

}  // namespace test::gemm::device::detail
