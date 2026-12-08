/***************************************************************************************************
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
 * Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <limits>

#include <hip/hip_runtime.h>

#include "hute/tensor.hpp"
#include "hytlass/numeric_conversion.h"

namespace hytlass {
namespace detail {

template <bool HasScale, bool HasZero, int Threads, class DQ, class Q, class S,
          class Z, class OperandLayout, class BroadcastLayout>
__global__ void dequantize_kernel(
    DQ* dq_buffer, Q const* q_buffer, OperandLayout operand_layout,
    S const* scale_buffer, Z const* zero_buffer, BroadcastLayout metadata_layout,
    int64_t mn_tiles, int64_t work_count) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  using namespace hute;
  auto source = make_tensor(make_gmem_ptr(q_buffer), operand_layout);
  auto destination = make_tensor(make_gmem_ptr(dq_buffer), operand_layout);
  auto coordinates = make_identity_tensor(shape(operand_layout));
  auto tile_shape = make_shape(Int<Threads>{});
  auto thread_layout = make_layout(tile_shape);
  int64_t const k = size<1>(operand_layout);
  auto convert_output = [](auto value) {
    if constexpr (is_same_v<DQ, tfloat32_t>) {
      return NumericConverter<tfloat32_t, float, FloatRoundStyle::round_to_nearest>{}(
          float(value));
    } else {
      return DQ(float(value));
    }
  };

  for (int64_t work = blockIdx.x; work < work_count;) {
    int64_t const kl = work / mn_tiles;
    int64_t const column = kl % k;
    int64_t const batch = kl / k;
    auto tile = make_coord(work % mn_tiles);
    auto partition = [&](auto const& tensor) {
      auto column_tile = local_tile(tensor(_, column, batch), tile_shape, tile);
      return local_partition(column_tile, thread_layout, threadIdx.x);
    };

    auto thread_coordinates = partition(coordinates);
    if (get<0>(thread_coordinates(0)) < size<0>(operand_layout)) {
      auto src = partition(source);
      auto dst = partition(destination);
      auto raw = make_fragment_like(src);
      auto output = make_fragment_like(dst);
      copy(src, raw);
      if constexpr (HasScale) {
        auto scale = partition(make_tensor(make_gmem_ptr(scale_buffer),
                                           metadata_layout));
        auto factors = make_fragment_like(scale);
        auto scaled = make_fragment_like<S>(output);
        copy(scale, factors);
        hute::transform(raw, scaled, [](Q value) { return S(float(value)); });
        hute::transform(scaled, factors, scaled, [](S value, S factor) {
          return S(float(value) * float(factor));
        });
        if constexpr (HasZero) {
          auto zero = partition(make_tensor(make_gmem_ptr(zero_buffer),
                                            metadata_layout));
          auto offsets = make_fragment_like(zero);
          copy(zero, offsets);
          hute::transform(scaled, offsets, scaled, [](S value, Z offset) {
            return S(float(value) + float(S(float(offset))));
          });
        }
        hute::transform(scaled, output, convert_output);
      } else {
        hute::transform(raw, output, convert_output);
      }
      copy(output, dst);
    }
    if (work_count - work <= gridDim.x) {
      break;
    }
    work += gridDim.x;
  }
}

}  // namespace detail

// DQ and Q share an element layout. Metadata has its own (MN, group, L)
// element layout. A null scale selects scalar conversion, and zero is additive.
template <class DQ, class Q, class OperandLayout, class S, class Z,
          class ScaleLayout>
hipError_t dequantize(DQ* dq_buffer, Q const* q_buffer,
                      OperandLayout operand_layout, S const* scale_buffer,
                      Z const* zero_buffer, ScaleLayout scale_layout,
                      int group_size, hipStream_t stream = nullptr) {
  using namespace hute;
  static_assert(rank_v<OperandLayout> == 3 && rank_v<ScaleLayout> == 3);
  int64_t const mn = size<0>(operand_layout);
  int64_t const k = size<1>(operand_layout);
  int64_t const l = size<2>(operand_layout);
  if (!dq_buffer || !q_buffer || mn <= 0 || k <= 0 || l <= 0 ||
      (!scale_buffer && zero_buffer)) {
    return hipErrorInvalidValue;
  }
  if (scale_buffer &&
      (group_size <= 0 || size<0>(scale_layout) != mn ||
       size<1>(scale_layout) != 1 + (k - 1) / group_size ||
       size<2>(scale_layout) != l)) {
    return hipErrorInvalidValue;
  }
  constexpr int64_t kMaxCount = (std::numeric_limits<int64_t>::max)();
  if (mn > kMaxCount / k || mn * k > kMaxCount / l) {
    return hipErrorInvalidValue;
  }
  constexpr int kThreads = 256;
  int64_t const mn_tiles = 1 + (mn - 1) / kThreads;
  int64_t const work_count = mn_tiles * k * l;
  unsigned const blocks =
      static_cast<unsigned>(hute::min(int64_t(65535), work_count));
  if (scale_buffer) {
    int64_t const scale_k = size<1>(scale_layout);
    if (scale_k > kMaxCount / group_size) {
      return hipErrorInvalidValue;
    }
    auto broadcast_layout = make_layout(
        make_shape(mn, make_shape(int64_t(group_size), scale_k), l),
        make_stride(stride<0>(scale_layout),
                    make_stride(_0{}, stride<1>(scale_layout)),
                    stride<2>(scale_layout)));
    if (zero_buffer) {
      detail::dequantize_kernel<true, true, kThreads><<<blocks, kThreads, 0, stream>>>(
          dq_buffer, q_buffer, operand_layout, scale_buffer, zero_buffer,
          broadcast_layout, mn_tiles, work_count);
    } else {
      detail::dequantize_kernel<true, false, kThreads><<<blocks, kThreads, 0, stream>>>(
          dq_buffer, q_buffer, operand_layout, scale_buffer, zero_buffer,
          broadcast_layout, mn_tiles, work_count);
    }
  } else {
    detail::dequantize_kernel<false, false, kThreads><<<blocks, kThreads, 0, stream>>>(
        dq_buffer, q_buffer, operand_layout, scale_buffer, zero_buffer,
        scale_layout, mn_tiles, work_count);
  }
  return hipGetLastError();
}

}  // namespace hytlass
