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

#include <algorithm>
#include <hip/hip_runtime.h>

#include "../layout/moe_weight.hpp"

namespace hytlass::example::moe::utils {
namespace detail {

template <class LayoutB>
__global__ void pack_moe_weight_bytes(uint8_t const* unpacked, uint8_t* packed,
                                 uint64_t n, uint64_t k, uint64_t np, uint64_t kp,
                                 uint64_t bytes) {
  uint64_t step = uint64_t(blockDim.x) * gridDim.x;
  uint64_t const pitch = np * kp;
  using Stride = layout::PackedMoeWeightStride<LayoutB>;
  auto physical = layout::detail::BStorageTraits<Stride>::tensor(
      hute::make_gmem_ptr(packed), int64_t(np), int64_t(kp), int64_t(bytes / pitch),
      Stride{int64_t(pitch), int64_t(np), int64_t(kp)});
  for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < bytes; index += step) {
    uint64_t const col = index % kp;
    uint64_t const row = index / kp % np;
    uint64_t const expert = index / pitch;
    auto destination = hute::make_tensor(
        hute::make_gmem_ptr(&physical(hute::make_coord(row, col, expert))),
        hute::Layout<hute::_1>{});
    auto byte = hute::make_tensor<uint8_t>(hute::Layout<hute::_1>{});
    byte(0) = 0;
    hute::Copy_Atom<hute::UniversalCopy<uint8_t>, uint8_t> copy_byte;
    if (row < n && col < k) {
      auto source = hute::make_tensor(
          hute::make_gmem_ptr(unpacked + (expert * n + row) * k + col), hute::Layout<hute::_1>{});
      hute::copy(copy_byte, source, byte);
    }
    hute::copy(copy_byte, byte, destination);
  }
}

}  // namespace detail

template <class LayoutB>
struct PackedMoeWeight {
  static_assert(hute::is_same_v<LayoutB, layout::PackedK64N16> ||
                hute::is_same_v<LayoutB, layout::PackedK64N16Transpose> ||
                hute::is_same_v<LayoutB, layout::PackedK64N32>,
                "PackedMoeWeight requires a registered packed B layout.");
  using Stride = layout::PackedMoeWeightStride<LayoutB>;

  // physical and bytes are outputs. Custom pitches are a GEMM input contract,
  // independent of this compact unpacked -> minimum-padding preparation API.
  static hipError_t packed_size(int64_t experts, int64_t n, int64_t k,
                                Stride& physical, uint64_t& bytes) {
    physical = {};
    bytes = 0;
    if (experts < 0 || n < 0 || k < 0) return hipErrorInvalidValue;
    if (!experts || !n || !k) return hipSuccess;
    int64_t span = 0;
    if (!layout::detail::BStorageTraits<Stride>::resolve_stride(n, k, {}, physical, span) ||
        uint64_t(experts) > uint64_t(std::numeric_limits<int64_t>::max()) / uint64_t(span))
      return hipErrorInvalidValue;
    bytes = uint64_t(experts) * uint64_t(span);
    return hipSuccess;
  }

  static hipError_t pack(void const* unpacked, void* packed, int64_t experts,
                         int64_t n, int64_t k, hipStream_t stream = nullptr) {
    Stride physical;
    uint64_t bytes = 0;
    auto status = packed_size(experts, n, k, physical, bytes);
    if (status != hipSuccess || !bytes) return status;
    // Logical products fit the already checked physical product.
    uint64_t const source_bytes = uint64_t(experts) * uint64_t(n) * uint64_t(k);
    uintptr_t const src = reinterpret_cast<uintptr_t>(unpacked);
    uintptr_t const dst = reinterpret_cast<uintptr_t>(packed);
    uintptr_t const limit = std::numeric_limits<uintptr_t>::max();
    if (!src || !dst || source_bytes > limit - src || bytes > limit - dst ||
        (src < dst + bytes && dst < src + source_bytes)) return hipErrorInvalidValue;
    unsigned blocks = unsigned(std::min<uint64_t>((bytes + 255) / 256, 65535));
    detail::pack_moe_weight_bytes<LayoutB><<<blocks, 256, 0, stream>>>(
        static_cast<uint8_t const*>(unpacked),
        static_cast<uint8_t*>(packed), uint64_t(n), uint64_t(k),
        uint64_t(physical.n), uint64_t(physical.k), bytes);
    return hipGetLastError();
  }
};

}  // namespace hytlass::example::moe::utils
