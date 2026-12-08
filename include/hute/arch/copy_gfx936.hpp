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

#include <hute/config.hpp>
#include <hute/arch/config.hpp>

#include <hute/arch/copy.hpp>
#include <hute/arch/copy_srsrc.hpp>
#include <hute/arch/util.hpp>
#include <hute/arch/synchronization.hpp>
#include <hute/algorithm/tuple_algorithms.hpp>
#include <hute/container/array.hpp>
#include <hute/util/type_traits.hpp>

namespace hute {

template <class TS = uint128_t, class TD = TS>
struct GFX936_GLOBAL_DIRECT_TO_LDS {
  static constexpr int kSourceBytes = sizeof(TS);
  static constexpr int kDestinationBytes = sizeof(TD);
  static_assert(kSourceBytes == 1 || kSourceBytes == 2 || kSourceBytes == 4 ||
                kSourceBytes == 8 || kSourceBytes == 16,
                "GFX936_GLOBAL_DIRECT_TO_LDS source storage must be 1, 2, 4, 8 or 16 bytes.");
  static_assert(kDestinationBytes == (kSourceBytes < 4 ? 4 : kSourceBytes),
                "GFX936_GLOBAL_DIRECT_TO_LDS destination storage must be max(4, sizeof(TS)) bytes.");
  static_assert(is_trivially_copyable<TS>::value && is_trivially_copyable<TD>::value,
                "GFX936_GLOBAL_DIRECT_TO_LDS storage types must be trivially copyable.");
  using SourceStorageType = TS;
  using DestinationStorageType = TD;
  using LdsStorageType = TD;
  static constexpr bool direct_to_lds = true;
  static constexpr int kLdsLaneStrideBytes = kDestinationBytes;
  static constexpr int kWarpSize = 64;
  static constexpr int kLdsTransactionStrideBytes = kWarpSize * kLdsLaneStrideBytes;
  // GMEM references carry no extent.
  static constexpr uint32_t kUnboundExtentBytes = 0x80000000u;
  // OOB-zero requires dword3=0x00020000 and data swizzle disabled.
  // UINT32_MAX voffset zero-fills active lanes' LDS slots.
  // Callers mark the batch and wait before publishing the LDS stage.
  static constexpr uint32_t kOobVOffsetBytes = 0xffffffffu;
  static constexpr uint32_t kOobControlDword3 = 0x00020000u;

  HUTE_DEVICE static void
  copy(
      MubufSrsrc const& srsrc,
      uint32_t voffset_bytes,
      uint32_t soffset_bytes,
      uint32_t lds_warp_base_bytes)
  {
#if defined(HUTE_ARCH_DIRECT_TO_LDS_GFX936_ENABLED)
    hute::scheduler_barrier();
    using LdsPtr = int __attribute__((address_space(3)))*;
    auto lds_ptr = reinterpret_cast<LdsPtr>(
        static_cast<uintptr_t>(lds_warp_base_bytes));
    __builtin_amdgcn_raw_buffer_load_async_lds(
        srsrc.dwords, lds_ptr, kSourceBytes, voffset_bytes, soffset_bytes, 0, 0);
    hute::scheduler_barrier();
#else
    (void)srsrc;
    (void)voffset_bytes;
    (void)soffset_bytes;
    (void)lds_warp_base_bytes;
    HUTE_INVALID_CONTROL_PATH(
        "Bound direct-to-LDS copy requires gfx936 or newer.");
#endif
  }

  HUTE_HOST_DEVICE static void
  copy(TS const& gmem_src,
       TD      & smem_dst)
  {
#if defined(HUTE_ARCH_DIRECT_TO_LDS_GFX936_ENABLED)
    // Bind the GMEM reference and warp LDS anchor, then issue the copy.
    uint64_t const address = reinterpret_cast<uintptr_t>(&gmem_src);
    uint64_t const base = read_first_active_lane(address);
    auto const resource = make_mubuf_srsrc(
        reinterpret_cast<void const*>(base), kUnboundExtentBytes);
    uint32_t const lane = uint32_t(threadIdx.x % 64);
    uint32_t const anchor = __builtin_amdgcn_readfirstlane(
        uint32_t(reinterpret_cast<uintptr_t>(&smem_dst)) - lane * kLdsLaneStrideBytes);
    copy(resource, uint32_t(address - base), 0, anchor);
#else
    (void)gmem_src; (void)smem_dst;
    HUTE_INVALID_CONTROL_PATH("Direct-to-LDS copy requires gfx936 or newer.");
#endif
  }
};

// One whole-warp sequence. Each transaction advances the scalar source
// and a contiguous LDS panel; no resource construction or waits are hidden.
template <int Bytes, int Count>
struct GFX936_MUBUF_TO_LDS_SEQUENCE {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16);
  static_assert(Count == 1 || Count == 2 || Count == 4 || Count == 8);
  using ScalarOp = GFX936_GLOBAL_DIRECT_TO_LDS<
      conditional_t<Bytes == 4, uint32_t, conditional_t<Bytes == 8, uint64_t, uint128_t>>>;
  static constexpr int kTransactionBytes = ScalarOp::kSourceBytes, kTransactionCount = Count;
  static constexpr int kWarpSize = ScalarOp::kWarpSize;
  static constexpr int kLdsLaneStrideBytes = ScalarOp::kLdsLaneStrideBytes;
  static constexpr int kLdsTransactionStrideBytes = ScalarOp::kLdsTransactionStrideBytes;
  static constexpr uint32_t kOobVOffsetBytes = ScalarOp::kOobVOffsetBytes;
  static constexpr uint32_t kOobControlDword3 = ScalarOp::kOobControlDword3;

  HUTE_DEVICE static void copy(MubufSrsrc const& srsrc, uint32_t vector,
      uint32_t scalar, uint32_t step, uint32_t anchor) {
    for_each(make_seq<Count>{}, [&](auto i) {
      ScalarOp::copy(srsrc, vector, scalar + uint32_t(i) * step,
                     anchor + uint32_t(i) * kLdsTransactionStrideBytes);
    });
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////
} // end namespace hute
