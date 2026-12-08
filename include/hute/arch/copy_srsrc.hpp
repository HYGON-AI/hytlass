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
#include <hute/config.hpp>

namespace hute
{

////////////////////////////////////////////////////////////////////////////////////////////////////
// MUBUF SRSRC
////////////////////////////////////////////////////////////////////////////////////////////////////

struct alignas(16) MubufSrsrc
{
  static constexpr int kBaseAddressLoDwordIndex = 0;
  static constexpr int kBaseAddressHiDwordIndex = 1;
  static constexpr int kDword2Index = 2;
  static constexpr int kDword3Index = 3;
  static constexpr uint32_t kBaseAddressHiMask = 0x0000ffffu;
  static constexpr uint32_t kBaseAddressControlMask = 0xffff0000u;
  static constexpr uint32_t kCacheSwizzleStrideMask = 0x00003fffu;
  static constexpr uint32_t kCacheSwizzleEnableBit = 1u << 30;
  static constexpr uint64_t kMaxBaseAddressBytes =
      (uint64_t{1} << 48) - 1;
  static constexpr uint64_t kMaxExtentBytes = uint64_t{0xffffffffu};

  uint32x4_t dwords{};
};

static_assert(sizeof(MubufSrsrc) == 16);
static_assert(alignof(MubufSrsrc) == 16);
static_assert(is_trivially_copyable<MubufSrsrc>::value);

struct MubufCopyControl
{
  // DW1[29:16] encodes the byte stride and DW1[30] enables cache swizzle.
  // Keep bits [15:0] clear for the upper 16 bits of the base address.
  uint32_t base_hi_control_bits = 0;
  uint32_t dword3 = 0x00020000u;
};

// Cache swizzle requires stride_bytes to fit the 14-bit stride field.
// Callers must disable cache swizzle for larger strides.
HUTE_HOST_DEVICE constexpr MubufCopyControl
make_mubuf_copy_control(bool cache_swizzle, uint32_t stride_bytes)
{
#if !defined(__HIP_DEVICE_COMPILE__)
  assert(!cache_swizzle ||
         stride_bytes <= MubufSrsrc::kCacheSwizzleStrideMask);
#endif
  return MubufCopyControl{
      cache_swizzle ? MubufSrsrc::kCacheSwizzleEnableBit |
          (stride_bytes << 16) : 0u};
}

// The caller supplies a 48-bit base and validates the byte extent
// before narrowing it to DW2.
HUTE_HOST_DEVICE MubufSrsrc
make_mubuf_srsrc(void const* ptr, uint32_t extent_bytes,
                 MubufCopyControl const& control = {})
{
  uint64_t const base = reinterpret_cast<uintptr_t>(ptr);
  return MubufSrsrc{{
      static_cast<uint32_t>(base),
      (static_cast<uint32_t>(base >> 32) & MubufSrsrc::kBaseAddressHiMask) |
          control.base_hi_control_bits,
      extent_bytes,
      control.dword3}};
}

HUTE_HOST_DEVICE uint64_t
mubuf_copy_srsrc_base_address(MubufSrsrc const& srsrc)
{
  return uint64_t(srsrc.dwords[
             MubufSrsrc::kBaseAddressLoDwordIndex]) |
      (uint64_t(srsrc.dwords[
           MubufSrsrc::kBaseAddressHiDwordIndex] &
       MubufSrsrc::kBaseAddressHiMask) << 32);
}

HUTE_HOST_DEVICE uint32_t
mubuf_copy_srsrc_extent_bytes(MubufSrsrc const& srsrc)
{
  return srsrc.dwords[MubufSrsrc::kDword2Index];
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// gfx938 MLS SRSRC
////////////////////////////////////////////////////////////////////////////////////////////////////

enum class Gfx938MlsInterleave : uint8_t
{
  NonInterleave = 0,
  Interleave2 = 1,
  Interleave4 = 2
};

struct Gfx938MlsControl
{
  int major_filter_ = 0;
  int nonmajor_filter_ = 0;
  bool cache_swizzle_ = false;
  Gfx938MlsInterleave interleave_ =
      Gfx938MlsInterleave::NonInterleave;
};

struct alignas(16) Gfx938MlsSrsrc
{
  static constexpr int kBaseAddressLoDwordIndex = 0;
  static constexpr int kBaseAddressHiDwordIndex = 1;
  static constexpr int kLeadingStrideDwordIndex = 2;
  static constexpr uint64_t kMaxLeadingStrideElements = 0xffffffffu;
  static constexpr int kControlDwordIndex = 3;

  uint32x4_t dwords{};
};

static_assert(sizeof(Gfx938MlsSrsrc) == 16);
static_assert(alignof(Gfx938MlsSrsrc) == 16);
static_assert(is_trivially_copyable<Gfx938MlsSrsrc>::value);
static_assert(!is_convertible_v<MubufSrsrc, Gfx938MlsSrsrc>);

HUTE_HOST_DEVICE constexpr
int
gfx938_mls_interleave_factor(Gfx938MlsInterleave interleave)
{
  return interleave == Gfx938MlsInterleave::Interleave4 ? 4 :
         interleave == Gfx938MlsInterleave::Interleave2 ? 2 : 1;
}

HUTE_HOST_DEVICE constexpr
uint32_t
make_gfx938_mls_control_dword(Gfx938MlsControl const& control)
{
  return (static_cast<uint32_t>(control.nonmajor_filter_) & 0xffu) |
         ((static_cast<uint32_t>(control.major_filter_) & 0xffu) << 8) |
         (control.cache_swizzle_ ? (1u << 16) : 0u) |
         ((static_cast<uint32_t>(control.interleave_) & 0x3u) << 17);
}

HUTE_HOST_DEVICE
Gfx938MlsSrsrc
make_gfx938_mls_srsrc(
    void const* ptr,
    uint32_t leading_stride,
    Gfx938MlsControl const& control = {})
{
  uint64_t const base_address = reinterpret_cast<uintptr_t>(ptr);
  Gfx938MlsSrsrc srsrc{};
  srsrc.dwords[Gfx938MlsSrsrc::kBaseAddressLoDwordIndex] =
      static_cast<uint32_t>(base_address);
  srsrc.dwords[Gfx938MlsSrsrc::kBaseAddressHiDwordIndex] =
      static_cast<uint32_t>(base_address >> 32) & 0xffffu;
  srsrc.dwords[Gfx938MlsSrsrc::kLeadingStrideDwordIndex] = leading_stride;
  srsrc.dwords[Gfx938MlsSrsrc::kControlDwordIndex] =
      make_gfx938_mls_control_dword(control);
  return srsrc;
}

HUTE_HOST_DEVICE
Gfx938MlsSrsrc
make_gfx938_mls_transaction_srsrc(
    Gfx938MlsSrsrc srsrc,
    int64_t element_offset,
    int element_bytes)
{
  uint64_t const base_address =
      static_cast<uint64_t>(
          srsrc.dwords[Gfx938MlsSrsrc::kBaseAddressLoDwordIndex]) |
      (static_cast<uint64_t>(
          srsrc.dwords[Gfx938MlsSrsrc::kBaseAddressHiDwordIndex] &
          0xffffu) << 32);
  uint64_t const transaction_address =
      base_address + element_offset * static_cast<int64_t>(element_bytes);

  srsrc.dwords[Gfx938MlsSrsrc::kBaseAddressLoDwordIndex] =
      static_cast<uint32_t>(transaction_address);
  srsrc.dwords[Gfx938MlsSrsrc::kBaseAddressHiDwordIndex] =
      static_cast<uint32_t>(transaction_address >> 32) & 0xffffu;
  return srsrc;
}

} // namespace hute
