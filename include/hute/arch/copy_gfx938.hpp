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

#include <hute/algorithm/tuple_algorithms.hpp>
#include <hute/arch/copy.hpp>
#include <hute/arch/copy_gfx936.hpp>
#include <hute/arch/copy_srsrc.hpp>
#include <hute/arch/util.hpp>
#include <hute/util/type_traits.hpp>

namespace hute
{

template <int ElementBits, Gfx938MlsInterleave Interleave>
inline constexpr bool gfx938_mls_interleave_supported_v =
    ElementBits == 8 ||
    (ElementBits == 16 &&
     Interleave != Gfx938MlsInterleave::Interleave4);

// Hardware tile encoded by a gfx938 matrix_load b16 instruction.
enum class MlsB16Shape { Shape32x16, Shape64x16, Shape32x32 };

// Hardware tile encoded by a gfx938 matrix_load b8 instruction.
enum class MlsB8Shape { Shape64x16, Shape128x16, Shape64x32 };

// In the GEMM path the LDS read format is not an independent user setting.
// matrix_load T selects the matching ds_read_matrix format family.
enum class Gfx938MlsLdsFormat { Format, TransFormat };

template <int T>
inline constexpr Gfx938MlsLdsFormat gfx938_mls_lds_format_v =
    T == 0 ? Gfx938MlsLdsFormat::Format :
             Gfx938MlsLdsFormat::TransFormat;

namespace detail
{

#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
using DsReadMatrixB16LdsPtr = __attribute__((address_space(3))) short*;
using DsReadMatrixB8LdsPtr = __attribute__((address_space(3))) int*;
#else
using DsReadMatrixB16LdsPtr = short*;
using DsReadMatrixB8LdsPtr = int*;
#endif

#if defined(HUTE_ARCH_MLS_GFX938_ENABLED)

using MlsB16LdsPtr = __attribute__((address_space(3))) short*;
using MlsB8LdsPtr = __attribute__((address_space(3))) char*;

template <MlsB16Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave>
HUTE_DEVICE void
issue_matrix_load_b16(Gfx938MlsSrsrc const& srsrc,
                      void* smem_ptr,
                      int smem_byte_offset)
{
  static_assert(T == 0 || T == 1,
                "GFX938 matrix_load requires t in {0,1}.");
  static_assert(gfx938_mls_interleave_supported_v<16, Interleave>,
                "GFX938 matrix_load B16 does not support Interleave4.");

  // HuTe's partition_D starts from a lane-carried shared-memory pointer, so
  // explicitly scalarize the LDS byte address before forming the builtin
  // address-space(3) pointer.
  //
  // The instruction consumes a 16-bit LDS byte address in soffset. Bit 31 is
  // the independent t-format selector; it must be ORed after truncating the
  // shared pointer instead of being formed with signed addition.
  uint32_t const smem_byte_address = static_cast<uint32_t>(
      reinterpret_cast<uintptr_t>(smem_ptr) +
      static_cast<uintptr_t>(smem_byte_offset));
  uint32_t const lds_byte_address =
      __builtin_amdgcn_readfirstlane(smem_byte_address) & 0xffffu;
  uint32_t const soffset_bits =
      gfx938_mls_lds_format_v<T> == Gfx938MlsLdsFormat::TransFormat
          ? (lds_byte_address | 0x80000000u)
          : lds_byte_address;

  auto lds_ptr = reinterpret_cast<MlsB16LdsPtr>(
      static_cast<uintptr_t>(soffset_bits));

  // Every transaction rebases its SRSRC to the complete GMEM origin.
  // R and OFFSET are therefore permanent instruction literals, not CopyOp or
  // transaction properties.
  if constexpr (MlsShape == MlsB16Shape::Shape32x32) {
    __builtin_hcu_matrix_load_32x32_b16(
        srsrc.dwords, lds_ptr, 0, T, 0, 0, 0);
  } else if constexpr (MlsShape == MlsB16Shape::Shape64x16) {
    __builtin_hcu_matrix_load_64x16_b16(
        srsrc.dwords, lds_ptr, 0, T, 0, 0, 0);
  } else {
    __builtin_hcu_matrix_load_32x16_b16(
        srsrc.dwords, lds_ptr, 0, T, 0, 0, 0);
  }
}

template <MlsB8Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave>
HUTE_DEVICE void
issue_matrix_load_b8(Gfx938MlsSrsrc const& srsrc,
                     void* smem_ptr,
                     int smem_byte_offset)
{
  static_assert(T == 0 || T == 1,
                "GFX938 matrix_load requires t in {0,1}.");
  static_assert(gfx938_mls_interleave_supported_v<8, Interleave>);
  static_assert(
      T == 0 || Interleave != Gfx938MlsInterleave::Interleave4,
      "GFX938 matrix_load B8 T=1 does not support Interleave4.");

  uint32_t const smem_byte_address = static_cast<uint32_t>(
      reinterpret_cast<uintptr_t>(smem_ptr) +
      static_cast<uintptr_t>(smem_byte_offset));
  uint32_t const lds_byte_address =
      __builtin_amdgcn_readfirstlane(smem_byte_address) & 0xffffu;
  uint32_t const soffset_bits =
      gfx938_mls_lds_format_v<T> == Gfx938MlsLdsFormat::TransFormat
          ? (lds_byte_address | 0x80000000u)
          : lds_byte_address;
  auto lds_ptr = reinterpret_cast<MlsB8LdsPtr>(
      static_cast<uintptr_t>(soffset_bits));

  if constexpr (MlsShape == MlsB8Shape::Shape128x16) {
    __builtin_hcu_matrix_load_128x16_b8(
        srsrc.dwords, lds_ptr, 0, T, 0, 0, 0);
  } else if constexpr (MlsShape == MlsB8Shape::Shape64x32) {
    __builtin_hcu_matrix_load_64x32_b8(
        srsrc.dwords, lds_ptr, 0, T, 0, 0, 0);
  } else {
    __builtin_hcu_matrix_load_64x16_b8(
        srsrc.dwords, lds_ptr, 0, T, 0, 0, 0);
  }
}

#else // !HUTE_ARCH_MLS_GFX938_ENABLED

using MlsB16LdsPtr = short*;
using MlsB8LdsPtr = char*;

#endif // HUTE_ARCH_MLS_GFX938_ENABLED

} // namespace detail

// Optional address_space(3) short* alias for builtin ds_read reference paths.
using MlsB16LdsPtr = detail::MlsB16LdsPtr;
using MlsB8LdsPtr = detail::MlsB8LdsPtr;
using DsReadMatrixB16LdsPtr = detail::DsReadMatrixB16LdsPtr;
using DsReadMatrixB8LdsPtr = detail::DsReadMatrixB8LdsPtr;

////////////////////////////////////////////////////////////////////////////////////////////////////
// User-visible matrix_load instruction requests. Shape, T and the strongly
// typed LDS interleave are public. R and OFFSET are permanently encoded as 0;
// each CopyAtom invocation relocates the SRSRC to the transaction origin.
////////////////////////////////////////////////////////////////////////////////////////////////////

template <
    MlsB16Shape MlsShape,
    int T,
    Gfx938MlsInterleave Interleave =
        Gfx938MlsInterleave::NonInterleave>
struct GFX938_MLS_LOAD_B16
{
  using Srsrc = Gfx938MlsSrsrc;

  static_assert(T == 0 || T == 1,
                "GFX938 matrix_load requires t in {0,1}.");
  static_assert(gfx938_mls_interleave_supported_v<16, Interleave>,
                "GFX938 matrix_load B16 does not support Interleave4.");

  static constexpr MlsB16Shape kMlsShape = MlsShape;
  static constexpr int kT = T;
  static constexpr Gfx938MlsInterleave kInterleave = Interleave;
  static constexpr bool kIsInterleaved =
      Interleave != Gfx938MlsInterleave::NonInterleave;
  static constexpr int kInterleaveFactor =
      gfx938_mls_interleave_factor(Interleave);
  static constexpr Gfx938MlsLdsFormat kLdsFormat =
      gfx938_mls_lds_format_v<T>;

  // Geometry intrinsic to this matrix_load opcode. Transaction repetition,
  // issuer assignment and per-transaction SRSRC relocation remain
  // outside the arch operation.
  static constexpr int kInstructionRows =
      MlsShape == MlsB16Shape::Shape32x32 ? 32 : 16;
  static constexpr int kInstructionCols =
      MlsShape == MlsB16Shape::Shape64x16 ? 64 : 32;
  static constexpr int kLogicalMN =
      T == 0 ? kInstructionCols : kInstructionRows;
  static constexpr int kLogicalK =
      T == 0 ? kInstructionRows : kInstructionCols;
  static constexpr int kElementBytes = 2;
  static constexpr int kElementBits = 16;
  static constexpr int kLdsWriteElements =
      kInstructionRows * kInstructionCols;
  static constexpr int kNumBytes =
      kLdsWriteElements * kElementBytes;
  static constexpr int kNumBits = kNumBytes * 8;
  static constexpr int kGmemAlignmentBytes = kElementBytes;
  static constexpr int kLdsAlignmentBytes = 256;
  static constexpr int kLeadingStrideAlignmentBytes = 4;
  static_assert(kLeadingStrideAlignmentBytes % kElementBytes == 0);
  static constexpr int kLeadingStrideAlignmentElements =
      kLeadingStrideAlignmentBytes / kElementBytes;

  static_assert(kLogicalMN > 0 && kLogicalK > 0);
  static_assert(kLogicalMN * kLogicalK == kLdsWriteElements,
                "matrix_load logical shape must equal its LDS footprint.");
  static_assert(kNumBytes == kLdsWriteElements * kElementBytes);
  static_assert(kNumBits == kNumBytes * 8);
  static_assert(kGmemAlignmentBytes > 0 && kLdsAlignmentBytes > 0);
  static_assert(kLogicalMN <= 256 && kLogicalK <= 256,
                 "matrix_load filters must fit the SRSRC control fields.");

  HUTE_HOST_DEVICE static void
  copy(Srsrc const& srsrc,
       void* smem_ptr,
       int smem_byte_offset = 0)
  {
#if defined(HUTE_ARCH_MLS_GFX938_ENABLED)
    detail::issue_matrix_load_b16<
        MlsShape, T, Interleave>(
            srsrc, smem_ptr, smem_byte_offset);
#else
    (void)srsrc;
    (void)smem_ptr;
    (void)smem_byte_offset;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 MLS requires HUTE_ARCH_MLS_GFX938_ENABLED.");
#endif
  }
};

// Shape-specific user-facing matrix_load operations. Users select the hardware
// shape in the type name instead of passing an additional shape template.
template <int T,
          Gfx938MlsInterleave Interleave =
              Gfx938MlsInterleave::NonInterleave>
using GFX938_MATRIX_LOAD_32x16_B16 =
    GFX938_MLS_LOAD_B16<
        MlsB16Shape::Shape32x16, T, Interleave>;

template <int T,
          Gfx938MlsInterleave Interleave =
              Gfx938MlsInterleave::NonInterleave>
using GFX938_MATRIX_LOAD_64x16_B16 =
    GFX938_MLS_LOAD_B16<
        MlsB16Shape::Shape64x16, T, Interleave>;

template <int T,
          Gfx938MlsInterleave Interleave =
              Gfx938MlsInterleave::NonInterleave>
using GFX938_MATRIX_LOAD_32x32_B16 =
    GFX938_MLS_LOAD_B16<
        MlsB16Shape::Shape32x32, T, Interleave>;

template <
    MlsB8Shape MlsShape,
    int T,
    Gfx938MlsInterleave Interleave =
        Gfx938MlsInterleave::NonInterleave>
struct GFX938_MLS_LOAD_B8
{
  using Srsrc = Gfx938MlsSrsrc;

  static_assert(T == 0 || T == 1,
                "GFX938 matrix_load requires t in {0,1}.");
  static_assert(gfx938_mls_interleave_supported_v<8, Interleave>);
  static_assert(
      T == 0 || Interleave != Gfx938MlsInterleave::Interleave4,
      "GFX938 matrix_load B8 T=1 does not support Interleave4.");

  static constexpr MlsB8Shape kMlsShape = MlsShape;
  static constexpr int kT = T;
  static constexpr Gfx938MlsInterleave kInterleave = Interleave;
  static constexpr bool kTranspose = T == 1;
  static constexpr bool kIsInterleaved =
      Interleave != Gfx938MlsInterleave::NonInterleave;
  static constexpr int kInterleaveFactor =
      gfx938_mls_interleave_factor(Interleave);
  static constexpr Gfx938MlsLdsFormat kLdsFormat =
      gfx938_mls_lds_format_v<T>;

  static constexpr int kInstructionRows =
      MlsShape == MlsB8Shape::Shape64x32 ? 32 : 16;
  static constexpr int kInstructionCols =
      MlsShape == MlsB8Shape::Shape128x16 ? 128 : 64;
  static constexpr int kLogicalMN =
      T == 0 ? kInstructionCols : kInstructionRows;
  static constexpr int kLogicalK =
      T == 0 ? kInstructionRows : kInstructionCols;
  static constexpr int kElementBits = 8;
  static constexpr int kElementBytes = 1;
  static constexpr int kLdsWriteElements =
      kInstructionRows * kInstructionCols;
  static constexpr int kNumBytes = kLdsWriteElements;
  static constexpr int kNumBits = kNumBytes * 8;
  static constexpr int kGmemAlignmentBytes =
      T == 1 && Interleave == Gfx938MlsInterleave::NonInterleave &&
              (MlsShape == MlsB8Shape::Shape64x16 ||
               MlsShape == MlsB8Shape::Shape128x16)
          ? 4 : kElementBytes;
  static constexpr int kLdsAlignmentBytes = 256;
  static constexpr int kLeadingStrideAlignmentBytes = 4;
  static constexpr int kLeadingStrideAlignmentElements =
      kLeadingStrideAlignmentBytes / kElementBytes;

  static_assert(kLogicalMN * kLogicalK == kLdsWriteElements);
  static_assert(kNumBytes == kLdsWriteElements * kElementBytes);
  static_assert(kLogicalMN <= 256 && kLogicalK <= 256,
                "matrix_load filters must fit the SRSRC control fields.");

  HUTE_HOST_DEVICE static void
  copy(Srsrc const& srsrc,
       void* smem_ptr,
       int smem_byte_offset = 0)
  {
#if defined(HUTE_ARCH_MLS_GFX938_ENABLED)
    detail::issue_matrix_load_b8<MlsShape, T, Interleave>(
        srsrc, smem_ptr, smem_byte_offset);
#else
    (void)srsrc;
    (void)smem_ptr;
    (void)smem_byte_offset;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 B8 MLS requires HUTE_ARCH_MLS_GFX938_ENABLED.");
#endif
  }
};

namespace detail {
template <MlsB8Shape Shape, int T, Gfx938MlsInterleave Interleave>
inline constexpr bool is_mls_copy_engine_v<GFX938_MLS_LOAD_B8<Shape, T, Interleave>> = true;

template <MlsB16Shape Shape, int T, Gfx938MlsInterleave Interleave>
inline constexpr bool is_mls_copy_engine_v<GFX938_MLS_LOAD_B16<Shape, T, Interleave>> = true;
}  // namespace detail

template <int T,
          Gfx938MlsInterleave Interleave =
              Gfx938MlsInterleave::NonInterleave>
using GFX938_MATRIX_LOAD_64x16_B8 =
    GFX938_MLS_LOAD_B8<
        MlsB8Shape::Shape64x16, T, Interleave>;

template <int T,
          Gfx938MlsInterleave Interleave =
              Gfx938MlsInterleave::NonInterleave>
using GFX938_MATRIX_LOAD_128x16_B8 =
    GFX938_MLS_LOAD_B8<
        MlsB8Shape::Shape128x16, T, Interleave>;

template <int T,
          Gfx938MlsInterleave Interleave =
              Gfx938MlsInterleave::NonInterleave>
using GFX938_MATRIX_LOAD_64x32_B8 =
    GFX938_MLS_LOAD_B8<
        MlsB8Shape::Shape64x32, T, Interleave>;

// Fill one caller-selected LDS byte range with zero. This is only the warp
// hardware primitive; GEMM residue and split-footprint policy live above arch.
template <int NumBytes>
HUTE_DEVICE void
gfx938_mubuf_oob_zero_lds(Gfx938MlsSrsrc const&,
                         void* smem_ptr)
{
#if defined(HUTE_ARCH_MLS_GFX938_ENABLED)
  using DwordOp = GFX936_GLOBAL_DIRECT_TO_LDS<uint32_t>;
  using Dwordx4Op = GFX936_GLOBAL_DIRECT_TO_LDS<uint128_t>;

  constexpr int kDwordWarpBytes = DwordOp::kLdsTransactionStrideBytes;
  constexpr int kDwordx4WarpBytes = Dwordx4Op::kLdsTransactionStrideBytes;
  static_assert(NumBytes > 0 && NumBytes % kDwordWarpBytes == 0);

  constexpr int kWideCount = NumBytes / kDwordx4WarpBytes;
  constexpr int kWideBytes = kWideCount * kDwordx4WarpBytes;
  constexpr int kTailCount = (NumBytes - kWideBytes) / kDwordWarpBytes;

  // An empty MUBUF range makes every active lane write zero to LDS.
  auto const zero_srsrc = make_mubuf_srsrc(nullptr, 0);
  uint32_t const lds_base_bytes = __builtin_amdgcn_readfirstlane(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem_ptr)));

  for_each(make_int_sequence<kWideCount>{}, [&](auto i) {
    Dwordx4Op::copy(zero_srsrc, Dwordx4Op::kOobVOffsetBytes, 0,
                   lds_base_bytes + i * kDwordx4WarpBytes);
  });
  for_each(make_int_sequence<kTailCount>{}, [&](auto i) {
    DwordOp::copy(zero_srsrc, DwordOp::kOobVOffsetBytes, 0,
                  lds_base_bytes + kWideBytes + i * kDwordWarpBytes);
  });
#else
  (void)smem_ptr;
  HUTE_INVALID_CONTROL_PATH(
      "GFX938 MLS zero primitive requires HUTE_ARCH_MLS_GFX938_ENABLED.");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// gfx938 matrix-format LDS reads. These CopyOps own the gfx938 instruction
// semantics; compatible gfx928 Copy_Traits may still be reused as layout
// metadata by the Atom layer.
////////////////////////////////////////////////////////////////////////////////////////////////////

struct GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16
{
  using SRegisters = uint128_t[1];
  using DRegisters = half_t[8];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       half_t& dst0, half_t& dst1, half_t& dst2, half_t& dst3,
       half_t& dst4, half_t& dst5, half_t& dst6, half_t& dst7)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_format_u16(
        (DsReadMatrixB16LdsPtr)(&smem_src), 0, 2, 1, 0);
    half_t const* out = reinterpret_cast<half_t const*>(&d);
    dst0 = out[0]; dst1 = out[1]; dst2 = out[2]; dst3 = out[3];
    dst4 = out[4]; dst5 = out[5]; dst6 = out[6]; dst7 = out[7];
#else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    (void)dst4; (void)dst5; (void)dst6; (void)dst7;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 FORMAT ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16_ALT
{
  using SRegisters = uint128_t[1];
  using DRegisters = half_t[8];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       half_t& dst0, half_t& dst1, half_t& dst2, half_t& dst3,
       half_t& dst4, half_t& dst5, half_t& dst6, half_t& dst7)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_format_u16(
        (DsReadMatrixB16LdsPtr)(&smem_src), 0, 2, 1, 1);
    half_t const* out = reinterpret_cast<half_t const*>(&d);
    dst0 = out[0]; dst1 = out[1]; dst2 = out[2]; dst3 = out[3];
    dst4 = out[4]; dst5 = out[5]; dst6 = out[6]; dst7 = out[7];
#else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    (void)dst4; (void)dst5; (void)dst6; (void)dst7;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 FORMAT ALT ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_TRANS_FORMAT_16x32_B16_ALT2
{
  using SRegisters = uint128_t[1];
  using DRegisters = half_t[8];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       half_t& dst0, half_t& dst1, half_t& dst2, half_t& dst3,
       half_t& dst4, half_t& dst5, half_t& dst6, half_t& dst7)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_trans_format_u16(
        (DsReadMatrixB16LdsPtr)(&smem_src), 0, 1, 2, 1);
    half_t const* out = reinterpret_cast<half_t const*>(&d);
    dst0 = out[0]; dst1 = out[1]; dst2 = out[2]; dst3 = out[3];
    dst4 = out[4]; dst5 = out[5]; dst6 = out[6]; dst7 = out[7];
#else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    (void)dst4; (void)dst5; (void)dst6; (void)dst7;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 TRANS_FORMAT ds_read_matrix requires gfx938 support.");
#endif
  }
};

// TRANS {2,2,1,0}: one instruction returns one logical MN16 x K32
// fragment. TiledCopy tiles this atom twice along MN; its RefLayout exposes
// the resulting crossed M/K groups to the existing gfx928 16x16x16 MMAC Atom.
struct GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x16_B16
{
  using SRegisters = uint128_t[1];
  using DRegisters = half_t[8];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       half_t& dst0, half_t& dst1, half_t& dst2, half_t& dst3,
       half_t& dst4, half_t& dst5, half_t& dst6, half_t& dst7)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_trans_format_u16(
        (DsReadMatrixB16LdsPtr)(&smem_src), 0, 2, 1, 0);
    half_t const* out = reinterpret_cast<half_t const*>(&d);
    dst0 = out[0]; dst1 = out[1]; dst2 = out[2]; dst3 = out[3];
    dst4 = out[4]; dst5 = out[5]; dst6 = out[6]; dst7 = out[7];
#else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    (void)dst4; (void)dst5; (void)dst6; (void)dst7;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 TRANS_FORMAT ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8
{
  using SRegisters = uint128_t[1];
  using DRegisters = uint32_t[4];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_format_u8(
        (DsReadMatrixB8LdsPtr)(&smem_src), 0, 2, 2, 0);
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
#else
    (void)smem_src;
    (void)d0; (void)d1; (void)d2; (void)d3;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 FORMAT B8 ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8_ALT2
{
  using SRegisters = uint128_t[1];
  using DRegisters = uint32_t[4];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_format_u8(
        (DsReadMatrixB8LdsPtr)(&smem_src), 0, 2, 2, 1);
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
#else
    (void)smem_src;
    (void)d0; (void)d1; (void)d2; (void)d3;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 FORMAT ALT2 B8 ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_FORMAT_M64x16_B8_ALT4
{
  using SRegisters = uint128_t[1];
  using DRegisters = uint32_t[4];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_format_u8(
        (DsReadMatrixB8LdsPtr)(&smem_src), 0, 3, 1, 2);
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
#else
    (void)smem_src;
    (void)d0; (void)d1; (void)d2; (void)d3;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 FORMAT ALT4 B8 ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_TRANS_FORMAT_64x16_B8
{
  using SRegisters = uint128_t[1];
  using DRegisters = uint32_t[4];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_trans_format_u8(
        (DsReadMatrixB8LdsPtr)(&smem_src), 0, 3, 1, 0);
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
#else
    (void)smem_src;
    (void)d0; (void)d1; (void)d2; (void)d3;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 TRANS_FORMAT B8 ds_read_matrix requires gfx938 support.");
#endif
  }
};

struct GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x32_B8_ALT2
{
  using SRegisters = uint128_t[1];
  using DRegisters = uint32_t[4];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
  {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    auto const d = __builtin_hcu_ds_read_matrix_trans_format_u8(
        (DsReadMatrixB8LdsPtr)(&smem_src), 0, 2, 2, 1);
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
#else
    (void)smem_src;
    (void)d0; (void)d1; (void)d2; (void)d3;
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 TRANS_FORMAT ALT2 B8 ds_read_matrix requires gfx938 support.");
#endif
  }
};

} // end namespace hute
