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

#include <hute/config.hpp>
#include <hute/arch/config.hpp>
#include <hute/arch/mma.hpp>

namespace hute
{

// _LIT and _LIT0 select the two LIT modes. Both use LTS=0.
// Each native MMAC produces four accumulators per lane.
// Packed A/B register types match the builtin ABI directly.

struct GFX938_16x16x8_F32F32F32F32_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2f[1];
  using BRegisters = v2f[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float      & d0, float      & d1, float      & d2, float      & d3,
      v2f const  & a,  v2f const  & b,
      float const& c0, float const& c1, float const& c2, float const& c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const D0 = __builtin_hcu_mmac_16x16x8_f32_lit_lts(
        a, b, C0, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x8 F32 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x8_F32TF32TF32F32_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float          & d0, float          & d1,
      float          & d2, float          & d3,
      v2i const      & a,  v2i const      & b,
      float const    & c0, float const    & c1,
      float const    & c2, float const    & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts(
        a, b, C0, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x8 TF32 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x16_F32F16F16F32_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = __fp16x4_t[1];
  using BRegisters = __fp16x4_t[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float       & d0, float       & d1, float       & d2, float       & d3,
      __fp16x4_t const& a,  __fp16x4_t const& b,
      float const & c0, float const & c1, float const & c2, float const & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(
        a, b, C0, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x16 F16 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x16_F32BF16BF16F32_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = __bf16x4_t[1];
  using BRegisters = __bf16x4_t[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float           & d0, float           & d1,
      float           & d2, float           & d3,
      __bf16x4_t const & a,  __bf16x4_t const & b,
      float const     & c0, float const     & c1,
      float const     & c2, float const     & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        a, b, C0, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x16 BF16 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_I32I8I8I32_NT_LIT
{
  using DRegisters = int32_t[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = int32_t[4];

  HUTE_HOST_DEVICE static void
  fma(int32_t      & d0, int32_t      & d1,
      int32_t      & d2, int32_t      & d3,
      v2i const     & a,  v2i const     & b,
      int32_t const& c0, int32_t const& c1,
      int32_t const& c2, int32_t const& c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4i const C0{c0, c1, c2, c3};
    v4i const D0 = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
        a, b, C0, true, false, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x32 I8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_I32U8U8I32_NT_LIT
{
  using DRegisters = int32_t[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = int32_t[4];

  HUTE_HOST_DEVICE static void
  fma(int32_t       & d0, int32_t       & d1,
      int32_t       & d2, int32_t       & d3,
      v2i const      & a,  v2i const      & b,
      int32_t const & c0, int32_t const & c1,
      int32_t const & c2, int32_t const & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4i const C0{c0, c1, c2, c3};
    v4i const D0 = __builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts(
        a, b, C0, true, false, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x32 U8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float              & d0, float              & d1,
      float              & d2, float              & d3,
      v2i const          & a,  v2i const          & b,
      float const        & c0, float const        & c1,
      float const        & c2, float const        & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f c; c.x = c0; c.y = c1; c.z = c2; c.w = c3;
    v4f const d = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        a, b, c, true, false);
    d0 = d.x; d1 = d.y; d2 = d.z; d3 = d.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 16x16x32 F8/F8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_F32F8F8F32E5M2E5M2_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float              & d0, float              & d1,
      float              & d2, float              & d3,
      v2i const          & a,  v2i const          & b,
      float const        & c0, float const        & c1,
      float const        & c2, float const        & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f c; c.x = c0; c.y = c1; c.z = c2; c.w = c3;
    v4f const d = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
        a, b, c, true, false);
    d0 = d.x; d1 = d.y; d2 = d.z; d3 = d.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 16x16x32 BF8/BF8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_F32F8F8F32E4M3E5M2_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float              & d0, float              & d1,
      float              & d2, float              & d3,
      v2i const          & a,  v2i const          & b,
      float const        & c0, float const        & c1,
      float const        & c2, float const        & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f c; c.x = c0; c.y = c1; c.z = c2; c.w = c3;
    v4f const d = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
        a, b, c, true, false);
    d0 = d.x; d1 = d.y; d2 = d.z; d3 = d.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 16x16x32 F8/BF8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_F32F8F8F32E5M2E4M3_NT_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float              & d0, float              & d1,
      float              & d2, float              & d3,
      v2i const          & a,  v2i const          & b,
      float const        & c0, float const        & c1,
      float const        & c2, float const        & c3)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f c; c.x = c0; c.y = c1; c.z = c2; c.w = c3;
    v4f const d = __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(
        a, b, c, true, false);
    d0 = d.x; d1 = d.y; d2 = d.z; d3 = d.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 16x16x32 BF8/F8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_TRANSPOSED_LIT
{
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void
  fma(float              & d0, float              & d1,
      float              & d2, float              & d3,
      v2i const          & a,  v2i const          & b,
      float const        & c0, float const        & c1,
      float const        & c2, float const        & c3)
  {
    GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT::fma(
        d0, d1, d2, d3, b, a, c0, c1, c2, c3);
  }
};

struct GFX938_16x16x32_I32I8I8I32_NT_LIT0 {
  using DRegisters = int32_t[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = int32_t[4];

  HUTE_HOST_DEVICE static void fma(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                   v2i const& a, v2i const& b,
                                   int32_t const& c0, int32_t const& c1,
                                   int32_t const& c2, int32_t const& c3) {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4i const C0{c0, c1, c2, c3};
    v4i const D0 = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
        a, b, C0, false, false, false);
    d0 = D0.x;
    d1 = D0.y;
    d2 = D0.z;
    d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x32 I8 LIT=0 MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x16x32_F32F8F8F32E4M3E4M3_NT_LIT0 {
  using DRegisters = float[4];
  using ARegisters = v2i[1];
  using BRegisters = v2i[1];
  using CRegisters = float[4];

  HUTE_HOST_DEVICE static void fma(float& d0, float& d1, float& d2, float& d3,
                                   v2i const& a, v2i const& b,
                                   float const& c0, float const& c1,
                                   float const& c2, float const& c3) {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, C0, false, false);
    d0 = D0.x;
    d1 = D0.y;
    d2 = D0.z;
    d3 = D0.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 16x16x32 F8/F8 LIT=0 MMAC is unavailable.");
#endif
  }
};

// The B8 ALT operations compose four native 16x16x32 MMACs.
struct GFX938_32x32x32_I32I8I8I32_NT_LIT
{
  using DRegisters = int32_t[16];
  using ARegisters = v2i[2];
  using BRegisters = v2i[2];
  using CRegisters = int32_t[16];

  HUTE_HOST_DEVICE static void
  fma(int32_t      & d0,  int32_t      & d1,  int32_t      & d2,  int32_t      & d3,
      int32_t      & d4,  int32_t      & d5,  int32_t      & d6,  int32_t      & d7,
      int32_t      & d8,  int32_t      & d9,  int32_t      & d10, int32_t      & d11,
      int32_t      & d12, int32_t      & d13, int32_t      & d14, int32_t      & d15,
      v2i const    & a0,  v2i const    & a1,
      v2i const    & b0,  v2i const    & b1,
      int32_t const& c0,  int32_t const& c1,  int32_t const& c2,  int32_t const& c3,
      int32_t const& c4,  int32_t const& c5,  int32_t const& c6,  int32_t const& c7,
      int32_t const& c8,  int32_t const& c9,  int32_t const& c10, int32_t const& c11,
      int32_t const& c12, int32_t const& c13, int32_t const& c14, int32_t const& c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4i const C0{c0, c1, c2, c3};
    v4i const C2{c4, c5, c6, c7};
    v4i const C1{c8, c9, c10, c11};
    v4i const C3{c12, c13, c14, c15};
    v4i const D0 = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
        a0, b0, C0, true, false, false);
    v4i const D1 = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
        a0, b1, C1, true, false, false);
    v4i const D2 = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
        a1, b0, C2, true, false, false);
    v4i const D3 = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
        a1, b1, C3, true, false, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
    d4 = D2.x; d5 = D2.y; d6 = D2.z; d7 = D2.w;
    d8 = D1.x; d9 = D1.y; d10 = D1.z; d11 = D1.w;
    d12 = D3.x; d13 = D3.y; d14 = D3.z; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 32x32x32 I8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_32x32x32_I32U8U8I32_NT_LIT
{
  using DRegisters = int32_t[16];
  using ARegisters = v2i[2];
  using BRegisters = v2i[2];
  using CRegisters = int32_t[16];

  HUTE_HOST_DEVICE static void
  fma(int32_t       & d0,  int32_t       & d1,  int32_t       & d2,  int32_t       & d3,
      int32_t       & d4,  int32_t       & d5,  int32_t       & d6,  int32_t       & d7,
      int32_t       & d8,  int32_t       & d9,  int32_t       & d10, int32_t       & d11,
      int32_t       & d12, int32_t       & d13, int32_t       & d14, int32_t       & d15,
      v2i const     & a0,  v2i const     & a1,
      v2i const     & b0,  v2i const     & b1,
      int32_t const & c0,  int32_t const & c1,  int32_t const & c2,  int32_t const & c3,
      int32_t const & c4,  int32_t const & c5,  int32_t const & c6,  int32_t const & c7,
      int32_t const & c8,  int32_t const & c9,  int32_t const & c10, int32_t const & c11,
      int32_t const & c12, int32_t const & c13, int32_t const & c14, int32_t const & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4i const C0{c0, c1, c2, c3};
    v4i const C2{c4, c5, c6, c7};
    v4i const C1{c8, c9, c10, c11};
    v4i const C3{c12, c13, c14, c15};
    v4i const D0 = __builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts(
        a0, b0, C0, true, false, false);
    v4i const D1 = __builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts(
        a0, b1, C1, true, false, false);
    v4i const D2 = __builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts(
        a1, b0, C2, true, false, false);
    v4i const D3 = __builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts(
        a1, b1, C3, true, false, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
    d4 = D2.x; d5 = D2.y; d6 = D2.z; d7 = D2.w;
    d8 = D1.x; d9 = D1.y; d10 = D1.z; d11 = D1.w;
    d12 = D3.x; d13 = D3.y; d14 = D3.z; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 32x32x32 U8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_32x32x32_F32F8F8F32E4M3E4M3_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = v2i[2];
  using BRegisters = v2i[2];
  using CRegisters = float[16];

  HUTE_HOST_DEVICE static void
  fma(float              & d0,  float              & d1,  float              & d2,  float              & d3,
      float              & d4,  float              & d5,  float              & d6,  float              & d7,
      float              & d8,  float              & d9,  float              & d10, float              & d11,
      float              & d12, float              & d13, float              & d14, float              & d15,
      v2i const          & a0,  v2i const          & a1,
      v2i const          & b0,  v2i const          & b1,
      float const        & c0,  float const        & c1,  float const        & c2,  float const        & c3,
      float const        & c4,  float const        & c5,  float const        & c6,  float const        & c7,
      float const        & c8,  float const        & c9,  float const        & c10, float const        & c11,
      float const        & c12, float const        & c13, float const        & c14, float const        & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const C2{c4, c5, c6, c7};
    v4f const C1{c8, c9, c10, c11};
    v4f const C3{c12, c13, c14, c15};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        a0, b0, C0, true, false);
    v4f const D1 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        a0, b1, C1, true, false);
    v4f const D2 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        a1, b0, C2, true, false);
    v4f const D3 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
        a1, b1, C3, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
    d4 = D2.x; d5 = D2.y; d6 = D2.z; d7 = D2.w;
    d8 = D1.x; d9 = D1.y; d10 = D1.z; d11 = D1.w;
    d12 = D3.x; d13 = D3.y; d14 = D3.z; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 32x32x32 F8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_32x32x32_F32F8F8F32E5M2E5M2_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = v2i[2];
  using BRegisters = v2i[2];
  using CRegisters = float[16];

  HUTE_HOST_DEVICE static void
  fma(float              & d0,  float              & d1,  float              & d2,  float              & d3,
      float              & d4,  float              & d5,  float              & d6,  float              & d7,
      float              & d8,  float              & d9,  float              & d10, float              & d11,
      float              & d12, float              & d13, float              & d14, float              & d15,
      v2i const          & a0,  v2i const          & a1,
      v2i const          & b0,  v2i const          & b1,
      float const        & c0,  float const        & c1,  float const        & c2,  float const        & c3,
      float const        & c4,  float const        & c5,  float const        & c6,  float const        & c7,
      float const        & c8,  float const        & c9,  float const        & c10, float const        & c11,
      float const        & c12, float const        & c13, float const        & c14, float const        & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const C2{c4, c5, c6, c7};
    v4f const C1{c8, c9, c10, c11};
    v4f const C3{c12, c13, c14, c15};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
        a0, b0, C0, true, false);
    v4f const D1 = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
        a0, b1, C1, true, false);
    v4f const D2 = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
        a1, b0, C2, true, false);
    v4f const D3 = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(
        a1, b1, C3, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
    d4 = D2.x; d5 = D2.y; d6 = D2.z; d7 = D2.w;
    d8 = D1.x; d9 = D1.y; d10 = D1.z; d11 = D1.w;
    d12 = D3.x; d13 = D3.y; d14 = D3.z; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 32x32x32 BF8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_32x32x32_F32F8F8F32E4M3E5M2_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = v2i[2];
  using BRegisters = v2i[2];
  using CRegisters = float[16];

  HUTE_HOST_DEVICE static void
  fma(float              & d0,  float              & d1,  float              & d2,  float              & d3,
      float              & d4,  float              & d5,  float              & d6,  float              & d7,
      float              & d8,  float              & d9,  float              & d10, float              & d11,
      float              & d12, float              & d13, float              & d14, float              & d15,
      v2i const          & a0,  v2i const          & a1,
      v2i const          & b0,  v2i const          & b1,
      float const        & c0,  float const        & c1,  float const        & c2,  float const        & c3,
      float const        & c4,  float const        & c5,  float const        & c6,  float const        & c7,
      float const        & c8,  float const        & c9,  float const        & c10, float const        & c11,
      float const        & c12, float const        & c13, float const        & c14, float const        & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const C2{c4, c5, c6, c7};
    v4f const C1{c8, c9, c10, c11};
    v4f const C3{c12, c13, c14, c15};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
        a0, b0, C0, true, false);
    v4f const D1 = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
        a0, b1, C1, true, false);
    v4f const D2 = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
        a1, b0, C2, true, false);
    v4f const D3 = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
        a1, b1, C3, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
    d4 = D2.x; d5 = D2.y; d6 = D2.z; d7 = D2.w;
    d8 = D1.x; d9 = D1.y; d10 = D1.z; d11 = D1.w;
    d12 = D3.x; d13 = D3.y; d14 = D3.z; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 32x32x32 F8/BF8 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_32x32x32_F32F8F8F32E5M2E4M3_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = v2i[2];
  using BRegisters = v2i[2];
  using CRegisters = float[16];

  HUTE_HOST_DEVICE static void
  fma(float              & d0,  float              & d1,  float              & d2,  float              & d3,
      float              & d4,  float              & d5,  float              & d6,  float              & d7,
      float              & d8,  float              & d9,  float              & d10, float              & d11,
      float              & d12, float              & d13, float              & d14, float              & d15,
      v2i const          & a0,  v2i const          & a1,
      v2i const          & b0,  v2i const          & b1,
      float const        & c0,  float const        & c1,  float const        & c2,  float const        & c3,
      float const        & c4,  float const        & c5,  float const        & c6,  float const        & c7,
      float const        & c8,  float const        & c9,  float const        & c10, float const        & c11,
      float const        & c12, float const        & c13, float const        & c14, float const        & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f c00; c00.x = c0; c00.y = c1; c00.z = c2; c00.w = c3;
    v4f accum10; accum10.x = c4; accum10.y = c5; accum10.z = c6; accum10.w = c7;
    v4f c01; c01.x = c8; c01.y = c9; c01.z = c10; c01.w = c11;
    v4f accum11; accum11.x = c12; accum11.y = c13; accum11.z = c14; accum11.w = c15;
    v4f const out00 = __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(
        a0, b0, c00, true, false);
    v4f const out01 = __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(
        a0, b1, c01, true, false);
    v4f const out10 = __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(
        a1, b0, accum10, true, false);
    v4f const out11 = __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(
        a1, b1, accum11, true, false);
    d0 = out00.x; d1 = out00.y; d2 = out00.z; d3 = out00.w;
    d4 = out10.x; d5 = out10.y; d6 = out10.z; d7 = out10.w;
    d8 = out01.x; d9 = out01.y; d10 = out01.z; d11 = out01.w;
    d12 = out11.x; d13 = out11.y; d14 = out11.z; d15 = out11.w;
#else
    HUTE_INVALID_CONTROL_PATH(
        "GFX938 32x32x32 BF8/F8 LIT MMAC is unavailable.");
#endif
  }
};

// The ALT operations compose four 16x16 instructions. The accumulator
// shuffle exposes two rows of eight consecutive N values per lane.
struct GFX938_32x32x16_F32F16F16F32_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = __fp16x4_t[2];
  using BRegisters = __fp16x4_t[2];
  using CRegisters = float[16];

  HUTE_HOST_DEVICE static void
  fma(float       & d0,  float       & d1,  float       & d2,  float       & d3,
      float       & d4,  float       & d5,  float       & d6,  float       & d7,
      float       & d8,  float       & d9,  float       & d10, float       & d11,
      float       & d12, float       & d13, float       & d14, float       & d15,
      __fp16x4_t const& a0,  __fp16x4_t const& a1,
      __fp16x4_t const& b0,  __fp16x4_t const& b1,
      float const & c0,  float const & c1,  float const & c2,  float const & c3,
      float const & c4,  float const & c5,  float const & c6,  float const & c7,
      float const & c8,  float const & c9,  float const & c10, float const & c11,
      float const & c12, float const & c13, float const & c14, float const & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c2, c4, c6};
    v4f const C1{c1, c3, c5, c7};
    v4f const C2{c8, c10, c12, c14};
    v4f const C3{c9, c11, c13, c15};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(
        a0, b0, C0, true, false);
    v4f const D1 = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(
        a0, b1, C1, true, false);
    v4f const D2 = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(
        a1, b0, C2, true, false);
    v4f const D3 = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(
        a1, b1, C3, true, false);
    d0 = D0.x; d1 = D1.x; d2 = D0.y; d3 = D1.y;
    d4 = D0.z; d5 = D1.z; d6 = D0.w; d7 = D1.w;
    d8 = D2.x; d9 = D3.x; d10 = D2.y; d11 = D3.y;
    d12 = D2.z; d13 = D3.z; d14 = D2.w; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 32x32x16 F16 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_32x32x16_F32BF16BF16F32_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = __bf16x4_t[2];
  using BRegisters = __bf16x4_t[2];
  using CRegisters = float[16];

  HUTE_HOST_DEVICE static void
  fma(float           & d0,  float           & d1,
      float           & d2,  float           & d3,
      float           & d4,  float           & d5,
      float           & d6,  float           & d7,
      float           & d8,  float           & d9,
      float           & d10, float           & d11,
      float           & d12, float           & d13,
      float           & d14, float           & d15,
      __bf16x4_t const & a0,  __bf16x4_t const & a1,
      __bf16x4_t const & b0,  __bf16x4_t const & b1,
      float const     & c0,  float const     & c1,
      float const     & c2,  float const     & c3,
      float const     & c4,  float const     & c5,
      float const     & c6,  float const     & c7,
      float const     & c8,  float const     & c9,
      float const     & c10, float const     & c11,
      float const     & c12, float const     & c13,
      float const     & c14, float const     & c15)
  {
#if defined(HUTE_ARCH_MMA_LIT_GFX938_ENABLED)
    v4f const C0{c0, c2, c4, c6};
    v4f const C1{c1, c3, c5, c7};
    v4f const C2{c8, c10, c12, c14};
    v4f const C3{c9, c11, c13, c15};
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        a0, b0, C0, true, false);
    v4f const D1 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        a0, b1, C1, true, false);
    v4f const D2 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        a1, b0, C2, true, false);
    v4f const D3 = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        a1, b1, C3, true, false);
    d0 = D0.x; d1 = D1.x; d2 = D0.y; d3 = D1.y;
    d4 = D0.z; d5 = D1.z; d6 = D0.w; d7 = D1.w;
    d8 = D2.x; d9 = D3.x; d10 = D2.y; d11 = D3.y;
    d12 = D2.z; d13 = D3.z; d14 = D2.w; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH("GFX938 32x32x16 BF16 LIT MMAC is unavailable.");
#endif
  }
};

struct GFX938_16x32x32_F32F8F8F32E4M3E4M3_NT_LIT
{
  using DRegisters = float[8];
  using ARegisters = float_e4m3_t[8];
  using BRegisters = intx2_t[2];
  using CRegisters = float[8];
  HUTE_HOST_DEVICE static void
  fma(float& d0, float& d1, float& d2, float& d3,
      float& d4, float& d5, float& d6, float& d7,
      float_e4m3_t const& a0, float_e4m3_t const& a1, float_e4m3_t const& a2, float_e4m3_t const& a3,
      float_e4m3_t const& a4, float_e4m3_t const& a5, float_e4m3_t const& a6, float_e4m3_t const& a7,
      intx2_t const& b0, intx2_t const& b1,
      float const& c0, float const& c1, float const& c2, float const& c3,
      float const& c4, float const& c5, float const& c6, float const& c7)
  {
#if defined(HUTE_ARCH_MMA_F8_LIT_GFX938_ENABLED)
    v4f const C0{c0, c1, c2, c3};
    v4f const C1{c4, c5, c6, c7};
    float_e4m3_t const bytes[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    intx2_t const A0 = __builtin_bit_cast(intx2_t, bytes);
    v4f const D0 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A0, b0, C0, true, false);
    v4f const D1 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A0, b1, C1, true, false);
    d0 = D0.x; d1 = D0.y; d2 = D0.z; d3 = D0.w;
    d4 = D1.x; d5 = D1.y; d6 = D1.z; d7 = D1.w;
#else
    HUTE_INVALID_CONTROL_PATH("E4M3 LIT MMAC requires gfx938 or gfx946.");
#endif
  }
};

struct GFX938_16x64x64_F32F8F8F32E4M3E4M3_NT_LIT
{
  using DRegisters = float[16];
  using ARegisters = float[4];
  using BRegisters = intx2_t[8];
  using CRegisters = float[16];
  HUTE_HOST_DEVICE static void
  fma(float& d0,  float& d1,  float& d2,  float& d3,
      float& d4,  float& d5,  float& d6,  float& d7,
      float& d8,  float& d9,  float& d10, float& d11,
      float& d12, float& d13, float& d14, float& d15,
      float const& a0, float const& a1, float const& a2, float const& a3,
      intx2_t const& b0, intx2_t const& b1, intx2_t const& b2, intx2_t const& b3,
      intx2_t const& b4, intx2_t const& b5, intx2_t const& b6, intx2_t const& b7,
      float const& c0,  float const& c1,  float const& c2,  float const& c3,
      float const& c4,  float const& c5,  float const& c6,  float const& c7,
      float const& c8,  float const& c9,  float const& c10, float const& c11,
      float const& c12, float const& c13, float const& c14, float const& c15)
  {
#if defined(HUTE_ARCH_MMA_F8_LIT_GFX938_ENABLED)
    v4f const C0{c0, c2, c4, c6};
    v4f const C1{c1, c3, c5, c7};
    v4f const C2{c8, c10, c12, c14};
    v4f const C3{c9, c11, c13, c15};
    intx2_t const A0 = __builtin_bit_cast(intx2_t, v2f{a0, a1});
    intx2_t const A1 = __builtin_bit_cast(intx2_t, v2f{a2, a3});
    v4f D0 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A0, b0, C0, true, false);
    v4f D1 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A0, b2, C1, true, false);
    v4f D2 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A0, b4, C2, true, false);
    v4f D3 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A0, b6, C3, true, false);
    D0 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A1, b1, D0, true, false);
    D1 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A1, b3, D1, true, false);
    D2 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A1, b5, D2, true, false);
    D3 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A1, b7, D3, true, false);
    d0 = D0.x;  d1 = D1.x;  d2 = D0.y;  d3 = D1.y;
    d4 = D0.z;  d5 = D1.z;  d6 = D0.w;  d7 = D1.w;
    d8 = D2.x;  d9 = D3.x;  d10 = D2.y; d11 = D3.y;
    d12 = D2.z; d13 = D3.z; d14 = D2.w; d15 = D3.w;
#else
    HUTE_INVALID_CONTROL_PATH("E4M3 LIT MMAC requires gfx938 or gfx946.");
#endif
  }
};

} // namespace hute
