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

#include "hytlass/hytlass.h"

// Native MMAC register ABI. The gfx938/gfx946 instructions retain the gfx928/gfx936
// lane layout when LIT, LTS and integer saturation are all disabled. gfx946
// replaces the removed FP32 K=8 instruction with two native FP32 K=4 operations.
#if defined(__gfx928__) || defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
namespace hytlass::arch::detail {

typedef float MmacFloat2 __attribute__((ext_vector_type(2)));
typedef float MmacFloat4 __attribute__((ext_vector_type(4)));
typedef __fp16 MmacHalf4 __attribute__((ext_vector_type(4)));
typedef short MmacBfloat4 __attribute__((ext_vector_type(4)));
typedef int MmacInt2 __attribute__((ext_vector_type(2)));
typedef int MmacInt4 __attribute__((ext_vector_type(4)));

HYTLASS_DEVICE
MmacFloat4 mmac_f32_16x16x8_f32(MmacFloat2 a, MmacFloat2 b, MmacFloat4 c) {
#if defined(__gfx946__)
  // gfx946 ISA 3.14.2 removes V_MMAC_16X16X8_F32 but retains K=4 (opcode 964).
  // K=8 stores k=2*(lane/16)+{0,1} in each lane; K=4 stores k=lane/16.
  // Repack A/B into contiguous K halves, preserving the existing C/D layout
  // and the K accumulation order. Selecting x/y must happen AFTER the shuffle.
  int lane = int(__lane_id());
  int source_lane = lane % 16 + (lane / 32) * 16;
  int element = (lane / 16) % 2;
  MmacFloat2 a_lo = {__shfl(a.x, source_lane, 64), __shfl(a.y, source_lane, 64)};
  MmacFloat2 b_lo = {__shfl(b.x, source_lane, 64), __shfl(b.y, source_lane, 64)};
  MmacFloat2 a_hi = {__shfl(a.x, source_lane + 32, 64), __shfl(a.y, source_lane + 32, 64)};
  MmacFloat2 b_hi = {__shfl(b.x, source_lane + 32, 64), __shfl(b.y, source_lane + 32, 64)};

  // VSTEP=0, LTS=0: four consecutive accumulator registers, no transpose.
  asm volatile("v_mmac_16x16x4_f32 %0, %1, %2, %0 vstep:0\n\t"
               : "+v"(c) : "v"(a_lo[element]), "v"(b_lo[element]));
  asm volatile("v_mmac_16x16x4_f32 %0, %1, %2, %0 vstep:0\n\t"
               : "+v"(c) : "v"(a_hi[element]), "v"(b_hi[element]));
  return c;
#else
  return __builtin_hcu_mmac_f32_16x16x8f32(a, b, c);
#endif
}

HYTLASS_DEVICE
MmacFloat4 mmac_f32_16x16x8_tf32(MmacFloat2 a, MmacFloat2 b, MmacFloat4 c) {
  return __builtin_hcu_mmac_f32_16x16x8tf32(a, b, c);
}

HYTLASS_DEVICE
MmacFloat4 mmac_f32_16x16x16_f16(MmacHalf4 a, MmacHalf4 b, MmacFloat4 c) {
  return __builtin_hcu_mmac_f32_16x16x16f16(a, b, c);
}

HYTLASS_DEVICE
MmacFloat4 mmac_f32_16x16x16_bf16(MmacBfloat4 a, MmacBfloat4 b, MmacFloat4 c) {
  return __builtin_hcu_mmac_f32_16x16x16bf16(a, b, c);
}

HYTLASS_DEVICE
MmacInt4 mmac_i32_16x16x32_i8(long a, long b, MmacInt4 c) {
  return __builtin_hcu_mmac_i32_16x16x32i8(a, b, c);
}

HYTLASS_DEVICE
MmacInt4 mmac_i32_16x16x32_u8(long a, long b, MmacInt4 c) {
  return __builtin_hcu_mmac_i32_16x16x32u8(a, b, c);
}

} // namespace hytlass::arch::detail
#endif
