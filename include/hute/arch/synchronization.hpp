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

namespace hute
{
HUTE_DEVICE void
scheduler_barrier()
{
  __builtin_amdgcn_sched_barrier(0);
}

HUTE_DEVICE void
scheduler_memory_barrier()
{
  scheduler_barrier();
  asm volatile("" ::: "memory");
  scheduler_barrier();
}

template <int Priority>
HUTE_DEVICE void
set_warp_priority()
{
  static_assert(Priority >= 0 && Priority <= 3,
                "Warp priority must be in [0, 3].");
  hute::scheduler_barrier();
  asm volatile("s_setprio %0" : : "n"(Priority));
  hute::scheduler_barrier();
}

template <int PendingLdsOps>
HUTE_DEVICE void
wait_lgkmcnt()
{
  static_assert(PendingLdsOps >= 0 && PendingLdsOps <= 15,
                "lgkmcnt immediate must be in [0,15].");
  hute::scheduler_barrier();
  __builtin_amdgcn_s_waitcnt(0xc07f | (PendingLdsOps << 8));
  hute::scheduler_barrier();
}

template <int PendingGlobalOps>
HUTE_DEVICE void
wait_vmcnt()
{
  static_assert(PendingGlobalOps >= 0 && PendingGlobalOps <= 63,
                "vmcnt immediate must be in [0,63].");
  hute::scheduler_barrier();
  // GFX9 splits VM_CNT across bits [15:14] and [3:0].
  __builtin_amdgcn_s_waitcnt(
      0x0f70 | (PendingGlobalOps & 15) |
      ((PendingGlobalOps & 48) << 10));
  hute::scheduler_barrier();
}

HUTE_DEVICE void
s_barrier()
{
  hute::scheduler_barrier();
  asm volatile("s_barrier" ::: "memory");
  hute::scheduler_barrier();
}

HUTE_DEVICE void
asyncmark()
{
  __builtin_amdgcn_asyncmark();
}

template <int PendingMarks>
HUTE_DEVICE void
wait_asyncmark()
{
  static_assert(PendingMarks >= 0 && PendingMarks <= 0xffff,
                "wait_asyncmark pending mark count must fit unsigned short.");
  __builtin_amdgcn_wait_asyncmark(static_cast<unsigned short>(PendingMarks));
}

} // namespace hute
