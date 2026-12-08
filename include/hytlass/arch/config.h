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
/*! \file
    \brief HYTLASS architecture targets and instruction capabilities.
*/
#pragma once

#if defined(__gfx906__)
#  define HYTLASS_TARGET_GFX906_ENABLED 1
#endif

#if defined(__gfx926__)
#  define HYTLASS_TARGET_GFX926_ENABLED 1
#endif

#if defined(__gfx928__)
#  define HYTLASS_TARGET_GFX928_ENABLED 1
#endif

#if defined(__gfx92a__)
#  define HYTLASS_TARGET_GFX92A_ENABLED 1
#endif

#if defined(__gfx936__)
#  define HYTLASS_TARGET_GFX936_ENABLED 1
#endif

#if defined(__gfx938__)
#  define HYTLASS_TARGET_GFX938_ENABLED 1
#endif

#if defined(__gfx946__)
#  define HYTLASS_TARGET_GFX946_ENABLED 1
#endif

// Targets sharing the gfx928 MMAC and DS_READ_M interfaces.
#if defined(HYTLASS_TARGET_GFX928_ENABLED) || \
    defined(HYTLASS_TARGET_GFX936_ENABLED) || \
    defined(HYTLASS_TARGET_GFX938_ENABLED)
#  define HYTLASS_ARCH_GFX928_FAMILY_ENABLED 1
#endif

#if defined(HYTLASS_TARGET_GFX906_ENABLED) || \
    defined(HYTLASS_TARGET_GFX936_ENABLED) || \
    defined(HYTLASS_TARGET_GFX938_ENABLED)
#  define HYTLASS_ARCH_DP2A_GFX906_ENABLED 1
#  define HYTLASS_ARCH_DP4A_GFX906_ENABLED 1
#endif

#if defined(HYTLASS_TARGET_GFX926_ENABLED)
#  define HYTLASS_ARCH_MMA_GFX926_ENABLED 1
#endif

// gfx92a and gfx946 also expose the gfx928 instruction interfaces.
#if defined(HYTLASS_ARCH_GFX928_FAMILY_ENABLED) || \
    defined(HYTLASS_TARGET_GFX92A_ENABLED) || \
    defined(HYTLASS_TARGET_GFX946_ENABLED)
#  define HYTLASS_ARCH_MMAC_GFX928_ENABLED 1
#  define HYTLASS_ARCH_DS_READ_M_GFX928_ENABLED 1
#endif

// The async MUBUF forms used by the gfx936 Copy atoms start at gfx936.
#if defined(HYTLASS_TARGET_GFX936_ENABLED) || \
    defined(HYTLASS_TARGET_GFX938_ENABLED) || \
    defined(HYTLASS_TARGET_GFX946_ENABLED)
#  define HYTLASS_ARCH_DIRECT_TO_LDS_GFX936_ENABLED 1
#endif

// gfx938 extensions used by HuTe.
#if defined(HYTLASS_TARGET_GFX938_ENABLED)
  // MLS_A forms implemented by copy_gfx938.hpp.
#  define HYTLASS_ARCH_MLS_GFX938_ENABLED 1
#  define HYTLASS_ARCH_DS_READ_MATRIX_GFX938_ENABLED 1
#  define HYTLASS_ARCH_MMA_LIT_GFX938_ENABLED 1
#endif

// gfx938 and gfx946 share the E4M3 LIT builtin.
#if defined(HYTLASS_TARGET_GFX938_ENABLED) || defined(HYTLASS_TARGET_GFX946_ENABLED)
#  define HYTLASS_ARCH_MMA_F8_LIT_GFX938_ENABLED 1
#endif

// FP8 conversions shared by gfx938 and gfx946.
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && \
    (defined(HYTLASS_TARGET_GFX938_ENABLED) || \
     defined(HYTLASS_TARGET_GFX946_ENABLED))
#  define HYTLASS_ARCH_FP8_CVT_GFX938_ENABLED 1
#endif

// Enable TCC padding only for gfx928.
#if defined(HYTLASS_TARGET_GFX928_ENABLED)
#  define HYTLASS_ARCH_TCC_PADDING_GFX928_ENABLED 1
#endif
