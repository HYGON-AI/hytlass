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
    \brief HuTe architecture capability adapter.

    Maps canonical HYTLASS capabilities to HuTe-local feature macros.
    Do not perform target detection in this file.
*/
#pragma once

#include <hytlass/arch/config.h>

// MMA and dot-product operations.
#if defined(HYTLASS_ARCH_DP2A_GFX906_ENABLED)
#  define HUTE_ARCH_DP2A_GFX906_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_DP4A_GFX906_ENABLED)
#  define HUTE_ARCH_DP4A_GFX906_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_MMA_GFX926_ENABLED)
#  define HUTE_ARCH_MMA_GFX926_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_MMAC_GFX928_ENABLED)
#  define HUTE_ARCH_MMA_GFX928_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_MMA_LIT_GFX938_ENABLED)
#  define HUTE_ARCH_MMA_LIT_GFX938_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_MMA_F8_LIT_GFX938_ENABLED)
#  define HUTE_ARCH_MMA_F8_LIT_GFX938_ENABLED 1
#endif

// Copy operations.
#if defined(HYTLASS_ARCH_DS_READ_M_GFX928_ENABLED)
#  define HUTE_ARCH_DS_READ_M_GFX928_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_DIRECT_TO_LDS_GFX936_ENABLED)
#  define HUTE_ARCH_DIRECT_TO_LDS_GFX936_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_MLS_GFX938_ENABLED)
#  define HUTE_ARCH_MLS_GFX938_ENABLED 1
#endif

#if defined(HYTLASS_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
#  define HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED 1
#endif
