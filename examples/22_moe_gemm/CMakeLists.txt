# Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

set(moe_enabled_archs ${HYTLASS_HIPCC_ARCHS_ENABLED})
foreach(example IN ITEMS
    "936;_int8_register_k64_m32n256k64;int8_moe_gemm_register_ab_k64_gfx936.cu;packed_k64n16_transpose"
    "938;;fp8_moe_gemm_mls_a.cu;packed_k64n16"
    "938;_mls_a_m16_pingpong;fp8_moe_gemm_mls_a_m16_pingpong.cu;packed_k64n16"
    "938;_int8_mls_a_m16_pingpong;int8_moe_gemm_mls_a_m16_pingpong.cu;packed_k64n16"
    "938;_register_k64;fp8_moe_gemm_register_ab_k64.cu;packed_k64n16"
    "938;_int8_register_k64_m32n256k64;int8_moe_gemm_register_ab_k64.cu;packed_k64n16"
    "938;_buffer_lds_a;fp8_moe_gemm_direct_lds_a.cu;packed_k64n32"
    "938;_int8_buffer_lds_a;int8_moe_gemm_direct_lds_a.cu;packed_k64n32"
    "938;_cooperative_lds_a;fp8_moe_gemm_direct_lds_a_cooperative.cu;packed_k64n32"
    "938;_int8_cooperative_lds_a;int8_moe_gemm_direct_lds_a_cooperative.cu;packed_k64n32"
    "938;_cooperative_lds_a_dual_window;fp8_moe_gemm_direct_lds_a_cooperative_dual_m.cu;packed_k64n32"
    "938;_int8_cooperative_lds_a_dual_window;int8_moe_gemm_direct_lds_a_cooperative_dual_m.cu;packed_k64n32"
    "938;_wasp;fp8_moe_gemm_warp_specialized.cu;packed_k64n32"
    "938;_int8_wasp;int8_moe_gemm_warp_specialized.cu;packed_k64n32"
    "938;_buffer_lds_a_register_bn;fp8_moe_gemm_buffer_lds_a_register_bn.cu;packed_k64n16")
  list(GET example 0 arch)
  if(NOT arch IN_LIST moe_enabled_archs)
    continue()
  endif()
  list(GET example 1 suffix)
  list(GET example 2 source)
  list(GET example 3 packed_format)
  set(base hute_gfx${arch}_moe_gemm${suffix})
  set(HYTLASS_HIPCC_ARCHS_ENABLED ${arch})

  set(moe_cxx_options -mno-ls-ooo -fno-strict-aliasing)
  if(arch STREQUAL "938")
    list(APPEND moe_cxx_options "SHELL:-mllvm -enable-num-vgprs-512=true")
    if(base MATCHES "cooperative_lds_a|wasp")
      list(APPEND moe_cxx_options "SHELL:-mllvm -support-768-vgprs=true")
    endif()
  endif()

  foreach(format IN ITEMS ${packed_format} column_major)
    set(target ${base}_${format})
    hytlass_example_add_executable(${target} ${source})
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:${moe_cxx_options}>"
      "$<$<STREQUAL:${format},column_major>:-DHYTLASS_MOE_B_STORAGE_COLUMN_MAJOR=1>")
  endforeach()
endforeach()
