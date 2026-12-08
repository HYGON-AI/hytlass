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

set(TEST_SHAPES "--benchmark=${CMAKE_CURRENT_SOURCE_DIR}/regression_shapes.txt")
set(TEST_DIRECT_GROUPED "${TEST_SHAPES}" --c=0 --mode=0 --iterations=0)
set(TEST_SCALE_GROUPED "${TEST_SHAPES}" --c=128 --mode=1 --iterations=0)
set(TEST_SCALE_ZERO_GROUPED "${TEST_SHAPES}" --c=128 --mode=2 --iterations=0)
set(TEST_RANDOM_GROUPED --groups=2 --n=64 --k=64 --c=64 --iterations=0)
set(TEST_SCALE_PERCOL --groups=2 --m=80 --n=48 --k=144 --c=144
  --alpha=1 --beta=0 --iterations=0)
set(TEST_PROFILING "${TEST_SHAPES}" --c=128 --mode=2 --warmup=1 --iterations=1)
set(TEST_HELP --help)

set(TEST_CASES
  TEST_DIRECT_GROUPED
  TEST_SCALE_GROUPED
  TEST_SCALE_ZERO_GROUPED
  TEST_RANDOM_GROUPED
  TEST_SCALE_PERCOL
  TEST_PROFILING
  TEST_HELP
  )

set(mixed_dtype_archs ${HYTLASS_HIPCC_ARCHS_ENABLED})
list(FILTER HYTLASS_HIPCC_ARCHS_ENABLED INCLUDE REGEX "^(928|936|938)$")
if(HYTLASS_HIPCC_ARCHS_ENABLED)
  hytlass_example_add_executable(
    hute_gfx928_mixed_dtype_group_gemm
    gfx928_mixed_dtype_grouped_gemm.cu
    TEST_COMMAND_OPTIONS ${TEST_CASES}
    )
endif()

if("938" IN_LIST mixed_dtype_archs)
  set(HYTLASS_HIPCC_ARCHS_ENABLED 938)
  hytlass_example_add_executable(
    gfx938_mixed_dtype_group_gemm
    gfx938_mixed_dtype_group_gemm.cu
    TEST_COMMAND_OPTIONS ${TEST_CASES}
    )
endif()
