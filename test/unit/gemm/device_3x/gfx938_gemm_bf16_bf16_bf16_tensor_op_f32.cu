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

#include "gemm_arch_test_helpers.hpp"

namespace {

using hute::Shape;
using namespace test::gemm::device::detail;

using Element = hytlass::bfloat16_t;
using TileShape = Shape<_64, _128, _64>;
using WarpShape = Shape<_2, _1, _1>;
using InstructionShape = Shape<_16, _16, _16>;
constexpr int kAlignment = 128 / hute::sizeof_bits_v<Element>;

template <class LayoutA, class LayoutB>
using TestGemm =
    typename Gfx938GemmConfig<Element, float, LayoutA, LayoutB, TileShape,
                              WarpShape, InstructionShape, kAlignment>::Gemm;

TEST(GFX938_Device_Gemm_bf16t_bf16t_bf16n_tensor_op_f32, 64x128x64) {
  using Gemm = TestGemm<RowMajor, RowMajor>;
  EXPECT_TRUE(test::gemm::device::TestAll<Gemm>());
}

TEST(GFX938_Device_Gemm_bf16t_bf16n_bf16n_tensor_op_f32, 64x128x64) {
  using Gemm = TestGemm<RowMajor, ColumnMajor>;
  EXPECT_TRUE(test::gemm::device::TestAll<Gemm>());
}

TEST(GFX938_Device_Gemm_bf16n_bf16t_bf16n_tensor_op_f32, 64x128x64) {
  using Gemm = TestGemm<ColumnMajor, RowMajor>;
  EXPECT_TRUE(test::gemm::device::TestAll<Gemm>());
}

TEST(GFX938_Device_Gemm_bf16n_bf16n_bf16n_tensor_op_f32, 64x128x64) {
  using Gemm = TestGemm<ColumnMajor, ColumnMajor>;
  EXPECT_TRUE(test::gemm::device::TestAll<Gemm>());
}

}  // namespace
