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

#include "hytlass_unit_test.h"

#include <cstdint>
#include <type_traits>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <hute/atom/copy_traits_gfx938.hpp>
#include <hute/tensor.hpp>
#include <hytlass/trace.h>

namespace {

using namespace hute;

constexpr int kWarpSize = 64;

template <class Op>
struct MatrixLoadTestTile {
  using Element = std::conditional_t<Op::kElementBits == 8, uint8_t, uint16_t>;
  using Shape = hute::Shape<Int<Op::kLogicalMN>, Int<Op::kLogicalK>>;
  using GmemShape = hute::Shape<Int<Op::kLogicalMN>, Int<Op::kLogicalK>, _1>;
  static constexpr int kLeading =
      (Op::kT == 0 ? Op::kLogicalMN : Op::kLogicalK) + 8;
  using GmemStride = std::conditional_t<Op::kT == 0, Stride<_1, Int<kLeading>, _0>,
                                       Stride<Int<kLeading>, _1, _0>>;
  static constexpr int kSourceElements =
      kLeading * (Op::kT == 0 ? Op::kLogicalK : Op::kLogicalMN);
};

template <class Op, class T = typename MatrixLoadTestTile<Op>::Element>
__global__ void MATRIX_LOAD_test_device(const T* input, T* output) {
#if defined(HUTE_ARCH_MLS_GFX938_ENABLED)
  using Tile = MatrixLoadTestTile<Op>;
  constexpr auto anchors = make_gfx938_mls_smem_layout_atom(Op{});
  __shared__ __align__(256) T smem[cosize_v<decltype(anchors)>];

  auto const gmem = make_tensor(make_gmem_ptr(input), typename Tile::GmemShape{},
                                typename Tile::GmemStride{});
  auto const tiled_copy = make_gfx938_mls_tiled_copy(
      Op{}, gmem, typename Tile::Shape{}, Shape<_1, _1>{}, anchors);
  auto const warp_copy = tiled_copy.get_slice(0);
  auto const coords = make_identity_tensor(typename Tile::GmemShape{});
  auto dst = make_tensor(make_smem_ptr(smem), anchors);
  copy(tiled_copy, warp_copy.partition_S(coords)(_, _, _, 0),
       warp_copy.partition_D(dst));

  asyncmark();
  wait_asyncmark<0>();
  __syncthreads();

  // Read the logical tile with ordinary LDS reads through the element view.
  constexpr auto stage_anchors =
      make_layout(get<0>(anchors), get<1>(anchors), Layout<_1, _0>{});
  auto const read_layout = make_gfx938_mls_smem_read_layout(Op{}, stage_anchors);
  for (int i = threadIdx.x; i < Op::kLdsWriteElements; i += kWarpSize) {
    output[i] = smem[read_layout(i % Op::kLogicalMN, i / Op::kLogicalMN, 0)];
  }
#endif
}

template <class Op>
void MATRIX_LOAD_test() {
  using Tile = MatrixLoadTestTile<Op>;
  using T = typename Tile::Element;
  SCOPED_TRACE(testing::Message() << "T=" << Op::kT);

  // The two byte planes together uniquely distinguish every B8 source address.
  constexpr int kPasses = sizeof(T) == 1 ? 2 : 1;
  thrust::host_vector<T> input(Tile::kSourceElements);
  thrust::device_vector<T> d_output(Op::kLdsWriteElements);
  for (int pass = 0; pass < kPasses; ++pass) {
    for (int i = 0; i < Tile::kSourceElements; ++i) {
      input[i] = static_cast<T>((i + 257) >> (pass * 8));
    }
    thrust::device_vector<T> d_input = input;
    MATRIX_LOAD_test_device<Op><<<1, kWarpSize>>>(
        thrust::raw_pointer_cast(d_input.data()),
        thrust::raw_pointer_cast(d_output.data()));
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    thrust::host_vector<T> output = d_output;
    for (int k = 0; k < Op::kLogicalK; ++k) {
      for (int mn = 0; mn < Op::kLogicalMN; ++mn) {
        int const source = Op::kT == 0 ? mn + k * Tile::kLeading
                                       : mn * Tile::kLeading + k;
        EXPECT_EQ(output[mn + k * Op::kLogicalMN], input[source])
            << "pass " << pass << ", MN " << mn << ", K " << k;
      }
    }
  }
  HYTLASS_TRACE_HOST("matrix_load B" << Op::kElementBits << " "
                                    << Op::kInstructionCols << "x"
                                    << Op::kInstructionRows << " T=" << Op::kT);
}

TEST(GFX938_HuTe, MATRIX_LOAD_32x16_B16) {
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_32x16_B16<0>>();
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_32x16_B16<1>>();
}

TEST(GFX938_HuTe, MATRIX_LOAD_64x16_B16) {
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_64x16_B16<0>>();
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_64x16_B16<1>>();
}

TEST(GFX938_HuTe, MATRIX_LOAD_32x32_B16) {
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_32x32_B16<0>>();
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_32x32_B16<1>>();
}

TEST(GFX938_HuTe, MATRIX_LOAD_64x16_B8) {
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_64x16_B8<0>>();
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_64x16_B8<1>>();
}

TEST(GFX938_HuTe, MATRIX_LOAD_128x16_B8) {
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_128x16_B8<0>>();
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_128x16_B8<1>>();
}

TEST(GFX938_HuTe, MATRIX_LOAD_64x32_B8) {
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_64x32_B8<0>>();
  MATRIX_LOAD_test<GFX938_MATRIX_LOAD_64x32_B8<1>>();
}

}  // namespace
