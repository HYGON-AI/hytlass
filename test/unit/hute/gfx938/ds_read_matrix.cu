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

#include <algorithm>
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
constexpr int kBytesPerLane = 16;
constexpr int kTileBytes = kWarpSize * kBytesPerLane;
// Some instruction formats read a strided subset of the LDS allocation.
constexpr int kLdsBytes = 4 * kTileBytes;

#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
// Both paths read the same LDS data written by ordinary stores.
template <class T, bool Trans, int Rows, int Cols, int Format>
__device__ auto ds_read_matrix_reference(void* smem) {
  if constexpr (sizeof(T) == 2 && Trans) {
    return __builtin_hcu_ds_read_matrix_trans_format_u16(
        (DsReadMatrixB16LdsPtr)smem, 0, Rows, Cols, Format);
  } else if constexpr (sizeof(T) == 2) {
    return __builtin_hcu_ds_read_matrix_format_u16(
        (DsReadMatrixB16LdsPtr)smem, 0, Rows, Cols, Format);
  } else if constexpr (Trans) {
    return __builtin_hcu_ds_read_matrix_trans_format_u8(
        (DsReadMatrixB8LdsPtr)smem, 0, Rows, Cols, Format);
  } else {
    return __builtin_hcu_ds_read_matrix_format_u8(
        (DsReadMatrixB8LdsPtr)smem, 0, Rows, Cols, Format);
  }
}
#endif

template <class Op, bool Trans, int Rows, int Cols, int Format>
__global__ void DS_READ_MATRIX_test_device(const uint8_t* input, uint8_t* output,
                                           uint8_t* reference) {
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
  using Register = std::remove_extent_t<typename Op::DRegisters>;
  using T = std::conditional_t<sizeof(Register) == 2, half_t, uint8_t>;
  using FragmentLayout = Layout<Int<kBytesPerLane / sizeof(T)>>;
  using Bytes = array<uint8_t, kBytesPerLane>;

  __shared__ __align__(256) uint8_t smem[kLdsBytes];
  for (int i = threadIdx.x; i < kLdsBytes; i += kWarpSize) {
    smem[i] = input[i];
  }
  __syncthreads();

  auto src = make_tensor(make_smem_ptr(reinterpret_cast<T*>(smem)),
                         FragmentLayout{});
  auto dst = make_tensor<T>(FragmentLayout{});
  copy(Copy_Atom<Op, T>{}, src, dst);

  auto const actual = __builtin_bit_cast(Bytes, recast<uint128_t>(dst)(0));
  auto const expected = __builtin_bit_cast(
      Bytes, (ds_read_matrix_reference<T, Trans, Rows, Cols, Format>(smem)));
  int const lane_offset = int(threadIdx.x) * kBytesPerLane;
  for (int i = 0; i < kBytesPerLane; ++i) {
    output[lane_offset + i] = actual[i];
    reference[lane_offset + i] = expected[i];
  }
#endif
}

template <class Op, bool Trans, int Rows, int Cols, int Format>
void DS_READ_MATRIX_test() {
  thrust::host_vector<uint8_t> input(kLdsBytes);
  thrust::device_vector<uint8_t> d_output(kTileBytes);
  thrust::device_vector<uint8_t> d_reference(kTileBytes);
  thrust::host_vector<int> source_addresses(kTileBytes);

  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < kLdsBytes; ++i) {
      input[i] = static_cast<uint8_t>((i + kLdsBytes) >> (8 * pass));
    }
    thrust::device_vector<uint8_t> d_input = input;
    DS_READ_MATRIX_test_device<Op, Trans, Rows, Cols, Format><<<1, kWarpSize>>>(
        thrust::raw_pointer_cast(d_input.data()),
        thrust::raw_pointer_cast(d_output.data()),
        thrust::raw_pointer_cast(d_reference.data()));
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    thrust::host_vector<uint8_t> output = d_output;
    thrust::host_vector<uint8_t> reference = d_reference;
    for (int i = 0; i < kTileBytes; ++i) {
      EXPECT_EQ(output[i], reference[i])
          << "pass " << pass << ", lane " << i / kBytesPerLane
          << ", byte " << i % kBytesPerLane;
      source_addresses[i] |= int(output[i]) << (8 * pass);
    }
  }

  // Every register byte must come from a distinct, initialized LDS address.
  std::sort(source_addresses.begin(), source_addresses.end());
  EXPECT_GE(source_addresses.front(), kLdsBytes);
  EXPECT_LT(source_addresses.back(), 2 * kLdsBytes);
  for (int i = 1; i < kTileBytes; ++i) {
    EXPECT_NE(source_addresses[i - 1], source_addresses[i]);
  }
  HYTLASS_TRACE_HOST("ds_read_matrix T=" << Trans << " encoding " << Rows << ", "
                                        << Cols << ", " << Format);
}

TEST(GFX938_HuTe, DS_READ_MATRIX_FORMAT_M32x16_B16) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16, false, 2, 1, 0>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_FORMAT_M32x16_B16_ALT) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16_ALT, false, 2, 1, 1>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_TRANS_FORMAT_16x32_B16_ALT2) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_TRANS_FORMAT_16x32_B16_ALT2, true, 1, 2, 1>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_TRANS_FORMAT_32x16_B16) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x16_B16, true, 2, 1, 0>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_FORMAT_M32x32_B8) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8, false, 2, 2, 0>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_FORMAT_M32x32_B8_ALT2) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8_ALT2, false, 2, 2, 1>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_FORMAT_M64x16_B8_ALT4) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_FORMAT_M64x16_B8_ALT4, false, 3, 1, 2>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_TRANS_FORMAT_64x16_B8) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_TRANS_FORMAT_64x16_B8, true, 3, 1, 0>();
}

TEST(GFX938_HuTe, DS_READ_MATRIX_TRANS_FORMAT_32x32_B8_ALT2) {
  DS_READ_MATRIX_test<GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x32_B8_ALT2, true, 2, 2, 1>();
}

}  // namespace
