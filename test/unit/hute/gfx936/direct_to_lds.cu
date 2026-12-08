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
#include <random>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <hute/atom/copy_traits_gfx936.hpp>
#include <hute/tensor.hpp>
#include <hytlass/trace.h>

namespace {

using namespace hute;

constexpr int kWarpSize = 64;
constexpr int kScalarOffset = 32;
constexpr int kLaneStride = 16;
constexpr int kSourcePanelStride = (kWarpSize + 4) * kLaneStride;

thrust::host_vector<uint8_t> make_input(int count) {
  std::mt19937 generator(2026);
  thrust::host_vector<uint8_t> input(count);
  for (auto& value : input) {
    value = static_cast<uint8_t>(generator());
  }
  return input;
}

template <class TS, class TD>
__global__ void GLOBAL_DIRECT_TO_LDS_test_device(const uint8_t* input,
                                                 uint8_t* output,
                                                 uint32_t input_bytes) {
#if defined(HUTE_ARCH_DIRECT_TO_LDS_GFX936_ENABLED)
  __shared__ __align__(16) uint8_t smem[kWarpSize * sizeof(TD)];
  int const lane = threadIdx.x;
  for (int i = 0; i < sizeof(TD); ++i) {
    smem[lane * sizeof(TD) + i] = 0xff;
  }
  __syncthreads();
  auto const srsrc = make_mubuf_srsrc(input, input_bytes);
  auto src = make_tensor(
      make_mubuf_ptr<TS const>(srsrc, lane * kLaneStride, kScalarOffset),
      Layout<_1>{});
  auto dst = make_tensor(make_smem_ptr(reinterpret_cast<TD*>(smem) + lane), Layout<_1>{});
  using Op = GFX936_GLOBAL_DIRECT_TO_LDS<TS, TD>;
  using Atom = Copy_Atom<Op, TD>;
  auto atom = Atom{}.with(lane % 3 != 0);
  copy(atom, src, dst);
  asyncmark();
  wait_asyncmark<0>();
  __syncthreads();

  for (int i = 0; i < sizeof(TD); ++i) {
    output[lane * sizeof(TD) + i] = smem[lane * sizeof(TD) + i];
  }
#endif
}

template <class TS, class TD = TS>
void GLOBAL_DIRECT_TO_LDS_test() {
  SCOPED_TRACE(testing::Message() << sizeof(TS) << " -> " << sizeof(TD));
  auto input = make_input(kScalarOffset + kWarpSize * kLaneStride);
  thrust::device_vector<uint8_t> d_input = input;
  thrust::device_vector<uint8_t> d_output(kWarpSize * sizeof(TD));
  GLOBAL_DIRECT_TO_LDS_test_device<TS, TD><<<1, kWarpSize>>>(
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()), input.size());
  ASSERT_EQ(hipGetLastError(), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  thrust::host_vector<uint8_t> output = d_output;
  for (int lane = 0; lane < kWarpSize; ++lane) {
    for (int i = 0; i < sizeof(TD); ++i) {
      uint8_t const expected = lane % 3 != 0 && i < sizeof(TS)
                                   ? input[kScalarOffset + lane * kLaneStride + i]
                                   : 0;
      EXPECT_EQ(output[lane * sizeof(TD) + i], expected)
          << "lane " << lane << ", byte " << i;
    }
  }
  HYTLASS_TRACE_HOST("GFX936_GLOBAL_DIRECT_TO_LDS " << sizeof(TS) << " bytes");
}

template <int Bytes, int Count>
__global__ void MUBUF_TO_LDS_SEQUENCE_test_device(const uint8_t* input,
                                                   uint8_t* output,
                                                   uint32_t input_bytes) {
#if defined(HUTE_ARCH_DIRECT_TO_LDS_GFX936_ENABLED)
  __shared__ __align__(16) uint8_t smem[kWarpSize * Bytes * Count];
  int const lane = threadIdx.x;
  auto const srsrc = make_mubuf_srsrc(input, input_bytes);
  auto const lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
  GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>::copy(
      srsrc, lane * kLaneStride, kScalarOffset, kSourcePanelStride, lds_base);
  asyncmark();
  wait_asyncmark<0>();
  __syncthreads();

  for (int i = lane; i < sizeof(smem); i += kWarpSize) {
    output[i] = smem[i];
  }
#endif
}

template <int Bytes, int Count>
void MUBUF_TO_LDS_SEQUENCE_test() {
  SCOPED_TRACE(testing::Message() << Bytes << " bytes, " << Count << " panels");
  auto input = make_input(kScalarOffset + Count * kSourcePanelStride);
  thrust::device_vector<uint8_t> d_input = input;
  thrust::device_vector<uint8_t> d_output(kWarpSize * Bytes * Count);
  MUBUF_TO_LDS_SEQUENCE_test_device<Bytes, Count><<<1, kWarpSize>>>(
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()), input.size());
  ASSERT_EQ(hipGetLastError(), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  thrust::host_vector<uint8_t> output = d_output;
  for (int transaction = 0; transaction < Count; ++transaction) {
    for (int lane = 0; lane < kWarpSize; ++lane) {
      int const source = kScalarOffset + transaction * kSourcePanelStride +
                         lane * kLaneStride;
      int const target = (transaction * kWarpSize + lane) * Bytes;
      for (int i = 0; i < Bytes; ++i) {
        EXPECT_EQ(output[target + i], input[source + i])
            << "transaction " << transaction << ", lane " << lane
            << ", byte " << i;
      }
    }
  }
  HYTLASS_TRACE_HOST("GFX936_MUBUF_TO_LDS_SEQUENCE " << Bytes << " x " << Count);
}

TEST(GFX936_HuTe, GLOBAL_DIRECT_TO_LDS) {
  GLOBAL_DIRECT_TO_LDS_test<uint8_t, uint32_t>();
  GLOBAL_DIRECT_TO_LDS_test<uint16_t, uint32_t>();
  GLOBAL_DIRECT_TO_LDS_test<uint32_t>();
  GLOBAL_DIRECT_TO_LDS_test<uint64_t>();
  GLOBAL_DIRECT_TO_LDS_test<uint128_t>();
}

TEST(GFX936_HuTe, MUBUF_TO_LDS_SEQUENCE) {
  for_each(seq<4, 8, 16>{}, [](auto bytes) {
    for_each(seq<1, 2, 4, 8>{}, [&](auto count) {
      MUBUF_TO_LDS_SEQUENCE_test<decltype(bytes)::value, decltype(count)::value>();
    });
  });
}

}  // namespace
