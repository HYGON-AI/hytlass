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

#include <hute/atom/copy_traits_gfx928.hpp>
#include <hute/tensor.hpp>
#include <hytlass/trace.h>

namespace {

using namespace hute;

constexpr int kWarpSize = 64;
constexpr int kScalarOffset = 32;
constexpr int kLaneStride = 32;
constexpr int kSecondBase = kWarpSize * kLaneStride;
constexpr int kSequenceStep = 128;

thrust::host_vector<uint8_t> make_input(int count) {
  std::mt19937 generator(2026);
  thrust::host_vector<uint8_t> input(count);
  for (auto& value : input) {
    value = static_cast<uint8_t>(generator());
  }
  return input;
}

__global__ void WARP64_SHUFFLE_B32_test_device(const uint32_t* input,
                                              uint32_t* output) {
  int const thread = threadIdx.x;
  uint32_t value = input[thread];
  auto src = make_tensor(make_rmem_ptr(&value), Layout<_1>{});
  auto dst = make_tensor<uint32_t>(Layout<_1>{});
  using Op = WARP64_SHUFFLE_B32<Warp64ShuffleTranspose16x4>;
  copy(Copy_Atom<Op, uint32_t>{}, src, dst);
  output[thread] = dst(0);
}

void WARP64_SHUFFLE_B32_test() {
  constexpr int kThreads = 2 * kWarpSize;
  thrust::host_vector<uint32_t> input(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    input[i] = 0x80000000u + i * 0x10101u;
  }
  thrust::device_vector<uint32_t> d_input = input;
  thrust::device_vector<uint32_t> d_output(kThreads);
  WARP64_SHUFFLE_B32_test_device<<<1, kThreads>>>(
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()));
  ASSERT_EQ(hipGetLastError(), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  thrust::host_vector<uint32_t> output = d_output;
  for (int thread = 0; thread < kThreads; ++thread) {
    int const lane = thread % kWarpSize;
    int const source_lane = 4 * (lane % 16) + lane / 16;
    EXPECT_EQ(output[thread], input[thread - lane + source_lane]) << thread;
  }
  HYTLASS_TRACE_HOST("WARP64_SHUFFLE_B32");
}

template <class TS, class TD>
__global__ void BUFFER_LOAD_test_device(const uint8_t* input, uint8_t* output,
                                        uint32_t input_bytes) {
  int const lane = threadIdx.x;
  auto const srsrc = make_mubuf_srsrc(input, input_bytes);
  auto src = make_tensor(
      make_mubuf_ptr<TS const>(srsrc, lane * kLaneStride, kScalarOffset),
      Layout<_1>{});
  auto dst = make_tensor<TD>(Layout<_1>{});
  using Op = BUFFER_LOAD<TS, TD>;
  using Atom = Copy_Atom<Op, TD>;
  auto atom = Atom{}.with(MubufTransactionMask<1>{uint32_t(lane % 3 != 0)});
  copy(atom, src, dst);

  auto const bytes = __builtin_bit_cast(array<uint8_t, sizeof(TD)>, dst(0));
  for (int i = 0; i < sizeof(TD); ++i) {
    output[lane * sizeof(TD) + i] = bytes[i];
  }
}

template <class TS, class TD = TS>
void BUFFER_LOAD_test() {
  SCOPED_TRACE(testing::Message() << sizeof(TS) << " -> " << sizeof(TD));
  auto input = make_input(kScalarOffset + kWarpSize * kLaneStride);
  thrust::device_vector<uint8_t> d_input = input;
  thrust::device_vector<uint8_t> d_output(kWarpSize * sizeof(TD));
  BUFFER_LOAD_test_device<TS, TD><<<1, kWarpSize>>>(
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
  HYTLASS_TRACE_HOST("BUFFER_LOAD " << sizeof(TS) << " -> " << sizeof(TD));
}

template <int Bytes, bool UseScalarStep>
__global__ void MUBUF_LOAD_SEQUENCE_test_device(const uint8_t* input,
                                                 uint8_t* output,
                                                 uint32_t input_bytes) {
  int const lane = threadIdx.x;
  auto const srsrc = make_mubuf_srsrc(input, input_bytes);
  uint32_t const lane_offset = lane * kLaneStride;
  auto const bases = make_tuple(lane_offset, lane_offset + kSecondBase);
  using Op = MUBUF_LOAD_SEQUENCE<Bytes, MubufPair64Pattern>;
  auto dst = make_tensor<typename Op::Register>(Layout<_4>{});
  if constexpr (UseScalarStep) {
    Op::copy(srsrc, bases, kScalarOffset, kSequenceStep, dst);
  } else {
    Op::copy(srsrc, kScalarOffset, bases, dst);
  }

  for (int transaction = 0; transaction < 4; ++transaction) {
    auto const bytes =
        __builtin_bit_cast(array<uint8_t, Bytes>, dst(transaction));
    for (int i = 0; i < Bytes; ++i) {
      output[(lane * 4 + transaction) * Bytes + i] = bytes[i];
    }
  }
}

template <int Bytes, bool UseScalarStep>
void MUBUF_LOAD_SEQUENCE_test() {
  SCOPED_TRACE(testing::Message() << Bytes << " bytes, scalar step "
                                  << UseScalarStep);
  auto input = make_input(kScalarOffset + 2 * kSecondBase + kSequenceStep);
  thrust::device_vector<uint8_t> d_input = input;
  thrust::device_vector<uint8_t> d_output(kWarpSize * 4 * Bytes);
  MUBUF_LOAD_SEQUENCE_test_device<Bytes, UseScalarStep><<<1, kWarpSize>>>(
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()), input.size());
  ASSERT_EQ(hipGetLastError(), hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  thrust::host_vector<uint8_t> output = d_output;
  constexpr int kStep = UseScalarStep ? kSequenceStep : 64;
  for (int lane = 0; lane < kWarpSize; ++lane) {
    for (int transaction = 0; transaction < 4; ++transaction) {
      int const source_offset = kScalarOffset + lane * kLaneStride +
                                (transaction / 2) * kSecondBase +
                                (transaction % 2) * kStep;
      for (int i = 0; i < Bytes; ++i) {
        EXPECT_EQ(output[(lane * 4 + transaction) * Bytes + i],
                  input[source_offset + i])
            << "lane " << lane << ", transaction " << transaction
            << ", byte " << i;
      }
    }
  }
  HYTLASS_TRACE_HOST("MUBUF_LOAD_SEQUENCE " << Bytes << " bytes, step " << kStep);
}

TEST(GFX928_HuTe, WARP64_SHUFFLE_B32) { WARP64_SHUFFLE_B32_test(); }

TEST(GFX928_HuTe, BUFFER_LOAD) {
  BUFFER_LOAD_test<uint8_t>();
  BUFFER_LOAD_test<uint8_t, uint32_t>();
  BUFFER_LOAD_test<uint16_t>();
  BUFFER_LOAD_test<uint16_t, uint32_t>();
  BUFFER_LOAD_test<uint32_t>();
  BUFFER_LOAD_test<uint64_t>();
  BUFFER_LOAD_test<uint128_t, uint32x4_t>();
}

TEST(GFX928_HuTe, MUBUF_LOAD_SEQUENCE) {
  for_each(seq<1, 2, 4, 8, 16>{}, [](auto bytes) {
    MUBUF_LOAD_SEQUENCE_test<decltype(bytes)::value, false>();
    MUBUF_LOAD_SEQUENCE_test<decltype(bytes)::value, true>();
  });
}

}  // namespace
