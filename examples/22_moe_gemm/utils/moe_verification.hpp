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
#include "hytlass/arch/mma.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../../common/helper.h"
#include "moe_input_metadata.hpp"
#include "../collective/fusion_operation.hpp"
#include "hytlass/util/reference/host/moe_gemm.hpp"
#include "hytlass/matrix_shape.h"
#include "hytlass/layout/matrix.h"
#include "hytlass/util/device_memory.h"
#include "hytlass/util/reference/device/gemm.h"
#include "hytlass/util/reference/device/tensor_compare.h"

namespace hytlass::example::moe::reference {

enum class ScaleOrder { LinearCombination, RowThenColumn, RowAlphaThenColumn };

template <ScaleOrder Order, class ElementC, class ElementD>
__global__ void scale_reference(float const* acc, ElementC const* source,
                                ElementD* output, float const* row_scale,
                                float const* channel_scale, uint64_t first,
                                uint64_t rows, uint64_t n, float alpha,
                                float beta) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * n;
       i += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t const row = first + i / n;
    uint64_t const column = i % n;
    uint64_t const index = row * n + column;
    if constexpr (Order == ScaleOrder::LinearCombination) {
      float const scaled = acc[index] * (row_scale[row] * channel_scale[column]);
      float const term = alpha * scaled;
      output[index] = ElementD(beta == 0 ? term : fmaf(beta, float(source[index]), term));
    } else if constexpr (Order == ScaleOrder::RowAlphaThenColumn) {
      float const scaled = acc[index] * (row_scale[row] * alpha);
      output[index] = ElementD(scaled * channel_scale[column]);
    } else {
      float const scaled = acc[index] * row_scale[row];
      output[index] = ElementD(scaled * channel_scale[column]);
    }
  }
}

template <ScaleOrder Order,
          class ElementA, class ElementB, class ElementC, class ElementD>
bool verify(utils::InputMetadata const& metadata, int n, int k,
            int64_t lda, ElementA* a, ElementB* source_b, ElementC const* source,
            ElementD const* output, float const* row_scale,
            float const* channel_scale, float alpha, float beta,
            size_t* reference_launches = nullptr) {
  static_assert(sizeof(ElementD) == sizeof(uint16_t));
  using RowMajor = hytlass::layout::RowMajor;
  using ColumnMajor = hytlass::layout::ColumnMajor;
  using ReferenceGemm = hytlass::reference::device::Gemm<
      ElementA, RowMajor, ElementB, ColumnMajor, float, RowMajor, float, float>;

  size_t const elements = utils::detail::allocation_elements<ElementD>(
      {metadata.storage_rows, n});
  if (!elements) return true;
  hytlass::DeviceAllocation<float> accumulator(elements);
  hytlass::DeviceAllocation<ElementD> expected(elements);
  HIP_CHECK(hipMemset(accumulator.get(), 0, accumulator.bytes()));
  for (size_t expert = 0; expert < metadata.counts.size(); ++expert) {
    int64_t const first = metadata.offsets[expert];
    int64_t const rows = metadata.counts[expert];
    if (rows == 0) continue;

    // Chunk the reference launches to bound the reference's int32 grid.
    constexpr int64_t kChunk = 65536;
    for (int64_t row = 0; row < rows; row += kChunk) {
      for (int64_t col = 0; col < n; col += kChunk) {
        int const m_chunk = int(std::min(kChunk, rows - row));
        int const n_chunk = int(std::min(kChunk, int64_t(n) - col));
        hytlass::TensorRef<ElementA, RowMajor> ref_a(
            a + (first + row) * lda, RowMajor(lda));
        hytlass::TensorRef<ElementB, ColumnMajor> ref_b(
            source_b + (int64_t(expert) * n + col) * k, ColumnMajor(k));
        hytlass::TensorRef<float, RowMajor> ref_d(
            accumulator.get() + (first + row) * n + col, RowMajor(n));
        ReferenceGemm{}({m_chunk, n_chunk, k}, 1.f, ref_a, ref_b, 0.f, ref_d, ref_d);
        HIP_CHECK(hipGetLastError());
        if (reference_launches) ++*reference_launches;
      }
    }
    uint64_t const size = uint64_t(rows) * n;
    unsigned const blocks = unsigned(std::min<uint64_t>(65535, (size + 255) / 256));
    scale_reference<Order><<<blocks, 256>>>(
        accumulator.get(), source, expected.get(), row_scale, channel_scale + expert * n,
        uint64_t(first), uint64_t(rows), uint64_t(n), alpha, beta);
    HIP_CHECK(hipGetLastError());

    size_t const offset = size_t(first) * n;
    bool const matches = hytlass::reference::device::BlockCompareEqual(
        reinterpret_cast<uint16_t const*>(output + offset),
        reinterpret_cast<uint16_t const*>(expected.get() + offset), size);
    HIP_CHECK(hipGetLastError());
    if (!matches) return false;
  }
  HIP_CHECK(hipDeviceSynchronize());
  return true;
}


using ReferenceFusion = hytlass::reference::host::MoEFusion;
using hytlass::reference::host::bf16_rne_bits;
using hytlass::reference::host::fp16_rne_bits;
template <class Fusion>
struct ReferenceFusionKind;
template <class D, class F, class C, class S>
struct ReferenceFusionKind<collective::LinCombPerRowColScale<D, F, C, S>> {
  static constexpr auto value = ReferenceFusion::Linear;
};
template <class D, class F, class S, class Stride>
struct ReferenceFusionKind<collective::ScaleAccRowThenColumn<D, F, S, Stride>> {
  static constexpr auto value = ReferenceFusion::Ordered;
};
template <class D, class F, class S, class Stride>
struct ReferenceFusionKind<collective::ScaleAccRowAlphaThenColumn<D, F, S, Stride>> {
  static constexpr auto value = ReferenceFusion::RowAlpha;
};

template <ReferenceFusion Fusion, class Source, class Output>
bool verify_int8(
    utils::InputMetadata const& metadata, int n, int k,
    std::vector<int8_t> const& a, std::vector<int8_t> const& b,
    std::vector<Source> const& c,
    std::vector<float> const& row_scale, std::vector<float> const& column_scale,
    Output const* output, float alpha, float beta, int64_t lda, bool masked) {
  using namespace hytlass::reference::host;
  using hytlass::layout::ColumnMajor;
  using hytlass::layout::RowMajor;
  MoEGemmProblem problem{int32_t(metadata.counts.size()), n, k,
                         metadata.counts.data(), metadata.offsets.data(),
                         metadata.capacity, metadata.storage_rows, masked};
  std::vector<Output> expected(utils::detail::allocation_elements<Output>(
      {metadata.storage_rows, n}));
  int64_t const pitch = masked ? metadata.capacity : 0;
  MoEGemm<int8_t, RowMajor, int8_t, ColumnMajor, Source, RowMajor, Output,
          RowMajor, Fusion>{}(problem, alpha, {a.data(), RowMajor(lda)},
                               {b.data(), ColumnMajor(k)}, beta,
                               {c.data(), RowMajor(n)},
                               {expected.data(), RowMajor(n)},
                               {pitch * lda, int64_t(n) * k, pitch * n, pitch * n},
                               {row_scale.data(), row_scale.size(), 0, 1, pitch},
                               {column_scale.data(), column_scale.size(), 0, 1, n});
  std::vector<Output> actual;
  for (size_t expert = 0; expert < metadata.counts.size(); ++expert) {
    size_t const count = size_t(metadata.counts[expert]) * n;
    if (!count) continue;
    size_t const first = size_t(metadata.offsets[expert]) * n;
    actual.resize(count);
    hytlass::device_memory::copy_to_host(actual.data(), output + first, count);
    for (size_t i = 0; i < count; ++i) {
      if (actual[i].raw() != expected[first + i].raw()) {
        std::cerr << "D mismatch at element " << first + i << '\n';
        return false;
      }
    }
  }
  return true;
}

}  // namespace hytlass::example::moe::reference
