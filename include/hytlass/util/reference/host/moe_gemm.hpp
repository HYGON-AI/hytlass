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

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "hytlass/gemm_coord.h"
#include "hytlass/layout/matrix.h"
#include "hytlass/numeric_types.h"
#include "hytlass/tensor_ref.h"

namespace hytlass::reference::host {

enum class MoEFusion { Linear, Ordered, RowAlpha };

// Logical expert rows are either a fixed capacity or explicit segment origins.
// Metadata and matrix/scale allocations remain owned by the caller.
struct MoEGemmProblem {
  int32_t experts = 0;
  int64_t n = 0, k = 0;
  int32_t const* counts = nullptr;
  int64_t const* offsets = nullptr;
  int64_t capacity = 0, storage_rows = 0;
  bool masked = false;
};

struct MoEScaleView {
  float const* data = nullptr;
  uint64_t elements = 0;
  int64_t origin = 0, stride = 0, expert_stride = 0;
};

inline uint16_t bf16_rne_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u)
    return (bits & 0x007fffffu) ? uint16_t(0x7fff) : uint16_t(bits >> 16);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline uint16_t fp16_rne_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t const sign = (bits >> 16) & 0x8000u;
  uint32_t const fraction = bits & 0x7fffffu;
  int const exponent = int((bits >> 23) & 255u);
  if (exponent == 255)
    return uint16_t(sign | (fraction ? 0x7e00u : 0x7c00u));
  int const e = exponent - 127 + 15;
  if (e >= 31) return uint16_t(sign | 0x7c00u);
  if (e < -10) return uint16_t(sign);
  if (e <= 0) {
    uint32_t const mantissa = fraction | 0x800000u;
    int const shift = 14 - e;
    return uint16_t(sign | ((mantissa + ((1u << (shift - 1)) - 1u) +
                            ((mantissa >> shift) & 1u)) >> shift));
  }
  return uint16_t(sign | ((uint32_t(e) << 10) +
                         ((fraction + 0xfffu + ((fraction >> 13) & 1u)) >> 13)));
}

inline uint64_t moe_reference_index(int64_t origin, int64_t expert,
                                    int64_t pitch, int64_t row,
                                    int64_t leading, int64_t column,
                                    uint64_t elements) {
  if (origin < 0 || expert < 0 || pitch < 0 || row < 0 || leading < 0 ||
      column < 0)
    throw std::invalid_argument("Negative MoE reference address");
  uint64_t result = uint64_t(origin);
  auto add_product = [&](uint64_t x, uint64_t y) {
    if (y && x > (std::numeric_limits<uint64_t>::max() - result) / y)
      throw std::overflow_error("MoE reference address overflow");
    result += x * y;
  };
  add_product(expert, pitch);
  add_product(row, leading);
  add_product(column, 1);
  if (result >= elements)
    throw std::out_of_range("MoE reference allocation range");
  return result;
}

template <class Element>
uint64_t moe_reference_address_limit(Element const* data) {
  if (!data) throw std::invalid_argument("Null MoE reference view");
  constexpr uint64_t offset_limit =
      std::numeric_limits<std::ptrdiff_t>::max() / sizeof(Element);
  uint64_t const address_room =
      std::numeric_limits<uintptr_t>::max() - uintptr_t(data);
  if (address_room < sizeof(Element) - 1)
    throw std::out_of_range("MoE reference address range");
  uint64_t const address_limit =
      (address_room - (sizeof(Element) - 1)) / sizeof(Element);
  return offset_limit < address_limit ? offset_limit : address_limit;
}

// Compute valid output values only. Initialization, output comparison,
// logging and tolerance policy belong to the caller. No production mapping,
// packed traits or ThreadOp participates in this independent oracle.
template <class A, class LayoutA, class B, class LayoutB, class C,
          class LayoutC, class D, class LayoutD, MoEFusion Fusion>
struct MoEGemm {
  void operator()(MoEGemmProblem const& p, float alpha,
                  TensorRef<A const, LayoutA> tensor_a,
                  TensorRef<B const, LayoutB> tensor_b, float beta,
                  TensorRef<C const, LayoutC> tensor_c,
                  TensorRef<D, LayoutD> tensor_d,
                  std::array<int64_t, 4> const& expert_strides,
                  MoEScaleView const& row_scale,
                  MoEScaleView const& column_scale) const;

 private:
  static void compute_expert(gemm::GemmCoord problem, float alpha,
                             TensorRef<A const, LayoutA> tensor_a,
                             TensorRef<B const, LayoutB> tensor_b, float beta,
                             TensorRef<C const, LayoutC> tensor_c,
                             TensorRef<D, LayoutD> tensor_d,
                             MoEScaleView const& row_scale,
                             MoEScaleView const& column_scale,
                             std::array<int64_t, 4> const& row_origins);
};

template <class A, class LayoutA, class B, class LayoutB, class C,
          class LayoutC, class D, class LayoutD, MoEFusion Fusion>
void MoEGemm<A, LayoutA, B, LayoutB, C, LayoutC, D, LayoutD, Fusion>::operator()(
    MoEGemmProblem const& p, float alpha, TensorRef<A const, LayoutA> tensor_a,
    TensorRef<B const, LayoutB> tensor_b, float beta,
    TensorRef<C const, LayoutC> tensor_c, TensorRef<D, LayoutD> tensor_d,
    std::array<int64_t, 4> const& expert_strides,
    MoEScaleView const& row_scale, MoEScaleView const& column_scale) const {
  static_assert(std::is_same_v<D, bfloat16_t> || std::is_same_v<D, half_t>);
  static_assert(LayoutA::kRank == 2 && LayoutB::kRank == 2 &&
                LayoutC::kRank == 2 && LayoutD::kRank == 2);
  constexpr auto max_dimension =
      std::numeric_limits<gemm::GemmCoord::Index>::max();
  if (!p.counts || p.experts <= 0 || p.n <= 0 || p.k < 0 ||
      p.n > max_dimension || p.k > max_dimension ||
      (p.masked ? p.capacity < 0 : !p.offsets || p.storage_rows < 0))
    throw std::invalid_argument("MoE reference requires logical metadata");
  auto bind_matrix = [](auto ref, int expert, int64_t pitch,
                        int64_t& row_origin, int rows, int columns) {
    using Ref = decltype(ref);
    using Layout = typename Ref::Layout;
    using Index = typename Ref::Index;
    using LongIndex = typename Ref::LongIndex;
    using Coord = typename Ref::TensorCoord;
    uint64_t const address_limit = moe_reference_address_limit(ref.data());
    constexpr uint64_t index_limit = std::numeric_limits<LongIndex>::max();
    uint64_t const limit = address_limit < index_limit ? address_limit
                                                       : index_limit;
    int64_t const last_row = row_origin + (rows - 1);
    uint64_t base;
    if constexpr (std::is_same_v<Layout, layout::RowMajor> ||
                  std::is_same_v<Layout, layout::ColumnMajor>) {
      auto offset = [&](int64_t row, int64_t column) {
        if constexpr (std::is_same_v<Layout, layout::RowMajor>) {
          return moe_reference_index(0, expert, pitch, row, ref.stride(0),
                                     column, limit + 1);
        } else {
          return moe_reference_index(0, expert, pitch, column, ref.stride(0),
                                     row, limit + 1);
        }
      };
      (void)offset(last_row, columns - 1);
      base = offset(row_origin, 0);
      row_origin = 0;
    } else {
      if (uint64_t(last_row) > uint64_t(std::numeric_limits<Index>::max()) ||
          uint64_t(columns - 1) > uint64_t(std::numeric_limits<Index>::max())) {
        throw std::invalid_argument("Invalid MoE reference matrix coordinate");
      }
      base = moe_reference_index(0, expert, pitch, 0, 0, 0, limit + 1);
      for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
          auto offset = ref.offset(Coord(Index(row_origin + row), Index(column)));
          if (uint64_t(offset) > address_limit - base) {
            throw std::out_of_range("MoE reference allocation range");
          }
        }
      }
    }
    ref.add_pointer_offset(LongIndex(base));
    return ref;
  };
  auto bind_scale = [](MoEScaleView view, int expert, int64_t origin, int count) {
    uint64_t const limit = moe_reference_address_limit(view.data) + 1;
    uint64_t const elements = view.elements < limit ? view.elements : limit;
    (void)moe_reference_index(view.origin, expert, view.expert_stride,
                             origin + (count - 1), view.stride, 0, elements);
    view.origin = int64_t(moe_reference_index(
        view.origin, expert, view.expert_stride, origin, view.stride, 0,
        elements));
    view.expert_stride = 0;
    return view;
  };
  for (int e = 0; e < p.experts; ++e) {
    int64_t capacity = p.capacity;
    if (!p.masked) {
      int64_t first = p.offsets[e], last = p.offsets[e + 1];
      if (first < 0 || last < first || last > p.storage_rows)
        throw std::invalid_argument("MoE reference offset range");
      capacity = last - first;
    }
    if (p.counts[e] < 0 || p.counts[e] > capacity)
      throw std::invalid_argument("MoE reference counts/capacity");
  }
  for (int expert = 0; expert < p.experts; ++expert) {
    if (!p.counts[expert]) continue;
    gemm::GemmCoord const problem(p.counts[expert], int(p.n), int(p.k));
    int const row_expert = p.masked ? expert : 0;
    int64_t const first_row = p.masked ? 0 : p.offsets[expert];
    std::array<int64_t, 4> row_origins{first_row, 0, first_row, first_row};
    TensorRef<A const, LayoutA> left;
    TensorRef<B const, LayoutB> right;
    TensorRef<C const, LayoutC> source;
    if (problem.k()) {
      left = bind_matrix(tensor_a, row_expert, expert_strides[0],
                         row_origins[0], problem.m(), problem.k());
      right = bind_matrix(tensor_b, expert, expert_strides[1], row_origins[1],
                          problem.k(), problem.n());
    }
    if constexpr (Fusion == MoEFusion::Linear) {
      if (beta != 0) {
        source = bind_matrix(tensor_c, row_expert, expert_strides[2],
                             row_origins[2], problem.m(), problem.n());
      }
    }
    auto dst = bind_matrix(tensor_d, row_expert, expert_strides[3],
                           row_origins[3], problem.m(), problem.n());
    compute_expert(problem, alpha, left, right, beta, source, dst,
                   bind_scale(row_scale, row_expert, first_row, problem.m()),
                   bind_scale(column_scale, expert, 0, problem.n()),
                   row_origins);
  }
}

template <class A, class LayoutA, class B, class LayoutB, class C,
          class LayoutC, class D, class LayoutD, MoEFusion Fusion>
void MoEGemm<A, LayoutA, B, LayoutB, C, LayoutC, D, LayoutD, Fusion>::compute_expert(
    gemm::GemmCoord problem, float alpha, TensorRef<A const, LayoutA> tensor_a,
    TensorRef<B const, LayoutB> tensor_b, float beta,
    TensorRef<C const, LayoutC> tensor_c, TensorRef<D, LayoutD> tensor_d,
    MoEScaleView const& row_scale, MoEScaleView const& column_scale,
    std::array<int64_t, 4> const& row_origins) {
  auto at = [](auto const& ref, int64_t origin, int row,
               int column) -> decltype(auto) {
    using Ref = std::decay_t<decltype(ref)>;
    using Index = typename Ref::Index;
    return ref.at(typename Ref::TensorCoord(Index(origin + row), Index(column)));
  };
  for (int row = 0; row < problem.m(); ++row) {
    for (int column = 0; column < problem.n(); ++column) {
      int64_t integer_accumulator = 0;
      float accumulator = 0;
      for (int reduction = 0; reduction < problem.k(); ++reduction) {
        auto left = at(tensor_a, row_origins[0], row, reduction);
        auto right = at(tensor_b, row_origins[1], reduction, column);
        if constexpr (std::is_same_v<A, int8_t> && std::is_same_v<B, int8_t>) {
          integer_accumulator += int64_t(left) * int64_t(right);
        } else {
          accumulator = std::fma(float(left), float(right), accumulator);
        }
      }
      if constexpr (std::is_same_v<A, int8_t> && std::is_same_v<B, int8_t>) {
        accumulator = float(integer_accumulator);
      }
      float const row_factor =
          row_scale.data[row_scale.origin + row * row_scale.stride];
      float const column_factor =
          column_scale.data[column_scale.origin + column * column_scale.stride];
      float result;
      if constexpr (Fusion == MoEFusion::Linear) {
        float const term = alpha * (accumulator * (row_factor * column_factor));
        result = beta == 0 ? term : std::fma(
            beta, float(at(tensor_c, row_origins[2], row, column)), term);
      } else if constexpr (Fusion == MoEFusion::RowAlpha) {
        result = (accumulator * (row_factor * alpha)) * column_factor;
      } else {
        result = (accumulator * row_factor) * column_factor;
      }
      uint16_t bits;
      if constexpr (std::is_same_v<D, bfloat16_t>) {
        bits = bf16_rne_bits(result);
      } else {
        bits = fp16_rne_bits(result);
      }
      std::memcpy(&at(tensor_d, row_origins[3], row, column), &bits, sizeof(bits));
    }
  }
}

}  // namespace hytlass::reference::host
