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

#include <cstdint>
#include <limits>
#include <type_traits>

#include "hytlass/hytlass.h"
#include "hute/tensor.hpp"
#include "moe_types.hpp"

namespace hytlass::example::moe {

template <class ShapeMNK = hute::Shape<int64_t, int64_t, int64_t>>
struct ContiguousMoEProblemShape;
template <class ShapeMNK = hute::Shape<int64_t, int64_t, int64_t>>
struct MaskedMoEProblemShape;

namespace detail {
template <class T> struct IsContiguousProblem : std::false_type {};
template <class S>
struct IsContiguousProblem<ContiguousMoEProblemShape<S>> : std::true_type {};
template <class T> struct IsMaskedProblem : std::false_type {};
template <class S>
struct IsMaskedProblem<MaskedMoEProblemShape<S>> : std::true_type {};
template <class ShapeMNK> struct MaskedExecutionProblem;

// Maps the two public shapes and the internal Masked projection.
template <class T> struct ProblemShapeType;
template <class S> struct ProblemShapeType<ContiguousMoEProblemShape<S>> {
  using type = ContiguousMoEProblemShape<S>;
};
template <class S> struct ProblemShapeType<MaskedMoEProblemShape<S>> {
  using type = MaskedMoEProblemShape<S>;
};
template <class S> struct ProblemShapeType<MaskedExecutionProblem<S>> {
  using type = MaskedMoEProblemShape<S>;
};
template <class T>
using problem_shape_t = typename ProblemShapeType<hute::remove_cvref_t<T>>::type;

template <class T>
inline constexpr bool is_masked_problem_v =
    IsMaskedProblem<problem_shape_t<T>>::value;
template <class T>
inline constexpr bool is_contiguous_problem_v =
    IsContiguousProblem<problem_shape_t<T>>::value;

template <class ShapeMNK, class Problem>
HUTE_DEVICE ShapeMNK group_shape(Problem const& problem, int32_t expert) {
  ShapeMNK result{};
  hute::get<0>(result) = problem.m_counts[expert];
  if constexpr (!hute::is_static<hute::remove_cvref_t<decltype(hute::get<1>(result))>>::value)
    hute::get<1>(result) = problem.n;
  if constexpr (!hute::is_static<hute::remove_cvref_t<decltype(hute::get<2>(result))>>::value)
    hute::get<2>(result) = problem.k;
  return result;
}

template <class Problem>
hytlass::Status validate_problem_dimensions(Problem const& problem) {
  using Shape = typename Problem::UnderlyingProblemShape;
  using N = hute::remove_cvref_t<decltype(hute::get<1>(Shape{}))>;
  using K = hute::remove_cvref_t<decltype(hute::get<2>(Shape{}))>;
  auto const invalid = hytlass::Status::kErrorInvalidProblem;
  if (problem.num_experts <= 0 || problem.n <= 0 || problem.k <= 0 ||
      problem.total_valid_rows < 0 || !problem.m_counts) return invalid;
  if constexpr (hute::is_static<N>::value) {
    if (problem.n != int64_t(N{})) return invalid;
  } else if (problem.n > std::numeric_limits<N>::max()) {
    return hytlass::Status::kErrorNotSupported;
  }
  if constexpr (hute::is_static<K>::value) {
    if (problem.k != int64_t(K{})) return invalid;
  } else if (problem.k > std::numeric_limits<K>::max()) {
    return hytlass::Status::kErrorNotSupported;
  }
  if (uintptr_t(problem.m_counts) % alignof(int32_t) ||
      uintptr_t(problem.m_counts_host) % alignof(int32_t))
    return hytlass::Status::kErrorMisalignedOperand;
  return hytlass::Status::kSuccess;
}

// Holds device metadata for Masked execution without host mirrors.
template <class ShapeMNK>
struct MaskedExecutionProblem {
  using ProblemShape = MaskedMoEProblemShape<ShapeMNK>;
  int32_t num_experts;
  int64_t n;
  int64_t k;
  int32_t const* m_counts;
  int64_t total_valid_rows;
  int64_t rows_per_expert;
  HUTE_DEVICE int32_t groups() const { return num_experts; }
  HUTE_DEVICE ShapeMNK get_problem_shape(int32_t expert) const {
    return group_shape<ShapeMNK>(*this, expert);
  }
  HUTE_DEVICE kernel::GroupInfo group_info(int32_t expert, int64_t rows) const {
    return {expert, rows_per_expert, rows, 0};
  }
  HUTE_DEVICE kernel::GroupInfo group_info(int32_t expert) const {
    return group_info(expert, int64_t(m_counts[expert]));
  }
  HUTE_DEVICE int64_t capacity(int32_t) const { return rows_per_expert; }
  HUTE_DEVICE int64_t row_origin(int32_t) const { return 0; }
};

}  // namespace detail

template <class T>
inline constexpr bool is_contiguous_moe_problem_shape_v =
    detail::IsContiguousProblem<hute::remove_cvref_t<T>>::value;
template <class T>
inline constexpr bool is_masked_moe_problem_shape_v =
    detail::IsMaskedProblem<hute::remove_cvref_t<T>>::value;
template <class T>
inline constexpr bool is_moe_problem_shape_v =
    is_contiguous_moe_problem_shape_v<T> || is_masked_moe_problem_shape_v<T>;

inline bool compute_total_valid_rows(int32_t const* counts, size_t count,
                                     int64_t& total) {
  total = 0;
  if (!counts && count) { total = -1; return false; }
  for (size_t i = 0; i < count; ++i) {
    if (counts[i] < 0 || counts[i] > std::numeric_limits<int64_t>::max() - total) {
      total = -1;
      return false;
    }
    total += counts[i];
  }
  return true;
}

template <class ShapeMNK>
struct ContiguousMoEProblemShape {
  using UnderlyingProblemShape = ShapeMNK;
  static_assert(hute::rank(ShapeMNK{}) == 3);
  static_assert(!hute::is_static<hute::remove_cvref_t<decltype(hute::get<0>(ShapeMNK{}))>>::value,
                "Expert M remains dynamic.");
  int32_t num_experts = 0;
  int64_t n = 0;
  int64_t k = 0;
  int32_t const* m_counts = nullptr;
  int64_t storage_rows = 0;
  int64_t const* expert_m_offsets = nullptr;
  int32_t const* expert_for_m = nullptr;
  int64_t total_valid_rows = 0;
  int32_t const* m_counts_host = nullptr;
  int64_t const* expert_m_offsets_host = nullptr;

  HUTE_HOST_DEVICE int32_t groups() const { return num_experts; }
  HUTE_DEVICE ShapeMNK get_problem_shape(int32_t expert) const {
    return detail::group_shape<ShapeMNK>(*this, expert);
  }
  bool is_host_problem_shape_available() const { return m_counts_host != nullptr; }
  auto get_host_problem_shape(int32_t expert) const {
    int64_t const rows = m_counts_host ? int64_t(m_counts_host[expert])
                                      : maximum_group_capacity();
    return hute::make_shape(rows, n, k);
  }
  HUTE_HOST_DEVICE int64_t maximum_capacity() const { return storage_rows; }
  int64_t maximum_group_capacity() const {
    if (!expert_m_offsets_host) return storage_rows;
    int64_t maximum = 0;
    for (int32_t e = 0; e < groups(); ++e) {
      int64_t const rows = expert_m_offsets_host[e + 1] - expert_m_offsets_host[e];
      if (rows > maximum) maximum = rows;
    }
    return maximum;
  }
  HUTE_DEVICE int64_t capacity(int32_t expert) const {
    return expert_m_offsets[expert + 1] - expert_m_offsets[expert];
  }
  HUTE_DEVICE int64_t row_origin(int32_t expert) const {
    return expert_m_offsets[expert];
  }
  HUTE_DEVICE kernel::GroupInfo group_info(int32_t expert, int64_t rows) const {
    int64_t const begin = expert_m_offsets[expert];
    int64_t const end = expert_m_offsets[expert + 1];
    return {expert, end - begin, rows, begin};
  }
  HUTE_DEVICE kernel::GroupInfo group_info(int32_t expert) const {
    return group_info(expert, int64_t(m_counts[expert]));
  }
  HUTE_DEVICE ContiguousMoEProblemShape const& make_execution_problem() const {
    return *this;
  }
  hytlass::Status can_implement() const {
    auto status = detail::validate_problem_dimensions(*this);
    if (status != hytlass::Status::kSuccess) return status;
    if (storage_rows < 0 || total_valid_rows > storage_rows || !expert_m_offsets)
      return hytlass::Status::kErrorInvalidProblem;
    if (uintptr_t(expert_m_offsets) % alignof(int64_t) ||
        uintptr_t(expert_m_offsets_host) % alignof(int64_t) ||
        uintptr_t(expert_for_m) % alignof(int32_t))
      return hytlass::Status::kErrorMisalignedOperand;
    return hytlass::Status::kSuccess;
  }
  ContiguousMoEProblemShape to_underlying_arguments() const {
    auto result = *this;
    result.m_counts_host = nullptr;
    result.expert_m_offsets_host = nullptr;
    return result;
  }
};

template <class ShapeMNK>
struct MaskedMoEProblemShape {
  using UnderlyingProblemShape = ShapeMNK;
  static_assert(hute::rank(ShapeMNK{}) == 3);
  static_assert(!hute::is_static<hute::remove_cvref_t<decltype(hute::get<0>(ShapeMNK{}))>>::value,
                "Expert M remains dynamic.");
  int32_t num_experts = 0;
  int64_t n = 0;
  int64_t k = 0;
  int32_t const* m_counts = nullptr;
  int64_t rows_per_expert = 0;
  int64_t total_valid_rows = 0;
  int32_t const* m_counts_host = nullptr;

  HUTE_HOST_DEVICE int32_t groups() const { return num_experts; }
  HUTE_DEVICE ShapeMNK get_problem_shape(int32_t expert) const {
    return detail::group_shape<ShapeMNK>(*this, expert);
  }
  bool is_host_problem_shape_available() const { return m_counts_host != nullptr; }
  auto get_host_problem_shape(int32_t expert) const {
    return hute::make_shape(m_counts_host ? int64_t(m_counts_host[expert]) : rows_per_expert,
                            n, k);
  }
  HUTE_HOST_DEVICE int64_t maximum_capacity() const { return rows_per_expert; }
  HUTE_HOST_DEVICE int64_t maximum_group_capacity() const { return rows_per_expert; }
  HUTE_DEVICE int64_t capacity(int32_t) const { return rows_per_expert; }
  HUTE_DEVICE int64_t row_origin(int32_t) const { return 0; }
  HUTE_DEVICE kernel::GroupInfo group_info(int32_t expert, int64_t rows) const {
    return {expert, rows_per_expert, rows, 0};
  }
  HUTE_DEVICE kernel::GroupInfo group_info(int32_t expert) const {
    return group_info(expert, int64_t(m_counts[expert]));
  }
  HUTE_DEVICE auto make_execution_problem() const {
    return detail::MaskedExecutionProblem<ShapeMNK>{num_experts, n, k, m_counts,
                                                  total_valid_rows, rows_per_expert};
  }
  hytlass::Status can_implement() const {
    auto status = detail::validate_problem_dimensions(*this);
    if (status != hytlass::Status::kSuccess) return status;
    if (rows_per_expert < 0) return hytlass::Status::kErrorInvalidProblem;
    if (rows_per_expert > std::numeric_limits<int64_t>::max() / num_experts)
      return hytlass::Status::kErrorNotSupported;
    if (total_valid_rows > rows_per_expert * num_experts)
      return hytlass::Status::kErrorInvalidProblem;
    return hytlass::Status::kSuccess;
  }
  MaskedMoEProblemShape to_underlying_arguments() const {
    auto result = *this;
    result.m_counts_host = nullptr;
    return result;
  }
};

}  // namespace hytlass::example::moe
