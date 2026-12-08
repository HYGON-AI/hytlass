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

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../moe_problem_shape.hpp"
#include "../kernel/moe_tile_scheduler.hpp"
#include "moe_example_options.hpp"

namespace hytlass::example::moe::utils {

struct InputMetadata {
  std::vector<int32_t> counts;
  // Host allocation/reference origins; Masked Shape does not upload these.
  std::vector<int64_t> offsets;
  std::vector<int32_t> row_map;
  int64_t storage_rows = 0;
  int64_t capacity = 0;
  int64_t valid_rows = 0;
};

inline std::vector<int64_t> parse_indices(std::string const& text) {
  std::vector<int64_t> result;
  std::istringstream input(text);
  for (std::string field; std::getline(input, field, ',');) {
    size_t consumed = 0;
    int64_t value = std::stoll(field, &consumed);
    if (consumed != field.size() || value < 0)
      throw std::invalid_argument("Metadata requires nonnegative integers");
    result.push_back(value);
  }
  if (!text.empty() && text.back() == ',')
    throw std::invalid_argument("Trailing metadata separator");
  return result;
}

namespace detail {

// Used by the runner and its reference buffers before any device allocation.
template <class Element>
size_t allocation_elements(std::initializer_list<int64_t> extents) {
  size_t count = 1;
  size_t const limit =
      size_t(std::numeric_limits<ptrdiff_t>::max()) / sizeof(Element);
  for (int64_t extent : extents) {
    if (extent < 0)
      throw std::invalid_argument("Negative MoE allocation extent");
    if (uint64_t(extent) > limit ||
        (extent && count > limit / uint64_t(extent)))
      throw std::overflow_error("MoE allocation exceeds pointer range");
    count *= size_t(extent);
  }
  return count;
}

template <class Gemm>
Status validate_metadata_segments(InputMetadata const& metadata) {
  using Kernel = typename Gemm::GemmKernel;
  using Shape = typename Kernel::ProblemShape;
  constexpr bool masked = is_masked_moe_problem_shape_v<Shape>;
  constexpr bool padded =
      std::is_same_v<typename Kernel::TileSchedulerTag,
                     kernel::MoEContiguousPaddedRasterScheduler>;
  static_assert(is_moe_problem_shape_v<Shape>);
  static_assert(!masked || !padded);
  size_t const experts = metadata.counts.size();
  if (!experts || experts > size_t(std::numeric_limits<int32_t>::max()) ||
      metadata.offsets.size() != experts + 1 || metadata.offsets.front() != 0 ||
      metadata.capacity < 0 || metadata.storage_rows < 0 ||
      metadata.offsets.back() != metadata.storage_rows)
    return Status::kErrorInvalidProblem;
  for (size_t e = 0; e < experts; ++e) {
    int64_t const first = metadata.offsets[e], last = metadata.offsets[e + 1];
    if (first < 0 || last < first || metadata.counts[e] < 0 ||
        metadata.counts[e] > last - first)
      return Status::kErrorInvalidProblem;
    if constexpr (masked) {
      if (last - first != metadata.capacity)
        return Status::kErrorInvalidProblem;
    } else if constexpr (padded) {
      constexpr int bm = hute::size<0>(typename Kernel::TileShape{});
      static_assert(bm > 0);
      if (last % bm) return Status::kErrorInvalidProblem;
    }
  }
  int64_t total = 0;
  if (!compute_total_valid_rows(metadata.counts.data(), experts, total))
    return Status::kErrorNotSupported;
  return total == metadata.valid_rows && total <= metadata.storage_rows
             ? Status::kSuccess
             : Status::kErrorInvalidProblem;
}
}  // namespace detail

template <class Gemm>
Status validate_input_metadata(InputMetadata const& metadata) {
  auto status = detail::validate_metadata_segments<Gemm>(metadata);
  if (status != Status::kSuccess) return status;
  using Kernel = typename Gemm::GemmKernel;
  if constexpr (std::is_same_v<typename Kernel::TileSchedulerTag,
                               kernel::MoEContiguousPaddedRasterScheduler>) {
    if (uint64_t(metadata.storage_rows) != metadata.row_map.size())
      return Status::kErrorInvalidProblem;
    for (size_t e = 0; e < metadata.counts.size(); ++e)
      for (int64_t row = metadata.offsets[e]; row < metadata.offsets[e + 1];
           ++row)
        if (metadata.row_map[size_t(row)] !=
            (row - metadata.offsets[e] < metadata.counts[e] ? int32_t(e) : -1))
          return Status::kErrorInvalidProblem;
  }
  return Status::kSuccess;
}

template <class Gemm>
Status make_input_metadata(Options const& options, InputMetadata& output) {
  using Kernel = typename Gemm::GemmKernel;
  using Shape = typename Kernel::ProblemShape;
  constexpr bool masked = is_masked_moe_problem_shape_v<Shape>;
  constexpr bool padded =
      std::is_same_v<typename Kernel::TileSchedulerTag,
                     kernel::MoEContiguousPaddedRasterScheduler>;
  if (options.experts <= 0 || options.m < 0 ||
      (options.distribution != "uniform" && options.distribution != "skewed" &&
       options.distribution != "empty"))
    return Status::kErrorInvalidProblem;
  try {
    auto counts = parse_indices(options.counts);
    auto offsets = parse_indices(options.offsets);
    if ((!counts.empty() && counts.size() != size_t(options.experts)) ||
        (masked && !offsets.empty()))
      return Status::kErrorInvalidProblem;
    InputMetadata metadata;
    metadata.counts.resize(size_t(options.experts));
    int64_t maximum = options.m;
    for (int e = 0; e < options.experts; ++e) {
      int64_t count = !counts.empty()                     ? counts[e]
                      : options.distribution == "empty"   ? 0
                      : options.distribution == "uniform" ? options.m
                                                          : options.m / (e + 1);
      if (count < 0 || count > std::numeric_limits<int32_t>::max())
        return Status::kErrorInvalidProblem;
      metadata.counts[e] = int32_t(count);
      maximum = std::max(maximum, count);
    }
    // Masked allocation is independent of compute geometry. Do not read BM
    // here.
    if constexpr (masked) metadata.capacity = maximum;
    if (!offsets.empty()) {
      metadata.offsets = std::move(offsets);
    } else {
      metadata.offsets.assign(size_t(options.experts) + 1, 0);
      for (int e = 0; e < options.experts; ++e) {
        int64_t rows = metadata.counts[e];
        if constexpr (masked) {
          rows = metadata.capacity;
        } else if constexpr (padded) {
          constexpr int bm = hute::size<0>(typename Kernel::TileShape{});
          rows = (rows + bm - 1) / bm * bm;
        }
        if (rows > std::numeric_limits<int64_t>::max() - metadata.offsets[e])
          return Status::kErrorNotSupported;
        metadata.offsets[e + 1] = metadata.offsets[e] + rows;
      }
    }
    if (metadata.offsets.size() != size_t(options.experts) + 1)
      return Status::kErrorInvalidProblem;
    metadata.storage_rows = metadata.offsets.back();
    if (!compute_total_valid_rows(metadata.counts.data(),
                                  metadata.counts.size(), metadata.valid_rows))
      return Status::kErrorNotSupported;
    auto status = detail::validate_metadata_segments<Gemm>(metadata);
    if (status != Status::kSuccess) return status;
    if constexpr (padded) {
      if (uint64_t(metadata.storage_rows) > metadata.row_map.max_size())
        return Status::kErrorNotSupported;
      metadata.row_map.assign(size_t(metadata.storage_rows), -1);
      for (int e = 0; e < options.experts; ++e)
        std::fill_n(metadata.row_map.begin() + metadata.offsets[e],
                    metadata.counts[e], e);
    }
    status = validate_input_metadata<Gemm>(metadata);
    if (status == Status::kSuccess) output = std::move(metadata);
    return status;
  } catch (std::bad_alloc const&) {
    return Status::kErrorInternal;
  } catch (std::length_error const&) {
    return Status::kErrorNotSupported;
  } catch (std::exception const&) {
    return Status::kErrorInvalidProblem;
  }
}

template <class ProblemShape>
ProblemShape make_problem_shape(int32_t experts, int64_t n, int64_t k,
                                int32_t const* counts,
                                InputMetadata const& metadata,
                                int64_t const* offsets = nullptr,
                                int32_t const* row_map = nullptr) {
  static_assert(is_moe_problem_shape_v<ProblemShape>);
  ProblemShape problem{};
  problem.num_experts = experts;
  problem.n = n;
  problem.k = k;
  problem.m_counts = counts;
  problem.total_valid_rows = metadata.valid_rows;
  problem.m_counts_host = metadata.counts.data();
  if constexpr (is_masked_moe_problem_shape_v<ProblemShape>) {
    problem.rows_per_expert = metadata.capacity;
  } else {
    problem.storage_rows = metadata.storage_rows;
    problem.expert_m_offsets = offsets;
    problem.expert_for_m = row_map;
    problem.expert_m_offsets_host = metadata.offsets.data();
  }
  return problem;
}

}  // namespace hytlass::example::moe::utils
