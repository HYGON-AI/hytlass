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
#include <array>
#include <limits>
#include <type_traits>

#include "hute/arch/util.hpp"
#include "hute/tensor.hpp"
#include "hytlass/arch/arch.h"
#include "hytlass/fast_math.h"
#include "hytlass/hytlass.h"
#include "hytlass/kernel_hardware_info.hpp"
#include "../moe_problem_shape.hpp"
#include "../moe_types.hpp"

namespace hytlass::example::moe::kernel {

struct MoEGroupedRasterScheduler {};
struct MoEContiguousPaddedRasterScheduler {};
template <int CtasPerCu>
struct MoEGroupedPersistentScheduler {
  static_assert(CtasPerCu > 0, "Persistent CTA multiplier must be positive.");
};

namespace detail {
// Host selectors and result readers rely on these numeric IDs.
enum class SchedulerMode {
  ContiguousPaddedRaster = 0,
  GroupedPersistent = 1,
  GroupedRaster = 2
};

template <bool Persistent>
struct PersistentState {};

// Persistent cursors stay uniform 32-bit scalars for the whole CTA lifetime;
// can_implement bounds every value (see kMaxPersistentRowTiles). The group
// cursor only moves forward because m_index never decreases.
// One warp64 window of groups is cached across work: lane l holds the M-tile
// count and valid rows of group window_base + l (zero past the last group).
// These two lane values are the only per-lane members.
template <>
struct PersistentState<true> {
  uint32_t m_index;
  uint32_t n_index;
  uint32_t m_step;
  uint32_t n_step;
  uint32_t n_tiles;
  uint32_t row_tile_bound;
  int32_t group_id;
  uint32_t group_m_base;
  int32_t window_base;
  uint32_t lane_m_tiles;
  int32_t lane_valid_rows;
};

template <bool Persistent>
struct PersistentParams {};

template <>
struct PersistentParams<true> {
  hytlass::FastDivmodU64 n_tile_divmod;
  uint32_t m_step;
  uint32_t n_step;
  uint32_t row_tile_bound;
};

template <bool GroupedRaster>
struct GroupedRasterParams {};

template <>
struct alignas(16) GroupedRasterParams<true> {
  // Small expert tables stay in kernarg values; constant-index selection
  // avoids a dynamically addressed private copy. Larger groups retain the
  // ordinary expert-major raster, with the same conservative grid contract.
  static constexpr int kMaxGroups = 16;
  // Keep the empty-CTA predicate in one contiguous argument header. A
  // nonnegative mask rejects power-of-two spacing without fetching the full
  // division/prefix state. -1 selects the exact wide general divisor.
  int64_t hole_mask = -1;
  uint32_t grid_y = 0;
  int32_t prefix_enabled = 0;
  int32_t packet_log2 = 0;
  // Host-checked prefixes range from zero to the total tile count.
  // Use 32-bit entries when the total fits in uint32_t and 64-bit
  // entries otherwise.
  int32_t prefix_index32 = 0;
  int64_t scheduled_m_tiles = 0;
  int32_t active_groups = 0;
  int32_t first_group = 0;
  int32_t second_group = 0;
  int64_t first_group_tiles = 0;
  hytlass::FastDivmodU64 spacing;
  union PrefixStorage {
    // Initialize the complete union storage, including the unused half of a
    // compact table. No operand dimension or address is stored here.
    uint32_t compact[2 * (kMaxGroups + 1)]{};
    int64_t wide[kMaxGroups + 1];
  } tile_prefix;
};
template <bool Raster>
struct SchedulerArguments {};
template <>
struct SchedulerArguments<true> {
  // -1 derives a conservative physical capacity bound; no device readback.
  int64_t max_scheduled_rows_per_group = -1;
};

template <class TileShape, class ProblemShape, SchedulerMode Mode,
          int CtasPerCu = 1>
class MoETileScheduler {
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static_assert(BM > 0 && BN > 0,
                "Scheduler M/N tile extents must be positive.");

 public:
  static constexpr SchedulerMode kMode = Mode;
  static constexpr bool kIsPersistent =
      Mode == SchedulerMode::GroupedPersistent;
  static constexpr bool kIsSingleWork = !kIsPersistent;
  // Persistent work uses private cursors and immutable counts/
  // offsets. D ownership comes from disjoint expert/M/N and MMA partitions;
  // no warp publishes scheduler state or signals another warp.
  static constexpr bool kWorkIsWarpIndependent = kIsPersistent;
  static_assert(is_moe_problem_shape_v<ProblemShape>,
                "A static MoE shape is required.");
  static_assert(Mode != SchedulerMode::ContiguousPaddedRaster ||
                    is_contiguous_moe_problem_shape_v<ProblemShape>,
                "Padded raster requires ContiguousMoEProblemShape.");
  static_assert(Mode == SchedulerMode::ContiguousPaddedRaster ||
                    Mode == SchedulerMode::GroupedPersistent ||
                    Mode == SchedulerMode::GroupedRaster,
                "Unsupported static MoE scheduler mode.");

  using Arguments = SchedulerArguments<Mode == SchedulerMode::GroupedRaster>;
  struct Params {
    dim3 grid{0};
    [[no_unique_address]]
    detail::GroupedRasterParams<Mode == SchedulerMode::GroupedRaster> raster;
    [[no_unique_address]] detail::PersistentParams<kIsPersistent> persistent;
  };
  struct SharedStorage {};

  // Host-only consistency of the scheduler arguments with the problem. The
  // contents of the optional host count mirror are caller metadata and are
  // not validated here; host offsets are read only where this scheduler's
  // grid mapping itself depends on them.
  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                       Arguments const& args) {
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    if constexpr (Mode == SchedulerMode::GroupedRaster) {
      if (args.max_scheduled_rows_per_group < -1) return invalid;
      // A zero row bound launches no M tiles; valid rows would be skipped.
      if (args.max_scheduled_rows_per_group == 0 &&
          problem.total_valid_rows > 0)
        return invalid;
      if (args.max_scheduled_rows_per_group >= 0 &&
          problem.is_host_problem_shape_available()) {
        for (int expert = 0; expert < problem.groups(); ++expert) {
          if (problem.m_counts_host[expert] > args.max_scheduled_rows_per_group)
            return invalid;
        }
      }
    }
    if constexpr (Mode == SchedulerMode::ContiguousPaddedRaster) {
      // One CTA row maps to one group through the row map, so every group
      // must start on a BM boundary.
      if (problem.storage_rows % BM ||
          (problem.storage_rows > 0 && !problem.expert_for_m))
        return invalid;
      if (problem.expert_m_offsets_host) {
        for (int e = 0; e <= problem.groups(); ++e)
          if (problem.expert_m_offsets_host[e] % BM) return invalid;
      }
    }
    auto grid_dims = get_grid_dims(problem, args, {});
    for (auto x : grid_dims) {
      if (x < 0) return invalid;
      if (x > std::numeric_limits<int32_t>::max())
        return hytlass::Status::kErrorNotSupported;
    }
    if constexpr (kIsPersistent) {
      // Device cursors are 32-bit. m_index < bound and one advance adds at
      // most grid (<= INT32_MAX) plus a carry, so bound <= INT32_MAX keeps
      // every cursor value below 2^32; N tiles share the same limit.
      if (persistent_row_tile_bound(problem) > kMaxPersistentRowTiles ||
          hute::ceil_div(uint64_t(problem.n), uint64_t(BN)) >
              kMaxPersistentRowTiles)
        return hytlass::Status::kErrorNotSupported;
    }
    return hytlass::Status::kSuccess;
  }

  template <class Problem>
  static std::array<int64_t, 3> get_grid_dims(Problem const& problem,
                                              Arguments const& args,
                                              hytlass::KernelHardwareInfo hw) {
    if constexpr (kIsPersistent) {
      if (hw.sm_count < 0 ||
          int64_t(hw.sm_count) >
              std::numeric_limits<int32_t>::max() / int64_t(CtasPerCu))
        return {std::numeric_limits<int64_t>::max(), 1, 1};
      return {int64_t(hw.sm_count) * CtasPerCu, 1, 1};
    } else {
      int64_t rows = 0;
      if constexpr (Mode == SchedulerMode::ContiguousPaddedRaster)
        rows = problem.storage_rows;
      if constexpr (Mode == SchedulerMode::GroupedRaster) {
        rows = args.max_scheduled_rows_per_group >= 0
                   ? args.max_scheduled_rows_per_group
                   : maximum_group_capacity(problem);
      }
      return {int64_t(hute::ceil_div(uint64_t(problem.n), uint64_t(BN))),
              int64_t(hute::ceil_div(uint64_t(rows), uint64_t(BM))),
              Mode == SchedulerMode::GroupedRaster ? problem.groups() : 1};
    }
  }

  template <class Problem>
  static size_t get_workspace_size(Problem const&, Arguments const&) {
    return 0;
  }

  template <class Problem>
  static hytlass::Status initialize_workspace(Problem const&, Arguments const&,
                                              void*, hipStream_t) {
    return hytlass::Status::kSuccess;
  }

  template <class Problem>
  static Params to_underlying_arguments(Problem const& problem,
                                        Arguments const& args,
                                        hytlass::KernelHardwareInfo hw, void*) {
    auto grid_dims = get_grid_dims(problem, args, hw);
    Params params{};
    params.grid = dim3(uint32_t(grid_dims[0]), uint32_t(grid_dims[1]),
                       uint32_t(grid_dims[2]));
    if constexpr (kIsPersistent) {
      uint64_t const n_tile_count =
          hute::ceil_div(uint64_t(problem.n), uint64_t(BN));
      params.persistent.n_tile_divmod = hytlass::FastDivmodU64(n_tile_count);
      params.persistent.m_step =
          uint32_t(uint64_t(params.grid.x) / n_tile_count);
      params.persistent.n_step =
          uint32_t(uint64_t(params.grid.x) % n_tile_count);
      params.persistent.row_tile_bound =
          uint32_t(persistent_row_tile_bound(problem));
    }
    if constexpr (Mode == SchedulerMode::GroupedRaster) {
      params.raster.grid_y = params.grid.y;
      if (problem.is_host_problem_shape_available() &&
          problem.groups() <= params.raster.kMaxGroups) {
        int64_t total = 0;
        std::array<int64_t, detail::GroupedRasterParams<true>::kMaxGroups + 1>
            prefix{};
        int32_t active_groups = 0, first_group = 0, second_group = 0;
        int64_t first_group_tiles = 0;
        for (int e = 0; e < params.raster.kMaxGroups; ++e) {
          if (e < problem.groups()) {
            int64_t const rows =
                hute::get<0>(problem.get_host_problem_shape(e));
            int64_t const tiles =
                int64_t(hute::ceil_div(uint64_t(rows), uint64_t(BM)));
            if (tiles) {
              if (active_groups == 0) {
                first_group = e;
                first_group_tiles = tiles;
              } else if (active_groups == 1) {
                second_group = e;
              }
              ++active_groups;
            }
            total += tiles;
          }
          prefix[e + 1] = total;
        }
        uint64_t const slots = uint64_t(grid_dims[1]) * uint64_t(grid_dims[2]);
        // A single M tile per group or a rectangle without holes already has
        // the exact ordered work set. Use the direct expert coordinate there.
        if (grid_dims[1] > 1 && total > 0 && uint64_t(total) < slots) {
          params.raster.prefix_enabled = 1;
          params.raster.prefix_index32 =
              uint64_t(total) <= uint64_t(std::numeric_limits<uint32_t>::max());
          for (int i = 0; i <= params.raster.kMaxGroups; ++i) {
            if (params.raster.prefix_index32)
              params.raster.tile_prefix.compact[i] = uint32_t(prefix[i]);
            else
              params.raster.tile_prefix.wide[i] = prefix[i];
          }
          params.raster.scheduled_m_tiles = total;
          params.raster.active_groups = active_groups;
          params.raster.first_group = first_group;
          params.raster.second_group = second_group;
          params.raster.first_group_tiles = first_group_tiles;
          params.raster.spacing =
              hytlass::FastDivmodU64(slots / uint64_t(total));
          // Group active N rows into runs when the raster spacing is large.
          // Small grids use one-M-tile spacing.
          if (params.raster.spacing.divisor >= 4) {
            uint64_t const grain =
                hute::ceil_div(uint64_t(128), uint64_t(grid_dims[0]));
            int32_t log2 = 0;
            while ((uint64_t(1) << log2) < grain) ++log2;
            if ((uint64_t(1) << log2) <= uint64_t(total))
              params.raster.packet_log2 = log2;
          }
          if (params.raster.spacing.multiplier == 0)
            params.raster.hole_mask =
                int64_t((params.raster.spacing.divisor - 1)
                        << params.raster.packet_log2);
        }
      }
    }
    return params;
  }

  static dim3 get_grid_shape(Params const& params) { return params.grid; }

  struct RasterWorkCoord {
    int32_t group;
    int64_t m;
  };
  template <int I, class Index, class Mapping>
  HUTE_HOST_DEVICE static Index raster_prefix(Mapping const& mapping) {
    if constexpr (std::is_same_v<Index, uint32_t>)
      return mapping.tile_prefix.compact[I];
    else
      return Index(mapping.tile_prefix.wide[I]);
  }
  template <int Begin, int Span, class Index, class Mapping>
  HUTE_HOST_DEVICE static RasterWorkCoord find_raster_group(
      Index ordinal, Mapping const& mapping) {
    if constexpr (Span == 1)
      return {Begin, int64_t(ordinal - raster_prefix<Begin, Index>(mapping))};
    else {
      constexpr int mid = Begin + Span / 2;
      if (ordinal < raster_prefix<mid, Index>(mapping))
        return find_raster_group<Begin, Span / 2>(ordinal, mapping);
      return find_raster_group<mid, Span / 2>(ordinal, mapping);
    }
  }
  template <class Index, class Mapping>
  HUTE_HOST_DEVICE static RasterWorkCoord find_scheduled_raster_work(
      Index ordinal, Mapping const& mapping) {
    if (mapping.active_groups == 1)
      return {mapping.first_group, int64_t(ordinal)};
    if (mapping.active_groups == 2) {
      if (ordinal < Index(mapping.first_group_tiles))
        return {mapping.first_group, int64_t(ordinal)};
      return {mapping.second_group,
              int64_t(ordinal - Index(mapping.first_group_tiles))};
    }
    return find_raster_group<0, Mapping::kMaxGroups>(ordinal, mapping);
  }
  template <class Mapping>
  HUTE_HOST_DEVICE static RasterWorkCoord raster_work_coord(
      uint32_t y, uint32_t z, uint32_t grid_y, Mapping const& mapping) {
    if constexpr (Mode == SchedulerMode::GroupedRaster) {
      if (mapping.prefix_enabled) {
        uint64_t const slot = uint64_t(z) * grid_y + y;
        uint64_t ordinal;
        if (mapping.hole_mask != -1) {
          if (slot & uint64_t(mapping.hole_mask)) return {-1, 0};
          ordinal = slot >> (mapping.packet_log2 + mapping.spacing.shift_right);
        } else {
          uint64_t const packet = slot >> mapping.packet_log2;
          ordinal = mapping.spacing.divide(packet);
          if (packet - ordinal * mapping.spacing.divisor != 0) return {-1, 0};
        }
        uint64_t const mask = (uint64_t(1) << mapping.packet_log2) - 1;
        ordinal = (ordinal << mapping.packet_log2) | (slot & mask);
        if (ordinal >= uint64_t(mapping.scheduled_m_tiles)) return {-1, 0};
        // Empty groups need no lookup entries. Avoid a four-level search for
        // the common one/two scheduled-group cases.
        // Every prefix/split is in [0,T], and ordinal is already <T. This
        // explicit check makes the 32-bit comparisons exact. Larger legal
        // grids keep the complete 64-bit lookup; no operand stride is narrowed.
        if (mapping.prefix_index32)
          return find_scheduled_raster_work(uint32_t(ordinal), mapping);
        return find_scheduled_raster_work(ordinal, mapping);
      }
    }
    return {int32_t(z), int64_t(y)};
  }

  template <class Problem>
  HUTE_DEVICE static WorkTile make_work(Problem const& problem, int group_id,
                                        int64_t m, int64_t n) {
    if (group_id < 0 || group_id >= problem.groups()) return {};
    if constexpr (Mode == SchedulerMode::GroupedRaster) {
      // Only the grouped rectangular grid benefits from this early hole
      // rejection. Padded raster already rejects invalid row-map entries;
      // Persistent has selected its work from counts. Those modes fetch the
      // complete GroupInfo together and retain the row-range guard below.
      if (int64_t(problem.m_counts[group_id]) <= m * BM) return {};
    }
    return make_group_work(problem.group_info(group_id), m, n, problem.n);
  }

 private:
  HUTE_HOST_DEVICE static constexpr int32_t tile_prefix_rows(
      int64_t rows, int64_t origin, int32_t tile_extent) {
    if (rows <= origin) return 0;
    int64_t const remaining = rows - origin;
    return remaining < tile_extent ? int32_t(remaining) : tile_extent;
  }

  HUTE_DEVICE static WorkTile make_group_work(GroupInfo const& group, int64_t m,
                                              int64_t n, int64_t problem_n) {
    int64_t const origin = m * BM;
    int32_t const valid_rows = tile_prefix_rows(group.valid_rows, origin, BM);
    int32_t const valid_cols = tile_prefix_rows(problem_n, n * BN, BN);
    if (!valid_rows || !valid_cols) return {};
    int32_t const readable_rows = tile_prefix_rows(group.capacity, origin, BM);
    return {group.expert,     m,          n,          group.capacity,
            group.row_origin, valid_rows, valid_cols, readable_rows};
  }

 public:
  HUTE_DEVICE MoETileScheduler(Params const& params, SharedStorage&, int) {
    if constexpr (kIsPersistent) {
      state_.n_tiles = uint32_t(params.persistent.n_tile_divmod.divisor);
      state_.m_index =
          uint32_t(params.persistent.n_tile_divmod.divide(blockIdx.x));
      state_.n_index = blockIdx.x - state_.m_index * state_.n_tiles;
      state_.m_step = params.persistent.m_step;
      state_.n_step = params.persistent.n_step;
      state_.row_tile_bound = params.persistent.row_tile_bound;
      state_.group_id = 0;
      state_.group_m_base = 0;
      // No window is cached yet; the first lookup loads the window of group 0.
      state_.window_base = -1;
      state_.lane_m_tiles = 0;
      state_.lane_valid_rows = 0;
    } else if constexpr (Mode == SchedulerMode::GroupedRaster) {
      raster_ = params.raster;
    }
  }

  template <class Problem>
  HUTE_DEVICE WorkTile get_current_work(Problem const& problem) {
    // Persistent queries require a full warp64 in uniform control flow.
    // Querying may fill the cache but never consumes the current work.
    static_assert(
        std::is_same_v<hytlass::example::moe::detail::problem_shape_t<Problem>,
                       ProblemShape>,
        "Scheduler and execution problem shapes must agree.");
    if constexpr (kIsPersistent) {
      uint32_t const m = state_.m_index;
      if (m >= state_.row_tile_bound) return {};
      // Resume at the group of the previous work: m_index never decreases,
      // so the cursor and its cached window only move forward, and each CTA
      // loads every group window at most once in its lifetime. Empty groups
      // are skipped by one ballot; only nonempty groups are visited, in order.
      // m >= group_m_base holds on entry, and the subtraction stays exact.
      // Requires the complete warp64 to call this in uniform control flow.
      int32_t const groups = problem.groups();
      while (state_.group_id < groups) {
        int32_t const window = state_.group_id & ~(kWindowGroups - 1);
        if (window != state_.window_base) load_group_window(problem, window);
        uint64_t pending = hute::warp64_ballot(state_.lane_m_tiles != 0) &
                           (~uint64_t(0) << (state_.group_id - window));
        while (pending) {
          int32_t const lane = int32_t(__builtin_ctzll(pending));
          uint32_t const mt = hute::read_lane(state_.lane_m_tiles, lane);
          uint32_t const local_m = m - state_.group_m_base;
          if (local_m < mt) {
            state_.group_id = window + lane;
            int64_t const valid_rows =
                hute::read_lane(state_.lane_valid_rows, lane);
            return make_group_work(
                problem.group_info(state_.group_id, valid_rows),
                int64_t(local_m), int64_t(state_.n_index), problem.n);
          }
          // The base only advances past whole groups that end at or below m,
          // so it stays <= m < row_tile_bound and fits the 32-bit cursor.
          state_.group_m_base += mt;
          pending &= pending - 1;
        }
        // The last window may end at INT32_MAX groups; do not form the
        // unrepresentable next multiple of 64 before clamping to groups.
        state_.group_id =
            groups - window <= kWindowGroups ? groups : window + kWindowGroups;
      }
      return {};
    } else if constexpr (Mode == SchedulerMode::GroupedRaster) {
      // Active ordinals retain expert/M/N order. Extra rectangular-grid CTAs
      // are interleaved and rejected before any device counts/offsets fetch.
      auto const work =
          raster_work_coord(blockIdx.y, blockIdx.z, raster_.grid_y, raster_);
      if (work.group < 0) return {};
      return make_work(problem, work.group, work.m, int64_t(blockIdx.x));
    } else {
      int64_t const row = int64_t(blockIdx.y) * BM;
      int32_t const group_id = problem.expert_for_m[row];
      if (group_id < 0 || group_id >= problem.groups()) return {};
      int64_t const origin = problem.expert_m_offsets[group_id];
      return make_work(problem, group_id, (row - origin) / BM,
                       int64_t(blockIdx.x));
    }
  }

  HUTE_DEVICE void advance_to_next_work() {
    // The Kernel calls this once, after the current valid work has retired.
    if constexpr (kIsPersistent) {
      // Retain a quotient/remainder pair instead of a signed linear product.
      // Advance is called only after valid work: m_index<bound<=INT32_MAX,
      // m_step<=grid<=INT32_MAX, n_index<n_tiles and n_step<n_tiles. Even
      // n_tiles<=INT32_MAX gives an unsigned-safe sum and one carry at most.
      state_.n_index += state_.n_step;
      state_.m_index += state_.m_step;
      if (state_.n_index >= state_.n_tiles) {
        state_.n_index -= state_.n_tiles;
        ++state_.m_index;
      }
    }
  }

 private:
  static constexpr uint64_t kMaxPersistentRowTiles =
      uint64_t(std::numeric_limits<int32_t>::max());
  // Groups per cached window: one group per lane of the warp64.
  static constexpr int32_t kWindowGroups = 64;

  // Each lane fetches one group of the window; a single vector load replaces
  // one dependent scalar round trip per group.
  template <class Problem>
  HUTE_DEVICE void load_group_window(Problem const& problem, int32_t window) {
    int32_t const group = window + hute::warp64_lane_index();
    uint32_t m_tiles = 0;
    int32_t valid_rows = 0;
    if (group < problem.groups()) {
      valid_rows = problem.m_counts[group];
      uint64_t const rows = uint64_t(valid_rows);
      // A group's M tiles never exceed row_tile_bound <= INT32_MAX.
      m_tiles = uint32_t(rows / BM + (rows % BM != 0));
    }
    state_.window_base = window;
    state_.lane_m_tiles = m_tiles;
    state_.lane_valid_rows = valid_rows;
  }

  // Upper bound of the persistent M-tile ordinal over all groups.
  template <class Problem>
  static uint64_t persistent_row_tile_bound(Problem const& problem) {
    uint64_t const total = uint64_t(problem.total_valid_rows);
    uint64_t const nonempty = std::min(total, uint64_t(problem.groups()));
    // At most one partially filled M tile per nonempty expert.
    return nonempty + (total - nonempty) / BM;
  }

  template <class Problem>
  static int64_t maximum_group_capacity(Problem const& problem) {
    return problem.maximum_group_capacity();
  }

  [[no_unique_address]] detail::PersistentState<kIsPersistent> state_;
  [[no_unique_address]]
  detail::GroupedRasterParams<Mode == SchedulerMode::GroupedRaster> raster_;
};

template <class Arch, class Tile, class Cluster, class Problem>
struct SchedulerConfiguration {
  static_assert(
      std::is_same_v<Arch, hytlass::arch::Gfx936> ||
          std::is_same_v<Arch, hytlass::arch::Gfx938>,
      "MoE schedulers support only the verified gfx936/gfx938 architectures.");
  static_assert(
      std::is_same_v<Cluster, hute::Shape<hute::_1, hute::_1, hute::_1>>,
      "MoE schedulers require a 1x1x1 cluster.");
  static_assert(is_moe_problem_shape_v<Problem>,
                "Select one of the two static MoE shapes.");
};

template <class Tag, class Arch, class Tile, class Cluster, class Problem>
struct TileSchedulerSelector {
  static_assert(!std::is_same_v<Tag, Tag>, "Unsupported MoE TileSchedulerTag.");
};
template <class Arch, class Tile, class Cluster, class Problem>
struct TileSchedulerSelector<MoEGroupedRasterScheduler, Arch, Tile, Cluster,
                             Problem>
    : SchedulerConfiguration<Arch, Tile, Cluster, Problem> {
  using Scheduler =
      MoETileScheduler<Tile, Problem, SchedulerMode::GroupedRaster>;
};
template <class Arch, class Tile, class Cluster, class Problem>
struct TileSchedulerSelector<MoEContiguousPaddedRasterScheduler, Arch, Tile,
                             Cluster, Problem>
    : SchedulerConfiguration<Arch, Tile, Cluster, Problem> {
  static_assert(is_contiguous_moe_problem_shape_v<Problem>,
                "Padded raster requires ContiguousMoEProblemShape.");
  using Scheduler =
      MoETileScheduler<Tile, Problem, SchedulerMode::ContiguousPaddedRaster>;
};
template <int CtasPerCu, class Arch, class Tile, class Cluster, class Problem>
struct TileSchedulerSelector<MoEGroupedPersistentScheduler<CtasPerCu>, Arch,
                             Tile, Cluster, Problem>
    : SchedulerConfiguration<Arch, Tile, Cluster, Problem> {
  static_assert(CtasPerCu > 0, "Persistent CTA multiplier must be positive.");
  using Scheduler =
      MoETileScheduler<Tile, Problem, SchedulerMode::GroupedPersistent,
                       CtasPerCu>;
};
}  // namespace detail
}  // namespace hytlass::example::moe::kernel
