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
#include <cmath>
#include <limits>
#include <type_traits>

#include "../../moe_problem_shape.hpp"
#include "../dispatch_policy.hpp"
#include "../fusion_operation.hpp"
#include "detail.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/arch/copy_gfx928.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/tensor.hpp"
#include "hytlass/arch/mma.h"
#include "hytlass/detail/layout.hpp"
#include "hytlass/epilogue/collective/collective_epilogue.hpp"
#include "hytlass/epilogue/collective/default_vectorized_epilogue.hpp"
#include "hytlass/epilogue/dispatch_policy.hpp"
#include "hytlass/epilogue/fusion/operations.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/hip_host_adapter.hpp"
#include "hytlass/hytlass.h"
#include "hytlass/numeric_conversion.h"

namespace hytlass::example::moe::collective {

namespace detail {

namespace moe_detail = hytlass::example::moe::detail;

template <class Fragment>
HUTE_DEVICE void load_buffer_channel_packet(hute::MubufSrsrc const& descriptor,
                                            uint32_t offset, Fragment&& dst) {
  using namespace hute;
  auto src = make_tensor(make_mubuf_ptr<float const>(descriptor, offset, 0), Layout<_4>{});
  copy(Copy_Atom<BUFFER_LOAD<uint128_t, uint32x4_t>, float>{}, src, dst);
}

template <class EpilogueSchedule, class TileShape_, class ElementC_,
          class StrideC_, class ElementD_, class StrideD_, class CopyAtomG2R_,
          class CopyAtomR2G_, class FusionOp>
struct DirectStoreEpilogue
    : moe_detail::RowColumnEpilogue<FusionOp, StrideC_, StrideD_,
                                    CopyAtomG2R_, CopyAtomR2G_> {
  using DispatchPolicy =
      EpilogueDispatch<hytlass::arch::Gfx938, EpilogueSchedule>;
  static constexpr bool kRequiresProducerHandoff = false;
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_masked_problem_v<Problem> ||
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem>;
  using TileShape = TileShape_;
  using ElementC = ElementC_;
  using ElementD = ElementD_;
  using StrideC = StrideC_;
  using StrideD = StrideD_;
  using FusionOperation = FusionOp;

 private:
  using CopyAtomG2R = CopyAtomG2R_;
  static constexpr bool kUsesScheduleScaleCache =
      !hute::is_same_v<EpilogueSchedule, EpilogueDirectStore>;
  static constexpr bool HasSource = FusionOp::IsSourceSupported;
  using Bindings = moe_detail::RowColumnFusionOutput<FusionOp, StrideC, StrideD>;
  using ChannelStride = typename Bindings::ChannelStride;
  static_assert(FusionOp::ThreadOp::kSupportedTypes);
  using ChannelPitch =
      hute::remove_cvref_t<decltype(hute::get<0>(ChannelStride{}))>;
  static constexpr bool kStaticChannelBroadcast =
      kUsesScheduleScaleCache && hute::is_same_v<ChannelPitch, hute::_0>;
  using CopyAtomR2G = CopyAtomR2G_;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int StoreElements = CopyAtomR2G::NumValDst;

  static constexpr int SourceElements = moe_detail::source_packet_width_v<CopyAtomG2R>;
  static_assert(moe_detail::is_output_packet<CopyAtomR2G, ElementD, 4>(),
                "MoE D requires a contiguous packet supported by this schedule.");
  static_assert(!FusionOp::IsSourceSupported ||
                    moe_detail::is_output_packet<CopyAtomG2R, ElementC, 4>(),
                "MoE C requires a contiguous packet supported by this schedule.");

 public:
  using Arguments = typename Bindings::Arguments;
  using Params = typename Bindings::Params;

  struct SharedStorage {};

  HUTE_HOST_DEVICE explicit DirectStoreEpilogue(Params const& params)
      : params_(params) {}

  template <class TiledMma>
  HUTE_HOST_DEVICE static auto make_row_scale_fragment() {
    using Accumulator = decltype(hute::partition_fragment_C(
        TiledMma{}, hute::take<0, 2>(TileShape{})));
    if constexpr (moe_detail::row_scale_reusable<TiledMma, BM, BN>()) {
      return hute::make_tensor<float>(
          hute::make_shape(hute::size<1>(Accumulator{})));
    } else {
      return hute::make_tensor<float>(hute::shape(Accumulator{}));
    }
  }

  struct EmptyChannelFragment {};
  // Scale source of run_output_impl when no preloaded execution supplies one.
  struct NoScaleCache {};

  struct EmptyChannelSrsrcOwner {};
  struct ChannelSrsrcOwner {
    hute::MubufSrsrc channel_srsrc_;
  };

  template <class TiledMma>
  static constexpr bool kBoundChannelCopy =
      kUsesScheduleScaleCache && hute::is_same_v<ChannelPitch, hute::_1> &&
      moe_detail::channel_scale_reusable<TiledMma, BM, BN>() &&
      hute::size<0>(hute::partition_fragment_C(
          TiledMma{}, hute::take<0, 2>(TileShape{}))) == 4 &&
      moe_detail::n_contiguous_values<TiledMma, BM, BN>() >= 4 &&
      moe_detail::transaction_columns_aligned<TiledMma, BM, BN>() && BN > 0 &&
      BN % 4 == 0 &&
      uint64_t(BN) * sizeof(float) <= hute::MubufSrsrc::kMaxExtentBytes;

  // Linear preload through bound row/channel descriptors (see the preload).
  template <class TiledMma>
  static constexpr bool kBoundLinearScales =
      !kUsesScheduleScaleCache && moe_detail::row_scale_reusable<TiledMma, BM, BN>() &&
      moe_detail::channel_scale_reusable<TiledMma, BM, BN>() &&
      hute::size<0>(hute::partition_fragment_C(
          TiledMma{}, hute::take<0, 2>(TileShape{}))) == 4 &&
      moe_detail::n_contiguous_values<TiledMma, BM, BN>() >= 4 &&
      moe_detail::transaction_columns_aligned<TiledMma, BM, BN>() && BM > 0 && BN > 0 &&
      BN % 4 == 0 &&
      uint64_t(BM) * sizeof(float) <=
          hute::MubufSrsrc::kMaxExtentBytes&& uint64_t(BN) * sizeof(float) <=
          hute::MubufSrsrc::kMaxExtentBytes;

  template <class TiledMma>
  using ChannelSrsrcStorage =
      hute::conditional_t<kBoundChannelCopy<TiledMma>, ChannelSrsrcOwner,
                          EmptyChannelSrsrcOwner>;

  template <class TiledMma>
  HUTE_HOST_DEVICE static auto make_channel_scale_fragment() {
    using Accumulator = decltype(hute::partition_fragment_C(
        TiledMma{}, hute::take<0, 2>(TileShape{})));
    if constexpr (kStaticChannelBroadcast) {
      return EmptyChannelFragment{};
    } else if constexpr (moe_detail::channel_scale_reusable<TiledMma, BM, BN>()) {
      return hute::make_tensor<float>(hute::make_shape(
          hute::size<0>(Accumulator{}), hute::size<2>(Accumulator{})));
    } else {
      return hute::make_tensor<float>(hute::shape(Accumulator{}));
    }
  }

  // This object owns scale values and only borrows the caller's bound Params.
  // No fragment view points back into the object across its return by value.
  template <class TiledMma>
  struct PreloadedExecution : ChannelSrsrcStorage<TiledMma> {
    using Accumulator = decltype(hute::partition_fragment_C(
        TiledMma{}, hute::take<0, 2>(TileShape{})));
    using RowScaleFragment = decltype(make_row_scale_fragment<TiledMma>());
    using ChannelScaleFragment =
        decltype(make_channel_scale_fragment<TiledMma>());

    Params const& params_;
    RowScaleFragment tCrRowScale_;
    ChannelScaleFragment tCrChannelScale_;
    float channel_scale_broadcast_ = 0.f;

    template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
              class ResidueMNK>
    HUTE_DEVICE PreloadedExecution(Params const& params,
                                   ProblemShapeMNKL problem_shape_mnkl,
                                   BlockShapeMNK blk_shape_MNK,
                                   BlockCoordMNKL blk_coord_mnkl,
                                   TiledMma tiled_mma, ResidueMNK residue_mnk,
                                   int thread_idx)
        : params_(params),
          tCrRowScale_(make_row_scale_fragment<TiledMma>()),
          tCrChannelScale_(make_channel_scale_fragment<TiledMma>()) {
      using namespace hute;
      static_assert(is_same_v<remove_cvref_t<BlockShapeMNK>, TileShape>,
                    "Preload block tile must match the epilogue tile.");
      (void)problem_shape_mnkl;
      constexpr bool DelayChannelClear =
          kUsesScheduleScaleCache && is_same_v<ChannelPitch, _1> &&
          moe_detail::channel_scale_reusable<TiledMma, BM, BN>() &&
          hute::size<0>(hute::partition_fragment_C(
              TiledMma{}, hute::take<0, 2>(TileShape{}))) == 4 &&
          moe_detail::n_contiguous_values<TiledMma, BM, BN>() >= 4 &&
          moe_detail::transaction_columns_aligned<TiledMma, BM, BN>() && BN % 4 == 0;
      // Linear row/channel scales of a full-N tile with unit strides are read
      // through two local buffer descriptors: rows beyond the valid extent
      // fall outside the row descriptor and read zero, as the generic path
      // leaves them. Other strides, alignments and N tails use that path.
      if constexpr (kBoundLinearScales<TiledMma>) {
        if (load_bound_linear_scales(params, blk_shape_MNK, blk_coord_mnkl,
                                     tiled_mma, residue_mnk, thread_idx))
          return;
      }
      clear(tCrRowScale_);
      if constexpr (!kStaticChannelBroadcast && !DelayChannelClear)
        clear(tCrChannelScale_);
      if (get<0>(residue_mnk) <= 0 || get<1>(residue_mnk) <= 0) {
        if constexpr (DelayChannelClear) clear(tCrChannelScale_);
        return;
      }

      auto cD = make_identity_tensor(take<0, 2>(blk_shape_MNK));
      auto tCcD_mma = tiled_mma.get_thread_slice(thread_idx).partition_C(cD);
      int64_t const m_coord = get<0>(blk_coord_mnkl);
      int64_t const n_coord = get<1>(blk_coord_mnkl);
      int64_t const row_scale_stride = get<0>(params.dRow);
      int64_t const channel_scale_stride = get<0>(params.dChannel);
      // Preloads are still pending when the Mainloop starts. bind_output keeps
      // their pointers derived from kernel arguments, so these are global
      // loads outside the LDS/scalar counter and the Mainloop's R2R exchanges
      // retain exact per-consumer waits.
      auto is_math_value_valid = [&](auto v, auto m, auto n) {
        return elem_less(tCcD_mma(v, m, n), take<0, 2>(residue_mnk));
      };

      if constexpr (moe_detail::row_scale_reusable<TiledMma, BM, BN>()) {
        for_each(
            make_seq<decltype(size<1>(Accumulator{}))::value>{}, [&](auto m) {
              int64_t const row = get<0>(tCcD_mma(_0{}, m, _0{}));
              if (row < get<0>(residue_mnk))
                tCrRowScale_(m) = moe_detail::load_global_scale(
                    params.ptr_row + (m_coord * BM + row) * row_scale_stride);
            });
      } else {
        for_each(
            make_seq<decltype(size<1>(Accumulator{}))::value>{}, [&](auto m) {
              for_each(make_seq<decltype(size<2>(Accumulator{}))::value>{},
                       [&](auto n) {
                         for_each(
                             make_seq<hute::size<0>(hute::partition_fragment_C(
                                 TiledMma{}, hute::take<0, 2>(TileShape{})))>{},
                             [&](auto v) {
                               if (!is_math_value_valid(v, m, n)) return;
                               auto row = get<0>(tCcD_mma(v, m, n));
                               tCrRowScale_(v, m, n) = moe_detail::load_global_scale(
                                   params.ptr_row +
                                   (m_coord * BM + row) * row_scale_stride);
                             });
                       });
            });
      }

      if constexpr (kStaticChannelBroadcast) {
        channel_scale_broadcast_ = moe_detail::load_global_scale(params.ptr_channel);
      } else if (channel_scale_stride == 0) {
        channel_scale_broadcast_ = moe_detail::load_global_scale(params.ptr_channel);
        if constexpr (!kUsesScheduleScaleCache &&
                      moe_detail::channel_scale_reusable<TiledMma, BM, BN>())
          fill(tCrChannelScale_, channel_scale_broadcast_);
      } else if constexpr (moe_detail::channel_scale_reusable<TiledMma, BM, BN>()) {
        // A full N tile and the MMA alignment proof make this test uniform
        // for all four-value scale transactions in the current work.
        if constexpr (kUsesScheduleScaleCache &&
                      hute::size<0>(hute::partition_fragment_C(
                          TiledMma{}, hute::take<0, 2>(TileShape{}))) == 4 &&
                      moe_detail::n_contiguous_values<TiledMma, BM, BN>() >= 4 &&
                      moe_detail::transaction_columns_aligned<TiledMma, BM, BN>() &&
                      BN % 4 == 0) {
          if (get<1>(residue_mnk) == BN && channel_scale_stride == 1 &&
              uintptr_t(params.ptr_channel) % 16 == 0) {
            if constexpr (kBoundChannelCopy<TiledMma>) {
              using ChannelLayout = typename ChannelScaleFragment::layout_type;
              using ChannelEngine = typename ChannelScaleFragment::engine_type;
              static_assert(
                  sizeof(float) == 4 &&
                      alignof(typename ChannelEngine::Storage) >= 16 &&
                      alignof(ChannelScaleFragment) >= 16,
                  "Bound channel copies require aligned FP32 storage.");
              HUTE_STATIC_ASSERT_V(size<0>(ChannelLayout{}) == _4{});
              HUTE_STATIC_ASSERT_V(stride<0>(ChannelLayout{}) == _1{});
              HUTE_STATIC_ASSERT_V(stride<1>(ChannelLayout{}) % _4{} == _0{});

              constexpr uint64_t tile_bytes = uint64_t(BN) * sizeof(float);
              constexpr uint64_t max_address = MubufSrsrc::kMaxBaseAddressBytes;
              uint64_t const base = uintptr_t(params.ptr_channel);
              bool const origin_fits =
                  n_coord >= 0 && base <= max_address &&
                  uint64_t(n_coord) <= (max_address - base) / tile_bytes;
              if (origin_fits) {
                uint64_t const tile_address =
                    base + uint64_t(n_coord) * tile_bytes;
                if (tile_bytes - 1 <= max_address - tile_address) {
                  auto tile_ptr = params.ptr_channel + n_coord * int64_t(BN);
                  this->channel_srsrc_ = make_mubuf_srsrc(
                      tile_ptr, static_cast<uint32_t>(tile_bytes));
                  for_each(make_seq<decltype(size<2>(Accumulator{}))::value>{},
                           [&](auto n) {
                             int64_t const first =
                                 get<1>(tCcD_mma(_0{}, _0{}, n));
                             uint64_t const offset_bytes =
                                 uint64_t(first) * sizeof(float);
                             load_buffer_channel_packet(
                                 this->channel_srsrc_, static_cast<uint32_t>(offset_bytes), tCrChannelScale_(_, n));
                           });
                  return;
                }
              }
            }
            for_each(make_seq<decltype(size<2>(Accumulator{}))::value>{},
                     [&](auto n) {
                       int64_t const first = get<1>(tCcD_mma(_0{}, _0{}, n));
                       auto ptr = params.ptr_channel + n_coord * BN + first;
                       moe_detail::load_global_channel_packet(ptr, tCrChannelScale_(_, n));
                     });
            return;
          }
        }
        if constexpr (DelayChannelClear) clear(tCrChannelScale_);
        for_each(
            make_seq<decltype(size<2>(Accumulator{}))::value>{}, [&](auto n) {
              int64_t const first = get<1>(tCcD_mma(_0{}, _0{}, n));
              if constexpr (moe_detail::n_contiguous_values<TiledMma, BM, BN>() >=
                                hute::size<0>(hute::partition_fragment_C(
                                    TiledMma{},
                                    hute::take<0, 2>(TileShape{}))) &&
                            hute::size<0>(hute::partition_fragment_C(
                                TiledMma{}, hute::take<0, 2>(TileShape{}))) ==
                                4) {
                if (first + 4 <= get<1>(residue_mnk) &&
                    channel_scale_stride == 1) {
                  auto ptr = params.ptr_channel + n_coord * BN + first;
                  if (uintptr_t(ptr) % 16 == 0) {
                    moe_detail::load_global_channel_packet(ptr, tCrChannelScale_(_, n));
                    return;
                  }
                }
              }
              for_each(make_seq<hute::size<0>(hute::partition_fragment_C(
                           TiledMma{}, hute::take<0, 2>(TileShape{})))>{},
                       [&](auto v) {
                         int64_t const col = get<1>(tCcD_mma(v, _0{}, n));
                         if (col < get<1>(residue_mnk))
                           tCrChannelScale_(v, n) = moe_detail::load_global_scale(
                               params.ptr_channel +
                               (n_coord * BN + col) * channel_scale_stride);
                       });
            });
      } else {
        for_each(
            make_seq<decltype(size<1>(Accumulator{}))::value>{}, [&](auto m) {
              for_each(make_seq<decltype(size<2>(Accumulator{}))::value>{},
                       [&](auto n) {
                         for_each(
                             make_seq<hute::size<0>(hute::partition_fragment_C(
                                 TiledMma{}, hute::take<0, 2>(TileShape{})))>{},
                             [&](auto v) {
                               if (!is_math_value_valid(v, m, n)) return;
                               auto col = get<1>(tCcD_mma(v, m, n));
                               tCrChannelScale_(v, m, n) = moe_detail::load_global_scale(
                                   params.ptr_channel +
                                   (n_coord * BN + col) * channel_scale_stride);
                             });
                       });
            });
      }
    }

    template <class BlockShapeMNK, class BlockCoordMNKL, class ResidueMNK>
    HUTE_DEVICE bool load_bound_linear_scales(Params const& params,
                                              BlockShapeMNK blk_shape_MNK,
                                              BlockCoordMNKL blk_coord_mnkl,
                                              TiledMma tiled_mma,
                                              ResidueMNK residue_mnk,
                                              int thread_idx) {
      using namespace hute;
      int64_t const valid_rows = get<0>(residue_mnk);
      if (valid_rows <= 0 || get<1>(residue_mnk) != BN ||
          get<0>(params.dRow) != 1 || get<0>(params.dChannel) != 1 ||
          uintptr_t(params.ptr_channel) % 16 != 0)
        return false;
      int64_t const m_coord = get<0>(blk_coord_mnkl);
      int64_t const n_coord = get<1>(blk_coord_mnkl);
      // Each descriptor spans only scale elements of this work: its valid
      // rows and its complete N tile, which lie in the caller's scale
      // allocations and therefore in the device address space the descriptor
      // base covers.
      constexpr uint32_t channel_tile_bytes = uint32_t(BN * sizeof(float));
      uint32_t const row_bytes = uint32_t(
          (valid_rows < BM ? valid_rows : int64_t(BM)) * sizeof(float));
      auto cD = make_identity_tensor(take<0, 2>(blk_shape_MNK));
      auto tCcD_mma = tiled_mma.get_thread_slice(thread_idx).partition_C(cD);
      // The descriptors are consumed by the Copies below and not retained.
      auto row_srsrc =
          make_mubuf_srsrc(params.ptr_row + m_coord * BM, row_bytes);
      for_each(
          make_seq<decltype(size<1>(Accumulator{}))::value>{}, [&](auto m) {
            int64_t const row = get<0>(tCcD_mma(_0{}, m, _0{}));
            auto gRowScale =
                make_tensor(make_mubuf_ptr<float const>(
                                row_srsrc, uint32_t(row * sizeof(float)), 0),
                            Layout<_1>{});
            // Load into an owned temporary: the Copy views its destination as
            // raw dwords, which must not alias the cache member storage.
            auto rRowScale = make_tensor<float>(Layout<_1>{});
            copy(Copy_Atom<BUFFER_LOAD<uint32_t>, float>{}, gRowScale,
                 rRowScale);
            tCrRowScale_(m) = rRowScale(_0{});
          });
      auto channel_srsrc = make_mubuf_srsrc(
          params.ptr_channel + n_coord * BN, channel_tile_bytes);
      for_each(make_seq<decltype(size<2>(Accumulator{}))::value>{},
               [&](auto n) {
                 int64_t const first = get<1>(tCcD_mma(_0{}, _0{}, n));
                 auto rChannelScale_vec = make_tensor<float>(Layout<_4>{});
                 load_buffer_channel_packet(
                     channel_srsrc, uint32_t(first * sizeof(float)), rChannelScale_vec);
                 for_each(make_seq<4>{}, [&](auto v) {
                   tCrChannelScale_(v, n) = rChannelScale_vec(v);
                 });
               });
      return true;
    }

    template <class V, class M, class N>
    HUTE_DEVICE float row_scale(V v, M m, N n) const {
      if constexpr (moe_detail::row_scale_reusable<TiledMma, BM, BN>())
        return tCrRowScale_(m);
      else
        return tCrRowScale_(v, m, n);
    }

    template <class V, class M, class N>
    HUTE_DEVICE float channel_scale(V v, M m, N n) const {
      if constexpr (kStaticChannelBroadcast) {
        return channel_scale_broadcast_;
      } else if constexpr (!kUsesScheduleScaleCache &&
                           moe_detail::channel_scale_reusable<TiledMma, BM, BN>()) {
        // The preload stores a broadcast channel scale into every slot.
        return tCrChannelScale_(v, n);
      } else {
        if (hute::get<0>(params_.dChannel) == 0)
          return channel_scale_broadcast_;
        if constexpr (moe_detail::channel_scale_reusable<TiledMma, BM, BN>())
          return tCrChannelScale_(v, n);
        else
          return tCrChannelScale_(v, m, n);
      }
    }

    template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
              class AccumulatorTensor, class TiledMmaType, class ResidueMNK>
    HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                                BlockShapeMNK blk_shape_MNK,
                                BlockCoordMNKL blk_coord_mnkl,
                                AccumulatorTensor const& accumulators,
                                TiledMmaType tiled_mma, ResidueMNK residue_mnk,
                                int thread_idx,
                                SharedStorage& shared_storage) const {
      static_assert(
          hute::is_same_v<hute::remove_cvref_t<TiledMmaType>, TiledMma>,
          "Preloaded output must use the same TiledMma type.");
      if (hute::get<0>(residue_mnk) > 0 && hute::get<1>(residue_mnk) > 0)
        hute::wait_vmcnt<0>();
      DirectStoreEpilogue epilogue{params_};
      epilogue.run_output_impl(problem_shape_mnkl, blk_shape_MNK,
                               blk_coord_mnkl, accumulators, tiled_mma,
                               residue_mnk, thread_idx, shared_storage, *this);
    }
  };

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class TiledMmaType, class ResidueMNK>
  HUTE_DEVICE static auto preload(Params const& params,
                                  ProblemShapeMNKL problem_shape_mnkl,
                                  BlockShapeMNK blk_shape_MNK,
                                  BlockCoordMNKL blk_coord_mnkl,
                                  TiledMmaType tiled_mma,
                                  ResidueMNK residue_mnk, int thread_idx) {
    return PreloadedExecution<TiledMmaType>{
        params,    problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
        tiled_mma, residue_mnk,        thread_idx};
  }

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class AccumulatorTensor, class TiledMmaType, class ResidueMNK>
  HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                              BlockShapeMNK blk_shape_MNK,
                              BlockCoordMNKL blk_coord_mnkl,
                              AccumulatorTensor const& accumulators,
                              TiledMmaType tiled_mma, ResidueMNK residue_mnk,
                              int thread_idx, SharedStorage& shared_storage) {
    if constexpr (kUsesScheduleScaleCache) {
      auto execution =
          preload(params_, problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
                  tiled_mma, residue_mnk, thread_idx);
      execution(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators,
                tiled_mma, residue_mnk, thread_idx, shared_storage);
    } else {
      run_output_impl(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
                      accumulators, tiled_mma, residue_mnk, thread_idx,
                      shared_storage, NoScaleCache{});
    }
  }

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class AccumulatorTensor, class TiledMmaType, class ResidueMNK,
            class ScaleCache>
  HUTE_DEVICE void run_output_impl(
      ProblemShapeMNKL problem_shape_mnkl, BlockShapeMNK blk_shape_MNK,
      BlockCoordMNKL blk_coord_mnkl, AccumulatorTensor const& accumulators,
      TiledMmaType tiled_mma, ResidueMNK residue_mnk, int thread_idx,
      SharedStorage& shared_storage, ScaleCache const& scale_cache) {
    using namespace hute;
    constexpr int MmaValuesPerThread = hute::size<0>(hute::partition_fragment_C(
        TiledMmaType{}, hute::take<0, 2>(TileShape{})));
    constexpr int MmaNContiguousValues =
        moe_detail::n_contiguous_values<TiledMmaType, BM, BN>();
    static_assert(moe_detail::transaction_columns_aligned<TiledMmaType, BM, BN, StoreElements>(),
                  "DirectStore D packets must have aligned consecutive columns in one row.");
    static_assert(!HasSource ||
                      moe_detail::transaction_columns_aligned<TiledMmaType, BM, BN, SourceElements>(),
                  "DirectStore C packets must have aligned consecutive columns in one row.");
    constexpr bool RowScaleReusable =
        moe_detail::row_scale_reusable<TiledMmaType, BM, BN>();
    constexpr bool ChannelScaleReusable =
        moe_detail::channel_scale_reusable<TiledMmaType, BM, BN>();
    // Preloaded executions own the scales; otherwise they are read here.
    constexpr bool UsesScaleCache = !is_same_v<ScaleCache, NoScaleCache>;
    static_assert(UsesScaleCache || !kUsesScheduleScaleCache,
                  "Ordered scaling reads its scales through the preload.");
    using ExpectedAccumulator =
        decltype(partition_fragment_C(TiledMmaType{}, take<0, 2>(TileShape{})));
    static_assert(is_same_v<typename AccumulatorTensor::value_type,
                            typename TiledMmaType::ValTypeC>,
                  "Accumulator element must match the executing MMA.");
    HUTE_STATIC_ASSERT_V(rank(accumulators) == Int<3>{});
    HUTE_STATIC_ASSERT_V(shape(accumulators) == shape(ExpectedAccumulator{}));
    HUTE_STATIC_ASSERT_V(accumulators.layout() ==
                         ExpectedAccumulator{}.layout());
    static_assert(is_same_v<remove_cvref_t<BlockShapeMNK>, TileShape>,
                  "Executing block tile must match the epilogue tile.");
    (void)shared_storage;
    auto const& params = params_;
    int64_t const M = get<0>(problem_shape_mnkl),
                  N = get<1>(problem_shape_mnkl);
    int64_t const m_coord = get<0>(blk_coord_mnkl),
                  n_coord = get<1>(blk_coord_mnkl);
    int32_t const valid_rows = int32_t(get<0>(residue_mnk));
    auto run_direct_output = [&] {
      auto mD_mn = make_tensor(make_gmem_ptr(params.ptr_D), make_shape(M, N),
                               make_stride(get<0>(params.dD), _1{}));
      auto gD = local_tile(mD_mn, take<0, 2>(blk_shape_MNK),
                           make_coord(m_coord, n_coord));
      auto cD = make_identity_tensor(shape(gD));
      auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
      auto tCcD_mma = thr_mma.partition_C(cD);
      // Own converted D values in MMA order; output Copy views borrow them.
      auto tCrD = make_tensor<ElementD>(shape(accumulators));
      if constexpr (!HasSource) clear(tCrD);
      HUTE_STATIC_ASSERT_V(size<0>(accumulators) == Int<MmaValuesPerThread>{});

      auto scale_accumulator = [&](auto accumulator_value, float row_scale,
                                   float channel_scale) {
        return Bindings::scale(params, float(accumulator_value), row_scale,
                               channel_scale);
      };
      auto convert_output_pair =
          [&](hytlass::Array<float, 2> const& compute_pair) {
            return FusionOp::ThreadOp::convert_pair(compute_pair);
          };

      // For a legal x4 Copy, prepare the source transaction being consumed.
      // The retiled MMA-slot view
      // supplies the accumulator, caches and C coordinates; it makes no
      // assumption that the Copy's repeat indices are MMA repeat indices.
      if constexpr (StoreElements == 4 && CopyAtomR2G::NumValSrc == 4 &&
                    MmaNContiguousValues >= 4 && RowScaleReusable &&
                    ChannelScaleReusable &&
                    moe_detail::transaction_columns_aligned<TiledMmaType, BM, BN>()) {
        auto tiled_r2g = make_tiled_copy_C(CopyAtomR2G{}, tiled_mma);
        auto tD = tiled_r2g.get_slice(thread_idx);
        auto tDgD = tD.partition_D(gD);
        auto tDcD = tD.partition_D(cD);
        auto tDrD_copy_view = tD.retile_S(tCrD);
        // Retiling changes the access view without allocating another fragment.
        auto tDaC_copy_view = tD.retile_S(accumulators);
        auto cMmaSlots = make_identity_tensor(shape(accumulators));
        auto tDcMmaSlots = tD.retile_S(cMmaSlots);
        auto partition_store_transactions = [&](auto const& tensor) {
          return logical_divide(
              group_modes<1, remove_cvref_t<decltype(tensor)>::rank>(tensor),
              make_tile(Layout<_4>{}, _));
        };
        auto tDrD_transactions = partition_store_transactions(tDrD_copy_view);
        auto tDaC_transactions = partition_store_transactions(tDaC_copy_view);
        auto tDcMmaSlots_transactions =
            partition_store_transactions(tDcMmaSlots);
        auto tDgD_transactions = partition_store_transactions(tDgD);
        auto tDcD_transactions = partition_store_transactions(tDcD);
        int64_t const row_scale_stride = get<0>(params.dRow);
        int64_t const channel_scale_stride = get<0>(params.dChannel);
        auto tCrRowScale =
            make_tensor<float>(make_shape(size<1>(accumulators)));
        auto tCrChannelScale = make_tensor<float>(
            make_shape(Int<MmaValuesPerThread>{}, size<2>(accumulators)));
        clear(tCrRowScale);
        clear(tCrChannelScale);
        bool const has_valid_math =
            get<0>(residue_mnk) > 0 && get<1>(residue_mnk) > 0;
        if constexpr (!UsesScaleCache) {
          if (has_valid_math) {
            for_each(make_seq<decltype(size<1>(accumulators))::value>{},
                     [&](auto mr) {
                       int64_t const m = get<0>(tCcD_mma(_0{}, mr, _0{}));
                       if (m < get<0>(residue_mnk))
                         tCrRowScale(mr) =
                             moe_detail::load_global_scale(params.ptr_row +
                                        (m_coord * BM + m) * row_scale_stride);
                     });
            // A full N tile proves every x4 channel transaction at once.
            // Retain the general path for partial N, strided or unaligned
            // scales.
            bool channel_scale_preloaded = false;
            if constexpr (BN > 0 && BN % 4 == 0 &&
                          uint64_t(BN) * sizeof(float) <=
                              MubufSrsrc::kMaxExtentBytes) {
              if (get<1>(residue_mnk) == BN && channel_scale_stride == 1 &&
                  uintptr_t(params.ptr_channel) % 16 == 0) {
                constexpr uint64_t tile_bytes = uint64_t(BN) * sizeof(float);
                constexpr uint64_t max_address =
                    MubufSrsrc::kMaxBaseAddressBytes;
                uint64_t const base_address = uintptr_t(params.ptr_channel);
                bool const origin_fits =
                    n_coord >= 0 && base_address <= max_address &&
                    uint64_t(n_coord) <=
                        (max_address - base_address) / tile_bytes;
                if (origin_fits) {
                  uint64_t const tile_address =
                      base_address + uint64_t(n_coord) * tile_bytes;
                  if (tile_bytes - 1 <= max_address - tile_address) {
                    auto channel_srsrc = make_mubuf_srsrc(
                        params.ptr_channel + n_coord * int64_t(BN),
                        static_cast<uint32_t>(tile_bytes));
                    for_each(
                        make_seq<decltype(size<2>(accumulators))::value>{},
                        [&](auto nr) {
                          int64_t const first =
                              get<1>(tCcD_mma(_0{}, _0{}, nr));
                          load_buffer_channel_packet(
                              channel_srsrc, static_cast<uint32_t>(first * sizeof(float)), tCrChannelScale(_, nr));
                        });
                    channel_scale_preloaded = true;
                  }
                }
              }
            }
            if (!channel_scale_preloaded)
              for_each(make_seq<decltype(size<2>(accumulators))::value>{},
                       [&](auto nr) {
                         int64_t const n = get<1>(tCcD_mma(_0{}, _0{}, nr));
                         if (n + 4 <= get<1>(residue_mnk) &&
                             channel_scale_stride == 1) {
                           auto ptr = params.ptr_channel + n_coord * BN + n;
                           if (uintptr_t(ptr) % 16 == 0) {
                             moe_detail::load_global_channel_packet(ptr, tCrChannelScale(_, nr));
                             return;
                           }
                         }
                         for_each(make_seq<4>{}, [&](auto v) {
                           int64_t const col = get<1>(tCcD_mma(v, _0{}, nr));
                           if (col < get<1>(residue_mnk))
                             tCrChannelScale(v, nr) = moe_detail::load_global_scale(
                                 params.ptr_channel +
                                 (n_coord * BN + col) * channel_scale_stride);
                         });
                       });
          }
        }
        auto row_scale_for = [&](auto v, auto m, auto n) {
          if constexpr (UsesScaleCache)
            return scale_cache.row_scale(v, m, n);
          else
            return tCrRowScale(m);
        };
        auto channel_scale_for = [&](auto v, auto m, auto n) {
          if constexpr (UsesScaleCache)
            return scale_cache.channel_scale(v, m, n);
          else
            return tCrChannelScale(v, n);
        };
        int32_t const valid_cols = int32_t(get<1>(residue_mnk));
        // Compute a batch before issuing its stores. Batching gives the
        // scheduler independent stores while limiting the live converted data
        // alongside the M16 accumulators.
        constexpr int CopyRestCount =
            decltype(size<1>(tDrD_transactions))::value;
        constexpr int VectorsPerRest =
            decltype(size<0, 1>(tDrD_transactions))::value;
        constexpr int TransactionCount = CopyRestCount * VectorsPerRest;
        constexpr int TransactionsPerBatch =
            TransactionCount % 8 == 0 ? 8 : TransactionCount;
        auto for_each_transaction_batch = [&](auto batch_size, auto&& compute_transaction_fn,
                                              auto&& store_transaction_fn) {
          constexpr int Batch = decltype(batch_size)::value;
          static_assert(TransactionCount % Batch == 0);
          for_each(make_seq<TransactionCount / Batch>{},
                   [&](auto transaction_batch_idx) {
                     auto for_each_batch_transaction =
                         [&](auto&& visit_transaction) {
                           for_each(
                               make_seq<Batch>{},
                               [&](auto transaction_in_batch_idx) {
                                 constexpr int transaction_idx =
                                     decltype(transaction_batch_idx)::value *
                                         Batch +
                                     decltype(transaction_in_batch_idx)::value;
                                 visit_transaction(
                                     Int<transaction_idx / VectorsPerRest>{},
                                     Int<transaction_idx % VectorsPerRest>{});
                               });
                         };
                     for_each_batch_transaction(compute_transaction_fn);
                     hute::scheduler_barrier();
                     for_each_batch_transaction(store_transaction_fn);
                   });
        };
        // A complete tile (every row computed and written, every column valid,
        // x4 stores, no C) needs no predicate.
        bool const no_source_c = [&] {
          if constexpr (!HasSource)
            return true;
          else
            return params.beta == 0;
        }();
        bool const use_unpredicated_x4_path =
            get<0>(residue_mnk) == BM && valid_rows == BM && valid_cols == BN &&
            no_source_c;
        auto compute_unpredicated_transaction = [&](auto copy_rest_idx,
                                                    auto copy_vector_idx) {
          auto vector_coord = make_coord(_, copy_vector_idx);
          auto tDrD_transaction =
              tDrD_transactions(vector_coord, copy_rest_idx);
          auto tDcMmaSlots_transaction =
              tDcMmaSlots_transactions(vector_coord, copy_rest_idx);
          auto tDaC_transaction =
              tDaC_transactions(vector_coord, copy_rest_idx);
          for_each(make_seq<2>{}, [&](auto pair_idx) {
            auto value_scales = [&](auto pair_element_idx) {
              auto mma_slot_coord =
                  tDcMmaSlots_transaction(pair_idx * _2{} + pair_element_idx);
              auto mma_value_idx =
                  crd2idx(get<0>(mma_slot_coord), get<0>(shape(accumulators)));
              auto mma_m_idx =
                  crd2idx(get<1>(mma_slot_coord), get<1>(shape(accumulators)));
              auto mma_n_idx =
                  crd2idx(get<2>(mma_slot_coord), get<2>(shape(accumulators)));
              return make_tuple(
                  float(tDaC_transaction(pair_idx * _2{} + pair_element_idx)),
                  row_scale_for(mma_value_idx, mma_m_idx, mma_n_idx),
                  channel_scale_for(mma_value_idx, mma_m_idx, mma_n_idx));
            };
            auto const first = value_scales(_0{});
            auto const second = value_scales(_1{});
            hytlass::Array<float, 2> compute_pair;
            if constexpr (!HasSource) {
              compute_pair[0] = scale_accumulator(get<0>(first), get<1>(first),
                                                  get<2>(first));
              compute_pair[1] = scale_accumulator(
                  get<0>(second), get<1>(second), get<2>(second));
            } else {
              float value0, value1;
              FusionOp::ThreadOp::scale_pair(
                  get<0>(first), get<0>(second), get<1>(first), get<1>(second),
                  get<2>(first), get<2>(second), params.alpha, value0, value1);
              compute_pair[0] = value0;
              compute_pair[1] = value1;
            }
            auto output_pair = convert_output_pair(compute_pair);
            tDrD_transaction(pair_idx * _2{}) = output_pair[0];
            tDrD_transaction(pair_idx * _2{} + _1{}) = output_pair[1];
          });
        };
        if (use_unpredicated_x4_path) {
          auto store_unpredicated_transaction = [&](auto copy_rest_idx,
                                                    auto copy_vector_idx) {
            auto vector_coord = make_coord(_, copy_vector_idx);
            HUTE_STATIC_ASSERT_V(
                max_common_vector(
                    tDrD_transactions(vector_coord, copy_rest_idx),
                    tDgD_transactions(vector_coord, copy_rest_idx)) >= Int<4>{},
                "DirectVector transactions must be N-contiguous.");
            copy(CopyAtomR2G{}, tDrD_transactions(vector_coord, copy_rest_idx),
                 tDgD_transactions(vector_coord, copy_rest_idx));
          };
          // Keep fewer converted packets live beside large MMA fragments.
          constexpr int CompleteTileBatch =
              HasSource && TransactionCount >= 32 && TransactionCount % 2 == 0
                  ? 2 : TransactionsPerBatch;
          for_each_transaction_batch(Int<CompleteTileBatch>{},
                                     compute_unpredicated_transaction,
                                     store_unpredicated_transaction);
          return;
        }
        constexpr bool PruneOrderedRows =
            is_same_v<EpilogueSchedule, EpilogueDirectStoreDeferred> &&
            is_same_v<typename TiledMmaType::ValTypeC, int32_t>;
        if constexpr (kUsesScheduleScaleCache && !PruneOrderedRows && BN % 4 == 0) {
          if (no_source_c && valid_rows > 0 && valid_rows < BM && valid_cols == BN) {
            auto store_row_predicated_transaction = [&](auto copy_rest_idx,
                                                        auto copy_vector_idx) {
              auto vector_coord = make_coord(_, copy_vector_idx);
              auto tDcD_transaction =
                  tDcD_transactions(vector_coord, copy_rest_idx);
              if (get<0>(tDcD_transaction(_0{})) >= valid_rows) return;
              HUTE_STATIC_ASSERT_V(
                  max_common_vector(
                      tDrD_transactions(vector_coord, copy_rest_idx),
                      tDgD_transactions(vector_coord, copy_rest_idx)) >=
                      Int<4>{},
                  "DirectVector transactions must be N-contiguous.");
              copy(CopyAtomR2G{},
                   tDrD_transactions(vector_coord, copy_rest_idx),
                   tDgD_transactions(vector_coord, copy_rest_idx));
            };
            for_each_transaction_batch(Int<TransactionsPerBatch>{},
                                       compute_unpredicated_transaction,
                                       store_row_predicated_transaction);
            return;
          }
        }
        if constexpr ((!kUsesScheduleScaleCache || PruneOrderedRows) && BN % 4 == 0) {
          enum : int {
            MmaMCount = decltype(size<1>(accumulators))::value,
            MmaNCount = decltype(size<2>(accumulators))::value
          };
          // Derive the grouping from the actual Copy's MMA-slot retile. Copy
          // repeat indices need not equal either MMA repeat index.
          constexpr auto row_groups = []() constexpr {
            struct Groups {
              bool supported = true;
              hute::array<int, MmaMCount * MmaNCount> transaction{};
            } result;
            for (int i = 0; i < MmaMCount * MmaNCount; ++i)
              result.transaction[i] = -1;
            using Accumulator = remove_cvref_t<decltype(accumulators)>;
            using SlotLayout = typename remove_cvref_t<
                decltype(tDcMmaSlots_transactions)>::layout_type;
            if constexpr (is_static<SlotLayout>::value) {
              // Apply the static retiled layout to a zero-origin slot iterator.
              auto slots = make_identity_tensor(shape(Accumulator{}));
              auto slot_transactions = make_tensor(slots.data(), SlotLayout{});
              for_each(make_seq<TransactionCount>{}, [&](auto transaction_idx) {
                constexpr int tx = decltype(transaction_idx)::value;
                int first_m = -1, first_n = -1, value_mask = 0;
                for_each(make_seq<4>{}, [&](auto value_idx) {
                  auto slot = slot_transactions(
                      make_coord(value_idx, Int<tx % VectorsPerRest>{}),
                      Int<tx / VectorsPerRest>{});
                  auto v = crd2idx(get<0>(slot), get<0>(shape(Accumulator{})));
                  auto m = crd2idx(get<1>(slot), get<1>(shape(Accumulator{})));
                  auto n = crd2idx(get<2>(slot), get<2>(shape(Accumulator{})));
                  if constexpr (is_static<decltype(v)>::value &&
                                is_static<decltype(m)>::value &&
                                is_static<decltype(n)>::value) {
                    if (first_m == -1) {
                      first_m = int(m);
                      first_n = int(n);
                    }
                    if (first_m != int(m) || first_n != int(n) || int(v) < 0 ||
                        int(v) >= 4 || (value_mask & (1 << int(v))) != 0) {
                      result.supported = false;
                    } else {
                      value_mask |= 1 << int(v);
                    }
                  } else {
                    result.supported = false;
                  }
                });
                if (first_m < 0 || first_m >= MmaMCount || first_n < 0 ||
                    first_n >= MmaNCount || value_mask != 15) {
                  result.supported = false;
                } else {
                  int const index = first_m * MmaNCount + first_n;
                  if (result.transaction[index] != -1) result.supported = false;
                  result.transaction[index] = tx;
                }
              });
            } else {
              result.supported = false;
            }
            for (int i = 0; i < MmaMCount * MmaNCount; ++i)
              if (result.transaction[i] < 0) result.supported = false;
            return result;
          }();
          if constexpr (row_groups.supported &&
                        TransactionCount == MmaMCount * MmaNCount &&
                        TransactionsPerBatch % MmaNCount == 0) {
            constexpr int RowsPerBatch = TransactionsPerBatch / MmaNCount;
            if constexpr (MmaMCount % RowsPerBatch == 0) {
              if (valid_rows > 0 && valid_rows < BM && valid_cols == BN &&
                  no_source_c &&
                  valid_rows == get<0>(residue_mnk)) {
                auto visit_row_transactions = [&](auto mma_m, auto&& visit) {
                  for_each(make_seq<MmaNCount>{}, [&](auto mma_n) {
                    constexpr int tx =
                        row_groups
                            .transaction[decltype(mma_m)::value * MmaNCount +
                                         decltype(mma_n)::value];
                    visit(Int<tx / VectorsPerRest>{},
                          Int<tx % VectorsPerRest>{});
                  });
                };
                for_each(make_seq<MmaMCount / RowsPerBatch>{}, [&](auto batch) {
                  auto visit_batch_rows = [&](auto&& visit) {
                    for_each(make_seq<RowsPerBatch>{}, [&](auto row_in_batch) {
                      visit(Int<decltype(batch)::value * RowsPerBatch +
                                decltype(row_in_batch)::value>{});
                    });
                  };
                  visit_batch_rows([&](auto mma_m) {
                    if (get<0>(tCcD_mma(_0{}, mma_m, _0{})) < valid_rows)
                      visit_row_transactions(mma_m,
                                             compute_unpredicated_transaction);
                  });
                  // Let the compiler interleave compute and stores around
                  // the row predicates of large source-capable fragments.
                  if constexpr (!HasSource || TransactionCount < 32)
                    hute::scheduler_barrier();
                  visit_batch_rows([&](auto mma_m) {
                    if (get<0>(tCcD_mma(_0{}, mma_m, _0{})) < valid_rows) {
                      visit_row_transactions(mma_m, [&](auto copy_rest_idx,
                                                        auto copy_vector_idx) {
                        auto coord = make_coord(_, copy_vector_idx);
                        HUTE_STATIC_ASSERT_V(
                            max_common_vector(
                                tDrD_transactions(coord, copy_rest_idx),
                                tDgD_transactions(coord, copy_rest_idx)) >=
                                Int<4>{},
                            "DirectVector transactions must be N-contiguous.");
                        copy(CopyAtomR2G{},
                             tDrD_transactions(coord, copy_rest_idx),
                             tDgD_transactions(coord, copy_rest_idx));
                      });
                    }
                  });
                });
                return;
              }
            }
          }
        }

        // Otherwise every value and store carries its row/column predicate.
        auto compute_transaction = [&](auto read_source_c, auto copy_rest_idx,
                                       auto copy_vector_idx) {
          constexpr bool ReadC = decltype(read_source_c)::value;
          auto vector_coord = make_coord(_, copy_vector_idx);
          auto tDrD_transaction =
              tDrD_transactions(vector_coord, copy_rest_idx);
          auto tDcD_transaction =
              tDcD_transactions(vector_coord, copy_rest_idx);
          auto tDcMmaSlots_transaction =
              tDcMmaSlots_transactions(vector_coord, copy_rest_idx);
          auto tDaC_transaction =
              tDaC_transactions(vector_coord, copy_rest_idx);
          int32_t const row = int32_t(get<0>(tDcD_transaction(_0{})));
          int32_t const col = int32_t(get<1>(tDcD_transaction(_0{})));
          bool const row_has_math = row < get<0>(residue_mnk);
          auto source = [&] {
            if constexpr (!HasSource)
              return make_tuple();
            else if constexpr (ReadC)
              return Bindings::template load_source<CopyAtomG2R, 4>(
                  params, m_coord * BM + row, n_coord * BN + col, valid_cols - col, row_has_math);
            else
              return make_tuple();
          }();
          auto tDrD_compute = make_tensor<float>(Layout<_4>{});
          for_each(make_seq<4>{}, [&](auto v) {
            auto mma_slot_coord = tDcMmaSlots_transaction(v);
            auto mma_value_idx =
                crd2idx(get<0>(mma_slot_coord), get<0>(shape(accumulators)));
            auto mma_m_idx =
                crd2idx(get<1>(mma_slot_coord), get<1>(shape(accumulators)));
            auto mma_n_idx =
                crd2idx(get<2>(mma_slot_coord), get<2>(shape(accumulators)));
            bool const is_math_valid =
                row_has_math && col + int32_t(v) < valid_cols;
            // Select, not branch: written rows without math (zero capacity
            // output) and column tails stay exactly zero.
            float value = scale_accumulator(
                tDaC_transaction(v),
                row_scale_for(mma_value_idx, mma_m_idx, mma_n_idx),
                channel_scale_for(mma_value_idx, mma_m_idx, mma_n_idx));
            if constexpr (HasSource) {
              if constexpr (ReadC) {
                if (is_math_valid) value = Bindings::add_source(params, value, source(v));
              }
            }
            tDrD_compute(v) = is_math_valid ? value : 0.f;
          });
          // Both conversion lanes use the same RNE ABI as the complete-tile
          // path. All four store slots are set.
          for_each(make_seq<2>{}, [&](auto pair_idx) {
            hytlass::Array<float, 2> compute_pair;
            compute_pair[0] = tDrD_compute(pair_idx * _2{});
            compute_pair[1] = tDrD_compute(pair_idx * _2{} + _1{});
            auto output_pair = convert_output_pair(compute_pair);
            tDrD_transaction(pair_idx * _2{}) = output_pair[0];
            tDrD_transaction(pair_idx * _2{} + _1{}) = output_pair[1];
          });
        };
        auto store_transaction = [&](auto copy_rest_idx, auto copy_vector_idx) {
          auto vector_coord = make_coord(_, copy_vector_idx);
          auto tDrD_transaction =
              tDrD_transactions(vector_coord, copy_rest_idx);
          auto tDgD_transaction =
              tDgD_transactions(vector_coord, copy_rest_idx);
          auto tDcD_transaction =
              tDcD_transactions(vector_coord, copy_rest_idx);
          // A transaction is four N-contiguous values of one row, so one row
          // and one column test classify all of them.
          HUTE_STATIC_ASSERT_V(
              max_common_vector(tDrD_transaction, tDgD_transaction) >= Int<4>{},
              "DirectVector transactions must be N-contiguous.");
          int32_t const row = int32_t(get<0>(tDcD_transaction(_0{})));
          int32_t const col = int32_t(get<1>(tDcD_transaction(_0{})));
          if constexpr (PruneOrderedRows) {
            // Compare packet indices on the deferred INT32 path. Its N4
            // origins and residue are both multiples of four.
            if (row >= valid_rows || (uint32_t(col) >> 2) >= (uint32_t(valid_cols) >> 2)) return;
          } else {
            if (row >= valid_rows || col >= valid_cols) return;
          }
          copy(CopyAtomR2G{}, tDrD_transaction, tDgD_transaction);
        };
        auto run_predicated_transactions = [&](auto read_source_c) {
          for_each_transaction_batch(
              Int<TransactionsPerBatch>{},
              [&](auto copy_rest_idx, auto copy_vector_idx) {
                compute_transaction(read_source_c, copy_rest_idx, copy_vector_idx);
              },
              store_transaction);
        };
        if constexpr (HasSource) {
          if (has_valid_math && params.beta != 0) {
            run_predicated_transactions(true_type{});
            return;
          }
        }
        run_predicated_transactions(false_type{});
        return;
      }

      // Batched paths initialize each packet before writing it. The general
      // path also needs zeros for rows written outside the compute residue.
      if constexpr (HasSource) clear(tCrD);
      auto prepare_mma_output = [&](auto read_source_c) {
        constexpr bool ReadC = decltype(read_source_c)::value;
        int64_t const row_scale_stride = get<0>(params.dRow);
        int64_t const channel_scale_stride = get<0>(params.dChannel);
        auto tCrChannelScale = make_tensor<float>(
            make_shape(Int<MmaValuesPerThread>{}, size<2>(accumulators)));
        clear(tCrChannelScale);
        if constexpr (!UsesScaleCache && ChannelScaleReusable) {
          for_each(
              make_seq<decltype(size<2>(accumulators))::value>{},
              [&](auto mma_n_idx) {
                int64_t const first_n = get<1>(tCcD_mma(_0{}, _0{}, mma_n_idx));
                if constexpr (MmaNContiguousValues >= MmaValuesPerThread &&
                              MmaValuesPerThread == 4) {
                  if (first_n + MmaValuesPerThread <= get<1>(residue_mnk) &&
                      channel_scale_stride == 1) {
                    auto ptr = params.ptr_channel + n_coord * BN + first_n;
                    if (uintptr_t(ptr) % 16 == 0) {
                      moe_detail::load_global_channel_packet(ptr, tCrChannelScale(_, mma_n_idx));
                      return;
                    }
                  }
                }
                for_each(make_seq<MmaValuesPerThread>{}, [&](auto v) {
                  int64_t const n = get<1>(tCcD_mma(v, _0{}, mma_n_idx));
                  if (n < get<1>(residue_mnk))
                    tCrChannelScale(v, mma_n_idx) =
                        moe_detail::load_global_scale(params.ptr_channel +
                                   (n_coord * BN + n) * channel_scale_stride);
                });
              });
        }
        for_each(
            make_seq<decltype(size<1>(accumulators))::value>{},
            [&](auto mma_m_idx) {
              float row_scale = 0;
              if constexpr (!kUsesScheduleScaleCache && RowScaleReusable) {
                int64_t const m = get<0>(tCcD_mma(_0{}, mma_m_idx, _0{}));
                if (m >= get<0>(residue_mnk)) return;
                if constexpr (!UsesScaleCache)
                  row_scale = moe_detail::load_global_scale(params.ptr_row +
                                         (m_coord * BM + m) * row_scale_stride);
              }
              for_each(
                  make_seq<decltype(size<2>(accumulators))::value>{},
                  [&](auto mma_n_idx) {
                    auto is_math_value_valid = [&](auto v) {
                      return elem_less(tCcD_mma(v, mma_m_idx, mma_n_idx),
                                       take<0, 2>(residue_mnk));
                    };
                    auto tCrD_compute =
                        make_tensor<float>(Layout<Int<MmaValuesPerThread>>{});
                    clear(tCrD_compute);
                    for_each(make_seq<MmaValuesPerThread>{}, [&](auto v) {
                      if (!is_math_value_valid(v)) return;
                      auto coord = tCcD_mma(v, mma_m_idx, mma_n_idx);
                      float const row = [&] {
                        if constexpr (UsesScaleCache)
                          return scale_cache.row_scale(v, mma_m_idx, mma_n_idx);
                        else if constexpr (RowScaleReusable)
                          return row_scale;
                        else
                          return moe_detail::load_global_scale(params.ptr_row +
                                            (m_coord * BM + get<0>(coord)) *
                                                row_scale_stride);
                      }();
                      float const channel = [&] {
                        if constexpr (UsesScaleCache)
                          return scale_cache.channel_scale(v, mma_m_idx,
                                                           mma_n_idx);
                        else if constexpr (ChannelScaleReusable)
                          return tCrChannelScale(v, mma_n_idx);
                        else
                          return moe_detail::load_global_scale(params.ptr_channel +
                                            (n_coord * BN + get<1>(coord)) *
                                                channel_scale_stride);
                      }();
                      tCrD_compute(v) = scale_accumulator(
                          accumulators(v, mma_m_idx, mma_n_idx), row, channel);
                    });
                    if constexpr (HasSource) {
                      if constexpr (ReadC) {
                        for_each(make_seq<MmaValuesPerThread / SourceElements>{}, [&](auto packet) {
                          constexpr int first = decltype(packet)::value * SourceElements;
                          auto origin = tCcD_mma(Int<first>{}, mma_m_idx, mma_n_idx);
                          if (get<0>(origin) >= get<0>(residue_mnk) ||
                              get<1>(origin) >= get<1>(residue_mnk)) return;
                          auto source = Bindings::template load_source<CopyAtomG2R, SourceElements>(
                              params, m_coord * BM + get<0>(origin), n_coord * BN + get<1>(origin),
                              int(get<1>(residue_mnk)) - int(get<1>(origin)));
                          for_each(make_seq<SourceElements>{}, [&](auto v) {
                            auto i = Int<first>{} + v;
                            tCrD_compute(i) = Bindings::add_source(params, tCrD_compute(i), source(v));
                          });
                        });
                      }
                    }
                    // Conversion grouping is the numerical ABI, independent of
                    // store width.
                    for_each(
                        make_seq<MmaValuesPerThread / 2>{}, [&](auto pair_idx) {
                          constexpr int v = 2 * decltype(pair_idx)::value;
                          hytlass::Array<float, 2> compute_pair;
                          compute_pair[0] = tCrD_compute(Int<v>{});
                          compute_pair[1] = tCrD_compute(Int<v + 1>{});
                          auto output_pair = convert_output_pair(compute_pair);
                          tCrD(Int<v>{}, mma_m_idx, mma_n_idx) = output_pair[0];
                          tCrD(Int<v + 1>{}, mma_m_idx, mma_n_idx) =
                              output_pair[1];
                        });
                    if constexpr (MmaValuesPerThread % 2 != 0) {
                      constexpr int last = MmaValuesPerThread - 1;
                      hytlass::Array<float, 2> pair;
                      pair[0] = tCrD_compute(Int<last>{});
                      pair[1] = 0.f;
                      tCrD(Int<last>{}, mma_m_idx, mma_n_idx) = convert_output_pair(pair)[0];
                    }
                  });
            });
      };
      // Read the original C in MMA order before any stores from this fragment.
      if (get<0>(residue_mnk) > 0 && get<1>(residue_mnk) > 0) {
        if constexpr (HasSource) {
          if (params.beta != 0)
            prepare_mma_output(true_type{});
          else
            prepare_mma_output(false_type{});
        } else {
          prepare_mma_output(false_type{});
        }
      }

      auto tiled_r2g = make_tiled_copy_C(CopyAtomR2G{}, tiled_mma);
      auto tD = tiled_r2g.get_slice(thread_idx);
      auto transactions = [&](auto const& view) {
        return logical_divide(group_modes<1, rank_v<remove_cvref_t<decltype(view)>>>(view),
                              make_tile(Layout<Int<StoreElements>>{}, _));
      };
      auto registers = transactions(tD.retile_S(tCrD));
      auto destination = transactions(tD.partition_D(gD));
      auto coordinates = transactions(tD.partition_D(cD));
      for_each(make_seq<decltype(size<1>(registers))::value>{}, [&](auto rest) {
        for_each(make_seq<decltype(size<0, 1>(registers))::value>{}, [&](auto packet) {
          auto slot = make_coord(_, packet);
          auto coord = coordinates(slot, rest)(_0{});
          if (get<0>(coord) < valid_rows && get<1>(coord) < get<1>(residue_mnk)) {
            auto rD = registers(slot, rest);
            auto gD_packet = destination(slot, rest);
            HUTE_STATIC_ASSERT_V(max_common_vector(rD, gD_packet) >= Int<StoreElements>{});
            moe_detail::store_output_packets<StoreElements, CopyAtomR2G>(
                rD, gD_packet, int(get<1>(residue_mnk)) - int(get<1>(coord)));
          }
        });
      });
    };
    run_direct_output();
  }

 private:
  Params const& params_;
};

}  // namespace detail

}  // namespace hytlass::example::moe::collective

namespace hytlass::epilogue::collective {
namespace moe = hytlass::example::moe::collective;
namespace direct_store_detail = hytlass::example::moe::collective::detail;
namespace moe_detail = hytlass::example::moe::detail;
namespace moe_kernel = hytlass::example::moe::kernel;

template <class TileShape, class ElementC, class StrideC, class ElementD,
          class StrideD, class CopyAtomG2R, class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueDirectStore>,
    TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
    void, void, FusionOp>
    : direct_store_detail::DirectStoreEpilogue<
          moe::EpilogueDirectStore, TileShape, ElementC, StrideC, ElementD,
          StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp> {
  using Base = direct_store_detail::DirectStoreEpilogue<
      moe::EpilogueDirectStore, TileShape, ElementC, StrideC, ElementD, StrideD,
      CopyAtomG2R, CopyAtomR2G, FusionOp>;
  static constexpr bool kPreloadsOutput = true;
  using Base::Base;
};

template <class TileShape, class ElementC, class StrideC, class ElementD,
          class StrideD, class CopyAtomG2R, class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueDirectStorePreload>,
    TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
    void, void, FusionOp>
    : direct_store_detail::DirectStoreEpilogue<
          moe::EpilogueDirectStorePreload, TileShape, ElementC, StrideC,
          ElementD, StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp> {
  using Base = direct_store_detail::DirectStoreEpilogue<
      moe::EpilogueDirectStorePreload, TileShape, ElementC, StrideC, ElementD,
      StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp>;
  static constexpr bool kPreloadsOutput = true;
  static constexpr bool kWorkIsWarpIndependent = true;
  using Base::Base;
};

template <class TileShape, class ElementC, class StrideC, class ElementD,
          class StrideD, class CopyAtomG2R, class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueDirectStoreDeferred>,
    TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
    void, void, FusionOp>
    : direct_store_detail::DirectStoreEpilogue<
          moe::EpilogueDirectStoreDeferred, TileShape, ElementC, StrideC,
          ElementD, StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp> {
  using Base = direct_store_detail::DirectStoreEpilogue<
      moe::EpilogueDirectStoreDeferred, TileShape, ElementC, StrideC, ElementD,
      StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp>;
  static constexpr bool kPreloadsOutput = false;
  static constexpr bool kWorkIsWarpIndependent = true;
  using Base::Base;
};

// A thread's corresponding values in two adjacent N fragments form a
// contiguous BF16 pair. Keep one scale per distinct row and column.
template <class TileShape_, class ElementC_, class StrideC_, class ElementD_,
          class StrideD_, class CopyAtomG2R, class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueDirectStoreNPair>,
    TileShape_, ElementC_, StrideC_, ElementD_, StrideD_, CopyAtomG2R,
    CopyAtomR2G, void, void, FusionOp>
    : moe_detail::RowColumnEpilogue<FusionOp, StrideC_, StrideD_,
                                    CopyAtomG2R, CopyAtomR2G> {
  using TileShape = TileShape_;
  using ElementC = ElementC_;
  using StrideC = StrideC_;
  using ElementD = ElementD_;
  using StrideD = StrideD_;
  using FusionOperation = FusionOp;
  static_assert(CopyAtomR2G::NumValDst == 2, "N-pair D requires exactly two elements.");
  static_assert(moe_detail::is_output_packet<CopyAtomR2G, ElementD, 2>(),
                "MoE D requires a contiguous packet supported by this schedule.");
  static_assert(!FusionOp::IsSourceSupported ||
                    moe_detail::is_output_packet<CopyAtomG2R, ElementC, 2>(),
                "MoE C requires a contiguous packet supported by this schedule.");

  using Bindings = moe_detail::RowColumnFusionOutput<FusionOp, StrideC, StrideD>;
  using Arguments = typename Bindings::Arguments;
  using Params = typename Bindings::Params;
  struct SharedStorage {};
  using DispatchPolicy = moe::EpilogueDispatch<hytlass::arch::Gfx938,
                                               moe::EpilogueDirectStoreNPair>;
  static constexpr bool kRequiresProducerHandoff = false;
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      Bindings::template SupportsProblemShape<Problem>;
  static constexpr bool kPreloadsOutput = true;

  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                       Arguments const& args) {
    using hute::get;
    auto status =
        moe_detail::can_implement_output(problem, args.ptr_D, args.dD);
    if (status == hytlass::Status::kSuccess)
      status = moe_detail::can_implement_scales(problem, args.thread);
    if (status != hytlass::Status::kSuccess || !problem.total_valid_rows) {
      return status;
    }
    if ((problem.maximum_capacity() > 1 && get<0>(args.thread.dRow) == 0) ||
        get<0>(args.thread.dChannel) != 1 ||
        (problem.groups() > 1 && get<1>(args.thread.dChannel) < problem.n)) {
      return hytlass::Status::kErrorInvalidProblem;
    }
    if (!moe_detail::output_packet_aligned<CopyAtomR2G::NumValDst>(
            problem, args.ptr_D, args.dD) ||
        uintptr_t(args.thread.ptr_channel) % (2 * sizeof(float)) ||
        (problem.groups() > 1 && get<1>(args.thread.dChannel) % 2))
      return hytlass::Status::kErrorMisalignedOperand;
    if constexpr (FusionOp::IsSourceSupported)
      return Bindings::template can_implement_source<CopyAtomG2R>(problem, args);
    return hytlass::Status::kSuccess;
  }

 private:

  template <class TiledMma>
  static constexpr bool has_adjacent_columns() {
    using namespace hute;
    auto tile = take<0, 2>(TileShape{});
    auto rows = TiledMma{}.thrfrg_C(make_layout(tile, Stride<_1, _0>{}));
    auto cols = TiledMma{}.thrfrg_C(make_layout(tile, Stride<_0, _1>{}));
    auto threads = get<0>(cols);
    auto values = get<1, 0>(cols);
    auto m = get<1, 1, 0>(cols);
    auto n = get<1, 1, 1>(cols);
    if (size(n) % 2 != 0 || cosize(get<1, 1, 1>(rows)) != 1) return false;
    for (int i = 0; i < size(threads); ++i) {
      if (threads(i) % 2 != 0) return false;
    }
    for (int i = 0; i < size(m); ++i) {
      if (m(i) != 0) return false;
    }
    for (int i = 0; i < size(values); ++i) {
      if (values(i) != 0) return false;
    }
    for (int i = 0; i < size(n); i += 2) {
      auto first = n(i);
      auto second = n(i + 1);
      if (first % 2 != 0 || second != first + 1) {
        return false;
      }
    }
    return true;
  }

  template <class RowScale, class ColumnScale>
  struct Preloaded {
    Params const& params;
    RowScale row_scale;
    ColumnScale column_scale;

    template <class Problem, class BlockCoord, class Accumulator,
              class TiledMma, class Residue>
    HUTE_DEVICE void operator()(Problem, TileShape, BlockCoord block,
                                Accumulator const& accum, TiledMma tiled_mma,
                                Residue residue, int thread_idx,
                                SharedStorage&) const {
      using namespace hute;
      auto cD = make_identity_tensor(take<0, 2>(TileShape{}));
      auto tCcD = tiled_mma.get_thread_slice(thread_idx).partition_C(cD);
      constexpr int BM = size<0>(TileShape{});
      constexpr int BN = size<1>(TileShape{});
      int64_t const ldd = get<0>(params.dD);
      int64_t const tile_m = int64_t(get<0>(block)) * BM;
      int64_t const tile_n = int64_t(get<1>(block)) * BN;
      auto d = params.ptr_D + tile_m * ldd + tile_n;
      for_each(make_seq<decltype(size<1>(accum))::value>{}, [&](auto m) {
        for_each(make_seq<decltype(size<0>(accum))::value>{}, [&](auto v) {
          int const row = get<0>(tCcD(v, m, _0{}));
          if (row >= get<0>(residue)) return;
          auto d_row = d + row * ldd;
          for_each(
              make_seq<decltype(size<2>(accum))::value / 2>{}, [&](auto pair) {
                auto even = pair * _2{};
                auto odd = even + _1{};
                int const col = get<1>(tCcD(_0{}, _0{}, even));
                if (col >= get<1>(residue)) return;
                moe_detail::write_scaled_output<2, FusionOp, Bindings,
                                                CopyAtomG2R, CopyAtomR2G>(
                    params, tile_m + row, tile_n + col, 2, true_type{},
                    [&](auto) {
                      float const scale = row_scale(v, m);
                      return hytlass::make_Array(
                          Bindings::scale(params, accum(v, m, even), scale,
                                          column_scale(_0{}, pair)),
                          Bindings::scale(params, accum(v, m, odd), scale,
                                          column_scale(_1{}, pair)));
                    },
                    [&] { return make_tensor(make_gmem_ptr(d_row + col), Layout<_2>{}); });
              });
        });
      });
    }
  };

 public:
  template <class Problem, class BlockCoord, class TiledMma, class Residue>
  HUTE_DEVICE static auto preload(Params const& params, Problem, TileShape,
                                  BlockCoord block, TiledMma tiled_mma,
                                  Residue residue, int thread_idx) {
    using namespace hute;
    static_assert(has_adjacent_columns<TiledMma>(),
                  "An output pair requires same-row, adjacent MMA columns.");
    auto cD = make_identity_tensor(take<0, 2>(TileShape{}));
    auto tCcD = tiled_mma.get_thread_slice(thread_idx).partition_C(cD);
    constexpr int BM = size<0>(TileShape{});
    constexpr int BN = size<1>(TileShape{});
    constexpr int M = decltype(size<1>(tCcD))::value;
    constexpr int V = decltype(size<0>(tCcD))::value;
    constexpr int NPairs = decltype(size<2>(tCcD))::value / 2;
    auto row_scale = make_tensor<float>(Shape<Int<V>, Int<M>>{});
    auto column_scale = make_tensor<float>(Shape<_2, Int<NPairs>>{});
    auto rows = params.ptr_row + get<0>(block) * BM * get<0>(params.dRow);
    auto columns = params.ptr_channel + get<1>(block) * BN;
    for_each(make_seq<M>{}, [&](auto m) {
      for_each(make_seq<V>{}, [&](auto v) {
        int const row = get<0>(tCcD(v, m, _0{}));
        row_scale(v, m) = 0.f;
        if (row < get<0>(residue)) {
          auto gRow = make_tensor(
              make_gmem_ptr(rows + row * get<0>(params.dRow)), Layout<_1>{});
          auto rRow =
              make_tensor(make_rmem_ptr(&row_scale(v, m)), Layout<_1>{});
          copy(Copy_Atom<UniversalCopy<float>, float>{}, gRow, rRow);
        }
      });
    });
    for_each(make_seq<NPairs>{}, [&](auto pair) {
      int const col = get<1>(tCcD(_0{}, _0{}, pair * _2{}));
      auto rColumn = column_scale(_, pair);
      clear(rColumn);
      if (col < get<1>(residue)) {
        auto gColumn = make_tensor(make_gmem_ptr(columns + col), Layout<_2>{});
        copy(Copy_Atom<UniversalCopy<uint64_t>, float>{}, gColumn, rColumn);
      }
    });
    return Preloaded<decltype(row_scale), decltype(column_scale)>{
        params, row_scale, column_scale};
  }
};

// Adjacent MMA N partitions form a lane's N8 as interleaved columns or N4 halves.
namespace lane_n8_detail {

template <class Schedule, class TileShape_, class ElementC_, class StrideC_,
          class ElementD_, class StrideD_, class CopyAtomG2R_,
          class CopyAtomR2G_, class FusionOp>
struct LaneN8Epilogue
    : moe_detail::RowColumnEpilogue<FusionOp, StrideC_, StrideD_,
                                    CopyAtomG2R_, CopyAtomR2G_> {
  using TileShape = TileShape_;
  using ElementC = ElementC_;
  using ElementD = ElementD_;
  using StrideC = StrideC_;
  using StrideD = StrideD_;
  using FusionOperation = FusionOp;
  using DispatchPolicy = moe::EpilogueDispatch<hytlass::arch::Gfx938, Schedule>;
  static constexpr bool kRequiresProducerHandoff = false;
  static constexpr bool kPreloadsOutput =
      hute::is_same_v<Schedule, moe::EpilogueDirectStoreLaneN8>;

  template <class Problem>
  static constexpr bool SupportsProblemShape =
      moe_detail::is_masked_problem_v<Problem> || moe_detail::is_contiguous_problem_v<Problem>;

 private:
  using CopyAtomG2R = CopyAtomG2R_;
  using CopyAtomR2G = CopyAtomR2G_;
  using OutputParams = moe_detail::RowColumnFusionOutput<FusionOp, StrideC, StrideD>;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static_assert(moe_detail::is_output_packet<CopyAtomR2G, ElementD, 8>(),
                "MoE D requires a contiguous packet supported by this schedule.");
  static_assert(!FusionOp::IsSourceSupported ||
                    moe_detail::is_output_packet<CopyAtomG2R, ElementC, 8>(),
                "MoE C requires a contiguous packet supported by this schedule.");
  static_assert(FusionOp::ThreadOp::kSupportedTypes);
  static_assert(BN % 8 == 0, "Lane-N8 requires whole N8 groups in the tile.");

 public:
  template <class TiledMma>
  static constexpr bool has_compatible_mma() {
    return moe_detail::row_scale_reusable<TiledMma, BM, BN>() &&
           moe_detail::channel_scale_reusable<TiledMma, BM, BN>() &&
           moe_detail::lane_n8_column_step<TiledMma, BM, BN>() != 0;
  }
  struct alignas(16) SharedStorage {
    float scales[BM + BN];
  };
  using Arguments = typename OutputParams::Arguments;
  using Params = typename OutputParams::Params;
  HUTE_HOST_DEVICE explicit LaneN8Epilogue(Params const& params)
      : params_(params) {}

  template <class TiledMma>
  struct PreloadedExecution {
    using ScaleTile = moe_detail::LdsScaleTile<BM, BN, TiledMma>;
    // Borrows the caller's bound Params; owns only the scale registers.
    Params const& params_;
    typename ScaleTile::Fragment tSrScale_;

    template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
              class ResidueMNK>
    HUTE_DEVICE PreloadedExecution(Params const& params, ProblemShapeMNKL,
                                   BlockShapeMNK, BlockCoordMNKL blk_coord_mnkl,
                                   TiledMma, ResidueMNK residue_mnk,
                                   int thread_idx)
        : params_(params) {
      static_assert(has_compatible_mma<TiledMma>(),
                    "Lane-N8 requires paired MMA columns in one aligned output row.");
      ScaleTile::load(params, blk_coord_mnkl, residue_mnk, thread_idx, tSrScale_);
    }

    template <class ProblemShapeMNKL,
              class BlockShapeMNK, class BlockCoordMNKL,
              class AccumulatorTensor, class TiledMmaType, class ResidueMNK>
    HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                                BlockShapeMNK blk_shape_MNK,
                                BlockCoordMNKL blk_coord_mnkl,
                                AccumulatorTensor const& accumulators,
                                TiledMmaType tiled_mma, ResidueMNK residue_mnk,
                                int thread_idx,
                                SharedStorage& shared_storage) const {
      static_assert(
          hute::is_same_v<hute::remove_cvref_t<TiledMmaType>, TiledMma>,
          "Preloaded output must use the same TiledMma type.");
      LaneN8Epilogue{params_}.run(
          problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators,
          tiled_mma, residue_mnk, thread_idx, shared_storage, tSrScale_);
    }
  };

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class TiledMma, class ResidueMNK>
  HUTE_DEVICE static auto preload(Params const& params,
                                  ProblemShapeMNKL problem_shape_mnkl,
                                  BlockShapeMNK blk_shape_MNK,
                                  BlockCoordMNKL blk_coord_mnkl,
                                  TiledMma tiled_mma, ResidueMNK residue_mnk,
                                  int thread_idx) {
    return PreloadedExecution<TiledMma>{
        params,    problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
        tiled_mma, residue_mnk,        thread_idx};
  }

  template <class ProblemShapeMNKL,
            class BlockShapeMNK, class BlockCoordMNKL, class AccumulatorTensor,
            class TiledMma, class ResidueMNK>
  HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                              BlockShapeMNK blk_shape_MNK,
                              BlockCoordMNKL blk_coord_mnkl,
                              AccumulatorTensor const& accumulators,
                              TiledMma tiled_mma, ResidueMNK residue_mnk,
                              int thread_idx,
                              SharedStorage& shared_storage) const {
    auto execution =
        preload(params_, problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
                tiled_mma, residue_mnk, thread_idx);
    execution(
        problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators,
        tiled_mma, residue_mnk, thread_idx, shared_storage);
  }

  // Scales arrive in registers; the Mainloop has retired every A reader.
  template <class ProblemShapeMNKL,
            class BlockShapeMNK, class BlockCoordMNKL, class AccumulatorTensor,
            class TiledMma, class ResidueMNK, class Scales>
  HUTE_DEVICE void run(ProblemShapeMNKL problem_shape_mnkl, BlockShapeMNK,
                       BlockCoordMNKL blk_coord_mnkl,
                       AccumulatorTensor const& accumulators,
                       TiledMma tiled_mma, ResidueMNK residue_mnk,
                       int thread_idx, SharedStorage& shared_storage,
                       Scales const& tSrScale) const {
    using namespace hute;
    auto sScale = moe_detail::LdsScaleTile<BM, BN, TiledMma>::stage(
        shared_storage.scales, tSrScale, thread_idx);

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto tCcC =
        thr_mma.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
    static_assert(has_compatible_mma<TiledMma>(),
                  "Lane-N8 requires paired MMA columns in one aligned output row.");
    constexpr bool ContiguousN4 = moe_detail::lane_n8_column_step<TiledMma, BM, BN>() == 1;
    store_lane_n8<ContiguousN4>(accumulators, tCcC, sScale, blk_coord_mnkl, residue_mnk);
  }

 private:
  template <bool ContiguousN4, class AccumulatorTensor, class Coordinates, class ScaleTensor,
            class BlockCoord, class Residue>
  HUTE_DEVICE void store_lane_n8(AccumulatorTensor const& acc,
                                 Coordinates const& coords,
                                 ScaleTensor const& scales, BlockCoord block,
                                 Residue residue) const {
    using namespace hute;
    int64_t const tile_m = int64_t(get<0>(block)) * BM;
    int64_t const tile_n = int64_t(get<1>(block)) * BN;
    for_each(make_seq<decltype(size<2>(acc))::value / 2>{}, [&](auto pair) {
      using EvenN = Int<2 * decltype(pair)::value>;
      using OddN = Int<EvenN::value + 1>;
      int const col = get<1>(coords(_0{}, _0{}, EvenN{}));
      if (col >= get<1>(residue)) return;
      auto channels = make_tensor<float>(Layout<_8>{});
      auto sChannels = make_tensor(scales.data() + BM + col, Layout<_8>{});
      copy(Copy_Atom<UniversalCopy<uint128_t>, float>{},
           logical_divide(sChannels, Layout<_4>{}),
           logical_divide(channels, Layout<_4>{}));
      for_each(make_seq<decltype(size<1>(acc))::value>{}, [&](auto mma_row) {
        int const row = get<0>(coords(_0{}, mma_row, EvenN{}));
        if (row >= get<0>(residue)) return;
        auto row_scale = make_tensor<float>(Layout<_1>{});
        copy(Copy_Atom<UniversalCopy<float>, float>{},
             make_tensor(scales.data() + row, Layout<_1>{}), row_scale);
        auto output = make_tensor<ElementD>(Layout<_8>{});
        auto source = [&] {
          if constexpr (FusionOp::IsSourceSupported)
            return OutputParams::template load_source<CopyAtomG2R, 8>(
                params_, tile_m + row, tile_n + col, int(get<1>(residue)) - col);
          else
            return make_tuple();
        }();
        for_each(make_seq<4>{}, [&](auto mma_value) {
          using Even = Int<2 * decltype(mma_value)::value>;
          using Odd = Int<Even::value + 1>;
          constexpr int Pair = decltype(mma_value)::value;
          using FirstValue = Int<ContiguousN4 ? 2 * (Pair % 2) : Pair>;
          using SecondValue = Int<FirstValue::value + (ContiguousN4 ? 1 : 0)>;
          using FirstN = Int<EvenN::value + (ContiguousN4 ? Pair / 2 : 0)>;
          using SecondN = Int<FirstN::value + (ContiguousN4 ? 0 : 1)>;
          hytlass::Array<float, 2> values;
          values[0] = OutputParams::scale(
              params_, static_cast<float>(acc(FirstValue{}, mma_row, FirstN{})),
              row_scale(_0{}), channels(Even{}));
          values[1] = OutputParams::scale(
              params_, static_cast<float>(acc(SecondValue{}, mma_row, SecondN{})),
              row_scale(_0{}), channels(Odd{}));
          moe_detail::write_scaled_pair<FusionOp, OutputParams>(
              params_, values, source, Even{}, Odd{}, output);
        });
        auto destination = make_tensor(
            make_gmem_ptr(params_.ptr_D + (tile_m + row) * get<0>(params_.dD) +
                          tile_n + col),
            Layout<_8>{});
        moe_detail::store_output_packets<8, CopyAtomR2G>(
            output, destination, int(get<1>(residue)) - col);
      });
    });
  }

  Params const& params_;
};
}  // namespace lane_n8_detail

template <class TileShape, class ElementC, class StrideC, class ElementD,
          class StrideD, class CopyAtomG2R, class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueDirectStoreLaneN8>,
    TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
    void, void, FusionOp>
    : lane_n8_detail::LaneN8Epilogue<moe::EpilogueDirectStoreLaneN8, TileShape, ElementC,
                                   StrideC, ElementD, StrideD, CopyAtomG2R,
                                   CopyAtomR2G, FusionOp> {
  using Base = lane_n8_detail::LaneN8Epilogue<
      moe::EpilogueDirectStoreLaneN8, TileShape, ElementC, StrideC, ElementD,
      StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp>;
  using Base::Base;
};

template <class TileShape, class ElementC, class StrideC, class ElementD,
          class StrideD, class CopyAtomG2R, class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueDirectStoreLaneN8Deferred>,
    TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
    void, void, FusionOp>
    : lane_n8_detail::LaneN8Epilogue<moe::EpilogueDirectStoreLaneN8Deferred, TileShape, ElementC,
                                   StrideC, ElementD, StrideD, CopyAtomG2R,
                                   CopyAtomR2G, FusionOp> {
  using Base = lane_n8_detail::LaneN8Epilogue<
      moe::EpilogueDirectStoreLaneN8Deferred, TileShape, ElementC, StrideC, ElementD,
      StrideD, CopyAtomG2R, CopyAtomR2G, FusionOp>;
  using Base::Base;
};

// gfx936 Register K64 uses global copies and four-element compute fragments.
template <class TileShape_, class ElementC_, class StrideC_, class StrideD_, class CopyAtomG2R,
          class CopyAtomR2G, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx936,
                          moe::EpilogueDirectStorePreload>,
    TileShape_, ElementC_, StrideC_, hute::bfloat16_t, StrideD_,
    CopyAtomG2R, CopyAtomR2G, void, void, FusionOp>
    : moe_detail::RowColumnEpilogue<FusionOp, StrideC_, StrideD_,
                                    CopyAtomG2R, CopyAtomR2G> {
  using DispatchPolicy = moe::EpilogueDispatch<hytlass::arch::Gfx936,
                                               moe::EpilogueDirectStorePreload>;
  using TileShape = TileShape_;
  using ElementD = hute::bfloat16_t;
  using ElementC = ElementC_;
  using StrideD = StrideD_;
  using StrideC = StrideC_;
  using FusionOperation = FusionOp;
  static_assert(hute::is_same_v<ElementC, hute::bfloat16_t> ||
                    (hute::is_void_v<ElementC> && !FusionOp::IsSourceSupported),
                "gfx936 Register K64 requires BF16 C or a disabled C operand.");
  static_assert(moe_detail::is_output_packet<CopyAtomR2G, ElementD, 4>(),
                "MoE D requires a contiguous packet supported by this schedule.");
  static_assert(!FusionOp::IsSourceSupported ||
                    moe_detail::is_output_packet<CopyAtomG2R, ElementC, 4>(),
                "MoE C requires a contiguous packet supported by this schedule.");
  static constexpr bool kPreloadsOutput = true;
  static constexpr bool kRequiresProducerHandoff = false;
  static constexpr bool kWorkIsWarpIndependent = true;

 private:
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int ComputeElements = 4;
  static constexpr int StoreElements = CopyAtomR2G::NumValDst;
  using Bindings = moe_detail::RowColumnFusionOutput<FusionOp, StrideC, StrideD>;

 public:
  using Arguments = typename Bindings::Arguments;
  using Params = typename Bindings::Params;
  struct SharedStorage {};

  template <class Problem>
  static constexpr bool SupportsProblemShape =
      Bindings::template SupportsProblemShape<Problem>;

  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                       Arguments const& args) {
    using hute::get;
    auto status =
        moe_detail::can_implement_output(problem, args.ptr_D, args.dD);
    if (status != hytlass::Status::kSuccess) return status;
    status = moe_detail::can_implement_scales(problem, args.thread);
    if (status != hytlass::Status::kSuccess || !problem.total_valid_rows)
      return status;
    if (get<0>(args.thread.dChannel) != 1)
      return hytlass::Status::kErrorInvalidProblem;
    if (!moe_detail::output_packet_aligned<StoreElements>(problem, args.ptr_D, args.dD))
      return hytlass::Status::kErrorMisalignedOperand;
    if constexpr (FusionOp::IsSourceSupported)
      return Bindings::template can_implement_source<CopyAtomG2R>(problem, args);
    return hytlass::Status::kSuccess;
  }

  HUTE_HOST_DEVICE explicit CollectiveEpilogue(Params const& params)
      : params_(params) {}

 private:
  template <class TiledMma>
  struct PreloadedExecution {
    using Accumulator = decltype(hute::partition_fragment_C(
        TiledMma{}, hute::take<0, 2>(TileShape{})));
    static constexpr int MmaRows =
        decltype(hute::size<1>(Accumulator{}))::value;
    static constexpr int MmaCols =
        decltype(hute::size<2>(Accumulator{}))::value;
    static_assert(hute::is_same_v<typename TiledMma::ValTypeC, int32_t>);
    static_assert(
        moe_detail::row_scale_reusable<TiledMma, BM, BN>() &&
            moe_detail::channel_scale_reusable<TiledMma, BM, BN>() &&
            moe_detail::transaction_columns_aligned<TiledMma, BM, BN>() &&
            moe_detail::n_contiguous_values<TiledMma, BM, BN>() ==
                ComputeElements,
        "gfx936 RegisterK64 needs one contiguous, aligned N4 per MMA lane.");

    Params const& params;
    decltype(hute::make_tensor<float>(
        hute::Layout<hute::Int<MmaRows>>{})) row_scale;
    decltype(hute::make_tensor<float>(
        hute::Layout<hute::Shape<hute::Int<ComputeElements>,
                                 hute::Int<MmaCols>>>{})) channel_scale;

    template <class BlockCoord, class Residue>
    HUTE_DEVICE PreloadedExecution(Params const& bound, BlockCoord block,
                                   TiledMma tiled_mma, Residue residue,
                                   int thread_idx)
        : params(bound) {
      using namespace hute;
      if (get<0>(residue) <= 0 || get<1>(residue) <= 0) return;
      auto coords = make_identity_tensor(take<0, 2>(TileShape{}));
      auto thread_coords =
          tiled_mma.get_thread_slice(thread_idx).partition_C(coords);
      int64_t const row_stride = get<0>(params.dRow);
      int64_t const row_origin = int64_t(get<0>(block)) * BM;
      int64_t const col_origin = int64_t(get<1>(block)) * BN;
      auto channel = params.ptr_channel + col_origin;
      for_each(make_seq<MmaRows>{}, [&](auto m) {
        auto row = get<0>(thread_coords(_0{}, m, _0{}));
        if (row < get<0>(residue))
          row_scale(m) =
              moe_detail::load_global_scale(params.ptr_row + (row_origin + row) * row_stride);
      });
      bool const aligned_channel = uintptr_t(channel) % 16 == 0;
      for_each(make_seq<MmaCols>{}, [&](auto n) {
        auto col = get<1>(thread_coords(_0{}, _0{}, n));
        if (col >= get<1>(residue)) return;
        if (aligned_channel &&
            (StoreElements == ComputeElements || col + ComputeElements <= get<1>(residue))) {
          moe_detail::load_global_channel_packet(channel + col, channel_scale(_, n));
        } else {
          for_each(make_seq<ComputeElements>{}, [&](auto v) {
            if constexpr (StoreElements == ComputeElements) {
              channel_scale(v, n) = moe_detail::load_global_scale(channel + col + int(v));
            } else {
              channel_scale(v, n) = 0.f;
              if (col + int(v) < get<1>(residue))
                channel_scale(v, n) = moe_detail::load_global_scale(channel + col + int(v));
            }
          });
        }
      });
    }

    template <class ProblemShape, class BlockCoord, class AccumulatorTensor,
              class Residue>
    HUTE_DEVICE void operator()(ProblemShape problem, TileShape,
                                BlockCoord block,
                                AccumulatorTensor const& accum,
                                TiledMma tiled_mma, Residue residue,
                                int thread_idx, SharedStorage&) const {
      using namespace hute;
      HUTE_STATIC_ASSERT_V(shape(accum) == shape(Accumulator{}));
      if (get<0>(residue) <= 0 || get<1>(residue) <= 0) return;
      auto output =
          make_tensor(make_gmem_ptr(params.ptr_D), take<0, 2>(problem),
                      make_stride(get<0>(params.dD), _1{}));
      auto tile = local_tile(output, take<0, 2>(TileShape{}),
                             make_coord(get<0>(block), get<1>(block)));
      auto coords = make_identity_tensor(shape(tile));
      auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
      auto thread_coords = thread_mma.partition_C(coords);
      auto thread_output = thread_mma.partition_C(tile);
      for_each(make_seq<MmaRows>{}, [&](auto m) {
        if (get<0>(thread_coords(_0{}, m, _0{})) >= get<0>(residue)) return;
        for_each(make_seq<MmaCols>{}, [&](auto n) {
          auto origin = thread_coords(_0{}, m, n);
          int const cols_left = int(get<1>(residue)) - int(get<1>(origin));
          if (cols_left <= 0) return;
          moe_detail::write_scaled_output<ComputeElements, FusionOp, Bindings,
                                          CopyAtomG2R, CopyAtomR2G>(
              params, int64_t(get<0>(block)) * BM + get<0>(origin),
              int64_t(get<1>(block)) * BN + get<1>(origin), cols_left, true_type{},
              [&](auto pair) {
                auto const v0 = _2{} * pair;
                auto const v1 = v0 + _1{};
                return hytlass::make_Array(
                    Bindings::scale(params, float(accum(v0, m, n)),
                                    row_scale(m), channel_scale(v0, n)),
                    Bindings::scale(params, float(accum(v1, m, n)),
                                    row_scale(m), channel_scale(v1, n)));
              },
              [&] { return thread_output(_, m, n); });
        });
      });
    }
  };

  Params const& params_;

 public:
  template <class ProblemShape, class BlockCoord, class TiledMma, class Residue>
  HUTE_DEVICE static auto preload(Params const& bound, ProblemShape, TileShape,
                                  BlockCoord block, TiledMma tiled_mma,
                                  Residue residue, int thread_idx) {
    return PreloadedExecution<TiledMma>{bound, block, tiled_mma, residue,
                                        thread_idx};
  }

  template <class ProblemShape, class BlockCoord, class Accumulator,
            class TiledMma, class Residue>
  HUTE_DEVICE void operator()(ProblemShape problem, TileShape tile,
                              BlockCoord block, Accumulator const& accum,
                              TiledMma tiled_mma, Residue residue,
                              int thread_idx, SharedStorage& shared) const {
    auto execution =
        preload(params_, problem, tile, block, tiled_mma, residue, thread_idx);
    execution(problem, tile, block, accum, tiled_mma, residue, thread_idx,
              shared);
  }
};

}  // namespace hytlass::epilogue::collective
