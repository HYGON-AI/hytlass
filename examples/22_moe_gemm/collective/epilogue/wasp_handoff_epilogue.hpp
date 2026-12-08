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

#include "../dispatch_policy.hpp"
#include "../fusion_operation.hpp"
#include "detail.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/arch/util.hpp"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hytlass/epilogue/collective/collective_epilogue.hpp"

namespace hytlass::epilogue::collective {
namespace moe = hytlass::example::moe::collective;
namespace moe_detail = hytlass::example::moe::detail;
namespace moe_kernel = hytlass::example::moe::kernel;

template <class TileShape_, class ElementC_, class StrideC_, class ElementD_,
          class StrideD_, class CopyAtomG2R, class CopyAtomR2G_, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938,
                          moe::EpilogueWaspHandoffVector8>,
    TileShape_, ElementC_, StrideC_, ElementD_, StrideD_, CopyAtomG2R,
    CopyAtomR2G_, void, void, FusionOp>
    : moe_detail::RowColumnEpilogue<FusionOp, StrideC_, StrideD_,
                                    CopyAtomG2R, CopyAtomR2G_> {
  using TileShape = TileShape_;
  using ElementC = ElementC_;
  using ElementD = ElementD_;
  using StrideC = StrideC_;
  using StrideD = StrideD_;
  using FusionOperation = FusionOp;
  using DispatchPolicy = moe::EpilogueDispatch<hytlass::arch::Gfx938,
                                               moe::EpilogueWaspHandoffVector8>;
  static constexpr bool kPreloadsOutput = false;
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_masked_problem_v<Problem> ||
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem>;
  static constexpr bool kRequiresProducerHandoff = true;

 private:
  using CopyAtomR2G = CopyAtomR2G_;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static_assert(moe_detail::is_output_packet<CopyAtomR2G, ElementD, 8>(),
                "MoE D requires a contiguous packet supported by this schedule.");
  static_assert(!FusionOp::IsSourceSupported ||
                    moe_detail::is_output_packet<CopyAtomG2R, ElementC, 8>(),
                "MoE C requires a contiguous packet supported by this schedule.");
  static_assert(BN % 8 == 0, "WASP output tiles contain whole N8 groups.");
  static_assert(FusionOp::ThreadOp::kSupportedTypes);
  using OutputParameters =
      moe_detail::RowColumnFusionOutput<FusionOp, StrideC, StrideD>;

 public:
  // Scale storage comes from a retired A stage.
  struct SharedStorage {};
  using Arguments = typename OutputParameters::Arguments;
  using Params = typename OutputParameters::Params;
  struct OutputHandoff {
    float* row;
    float* column;
  };
  template <class RetiredStorage>
  HUTE_DEVICE static OutputHandoff bind_shared_output(
      RetiredStorage const& retired_storage) {
    using namespace hute;
    static_assert(
        decltype(size(RetiredStorage{}))::value >= (BM + BN) * sizeof(float),
        "Retired storage must hold the row and column scales.");
    float* rows =
        reinterpret_cast<float*>(raw_pointer_cast(retired_storage.data()));
    return {rows, rows + BM};
  }
  template <class WorkTile, int ProducerCount>
  HUTE_DEVICE static void publish_output_inputs(Params const& p,
                                                WorkTile const& work,
                                                OutputHandoff& handoff,
                                                int producer_thread_idx,
                                                hute::Int<ProducerCount>) {
    using namespace hute;
    Copy_Atom<UniversalCopy<float>, float> atom;
    constexpr int Producers = ProducerCount;
    for_each(make_seq<(BM + BN + Producers - 1) / Producers>{}, [&](auto j) {
      int const i = producer_thread_idx + int(j) * Producers;
      if (i >= BM + BN) return;
      auto value = make_tensor<float>(Layout<_1>{});
      clear(value);
      if (i < BM) {
        if (i < work.valid_rows)
          copy(atom,
               make_tensor(
                   make_gmem_ptr(p.ptr_row + (int64_t(work.tile_m) * BM + i) *
                                                 get<0>(p.dRow)),
                   Layout<_1>{}),
               value);
      } else if (i - BM < work.valid_cols) {
        copy(atom,
             make_tensor(make_gmem_ptr(p.ptr_channel +
                                       (int64_t(work.tile_n) * BN + i - BM) *
                                           get<0>(p.dChannel)),
                         Layout<_1>{}),
             value);
      }
      auto dst = make_tensor(make_smem_ptr(handoff.row + i), Layout<_1>{});
      copy(atom, value, dst);
    });
    wait_lgkmcnt<0>();
    // Arrivals 2n+2 and 2n+3: publish, then release after scale readers.
    s_barrier();
    s_barrier();
  }
  template <class TiledMma>
  static constexpr bool m16_prefix_panels() {
    using namespace hute;
    constexpr auto rows = moe_detail::mma_output_fragment_axis<0, TiledMma, BM, BN>();
    constexpr auto threads = moe_detail::project_output_axis<0, BM, BN>(
        get<0>(moe_detail::mma_output_coordinates<TiledMma, BM, BN>()));
    constexpr int RowSpan = cosize(threads) + cosize(rows(_, _0{}, _)) - 1;
    if constexpr (RowSpan > 16) return false;
    else {
      for (int m = 0; m < size<1>(rows); ++m) {
        int const first = rows(0, m, 0);
        if (first / 16 != m || first % 16 + RowSpan > 16) return false;
      }
      return true;
    }
  }
  template <class TiledMma>
  static constexpr bool contiguous_n8_pairs() {
    return moe_detail::lane_n8_column_step<TiledMma, BM, BN>() == 2;
  }
  template <class TiledMma>
  struct ExecutionTraits {
    using Fragment = decltype(hute::partition_fragment_C(
        TiledMma{}, hute::Shape<hute::Int<BM>, hute::Int<BN>>{}));
    static constexpr int M = hute::size<1>(Fragment{});
    static constexpr int N = hute::size<2>(Fragment{});
    static constexpr int V = hute::size<0>(Fragment{});
    static_assert(V == 4 && N % 2 == 0 && contiguous_n8_pairs<TiledMma>() &&
                      moe_detail::row_scale_reusable<TiledMma, BM, BN>() &&
                      moe_detail::channel_scale_reusable<TiledMma, BM, BN>(),
                  "WASP caches require the original reusable row/column "
                  "partition and N8 pairs.");
  };
  template <class TiledMma>
  struct ConsumerOutputParams {
    Params const& params;
    hute::array<float, ExecutionTraits<TiledMma>::M> row;
    hute::array<float,
                ExecutionTraits<TiledMma>::V * ExecutionTraits<TiledMma>::N>
        column;
  };
  template <class TiledMma>
  HUTE_DEVICE static auto bind_consumer_output(Params const& p,
                                               OutputHandoff const& handoff,
                                               int consumer_thread_idx) {
    using namespace hute;
    using Traits = ExecutionTraits<TiledMma>;
    ConsumerOutputParams<TiledMma> output{p, {}, {}};
    auto coords =
        TiledMma{}
            .get_thread_slice(consumer_thread_idx)
            .partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
    HUTE_STATIC_ASSERT_V(size<0>(coords) == Int<Traits::V>{});
    HUTE_STATIC_ASSERT_V(size<1>(coords) == Int<Traits::M>{});
    HUTE_STATIC_ASSERT_V(size<2>(coords) == Int<Traits::N>{});
    Copy_Atom<UniversalCopy<float>, float> atom;
    for_each(make_seq<Traits::M>{}, [&](auto m) {
      copy(atom,
           make_tensor(
               make_smem_ptr(handoff.row + get<0>(coords(_0{}, m, _0{}))),
               Layout<_1>{}),
           make_tensor(make_rmem_ptr(&output.row[m]), Layout<_1>{}));
    });
    for_each(make_seq<Traits::V * Traits::N>{}, [&](auto i) {
      copy(atom,
           make_tensor(
               make_smem_ptr(handoff.column +
                             get<1>(coords(Int<int(i) % Traits::V>{}, _0{},
                                           Int<int(i) / Traits::V>{}))),
               Layout<_1>{}),
           make_tensor(make_rmem_ptr(&output.column[i]), Layout<_1>{}));
    });
    wait_lgkmcnt<0>();
    s_barrier();
    return output;
  }
  template <class TiledMma>
  HUTE_DEVICE explicit CollectiveEpilogue(
      ConsumerOutputParams<TiledMma> const& p)
      : params_(p.params), row_(p.row.data()), column_(p.column.data()) {}

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class AccumulatorTensor, class TiledMma, class ResidueMNK>
  HUTE_DEVICE void operator()(ProblemShapeMNKL, BlockShapeMNK,
                              BlockCoordMNKL block,
                              AccumulatorTensor const& accum, TiledMma mma,
                              ResidueMNK residue, int consumer_thread_idx,
                              SharedStorage&) const {
    using namespace hute;
    using Traits = ExecutionTraits<TiledMma>;
    constexpr bool SignedInt8 =
        is_same_v<typename AccumulatorTensor::value_type, int32_t>;
    auto coords =
        mma.get_thread_slice(consumer_thread_idx)
            .partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
    int64_t const tile_m = int64_t(get<0>(block)) * BM;
    int64_t const tile_n = int64_t(get<1>(block)) * BN;
    for_each(make_seq<Traits::M>{}, [&](auto m) {
      if constexpr (SignedInt8) {
        // This M16 group has no required outputs. A partially valid group
        // still uses the same vector store and visited-tile contract.
        if constexpr (m16_prefix_panels<TiledMma>()) {
          if (16 * int(m) >= get<0>(residue)) return;
        } else {
          if (get<0>(coords(_0{}, m, _0{})) >= get<0>(residue)) return;
        }
      }
      float const row = [&] {
        if constexpr (FusionOp::HasAlpha && !FusionOp::HasBeta) return row_[m] * params_.alpha;
        else return row_[m];
      }();
      for_each(make_seq<Traits::N / 2>{}, [&](auto band) {
        constexpr int n = 2 * int(band);
        auto origin = coords(_0{}, m, Int<n>{});
        bool const valid_m = get<0>(origin) < get<0>(residue);
        int64_t const out_row = tile_m + get<0>(origin);
        int64_t const out_col = tile_n + get<1>(origin);
        int const cols_left = int(get<1>(residue)) - int(get<1>(origin));
        // Column order of the lane's N8 group: value v, then plane.
        moe_detail::write_scaled_output<8, FusionOp, OutputParameters,
                                        CopyAtomG2R, CopyAtomR2G>(
            params_, out_row, out_col, cols_left, valid_m,
            [&](auto v) {
              float const acc0 = float(accum(v, m, Int<n>{}));
              float const acc1 = float(accum(v, m, Int<n + 1>{}));
              float const col0 = column_[v + n * Traits::V];
              float const col1 = column_[v + (n + 1) * Traits::V];
              if constexpr (FusionOp::HasAlpha && !FusionOp::HasBeta) {
                if constexpr (SignedInt8) {
                  auto const scaled = FusionOp::ThreadOp::scale_with_row_factor(
                      v2f{acc0, acc1}, v2f{row, row}, v2f{col0, col1});
                  return hytlass::make_Array(scaled[0], scaled[1]);
                } else {
                  return hytlass::make_Array(
                      FusionOp::ThreadOp::scale_with_row_factor(acc0, row, col0),
                      FusionOp::ThreadOp::scale_with_row_factor(acc1, row, col1));
                }
              } else {
                return hytlass::make_Array(OutputParameters::scale(params_, acc0, row, col0),
                                           OutputParameters::scale(params_, acc1, row, col1));
              }
            },
            [&] {
              return make_tensor(
                  make_gmem_ptr(params_.ptr_D + out_row * get<0>(params_.dD) + out_col),
                  Layout<_8>{});
            });
      });
    });
  }

 private:
  Params const& params_;
  float const* row_;
  float const* column_;
};

}  // namespace hytlass::epilogue::collective
