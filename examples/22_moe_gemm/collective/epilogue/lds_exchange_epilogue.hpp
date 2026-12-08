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
#include <limits>

#include "../../moe_problem_shape.hpp"
#include "../dispatch_policy.hpp"
#include "../fusion_operation.hpp"
#include "detail.hpp"
#include "hute/tensor.hpp"
#include "hytlass/detail/layout.hpp"
#include "hytlass/epilogue/collective/collective_epilogue.hpp"
#include "hytlass/epilogue/collective/default_vectorized_epilogue.hpp"
#include "hytlass/epilogue/dispatch_policy.hpp"
#include "hytlass/gemm/gemm.h"
#include "hytlass/hip_host_adapter.hpp"
#include "hytlass/numeric_conversion.h"

namespace hytlass::example::moe::collective::detail {

template <class ElementD, class SmemLayout, int BM, int BN, class StageC = void>
struct alignas(16) LdsExchangeStorage {
  float scales[BM + BN];
  union {
    alignas(16) ElementD smem_c[hute::cosize_v<SmemLayout>];
    alignas(16) StageC smem_source[hute::cosize_v<SmemLayout>];
  };
};

template <class ElementD, class SmemLayout, int BM, int BN>
struct alignas(16) LdsExchangeStorage<ElementD, SmemLayout, BM, BN, void> {
  float scales[BM + BN];
  alignas(16) ElementD smem_c[hute::cosize_v<SmemLayout>];
};

}  // namespace hytlass::example::moe::collective::detail

namespace hytlass::epilogue::collective {
namespace moe = hytlass::example::moe::collective;
namespace moe_detail = hytlass::example::moe::detail;
namespace moe_kernel = hytlass::example::moe::kernel;

// The scaled BF16 tile is exchanged through LDS. Under the LIT1 operand
// mapping that keeps each PackedK64N32 B load one contiguous 1 KiB, a lane owns
// BF16 pairs eight columns apart; values go R2S in their MMA partition and
// return S2R as eight contiguous columns for the BF16x8 R2G store.
template <class TileShape_, class ElementC_, class StrideC_, class ElementD_,
          class StrideD_, class CopyAtomG2R_, class CopyAtomR2G_,
          class SmemLayout_, class CopyAtomR2S_, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueLdsExchange>,
    TileShape_, ElementC_, StrideC_, ElementD_, StrideD_, CopyAtomG2R_,
    CopyAtomR2G_, SmemLayout_, CopyAtomR2S_, FusionOp>
    : moe_detail::RowColumnEpilogue<FusionOp, StrideC_, StrideD_,
                                    CopyAtomG2R_, CopyAtomR2G_> {
  using TileShape = TileShape_;
  using ElementC = ElementC_;
  using ElementD = ElementD_;
  using StrideC = StrideC_;
  using StrideD = StrideD_;
  using FusionOperation = FusionOp;
  using DispatchPolicy =
      moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueLdsExchange>;
  static constexpr bool kRequiresProducerHandoff = false;
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_masked_problem_v<Problem> ||
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem>;

 protected:
  using CopyAtomG2R = CopyAtomG2R_;
  using ElementCompute = typename FusionOp::ElementCompute;
  static constexpr int SourceElements = moe_detail::source_packet_width_v<CopyAtomG2R>;
  static constexpr bool WideSource = FusionOp::IsSourceSupported && SourceElements > 1;
  using StageC = hute::conditional_t<WideSource, ElementC, void>;
  using CopyAtomR2G = CopyAtomR2G_;
  static_assert(moe_detail::is_output_packet<CopyAtomR2G, ElementD, 8>(),
                "MoE D requires a contiguous packet supported by this schedule.");
  static_assert(!FusionOp::IsSourceSupported ||
                    moe_detail::is_output_packet<CopyAtomG2R, ElementC, 8>(),
                "MoE C requires a contiguous packet supported by this schedule.");
  static_assert(FusionOp::ThreadOp::kSupportedTypes);
  // Checks whether each MMA_M partition fits within one LDS stage.
  template <class TiledMma>
  static constexpr bool whole_mma_stages() {
    using namespace hute;
    constexpr auto rows = moe_detail::mma_output_fragment_axis<0, TiledMma, BM, BN>();
    constexpr auto threads = moe_detail::project_output_axis<0, BM, BN>(
        get<0>(moe_detail::mma_output_coordinates<TiledMma, BM, BN>()));
    if constexpr (size<1>(rows) % Steps != 0) return false;
    else {
      constexpr int PerStep = size<1>(rows) / Steps;
      constexpr int RowSpan = cosize(threads) + cosize(rows(_, _0{}, _)) - 1;
      for (int m = 0; m < size<1>(rows); ++m) {
        int const first = rows(0, m, 0);
        if (first / StageRows != m / PerStep ||
            first % StageRows + RowSpan > StageRows) return false;
      }
      return true;
    }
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
  // One BF16 per accumulator value into the staging rows of sC.
  using CopyAtomR2S = CopyAtomR2S_;
  using SmemLayout = SmemLayout_;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  // S2R returns eight contiguous staged columns; R2G stores them as
  // kOutputAlignment-wide transactions (the builder's AlignmentD), one
  // predicate per transaction.
  static constexpr int kStageVector = 8;
  static constexpr int kOutputAlignment = CopyAtomR2G::NumValDst;
  // SmemLayout stages StageRows x BN of D at a time; its row pitch keeps
  // 16-byte S2R reads aligned. A taller tile reuses it in M steps.
  static constexpr int StageRows = hute::size<0>(SmemLayout{});
  static constexpr int Steps = BM / StageRows;
  // Row scales occupy [0, BM), column scales [BM, BM + BN).
  using OutputParams = moe_detail::RowColumnFusionOutput<FusionOp, StrideC, StrideD>;

  template <class Mma>
  using AccumulatorValue = typename decltype(hute::partition_fragment_C(
      Mma{}, hute::take<0, 2>(TileShape{})))::value_type;

  template <class Mma>
  static constexpr bool ScaleActivePanels =
      !FusionOp::IsSourceSupported && StageRows == 64 && kOutputAlignment == 8 &&
      whole_mma_stages<Mma>() && m16_prefix_panels<Mma>() &&
      hute::is_same_v<AccumulatorValue<Mma>, int32_t>;

 public:
  using SharedStorage = moe::detail::LdsExchangeStorage<ElementD, SmemLayout, BM, BN, StageC>;
  using Arguments = typename OutputParams::Arguments;
  using Params = typename OutputParams::Params;
  HUTE_HOST_DEVICE explicit CollectiveEpilogue(Params const& params)
      : params_(params) {}

  // sC over the whole tile: every M step aliases the same StageRows rows.
  HUTE_HOST_DEVICE static constexpr auto make_tile_smem_layout() {
    using namespace hute;
    return make_layout(
        make_shape(make_shape(Int<StageRows>{}, Int<Steps>{}), Int<BN>{}),
        make_stride(make_stride(stride<0>(SmemLayout{}), _0{}), _1{}));
  }
  // Rows of one step as eight contiguous columns per thread. Its tile is
  // one row per minor thread over ThreadsPerRow N8 vectors, so each thread's
  // values are exactly one N8 vector (1, 8); the tile repeats over the
  // StageRows rows and across BN. ThreadsPerRow is the largest count that
  // divides both the threads and a row's N8 vectors, so any BN % 32 and
  // thread count tile the staged rows (BN / 8 dividing the threads keeps a
  // whole row per tile).
  template <class TiledMma>
  HUTE_HOST_DEVICE static constexpr auto make_s2r_copy(TiledMma const&) {
    constexpr int Threads = decltype(hute::size(TiledMma{}))::value;
    constexpr int OutputThreads = hute::gcd(Threads, StageRows * (BN / kStageVector));
    constexpr int ThreadsPerRow = hute::gcd(BN / kStageVector, OutputThreads);
    static_assert(StageRows % (OutputThreads / ThreadsPerRow) == 0,
                  "S2R threads must tile whole N8 vectors of the staged rows.");
    return hytlass::epilogue::collective::make_acc_tiled_smem_copy<
        OutputThreads, ElementD, kStageVector, StrideD,
        hute::Int<OutputThreads / ThreadsPerRow>,
        hute::Int<ThreadsPerRow * kStageVector>>();
  }

  // The kernel issues this before the Mainloop: each thread loads its row and
  // column scales into registers, hiding their global latency behind the
  // MMA work. The retired A region receives them only in the execution.
  static constexpr bool kPreloadsOutput = true;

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
      ScaleTile::load(params, blk_coord_mnkl, residue_mnk, thread_idx, tSrScale_);
    }

    template <class ProblemShapeMNKL,
              class BlockShapeMNK, class BlockCoordMNKL,
              class AccumulatorTensor, class TiledMmaType, class ResidueMNK, class Storage>
    HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                                BlockShapeMNK blk_shape_MNK,
                                BlockCoordMNKL blk_coord_mnkl,
                                AccumulatorTensor const& accumulators,
                                TiledMmaType tiled_mma, ResidueMNK residue_mnk,
                                int thread_idx,
                                Storage& shared_storage) const {
      static_assert(
          hute::is_same_v<hute::remove_cvref_t<TiledMmaType>, TiledMma>,
          "Preloaded output must use the same TiledMma type.");
      CollectiveEpilogue{params_}.run(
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
            class TiledMma, class ResidueMNK, class Storage>
  HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                              BlockShapeMNK blk_shape_MNK,
                              BlockCoordMNKL blk_coord_mnkl,
                              AccumulatorTensor const& accumulators,
                              TiledMma tiled_mma, ResidueMNK residue_mnk,
                              int thread_idx,
                              Storage& shared_storage) const {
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
            class TiledMma, class ResidueMNK, class Storage, class Scales>
  HUTE_DEVICE void run(ProblemShapeMNKL problem_shape_mnkl, BlockShapeMNK,
                       BlockCoordMNKL blk_coord_mnkl,
                       AccumulatorTensor const& accumulators,
                       TiledMma tiled_mma, ResidueMNK residue_mnk,
                       int thread_idx, Storage& shared_storage,
                       Scales const& tSrScale) const {
    using namespace hute;
    constexpr bool ExchangeSource = WideSource &&
        !moe_detail::transaction_columns_aligned<TiledMma, BM, BN, SourceElements>();
    auto sScale = moe_detail::LdsScaleTile<BM, BN, TiledMma>::stage(
        shared_storage.scales, tSrScale, thread_idx);
    auto tSsScale = [&](auto index) {
      return make_tensor(sScale.data() + index, Layout<_1>{});
    };
    Copy_Atom<UniversalCopy<float>, float> copy_atom_scale;
    constexpr int Threads = decltype(size(TiledMma{}))::value;

    // Evaluate fusion in the MMA partition before staging D.
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto tCcC =
        thr_mma.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
    auto tCrD = make_tensor<ElementD>(accumulators.layout());
    auto scaled = [&](auto acc, auto coord) {
      auto tCrRowScale = make_tensor<float>(Layout<_1>{});
      auto tCrColumnScale = make_tensor<float>(Layout<_1>{});
      copy(copy_atom_scale, tSsScale(get<0>(coord)), tCrRowScale);
      copy(copy_atom_scale, tSsScale(BM + get<1>(coord)), tCrColumnScale);
      return OutputParams::scale(params_, static_cast<ElementCompute>(acc),
                                 tCrRowScale(0), tCrColumnScale(0));
    };
    int64_t const tile_m = int64_t(get<0>(blk_coord_mnkl)) * BM;
    int64_t const tile_n = int64_t(get<1>(blk_coord_mnkl)) * BN;
    auto fuse_scalar = [&](auto, auto coord, float value) {
      if constexpr (FusionOp::IsSourceSupported && !WideSource) {
        if (params_.beta != 0 && elem_less(coord, take<0, 2>(residue_mnk))) {
          auto source = OutputParams::template load_source<CopyAtomG2R, 1>(
              params_, tile_m + get<0>(coord), tile_n + get<1>(coord), 1);
          return OutputParams::add_source(params_, value, source(_0{}));
        }
      }
      return value;
    };
    auto convert = [&](auto const& acc, auto const& coordinates, auto& result, auto&& fuse) {
      // The packed converter applies BF16 RNE and canonicalizes NaNs.
      constexpr int Values = decltype(size(acc))::value;
      static_assert(Values % 2 == 0, "BF16 conversion is packed in pairs.");
      for_each(make_seq<Values / 2>{}, [&](auto pair) {
        constexpr int i = 2 * decltype(pair)::value;
        hytlass::Array<float, 2> values;
        values[0] = fuse(Int<i>{}, coordinates(i), scaled(acc(i), coordinates(i)));
        values[1] = fuse(Int<i + 1>{}, coordinates(i + 1), scaled(acc(i + 1), coordinates(i + 1)));
        auto converted = FusionOp::ThreadOp::convert_pair(values);
        result(i) = converted[0];
        result(i + 1) = converted[1];
      });
    };
    if constexpr (!ScaleActivePanels<TiledMma>) {
      if constexpr (!WideSource) {
        convert(accumulators, tCcC, tCrD, fuse_scalar);
      } else if (params_.beta == 0) {
        convert(accumulators, tCcC, tCrD, fuse_scalar);
      } else if constexpr (!ExchangeSource) {
        // Valid packets already belong to one MMA lane in column order.
        auto source = make_tensor<ElementC>(accumulators.layout());
        constexpr int Values = size<0>(decltype(source.layout()){});
        for_each(make_seq<decltype(size<1>(source))::value>{}, [&](auto m) {
          for_each(make_seq<decltype(size<2>(source))::value>{}, [&](auto n) {
            for_each(make_seq<Values / SourceElements>{}, [&](auto packet) {
              constexpr int first = decltype(packet)::value * SourceElements;
              auto origin = tCcC(Int<first>{}, m, n);
              if (!elem_less(origin, take<0, 2>(residue_mnk))) return;
              auto values = OutputParams::template load_source<CopyAtomG2R, SourceElements>(
                  params_, tile_m + get<0>(origin), tile_n + get<1>(origin), SourceElements);
              for_each(make_seq<SourceElements>{}, [&](auto v) {
                source(Int<first>{} + v, m, n) = values(v);
              });
            });
          });
        });
        convert(accumulators, tCcC, tCrD, [&](auto i, auto coord, float value) {
          return elem_less(coord, take<0, 2>(residue_mnk))
                     ? OutputParams::add_source(params_, value, source(i)) : value;
        });
      }
    }

    // R2S in the accumulator partition itself: sC is partitioned by the
    // same TiledMma, so tCsC(i) is the staging address of tCrD(i).
    auto sC = make_tensor(make_smem_ptr(shared_storage.smem_c),
                          make_tile_smem_layout());
    auto tCsC = thr_mma.partition_C(sC);  // (MMA,MMA_M,MMA_N)
    constexpr bool WholeMmaStages = whole_mma_stages<TiledMma>();
    constexpr int StepMmaM = size<1>(decltype(tCrD.layout()){}) / Steps;

    auto mD_mnl = make_tensor(make_gmem_ptr(params_.ptr_D),
                              make_shape(get<0>(problem_shape_mnkl),
                                         get<1>(problem_shape_mnkl), _1{}),
                              params_.dD);
    auto gD_mnl =
        local_tile(mD_mnl, TileShape{}, make_coord(_, _, _), Step<_1, _1, X>{});
    auto gD =
        gD_mnl(_, _, get<0>(blk_coord_mnkl), get<1>(blk_coord_mnkl), _0{});
    auto cD = make_identity_tensor(Shape<Int<BM>, Int<BN>>{});
    auto tile = Shape<Int<StageRows>, Int<BN>>{};
    auto gDt = flat_divide(gD, tile);  // (SMEM_M,SMEM_N,TILE_M,TILE_N)
    auto cDt = flat_divide(cD, tile);  // (SMEM_M,SMEM_N,TILE_M,TILE_N)
    auto sC_step =
        make_tensor(make_smem_ptr(shared_storage.smem_c), SmemLayout{});
    auto tiled_s2r = make_s2r_copy(tiled_mma);
    constexpr int OutputThreads = decltype(size(tiled_s2r))::value;
    auto tD = tiled_s2r.get_thread_slice(thread_idx % OutputThreads);
    auto tDsC = tD.partition_S(sC_step);  // (CPY,CPY_M,CPY_N)
    auto tDgD = tD.partition_D(gDt);      // (CPY,CPY_M,CPY_N,TILE_M,TILE_N)
    auto tDcD = tD.partition_D(cDt);      // (CPY,CPY_M,CPY_N,TILE_M,TILE_N)
    auto tDrD = make_tensor<ElementD>(shape(tDsC));
    static_assert(size<0>(decltype(tDsC.layout()){}) == kStageVector,
                  "Each S2R transaction carries eight contiguous columns.");
    // Residues relative to this thread's first S2R coordinate. Every other
    // coordinate differs from it by a static offset, so the predicates below
    // compare immediates instead of keeping per-value lane coordinates live.
    auto tDcD_origin = tDcD(_0{}, _0{}, _0{}, _0{}, _0{});
    int const rows_left = int(get<0>(residue_mnk)) - int(get<0>(tDcD_origin));
    int const cols_left = int(get<1>(residue_mnk)) - int(get<1>(tDcD_origin));

    for_each(make_seq<Steps>{}, [&](auto step) {
      // Every staged row of a later step is past the residue: skip it whole.
      if (int(step) * StageRows >= get<0>(residue_mnk)) return;
      if constexpr (decltype(step)::value > 0) __syncthreads();
      if constexpr (ExchangeSource) {
        if (params_.beta != 0) {
          constexpr int StageBegin = decltype(step)::value * StageRows;
          stage_source<TiledMma>(shared_storage.smem_source, tile_m + StageBegin, tile_n,
                                get<0>(residue_mnk) - StageBegin, get<1>(residue_mnk), thread_idx);
          __syncthreads();
          auto sSource = make_tensor(make_smem_ptr(shared_storage.smem_source), make_tile_smem_layout());
          auto tCsSource = thr_mma.partition_C(sSource);
          auto residue = take<0, 2>(residue_mnk);
          if constexpr (WholeMmaStages) {
            for_each(make_seq<StepMmaM>{}, [&](auto panel) {
              constexpr int mma_m =
                  decltype(step)::value * StepMmaM + decltype(panel)::value;
              auto acc_m = accumulators(_, Int<mma_m>{}, _);
              auto coords_m = tCcC(_, Int<mma_m>{}, _);
              auto c_m = tCsSource(_, Int<mma_m>{}, _);
              auto d_m = tCrD(_, Int<mma_m>{}, _);
              convert(acc_m, coords_m, d_m, [&](auto i, auto coord, float value) {
                return elem_less(coord, residue)
                    ? OutputParams::add_source(params_, value, c_m(i))
                    : value;
              });
            });
          } else {
            // A pair may straddle a stage or the valid output. Evaluate only
            // its live members before the shared C stage can be overwritten.
            auto in_stage = [&](auto coord) {
              int const row = get<0>(coord);
              return row >= StageBegin && row < StageBegin + StageRows &&
                     elem_less(coord, residue);
            };
            for_each(make_seq<decltype(size(accumulators))::value / 2>{}, [&](auto pair) {
              constexpr int i = 2 * decltype(pair)::value;
              auto c0 = tCcC(i);
              auto c1 = tCcC(i + 1);
              bool const valid0 = in_stage(c0);
              bool const valid1 = in_stage(c1);
              if (!valid0 && !valid1) return;
              hytlass::Array<float, 2> values;
              values[0] = valid0
                  ? OutputParams::add_source(params_, scaled(accumulators(i), c0), tCsSource(i))
                  : 0.0f;
              values[1] = valid1
                  ? OutputParams::add_source(params_, scaled(accumulators(i + 1), c1), tCsSource(i + 1))
                  : 0.0f;
              auto converted = FusionOp::ThreadOp::convert_pair(values);
              if (valid0) tCrD(i) = converted[0];
              if (valid1) tCrD(i + 1) = converted[1];
            });
          }
          // C and D share LDS. Every MMA owner consumes original C before reuse.
          __syncthreads();
        }
      }
      if constexpr (WholeMmaStages) {
        for_each(make_seq<StepMmaM>{}, [&](auto m) {
          constexpr int mma_m =
              decltype(step)::value * StepMmaM + decltype(m)::value;
          // (1, MMA, MMA_N): one CopyAtomR2S value per accumulator value.
          auto values = [](auto&& tensor) {
            return make_tensor(tensor.data(),
                               prepend(tensor.layout(), Layout<_1, _0>{}));
          };
          auto tCsC_m = values(tCsC(_, mma_m, _));
          if constexpr (ScaleActivePanels<TiledMma>) {
            // This MMA panel lies within the 16-row block starting at 16 * mma_m.
            // If the block starts past the last valid row, the whole panel can be skipped.
            if (16 * mma_m >= get<0>(residue_mnk)) return;
            auto panel = accumulators(_, Int<mma_m>{}, _);
            auto result = make_tensor<ElementD>(shape(panel));
            convert(panel, tCcC(_, Int<mma_m>{}, _), result, fuse_scalar);
            copy(CopyAtomR2S{}, values(result), tCsC_m);
          } else {
            copy(CopyAtomR2S{}, values(tCrD(_, mma_m, _)), tCsC_m);
          }
        });
      } else {
        // Each accumulator owns exactly its public logical C coordinate.
        // Select all values belonging to this stage before any S2R reader.
        for_each(make_seq<decltype(size(tCrD))::value>{}, [&](auto i) {
          auto coord = tCcC(i);
          int const row = get<0>(coord);
          if constexpr (ExchangeSource) {
            if (params_.beta != 0 && !elem_less(coord, take<0, 2>(residue_mnk))) return;
          }
          if (row >= int(step) * StageRows && row < (int(step) + 1) * StageRows)
            copy(CopyAtomR2S{},
                 make_tensor(tCrD.data() + tCrD.layout()(i), Layout<_1>{}),
                 make_tensor(tCsC.data() + tCsC.layout()(i), Layout<_1>{}));
        });
      }
      __syncthreads();
      auto output_stage = [&] {
        if constexpr (!ScaleActivePanels<TiledMma>) copy(tiled_s2r, tDsC, tDrD);
        auto tDgDmn = tDgD(_, _, _, step, _0{});
        auto tDcDmn = tDcD(_, _, _, step, _0{});
        // R2G: kOutputAlignment-wide transactions, one predicate each. The
        // contract (base, ld, expert pitch and N multiples of the alignment)
        // makes a transaction that starts inside the residue wholly inside it.
        auto store_step = [&](auto full_n_tile) {
          for_each(make_seq<decltype(size<1>(tDgDmn))::value>{}, [&](auto m) {
            for_each(make_seq<decltype(size<2>(tDgDmn))::value>{}, [&](auto n) {
              auto coord = tDcDmn(_0{}, m, n);
              int const row = int(get<0>(coord)) - int(get<0>(tDcD_origin));
              int const col = int(get<1>(coord)) - int(get<1>(tDcD_origin));
              if (row >= rows_left) return;
              if constexpr (ScaleActivePanels<TiledMma>) {
                if (decltype(full_n_tile)::value || col < cols_left) {
                  copy(tiled_s2r, tDsC(_, m, n), tDrD(_, m, n));
                  copy(CopyAtomR2G{}, tDrD(_, m, n), tDgDmn(_, m, n));
                }
              } else {
                for_each(
                    make_seq<kStageVector / kOutputAlignment>{}, [&](auto t) {
                      constexpr int v = decltype(t)::value * kOutputAlignment;
                      if (decltype(full_n_tile)::value || col + v < cols_left)
                        copy(CopyAtomR2G{},
                             make_tensor(tDrD(_, m, n).data() + Int<v>{},
                                         Layout<Int<kOutputAlignment>>{}),
                             make_tensor(tDgDmn(_, m, n).data() + Int<v>{},
                                         Layout<Int<kOutputAlignment>>{}));
                    });
              }
            });
          });
        };
        // Full N tiles share one predicate. Partial N tiles check each
        // output transaction.
        if (get<1>(residue_mnk) == BN)
          store_step(true_type{});
        else
          store_step(false_type{});
      };
      if constexpr (OutputThreads == Threads) output_stage();
      else if (thread_idx < OutputThreads) output_stage();

    });
  }

 private:
  template <class TiledMma>
  HUTE_DEVICE void stage_source(StageC* storage, int64_t tile_m, int64_t tile_n,
                                int rows, int cols, int thread_idx) const {
    using namespace hute;
    constexpr int Threads = decltype(size(TiledMma{}))::value;
    constexpr int Participants = gcd(Threads, StageRows * (BN / SourceElements));
    constexpr int ColThreads = gcd(Participants, BN / SourceElements);
    auto tiled_load = make_tiled_copy(
        CopyAtomG2R{}, Layout<Shape<Int<Participants / ColThreads>, Int<ColThreads>>,
                              Stride<Int<ColThreads>, _1>>{},
        Layout<Shape<_1, Int<SourceElements>>>{});
    if (thread_idx >= Participants) return;
    auto participant = tiled_load.get_slice(thread_idx);
    auto coordinates = participant.partition_S(make_identity_tensor(shape(SmemLayout{})));
    auto stage = make_tensor(make_smem_ptr(storage), SmemLayout{});
    auto destination = participant.partition_D(stage);
    using Access = uint_bit_t<SourceElements * sizeof_bits_v<ElementC>>;
    using Store = Copy_Atom<UniversalCopy<Access>, ElementC>;
    for_each(make_seq<decltype(size<1>(coordinates))::value>{}, [&](auto m) {
      for_each(make_seq<decltype(size<2>(coordinates))::value>{}, [&](auto n) {
        auto origin = coordinates(_0{}, m, n);
        int const row = get<0>(origin);
        int const col = get<1>(origin);
        if (row < rows && col < cols) {
          auto values = OutputParams::template load_source<CopyAtomG2R, SourceElements>(
              params_, tile_m + row, tile_n + col, SourceElements);
          copy(Store{}, values, destination(_, m, n));
        }
      });
    });
  }

  Params const& params_;
};
template <class TileShape, class ElementC, class StrideC, class ElementD,
          class StrideD, class CopyAtomG2R, class CopyAtomR2G, class SmemLayout,
          class CopyAtomR2S, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938,
                          moe::EpilogueLdsExchangeDeferred>,
    TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
    SmemLayout, CopyAtomR2S, FusionOp>
    : CollectiveEpilogue<moe::EpilogueDispatch<hytlass::arch::Gfx938,
                                               moe::EpilogueLdsExchange>,
                         TileShape, ElementC, StrideC, ElementD, StrideD,
                         CopyAtomG2R, CopyAtomR2G, SmemLayout, CopyAtomR2S,
                         FusionOp> {
  using Base = CollectiveEpilogue<
      moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueLdsExchange>,
      TileShape, ElementC, StrideC, ElementD, StrideD, CopyAtomG2R, CopyAtomR2G,
      SmemLayout, CopyAtomR2S, FusionOp>;
  using Base::Base;
  using DispatchPolicy =
      moe::EpilogueDispatch<hytlass::arch::Gfx938,
                            moe::EpilogueLdsExchangeDeferred>;
  // Load the scales from the ordinary epilogue entry after A has retired.
  static constexpr bool kPreloadsOutput = false;
};

// Publish completion after the existing output exchange. The caller owns the
// counters and waits for its downstream consumer before reusing D or resetting
// them. Each N work tile contributes one agent-scope acq_rel increment to the
// completion slot for its expert and M tile.
template <class TileShape_, class ElementC_, class StrideC_, class ElementD_,
          class StrideD_, class CopyAtomG2R_, class CopyAtomR2G_,
          class SmemLayout_, class CopyAtomR2S_, class FusionOp>
struct CollectiveEpilogue<
    moe::EpilogueDispatch<hytlass::arch::Gfx938,
                          moe::EpilogueLdsExchangeSignal>,
    TileShape_, ElementC_, StrideC_, ElementD_, StrideD_, CopyAtomG2R_,
    CopyAtomR2G_, SmemLayout_, CopyAtomR2S_, FusionOp>
    : CollectiveEpilogue<
          moe::EpilogueDispatch<hytlass::arch::Gfx938,
                                moe::EpilogueLdsExchange>,
          TileShape_, ElementC_, StrideC_, ElementD_, StrideD_, CopyAtomG2R_,
          CopyAtomR2G_, SmemLayout_, CopyAtomR2S_, FusionOp> {
  using Base = CollectiveEpilogue<
      moe::EpilogueDispatch<hytlass::arch::Gfx938, moe::EpilogueLdsExchange>,
      TileShape_, ElementC_, StrideC_, ElementD_, StrideD_, CopyAtomG2R_,
      CopyAtomR2G_, SmemLayout_, CopyAtomR2S_, FusionOp>;
  using DispatchPolicy = moe::EpilogueDispatch<hytlass::arch::Gfx938,
                                               moe::EpilogueLdsExchangeSignal>;
  static constexpr bool kPreloadsOutput = Base::Steps <= 2;

  struct Arguments : Base::Arguments {
    int32_t* ptr_signal = nullptr;
    // Counters per expert, including any caller-owned unused slots.
    int64_t signal_expert_stride = 0;
  };
  struct Params : Base::Params {
    int32_t* ptr_signal;
    int64_t signal_expert_stride;
  };

  template <class ProblemShape>
  static hytlass::Status can_implement(ProblemShape const& problem,
                                       Arguments const& args) {
    if (problem.groups() <= 0 || problem.maximum_capacity() < 0 ||
        problem.n <= 0)
      return hytlass::Status::kErrorInvalidProblem;
    auto status = Base::can_implement(problem, args);
    if (status != hytlass::Status::kSuccess) return status;
    if (!args.ptr_signal && !problem.total_valid_rows)
      return hytlass::Status::kSuccess;
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    if (!args.ptr_signal || args.signal_expert_stride < 0 ||
        uint64_t(args.signal_expert_stride) <
            hute::ceil_div(uint64_t(problem.maximum_capacity()),
                           uint64_t(Base::BM)))
      return invalid;
    if (uintptr_t(args.ptr_signal) % alignof(int32_t))
      return hytlass::Status::kErrorMisalignedOperand;
    uint64_t const groups = uint64_t(problem.groups());
    uint64_t const stride = uint64_t(args.signal_expert_stride);
    uint64_t const limit =
        std::min(uint64_t(std::numeric_limits<int64_t>::max()),
                 uint64_t(std::numeric_limits<size_t>::max())) /
        sizeof(int32_t);
    if (stride > limit / groups ||
        groups * stride > (std::numeric_limits<uintptr_t>::max() -
                           uintptr_t(args.ptr_signal)) /
                              sizeof(int32_t) ||
        hute::ceil_div(uint64_t(problem.n), uint64_t(Base::BN)) >
            uint64_t(std::numeric_limits<int32_t>::max()))
      return hytlass::Status::kErrorNotSupported;
    return hytlass::Status::kSuccess;
  }

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const& problem,
                                        Arguments const& args,
                                        void* workspace) {
    Params params{};
    static_cast<typename Base::Params&>(params) =
        Base::to_underlying_arguments(problem, args, workspace);
    params.ptr_signal = args.ptr_signal;
    params.signal_expert_stride = args.signal_expert_stride;
    return params;
  }

  // initialize begins a fresh counter generation on the requested stream
  // after prior users retire. Standard update only lowers Params.
  template <class ProblemShape>
  static hytlass::Status initialize_workspace(ProblemShape const& problem,
                                              Arguments const& args, void*,
                                              hipStream_t stream) {
    if (!args.ptr_signal) return hytlass::Status::kSuccess;
    size_t const bytes = size_t(problem.groups()) *
                         size_t(args.signal_expert_stride) * sizeof(int32_t);
    return hipMemsetAsync(args.ptr_signal, 0, bytes, stream) == hipSuccess
               ? hytlass::Status::kSuccess
               : hytlass::Status::kErrorInternal;
  }

  template <class Problem>
  HUTE_DEVICE static Params bind_output(Params const& params,
                                        moe_kernel::WorkTile const& work) {
    Params bound = params;
    static_cast<typename Base::Params&>(bound) =
        Base::template bind_output<Problem>(params, work);
    bound.ptr_signal +=
        int64_t(work.expert) * params.signal_expert_stride + work.tile_m;
    return bound;
  }

  HUTE_DEVICE static void publish(int32_t* ptr_signal, int thread_idx) {
    // Every writer releases its own stores before the CTA joins. RMWs from
    // different N tiles form an acquire/release chain on this M tile's counter;
    // the downstream agent acquire of the complete count observes all tiles.
    hute::wait_vmcnt<0>();
    __threadfence();
    __syncthreads();
    if (thread_idx == 0)
      __hip_atomic_fetch_add(ptr_signal, 1, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT);
  }

  template <class TiledMma>
  struct PreloadedExecution {
    typename Base::template PreloadedExecution<TiledMma> output;
    int32_t* ptr_signal;

    template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
              class AccumulatorTensor, class TiledMmaType, class ResidueMNK, class Storage>
    HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                                BlockShapeMNK blk_shape_MNK,
                                BlockCoordMNKL blk_coord_mnkl,
                                AccumulatorTensor const& accumulators,
                                TiledMmaType tiled_mma, ResidueMNK residue_mnk,
                                int thread_idx,
                                Storage& shared_storage) const {
      output(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators,
             tiled_mma, residue_mnk, thread_idx, shared_storage);
      publish(ptr_signal, thread_idx);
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
        Base::preload(params, problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
                      tiled_mma, residue_mnk, thread_idx),
        params.ptr_signal};
  }

  HUTE_HOST_DEVICE explicit CollectiveEpilogue(Params const& params)
      : Base(params), params_(params) {}

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class AccumulatorTensor, class TiledMma, class ResidueMNK, class Storage>
  HUTE_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl,
                              BlockShapeMNK blk_shape_MNK,
                              BlockCoordMNKL blk_coord_mnkl,
                              AccumulatorTensor const& accumulators,
                              TiledMma tiled_mma, ResidueMNK residue_mnk,
                              int thread_idx, Storage& shared_storage) {
    Base::operator()(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl,
                     accumulators, tiled_mma, residue_mnk, thread_idx,
                     shared_storage);
    publish(params_.ptr_signal, thread_idx);
  }

 private:
  Params const& params_;
};

}  // namespace hytlass::epilogue::collective
