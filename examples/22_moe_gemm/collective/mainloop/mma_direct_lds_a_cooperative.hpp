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

#include "../../moe_problem_shape.hpp"
#include "../../layout/moe_weight.hpp"
#include "../dispatch_policy.hpp"
#include "input_binding.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/arch/util.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/atom/copy_traits_gfx936.hpp"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hytlass/arch/arch.h"
#include "hytlass/gemm/collective/collective_mma.hpp"

namespace hytlass::gemm::collective {

template <int Stages, class ClusterShape_, class TileShape_, class ElementA_,
          class StrideA_, class ElementB_, class StrideB_, class TiledMma_,
          class GmemTiledCopyA_, class SmemLayoutAtomA_, class SmemCopyAtomA_,
          class TransformA_, class GmemTiledCopyB_, class SmemLayoutAtomB_,
          class SmemCopyAtomB_, class TransformB_>
struct CollectiveMma<
    hytlass::example::moe::collective::MainloopDispatch<
        Stages, hytlass::arch::Gfx938, ClusterShape_,
        hytlass::example::moe::collective::KernelDirectLdsACooperative>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA_,hute::identity> && hute::is_same_v<TransformB_,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelDirectLdsACooperative;
  using DispatchPolicy =
      hytlass::example::moe::collective::MainloopDispatch<
          Stages, hytlass::arch::Gfx938, ClusterShape_, Schedule>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  static_assert(
      hytlass::example::moe::detail::
          has_complete_moe_mma_warps<TiledMma, TileShape>(),
      "MoE requires complete warp64 MMA owners, no K-warp duplication, and whole C tiles.");
  static_assert(Stages == 2 &&
                    hute::is_same_v<ClusterShape_,
                                    hute::Shape<hute::_1, hute::_1, hute::_1>>,
                "MoE pipelines require two stages and a single-CTA cluster.");
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using PhysicalB =
      hytlass::example::moe::layout::detail::BStorageTraits<StrideB>;

  static constexpr int kThreadCount = hute::size(TiledMma{});
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_masked_problem_v<Problem> ||
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem>;

 private:
  using ArchTag = typename DispatchPolicy::ArchTag;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutA = SmemLayoutAtomA;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;

  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // Process BK / WindowK K128 windows per tile. Guarded loads use logical K.
  static constexpr int WindowK = 128;
  static constexpr int WaveSize = 64;
  static constexpr int LoaderWarps = 4;
  static constexpr int LoadersPerK64 = LoaderWarps / 2;
  static constexpr int Warps = hute::size(TiledMma{}) / WaveSize;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  static constexpr int WM = hute::size<1>(WarpLayout{});
  static constexpr int WN = hute::size<2>(WarpLayout{});
  static constexpr int M16Tiles = BM / 16;
  static constexpr int M16PerWarp = M16Tiles / WM;
  static constexpr int FirstPanels = M16PerWarp / 2;
  static constexpr int PendingPanels = M16PerWarp - FirstPanels;
  static_assert(Stages == 2 && BK % WindowK == 0,
                "The cooperative pipeline owns two K128 stages.");
  static_assert(WM > 0 && WN > 0 && Warps >= LoaderWarps &&
                    BM % (16 * WM * 1) == 0 && M16PerWarp > 0,
                "Every M window needs whole MMA panels and four loaders.");
  static constexpr int AStageElements = BM * WindowK;
  // Four loader warps share the CTA copy. Each panel copy stays in its warp.
  static constexpr bool RowDirectToLds =
      hute::size(GmemTiledCopyA{}) == LoaderWarps * WaveSize;
  using GmemCopyOpA = typename GmemTiledCopyA::Traits::CopyOp;
  static constexpr int TransactionsPerCopyA = GmemCopyOpA::kTransactionCount;
  static constexpr int PanelsPerLoader =
      (M16Tiles + LoadersPerK64 - 1) / LoadersPerK64;
  static constexpr int TransactionA =
      GmemCopyOpA::kTransactionBytes / sizeof(ElementA);
  static constexpr int TransactionB = GmemTiledCopyB::NumValSrc;
  using WindowShape = hute::Shape<hute::Int<BM>, hute::Int<BN>, hute::_128>;

  static_assert(hute::cosize(SmemLayoutA{}) == AStageElements &&
                    TransactionA * sizeof(ElementA) == 16 &&
                    (RowDirectToLds ? BM == 8 * LoaderWarps * TransactionsPerCopyA
                            : PanelsPerLoader % TransactionsPerCopyA == 0 &&
                                  (M16Tiles % LoadersPerK64 == 0 ||
                                   TransactionsPerCopyA == 1)) &&
                    GmemTiledCopyA::NumValSrc ==
                        TransactionsPerCopyA * TransactionA &&
                    TransactionB > 0 && 16 % TransactionB == 0,
                "A loader must own whole transactions in its stage slab.");

  using InputBinding =
      hytlass::example::moe::detail::CooperativeInputBinding<
          TileShape, ElementA, StrideA, ElementB, StrideB>;

 public:
  struct alignas(16) SharedStorage {
    ElementA smem_a[Stages * AStageElements];
  };

  using Arguments = typename InputBinding::Arguments;
  using Params = typename InputBinding::Params;
  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& params,
                               hytlass::example::moe::kernel::WorkTile const& work) {
    return input_binding_.make_inputs(problem, params, work);
  }
  template <class Problem>
  static size_t get_workspace_size(Problem const& p, Arguments const& a) {
    return InputBinding::get_workspace_size(p, a);
  }
  template <class Problem>
  static hytlass::Status initialize_workspace(
      Problem const& p, Arguments const& a, void* w, hipStream_t stream) {
    return InputBinding::initialize_workspace(p, a, w, stream);
  }
  template <class Problem>
  static Params to_underlying_arguments(
      Problem const& p, Arguments const& a, void* w) {
    return InputBinding::to_underlying_arguments(p, a, w);
  }
  template <class Problem>
  static hytlass::Status can_implement(Problem const& p, Arguments const& a) {
    if constexpr (hute::is_same_v<ElementAccumulator, int32_t>) {
      // Each signed byte product is at most 128*128. The MMA does not saturate.
      constexpr int MaxK = std::numeric_limits<int32_t>::max() / (128 * 128);
      if (p.k > MaxK) return hytlass::Status::kErrorNotSupported;
    }
    return InputBinding::template can_implement<TransactionA, TransactionB>(p, a);
  }
  template <class Problem>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(Problem const& p, Params const&) {
    return p.k % WindowK == 0 && p.n % BN == 0;
  }
  template <hytlass::example::moe::kernel::OperandPath Path, class FrgTensorC,
            class TensorA, class TensorB>
  HUTE_DEVICE void operator()(FrgTensorC& accum, TensorA const& gA_bk,
                              TensorB const& gB_bk, hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count, int thread_idx,
                              SharedStorage& shared_storage) {
    using namespace hute;
    constexpr bool Guarded =
        Path == hytlass::example::moe::kernel::OperandPath::GuardedAccess;
    constexpr bool PrefetchBWindow =
        !Guarded && hute::is_same_v<ElementAccumulator, int32_t>;

    auto a_bound = input_binding_.bind_cta_a(
        gA_bk, int(work.valid_rows), logical_k);
    auto gA = local_tile(group_modes<1, 3>(a_bound),
                          Shape<Int<BM>, Int<WindowK>>{}, make_coord(_0{}, _));
    auto gB = local_tile(group_modes<1, 3>(gB_bk),
                          Shape<Int<BN>, Int<WindowK>>{}, make_coord(_0{}, _));
    int const valid_rows = read_first_active_lane(int(work.valid_rows));
    int const warp_idx = read_first_active_lane(thread_idx / WaveSize);
    int const lane_idx = thread_idx % WaveSize;
    int const windows = BK == WindowK
                            ? k_tile_count
                            : int(ceil_div(uint64_t(logical_k),
                                           uint64_t(WindowK)));
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cA_register_order =
        make_tensor(counting_iterator<int>{0},
                    make_layout(Shape<Int<BM>, _64>{}, LayoutRight{}));
    auto cB_register_order =
        make_tensor(counting_iterator<int>{0},
                    make_layout(Shape<Int<BN>, _128>{}, LayoutRight{}));
    // Use CTA-uniform work geometry to select a pipeline. Each branch owns
    // its operand slots throughout the copy and MMA stages.
    auto run_pipeline = [&](auto active_panels) {
      constexpr int ActivePanels = decltype(active_panels)::value;
      constexpr int FirstActivePanels = (ActivePanels + 1) / 2;
      constexpr int PendingActivePanels = ActivePanels - FirstActivePanels;
      auto tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(cA_register_order));
      // The half-window path refills each half after its last MMA. When
      // prefetching a K128 window, retire both halves at the stage barrier.
      auto tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(cB_register_order));
      GmemTiledCopyA gmem_tiled_copy_a;
      GmemTiledCopyB gmem_tiled_copy_b;
      using AThrID = typename GmemTiledCopyA::AtomThrID;
      auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(
          RowDirectToLds ? warp_idx * WaveSize + int(AThrID{}(lane_idx)) : lane_idx);
      auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
      auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
      auto thr_copy_A = s2r_tiled_copy_a.get_slice(thread_idx);
      auto tCrA_copy_view = thr_copy_A.retile_D(tCrA);
      auto tCrB_copy_view = gmem_thr_copy_b.retile_D(tCrB);
      auto tBgB = gmem_thr_copy_b.partition_S(gB);
      auto tBcB = gmem_thr_copy_b.partition_S(local_tile(
          make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
          Shape<Int<BN>, _128>{}, make_coord(_0{}, _)));
      // The copy partition is (transaction, N pair, K64 half); the half selects
      // fragment K indices {2 * half, 2 * half + 1}, the ones consume() reads.
      static_assert(decltype(rank(tCrB_copy_view))::value == 3 &&
                        decltype(size<2>(tCrB_copy_view))::value == 2 &&
                        decltype(stride<2>(tCrB_copy_view))::value ==
                            decltype(stride<2, 1>(tCrB))::value &&
                        decltype(size<2, 1>(tCrB))::value == 2,
                    "The B copy partition must separate the two K64 halves.");

      auto stage_a = [&](auto stage) {
        return make_tensor(make_smem_ptr(shared_storage.smem_a +
                                         int(stage) * AStageElements),
                           SmemLayoutA{});
      };
      auto issue_a = [&](int window, auto stage) {
        if (warp_idx >= LoaderWarps) return;
        auto sA = stage_a(stage);
        auto gA_window = [&] {
          if constexpr (Guarded) {
            return gA(_, _, window);
          } else {
            // The K-window stride is uniform across all lanes. Retain the
            // warp's vector addresses when advancing the scalar byte offset.
            return uniform_slice_mubuf(gA, make_coord(_, _, window));
          }
        }();
        if constexpr (RowDirectToLds) {
          // Four loader warps each copy a contiguous M32 slab over K128.
          // A lane owns one K16 chunk in each M8 group of that slab.
          if (warp_idx * (BM / LoaderWarps) >= valid_rows) return;
          using CopyAtomA = typename GmemTiledCopyA::Copy_Atom;
          auto flat = [](auto&& tensor) {
            return group_modes<0, decltype(rank(tensor))::value>(tensor);
          };
          auto source = flat(gmem_thr_copy_a.partition_S(gA_window));
          auto destination = flat(gmem_thr_copy_a.partition_D(sA));
          if constexpr (Guarded) {
            auto coordinates = flat(gmem_thr_copy_a.partition_S(
                make_identity_tensor(Shape<Int<BM>, _128>{})));
            bool const valid = int64_t(window) * WindowK +
                                   get<1>(coordinates(_0{})) + TransactionA <= logical_k;
            constexpr uint32_t AllTransactions = (1u << TransactionsPerCopyA) - 1;
            copy(CopyAtomA{}.with(
                     MubufTransactionMask<TransactionsPerCopyA>{
                         valid ? AllTransactions : 0u}),
                 source, destination);
          } else {
            copy(CopyAtomA{}, source, destination);
          }
        } else {
          int const half = warp_idx / LoadersPerK64;
          int const first_panel = warp_idx % LoadersPerK64 * PanelsPerLoader;
          if (first_panel * 16 >= valid_rows) return;
          using Slab = Shape<Int<16 * TransactionsPerCopyA>, _64>;
          for_each(make_seq<PanelsPerLoader / TransactionsPerCopyA>{}, [&](auto round) {
            int const m16 = first_panel + int(round) * TransactionsPerCopyA;
            if (m16 * 16 >= valid_rows) return;
            auto slab_coord = make_coord(m16 / TransactionsPerCopyA, half);
            auto tAgA = gmem_thr_copy_a.partition_S(local_tile(
                gA_window, Slab{}, slab_coord));
            auto tAsA = gmem_thr_copy_a.partition_D(
                local_tile(sA, Slab{}, slab_coord));
            if constexpr (Guarded) {
              auto tAcA = gmem_thr_copy_a.partition_S(local_tile(
                  make_identity_tensor(Shape<Int<BM>, _128>{}), Slab{}, slab_coord));
              auto coord = tAcA(_0{}, _0{}, _0{});
              bool const valid = int64_t(window) * WindowK + get<1>(coord) +
                                     TransactionA <= logical_k;
              constexpr uint32_t AllTransactions = (1u << TransactionsPerCopyA) - 1;
              // All lanes issue. Invalid K transactions read zeros.
              copy(gmem_tiled_copy_a.with(
                       MubufTransactionMask<TransactionsPerCopyA>{
                           valid ? AllTransactions : 0u}),
                   tAgA(_, _0{}, _0{}), tAsA(_, _0{}, _0{}));
            } else {
              copy(gmem_tiled_copy_a, tAgA(_, _0{}, _0{}), tAsA(_, _0{}, _0{}));
            }
          });
        }
      };
      // Load one K64 half of a window's B into its fragment half.
      auto issue_b = [&](int window, auto half, auto const& b_copy_view) {
        auto tCrB_half = b_copy_view(_, _, half);
        if constexpr (Guarded) {
          auto tBgB_half = tBgB(_, _, half, window);
          auto tBcB_half = tBcB(_, _, half, window);
          for_each(make_seq<decltype(size<1>(tCrB_half))::value>{},
                   [&](auto transaction) {
                     auto coord = tBcB_half(_0{}, transaction);
                     bool const valid = get<0>(coord) < work.valid_cols &&
                                        get<1>(coord) + TransactionB <=
                                            logical_k;
                     copy(gmem_tiled_copy_b.with(
                              MubufTransactionMask<1>{valid ? 1u : 0u}),
                          tBgB_half(_, transaction), tCrB_half(_, transaction));
                   });
        } else {
          // The half and window offsets are uniform; both halves share the
          // lanes' vector addresses.
          auto tBgB_half =
              uniform_slice_mubuf(tBgB, make_coord(_, _, half, window));
          copy(gmem_tiled_copy_b, tBgB_half, tCrB_half);
        }
      };
      auto read_a = [&](auto stage, auto half) {
        auto sA = local_tile(stage_a(stage), Shape<Int<BM>, _64>{},
                              make_coord(_0{}, half));
        auto tCsA = thr_copy_A.partition_S(sA);
        // One DS128 per M16, in prefix/suffix order for the partial wait.
        for_each(make_seq<ActivePanels>{}, [&](auto panel) {
          copy(s2r_tiled_copy_a, tCsA(_, panel, _0{}),
               tCrA_copy_view(_, panel, _0{}));
        });
      };
      auto tCcA_warp = tiled_mma.get_thread_slice(warp_idx * WaveSize).partition_A(
          make_identity_tensor(Shape<Int<BM>, _64>{}));
      auto consume = [&](auto begin, auto end, auto half, auto const& tCrB) {
        constexpr int Begin = decltype(begin)::value;
        constexpr int End = decltype(end)::value;
        for_each(make_seq<End - Begin>{}, [&](auto panel) {
          constexpr int m = Begin + decltype(panel)::value;
          auto compute_panel = [&] {
            for_each(make_seq<decltype(size<1>(tCrB))::value>{}, [&](auto n) {
              for_each(make_seq<2>{}, [&](auto k) {
                hute::gemm(tiled_mma, tCrA(_, Int<m>{}, k),
                           tCrB(_, n, Int<2 * decltype(half)::value +
                                          decltype(k)::value>{}),
                           accum(_, Int<m>{}, n));
              });
            });
          };
          if constexpr (WM == 1) {
            // A Compute work always has a valid first row. Other M16 owners
            // test their compile-time row origin against a scalar count.
            if (m == 0 || m * 16 < valid_rows) compute_panel();
          } else {
            int const row = get<0>(tCcA_warp(_0{}, Int<m>{}, _0{}));
            if (row < valid_rows) compute_panel();
          }
        });
      };

      auto step = [&](int window, auto stage, auto const& current_b,
                      auto const& current_copy, auto const& next_copy) {
        constexpr auto next_stage = Int<1 - decltype(stage)::value>{};
        bool const has_next = window + 1 < windows;
        if (has_next) issue_a(window + 1, next_stage);
        asyncmark();
        if constexpr (!PrefetchBWindow) issue_b(window, _1{}, current_copy);
        read_a(stage, _0{});
        wait_lgkmcnt<PendingActivePanels>();
        consume(_0{}, Int<FirstActivePanels>{}, _0{}, current_b);
        wait_lgkmcnt<0>();
        consume(Int<FirstActivePanels>{}, Int<ActivePanels>{}, _0{}, current_b);
        read_a(stage, _1{});
        if constexpr (PrefetchBWindow) {
          if (has_next) {
            issue_b(window + 1, _0{}, next_copy);
            issue_b(window + 1, _1{}, next_copy);
          }
        } else {
          // Refill after the last MMA of the first half. An unconditional
          // refill lets the compiler wait for just the second half here.
          issue_b(has_next ? window + 1 : window, _0{}, current_copy);
        }
        wait_lgkmcnt<PendingActivePanels>();
        consume(_0{}, Int<FirstActivePanels>{}, _1{}, current_b);
        wait_lgkmcnt<0>();
        consume(Int<FirstActivePanels>{}, Int<ActivePanels>{}, _1{}, current_b);
        // Publish next-stage A before switching LDS slots.
        wait_asyncmark<0>();
        s_barrier();
      };

      issue_a(0, _0{});
      asyncmark();
      issue_b(0, _0{}, tCrB_copy_view);
      if constexpr (PrefetchBWindow) issue_b(0, _1{}, tCrB_copy_view);
      wait_asyncmark<0>();
      s_barrier();
      if constexpr (PrefetchBWindow) {
        auto tCrB_next = thr_mma.make_fragment_B(thr_mma.partition_B(cB_register_order));
        auto tCrB_next_copy = gmem_thr_copy_b.retile_D(tCrB_next);
  #pragma unroll 1
        for (int window = 0; window < windows; window += 2) {
          step(window, _0{}, tCrB, tCrB_copy_view, tCrB_next_copy);
          if (window + 1 < windows)
            step(window + 1, _1{}, tCrB_next, tCrB_next_copy, tCrB_copy_view);
        }
      } else {
  #pragma unroll 1
        for (int window = 0; window < windows; window += 2) {
          step(window, _0{}, tCrB, tCrB_copy_view, tCrB_copy_view);
          if (window + 1 < windows)
            step(window + 1, _1{}, tCrB, tCrB_copy_view, tCrB_copy_view);
        }
      }
    };
    if constexpr (WM == 1) {
      if (valid_rows <= 16 * (1)) {
        run_pipeline(Int<1>{});
      } else {
        run_pipeline(Int<M16PerWarp>{});
      }
    } else {
      run_pipeline(Int<M16PerWarp>{});
    }
  }

 private:
  InputBinding input_binding_;
};

}  // namespace hytlass::gemm::collective
