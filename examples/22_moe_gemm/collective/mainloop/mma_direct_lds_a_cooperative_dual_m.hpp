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
        hytlass::example::moe::collective::KernelDirectLdsACooperativeDualM>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA_,hute::identity> && hute::is_same_v<TransformB_,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelDirectLdsACooperativeDualM;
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
  static constexpr bool kSkipEmptyRows = true;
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
  // Process BK / WindowK K128 windows per tile. The absolute window index
  // selects the LDS stage.
  static constexpr int WindowK = 128;
  static constexpr int WaveSize = 64;
  static constexpr int LoaderWarps = 4;
  static constexpr int LoadersPerK64 = LoaderWarps / 2;
  static constexpr int Warps = hute::size(TiledMma{}) / WaveSize;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  static constexpr int WM = hute::size<1>(WarpLayout{});
  static constexpr int WN = hute::size<2>(WarpLayout{});
  static constexpr int M16Tiles = BM / 16;
  static constexpr int MWindows = 2;
  static constexpr int M16PerWarp = M16Tiles / (WM * MWindows);
  static constexpr int FirstPanels = M16PerWarp / 2;
  static constexpr int PendingPanels = M16PerWarp - FirstPanels;
  static_assert(Stages == 2 && BK % WindowK == 0,
                "The cooperative pipeline owns two K128 stages.");
  static_assert(WM > 0 && WN > 0 && Warps >= LoaderWarps &&
                    BM % (16 * WM * 2) == 0 && M16PerWarp > 0,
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

  static constexpr int WindowsPerTile = BK / WindowK;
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
      // Bound the largest signed byte product for nonsaturating I32 MMA.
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
      auto tCcA = thr_mma.partition_A(cA_register_order);
      // The owning A fragment covers one window. The C partition retains
      // the full tile and consumes both windows with the same B packet.
      auto tCrA = thr_mma.make_fragment_A(local_tile(
          tCcA, make_shape(size<0>(tCcA), Int<M16PerWarp>{}, size<2>(tCcA)),
          make_coord(_0{}, _0{}, _0{})));
      HUTE_STATIC_ASSERT_V(size<1>(tCrA) == Int<M16PerWarp>{});
      auto tCrB0 = thr_mma.make_fragment_B(thr_mma.partition_B(cB_register_order));
      auto tCrB1 = thr_mma.make_fragment_B(thr_mma.partition_B(cB_register_order));
      GmemTiledCopyA gmem_tiled_copy_a;
      GmemTiledCopyB gmem_tiled_copy_b;
      using AThrID = typename GmemTiledCopyA::AtomThrID;
      auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(
          RowDirectToLds ? warp_idx * WaveSize + int(AThrID{}(lane_idx)) : lane_idx);
      auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
      auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
      auto thr_copy_A = s2r_tiled_copy_a.get_slice(thread_idx);
      auto tCrA_copy_view = thr_copy_A.retile_D(tCrA);
      auto tCrB0_copy_view = gmem_thr_copy_b.retile_D(tCrB0);
      auto tCrB1_copy_view = gmem_thr_copy_b.retile_D(tCrB1);
      auto cB = local_tile(
          make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
          Shape<Int<BN>, Int<WindowK>>{}, make_coord(_0{}, _));
      // Retain the bound K128 views and group their outer mode into the
      // logical BK iterations. Stage parity follows the absolute micro index.
      auto split_k = [](auto const& tensor) {
        if constexpr (WindowsPerTile == 1) {
          return tensor;
        } else {
          return logical_divide(tensor, make_tile(_, _, Int<WindowsPerTile>{}));
        }
      };
      auto window_coord = [](int window) {
        if constexpr (WindowsPerTile == 1) {
          return make_coord(_, _, window);
        } else {
          return make_coord(_, _, make_coord(window % WindowsPerTile,
                                             window / WindowsPerTile));
        }
      };
      auto gA_windows = split_k(gA);
      auto gB_windows = split_k(gB);
      auto cB_windows = split_k(cB);
      auto tBgB = gmem_thr_copy_b.partition_S(gB);
      auto tBcB = gmem_thr_copy_b.partition_S(cB);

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
            return gA_windows(window_coord(window));
          } else {
            // The K-window stride is uniform across all lanes. Retain the
            // warp's vector addresses when advancing the scalar byte offset.
            return uniform_slice_mubuf(gA_windows, window_coord(window));
          }
        }();
        if constexpr (RowDirectToLds) {
          // Four warps each own a contiguous M64 slab. Each lane supplies the
          // same K16 chunk to all eight M8 groups in that slab.
          if (warp_idx * (BM / LoaderWarps) >= valid_rows) return;
          using CopyAtomA = typename GmemTiledCopyA::Copy_Atom;
          auto flat = [](auto const& tensor) {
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
              // Invalid lanes still issue with full EXEC and zero fill.
              copy(gmem_tiled_copy_a.with(
                       MubufTransactionMask<TransactionsPerCopyA>{
                           valid ? AllTransactions : 0u}),
                   tAgA(_, _0{}, _0{}), tAsA(_, _0{}, _0{}));
            } else {
              // Advancing an M16 panel within this half adds 16*lda in global
              // and 1024 bytes to the physical LDS panel base.
              copy(gmem_tiled_copy_a, tAgA(_, _0{}, _0{}), tAsA(_, _0{}, _0{}));
            }
          });
        }
      };
      auto issue_b = [&](int window, auto& tCrB_copy_view) {
        if constexpr (Guarded) {
          auto tBgB_window = [&] {
            if constexpr (WindowsPerTile == 1) {
              return tBgB(_, _, _, window);
            } else {
              return gmem_thr_copy_b.partition_S(
                  gB_windows(window_coord(window)));
            }
          }();
          auto tBgB_transactions = group_modes<1, 3>(tBgB_window);
          auto tCrB_transactions = group_modes<1, 3>(tCrB_copy_view);
          auto tBcB_window = [&] {
            if constexpr (WindowsPerTile == 1) {
              return tBcB(_, _, _, window);
            } else {
              return gmem_thr_copy_b.partition_S(
                  cB_windows(window_coord(window)));
            }
          }();
          auto tBcB_transactions = group_modes<1, 3>(tBcB_window);
          for_each(make_seq<decltype(size<1>(tCrB_transactions))::value>{},
                   [&](auto transaction) {
                     auto coord = tBcB_transactions(_0{}, transaction);
                     bool const valid = get<0>(coord) < work.valid_cols &&
                                        get<1>(coord) + TransactionB <=
                                            logical_k;
                     copy(gmem_tiled_copy_b.with(
                              MubufTransactionMask<1>{valid ? 1u : 0u}),
                          tBgB_transactions(_, transaction),
                          tCrB_transactions(_, transaction));
                   });
        } else {
          auto tBgB_window = [&] {
            if constexpr (WindowsPerTile == 1) {
              return uniform_slice_mubuf(tBgB, make_coord(_, _, _, window));
            } else {
              return gmem_thr_copy_b.partition_S(
                  uniform_slice_mubuf(gB_windows, window_coord(window)));
            }
          }();
          copy(gmem_tiled_copy_b, tBgB_window, tCrB_copy_view);
        }
      };
      auto read_a = [&](auto stage, auto half, auto m_window, auto count) {
        auto sA = local_tile(stage_a(stage), Shape<Int<BM>, _64>{},
                              make_coord(_0{}, half));
        auto tCsA = thr_copy_A.partition_S(sA);
        // One DS128 per M16, in prefix/suffix order for the partial wait.
        for_each(make_seq<decltype(count)::value>{}, [&](auto panel) {
          constexpr int m = decltype(m_window)::value * M16PerWarp +
                            decltype(panel)::value;
          copy(s2r_tiled_copy_a, tCsA(_, Int<m>{}, _0{}),
               tCrA_copy_view(_, panel, _0{}));
        });
      };
      auto tCcA_warp = tiled_mma.get_thread_slice(warp_idx * WaveSize).partition_A(
          make_identity_tensor(Shape<Int<BM>, _64>{}));
      auto consume = [&](auto begin, auto end, auto half, auto m_window,
                         auto const& tCrB) {
        constexpr int Begin = decltype(begin)::value;
        constexpr int End = decltype(end)::value;
        for_each(make_seq<End - Begin>{}, [&](auto panel) {
          constexpr int local_m = Begin + decltype(panel)::value;
          constexpr int m = decltype(m_window)::value * M16PerWarp + local_m;
          auto compute_panel = [&] {
            for_each(make_seq<decltype(size<1>(tCrB))::value>{}, [&](auto n) {
              for_each(make_seq<2>{}, [&](auto k) {
                hute::gemm(tiled_mma, tCrA(_, Int<local_m>{}, k),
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

      issue_a(0, _0{});
      asyncmark();
      issue_b(0, tCrB0_copy_view);
      wait_asyncmark<0>();
      s_barrier();
      auto step = [&](int window, auto stage, auto const& tCrB,
                      auto& tCrB_next_copy_view) {
        constexpr auto next_stage = Int<1 - decltype(stage)::value>{};
        bool const has_next = window + 1 < windows;
        if (has_next) {
          issue_a(window + 1, next_stage);
          asyncmark();
        }
        for_each(make_seq<2>{}, [&](auto half) {
          for_each(make_seq<MWindows>{}, [&](auto m_window) {
            if constexpr (PhysicalB::Packed && decltype(half)::value == 1 &&
                          decltype(m_window)::value == 0) {
              if (has_next) issue_b(window + 1, tCrB_next_copy_view);
            }
            constexpr int Remaining =
                ActivePanels - decltype(m_window)::value * M16PerWarp;
            constexpr int ActiveInWindow = Remaining > M16PerWarp ? M16PerWarp : Remaining;
            if constexpr (ActiveInWindow > 0) {
              constexpr int FirstActivePanels = (ActiveInWindow + 1) / 2;
              constexpr int PendingActivePanels = ActiveInWindow - FirstActivePanels;
              auto read_and_consume = [&] {
                read_a(stage, half, m_window, Int<ActiveInWindow>{});
                if constexpr (!PhysicalB::Packed && decltype(half)::value == 1 &&
                              decltype(m_window)::value == 0) {
                  // Finish next-stage A before issuing the B register loads.
                  wait_asyncmark<0>();
                  if (has_next) issue_b(window + 1, tCrB_next_copy_view);
                }
                wait_lgkmcnt<PendingActivePanels>();
                consume(_0{}, Int<FirstActivePanels>{}, half, m_window, tCrB);
                wait_lgkmcnt<0>();
                consume(Int<FirstActivePanels>{}, Int<ActiveInWindow>{}, half,
                        m_window, tCrB);
              };
              if constexpr (PhysicalB::Packed) {
                constexpr int FirstM = decltype(m_window)::value * M16PerWarp;
                if constexpr (WM == 1) {
                  if (FirstM == 0 || FirstM * 16 < valid_rows) read_and_consume();
                } else {
                  int const row = get<0>(tCcA_warp(_0{}, Int<FirstM>{}, _0{}));
                  if (row < valid_rows) read_and_consume();
                }
              } else {
                read_and_consume();
              }
            }
          });
        });
        // Keep the wait on the common path so it post-dominates asyncmark.
        if constexpr (PhysicalB::Packed) wait_asyncmark<0>();
        s_barrier();
      };
  #pragma unroll 1
      for (int window = 0; window < windows; window += 2) {
        step(window, _0{}, tCrB0, tCrB1_copy_view);
        if (window + 1 < windows) {
          step(window + 1, _1{}, tCrB1, tCrB0_copy_view);
        }
      }
    };
    // Packed B retains one full-owner pipeline and skips inactive M windows.
    // This avoids extra register spills from partial-panel accumulator joins.
    if constexpr (WM == 1 && !PhysicalB::Packed) {
      if (valid_rows <= 16 * (1)) {
        run_pipeline(Int<1>{});
      } else if (valid_rows <= 16 * (FirstPanels)) {
        run_pipeline(Int<FirstPanels>{});
      } else if (valid_rows <= 16 * (M16PerWarp)) {
        run_pipeline(Int<M16PerWarp>{});
      } else {
        run_pipeline(Int<M16PerWarp * MWindows>{});
      }
    } else {
      run_pipeline(Int<M16PerWarp * MWindows>{});
    }
  }

 private:
  InputBinding input_binding_;
};

}  // namespace hytlass::gemm::collective
