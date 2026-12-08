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
        hytlass::example::moe::collective::KernelWarpSpecialized>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA_,hute::identity> && hute::is_same_v<TransformB_,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelWarpSpecialized;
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

  static constexpr int ProducerThreads = 256;
  static constexpr int ConsumerThreads = hute::size(TiledMma{});
  static constexpr int kThreadCount = ProducerThreads + ConsumerThreads;
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem> ||
      hytlass::example::moe::detail::is_masked_problem_v<Problem>;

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
  // Producers and consumers process BK / WindowK K128 windows per BK tile.
  static constexpr int WindowK = 128;
  static constexpr int WaveSize = 64;
  static constexpr int LoaderWarps = 4;
  static constexpr int Warps = hute::size(TiledMma{}) / WaveSize;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  static constexpr int WM = hute::size<1>(WarpLayout{});
  static constexpr int WN = hute::size<2>(WarpLayout{});
  static constexpr int M16Tiles = BM / 16;
  static constexpr int M16PerWarp = M16Tiles / WM;
  static constexpr int FirstPanels = M16PerWarp / 2;
  static constexpr int PendingPanels = M16PerWarp - FirstPanels;
  static_assert(Stages == 2 && BK % WindowK == 0 && WM > 0 && WN > 0 &&
                    WN % 2 == 0 && BM % (16 * WM) == 0 && M16PerWarp > 0 &&
                    ProducerThreads + ConsumerThreads <= 1024,
                "Two K128 slots and two complete N roles must fit one CTA.");
  static constexpr int AStageElements = BM * WindowK;
  using GmemCopyOpA = typename GmemTiledCopyA::Traits::CopyOp;
  static constexpr int TransactionsPerCopyA = GmemCopyOpA::kTransactionCount;
  static constexpr int TransactionA =
      GmemCopyOpA::kTransactionBytes / sizeof(ElementA);
  static constexpr int TransactionB = GmemTiledCopyB::NumValSrc;
  static constexpr bool SignedInt8 = hute::is_same_v<ElementAccumulator, int32_t>;
  using NativeB16 = hute::BUFFER_LOAD<hute::uint128_t, hute::uint32x4_t>;
  static constexpr bool NativeInt8UnalignedLdB = [] {
    if constexpr (!PhysicalB::Packed && SignedInt8 &&
                  hute::is_same_v<ElementB, int8_t> &&
                  hute::is_same_v<typename GmemTiledCopyB::Traits::CopyOp,
                                  NativeB16>) {
      using Atom = hute::Copy_Atom<NativeB16, ElementB>;
      using MappedCopy = decltype(hute::make_tiled_copy_B_atom(Atom{}, TiledMma{}));
      return hute::is_same_v<GmemTiledCopyB, MappedCopy>;
    } else {
      return false;
    }
  }();
  using WindowShape = hute::Shape<hute::Int<BM>, hute::Int<BN>, hute::_128>;
  // A stage: whole K128 rows with row-swizzled 16-byte chunks. Each loader
  // warp moves its BM / 4 contiguous rows as one sequence of 1 KiB DirectToLds
  // transactions (eight complete rows each).
  static constexpr int RowsPerLoader = BM / LoaderWarps;

  static_assert(hute::cosize(SmemLayoutA{}) == AStageElements &&
                    TransactionA * sizeof(ElementA) == 16 &&
                    BM == 8 * LoaderWarps * TransactionsPerCopyA &&
                    hute::size(GmemTiledCopyA{}) == ProducerThreads &&
                    GmemTiledCopyA::NumValSrc ==
                        TransactionsPerCopyA * TransactionA &&
                    TransactionB > 0 && 16 % TransactionB == 0,
                "A loader copies one complete sequence per window.");
  static_assert(
      hytlass::example::moe::detail::has_loader_row_mapping<
          GmemTiledCopyA, BM, WindowK, LoaderWarps, WaveSize>(
          hute::make_seq<LoaderWarps * TransactionsPerCopyA>{}),
      "WASP A copy must keep each loader warp in its assigned M rows.");

  using InputBinding =
      hytlass::example::moe::detail::CooperativeInputBinding<
          TileShape, ElementA, StrideA, ElementB, StrideB>;

  HUTE_HOST_DEVICE static bool b_strides_compatible(StrideB const& stride) {
    if (PhysicalB::expert_stride(stride) % TransactionB) return false;
    if constexpr (!PhysicalB::Packed && !NativeInt8UnalignedLdB) {
      return hute::get<0>(stride) % TransactionB == 0;
    }
    return true;
  }

 public:
  struct alignas(16) SharedStorage {
    ElementA smem_a[Stages * AStageElements];
  };

  using Arguments = typename InputBinding::Arguments;
  using Params = typename InputBinding::Params;
  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& params,
                               hytlass::example::moe::kernel::WorkTile const& work) {
    if constexpr (SignedInt8 && PhysicalB::Packed) {
      // Use a 128-byte swizzle stride for packed INT8 B.
      auto control = hute::make_mubuf_copy_control(is_regular_access_problem(problem, params), 128);
      return input_binding_.make_inputs(problem, params, work, control);
    } else {
      return input_binding_.make_inputs(problem, params, work);
    }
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
  // Returns the retired LDS stage after the final mainloop arrivals.
  // The delayed second-half MMA uses register operands.
  HUTE_DEVICE static auto get_retired_output_storage(
      SharedStorage& storage, int64_t logical_k) {
    using namespace hute;
    int const windows = int(ceil_div(uint64_t(logical_k), uint64_t(WindowK)));
    auto* bytes = reinterpret_cast<uint8_t*>(storage.smem_a);
    return make_tensor(make_smem_ptr(bytes + (windows & 1) * AStageElements),
                        Layout<Int<AStageElements>>{});
  }

 private:
  using ARegisters = decltype(hute::make_tensor(
      hute::counting_iterator<int>{0},
      hute::make_layout(hute::Shape<hute::Int<BM>, hute::_64>{},
                        hute::LayoutRight{})));
  using BRegisters = decltype(hute::make_tensor(
      hute::counting_iterator<int>{0},
      hute::make_layout(hute::Shape<hute::Int<BN>, hute::_128>{},
                        hute::LayoutRight{})));
  using ALogicalFragment =
      decltype(TiledMma{}.get_thread_slice(0).make_fragment_A(
          TiledMma{}.get_thread_slice(0).partition_A(ARegisters{})));
  using AFragmentLayout = typename ALogicalFragment::layout_type;
  static constexpr int ARegisterBytes = hute::cosize_v<AFragmentLayout>;
  // Store one K64 A window as words until the delayed second-half MMA.
  // The recast view preserves its layout and byte encoding.
  using AWordStorage = decltype(hute::make_tensor<uint32_t>(
      hute::Layout<hute::Int<ARegisterBytes / sizeof(uint32_t)>>{}));
  using AFragment = decltype(hute::make_tensor(
      hute::recast<ElementA>(hute::declval<AWordStorage&>()).data(),
      AFragmentLayout{}));
  using BFragment = decltype(TiledMma{}.get_thread_slice(0).make_fragment_B(
      TiledMma{}.get_thread_slice(0).partition_B(BRegisters{})));

 public:
  struct ProducerState {
    int windows = 0;
  };
  // One K128 B fragment. Each K64 half is refilled for the next window as
  // soon as its own MMAs have issued, so B costs one window of registers
  // while every half still has about one window of load latency.
  struct ConsumerState {
    AWordStorage a_words;
    BFragment b;
    int windows = 0;
  };
  HUTE_DEVICE static AFragment make_a_fragment(ConsumerState& state) {
    auto bytes = hute::recast<ElementA>(state.a_words);
    return hute::make_tensor(bytes.data(), AFragmentLayout{});
  }
  HUTE_DEVICE static void initialize_pipeline(SharedStorage&,
                                              int cta_thread_idx) {
    // Every work starts from fresh role state. The preceding full-CTA
    // retirement has completed prior output/scheduler transactions.
    (void)cta_thread_idx;
    hute::wait_vmcnt<0>();
    hute::wait_lgkmcnt<0>();
  }
  template <class Problem>
  static hytlass::Status can_implement(Problem const& p, Arguments const& a) {
    if constexpr (SignedInt8) {
      constexpr int MaxK = std::numeric_limits<int32_t>::max() / (128 * 128);
      if (p.k > MaxK) return hytlass::Status::kErrorNotSupported;
    }
    return InputBinding::template can_implement<TransactionA, TransactionB>(p, a);
  }
  template <class ProblemShape>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(ProblemShape const& problem,
                                                        Params const& p) {
    return problem.k % WindowK == 0 && problem.n % BN == 0 &&
           b_strides_compatible(p.dB);
  }
  template <hytlass::example::moe::kernel::OperandPath Path, class TensorA>
  HUTE_DEVICE void producer(TensorA const& gA_bk, hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count, int cta_thread_idx,
                            ProducerState& state,
                            SharedStorage& shared_storage) {
    using namespace hute;
    constexpr bool Guarded =
        Path == hytlass::example::moe::kernel::OperandPath::GuardedAccess;

    MubufCopyControl a_control{};
    if constexpr (SignedInt8 && !Guarded) {
      uint32_t const lda = uint32_t(stride<0>(gA_bk));
      bool const swizzle = lda <= MubufSrsrc::kCacheSwizzleStrideMask &&
          ((lda & (lda - 1)) == 0 || (lda & WindowK) == 0);
      a_control = make_mubuf_copy_control(swizzle, lda);
    }
    auto a_bound = input_binding_.bind_cta_a(
        gA_bk, int(work.valid_rows), logical_k, a_control);
    auto gA = local_tile(group_modes<1, 3>(a_bound),
                          Shape<Int<BM>, Int<WindowK>>{}, make_coord(_0{}, _));
    int const valid_rows = read_first_active_lane(int(work.valid_rows));
    int const warp_idx = read_first_active_lane(cta_thread_idx / WaveSize);
    int const lane_idx = cta_thread_idx % WaveSize;
    state.windows =
        int(ceil_div(uint64_t(logical_k), uint64_t(WindowK)));
    GmemTiledCopyA gmem_tiled_copy_a;
    using AThrID = typename GmemTiledCopyA::AtomThrID;
    // Each lane writes at byte offset 16 * lane in the LDS transaction.
    auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(
        warp_idx * WaveSize + int(AThrID{}(lane_idx)));
    using GmemCopyAtomA = typename GmemTiledCopyA::Copy_Atom;
    constexpr int SequenceElements = TransactionsPerCopyA * TransactionA;
    auto flat = [](auto&& tensor) {
      return group_modes<0, decltype(rank(tensor))::value>(tensor);
    };
    auto tAcA = flat(gmem_thr_copy_a.partition_S(
        make_identity_tensor(Shape<Int<BM>, Int<WindowK>>{})));
    static_assert(decltype(size(tAcA))::value == SequenceElements,
                  "A loader lane owns exactly one DirectToLds sequence per window.");
    // Transaction i of this lane is one 16-byte K chunk of one row. Rows
    // past the work's valid rows are redirected to descriptor OOB zero-fill.
    uint32_t row_mask = 0;
    for_each(make_seq<TransactionsPerCopyA>{}, [&](auto i) {
      if (get<0>(tAcA(Int<int(i) * TransactionA>{})) < valid_rows)
        row_mask |= 1u << int(i);
    });
    bool const any_rows = warp_idx * RowsPerLoader < valid_rows;
    bool const all_rows = (warp_idx + 1) * RowsPerLoader <= valid_rows;
    constexpr int WindowsPerTile = BK / WindowK;
    auto gA_windows = [&] {
      if constexpr (WindowsPerTile == 1)
        return gA;
      else
        return logical_divide(gA, make_tile(_, _, Int<WindowsPerTile>{}));
    }();
    auto window_coord = [](int window) {
      if constexpr (WindowsPerTile == 1)
        return make_coord(_, _, window);
      else
        return make_coord(
            _, _, make_coord(window % WindowsPerTile, window / WindowsPerTile));
    };
    auto stage_a = [&](int stage) {
      return make_tensor(
          make_smem_ptr(shared_storage.smem_a + stage * AStageElements),
          SmemLayoutA{});
    };
    auto issue_a = [&](int window, int stage) {
      if (warp_idx >= LoaderWarps || !any_rows) return;
      auto tAsA = flat(gmem_thr_copy_a.partition_D(stage_a(stage)));
      if constexpr (Guarded) {
        auto tAgA = flat(gmem_thr_copy_a.partition_S(
            gA_windows(window_coord(window))));
        // Each transaction of a lane holds the same K chunk.
        int64_t const k_begin =
            int64_t(window) * WindowK + get<1>(tAcA(_0{}));
        bool const k_valid = k_begin + TransactionA <= logical_k;
        // Invalid lanes still issue with full EXEC. The mask redirects each
        // invalid transaction to descriptor OOB zero-fill.
        copy(GmemCopyAtomA{}.with(MubufTransactionMask<TransactionsPerCopyA>{
                 k_valid ? row_mask : 0u}),
             tAgA, tAsA);
        asyncmark();
      } else {
        // The K-window stride is uniform across all lanes. Retain the warp's
        // vector addresses when advancing the scalar byte offset.
        auto tAgA = flat(gmem_thr_copy_a.partition_S(
            uniform_slice_mubuf(gA_windows, window_coord(window))));
        if (all_rows)
          copy(GmemCopyAtomA{}, tAgA, tAsA);
        else
          copy(GmemCopyAtomA{}.with(
                   MubufTransactionMask<TransactionsPerCopyA>{row_mask}),
               tAgA, tAsA);
        asyncmark();
      }
    };

    issue_a(0, 0);
    s_barrier();
    wait_asyncmark<0>();
    s_barrier();
#pragma unroll 1
    for (int window = 1; window < state.windows; ++window) {
      issue_a(window, window & 1);
      s_barrier();
      wait_asyncmark<0>();
      s_barrier();
    }
  }
  HUTE_DEVICE void producer_tail(ProducerState&, SharedStorage&,
                                 int cta_thread_idx) {
    (void)cta_thread_idx;
    // Retire the unused LDS stage before it is reused.
    hute::s_barrier();
  }
  template <int Half, class Accumulator, class BFragmentType>
  HUTE_DEVICE static void compute_half(Accumulator& accum, AFragment const& a,
                                       BFragmentType const& b) {
    static_assert(Half == 0 || Half == 1);
    using namespace hute;
    TiledMma mma;
    // Every M16 panel issues: rows beyond the work are never stored, and a
    // branch per panel would split the MMA chain.
    for_each(make_seq<M16PerWarp>{}, [&](auto m) {
      for_each(make_seq<decltype(size<1>(b))::value>{}, [&](auto n) {
        for_each(make_seq<2>{}, [&](auto k) {
          hute::gemm(mma, a(_, m, k),
                     b(_, n, Int<2 * Half + decltype(k)::value>{}),
                     accum(_, m, n));
        });
      });
    });
  }
  template <hytlass::example::moe::kernel::OperandPath Path, class Accumulator,
            class TensorB>
  HUTE_DEVICE void consumer(Accumulator& accum, TensorB const& gB_bk,
                            hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count,
                            int cta_thread_idx, ConsumerState& state,
                            SharedStorage& shared_storage) {
    using namespace hute;
    constexpr bool Guarded =
        Path == hytlass::example::moe::kernel::OperandPath::GuardedAccess;

    auto gB = local_tile(group_modes<1, 3>(gB_bk),
                          Shape<Int<BN>, Int<WindowK>>{}, make_coord(_0{}, _));
    int const thread_idx = cta_thread_idx - ProducerThreads;
    int const warp_idx = read_first_active_lane(thread_idx / WaveSize);
    bool const prime = warp_idx >= ConsumerThreads / WaveSize / 2;
    state.windows =
        int(ceil_div(uint64_t(logical_k), uint64_t(WindowK)));
    TiledMma tiled_mma;
    auto tCrA = make_a_fragment(state);
    auto& tCrB = state.b;
    GmemTiledCopyB gmem_tiled_copy_b;
    auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
    auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
    auto thr_copy_A = s2r_tiled_copy_a.get_slice(thread_idx);
    auto tCrA_copy_view = thr_copy_A.retile_D(tCrA);
    auto tCrB_copy_view = gmem_thr_copy_b.retile_D(tCrB);
    auto cB = local_tile(
        make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
        Shape<Int<BN>, Int<WindowK>>{}, make_coord(_0{}, _));
    constexpr int WindowsPerTile = BK / WindowK;
    auto split_k = [](auto const& tensor) {
      if constexpr (WindowsPerTile == 1)
        return tensor;
      else
        return logical_divide(tensor, make_tile(_, _, Int<WindowsPerTile>{}));
    };
    auto window_coord = [](int window) {
      if constexpr (WindowsPerTile == 1)
        return make_coord(_, _, window);
      else
        return make_coord(
            _, _, make_coord(window % WindowsPerTile, window / WindowsPerTile));
    };
    auto gB_windows = split_k(gB);
    auto tBgB = gmem_thr_copy_b.partition_S(gB);
    auto tBcB = gmem_thr_copy_b.partition_S(cB);
    // The B copy partition is (transaction, N pair, K64 half).
    static_assert(decltype(rank(tCrB_copy_view))::value == 3 &&
                      decltype(size<2>(tCrB_copy_view))::value == 2,
                  "The B copy view must expose its two K64 halves.");
    auto issue_b = [&](int window, auto half) {
      if constexpr (Guarded) {
        auto source = tBgB(_, _, half, window);
        auto coordinates = tBcB(_, _, half, window);
        auto target = tCrB_copy_view(_, _, half);
        for_each(make_seq<decltype(size<1>(target))::value>{}, [&](auto transaction) {
          auto coord = coordinates(_0{}, transaction);
          bool const valid = get<0>(coord) < work.valid_cols &&
                             get<1>(coord) + TransactionB <= logical_k;
          copy(gmem_tiled_copy_b.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
               source(_, transaction), target(_, transaction));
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
        auto source = tBgB_window(_, _, half);
        auto target = tCrB_copy_view(_, _, half);
        copy(gmem_tiled_copy_b, source, target);
      }
    };
    auto read_a = [&](auto stage, auto half) {
      auto sA = make_tensor(
          make_smem_ptr(shared_storage.smem_a + int(stage) * AStageElements),
          SmemLayoutA{});
      auto half_A =
          local_tile(sA, Shape<Int<BM>, _64>{}, make_coord(_0{}, half));
      auto tCsA = thr_copy_A.partition_S(half_A);
      copy(s2r_tiled_copy_a, tCsA, tCrA_copy_view);
    };
    issue_b(0, _0{});
    issue_b(0, _1{});
    s_barrier();
    s_barrier();
    int const last = state.windows - 1;
    // The final refill repeats the last window, so every load is issued
    // unconditionally; it is never consumed.
    auto following = [&](int window) {
      return window < last ? window + 1 : last;
    };
    // A B half refill reuses the registers its MMAs just read; keep it below
    // them so both share one register set.
    auto retire = [] {
      hute::scheduler_barrier();
    };
    // Every window issues its B loads in a fixed half order, so each wait
    // covers exactly the half that an MMA reads.
    auto step = [&](int window, auto stage, auto prime_role, auto first, auto final) {
      constexpr bool Prime = decltype(prime_role)::value;
      constexpr bool First = decltype(first)::value;
      constexpr bool Final = decltype(final)::value;
      if constexpr (Prime) {
        // Finish the previous window's second half before refilling B.
        wait_lgkmcnt<0>();
        if constexpr (!First) {
          if (window != 0) {
            // A fixed second window still has the initial B1 fragment.
            compute_half<1>(accum, tCrA, tCrB);
          }
          retire();
          issue_b(window, _1{});
        }
      }
      read_a(stage, _0{});
      if constexpr (Prime) s_barrier();
      wait_lgkmcnt<0>();
      compute_half<0>(accum, tCrA, tCrB);
      retire();
      if constexpr (!Final) {
        if constexpr (First) issue_b(1, _0{});
        else issue_b(following(window), _0{});
      }
      if constexpr (!Prime) s_barrier();
      read_a(stage, _1{});
      if constexpr (!Prime) {
        wait_lgkmcnt<0>();
        compute_half<1>(accum, tCrA, tCrB);
        retire();
        if constexpr (!Final) {
          if constexpr (First) issue_b(1, _1{});
          else issue_b(following(window), _1{});
        }
      }
      s_barrier();
    };
    auto run = [&](auto prime_role) {
      if constexpr (Guarded) {
#pragma unroll 1
        for (int window = 0; window < state.windows; ++window) {
          step(window, window & 1, prime_role, false_type{}, false_type{});
        }
      } else {
        // Constant stage bases let A reads use immediate LDS offsets.
#pragma unroll 1
        for (int window = 0; window < state.windows; window += 2) {
          step(window, _0{}, prime_role, false_type{}, false_type{});
          if (window + 1 < state.windows) {
            step(window + 1, _1{}, prime_role, false_type{}, false_type{});
          }
        }
      }
    };
    if constexpr (!Guarded && (!PhysicalB::Packed || SignedInt8)) {
      if (state.windows == 1) [[unlikely]] {
        if (prime)
          step(0, _0{}, true_type{}, true_type{}, true_type{});
        else
          step(0, _0{}, false_type{}, true_type{}, true_type{});
        return;
      }
      if (state.windows == 2) [[unlikely]] {
        auto run_two = [&](auto prime_role) {
          step(0, _0{}, prime_role, true_type{}, false_type{});
          step(1, _1{}, prime_role, false_type{}, true_type{});
        };
        if (prime)
          run_two(true_type{});
        else
          run_two(false_type{});
        return;
      }
    }
    if (prime)
      run(true_type{});
    else
      run(false_type{});
  }
  template <class Accumulator>
  HUTE_DEVICE void consumer_tail(Accumulator& accum, ConsumerState& state,
                                 SharedStorage&, int cta_thread_idx) {
    int const thread_idx = cta_thread_idx - ProducerThreads;
    int const warp_idx = hute::read_first_active_lane(thread_idx / WaveSize);
    if (warp_idx >= ConsumerThreads / WaveSize / 2) {
      // Finish the last window's delayed second-half MMA.
      auto a = make_a_fragment(state);
      hute::wait_lgkmcnt<0>();
      compute_half<1>(accum, a, state.b);
    }
    // The final two loop arrivals already match producer_tail and the
    // scale-publish arrival. No extra CTA barrier belongs in this tail.
  }
 private:
  InputBinding input_binding_;
};

}  // namespace hytlass::gemm::collective
