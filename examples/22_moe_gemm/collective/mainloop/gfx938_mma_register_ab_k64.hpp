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



#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "../../moe_problem_shape.hpp"
#include "../../layout/moe_weight.hpp"
#include "../dispatch_policy.hpp"
#include "input_binding.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/algorithm/functional.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/copy_srsrc.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/arch/util.hpp"
#include "hute/atom/copy_traits_gfx938.hpp"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hute/tensor.hpp"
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
        hytlass::example::moe::collective::KernelRegisterABK64>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomA_,void> && hute::is_same_v<SmemCopyAtomA_,void>,
                "This register mainloop has no A shared-memory operand slots.");
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA_,hute::identity> && hute::is_same_v<TransformB_,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelRegisterABK64;
  using DispatchPolicy =
      hytlass::example::moe::collective::MainloopDispatch<
          Stages, hytlass::arch::Gfx938, ClusterShape_, Schedule>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using ElementB = ElementB_;
  using StrideA = StrideA_;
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

  // Borrow A, B, and metadata read-only for the run. They must not alias
  // D's write set. Each warp owns its operands and accumulators.
  // Its lane exchanges stay within the warp and explicitly retire before MMA.
  static constexpr bool kWorkIsWarpIndependent = true;

 private:
  using GmemTiledCopyA = typename GmemTiledCopyA_::RawCopy;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  // The supplied copies carry the Builder's Alignment choice: one transaction
  // is NumValSrc byte elements. Legality and predicates use these widths.
  static constexpr int ATransactionBytes = GmemTiledCopyA::NumValSrc;
  static constexpr int BTransactionBytes = GmemTiledCopyB::NumValSrc;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  using R2RTiledCopyA = typename GmemTiledCopyA_::ShuffleCopy;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // Regular expands each BK tile into BK / 64 K64 groups. Guarded
  // accesses in the last group use logical_k.
  static constexpr int WM = hute::size<1>(WarpLayout{});
  static constexpr int WN = hute::size<2>(WarpLayout{});
  static constexpr int MmaMRepeats = BM / (16 * WM);
  static constexpr int MmaNRepeats = BN / (16 * WN);
  using MmaPartitionShapeB = decltype(hute::partition_shape_B(
      TiledMma{}, hute::Shape<hute::Int<BN>, hute::_64>{}));
  static_assert(hute::size(MmaPartitionShapeB{}) % BTransactionBytes == 0,
                "RegisterK64 B fragment must contain whole transactions.");
  // Each lane reads one K16 interval of A per M16 repetition.
  static constexpr int ALoadsPerM16 = 16 / ATransactionBytes;
  // A BK tile is BK/64 consecutive K64 groups. The two register slots, the
  // Mainloop schedule and its waits stay per K64 group for every BK, so the
  // operand views are tiled by K64; BK64 keeps the supplied TileShape itself.
  static_assert(BM > 0 && BN > 0 && BK > 0 && BK % 64 == 0 &&
                    Stages == 2,
                "Register AB requires positive tiles and two K64 slots.");
  static_assert(ATransactionBytes > 0 && 16 % ATransactionBytes == 0 &&
                    BTransactionBytes > 0 && 16 % BTransactionBytes == 0,
                "Register copies must divide each lane's K16 interval.");
  static constexpr int K64GroupsPerTile = BK / 64;
  using K64TileShape = hute::conditional_t<
      BK == 64, TileShape, hute::Shape<hute::Int<BM>, hute::Int<BN>, hute::_64>>;

  using EffectiveStrideA = decltype(hute::make_stride(
      hute::get<0>(StrideA{}), hute::get<1>(StrideA{}), int64_t{}));

 public:
  struct SharedStorage {};
  struct Arguments {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
  };
  struct Params {
    ElementA const* ptr_A;
    EffectiveStrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    uint32_t a_srsrc_extent_bytes;
    uint32_t b_srsrc_extent_bytes;
  };

  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                       Arguments const& args) {
    using hute::get;
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    auto const misaligned = hytlass::Status::kErrorMisalignedOperand;
    auto const unsupported = hytlass::Status::kErrorNotSupported;
    if (problem.groups() <= 0 || problem.n <= 0 || problem.k <= 0)
      return invalid;
    if constexpr (std::is_same_v<ElementAccumulator, int32_t>) {
      // The signed MMAC has clamp disabled. Bound every partial sum for
      // the full I8 input range, whose largest product is (-128)*(-128).
      constexpr int MaxK = std::numeric_limits<int32_t>::max() / (128 * 128);
      if (problem.k > MaxK) return unsupported;
    }
    if (!args.ptr_B || PhysicalB::expert_stride(args.dB) < 0) return invalid;
    // Every A/B transaction is legal and lies wholly inside or outside K:
    // bases, strides and K are multiples of the transaction width selected
    // from AlignmentA/B, which is also the guard predicate granularity.
    if (problem.k % ATransactionBytes || problem.k % BTransactionBytes ||
        uintptr_t(args.ptr_B) % BTransactionBytes ||
        (problem.groups() > 1 &&
         PhysicalB::expert_stride(args.dB) % BTransactionBytes))
      return misaligned;
    if constexpr (!PhysicalB::Packed) {
      if (get<0>(args.dB) < problem.k || get<1>(args.dB) != 1)
        return invalid;
      if (problem.n > 1 && get<0>(args.dB) % BTransactionBytes)
        return misaligned;
    }
    StrideB physical;
    int64_t b_span = 0;
    if (!PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                   b_span))
      return invalid;
    constexpr uint64_t max_base = hute::MubufSrsrc::kMaxBaseAddressBytes;
    constexpr uint64_t max_extent = hute::MubufSrsrc::kMaxExtentBytes;
    uint64_t const b_base = uintptr_t(args.ptr_B);
    if (uint64_t(b_span) > max_extent || b_base > max_base ||
        uint64_t(b_span) > max_base - b_base + 1)
      return unsupported;
    if (problem.groups() > 1 &&
        uint64_t(PhysicalB::expert_stride(physical)) >
            (max_base - b_base + 1 - uint64_t(b_span)) /
                uint64_t(problem.groups() - 1))
      return unsupported;
    if (problem.total_valid_rows == 0) return hytlass::Status::kSuccess;
    if (!args.ptr_A || problem.maximum_capacity() <= 0 ||
        get<0>(args.dA) < problem.k || get<1>(args.dA) != 1 ||
        (hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> && get<2>(args.dA) < 0))
      return invalid;
    if (uintptr_t(args.ptr_A) % ATransactionBytes ||
        get<0>(args.dA) % ATransactionBytes ||
        (hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> && problem.groups() > 1 &&
         get<2>(args.dA) % ATransactionBytes))
      return misaligned;
    uint64_t const lda = uint64_t(get<0>(args.dA));
    uint64_t const rows = uint64_t(problem.maximum_group_capacity());
    uint64_t const k = uint64_t(problem.k);
    uint64_t const a_base = uintptr_t(args.ptr_A);
    if (k > max_extent || rows - 1 > (max_extent - k) / lda)
      return unsupported;
    if (!hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> && regular_shape_matches(problem, physical)) {
      // Regular issues full M tiles. Bound every offset, including OOB
      // offsets, so it cannot wrap back into the segment. Guarded filters
      // invalid transactions individually.
      uint64_t const last_row = ((rows - 1) / BM + 1) * BM - 1;
      if (last_row > (max_extent - k) / lda) return unsupported;
    }
    uint64_t const global_rows = uint64_t(problem.maximum_capacity());
    if (a_base > max_base || k > max_base - a_base + 1 ||
        global_rows - 1 > (max_base - a_base + 1 - k) / lda)
      return unsupported;
    uint64_t const span = (global_rows - 1) * lda + k;
    if (a_base > max_base || span > max_base - a_base + 1)
      return unsupported;
    if (hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> && problem.groups() > 1 &&
        uint64_t(get<2>(args.dA)) >
            (max_base - a_base + 1 - span) / uint64_t(problem.groups() - 1))
      return unsupported;
    return hytlass::Status::kSuccess;
  }

  template <class Problem>
  HUTE_HOST_DEVICE static bool regular_shape_matches(Problem const& problem,
                                    StrideB const& physical) {
    if constexpr (PhysicalB::Packed) {
      return (!hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> || problem.maximum_capacity() % BM == 0) &&
             problem.n % BN == 0 &&
             problem.k % 64 == 0 && physical.n == problem.n &&
             physical.k == problem.k;
    } else {
      return (!hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> || problem.maximum_capacity() % BM == 0) &&
             problem.n % BN == 0 &&
             problem.k % 64 == 0;
    }
  }
  template <class Problem>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(Problem const& problem,
                                        Params const& params) {
    return regular_shape_matches(problem, params.dB);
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
                                        Arguments const& args, void*) {
    StrideB physical;
    int64_t b_span = 0;
    (void)PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                   b_span);
    uint32_t a_span = 0;
    if (problem.total_valid_rows != 0 && hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)>)
      a_span = uint32_t((problem.maximum_capacity() - 1) *
                            hute::get<0>(args.dA) +
                        problem.k);
    auto effective_dA = hute::make_stride(
        hute::get<0>(args.dA), hute::get<1>(args.dA),
        hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> ? int64_t(hute::get<2>(args.dA)) : int64_t(0));
    return {args.ptr_A, effective_dA, args.ptr_B, physical, a_span,
            uint32_t(b_span)};
  }

  // Both logical views begin at the expert origin.
  // The Kernel slices BK tiles; execution derives its internal K64 windows.
  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& params,
                               hytlass::example::moe::kernel::WorkTile const& work) {
    using namespace hute;
    auto ptr_a = params.ptr_A + hytlass::example::moe::detail::expert_a_offset<Problem>(
        get<0>(params.dA), get<2>(params.dA), work);
    uint32_t a_extent;
    if constexpr (hytlass::example::moe::detail::is_masked_problem_v<Problem>)
      a_extent = params.a_srsrc_extent_bytes;
    else
      a_extent = uint32_t((work.capacity - 1) * int64_t(get<0>(params.dA)) +
                          problem.k);
    if constexpr (BM > 16) {
      // A partial tile reads its padding M16 blocks as zero from the buffer
      // bound instead of fetching rows whose outputs are never written. The
      // bound lies inside the original extent, so 32-bit arithmetic is exact.
      uint32_t const rows16 = (uint32_t(work.valid_rows) + 15u) & ~15u;
      uint32_t const end_row = uint32_t(work.tile_m) * BM + rows16;
      if (work.valid_rows > 0 && rows16 < uint32_t(BM) &&
          end_row <= uint32_t(work.capacity))
        a_extent = (end_row - 1u) * uint32_t(get<0>(params.dA)) +
                   uint32_t(problem.k);
    }
    // The cooperative MMA work and its expert base/extent are uniform within
    // each warp. Bind that fact once at the descriptor owner, before any
    // tensor borrows it, instead of scalarizing the resource at every load.
    srsrc_a_ = make_mubuf_srsrc(
        read_first_active_lane(ptr_a), read_first_active_lane(a_extent));
    auto mA = make_tensor(
        make_mubuf_ptr<ElementA const>(srsrc_a_),
        make_shape(work.capacity, problem.k),
        make_stride(uint32_t(get<0>(params.dA)), _1{}));
    auto mB = hytlass::example::moe::detail::bind_expert_b<PhysicalB>(
        srsrc_b_, params.ptr_B, problem.n, problem.k, work.expert,
        params.dB, params.b_srsrc_extent_bytes);
    return make_tuple(mA, mB);
  }

  template <hytlass::example::moe::kernel::OperandPath Path, class TensorA,
            class TensorB, class Accumulator>
  HUTE_DEVICE void operator()(Accumulator& accum, TensorA const& gA_bk,
                              TensorB const& gB_bk, hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count, int thread_idx,
                              SharedStorage&) {
    using namespace hute;
    constexpr bool GuardedAccessPath =
        Path == hytlass::example::moe::kernel::OperandPath::GuardedAccess;

    int const valid_cols = work.valid_cols;
    auto gB = local_tile(group_modes<1, 3>(gB_bk),
                          Shape<Int<BN>, _64>{}, make_coord(_0{}, _));
    auto gA = local_tile(group_modes<1, 3>(gA_bk),
                                Shape<Int<BM>, _64>{}, make_coord(_0{}, _));
    int const readable_rows = work.readable_rows;
    int const warp_m_idx = thread_idx / 64 % WM;
    int const lane_idx = thread_idx % 64;
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cA_register_order = make_tensor(
        counting_iterator<int>{0},
        make_layout(Shape<Int<BM>, _64>{}, LayoutRight{}));
    auto cB_register_order = make_tensor(
        counting_iterator<int>{0},
        make_layout(Shape<Int<BN>, _64>{}, LayoutRight{}));
    auto tCcA_register_order = thr_mma.partition_A(cA_register_order);
    auto tCcB_register_order = thr_mma.partition_B(cB_register_order);
    using MmaFragmentLayoutA = remove_cvref_t<
        decltype(thr_mma.make_fragment_A(tCcA_register_order).layout())>;
    static_assert([]() constexpr {
      for (int mma_m_idx = 0; mma_m_idx < MmaMRepeats; ++mma_m_idx)
        for (int k32_idx = 0; k32_idx < 2; ++k32_idx)
          for (int mma_value_idx = 0; mma_value_idx < 8; ++mma_value_idx)
            if (MmaFragmentLayoutA{}(make_coord(mma_value_idx, mma_m_idx, k32_idx)) !=
                mma_value_idx + 16 * mma_m_idx + 8 * k32_idx)
              return false;
      return true;
    }(), "RegisterK64 requires contiguous words for each A/M16/K64 slot.");
    // Word owners keep the load/shuffle ABI visible to scalar replacement.
    // Byte tensors below borrow these same two owners; they allocate no slot.
    // Each slot covers all per-warp M repetitions of one K64 group.
    auto tArA0_words = make_tensor<uint32_t>(Layout<Shape<_4, Int<MmaMRepeats>>>{});
    auto tArA1_words = make_tensor<uint32_t>(Layout<Shape<_4, Int<MmaMRepeats>>>{});
    auto tArA0 = recast<ElementA>(tArA0_words);
    auto tArA1 = recast<ElementA>(tArA1_words);
    auto tCrA0 = make_tensor(tArA0.data(), MmaFragmentLayoutA{});
    auto tCrA1 = make_tensor(tArA1.data(), MmaFragmentLayoutA{});
    using MmaFragmentLayoutB = remove_cvref_t<
        decltype(thr_mma.make_fragment_B(tCcB_register_order).layout())>;
    static_assert(sizeof(ElementB) == 1 &&
                      cosize(MmaFragmentLayoutB{}) == size(MmaFragmentLayoutB{}) &&
                      cosize(MmaFragmentLayoutB{}) % sizeof(uint32_t) == 0,
                  "RegisterK64 B fragment must densely cover whole words.");
    constexpr int BWordCount =
        decltype(cosize(MmaFragmentLayoutB{}))::value / sizeof(uint32_t);
    // Copy and MMA share two word-backed slots through the fragment layout.
    auto tBrB0_words = make_tensor<uint32_t>(Layout<Shape<Int<BWordCount>>>{});
    auto tBrB1_words = make_tensor<uint32_t>(Layout<Shape<Int<BWordCount>>>{});
    auto tBrB0 = recast<ElementB>(tBrB0_words);
    auto tBrB1 = recast<ElementB>(tBrB1_words);
    auto tCrB0 = make_tensor(tBrB0.data(), MmaFragmentLayoutB{});
    auto tCrB1 = make_tensor(tBrB1.data(), MmaFragmentLayoutB{});
    static_assert(decltype(size(tCrA0))::value == 16 * MmaMRepeats,
                  "RegisterK64 A owner must cover MmaMRepeats contiguous K64 fragments.");
    static_assert(decltype(size(tCrB0))::value == 16 * MmaNRepeats,
                  "RegisterK64 B owner must cover MmaNRepeats contiguous K64 fragments.");
    GmemTiledCopyA gmem_tiled_copy_a;
    GmemTiledCopyB gmem_tiled_copy_b;
    R2RTiledCopyA r2r_tiled_copy_a;
    auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(lane_idx);
    auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
    auto r2r_thr_copy_a = r2r_tiled_copy_a.get_slice(lane_idx);
    auto tCrB0_copy_view = gmem_thr_copy_b.retile_D(tCrB0);
    auto tCrB1_copy_view = gmem_thr_copy_b.retile_D(tCrB1);
    auto tBgB = gmem_thr_copy_b.partition_S(gB);
    auto cB = local_tile(make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
                         Shape<Int<BN>, _64>{}, make_coord(_0{}, _));
    auto tBcB = gmem_thr_copy_b.partition_S(cB);

    auto issue_k64_group = [&](int k64_group_idx, auto& tCrA,
                               auto& tCrB_copy_view) {
      auto tBgB_k64 = tBgB(_, _, _0{}, k64_group_idx);
      auto tCrB_copy_k64 = tCrB_copy_view(_, _, _0{});
      if constexpr (GuardedAccessPath) {
        auto tBcB_k64 = tBcB(_, _, _0{}, k64_group_idx);
        // Test whole transactions. Redirect invalid lanes to the MUBUF OOB
        // offset so all lanes write their destination registers.
        using BTransaction = Int<BTransactionBytes>;
        auto tBgB_transactions = zipped_divide(tBgB_k64, make_tile(BTransaction{}));
        auto tCrB_copy_transactions =
            zipped_divide(tCrB_copy_k64, make_tile(BTransaction{}));
        auto tBcB_transactions = zipped_divide(tBcB_k64, make_tile(BTransaction{}));
        for_each(make_seq<decltype(size<1>(tBgB_transactions))::value>{},
                 [&](auto transaction_idx) {
                   auto coord = tBcB_transactions(_0{}, transaction_idx);
                   bool const valid = get<0>(coord) < valid_cols &&
                                      get<1>(coord) + BTransactionBytes <= logical_k;
                   copy(gmem_tiled_copy_b.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
                        tBgB_transactions(_, transaction_idx),
                        tCrB_copy_transactions(_, transaction_idx));
                 });
      } else {
        copy(gmem_tiled_copy_b, tBgB_k64, tCrB_copy_k64);
      }
      // Issue the first A panel last. Its first lane exchange lets the
      // compiler retire this group's loads together while a younger group
      // is still in flight.
      hute::scheduler_barrier();
      for_each(make_rseq<MmaMRepeats>{}, [&](auto mma_m_idx) {
        int const m16_tile_idx = warp_m_idx + int(mma_m_idx) * WM;
        auto gA_m16 = local_tile(gA(_, _, k64_group_idx), Shape<_16, _64>{},
                                    make_coord(m16_tile_idx, _0{}));
        auto tAgA = gmem_thr_copy_a.partition_S(gA_m16);
        // The lane's K16 interval in transaction order: (bytes, transactions).
        auto tArA_m16 = [&] {
          if constexpr (ALoadsPerM16 == 1)
            return make_tensor(tCrA.data() + int(mma_m_idx) * 16,
                               Layout<Shape<_16, _1, _1>>{});
          else
            return make_tensor(tCrA.data() + int(mma_m_idx) * 16,
                               make_layout(shape(tAgA)));
        }();
        if constexpr (GuardedAccessPath) {
          auto tAcA = gmem_thr_copy_a.partition_S(
              make_identity_tensor(Shape<_16, _64>{}));
          if constexpr (ALoadsPerM16 == 1) {
            auto a_transaction_coord = tAcA(_0{}, _0{}, _0{});
            bool const valid =
                m16_tile_idx * 16 + get<0>(a_transaction_coord) < readable_rows &&
                int64_t(k64_group_idx) * 64 + get<1>(a_transaction_coord) +
                    ATransactionBytes <= logical_k;
            copy(gmem_tiled_copy_a.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
                 tAgA, tArA_m16);
          } else {
            // One predicate per transaction; K % ATransactionBytes == 0 makes
            // each wholly valid or wholly past K.
            auto tAgA_transactions =
                zipped_divide(tAgA, make_tile(Int<ATransactionBytes>{}));
            auto tArA_transactions =
                zipped_divide(tArA_m16, make_tile(Int<ATransactionBytes>{}));
            auto tAcA_transactions =
                zipped_divide(tAcA, make_tile(Int<ATransactionBytes>{}));
            static_assert(decltype(size<1>(tAgA_transactions))::value == ALoadsPerM16);
            bool const a_row_valid =
                m16_tile_idx * 16 + get<0>(tAcA(_0{}, _0{}, _0{})) < readable_rows;
            for_each(make_seq<ALoadsPerM16>{}, [&](auto transaction_idx) {
              auto a_transaction_coord = tAcA_transactions(_0{}, transaction_idx);
              bool const valid =
                  a_row_valid &&
                  int64_t(k64_group_idx) * 64 + get<1>(a_transaction_coord) +
                      ATransactionBytes <= logical_k;
              copy(gmem_tiled_copy_a.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
                   tAgA_transactions(_, transaction_idx),
                   tArA_transactions(_, transaction_idx));
            });
          }
        } else {
          copy(gmem_tiled_copy_a, tAgA, tArA_m16);
        }
        hute::scheduler_barrier();
      });
    };
    auto compute_k64_group = [&](auto& tCrA, auto& tArA_words, auto const& tCrB) {
      // The register results carry their completion to the lane exchanges
      // and MMAs that use them.
      // Exchange in MMA consumption order: each K32 half of every M16, then
      // the next half. Word 4*m+2*h+w holds K32 half h of M16 m (asserted by
      // the fragment layout above)
      for_each(make_seq<2>{}, [&](auto k32_idx) {
        for_each(make_seq<MmaMRepeats>{}, [&](auto mma_m_idx) {
          auto tArA_k32_words = make_tensor(
              tArA_words.data() + int(mma_m_idx) * 4 + int(k32_idx) * 2,
              Layout<Shape<_2, _1, _1>>{});
          auto tArA_words_shuffle_src = r2r_thr_copy_a.retile_S(tArA_k32_words);
          auto tArA_words_shuffle_dst = r2r_thr_copy_a.retile_D(tArA_k32_words);
          copy(r2r_tiled_copy_a, tArA_words_shuffle_src, tArA_words_shuffle_dst);
          // Independent exchanges may otherwise be issued in any order.
          hute::scheduler_barrier();
        });
      });
      // Keep all exchanges ahead of their MMA consumers. The compiler sees
      // each ds_bpermute result and inserts its completion wait at the first
      // dependent MMA; no fixed LGKM event count is assumed here. Those waits
      // are per consumer only while no flat or scalar load shares the counter.
      hute::scheduler_memory_barrier();
      // The K permutation selects 16*q+8*h+v on both operands. A has already
      // exchanged its four words and is reused across every N repetition.
      for_each(make_seq<2>{}, [&](auto k32_idx) {
        hute::gemm(tiled_mma, tCrA(_, _, k32_idx), tCrB(_, _, k32_idx), accum);
      });
      // The next issue refills this slot. Hoisting its loads above these MMAs
      // overlaps the old and new slot lifetimes and forces back-edge copies.
      if constexpr (!GuardedAccessPath) hute::scheduler_barrier();
    };
    // The Kernel counts BK tiles. Their K64 groups run through the same two
    // slots in K order; groups of the last tile past logical K are not issued,
    // so Regular never reads beyond K and Guarded adds no all-false groups.
    int const k64_group_count = [&] {
      if constexpr (K64GroupsPerTile == 1) {
        return k_tile_count;
      } else {
        int64_t const tile_groups = int64_t(k_tile_count) * K64GroupsPerTile;
        int64_t const logical_groups = (logical_k + 63) / 64;
        return int(tile_groups < logical_groups ? tile_groups : logical_groups);
      }
    }();
    if (k64_group_count <= 0) return;
    issue_k64_group(0, tCrA0, tCrB0_copy_view);
    int k64_group_idx = 1;
    if constexpr (GuardedAccessPath && MmaMRepeats > 1) {
      // Retire the last guarded group inside the loop to keep its live
      // register operands off the steady loop's exit edge.
      for (; k64_group_idx < k64_group_count; k64_group_idx += 2) {
        issue_k64_group(k64_group_idx, tCrA1, tCrB1_copy_view);
        compute_k64_group(tCrA0, tArA0_words, tCrB0);
        if (k64_group_idx + 1 == k64_group_count) {
          compute_k64_group(tCrA1, tArA1_words, tCrB1);
          return;
        }
        issue_k64_group(k64_group_idx + 1, tCrA0, tCrB0_copy_view);
        compute_k64_group(tCrA1, tArA1_words, tCrB1);
      }
      compute_k64_group(tCrA0, tArA0_words, tCrB0);
      return;
    }
    // Keep one loop exit so both slots share an accumulator. Enter at
    // the first consume to keep the prologue and refill on separate paths.
    if (k64_group_idx + 1 < k64_group_count) {
      do {
        issue_k64_group(k64_group_idx, tCrA1, tCrB1_copy_view);
        compute_k64_group(tCrA0, tArA0_words, tCrB0);
        issue_k64_group(k64_group_idx + 1, tCrA0, tCrB0_copy_view);
        compute_k64_group(tCrA1, tArA1_words, tCrB1);
        k64_group_idx += 2;
      } while (k64_group_idx + 1 < k64_group_count);
    }
    if (k64_group_idx < k64_group_count) {
      issue_k64_group(k64_group_idx, tCrA1, tCrB1_copy_view);
      compute_k64_group(tCrA0, tArA0_words, tCrB0);
      compute_k64_group(tCrA1, tArA1_words, tCrB1);
    } else {
      compute_k64_group(tCrA0, tArA0_words, tCrB0);
    }
  }

 private:
  hute::MubufSrsrc srsrc_a_;
  hute::MubufSrsrc srsrc_b_;
};

}  // namespace hytlass::gemm::collective
