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

#include "../../moe_problem_shape.hpp"
#include "../../layout/moe_weight.hpp"
#include "../dispatch_policy.hpp"
#include "input_binding.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/algorithm/functional.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/copy_srsrc.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/atom/mma_traits_gfx928.hpp"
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
        Stages, hytlass::arch::Gfx936, ClusterShape_,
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
          Stages, hytlass::arch::Gfx936, ClusterShape_, Schedule>;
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
  // Its lane exchanges stay within the warp and retire before dependent MMAC.
  static constexpr bool kWorkIsWarpIndependent = true;

 private:
  using GmemTiledCopyA = typename GmemTiledCopyA_::RawCopy;
  using GmemTiledCopyB = GmemTiledCopyB_;
  // Each lane splits its K16 interval into the selected global transactions.
  static constexpr int ATransactionBytes = GmemTiledCopyA::NumValSrc;
  static constexpr int BTransactionBytes = GmemTiledCopyB::NumValSrc;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  using R2RTiledCopyA = typename GmemTiledCopyA_::ShuffleCopy;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // The public BK tile expands to consecutive K64 register windows.
  static constexpr int WM = hute::size<1>(WarpLayout{});
  static constexpr int WN = hute::size<2>(WarpLayout{});
  static constexpr int MmaMRepeats = BM / (16 * WM);
  static constexpr int MmaNRepeats = BN / (16 * WN);
  using MmaPartitionShapeB = decltype(hute::partition_shape_B(
      TiledMma{}, hute::Shape<hute::Int<BN>, hute::_64>{}));
  static_assert(hute::size(MmaPartitionShapeB{}) % BTransactionBytes == 0,
                "RegisterK64 B fragment must contain whole transactions.");
  static_assert(ATransactionBytes > 0 && 16 % ATransactionBytes == 0 &&
                    BTransactionBytes > 0 && 16 % BTransactionBytes == 0,
                "Global copies must divide each lane's K16 interval.");
  static_assert(BK > 0 && BK % 64 == 0 && Stages == 2,
                "Register AB requires two slots and whole K64 windows.");
  static constexpr int ALoadsPerM16 = 16 / ATransactionBytes;
  static constexpr int K64GroupsPerTile = BK / 64;
  static_assert(hute::is_same_v<ElementAccumulator, int32_t>,
                "gfx936 RegisterK64 requires the signed integer accumulator.");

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
  };
  struct ContiguousParams : Params {
    bool contiguous_a_tiles_fit;
  };
  template <class Problem>
  using ParamsFor = hute::conditional_t<
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem>,
      ContiguousParams, Params>;

  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                       Arguments const& args) {
    using hute::get;
    constexpr bool masked =
        hytlass::example::moe::detail::is_masked_problem_v<Problem>;
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    auto const misaligned = hytlass::Status::kErrorMisalignedOperand;
    auto const unsupported = hytlass::Status::kErrorNotSupported;
    if (problem.groups() <= 0 || problem.n <= 0 || problem.k <= 0)
      return invalid;
    // The signed MMAC has clamp disabled. Bound every partial sum for
    // the full I8 input range, whose largest product is (-128)*(-128).
    constexpr int MaxK = std::numeric_limits<int32_t>::max() / (128 * 128);
    if (problem.k > MaxK) return unsupported;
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
    if (problem.groups() > 1 && PhysicalB::expert_stride(physical) < b_span)
      return invalid;
    // BStorageTraits uses uint32_t for the local B layout. The expert
    // origin uses global pointer arithmetic and an int64_t expert pitch.
    constexpr uint64_t max_local_b_offset = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t max_pointer_offset = std::numeric_limits<ptrdiff_t>::max();
    constexpr uint64_t max_address = std::numeric_limits<uintptr_t>::max();
    uint64_t const b_limit = hute::min(max_pointer_offset,
                                      max_address - uintptr_t(args.ptr_B));
    uint64_t const last_b = uint64_t(b_span) - 1;
    if (last_b > max_local_b_offset || last_b > b_limit)
      return unsupported;
    if (problem.groups() > 1 &&
        uint64_t(PhysicalB::expert_stride(physical)) >
            (b_limit - last_b) / uint64_t(problem.groups() - 1))
      return unsupported;
    if (problem.total_valid_rows == 0) return hytlass::Status::kSuccess;
    if (!args.ptr_A || problem.maximum_capacity() <= 0 ||
        get<0>(args.dA) < problem.k || get<1>(args.dA) != 1 ||
        (masked && get<2>(args.dA) < 0))
      return invalid;
    if (uintptr_t(args.ptr_A) % ATransactionBytes ||
        get<0>(args.dA) % ATransactionBytes ||
        (masked && problem.groups() > 1 && get<2>(args.dA) % ATransactionBytes))
      return misaligned;
    // A's row displacement uses int64_t. The relative K64 offset on the
    // regular path remains within MaxK, regardless of the row pitch.
    uint64_t const lda = uint64_t(get<0>(args.dA));
    uint64_t const last_k = uint64_t(problem.k) - 1;
    uint64_t const global_rows = uint64_t(problem.maximum_capacity());
    uint64_t const a_limit = hute::min(max_pointer_offset,
                                      max_address - uintptr_t(args.ptr_A));
    if (last_k > a_limit || global_rows - 1 > (a_limit - last_k) / lda)
      return unsupported;
    if constexpr (masked) {
      if (problem.groups() > 1) {
        uint64_t const last_a = (global_rows - 1) * lda + last_k;
        uint64_t const pitch = uint64_t(get<2>(args.dA));
        if (pitch <= last_a) return invalid;
        if (pitch > (a_limit - last_a) / uint64_t(problem.groups() - 1))
          return unsupported;
      }
    }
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
                                        ParamsFor<Problem> const& params) {
    if constexpr (hytlass::example::moe::detail::
                      is_contiguous_problem_v<Problem>) {
      if (!params.contiguous_a_tiles_fit) return false;
    }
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
  static ParamsFor<Problem> to_underlying_arguments(Problem const& problem,
                                                    Arguments const& args, void*) {
    StrideB physical;
    int64_t b_span = 0;
    (void)PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                   b_span);
    auto effective_dA = hute::make_stride(
        hute::get<0>(args.dA), hute::get<1>(args.dA),
        hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> ? int64_t(hute::get<2>(args.dA)) : int64_t(0));
    Params params{args.ptr_A, effective_dA, args.ptr_B, physical};
    if constexpr (hytlass::example::moe::detail::
                      is_contiguous_problem_v<Problem>) {
      auto offsets = problem.expert_m_offsets_host;
      auto counts = problem.m_counts_host;
      bool contiguous_a_tiles_fit = offsets != nullptr;
      for (int expert = 0; contiguous_a_tiles_fit && expert < problem.groups();
           ++expert) {
        int64_t const begin = offsets[expert], end = offsets[expert + 1];
        if (begin < 0 || end < begin || end > problem.storage_rows) {
          contiguous_a_tiles_fit = false;
          break;
        }
        int64_t const rows = end - begin;
        contiguous_a_tiles_fit = rows % BM == 0 ||
                                 (counts && counts[expert] >= 0 &&
                                  counts[expert] <= rows - rows % BM);
      }
      return {params, contiguous_a_tiles_fit};
    } else {
      return params;
    }
  }

  // Both logical views begin at the expert origin.
  // The Kernel slices BK tiles; execution derives its internal K64 windows.
  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& params,
                               hytlass::example::moe::kernel::WorkTile const& work) {
    using namespace hute;
    static_assert(SupportsProblemShape<Problem>);
    auto ptr_a = params.ptr_A + hytlass::example::moe::detail::expert_a_offset<Problem>(
        get<0>(params.dA), get<2>(params.dA), work);
    auto mA = make_tensor(make_gmem_ptr(ptr_a), make_shape(work.capacity, problem.k),
                          make_stride(get<0>(params.dA), _1{}));
    auto mB = PhysicalB::expert_tensor(make_gmem_ptr(params.ptr_B), problem.n, problem.k,
                                       work.expert, params.dB);
    return make_tuple(mA, mB(_, _, _0{}));
  }

  template <hytlass::example::moe::kernel::OperandPath Path, class TensorA,
            class TensorB, class Accumulator>
  HUTE_DEVICE void operator()(Accumulator& accum, TensorA const& gA_bk,
                              TensorB const& gB_bk,
                              hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count,
                              int thread_idx, SharedStorage&) {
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
    static_assert(alignof(decltype(tArA0_words)) >= alignof(int64_t) &&
                  alignof(decltype(tBrB0_words)) >= alignof(int64_t));
    static_assert([]() constexpr {
      for (int repeat = 0; repeat < MmaNRepeats; ++repeat) {
        for (int half = 0; half < 2; ++half) {
          int const origin = MmaFragmentLayoutB{}(0, repeat, half);
          if (origin % sizeof(int64_t) != 0) return false;
          for (int value = 1; value < sizeof(int64_t); ++value)
            if (MmaFragmentLayoutB{}(value, repeat, half) != origin + value)
              return false;
        }
      }
      return true;
    }(), "Each B MMA operand must be an aligned, contiguous K8 word.");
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
    // Regular advances through the same physical layout once per issued
    // slot. The Guarded path retains the logical K coordinate for predicates.
    auto gA_origin = gA(_, _, _0{});
    auto tBgB_origin = tBgB(_, _, _0{}, _0{});
    auto const a_step = gA.layout()(_0{}, _0{}, _1{});
    auto const b_step = tBgB.layout()(_0{}, _0{}, _0{}, _1{});
    // The checked spans allow a narrow relative K offset. Retain the native
    // layout offset when a slot carries multiple M repeats, where narrowing
    // adds address temporaries to the reused A panel indices.
    using KOffset = hute::conditional_t<MmaMRepeats == 1, uint32_t, int64_t>;
    KOffset a_offset = 0;
    KOffset b_offset = 0;

    auto issue_k64_group = [&](int k64_group_idx, auto& tCrA, auto& tArA_words, auto& tBrB_words,
                               auto& tCrB_copy_view) {
      // copy_if(false) preserves its destination. Define every consumed byte
      // anew before guarded reuse, including skipped source transactions.
      if constexpr (GuardedAccessPath) {
        clear(tArA_words);
        clear(tBrB_words);
      }
      for_each(make_seq<MmaMRepeats>{}, [&](auto mma_m_idx) {
        int const m16_tile_idx = warp_m_idx + int(mma_m_idx) * WM;
        auto gA_k64 = [&] {
          if constexpr (GuardedAccessPath)
            return gA(_, _, k64_group_idx);
          else
            return make_tensor(gA_origin.data() + a_offset, gA_origin.layout());
        }();
        auto gA_m16 = local_tile(gA_k64, Shape<_16, _64>{},
                                make_coord(m16_tile_idx, _0{}));
        auto tAgA = gmem_thr_copy_a.partition_S(gA_m16);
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
            bool const a_transaction_valid =
                m16_tile_idx * 16 + get<0>(a_transaction_coord) < readable_rows &&
                int64_t(k64_group_idx) * 64 + get<1>(a_transaction_coord) + 16 <= logical_k;
            if (a_transaction_valid) copy(gmem_tiled_copy_a, tAgA, tArA_m16);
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
              if (a_row_valid && int64_t(k64_group_idx) * 64 + get<1>(a_transaction_coord) +
                                         ATransactionBytes <= logical_k)
                copy(gmem_tiled_copy_a, tAgA_transactions(_, transaction_idx),
                     tArA_transactions(_, transaction_idx));
            });
          }
        } else {
          copy(gmem_tiled_copy_a, tAgA, tArA_m16);
        }
      });
      auto tCrB_copy_k64 = tCrB_copy_view(_, _, _0{});
      if constexpr (GuardedAccessPath) {
        auto tBgB_k64 = tBgB(_, _, _0{}, k64_group_idx);
        auto tBcB_k64 = tBcB(_, _, _0{}, k64_group_idx);
        // One predicate per B transaction (K % BTransactionBytes == 0).
        using BTransaction = Int<BTransactionBytes>;
        auto tBgB_transactions = zipped_divide(tBgB_k64, make_tile(BTransaction{}));
        auto tCrB_copy_transactions =
            zipped_divide(tCrB_copy_k64, make_tile(BTransaction{}));
        auto tBcB_transactions = zipped_divide(tBcB_k64, make_tile(BTransaction{}));
        for_each(make_seq<decltype(size<1>(tBgB_transactions))::value>{},
                 [&](auto transaction_idx) {
                   auto b_transaction_coord = tBcB_transactions(_0{}, transaction_idx);
                   if (get<0>(b_transaction_coord) < valid_cols &&
                       get<1>(b_transaction_coord) + BTransactionBytes <= logical_k)
                     copy(gmem_tiled_copy_b, tBgB_transactions(_, transaction_idx),
                         tCrB_copy_transactions(_, transaction_idx));
                 });
      } else {
        auto tBgB_k64 = make_tensor(tBgB_origin.data() + b_offset, tBgB_origin.layout());
        copy(gmem_tiled_copy_b, tBgB_k64, tCrB_copy_k64);
        a_offset += KOffset(a_step);
        b_offset += KOffset(b_step);
      }
    };
    auto compute_k64_group = [&](auto& tCrA, auto& tArA_words, auto const& tCrB) {
      // The compiler waits at the first exchange or MMA that uses each load.
      // Exchange K32 halves in MMA order. Word 4 * m + 2 * h + w holds
      // word w of half h in M16 panel m.
      for_each(make_seq<2>{}, [&](auto k32_idx) {
        for_each(make_seq<MmaMRepeats>{}, [&](auto mma_m_idx) {
          auto tArA_k32_words = make_tensor(
              tArA_words.data() + int(mma_m_idx) * 4 + int(k32_idx) * 2,
              Layout<Shape<_2, _1, _1>>{});
          auto tArA_words_shuffle_src = r2r_thr_copy_a.retile_S(tArA_k32_words);
          auto tArA_words_shuffle_dst = r2r_thr_copy_a.retile_D(tArA_k32_words);
          copy(r2r_tiled_copy_a, tArA_words_shuffle_src, tArA_words_shuffle_dst);
          // Independent exchanges may otherwise be issued in any order.
          scheduler_barrier();
        });
      });
      // Keep each ds_bpermute ahead of its MMA consumer. Per-consumer
      // waits require flat and scalar loads to stay off the LGKM counter.
      scheduler_memory_barrier();
      // The K permutation selects 16*q+8*h+v on both operands. A has already
      // exchanged its four words and is reused across every N repetition.
      for_each(make_seq<2>{}, [&](auto k32_idx) {
        hute::gemm(tiled_mma, tCrA(_, _, k32_idx), tCrB(_, _, k32_idx), accum);
      });
      // The next issue refills this slot. Hoisting its loads above these MMAs
      // overlaps the old and new slot lifetimes and forces back-edge copies.
      if constexpr (!GuardedAccessPath) scheduler_barrier();
    };
    int const k64_group_count = [&] {
      if constexpr (K64GroupsPerTile == 1) {
        return k_tile_count;
      } else {
        int64_t tile_windows = int64_t(k_tile_count) * K64GroupsPerTile;
        int64_t valid_windows = (logical_k + 63) / 64;
        return int(tile_windows < valid_windows ? tile_windows : valid_windows);
      }
    }();
    if (k64_group_count <= 0) return;
    issue_k64_group(0, tCrA0, tArA0_words, tBrB0_words, tCrB0_copy_view);
    int k64_group_idx = 1;
    if constexpr (GuardedAccessPath &&
                  MmaMRepeats > (PhysicalB::Packed ? 2 : 1)) {
      // Predicated-slot joins avoid carrying multiple refilled M16 fragments
      // through the back edge. Unpacked B also carries its strided address.
      for (; k64_group_idx < k64_group_count; k64_group_idx += 2) {
        issue_k64_group(k64_group_idx, tCrA1, tArA1_words, tBrB1_words, tCrB1_copy_view);
        compute_k64_group(tCrA0, tArA0_words, tCrB0);
        if (k64_group_idx + 1 == k64_group_count) {
          compute_k64_group(tCrA1, tArA1_words, tCrB1);
          return;
        }
        issue_k64_group(k64_group_idx + 1, tCrA0, tArA0_words, tBrB0_words, tCrB0_copy_view);
        compute_k64_group(tCrA1, tArA1_words, tCrB1);
      }
      compute_k64_group(tCrA0, tArA0_words, tCrB0);
      return;
    }
    // Keep one loop exit and consume both slots in K64 order so they
    // share an accumulator. Enter at the first consume to keep the
    // prologue and refill on separate register paths.
    if (k64_group_idx + 1 < k64_group_count) {
      do {
        issue_k64_group(k64_group_idx, tCrA1, tArA1_words, tBrB1_words, tCrB1_copy_view);
        compute_k64_group(tCrA0, tArA0_words, tCrB0);
        issue_k64_group(k64_group_idx + 1, tCrA0, tArA0_words, tBrB0_words, tCrB0_copy_view);
        compute_k64_group(tCrA1, tArA1_words, tCrB1);
        k64_group_idx += 2;
      } while (k64_group_idx + 1 < k64_group_count);
    }
    if (k64_group_idx < k64_group_count) {
      issue_k64_group(k64_group_idx, tCrA1, tArA1_words, tBrB1_words, tCrB1_copy_view);
      compute_k64_group(tCrA0, tArA0_words, tCrB0);
      compute_k64_group(tCrA1, tArA1_words, tCrB1);
    } else {
      compute_k64_group(tCrA0, tArA0_words, tCrB0);
    }
  }
};

}  // namespace hytlass::gemm::collective
