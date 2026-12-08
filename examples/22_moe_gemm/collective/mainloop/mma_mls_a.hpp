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

#include "../../layout/moe_weight.hpp"
#include "../dispatch_policy.hpp"
#include "input_binding.hpp"
#include "../../moe_problem_shape.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/copy_srsrc.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/atom/copy_traits_gfx938.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/atom/mma_traits_gfx938.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/arch/util.hpp"
#include "hute/container/array_aligned.hpp"
#include "hute/tensor.hpp"
#include "hytlass/arch/arch.h"
#include "hytlass/gemm/collective/collective_mma.hpp"
#include "hytlass/gemm/collective/mma_mls_multistage.hpp"

namespace hytlass::gemm::collective {

template <int Stages, class ClusterShape_,
          class TileShape_, class ElementA_, class StrideA_, class ElementB_,
          class StrideB_, class TiledMma_, class GmemTiledCopyA_,
          class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_,
          class GmemTiledCopyB_, class SmemLayoutAtomB_, class SmemCopyAtomB_,
          class TransformB_>
struct CollectiveMma<
    hytlass::example::moe::collective::MainloopDispatch<
        Stages, hytlass::arch::Gfx938, ClusterShape_,
        hytlass::example::moe::collective::KernelMlsA>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  using Schedule = hytlass::example::moe::collective::KernelMlsA;
  using DispatchPolicy = hytlass::example::moe::collective::MainloopDispatch<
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
  using PhysicalB = hytlass::example::moe::layout::detail::BStorageTraits<StrideB>;

  static constexpr int kThreadCount = hute::size(TiledMma{});
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_masked_problem_v<Problem> ||
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem>;

 private:
  using MlsCopyOpA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // Process each BK tile in K64 groups. The kernel supplies
  // ceil(logical_k / BK) tiles.

  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  using MmaPartitionShapeB = decltype(hute::partition_shape_B(
      TiledMma{}, hute::Shape<hute::Int<BN>, hute::Int<BK>>{}));
  static constexpr bool IssueBByK64Group = !PhysicalB::Packed;
  static constexpr int K64GroupsPerTile = BK / 64;
  static_assert(hute::size(MmaPartitionShapeB{}) %
                    (GmemTiledCopyB::NumValSrc * K64GroupsPerTile) == 0);
  static constexpr int BRegisterWordsPerFragment =
      hute::size(MmaPartitionShapeB{}) * sizeof(ElementB) / sizeof(uint32_t);
  // Overlap B loads when two fragments fit the tuning budget.
  static constexpr bool OverlapBFragments =
      2 * BRegisterWordsPerFragment <= 256;
  using BCopyOp = typename GmemTiledCopyB::CopyOp;
  static constexpr int BTransactionElements = GmemTiledCopyB::NumValSrc;
  // Issuer allocation belongs to this Collective. Use the largest legal
  // divisor of the M-panel count, including four panels with three warps.
  static constexpr int MlsIssuerCountA = []() constexpr {
    int const m16_panel_count = BM / MlsCopyOpA::kLogicalMN;
    int const warp_count = kThreadCount / 64;
    for (int issuer_count = warp_count < m16_panel_count ? warp_count : m16_panel_count;
        issuer_count > 0; --issuer_count)
      if (m16_panel_count % issuer_count == 0) return issuer_count;
    return 1;
  }();
  using MlsIssuerShapeA = hute::Shape<hute::Int<MlsIssuerCountA>, hute::_1>;

  using SmemLayoutA = decltype(hute::tile_to_shape(
      SmemLayoutAtomA{},
      hute::Shape<hute::Int<BM>, hute::Int<BK>, hute::Int<Stages>>{},
      hute::Step<hute::_2, hute::_1, hute::_3>{}));
  static_assert(hute::cosize_v<SmemLayoutA> == size_t(BM) * BK * Stages,
                "M1 A LDS must contain exactly the supplied tile and stages.");
  using SmemReadLayoutA = decltype(hute::make_gfx938_mls_smem_read_layout(
      MlsCopyOpA{}, SmemLayoutA{}));

 public:
  struct SharedStorage {
    hute::array_aligned<ElementA, hute::cosize_v<SmemLayoutA>, 256> a;
  };
  static_assert(sizeof(SharedStorage) == size_t(BM) * BK * Stages * sizeof(ElementA),
                "M1 A LDS does not allow row, column, or stage padding.");

  struct Arguments {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
  };
  struct Params {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    uint32_t b_srsrc_extent_bytes;
    hute::MubufCopyControl b_copy_control;
  };

  // Validates strides, alignment, and SRSRC ranges for row-major A and
  // unpacked or PackedK64N16 B. Allocation and metadata validity are caller
  // preconditions. A is unused when no rows are valid.
  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                       Arguments const& args) {
    using hute::get;
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    auto const misaligned = hytlass::Status::kErrorMisalignedOperand;
    auto const unsupported = hytlass::Status::kErrorNotSupported;
    auto const& dA = args.dA;
    auto const& dB = args.dB;
    if (problem.groups() <= 0 || problem.n <= 0 || problem.k <= 0 ||
        !args.ptr_B || PhysicalB::expert_stride(dB) < 0)
      return invalid;
    constexpr uint64_t max_base = hute::MubufSrsrc::kMaxBaseAddressBytes;
    constexpr uint64_t max_extent = hute::MubufSrsrc::kMaxExtentBytes;

    // B: one SRSRC per expert, rebased by the expert stride.
    constexpr int b_transaction_elements = BTransactionElements;
    if (problem.k % b_transaction_elements ||
        uintptr_t(args.ptr_B) % (b_transaction_elements * sizeof(ElementB)) ||
        (problem.groups() > 1 && PhysicalB::expert_stride(dB) % b_transaction_elements))
      return misaligned;
    uint64_t extent = 0;
    int64_t expert_pitch_b = PhysicalB::expert_stride(dB);
    if constexpr (PhysicalB::Packed) {
      hytlass::example::moe::layout::PackedMoeWeightStride<hytlass::example::moe::layout::PackedK64N16> physical;
      int64_t bytes = 0;
      if (!PhysicalB::resolve_stride(
              problem.n, problem.k, dB, physical, bytes))
        return invalid;
      extent = uint64_t(bytes);
      expert_pitch_b = PhysicalB::expert_stride(physical);
    } else {
      if (get<0>(dB) < problem.k || get<1>(dB) != 1) return invalid;
      if (problem.n > 1 && get<0>(dB) % b_transaction_elements) return misaligned;
      // Prove the descriptor field before multiplying or narrowing. This is
      // the extent of one rebased expert, not allocation-capacity validation.
      if (uint64_t(problem.k) > max_extent ||
          uint64_t(problem.n - 1) >
              (max_extent - uint64_t(problem.k)) / uint64_t(get<0>(dB)))
        return unsupported;
      extent = uint64_t(problem.n - 1) * uint64_t(get<0>(dB)) + problem.k;
    }
    // The local SRSRC extent is strictly below 2^32 bytes. The allocation may
    // span many such experts; base rebasing and pitch stay full 64-bit.
    uint64_t const b_base = uintptr_t(args.ptr_B);
    if (extent > max_extent || b_base > max_base ||
        extent > max_base - b_base + 1)
      return unsupported;
    if (problem.groups() > 1 &&
        uint64_t(expert_pitch_b) >
            (max_base - b_base + 1 - extent) / uint64_t(problem.groups() - 1))
      return unsupported;

    if (problem.total_valid_rows == 0) return hytlass::Status::kSuccess;

    // A: MLS binds a resource rebased to the expert pitch or row origin.
    if (!args.ptr_A || problem.maximum_capacity() <= 0 ||
        get<0>(dA) < problem.k || get<1>(dA) != 1 || get<2>(dA) < 0)
      return invalid;
    constexpr int mls_stride_alignment_elements = MlsCopyOpA::kLeadingStrideAlignmentElements;
    constexpr size_t a_align = MlsCopyOpA::kGmemAlignmentBytes;
    int64_t const lda = get<0>(dA);
    // Each row origin preserves the instruction's base alignment.
    if (lda % mls_stride_alignment_elements ||
        lda % (a_align / sizeof(ElementA)) || uintptr_t(args.ptr_A) % a_align ||
        (hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> && problem.groups() > 1 &&
         uint64_t(get<2>(dA)) % (a_align / sizeof(ElementA))))
      return misaligned;
    if (lda > std::numeric_limits<int>::max()) return unsupported;
    // Prove the complete addressed domain before any multiplication.
    uint64_t const a_base = uintptr_t(args.ptr_A);
    uint64_t const rows = uint64_t(problem.maximum_capacity());
    if (a_base > max_base || uint64_t(problem.k) > max_base - a_base + 1)
      return unsupported;
    uint64_t const remaining = max_base - a_base + 1 - uint64_t(problem.k);
    if (rows - 1 > remaining / uint64_t(lda)) return unsupported;
    uint64_t const local_span = (rows - 1) * uint64_t(lda);
    if (hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)> && problem.groups() > 1 &&
        uint64_t(get<2>(dA)) >
            (remaining - local_span) / uint64_t(problem.groups() - 1))
      return unsupported;
    return hytlass::Status::kSuccess;
  }

  template <class Problem>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(Problem const& params, Params const& args) {
    using hute::get;
    // Input legality is established by can_implement. Only tile boundaries
    // and the resolved physical B view distinguish the execution paths.
    if (params.n % BN || params.k % BK) return false;
    if constexpr (PhysicalB::Packed)
      return args.dB.n == params.n && args.dB.k == params.k;
    else return true;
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
  static Params to_underlying_arguments(Problem const& params, Arguments const& args,
                                        void*) {
    // Precondition: can_implement succeeded. A nonempty K>0 problem therefore
    // has a supported B descriptor domain; lowering only derives its extent.
    auto dB = args.dB;
    uint32_t b_srsrc_extent_bytes = 0;
    int64_t span = 0;
    (void)PhysicalB::resolve_stride(params.n, params.k, args.dB, dB, span);
    b_srsrc_extent_bytes = uint32_t(uint64_t(span) * sizeof(ElementB));
    auto dA = args.dA;
    if constexpr (hytlass::example::moe::detail::is_contiguous_problem_v<Problem>)
      hute::get<2>(dA) = 0;
    return {args.ptr_A,
            dA,
            args.ptr_B,
            dB,
            b_srsrc_extent_bytes,
            hute::make_mubuf_copy_control(
                uint64_t(PhysicalB::cache_stride(dB)) <=
                    hute::MubufSrsrc::kCacheSwizzleStrideMask,
                uint64_t(PhysicalB::cache_stride(dB)) <=
                        hute::MubufSrsrc::kCacheSwizzleStrideMask
                    ? uint32_t(PhysicalB::cache_stride(dB)) : 0u)};
  }

  // Returned B views borrow this object's current work resource. Keep the
  // object at the same address until the synchronous Mainloop finishes.
  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& params,
                              hytlass::example::moe::kernel::WorkTile const& work) {
    using namespace hute;
    auto const& inputs = params;
    int64_t const lda = get<0>(inputs.dA);
    auto ptr_A = inputs.ptr_A + hytlass::example::moe::detail::expert_a_offset<Problem>(
        lda, get<2>(inputs.dA), work);
    auto mA = make_tensor(make_gmem_ptr(ptr_A),
                          make_shape(work.capacity, problem.k, _1{}),
                          make_stride(lda, _1{}, _0{}));
    auto mB = hytlass::example::moe::detail::bind_expert_b<PhysicalB>(
        srsrc_b_, inputs.ptr_B, problem.n, problem.k, work.expert,
        inputs.dB, inputs.b_srsrc_extent_bytes, inputs.b_copy_control);
    return make_tuple(mA(_, _, _0{}), mB);
  }

  template <hytlass::example::moe::kernel::OperandPath Path, class TensorA,
            class TensorB, class Accumulator>
  HUTE_DEVICE void operator()(Accumulator& accum, TensorA const& gA,
                              TensorB const& gB,
                              hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count,
                              int thread_idx, SharedStorage& shared_memory) {
    using namespace hute;
    using PathType = hytlass::example::moe::kernel::OperandPath;
    constexpr bool GuardedAccessPath = Path == PathType::GuardedAccess;
    HUTE_STATIC_ASSERT_V(rank(gA) == Int<3>{});
    HUTE_STATIC_ASSERT_V(rank(gB) == Int<3>{});
    if (k_tile_count == 0) return;
    int const valid_rows = work.valid_rows;
    int const valid_cols = work.valid_cols;

    int64_t const lda = stride<0>(gA);
    // gA is already rebased to this CTA's M origin. MLS still consumes
    // coordinates, so bind its rank-3 view here and use local M coordinates.
    // Only K advances through the third mode; no M tile offset is added again.
    auto mA = make_tensor(gA.data(), make_shape(Int<BM>{}, logical_k, _1{}),
                          make_stride(lda, _1{}, _0{}));
    auto cA = local_tile(make_identity_tensor(make_shape(Int<BM>{}, logical_k)),
                         Shape<Int<BM>, Int<BK>>{}, make_coord(_0{}, _));
    auto cB = local_tile(make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
                         Shape<Int<BN>, Int<BK>>{}, make_coord(_0{}, _));

    auto run_mainloop = [&](auto full_n_tile) {
      auto sA =
          make_tensor(make_smem_ptr(shared_memory.a.data()), SmemLayoutA{});
      auto sA_read =
          make_tensor(make_smem_ptr(shared_memory.a.data()), SmemReadLayoutA{});
      TiledMma tiled_mma;
      auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
      // Keep the complete BK permutation in non-owning reference views.
      // Only one A K64Group and two complete B tiles own register storage.
      auto tCsA_mma = thr_mma.partition_A(sA(_, _, _0{}));
      auto tCsA_mma_k64_groups = logical_divide(tCsA_mma, make_tile(_, _, _2{}));
      auto tCrA =
          thr_mma.make_fragment_A(tCsA_mma_k64_groups(_, _, make_coord(_, _0{})));
      // Order the owning B registers K-major, as B is stored: each 16-byte
      // transaction (two K32 fragments) then fills consecutive registers.
      auto cB_register_order = make_tensor(
          counting_iterator<int>{0},
          make_layout(Shape<Int<BN>, Int<BK>>{}, LayoutRight{}));
      auto tCcB_register_order = thr_mma.partition_B(cB_register_order);
      auto tCrB0 = thr_mma.make_fragment_B(tCcB_register_order);
      auto tCrB1 = thr_mma.make_fragment_B(tCcB_register_order);
      GmemTiledCopyB gmem_tiled_copy_b;
      auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
      // (CPY, N repetition, K64 group) views of the owning fragments.
      auto tCrB0_copy_view = gmem_thr_copy_b.retile_D(tCrB0);
      auto tCrB1_copy_view = gmem_thr_copy_b.retile_D(tCrB1);
      auto tBgB = gmem_thr_copy_b.partition_S(gB);
      // Issue order of the Rest modes: copy() visits them colexicographically,
      // N repetition fastest; packed PackedK64N16 visits K64 groups fastest.
      auto apply_b_issue_order = [](auto const& tensor) {
        if constexpr (IssueBByK64Group)
          return tensor;
        else
          return make_tensor(tensor.data(), select<0, 2, 1>(tensor.layout()));
      };
      auto issue_b_k_tile = [&](int k_tile_idx, auto& tCrB_copy_view, auto full_k_tile) {
        if constexpr (!GuardedAccessPath) {
          auto tBgB_k_tile = tBgB(_, _, _, k_tile_idx);
          copy(gmem_tiled_copy_b, apply_b_issue_order(tBgB_k_tile),
               apply_b_issue_order(tCrB_copy_view));
        } else {
          // Bind only the source of this issue. In particular, a tail-only
          // coordinate/address must not remain live through the full prefix.
          auto gmem_thr_copy_b_source = gmem_tiled_copy_b.get_slice(uint32_t(thread_idx));
          auto tBgB_issue = gmem_thr_copy_b_source.partition_S(gB);
          auto tBcB_issue = gmem_thr_copy_b_source.partition_S(cB);
          auto tBgB_k_tile = apply_b_issue_order(tBgB_issue(_, _, _, k_tile_idx));
          auto tCrB_copy_k_tile = apply_b_issue_order(tCrB_copy_view);
          if constexpr (decltype(full_n_tile)::value && decltype(full_k_tile)::value) {
            copy(gmem_tiled_copy_b, tBgB_k_tile, tCrB_copy_k_tile);
            return;
          }
          // One Atom per transaction; each transaction needs its own
          // logical predicate. No resource OOB behavior is used as a logical
          // boundary predicate.
          auto b_transaction_tile = make_tile(Int<BTransactionElements>{});
          auto tBgB_transactions = zipped_divide(tBgB_k_tile, b_transaction_tile);
          auto tCrB_copy_transactions = zipped_divide(tCrB_copy_k_tile, b_transaction_tile);
          auto tBcB_k_tile =
              apply_b_issue_order(tBcB_issue(_, _, _, k_tile_idx));
          auto tBcB_transactions = zipped_divide(tBcB_k_tile, b_transaction_tile);
          HUTE_STATIC_ASSERT_V(size<0>(tBgB_transactions) == Int<BTransactionElements>{});
          HUTE_STATIC_ASSERT_V(size<0>(tCrB_copy_transactions) == Int<BTransactionElements>{});
          // Consume each predicate at its complete transaction. Keep the
          // conditional result packed until it is committed to the borrowed
          // destination view: byte-wise zero/copy phis otherwise retain many
          // unpacked FP8 values across the next B issue and the final drain.
          // This is one CopyAtom-sized temporary, not another B fragment.
          auto is_b_transaction_valid = [&](int transaction_idx) {
            auto b_transaction_coord = tBcB_transactions(_0{}, transaction_idx);
            bool n_transaction_valid = true;
            if constexpr (!decltype(full_n_tile)::value)
              n_transaction_valid = get<0>(b_transaction_coord) < valid_cols;
            if constexpr (decltype(full_k_tile)::value) return n_transaction_valid;
            else return n_transaction_valid &&
                        get<1>(b_transaction_coord) + BTransactionElements <= logical_k;
          };
          for_each(make_seq<decltype(size<1>(tBgB_transactions))::value>{},
                   [&](auto transaction_idx) {
            using BTransactionStorage = typename BCopyOp::DestinationStorageType;
            BTransactionStorage b_transaction_storage{};
            auto tBrB_transaction_storage = make_tensor(make_rmem_ptr(&b_transaction_storage),
                                               Layout<_1, _1>{});
            auto tBrB_transaction = recast<ElementB>(tBrB_transaction_storage);
            if (is_b_transaction_valid(transaction_idx))
              copy(gmem_tiled_copy_b, tBgB_transactions(_, transaction_idx),
                   tBrB_transaction);
            auto tCrB_transaction_packed = recast<BTransactionStorage>(
                tCrB_copy_transactions(_, transaction_idx));
            HUTE_STATIC_ASSERT_V(size(tCrB_transaction_packed) == _1{});
            tCrB_transaction_packed(_0{}) = b_transaction_storage;
          });
        }
      };

      auto gmem_tiled_copy_a = make_gfx938_mls_tiled_copy(
          MlsCopyOpA{}, mA, Shape<Int<BM>, Int<BK>>{}, MlsIssuerShapeA{},
          SmemLayoutA{}(_, _, _0{}));
      // ColumnMajor and Guarded use a warp-uniform issuer index for residue
      // filters and source coordinates.
      int const warp_idx = hytlass::canonical_warp_idx_sync();
      auto mls_issuer_copy_a =
          gmem_tiled_copy_a.get_slice(warp_idx < MlsIssuerCountA ? warp_idx : 0);
      auto cA_mls = make_tensor(make_inttuple_iter(append(*cA.data(), _0{})),
                                cA.layout());
      auto tAcA = mls_issuer_copy_a.partition_S(cA_mls);
      auto tAsA = mls_issuer_copy_a.partition_D(sA);
      // One 16-byte LDS read covers a thread's two K32 fragments of one M
      // repetition: (CPY, M repetition, K64 group, stage).
      auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
      auto thr_copy_A = s2r_tiled_copy_a.get_slice(thread_idx);
      auto tCsA = thr_copy_A.partition_S(sA_read);
      auto tCrA_copy_view = thr_copy_A.retile_D(tCrA);
      // Every complete K tile of a partial-M tile applies the same row residue
      // to an issuer's transactions. Resolve each transaction's valid rows once
      // instead of re-deriving the row filter in every K tile.
      constexpr int kMlsIterMNA = decltype(size<1>(tAcA))::value;
      constexpr int kMlsIterKA = decltype(size<2>(tAcA))::value;
      hute::array<int, kMlsIterMNA> mls_valid_rows_a{};
      for_each(make_seq<kMlsIterMNA>{}, [&](auto iter_mn) {
        int const transaction_rows =
            valid_rows - int(get<0>(tAcA(_0{}, iter_mn, _0{}, _0{})));
        mls_valid_rows_a[iter_mn] =
            transaction_rows <= 0 ? 0
            : transaction_rows < MlsCopyOpA::kLogicalMN ? transaction_rows
                                                        : MlsCopyOpA::kLogicalMN;
      });
      auto issue_a_k_tile = [&](int k_tile_idx, auto smem_stage_idx,
                                auto full_k_tile) {
        // Issuer selection never surrounds a CTA barrier. Tensor origins
        // and the pipeline are CTA-uniform.
        if (warp_idx < MlsIssuerCountA) {
            auto tAcA_k_tile = tAcA(_, _, _, k_tile_idx);
            auto tAsA_stage = tAsA(_, _, _, smem_stage_idx);
            int const valid_k_elements = [&] {
              if constexpr (decltype(full_k_tile)::value) return BK;
              else {
                int64_t const remaining_k_elements =
                    logical_k - int64_t(k_tile_idx) * BK;
                return int(remaining_k_elements < BK ? remaining_k_elements : BK);
              }
            }();
            // One pipeline serves complete and partial M extents. A complete
            // K tile uses the row filters resolved once above: the zero filter
            // of a complete transaction is the unfiltered matrix_load.
            if constexpr (decltype(full_k_tile)::value) {
              // Keep the K-major issue order. A wholly invalid panel is
              // cleared if it can be read by any live M repetition.
              for_each(make_seq<kMlsIterKA>{}, [&](auto iter_k) {
                for_each(make_seq<kMlsIterMNA>{}, [&](auto iter_mn) {
                  auto tAsA_transaction = tAsA_stage(_, iter_mn, iter_k);
                  int const transaction_rows = mls_valid_rows_a[iter_mn];
                  if (transaction_rows == 0) {
                    // Zero-fill for unpredicated LDS readers.
                    gfx938_mls_zero_transaction(gmem_tiled_copy_a, tAsA_transaction);
                  } else {
                    copy(gmem_tiled_copy_a.with(Gfx938MlsLogicalFilters{
                             MlsCopyOpA::kLogicalMN - transaction_rows, 0}),
                         tAcA_k_tile(_, iter_mn, iter_k), tAsA_transaction);
                  }
                });
              });
            } else {
              hytlass::gemm::collective::detail::mls_copy<true>(
                  gmem_tiled_copy_a, tAcA_k_tile, tAsA_stage,
                  cA(_0{}, _0{}, k_tile_idx), valid_rows, valid_k_elements);
            }
        }
      };
      auto tCcA_mma = thr_mma.partition_A(cA);
      auto tCcB_mma = thr_mma.partition_B(cB);
      TransformA transform_a{};
      TransformB transform_b{};
      auto compute_k_tile = [&](int k_tile_idx, auto smem_stage_idx, auto& tCrB,
                                 auto next_b_tile_issued) {
        auto tCrB_k64_groups = logical_divide(tCrB, make_tile(_, _, _2{}));
        for_each(
            make_seq<K64GroupsPerTile>{}, [&](auto k64_group_in_tile) {
              auto tCrB_k64 = tCrB_k64_groups(_, _, make_coord(_, k64_group_in_tile));
              // Every K64 group and stage read shares a per-thread LDS base.
              // Keep the same partition on Guarded to avoid recomputing it.
              auto tCsA_k64 = tCsA(_, _, k64_group_in_tile, smem_stage_idx);
              auto tCrA_copy_k64 = tCrA_copy_view(_, _, _0{});
              // Copy all M repetitions of this K64 group.
              copy(s2r_tiled_copy_a, tCsA_k64, tCrA_copy_k64);
              wait_lgkmcnt<0>();
              if constexpr (is_same_v<TransformA, identity> &&
                            is_same_v<TransformB, identity>) {
                // HuTe walks this borrowed rank-3 K64Group in increasing K32
                // order for each accumulator. No additional owning operands.
                hute::gemm(tiled_mma, tCrA, tCrB_k64, accum);
              } else {
                for_each(
                    make_seq<decltype(size<1>(tCrA))::value>{},
                    [&](auto mma_m_idx) {
                      for_each(
                          make_seq<decltype(size<1>(tCrB))::value>{},
                          [&](auto mma_n_idx) {
                            for_each(make_seq<2>{}, [&](auto k32_idx) {
                              auto tCrA_k32 =
                                  transform_a(tCrA(_, mma_m_idx, k32_idx));
                              auto tCrB_k32 =
                                  transform_b(tCrB_k64(_, mma_n_idx, k32_idx));
                              // A nonlinear transform must not reintroduce
                              // invalid K values.
                              if constexpr (GuardedAccessPath &&
                                            (!is_same_v<TransformA, identity> ||
                                             !is_same_v<TransformB, identity>)) {
                                auto k32_idx_in_tile = k64_group_in_tile * _2{} + k32_idx;
                                for_each(make_seq<8>{}, [&](auto mma_value_idx) {
                                  if (get<1>(tCcA_mma(mma_value_idx, mma_m_idx, k32_idx_in_tile,
                                                      k_tile_idx)) >=
                                      logical_k)
                                    tCrA_k32(mma_value_idx) = ElementA{};
                                  if (get<1>(tCcB_mma(mma_value_idx, mma_n_idx, k32_idx_in_tile,
                                                       k_tile_idx)) >=
                                      logical_k)
                                    tCrB_k32(mma_value_idx) = ElementB{};
                                });
                              }
                              auto tCrC_mn = accum(_, mma_m_idx, mma_n_idx);
                              hute::gemm(tiled_mma, tCrA_k32, tCrB_k32, tCrC_mn);
                            });
                          });
                    });
              }
            });
        // Two final compute sites merge their accumulators after the
        // pipeline, and the merge copies are placed at the end of this block.
        // Keep them behind the last MMAs: interleaved, each copy waits for its
        // MMA result and serializes the remaining MMA stream.
        if constexpr (!decltype(next_b_tile_issued)::value)
          hute::scheduler_barrier();
      };
      auto run_k_tile_pipeline = [&](int first_k_tile_idx, int k_tiles_to_process,
                                     auto full_k_tile) {
        auto acquire_a_stage = [&] {
          wait_asyncmark<0>();
          wait_lgkmcnt<0>();
          // Publish the next A stage and retire every reader of the previous
          // stage together. No issue can reuse that previous stage before this
          // CTA-uniform barrier. The final compute retires at the drain below.
          s_barrier();
        };
        if (k_tiles_to_process == 0) return;
        issue_a_k_tile(first_k_tile_idx, _0{}, full_k_tile);
        asyncmark();
        issue_b_k_tile(first_k_tile_idx, tCrB0_copy_view, full_k_tile);
        acquire_a_stage();
        int k_tile_idx = first_k_tile_idx;
        int const k_tile_end = first_k_tile_idx + k_tiles_to_process;
        for (; k_tile_idx + 2 < k_tile_end; k_tile_idx += 2) {
          issue_a_k_tile(k_tile_idx + 1, _1{}, full_k_tile);
          asyncmark();
          if constexpr (OverlapBFragments)
            issue_b_k_tile(k_tile_idx + 1, tCrB1_copy_view, full_k_tile);
          compute_k_tile(k_tile_idx, _0{}, tCrB0, C<OverlapBFragments>{});
          if constexpr (!OverlapBFragments)
            issue_b_k_tile(k_tile_idx + 1, tCrB1_copy_view, full_k_tile);
          acquire_a_stage();
          issue_a_k_tile(k_tile_idx + 2, _0{}, full_k_tile);
          asyncmark();
          if constexpr (OverlapBFragments)
            issue_b_k_tile(k_tile_idx + 2, tCrB0_copy_view, full_k_tile);
          compute_k_tile(k_tile_idx + 1, _1{}, tCrB1, C<OverlapBFragments>{});
          if constexpr (!OverlapBFragments)
            issue_b_k_tile(k_tile_idx + 2, tCrB0_copy_view, full_k_tile);
          acquire_a_stage();
        }
        if (k_tile_idx + 1 < k_tile_end) {
          issue_a_k_tile(k_tile_idx + 1, _1{}, full_k_tile);
          asyncmark();
          if constexpr (OverlapBFragments)
            issue_b_k_tile(k_tile_idx + 1, tCrB1_copy_view, full_k_tile);
          compute_k_tile(k_tile_idx, _0{}, tCrB0, C<OverlapBFragments>{});
          if constexpr (!OverlapBFragments)
            issue_b_k_tile(k_tile_idx + 1, tCrB1_copy_view, full_k_tile);
          acquire_a_stage();
          compute_k_tile(k_tile_idx + 1, _1{}, tCrB1, false_type{});
        } else
          compute_k_tile(k_tile_idx, _0{}, tCrB0, false_type{});
        wait_lgkmcnt<0>();
        // Retire the final stage before a tail pipeline or a new WorkTile.
        s_barrier();
      };
      if constexpr (GuardedAccessPath) {
        int const full_k_tile_count = int(logical_k / BK);
        // Issue complete BK tiles without K tail predicates.
        run_k_tile_pipeline(0, full_k_tile_count, true_type{});
        // Drain both LDS stages before issuing the guarded K tail.
        if (logical_k % BK)
          run_k_tile_pipeline(full_k_tile_count, 1, false_type{});
      } else {
        run_k_tile_pipeline(0, k_tile_count, true_type{});
      }
    };
    if constexpr (GuardedAccessPath) {
      if (valid_cols == BN) run_mainloop(true_type{});
      else run_mainloop(false_type{});
    } else {
      run_mainloop(true_type{});
    }
  }

 private:
  hute::MubufSrsrc srsrc_b_;
};

}  // namespace hytlass::gemm::collective
