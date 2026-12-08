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
#include "hute/container/array_aligned.hpp"
#include "hute/tensor.hpp"
#include "hytlass/arch/arch.h"
#include "hytlass/gemm/collective/collective_mma.hpp"
#include "hytlass/gemm/collective/mma_mls_multistage.hpp"

namespace hytlass::gemm::collective {

template <int Stages, class ClusterShape_, class TileShape_, class ElementA_,
          class StrideA_, class ElementB_, class StrideB_, class TiledMma_,
          class GmemTiledCopyA_, class SmemLayoutAtomA_, class SmemCopyAtomA_,
          class TransformA_, class GmemTiledCopyB_, class SmemLayoutAtomB_,
          class SmemCopyAtomB_, class TransformB_>
struct CollectiveMma<hytlass::example::moe::collective::MainloopDispatch<
                         Stages, hytlass::arch::Gfx938, ClusterShape_,
                         hytlass::example::moe::collective::
                             KernelMlsAM16PingPong>,
                     TileShape_, ElementA_, StrideA_, ElementB_, StrideB_,
                     TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_,
                     SmemCopyAtomA_, TransformA_, GmemTiledCopyB_,
                     SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA_,hute::identity> && hute::is_same_v<TransformB_,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelMlsAM16PingPong;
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
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem> ||
      hytlass::example::moe::detail::is_masked_problem_v<Problem>;

 private:
  using MlsCopyOpA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // Regular tiles contain BK / 64 K64 groups. The guarded path handles
  // complete K64 groups and one group for any K remainder.
  static_assert(BM > 0 && BN > 0 && BK > 0 && BK % 64 == 0 &&
                    Stages == 2,
                "MLS M16 requires positive tiles and two K64 stages.");
  static constexpr int BTransactionElements = GmemTiledCopyB::NumValSrc;
  using MmaPartitionShapeB = decltype(hute::partition_shape_B(
      TiledMma{}, hute::Shape<hute::Int<BN>, hute::_64>{}));
  static_assert(hute::size(MmaPartitionShapeB{}) % BTransactionElements == 0,
                "M16 B transactions must exactly cover a K64 window.");

  static constexpr int MlsIssuerCountA = []() constexpr {
    int const m16_panel_count = BM / 16;
    int const warp_count = kThreadCount / 64;
    for (int issuer_count = warp_count < m16_panel_count ? warp_count : m16_panel_count;
        issuer_count > 0; --issuer_count)
      if (m16_panel_count % issuer_count == 0) return issuer_count;
    return 1;
  }();
  using MlsIssuerShapeA = hute::Shape<hute::Int<MlsIssuerCountA>, hute::_1>;

  // Each LDS A stage holds one K64 tile.
  using SmemLayoutA = decltype(hute::tile_to_shape(
      SmemLayoutAtomA{},
      hute::Shape<hute::Int<BM>, hute::_64, hute::Int<Stages>>{},
      hute::Step<hute::_2, hute::_1, hute::_3>{}));
  using SmemReadLayoutA = decltype(hute::make_gfx938_mls_smem_read_layout(
      MlsCopyOpA{}, SmemLayoutA{}));
  static_assert(hute::cosize_v<SmemLayoutA> == size_t(BM) * 64 * Stages,
                "M16 LDS must exactly cover two unpadded K64 stages.");

 public:
  struct SharedStorage {
    hute::array_aligned<ElementA, hute::cosize_v<SmemLayoutA>, 256> a;
  };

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
    bool regular_a;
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
    if constexpr (hute::is_same_v<ElementAccumulator, int32_t>) {
      // Keep the nonsaturating MMA within I32 for every signed byte product.
      constexpr int MaxK = std::numeric_limits<int32_t>::max() / (128 * 128);
      if (problem.k > MaxK) return unsupported;
    }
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
      if constexpr (hute::is_same_v<ElementAccumulator, int32_t>) {
        if (problem.groups() > 1 && uint64_t(PhysicalB::expert_stride(dB)) < extent)
          return invalid;
      }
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
    if constexpr (hytlass::example::moe::detail::
                      is_masked_problem_v<Problem>) {
      if (problem.groups() > 1) {
        uint64_t const pitch = uint64_t(get<2>(dA));
        if constexpr (hute::is_same_v<ElementAccumulator, int32_t>) {
          if (pitch < local_span + uint64_t(problem.k)) return invalid;
        }
        if (pitch > (remaining - local_span) / uint64_t(problem.groups() - 1))
          return unsupported;
      }
    }
    return hytlass::Status::kSuccess;
  }

  template <class Problem>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(Problem const& params,
                                        Params const& args) {
    using hute::get;
    // Input legality is established by can_implement. Only tile boundaries
    // and the resolved physical B view distinguish the execution paths.
    if (!args.regular_a || params.n % BN || params.k % BK) return false;
    if constexpr (PhysicalB::Packed)
      return args.dB.n == params.n && args.dB.k == params.k;
    else
      return true;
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
  static Params to_underlying_arguments(Problem const& params,
                                        Arguments const& args, void*) {
    // Precondition: can_implement succeeded. A nonempty K>0 problem therefore
    // has a supported B descriptor domain; lowering only derives its extent.
    auto dB = args.dB;
    uint32_t b_srsrc_extent_bytes = 0;
    int64_t span = 0;
    (void)PhysicalB::resolve_stride(params.n, params.k, args.dB, dB, span);
    b_srsrc_extent_bytes = uint32_t(uint64_t(span) * sizeof(ElementB));
    // A Regular tile must fit in every expert's physical row segment. The
    // optional host mirror is consumed here; no device metadata is read back.
    bool regular_a = hytlass::example::moe::detail::is_masked_problem_v<decltype(params)> && params.maximum_capacity() % BM == 0;
    if constexpr (hytlass::example::moe::detail::is_contiguous_problem_v<Problem>) {
    if (params.expert_m_offsets_host) {
      regular_a = true;
      auto offsets = params.expert_m_offsets_host;
      for (int expert = 0; expert < params.groups(); ++expert)
        regular_a =
            regular_a && (offsets[expert + 1] - offsets[expert]) % BM == 0;
    }
    }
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
                    ? uint32_t(PhysicalB::cache_stride(dB))
                    : 0u),
            regular_a};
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
                              TensorB const& gB_bk, hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count, int thread_idx,
                              SharedStorage& shared_memory) {
    using namespace hute;
    using PathType = hytlass::example::moe::kernel::OperandPath;
    constexpr bool GuardedAccessPath = Path == PathType::GuardedAccess;
    HUTE_STATIC_ASSERT_V(rank(gA) == _3{});
    HUTE_STATIC_ASSERT_V(rank(gB_bk) == _3{});
    if (k_tile_count == 0) return;
    int const valid_cols = work.valid_cols;
    auto const& gB = gB_bk;
    int const valid_rows = work.valid_rows;

    int const readable_rows = work.readable_rows;
    auto mA = make_tensor(gA.data(), make_shape(Int<BM>{}, logical_k, _1{}),
                          make_stride(stride<0>(gA), _1{}, _0{}));
    auto cA = local_tile(make_identity_tensor(make_shape(Int<BM>{}, logical_k)),
                         Shape<Int<BM>, _64>{}, make_coord(_0{}, _));
    auto cB = local_tile(make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
                         Shape<Int<BN>, Int<BK>>{}, make_coord(_0{}, _));
    auto sA = make_tensor(make_smem_ptr(shared_memory.a.data()), SmemLayoutA{});
    auto sA_read =
        make_tensor(make_smem_ptr(shared_memory.a.data()), SmemReadLayoutA{});
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);

    // The metadata partitions describe all BM rows; each owning A fragment
    // selects exactly one M16 and two K32 operands, independently of BM/BK.
    auto tCsA_mma = thr_mma.partition_A(sA(_, _, _0{}));
    auto tCsA_mma_m16_k64_groups = logical_divide(tCsA_mma, make_tile(_, _1{}, _2{}));
    auto tCsA_mma_m16_k64 = tCsA_mma_m16_k64_groups(_, make_coord(_, _0{}), make_coord(_, _0{}));
    // Order the owning B registers K-major, as B is stored: each 16-byte
    // transaction (two K32 fragments) then fills consecutive registers.
    auto cB_register_order =
        make_tensor(counting_iterator<int>{0},
                    make_layout(Shape<Int<BN>, Int<BK>>{}, LayoutRight{}));
    auto tCcB_register_order = thr_mma.partition_B(cB_register_order);
    auto tCcB_register_order_k64_groups = logical_divide(tCcB_register_order, make_tile(_, _,
        _2{}));
    auto tCcB_register_order_k64 = tCcB_register_order_k64_groups(_, _, make_coord(_, _0{}));
    GmemTiledCopyB gmem_tiled_copy_b;
    auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
    auto tBgB = gmem_thr_copy_b.partition_S(gB);
    auto tBcB = gmem_thr_copy_b.partition_S(cB);
    auto gmem_tiled_copy_a = make_gfx938_mls_tiled_copy(
        MlsCopyOpA{}, mA, Shape<Int<BM>, _64>{}, MlsIssuerShapeA{},
        SmemLayoutA{}(_, _, _0{}));
    // Every lane of a warp has the same issuer rank. The warp-uniform index
    // makes that explicit before MLS partitioning; per-lane MMA/Copy
    // ownership still uses the original thread_index.
    int const warp_idx = hytlass::canonical_warp_idx_sync();
    int const mls_issuer_idx = MlsIssuerCountA == kThreadCount / 64
                           ? warp_idx
                           : (warp_idx < MlsIssuerCountA ? warp_idx : 0);
    auto mls_issuer_copy_a = gmem_tiled_copy_a.get_slice(mls_issuer_idx);
    auto cA_mls =
        make_tensor(make_inttuple_iter(append(*cA.data(), _0{})), cA.layout());
    auto tAcA = mls_issuer_copy_a.partition_S(cA_mls);
    auto tAsA = mls_issuer_copy_a.partition_D(sA);
    // One 16-byte LDS read covers a thread's two K32 fragments of one M16:
    // (CPY, M16 repetition, K64 group, stage).
    auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
    auto thr_copy_A = s2r_tiled_copy_a.get_slice(thread_idx);
    auto tCsA = thr_copy_A.partition_S(sA_read);
    constexpr int MmaMRepeats = decltype(size<1>(tCsA_mma))::value;
    // A prefix may omit only complete invalid M16s.
    constexpr bool CanUseM16Prefix = [] {
      auto coords = TiledMma{}.thrfrg_C(make_layout(Shape<Int<BM>,Int<BN>>{}, Stride<_1,_0>{}));
      auto threads = get<0>(coords);
      auto values = get<1>(coords);
      auto rows = make_layout(get<0>(values),get<1,0>(values),get<1,1>(values));
      return cosize(threads) <= 16 && cosize(rows(_,_0{},_0{})) == 1 &&
             cosize(rows(_0{},_0{},_)) == 1 &&
             (size<1>(rows) == 1 || rows(_0{},_1{},_0{}) == 16);
    }();
    constexpr bool Int8PackedK64N16 = is_same_v<ElementAccumulator, int32_t> && PhysicalB::Packed;

    auto run_mainloop = [&](auto full_n_tile, auto full_a_rows, auto active_m16_count,
                            auto fixed_k64_pair) {
      // Each owning B slot covers all N repetitions of one K64 group.
      auto tCrB0 = thr_mma.make_fragment_B(tCcB_register_order_k64);
      auto tCrB1 = thr_mma.make_fragment_B(tCcB_register_order_k64);
      auto tCrB0_copy_view = gmem_thr_copy_b.retile_D(tCrB0);
      auto tCrB1_copy_view = gmem_thr_copy_b.retile_D(tCrB1);
      auto issue_a_k64_group = [&](int k64_group_idx, auto smem_stage_idx, auto full_k64_group) {
        if (MlsIssuerCountA == kThreadCount / 64 || warp_idx < MlsIssuerCountA) {
          auto tAcA_k64 = tAcA(_, _, _, k64_group_idx);
          auto tAsA_stage = tAsA(_, _, _, smem_stage_idx);
          int const valid_k_elements = decltype(full_k64_group)::value
                                  ? 64
                                  : int(logical_k - int64_t(k64_group_idx) * 64);
          if constexpr (decltype(full_k64_group)::value && decltype(full_a_rows)::value) {
            detail::mls_copy<false>(gmem_tiled_copy_a, tAcA_k64, tAsA_stage,
                                    cA(_0{}, _0{}, k64_group_idx), BM, valid_k_elements);
          } else {
            detail::mls_copy<true>(gmem_tiled_copy_a, tAcA_k64, tAsA_stage,
                                   cA(_0{}, _0{}, k64_group_idx), readable_rows,
                                   valid_k_elements);
          }
        }
      };
      auto issue_b_k64_group = [&](int k64_group_idx, auto& tCrB_copy_view, auto full_k64_group) {
        int const k64_group_in_tile = k64_group_idx % (BK / 64);
        int const k_tile_idx = k64_group_idx / (BK / 64);
        auto tBgB_k64 = tBgB(_, _, k64_group_in_tile, k_tile_idx);
        auto tCrB_copy_k64 = tCrB_copy_view(_, _, _0{});
        if constexpr (decltype(full_n_tile)::value && decltype(full_k64_group)::value) {
          copy(gmem_tiled_copy_b, tBgB_k64, tCrB_copy_k64);
        } else {
          auto tBcB_k64 = tBcB(_, _, k64_group_in_tile, k_tile_idx);
          auto b_transaction_tile = make_tile(Int<BTransactionElements>{});
          auto tBgB_transactions = zipped_divide(tBgB_k64, b_transaction_tile);
          auto tCrB_copy_transactions = zipped_divide(tCrB_copy_k64, b_transaction_tile);
          auto tBcB_transactions = zipped_divide(tBcB_k64, b_transaction_tile);
          for_each(
              make_seq<decltype(size<1>(tBgB_transactions))::value>{}, [&](auto transaction_idx) {
                auto b_transaction_coord = tBcB_transactions(_0{}, transaction_idx);
                bool b_transaction_valid = true;
                if constexpr (!decltype(full_n_tile)::value)
                  b_transaction_valid = get<0>(b_transaction_coord) < valid_cols;
                if constexpr (!decltype(full_k64_group)::value)
                  b_transaction_valid = b_transaction_valid &&
                          get<1>(b_transaction_coord) + BTransactionElements <= logical_k;
                using BTransactionStorage = uint_bit_t<8 * BTransactionElements>;
                BTransactionStorage b_transaction_storage{};
                auto tBrB_transaction_storage =
                    make_tensor(make_rmem_ptr(&b_transaction_storage), Layout<_1, _1>{});
                auto tBrB_transaction = recast<ElementB>(tBrB_transaction_storage);
                if (b_transaction_valid) {
                  copy(gmem_tiled_copy_b, tBgB_transactions(_, transaction_idx), tBrB_transaction);
                }
                auto tCrB_transaction_packed =
                    recast<BTransactionStorage>(tCrB_copy_transactions(_, transaction_idx));
                HUTE_STATIC_ASSERT_V(size(tCrB_transaction_packed) == _1{});
                tCrB_transaction_packed(_0{}) = b_transaction_storage;
              });
        }
      };
      auto compute_k64_group = [&](auto smem_stage_idx, auto& tCrB) {
        // Each owning A slot covers one M16 repetition and two K32 operands.
        auto tCrA0 = thr_mma.make_fragment_A(tCsA_mma_m16_k64);
        auto tCrA1 = thr_mma.make_fragment_A(tCsA_mma_m16_k64);
        HUTE_STATIC_ASSERT_V(size(tCrA0) == _16{});
        HUTE_STATIC_ASSERT_V(size(tCrA1) == _16{});
        auto load_a_m16_from_smem = [&](auto mma_m_idx, auto& tCrA) {
          // One transaction writes the compact owning M16xK64 slot; the slot
          // view is the same thread's fragment, no cross-thread retile.
          auto tCsA_m16 = tCsA(_, mma_m_idx, _0{}, smem_stage_idx);
          auto tCrA_copy_view = thr_copy_A.retile_D(tCrA)(_, _0{}, _0{});
          HUTE_STATIC_ASSERT_V(size(tCsA_m16) == _16{});
          // The partition selects one contiguous physical 16-byte
          // transaction. Materialize its origin before the vector recast:
          // the composed MLS read layout may retain a dynamic M/stage offset.
          auto tCsA_transaction =
              make_tensor(tCsA_m16.data() + tCsA_m16.layout()(_0{}), Layout<_16>{});
          copy(s2r_tiled_copy_a, tCsA_transaction, tCrA_copy_view);
        };
        load_a_m16_from_smem(_0{}, tCrA0);
        wait_lgkmcnt<0>();
        for_each(make_seq<decltype(active_m16_count)::value>{}, [&](auto mma_m_idx) {
          constexpr int mma_m_idx_value = decltype(mma_m_idx)::value;
          auto& tCrA = [&]() -> auto& {
            if constexpr (mma_m_idx_value % 2 == 0)
              return tCrA0;
            else
              return tCrA1;
          }();
          if constexpr (mma_m_idx_value + 1 < decltype(active_m16_count)::value) {
            if constexpr (mma_m_idx_value % 2 == 0)
              load_a_m16_from_smem(mma_m_idx + _1{}, tCrA1);
            else
              load_a_m16_from_smem(mma_m_idx + _1{}, tCrA0);
          }
          // Visit each N16 fragment's K32 groups in order.
          for_each(make_seq<decltype(size<1>(tCrB))::value>{}, [&](auto mma_n_idx) {
            auto tCrC_mn = accum(_, mma_m_idx, mma_n_idx);
            for_each(make_seq<2>{}, [&](auto k32_idx) {
              auto tCrA_k32 = tCrA(_, _0{}, k32_idx);
              auto tCrB_k32 = tCrB(_, mma_n_idx, k32_idx);
              hute::gemm(tiled_mma, tCrA_k32, tCrB_k32, tCrC_mn);
            });
          });
          if constexpr (mma_m_idx_value + 1 < decltype(active_m16_count)::value)
            wait_lgkmcnt<0>();
        });
      };
      auto acquire_a_stage = [&](auto full_k64_group) {
        wait_asyncmark<0>();
        // Full A issues only VM operations. Every previous M16 DS read was
        // already retired before its MMA; the prologue issues no DS read.
        if constexpr (!decltype(full_a_rows)::value || !decltype(full_k64_group)::value)
          wait_lgkmcnt<0>();
        // All issuers and consumers participate: publish next A, retire old A.
        s_barrier();
      };
      auto run_k64_pipeline = [&](int first_k64_group_idx, auto k64_group_count,
          auto full_k64_group) {
        constexpr bool FixedPair = is_same_v<decltype(k64_group_count), _2>;
        if (k64_group_count == 0) return;
        auto run_pingpong_pipeline = [&](auto has_final_group_pair) {
          issue_a_k64_group(first_k64_group_idx, _0{}, full_k64_group);
          asyncmark();
          issue_b_k64_group(first_k64_group_idx, tCrB0_copy_view, full_k64_group);
          acquire_a_stage(full_k64_group);
          int k64_group_idx = first_k64_group_idx;
          if constexpr (!FixedPair) {
            int const k64_group_end = first_k64_group_idx + k64_group_count;
            for (; k64_group_idx + 2 < k64_group_end; k64_group_idx += 2) {
              issue_a_k64_group(k64_group_idx + 1, _1{}, full_k64_group);
              asyncmark();
              issue_b_k64_group(k64_group_idx + 1, tCrB1_copy_view, full_k64_group);
              compute_k64_group(_0{}, tCrB0);
              acquire_a_stage(full_k64_group);
              issue_a_k64_group(k64_group_idx + 2, _0{}, full_k64_group);
              asyncmark();
              issue_b_k64_group(k64_group_idx + 2, tCrB0_copy_view, full_k64_group);
              compute_k64_group(_1{}, tCrB1);
              acquire_a_stage(full_k64_group);
            }
          }
          if constexpr (decltype(has_final_group_pair)::value) {
            issue_a_k64_group(k64_group_idx + 1, _1{}, full_k64_group);
            asyncmark();
            issue_b_k64_group(k64_group_idx + 1, tCrB1_copy_view, full_k64_group);
            compute_k64_group(_0{}, tCrB0);
            acquire_a_stage(full_k64_group);
            compute_k64_group(_1{}, tCrB1);
          } else {
            compute_k64_group(_0{}, tCrB0);
          }
          wait_lgkmcnt<0>();
          // Retire the prefix before a variable-count K tail or the next work.
          s_barrier();
        };
        // Drain the final pair or single K64 group outside the steady loop.
        if constexpr (FixedPair)
          run_pingpong_pipeline(true_type{});
        else if (k64_group_count % 2 == 0)
          run_pingpong_pipeline(true_type{});
        else
          run_pingpong_pipeline(false_type{});
      };
      if constexpr (decltype(fixed_k64_pair)::value) {
        run_k64_pipeline(0, _2{}, true_type{});
      } else if constexpr (GuardedAccessPath) {
        int const full_k64_group_count = int(logical_k / 64);
        run_k64_pipeline(0, full_k64_group_count, true_type{});
        if (logical_k % 64) run_k64_pipeline(full_k64_group_count, 1, false_type{});
      } else {
        run_k64_pipeline(0, k_tile_count * (BK / 64), true_type{});
      }
    };
    auto dispatch_a_rows = [&](auto full_n_tile) {
      // Keep row-filtered descriptors out of the full-tile pipeline.
      if constexpr (!GuardedAccessPath) {
        if constexpr (CanUseM16Prefix) {
          // A single valid M16 with exactly two K64 groups uses the fixed
          // prologue/drain. Keep the same A/B issue order and stage waits.
          if constexpr (Int8PackedK64N16) {
            if (valid_rows <= 16 && logical_k / 64 == 2) {
              run_mainloop(full_n_tile, true_type{}, _1{}, true_type{});
              return;
            }
          }
          // Compute a partial M16 with all lanes active. Omitted panels
          // have no valid output rows.
          auto dispatch_m16_prefix = [&](auto self, auto candidate_m16_count) -> void {
            if constexpr (decltype(candidate_m16_count)::value < MmaMRepeats) {
              if (valid_rows <= int(candidate_m16_count) * 16)
                run_mainloop(full_n_tile, true_type{}, candidate_m16_count, false_type{});
              else
                self(self, candidate_m16_count * _2{});
            } else {
              run_mainloop(full_n_tile, true_type{}, Int<MmaMRepeats>{}, false_type{});
            }
          };
          // ColumnMajor B has strided N-row reads and keeps its full M16 window
          // between B fetches. PackedK64N16 can retire complete invalid panels.
          using InitialM16PrefixCount = conditional_t<PhysicalB::Packed,
              conditional_t<Int8PackedK64N16, _1, _2>, Int<MmaMRepeats>>;
          dispatch_m16_prefix(dispatch_m16_prefix, InitialM16PrefixCount{});
        } else {
          run_mainloop(full_n_tile, true_type{}, Int<MmaMRepeats>{}, false_type{});
        }
      } else {
        if (readable_rows == BM)
          run_mainloop(full_n_tile, true_type{}, Int<MmaMRepeats>{}, false_type{});
        else
          run_mainloop(full_n_tile, false_type{}, Int<MmaMRepeats>{}, false_type{});
      }
    };
    if constexpr (GuardedAccessPath) {
      if (valid_cols == BN)
        dispatch_a_rows(true_type{});
      else
        dispatch_a_rows(false_type{});
    } else {
      dispatch_a_rows(true_type{});
    }
  }

 private:
  hute::MubufSrsrc srsrc_b_;
};

}  // namespace hytlass::gemm::collective
