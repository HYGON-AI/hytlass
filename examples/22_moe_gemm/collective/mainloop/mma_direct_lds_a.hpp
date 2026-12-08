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



#include <limits>

#include "../../moe_problem_shape.hpp"
#include "../../layout/moe_weight.hpp"
#include "../dispatch_policy.hpp"
#include "input_binding.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/synchronization.hpp"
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
        hytlass::example::moe::collective::KernelDirectLdsA>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  static_assert(hute::is_same_v<SmemLayoutAtomB_,void> && hute::is_same_v<SmemCopyAtomB_,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA_,hute::identity> && hute::is_same_v<TransformB_,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelDirectLdsA;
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
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using SmemLayoutA = SmemLayoutAtomA;
  using WarpLayout = typename TiledMma::ThrLayoutVMNK;
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // Process each BK tile in K64 MMA subtiles. Guarded loads use logical K.
  static constexpr int Warps = hute::size(TiledMma{}) / 64;
  // A moves as M16 x K64 DirectToLds units, one 16-byte transaction per lane.
  static constexpr int M16Tiles = BM / 16;
  static constexpr int K64Tiles = BK / 64;
  // PhysicalB maps (N, K, E) to PackedK64N32 or ColumnMajor [E, N, K].
  // Both formats use the same copy and MMA pipeline.
  static_assert(hute::cosize(SmemLayoutA{}) == BM * BK,
                "The A layout must cover exactly one BM x BK LDS stage.");
  // Elements per A/B copy transaction: the granularity of the runtime
  // alignment contract and of every Guarded predicate.
  static constexpr int TransactionA = GmemTiledCopyA::NumValSrc;
  static constexpr int TransactionB = GmemTiledCopyB::NumValSrc;
  // SRSRC dword1 selects TC L1 cache banks when swizzle_enable is set.
  // The swizzle stride is 256 bytes for A and 128 bytes for B.
  static constexpr uint32_t CacheSwizzleStrideA = 256;
  static constexpr uint32_t CacheSwizzleStrideB = 128;

  // Contiguous storage locates each expert by its row origin; its expert
  // pitch is never applied.
  using EffectiveStrideA = decltype(hute::make_stride(
      hute::get<0>(StrideA{}), hute::get<1>(StrideA{}), int64_t{}));

 public:
  struct alignas(16) SharedStorage {
    ElementA smem_a[Stages * BM * BK];
  };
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

  template <class ProblemShape>
  static hytlass::Status can_implement(ProblemShape const& problem,
                                       Arguments const& args) {
    using hute::get;
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    auto const unsupported = hytlass::Status::kErrorNotSupported;
    auto const misaligned = hytlass::Status::kErrorMisalignedOperand;
    if constexpr (hute::is_same_v<ElementAccumulator, int32_t>) {
      // Clamp is disabled. This bounds every partial sum over signed bytes.
      constexpr int MaxK = std::numeric_limits<int32_t>::max() / (128 * 128);
      if (problem.k > MaxK) return unsupported;
    }
    bool const masked = hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)>;
    // ColumnMajor carries its leading stride and expert pitch directly.
    auto const unpacked_invalid = [&] {
      if constexpr (PhysicalB::Packed) return false;
      else return get<0>(args.dB) < problem.k || get<2>(args.dB) < 0;
    };
    if (problem.groups() <= 0 || problem.n <= 0 || problem.k <= 0 ||
        !args.ptr_B || get<0>(args.dA) < problem.k || get<1>(args.dA) != 1 ||
        (masked && get<2>(args.dA) < 0) || unpacked_invalid())
      return invalid;
    // A K residue and every A row/expert origin keep whole A transactions;
    // B transactions are K-contiguous within each N column, so a ColumnMajor
    // column and expert origin keep whole B transactions too.
    if (problem.k % TransactionA || problem.k % TransactionB ||
        uintptr_t(args.ptr_B) % (TransactionB * sizeof(ElementB)) ||
        get<0>(args.dA) % TransactionA ||
        (masked && get<2>(args.dA) % TransactionA))
      return misaligned;
    StrideB physical;
    int64_t b_span = 0;
    if (!PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                   b_span))
      return invalid;
    if constexpr (!PhysicalB::Packed) {
      if (problem.n > 1 && get<0>(physical) % TransactionB) return misaligned;
    }
    constexpr uint64_t max_base = hute::MubufSrsrc::kMaxBaseAddressBytes;
    constexpr uint64_t max_extent = hute::MubufSrsrc::kMaxExtentBytes;
    uint64_t const b_pitch = uint64_t(PhysicalB::expert_stride(physical));
    uint64_t const b_base = uintptr_t(args.ptr_B);
    uint64_t const groups = uint64_t(problem.groups());
    if (groups > 1 && b_pitch % TransactionB) return misaligned;
    if constexpr (!PhysicalB::Packed) {
      // Include out-of-domain transactions of the last whole N tile: they
      // may return descriptor OOB zero, but their offsets must never wrap.
      uint64_t const k = uint64_t(problem.k);
      uint64_t const ldb = uint64_t(get<0>(physical));
      uint64_t const last_n = (uint64_t(problem.n) + BN - 1) / BN * BN - 1;
      if (k > max_extent || (problem.n > 1 && last_n > (max_extent - k) / ldb))
        return unsupported;
      if (groups > 1 && b_pitch < uint64_t(b_span)) return invalid;
    }
    if (uint64_t(b_span) > max_extent || b_base > max_base ||
        uint64_t(b_span) > max_base - b_base + 1 ||
        (groups > 1 &&
         b_pitch > (max_base - b_base + 1 - uint64_t(b_span)) / (groups - 1)))
      return unsupported;
    if (!problem.total_valid_rows) return hytlass::Status::kSuccess;
    if (!args.ptr_A || problem.maximum_capacity() <= 0) return invalid;
    if (uintptr_t(args.ptr_A) % (TransactionA * sizeof(ElementA))) return misaligned;
    // rows bounds one work's descriptor; global_rows bounds the whole A view.
    uint64_t const rows = uint64_t(problem.maximum_group_capacity());
    uint64_t const global_rows = uint64_t(problem.maximum_capacity());
    uint64_t const lda = uint64_t(get<0>(args.dA));
    uint64_t const k = uint64_t(problem.k);
    uint64_t const base = uintptr_t(args.ptr_A);
    if (k > max_extent || (rows && rows - 1 > (max_extent - k) / lda))
      return unsupported;
    // Every issued M16 transaction offset of a whole BM tile stays
    // representable, so an out-of-range row never wraps back into the work.
    uint64_t const last_row = (global_rows + BM - 1) / BM * BM - 1;
    if (last_row > (max_extent - k) / lda) return unsupported;
    uint64_t const span = (global_rows - 1) * lda + k;
    if (masked && groups > 1 && uint64_t(get<2>(args.dA)) < span)
      return invalid;
    if (base > max_base || span > max_base - base + 1 ||
        (masked && groups > 1 &&
         uint64_t(get<2>(args.dA)) >
             (max_base - base + 1 - span) / (groups - 1)))
      return unsupported;
    return hytlass::Status::kSuccess;
  }
  // Regular issues full tiles. The descriptor zero-fills excess rows,
  // and the epilogue skips stores outside the M/N extents.
  // A K tail needs Guarded because zero B padding cannot mask a NaN in A.
  // Regular PackedK64N32 requires packed K to equal logical K.
  template <class ProblemShape>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(ProblemShape const& problem,
                                        Params const& args) {
    if constexpr (PhysicalB::Packed)
      return problem.k % BK == 0 && args.dB.k == problem.k;
    else
      return problem.k % BK == 0;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }
  template <class ProblemShape>
  static hytlass::Status initialize_workspace(ProblemShape const&,
                                              Arguments const&, void*,
                                              hipStream_t) {
    return hytlass::Status::kSuccess;
  }
  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const& problem,
                                        Arguments const& args, void*) {
    StrideB physical;
    int64_t span = 0;
    (void)PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                    span);
    bool const masked = hytlass::example::moe::detail::is_masked_problem_v<decltype(problem)>;
    auto dA = hute::make_stride(
        hute::get<0>(args.dA), hute::get<1>(args.dA),
        masked ? int64_t(hute::get<2>(args.dA)) : int64_t(0));
    return {args.ptr_A,
            dA,
            args.ptr_B,
            physical,
            problem.total_valid_rows && masked
                ? uint32_t((problem.maximum_capacity() - 1) *
                               hute::get<0>(args.dA) +
                           problem.k)
                : 0,
            uint32_t(span)};
  }

  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& args,
                               hytlass::example::moe::kernel::WorkTile const& work) {
    using namespace hute;

    static_assert(SupportsProblemShape<Problem>,
                  "BufferLdsA supports Masked and Contiguous storage.");
    // Each work applies its expert pitch (Masked) or row origin (Contiguous)
    // once; the descriptor then bounds exactly that work's capacity rows.
    auto ptr_A = args.ptr_A + hytlass::example::moe::detail::expert_a_offset<Problem>(
        get<0>(args.dA), get<2>(args.dA), work);
    uint32_t a_extent;
    if constexpr (hytlass::example::moe::detail::is_masked_problem_v<Problem>) {
      a_extent = args.a_srsrc_extent_bytes;
    } else {
      a_extent = uint32_t((work.capacity - 1) * int64_t(get<0>(args.dA)) +
                          problem.k);
    }
    srsrc_a_ = make_mubuf_srsrc(
        ptr_A, a_extent,
        make_mubuf_copy_control(true, CacheSwizzleStrideA));
    auto mA = make_tensor(make_mubuf_ptr<ElementA const>(srsrc_a_),
                          make_shape(work.capacity, problem.k),
                          make_stride(uint32_t(get<0>(args.dA)), _1{}));
    auto mB = hytlass::example::moe::detail::bind_expert_b<PhysicalB>(
        srsrc_b_, args.ptr_B, problem.n, problem.k, work.expert,
        args.dB, args.b_srsrc_extent_bytes, make_mubuf_copy_control(true, CacheSwizzleStrideB));
    return make_tuple(mA, mB);
  }

  template <hytlass::example::moe::kernel::OperandPath Path, class FrgTensorC,
            class TensorA, class TensorB>
  HUTE_DEVICE void operator()(FrgTensorC& accum, TensorA const& gA,
                              TensorB const& gB, hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count, int thread_idx,
                              SharedStorage& shared_storage) {
    using namespace hute;

    constexpr bool GuardedAccessPath =
        Path == hytlass::example::moe::kernel::OperandPath::GuardedAccess;
    int const lane_idx = thread_idx % 64;
    int const warp_idx = thread_idx / 64;
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cA_register_order =
        make_tensor(counting_iterator<int>{0},
                    make_layout(Shape<Int<BM>, Int<BK>>{}, LayoutRight{}));
    auto cB_register_order =
        make_tensor(counting_iterator<int>{0},
                    make_layout(Shape<Int<BN>, Int<BK>>{}, LayoutRight{}));
    auto tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(cA_register_order));
    auto tCrB0 =
        thr_mma.make_fragment_B(thr_mma.partition_B(cB_register_order));
    auto tCrB1 =
        thr_mma.make_fragment_B(thr_mma.partition_B(cB_register_order));
    GmemTiledCopyA gmem_tiled_copy_a;
    GmemTiledCopyB gmem_tiled_copy_b;
    auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(lane_idx);
    auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
    auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
    auto thr_copy_A = s2r_tiled_copy_a.get_slice(thread_idx);
    auto tCrA_copy_view = thr_copy_A.retile_D(tCrA);
    auto tCrB0_copy_view = gmem_thr_copy_b.retile_D(tCrB0);
    auto tCrB1_copy_view = gmem_thr_copy_b.retile_D(tCrB1);
    auto tBgB = gmem_thr_copy_b.partition_S(gB);
    auto tBcB = gmem_thr_copy_b.partition_S(local_tile(
        make_identity_tensor(make_shape(Int<BN>{}, logical_k)),
        Shape<Int<BN>, Int<BK>>{}, make_coord(_0{}, _)));

    auto issue_a = [&](int k_tile_idx, auto write_stage) {
      auto sA = make_tensor(
          make_smem_ptr(shared_storage.smem_a + int(write_stage) * BM * BK),
          SmemLayoutA{});
      // The given M16 x K64 units of one M16 row block: each lane issues one
      // 16-byte DirectToLds transaction per unit.
      auto issue_m16 = [&](int m16_idx, auto const& k64_indices) {
        auto tAgA = gmem_thr_copy_a.partition_S(
            local_tile(gA(_, _, k_tile_idx), Shape<_16, Int<BK>>{},
                       make_coord(m16_idx, _0{})));
        auto tAsA = gmem_thr_copy_a.partition_D(
            local_tile(sA, Shape<_16, Int<BK>>{}, make_coord(m16_idx, _0{})));
        auto tAcA = gmem_thr_copy_a.partition_S(
            local_tile(make_identity_tensor(Shape<Int<BM>, Int<BK>>{}),
                       Shape<_16, Int<BK>>{}, make_coord(m16_idx, _0{})));
        for_each(k64_indices, [&](auto k64_idx) {
          auto tAgA_transaction = tAgA(_, _0{}, k64_idx);
          auto tAsA_transaction = tAsA(_, _0{}, k64_idx);
          if constexpr (GuardedAccessPath) {
            auto coord = tAcA(_0{}, _0{}, k64_idx);
            bool const valid = get<0>(coord) < work.valid_rows &&
                               int64_t(k_tile_idx) * BK + get<1>(coord) + TransactionA <=
                                   logical_k;
            copy(gmem_tiled_copy_a.with(
                     MubufTransactionMask<1>{valid ? 1u : 0u}),
                 tAgA_transaction, tAsA_transaction);
          } else {
            copy(gmem_tiled_copy_a, tAgA_transaction, tAsA_transaction);
          }
        });
      };
      if constexpr (M16Tiles % Warps == 0) {
        // Whole M16 row blocks per warp, all K64 units of a block in turn.
        for_each(make_seq<M16Tiles / Warps>{}, [&](auto m_round) {
          issue_m16(warp_idx + int(m_round) * Warps, make_seq<K64Tiles>{});
        });
      } else {
        // Units in K64-major order, distributed round-robin over the warps;
        // the warp-uniform bound only cuts the last round.
        constexpr int Units = M16Tiles * K64Tiles;
        for_each(make_seq<(Units + Warps - 1) / Warps>{}, [&](auto round) {
          int const unit = warp_idx + int(round) * Warps;
          if (Units % Warps == 0 || unit < Units)
            issue_m16(unit % M16Tiles, make_tuple(unit / M16Tiles));
        });
      }
    };
    auto issue_b = [&](int k_tile_idx, auto& tCrB, auto& tCrB_copy_view) {
      if constexpr (GuardedAccessPath) {
        // A masked transaction reads the out-of-range voffset and the
        // hardware zero-fills it: no branch per transaction and no clear.
        auto tBgB_transactions = group_modes<1, 3>(tBgB(_, _, _, k_tile_idx));
        auto tCrB_transactions = group_modes<1, 3>(tCrB_copy_view);
        auto tBcB_transactions = group_modes<1, 3>(tBcB(_, _, _, k_tile_idx));
        for_each(make_seq<decltype(size<1>(tCrB_transactions))::value>{},
                 [&](auto i) {
                   auto coord = tBcB_transactions(_0{}, i);
                   bool const valid =
                       get<0>(coord) < work.valid_cols &&
                       get<1>(coord) + TransactionB <= logical_k;
                   copy(gmem_tiled_copy_b.with(
                            MubufTransactionMask<1>{valid ? 1u : 0u}),
                        tBgB_transactions(_, i), tCrB_transactions(_, i));
                 });
      } else {
        copy(gmem_tiled_copy_b, tBgB(_, _, _, k_tile_idx), tCrB_copy_view);
      }
    };
    auto copy_a = [&](auto read_stage) {
      auto sA = make_tensor(
          make_smem_ptr(shared_storage.smem_a + int(read_stage) * BM * BK),
          SmemLayoutA{});
      auto tCsA = thr_copy_A.partition_S(sA);
      copy(s2r_tiled_copy_a, tCsA, tCrA_copy_view);
    };
    auto consume = [&](auto const& tCrB) {
      // Empty M16 panels participate in LDS coordination but skip MMA.
      for_each(make_seq<decltype(size<1>(tCrA))::value>{}, [&](auto mma_m_idx) {
        int const m16_origin = [&]() {
          if constexpr (hute::size<1>(WarpLayout{}) == 1) {
            return int(mma_m_idx) * 16;
          } else {
            // Lane zero supplies the M16 origin for every lane of this warp.
            // The real MMA partition owns the M-warp and repeat offsets.
            auto tCcA_warp = tiled_mma.get_thread_slice(warp_idx * 64).partition_A(
                make_identity_tensor(Shape<Int<BM>, Int<BK>>{}));
            return int(get<0>(tCcA_warp(_0{}, mma_m_idx, _0{})));
          }
        }();
        if (m16_origin < work.valid_rows) {
          for_each(
              make_seq<decltype(size<2>(tCrA))::value>{}, [&](auto mma_k_idx) {
                for_each(make_seq<decltype(size<1>(tCrB))::value>{},
                         [&](auto mma_n_idx) {
                           hute::gemm(tiled_mma, tCrA(_, mma_m_idx, mma_k_idx),
                                      tCrB(_, mma_n_idx, mma_k_idx),
                                      accum(_, mma_m_idx, mma_n_idx));
                         });
              });
        }
      });
    };
    // Read A after the stage barrier. Issue next-stage A before B
    // so the stage wait can leave the later B loads in flight.
    auto step = [&](int next_k_tile, auto read_stage, auto& tCrB_next,
                    auto& tCrB_next_copy_view, auto const& tCrB) {
      constexpr auto write_stage = Int<1 - decltype(read_stage)::value>{};
      copy_a(read_stage);
      issue_a(next_k_tile, write_stage);
      issue_b(next_k_tile, tCrB_next, tCrB_next_copy_view);
      asyncmark();
      consume(tCrB);
    };
    issue_a(0, _0{});
    issue_b(0, tCrB0, tCrB0_copy_view);
    asyncmark();
    wait_asyncmark<0>();
    __syncthreads();
    int k_tile_idx = 1;
    // Use one loop exit so both halves share the same accumulator.
    if (k_tile_idx + 1 < k_tile_count) {
      do {
        step(k_tile_idx, _0{}, tCrB1, tCrB1_copy_view, tCrB0);
        wait_asyncmark<0>();
        __syncthreads();
        step(k_tile_idx + 1, _1{}, tCrB0, tCrB0_copy_view, tCrB1);
        wait_asyncmark<0>();
        __syncthreads();
        k_tile_idx += 2;
      } while (k_tile_idx + 1 < k_tile_count);
    }
    if (k_tile_idx < k_tile_count) {
      step(k_tile_idx, _0{}, tCrB1, tCrB1_copy_view, tCrB0);
      wait_asyncmark<0>();
      __syncthreads();
      copy_a(_1{});
      consume(tCrB1);
    } else {
      copy_a(_0{});
      consume(tCrB0);
    }
    // Retire all A readers before the epilogue overlays this region with
    // scales.
    __syncthreads();
  }

 private:
  hute::MubufSrsrc srsrc_a_;
  hute::MubufSrsrc srsrc_b_;
};
}  // namespace hytlass::gemm::collective
