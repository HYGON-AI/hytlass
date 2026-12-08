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



#include "../../layout/moe_weight.hpp"
#include "../dispatch_policy.hpp"
#include "input_binding.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_traits_gfx936.hpp"
#include "hytlass/arch/arch.h"
#include "hytlass/gemm/collective/collective_mma.hpp"

namespace hytlass::gemm::collective {

template <int Stages, class ClusterShape, class TileShape_, class ElementA_,
          class StrideA_, class ElementB_, class StrideB_, class TiledMma_,
          class GmemTiledCopyA, class SmemLayoutA, class SmemCopyAtomA,
          class TransformA, class GmemTiledCopyB, class SmemLayoutB,
          class SmemCopyAtomB, class TransformB>
struct CollectiveMma<
    hytlass::example::moe::collective::MainloopDispatch<
        Stages, hytlass::arch::Gfx938, ClusterShape,
        hytlass::example::moe::collective::KernelBufferLdsARegisterBN>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_,
    GmemTiledCopyA, SmemLayoutA, SmemCopyAtomA, TransformA, GmemTiledCopyB,
    SmemLayoutB, SmemCopyAtomB, TransformB> {
  static_assert(hute::is_same_v<SmemLayoutB,void> && hute::is_same_v<SmemCopyAtomB,void>,
                "This mainloop has no B shared-memory operand slots.");
  static_assert(hute::is_same_v<TransformA,hute::identity> && hute::is_same_v<TransformB,hute::identity>,
                "This mainloop implements identity transforms only.");
  using Schedule =
      hytlass::example::moe::collective::KernelBufferLdsARegisterBN;
  using DispatchPolicy =
      hytlass::example::moe::collective::MainloopDispatch<
          Stages, hytlass::arch::Gfx938, ClusterShape, Schedule>;
  using TileShape = TileShape_;
  using TiledMma = TiledMma_;
  static_assert(
      hytlass::example::moe::detail::
          has_complete_moe_mma_warps<TiledMma, TileShape>(),
      "MoE requires complete warp64 MMA owners, no K-warp duplication, and whole C tiles.");
  static_assert(Stages == 2 &&
                    hute::is_same_v<ClusterShape,
                                    hute::Shape<hute::_1, hute::_1, hute::_1>>,
                "MoE pipelines require two stages and a single-CTA cluster.");
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using PhysicalB =
      hytlass::example::moe::layout::detail::BStorageTraits<StrideB>;

  static constexpr int kThreadCount = hute::size(TiledMma{});
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      hytlass::example::moe::detail::is_contiguous_problem_v<Problem> ||
      hytlass::example::moe::detail::is_masked_problem_v<Problem>;

 private:
  static constexpr int BM = hute::size<0>(TileShape{});
  static constexpr int BN = hute::size<1>(TileShape{});
  static constexpr int BK = hute::size<2>(TileShape{});
  // Split each BK tile into K64 windows. Process pairs as K128 cycles
  // and drain a remaining single window separately.
  static constexpr int WindowK = 64;
  static constexpr int Warps = kThreadCount / 64;
  static constexpr int PanelsPerWarp = BM / (16 * Warps);
  static constexpr int WarpMPanel = hute::tile_size<0>(GmemTiledCopyA{});
  static constexpr int NChunk = BN / 2;
  static constexpr int CopyA = GmemTiledCopyA::NumValSrc;
  static constexpr int CopyB = GmemTiledCopyB::NumValSrc;
  static constexpr int StageElements = hute::cosize(SmemLayoutA{});

  static_assert(Stages == 2 && BK > 0 && BK % WindowK == 0 &&
                    WarpMPanel == 16 && BM % (16 * Warps) == 0 &&
                    hute::tile_size<1>(GmemTiledCopyA{}) == WindowK &&
                    StageElements == BM * WindowK && CopyA == 16 &&
                    CopyB > 0 && 16 % CopyB == 0,
                "Uniform A-panel loaders must cover two complete K64 stages.");

 public:
  struct alignas(16) SharedStorage {
    ElementA smem_a[Stages * StageElements];
  };

  struct Arguments {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
  };

  struct Params {
    ElementA const* ptr_A;
    int64_t lda;
    ElementB const* ptr_B;
    StrideB dB;
    uint32_t b_extent;
  };
  struct MaskedParams : Params {
    int64_t a_expert_stride;
  };
  template <class Problem>
  using ParamsFor = hute::conditional_t<
      hytlass::example::moe::detail::is_masked_problem_v<Problem>,
      MaskedParams, Params>;

 private:
  // BStorageTraits owns the layout and physical span. A zero pitch in a
  // packed argument requests consecutive expert allocations.
  template <class Problem>
  static bool resolve_b(Problem const& problem, StrideB const& input,
                        StrideB& physical, int64_t& span) {
    if (!PhysicalB::resolve_stride(problem.n, problem.k, input, physical,
                                   span)) {
      return false;
    }
    return problem.groups() == 1 || PhysicalB::expert_stride(physical) >= span;
  }

 public:
  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                      Arguments const& args) {
    using hute::get;
    constexpr bool masked =
        hytlass::example::moe::detail::is_masked_problem_v<Problem>;
    constexpr auto invalid = hytlass::Status::kErrorInvalidProblem;
    constexpr auto misaligned = hytlass::Status::kErrorMisalignedOperand;
    constexpr auto unsupported = hytlass::Status::kErrorNotSupported;
    constexpr uint64_t max_base = hute::MubufSrsrc::kMaxBaseAddressBytes;
    constexpr uint64_t max_extent = hute::MubufSrsrc::kMaxExtentBytes;
    int64_t const lda = get<0>(args.dA);
    if (!args.ptr_B || lda < problem.k) return invalid;
    if (problem.k % CopyA || problem.k % CopyB || lda % CopyA ||
        uintptr_t(args.ptr_B) % CopyB) {
      return misaligned;
    }

    StrideB physical;
    int64_t b_span = 0;
    if (!resolve_b(problem, args.dB, physical, b_span)) return invalid;
    uint64_t const b_pitch = PhysicalB::expert_stride(physical);
    if (problem.groups() > 1 && b_pitch % CopyB) return misaligned;
    if constexpr (!PhysicalB::Packed) {
      if (problem.n > 1 && get<0>(physical) % CopyB) return misaligned;
    }
    uint64_t const b_base = uintptr_t(args.ptr_B);
    uint64_t const last_expert = problem.groups() - 1;
    if (uint64_t(b_span) > max_extent || b_base > max_base ||
        uint64_t(b_span) > max_base - b_base + 1 ||
        (last_expert &&
         b_pitch > (max_base - b_base + 1 - b_span) / last_expert)) {
      return unsupported;
    }

    if (problem.total_valid_rows == 0) return hytlass::Status::kSuccess;
    if (!args.ptr_A || problem.maximum_capacity() <= 0 ||
        (masked && get<2>(args.dA) < 0))
      return invalid;
    uint64_t const a_base = uintptr_t(args.ptr_A);
    if (a_base % CopyA ||
        (masked && last_expert && get<2>(args.dA) % CopyA))
      return misaligned;
    uint64_t const k = problem.k;
    uint64_t const group_rows = problem.maximum_group_capacity();
    uint64_t const storage_rows = problem.maximum_capacity();
    if (k > max_extent || a_base > max_base || k > max_base - a_base + 1 ||
        (group_rows && group_rows - 1 > (max_extent - k) / lda) ||
        (storage_rows &&
         storage_rows - 1 > (max_base - a_base + 1 - k) / lda)) {
      return unsupported;
    }
    if constexpr (masked) {
      if (last_expert) {
        uint64_t const a_span = (storage_rows - 1) * lda + k;
        uint64_t const a_pitch = uint64_t(get<2>(args.dA));
        if (a_pitch < a_span) return invalid;
        if (a_pitch > (max_base - a_base + 1 - a_span) / last_expert)
          return unsupported;
      }
    }
    return hytlass::Status::kSuccess;
  }

  template <class Problem>
  HUTE_HOST_DEVICE static bool is_regular_access_problem(Problem const& problem,
                                        Params const&) {
    if constexpr (hytlass::example::moe::detail::
                      is_masked_problem_v<Problem>) {
      if (problem.maximum_capacity() % BM) return false;
    }
    return problem.n % BN == 0 && problem.k % WindowK == 0;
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
    int64_t span = 0;
    (void)resolve_b(problem, args.dB, physical, span);
    Params params{args.ptr_A, hute::get<0>(args.dA), args.ptr_B, physical,
                  uint32_t(span)};
    if constexpr (hytlass::example::moe::detail::
                      is_masked_problem_v<Problem>) {
      return {params, hute::get<2>(args.dA)};
    } else {
      return params;
    }
  }

  template <class Problem>
  HUTE_DEVICE auto make_inputs(
      Problem const& problem, ParamsFor<Problem> const& params,
      hytlass::example::moe::kernel::WorkTile const& work) {
    using namespace hute;
    static_assert(SupportsProblemShape<Problem>);
    using hytlass::example::moe::detail::bind_expert_b;
    auto ptr_a = [&] {
      if constexpr (hytlass::example::moe::detail::
                        is_masked_problem_v<Problem>) {
        return params.ptr_A + work.expert * params.a_expert_stride;
      } else {
        return params.ptr_A + work.row_origin * params.lda;
      }
    }();
    auto extent_a = uint32_t((work.capacity - 1) * params.lda + problem.k);
    srsrc_a_ = make_mubuf_srsrc(
        ptr_a, extent_a, make_mubuf_copy_control(true, 128));
    auto mA = make_tensor(make_mubuf_ptr<ElementA const>(srsrc_a_),
                          make_shape(work.capacity, problem.k),
                          make_stride(uint32_t(params.lda), _1{}));
    auto mB = bind_expert_b<PhysicalB>(
        srsrc_b_, params.ptr_B, problem.n, problem.k, work.expert, params.dB,
        params.b_extent, make_mubuf_copy_control(true, 64));
    return make_tuple(mA, mB);
  }

  template <hytlass::example::moe::kernel::OperandPath Path, class Accumulator,
            class TensorA, class TensorB>
  HUTE_DEVICE void operator()(
      Accumulator& accum, TensorA const& gA_bk, TensorB const& gB_bk,
      hytlass::example::moe::kernel::WorkTile const& work, int64_t logical_k, int32_t k_tile_count, int thread_idx,
      SharedStorage& storage) {
    using namespace hute;
    using hytlass::example::moe::kernel::OperandPath;
    constexpr bool Guarded = Path == OperandPath::GuardedAccess;
    int const warp = thread_idx / 64;
    auto windows = [](auto const& input) {
      if constexpr (BK == WindowK) return input;
      else return local_tile(group_modes<1, 3>(input),
                             Shape<Int<BM>, Int<WindowK>>{}, make_coord(_0{}, _));
    };
    auto gA = windows(gA_bk);
    auto gB = [&] {
      if constexpr (BK == WindowK) return gB_bk;
      else return local_tile(group_modes<1, 3>(gB_bk),
                             Shape<Int<BN>, Int<WindowK>>{}, make_coord(_0{}, _));
    }();

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto gmem_tiled_copy_a = GmemTiledCopyA{};
    auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(thread_idx % 64);
    auto s2r_tiled_copy_a = make_tiled_copy_A_atom(SmemCopyAtomA{}, tiled_mma);
    auto s2r_thr_copy_a = s2r_tiled_copy_a.get_slice(thread_idx);
    auto gmem_tiled_copy_b = GmemTiledCopyB{};
    auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(thread_idx);
    auto cA = make_identity_tensor(Shape<Int<BM>, Int<WindowK>>{});
    auto cB = make_identity_tensor(Shape<Int<NChunk>, Int<WindowK>>{});

    auto smem_stage = [&](auto stage) {
      return make_tensor(make_smem_ptr(storage.smem_a + stage * StageElements),
                         SmemLayoutA{});
    };
    auto issue_a = [&](int k_tile, auto stage) {
      for_each(make_seq<PanelsPerWarp>{}, [&](auto round) {
        auto panel = [&](auto const& tensor) {
          return local_tile(tensor, Shape<Int<WarpMPanel>, Int<WindowK>>{},
                            make_coord(warp + int(round) * Warps, _0{}));
        };
        auto tAgA = gmem_thr_copy_a.partition_S(panel(gA(_, _, k_tile)));
        auto tAsA = gmem_thr_copy_a.partition_D(panel(smem_stage(stage)));
        if constexpr (Guarded) {
          auto tAcA = gmem_thr_copy_a.partition_S(panel(cA));
          auto coord = tAcA(_0{}, _0{}, _0{});
          bool const valid = get<0>(coord) < work.readable_rows &&
                             int64_t(k_tile) * WindowK + get<1>(coord) + CopyA <= logical_k;
          copy(gmem_tiled_copy_a.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
               tAgA, tAsA);
        } else {
          copy(gmem_tiled_copy_a, tAgA, tAsA);
        }
      });
    };
    auto read_a = [&](auto stage, auto& fragment) {
      auto tAsA = s2r_thr_copy_a.partition_S(smem_stage(stage));
      auto tArA = s2r_thr_copy_a.retile_D(fragment);
      copy(s2r_tiled_copy_a, tAsA, tArA);
    };
    auto issue_b = [&](int k_tile, auto chunk, auto& fragment) {
      // Keep lane offsets fixed across K64 slices. The CTA tensor supplies
      // the uniform K displacement with the correct PackedK64N16 N pitch.
      auto first = local_tile(gB(_, _, _0{}), Shape<Int<NChunk>, Int<WindowK>>{},
                              make_coord(chunk, _0{}));
      uint32_t const k_offset = uint32_t(gB.layout()(_0{}, _0{}, k_tile));
      auto b = make_tensor(first.data().add_uniform_elements(k_offset),
                           first.layout());
      auto tBgB = gmem_thr_copy_b.partition_S(b);
      auto tBrB = gmem_thr_copy_b.retile_D(fragment);
      if constexpr (Guarded) {
        auto tBcB = gmem_thr_copy_b.partition_S(cB);
        if constexpr (CopyB == 16) {
          for_each(make_seq<decltype(size<1>(tBrB))::value>{}, [&](auto n) {
            auto coord = tBcB(_0{}, n, _0{});
            bool const valid = chunk * NChunk + get<0>(coord) < work.valid_cols &&
                               int64_t(k_tile) * WindowK + get<1>(coord) + CopyB <= logical_k;
            copy(gmem_tiled_copy_b.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
                 tBgB(_, n, _0{}), tBrB(_, n, _0{}));
          });
        } else {
          auto sources = group_modes<1, 3>(tBgB);
          auto targets = group_modes<1, 3>(tBrB);
          auto coords = group_modes<1, 3>(tBcB);
          for_each(make_seq<decltype(size<1>(targets))::value>{}, [&](auto i) {
            auto coord = coords(_0{}, i);
            bool const valid = chunk * NChunk + get<0>(coord) < work.valid_cols &&
                int64_t(k_tile) * WindowK + get<1>(coord) + CopyB <= logical_k;
            copy(gmem_tiled_copy_b.with(MubufTransactionMask<1>{valid ? 1u : 0u}),
                 sources(_, i), targets(_, i));
          });
        }
      } else {
        copy(gmem_tiled_copy_b, tBgB, tBrB);
      }
    };

    auto a0 = thr_mma.partition_fragment_A(smem_stage(_0{}));
    auto a1 = make_tensor_like(a0);
    auto b_window = local_tile(gB(_, _, _0{}), Shape<Int<NChunk>, Int<WindowK>>{},
                               make_coord(_0{}, _0{}));
    auto b00 = thr_mma.partition_fragment_B(b_window);
    auto b01 = make_tensor_like(b00);
    auto b10 = make_tensor_like(b00);
    auto b11 = make_tensor_like(b00);

    constexpr int NRepeats = decltype(size<1>(b00))::value;
    auto consume = [&](auto chunk, auto const& a, auto const& b) {
      for_each(make_seq<decltype(size<1>(a))::value>{}, [&](auto m) {
        for_each(make_seq<NRepeats>{}, [&](auto n) {
          auto c = accum(_, m, chunk * Int<NRepeats>{} + n);
          for_each(make_seq<decltype(size<2>(a))::value>{}, [&](auto k) {
            hute::gemm(tiled_mma, a(_, m, k), b(_, n, k), c);
          });
        });
      });
    };

    // k_tiles counts K64 slices. Pair them into K128 cycles, with an
    // independent single K64 drain when the count is odd.
    int const k_tiles = [&] {
      if constexpr (BK == WindowK) return k_tile_count;
      else {
        int64_t const covered = int64_t(k_tile_count) * (BK / WindowK);
        int64_t const valid = (logical_k + WindowK - 1) / WindowK;
        return int(covered < valid ? covered : valid);
      }
    }();
    issue_a(0, _0{});
    if (k_tiles > 1) issue_a(1, _1{});
    asyncmark();
    issue_b(0, _0{}, b00);
    if (k_tiles > 1) issue_b(1, _0{}, b01);
    int k_tile = 0;
    for (; k_tile + 1 < k_tiles; k_tile += 2) {
      wait_asyncmark<0>();
      s_barrier();
      read_a(_0{}, a0);
      read_a(_1{}, a1);
      // Keep the LDS reads ahead of the next B loads.
      hute::scheduler_barrier();

      issue_b(k_tile, _1{}, b10);
      issue_b(k_tile + 1, _1{}, b11);
      consume(_0{}, a0, b00);
      consume(_0{}, a1, b01);

      // All warp readers must retire before either LDS half is overwritten.
      // The last N chunk consumes only registers while next A is in flight.
      if (k_tile + 2 < k_tiles) {
        wait_lgkmcnt<0>();
        s_barrier();
        issue_a(k_tile + 2, _0{});
        if (k_tile + 3 < k_tiles) {
          issue_a(k_tile + 3, _1{});
        }
        asyncmark();
        // Refill the first N chunk while the last MMAs read the second.
        issue_b(k_tile + 2, _0{}, b00);
        if (k_tile + 3 < k_tiles) issue_b(k_tile + 3, _0{}, b01);
      }
      consume(_1{}, a0, b10);
      consume(_1{}, a1, b11);
    }

    if (k_tile < k_tiles) {
      issue_b(k_tile, _1{}, b10);
      wait_asyncmark<0>();
      s_barrier();
      read_a(_0{}, a0);
      consume(_0{}, a0, b00);
      consume(_1{}, a0, b10);
    }
  }

 private:
  hute::MubufSrsrc srsrc_a_;
  hute::MubufSrsrc srsrc_b_;
};

}  // namespace hytlass::gemm::collective
