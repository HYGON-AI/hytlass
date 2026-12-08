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

#include "../../moe_problem_shape.hpp"
#include "hute/arch/util.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/tensor.hpp"
#include "../../layout/moe_weight.hpp"

namespace hytlass::example::moe::detail {

// These pipelines address complete warp64 participants and accumulate each C
// coordinate once. Check the supplied composition as well as Builder callers.
template <class TiledMma, class TileShape>
constexpr bool has_complete_moe_mma_warps() {
  using AtomShape = typename TiledMma::Shape_MNK;
  using Threads = typename TiledMma::ThrLayoutVMNK;
  constexpr int count = hute::size(Threads{});
  if constexpr (hute::size<0>(AtomShape{}) != 16 ||
                hute::size<1>(AtomShape{}) != 16 ||
                hute::size<2>(AtomShape{}) != 32 ||
                hute::size<0>(Threads{}) != 64 ||
                hute::size<3>(Threads{}) != 1 || count > 1024 || count < 64)
    return false;
  if (hute::size<0>(TileShape{}) <= 0 ||
      hute::size<1>(TileShape{}) <= 0 ||
      hute::size<2>(TileShape{}) <= 0 ||
      hute::size<0>(TileShape{}) % hute::tile_size<0>(TiledMma{}) ||
      hute::size<1>(TileShape{}) % hute::tile_size<1>(TiledMma{}))
    return false;
  bool seen[1024]{};
  for (int i = 0; i < count; ++i) {
    int const physical = Threads{}(i);
    if (physical < 0 || physical >= count || seen[physical]) return false;
    seen[physical] = true;
  }
  return true;
}

template <class CopyA, int BM, int WindowK, int LoaderWarps, int WarpSize,
          int Slot>
inline constexpr bool loader_row_slot_matches_v = [] {
  using namespace hute;
  using LaneToThread = typename CopyA::AtomThrID;
  using CopyOp = typename CopyA::Traits::CopyOp;
  constexpr int Transactions = CopyOp::kTransactionCount;
  constexpr int ValuesPerTransaction = CopyA::NumValSrc / Transactions;
  constexpr int ValuesPerLoader = BM / LoaderWarps * WindowK;
  constexpr auto source = group<1, -1>(CopyA::tidfrg_S(
      make_layout(Shape<Int<BM>, Int<WindowK>>{}, LayoutRight{})));
  constexpr int Warp = Slot / Transactions;
  constexpr int Value = (Slot % Transactions) * ValuesPerTransaction;
  constexpr int Begin = Warp * ValuesPerLoader;
  constexpr int End = Begin + ValuesPerLoader;
  for (int lane = 0; lane < WarpSize; ++lane) {
    const int participant = int(LaneToThread{}(lane));
    if (participant < 0 || participant >= WarpSize) return false;
    const int offset = int(source(Warp * WarpSize + participant, Value));
    if (offset < Begin || offset >= End) return false;
  }
  return true;
}();

template <class CopyA, int BM, int WindowK, int LoaderWarps, int WarpSize,
          int... Slots>
constexpr bool has_loader_row_mapping(hute::seq<Slots...>) {
  return (loader_row_slot_matches_v<CopyA, BM, WindowK, LoaderWarps, WarpSize,
                                     Slots> && ...);
}

template <class Problem>
HUTE_DEVICE constexpr int64_t expert_a_offset(int64_t lda, int64_t expert_pitch,
                                              kernel::WorkTile const& work) {
  if constexpr (is_masked_problem_v<Problem>) {
    return int64_t(work.expert) * expert_pitch;
  } else {
    return work.row_origin * lda;
  }
}

template <class PhysicalB, class ElementB, class StrideB>
HUTE_DEVICE auto bind_expert_b(hute::MubufSrsrc& srsrc, ElementB const* ptr_B,
                               int64_t n, int64_t k, int32_t expert,
                               StrideB const& dB, uint32_t extent_bytes,
                               hute::MubufCopyControl const& control = {}) {
  using namespace hute;
  auto physical =
      PhysicalB::expert_tensor(make_gmem_ptr(ptr_B), n, k, expert, dB);
  srsrc = make_mubuf_srsrc(
      raw_pointer_cast(physical.data()), extent_bytes, control);
  auto mB = make_tensor(make_mubuf_ptr<ElementB const>(srsrc), physical.layout());
  return mB(_, _, _0{});
}

// Parameters and resource ownership shared by the K128 A-stage algorithms.
// This binding does not select roles, issue loads, or own pipeline progress.
template <class TileShape, class ElementA, class StrideA, class ElementB,
          class StrideB>
class CooperativeInputBinding {
  static constexpr int BM = hute::size<0>(TileShape{});
  using PhysicalB = layout::detail::BStorageTraits<StrideB>;

 public:
  struct Arguments {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
  };
  using EffectiveStrideA = decltype(hute::make_stride(
      hute::get<0>(StrideA{}), hute::get<1>(StrideA{}), int64_t{}));
  struct Params {
    ElementA const* ptr_A;
    EffectiveStrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    uint32_t b_srsrc_extent_bytes;
  };

  template <int TransactionA, int TransactionB, class ProblemShape>
  static hytlass::Status can_implement(ProblemShape const& problem,
                                       Arguments const& args) {
    using hute::get;
    auto const invalid = hytlass::Status::kErrorInvalidProblem;
    auto const unsupported = hytlass::Status::kErrorNotSupported;
    auto const misaligned = hytlass::Status::kErrorMisalignedOperand;
    bool const masked = is_masked_problem_v<decltype(problem)>;
    if (problem.groups() <= 0 || problem.n <= 0 || problem.k <= 0 ||
        !args.ptr_B || get<0>(args.dA) < problem.k || get<1>(args.dA) != 1 ||
        (masked && get<2>(args.dA) < 0)) {
      return invalid;
    }
    if (problem.k % TransactionA || problem.k % TransactionB ||
        uintptr_t(args.ptr_B) % TransactionB ||
        get<0>(args.dA) % TransactionA ||
        (masked && get<2>(args.dA) % TransactionA)) {
      return misaligned;
    }
    StrideB physical;
    int64_t b_span = 0;
    if (!PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                   b_span)) {
      return invalid;
    }
    if constexpr (!PhysicalB::Packed) {
      if (problem.n > 1 && get<0>(physical) % TransactionB) return misaligned;
    }
    uint64_t const b_pitch = uint64_t(PhysicalB::expert_stride(physical));
    uint64_t const groups = uint64_t(problem.groups());
    if (groups > 1 && b_pitch % TransactionB) return misaligned;
    if (groups > 1 && b_pitch < uint64_t(b_span)) return invalid;
    constexpr uint64_t max_base = hute::MubufSrsrc::kMaxBaseAddressBytes;
    constexpr uint64_t max_extent = hute::MubufSrsrc::kMaxExtentBytes;
    uint64_t const b_base = uintptr_t(args.ptr_B);
    if (uint64_t(b_span) > max_extent || b_base > max_base ||
        uint64_t(b_span) > max_base - b_base + 1 ||
        (groups > 1 &&
         b_pitch > (max_base - b_base + 1 - uint64_t(b_span)) / (groups - 1))) {
      return unsupported;
    }
    if (!problem.total_valid_rows) return hytlass::Status::kSuccess;
    if (!args.ptr_A || problem.maximum_capacity() <= 0) return invalid;
    if (uintptr_t(args.ptr_A) % TransactionA) return misaligned;
    uint64_t const lda = uint64_t(get<0>(args.dA));
    uint64_t const k = uint64_t(problem.k);
    uint64_t const a_base = uintptr_t(args.ptr_A);
    // The A resource is rebased at each tile and bounded by its valid prefix.
    // All issued M coordinates fit uint32, including out-of-range rows of
    // a partially populated loader slab that must retain full EXEC.
    if (k > max_extent || uint64_t(BM - 1) > (max_extent - k) / lda ||
        a_base > max_base || k > max_base - a_base + 1 ||
        uint64_t(problem.maximum_capacity() - 1) >
            (max_base - a_base + 1 - k) / lda) {
      return unsupported;
    }
    uint64_t const a_span = uint64_t(problem.maximum_capacity() - 1) * lda + k;
    if (masked && groups > 1) {
      uint64_t const a_pitch = uint64_t(get<2>(args.dA));
      if (a_pitch < a_span) return invalid;
      if (a_pitch > (max_base - a_base + 1 - a_span) / (groups - 1)) {
        return unsupported;
      }
    }
    return hytlass::Status::kSuccess;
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
    using namespace hute;
    StrideB physical;
    int64_t b_span = 0;
    (void)PhysicalB::resolve_stride(problem.n, problem.k, args.dB, physical,
                                    b_span);
    auto dA =
        make_stride(get<0>(args.dA), get<1>(args.dA),
                    is_masked_problem_v<
                        decltype(problem)>
                        ? int64_t(get<2>(args.dA))
                        : 0);
    return {args.ptr_A, dA, args.ptr_B, physical, uint32_t(b_span)};
  }

  // The returned tensors start at the expert origin. Only the Kernel
  // applies the CTA coordinates. The object owns the borrowed B resource.
  template <class Problem>
  HUTE_DEVICE auto make_inputs(Problem const& problem, Params const& params,
                               kernel::WorkTile const& work,
                               hute::MubufCopyControl b_control = {}) {
    using namespace hute;
    int64_t const lda = get<0>(params.dA);
    int64_t const origin =
        expert_a_offset<Problem>(lda, get<2>(params.dA), work);
    auto mA = make_tensor(make_gmem_ptr(params.ptr_A + origin),
                          make_shape(work.capacity, problem.k),
                          make_stride(lda, _1{}));
    auto mB = bind_expert_b<PhysicalB>(srsrc_b_, params.ptr_B, problem.n,
                                       problem.k, work.expert, params.dB,
                                       params.b_srsrc_extent_bytes, b_control);
    return make_tuple(mA, mB);
  }

  // A is bounded at the CTA, preserving full-EXEC OOB zero reads without
  // requiring the entire expert to fit in a local 32-bit descriptor.
  // The CTA slice, valid row count, logical K, and control are warp-uniform.
  template <class TensorA>
  HUTE_DEVICE auto bind_cta_a(TensorA const& gA, int valid_rows,
                              int64_t logical_k,
                              hute::MubufCopyControl control = {}) {
    using namespace hute;
    uint32_t const lda = uint32_t(stride<0>(gA));
    uint32_t const extent = uint32_t(int64_t(valid_rows - 1) * lda + logical_k);
    srsrc_a_ = make_mubuf_srsrc(raw_pointer_cast(gA.data()), extent, control);
    auto const words = srsrc_a_.dwords;
    srsrc_a_.dwords = {
        read_first_active_lane(uint32_t(words[0])),
        read_first_active_lane(uint32_t(words[1])),
        read_first_active_lane(uint32_t(words[2])),
        read_first_active_lane(uint32_t(words[3]))};
    return make_tensor(make_mubuf_ptr<ElementA const>(srsrc_a_), gA.shape(),
                       make_stride(lda, _1{}, stride<2>(gA)));
  }

 private:
  hute::MubufSrsrc srsrc_a_;
  hute::MubufSrsrc srsrc_b_;
};

}  // namespace hytlass::example::moe::detail
