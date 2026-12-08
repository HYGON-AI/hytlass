/***************************************************************************************************
 * Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
 * Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <vector>

#include "hytlass/hytlass.h"
#include "hytlass/gemm/gemm.h"
#include "hytlass/gemm/dispatch_policy.hpp"
#include "hytlass/detail/layout.hpp"

#include "hute/algorithm/functional.hpp"
#include "hute/arch/copy_gfx928.hpp"
#include "hute/arch/copy_gfx938.hpp"
#include "hute/arch/mma_gfx928.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/container/array_aligned.hpp"
#include "hute/tensor_predicate.hpp"
#include "hute/numeric/arithmetic_tuple.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace hytlass::gemm::collective {
using namespace hute;

namespace detail {

// Check the base, pitch encoding, and batch alignment required by matrix_load.
template <class CopyOp, class Stride, class BatchCount>
bool check_srsrc(void const* ptr, Stride const& stride, BatchCount batches) {
  constexpr int base_alignment = CopyOp::kGmemAlignmentBytes;
  constexpr int batch_alignment = base_alignment / CopyOp::kElementBytes;
  return reinterpret_cast<uintptr_t>(ptr) % base_alignment == 0 &&
         hute::detail::gfx938_mls_stride_encodable<CopyOp>(stride) &&
         (batches <= 1 || get<2>(stride) % batch_alignment == 0);
}

template <class Mainloop, class ProblemShape, class Arguments>
bool check_mls_array_operands(ProblemShape const& shape, Arguments const& args) {
  using CopyOpA = typename Mainloop::MlsCopyOpA;
  using CopyOpB = typename Mainloop::MlsCopyOpB;
  auto [m, n, k] = take<0, 3>(shape);
  return args.ptr_A && args.ptr_B &&
         hytlass::detail::check_alignment<Mainloop::kAlignmentA>(make_shape(m, k, _1{}), args.dA) &&
         hytlass::detail::check_alignment<Mainloop::kAlignmentB>(make_shape(n, k, _1{}), args.dB) &&
         hute::detail::gfx938_mls_stride_encodable<CopyOpA>(args.dA) &&
         hute::detail::gfx938_mls_stride_encodable<CopyOpB>(args.dB);
}

template <class CopyOp, class Stride>
bool check_mls_stride_table(int groups, Stride const* strides) {
  if (strides) {
    for (int i = 0; i < groups; ++i) {
      if (!hute::detail::gfx938_mls_stride_encodable<CopyOp>(strides[i])) {
        return false;
      }
    }
  }
  return true;
}

template <class Stride>
HYTLASS_DEVICE decltype(auto) get_mls_ptr_array_stride(Stride const& stride, int index) {
  if constexpr (std::is_pointer_v<Stride>) {
    return (stride[index]);
  } else {
    return (stride);
  }
}

template <class T>
inline constexpr bool is_gfx938_f8_or_bf8_v =
    is_same_v<T, float_e4m3_t> || is_same_v<T, float_e5m2_t>;

template <class T>
inline constexpr bool is_gfx938_mls_element_v =
    is_same_v<T, half_t> || is_same_v<T, bfloat16_t> ||
    is_same_v<T, int8_t> || is_same_v<T, uint8_t> ||
    is_gfx938_f8_or_bf8_v<T>;

template <class ElementA, class ElementB, class ElementAccumulator>
inline constexpr bool is_gfx938_mls_accumulator_supported_v =
    ((is_same_v<ElementA, int8_t> || is_same_v<ElementA, uint8_t>) &&
     is_same_v<ElementAccumulator, int32_t>) ||
    (!(is_same_v<ElementA, int8_t> || is_same_v<ElementA, uint8_t>) &&
     is_same_v<ElementAccumulator, float>);

template <
    bool Predicated,
    class MlsLoad,
    class SrcTensor,
    class DstTensor,
    class TileOrigin>
HUTE_DEVICE void
mls_copy(
    MlsLoad const& mls_load,
    SrcTensor const& src,
    DstTensor& dst,
    TileOrigin const& tile_origin,
    int valid_mn,
    int valid_k)
{
  using MlsLoadType = remove_cvref_t<MlsLoad>;
  using CopyOp = typename MlsLoadType::CopyOp;
  HUTE_STATIC_ASSERT_V(rank(src) == Int<3>{});
  HUTE_STATIC_ASSERT_V(rank(dst) == Int<3>{});
  HUTE_STATIC_ASSERT_V(size<0>(src) == Int<MlsLoadType::NumValSrc>{});
  HUTE_STATIC_ASSERT_V(size<0>(dst) == Int<MlsLoadType::NumValDst>{});
  HUTE_STATIC_ASSERT_V(size<1>(src) == size<1>(dst));
  HUTE_STATIC_ASSERT_V(size<2>(src) == size<2>(dst));

  constexpr int kIterMN = static_cast<int>(size<1>(SrcTensor{}));
  constexpr int kIterK = static_cast<int>(size<2>(SrcTensor{}));

  auto clamp_transaction_extent = [] (int value, int extent) {
    return value <= 0 ? 0 : (value < extent ? value : extent);
  };
  // Visit MN transactions within each K group and bind each residue filter
  // at issue.
  for_each(make_int_sequence<kIterK>{}, [&] (auto iter_k) {
    for_each(make_int_sequence<kIterMN>{}, [&] (auto iter_mn) {
      auto src_per_mls = src(_, iter_mn, iter_k);
      auto dst_per_mls = dst(_, iter_mn, iter_k);

      if constexpr (!Predicated) {
        copy(mls_load, src_per_mls, dst_per_mls);
      }
      else {
        auto const local_coord = src_per_mls(Int<0>{}) - tile_origin;
        int const transaction_mn = static_cast<int>(get<0>(local_coord));
        int const transaction_k = static_cast<int>(get<1>(local_coord));
        int const transaction_valid_mn = clamp_transaction_extent(
            valid_mn - transaction_mn, CopyOp::kLogicalMN);
        int const transaction_valid_k = clamp_transaction_extent(
            valid_k - transaction_k, CopyOp::kLogicalK);

        if (transaction_valid_mn == 0 || transaction_valid_k == 0) {
          gfx938_mls_zero_transaction(mls_load, dst_per_mls);
        }
        else if (transaction_valid_mn == CopyOp::kLogicalMN &&
                 transaction_valid_k == CopyOp::kLogicalK) {
          copy(mls_load, src_per_mls, dst_per_mls);
        }
        else {
          Gfx938MlsLogicalFilters const filters{
              CopyOp::kLogicalMN - transaction_valid_mn,
              CopyOp::kLogicalK - transaction_valid_k};
          copy(
              mls_load.with(filters), src_per_mls, dst_per_mls);
        }
      }
    });
  });
}

// Checks that each ds_read_matrix group matches the MMA operand atom.
// The base group must form a dense rectangle with the same lane/value
// offsets as the atom reference layout. Each Rest group must translate
// that rectangle within the operand tile without wrapping.
template <class TiledCopy>
HUTE_HOST_DEVICE constexpr bool
is_gfx938_s2r_operand_layout_compatible()
{
  using AtomNumThr = typename TiledCopy::AtomNumThr;
  using AtomNumVal = typename TiledCopy::AtomNumVal;
  using AtomLayoutRef = typename TiledCopy::AtomLayoutRef;
  using OperandTiler = typename TiledCopy::Tiler_MN;

  static_assert(is_static<OperandTiler>::value);
  static_assert(rank(OperandTiler{}) == 2);

  constexpr auto atomized_tv_mn = zipped_divide(
      typename TiledCopy::TiledLayout_TV{},
      make_shape(AtomNumThr{}, AtomNumVal{}));
  constexpr auto rest_shape = get<1>(shape(atomized_tv_mn));
  constexpr auto atom_ref_tv = AtomLayoutRef{}.with_shape(
      make_shape(AtomNumThr{}, AtomNumVal{}));
  constexpr int atom_threads = static_cast<int>(size(AtomNumThr{}));
  constexpr int atom_values = static_cast<int>(size(AtomNumVal{}));
  constexpr int atom_elements = atom_threads * atom_values;
  constexpr int rest_elements = static_cast<int>(size(rest_shape));

  if (size(atom_ref_tv) != atom_elements ||
      cosize(atom_ref_tv) != atom_elements) {
    return false;
  }

  int ref_min = atom_elements;
  int ref_max = -1;
  int native_refs[atom_elements] = {};
  int mn0_min = static_cast<int>(size<0>(OperandTiler{}));
  int mn1_min = static_cast<int>(size<1>(OperandTiler{}));
  int mn0_max = -1;
  int mn1_max = -1;
  int mn0_coords[atom_elements] = {};
  int mn1_coords[atom_elements] = {};

  // Operand identity layouts keep MN contiguous, so quotient and remainder
  // recover the same coordinates as idx2crd with less constexpr work.
  for_each(make_seq<atom_threads>{}, [&](auto atom_thread) {
    for_each(make_seq<atom_values>{}, [&](auto atom_value) {
      constexpr int atom_index =
          static_cast<int>(atom_thread) +
          atom_threads * static_cast<int>(atom_value);
      int const ref_offset = static_cast<int>(
          atom_ref_tv(atom_thread, atom_value));
      native_refs[atom_index] = ref_offset;
      ref_min = ref_offset < ref_min ? ref_offset : ref_min;
      ref_max = ref_offset > ref_max ? ref_offset : ref_max;
      auto atom_coord = make_coord(atom_thread, atom_value);
      auto linear_mn = atomized_tv_mn(atom_coord, _0{});
      int const mn0 = static_cast<int>(
          linear_mn % size<0>(OperandTiler{}));
      int const mn1 = static_cast<int>(
          linear_mn / size<0>(OperandTiler{}));
      mn0_coords[atom_index] = mn0;
      mn1_coords[atom_index] = mn1;
      mn0_min = mn0 < mn0_min ? mn0 : mn0_min;
      mn1_min = mn1 < mn1_min ? mn1 : mn1_min;
      mn0_max = mn0 > mn0_max ? mn0 : mn0_max;
      mn1_max = mn1 > mn1_max ? mn1 : mn1_max;
    });
  });

  int const extent_mn0 = mn0_max - mn0_min + 1;
  int const extent_mn1 = mn1_max - mn1_min + 1;
  bool compatible = ref_max - ref_min + 1 == atom_elements &&
                    extent_mn0 * extent_mn1 == atom_elements;

  for (int i = 0; i < atom_elements; ++i) {
    int const local_mn0 = mn0_coords[i] - mn0_min;
    int const local_mn1 = mn1_coords[i] - mn1_min;
    int const compact_mn = local_mn0 + extent_mn0 * local_mn1;
    int const native_ref = native_refs[i] - ref_min;
    compatible = compatible && (compact_mn == native_ref);
  }

  // Rest modes translate the base group; validate each translated rectangle.
  int const operand_mn0 = static_cast<int>(size<0>(OperandTiler{}));
  int const operand_mn1 = static_cast<int>(size<1>(OperandTiler{}));
  int const base_origin = mn0_min + operand_mn0 * mn1_min;
  int const base_atom = static_cast<int>(
      atomized_tv_mn(make_coord(_0{}, _0{}), _0{}));
  for_each(make_seq<rest_elements>{}, [&](auto rest_coord) {
    int const translated_origin = base_origin + static_cast<int>(
        atomized_tv_mn(make_coord(_0{}, _0{}), rest_coord)) - base_atom;
    int const translated_mn0 = translated_origin % operand_mn0;
    int const translated_mn1 = translated_origin / operand_mn0;
    compatible = compatible && translated_origin >= 0 &&
                 translated_mn0 + extent_mn0 <= operand_mn0 &&
                 translated_mn1 + extent_mn1 <= operand_mn1;
  });
  return compatible;
}

constexpr int gfx938_mls_issuer_count(int transactions, int warps) {
  int candidate = hute::min(transactions, warps);
  while (candidate > 1 && transactions % candidate != 0) {
    --candidate;
  }
  return hute::max(candidate, 1);
}

} // namespace detail

// Check the actual MLS pitches when the producer has host copies of the stride tables.
template <class Mainloop>
bool can_implement_mls_strides(
    int groups, typename Mainloop::UnderlyingStrideA const* host_dA,
    typename Mainloop::UnderlyingStrideB const* host_dB) {
  return detail::check_mls_stride_table<typename Mainloop::MlsCopyOpA>(groups, host_dA) &&
         detail::check_mls_stride_table<typename Mainloop::MlsCopyOpB>(groups, host_dB);
}

template <
  bool Predicated,
  int Stages,
  class KernelSchedule,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMmaGfx938MlsImpl
{
  using DispatchPolicy = conditional_t<
      Predicated,
      MainloopGfx938Mls<Stages, KernelSchedule>,
      MainloopGfx938MlsUnpredicated<Stages, KernelSchedule>>;
  static constexpr bool kPredicated = Predicated;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using MlsCopyOpA = GmemTiledCopyA_;
  using MlsCopyOpB = GmemTiledCopyB_;
  using GmemTiledCopyA = MlsCopyOpA;
  using GmemTiledCopyB = MlsCopyOpB;
  static constexpr int kAlignmentA =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<GmemTiledCopyA, ElementA>();
  static constexpr int kAlignmentB =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<GmemTiledCopyB, ElementB>();
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  static_assert(is_static<TileShape>::value && rank(TileShape{}) == 3,
                "GFX938 MLS TileShape must be a static rank-3 (M,N,K) shape.");
  static_assert(size<0>(TileShape{}) > Int<0>{} &&
                    size<1>(TileShape{}) > Int<0>{} &&
                    size<2>(TileShape{}) > Int<0>{},
                "GFX938 MLS TileShape extents must be positive.");
  static_assert(detail::is_gfx938_mls_element_v<ElementA> &&
                    detail::is_gfx938_mls_element_v<ElementB>,
                "GFX938 MLS mainloop operand element type is not supported.");
  static_assert(
      is_same_v<ElementA, ElementB> ||
          (detail::is_gfx938_f8_or_bf8_v<ElementA> &&
           detail::is_gfx938_f8_or_bf8_v<ElementB>),
      "Only F8 and BF8 operands may use mixed ElementA/ElementB types.");
  static_assert(
      detail::is_gfx938_mls_accumulator_supported_v<
          ElementA, ElementB, ElementAccumulator>,
      "GFX938 MLS mainloop accumulator type is not supported.");
  static_assert(sizeof_bits<ElementA>::value == MlsCopyOpA::kElementBits,
                "Operand A width does not match its matrix_load CopyOp.");
  static_assert(sizeof_bits<ElementB>::value == MlsCopyOpB::kElementBits,
                "Operand B width does not match its matrix_load CopyOp.");

  static_assert(rank(SmemLayoutAtomA{}) == 2,
                "MLS SmemLayoutAtom must be rank 2 (MN storage, ReadPanel).");
  static_assert(rank(SmemLayoutAtomB{}) == 2,
                 "MLS SmemLayoutAtom must be rank 2 (MN storage, ReadPanel).");

  static constexpr int kMlsStages = DispatchPolicy::Stages;
  static_assert(kMlsStages >= 2,
                "GFX938 MLS multistage mainloop requires at least two stages.");

  static_assert(size<0>(TileShape{}) % MlsCopyOpA::kLogicalMN == 0,
                 "GFX938 MLS CopyOp A must evenly divide TileShape M.");
  static_assert(size<1>(TileShape{}) % MlsCopyOpB::kLogicalMN == 0,
                 "GFX938 MLS CopyOp B must evenly divide TileShape N.");
  static_assert(size<2>(TileShape{}) % MlsCopyOpA::kLogicalK == 0,
                "GFX938 MLS CopyOp A must evenly divide TileShape K.");
  static_assert(size<2>(TileShape{}) % MlsCopyOpB::kLogicalK == 0,
                "GFX938 MLS CopyOp B must evenly divide TileShape K.");

  static constexpr int kTileM = size<0>(TileShape{});
  static constexpr int kTileN = size<1>(TileShape{});
  static constexpr int kTileK = size<2>(TileShape{});
  static constexpr int kMnTransactionsA =
      kTileM / MlsCopyOpA::kLogicalMN;
  static constexpr int kMnTransactionsB =
      kTileN / MlsCopyOpB::kLogicalMN;
  static constexpr int kKTransactionsA =
      kTileK / MlsCopyOpA::kLogicalK;
  static constexpr int kKTransactionsB =
      kTileK / MlsCopyOpB::kLogicalK;

  static_assert(kTileM % size<0>(SmemLayoutAtomA{}) == 0,
                "SmemLayoutAtomA must evenly divide the M tile.");
  static_assert(kTileK % size<1>(SmemLayoutAtomA{}) == 0,
                "SmemLayoutAtomA must evenly divide TileShape K.");
  static_assert(kTileN % size<0>(SmemLayoutAtomB{}) == 0,
                "SmemLayoutAtomB must evenly divide the N tile.");
  static_assert(kTileK % size<1>(SmemLayoutAtomB{}) == 0,
                "SmemLayoutAtomB must evenly divide TileShape K.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<kMlsStages>{}),
      Step<_2, _1, _3>{}));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<kMlsStages>{}),
      Step<_2, _1, _3>{}));
  using SmemLayoutAPerStage =
      decltype(SmemLayoutA{}(_, _, Int<0>{}));
  using SmemLayoutBPerStage =
      decltype(SmemLayoutB{}(_, _, Int<0>{}));

  static constexpr int kWarpCount = size(TiledMma{}) / WARP_SIZE_GPU;
  static constexpr int kMmaAtomM =
      size<0>(typename TiledMma::AtomShape_MNK{});
  static constexpr int kMmaAtomN =
      size<1>(typename TiledMma::AtomShape_MNK{});
  static constexpr int kMmaAtomK =
      size<2>(typename TiledMma::AtomShape_MNK{});
  static constexpr int kMmaTileM = tile_size<0>(TiledMma{});
  static constexpr int kMmaTileN = tile_size<1>(TiledMma{});
  static constexpr int kMmaTileK = tile_size<2>(TiledMma{});
  static_assert(kMmaTileK % kMmaAtomK == 0,
                "TiledMma K tile must contain complete MMAC K atoms.");
  static constexpr int kMmaWarpsM =
      size<1>(typename TiledMma::ThrLayoutVMNK{});
  static constexpr int kMmaWarpsN =
      size<2>(typename TiledMma::ThrLayoutVMNK{});
  static_assert(kMmaWarpsM * kMmaWarpsN == kWarpCount);
  static_assert(kTileM % kMmaTileM == 0,
                "TiledMma must evenly divide TileShape M.");
  static_assert(kTileN % kMmaTileN == 0,
                "TiledMma must evenly divide TileShape N.");
  static_assert(kTileK % kMmaTileK == 0,
                "TiledMma must evenly divide TileShape K.");

  using S2RTiledCopyA = decltype(
      make_tiled_copy_A(SmemCopyAtomA{}, TiledMma{}));
  using S2RTiledCopyB = decltype(
      make_tiled_copy_B(SmemCopyAtomB{}, TiledMma{}));

  static_assert(
      detail::is_gfx938_s2r_operand_layout_compatible<S2RTiledCopyA>(),
      "GFX938 MLS operand A S2R/MMAC layout mismatch: one SmemCopyAtomA "
      "transaction does not match one atom group of the TiledMma A (M,K) "
      "TV layout. Check AtomLayoutMNK, PermutationMNK, and the selected "
      "ds_read_matrix format.");
  static_assert(
      detail::is_gfx938_s2r_operand_layout_compatible<S2RTiledCopyB>(),
      "GFX938 MLS operand B S2R/MMAC layout mismatch: one SmemCopyAtomB "
      "transaction does not match one atom group of the TiledMma B (N,K) "
      "TV layout. Check AtomLayoutMNK, PermutationMNK, and the selected "
      "ds_read_matrix format.");

  // One k_block is one S2R/TiledMma K group.
  static constexpr int kKBlocks = kTileK / kMmaTileK;
  static constexpr int KMmaPerKBlock = kMmaTileK / kMmaAtomK;

  using OperandCtaTilerA = Shape<Int<kTileM>, Int<kTileK>>;
  using OperandCtaTilerB = Shape<Int<kTileN>, Int<kTileK>>;

  // CTA issuer allocation is a Collective policy. The Atom factory derives
  // rank order and transaction Rest locally from this issuer shape.
  static constexpr int kMlsIssuersA =
      detail::gfx938_mls_issuer_count(kMnTransactionsA, kWarpCount);
  static constexpr int kMlsIssuersB =
      detail::gfx938_mls_issuer_count(kMnTransactionsB, kWarpCount);
  static_assert(kMnTransactionsA % kMlsIssuersA == 0);
  static_assert(kMnTransactionsB % kMlsIssuersB == 0);
  using MlsIssuerShapeA = Shape<Int<kMlsIssuersA>, _1>;
  using MlsIssuerShapeB = Shape<Int<kMlsIssuersB>, _1>;
  static_assert(size(MlsIssuerShapeA{}) <= kWarpCount &&
                    size(MlsIssuerShapeB{}) <= kWarpCount,
                "MLS issuer count cannot exceed the available warps.");

  using GlobalTensorA = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(nullptr)),
      make_shape(int{}, int{}, int{}),
      StrideA{}));
  using GlobalTensorB = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
      make_shape(int{}, int{}, int{}),
      StrideB{}));
  using MlsLoadA = decltype(make_gfx938_mls_tiled_copy(
      MlsCopyOpA{}, GlobalTensorA{},
      OperandCtaTilerA{}, MlsIssuerShapeA{}, SmemLayoutAPerStage{}));
  using MlsLoadB = decltype(make_gfx938_mls_tiled_copy(
      MlsCopyOpB{}, GlobalTensorB{},
      OperandCtaTilerB{}, MlsIssuerShapeB{}, SmemLayoutBPerStage{}));

  using SmemStorageA = hute::array_aligned<
      ElementA, cosize_v<SmemLayoutA>, MlsCopyOpA::kLdsAlignmentBytes>;
  using SmemStorageB = hute::array_aligned<
      ElementB, cosize_v<SmemLayoutB>, MlsCopyOpB::kLdsAlignmentBytes>;
  struct SharedStorage {
    SmemStorageA smem_A;
    SmemStorageB smem_B;
  };

  static_assert(sizeof(SharedStorage) <= 64 * 1024,
                "The requested MLS pipeline exceeds the gfx938 64 KiB LDS capacity.");

  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
  };

  struct Params {
    MlsLoadA mls_load_a;
    MlsLoadB mls_load_b;
  };

  CollectiveMmaGfx938MlsImpl() = default;

  template <class ProblemShape>
  HYTLASS_HOST_DEVICE static Params
  to_underlying_arguments(
      ProblemShape const& problem_shape,
      Arguments const& args,
      void* /*workspace*/)
  {
    auto problem_shape_mnkl = append<4>(problem_shape, Int<1>{});
    auto M = get<0>(problem_shape_mnkl);
    auto N = get<1>(problem_shape_mnkl);
    auto K = get<2>(problem_shape_mnkl);
    auto L = get<3>(problem_shape_mnkl);
    auto mA_mkl = make_tensor(
        make_gmem_ptr(args.ptr_A), make_shape(M, K, L), args.dA);
    auto mB_nkl = make_tensor(
        make_gmem_ptr(args.ptr_B), make_shape(N, K, L), args.dB);
    return {
      make_gfx938_mls_tiled_copy(
          MlsCopyOpA{}, mA_mkl,
          OperandCtaTilerA{}, MlsIssuerShapeA{}, SmemLayoutAPerStage{}),
      make_gfx938_mls_tiled_copy(
          MlsCopyOpB{}, mB_nkl,
          OperandCtaTilerB{}, MlsIssuerShapeB{}, SmemLayoutBPerStage{})
    };
  }

  template <class ProblemShape>
  static bool
  can_implement(ProblemShape const& problem_shape, Arguments const& args)
  {
    auto [M, N, K, L] = append<4>(problem_shape, _1{});
    bool const operands_aligned =
        hytlass::detail::check_alignment<kAlignmentA>(make_shape(M, K, L), args.dA) &&
        hytlass::detail::check_alignment<kAlignmentB>(make_shape(N, K, L), args.dB) &&
        detail::check_srsrc<MlsCopyOpA>(args.ptr_A, args.dA, L) &&
        detail::check_srsrc<MlsCopyOpB>(args.ptr_B, args.dB, L);
    if constexpr (!Predicated) {
      return operands_aligned &&
             hytlass::detail::check_tileshape(problem_shape, TileShape{});
    }
    return operands_aligned;
  }

  template <
    class FrgTensorD,
    class TensorA,
    class TensorB,
    class FrgTensorC,
    class KTileIterator,
    class ResidueMNK,
    hute::enable_if_t<hute::is_tensor_v<TensorA> && hute::is_tensor_v<TensorB>, int> = 0
  >
  HYTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      TensorA gA,
      TensorB gB,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char *smem_buf,
      Params const& params)
  {
    using namespace hute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");

    HUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(TileShape{}));
    HUTE_STATIC_ASSERT_V(size<1>(gA) == size<2>(TileShape{}));
    HUTE_STATIC_ASSERT_V(size<0>(gB) == size<1>(TileShape{}));
    HUTE_STATIC_ASSERT_V(size<1>(gB) == size<2>(TileShape{}));

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    ElementA* smem_a = storage.smem_A.data();
    ElementB* smem_b = storage.smem_B.data();
    Tensor sA = make_tensor(make_smem_ptr(smem_a), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(smem_b), SmemLayoutB{});

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    int const warp_id = thread_idx / WARP_SIZE_GPU;

#if defined(__HIP_DEVICE_COMPILE__) && \
    defined(HUTE_ARCH_MLS_GFX938_ENABLED)
    int const warp_idx = static_cast<int>(
        __builtin_amdgcn_readfirstlane(
            static_cast<uint32_t>(warp_id)));
#else
    int const warp_idx = warp_id;
#endif

    // The host-built TiledCopy owns the global SRSRC. gA/gB carry logical
    // coordinates that copy_unpack converts to SRSRC element offsets.
    auto const& g2s_tiled_copy_a = params.mls_load_a;
    auto const& g2s_tiled_copy_b = params.mls_load_b;

    int const residue_m = static_cast<int>(get<0>(residue_mnk));
    int const residue_n = static_cast<int>(get<1>(residue_mnk));
    int const residue_k = static_cast<int>(get<2>(residue_mnk));
    int const valid_tile_m = kPredicated
        ? (residue_m <= 0
               ? 0
               : (residue_m < kTileM ? residue_m : kTileM))
        : size<0>(TileShape{});
    int const valid_tile_n = kPredicated
        ? (residue_n <= 0
               ? 0
               : (residue_n < kTileN ? residue_n : kTileN))
        : size<1>(TileShape{});
    int const valid_residue_k = kPredicated
        ? (kTileK + residue_k <= 0
               ? 0
               : (residue_k < 0 ? kTileK + residue_k : kTileK))
        : kTileK;

    // Assign one MLS issuer rank per participating warp. The atom's static
    // transaction coordinates are authoritative for both GMEM and LDS origins.
    bool const is_mls_issuer_a =
        kMlsIssuersA == kWarpCount || warp_idx < kMlsIssuersA;
    bool const is_mls_issuer_b =
        kMlsIssuersB == kWarpCount || warp_idx < kMlsIssuersB;
    bool const has_mls_work = is_mls_issuer_a || is_mls_issuer_b;
    int const issuer_rank_a = is_mls_issuer_a ? warp_idx : 0;
    int const issuer_rank_b = is_mls_issuer_b ? warp_idx : 0;

    // Partition each complete operand once. Stage issue only selects the
    // current logical K tile and SMEM stage from these issuer-owned views.
    auto warp_mls_a = g2s_tiled_copy_a.get_slice(issuer_rank_a);
    auto warp_mls_b = g2s_tiled_copy_b.get_slice(issuer_rank_b);
    Tensor tAgA = warp_mls_a.partition_S(gA);
    Tensor tAsA = warp_mls_a.partition_D(sA);
    Tensor tBgB = warp_mls_b.partition_S(gB);
    Tensor tBsB = warp_mls_b.partition_D(sB);

    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));
    HUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
    HUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
    HUTE_STATIC_ASSERT_V(
        size<2>(tCrA) == Int<kKBlocks * KMmaPerKBlock>{});
    HUTE_STATIC_ASSERT_V(
        size<2>(tCrB) == Int<kKBlocks * KMmaPerKBlock>{});
    HUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

    // Derive runtime copy partitions from the MMA layout.
    auto s2r_tiled_copy_a = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto thr_copy_A = s2r_tiled_copy_a.get_thread_slice(thread_idx);
    Tensor tCsA = thr_copy_A.partition_S(sA);
    Tensor tCrA_copy_view = thr_copy_A.retile_D(tCrA);
    HUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
    HUTE_STATIC_ASSERT_V(size<2>(tCsA) == Int<kKBlocks>{});
    HUTE_STATIC_ASSERT_V(size<2>(tCrA_copy_view) == Int<kKBlocks>{});

    auto s2r_tiled_copy_b = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto thr_copy_B = s2r_tiled_copy_b.get_thread_slice(thread_idx);
    Tensor tCsB = thr_copy_B.partition_S(sB);
    Tensor tCrB_copy_view = thr_copy_B.retile_D(tCrB);
    HUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
    HUTE_STATIC_ASSERT_V(size<2>(tCsB) == Int<kKBlocks>{});
    HUTE_STATIC_ASSERT_V(size<2>(tCrB_copy_view) == Int<kKBlocks>{});
    HUTE_STATIC_ASSERT_V(size<3>(tCsA) == size<3>(tCsB));

    // lgkmcnt derives from the exact S2R K-group destination views used by the
    // real S2R copies below. No class-scope shadow partition/retile is needed.
    using S2RFragmentA = decltype(tCrA_copy_view(_, _, Int<0>{}));
    using S2RFragmentB = decltype(tCrB_copy_view(_, _, Int<0>{}));
    constexpr int kS2RValuesA = static_cast<int>(size(S2RFragmentA{}));
    constexpr int kS2RValuesB = static_cast<int>(size(S2RFragmentB{}));
    static_assert(SmemCopyAtomA::NumValDst > 0 &&
                  SmemCopyAtomB::NumValDst > 0);
    static_assert(kS2RValuesA % SmemCopyAtomA::NumValDst == 0,
                  "Operand A S2R view must be tiled by its CopyAtom.");
    static_assert(kS2RValuesB % SmemCopyAtomB::NumValDst == 0,
                  "Operand B S2R view must be tiled by its CopyAtom.");
    constexpr int kS2RAtomCallsA =
        kS2RValuesA / SmemCopyAtomA::NumValDst;
    constexpr int kS2RAtomCallsB =
        kS2RValuesB / SmemCopyAtomB::NumValDst;
    constexpr int kPendingS2ROps = kS2RAtomCallsA + kS2RAtomCallsB;
    constexpr int kS2RWaitCount =
        kPendingS2ROps <= 15 ? kPendingS2ROps : 0;

    auto K_BLOCK_MAX = Int<kKBlocks>{};
    // The only A/B issue-order site. Operand order is independent of the
    // FORMAT/TRANS destination encoding.
    auto g2s_copy = [&] (int k_idx, int pipe, int valid_k) {
      if (!has_mls_work) {
        return;
      }
      auto g2s_copy_a = [&] {
        if (is_mls_issuer_a) {
          auto src = tAgA(_, _, _, k_idx);
          auto dst = tAsA(_, _, _, pipe);
          auto tile_origin = gA(Int<0>{}, Int<0>{}, k_idx);
          detail::mls_copy<kPredicated>(
              g2s_tiled_copy_a, src, dst, tile_origin,
              valid_tile_m, valid_k);
        }
      };
      auto g2s_copy_b = [&] {
        if (is_mls_issuer_b) {
          auto src = tBgB(_, _, _, k_idx);
          auto dst = tBsB(_, _, _, pipe);
          auto tile_origin = gB(Int<0>{}, Int<0>{}, k_idx);
          detail::mls_copy<kPredicated>(
              g2s_tiled_copy_b, src, dst, tile_origin,
              valid_tile_n, valid_k);
        }
      };

      g2s_copy_a();
      g2s_copy_b();
      asyncmark();
    };

    int k_tile_count_mls = k_tile_count;
    int smem_pipe_read = 0;
    int smem_pipe_write = hute::min(k_tile_count, kMlsStages - 1);

    constexpr bool kUseRegisterKPipeline = kKBlocks > 1;

    // One stage state machine serves ALT2 and standard MMAC. Both instruction
    // families pipeline complete S2R/TiledMma K groups whenever the CTA has
    // more than one group.
    // Unroll steady-state and drain iterations to keep wait sites separate.
    HYTLASS_PRAGMA_UNROLL
    for (int k_tile_end = kMlsStages - 1; k_tile_end >= 0; --k_tile_end) {
      if (k_tile_count <= k_tile_end) {
        continue;
      }

      // Equal outstanding and unissued counts identify the first active phase.
      // Prefill here so short-K marks cannot reach the steady-state wait.
      if (k_tile_end == kMlsStages - 1 || k_tile_count_mls == k_tile_count) {
        HYTLASS_PRAGMA_UNROLL
        for (int pipe = 0; pipe < kMlsStages - 1; ++pipe) {
          if (pipe <= k_tile_end) {
            int const k_idx = *k_tile_iter;
            int const valid_k =
                k_tile_count_mls == 1 ? valid_residue_k : kTileK;
            g2s_copy(k_idx, pipe, valid_k);
            --k_tile_count_mls;
            if (k_tile_count_mls > 0) {
              ++k_tile_iter;
            }
          }
          else {
            // Preserve a warp-uniform asyncmark depth for short-K prologues.
            asyncmark();
          }
        }
      }

      HYTLASS_PRAGMA_NO_UNROLL
      while (k_tile_count > k_tile_end) {
        wait_asyncmark<kMlsStages - 2>();
        s_barrier();

        copy(
            s2r_tiled_copy_a,
            tCsA(_,_,Int<0>{},smem_pipe_read),
            tCrA_copy_view(_,_,Int<0>{}));
        copy(
            s2r_tiled_copy_b,
            tCsB(_,_,Int<0>{},smem_pipe_read),
            tCrB_copy_view(_,_,Int<0>{}));

        if (k_tile_end == kMlsStages - 1) {
          int const k_idx = *k_tile_iter;
          int const valid_k =
              k_tile_count_mls == 1 ? valid_residue_k : kTileK;
          g2s_copy(k_idx, smem_pipe_write, valid_k);
          --k_tile_count_mls;
          if (k_tile_count_mls > 0) {
            ++k_tile_iter;
          }
        }
        else if (k_tile_end > 0) {
          asyncmark();
        }

        if constexpr (kUseRegisterKPipeline) {
          // Unroll K groups to overlap the next S2R load with the current MMAC.
          // The last group drains outstanding reads without a preload.
          for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block) {
            constexpr bool kLastBlock =
                decltype(k_block)::value == kKBlocks - 1;
            if constexpr (!kLastBlock) {
              auto k_block_next = k_block + Int<1>{};
              copy(
                  s2r_tiled_copy_a,
                  tCsA(_,_,k_block_next,smem_pipe_read),
                  tCrA_copy_view(_,_,k_block_next));
              copy(
                  s2r_tiled_copy_b,
                  tCsB(_,_,k_block_next,smem_pipe_read),
                  tCrB_copy_view(_,_,k_block_next));
              wait_lgkmcnt<kS2RWaitCount>();
            }
            else {
              wait_lgkmcnt<0>();
              s_barrier();
            }

            // Use static indices for the Atom-K fragments in this S2R group.
            for_each(
                make_int_sequence<KMmaPerKBlock>{}, [&] (auto mma_k) {
              auto mma_k_block =
                  k_block * Int<KMmaPerKBlock>{} + mma_k;
              hute::transform(tCrA(_,_,mma_k_block), TransformA{});
              hute::transform(tCrB(_,_,mma_k_block), TransformB{});
              hute::gemm(
                  tiled_mma, accum,
                  tCrA(_,_,mma_k_block), tCrB(_,_,mma_k_block), src_accum);
            });
          });
        }
        else {
          wait_lgkmcnt<0>();
          s_barrier();
          // Use static Atom-K indices after the S2R wait.
          for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block) {
            for_each(
                make_int_sequence<KMmaPerKBlock>{}, [&] (auto mma_k) {
              auto mma_k_block =
                  k_block * Int<KMmaPerKBlock>{} + mma_k;
              hute::transform(tCrA(_,_,mma_k_block), TransformA{});
              hute::transform(tCrB(_,_,mma_k_block), TransformB{});
              hute::gemm(
                  tiled_mma, accum,
                  tCrA(_,_,mma_k_block), tCrB(_,_,mma_k_block), src_accum);
            });
          });
        }

        int const released_pipe = smem_pipe_read;
        smem_pipe_read = (smem_pipe_read + 1 == kMlsStages)
                           ? 0 : smem_pipe_read + 1;
        smem_pipe_write = released_pipe;
        --k_tile_count;
      }
    }

  }
};

// Separate full-tile and residue-safe policies share the same collective.
// The full-tile specialization omits residue predicates and MLS filters.
template <
  int Stages, class KernelSchedule, class TileShape_, class ElementA_, class StrideA_,
  class ElementB_, class StrideB_, class TiledMma_, class GmemTiledCopyA_,
  class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_,
  class GmemTiledCopyB_, class SmemLayoutAtomB_, class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    MainloopGfx938MlsUnpredicated<Stages, KernelSchedule>,
    TileShape_, ElementA_, StrideA_,
    ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_,
    SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_,
    SmemCopyAtomB_, TransformB_>
    : CollectiveMmaGfx938MlsImpl<
          false, Stages, KernelSchedule,
          TileShape_, ElementA_, StrideA_, ElementB_, StrideB_,
          TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_,
          TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_,
          TransformB_> {};

template <
  int Stages, class KernelSchedule, class TileShape_, class ElementA_, class StrideA_,
  class ElementB_, class StrideB_, class TiledMma_, class GmemTiledCopyA_,
  class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_,
  class GmemTiledCopyB_, class SmemLayoutAtomB_, class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    MainloopGfx938Mls<Stages, KernelSchedule>,
    TileShape_, ElementA_, StrideA_, ElementB_,
    StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_,
    TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_>
    : CollectiveMmaGfx938MlsImpl<
          true, Stages, KernelSchedule,
          TileShape_, ElementA_, StrideA_, ElementB_, StrideB_,
          TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_,
          TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_,
          TransformB_> {};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  int Stages, 
  class TileShape, 
  class ElementA, 
  class StrideA_,
  class ElementB, 
  class StrideB_, 
  class TiledMma, 
  class GmemTiledCopyA,
  class SmemLayoutAtomA, 
  class SmemCopyAtomA, 
  class TransformA,
  class GmemTiledCopyB, 
  class SmemLayoutAtomB, 
  class SmemCopyAtomB,
  class TransformB>
struct CollectiveMma<
    MainloopGfx938Mls<Stages, KernelGfx938MlsPtrArray>,
    TileShape, 
    ElementA, 
    StrideA_,
    ElementB, 
    StrideB_,
    TiledMma,
    GmemTiledCopyA, 
    SmemLayoutAtomA, 
    SmemCopyAtomA, 
    TransformA,
    GmemTiledCopyB, 
    SmemLayoutAtomB, 
    SmemCopyAtomB, 
    TransformB>
    : CollectiveMmaGfx938MlsImpl<
        true, 
        Stages, 
        KernelGfx938MlsPtrArray,
        TileShape, 
        ElementA, 
        hute::remove_pointer_t<StrideA_>,
        ElementB, 
        hute::remove_pointer_t<StrideB_>,
        TiledMma,
        GmemTiledCopyA, 
        SmemLayoutAtomA, 
        SmemCopyAtomA, 
        TransformA,
        GmemTiledCopyB, 
        SmemLayoutAtomB, 
        SmemCopyAtomB, 
        TransformB> {
  using Base = CollectiveMmaGfx938MlsImpl<
      true, 
      Stages, 
      KernelGfx938MlsPtrArray,
      TileShape, 
      ElementA, 
      hute::remove_pointer_t<StrideA_>,
      ElementB, 
      hute::remove_pointer_t<StrideB_>,
      TiledMma,
      GmemTiledCopyA, 
      SmemLayoutAtomA, 
      SmemCopyAtomA, 
      TransformA,
      GmemTiledCopyB, 
      SmemLayoutAtomB, 
      SmemCopyAtomB, 
      TransformB>;
  using StrideA = StrideA_;
  using StrideB = StrideB_;
  using UnderlyingStrideA = hute::remove_pointer_t<StrideA>;
  using UnderlyingStrideB = hute::remove_pointer_t<StrideB>;
  static constexpr bool IsGrouped = std::is_pointer_v<StrideA>;
  static_assert(IsGrouped == std::is_pointer_v<StrideB>,
                "Pointer-array GEMM requires two stride tables or two shared strides.");

  struct Arguments {
    ElementA const* const* ptr_A = nullptr;
    conditional_t<IsGrouped, UnderlyingStrideA const*, UnderlyingStrideA> dA{};
    ElementB const* const* ptr_B = nullptr;
    conditional_t<IsGrouped, UnderlyingStrideB const*, UnderlyingStrideB> dB{};
  };

  struct Params {
    ElementA const* const* ptr_A;
    conditional_t<IsGrouped, UnderlyingStrideA const*, UnderlyingStrideA> dA;
    ElementB const* const* ptr_B;
    conditional_t<IsGrouped, UnderlyingStrideB const*, UnderlyingStrideB> dB;
  };
  using GroupParams = typename Base::Params;

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problems, Arguments const& args) {
    if constexpr (IsGrouped) {
      if (!args.ptr_A || !args.dA || !args.ptr_B || !args.dB) {
        return false;
      }
      if (problems.host_problem_shapes) {
        for (int i = 0; i < problems.groups(); ++i) {
          auto [m, n, k] = problems.get_host_problem_shape(i);
          if (!hytlass::detail::check_alignment<Base::kAlignmentA>(
                  make_shape(m, k, _1{}), UnderlyingStrideA{}) ||
              !hytlass::detail::check_alignment<Base::kAlignmentB>(
                  make_shape(n, k, _1{}), UnderlyingStrideB{})) {
            return false;
          }
        }
      }
      return true;
    } else {
      return detail::check_mls_array_operands<Base>(problems.get_host_problem_shape(), args);
    }
  }

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const&, Arguments const& args,
                                        void*) {
    return {args.ptr_A, args.dA, args.ptr_B, args.dB};
  }

  template <class ProblemShape>
  HYTLASS_DEVICE static GroupParams get_group_params(
      ProblemShape const& shape, Params const& params, int group_idx) {
    return Base::to_underlying_arguments(shape,
        {params.ptr_A[group_idx], detail::get_mls_ptr_array_stride(params.dA, group_idx),
         params.ptr_B[group_idx], detail::get_mls_ptr_array_stride(params.dB, group_idx)}, nullptr);
  }
};

} // namespace hytlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
