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

#include "hytlass/detail/collective.hpp"
#include "hytlass/detail/collective/mixed_input_utils.hpp"
#include "hytlass/detail/layout.hpp"
#include "hytlass/gemm/dispatch_policy.hpp"

namespace hytlass::gemm::collective {

using namespace hute;

template <
  class Schedule,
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
struct CollectiveMma<
    MainloopTwoStageMixedInput<Schedule>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_> {
  using DispatchPolicy = MainloopTwoStageMixedInput<Schedule>;
  using ArchTag = typename DispatchPolicy::ArchTag;
  using TileShape = TileShape_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using StrideA = StrideA_;
  using StrideB = StrideB_;
  using UnderlyingStrideA = remove_pointer_t<StrideA>;
  using UnderlyingStrideB = remove_pointer_t<StrideB>;
  static constexpr bool IsGrouped = is_same_v<Schedule, KernelPtrArraySpecialized>;
  static_assert(IsGrouped == !is_same_v<StrideA, UnderlyingStrideA> &&
                IsGrouped == !is_same_v<StrideB, UnderlyingStrideB>,
                "Mixed Two-Stage Grouped requires two stride tables.");
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  static constexpr int kTileM = size<0>(TileShape{});
  static constexpr int kTileN = size<1>(TileShape{});
  static constexpr int kTileK = size<2>(TileShape{});

  using OperandTupleA = conditional_t<is_tuple<ElementA_>::value, ElementA_, tuple<ElementA_>>;
  using OperandTupleB = conditional_t<is_tuple<ElementB_>::value, ElementB_, tuple<ElementB_>>;
  static_assert(tuple_size_v<OperandTupleA> >= 1 && tuple_size_v<OperandTupleA> <= 3 &&
                tuple_size_v<OperandTupleB> >= 1 && tuple_size_v<OperandTupleB> <= 3,
                "An operand tuple holds the raw type and optional scale and zero.");
  static_assert(!(is_tuple<ElementA_>::value && is_tuple<ElementB_>::value),
                "At most one GEMM operand can be an element tuple.");
  using ElementA = detail::deduce_mixed_width_dtype_t<0, ElementA_>;
  using ElementB = detail::deduce_mixed_width_dtype_t<0, ElementB_>;
  using ScaleA = detail::deduce_mixed_width_dtype_t<1, ElementA_>;
  using ScaleB = detail::deduce_mixed_width_dtype_t<1, ElementB_>;
  using ZeroA = detail::deduce_mixed_width_dtype_t<2, ElementA_>;
  using ZeroB = detail::deduce_mixed_width_dtype_t<2, ElementB_>;
  static constexpr bool kScaleA = !is_void_v<ScaleA>;
  static constexpr bool kScaleB = !is_void_v<ScaleB>;
  using ElementScale = conditional_t<kScaleA, ScaleA, ScaleB>;
  using ElementZero = conditional_t<kScaleA, ZeroA, ZeroB>;
  static_assert(is_void_v<ZeroA> || kScaleA, "An additive zero requires a scale.");
  static_assert(is_void_v<ZeroB> || kScaleB, "An additive zero requires a scale.");
  static_assert(is_void_v<ElementZero> || is_same_v<ElementZero, ElementScale>,
                "Scale and additive zero must use the same type.");
  using StrideScale = Stride<_1, int64_t, int64_t>;
  using ConversionMode = detail::ConversionMode;
  static constexpr auto KernelConversionMode = !is_void_v<ElementZero>
      ? ConversionMode::ConvertAndScaleWithZero
      : (is_void_v<ElementScale> ? ConversionMode::DirectConvert
                                : ConversionMode::ConvertAndScale);
  static constexpr bool kHasScale = KernelConversionMode != ConversionMode::DirectConvert;
  static constexpr bool kHasZero = KernelConversionMode == ConversionMode::ConvertAndScaleWithZero;
  static constexpr bool kConvertA = kScaleA ||
      !is_same_v<ElementA, typename TiledMma::ValTypeA>;
  static constexpr bool kConvertB = kScaleB ||
      !is_same_v<ElementB, typename TiledMma::ValTypeB>;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  static constexpr int kAlignmentA =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<
          GmemTiledCopyA, ElementA>();
  static constexpr int kAlignmentB =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<
          GmemTiledCopyB, ElementB>();
  static constexpr int kChannels = kScaleA ? kTileM : kTileN;
  static constexpr int kThreads = size(TiledMma{});
  static_assert(is_same_v<typename SmemCopyAtomA::ValType, ElementA> &&
                is_same_v<typename SmemCopyAtomB::ValType, ElementB>,
                "Mixed Two-Stage LDS reads must use the raw element types.");
  static_assert(size<3>(typename TiledMma::ThrLayoutVMNK{}) == 1);
  static_assert(kTileM % tile_size<0>(TiledMma{}) == 0 &&
                kTileN % tile_size<1>(TiledMma{}) == 0 &&
                kTileK % tile_size<2>(TiledMma{}) == 0);
  static_assert(kTileM % size<0>(SmemLayoutAtomA{}) == 0 &&
                kTileK % size<1>(SmemLayoutAtomA{}) == 0 &&
                kTileN % size<0>(SmemLayoutAtomB{}) == 0 &&
                kTileK % size<1>(SmemLayoutAtomB{}) == 0);
  static_assert(size(GmemTiledCopyA{}) == kThreads &&
                size(GmemTiledCopyB{}) == kThreads);

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{}, Shape<Int<kTileM>, Int<kTileK>>{}));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{}, Shape<Int<kTileN>, Int<kTileK>>{}));
  using NonVoidScale = conditional_t<kHasScale, ElementScale, uint8_t>;
  using NonVoidZero = conditional_t<kHasZero, ElementZero, uint8_t>;

  struct SharedStorage {
    template <int Groups>
    struct Storage {
      array_aligned<ElementA, cosize_v<SmemLayoutA>> smem_A;
      array_aligned<ElementB, cosize_v<SmemLayoutB>> smem_B;
      [[no_unique_address]] array<NonVoidScale, kHasScale ? Groups * kChannels : 0> smem_scale;
      [[no_unique_address]] array<NonVoidZero, kHasZero ? Groups * kChannels : 0> smem_zero;
    };
    static constexpr int kMetadataGroups =
        kHasScale && sizeof(Storage<2>) <= 64 * 1024 ? 2 : 1;
    using TensorStorage = Storage<kMetadataGroups>;
    TensorStorage tensors;
  };
  static_assert(sizeof(SharedStorage) <= 64 * 1024,
                "Mixed Two-Stage exceeds the 64 KiB LDS capacity.");

  struct DenseArguments {
    ElementA const* ptr_A = nullptr;
    UnderlyingStrideA dA{};
    ElementB const* ptr_B = nullptr;
    UnderlyingStrideB dB{};
    ElementScale const* ptr_S = nullptr;
    StrideScale dS{};
    int group_size = 0;
    ElementZero const* ptr_Z = nullptr;
  };

  struct GroupedArguments {
    ElementA const* const* ptr_A = nullptr;
    UnderlyingStrideA const* dA = nullptr;
    ElementB const* const* ptr_B = nullptr;
    UnderlyingStrideB const* dB = nullptr;
    ElementScale const* const* ptr_S = nullptr;
    StrideScale const* dS = nullptr;
    int chunk_size = 0;
    ElementZero const* const* ptr_Z = nullptr;
  };

  using Arguments = conditional_t<IsGrouped, GroupedArguments, DenseArguments>;

  using ScaleParams = detail::MixedInputScaleParams<ElementScale, ElementZero, StrideScale>;

  struct GroupParams {
    ElementA const* ptr_A;
    UnderlyingStrideA dA;
    ElementB const* ptr_B;
    UnderlyingStrideB dB;
    [[no_unique_address]] ScaleParams scaling;
  };

  struct GroupedScaleParams {
    ElementScale const* const* ptr_S;
    StrideScale const* dS;
    int group_size;
    int reload_factor;
    [[no_unique_address]] conditional_t<kHasZero,
        ElementZero const* const*, tuple<>> ptr_Z;
  };

  struct GroupedParams {
    ElementA const* const* ptr_A;
    UnderlyingStrideA const* dA;
    ElementB const* const* ptr_B;
    UnderlyingStrideB const* dB;
    [[no_unique_address]] conditional_t<kHasScale,
        GroupedScaleParams, tuple<>> scaling;
  };

  using Params = conditional_t<IsGrouped, GroupedParams, GroupParams>;

  template <class ProblemShape>
  HYTLASS_HOST_DEVICE static Params to_underlying_arguments(
      ProblemShape const& shape, Arguments const& args, void*) {
    Params result{args.ptr_A, args.dA, args.ptr_B, args.dB, {}};
    if constexpr (kHasScale) {
      if constexpr (IsGrouped) {
        int const g = args.chunk_size;
        result.scaling = {args.ptr_S, args.dS, g, 1 + (g - 1) / kTileK, {}};
        if constexpr (kHasZero) {
          result.scaling.ptr_Z = args.ptr_Z;
        }
      } else {
        int const g = args.group_size;
        result.scaling = ScaleParams::template bind<kScaleA>(
            shape, args.ptr_S, args.ptr_Z, args.dS, g, 1 + (g - 1) / kTileK);
      }
    }
    return result;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& shape, Arguments const& args) {
    if constexpr (IsGrouped) {
      return detail::check_grouped_mixed_input_arguments<CollectiveMma>(shape, args);
    } else {
      auto [m, n, k, l] = append<4>(shape, _1{});
      return hytlass::detail::check_alignment<kAlignmentA>(
                 make_shape(m, k, l), args.dA) &&
             hytlass::detail::check_alignment<kAlignmentB>(
                 make_shape(n, k, l), args.dB) &&
             detail::check_mixed_input_metadata<CollectiveMma>(args, k, l);
    }
  }

  template <class ProblemShape>
  HYTLASS_DEVICE static GroupParams get_group_params(
      ProblemShape const& shape, GroupedParams const& params, int group_idx) {
    GroupParams result{params.ptr_A[group_idx], params.dA[group_idx],
                       params.ptr_B[group_idx], params.dB[group_idx], {}};
    if constexpr (kHasScale) {
      auto const& scaling = params.scaling;
      ElementZero const* ptr_zero = nullptr;
      if constexpr (kHasZero) {
        ptr_zero = scaling.ptr_Z[group_idx];
      }
      result.scaling = ScaleParams::template bind<kScaleA>(
          shape, scaling.ptr_S[group_idx], ptr_zero, scaling.dS[group_idx],
          scaling.group_size, scaling.reload_factor);
    }
    return result;
  }

  using PreviousGroup = tuple<ElementScale const*, ElementZero const*>;

  template <int I, class Metadata, class T>
  HYTLASS_DEVICE static T channel_metadata(
      Metadata const& metadata, T const* previous, int channel, bool use_previous) {
    if constexpr (SharedStorage::kMetadataGroups == 2) {
      return get<I>(metadata)(channel, int(use_previous));
    } else {
      return use_previous ? previous[channel] : get<I>(metadata)(channel, 0);
    }
  }

  template <class S, class Z, class Src, class Dst, class Coords, class Metadata>
  HYTLASS_DEVICE static void convert_operand(
      Src const& src, Dst& dst, Coords const& coords,
      int valid_mn, int first_valid_k, int group_split_k,
      Metadata const& metadata, PreviousGroup const& previous_group) {
    constexpr int kValues = decltype(size(src))::value;
    bool valid[kValues];
    HYTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kValues; ++i) {
      auto const coord = coords(i);
      valid[i] = get<0>(coord) < valid_mn && get<1>(coord) >= first_valid_k;
    }
    if constexpr (is_void_v<S>) {
      detail::MixedInputUtils<S, Z>::dequantize_operand_kblock(src, dst, valid);
    } else {
      auto scale = make_tensor<S>(dst.layout());
      HYTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kValues; ++i) {
        auto const coord = coords(i);
        scale(i) = valid[i] ? channel_metadata<0>(metadata, get<0>(previous_group),
                       get<0>(coord), get<1>(coord) < group_split_k) : S(0);
      }
      if constexpr (is_void_v<Z>) {
        detail::MixedInputUtils<S, Z>::dequantize_operand_kblock(
            src, dst, valid, scale);
      } else {
        auto zero = make_tensor<Z>(dst.layout());
        HYTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kValues; ++i) {
          auto const coord = coords(i);
          zero(i) = valid[i] ? channel_metadata<1>(metadata, get<1>(previous_group),
                          get<0>(coord), get<1>(coord) < group_split_k) : Z(0);
        }
        detail::MixedInputUtils<S, Z>::dequantize_operand_kblock(
            src, dst, valid, scale, zero);
      }
    }
  }

  template <class FrgD, class TensorA, class TensorB, class FrgC,
            class KTileIterator, class ResidueMNK, class BlkCoord>
  HYTLASS_DEVICE void operator()(
      FrgD& accum, TensorA gA, TensorB gB, FrgC const& src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK const& residue_mnk, int thread_idx, char* smem,
      ScaleParams const& scaling, BlkCoord const& blk_coord) {

    auto& storage = reinterpret_cast<SharedStorage*>(smem)->tensors;
    auto sA = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});
    auto sB = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});
    auto cA = make_identity_tensor(Shape<Int<kTileM>, Int<kTileK>>{});
    auto cB = make_identity_tensor(Shape<Int<kTileN>, Int<kTileK>>{});

    // Shift the K origin to put the partial K block first.
    gA.data() = &gA(0, get<2>(residue_mnk), 0);
    gB.data() = &gB(0, get<2>(residue_mnk), 0);

    GmemTiledCopyA copy_a;
    GmemTiledCopyB copy_b;
    auto load_a = copy_a.get_slice(thread_idx);
    auto load_b = copy_b.get_slice(thread_idx);
    auto tAgA = load_a.partition_S(gA);
    auto tBgB = load_b.partition_S(gB);
    auto tAsA = load_a.partition_D(sA);
    auto tBsB = load_b.partition_D(sB);
    auto tArA = make_fragment_like(tAsA);
    auto tBrB = make_fragment_like(tBsB);
    auto tAcA = load_a.partition_S(cA);
    auto tBcB = load_b.partition_S(cB);

    auto tApA = make_tensor<bool>(make_shape(size<1>(tAsA), size<2>(tAsA)), Stride<_1, _0>{});
    auto tBpB = make_tensor<bool>(make_shape(size<1>(tBsB), size<2>(tBsB)), Stride<_1, _0>{});
    HYTLASS_PRAGMA_UNROLL
    for (int m = 0; m < size<0>(tApA); ++m) {
      tApA(m, 0) = get<0>(tAcA(0, m, 0)) < get<0>(residue_mnk);
    }
    HYTLASS_PRAGMA_UNROLL
    for (int n = 0; n < size<0>(tBpB); ++n) {
      tBpB(n, 0) = get<0>(tBcB(0, n, 0)) < get<1>(residue_mnk);
    }

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(thread_idx);
    auto mma_a = thr_mma.partition_fragment_A(sA);
    auto mma_b = thr_mma.partition_fragment_B(sB);
    auto raw_a = make_fragment_like<ElementA>(mma_a);
    auto raw_b = make_fragment_like<ElementB>(mma_b);
    auto& read_a = conditional_return(
        conditional_t<kConvertA, true_type, false_type>{}, raw_a, mma_a);
    auto& read_b = conditional_return(
        conditional_t<kConvertB, true_type, false_type>{}, raw_b, mma_b);
    auto coord_a = thr_mma.partition_A(cA);
    auto coord_b = thr_mma.partition_B(cB);
    auto s2r_a = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto s2r_b = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto read_thr_a = s2r_a.get_slice(thread_idx);
    auto read_thr_b = s2r_b.get_slice(thread_idx);
    auto tCsA = read_thr_a.partition_S(sA);
    auto tCsB = read_thr_b.partition_S(sB);
    auto tCrA = read_thr_a.retile_D(read_a);
    auto tCrB = read_thr_b.retile_D(read_b);

    using MetadataGroups = Int<SharedStorage::kMetadataGroups>;
    auto channels = make_tuple(
        make_tensor(make_smem_ptr(storage.smem_scale.data()),
                    Layout<Shape<Int<kHasScale ? kChannels : 0>, MetadataGroups>>{}),
        make_tensor(make_smem_ptr(storage.smem_zero.data()),
                    Layout<Shape<Int<kHasZero ? kChannels : 0>, MetadataGroups>>{}));

    int const valid_m = hute::min(kTileM, int(get<0>(residue_mnk)));
    int const valid_n = hute::min(kTileN, int(get<1>(residue_mnk)));
    int const k_shift = -int(get<2>(residue_mnk));
    int first_valid_k = int(*k_tile_iter) == 0 ? k_shift : 0;

    clear(tArA);
    clear(tBrB);
    {
      auto tAgAk = tAgA(_, _, _, *k_tile_iter);
      HYTLASS_PRAGMA_UNROLL
      for (int k = 0; k < size<2>(tArA); ++k) {
        if (get<1>(tAcA(0, 0, k)) >= first_valid_k) {
          copy_if(copy_a, tApA(_, k), tAgAk(_, _, k), tArA(_, _, k));
        }
      }
      auto tBgBk = tBgB(_, _, _, *k_tile_iter);
      HYTLASS_PRAGMA_UNROLL
      for (int k = 0; k < size<2>(tBrB); ++k) {
        if (get<1>(tBcB(0, 0, k)) >= first_valid_k) {
          copy_if(copy_b, tBpB(_, k), tBgBk(_, _, k), tBrB(_, _, k));
        }
      }
    }

    HYTLASS_PRAGMA_NO_UNROLL
    for (int remaining = k_tile_count; remaining > 0; --remaining) {
      copy(tArA, tAsA);
      copy(tBrB, tBsB);
      int group_split_k = 0;
      PreviousGroup previous_group{nullptr, nullptr};
      if constexpr (kHasScale) {
        int const tile = int(*k_tile_iter);
        int const scale_idx = tile / scaling.reload_factor;
        // A shifted tile starts in the previous logical K tile.
        int const previous_idx = tile > 0 && k_shift > 0
            ? (tile - 1) / scaling.reload_factor : scale_idx;
        bool const crosses_group = previous_idx != scale_idx;
        group_split_k = crosses_group ? k_shift : 0;
        int const channel_begin = kScaleA ? int(get<0>(blk_coord)) * kTileM
                                          : int(get<1>(blk_coord)) * kTileN;
        int const valid_channels = kScaleA ? valid_m : valid_n;
        auto const l = get<3>(blk_coord);
        auto const& globals = scaling.views;
        HYTLASS_PRAGMA_UNROLL
        for (int group = 0; group < SharedStorage::kMetadataGroups; ++group) {
          if (group == 0 || crosses_group) {
            int const idx = group == 0 ? scale_idx : previous_idx;
            for (int i = thread_idx; i < valid_channels; i += kThreads) {
              get<0>(channels)(i, group) = get<0>(globals)(channel_begin + i, idx, l);
              if constexpr (kHasZero) {
                get<1>(channels)(i, group) = get<1>(globals)(channel_begin + i, idx, l);
              }
            }
          }
        }
        if constexpr (SharedStorage::kMetadataGroups == 1) {
          // Preserve tiles that fit only one metadata group in LDS.
          if (crosses_group && valid_channels > 0) {
            get<0>(previous_group) = &get<0>(globals)(channel_begin, previous_idx, l);
            if constexpr (kHasZero) {
              get<1>(previous_group) = &get<1>(globals)(channel_begin, previous_idx, l);
            }
          }
        }
      }
      __syncthreads();

      if (remaining > 1) {
        ++k_tile_iter;
        copy_if(copy_a, tApA, tAgA(_, _, _, *k_tile_iter), tArA);
        copy_if(copy_b, tBpB, tBgB(_, _, _, *k_tile_iter), tBrB);
      }
      for_each(make_int_sequence<size<2>(mma_a)>{}, [&](auto k) {
        copy(s2r_a, tCsA(_, _, k), tCrA(_, _, k));
        copy(s2r_b, tCsB(_, _, k), tCrB(_, _, k));
        auto a = mma_a(_, _, k);
        auto b = mma_b(_, _, k);
        if constexpr (kConvertA) {
          convert_operand<ScaleA, ZeroA>(raw_a(_, _, k), a, coord_a(_, _, k),
              valid_m, first_valid_k, group_split_k, channels, previous_group);
        }
        if constexpr (kConvertB) {
          convert_operand<ScaleB, ZeroB>(raw_b(_, _, k), b, coord_b(_, _, k),
              valid_n, first_valid_k, group_split_k, channels, previous_group);
        }
        hute::transform(a, TransformA_{});
        hute::transform(b, TransformB_{});
        hute::gemm(tiled_mma, accum, a, b, src_accum);
      });
      __syncthreads();
      first_valid_k = 0;
    }
  }
};

}  // namespace hytlass::gemm::collective
