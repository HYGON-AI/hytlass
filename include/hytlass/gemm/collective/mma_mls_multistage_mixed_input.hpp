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
#include "hytlass/gemm/collective/mma_mls_multistage.hpp"

namespace hytlass::gemm::collective {

using namespace hute;

template <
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
struct CollectiveMma<
    MainloopGfx938MlsMixedInput<Stages, KernelSchedule>,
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
  using DispatchPolicy = MainloopGfx938MlsMixedInput<Stages, KernelSchedule>;
  using ArchTag = typename DispatchPolicy::ArchTag;
  using TileShape = TileShape_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using StrideA = StrideA_;
  using StrideB = StrideB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  static constexpr int kTileM = size<0>(TileShape{});
  static constexpr int kTileN = size<1>(TileShape{});
  static constexpr int kTileK = size<2>(TileShape{});
  static constexpr bool kPredicated =
      !is_same_v<KernelSchedule, KernelGfx938MlsMultistageUnpredicated>;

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
  using MlsCopyOpA = GmemTiledCopyA;
  using MlsCopyOpB = GmemTiledCopyB;
  static constexpr int kAlignmentA =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<GmemTiledCopyA, ElementA>();
  static constexpr int kAlignmentB =
      hytlass::detail::get_alignment_count_from_gmem_tiled_copy<GmemTiledCopyB, ElementB>();

  static constexpr int kReadThreadsA = size(typename SmemCopyAtomA::ThrID{});
  static constexpr int kReadThreadsB = size(typename SmemCopyAtomB::ThrID{});
  static constexpr bool kMatrixReadA = kReadThreadsA == WARP_SIZE_GPU;
  static constexpr bool kMatrixReadB = kReadThreadsB == WARP_SIZE_GPU;
  static_assert((kMatrixReadA ||
                 (kReadThreadsA == 1 && SmemCopyAtomA::NumValSrc == 1 &&
                  SmemCopyAtomA::NumValDst == 1)) &&
                (kMatrixReadB ||
                 (kReadThreadsB == 1 && SmemCopyAtomB::NumValSrc == 1 &&
                  SmemCopyAtomB::NumValDst == 1)),
                "Mixed MLS LDS copies must use warp matrix reads or scalar copies.");

  static_assert(rank(TileShape{}) == 3 && is_static<TileShape>::value);
  static_assert(sizeof_bits_v<ElementA> == MlsCopyOpA::kElementBits &&
                sizeof_bits_v<ElementB> == MlsCopyOpB::kElementBits);
  static_assert(is_same_v<typename SmemCopyAtomA::ValType, ElementA> &&
                is_same_v<typename SmemCopyAtomB::ValType, ElementB>,
                "Mixed MLS LDS reads must use the raw element types.");
  static_assert(size<3>(typename TiledMma::ThrLayoutVMNK{}) == 1);
  static_assert(kTileM % tile_size<0>(TiledMma{}) == 0 &&
                kTileN % tile_size<1>(TiledMma{}) == 0 &&
                kTileK % tile_size<2>(TiledMma{}) == 0);
  static_assert(kTileM % MlsCopyOpA::kLogicalMN == 0 &&
                kTileN % MlsCopyOpB::kLogicalMN == 0 &&
                kTileK % MlsCopyOpA::kLogicalK == 0 &&
                kTileK % MlsCopyOpB::kLogicalK == 0);

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<Stages>{}),
      Step<_2, _1, _3>{}));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<Stages>{}),
      Step<_2, _1, _3>{}));
  using SmemLayoutAPerStage = decltype(SmemLayoutA{}(_, _, _0{}));
  using SmemLayoutBPerStage = decltype(SmemLayoutB{}(_, _, _0{}));

  using SmemStorageA = hute::array_aligned<
      ElementA, cosize_v<SmemLayoutA>, MlsCopyOpA::kLdsAlignmentBytes>;
  using SmemStorageB = hute::array_aligned<
      ElementB, cosize_v<SmemLayoutB>, MlsCopyOpB::kLdsAlignmentBytes>;
  struct SharedStorage {
    SmemStorageA smem_A;
    SmemStorageB smem_B;
  };

  static_assert(sizeof(SharedStorage) <= 64 * 1024,
                "Mixed MLS exceeds the 64 KiB LDS capacity.");

  using S2RTiledCopyA = decltype(make_tiled_copy_A(SmemCopyAtomA{}, TiledMma{}));
  using S2RTiledCopyB = decltype(make_tiled_copy_B(SmemCopyAtomB{}, TiledMma{}));

  template <class TiledCopy>
  static constexpr bool is_s2r_layout_compatible() {
    if constexpr (size(typename TiledCopy::AtomNumThr{}) == WARP_SIZE_GPU) {
      return detail::is_gfx938_s2r_operand_layout_compatible<TiledCopy>();
    }
    return true;
  }

  static_assert(is_s2r_layout_compatible<S2RTiledCopyA>(),
                "Mixed MLS operand A matrix read does not match the MMA layout.");
  static_assert(is_s2r_layout_compatible<S2RTiledCopyB>(),
                "Mixed MLS operand B matrix read does not match the MMA layout.");

  static constexpr int kWarpCount = size(TiledMma{}) / WARP_SIZE_GPU;
  static constexpr int kMlsIssuersA =
      detail::gfx938_mls_issuer_count(kTileM / MlsCopyOpA::kLogicalMN, kWarpCount);
  static constexpr int kMlsIssuersB =
      detail::gfx938_mls_issuer_count(kTileN / MlsCopyOpB::kLogicalMN, kWarpCount);
  using MlsIssuerShapeA = Shape<Int<kMlsIssuersA>, _1>;
  using MlsIssuerShapeB = Shape<Int<kMlsIssuersB>, _1>;
  using OperandCtaTilerA = Shape<Int<kTileM>, Int<kTileK>>;
  using OperandCtaTilerB = Shape<Int<kTileN>, Int<kTileK>>;
  using GlobalTensorA = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(nullptr)),
      make_shape(int{}, int{}, int{}), StrideA{}));
  using GlobalTensorB = decltype(make_tensor(
      make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
      make_shape(int{}, int{}, int{}), StrideB{}));
  using MlsLoadA = decltype(make_gfx938_mls_tiled_copy(
      MlsCopyOpA{}, GlobalTensorA{}, OperandCtaTilerA{},
      MlsIssuerShapeA{}, SmemLayoutAPerStage{}));
  using MlsLoadB = decltype(make_gfx938_mls_tiled_copy(
      MlsCopyOpB{}, GlobalTensorB{}, OperandCtaTilerB{},
      MlsIssuerShapeB{}, SmemLayoutBPerStage{}));

  template <class ProblemShape>
  HYTLASS_HOST_DEVICE static auto bind_operands(
      ProblemShape const& shape, ElementA const* ptr_A, StrideA dA,
      ElementB const* ptr_B, StrideB dB) {
    auto [m, n, k, l] = append<4>(shape, _1{});
    auto a = make_tensor(make_gmem_ptr(ptr_A), make_shape(m, k, l), dA);
    auto b = make_tensor(make_gmem_ptr(ptr_B), make_shape(n, k, l), dB);
    return make_tuple(make_gfx938_mls_tiled_copy(
                          MlsCopyOpA{}, a, OperandCtaTilerA{},
                          MlsIssuerShapeA{}, SmemLayoutAPerStage{}),
                      make_gfx938_mls_tiled_copy(
                          MlsCopyOpB{}, b, OperandCtaTilerB{},
                          MlsIssuerShapeB{}, SmemLayoutBPerStage{}));
  }

  struct Arguments {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
    ElementScale const* ptr_S = nullptr;
    StrideScale dS{};
    int group_size = 0;
    ElementZero const* ptr_Z = nullptr;
  };

  using ScaleParams = detail::MixedInputScaleParams<ElementScale, ElementZero, StrideScale>;

  struct Params {
    MlsLoadA mls_load_a;
    MlsLoadB mls_load_b;
    [[no_unique_address]] ScaleParams scaling;
  };

  template <class ProblemShape>
  HYTLASS_HOST_DEVICE static Params to_underlying_arguments(
      ProblemShape const& shape, Arguments const& args, void*) {
    auto [load_a, load_b] = bind_operands(shape, args.ptr_A, args.dA,
                                           args.ptr_B, args.dB);
    Params result{load_a, load_b, {}};
    if constexpr (kHasScale) {
      int const g = args.group_size;
      result.scaling = ScaleParams::template bind<kScaleA>(
          shape, args.ptr_S, args.ptr_Z, args.dS, g, 1 + (g - 1) / kTileK);
    }
    return result;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& shape, Arguments const& args) {
    auto [m, n, k, l] = append<4>(shape, _1{});
    if constexpr (!kPredicated) {
      if (m % kTileM || n % kTileN || k % kTileK) {
        return false;
      }
    }
    return hytlass::detail::check_alignment<kAlignmentA>(
               make_shape(m, k, l), args.dA) &&
           hytlass::detail::check_alignment<kAlignmentB>(
               make_shape(n, k, l), args.dB) &&
           detail::check_srsrc<MlsCopyOpA>(args.ptr_A, args.dA, l) &&
           detail::check_srsrc<MlsCopyOpB>(args.ptr_B, args.dB, l) &&
           detail::check_mixed_input_metadata<CollectiveMma>(args, k, l);
  }

  template <class S, class Z, class Src, class Dst, class Coords, class Metadata>
  HYTLASS_DEVICE static void convert_operand(
      Src const& src, Dst& dst, Coords const& coords,
      int valid_mn, int valid_k, Metadata const& metadata,
      int begin = 0, int scale_idx = 0, int batch = 0) {
    constexpr int kValues = decltype(size(src))::value;
    bool valid[kValues];
    HYTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kValues; ++i) {
      valid[i] = elem_less(coords(i), make_coord(valid_mn, valid_k));
    }
    if constexpr (is_void_v<S>) {
      detail::MixedInputUtils<S, Z>::dequantize_operand_kblock(src, dst, valid);
    } else {
      auto scale = make_tensor<S>(dst.layout());
      HYTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kValues; ++i) {
        scale(i) = valid[i] ?
            get<0>(metadata)(begin + get<0>(coords(i)), scale_idx, batch)
            : S(0);
      }
      if constexpr (is_void_v<Z>) {
        detail::MixedInputUtils<S, Z>::dequantize_operand_kblock(
            src, dst, valid, scale);
      } else {
        auto zero = make_tensor<Z>(dst.layout());
        HYTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kValues; ++i) {
          zero(i) = valid[i] ?
              get<1>(metadata)(begin + get<0>(coords(i)), scale_idx, batch)
              : Z(0);
        }
        detail::MixedInputUtils<S, Z>::dequantize_operand_kblock(
            src, dst, valid, scale, zero);
      }
    }
  }

  template <class FrgD, class TensorA, class TensorB, class FrgC,
            class KTileIterator, class Residue, class BlkCoord>
  HYTLASS_DEVICE void operator()(
      FrgD& accum, TensorA gA, TensorB gB, FrgC const& src,
      KTileIterator k_iter, int k_tiles, Residue const& residue, int thread_idx,
      char* smem, Params const& params, BlkCoord const& coord) {
    if (k_tiles == 0) {
      return;
    }
    auto& storage = *reinterpret_cast<SharedStorage*>(smem);
    auto sA = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});
    auto sB = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});

    int const warp_id = thread_idx / WARP_SIZE_GPU;
    int const warp = static_cast<int>(__builtin_amdgcn_readfirstlane(warp_id));
    
    bool const issuer_a = warp < kMlsIssuersA;
    bool const issuer_b = warp < kMlsIssuersB;
    auto const& load_a = params.mls_load_a;
    auto const& load_b = params.mls_load_b;
    auto copy_a = load_a.get_slice(issuer_a ? warp : 0);
    auto copy_b = load_b.get_slice(issuer_b ? warp : 0);
    auto tAgA = copy_a.partition_S(gA);
    auto tBgB = copy_b.partition_S(gB);
    auto tAsA = copy_a.partition_D(sA);
    auto tBsB = copy_b.partition_D(sB);

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(thread_idx);
    auto mma_a = thr_mma.partition_fragment_A(sA(_, _, _0{}));
    auto mma_b = thr_mma.partition_fragment_B(sB(_, _, _0{}));
    auto raw_a = make_fragment_like<ElementA>(mma_a);
    auto raw_b = make_fragment_like<ElementB>(mma_b);
    auto& dst_a = conditional_return(
        conditional_t<kConvertA, true_type, false_type>{}, raw_a, mma_a);
    auto& dst_b = conditional_return(
        conditional_t<kConvertB, true_type, false_type>{}, raw_b, mma_b);
    auto coord_a = thr_mma.partition_A(
        make_identity_tensor(Shape<Int<kTileM>, Int<kTileK>>{}));
    auto coord_b = thr_mma.partition_B(
        make_identity_tensor(Shape<Int<kTileN>, Int<kTileK>>{}));
    auto s2r_a = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto s2r_b = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto read_a = s2r_a.get_thread_slice(thread_idx);
    auto read_b = s2r_b.get_thread_slice(thread_idx);
    auto smem_read_view = [](auto const& smem, auto mls_op, auto matrix_read) {
      if constexpr (decltype(matrix_read)::value) {
        return smem;
      } else {
        return make_tensor(smem.data(), make_gfx938_mls_smem_read_layout(mls_op, smem.layout()));
      }
    };
    auto tCsA = read_a.partition_S(
        smem_read_view(sA, MlsCopyOpA{}, bool_constant<kMatrixReadA>{}));
    auto tCsB = read_b.partition_S(
        smem_read_view(sB, MlsCopyOpB{}, bool_constant<kMatrixReadB>{}));
    auto tCrA = read_a.retile_D(dst_a);
    auto tCrB = read_b.retile_D(dst_b);

    int const valid_m = kPredicated ? hute::min(kTileM, int(get<0>(residue))) : kTileM;
    int const valid_n = kPredicated ? hute::min(kTileN, int(get<1>(residue))) : kTileN;
    int const last_tile = size<2>(gA) - 1;
    int const tail_k = kTileK + int(get<2>(residue));
    auto issue = [&](int tile, int pipe) {
      if (kMlsIssuersA < kWarpCount && kMlsIssuersB < kWarpCount &&
          !issuer_a && !issuer_b) {
        return;
      }
      int const valid_k = kPredicated && tile == last_tile ? tail_k : kTileK;
      if (issuer_a) {
        auto dst = tAsA(_, _, _, pipe);
        detail::mls_copy<kPredicated>(load_a, tAgA(_, _, _, tile), dst,
                              gA(_0{}, _0{}, tile), valid_m, valid_k);
      }
      if (issuer_b) {
        auto dst = tBsB(_, _, _, pipe);
        detail::mls_copy<kPredicated>(load_b, tBgB(_, _, _, tile), dst,
                              gB(_0{}, _0{}, tile), valid_n, valid_k);
      }
      asyncmark();
    };
    int const first_tile = int(*k_iter);
    int const prologue = hute::min(k_tiles, Stages - 1);
    HYTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Stages - 1; ++stage) {
      if (stage < prologue) {
        issue(first_tile + stage, stage);
      } else {
        asyncmark();
      }
    }

    int write_stage = prologue;
    int read_stage = 0;
    int next = prologue;
    HYTLASS_PRAGMA_NO_UNROLL
    for (int i = 0; i < k_tiles; ++i) {
      int const tile = first_tile + i;
      wait_asyncmark<Stages - 2>();
      s_barrier();
      copy(s2r_a, tCsA(_, _, _, read_stage), tCrA);
      copy(s2r_b, tCsB(_, _, _, read_stage), tCrB);
      if (next < k_tiles) {
        issue(first_tile + next, write_stage);
        ++next;
      } else if (i + 1 < k_tiles) {
        asyncmark();
      }
      wait_lgkmcnt<0>();
      s_barrier();
      int const valid_k = kPredicated && tile == last_tile ? tail_k : kTileK;
      int scale_idx = 0;
      if constexpr (kHasScale) {
        scale_idx = tile / params.scaling.reload_factor;
      }
      for_each(make_int_sequence<size<2>(mma_a)>{}, [&](auto k) {
        auto a = mma_a(_, _, k);
        auto b = mma_b(_, _, k);
        if constexpr (kScaleA) {
          convert_operand<ElementScale, ElementZero>(
              raw_a(_, _, k), a, coord_a(_, _, k), valid_m, valid_k,
              params.scaling.views, int(get<0>(coord)) * kTileM, scale_idx,
              int(get<3>(coord)));
        } else if constexpr (kConvertA) {
          convert_operand<void, void>(
              raw_a(_, _, k), a, coord_a(_, _, k), valid_m, valid_k, make_tuple());
        }
        if constexpr (kScaleB) {
          convert_operand<ElementScale, ElementZero>(
              raw_b(_, _, k), b, coord_b(_, _, k), valid_n, valid_k,
              params.scaling.views, int(get<1>(coord)) * kTileN, scale_idx,
              int(get<3>(coord)));
        } else if constexpr (kConvertB) {
          convert_operand<void, void>(
              raw_b(_, _, k), b, coord_b(_, _, k), valid_n, valid_k, make_tuple());
        }
        hute::transform(a, TransformA_{});
        hute::transform(b, TransformB_{});
        hute::gemm(tiled_mma, accum, a, b, src);
      });
      write_stage = read_stage;
      read_stage = (read_stage + 1 == Stages) ? 0 : read_stage + 1;
    }
  }

};

template <
  int Stages,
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
    MainloopGfx938MlsMixedInput<Stages, KernelGfx938MlsPtrArray>,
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
    TransformB_>
    : CollectiveMma<MainloopGfx938MlsMixedInput<Stages>,
    TileShape_, ElementA_, hute::remove_pointer_t<StrideA_>,
    ElementB_, hute::remove_pointer_t<StrideB_>, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
  using Base = CollectiveMma<MainloopGfx938MlsMixedInput<Stages>,
    TileShape_, ElementA_, hute::remove_pointer_t<StrideA_>,
    ElementB_, hute::remove_pointer_t<StrideB_>, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_>;
  using DispatchPolicy = MainloopGfx938MlsMixedInput<Stages, KernelGfx938MlsPtrArray>;
  using StrideA = StrideA_;
  using StrideB = StrideB_;
  using UnderlyingStrideA = hute::remove_pointer_t<StrideA>;
  using UnderlyingStrideB = hute::remove_pointer_t<StrideB>;
  static constexpr bool IsGrouped = std::is_pointer_v<StrideA>;
  static_assert(IsGrouped == std::is_pointer_v<StrideB>,
                "Pointer-array GEMM requires two stride tables or two shared strides.");
  using ElementA = typename Base::ElementA;
  using ElementB = typename Base::ElementB;
  using ElementScale = typename Base::ElementScale;
  using ElementZero = typename Base::ElementZero;
  using StrideScale = typename Base::StrideScale;
  using GroupParams = typename Base::Params;
  using StrideArgumentA = conditional_t<IsGrouped, UnderlyingStrideA const*, UnderlyingStrideA>;
  using StrideArgumentB = conditional_t<IsGrouped, UnderlyingStrideB const*, UnderlyingStrideB>;
  using StrideArgumentScale = conditional_t<IsGrouped, StrideScale const*, StrideScale>;

  struct Arguments {
    ElementA const* const* ptr_A = nullptr;
    StrideArgumentA dA{};
    ElementB const* const* ptr_B = nullptr;
    StrideArgumentB dB{};
    ElementScale const* const* ptr_S = nullptr;
    StrideArgumentScale dS{};
    int chunk_size = 0;
    ElementZero const* const* ptr_Z = nullptr;
  };

  struct ScaleParams {
    ElementScale const* const* ptr_S;
    StrideArgumentScale dS;
    int group_size;
    int reload_factor;
    [[no_unique_address]] conditional_t<Base::kHasZero, ElementZero const* const*, tuple<>> ptr_Z;
  };

  struct Params {
    ElementA const* const* ptr_A;
    StrideArgumentA dA;
    ElementB const* const* ptr_B;
    StrideArgumentB dB;
    [[no_unique_address]] conditional_t<Base::kHasScale, ScaleParams, tuple<>> scaling;
  };

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const&, Arguments const& args,
                                        void*) {
    Params result{args.ptr_A, args.dA, args.ptr_B, args.dB, {}};
    if constexpr (Base::kHasScale) {
      int const g = args.chunk_size;
      result.scaling = {args.ptr_S, args.dS, g, 1 + (g - 1) / Base::kTileK, {}};
      if constexpr (Base::kHasZero) {
        result.scaling.ptr_Z = args.ptr_Z;
      }
    }
    return result;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problems, Arguments const& args) {
    if constexpr (IsGrouped) {
      return detail::check_grouped_mixed_input_arguments<Base>(problems, args);
    } else {
      auto const shape = problems.get_host_problem_shape();
      if (!detail::check_mls_array_operands<Base>(shape, args) ||
          (args.ptr_S != nullptr) != Base::kHasScale ||
          (args.ptr_Z != nullptr) != Base::kHasZero) {
        return false;
      }
      if constexpr (Base::kHasScale) {
        int const g = args.chunk_size;
        auto const k = get<2>(shape);
        return g > 0 && (g == k || g % Base::kTileK == 0) &&
               (k <= g || get<1>(args.dS) >= 0);
      }
      return true;
    }
  }

  template <class ProblemShape>
  HYTLASS_DEVICE static GroupParams get_group_params(
      ProblemShape const& shape, Params const& params, int group_idx) {
    auto [load_a, load_b] = Base::bind_operands(
        shape, params.ptr_A[group_idx], detail::get_mls_ptr_array_stride(params.dA, group_idx),
        params.ptr_B[group_idx], detail::get_mls_ptr_array_stride(params.dB, group_idx));
    GroupParams result{load_a, load_b, {}};
    if constexpr (Base::kHasScale) {
      auto const& scaling = params.scaling;
      ElementZero const* ptr_zero = nullptr;
      if constexpr (Base::kHasZero) {
        ptr_zero = scaling.ptr_Z[group_idx];
      }
      using BoundScaleParams = typename Base::ScaleParams;
      result.scaling = BoundScaleParams::template bind<Base::kScaleA>(
          shape, scaling.ptr_S[group_idx], ptr_zero,
          detail::get_mls_ptr_array_stride(scaling.dS, group_idx),
          scaling.group_size, scaling.reload_factor);
    }
    return result;
  }
};

}  // namespace hytlass::gemm::collective
