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

#include <hute/arch/config.hpp>
#include <hute/arch/copy_gfx928.hpp>
#include <hute/arch/copy_gfx938.hpp>

#include <hute/atom/copy_traits_gfx928.hpp>
#include <hute/atom/copy_traits.hpp>
#include <hute/atom/copy_atom.hpp>

#include <hute/layout.hpp>
#include <hute/layout_composed.hpp>
#include <hute/swizzle.hpp>

namespace hute
{

// Logical transaction layout used by the matched matrix_load + ds_read_matrix
// path. For T=1 this is a linear address-anchor layout: it describes the
// transaction shape, panel spacing, stage footprint, and DS-read bases. It does
// not describe the per-element physical permutation performed internally by
// matrix_load.
template <MlsB16Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
make_gfx938_mls_smem_layout_atom()
{
  static_assert(T == 0 || T == 1);
  static_assert(gfx938_mls_interleave_supported_v<16, Interleave>);

  if constexpr (T == 0 && MlsShape == MlsB16Shape::Shape64x16) {
    return Layout<
        Shape<Shape<_32, _2>, _16>,
        Stride<Stride<_1, _512>, _32>>{};
  }
  else if constexpr (T == 0 &&
                     MlsShape == MlsB16Shape::Shape32x32) {
    return Layout<Shape<_32, _32>, Stride<_1, _32>>{};
  }
  else if constexpr (T == 0) {
    return Layout<Shape<_32, _16>, Stride<_1, _32>>{};
  }
  else if constexpr (MlsShape == MlsB16Shape::Shape64x16) {
    using PanelStride = conditional_t<
        Interleave == Gfx938MlsInterleave::Interleave2,
        _1024,
        _512>;
    return Layout<
        Shape<_16, Shape<_32, _2>>,
        Stride<_32, Stride<_1, PanelStride>>>{};
  }
  else if constexpr (MlsShape == MlsB16Shape::Shape32x32) {
    return Layout<Shape<_32, _32>, Stride<_32, _1>>{};
  }
  else {
    return Layout<Shape<_16, _32>, Stride<_32, _1>>{};
  }
}

template <MlsB16Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
make_gfx938_mls_smem_layout_atom(
    GFX938_MLS_LOAD_B16<MlsShape, T, Interleave>)
{
  return make_gfx938_mls_smem_layout_atom<
      MlsShape, T, Interleave>();
}

template <MlsB8Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
make_gfx938_mls_smem_layout_atom()
{
  static_assert(T == 0 || T == 1);
  static_assert(gfx938_mls_interleave_supported_v<8, Interleave>);
  static_assert(
      T == 0 || Interleave != Gfx938MlsInterleave::Interleave4,
      "GFX938 matrix_load B8 T=1 does not support Interleave4.");

  if constexpr (T == 0 && MlsShape == MlsB8Shape::Shape64x16 &&
                Interleave == Gfx938MlsInterleave::NonInterleave) {
    return Layout<Shape<_64, _16>, Stride<_1, _64>>{};
  }
  else if constexpr (T == 0 && MlsShape == MlsB8Shape::Shape64x16) {
    return Layout<
        Shape<_64, Shape<_8, _2>>,
        Stride<_1, Stride<_64, _1024>>>{};
  }
  else if constexpr (T == 0 && MlsShape == MlsB8Shape::Shape128x16 &&
                     Interleave == Gfx938MlsInterleave::NonInterleave) {
    return Layout<
        Shape<Shape<_64, _2>, _16>,
        Stride<Stride<_1, _2048>, _64>>{};
  }
  else if constexpr (T == 0 && MlsShape == MlsB8Shape::Shape128x16) {
    return Layout<
        Shape<Shape<_64, _2>, Shape<_8, _2>>,
        Stride<Stride<_1, _2048>, Stride<_64, _1024>>>{};
  }
  else if constexpr (T == 0) {
    return Layout<Shape<_64, _32>, Stride<_1, _64>>{};
  }
  else if constexpr (MlsShape == MlsB8Shape::Shape64x16) {
    return Layout<Shape<_16, _64>, Stride<_64, _1>>{};
  }
  else if constexpr (MlsShape == MlsB8Shape::Shape128x16 &&
                     Interleave == Gfx938MlsInterleave::Interleave2) {
    return Layout<
        Shape<_16, Shape<_64, _2>>,
        Stride<_64, Stride<_1, _2048>>>{};
  }
  else if constexpr (MlsShape == MlsB8Shape::Shape128x16) {
    return Layout<
        Shape<_16, Shape<_64, _2>>,
        Stride<_64, Stride<_1, _1024>>>{};
  }
  else {
    return Layout<Shape<_32, _64>, Stride<_64, _1>>{};
  }
}

template <MlsB8Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave>
HUTE_HOST_DEVICE constexpr auto
make_gfx938_mls_smem_layout_atom(
    GFX938_MLS_LOAD_B8<MlsShape, T, Interleave>)
{
  return make_gfx938_mls_smem_layout_atom<
      MlsShape, T, Interleave>();
}

namespace detail {

// T=1 writes a panel of 16 rows, rotating the four K segments by row / 2.
template <int PanelK, class AnchorLayout>
HUTE_HOST_DEVICE constexpr auto make_gfx938_mls_transposed_smem_read_layout(
    AnchorLayout const& anchors) {
  static_assert(is_static<AnchorLayout>::value && rank(AnchorLayout{}) == 3);
  constexpr int kSegment = PanelK / 4;
  constexpr int kPanelElements = 16 * PanelK;
  static_assert(size<0>(AnchorLayout{}) % 16 == 0 &&
                size<1>(AnchorLayout{}) % PanelK == 0);
  static_assert(cosize_v<AnchorLayout> % kPanelElements == 0);

  auto rest = get<1>(zipped_divide(anchors, Shape<_16, Int<PanelK>, _1>{}));
  auto expanded = make_layout(
      rest.shape(),
      transform_leaf(rest.stride(), [](auto d) { return _4{} * d; }));

  // The zero-stride digit discards carries from the segment rotation.
  using DomainMN = Layout<Shape<_2, _8>,
                         Stride<Int<4 * PanelK>, Int<8 * PanelK + kSegment>>>;
  using DomainK = Layout<Shape<Int<kSegment>, _4>, Stride<_1, Int<kSegment>>>;
  auto domain = make_layout(
      make_layout(DomainMN{}, get<0>(expanded)),
      make_layout(DomainK{}, get<1>(expanded)),
      get<2>(expanded));
  using Pack = Layout<
      Shape<Int<kSegment>, _4, _4, _2, _8,
            Int<cosize_v<AnchorLayout> / kPanelElements>>,
      Stride<_1, Int<kSegment>, _0, Int<PanelK>, Int<2 * PanelK>,
             Int<kPanelElements>>>;
  return make_composed_layout(Pack{}, _0{}, domain);
}

}  // namespace detail

// Element-addressed views of the same allocation as the transaction anchors.
// The producer's anchor layout still determines the storage and stage strides.
template <MlsB8Shape MlsShape, class AnchorLayout>
HUTE_HOST_DEVICE constexpr auto make_gfx938_mls_smem_read_layout(
    GFX938_MLS_LOAD_B8<MlsShape, 1, Gfx938MlsInterleave::NonInterleave>,
    AnchorLayout const& anchors) {
  return detail::make_gfx938_mls_transposed_smem_read_layout<64>(anchors);
}

template <MlsB8Shape MlsShape, class AnchorLayout, int T,
          enable_if_t<T == 0, int> = 0>
HUTE_HOST_DEVICE constexpr auto make_gfx938_mls_smem_read_layout(
    GFX938_MLS_LOAD_B8<MlsShape, T, Gfx938MlsInterleave::NonInterleave>,
    AnchorLayout const& anchors) {
  // In every group of four K rows, the last two swap the 32-row halves.
  return make_composed_layout(Swizzle<1, 5, 2>{}, _0{}, anchors);
}

template <MlsB16Shape MlsShape, int T, class AnchorLayout>
HUTE_HOST_DEVICE constexpr auto make_gfx938_mls_smem_read_layout(
    GFX938_MLS_LOAD_B16<MlsShape, T, Gfx938MlsInterleave::NonInterleave>,
    AnchorLayout const& anchors) {
  if constexpr (T == 1) {
    return detail::make_gfx938_mls_transposed_smem_read_layout<32>(anchors);
  } else {
    return anchors;
  }
}

// Checks the transaction extents and address anchors against the
// matrix_load layout. The instruction applies its own element permutation.
template <class CopyOp, class DstLayout>
HUTE_HOST_DEVICE constexpr bool
gfx938_mls_destination_layout_compatible()
{
  using InstructionLayout = remove_cvref_t<decltype(
      make_gfx938_mls_smem_layout_atom(CopyOp{}))>;
  static_assert(rank(DstLayout{}) == 2 && rank(InstructionLayout{}) == 2,
                "An MLS destination transaction must be rank 2.");
  static_assert(size<0>(DstLayout{}) == size<0>(InstructionLayout{}) &&
                    size<1>(DstLayout{}) == size<1>(InstructionLayout{}),
                "An MLS destination transaction must have instruction extents.");

  int const dst_origin = static_cast<int>(
      DstLayout{}(make_coord(0, 0)));
  int const instruction_origin = static_cast<int>(
      InstructionLayout{}(make_coord(0, 0)));
  for (int mn = 0; mn < static_cast<int>(size<0>(InstructionLayout{}));
       ++mn) {
    for (int k = 0; k < static_cast<int>(size<1>(InstructionLayout{}));
         ++k) {
      if (static_cast<int>(DstLayout{}(make_coord(mn, k))) - dst_origin !=
          static_cast<int>(InstructionLayout{}(make_coord(mn, k))) -
              instruction_origin) {
        return false;
      }
    }
  }
  return true;
}

// Check the physical LDS origin of every transaction in a CTA-stage Rest.
// This is a tiled-copy factory contract rather than Copy_Atom state: a single
// matrix_load still knows nothing about the surrounding CTA transaction set.
template <class RestLayout, int ElementBytes, int AlignmentBytes>
HUTE_HOST_DEVICE constexpr bool
gfx938_mls_transaction_origins_aligned()
{
  for (int mn = 0; mn < static_cast<int>(size<0>(RestLayout{})); ++mn) {
    for (int k = 0; k < static_cast<int>(size<1>(RestLayout{})); ++k) {
      int const element_offset = static_cast<int>(
          RestLayout{}(make_coord(mn, k)));
      if (element_offset < 0 ||
          element_offset * ElementBytes % AlignmentBytes != 0) {
        return false;
      }
    }
  }
  return true;
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// SRSRC-backed transaction state and address resolution
////////////////////////////////////////////////////////////////////////////////////////////////////

struct Gfx938MlsLogicalFilters
{
  int mn_filter_ = 0;
  int k_filter_ = 0;
};

namespace detail
{

template <class SrcCoord, class GStride>
HUTE_HOST_DEVICE constexpr
int64_t
gfx938_mls_coord_element_offset(SrcCoord const& src_coord,
                                 GStride const& g_stride)
{
  if constexpr (is_tuple<SrcCoord>::value) {
    static_assert(rank_v<SrcCoord> == rank_v<GStride>,
                   "MLS source coordinates must match the GMEM tensor stride rank.");
    return static_cast<int64_t>(
        crd2idx(src_coord, repeat_like(src_coord, Int<1>{}),
                g_stride));
  }
  else {
    return static_cast<int64_t>(src_coord);
  }
}

template <class CopyOp, class GStride>
struct MLS_LOAD_Unpack
{
  template <class TS, class SLayout,
            class TD, class DLayout>
  HUTE_HOST_DEVICE friend constexpr void
    copy_unpack(Copy_Traits<CopyOp, GStride> const& traits,
                Tensor<TS,SLayout>              const& src,
                Tensor<TD,DLayout>                   & dst)
  {
    static_assert(is_smem<TD>::value,
                  "GFX938 MLS_LOAD requires shared-memory destination.");
    static_assert(rank(SLayout{}) == 1 && rank(DLayout{}) == 1,
                  "GFX938 MLS_LOAD requires one rank-1 instruction tensor.");

    static_assert(size(SLayout{}) == CopyOp::kLdsWriteElements,
                   "MLS source must contain exactly one instruction footprint.");
    static_assert(size(DLayout{}) == CopyOp::kLdsWriteElements,
                   "MLS destination must contain exactly one instruction footprint.");

    auto const src_coord = src(Int<0>{});
    int64_t const element_offset = gfx938_mls_coord_element_offset(
        src_coord, traits.g_stride_);
    Gfx938MlsSrsrc const transaction_srsrc =
        make_gfx938_mls_transaction_srsrc(
            traits.srsrc_, element_offset, CopyOp::kElementBytes);

    CopyOp::copy(transaction_srsrc, raw_pointer_cast(dst.data()));
  }
};

} // namespace detail

////////////////////////////////////////////////////////////////////////////////////////////////////
// SRSRC-backed matrix_load CopyAtom
////////////////////////////////////////////////////////////////////////////////////////////////////

template <MlsB16Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave,
          class GStride>
struct Copy_Traits<
    GFX938_MLS_LOAD_B16<MlsShape, T, Interleave>,
    GStride>
    : detail::MLS_LOAD_Unpack<
          GFX938_MLS_LOAD_B16<MlsShape, T, Interleave>, GStride>
{
  using CopyOp = GFX938_MLS_LOAD_B16<MlsShape, T, Interleave>;
  using NumBits = Int<CopyOp::kNumBits>;
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, NumBits>>;
  using DstLayout = Layout<Shape<_1, NumBits>>;
  using RefLayout = DstLayout;
  using Srsrc = typename CopyOp::Srsrc;
  using SmemLayoutAtom = remove_cvref_t<decltype(
      make_gfx938_mls_smem_layout_atom(CopyOp{}))>;

  Srsrc srsrc_{};
  GStride g_stride_{};

  HUTE_HOST_DEVICE constexpr Copy_Traits() = default;

  HUTE_HOST_DEVICE constexpr
  Copy_Traits(Srsrc const& srsrc,
              GStride const& g_stride)
      : srsrc_(srsrc), g_stride_(g_stride) {}

  HUTE_HOST_DEVICE constexpr
  Srsrc const& get_mls_srsrc() const
  {
    return srsrc_;
  }

  HUTE_HOST_DEVICE constexpr Copy_Traits
  with(Gfx938MlsLogicalFilters const& filters) const
  {
    int const major_filter =
        CopyOp::kT == 0 ? filters.k_filter_ : filters.mn_filter_;
    int const nonmajor_filter =
        CopyOp::kT == 0 ? filters.mn_filter_ : filters.k_filter_;
    Copy_Traits result = *this;
    uint32_t const filter_bits =
        (static_cast<uint32_t>(nonmajor_filter) & 0xffu) |
        ((static_cast<uint32_t>(major_filter) & 0xffu) << 8);
    uint32_t const control =
        result.srsrc_.dwords[Gfx938MlsSrsrc::kControlDwordIndex];
    result.srsrc_.dwords[Gfx938MlsSrsrc::kControlDwordIndex] =
        (control & 0xffff0000u) | filter_bits;
    return result;
  }
};

template <MlsB8Shape MlsShape, int T,
          Gfx938MlsInterleave Interleave,
          class GStride>
struct Copy_Traits<
    GFX938_MLS_LOAD_B8<MlsShape, T, Interleave>,
    GStride>
    : detail::MLS_LOAD_Unpack<
          GFX938_MLS_LOAD_B8<MlsShape, T, Interleave>, GStride>
{
  using CopyOp = GFX938_MLS_LOAD_B8<MlsShape, T, Interleave>;
  using NumBits = Int<CopyOp::kNumBits>;
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, NumBits>>;
  using DstLayout = Layout<Shape<_1, NumBits>>;
  using RefLayout = DstLayout;
  using Srsrc = typename CopyOp::Srsrc;
  using SmemLayoutAtom = remove_cvref_t<decltype(
      make_gfx938_mls_smem_layout_atom(CopyOp{}))>;

  Srsrc srsrc_{};
  GStride g_stride_{};

  HUTE_HOST_DEVICE constexpr Copy_Traits() = default;

  HUTE_HOST_DEVICE constexpr
  Copy_Traits(Srsrc const& srsrc,
              GStride const& g_stride)
      : srsrc_(srsrc), g_stride_(g_stride) {}

  HUTE_HOST_DEVICE constexpr
  Srsrc const& get_mls_srsrc() const
  {
    return srsrc_;
  }

  HUTE_HOST_DEVICE constexpr Copy_Traits
  with(Gfx938MlsLogicalFilters const& filters) const
  {
    int const major_filter =
        CopyOp::kT == 0 ? filters.k_filter_ : filters.mn_filter_;
    int const nonmajor_filter =
        CopyOp::kT == 0 ? filters.mn_filter_ : filters.k_filter_;
    Copy_Traits result = *this;
    uint32_t const filter_bits =
        (static_cast<uint32_t>(nonmajor_filter) & 0xffu) |
        ((static_cast<uint32_t>(major_filter) & 0xffu) << 8);
    uint32_t const control =
        result.srsrc_.dwords[Gfx938MlsSrsrc::kControlDwordIndex];
    result.srsrc_.dwords[Gfx938MlsSrsrc::kControlDwordIndex] =
        (control & 0xffff0000u) | filter_bits;
    return result;
  }
};

namespace detail
{

template <class CopyOp, class GStride>
HUTE_HOST_DEVICE constexpr auto
gfx938_mls_leading_stride(GStride const& g_stride)
{
  return get<1 - CopyOp::kT>(g_stride);
}

template <class CopyOp, class GStride>
HUTE_HOST_DEVICE constexpr bool
gfx938_mls_stride_encodable(GStride const& stride)
{
  auto const pitch = gfx938_mls_leading_stride<CopyOp>(stride);
  return static_cast<uint64_t>(pitch) <= Gfx938MlsSrsrc::kMaxLeadingStrideElements &&
         pitch % CopyOp::kLeadingStrideAlignmentElements == 0;
}

} // namespace detail

template <class CopyOp, class GEngine, class GLayout>
HUTE_HOST_DEVICE auto
make_gfx938_mls_copy_atom(CopyOp const&,
                          Tensor<GEngine,GLayout> const& gtensor)
{
  static_assert(is_gmem<GEngine>::value,
                "GFX938 MLS CopyAtom requires a GMEM source tensor.");
  static_assert(rank(GLayout{}) == 3,
                "GFX938 MLS source tensor must have shape (MN,K,L).");
  using Element = typename GEngine::value_type;
  using GStride = remove_cvref_t<decltype(gtensor.stride())>;
  using UnitStride = remove_cvref_t<decltype(
      get<CopyOp::kT>(GStride{}))>;
  static_assert(is_same_v<UnitStride, _1>,
                "matrix_load requires the T-selected tensor axis to have unit stride.");
  static_assert(sizeof(Element) * 8 == CopyOp::kElementBits,
                "matrix_load CopyOp and GMEM element widths must match.");

  using Traits = Copy_Traits<CopyOp, GStride>;
  using Atom = Copy_Atom<Traits, Element>;

  Traits traits{
      make_gfx938_mls_srsrc(
          raw_pointer_cast(gtensor.data()),
          static_cast<uint32_t>(
              detail::gfx938_mls_leading_stride<CopyOp>(gtensor.stride())),
          Gfx938MlsControl{
              0, 0, true, CopyOp::kInterleave}),
      gtensor.stride()};
  return Atom{traits};
}

// Build the CTA TiledCopy from a complete operand identity domain. The tiled
// copy covers one issuer round; partition_S/D expose the per-issuer transaction
// Rest over the complete CTA operand. CTA shape, issuer shape, transaction
// Rest, and every intermediate layout are factory locals only; none become
// Copy_Traits or Copy_Atom state.
template <class CopyOp, class GEngine, class GLayout,
          class CtaTiler, class IssuerShape>
HUTE_HOST_DEVICE auto
make_gfx938_mls_tiled_copy(
    CopyOp const& copy_op,
    Tensor<GEngine,GLayout> const& gtensor,
    CtaTiler const& cta_tiler,
    IssuerShape const& issuer_shape)
{
  static_assert(is_static<CtaTiler>::value && rank(CtaTiler{}) == 2,
                "MLS operand CTA tiler must be a static rank-2 shape.");
  static_assert(is_static<IssuerShape>::value && rank(IssuerShape{}) == 2,
                "MLS issuer shape must be a static rank-2 shape.");
  static_assert(size<0>(CtaTiler{}) > Int<0>{} &&
                    size<1>(CtaTiler{}) > Int<0>{});
  static_assert(size<0>(IssuerShape{}) > Int<0>{} &&
                    size<1>(IssuerShape{}) > Int<0>{});

  using MlsShape = Shape<
      Int<CopyOp::kLogicalMN>, Int<CopyOp::kLogicalK>>;
  static_assert(size<0>(CtaTiler{}) % size<0>(MlsShape{}) == Int<0>{},
                "CTA MN must be divisible by the MLS logical MN.");
  static_assert(size<1>(CtaTiler{}) % size<1>(MlsShape{}) == Int<0>{},
                "CTA K must be divisible by the MLS logical K.");

  auto atom = make_gfx938_mls_copy_atom(copy_op, gtensor);
  constexpr auto cta_layout = make_identity_layout(CtaTiler{});
  constexpr auto layout_VR = zipped_divide(cta_layout, MlsShape{});
  constexpr auto layout_v = get<0>(layout_VR);
  // Full CTA transaction grid after removing one MLS value tile.
  constexpr auto layout_r = get<1>(layout_VR);
  using RestShape = remove_cvref_t<decltype(shape(layout_r))>;
  static_assert(rank(RestShape{}) == 2);
  static_assert(size<0>(RestShape{}) % size<0>(IssuerShape{}) == Int<0>{},
                "Issuer MN shape must divide the MLS transaction Rest MN.");
  static_assert(size<1>(RestShape{}) % size<1>(IssuerShape{}) == Int<0>{},
                "Issuer K shape must divide the MLS transaction Rest K.");

  constexpr auto layout_TR = zipped_divide(layout_r, IssuerShape{});
  constexpr auto layout_t = get<0>(layout_TR);
  // Per-issuer iteration grid; partition_S/D reproduce this Rest from the
  // issuer-round tiler below, so it is not part of layout_V.
  constexpr auto layout_R = get<1>(layout_TR);
  constexpr auto issuer_rank_layout = make_layout(IssuerShape{});
  constexpr auto issuer_rank_to_coord =
      right_inverse(issuer_rank_layout).with_shape(size(issuer_rank_layout));
  constexpr auto layout_T = composition(layout_t, issuer_rank_to_coord);
  constexpr auto layout_TV = make_layout(layout_T, layout_v);
  constexpr auto issuer_round_tiler = make_shape(
      size<0>(MlsShape{}) * size<0>(IssuerShape{}),
      size<1>(MlsShape{}) * size<1>(IssuerShape{}));

  static_assert(size(decltype(layout_TV){}) == size(issuer_round_tiler),
                "MLS layout_TV must cover exactly one issuer round.");
  static_assert(size(decltype(layout_TV){}) * size(layout_R) ==
                    size(CtaTiler{}),
                "MLS issuer round and per-issuer Rest must cover the CTA operand.");
  static_assert(size<0>(decltype(layout_TV){}) == size(IssuerShape{}),
                "MLS layout_T must contain exactly one entry per issuer.");
  static_assert(size<1>(decltype(layout_TV){}) == size(MlsShape{}),
                "MLS layout_V must contain exactly one MLS transaction.");
  using LinearLayoutTV = remove_cvref_t<decltype(composition(
      make_layout(issuer_round_tiler), layout_TV))>;
  static_assert(cosize(LinearLayoutTV{}) == size(issuer_round_tiler),
                "MLS issuer-round layout_TV must contain no holes or out-of-range coordinates.");
  using LinearInverse = decltype(left_inverse(LinearLayoutTV{}));
  static_assert(size(LinearInverse{}) == size(LinearLayoutTV{}),
                "MLS issuer-round layout_TV must be injective.");

  return make_tiled_copy_impl(atom, layout_TV, issuer_round_tiler);
}

// Bind a CTA-stage SMEM layout to the derived tiled copy without retaining it
// in the Copy_Atom. The overload keeps all producer-side transaction checks
// beside the tiled-copy construction, while the returned object is identical
// to the four-argument factory result.
template <class CopyOp, class GEngine, class GLayout,
          class CtaTiler, class IssuerShape, class SmemLayoutStage>
HUTE_HOST_DEVICE auto
make_gfx938_mls_tiled_copy(
    CopyOp const& copy_op,
    Tensor<GEngine,GLayout> const& gtensor,
    CtaTiler const& cta_tiler,
    IssuerShape const& issuer_shape,
    SmemLayoutStage const&)
{
  static_assert(is_static<SmemLayoutStage>::value &&
                    rank(SmemLayoutStage{}) == 2,
                "MLS SMEM stage layout must be static rank 2.");

  using MlsShape = Shape<
      Int<CopyOp::kLogicalMN>, Int<CopyOp::kLogicalK>>;
  using SmemDivide = decltype(zipped_divide(
      SmemLayoutStage{}, MlsShape{}));
  using SmemTransaction = remove_cvref_t<decltype(get<0>(SmemDivide{}))>;
  using SmemRest = remove_cvref_t<decltype(get<1>(SmemDivide{}))>;

  static_assert(size(SmemLayoutStage{}) == size(CtaTiler{}),
                "MLS SMEM stage must cover the complete CTA operand.");
  static_assert(size(SmemTransaction{}) == CopyOp::kLdsWriteElements,
                "Each SMEM transaction must equal one matrix_load destination.");
  static_assert(gfx938_mls_destination_layout_compatible<
                    CopyOp, SmemTransaction>(),
                "SMEM transaction does not match matrix_load LDS mapping.");
  static_assert(size(SmemRest{}) == size(CtaTiler{}) / size(MlsShape{}),
                "SMEM transaction Rest must cover the complete CTA operand.");
  static_assert(gfx938_mls_transaction_origins_aligned<
                     SmemRest, sizeof(typename GEngine::value_type),
                     CopyOp::kLdsAlignmentBytes>(),
                "MLS transaction origins are not LDS aligned.");

  return make_gfx938_mls_tiled_copy(
      copy_op, gtensor, cta_tiler, issuer_shape);
}

// Emit the hardware zero form for exactly one matrix_load destination. The
// Collective owns the boundary decision that selects this mechanism.
template <class MlsLoad, class DstTensor>
HUTE_DEVICE void
gfx938_mls_zero_transaction(MlsLoad const& mls_load,
                            DstTensor const& dst)
{
  using MlsLoadType = remove_cvref_t<MlsLoad>;
  using CopyOp = typename MlsLoadType::CopyOp;
  static_assert(size(DstTensor{}) == MlsLoadType::NumValDst,
                "MLS zero requires exactly one destination transaction.");
  auto* dst_ptr = reinterpret_cast<char*>(raw_pointer_cast(dst.data()));

  using MlsShapeType =
      remove_cvref_t<decltype(CopyOp::kMlsShape)>;
  if constexpr (is_same_v<MlsShapeType, MlsB16Shape>) {
    if constexpr (
        CopyOp::kMlsShape == MlsB16Shape::Shape64x16 &&
        CopyOp::kT == 1 &&
        CopyOp::kInterleave == Gfx938MlsInterleave::Interleave2) {
      gfx938_mubuf_oob_zero_lds<CopyOp::kNumBytes / 2>(
          mls_load.get_mls_srsrc(), dst_ptr);
      gfx938_mubuf_oob_zero_lds<CopyOp::kNumBytes / 2>(
          mls_load.get_mls_srsrc(), dst_ptr + CopyOp::kNumBytes);
    }
    else {
      gfx938_mubuf_oob_zero_lds<CopyOp::kNumBytes>(
          mls_load.get_mls_srsrc(), dst_ptr);
    }
  }
  else if constexpr (is_same_v<MlsShapeType, MlsB8Shape>) {
    if constexpr (
        CopyOp::kMlsShape == MlsB8Shape::Shape64x16 &&
        CopyOp::kT == 0 && CopyOp::kIsInterleaved) {
      gfx938_mubuf_oob_zero_lds<512>(
          mls_load.get_mls_srsrc(), dst_ptr);
      gfx938_mubuf_oob_zero_lds<512>(
          mls_load.get_mls_srsrc(), dst_ptr + 1024);
    }
    else if constexpr (
        CopyOp::kMlsShape == MlsB8Shape::Shape128x16 &&
        CopyOp::kT == 0 &&
        CopyOp::kInterleave == Gfx938MlsInterleave::NonInterleave) {
      gfx938_mubuf_oob_zero_lds<1024>(
          mls_load.get_mls_srsrc(), dst_ptr);
      gfx938_mubuf_oob_zero_lds<1024>(
          mls_load.get_mls_srsrc(), dst_ptr + 2048);
    }
    else if constexpr (
        CopyOp::kMlsShape == MlsB8Shape::Shape128x16 &&
        CopyOp::kT == 0) {
      gfx938_mubuf_oob_zero_lds<512>(
          mls_load.get_mls_srsrc(), dst_ptr);
      gfx938_mubuf_oob_zero_lds<512>(
          mls_load.get_mls_srsrc(), dst_ptr + 1024);
      gfx938_mubuf_oob_zero_lds<512>(
          mls_load.get_mls_srsrc(), dst_ptr + 2048);
      gfx938_mubuf_oob_zero_lds<512>(
          mls_load.get_mls_srsrc(), dst_ptr + 3072);
    }
    else if constexpr (
        CopyOp::kMlsShape == MlsB8Shape::Shape128x16 &&
        CopyOp::kT == 1 &&
        CopyOp::kInterleave == Gfx938MlsInterleave::Interleave2) {
      gfx938_mubuf_oob_zero_lds<1024>(
          mls_load.get_mls_srsrc(), dst_ptr);
      gfx938_mubuf_oob_zero_lds<1024>(
          mls_load.get_mls_srsrc(), dst_ptr + 2048);
    }
    else {
      gfx938_mubuf_oob_zero_lds<CopyOp::kNumBytes>(
          mls_load.get_mls_srsrc(), dst_ptr);
    }
  }
}

namespace detail
{

// ds_read_matrix consumes one warp-uniform LDS base through m0.
struct Gfx938DsReadMatrixS2RPartition
{
  template <class TiledCopy, class ThrIdx, class STensor>
  HUTE_HOST_DEVICE static auto
  apply(ThrIdx const& thread_idx, STensor&& stensor)
  {
    using AtomThrID = typename TiledCopy::AtomThrID;
    using AtomNumThr = typename TiledCopy::AtomNumThr;
    using TiledNumThr = typename TiledCopy::TiledNumThr;
    HUTE_STATIC_ASSERT_V(
        size(AtomThrID{}) == Int<64>{},
        "gfx938 ds_read_matrix requires a 64-lane CopyAtom.");
    HUTE_STATIC_ASSERT_V(
        TiledNumThr{} % Int<64>{} == Int<0>{},
        "gfx938 ds_read_matrix TiledCopy thread count must be warp aligned.");

    auto source_layout = TiledCopy::tidfrg_S(stensor.layout());

    // Reshape only the source thread mode as (atom-thread, CTA-local warp).
    // The atom-thread coordinate is then fixed at zero, so the generated
    // address expression contains no per-lane source offset.
    auto warp_thread_layout = get<0>(source_layout).with_shape(
        make_shape(AtomNumThr{}, TiledNumThr{} / AtomNumThr{}));
    auto warp_source_layout = make_layout(
        replace<0>(shape(source_layout), shape(warp_thread_layout)),
        replace<0>(stride(source_layout), stride(warp_thread_layout)));
    auto warp_tensor = make_tensor(
        static_cast<STensor&&>(stensor).data(), warp_source_layout);

    // thread_idx-derived warp_idx is uniform within a warp. Move only that
    // rank to an SGPR after the atom-thread coordinate has been eliminated;
    // all K-block/stage anchors can then reuse scalar LDS address arithmetic.
    uint32_t const warp_idx = uint32_t(thread_idx) / uint32_t(AtomNumThr{});
#if defined(HUTE_ARCH_DS_READ_MATRIX_GFX938_ENABLED)
    uint32_t const uniform_warp_idx = __builtin_amdgcn_readfirstlane(warp_idx);
#else
    uint32_t const uniform_warp_idx = warp_idx;
#endif
    auto warp_partition = warp_tensor(
        make_coord(Int<0>{}, uniform_warp_idx),
        _,
        repeat<rank_v<STensor>>(_));

    // Fixing the atom-thread coordinate at zero removes the per-lane address
    // term. Compact only the elements inside one 128-bit source anchor. The
    // remaining nested value modes enumerate distinct ds_read_matrix calls,
    // so their tidfrg_S anchor strides must be preserved.
    auto warp_shape = shape(warp_partition.layout());
    auto warp_stride = stride(warp_partition.layout());
    auto value_stride = get<0>(warp_stride);
    auto anchor_sequence_stride = replace<0>(value_stride, _1{});
    auto source_stride = replace<0>(warp_stride, anchor_sequence_stride);
    return make_tensor(
        warp_partition.data(), make_layout(warp_shape, source_stride));
  }
};

} // namespace detail

////////////////////////////////////////////////////////////////////////////////////////////////////
// The gfx938 FORMAT operations have the same abstract thread/value mappings as
// the corresponding gfx928 ds_read_m operations. Only Copy_Traits layout
// metadata is reused; CopyOp types and instruction semantics remain separate.
////////////////////////////////////////////////////////////////////////////////////////////////////

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16>
    : Copy_Traits<GFX928_DS_READ_DS_M32x16_B16>
{
  using PartitionSPolicy =
      detail::Gfx938DsReadMatrixS2RPartition;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_FORMAT_M32x16_B16_ALT>
{
  using PartitionSPolicy =
      detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_4, _16>, _128>,
                           Stride<Stride<_128, _512>, _1>>;
  using DstLayout = Layout<Shape<Shape<_16, _4>, Shape<_16, _4, _2>>,
                           Stride<Stride<_32, _2048>,
                                  Stride<_1, _512, _16>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_TRANS_FORMAT_16x32_B16_ALT2>
{
  using PartitionSPolicy =
      detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_4, _16>, _128>,
                           Stride<Stride<_128, _512>, _1>>;
  using DstLayout = Layout<Shape<Shape<_16, _4>, Shape<_16, _4, _2>>,
                           Stride<Stride<_32, _2048>,
                                  Stride<_1, _512, _16>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x16_B16>
{
  using PartitionSPolicy =
      detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_4, _16>, _128>,
                           Stride<Stride<_128, _512>, _1>>;
  using DstLayout = Layout<Shape<Shape<_16, _4>, Shape<_16, _4, _2>>,
                           Stride<Stride<_16, _1024>,
                                  Stride<_1, _256, _4096>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8>
{
  using PartitionSPolicy = detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_2, _32>, _128>,
                           Stride<Stride<_128, _256>, _1>>;
  using DstLayout = Layout<
      Shape<Shape<_16, _4>, Shape<_8, _8, _2>>,
      Stride<Stride<_8, _2048>, Stride<_1, _256, _128>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_FORMAT_M32x32_B8_ALT2>
{
  using PartitionSPolicy = detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_2, _32>, _128>,
                           Stride<Stride<_128, _256>, _1>>;
  using DstLayout = Layout<
      Shape<Shape<_16, _4>, Shape<_8, _8, _2>>,
      Stride<Stride<_16, _2048>, Stride<_1, _256, _8>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_FORMAT_M64x16_B8_ALT4>
{
  using PartitionSPolicy = detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_2, _32>, _128>,
                           Stride<Stride<_128, _256>, _1>>;
  using DstLayout = Layout<
      Shape<Shape<_16, _4>, Shape<_8, _4, _4>>,
      Stride<Stride<_32, _2048>, Stride<_1, _512, _8>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_TRANS_FORMAT_64x16_B8>
{
  using PartitionSPolicy = detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_2, _32>, _128>,
                           Stride<Stride<_128, _256>, _1>>;
  using DstLayout = Layout<
      Shape<Shape<_16, _4>, Shape<_8, _8, _2>>,
      Stride<Stride<_8, _1024>, Stride<_1, _128, _4096>>>;
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<GFX938_DS_READ_MATRIX_TRANS_FORMAT_32x32_B8_ALT2>
{
  using PartitionSPolicy = detail::Gfx938DsReadMatrixS2RPartition;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<Shape<_2, _32>, _128>,
                           Stride<Stride<_128, _256>, _1>>;
  using DstLayout = Layout<
      Shape<Shape<_16, _4>, Shape<_8, _8, _2>>,
      Stride<Stride<_16, _2048>, Stride<_1, _256, _8>>>;
  using RefLayout = DstLayout;
};

} // namespace hute
