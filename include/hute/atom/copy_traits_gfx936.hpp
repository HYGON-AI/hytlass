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

#include <hute/arch/copy_gfx936.hpp>
#include <hute/arch/synchronization.hpp>
#include <hute/arch/util.hpp>
#include <hute/atom/copy_traits_gfx928.hpp>

#include <hute/layout.hpp>
#include <hute/swizzle_layout.hpp>
#include <hute/algorithm/tuple_algorithms.hpp>
#include <hute/container/array.hpp>

namespace hute {


// copy_unpack binds an srsrc for GMEM sources. MUBUF views supply one.
template <class TS, class TD>
struct Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>> {
  using CopyOp = GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>;
  using SourceBits = Int<CopyOp::kSourceBytes * 8>;
  using DestinationBits = Int<CopyOp::kDestinationBytes * 8>;
  using ThrID = Layout<_64>;
  // A narrow transaction owns a complete DWORD slot. Only its low source
  // bits are read; the remaining destination bits are hardware zero fill.
  using SrcLayout = Layout<Shape<_64,SourceBits>,Stride<DestinationBits,_1>>;
  using DstLayout = Layout<Shape<_64,DestinationBits>,Stride<DestinationBits,_1>>;
  using RefLayout = DstLayout;
  bool predicate_ = true;
  HUTE_HOST_DEVICE constexpr Copy_Traits() = default;
  HUTE_HOST_DEVICE constexpr explicit Copy_Traits(bool predicate) : predicate_(predicate) {}
  HUTE_HOST_DEVICE constexpr Copy_Traits with(bool predicate) const { return Copy_Traits{predicate_ && predicate}; }
  HUTE_HOST_DEVICE constexpr Copy_Traits with(MubufTransactionMask<1> mask) const {
    return with(mask.test(_0{}));
  }
};

template <class TS, class TD, class SEngine, class SLayout, class DEngine, class DLayout,
          enable_if_t<!is_mubuf<SEngine>::value, int> = 0>
HUTE_DEVICE void copy_unpack(Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>> const& traits,
    Tensor<SEngine,SLayout> const& src, Tensor<DEngine,DLayout>& dst) {
  static_assert(is_gmem<SEngine>::value, "Direct-to-LDS source must be GMEM.");
  static_assert(is_smem<DEngine>::value, "Direct-to-LDS destination must be SMEM.");
  using Op = GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>;
  using SourceValue = typename Tensor<SEngine,SLayout>::value_type;
  using DestinationValue = typename Tensor<DEngine,DLayout>::value_type;
  HUTE_STATIC_ASSERT_V(size(src) * Int<sizeof_bits<SourceValue>::value>{} == Int<Op::kSourceBytes * 8>{},
      "Direct-to-LDS source size must match its source width.");
  HUTE_STATIC_ASSERT_V(size(dst) * Int<sizeof_bits<DestinationValue>::value>{} == Int<Op::kDestinationBytes * 8>{},
      "Direct-to-LDS destination size must match its raw result width.");
  static_assert(is_constant<1, decltype(size(SLayout{}))>::value ||
      is_constant<1, decltype(stride<0>(coalesce(SLayout{})))>::value,
      "Direct-to-LDS source transaction must be contiguous.");
  static_assert(is_constant<1, decltype(size(DLayout{}))>::value ||
      is_constant<1, decltype(stride<0>(coalesce(DLayout{})))>::value,
      "Direct-to-LDS destination transaction must be contiguous.");
  uint64_t const address = reinterpret_cast<uintptr_t>(
      raw_pointer_cast(src.data() + src.layout()(_0{})));
  uint64_t const base = read_first_active_lane(address);
  auto const resource = make_mubuf_srsrc(
      reinterpret_cast<void const*>(base), Op::kUnboundExtentBytes);
  uint32_t const lane_offset = uint32_t(threadIdx.x % 64) * Op::kLdsLaneStrideBytes;
  auto normalized = recast_ptr<uint8_t>(dst.data() + dst.layout()(_0{})) + (-int32_t(lane_offset));
  uint32_t const anchor = __builtin_amdgcn_readfirstlane(
      uint32_t(reinterpret_cast<uintptr_t>(raw_pointer_cast(normalized))));
  Op::copy(resource, traits.predicate_ ? uint32_t(address - base) : Op::kOobVOffsetBytes, 0, anchor);
}
template <class TS, class TD, class SEngine, class SLayout, class DEngine, class DLayout>
HUTE_DEVICE void copy_unpack(Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>> const& traits,
    Tensor<SEngine,SLayout> const& src, Tensor<DEngine,DLayout>&& dst) { copy_unpack(traits,src,dst); }

template <class TS, class TD>
struct Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>,MubufBoundSource> {
  using CopyOp = GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>;
  using SourceBits = Int<CopyOp::kSourceBytes * 8>;
  using DestinationBits = Int<CopyOp::kDestinationBytes * 8>;
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<_64,SourceBits>,Stride<DestinationBits,_1>>;
  using DstLayout = Layout<Shape<_64,DestinationBits>,Stride<DestinationBits,_1>>;
  using RefLayout = DstLayout;
  HUTE_HOST_DEVICE constexpr auto with(MubufTransactionMask<1> const& mask) const {
    return Copy_Traits<CopyOp,MubufBoundSource,MubufTransactionMask<1>>{mask};
  }
};
template <class TS, class TD>
struct Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>,MubufBoundSource,MubufTransactionMask<1>>
    : Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>,MubufBoundSource> {
  MubufTransactionMask<1> mask_{};
  HUTE_HOST_DEVICE constexpr explicit Copy_Traits(MubufTransactionMask<1> const& mask) : mask_(mask) {}
};

namespace detail {
template <class Op, class Iterator>
HUTE_DEVICE uint32_t mubuf_lds_warp_anchor(Iterator const& byte_destination) {
  uint32_t const lane_offset = uint32_t(threadIdx.x % 64) * Op::kLdsLaneStrideBytes;
  // Normalize the actual physical lane before converting the LDS pointer.
  // This remains correct when lane zero is inactive.
  auto normalized = recast_ptr<uint8_t>(byte_destination) + (-int32_t(lane_offset));
  uint32_t candidate = uint32_t(reinterpret_cast<uintptr_t>(raw_pointer_cast(normalized)));
  uint32_t anchor = __builtin_amdgcn_readfirstlane(candidate);
  return anchor;
}

} // namespace detail

template <class TS, class TD, class... Args, class SEngine, class SLayout, class DEngine, class DLayout>
HUTE_DEVICE void copy_unpack(Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>,MubufBoundSource,Args...> const& traits,
    Tensor<SEngine,SLayout> const& src,Tensor<DEngine,DLayout>& dst) {
  using Op = GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>;
  static_assert(is_mubuf<SEngine>::value && is_smem<DEngine>::value, "Canonical LDS copy requires bound MUBUF and SMEM.");
  static_assert(rank(SLayout{}) == 1 && rank(DLayout{}) == 1, "LDS Atom tensors must have rank 1.");
  // A single wide element can have stride zero. Its pointer carries the byte
  // address without requiring a byte downcast of that one-element layout.
  using SourceValue = typename Tensor<SEngine,SLayout>::value_type;
  using DestinationValue = typename Tensor<DEngine,DLayout>::value_type;
  HUTE_STATIC_ASSERT_V(size(src) * Int<sizeof_bits<SourceValue>::value>{} == Int<Op::kSourceBytes * 8>{},
      "Direct-to-LDS source size must match its source width.");
  HUTE_STATIC_ASSERT_V(size(dst) * Int<sizeof_bits<DestinationValue>::value>{} == Int<Op::kDestinationBytes * 8>{},
      "Direct-to-LDS destination size must match its raw result width.");
  static_assert(is_constant<1, decltype(size(SLayout{}))>::value ||
      is_constant<1, decltype(stride<0>(coalesce(SLayout{})))>::value,
      "Direct-to-LDS source transaction must be contiguous.");
  static_assert(is_constant<1, decltype(size(DLayout{}))>::value ||
      is_constant<1, decltype(stride<0>(coalesce(DLayout{})))>::value,
      "Direct-to-LDS destination transaction must be contiguous.");
  auto const p = src.data() + src.layout()(_0{});
  uint32_t v = p.vector_offset_bytes();
  if constexpr (sizeof...(Args) == 1) {
    v = traits.mask_.template vector_offset<Op>(_0{}, v);
  }
  uint32_t anchor = detail::mubuf_lds_warp_anchor<Op>(dst.data() + dst.layout()(_0{}));
  Op::copy(p.srsrc(),v,p.uniform_offset_bytes(),anchor);
}
template <class TS, class TD, class... Args, class SEngine, class SLayout, class DEngine, class DLayout>
HUTE_DEVICE void copy_unpack(Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS,TD>,MubufBoundSource,Args...> const& traits,
    Tensor<SEngine,SLayout> const& src,Tensor<DEngine,DLayout>&& dst) { copy_unpack(traits,src,dst); }

// A source view may supply a bounded srsrc to the direct-to-LDS atom.
template <class TS, class TD, class SE, class SL, class DE, class DL,
          enable_if_t<is_mubuf<SE>::value, int> = 0>
HUTE_DEVICE void copy_unpack(
    Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS, TD>> const& traits,
    Tensor<SE, SL> const& src, Tensor<DE, DL>& dst) {
  using Bound = Copy_Traits<GFX936_GLOBAL_DIRECT_TO_LDS<TS, TD>, MubufBoundSource>;
  copy_unpack(Bound{}.with(MubufTransactionMask<1>{uint32_t(traits.predicate_)}), src, dst);
}

// LaneLayout names logical participants, not a second physical lane
// transform. The caller applies AtomThrID once before partitioning.
template <int Bytes, int Count, class LaneLayout>
struct Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>, LaneLayout> {
  using CopyOp = GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>;
  using ThrID = LaneLayout;
  static constexpr bool kMaskWholeSequence = false;
  using RefLayout = Layout<Shape<_64, Shape<Int<Bytes * 8>, Int<Count>>>,
      Stride<Int<Bytes * 8>, Stride<_1, Int<64 * Bytes * 8>>>>;
  using SrcLayout = RefLayout;
  using DstLayout = RefLayout;
  template <int MaskCount>
  HUTE_HOST_DEVICE constexpr auto with(MubufTransactionMask<MaskCount> mask) const {
    return Copy_Traits<CopyOp, LaneLayout, MubufTransactionMask<MaskCount>>{mask};
  }
};
template <int Bytes, int Count>
struct Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>>
    : Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>, Layout<_64>> {};
template <int Bytes, int Count, class LaneLayout, int MaskCount>
struct Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>, LaneLayout,
                   MubufTransactionMask<MaskCount>>
    : Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>, LaneLayout> {
  static_assert(MaskCount == 1 || MaskCount == Count,
                "Use one mask bit for the sequence or one per transaction.");
  static constexpr bool kMaskWholeSequence = MaskCount == 1 && Count > 1;
  MubufTransactionMask<MaskCount> mask_;
  HUTE_HOST_DEVICE constexpr explicit Copy_Traits(
      MubufTransactionMask<MaskCount> mask) : mask_(mask) {}
};

template <int Bytes, int Count, class... Args, class SE, class SL, class DE, class DL>
HUTE_DEVICE void copy_unpack(Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>, Args...> const& traits,
    Tensor<SE, SL> const& src, Tensor<DE, DL>& dst) {
  using Op = GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>;
  static_assert(is_mubuf<SE>::value && is_smem<DE>::value);
  static_assert(rank(SL{}) == 1 && rank(DL{}) == 1);
  auto bytes = recast<uint8_t>(src);
  auto destinations = recast<uint8_t>(dst);
  HUTE_STATIC_ASSERT_V(size(bytes) == Int<Bytes * Count>{});
  HUTE_STATIC_ASSERT_V(size(destinations) == Int<Bytes * Count>{});
  uint32_t anchor = detail::mubuf_lds_warp_anchor<Op>(destinations.data() + destinations.layout()(_0{}));
  if constexpr (sizeof...(Args) < 2 || Copy_Traits<Op, Args...>::kMaskWholeSequence) {
    auto first = detail::mubuf_source_at(bytes, _0{});
    uint32_t step = 0;
    if constexpr (Count > 1) {
      auto next = detail::mubuf_source_at(bytes, Int<Bytes>{});
      step = next.vector_offset_bytes() - first.vector_offset_bytes();
    }
    uint32_t vector = first.vector_offset_bytes();
    if constexpr (sizeof...(Args) == 2) {
      vector = traits.mask_.template vector_offset<Op>(_0{}, vector);
    }
    Op::copy(first.srsrc(), vector, first.uniform_offset_bytes(), step, anchor);
  } else {
    for_each(make_seq<Count>{}, [&](auto i) {
      auto p = detail::mubuf_source_at(bytes, i * Int<Bytes>{});
      Op::ScalarOp::copy(p.srsrc(),
          traits.mask_.template vector_offset<Op>(i, p.vector_offset_bytes()),
          p.uniform_offset_bytes(), anchor + uint32_t(i) * Op::kLdsTransactionStrideBytes);
    });
  }
}
template <int Bytes, int Count, class... Args, class SE, class SL, class DE, class DL>
HUTE_DEVICE void copy_unpack(Copy_Traits<GFX936_MUBUF_TO_LDS_SEQUENCE<Bytes, Count>, Args...> const& traits,
    Tensor<SE, SL> const& src, Tensor<DE, DL>&& dst) { copy_unpack(traits, src, dst); }

} // namespace hute
