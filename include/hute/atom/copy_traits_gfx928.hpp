/***************************************************************************************************
 * Copyright (c) 2023 - 2025 Hygon Information Technology Co., Ltd. All rights reserved.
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

#include <hute/arch/copy_gfx928.hpp>
#include <hute/arch/synchronization.hpp>
#include <hute/arch/util.hpp>
#include <hute/layout.hpp>
#include <hute/pointer.hpp>
#include <hute/algorithm/tuple_algorithms.hpp>
#include <hute/container/array.hpp>

namespace hute {

// Available before the Tensor -> Copy_Atom -> architecture Traits cycle.
template <class CopyOperation, class... CopyOpArgs> struct Copy_Traits;

template <class Policy>
struct Copy_Traits<WARP64_SHUFFLE_B32<Policy>> {
  using ThrID = Layout<_64>;
  using SrcLayout = Layout<Shape<_64, _32>, Stride<_32, _1>>;
  using DstLayout = decltype(make_layout(
      composition(Layout<_64, _32>{}, typename Policy::LaneLayout{}),
      Layout<_32>{}));
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<GFX928_DS_READ_DS_M32x16_B16>
{
  // Logical thread id to thread idx (warp)

  using ThrID = Layout<_64>;

  // Map from (src-thr,src-val) to bit
  using SrcLayout = Layout<Shape< Shape<_4,_16>,_128>,
                           Stride< Stride<_128,_512>,_1>>;
  // Map from (dst-thr,dst-val) to bit
  using DstLayout =  Layout<Shape <Shape <_16, _4>,Shape<_16,_4,_2>>,
                              Stride<Stride<_16,_2048>,Stride<_1,_512,_256>>>;
                        

  // Reference map from (thr,val) to bit
  using RefLayout = DstLayout;

  // bool using_lds_offset = true;
};


template <int Count>
struct MubufTransactionMask {
  static_assert(Count > 0 && Count <= 32, "MUBUF masks hold 1..32 bits.");
  static constexpr uint32_t kAllBits = Count == 32 ? ~uint32_t{0}
      : uint32_t((uint64_t{1} << Count) - 1);
  uint32_t bits_ = kAllBits;
  HUTE_HOST_DEVICE constexpr MubufTransactionMask() = default;
  HUTE_HOST_DEVICE constexpr explicit MubufTransactionMask(uint32_t bits) : bits_(bits & kAllBits) {}
  template <int Index> HUTE_HOST_DEVICE constexpr bool test(Int<Index>) const {
    static_assert(Index >= 0 && Index < Count, "MUBUF mask bit is outside its domain.");
    return ((bits_ >> Index) & 1u) != 0;
  }
  // Sequences and direct-to-LDS rely on native zero fill for active lanes.
  template <class Op, int Index>
  HUTE_DEVICE constexpr uint32_t vector_offset(Int<Index> i, uint32_t offset) const {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(detail::mubuf_has_native_oob_zero || dependent_false<Op>,
                  "Native MUBUF zero masks require gfx936 or gfx938.");
#endif
    return test(i) ? offset : Op::kOobVOffsetBytes;
  }
  HUTE_HOST_DEVICE constexpr uint32_t bits() const { return bits_; }
};

struct MubufBoundSource {};

namespace detail {
// Return the partition's byte iterator, preserving its bound srsrc and S.
template <class ByteTensor, class Index>
HUTE_HOST_DEVICE constexpr auto mubuf_source_at(ByteTensor const& bytes,
                                                Index index) {
  static_assert(is_mubuf<typename ByteTensor::engine_type>::value);
  return bytes.data() + bytes.layout()(index);
}

}  // namespace detail

} // namespace hute

#include <hute/atom/copy_traits.hpp>

namespace hute {

template <>
struct Copy_Traits<GFX928_DS_READ_DS_M32x8_B32>
{
  // Logical thread id to thread idx (warp)
  using ThrID = Layout<_64>;

  // Map from (src-thr,src-val) to bit
  using SrcLayout = Layout<Shape<_64, _128>,
                           Stride<_128, _1>>;

  // Map from (dst-thr,dst-val) to bit
  using DstLayout = Layout<Shape<Shape<_16,_4>,Shape<_32,_2,_2>>,
                            Stride<Stride<_32,_2048>,Stride<_1,_1024,_512>>>;
                        

  // Reference map from (thr,val) to bit
  using RefLayout = DstLayout;

  // bool using_lds_offset = true;
};
/*****************************************************************************************/
/*****************************************************************************************/

template <>
struct Copy_Traits<GFX928_DS_READ_DS_M32x16_B16_ALT>
{
  using ThrID = Layout<_64>;

  // // Map from (src-thr,src-val) to bit
  using SrcLayout = Layout<Shape< Shape<_4,_16>,_128>,
                           Stride< Stride<_128,_512>,_1>>;
  // // Map from (dst-thr,dst-val) to bit
  using DstLayout = Layout<Shape<Shape <_16,_4>,Shape<_16,_2,_4>>,
                          Stride<Stride<_32,_2048>,Stride<_1,_16,_512>>>;
  // // Reference map from (thr,val) to bit
  using RefLayout = DstLayout;

  // bool using_lds_offset = true;
};

template <>
struct Copy_Traits<GFX928_DS_READ_DS_M32x32_B8>
{
  // Logical thread id to thread idx (warp)

  using ThrID = Layout<_64>;

  // Map from (src-thr,src-val) to bit
  using SrcLayout = Layout<Shape<Shape<_2, _32>, _128>,
                           Stride<Stride<_128, _256>, _1>>;
  // Map from (dst-thr,dst-val) to bit
  using DstLayout = Layout<Shape<Shape<_16, _4>, Shape<_8, _8, _2>>,
                           Stride<Stride<_8, _2048>, Stride<_1, _256, _128>>>;

  // Reference map from (thr,val) to bit
  using RefLayout = DstLayout;
};
/*****************************************************************************************/
/*****************************************************************************************/


template <class TS, class TD>
struct Copy_Traits<BUFFER_LOAD<TS, TD>> {
  using CopyOp = BUFFER_LOAD<TS, TD>;
  using Register = typename CopyOp::Register;
  using ThrID = Layout<_1>;
  using SourceBits = Int<CopyOp::kSourceBytes * 8>;
  using DestinationBits = Int<CopyOp::kDestinationBytes * 8>;
  // Reference slots describe the destination storage. With the raw dword
  // ABI, a byte/halfword source occupies only the low bits of its slot and
  // the instruction supplies the remaining zeros. A narrow destination
  // (TD = TS) has exactly the source bits.
  using SrcLayout = Layout<Shape<_1, SourceBits>, Stride<DestinationBits, _1>>;
  using DstLayout = Layout<Shape<_1, DestinationBits>, Stride<DestinationBits, _1>>;
  using RefLayout = DstLayout;
  HUTE_HOST_DEVICE constexpr auto with(MubufTransactionMask<1> const& mask) const {
    return Copy_Traits<CopyOp, MubufTransactionMask<1>>{mask};
  }
};

template <class TS, class TD>
struct Copy_Traits<BUFFER_LOAD<TS, TD>, MubufTransactionMask<1>>
    : Copy_Traits<BUFFER_LOAD<TS, TD>> {
  MubufTransactionMask<1> mask_{};
  HUTE_HOST_DEVICE constexpr explicit Copy_Traits(MubufTransactionMask<1> const& mask) : mask_(mask) {}
};

namespace detail {

template <class Op, int MaskBits, class SEngine, class SLayout, class DEngine, class DLayout>
HUTE_DEVICE void copy_mubuf_scalar(uint32_t bits, Tensor<SEngine,SLayout> const& src, Tensor<DEngine,DLayout>& dst) {
  using DestinationStorage = typename Op::DestinationStorageType;
  static_assert(is_rmem<DEngine>::value, "Buffer-load destination must be registers.");
  static_assert(rank(SLayout{}) == 1 && rank(DLayout{}) == 1, "Buffer-load Atom tensors must have rank 1.");
  using SourceValue = typename Tensor<SEngine,SLayout>::value_type;
  using DestinationValue = typename Tensor<DEngine,DLayout>::value_type;
  HUTE_STATIC_ASSERT_V(size(src) * Int<sizeof_bits<SourceValue>::value>{} == Int<Op::kSourceBytes * 8>{},
      "Buffer-load source size must match its source width.");
  HUTE_STATIC_ASSERT_V(size(dst) * Int<sizeof_bits<DestinationValue>::value>{} == Int<Op::kDestinationBytes * 8>{},
      "Buffer-load destination size must match its raw result width.");
  static_assert(is_constant<1, decltype(size(SLayout{}))>::value ||
      is_constant<1, decltype(stride<0>(coalesce(SLayout{})))>::value,
      "Buffer-load source transaction must be contiguous.");
  static_assert(is_constant<1, decltype(size(DLayout{}))>::value ||
      is_constant<1, decltype(stride<0>(coalesce(DLayout{})))>::value,
      "Buffer-load destination transaction must be contiguous.");
  auto packed_dst = recast<DestinationStorage>(dst);
  HUTE_STATIC_ASSERT_V(size(packed_dst) == _1{}, "Buffer-load destination is one contiguous transaction.");
  // The Atom path issues compiler-visible loads: the compiler waits before
  // the destination is consumed, including the narrowing in the Arch op.
  if constexpr (is_mubuf<SEngine>::value) {
    auto const p = src.data() + src.layout()(_0{});
    bool const active = MaskBits == 0 || (bits & 1u) != 0;
    uint32_t const v = active ? p.vector_offset_bytes() : Op::kOobVOffsetBytes;
    Op::copy(p.srsrc(), v, p.uniform_offset_bytes(), packed_dst(_0{}));
    if constexpr (!detail::mubuf_has_native_oob_zero) {
      if (!active) packed_dst(_0{}) = DestinationStorage{};
    }
  } else {
    static_assert(MaskBits == 0 && is_gmem<SEngine>::value,
                  "Typed MUBUF masks require an explicitly bound source.");
    // Derive the resource base and V from the source address.
    // Preserve the source element type when obtaining that address.
    uint64_t const address = reinterpret_cast<uintptr_t>(
        raw_pointer_cast(src.data() + src.layout()(_0{})));
    uint64_t const base = read_first_active_lane(address);
    auto const r = make_mubuf_srsrc(
        reinterpret_cast<void const*>(base), MubufSrsrc::kMaxExtentBytes);
    Op::copy(r, uint32_t(address - base), 0, packed_dst(_0{}));
  }
}

} // namespace detail

template <class TS, class TD, class... Args, class SEngine, class SLayout, class DEngine, class DLayout>
HUTE_DEVICE void copy_unpack(Copy_Traits<BUFFER_LOAD<TS, TD>,Args...> const& traits,
    Tensor<SEngine,SLayout> const& src, Tensor<DEngine,DLayout>& dst) {
  using Op = BUFFER_LOAD<TS, TD>;
  if constexpr (sizeof...(Args) == 0) detail::copy_mubuf_scalar<Op,0>(0,src,dst);
  else detail::copy_mubuf_scalar<Op,1>(traits.mask_.bits(),src,dst);
}
template <class TS, class TD, class... Args, class SEngine, class SLayout, class DEngine, class DLayout>
HUTE_DEVICE void copy_unpack(Copy_Traits<BUFFER_LOAD<TS, TD>,Args...> const& traits,
    Tensor<SEngine,SLayout> const& src, Tensor<DEngine,DLayout>&& dst) { copy_unpack(traits,src,dst); }

template <class Engine, class Layout, class Coord>
HUTE_HOST_DEVICE constexpr auto uniform_slice_mubuf(Tensor<Engine,Layout> const& src, Coord const& coord) {
  static_assert(is_mubuf<Engine>::value, "Uniform slicing requires a bound MUBUF iterator.");
  auto sliced = slice_and_offset(coord,src.layout());
  return make_tensor(src.data().add_uniform_elements(get<1>(sliced)),get<0>(sliced));
}

template <int Bytes, class Pattern>
struct Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>> {
  using CopyOp = MUBUF_LOAD_SEQUENCE<Bytes, Pattern>;
  using ThrID = Layout<_64>;
  using RefLayout = Layout<Shape<_64, Shape<Int<Bytes * 8>, Int<Pattern::Count>>>,
      Stride<Int<Bytes * 8>, Stride<_1, Int<64 * Bytes * 8>>>>;
  using SrcLayout = RefLayout;
  using DstLayout = RefLayout;
  static constexpr bool kMaskByBase = false;

  // Bind a uniform byte step when the grouped source offsets belong to soffset.
  template <int Step>
  HUTE_HOST_DEVICE constexpr auto with(Int<Step>) const {
    return Copy_Traits<CopyOp, Int<Step>>{};
  }
  template <int MaskCount>
  HUTE_HOST_DEVICE constexpr auto with(MubufTransactionMask<MaskCount> mask) const {
    return Copy_Traits<CopyOp, MubufTransactionMask<MaskCount>>{mask};
  }
};
template <int Bytes, class Pattern, int Step>
struct Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>, Int<Step>>
    : Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>> {
  static_assert(Step >= 0, "The scalar byte step must be nonnegative.");
  static constexpr uint32_t kSoffsetStep = Step;
  using Op = MUBUF_LOAD_SEQUENCE<Bytes, Pattern>;
  using Copy_Traits<Op>::with;

  template <int MaskCount>
  HUTE_HOST_DEVICE constexpr auto with(MubufTransactionMask<MaskCount> mask) const {
    return Copy_Traits<Op, MubufTransactionMask<MaskCount>, Int<Step>>{mask};
  }
};

template <int Bytes, class Pattern, int MaskCount, class... Step>
struct Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>,
                   MubufTransactionMask<MaskCount>, Step...>
    : Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>, Step...> {
  using Op = MUBUF_LOAD_SEQUENCE<Bytes, Pattern>;
  using Copy_Traits<Op, Step...>::with;
  static_assert(MaskCount == Pattern::Count || MaskCount == Pattern::BaseCount,
                "Use one mask bit per transaction or per vector base.");
  static constexpr bool kMaskByBase = MaskCount != Pattern::Count;
  MubufTransactionMask<MaskCount> mask_;
  HUTE_HOST_DEVICE constexpr explicit Copy_Traits(
      MubufTransactionMask<MaskCount> mask) : mask_(mask) {}

  template <int NewStep>
  HUTE_HOST_DEVICE constexpr auto with(Int<NewStep>) const {
    return Copy_Traits<Op, MubufTransactionMask<MaskCount>, Int<NewStep>>{mask_};
  }
};

template <int Bytes, class Pattern, class... Args, class SE, class SL, class DE, class DL>
HUTE_DEVICE void copy_unpack(Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>, Args...> const& traits,
    Tensor<SE, SL> const& src, Tensor<DE, DL>& dst) {
  using Op = MUBUF_LOAD_SEQUENCE<Bytes, Pattern>;
  static_assert(is_mubuf<SE>::value && is_rmem<DE>::value);
  static_assert(rank(SL{}) == 1 && rank(DL{}) == 1);
  auto bytes = recast<uint8_t>(src);
  auto packed = recast<typename Op::Register>(dst);
  HUTE_STATIC_ASSERT_V(size(bytes) == Int<Bytes * Pattern::Count>{});
  HUTE_STATIC_ASSERT_V(size(packed) == Int<Pattern::Count>{});
  using Traits = Copy_Traits<Op, Args...>;
  constexpr bool has_scalar_step = (is_integral<Args>::value || ...);
  if constexpr (sizeof...(Args) == 0 || has_scalar_step || Traits::kMaskByBase) {
    auto first = detail::mubuf_source_at(bytes, _0{});
    auto bases = transform(make_seq<Pattern::BaseCount>{}, [&](auto base) {
      constexpr int i = hute::find(typename Pattern::BaseIndices{}, base);
      auto p = detail::mubuf_source_at(bytes, Int<i * Bytes>{});
      uint32_t v = p.vector_offset_bytes();
      if constexpr (!has_scalar_step) {
        v -= uint32_t(get<i>(typename Pattern::ByteOffsets{}));
      }
      if constexpr (Traits::kMaskByBase) {
        v = traits.mask_.template vector_offset<Op>(base, v);
      }
      return v;
    });
    if constexpr (has_scalar_step) {
      auto vector = [&](auto i, auto base) {
        uint32_t const v = get<decltype(base)::value>(bases);
        if constexpr (sizeof...(Args) == 2 && !Traits::kMaskByBase) {
          return traits.mask_.template vector_offset<Op>(i, v);
        }
        return v;
      };
      Op::copy_with_scalar_step(first.srsrc(), first.uniform_offset_bytes(),
                                Traits::kSoffsetStep, vector, packed);
    } else {
      Op::copy(first.srsrc(), first.uniform_offset_bytes(), bases, packed);
    }
  } else {
    static_assert(sizeof...(Args) == 1);
    using Pointer = remove_cvref_t<decltype(bytes.data())>;
    constexpr bool linear = is_same<Pointer, mubuf_ptr<uint8_t const>>::value ||
                            is_same<Pointer, mubuf_ptr<uint8_t>>::value;
    using Load = typename Op::ScalarOp;
    auto const transactions = make_seq<Pattern::Count>{};
    if constexpr (linear) {
      auto const base = bytes.data();
      auto const& resource = base.srsrc();
      uint32_t const scalar = base.uniform_offset_bytes();
      uint32_t const vector = base.vector_offset_bytes();
      auto displacements = transform(transactions, [&](auto i) {
        return bytes.layout()(i * Int<Bytes>{});
      });
      using Offsets = decltype(displacements);
      if constexpr (is_static_v<Offsets>) {
        if constexpr (hute::min(Offsets{}) >= 0 &&
                      uint64_t(hute::max(Offsets{})) <= MubufSrsrc::kMaxExtentBytes - Bytes) {
          auto masked = [&](auto i) { return traits.mask_.template vector_offset<Op>(i, vector); };
          Op::copy_uniform_source_offsets(resource, vector, scalar, displacements, masked, packed);
          return;
        }
      }
      for_each(transactions, [&](auto i) {
        auto delta = get<decltype(i)::value>(displacements);
        using Offset = decltype(delta);
        constexpr bool uniform = is_static_v<Offset> && uint64_t(Offset{}) <= MubufSrsrc::kMaxExtentBytes;
        uint32_t v = vector;
        if constexpr (!uniform) {
          // A runtime layout may differ between lanes. Map an unrepresentable
          // transaction origin to OOB before narrowing the vector operand.
          uint64_t const u = uint64_t(delta);
          bool const fits = delta < 0 ? uint64_t{0} - u <= v : u <= MubufSrsrc::kMaxExtentBytes - v;
          v = fits ? v + uint32_t(delta) : Op::kOobVOffsetBytes;
        }
        constexpr uint32_t offset = uniform ? uint32_t(Offset{}) : 0;
        Op::template copy_source_offset<offset>(
            resource, traits.mask_.template vector_offset<Op>(i, v), scalar, packed(i));
      });
    } else {
      // A wrapped iterator supplies its own physical address mapping.
      for_each(transactions, [&](auto i) {
        auto p = detail::mubuf_source_at(bytes, i * Int<Bytes>{});
        Load::copy(
            p.srsrc(), traits.mask_.template vector_offset<Op>(i, p.vector_offset_bytes()),
            p.uniform_offset_bytes(), packed(i));
      });
    }
  }
}
template <int Bytes, class Pattern, class... Args, class SE, class SL, class DE, class DL>
HUTE_DEVICE void copy_unpack(Copy_Traits<MUBUF_LOAD_SEQUENCE<Bytes, Pattern>, Args...> const& traits,
    Tensor<SE, SL> const& src, Tensor<DE, DL>&& dst) { copy_unpack(traits, src, dst); }

} // namespace hute
