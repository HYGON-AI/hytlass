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

#include <hute/config.hpp>
#include <hute/arch/config.hpp>

#include <hute/arch/copy.hpp>
#include <hute/arch/copy_srsrc.hpp>
#include <hute/arch/synchronization.hpp>
#include <hute/algorithm/tuple_algorithms.hpp>
#include <hute/container/array.hpp>
#include <hute/layout.hpp>
#include <hute/util/type_traits.hpp>

namespace hute
{

// Destination lane l reads the source lane given by this static layout.
// Layout and the operation share this single definition of the permutation.
struct Warp64ShuffleTranspose16x4 {
  using LaneLayout = Layout<Shape<_16, _4>, Stride<_4, _1>>;

  HUTE_HOST_DEVICE static constexpr int source_lane(int lane) {
    return int(LaneLayout{}(lane));
  }
};

// Each full warp64 executes one operation per uint32_t word. All 64 lanes
// must participate with defined inputs. This operation does not wait for
// prior memory loads; the caller must complete them before issuing the copy.
// A one-dimensional CTA is required, so threadIdx.x identifies the warp lane.
template <class Policy>
struct WARP64_SHUFFLE_B32 {
  static_assert(is_same<Policy, Warp64ShuffleTranspose16x4>::value,
                "WARP64_SHUFFLE_B32 requires a registered lane mapping.");
  using SRegisters = uint32_t[1];
  using DRegisters = uint32_t[1];

  HUTE_DEVICE static void copy(uint32_t const& src, uint32_t& dst) {
    int const lane = int(threadIdx.x) % 64;
    int32_t const bits = __builtin_bit_cast(int32_t, src);
    dst = __builtin_bit_cast(uint32_t, __shfl(bits, Policy::source_lane(lane), 64));
  }
};

namespace detail {

// Native zero fill for the bounded MUBUF descriptor used by masked copies.
#if defined(HYTLASS_TARGET_GFX936_ENABLED) || defined(HYTLASS_TARGET_GFX938_ENABLED)
inline constexpr bool mubuf_has_native_oob_zero = true;
#else
inline constexpr bool mubuf_has_native_oob_zero = false;
#endif

}  // namespace detail

// Byte and halfword sources have two destination forms. TD = uint32_t keeps
// the raw dword ABI of BUFFER_LOAD_UBYTE/USHORT. TD = TS (the default) is a
// logical narrow load: the dword result is truncated to sizeof(TS) bytes.
template <class TS = uint128_t, class TD = TS>
struct BUFFER_LOAD {
  static constexpr int kSourceBytes = sizeof(TS);
  static constexpr int kDestinationBytes = sizeof(TD);
  static_assert(kSourceBytes == 1 || kSourceBytes == 2 || kSourceBytes == 4 ||
                kSourceBytes == 8 || kSourceBytes == 16,
                "BUFFER_LOAD source storage must be 1, 2, 4, 8 or 16 bytes.");
  static_assert(kDestinationBytes == (kSourceBytes < 4 ? 4 : kSourceBytes) ||
                (kSourceBytes < 4 && kDestinationBytes == kSourceBytes),
                "BUFFER_LOAD destination storage must be max(4, sizeof(TS)) "
                "bytes, or sizeof(TS) for a narrow source.");
  static_assert(is_trivially_copyable<TS>::value && is_trivially_copyable<TD>::value,
                "BUFFER_LOAD storage types must be trivially copyable.");
  using SourceStorageType = TS;
  using DestinationStorageType = TD;
  // The instruction always writes at least one dword VGPR.
  using Register = conditional_t<kDestinationBytes <= 4, uint32_t,
      conditional_t<kDestinationBytes == 8, uint64_t, uint32x4_t>>;

  // Masked-copy OOB contract: dword3=0x00020000, data swizzle disabled.
  // UINT32_MAX voffset zero-fills active-lane results without changing soffset.
  // Bounds include soffset only when the descriptor stride is zero.
  static constexpr uint32_t kOobVOffsetBytes = 0xffffffffu;
  static constexpr uint32_t kOobControlDword3 = 0x00020000u;

  HUTE_DEVICE static void
  copy(
      MubufSrsrc const& srsrc,
      uint32_t voffset_bytes,
      uint32_t soffset_bytes,
      TD& dst)
  {
    auto resource = __builtin_hcu_make_buffer_rsrc(
        reinterpret_cast<void*>(mubuf_copy_srsrc_base_address(srsrc)),
        uint16_t(srsrc.dwords[1] >> 16), srsrc.dwords[2], srsrc.dwords[3]);
    auto load = [&] {
      if constexpr (kSourceBytes == 1) {
        return uint8_t(__builtin_hcu_raw_buffer_load_b8(resource, voffset_bytes, soffset_bytes, 0));
      } else if constexpr (kSourceBytes == 2) {
        return uint16_t(__builtin_hcu_raw_buffer_load_b16(resource, voffset_bytes, soffset_bytes, 0));
      } else if constexpr (kSourceBytes == 4) {
        return __builtin_hcu_raw_buffer_load_b32(resource, voffset_bytes, soffset_bytes, 0);
      } else if constexpr (kSourceBytes == 8) {
        return __builtin_hcu_raw_buffer_load_b64(resource, voffset_bytes, soffset_bytes, 0);
      } else {
        return __builtin_hcu_raw_buffer_load_b128(resource, voffset_bytes, soffset_bytes, 0);
      }
    };
    if constexpr (kSourceBytes < kDestinationBytes) {
      dst = __builtin_bit_cast(TD, uint32_t(load()));
    } else {
      dst = __builtin_bit_cast(TD, load());
    }
  }

};

using BUFFER_LOAD_DWORD = BUFFER_LOAD<uint32_t>;
using BUFFER_LOAD_UBYTE = BUFFER_LOAD<uint8_t, uint32_t>;
using BUFFER_LOAD_USHORT = BUFFER_LOAD<uint16_t, uint32_t>;
using BUFFER_LOAD_DWORDX2 = BUFFER_LOAD<uint64_t>;
using BUFFER_LOAD_DWORDX4 = BUFFER_LOAD<uint128_t, uint32x4_t>;

// Map each transaction to a vector base and a source-relative byte offset.
template <class BaseIndices, class Offsets, bool ReverseIssue = false>
struct MubufOperandPattern;
template <bool ReverseIssue, int... Bases, int... Offsets>
struct MubufOperandPattern<seq<Bases...>, seq<Offsets...>, ReverseIssue> {
  using BaseIndices = seq<Bases...>;
  using ByteOffsets = seq<Offsets...>;
  static constexpr int Count = sizeof...(Bases);
  static constexpr bool kReverseIssue = ReverseIssue;
  static_assert(
      Count == sizeof...(Offsets) &&
          (Count == 1 || Count == 2 || Count == 4 || Count == 8),
      "MUBUF Pattern Count must be 1, 2, 4 or 8 with matching byte offsets.");
  static_assert(((Bases >= 0 && Bases < Count) && ...),
                "MUBUF base index must name a vector operand.");
  static_assert(((Offsets >= 0) && ...),
                "MUBUF byte displacements must be nonnegative.");
  static constexpr int BaseCount = [] {
    int v = 0;
    ((v = v > Bases ? v : Bases), ...);
    return v + 1;
  }();
  static constexpr uint32_t UsedBases =
      (uint32_t{0} | ... | (uint32_t{1} << Bases));
  static_assert(
      UsedBases == (uint32_t{1} << BaseCount) - 1,
      "MUBUF Pattern vector bases must be densely numbered starting at zero.");
  template <int I>
  HUTE_HOST_DEVICE static constexpr int base() {
    return get<I>(BaseIndices{});
  }
};
using MubufPair64Pattern = MubufOperandPattern<
    seq<0, 0, 1, 1>, seq<0, 64, 0, 64>, true>;
// Register dependencies carry completion to the first consumer.
template <int Bytes, class OperandPattern>
struct MUBUF_LOAD_SEQUENCE {
  static_assert(Bytes == 1 || Bytes == 2 || Bytes == 4 || Bytes == 8 ||
                Bytes == 16);
  using Register = conditional_t<Bytes == 16, uint32x4_t, uint_bit_t<Bytes * 8>>;
  using ScalarOp = BUFFER_LOAD<uint_bit_t<Bytes * 8>, Register>;
  static constexpr int kBytes = Bytes, kTransactionBytes = Bytes;
  static constexpr int kBytesPerLane = Bytes, kAlignmentBytes = Bytes;
  static constexpr int kTransactionCount = OperandPattern::Count;
  static constexpr int kVectorBaseCount = OperandPattern::BaseCount;
  using Pattern = OperandPattern;
  static constexpr uint32_t kOobVOffsetBytes = ScalarOp::kOobVOffsetBytes;
  static constexpr uint32_t kOobControlDword3 = ScalarOp::kOobControlDword3;
  template<class VPack, class RPack>
  HUTE_DEVICE static void copy(MubufSrsrc const& srsrc, uint32_t scalar, VPack const& v, RPack& d) {
    auto expanded = [&] (auto i) { return get<OperandPattern::template base<decltype(i)::value>()>(v); };
    copy_operands(srsrc, scalar, expanded, d);
  }
  // Explicit scalar addressing, like the LDS sequence. Each vector base starts
  // a new group at scalar_origin. Bounds use the supplied descriptor as-is.
  template <class VPack, class RPack>
  HUTE_DEVICE static void copy(MubufSrsrc const& srsrc, VPack const& vector_bases,
                               uint32_t scalar_origin, uint32_t scalar_step, RPack& dst) {
    auto vector = [&](auto, auto base) { return get<decltype(base)::value>(vector_bases); };
    copy_with_scalar_step(srsrc, scalar_origin, scalar_step, vector, dst);
  }

  // vector(transaction, base) supplies the lane operand and any mask.
  template <class VectorAt, class RPack>
  HUTE_DEVICE static void copy_with_scalar_step(MubufSrsrc const& srsrc,
      uint32_t scalar_origin, uint32_t scalar_step, VectorAt const& vector, RPack& dst) {
    static_assert(kTransactionCount % kVectorBaseCount == 0,
                  "A scalar-step sequence requires equally sized vector groups.");
    constexpr int group_size = kTransactionCount / kVectorBaseCount;
    for_each(make_seq<kTransactionCount>{}, [&](auto issue) {
      constexpr int position = decltype(issue)::value;
      constexpr int index = OperandPattern::kReverseIssue
          ? kTransactionCount - 1 - position : position;
      constexpr int base = OperandPattern::template base<index>();
      static_assert(base == index / group_size,
                    "A scalar-step sequence requires consecutive vector groups.");
      uint32_t const soffset = scalar_origin + (index % group_size) * scalar_step;
      auto i = Int<index>{};
      ScalarOp::copy(srsrc, vector(i, Int<base>{}), soffset, dst(i));
      if constexpr (OperandPattern::kReverseIssue) {
        hute::scheduler_barrier();
      }
    });
  }
  template<class VPack, class RPack>
  HUTE_DEVICE static void copy_masked(MubufSrsrc const& srsrc, uint32_t scalar, VPack const& v, RPack& d) {
    auto expanded = [&] (auto i) { return get<decltype(i)::value>(v); };
    copy_operands(srsrc, scalar, expanded, d);
  }
  // Move a uniform source-layout displacement into S while preserving its
  // logical descriptor bounds, including nonzero stride and scalar carry.
  template <uint32_t Offset>
  HUTE_DEVICE static void copy_source_offset(MubufSrsrc const& srsrc,
      uint32_t vector, uint32_t scalar, Register& dst) {
    uint32_t const soffset = scalar + Offset;
    auto resource = srsrc;
    if constexpr (Offset != 0) {
      // A nonzero descriptor stride excludes soffset from the bounds check.
      // Moving the displacement to soffset must shrink that vector window.
      uint32_t const extent = mubuf_copy_srsrc_extent_bytes(srsrc);
      uint32_t const hi = srsrc.dwords[MubufSrsrc::kBaseAddressHiDwordIndex];
      bool const strided = ((hi >> 16) & MubufSrsrc::kCacheSwizzleStrideMask) != 0;
      bool const carry = soffset < scalar;
      resource.dwords[MubufSrsrc::kDword2Index] =
          strided ? (extent > Offset ? extent - Offset : 0)
                  : (carry ? 0 : extent);
      // Carry out of the scalar field advances the 48-bit resource base.
      resource.dwords[MubufSrsrc::kBaseAddressHiDwordIndex] =
          (hi & MubufSrsrc::kBaseAddressControlMask) |
          ((hi + uint32_t(carry)) & MubufSrsrc::kBaseAddressHiMask);
    }
    ScalarOp::copy(resource, vector, soffset, dst);
  }

  // A static source layout can share one descriptor per warp when
  // each wide transaction fits. Masked lanes use the OOB vector value.
#if defined(__HIPCC__)
  template <class Offsets, class MaskedVector, class RPack>
  HUTE_DEVICE static void copy_uniform_source_offsets(MubufSrsrc const& srsrc,
      uint32_t vector, uint32_t scalar, Offsets, MaskedVector const& masked, RPack& dst) {
    static_assert(hute::min(Offsets{}) >= 0 &&
                  uint64_t(hute::max(Offsets{})) <= MubufSrsrc::kMaxExtentBytes - Bytes);
    constexpr uint32_t last = uint32_t(hute::max(Offsets{}));
    if (detail::mubuf_has_native_oob_zero && scalar <= UINT32_MAX - last) {
      uint32_t const extent = mubuf_copy_srsrc_extent_bytes(srsrc);
      uint32_t const hi = srsrc.dwords[MubufSrsrc::kBaseAddressHiDwordIndex];
      bool const strided = ((hi >> 16) & MubufSrsrc::kCacheSwizzleStrideMask) != 0;
      auto issue = [&](auto adjust) {
        for_each(make_seq<kTransactionCount>{}, [&](auto i) {
          constexpr uint32_t offset = uint32_t(get<decltype(i)::value>(Offsets{}));
          auto resource = srsrc;
          if (adjust && offset != 0) {
            resource.dwords[MubufSrsrc::kDword2Index] = extent - hute::min(extent, offset);
          }
          ScalarOp::copy(resource, masked(i), scalar + offset, dst(i));
        });
      };
      if constexpr (Bytes <= 4) {
        issue(strided);
      } else {
        constexpr uint32_t span = last + Bytes;
        if (strided && (extent < span || !__all(vector <= extent - span))) issue(true_type{});
        else issue(false_type{});
      }
      return;
    }
    for_each(make_seq<kTransactionCount>{}, [&](auto i) {
      constexpr uint32_t offset = uint32_t(get<decltype(i)::value>(Offsets{}));
      copy_source_offset<offset>(srsrc, masked(i), scalar, dst(i));
    });
  }
#else
  template <class Offsets, class MaskedVector, class RPack>
  HUTE_DEVICE static void copy_uniform_source_offsets(
      MubufSrsrc const&, uint32_t, uint32_t, Offsets, MaskedVector const&, RPack&);
#endif

private:
  template<class VAt, class RPack>
  HUTE_DEVICE static void copy_operands(MubufSrsrc const& srsrc, uint32_t scalar, VAt const& v, RPack& d) {
    for_each(make_seq<kTransactionCount>{}, [&](auto i) {
      constexpr uint32_t offset = get<decltype(i)::value>(typename OperandPattern::ByteOffsets{});
      copy_source_offset<offset>(srsrc, v(i), scalar, d(i));
    });
  }
};

struct GFX928_DS_READ_DS_M32x8_B32
{
  using SRegisters = uint128_t[1];
  using DRegisters = float[4];
  
  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       float& dst0, 
       float& dst1, 
       float& dst2, 
       float& dst3)
  {
    #if defined(HUTE_ARCH_DS_READ_M_GFX928_ENABLED)
    v4f d;

    d = __builtin_hcu_ds_read_m32x8f32((float *)&smem_src, short(0));
    float * dst = reinterpret_cast<float *>(&d);
    dst0 = dst[0];
    dst1 = dst[1];
    dst2 = dst[2];
    dst3 = dst[3];
    #else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    HUTE_INVALID_CONTROL_PATH("GFX928 DS_READ_M32x8_B32 is unavailable.");
    #endif
  }
};


struct GFX928_DS_READ_DS_M32x16_B16
{
  using SRegisters = uint128_t[1];
  using DRegisters = half_t[8];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       half_t& dst0, half_t& dst1, half_t& dst2, half_t& dst3,
       half_t& dst4, half_t& dst5, half_t& dst6, half_t& dst7)
  {
    #if defined(HUTE_ARCH_DS_READ_M_GFX928_ENABLED)
    __fp16x8_t d;
    d = __builtin_hcu_ds_read_m32x16f16((__fp16*)&smem_src, short(0));
    half_t const* dst = reinterpret_cast<half_t const*>(&d);
    dst0 = dst[0];
    dst1 = dst[1];
    dst2 = dst[2];
    dst3 = dst[3];
    dst4 = dst[4];
    dst5 = dst[5];
    dst6 = dst[6];
    dst7 = dst[7];
    #else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    (void)dst4; (void)dst5; (void)dst6; (void)dst7;
    HUTE_INVALID_CONTROL_PATH("GFX928 DS_READ_M32x16_B16 is unavailable.");
    #endif
  }

};

struct GFX928_DS_READ_DS_M32x16_B16_ALT
{
  using SRegisters = uint128_t[1];
  using DRegisters = half_t[8];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       half_t& dst0, half_t& dst1, half_t& dst2, half_t& dst3,
       half_t& dst4, half_t& dst5, half_t& dst6, half_t& dst7)
  {
    #if defined(HUTE_ARCH_DS_READ_M_GFX928_ENABLED)
    __fp16x8_t d;
    d = __builtin_hcu_ds_read_m32x16f16_alt((__fp16*)&smem_src, short(0));
    half_t const* dst = reinterpret_cast<half_t const*>(&d);
    dst0 = dst[0];
    dst1 = dst[1];
    dst2 = dst[2];
    dst3 = dst[3];
    dst4 = dst[4];
    dst5 = dst[5];
    dst6 = dst[6];
    dst7 = dst[7];
    #else
    (void)smem_src;
    (void)dst0; (void)dst1; (void)dst2; (void)dst3;
    (void)dst4; (void)dst5; (void)dst6; (void)dst7;
    HUTE_INVALID_CONTROL_PATH("GFX928 DS_READ_M32x16_B16_ALT is unavailable.");
    #endif
  }
};
/*************************************************/ 
struct GFX928_DS_READ_DS_M32x32_B8
{
  using SRegisters = uint128_t[1];
  using DRegisters = uint8_t[16];

  HUTE_HOST_DEVICE static void
  copy(uint128_t const& smem_src,
       uint8_t& dst00, uint8_t& dst01, uint8_t& dst02, uint8_t& dst03,
       uint8_t& dst04, uint8_t& dst05, uint8_t& dst06, uint8_t& dst07,
       uint8_t& dst08, uint8_t& dst09, uint8_t& dst10, uint8_t& dst11,
       uint8_t& dst12, uint8_t& dst13, uint8_t& dst14, uint8_t& dst15)
  {
    #if defined(HUTE_ARCH_DS_READ_M_GFX928_ENABLED)
    v4i d;
    d = __builtin_hcu_ds_read_m32x32u8((int*)&smem_src, short(0));
    uint8_t * dst = reinterpret_cast<uint8_t *>(&d);
    dst00 = dst[0];
    dst01 = dst[1];
    dst02 = dst[2];
    dst03 = dst[3];
    dst04 = dst[4];
    dst05 = dst[5];
    dst06 = dst[6];
    dst07 = dst[7];
    dst08 = dst[8];
    dst09 = dst[9];
    dst10 = dst[10];
    dst11 = dst[11];
    dst12 = dst[12];
    dst13 = dst[13];
    dst14 = dst[14];
    dst15 = dst[15];
    #else
    (void)smem_src;
    (void)dst00; (void)dst01; (void)dst02; (void)dst03;
    (void)dst04; (void)dst05; (void)dst06; (void)dst07;
    (void)dst08; (void)dst09; (void)dst10; (void)dst11;
    (void)dst12; (void)dst13; (void)dst14; (void)dst15;
    HUTE_INVALID_CONTROL_PATH("GFX928 DS_READ_M32x32_B8 is unavailable.");
    #endif
  }
};

template <class T>
HUTE_HOST_DEVICE
void
copy_ds_read_m(uint128_t const* const smem_ptr,
               T* rmem_ptr)
{
#if defined(HUTE_ARCH_DS_READ_M_GFX928_ENABLED)
  if constexpr (std::is_same_v<T, float>) {
    GFX928_DS_READ_DS_M32x8_B32::copy(
      *smem_ptr,
      rmem_ptr[0], rmem_ptr[1], rmem_ptr[2], rmem_ptr[3]
    );
  } else if constexpr (std::is_same_v<T, half_t>) {
    GFX928_DS_READ_DS_M32x16_B16::copy(
      *smem_ptr,
      rmem_ptr[0], rmem_ptr[1], rmem_ptr[2], rmem_ptr[3],
      rmem_ptr[4], rmem_ptr[5], rmem_ptr[6], rmem_ptr[7]
    );
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    GFX928_DS_READ_DS_M32x32_B8::copy(
      *smem_ptr,
      rmem_ptr[0], rmem_ptr[1], rmem_ptr[2], rmem_ptr[3],
      rmem_ptr[4], rmem_ptr[5], rmem_ptr[6], rmem_ptr[7],
      rmem_ptr[8], rmem_ptr[9], rmem_ptr[10], rmem_ptr[11],
      rmem_ptr[12], rmem_ptr[13], rmem_ptr[14], rmem_ptr[15]
    );
  } else {
    static_assert(sizeof(T) == 0, "Unsupported type for DS_READ_M");
  }
#else
  HUTE_INVALID_CONTROL_PATH("Trying to use DS_READ_M without support");
#endif
}
/////////////////////////////////////////////////////////////////////////////////////////////////

} // end namespace hute
