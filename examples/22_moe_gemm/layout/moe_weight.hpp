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

#include <cstdint>
#include <limits>
#include "hute/tensor.hpp"
#include "hytlass/detail/layout.hpp"

// Physical B formats and their byte strides. Preparation kernels belong to
// utils/packed_moe_weight.hpp; operand readers depend only on these layouts.



namespace hytlass::example::moe::layout {

struct PackedK64N16 {};
struct PackedK64N16Transpose {};
struct PackedK64N32 {};

// expert is a byte pitch. n and k are physical extents. Zero requests
// the minimum padding for that extent.
template <class LayoutB>
struct PackedMoeWeightStride {
  int64_t expert = 0;
  int64_t n = 0;
  int64_t k = 0;
};

}  // namespace hytlass::example::moe::layout

namespace hytlass::example::moe::layout::detail {

// Storage traits of a B stride: format identity, Host stride resolution and
// the logical (N, K, E) and per-expert Tensor views consumed by a Mainloop.
template <class Stride>
struct BStorageTraits;

// Thin adaptation of the standard ColumnMajor stride for original B[E,N,K].
// The standard Layout/Tensor supplies its coordinate algebra; this layer owns
// only MoE stride validation and the validated per-expert descriptor view.
template <>
struct BStorageTraits<
    hytlass::detail::TagToStrideB_t<hytlass::layout::ColumnMajor>> {
  static constexpr bool Packed = false;
  static constexpr char const* FormatId = "ColumnMajor_ENK_8Bit";
  static bool resolve_stride(int64_t n, int64_t k,
                             hute::Stride<int64_t, hute::_1, int64_t> input,
                             hute::Stride<int64_t, hute::_1, int64_t>& output,
                             int64_t& span) {
    int64_t const leading = hute::get<0>(input);
    if (n <= 0 || k <= 0 || leading < k || hute::get<2>(input) < 0 ||
        n - 1 > (std::numeric_limits<int64_t>::max() - k) / leading)
      return false;
    output = input;
    span = (n - 1) * leading + k;
    return true;
  }
  template <class Pointer, class N, class K, class E, class D>
  HUTE_HOST_DEVICE static auto tensor(Pointer ptr, N n, K k, E e, D d) {
    return hute::make_tensor(ptr, hute::make_shape(n, k, e), d);
  }
  // Pitch and leading stride count 8-bit elements. The expert origin is
  // full64; the local descriptor extent is validated before this call.
  // Every used local offset fits its uint32 descriptor. A single N row has
  // no leading-stride contribution, including a legal unused wide stride.
  template <class Pointer, class N, class K, class Expert, class D>
  HUTE_HOST_DEVICE static auto expert_tensor(Pointer ptr, N n, K k,
                                             Expert expert, D d) {
    static_assert(sizeof(*ptr) == 1, "ColumnMajor_ENK_8Bit requires byte elements.");
    uint32_t const leading = n > 1 ? uint32_t(hute::get<0>(d)) : 0u;
    return tensor(ptr + int64_t(expert) * hute::get<2>(d), n, k, hute::_1{},
                  hute::make_stride(leading, hute::_1{}, hute::_0{}));
  }
  HUTE_HOST_DEVICE static int64_t expert_stride(
      hute::Stride<int64_t, hute::_1, int64_t> const& d) {
    return hute::get<2>(d);
  }
  HUTE_HOST_DEVICE static int64_t cache_stride(
      hute::Stride<int64_t, hute::_1, int64_t> const& d) {
    return hute::get<0>(d);
  }
};

}  // namespace hytlass::example::moe::layout::detail

namespace hytlass::example::moe::layout::detail {

template <class LayoutB>
struct PackedMoeWeightStorageTraits {
  static_assert(hute::is_same_v<LayoutB, PackedK64N16> ||
                hute::is_same_v<LayoutB, PackedK64N16Transpose> ||
                hute::is_same_v<LayoutB, PackedK64N32>);
  using Stride = PackedMoeWeightStride<LayoutB>;
  static constexpr bool Packed = true;
  static constexpr bool TransposeN16 =
      hute::is_same_v<LayoutB, PackedK64N16Transpose>;
  static constexpr bool N32 = hute::is_same_v<LayoutB, PackedK64N32>;
  static constexpr int BlockN = N32 ? 32 : 16;
  static constexpr char const* FormatId =
      N32 ? "PackedK64N32" : TransposeN16 ? "PackedK64N16Transpose"
                                        : "PackedK64N16";

  static bool resolve_stride(int64_t n, int64_t k, Stride input,
                             Stride& output, int64_t& span) {
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    if (n < 0 || k < 0 || input.expert < 0 || input.n < 0 || input.k < 0)
      return false;
    output = input;
    auto align = [=](int64_t logical, int64_t block, int64_t& physical) {
      if (!physical) {
        int64_t extra = (block - logical % block) % block;
        if (logical > limit - extra) return false;
        physical = logical + extra;
      }
      return physical >= logical && physical % block == 0;
    };
    if (!align(n, BlockN, output.n) || !align(k, 64, output.k) ||
        (output.k && output.n > limit / output.k))
      return false;
    span = output.n * output.k;
    if (!output.expert) output.expert = span;
    // Preserve explicit pitches accepted by the N16 reader (one expert may
    // leave the pitch unused). Multi-expert exclusivity is checked by callers.
    return !N32 || output.expert >= span;
  }

  template <class Pointer, class N, class K, class E>
  HUTE_HOST_DEVICE static auto tensor(Pointer ptr, N n, K k, E e, Stride d) {
    using namespace hute;
    auto n_layout = [&] {
      if constexpr (N32) {
        // n=p+2*q+8*h+32*n32; k=v+16*g+64*k64.
        return make_layout(
            make_shape(_2{}, _4{}, _4{}, n / _32{}),
            make_stride(C<int64_t(1024)>{}, C<int64_t(64)>{},
                        C<int64_t(16)>{}, C<int64_t(2048)>{}));
      } else if constexpr (TransposeN16) {
        return make_layout(
            make_shape(make_shape(_4{}, _4{}), n / _16{}),
            make_stride(make_stride(C<int64_t(64)>{}, C<int64_t(16)>{}),
                        C<int64_t(1024)>{}));
      } else {
        return make_layout(make_shape(_16{}, n / _16{}),
                           make_stride(C<int64_t(16)>{}, C<int64_t(1024)>{}));
      }
    }();
    return make_tensor(
        ptr, make_shape(n_layout.shape(), make_shape(_16{}, _4{}, k / _64{}), e),
        make_stride(n_layout.stride(),
                    make_stride(_1{}, C<int64_t(256)>{}, int64_t(n) * 64),
                    d.expert));
  }

  template <class Pointer, class N, class K, class Expert>
  HUTE_HOST_DEVICE static auto expert_tensor(Pointer ptr, N, K, Expert expert,
                                             Stride d) {
    using namespace hute;
    static_assert(sizeof(*ptr) == 1, "Packed MoE weights require byte elements.");
    auto physical = tensor(ptr + int64_t(expert) * d.expert, uint32_t(d.n),
                           uint32_t(d.k), _1{}, Stride{0, d.n, d.k});
    auto strides = transform_leaf(physical.stride(), [](auto stride) {
      if constexpr (is_static<decltype(stride)>::value) return stride;
      else return uint32_t(stride);
    });
    return make_tensor(physical.data(), physical.shape(), strides);
  }
  HUTE_HOST_DEVICE static int64_t expert_stride(Stride d) { return d.expert; }
};

template <>
struct BStorageTraits<PackedMoeWeightStride<PackedK64N16>>
    : PackedMoeWeightStorageTraits<PackedK64N16> {
  HUTE_HOST_DEVICE static int64_t cache_stride(Stride) { return 64; }
};
template <>
struct BStorageTraits<PackedMoeWeightStride<PackedK64N16Transpose>>
    : PackedMoeWeightStorageTraits<PackedK64N16Transpose> {
  HUTE_HOST_DEVICE static int64_t cache_stride(Stride) { return 64; }
};
template <>
struct BStorageTraits<PackedMoeWeightStride<PackedK64N32>>
    : PackedMoeWeightStorageTraits<PackedK64N32> {};

}  // namespace hytlass::example::moe::layout::detail
