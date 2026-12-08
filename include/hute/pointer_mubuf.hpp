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

#include <cassert>
#include <cstdint>

#include <hute/arch/copy_srsrc.hpp>
#include <hute/numeric/integral_constant.hpp>
#include <hute/numeric/numeric_types.hpp>
#include <hute/util/type_traits.hpp>

namespace hute {

// Non-owning srsrc; it must outlive all derived iterators.
// Offsets are bytes; operator+ updates V, uniform slicing updates S.
template <class T>
struct mubuf_ptr {
  static_assert(sizeof_bits<remove_cv_t<T>>::value % 8 == 0,
                "MUBUF iterators require byte-addressable elements.");
  using element_type = T;
  using value_type = remove_cv_t<T>;
  using reference = T;

  MubufSrsrc const* srsrc_ = nullptr;
  uint32_t vector_offset_bytes_ = 0;
  uint32_t uniform_offset_bytes_ = 0;

  HUTE_HOST_DEVICE constexpr mubuf_ptr() = default;
  HUTE_HOST_DEVICE constexpr mubuf_ptr(
      MubufSrsrc const& srsrc, uint64_t v = 0, uint64_t s = 0)
      : srsrc_(&srsrc), vector_offset_bytes_(uint32_t(v)), uniform_offset_bytes_(uint32_t(s)) {
#if !defined(__HIP_DEVICE_COMPILE__)
    assert(v <= uint64_t{0xffffffffu} && s <= uint64_t{0xffffffffu});
#endif
  }
  mubuf_ptr(MubufSrsrc&&, uint64_t = 0, uint64_t = 0) = delete;
  mubuf_ptr(MubufSrsrc const&&, uint64_t = 0, uint64_t = 0) = delete;

  HUTE_HOST_DEVICE constexpr MubufSrsrc const& srsrc() const {
#if !defined(__HIP_DEVICE_COMPILE__)
    assert(srsrc_ != nullptr);
#endif
    return *srsrc_;
  }
  HUTE_HOST_DEVICE constexpr uint32_t vector_offset_bytes() const {
    return vector_offset_bytes_;
  }
  HUTE_HOST_DEVICE constexpr uint32_t uniform_offset_bytes() const {
    return uniform_offset_bytes_;
  }
  HUTE_HOST_DEVICE constexpr uint64_t byte_offset() const {
    return uint64_t(vector_offset_bytes_) + uniform_offset_bytes_;
  }
  HUTE_HOST_DEVICE reference operator*() const;
  template <class Index> HUTE_HOST_DEVICE reference operator[](Index const&) const;

  template <class Index>
  HUTE_HOST_DEVICE constexpr mubuf_ptr operator+(Index const& index) const {
    constexpr uint64_t bytes = sizeof_bits<value_type>::value / 8;
    uint32_t v = vector_offset_bytes_;
    if (index < 0) {
      int64_t signed_index = static_cast<int64_t>(index);
      uint64_t magnitude = uint64_t(-(signed_index + 1)) + 1;
#if !defined(__HIP_DEVICE_COMPILE__)
      assert(magnitude <= vector_offset_bytes_ / bytes);
#endif
      v = vector_offset_bytes_ - uint32_t(magnitude * bytes);
    } else {
      uint64_t magnitude = static_cast<uint64_t>(index);
#if !defined(__HIP_DEVICE_COMPILE__)
      assert(magnitude <= (uint64_t{0xffffffffu} - vector_offset_bytes_) / bytes);
#endif
      v = vector_offset_bytes_ + uint32_t(magnitude * bytes);
    }
    return mubuf_ptr{srsrc(), v, uniform_offset_bytes_};
  }

  // The caller guarantees a warp-uniform element delta, including negative
  // deltas on an existing S. This never borrows from or changes V.
  template <class Index>
  HUTE_HOST_DEVICE constexpr mubuf_ptr add_uniform_elements(Index const& index) const {
    constexpr uint64_t bytes = sizeof_bits<value_type>::value / 8;
    uint32_t s = uniform_offset_bytes_;
    if (index < 0) {
      int64_t signed_index = static_cast<int64_t>(index);
      uint64_t magnitude = uint64_t(-(signed_index + 1)) + 1;
#if !defined(__HIP_DEVICE_COMPILE__)
      assert(magnitude <= uniform_offset_bytes_ / bytes);
#endif
      s = uniform_offset_bytes_ - uint32_t(magnitude * bytes);
    } else {
      uint64_t magnitude = static_cast<uint64_t>(index);
#if !defined(__HIP_DEVICE_COMPILE__)
      assert(magnitude <= (uint64_t{0xffffffffu} - uniform_offset_bytes_) / bytes);
#endif
      s = uniform_offset_bytes_ + uint32_t(magnitude * bytes);
    }
    return mubuf_ptr{srsrc(), vector_offset_bytes_, s};
  }
  HUTE_HOST_DEVICE constexpr friend bool operator==(mubuf_ptr const& a, mubuf_ptr const& b) {
    return a.srsrc_ == b.srsrc_ && a.byte_offset() == b.byte_offset();
  }
  HUTE_HOST_DEVICE constexpr friend bool operator!=(mubuf_ptr const& a, mubuf_ptr const& b) {
    return !(a == b);
  }
};

static_assert(sizeof(mubuf_ptr<uint8_t>) == 16);
static_assert(is_trivially_copyable<mubuf_ptr<uint8_t>>::value);

template <class T, class = void> struct is_mubuf : false_type {};
template <class T> struct is_mubuf<mubuf_ptr<T>> : true_type {};
template <class Iterator>
struct is_mubuf<Iterator, void_t<typename Iterator::iterator>>
    : is_mubuf<typename Iterator::iterator> {};
template <class T> constexpr bool is_mubuf_v = is_mubuf<T>::value;

template <class T>
HUTE_HOST_DEVICE constexpr mubuf_ptr<T> make_mubuf_ptr(
    MubufSrsrc const& srsrc, uint64_t v = 0, uint64_t s = 0) {
  return mubuf_ptr<T>{srsrc, v, s};
}
template <class T> mubuf_ptr<T> make_mubuf_ptr(MubufSrsrc&&, uint64_t = 0, uint64_t = 0) = delete;
template <class T> mubuf_ptr<T> make_mubuf_ptr(MubufSrsrc const&&, uint64_t = 0, uint64_t = 0) = delete;
template <class NewT, class OldT>
HUTE_HOST_DEVICE constexpr auto recast_ptr(mubuf_ptr<OldT> const& ptr) {
  using RecastT = conditional_t<is_const<OldT>::value, NewT const, NewT>;
  return mubuf_ptr<RecastT>{ptr.srsrc(), ptr.vector_offset_bytes(), ptr.uniform_offset_bytes()};
}

}  // namespace hute
