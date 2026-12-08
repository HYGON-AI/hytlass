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

#include "hute/tensor.hpp"
#include "hytlass/arch/config.h"
#include "hytlass/detail/layout.hpp"
#include "hytlass/numeric_conversion.h"

namespace hytlass::gemm::collective::detail {

enum class ConversionMode {
  DirectConvert, 
  ConvertAndScale, 
  ConvertAndScaleWithZero
};

template <class Scale, class Zero, class Stride, bool HasScale = !hute::is_void_v<Scale>>
struct MixedInputScaleParams {};

template <class Scale, class Zero, class Stride>
struct MixedInputScaleParams<Scale, Zero, Stride, true> {
  using Shape = hute::Shape<int64_t, int64_t, int64_t>;
  using Tensor = decltype(hute::make_tensor(
      hute::make_gmem_ptr(static_cast<Scale const*>(nullptr)), Shape{}, Stride{}));
  using Views = hute::conditional_t<hute::is_void_v<Zero>,
                                   hute::tuple<Tensor>, hute::tuple<Tensor, Tensor>>;

  Views views;
  int reload_factor;

  template <bool ScaleA, class ProblemShape>
  HYTLASS_HOST_DEVICE static MixedInputScaleParams bind(
      ProblemShape const& problem, Scale const* ptr_scale, Zero const* ptr_zero,
      Stride const& stride, int group_size, int reload_factor) {
    using namespace hute;
    auto mnkl = append<4>(problem, _1{});
    Shape shape{int64_t(size<ScaleA ? 0 : 1>(mnkl)),
                1 + (int64_t(size<2>(mnkl)) - 1) / group_size,
                int64_t(size<3>(mnkl))};
    auto scale = make_tensor(make_gmem_ptr(ptr_scale), shape, stride);
    if constexpr (is_void_v<Zero>) {
      return {hute::make_tuple(scale), reload_factor};
    } else {
      auto zero = make_tensor(make_gmem_ptr(ptr_zero), shape, stride);
      return {hute::make_tuple(scale, zero), reload_factor};
    }
  }
};

template <class Mainloop, class Arguments, class K, class L>
bool check_mixed_input_metadata(Arguments const& args, K k, L batches) {
  int const group_size = args.group_size;
  bool const check_mode_args =
      (args.ptr_S != nullptr) == Mainloop::kHasScale &&
      (args.ptr_Z != nullptr) == Mainloop::kHasZero &&
      (!Mainloop::kHasScale ||
       (group_size > 0 && (group_size == k || group_size % Mainloop::kTileK == 0)));
  if (!check_mode_args) {
    return false;
  }

  if constexpr (Mainloop::kHasScale) {
    using Scale = typename Mainloop::ElementScale;
    if (reinterpret_cast<uintptr_t>(args.ptr_S) % sizeof(Scale) != 0 ||
        (k > group_size && hute::get<1>(args.dS) < 0) ||
        (batches > 1 && hute::get<2>(args.dS) < 0)) {
      return false;
    }
  }
  if constexpr (Mainloop::kHasZero) {
    using Zero = typename Mainloop::ElementZero;
    return reinterpret_cast<uintptr_t>(args.ptr_Z) % sizeof(Zero) == 0;
  }
  return true;
}

template <class Mainloop, class ProblemShape, class Arguments>
bool check_grouped_mixed_input_arguments(ProblemShape const& problems,
                                         Arguments const& args) {
  using namespace hute;
  if (!args.ptr_A || !args.dA || !args.ptr_B || !args.dB) {
    return false;
  }

  bool const check_mode_args =
      (args.ptr_S != nullptr) == Mainloop::kHasScale &&
      (args.ptr_Z != nullptr) == Mainloop::kHasZero &&
      (!Mainloop::kHasScale || (args.dS && args.chunk_size > 0));
  if (!check_mode_args) {
    return false;
  }

  bool const needs_full_k =
      Mainloop::kHasScale && args.chunk_size % Mainloop::kTileK != 0;
  if (needs_full_k && !problems.host_problem_shapes) {
    return false;
  }

  // The host mirrors extents. Operand and metadata entries stay on device.
  if (problems.host_problem_shapes) {
    using StrideA = remove_cvref_t<decltype(*args.dA)>;
    using StrideB = remove_cvref_t<decltype(*args.dB)>;
    for (int i = 0; i < problems.groups(); ++i) {
      auto [m, n, k] = problems.get_host_problem_shape(i);
      if (!hytlass::detail::check_alignment<Mainloop::kAlignmentA>(
              make_shape(m, k, _1{}), StrideA{}) ||
          !hytlass::detail::check_alignment<Mainloop::kAlignmentB>(
              make_shape(n, k, _1{}), StrideB{}) ||
          (needs_full_k && args.chunk_size != k)) {
        return false;
      }
    }
  }
  return true;
}

template <int Count, class Layout>
HUTE_HOST_DEVICE constexpr bool mixed_input_contiguous(Layout const& layout,
                                                       int begin) {
  if (layout(begin) % Count != 0) {
    return false;
  }
  for (int v = 1; v < Count; ++v) {
    if (layout(begin + v) != layout(begin) + v) {
      return false;
    }
  }
  return true;
}

template <class Src, class Dst>
struct LayoutAwareConvertImpl {
  template <int Count, int Begin>
  HYTLASS_DEVICE static void convert_array(Src const& src, Dst& dst) {
    using Wide = typename Dst::value_type;
    using Raw = typename Src::value_type;
    if constexpr (hute::is_same_v<Wide, tfloat32_t> &&
                  !hute::is_same_v<Raw, tfloat32_t>) {
      hute::for_each(hute::make_int_sequence<Count>{}, [&](auto v) {
        auto i = hute::Int<Begin>{} + v;
        dst(i) = NumericConverter<tfloat32_t, float, FloatRoundStyle::round_to_nearest>{}(float(src(i)));
      });
    } else {
      using Converter = NumericArrayConverter<typename Dst::value_type,
                                              typename Src::value_type, Count>;
      typename Converter::source_type input;
      hute::for_each(hute::make_int_sequence<Count>{}, [&](auto v) {
        input[v] = src(hute::Int<Begin>{} + v);
      });
      auto output = Converter{}(input);
      hute::for_each(hute::make_int_sequence<Count>{}, [&](auto v) {
        dst(hute::Int<Begin>{} + v) = output[v];
      });
    }
  }

  template <int Count, int Begin>
  HYTLASS_DEVICE static void convert(Src const& src, Dst& dst) {
    using namespace hute;
    constexpr int kSize = size(typename Src::layout_type{});
    if constexpr (Begin < kSize) {
      if constexpr (Count == 1) {
        convert_array<1, Begin>(src, dst);
        convert<4, Begin + 1>(src, dst);
      } else if constexpr (
          Begin + Count <= kSize &&
          mixed_input_contiguous<Count>(typename Src::layout_type{}, Begin) &&
          mixed_input_contiguous<Count>(typename Dst::layout_type{}, Begin)) {
        // Array values are materialized by value, so fragment slices need
        // only element alignment. The vector origins are aligned within
        // each register layout, including when their strides differ.
        convert_array<Count, Begin>(src, dst);
        convert<4, Begin + Count>(src, dst);
      } else {
        convert<Count / 2, Begin>(src, dst);
      }
    }
  }
};

template <class Src, class Dst>
HYTLASS_DEVICE void LayoutAwareConvert(Src const& src, Dst& dst) {
  static_assert(hute::is_rmem<Src>::value && hute::is_rmem<Dst>::value);
  static_assert(hute::is_static<typename Src::layout_type>::value &&
                hute::is_static<typename Dst::layout_type>::value);
  HUTE_STATIC_ASSERT_V(hute::shape(src) == hute::shape(dst));
  LayoutAwareConvertImpl<Src, Dst>::template convert<4, 0>(src, dst);
}

template <class Scale, class Zero>
struct MixedInputUtils {
  static constexpr bool kHasScale = !hute::is_void_v<Scale>;
  static constexpr bool kHasZero = !hute::is_void_v<Zero>;

  template <class Src, class Dst, class Valid, class... Extra>
  HYTLASS_DEVICE static void dequantize_operand_kblock(
      Src const& src, Dst& dst, Valid const& valid, Extra const&... extra) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    using namespace hute;
    using Target = typename Dst::value_type;
    static_assert(sizeof...(Extra) == int(kHasScale) + int(kHasZero));
    constexpr int kValues = decltype(size(src))::value;
    if constexpr (kHasScale) {
      auto converted = [&] {
#if defined(__HIP_DEVICE_COMPILE__) && defined(HYTLASS_TARGET_GFX938_ENABLED)
        using Raw = typename Src::value_type;
        constexpr bool bf16_raw = is_same_v<Raw, bfloat16_t>;
        constexpr bool bf16_scale = is_same_v<Scale, bfloat16_t>;
        constexpr bool f16_scale = is_same_v<Scale, half_t>;
        if constexpr ((bf16_raw && (bf16_scale || f16_scale || is_same_v<Scale, float>)) ||
                      (bf16_scale && is_same_v<Raw, half_t>)) {
          // Use native conversion to preserve each lane's value from
          // ds_read_matrix when rounding to Scale.
          using NativeRaw = conditional_t<bf16_raw, __bf16, _Float16>;
          using NativeScale = conditional_t<bf16_scale, __bf16,
                                            conditional_t<f16_scale, _Float16, float>>;
          auto values = make_tensor<NativeScale>(dst.layout());
          hute::transform(recast<NativeRaw>(src), values, [](NativeRaw value) {
            return NativeScale(float(value));
          });
          return values;
        } else
#endif
        {
          auto values = make_tensor<Scale>(dst.layout());
          LayoutAwareConvert(src, values);
          return values;
        }
      }();
      auto metadata = hute::make_tuple(extra...);
      for_each(make_int_sequence<kValues>{}, [&](auto v) {
        if (valid[v]) {
          Scale value(float(converted(v)) * float(get<0>(metadata)(v)));
          if constexpr (kHasZero) {
            value = Scale(float(value) + float(Scale(get<1>(metadata)(v))));
          }
          if constexpr (is_same_v<Target, tfloat32_t>) {
            dst(v) = NumericConverter<tfloat32_t, float, FloatRoundStyle::round_to_nearest>{}(float(value));
          } else {
            dst(v) = NumericConverter<Target, Scale>{}(value);
          }
        } else {
          dst(v) = Target(0);
        }
      });
    } else {
      LayoutAwareConvert(src, dst);
      for_each(make_int_sequence<kValues>{}, [&](auto v) {
        if (!valid[v]) {
          dst(v) = Target(0);
        }
      });
    }
  }
};

}  // namespace hytlass::gemm::collective::detail
