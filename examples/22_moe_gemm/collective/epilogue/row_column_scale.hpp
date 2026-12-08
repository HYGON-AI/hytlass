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

#include <cmath>
#include "hytlass/numeric_conversion.h"
#include "hute/layout.hpp"

namespace hytlass::example::moe::collective {
namespace detail {

template <class ElementOutput, class ElementCompute, class ScaleElement>
struct RowColumnOutputConversion {
  static constexpr bool kSupportedTypes = hute::is_same_v<ElementCompute, float> &&
      hute::is_same_v<ScaleElement, float>;
  static_assert(kSupportedTypes, "MoE row/column arithmetic requires FP32 compute and scale.");
  HUTE_HOST_DEVICE static hytlass::Array<ElementOutput, 2> convert_pair(
      hytlass::Array<float, 2> const& values) {
    if constexpr (hute::is_same_v<ElementOutput, hute::half_t>) {
      hytlass::Array<ElementOutput, 2> output;
      output[0] = hytlass::NumericConverter<ElementOutput, float>{}(values[0]);
      output[1] = hytlass::NumericConverter<ElementOutput, float>{}(values[1]);
      return output;
    } else {
      return hytlass::NumericArrayConverter<ElementOutput, float, 2>{}(values);
    }
  }
};

template <class ElementOutput, class ElementCompute = float, class ScaleElement = float>
struct LinearRowColumnOp : RowColumnOutputConversion<ElementOutput, ElementCompute, ScaleElement> {
  HUTE_HOST_DEVICE static float scale(float accumulator, float row,
                                      float column, float alpha = 1.0f) {
    float const scaled = accumulator * (row * column);
    return alpha * scaled;
  }

  // Two independent values with the same per-element operation order as
  // scale(). The device form lets the compiler issue packed FP32 multiplies.
  HUTE_HOST_DEVICE static void scale_pair(
      float accumulator0, float accumulator1, float row0, float row1,
      float column0, float column1, float alpha, float& value0,
      float& value1) {
#if defined(__HIP_DEVICE_COMPILE__)
    // The per-value row*column products stay scalar: they usually share one
    // row scale, and pairing a repeated operand is not register-neutral.
    using Pair = float __attribute__((ext_vector_type(2)));
    float const scale0 = row0 * column0;
    float const scale1 = row1 * column1;
    Pair const scaled = Pair{accumulator0, accumulator1} * Pair{scale0, scale1};
    Pair const value = Pair{alpha, alpha} * scaled;
    value0 = value.x;
    value1 = value.y;
#else
    value0 = scale(accumulator0, row0, column0, alpha);
    value1 = scale(accumulator1, row1, column1, alpha);
#endif
  }

  HUTE_HOST_DEVICE static float add_source(float scaled, float beta,
                                           float source) {
    return ::fmaf(beta, source, scaled);
  }
};

template <class ElementOutput, class ElementCompute = float, class ScaleElement = float>
struct OrderedRowColumnOp : RowColumnOutputConversion<ElementOutput, ElementCompute, ScaleElement> {
  HUTE_HOST_DEVICE static float scale(float accumulator, float row,
                                      float column, float = 1.0f) {
    float const scaled = accumulator * row;
    return scaled * column;
  }
};

template <class ElementOutput, class ElementCompute = float, class ScaleElement = float>
struct RowAlphaColumnOp : RowColumnOutputConversion<ElementOutput, ElementCompute, ScaleElement> {
  template <class Value>
  HUTE_HOST_DEVICE static Value scale_with_row_factor(
      Value accumulator, Value row_factor, Value column) {
    Value const scaled = accumulator * row_factor;
    return scaled * column;
  }

  HUTE_HOST_DEVICE static float scale(float accumulator, float row,
                                      float column, float alpha = 1.0f) {
    return scale_with_row_factor(accumulator, row * alpha, column);
  }
};

}  // namespace detail
}  // namespace hytlass::example::moe::collective
