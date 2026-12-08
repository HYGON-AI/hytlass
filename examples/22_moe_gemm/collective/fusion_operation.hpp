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
#include <cmath>

#include "hytlass/epilogue/fusion/operations.hpp"
#include "epilogue/row_column_scale.hpp"
#include "hute/layout.hpp"

namespace hytlass::example::moe::collective {



// The two multiplies are ordered and alpha belongs to the row factor.
template <class ElementOutput_, class ElementCompute_,
          class ScaleElement_ = ElementCompute_,
          class ChannelStride_ = hute::Stride<hute::_1, int64_t>>
struct ScaleAccRowAlphaThenColumn
    : hytlass::epilogue::fusion::FusionOperation {
  using ElementOutput = ElementOutput_;
  using ElementCompute = ElementCompute_;
  using ScaleElement = ScaleElement_;
  // Logical (N,E) scale stride; no physical output storage is described here.
  using ChannelStride = ChannelStride_;
  using ThreadOp = detail::RowAlphaColumnOp<ElementOutput, ElementCompute, ScaleElement>;
  static constexpr bool IsSourceSupported = false;
  static constexpr bool IsPerRowScaleSupported = true;
  static constexpr bool IsPerColScaleSupported = true;
  static constexpr bool IsPerColumnScaleSupported = IsPerColScaleSupported;
  static constexpr bool HasAlpha = true;
  static constexpr bool HasBeta = false;
  static constexpr auto RoundStyle = FloatRoundStyle::round_to_nearest;
};

// LL scales in two FP32 steps before converting D, without C/alpha/beta.
template <class ElementOutput_, class ElementCompute_,
          class ScaleElement_ = ElementCompute_,
          class ChannelStride_ = hute::Stride<int64_t, int64_t>>
struct ScaleAccRowThenColumn
    : hytlass::epilogue::fusion::FusionOperation {
  using ElementOutput = ElementOutput_;
  using ElementCompute = ElementCompute_;
  using ScaleElement = ScaleElement_;
  // Logical (N,E) scale stride, including the declared expert broadcast.
  using ChannelStride = ChannelStride_;
  using ThreadOp = detail::OrderedRowColumnOp<ElementOutput, ElementCompute, ScaleElement>;
  static constexpr bool IsSourceSupported = false;
  static constexpr bool IsPerRowScaleSupported = true;
  static constexpr bool IsPerColScaleSupported = true;
  static constexpr bool IsPerColumnScaleSupported = IsPerColScaleSupported;
  static constexpr bool HasAlpha = false;
  static constexpr bool HasBeta = false;
  static constexpr auto RoundStyle = FloatRoundStyle::round_to_nearest;
};

// D = alpha * (acc * (row_scale * column_scale)) + beta * C.
// Scaling applies only to the accumulator; C is not scaled. This tag carries
// arithmetic and element types, independently of routing or memory
// resources.
template <class ElementOutput_, class ElementCompute_,
          class ElementSource_ = ElementOutput_,
          class ScaleElement_ = ElementCompute_>
struct LinCombPerRowColScale
    : hytlass::epilogue::fusion::FusionOperation {
  using ElementOutput = ElementOutput_;
  using ElementCompute = ElementCompute_;
  using ElementSource = ElementSource_;
  using ElementScalar = ElementCompute_;
  using ScaleElement = ScaleElement_;
  using ThreadOp = detail::LinearRowColumnOp<ElementOutput, ElementCompute, ScaleElement>;
  static constexpr bool IsSourceSupported = true;
  static constexpr bool IsPerRowScaleSupported = true;
  static constexpr bool IsPerColScaleSupported = true;
  static constexpr bool IsPerColumnScaleSupported = IsPerColScaleSupported;
  static constexpr bool HasAlpha = true;
  static constexpr bool HasBeta = true;
  static constexpr auto RoundStyle = FloatRoundStyle::round_to_nearest;
};


}  // namespace hytlass::example::moe::collective
