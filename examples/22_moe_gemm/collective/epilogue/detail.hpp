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
#include "../../moe_problem_shape.hpp"
#include "../fusion_operation.hpp"
#include "../packet_width.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/tensor.hpp"
#include "hytlass/array.h"
#include "hytlass/detail/layout.hpp"

namespace hytlass::example::moe::detail {

// Host address arithmetic only. Allocation ownership remains with the caller.
template <class T>
bool address_span_fits(T const* ptr, uint64_t rows, uint64_t stride,
                       uint64_t width, uint64_t pitch = 0,
                       uint64_t repeats = 0) {
  if (!rows || !width) return true;
  uint64_t const limit =
      uint64_t(std::numeric_limits<int64_t>::max()) / sizeof(T);
  if (width > limit || (rows > 1 && stride > (limit - width) / (rows - 1)))
    return false;
  uint64_t const span = (rows - 1) * stride + width;
  if (repeats && pitch > (limit - span) / repeats) return false;
  uint64_t const total = span + pitch * repeats;
  return total <=
         (std::numeric_limits<uintptr_t>::max() - uintptr_t(ptr)) / sizeof(T);
}

template <class Element, int Alignment, int MaxElements, int MinElements = 1>
struct OutputCopySelector {
  static constexpr int Elements =
      select_packet_elements<Element, Alignment, MinElements, MaxElements>();
  using type = hute::Copy_Atom<
      hute::UniversalCopy<hute::uint_bit_t<Elements * hute::sizeof_bits_v<Element>>>,
      Element>;
};

template <bool ReadC, class Element, int Alignment, int MaxElements>
struct SourceCopySelector {
  using type = void;
};

template <class Element, int Alignment, int MaxElements>
struct SourceCopySelector<true, Element, Alignment, MaxElements>
    : OutputCopySelector<Element, Alignment, MaxElements> {};

// Normalize a disabled C slot before instantiating the stride and atoms.
template <class Fusion, class ElementC, class LayoutC, int AlignmentC,
          class ElementD, class LayoutD, int AlignmentD, int MaxElements,
          int MinD = 1>
struct EpilogueCopyBinding {
  static_assert(!Fusion::IsSourceSupported ||
                    (!hute::is_void_v<ElementC> && !hute::is_void_v<LayoutC>),
                "Source-reading fusion requires an element and layout for C.");
  using SourceElement = hute::conditional_t<hute::is_void_v<ElementC>, ElementD, ElementC>;
  using SourceLayout = hute::conditional_t<hute::is_void_v<LayoutC>, LayoutD, LayoutC>;
  using StrideC = hytlass::detail::TagToStrideC_t<SourceLayout>;
  using StrideD = hytlass::detail::TagToStrideC_t<LayoutD>;
  using CopyAtomR2G = typename OutputCopySelector<
      ElementD, AlignmentD, MaxElements, MinD>::type;
  using CopyAtomG2R = typename SourceCopySelector<
      Fusion::IsSourceSupported, SourceElement, AlignmentC, MaxElements>::type;
};

template <class Atom>
inline constexpr int source_packet_width_v = [] {
  if constexpr (hute::is_void_v<Atom>) return 1;
  else return Atom::NumValSrc;
}();

template <class Atom, class Element, int MaxElements>
constexpr bool is_output_packet() {
  using namespace hute;
  if constexpr (is_void_v<Atom> || is_void_v<Element>) {
    return false;
  } else {
    constexpr int width = Atom::NumValSrc;
    using Src = typename Atom::ValLayoutSrc;
    using Dst = typename Atom::ValLayoutDst;
    using Thr = typename Atom::ThrID;
    if constexpr (width <= 0 || width > MaxElements || !has_single_bit(unsigned(width)) ||
                  width * sizeof_bits_v<Element> > 128 || Atom::NumValDst != width ||
                  size(Thr{}) != 1 || size<0>(Src{}) != 1 || size<0>(Dst{}) != 1) {
      return false;
    } else {
      if (Thr{}(_0{}) != 0) return false;
      for (int value = 0; value < width; ++value) {
        auto coord = make_coord(_0{}, value);
        if (Src{}(coord) != value || Dst{}(coord) != value) return false;
      }
      return true;
    }
  }
}

template <int Width, class Problem, class Element, class Stride>
bool output_packet_aligned(Problem const& problem, Element* ptr, Stride const& stride) {
  using namespace hute;
  return problem.n % Width == 0 &&
         uintptr_t(ptr) % (Width * sizeof(Element)) == 0 &&
         (problem.maximum_capacity() <= 1 || get<0>(stride) % Width == 0) &&
         (!is_masked_problem_v<Problem> || problem.groups() == 1 || get<2>(stride) % Width == 0);
}

template <class ChannelStride, class ElementScale = float>
struct RowColumnScaleArguments {
  using ScaleElement = ElementScale;
  ScaleElement const* ptr_row = nullptr;
  hute::Stride<int64_t, int64_t> dRow{};
  ScaleElement const* ptr_channel = nullptr;
  ChannelStride dChannel{};
};

template <class ChannelStride, class ElementScale = float>
struct LinearRowColumnScaleArguments : RowColumnScaleArguments<ChannelStride, ElementScale> {
  float alpha = 1.0f;
  float beta = 0.0f;
};

template <class ChannelStride, class ElementScale = float>
struct RowAlphaColumnScaleArguments : RowColumnScaleArguments<ChannelStride, ElementScale> {
  float alpha = 1.0f;
};

template <class Problem, class Scale>
hytlass::Status can_implement_scales(Problem const& problem,
                                     Scale const& scale) {
  using hute::get;
  if (!problem.total_valid_rows) return hytlass::Status::kSuccess;
  constexpr bool masked = is_masked_problem_v<Problem>;
  if (!scale.ptr_row || !scale.ptr_channel || get<0>(scale.dRow) < 0 ||
      (masked && get<1>(scale.dRow) < 0) || get<0>(scale.dChannel) < 0 ||
      get<1>(scale.dChannel) < 0)
    return hytlass::Status::kErrorInvalidProblem;
  using ElementScale = typename Scale::ScaleElement;
  if (uintptr_t(scale.ptr_row) % alignof(ElementScale) ||
      uintptr_t(scale.ptr_channel) % alignof(ElementScale))
    return hytlass::Status::kErrorMisalignedOperand;
  uint64_t const experts = uint64_t(problem.groups() - 1);
  if (!address_span_fits(
          scale.ptr_row, problem.maximum_capacity(), get<0>(scale.dRow), 1,
          masked ? uint64_t(get<1>(scale.dRow)) : 0, masked ? experts : 0) ||
      !address_span_fits(scale.ptr_channel, problem.n, get<0>(scale.dChannel),
                         1, get<1>(scale.dChannel), experts))
    return hytlass::Status::kErrorNotSupported;
  return hytlass::Status::kSuccess;
}

template <class Problem, class Scale>
HUTE_HOST_DEVICE void normalize_scales(Scale& scale) {
  if constexpr (is_contiguous_problem_v<Problem>)
    hute::get<1>(scale.dRow) = 0;
}

template <class Problem, class Scale>
HUTE_DEVICE void bind_scales(Scale& bound, Scale const& params,
                             kernel::WorkTile const& work) {
  using hute::get;
  if constexpr (is_masked_problem_v<Problem>)
    bound.ptr_row = params.ptr_row + int64_t(work.expert) * get<1>(params.dRow);
  else
    bound.ptr_row = params.ptr_row + work.row_origin * get<0>(params.dRow);
  bound.ptr_channel =
      params.ptr_channel + int64_t(work.expert) * get<1>(params.dChannel);
}

HUTE_DEVICE float load_global_scale(float const* ptr) {
  using namespace hute;
  auto src = make_tensor(make_gmem_ptr(ptr), Layout<_1>{});
  auto dst = make_tensor<float>(Layout<_1>{});
  copy(Copy_Atom<UniversalCopy<float>, float>{}, src, dst);
  return dst(_0{});
}

template <class Fragment>
HUTE_DEVICE void load_global_channel_packet(float const* ptr, Fragment&& dst) {
  using namespace hute;
  auto src = make_tensor(make_gmem_ptr(ptr), Layout<_4>{});
  copy(Copy_Atom<UniversalCopy<uint128_t>, float>{}, src, dst);
}

// Assign each scale slot to the same thread in the preload and the LDS stage.
template <int BM, int BN, class TiledMma>
struct LdsScaleTile {
  static constexpr int Threads = decltype(hute::size(TiledMma{}))::value;
  static constexpr int ScalesPerThread = (BM + BN + Threads - 1) / Threads;
  using Fragment = hute::array<float, ScalesPerThread>;

  template <class Params, class BlockCoord, class Residue>
  HUTE_DEVICE static void load(Params const& params, BlockCoord blk_coord_mnkl,
                               Residue residue_mnk, int thread_idx, Fragment& tSrScale_) {
    using namespace hute;
    int64_t const m_offset = int64_t(get<0>(blk_coord_mnkl)) * BM;
    int64_t const n_offset = int64_t(get<1>(blk_coord_mnkl)) * BN;
    Copy_Atom<UniversalCopy<float>, float> copy_atom_scale;
    for_each(make_seq<ScalesPerThread>{}, [&](auto j) {
      int const i = thread_idx + int(j) * Threads;
      auto tSrScale = make_tensor(make_rmem_ptr(&tSrScale_[j]), Layout<_1>{});
      tSrScale(0) = 0;
      if (i < BM) {
        if (i < get<0>(residue_mnk))
          copy(
              copy_atom_scale,
              make_tensor(make_gmem_ptr(params.ptr_row +
                                        (m_offset + i) * get<0>(params.dRow)),
                          Layout<_1>{}),
              tSrScale);
      } else if (i < BM + BN && i - BM < get<1>(residue_mnk)) {
        copy(copy_atom_scale,
             make_tensor(
                 make_gmem_ptr(params.ptr_channel +
                               (n_offset + i - BM) * get<0>(params.dChannel)),
                 Layout<_1>{}),
             tSrScale);
      }
    });
  }

  HUTE_DEVICE static auto stage(
      float* scales, Fragment const& tSrScale, int thread_idx) {
    using namespace hute;
    auto sScale = make_tensor(make_smem_ptr(scales), Layout<Int<BM + BN>>{});
    Copy_Atom<UniversalCopy<float>, float> copy_atom_scale;
    for_each(make_seq<ScalesPerThread>{}, [&](auto j) {
      int const i = thread_idx + int(j) * Threads;
      if (i < BM + BN)
        copy(copy_atom_scale,
             make_tensor(make_rmem_ptr(&tSrScale[j]), Layout<_1>{}),
             make_tensor(sScale.data() + i, Layout<_1>{}));
    });
    __syncthreads();
    return sScale;
  }
};

template <class TiledMma, int BM, int BN>
constexpr auto mma_output_coordinates() {
  return TiledMma{}.thrfrg_C(
      hute::make_identity_layout(hute::Shape<hute::Int<BM>, hute::Int<BN>>{}));
}

template <int Axis, int BM, int BN, class Layout>
constexpr auto project_output_axis(Layout const& layout) {
  using namespace hute;
  using Projection = conditional_t<Axis == 0, Stride<_1, _0>, Stride<_0, _1>>;
  return composition(make_layout(Shape<Int<BM>, Int<BN>>{}, Projection{}),
                     layout);
}

template <int Axis, class TiledMma, int BM, int BN>
constexpr auto mma_output_fragment_axis() {
  using namespace hute;
  auto values = project_output_axis<Axis, BM, BN>(
      get<1>(mma_output_coordinates<TiledMma, BM, BN>()));
  return make_layout(get<0>(values), get<1, 0>(values), get<1, 1>(values));
}

template <class TiledMma, int BM, int BN>
constexpr bool row_scale_reusable() {
  using namespace hute;
  auto rows = mma_output_fragment_axis<0, TiledMma, BM, BN>();
  return cosize(rows(_, _0{}, _0{})) == 1 && cosize(rows(_0{}, _0{}, _)) == 1;
}

template <class TiledMma, int BM, int BN>
constexpr bool channel_scale_reusable() {
  using namespace hute;
  auto columns = mma_output_fragment_axis<1, TiledMma, BM, BN>();
  return cosize(columns(_0{}, _, _0{})) == 1;
}

template <class TiledMma, int BM, int BN>
constexpr int n_contiguous_values() {
  using namespace hute;
  auto rows = get<0>(mma_output_fragment_axis<0, TiledMma, BM, BN>());
  auto columns = get<0>(mma_output_fragment_axis<1, TiledMma, BM, BN>());
  if constexpr (cosize(decltype(rows){}) == 1)
    return decltype(max_common_vector(columns,
                                      make_layout(columns.shape())))::value;
  else
    return 1;
}

template <class TiledMma, int BM, int BN, int Width = 4>
constexpr bool transaction_columns_aligned() {
  using namespace hute;
  if constexpr (Width == 1) {
    return true;
  } else {
    constexpr auto columns = mma_output_fragment_axis<1, TiledMma, BM, BN>();
    constexpr auto rows = mma_output_fragment_axis<0, TiledMma, BM, BN>();
    constexpr auto threads = project_output_axis<1, BM, BN>(
        get<0>(mma_output_coordinates<TiledMma, BM, BN>()));
    if constexpr (BN % Width != 0 || size<0>(columns) % Width != 0) return false;
    for (int thread = 0; thread < size(threads); ++thread)
      if (threads(thread) % Width != 0) return false;
    for (int n = 0; n < size<2>(columns); ++n) {
      for (int m = 0; m < size<1>(columns); ++m) {
        for (int first = 0; first < size<0>(columns); first += Width) {
          int const col = columns(first, m, n);
          int const row = rows(first, m, n);
          if (col % Width != 0) return false;
          for (int v = 1; v < Width; ++v)
            if (rows(first + v, m, n) != row || columns(first + v, m, n) != col + v)
              return false;
        }
      }
    }
    return true;
  }
}

// Identify the lane's two N4 parts of an aligned same-row N8. A stride
// of one denotes two consecutive N4 fragments; two denotes even/odd columns.
template <class TiledMma, int BM, int BN>
constexpr int lane_n8_column_step() {
  using namespace hute;
  constexpr auto cols = mma_output_fragment_axis<1, TiledMma, BM, BN>();
  if constexpr (size<0>(cols) != 4 || size<2>(cols) < 2 || size<2>(cols) % 2) {
    return 0;
  } else {
    constexpr auto threads = project_output_axis<1, BM, BN>(
        get<0>(mma_output_coordinates<TiledMma, BM, BN>()));
    bool aligned = true;
    for_each(flatten(threads.stride()),
             [&](auto delta) { aligned = aligned && delta % 8 == 0; });
    if (!aligned) return 0;
    int const step = cols(1, 0, 0) - cols(0, 0, 0);
    if (step != 1 && step != 2) return 0;
    int const second = step == 1 ? 4 : 1;
    for (int n = 0; n < size<2>(cols); n += 2) {
      int const origin = cols(0, 0, n);
      if (origin % 8) return 0;
      for (int v = 0; v < 4; ++v) {
        if (cols(v, 0, n) != origin + step * v ||
            cols(v, 0, n + 1) != origin + step * v + second)
          return 0;
      }
    }
    return step;
  }
}

// This check owns logical output safety, not any collective's copy width.
template <class Problem, class T, class Stride>
hytlass::Status can_implement_output(Problem const& problem, T* ptr,
                                     Stride const& stride) {
  using hute::get;
  if (!problem.total_valid_rows) return hytlass::Status::kSuccess;
  constexpr bool masked = is_masked_problem_v<Problem>;
  if (!ptr || get<0>(stride) < 0 || get<1>(stride) != 1 ||
      (problem.maximum_capacity() > 1 && get<0>(stride) < problem.n) ||
      (masked && get<2>(stride) < 0))
    return hytlass::Status::kErrorInvalidProblem;
  if (uintptr_t(ptr) % alignof(T))
    return hytlass::Status::kErrorMisalignedOperand;
  uint64_t const rows = uint64_t(problem.maximum_capacity());
  uint64_t const pitch = masked ? uint64_t(get<2>(stride)) : 0;
  uint64_t const repeats = masked ? uint64_t(problem.groups() - 1) : 0;
  if (!address_span_fits(ptr, rows, get<0>(stride), problem.n, pitch, repeats))
    return hytlass::Status::kErrorNotSupported;
  if constexpr (masked) {
    // A capacity proof is sufficient. A smaller pitch needs actual counts,
    // when supplied; without a mirror exclusivity is a caller precondition.
    uint64_t const span =
        rows ? (rows - 1) * uint64_t(get<0>(stride)) + problem.n : 0;
    if (repeats && pitch < span && problem.m_counts_host) {
      uint64_t highest_end = 0;
      auto writable_rows = [&](int32_t expert) {
        uint64_t writable = uint64_t(problem.m_counts_host[expert]);
        return writable;
      };
      for (int32_t e = 0; e < problem.groups(); ++e) {
        uint64_t const writable = writable_rows(e);
        if (!writable) continue;
        uint64_t const begin = uint64_t(e) * pitch;
        uint64_t const leading = rows > 1 ? uint64_t(get<0>(stride)) : uint64_t(problem.n);
        if (begin < highest_end) {
          // Bounding spans may overlap while actual rows occupy each other's
          // leading-stride gaps. Both experts use the same leading stride:
          // an overlap in a later row also occurs at the later expert's first
          // row and an earlier row of the first expert. Check the two nearest
          // row starts, without enumerating all physical rows or allocating.
          for (int32_t previous = 0; previous < e; ++previous) {
            uint64_t const previous_rows = writable_rows(previous);
            if (!previous_rows) continue;
            uint64_t const delta = uint64_t(e - previous) * pitch;
            uint64_t const row = delta / leading, remainder = delta % leading;
            if ((row < previous_rows && remainder < uint64_t(problem.n)) ||
                (remainder && row < previous_rows - 1 &&
                 leading - remainder < uint64_t(problem.n)))
              return hytlass::Status::kErrorInvalidProblem;
          }
        }
        uint64_t const end = begin + (writable - 1) * leading + problem.n;
        if (end > highest_end) highest_end = end;
      }
    }
  }
  return hytlass::Status::kSuccess;
}

template <class Problem, class T, class Stride>
hytlass::Status can_implement_source(Problem const& problem, T const* ptr,
                                     Stride const& stride) {
  using hute::get;
  if (!problem.total_valid_rows) return hytlass::Status::kSuccess;
  constexpr bool masked = is_masked_problem_v<Problem>;
  if (!ptr || get<0>(stride) < 0 || get<1>(stride) != 1 ||
      (masked && get<2>(stride) < 0))
    return hytlass::Status::kErrorInvalidProblem;
  if (uintptr_t(ptr) % alignof(T))
    return hytlass::Status::kErrorMisalignedOperand;
  if (!address_span_fits(
          ptr, problem.maximum_capacity(), get<0>(stride), problem.n,
          masked ? uint64_t(get<2>(stride)) : 0,
          masked ? uint64_t(problem.groups() - 1) : 0))
    return hytlass::Status::kErrorNotSupported;
  return hytlass::Status::kSuccess;
}

template <class Problem, class T, class Stride>
HUTE_DEVICE T* bind_output_matrix(T* ptr, Stride const& stride,
                                  kernel::WorkTile const& work) {
  if constexpr (is_masked_problem_v<Problem>)
    return ptr + int64_t(work.expert) * hute::get<2>(stride);
  else
    return ptr + work.row_origin * hute::get<0>(stride);
}

// Called after the two checked range proofs, and only for a live C operand.
template <class Problem, class C, class SC, class D, class SD>
hytlass::Status can_implement_source_alias(Problem const& problem, C const* c,
                                           SC const& dc, D* d, SD const& dd) {
  using hute::get;
  constexpr bool masked = is_masked_problem_v<Problem>;
  uintptr_t const cb = uintptr_t(c), db = uintptr_t(d);
  if (cb == db) {
    if (!hute::is_same_v<C, D> ||
        (problem.maximum_capacity() > 1 && get<0>(dc) != get<0>(dd)) ||
        (masked && problem.groups() > 1 && get<2>(dc) != get<2>(dd)))
      return hytlass::Status::kErrorInvalidProblem;
    return hytlass::Status::kSuccess;
  }
  uint64_t const rows = uint64_t(problem.maximum_capacity());
  if (!rows) return hytlass::Status::kSuccess;
  uint64_t const cs =
      ((rows - 1) * uint64_t(get<0>(dc)) + uint64_t(problem.n) +
       (masked ? uint64_t(problem.groups() - 1) * uint64_t(get<2>(dc)) : 0)) *
      sizeof(C);
  uint64_t const ds =
      ((rows - 1) * uint64_t(get<0>(dd)) + uint64_t(problem.n) +
       (masked ? uint64_t(problem.groups() - 1) * uint64_t(get<2>(dd)) : 0)) *
      sizeof(D);
  if (cb < db + ds && db < cb + cs)
    return hytlass::Status::kErrorInvalidProblem;
  return hytlass::Status::kSuccess;
}

// Shared records/lowering for ordered outputs. Concrete collectives own all
// transaction conditions, caches, descriptor lifetimes and synchronization.
template <class ElementD, class StrideD, class ChannelStride,
          class ThreadArguments = RowColumnScaleArguments<ChannelStride>>
struct RowColumnOutput {
  using ScaleElement = typename ThreadArguments::ScaleElement;
  struct Arguments {
    ElementD* ptr_D = nullptr;
    StrideD dD{};
    ThreadArguments thread{};
  };
  struct Params {
    ElementD* ptr_D;
    StrideD dD;
    ScaleElement const* ptr_row;
    hute::Stride<int64_t, int64_t> dRow;
    ScaleElement const* ptr_channel;
    ChannelStride dChannel;
  };
  template <class Problem>
  static constexpr bool SupportsProblemShape =
      is_masked_problem_v<Problem> || is_contiguous_problem_v<Problem>;
  template <class Problem>
  static Params to_underlying_arguments(Problem const&, Arguments const& args,
                                        void*) {
    Params p{args.ptr_D,
             args.dD,
             args.thread.ptr_row,
             args.thread.dRow,
             args.thread.ptr_channel,
             args.thread.dChannel};
    if constexpr (is_contiguous_problem_v<Problem>)
      hute::get<2>(p.dD) = 0;
    normalize_scales<Problem>(p);
    return p;
  }
  template <class Problem, class Parameters>
  HUTE_DEVICE static Parameters bind_output(Parameters const& params,
                                            kernel::WorkTile const& work) {
    Parameters bound = params;
    bound.ptr_D = bind_output_matrix<Problem>(params.ptr_D, params.dD, work);
    bind_scales<Problem>(bound, params, work);
    return bound;
  }
  template <class Problem, class OutputArguments>
  static size_t get_workspace_size(Problem const&, OutputArguments const&) {
    return 0;
  }
  template <class Problem, class OutputArguments>
  static hytlass::Status initialize_workspace(Problem const&, OutputArguments const&,
                                              void*, hipStream_t) {
    return hytlass::Status::kSuccess;
  }
};

template <class Fusion>
inline constexpr bool is_row_column_fusion_v = false;

template <class D, class Compute, class Scale, class ChannelStride>
inline constexpr bool is_row_column_fusion_v<
    collective::ScaleAccRowThenColumn<D, Compute, Scale, ChannelStride>> = true;

template <class D, class Compute, class Scale, class ChannelStride>
inline constexpr bool is_row_column_fusion_v<
    collective::ScaleAccRowAlphaThenColumn<D, Compute, Scale, ChannelStride>> =
        true;

template <class D, class Compute, class C, class Scale>
inline constexpr bool is_row_column_fusion_v<
    collective::LinCombPerRowColScale<D, Compute, C, Scale>> = true;

template <class Fusion, class StrideC, class StrideD>
struct RowColumnFusionOutput;

template <class D, class Compute, class Scale, class Channel,
          class StrideC, class StrideD>
struct RowColumnFusionOutput<
    collective::ScaleAccRowThenColumn<D, Compute, Scale, Channel>, StrideC,
    StrideD>
    : RowColumnOutput<D, StrideD, Channel, RowColumnScaleArguments<Channel, Scale>> {
  using ChannelStride = Channel;
  using Params = typename RowColumnOutput<D, StrideD, Channel,
      RowColumnScaleArguments<Channel, Scale>>::Params;

  HUTE_HOST_DEVICE static float scale(Params const&, float acc, float row,
                                      float col) {
    return collective::ScaleAccRowThenColumn<D, Compute, Scale, Channel>::
        ThreadOp::scale(acc, row, col);
  }
};

template <class D, class Compute, class Scale, class Channel,
          class StrideC, class StrideD>
struct RowColumnFusionOutput<
    collective::ScaleAccRowAlphaThenColumn<D, Compute, Scale, Channel>, StrideC,
    StrideD>
    : RowColumnOutput<D, StrideD, Channel, RowAlphaColumnScaleArguments<Channel, Scale>> {
  using ChannelStride = Channel;
  using Base = RowColumnOutput<D, StrideD, Channel,
                               RowAlphaColumnScaleArguments<Channel, Scale>>;
  using Arguments = typename Base::Arguments;
  struct Params : Base::Params {
    float alpha = 1.0f;
  };

  template <class Problem>
  static Params to_underlying_arguments(Problem const& problem,
                                        Arguments const& args, void* workspace) {
    return {Base::to_underlying_arguments(problem, args, workspace),
            args.thread.alpha};
  }

  HUTE_HOST_DEVICE static float scale(Params const& params, float acc, float row,
                                      float col) {
    return collective::ScaleAccRowAlphaThenColumn<D, Compute, Scale, Channel>::
        ThreadOp::scale(acc, row, col, params.alpha);
  }
};

template <class D, class Compute, class C, class Scale, class StrideC, class StrideD>
struct RowColumnFusionOutput<
    collective::LinCombPerRowColScale<D, Compute, C, Scale>, StrideC, StrideD>
    : RowColumnOutput<D, StrideD, hute::Stride<int64_t, int64_t>> {
  using ChannelStride = hute::Stride<int64_t, int64_t>;
  struct Arguments {
    C const* ptr_C = nullptr;
    StrideC dC{};
    D* ptr_D = nullptr;
    StrideD dD{};
    LinearRowColumnScaleArguments<ChannelStride, Scale> thread{};
  };
  struct Params {
    C const* ptr_C;
    StrideC dC;
    D* ptr_D;
    StrideD dD;
    Scale const* ptr_row;
    hute::Stride<int64_t, int64_t> dRow;
    Scale const* ptr_channel;
    ChannelStride dChannel;
    float alpha;
    float beta;
  };

  template <class CopyAtomG2R, class Problem>
  static hytlass::Status can_implement_source(Problem const& problem,
                                              Arguments const& args) {
    if (args.thread.beta == 0 || !problem.total_valid_rows)
      return hytlass::Status::kSuccess;
    auto status = detail::can_implement_source(problem, args.ptr_C, args.dC);
    if (status != hytlass::Status::kSuccess) return status;
    if (!output_packet_aligned<CopyAtomG2R::NumValSrc>(problem, args.ptr_C, args.dC))
      return hytlass::Status::kErrorMisalignedOperand;
    return can_implement_source_alias(problem, args.ptr_C, args.dC,
                                       args.ptr_D, args.dD);
  }

  template <class Problem>
  static Params to_underlying_arguments(Problem const&, Arguments const& args,
                                        void*) {
    Params params{args.ptr_C, args.dC, args.ptr_D, args.dD, args.thread.ptr_row,
                  args.thread.dRow, args.thread.ptr_channel, args.thread.dChannel,
                  args.thread.alpha, args.thread.beta};
    if constexpr (is_contiguous_problem_v<Problem>) {
      hute::get<2>(params.dC) = 0;
      hute::get<2>(params.dD) = 0;
    }
    normalize_scales<Problem>(params);
    return params;
  }

  template <class Problem>
  HUTE_DEVICE static Params bind_output(Params const& params,
                                        kernel::WorkTile const& work) {
    Params bound = params;
    bound.ptr_D = bind_output_matrix<Problem>(params.ptr_D, params.dD, work);
    bind_scales<Problem>(bound, params, work);
    bound.ptr_C = nullptr;
    if (params.beta != 0 && work.valid_rows > 0)
      bound.ptr_C = bind_output_matrix<Problem>(params.ptr_C, params.dC, work);
    return bound;
  }

  HUTE_HOST_DEVICE static float scale(Params const& params, float acc, float row,
                                      float col) {
    return collective::LinCombPerRowColScale<D, Compute, C, Scale>::ThreadOp::
        scale(acc, row, col, params.alpha);
  }

  // Remaining columns are relative to the first element of this same-row group.
  // The caller proves the group's origin alignment and the row predicate.
  template <class CopyAtomG2R, int Group>
  HUTE_DEVICE static auto load_source(Params const& params, int64_t row, int64_t col,
                                      int columns_left, bool valid_row = true) {
    using namespace hute;
    constexpr int Width = CopyAtomG2R::NumValSrc;
    static_assert(Group % Width == 0);
    auto result = make_tensor<C>(Layout<Int<Group>>{});
    if (params.beta != 0 && valid_row) {
      auto packets = logical_divide(result, Layout<Int<Width>>{});
      for_each(make_seq<Group / Width>{}, [&](auto packet) {
        constexpr int offset = decltype(packet)::value * Width;
        auto rC = packets(_, packet);
        if (offset < columns_left) {
          auto gC = make_tensor(make_gmem_ptr(params.ptr_C + row * get<0>(params.dC) + col + offset),
                                Layout<Int<Width>>{});
          copy(CopyAtomG2R{}, gC, rC);
        } else {
          clear(rC);
        }
      });
    } else {
      clear(result);
    }
    return result;
  }

  HUTE_HOST_DEVICE static float add_source(Params const& params, float value, C source) {
    return collective::LinCombPerRowColScale<D, Compute, C, Scale>::ThreadOp::
        add_source(value, params.beta, float(source));
  }
};

// The execution schedule owns scale loading and synchronization. These
// collectives share the same C/D bindings, lowering, and ordinary checks.
template <class Fusion, class StrideC, class StrideD,
          class CopyAtomG2R, class CopyAtomR2G>
struct RowColumnEpilogue : RowColumnFusionOutput<Fusion, StrideC, StrideD> {
  using Binding = RowColumnFusionOutput<Fusion, StrideC, StrideD>;
  using Arguments = typename Binding::Arguments;

  template <class Problem>
  static hytlass::Status can_implement(Problem const& problem,
                                      Arguments const& args) {
    auto status = can_implement_output(problem, args.ptr_D, args.dD);
    if (status != hytlass::Status::kSuccess) return status;
    status = can_implement_scales(problem, args.thread);
    if (status != hytlass::Status::kSuccess || !problem.total_valid_rows)
      return status;
    if (!output_packet_aligned<CopyAtomR2G::NumValDst>(problem, args.ptr_D, args.dD))
      return hytlass::Status::kErrorMisalignedOperand;
    if constexpr (Fusion::HasBeta)
      return Binding::template can_implement_source<CopyAtomG2R>(problem, args);
    return hytlass::Status::kSuccess;
  }
};

// The caller establishes a live row and first column. Split a same-row
// fragment using the exact transaction received from the Builder.
template <int Elements, class CopyAtom, class Fragment, class Destination>
HUTE_DEVICE void store_output_packets(Fragment const& src, Destination& dst,
                                      int columns_left) {
  using namespace hute;
  constexpr int Width = CopyAtom::NumValDst;
  static_assert(Elements % Width == 0);
  if constexpr (Elements == Width) {
    copy(CopyAtom{}, src, dst);
  } else {
    auto src_packets = logical_divide(src, Layout<Int<Width>>{});
    auto dst_packets = logical_divide(dst, Layout<Int<Width>>{});
    for_each(make_seq<Elements / Width>{}, [&](auto packet) {
      if (int(packet) * Width < columns_left)
        copy(CopyAtom{}, src_packets(_, packet), dst_packets(_, packet));
    });
  }
}

template <class Fusion, class Binding, class Source, class First, class Second,
          class Fragment>
HUTE_DEVICE void write_scaled_pair(typename Binding::Params const& params,
                                   hytlass::Array<float, 2> values,
                                   Source const& source, First first, Second second,
                                   Fragment& dst) {
  if constexpr (Fusion::IsSourceSupported) {
    if (params.beta != 0) {
      values[0] = Binding::add_source(params, values[0], source(first));
      values[1] = Binding::add_source(params, values[1], source(second));
    }
  }
  auto converted = Fusion::ThreadOp::convert_pair(values);
  dst(first) = converted[0];
  dst(second) = converted[1];
}

// The schedule owns the pair mapping, scale source and row predicate. This
// writeback consumes a single ordered group of adjacent columns of one row.
template <int Elements, class Fusion, class Binding, class CopyAtomG2R,
          class CopyAtomR2G, class RowIsValid, class ScalePair,
          class MakeDestination>
HUTE_DEVICE void write_scaled_output(typename Binding::Params const& params,
                                     int64_t row, int64_t col, int columns_left,
                                     RowIsValid valid_row, ScalePair&& scale_pair,
                                     MakeDestination&& make_destination) {
  using namespace hute;
  static_assert(Elements % 2 == 0);
  auto output = make_tensor<typename Fusion::ElementOutput>(Layout<Int<Elements>>{});
  auto source = [&] {
    if constexpr (Fusion::IsSourceSupported)
      return Binding::template load_source<CopyAtomG2R, Elements>(
          params, row, col, columns_left, valid_row);
    else
      return make_tuple();
  }();
  for_each(make_seq<Elements / 2>{}, [&](auto pair) {
    auto first = pair * _2{};
    auto second = first + _1{};
    write_scaled_pair<Fusion, Binding>(params, scale_pair(pair), source,
                                      first, second, output);
  });
  auto store = [&] {
    auto destination = make_destination();
    store_output_packets<Elements, CopyAtomR2G>(output, destination, columns_left);
  };
  if constexpr (is_same_v<RowIsValid, true_type>)
    store();
  else if (valid_row && columns_left > 0)
    store();
}

}  // namespace hytlass::example::moe::detail
