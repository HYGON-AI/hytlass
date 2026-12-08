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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

// Integral offsets must have their upcast overload before composed layouts.
#include "hute/swizzle.hpp"

#include "../../common/helper.h"
#include "../device/moe_gemm_universal_adapter.h"
#include "../kernel/moe_gemm_kernel.hpp"
#include "hytlass/util/device_memory.h"
#include "hytlass/util/reference/device/tensor_fill.h"
#include "moe_example_options.hpp"
#include "moe_verification.hpp"
#include "moe_input_metadata.hpp"
#include "packed_moe_weight.hpp"

namespace hytlass::example::moe::utils {

struct Result {
  double runtime_ms = 0, pack_ms = 0, gflops = 0;
  Status status = Status::kSuccess;
  hipError_t error = hipSuccess;
  bool passed = false;
};

inline int print_result(Result const& result) {
  std::printf("PackedB time: %.6g ms\n", result.pack_ms);
  std::printf("Runtime: %.6g ms\n", result.runtime_ms);
  std::printf("GFLOPs: %.6g GFLOP/s\n", result.gflops);
  if (result.status == Status::kSuccess && result.error == hipSuccess) {
    std::printf("Reference check: %s\n", result.passed ? "PASS" : "FAIL");
  } else {
    std::fprintf(stderr, "MoE GEMM error: status=%d, hip_error=%d\n",
                 static_cast<int>(result.status), static_cast<int>(result.error));
  }
  return result.passed ? 0 : 1;
}

template <class Gemm, class BLayout>
struct ExampleState {
  using Kernel = typename Gemm::GemmKernel;
  using Mainloop = typename Kernel::CollectiveMainloop;
  using Epilogue = typename Kernel::CollectiveEpilogue;
  using Shape = typename Kernel::ProblemShape;
  using Input = typename Mainloop::ElementA;
  using Output = typename Epilogue::ElementD;
  using ElementC = typename Epilogue::ElementC;
  using Source = std::conditional_t<std::is_void_v<ElementC>, Output, ElementC>;
  using Fusion = typename Epilogue::FusionOperation;
  static constexpr bool kInt8 = std::is_same_v<Input, int8_t>;
  static constexpr bool kMasked = is_masked_moe_problem_shape_v<Shape>;
  static constexpr auto kFusion = reference::ReferenceFusionKind<Fusion>::value;
  static constexpr bool kLinear = kFusion == reference::ReferenceFusion::Linear;
  static constexpr auto kOrder =
      kLinear ? reference::ScaleOrder::LinearCombination
      : kFusion == reference::ReferenceFusion::RowAlpha
          ? reference::ScaleOrder::RowAlphaThenColumn
          : reference::ScaleOrder::RowThenColumn;

  InputMetadata metadata;
  int64_t lda = 0;
  typename Mainloop::StrideB physical_b{};
  hytlass::DeviceAllocation<Input> a, b, packed_b;
  hytlass::DeviceAllocation<Source> c;
  hytlass::DeviceAllocation<Output> d;
  hytlass::DeviceAllocation<float> row_scale, channel_scale;
  hytlass::DeviceAllocation<int32_t> counts, row_map;
  hytlass::DeviceAllocation<int64_t> offsets;
  hytlass::DeviceAllocation<uint8_t> workspace;
  std::vector<Input> host_a, host_b;
  std::vector<Source> host_c;
  std::vector<float> host_row_scale, host_channel_scale;
  hipStream_t stream = nullptr;

  ExampleState() = default;
  ExampleState(ExampleState const&) = delete;
  ExampleState& operator=(ExampleState const&) = delete;
  ~ExampleState() noexcept {
    if (stream) hipStreamDestroy(stream);
  }

  void allocate(Options const& options) {
    // The example caller chooses a 16-byte A row pitch independently of
    // the output protocol. This does not pad the row capacity.
    lda = (int64_t(options.k) + 15) / 16 * 16;
    auto a_count = detail::allocation_elements<Input>({metadata.storage_rows, lda});
    auto b_count = detail::allocation_elements<Input>({options.experts, options.n, options.k});
    auto d_count = detail::allocation_elements<Output>({metadata.storage_rows, options.n});
    auto row_count =
        detail::allocation_elements<float>({metadata.storage_rows});
    auto channel_count = detail::allocation_elements<float>({options.experts, options.n});
    uint64_t packed_bytes = 0;
    if constexpr (Mainloop::PhysicalB::Packed) {
      HIP_CHECK(PackedMoeWeight<BLayout>::packed_size(
          options.experts, options.n, options.k, physical_b, packed_bytes));
      if (packed_bytes % sizeof(Input) ||
          packed_bytes > uint64_t(std::numeric_limits<ptrdiff_t>::max()))
        throw std::overflow_error("Packed MoE allocation exceeds pointer range");
    } else {
      physical_b = {options.k, hute::_1{}, int64_t(options.n) * options.k};
    }
    // All size/byte products have been checked before the first allocation.
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (a_count) a.reset(a_count);
    b.reset(b_count);
    if (d_count) d.reset(d_count);
    if constexpr (kLinear) {
      if (options.beta != 0 && d_count)
        c.reset(detail::allocation_elements<Source>({metadata.storage_rows, options.n}));
    }
    if (row_count) row_scale.reset(row_count);
    channel_scale.reset(channel_count);
    counts.reset(metadata.counts.size());
    counts.copy_from_host(metadata.counts.data());
    if constexpr (!kMasked) {
      offsets.reset(metadata.offsets.size());
      offsets.copy_from_host(metadata.offsets.data());
      if (!metadata.row_map.empty()) row_map.reset(metadata.row_map.size());
      if (row_map.size()) row_map.copy_from_host(metadata.row_map.data());
    }
    if constexpr (Mainloop::PhysicalB::Packed) {
      if (packed_bytes) packed_b.reset(size_t(packed_bytes / sizeof(Input)));
    }
  }

  void fill(Options const& options) {
    // Logical inputs depend on seed, expert and operand, not physical row
    // padding or the chosen TileShape. Retire prior stream users before the
    // synchronous Host copies.
    HIP_CHECK(hipStreamSynchronize(stream));
    host_a.assign(a.size(), Input(0));
    host_b.resize(b.size());
    host_row_scale.assign(row_scale.size(), 0.f);
    host_channel_scale.resize(channel_scale.size());
    std::vector<Source> source(c.size(), Source(0));
    auto random_for = [&](int expert, uint32_t operand) {
      std::seed_seq seed{uint32_t(options.seed), uint32_t(expert), operand};
      return std::mt19937(seed);
    };
    auto input_value = [](auto& random) {
      if constexpr (kInt8) return Input(int(random() % 256) - 128);
      else return Input(int(random() % 5) - 2);
    };
    auto scale_value = [](auto& random) {
      if constexpr (kInt8) return .375f + float(random() % 127) / 256.f;
      else return float(1 + random() % 4) / 8.f;
    };
    for (int e = 0; e < options.experts; ++e) {
      auto a_random = random_for(e, 0);
      auto b_random = random_for(e, 1);
      auto row_random = random_for(e, 2);
      auto column_random = random_for(e, 3);
      auto c_random = random_for(e, 4);
      for (int64_t row = 0; row < metadata.counts[e]; ++row) {
        size_t const physical_row = size_t(metadata.offsets[e] + row);
        for (int k = 0; k < options.k; ++k)
          host_a[physical_row * size_t(lda) + k] = input_value(a_random);
        host_row_scale[physical_row] = scale_value(row_random);
        if (c.size())
          for (int n = 0; n < options.n; ++n)
            source[physical_row * size_t(options.n) + n] =
                Source(float(1 + c_random() % 4) / 8.f);
      }
      size_t const b_first = size_t(e) * options.n * options.k;
      for (size_t i = 0; i < size_t(options.n) * options.k; ++i)
        host_b[b_first + i] = input_value(b_random);
      for (int n = 0; n < options.n; ++n)
        host_channel_scale[size_t(e) * options.n + n] = scale_value(column_random);
    }
    if (a.size()) a.copy_from_host(host_a.data());
    b.copy_from_host(host_b.data());
    if (row_scale.size()) row_scale.copy_from_host(host_row_scale.data());
    channel_scale.copy_from_host(host_channel_scale.data());
    if (c.size()) c.copy_from_host(source.data());
    if constexpr (kInt8 && kLinear) host_c = std::move(source);
  }

  double pack(Options const& options) {
    if constexpr (Mainloop::PhysicalB::Packed) {
      GpuTimer timer;
      timer.start(stream);
      HIP_CHECK(PackedMoeWeight<BLayout>::pack(b.get(), packed_b.get(),
                                               options.experts, options.n,
                                               options.k, stream));
      timer.stop();
      return timer.elapsed_millis();
    }
    return 0;
  }

  bool verify(Options const& options) const {
    if constexpr (kInt8) {
      return reference::verify_int8<kFusion, Source, Output>(
          metadata, options.n, options.k, host_a, host_b, host_c, host_row_scale,
          host_channel_scale, d.get(), options.alpha, options.beta, lda, kMasked);
    } else {
      return reference::verify<kOrder>(metadata, options.n, options.k, lda,
                                       a.get(), b.get(), c.get(), d.get(),
                                       row_scale.get(), channel_scale.get(),
                                       options.alpha, options.beta);
    }
  }
};

template <class Gemm, class BLayout>
auto args_from_options(ExampleState<Gemm, BLayout> const& state,
                       Options const& options) {
  using State = ExampleState<Gemm, BLayout>;
  using Mainloop = typename State::Mainloop;
  typename Gemm::Arguments args{};
  args.problem_shape = make_problem_shape<typename State::Shape>(
      options.experts, options.n, options.k, state.counts.get(), state.metadata,
      state.offsets.get(), state.row_map.get());
  int64_t pitch = State::kMasked ? state.metadata.capacity : 0;
  args.mainloop = {
      state.a.get(),
      {state.lda, hute::_1{}, pitch * state.lda},
      Mainloop::PhysicalB::Packed ? state.packed_b.get() : state.b.get(),
      state.physical_b};
  args.epilogue.ptr_D = state.d.get();
  args.epilogue.dD = {options.n, hute::_1{}, pitch * options.n};
  args.epilogue.thread.ptr_row = state.row_scale.get();
  args.epilogue.thread.dRow = {1, pitch};
  args.epilogue.thread.ptr_channel = state.channel_scale.get();
  using Channel = hute::remove_cvref_t<decltype(hute::get<0>(
      args.epilogue.thread.dChannel))>;
  args.epilogue.thread.dChannel = {Channel{}, options.n};
  if constexpr (std::is_integral_v<Channel>)
    hute::get<0>(args.epilogue.thread.dChannel) = 1;
  if constexpr (State::kFusion == reference::ReferenceFusion::RowAlpha)
    args.epilogue.thread.alpha = options.alpha;
  if constexpr (State::kLinear) {
    args.epilogue.ptr_C = state.c.get();
    args.epilogue.dC = {options.n, hute::_1{}, pitch * options.n};
    args.epilogue.thread.alpha = options.alpha;
    args.epilogue.thread.beta = options.beta;
  }
  // hw_info may remain empty; the Kernel owns optional device-query lowering.
  return args;
}

template <class Gemm, class BLayout>
Result run(Options const& options) {
  Result result;
  using State = ExampleState<Gemm, BLayout>;
  if (!options.valid() ||
      (State::kFusion == reference::ReferenceFusion::Ordered &&
       options.alpha != 1.f) ||
      (!State::kLinear && options.beta != 0.f)) {
    result.status = Status::kErrorInvalidProblem;
    return result;
  }
  try {
    State state;
    result.status = make_input_metadata<Gemm>(options, state.metadata);
    if (result.status != Status::kSuccess) return result;
    std::printf("MoE GEMM (%s): experts=%zu, m_counts=[",
                State::kMasked ? "Masked" : "Contiguous",
                state.metadata.counts.size());
    for (size_t expert = 0; expert < state.metadata.counts.size(); ++expert) {
      std::printf("%s%d", expert == 0 ? "" : ", ",
                  static_cast<int>(state.metadata.counts[expert]));
    }
    std::printf("], N=%d, K=%d\n", options.n, options.k);
    std::fflush(stdout);
    state.allocate(options);
    state.fill(options);
    result.pack_ms = state.pack(options);
    HIP_CHECK(hipStreamSynchronize(state.stream));
    auto args = args_from_options(state, options);
    result.status = Gemm::can_implement(args);
    if (result.status != Status::kSuccess) return result;
    size_t bytes = Gemm::get_workspace_size(args);
    if (bytes == std::numeric_limits<size_t>::max()) {
      result.status = Status::kErrorNotSupported;
      return result;
    }
    if (bytes) state.workspace.reset(bytes);
    Gemm gemm;
    // initialize starts one generation outside timing; repeated Params runs do
    // not reset it.
    result.status = gemm.initialize(args, state.workspace.get(), state.stream);
    if (result.status != Status::kSuccess) return result;
    auto launch = [&] {
      result.status = gemm.run(state.stream);
      return result.status == Status::kSuccess;
    };
    if (!launch()) return result;
    HIP_CHECK(hipStreamSynchronize(state.stream));
    if (!state.verify(options)) return result;
    // Empty problems still execute the correctness contract but have no useful
    // timing ratio.
    if (!state.metadata.valid_rows) {
      result.passed = true;
      return result;
    }
    for (int i = 0; i < options.warmup; ++i)
      if (!launch()) return result;
    GpuTimer timer;
    timer.start(state.stream);
    for (int i = 0; i < options.iterations; ++i)
      if (!launch()) return result;
    timer.stop();
    double elapsed = timer.elapsed_millis();
    if (!(elapsed > 0) || !std::isfinite(elapsed)) {
      result.status = Status::kErrorInternal;
      return result;
    }
    result.runtime_ms = elapsed / options.iterations;
    result.gflops = 2.0 * double(state.metadata.valid_rows) * options.n *
                    options.k / (result.runtime_ms * 1.e6);
    HIP_CHECK(hipStreamSynchronize(state.stream));
    result.passed = state.verify(options);
  } catch (hytlass::hip_exception const& error) {
    result.error = error.hipError();
  } catch (std::overflow_error const&) {
    result.status = Status::kErrorNotSupported;
  } catch (std::bad_alloc const&) {
    result.status = Status::kErrorInternal;
  }
  if (!result.passed) result.runtime_ms = result.gflops = 0;
  return result;
}

}  // namespace hytlass::example::moe::utils
