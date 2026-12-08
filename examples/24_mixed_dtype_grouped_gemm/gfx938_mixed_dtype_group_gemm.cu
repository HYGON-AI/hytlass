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

#include <cfloat>
#include <exception>

#include "grouped_mixed_dtype_utils.hpp"
#include "hytlass/epilogue/collective/default_epilogue.hpp"
#include "hytlass/epilogue/collective/default_epilogue_array.hpp"
#include "hytlass/gemm/collective/collective_builder.hpp"
#include "hytlass/gemm/device/gemm_universal_adapter.h"
#include "hytlass/gemm/kernel/gemm_universal.hpp"
#include "hytlass/util/mixed_dtype_utils.hpp"
#include "hytlass/util/packed_stride.hpp"
#include "hytlass/util/reference/device/tensor_compare.h"

namespace {

using namespace hute;
using namespace hytlass;

using ElementA = bfloat16_t;
using ElementB = float_e4m3_t;
using ElementScale = bfloat16_t;
using ElementZero = ElementScale;
using ElementC = half_t;
using ElementD = ElementC;
using ElementAccumulator = float;
using ElementCompute = float;

using LayoutA = layout::RowMajor;
using LayoutB = layout::ColumnMajor;
using LayoutC = layout::RowMajor;
using LayoutD = LayoutC;
constexpr int AlignmentA = 128 / hytlass::sizeof_bits<ElementA>::value;
constexpr int AlignmentB = 128 / hytlass::sizeof_bits<ElementB>::value;

using ArchTag = arch::Gfx938;
using Tile = Shape<_64, _64, _64>;
using Warp = Shape<_2, _2, _1>;
using Instruction = Shape<_16, _16, _16>;
using Cluster = Shape<_1, _1, _1>;
using Stages = gemm::collective::StageCount<2>;
using OperatorClass = arch::OpClassTensorOp;
using KernelSchedule = gemm::KernelPtrArraySpecialized;
using Options = GroupedMixedDtypeOptions<ElementB>;
using ProblemShape = Options::ProblemShape;
using ShapeMNK = Options::UnderlyingProblemShape;

enum MixedDtypeGemmMode {
  ConvertOnly = 0,
  ScaleOnly = 1,
  ScaleWithZeroPoint = 2,
};

template <class Loop>
using ThreadOp = epilogue::thread::LinearCombination<
    ElementD, 1, typename Loop::TiledMma::ValTypeC, ElementCompute,
    epilogue::thread::ScaleType::Default, FloatRoundStyle::round_to_nearest,
    ElementC>;

// Convert B to the MMA input type.
using CollectiveMainloopConvertOnly =
    typename gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass, ElementA, LayoutA*, AlignmentA,
        ElementB, LayoutB*, AlignmentB, ElementAccumulator, Tile, Warp,
        Instruction, Cluster, Stages, KernelSchedule>::CollectiveOp;
using CollectiveEpilogue = epilogue::collective::DefaultEpilogueArray<
    gemm::TagToStrideC_t<LayoutC*>, gemm::TagToStrideC_t<LayoutD*>,
    ThreadOp<CollectiveMainloopConvertOnly>,
    epilogue::PtrArrayNoSmemWarpSpecialized>;
using GemmKernelConvertOnly = gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloopConvertOnly, CollectiveEpilogue>;
using GemmConvertOnly =
    gemm::device::GemmUniversalAdapter<GemmKernelConvertOnly>;

// Attach scale to operand B.
using CollectiveMainloopScaleOnly =
    typename gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass, ElementA, LayoutA*, AlignmentA,
        tuple<ElementB, ElementScale>, LayoutB*, AlignmentB, ElementAccumulator,
        Tile, Warp, Instruction, Cluster, Stages, KernelSchedule>::CollectiveOp;
using GemmKernelScaleOnly = gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloopScaleOnly, CollectiveEpilogue>;
using GemmScaleOnly = gemm::device::GemmUniversalAdapter<GemmKernelScaleOnly>;

// Attach scale and an additive zero point to operand B.
using CollectiveMainloopScaleWithZeroPoint =
    typename gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass, ElementA, LayoutA*, AlignmentA,
        tuple<ElementB, ElementScale, ElementZero>, LayoutB*, AlignmentB,
        ElementAccumulator, Tile, Warp, Instruction, Cluster, Stages,
        KernelSchedule>::CollectiveOp;
using GemmKernelScaleWithZeroPoint = gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloopScaleWithZeroPoint, CollectiveEpilogue>;
using GemmScaleWithZeroPoint =
    gemm::device::GemmUniversalAdapter<GemmKernelScaleWithZeroPoint>;

using StrideA = typename GemmKernelConvertOnly::UnderlyingStrideA;
using StrideB = typename GemmKernelConvertOnly::UnderlyingStrideB;
using StrideC = typename GemmKernelConvertOnly::UnderlyingStrideC;
using StrideD = typename GemmKernelConvertOnly::UnderlyingStrideD;
using StrideS = typename CollectiveMainloopScaleOnly::StrideScale;

std::vector<int64_t> offset_a, offset_b, offset_c, offset_d, offset_s;
std::vector<StrideA> stride_a_host;
std::vector<StrideB> stride_b_host;
std::vector<StrideC> stride_c_host;
std::vector<StrideD> stride_d_host;
std::vector<StrideS> stride_s_host;
std::vector<float> alpha_host, beta_host;

DeviceAllocation<ShapeMNK> problem_sizes;
DeviceAllocation<ElementA> block_a, block_b_dequantized;
DeviceAllocation<ElementB> block_b;
DeviceAllocation<ElementC> block_c;
DeviceAllocation<ElementD> block_d, block_ref_d;
DeviceAllocation<ElementScale> block_scale;
DeviceAllocation<ElementZero> block_zero;
DeviceAllocation<ElementA const*> ptr_a;
DeviceAllocation<ElementB const*> ptr_b;
DeviceAllocation<ElementC const*> ptr_c;
DeviceAllocation<ElementD*> ptr_d;
DeviceAllocation<ElementScale const*> ptr_scale;
DeviceAllocation<ElementZero const*> ptr_zero;
DeviceAllocation<StrideA> stride_a;
DeviceAllocation<StrideB> stride_b;
DeviceAllocation<StrideC> stride_c;
DeviceAllocation<StrideD> stride_d;
DeviceAllocation<StrideS> stride_s;
DeviceAllocation<float> alpha, beta;
DeviceAllocation<float const*> alpha_ptr, beta_ptr;

void allocate(Options const& options) {
  offset_a.clear();
  offset_b.clear();
  offset_c.clear();
  offset_d.clear();
  offset_s.clear();
  int64_t elements_a = 0, elements_b = 0, elements_c = 0, elements_d = 0;
  int64_t elements_metadata = 0;
  for (auto [m, n, k] : options.problem_sizes_host) {
    offset_a.push_back(elements_a);
    offset_b.push_back(elements_b);
    offset_c.push_back(elements_c);
    offset_d.push_back(elements_d);
    elements_a += int64_t(m) * k;
    elements_b += int64_t(n) * k;
    elements_c += int64_t(m) * n;
    elements_d += int64_t(m) * n;
    if (options.mode != MixedDtypeGemmMode::ConvertOnly) {
      offset_s.push_back(elements_metadata);
      elements_metadata += int64_t(n) * (1 + (k - 1) / options.c);
    }
  }

  block_a.reset(elements_a);
  block_b.reset(elements_b);
  block_b_dequantized.reset(elements_b);
  block_c.reset(elements_c);
  block_d.reset(elements_d);
  block_ref_d.reset(elements_d);
  if (options.mode != MixedDtypeGemmMode::ConvertOnly) {
    block_scale.reset(elements_metadata);
  }
  if (options.mode == MixedDtypeGemmMode::ScaleWithZeroPoint) {
    block_zero.reset(elements_metadata);
  }
}

void initialize(Options& options) {
  int const groups = options.groups;
  stride_a_host.resize(groups);
  stride_b_host.resize(groups);
  stride_c_host.resize(groups);
  stride_d_host.resize(groups);
  bool const has_scale = options.mode != MixedDtypeGemmMode::ConvertOnly;
  bool const has_zero = options.mode == MixedDtypeGemmMode::ScaleWithZeroPoint;
  stride_s_host.resize(has_scale ? groups : 0);
  alpha_host.resize(groups);
  beta_host.resize(groups);
  std::vector<ElementA const*> a(groups);
  std::vector<ElementB const*> b(groups);
  std::vector<ElementC const*> c(groups);
  std::vector<ElementD*> d(groups);
  std::vector<ElementScale const*> scale(stride_s_host.size());
  std::vector<ElementZero const*> zero(has_zero ? groups : 0);

  problem_sizes.reset(groups);
  problem_sizes.copy_from_host(options.problem_sizes_host.data());
  for (int i = 0; i < groups; ++i) {
    auto [m, n, k] = options.problem_sizes_host[i];
    stride_a_host[i] = hytlass::make_hute_packed_stride(StrideA{}, make_shape(m, k, 1));
    stride_b_host[i] = hytlass::make_hute_packed_stride(StrideB{}, make_shape(n, k, 1));
    stride_c_host[i] = hytlass::make_hute_packed_stride(StrideC{}, make_shape(m, n, 1));
    stride_d_host[i] = hytlass::make_hute_packed_stride(StrideD{}, make_shape(m, n, 1));
    a[i] = block_a.get() + offset_a[i];
    b[i] = block_b.get() + offset_b[i];
    c[i] = block_c.get() + offset_c[i];
    d[i] = block_d.get() + offset_d[i];
    if (has_scale) {
      stride_s_host[i] = hytlass::make_hute_packed_stride(
          StrideS{}, make_shape(n, 1 + (k - 1) / options.c, 1));
      scale[i] = block_scale.get() + offset_s[i];
      if (has_zero) {
        zero[i] = block_zero.get() + offset_s[i];
      }
    }
    alpha_host[i] = options.per_group_alpha ? 0.75f + 0.25f * (i % 5) : options.alpha;
    beta_host[i] = options.per_group_beta ? 0.25f * (i % 3 - 1) : options.beta;
  }

  ptr_a.reset(groups);
  ptr_b.reset(groups);
  ptr_c.reset(groups);
  ptr_d.reset(groups);
  stride_a.reset(groups);
  stride_b.reset(groups);
  stride_c.reset(groups);
  stride_d.reset(groups);
  ptr_a.copy_from_host(a.data());
  ptr_b.copy_from_host(b.data());
  ptr_c.copy_from_host(c.data());
  ptr_d.copy_from_host(d.data());
  stride_a.copy_from_host(stride_a_host.data());
  stride_b.copy_from_host(stride_b_host.data());
  stride_c.copy_from_host(stride_c_host.data());
  stride_d.copy_from_host(stride_d_host.data());

  if (has_scale) {
    ptr_scale.reset(groups);
    stride_s.reset(groups);
    ptr_scale.copy_from_host(scale.data());
    stride_s.copy_from_host(stride_s_host.data());
  }
  if (has_zero) {
    ptr_zero.reset(groups);
    ptr_zero.copy_from_host(zero.data());
  }
  if (options.per_group_alpha) {
    alpha.reset(groups);
    alpha_ptr.reset(groups);
    alpha.copy_from_host(alpha_host.data());
    std::vector<float const*> pointers(groups);
    for (int i = 0; i < groups; ++i) {
      pointers[i] = alpha.get() + i;
    }
    alpha_ptr.copy_from_host(pointers.data());
  }
  if (options.per_group_beta) {
    beta.reset(groups);
    beta_ptr.reset(groups);
    beta.copy_from_host(beta_host.data());
    std::vector<float const*> pointers(groups);
    for (int i = 0; i < groups; ++i) {
      pointers[i] = beta.get() + i;
    }
    beta_ptr.copy_from_host(pointers.data());
  }

  if (!initialize_tensor(block_a, 2023) || !initialize_tensor(block_b, 2024) ||
      !initialize_tensor(block_c, 2025) ||
      (has_scale && !initialize_scale(block_scale, options, 2026)) ||
      (has_zero && !initialize_zero(block_zero, options, 2027))) {
    throw std::runtime_error("Failed to initialize a grouped GEMM tensor");
  }
}

template <class Gemm>
typename Gemm::Arguments args_from_options(
    Options const& options, bool host_problem_shapes_available = true) {
  using Loop = typename Gemm::CollectiveMainloop;
  typename Loop::Arguments mainloop{
      ptr_a.get(), stride_a.get(), ptr_b.get(), stride_b.get()};
  if constexpr (Loop::kHasScale) {
    mainloop.ptr_S = ptr_scale.get();
    mainloop.dS = stride_s.get();
    mainloop.chunk_size = options.c;
  }
  if constexpr (Loop::kHasZero) {
    mainloop.ptr_Z = ptr_zero.get();
  }
  typename Gemm::EpilogueOutputOp::Params fusion(
      alpha_host.front(), beta_host.front());
  fusion.alpha_ptr_array = options.per_group_alpha ? alpha_ptr.get() : nullptr;
  fusion.beta_ptr_array = options.per_group_beta ? beta_ptr.get() : nullptr;
  KernelHardwareInfo hw{};
  HIP_CHECK(hipGetDevice(&hw.device_id));
  hw.sm_count = KernelHardwareInfo::query_device_multiprocessor_count(hw.device_id);
  return {gemm::GemmUniversalMode::kGrouped,
          {options.groups, problem_sizes.get(),
           host_problem_shapes_available ? options.problem_sizes_host.data() : nullptr},
          mainloop, {fusion, ptr_c.get(), stride_c.get(), ptr_d.get(), stride_d.get()},
          hw, {}};
}

bool verify(Options const& options) {
  // Check each group with a Gfx928 BF16 GEMM on the separately dequantized B.
  using CollectiveMainloopRef = typename gemm::collective::CollectiveBuilder<
      arch::Gfx928, OperatorClass, ElementA, LayoutA, AlignmentA,
      ElementA, LayoutB, AlignmentA, ElementAccumulator, Tile, Warp,
      Instruction, Cluster, Stages, gemm::KernelMultistage>::CollectiveOp;
  using StrideARef = gemm::TagToStrideA_t<LayoutA>;
  using StrideBRef = gemm::TagToStrideB_t<LayoutB>;
  using StrideCRef = gemm::TagToStrideC_t<LayoutC>;
  using StrideDRef = gemm::TagToStrideC_t<LayoutD>;
  using CollectiveEpilogueRef = epilogue::collective::DefaultEpilogue<
      StrideCRef, StrideDRef, ThreadOp<CollectiveMainloopRef>, gemm::EpilogueDefault>;
  using GemmKernelRef = gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloopRef, CollectiveEpilogueRef>;
  using GemmRef = gemm::device::GemmUniversalAdapter<GemmKernelRef>;

  GemmRef gemm_ref;
  DeviceAllocation<uint8_t> workspace;
  bool const has_scale = options.mode != MixedDtypeGemmMode::ConvertOnly;
  bool const has_zero = options.mode == MixedDtypeGemmMode::ScaleWithZeroPoint;
  bool passed = true;
  for (int i = 0; i < options.groups; ++i) {
    auto [m, n, k] = options.problem_sizes_host[i];
    auto a = hytlass::make_hute_packed_stride(StrideARef{}, make_shape(m, k, 1));
    auto b = hytlass::make_hute_packed_stride(StrideBRef{}, make_shape(n, k, 1));
    auto c = hytlass::make_hute_packed_stride(StrideCRef{}, make_shape(m, n, 1));
    auto d = hytlass::make_hute_packed_stride(StrideDRef{}, make_shape(m, n, 1));
    auto layout_b = make_layout(make_shape(n, k, 1), b);
    int const scale_k = has_scale ? 1 + (k - 1) / options.c : 0;
    auto layout_scale = make_layout(make_shape(n, scale_k, 1),
        has_scale ? stride_s_host[i] : StrideS{});
    auto* dequantized = block_b_dequantized.get() + offset_b[i];
    HIP_CHECK(hytlass::dequantize(dequantized, block_b.get() + offset_b[i],
        layout_b, has_scale ? block_scale.get() + offset_s[i] : nullptr,
        has_zero ? block_zero.get() + offset_s[i] : nullptr,
        layout_scale, options.c));

    auto* reference_d = block_ref_d.get() + offset_d[i];
    GemmRef::Arguments args{gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
        {block_a.get() + offset_a[i], a, dequantized, b},
        {{alpha_host[i], beta_host[i]}, block_c.get() + offset_c[i], c, reference_d, d}};
    HYTLASS_CHECK(gemm_ref.can_implement(args));
    auto bytes = GemmRef::get_workspace_size(args);
    if (workspace.size() < bytes) {
      workspace.reset(bytes);
    }
    HYTLASS_CHECK(gemm_ref.initialize(args, workspace.get()));
    HYTLASS_CHECK(gemm_ref.run());
    HIP_CHECK(hipDeviceSynchronize());
    bool const equal = reference::device::BlockCompareRelativelyEqual(
        reference_d, block_d.get() + offset_d[i], int64_t(m) * n,
        ElementD(1e-2f), ElementD(1e-4f));
    passed &= equal;
    std::cout << "  Group " << i << ": " << m << 'x' << n << 'x' << k
              << ", alpha=" << alpha_host[i] << ", beta=" << beta_host[i]
              << "  " << (equal ? "Passed" : "Failed") << '\n';
  }
  return passed;
}

template <class Gemm>
int run(Options& options, bool host_problem_shapes_available = true) {
  if (Gemm::CollectiveMainloop::kHasScale && options.c <= 0) {
    std::cerr << "A positive chunk size is required for scale modes\n";
    return 1;
  }
  allocate(options);
  initialize(options);
  auto args = args_from_options<Gemm>(options, host_problem_shapes_available);
  using MainLoop = typename Gemm::CollectiveMainloop;
  if (!gemm::collective::can_implement_mls_strides<MainLoop>(
          args.problem_shape.groups(), stride_a_host.data(), stride_b_host.data())) {
    std::cerr << "Grouped MLS leading stride is out of range or misaligned\n";
    return 1;
  }
  Gemm gemm;
  HYTLASS_CHECK(gemm.can_implement(args));
  DeviceAllocation<uint8_t> workspace(Gemm::get_workspace_size(args));
  HYTLASS_CHECK(gemm.initialize(args, workspace.get()));
  HYTLASS_CHECK(gemm.run());
  HIP_CHECK(hipDeviceSynchronize());

  MixedDtypeResult result;
  result.passed = verify(options);
  std::cout << "  Disposition: " << (result.passed ? "Passed" : "Failed") << '\n';
  if (!result.passed) {
    return 1;
  }
  grouped_mixed_dtype_profiling(gemm, options, result, alpha_host, beta_host);
  HYTLASS_CHECK(result.status);
  HIP_CHECK(result.error);
  return 0;
}

}  // namespace

int main(int argc, char const** argv) {
  try {
    Options options;
    options.parse(argc, argv);
    if (options.help) {
      options.print_usage(std::cout);
      return 0;
    }
    if (options.mode == MixedDtypeGemmMode::ConvertOnly) {
      std::cout << "Mode " << options.mode << " (convert only)\n";
      return run<GemmConvertOnly>(options);
    } else if (options.mode == MixedDtypeGemmMode::ScaleOnly) {
      std::cout << "Mode " << options.mode << " (group scale)\n";
      return run<GemmScaleOnly>(options);
    } else if (options.mode == MixedDtypeGemmMode::ScaleWithZeroPoint) {
      std::cout << "Mode " << options.mode
                << " (group scale and zero point)\n";
      return run<GemmScaleWithZeroPoint>(options);
    }
    std::cerr << "Expected --mode=0, 1, or 2\n";
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
  }
  return 1;
}

