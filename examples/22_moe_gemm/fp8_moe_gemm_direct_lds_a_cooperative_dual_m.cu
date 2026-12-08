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
//
// gfx938 FP8 MoE GEMM: cooperative LDS A with two M windows / register B
// (KernelDirectLdsACooperativeDualM). Each K64 consumes two M128 A windows
// with the same B packet in registers.
//
// D = BF16((acc * row_scale) * channel_scale) over the valid rows of each
// expert. GroupedPersistent schedules Masked or Contiguous expert storage.
// B uses PackedK64N32 unless HYTLASS_MOE_B_STORAGE_COLUMN_MAJOR selects
// unpacked [E, N, K] weights. The epilogue does not read C. Its deferred
// form exchanges D after the last A stage retires.
#include "utils/moe_example.hpp"
#include "layout/moe_weight.hpp"
#include "collective/builder/gfx938_mma_builder.hpp"
#include "collective/builder/gfx938_epilogue_builder.hpp"
#include "kernel/moe_gemm_kernel.hpp"
#include "device/moe_gemm_universal_adapter.h"

namespace moe = hytlass::example::moe;
namespace utils = moe::utils;

using ElementA = hute::float_e4m3_t;
using LayoutA = hytlass::layout::RowMajor;
constexpr int AlignmentA = 128 / hytlass::sizeof_bits<ElementA>::value;

using ElementB = hute::float_e4m3_t;
#if defined(HYTLASS_MOE_B_STORAGE_COLUMN_MAJOR)
using LayoutB = hytlass::layout::ColumnMajor;
#else
using LayoutB = hytlass::example::moe::layout::PackedK64N32;
#endif
constexpr int AlignmentB = 128 / hytlass::sizeof_bits<ElementB>::value;

using ElementC = hute::bfloat16_t;
using LayoutC = hytlass::layout::RowMajor;
constexpr int AlignmentC = 128 / hytlass::sizeof_bits<ElementC>::value;

using ElementD = hute::bfloat16_t;
using LayoutD = hytlass::layout::RowMajor;
constexpr int AlignmentD = 128 / hytlass::sizeof_bits<ElementD>::value;

/////////////////////////////////////////////////////////////////////////////
// HYTLASS_MOE_B_STORAGE_COLUMN_MAJOR selects the B
// storage layout only.
/////////////////////////////////////////////////////////////////////////////

using ArchTag = hytlass::arch::Gfx938;
using OperatorClass = hytlass::arch::OpClassTensorOp;
using ElementAccumulator = float;
using ElementCompute = float;
using ElementScale = float;

using TileShape = hute::Shape<hute::_256, hute::_256, hute::_128>;
using WarpShape = hute::Shape<hute::_1, hute::_8, hute::_1>;

using InstructionShape = hute::Shape<hute::_16, hute::_16, hute::_32>;
using ClusterShape = hute::Shape<hute::_1, hute::_1, hute::_1>;
using StageCount = hytlass::gemm::collective::StageCount<2>;
using KernelSchedule = moe::collective::KernelDirectLdsACooperativeDualM;
using EpilogueSchedule = moe::collective::EpilogueDirectStoreLaneN8Deferred;
using ChannelStride = hute::Stride<hute::_1, int64_t>;
using FusionOp = moe::collective::ScaleAccRowThenColumn<
    ElementD, ElementCompute, ElementScale, ChannelStride>;
using ProblemShape = moe::MaskedMoEProblemShape<hute::Shape<int, int, int>>;
using TileSchedulerTag = moe::kernel::MoEGroupedPersistentScheduler<1>;
using CollectiveMainloop =
    typename hytlass::gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass, ElementA, LayoutA, AlignmentA, ElementB,
        LayoutB, AlignmentB, ElementAccumulator, TileShape, WarpShape,
        InstructionShape, ClusterShape, StageCount,
        KernelSchedule>::CollectiveOp;
using CollectiveEpilogue =
    typename hytlass::epilogue::collective::CollectiveBuilder<
        ArchTag, OperatorClass, TileShape, ClusterShape,
        hytlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
        ElementCompute, ElementC, LayoutC, AlignmentC, ElementD, LayoutD,
        AlignmentD, EpilogueSchedule, FusionOp>::CollectiveOp;
using GemmKernel = moe::kernel::GemmUniversal<ProblemShape, CollectiveMainloop,
                                         CollectiveEpilogue, TileSchedulerTag>;
using Gemm = moe::device::GemmUniversalAdapter<GemmKernel>;


int main(int argc, char** argv) {
  try {
    utils::Options options;
    std::vector<char const*> arguments(argv, argv + argc);
    options.parse(argc, arguments.data());
    if (options.help) {
      options.print_usage();
      return 0;
    }
    return utils::print_result(utils::run<Gemm, LayoutB>(options));
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
