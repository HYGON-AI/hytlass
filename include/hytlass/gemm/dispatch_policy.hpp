/***************************************************************************************************
 * Copyright (c) 2023 - 2025 Hygon Information Technology Co., Ltd. All rights reserved.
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

#include "hytlass/arch/arch.h"
#include "hytlass/gemm/gemm.h"

#include "hute/layout.hpp"
#include "hute/numeric/integral_constant.hpp"
//////////////////////////////////////////////////////////////////////////////

namespace hytlass::detail {

template <class T, template <int...> class U>
struct is_kernel_tag_of : hute::false_type {};

template <template <int...> class U, int... Args>
struct is_kernel_tag_of<U<Args...>, U> : hute::true_type {};

template <class T, template <int...> class U>
constexpr bool is_kernel_tag_of_v = is_kernel_tag_of<T, U>::value;

}

//////////////////////////////////////////////////////////////////////////////

namespace hytlass::gemm {
using namespace hute;

//////////////////////////////////////////////////////////////////////////////

namespace detail {

enum class KernelInputTransformType {
    FastF32,
    InterleavedComplexTF32
};

} // namespace detail

//////////////////////////////////////////////////////////////////////////////

//
// Kernel schedule policies (the base class tags, one for each kernel layer file)
//
struct KernelMultistage { };
struct KernelStreamKSpecialized { };
struct KernelSplitkParallelSpecialized { };
struct KernelPtrArraySpecialized { };

// gfx938 MLS uses a CTA-synchronous kernel schedule. It deliberately does not
// derive from KernelMultistage so the generic gfx928 kernel specialization
// cannot capture descriptor-backed matrix_load collectives.
struct KernelGfx938MlsMultistageBase { };

struct KernelGfx938MlsMultistage :
    KernelGfx938MlsMultistageBase { };

struct KernelGfx938MlsMultistageUnpredicated :
    KernelGfx938MlsMultistageBase { };

struct KernelGfx938MlsPtrArray { };

//////////////////////////////////////////////////////////////////////////////

// Policies for dispatch of epilogue
struct EpilogueDefault { };
struct EpilogueTransposed { };

//////////////////////////////////////////////////////////////////////////////

//
// Collective Mainloop Policies
//

// 2 stage pipeline through 1 stage in smem, 1 in rmem, WITHOUT predicated gmem loads
struct MainloopGfx928TwoStageUnpredicated {
  constexpr static int Stages = 2;
  using ArchTag = arch::Gfx928;
  using Schedule = KernelMultistage;
  using ClusterShape = Shape<_1,_1,_1>;
};

template <class KernelSchedule_ = KernelMultistage>
struct MainloopTwoStageMixedInput {
  static constexpr int Stages = 2;
  using ClusterShape = Shape<_1, _1, _1>;
  using ArchTag = arch::Gfx928;
  using Schedule = KernelSchedule_;
};

// 2 stage pipeline, stream-K and split-K dispatch mainloop through 1 stage in smem, 1 in rmem, with predicated gmem loads
template<
  int Stages_ = 2,
  class ArchTag_ = void,
  class ClusterShape_ = Shape<_1,_1,_1>,
  class KernelSchedule_ = KernelMultistage
>
struct MainloopDispatch {
  constexpr static int Stages = Stages_;
  using ArchTag = ArchTag_;
  using ClusterShape = ClusterShape_;
  using Schedule = KernelSchedule_;
  static_assert(
    hute::is_same_v<Schedule, KernelMultistage> ||
    hute::is_same_v<Schedule, KernelStreamKSpecialized> ||
    hute::is_same_v<Schedule, KernelSplitkParallelSpecialized> ||
    hute::is_same_v<Schedule, KernelPtrArraySpecialized>,
    "KernelSchedule must be one of the dispatch");
};

template<
  int Stages_ = 2,
  class ArchTag_ = void,
  class ClusterShape_ = Shape<_1,_1,_1>,
  class KernelSchedule_ = KernelPtrArraySpecialized
>
struct MainloopDispatchPtrArray {
  constexpr static int Stages = Stages_;
  using ArchTag = ArchTag_;
  using ClusterShape = ClusterShape_;
  using Schedule = KernelSchedule_;
  static_assert(
    hute::is_same_v<Schedule, KernelPtrArraySpecialized>,
    "KernelSchedule must be one of the dispatchPtrArray");
};

// Pipelines direct-to-LDS loads and register fragments for full tiles.
template<int Stages_>
struct MainloopGfx936DirectLdsUnpredicated {
  constexpr static int Stages = Stages_;
  using ArchTag = arch::Gfx936;
  using Schedule = KernelMultistage;
  using ClusterShape = Shape<_1,_1,_1>;
};

// Pipelines predicated direct-to-LDS loads and register fragments.
template<int Stages_>
struct MainloopGfx936DirectLds {
  constexpr static int Stages = Stages_;
  using ArchTag = arch::Gfx936;
  using Schedule = KernelMultistage;
  using ClusterShape = Shape<_1,_1,_1>;
};

// Pipelines MLS loads and register fragments for full tiles.
template <
  int Stages_,
  class KernelSchedule_ = KernelGfx938MlsMultistageUnpredicated
>
struct MainloopGfx938MlsUnpredicated {
  constexpr static int Stages = Stages_;
  using ArchTag = arch::Gfx938;
  using Schedule = KernelSchedule_;
  using ClusterShape = Shape<_1,_1,_1>;
};

// Pipelines MLS loads with filters for tile residues. Out-of-bounds
// transactions zero-fill wholly invalid M/N/K regions.
template <
  int Stages_,
  class KernelSchedule_ = KernelGfx938MlsMultistage
>
struct MainloopGfx938Mls {
  constexpr static int Stages = Stages_;
  using ArchTag = arch::Gfx938;
  using Schedule = KernelSchedule_;
  using ClusterShape = Shape<_1,_1,_1>;
};

template <int Stages_, class KernelSchedule_ = KernelGfx938MlsMultistage>
struct MainloopGfx938MlsMixedInput {
  static constexpr int Stages = Stages_;
  using ClusterShape = Shape<_1, _1, _1>;
  using ArchTag = arch::Gfx938;
  using Schedule = KernelSchedule_;
};

//////////////////////////////////////////////////////////////////////////////

} // namespace hytlass::gemm
