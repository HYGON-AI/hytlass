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

#include "hytlass/hytlass.h"
#include "hute/numeric/integral_constant.hpp"
#include "../moe_types.hpp"
#include "hytlass/arch/arch.h"

namespace hytlass::example::moe::collective {

struct KernelSyncSchedule {};
struct KernelProducerConsumerSchedule {};

struct KernelMlsA : KernelSyncSchedule {};

struct KernelMlsAM16PingPong : KernelSyncSchedule {};

struct KernelRegisterABK64 : KernelSyncSchedule {};

struct KernelBufferLdsARegisterBN : KernelSyncSchedule {};

struct KernelDirectLdsA : KernelSyncSchedule {};

struct KernelDirectLdsACooperative : KernelSyncSchedule {};

struct KernelDirectLdsACooperativeDualM : KernelSyncSchedule {};

struct KernelWarpSpecialized : KernelProducerConsumerSchedule {};

template <int Stages_, class ArchTag_, class ClusterShape_, class Schedule_>
struct MainloopDispatch {
  static constexpr int Stages = Stages_;
  using ArchTag = ArchTag_;
  using ClusterShape = ClusterShape_;
  using Schedule = Schedule_;
};

}  // namespace hytlass::example::moe::collective

namespace hytlass::example::moe::collective {

template <class ArchTag_, class Schedule_>
struct EpilogueDispatch {
  using ArchTag = ArchTag_;
  using Schedule = Schedule_;
};

struct EpilogueWaspHandoffVector8 {
};

struct EpilogueLdsExchange {
};

struct EpilogueLdsExchangeSignal : EpilogueLdsExchange {};
struct EpilogueLdsExchangeDeferred : EpilogueLdsExchange {};

struct EpilogueDirectStore {
};

struct EpilogueDirectStorePreload : EpilogueDirectStore {};
struct EpilogueDirectStoreDeferred : EpilogueDirectStore {};
struct EpilogueDirectStoreNPair : EpilogueDirectStore {};
struct EpilogueDirectStoreLaneN8 : EpilogueDirectStore {};
struct EpilogueDirectStoreLaneN8Deferred : EpilogueDirectStoreLaneN8 {};


}  // namespace hytlass::example::moe::collective
