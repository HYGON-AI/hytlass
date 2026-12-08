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
#include <iostream>
#include <type_traits>

#include "helper.h"
#include "hytlass/util/command_line.h"
#include "hytlass/util/device_memory.h"
#include "hytlass/util/reference/device/tensor_fill.h"

struct MixedDtypeOptions {
  bool help = false;

  float alpha = 1.f;
  float beta = 0.f;
  int mode = 1;
  int warmup = 10;
  int iterations = 100;
  int m = 5120, n = 4096, k = 4096;
  int g = 128;
  int l = 1;

  void parse(int argc, char const** argv) {
    hytlass::CommandLine cmd(argc, argv);

    if (cmd.check_cmd_line_flag("help")) {
      help = true;
      return;
    }

    cmd.get_cmd_line_argument("m", m);
    cmd.get_cmd_line_argument("n", n);
    cmd.get_cmd_line_argument("k", k);
    cmd.get_cmd_line_argument("l", l);
    cmd.get_cmd_line_argument("g", g);
    cmd.get_cmd_line_argument("alpha", alpha);
    cmd.get_cmd_line_argument("beta", beta);
    cmd.get_cmd_line_argument("warmup", warmup);
    cmd.get_cmd_line_argument("iterations", iterations);
    cmd.get_cmd_line_argument("mode", mode);
  }

  std::ostream & print_usage(std::ostream &out) const {

    out << "23_mixed_dtype_gemm\n\n"
      << " gfx928/gfx938 Mixed Data Type GEMM kernel.\n\n"
      << "Options:\n\n"
      << "  --help                      If specified, displays this usage statement\n\n"
      << "  --m=<int>                   Sets the M extent of the GEMM\n"
      << "  --n=<int>                   Sets the N extent of the GEMM\n"
      << "  --k=<int>                   Sets the K extent of the GEMM\n"
      << "  --l=<int>                   The number of independent gemm problems with mnk shape\n"
      << "  --g=<int>                   The size of each group for the scales and zeros. To broadcast a vector of scales or zeros, set the group size to K.\n"
      << "  --mode=<int>                The mode to run the gemm. 0 does (A @ B), 1 means A @ (scale * B), 2 means A @ (scale * B + zero-point).\n"
      << "  --alpha=<f32>               Epilogue scalar alpha\n"
      << "  --beta=<f32>                Epilogue scalar beta\n\n"
      << "  --iterations=<int>          Number of profiling iterations to perform.\n\n"
      << "  --warmup=<int>              Number of warmup iterations to perform.\n\n";

    out
      << "\n\nExamples:\n\n"
      << "$ " << "23_mixed_dtype_gemm" << " --m=1024 --n=512 --k=1024 -g=1024 --l=10 --alpha=2 --mode=2 --beta=0.707 \n\n";

    return out;
  }

  double gflops(double runtime_s) const {
    return 2.0 * m * n * k * l / (1e9 * runtime_s);
  }
};

struct MixedDtypeResult {
  double avg_runtime_ms = 0;
  double gflops = 0;
  hytlass::Status status = hytlass::Status::kSuccess;
  hipError_t error = hipSuccess;
  bool passed = false;
};

template <class Gemm>
void time_mixed_dtype_gemm(Gemm& gemm, MixedDtypeOptions const& options,
                           MixedDtypeResult& result) {
  for (int i = 0; i < options.warmup; ++i) {
    result.status = gemm.run();
    if (result.status != hytlass::Status::kSuccess) {
      return;
    }
  }

  GpuTimer timer;
  timer.start();
  for (int i = 0; i < options.iterations; ++i) {
    result.status = gemm.run();
    if (result.status != hytlass::Status::kSuccess) {
      return;
    }
  }
  timer.stop();
  result.avg_runtime_ms = double(timer.elapsed_millis()) / options.iterations;
  result.error = hipStreamSynchronize(nullptr);
}

template <class Gemm>
void mixed_dtype_profiling(Gemm& gemm, MixedDtypeOptions const& options,
                           MixedDtypeResult& result) {
  if (options.iterations <= 0) {
    return;
  }
  time_mixed_dtype_gemm(gemm, options, result);
  if (result.status == hytlass::Status::kSuccess &&
      result.error == hipSuccess) {
    result.gflops = options.gflops(result.avg_runtime_ms * 0.001);
    std::cout << "  Problem Size: " << options.m << 'x' << options.n << 'x'
              << options.k << ", L=" << options.l << '\n'
              << "  Avg runtime: " << result.avg_runtime_ms << " ms\n"
              << "  GFLOPS: " << result.gflops << '\n';
  }
}

template <class Element>
bool initialize_tensor(hytlass::DeviceAllocation<Element>& block,
                       uint64_t seed = 2023) {
  constexpr int kBits = hytlass::sizeof_bits<Element>::value;
  constexpr int bound = kBits <= 8 ? 2 : (kBits == 16 ? 5 : 8);
  using Real = typename hytlass::RealType<Element>::Type;
  hytlass::reference::device::BlockFillRandomUniform(
      block.get(), block.size(), seed, Real(bound),
      Real(std::is_unsigned_v<Element> || kBits == 1 ? 0 : -bound));
  return hipGetLastError() == hipSuccess;
}

template <class Element>
bool initialize_scale(hytlass::DeviceAllocation<Element>& block,
                      MixedDtypeOptions const& options, uint64_t seed = 2023) {
  bool const enabled = options.mode != 0;
  hytlass::reference::device::BlockFillRandomUniform(
      block.get(), block.size(), seed, Element(enabled ? 2.f : 1.f),
      Element(enabled ? 0.1f : 1.f));
  return hipGetLastError() == hipSuccess;
}

template <class Element>
bool initialize_zero(hytlass::DeviceAllocation<Element>& block,
                     MixedDtypeOptions const& options, uint64_t seed = 2023) {
  bool const enabled = options.mode == 2;
  hytlass::reference::device::BlockFillRandomUniform(
      block.get(), block.size(), seed, Element(enabled ? 2.f : 0.f),
      Element(enabled ? -2.f : 0.f));
  return hipGetLastError() == hipSuccess;
}
