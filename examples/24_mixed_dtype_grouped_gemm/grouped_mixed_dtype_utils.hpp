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

#include <cfloat>
#include <climits>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hute/tensor.hpp"

#include "../23_mixed_dtype_gemm/mixed_dtype_utils.hpp"
#include "hytlass/gemm/group_array_problem_shape.hpp"

template <class QuantType>
class GroupedMixedDtypeOptions : public MixedDtypeOptions {
 public:
  using ProblemShape = hytlass::gemm::GroupProblemShape<hute::Shape<int, int, int>>;
  using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;

  int groups = 6;
  int c = 512;
  bool per_group_alpha = true;
  bool per_group_beta = true;
  std::string benchmark_path;
  std::vector<UnderlyingProblemShape> problem_sizes_host;

  GroupedMixedDtypeOptions() : MixedDtypeOptions() {
    m = 1024;
    n = 2048;
    k = 512;
  }

  void parse(int argc, char const** argv) {
    MixedDtypeOptions::parse(argc, argv);
    if (help) {
      return;
    }
    hytlass::CommandLine cmd(argc, argv);
    cmd.get_cmd_line_argument("groups", groups);
    cmd.get_cmd_line_argument("c", c);
    cmd.get_cmd_line_argument("benchmark", benchmark_path);
    per_group_alpha = !cmd.check_cmd_line_flag("alpha") || alpha == FLT_MAX;
    per_group_beta = !cmd.check_cmd_line_flag("beta") || beta == FLT_MAX;
    problem_sizes_host = benchmark_path.empty() ? randomize_problems(cmd)
                                                : load_benchmark_problems();
    groups = int(problem_sizes_host.size());
  }

  std::ostream& print_usage(std::ostream& out) const {
    return out << "Grouped BF16 x E4M3 GEMM with FP32 accumulation and FP16 output\n"
               << "  --m=1024 --n=2048 --k=512 --groups=6 --c=512 (chunk size)\n"
               << "  Omit --m for reproducibly varied group sizes.\n"
               << "  --benchmark=<file>  Read index MxNxK, ending at a negative index.\n"
               << "  --mode=0|1|2  Convert, scale, or scale and add zero (default 1)\n"
               << "  --alpha=<value> --beta=<value>  Omit either for per-group values.\n"
               << "  --warmup=10 --iterations=100 (0 runs correctness only)\n";
  }

  double gflops(double runtime_s) const {
    double fmas = 0;
    for (auto [m, n, k] : problem_sizes_host) {
      fmas += double(m) * n * k;
    }
    return 2 * fmas / (runtime_s * 1e9);
  }

 private:
  static constexpr int alignment = 128 / hytlass::sizeof_bits<QuantType>::value;

  std::vector<UnderlyingProblemShape> randomize_problems(hytlass::CommandLine& cmd) {
    if (groups <= 0 || m <= 0 || n <= 0 || k <= 0) {
      throw std::invalid_argument("Expected positive problem sizes and group count");
    }
    std::mt19937 generator(2023);
    bool const fixed_m = cmd.check_cmd_line_flag("m");
    std::vector<UnderlyingProblemShape> problems;
    problems.reserve(groups);
    for (int i = 0; i < groups; ++i) {
      int const group_m = fixed_m ? m : alignment * (1 + generator() % 64);
      problems.emplace_back(group_m, n, k);
    }
    return problems;
  }

  std::vector<UnderlyingProblemShape> load_benchmark_problems() {
    std::ifstream file(benchmark_path);
    if (!file) {
      throw std::runtime_error("Cannot open benchmark file " + benchmark_path);
    }
    std::vector<UnderlyingProblemShape> problems;
    std::string line;
    while (std::getline(file, line)) {
      std::istringstream row(line);
      if ((row >> std::ws).eof() || row.peek() == '#') {
        continue;
      }
      int index;
      if (!(row >> index)) {
        throw std::invalid_argument("Expected index MxNxK in " + benchmark_path);
      }
      if (index < 0) {
        break;
      }
      int m, n, k;
      char x, y;
      if (!(row >> m >> x >> n >> y >> k) || !(row >> std::ws).eof() ||
          x != 'x' || y != 'x' || m <= 0 || n <= 0 || k <= 0 ||
          hute::max(hute::max(m, n), k) > INT_MAX - (alignment - 1)) {
        throw std::invalid_argument("Expected positive MxNxK in " + benchmark_path);
      }
      auto round_extent = [](int value) {
        return (1 + (value - 1) / alignment) * alignment;
      };
      problems.emplace_back(round_extent(m), round_extent(n), round_extent(k));
    }
    if (file.bad() || problems.empty()) {
      throw std::invalid_argument("No readable benchmark problems in " + benchmark_path);
    }
    return problems;
  }
};

template <class QuantType, class Gemm, class ElementAccumulator>
void grouped_mixed_dtype_profiling(
    Gemm& gemm, GroupedMixedDtypeOptions<QuantType> const& options,
    MixedDtypeResult& result, std::vector<ElementAccumulator> const& alpha_host,
    std::vector<ElementAccumulator> const& beta_host) {
  if (options.iterations <= 0) {
    return;
  }
  time_mixed_dtype_gemm(gemm, options, result);
  if (result.status == hytlass::Status::kSuccess && result.error == hipSuccess) {
    result.gflops = options.gflops(result.avg_runtime_ms * 0.001);
    for (int i = 0; i < options.groups; ++i) {
      auto [m, n, k] = options.problem_sizes_host[i];
      std::cout << "  Problem Size [" << i << "]: " << m << 'x' << n << 'x' << k
                << ", alpha=" << alpha_host[i] << ", beta=" << beta_host[i] << '\n';
    }
    std::cout << "  Avg runtime: " << result.avg_runtime_ms << " ms\n"
              << "  GFLOPS: " << result.gflops << '\n';
  }
}

