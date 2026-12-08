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
#include <algorithm>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>

#include "hytlass/util/command_line.h"

namespace hytlass::example::moe::utils {

struct Options {
  int experts = 2, m = 37, n = 256, k = 128;
  int iterations = 100, warmup = 10, seed = 2026;
  float alpha = 1.f, beta = 0.f;
  bool help = false;
  std::string distribution = "skewed", counts, offsets;

  void parse(int argc, char const** argv) {
    hytlass::CommandLine cmd(argc, argv);
    char const* const names[] = {
        "experts", "m", "n", "k", "iterations", "warmup", "seed",
        "distribution", "counts", "offsets", "alpha", "beta", "help"};
    if (!cmd.args.empty())
      throw std::invalid_argument("Use --name=value for MoE options");
    for (size_t i = 0; i < cmd.keys.size(); ++i) {
      auto const& key = cmd.keys[i];
      if (std::find(std::begin(names), std::end(names), key) == std::end(names))
        throw std::invalid_argument("Unknown MoE option: " + key);
      if (std::find(cmd.keys.begin(), cmd.keys.begin() + i, key) !=
          cmd.keys.begin() + i)
        throw std::invalid_argument("Duplicate MoE option: " + key);
      if ((key == "help") != cmd.values[i].empty())
        throw std::invalid_argument("Invalid or missing value for: " + key);
    }
    help = cmd.check_cmd_line_flag("help");
    if (help) return;
    auto text_value = [&](char const* key, std::string& value) {
      auto found = std::find(cmd.keys.begin(), cmd.keys.end(), key);
      if (found != cmd.keys.end())
        value = cmd.values[size_t(found - cmd.keys.begin())];
    };
    auto number = [&](char const* key, auto& value) {
      if (!cmd.check_cmd_line_flag(key)) return;
      std::string text;
      text_value(key, text);
      std::istringstream input(text);
      if (!(input >> value) || !(input >> std::ws).eof())
        throw std::invalid_argument(std::string("Invalid MoE number: ") + key);
    };
    number("experts", experts);
    number("m", m);
    number("n", n);
    number("k", k);
    number("iterations", iterations);
    number("warmup", warmup);
    number("seed", seed);
    number("alpha", alpha);
    number("beta", beta);
    text_value("distribution", distribution);
    if (distribution != "uniform" && distribution != "skewed" &&
        distribution != "empty")
      throw std::invalid_argument("Invalid MoE distribution");
    text_value("counts", counts);
    text_value("offsets", offsets);
  }

  bool valid() const {
    return experts > 0 && m >= 0 && n > 0 && k > 0 && iterations > 0 &&
           warmup >= 0 && std::isfinite(alpha) && std::isfinite(beta);
  }

  void print_usage() const {
    std::cout << "MoE GEMM (fixed ProblemShape and TileSchedulerTag)\n"
                 "  --experts=E --m=M --n=N --k=K --seed=S (default 2026)\n"
                 "  --distribution=uniform|skewed|empty --counts=c0,c1,...\n"
                 "  --offsets=o0,o1,...,oE (Contiguous only)\n"
                 "  --iterations=I --warmup=W --help\n"
                 "  --alpha=A (Linear/RowAlphaColumn), --beta=B (Linear)\n"
                 "  Unsupported nondefault Fusion parameters are rejected.\n";
  }
};

}  // namespace hytlass::example::moe::utils
