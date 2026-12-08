/***************************************************************************************************
 * Copyright (c) 2017 - 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <string>

#define HYTLASS_MAJOR 0
#define HYTLASS_MINOR 2
#define HYTLASS_PATCH 0

#ifdef HYTLASS_VERSIONS_GENERATED
#include "hytlass/version_extended.h"
#else
#define HYTLASS_BUILD 0
#define HYTLASS_REVISION ""
#endif

#define HYTLASS_VERSION ((HYTLASS_MAJOR)*100 + (HYTLASS_MINOR)*10 + HYTLASS_PATCH)

namespace hytlass {

  inline constexpr uint32_t getVersion() {
    return HYTLASS_VERSION;
  }
  inline constexpr uint32_t getVersionMajor() {
    return HYTLASS_MAJOR;
  }
  inline constexpr uint32_t getVersionMinor() {
    return HYTLASS_MINOR;
  }
  inline constexpr uint32_t getVersionPatch() {
    return HYTLASS_PATCH;
  }
  inline constexpr uint32_t getVersionBuild() {
    return HYTLASS_BUILD + 0;
  }

  inline std::string getVersionString() {
    std::string version = std::to_string(HYTLASS_MAJOR) + "." +
                          std::to_string(HYTLASS_MINOR) + "." +
                          std::to_string(HYTLASS_PATCH);
    if (getVersionBuild()) {
      version += "." + std::to_string(getVersionBuild());
    }
    return version;
  }
  
  inline std::string getGitRevision() {
    return HYTLASS_REVISION;
  }

} // namespace hytlass
