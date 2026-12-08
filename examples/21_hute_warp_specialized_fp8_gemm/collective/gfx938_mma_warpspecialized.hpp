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

#include "hute/tensor.hpp"

#include "hute/algorithm/clear.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/algorithm/gemm.hpp"
#include "hute/arch/copy_srsrc.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/atom/copy_traits_gfx928.hpp"
#include "hute/atom/copy_traits_gfx936.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/swizzle_layout.hpp"

#include "hytlass/arch/arch.h"
#include "hytlass/detail/helper_macros.hpp"
#include "hytlass/gemm/collective/collective_mma.hpp"

#include "dispatch_policy_extra.hpp"

namespace hytlass::gemm::collective {


namespace detail {

HUTE_HOST_DEVICE constexpr hute::MubufCopyControl
gfx938_warpspecialized_copy_control(uint64_t row_bytes)
{
  bool const enabled = row_bytes <= 0x3fffu &&
      (row_bytes & 15u) == 0 && (row_bytes & 128u) == 0;
  return hute::make_mubuf_copy_control(
      enabled, enabled ? uint32_t(row_bytes) : 0u);
}

template <class Stride>
HUTE_HOST_DEVICE bool
gfx938_warpspecialized_extent_bytes(
    int rows, int columns, int batches, Stride const& stride,
    uint64_t element_bytes, uint64_t& extent)
{
  using namespace hute;
  if (rows < 0 || columns < 0 || batches < 0 ||
      int64_t(get<0>(stride)) < 0 ||
      int64_t(get<1>(stride)) != 1 ||
      int64_t(get<2>(stride)) < 0) {
    return false;
  }
  uint64_t const row_step = uint64_t(get<0>(stride));
  uint64_t const batch_step = uint64_t(get<2>(stride));
  if (row_step < uint64_t(columns)) {
    return false;
  }
  if (rows == 0 || columns == 0 || batches == 0) {
    extent = 0;
    return true;
  }
  uint64_t const capacity = std::numeric_limits<uint64_t>::max() / element_bytes;
  if (uint64_t(columns) > capacity) {
    return false;
  }
  uint64_t remaining = capacity - uint64_t(columns);
  if (rows > 1 && row_step > remaining / uint64_t(rows - 1)) {
    return false;
  }
  remaining -= uint64_t(rows - 1) * row_step;
  if (batches > 1 && batch_step > remaining / uint64_t(batches - 1)) {
    return false;
  }
  remaining -= uint64_t(batches - 1) * batch_step;
  extent = (capacity - remaining) * element_bytes;
  return true;
}

struct Gfx938WaspInputBounds {
  uint64_t storage_extent_bytes = 0;
  uint32_t issued_extent_full = 0;
  uint32_t issued_extent_tail = 0;
};

} // namespace detail

template <
    int Stages_,
    class ArchTag_,
    class ClusterShape_,
    class KernelSchedule_,
    class TileShape_,
    class ElementA_,
    class StrideA_,
    class ElementB_,
    class StrideB_,
    class TiledMma_,
    class GmemTiledCopyA_,
    class SmemLayoutAtomA_,
    class SmemCopyAtomA_,
    class TransformA_,
    class GmemTiledCopyB_,
    class TransformB_>
struct CollectiveMma<
    MainloopGfx938WarpSpecialized<
        Stages_, ArchTag_, ClusterShape_, KernelSchedule_>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    void,
    void,
    TransformB_> {
  using DispatchPolicy = MainloopGfx938WarpSpecialized<
      Stages_, ArchTag_, ClusterShape_, KernelSchedule_>;
  static constexpr int Stages = Stages_;
  using ArchTag = ArchTag_;
  using ClusterShape = ClusterShape_;
  using KernelSchedule = KernelSchedule_;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using TransformA = TransformA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using TransformB = TransformB_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemCopyAtomA = typename GmemTiledCopyA::Copy_Atom;
  using GmemCopyAtomB = typename GmemTiledCopyB::Copy_Atom;
  using SmemLayoutAtomB = void;
  using SmemCopyAtomB = void;

  // Tile and MMA geometry, all derived from TileShape and TiledMma.
  using AtomShapeMNK = typename TiledMma::AtomShape_MNK;
  static constexpr int BlockM = hute::size<0>(TileShape{});
  static constexpr int BlockN = hute::size<1>(TileShape{});
  static constexpr int BlockK = hute::size<2>(TileShape{});
  static constexpr int AtomM = hute::size<0>(AtomShapeMNK{});
  static constexpr int AtomN = hute::size<1>(AtomShapeMNK{});
  static constexpr int AtomK = hute::size<2>(AtomShapeMNK{});
  static constexpr int WarpSize = hute::size(typename TiledMma::AtomThrID{});
  static constexpr int WarpM = hute::size<1>(typename TiledMma::ThrLayoutVMNK{});
  static constexpr int WarpN = hute::size<2>(typename TiledMma::ThrLayoutVMNK{});
  static constexpr int MmaMRepeats = BlockM / (AtomM * WarpM);   // MMA_M
  static constexpr int MmaNRepeats = BlockN / (AtomN * WarpN);   // MMA_N
  static constexpr int MmaKRepeats = BlockK / AtomK;             // MMA_K
  // Each consumer runs the K tile as two halves of MmaKAtomsPerHalf atoms.
  static constexpr int MmaKAtomsPerHalf = MmaKRepeats / 2;

  using ACopyOp = typename GmemCopyAtomA::Traits::CopyOp;
  using BCopyOp = typename GmemCopyAtomB::Traits::CopyOp;
  // The LDS lane stride describes one transaction, including subword widening.
  static_assert(GmemCopyAtomA::NumValDst % GmemCopyAtomA::NumValSrc == 0);
  static constexpr int APlaneCount = GmemCopyAtomA::NumValDst / GmemCopyAtomA::NumValSrc;
  static constexpr int ASourceBytes = ACopyOp::kLdsLaneStrideBytes / APlaneCount;
  static constexpr int kAlignmentA = ASourceBytes / sizeof(ElementA);
  static constexpr int kAlignmentB = BCopyOp::kTransactionBytes / sizeof(ElementB);
  static_assert(APlaneCount == 1 || APlaneCount == 2 || APlaneCount == 4);
  static_assert(BlockK % kAlignmentA == 0 && BlockK % kAlignmentB == 0);

  // Thread roles: one producer warp per two consumer (MMA) warps.
  static constexpr int ConsumerCount = hute::size(TiledMma{}) / WarpSize;
  static constexpr int ProducerCount = ConsumerCount / 2;
  static constexpr int ThreadCount = (ProducerCount + ConsumerCount) * WarpSize;

  using SmemTiledCopyA = hute::conditional_t<MmaKAtomsPerHalf%2==0,
      decltype(hute::make_tiled_copy(SmemCopyAtomA{},
          hute::Layout<hute::Shape<hute::_16,hute::_4>,hute::Stride<hute::_1,hute::_16>>{},
          hute::Layout<hute::Shape<hute::_1,hute::_16>>{})),
      decltype(hute::make_tiled_copy_A(SmemCopyAtomA{},TiledMma{}))>;
  using SmemLayoutA = decltype(hute::tile_to_shape(
      SmemLayoutAtomA{},
      hute::make_shape(
          hute::size<0>(TileShape{}),
          hute::size<2>(TileShape{}),
          hute::Int<Stages>{})));
  using AThrID = hute::conditional_t<APlaneCount == 1, typename GmemTiledCopyA::AtomThrID,
      decltype(hute::composition(hute::upcast<sizeof(uint32_t)>(SmemLayoutAtomA{}.layout_a()),
                                 hute::Layout<hute::Int<WarpSize>>{}))>;

  static constexpr int APlaneStride = int(hute::cosize(SmemLayoutA{}));
  static constexpr int AStageElements = BlockM * BlockK;
  static constexpr int ChunkGroups = 2;
  static constexpr int ScratchSlots = 2;
  static constexpr int PanelElements = WarpSize * sizeof(uint32_t) / sizeof(ElementA);
  static constexpr int ScratchSlotElements = ProducerCount * ChunkGroups * PanelElements;
  // Byte copies reuse two chunk slots per upper plane. Halfword copies
  // reuse one tile of scratch across both stages.
  static constexpr int UpperPlaneStride = APlaneCount == 4
      ? ScratchSlotElements * ScratchSlots : AStageElements;
  static constexpr int AStorageElements = APlaneStride + (APlaneCount - 1) * UpperPlaneStride;
  static constexpr int SharedStorageSize =
      AStorageElements * int(sizeof(ElementA));

private:
  template <int Stage, int Producer, int Group>
  static constexpr int byte_copy_group_anchor() {
    using namespace hute;
    constexpr auto cA = make_identity_tensor(Shape<Int<BlockM>, Int<BlockK>>{});
    constexpr auto src = make_tensor(cA.data(), GmemTiledCopyA::tidfrg_S(cA.layout()));
    constexpr auto dst = GmemTiledCopyA::tidfrg_D(SmemLayoutA{});
    constexpr int WordBytes = sizeof(uint32_t);
    int anchor = -1;
    for (int lane = 0; lane < WarpSize; ++lane) {
      int const lane_in_copy = int(AThrID{}(lane));
      if (lane_in_copy < 0 || lane_in_copy >= WarpSize) {
        return -1;
      }
      int const thread = Producer * WarpSize + lane_in_copy;
      auto const coord = src(thread, make_coord(_0{}, Int<Group>{}), make_coord(_0{}, _0{}));
      int const m = int(get<0>(coord));
      int const k = int(get<1>(coord));
      if (m < 0 || m >= BlockM || k < 0 || k % WordBytes != 0 || k + WordBytes > BlockK) {
        return -1;
      }
      auto const rest = make_coord(_0{}, _0{}, Int<Stage>{});
      int const byte0 = int(dst(thread, make_coord(_0{}, Int<Group>{}), rest));
      if (lane == 0) {
        anchor = byte0;
        if (anchor < 0 || anchor % WordBytes != 0 ||
            anchor + WarpSize * WordBytes > APlaneStride) {
          return -1;
        }
      }
      if (byte0 != anchor + lane * WordBytes) {
        return -1;
      }
      for (int byte = 0; byte < WordBytes; ++byte) {
        int const offset = int(dst(thread, make_coord(byte, Int<Group>{}), rest));
        if (offset != byte0 + byte || offset != int(SmemLayoutA{}(m, k + byte, Int<Stage>{}))) {
          return -1;
        }
      }
    }
    return anchor;
  }

  // Evaluate each warp transaction separately so a large tile stays within
  // the compiler's constexpr evaluation budget.
  template <int Stage, int Producer, int Group>
  static constexpr int ByteCopyGroupAnchor = byte_copy_group_anchor<Stage, Producer, Group>();

  static constexpr bool valid_byte_copy_layout() {
    if constexpr (APlaneCount != 4) {
      return true;
    } else {
      using namespace hute;
      constexpr auto src = GmemTiledCopyA::tidfrg_S(
          make_identity_layout(Shape<Int<BlockM>, Int<BlockK>>{}));
      constexpr auto dst = GmemTiledCopyA::tidfrg_D(SmemLayoutA{});
      constexpr int WordBytes = sizeof(uint32_t);
      constexpr int Groups = size<1, 1>(dst);
      constexpr int WarpsPerStage = ProducerCount * Groups;
      if constexpr (WarpSize != ACopyOp::kWarpSize ||
                    size<0>(src) != WarpSize * ProducerCount ||
                    size<0>(dst) != WarpSize * ProducerCount ||
                    size<1, 0>(src) != 1 || size<1, 1>(src) != Groups || size<2>(src) != 1 ||
                    size<1, 0>(dst) != WordBytes || size<2, 0>(dst) != 1 ||
                    size<2, 1>(dst) != 1 || size<2, 2>(dst) != Stages ||
                    Groups % ChunkGroups != 0 || Groups / ChunkGroups < ScratchSlots ||
                    WarpsPerStage * WarpSize * WordBytes != AStageElements) {
        return false;
      } else {
        // Disjoint intervals of the expected total size cover both stages.
        // The checked byte coordinates make this also a unique logical cover.
        bool occupied[APlaneStride / WordBytes] = {};
        bool valid = true;
        for_each(make_seq<Stages * WarpsPerStage>{}, [&](auto index) {
          constexpr int i = decltype(index)::value;
          constexpr int anchor = ByteCopyGroupAnchor<i / WarpsPerStage,
                                                      (i / Groups) % ProducerCount,
                                                      i % Groups>;
          if constexpr (anchor < 0) {
            valid = false;
          } else {
            for (int lane = 0; lane < WarpSize; ++lane) {
              auto& word = occupied[anchor / WordBytes + lane];
              valid = valid && !word;
              word = true;
            }
          }
        });
        return valid;
      }
    }
  }

public:
  struct SharedStorage {
    alignas(16) ElementA smem_A[AStorageElements];
  };

  static_assert(Stages == 2,
                "gfx938 WarpSpecialized supports two stages only.");
  static_assert(hute::is_same_v<ArchTag, hytlass::arch::Gfx938>);
  static_assert(hute::is_same_v<
      KernelSchedule, hytlass::gemm::KernelGfx938WarpSpecialized>);
  static_assert(hute::size(ClusterShape{}) == 1,
                "gfx938 WarpSpecialized requires ClusterShape 1x1x1.");
  static_assert(ConsumerCount==2 || ConsumerCount==4 || ConsumerCount==8,
                "gfx938 WarpSpecialized requires 2, 4 or 8 consumer warps.");
  static_assert(hute::tile_size<0>(TiledMma{})==BlockM &&
      hute::tile_size<1>(TiledMma{})==BlockN && hute::tile_size<2>(TiledMma{})==BlockK,
      "TiledMma must cover the CTA tile.");
  static_assert(MmaKRepeats % 2 == 0, "The K tile must split into two MMA halves.");
  static_assert(hute::is_same_v<ElementA, hute::float_e4m3_t> &&
                    hute::is_same_v<ElementB, hute::float_e4m3_t>);
  static_assert(hute::is_same_v<ElementAccumulator, float>);
  static_assert(hute::is_same_v<TransformA, hute::identity> &&
                    hute::is_same_v<TransformB, hute::identity>,
                "gfx938 WarpSpecialized currently supports identity transforms.");
  static_assert(hute::cosize(SmemLayoutA{}) == BlockM*BlockK*Stages);
  static_assert(sizeof(SharedStorage) <= 65536);
  static_assert(valid_byte_copy_layout(),
                "Byte A copies must cover both LDS stages in disjoint warp transactions "
                "and preserve every packed byte coordinate.");

  struct Arguments {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
  };

  struct Params {
    ElementA const* ptr_A = nullptr;
    StrideA dA{};
    ElementB const* ptr_B = nullptr;
    StrideB dB{};
    hute::MubufCopyControl control_A{};
    hute::MubufCopyControl control_B{};
    detail::Gfx938WaspInputBounds bounds_A{};
    detail::Gfx938WaspInputBounds bounds_B{};
  };

  template <class ProblemShape>
  static Params
  to_underlying_arguments(
      ProblemShape const& problem_shape, Arguments const& args, void*)
  {
    using namespace hute;
    auto problem_shape_mnkl = append<4>(problem_shape, Int<1>{});
    int const M = int(get<0>(problem_shape_mnkl));
    int const N = int(get<1>(problem_shape_mnkl));
    int const K = int(get<2>(problem_shape_mnkl));
    int const L = int(get<3>(problem_shape_mnkl));
    Params params{args.ptr_A, args.dA, args.ptr_B, args.dB};
    detail::gfx938_warpspecialized_extent_bytes(
        M, K, L, args.dA, sizeof(ElementA), params.bounds_A.storage_extent_bytes);
    detail::gfx938_warpspecialized_extent_bytes(
        N, K, L, args.dB, sizeof(ElementB), params.bounds_B.storage_extent_bytes);
    uint64_t const row_bytes_a = uint64_t(get<0>(args.dA)) * sizeof(ElementA);
    uint64_t const row_bytes_b = uint64_t(get<0>(args.dB)) * sizeof(ElementB);
    params.control_A = detail::gfx938_warpspecialized_copy_control(row_bytes_a);
    params.control_B = detail::gfx938_warpspecialized_copy_control(row_bytes_b);
    if (K != 0 && L != 0) {
      if (M != 0) {
        params.bounds_A.issued_extent_full = uint32_t(
            (uint64_t(M < BlockM ? M : BlockM) - 1) * row_bytes_a +
            uint64_t(K) * sizeof(ElementA));
        params.bounds_A.issued_extent_tail = uint32_t(
            uint64_t((M - 1) % BlockM) * row_bytes_a +
            uint64_t(K) * sizeof(ElementA));
      }
      if (N != 0) {
        params.bounds_B.issued_extent_full = uint32_t(
            (uint64_t(N < BlockN ? N : BlockN) - 1) * row_bytes_b +
            uint64_t(K) * sizeof(ElementB));
        params.bounds_B.issued_extent_tail = uint32_t(
            uint64_t((N - 1) % BlockN) * row_bytes_b +
            uint64_t(K) * sizeof(ElementB));
      }
    }
    return params;
  }

  template <class ProblemShape>
  static bool
  can_implement(ProblemShape const& problem_shape, Arguments const& args)
  {
    using namespace hute;
    auto problem_shape_mnkl = append<4>(problem_shape, Int<1>{});
    if (int64_t(get<0>(problem_shape_mnkl)) < 0 || int64_t(get<1>(problem_shape_mnkl)) < 0 ||
        int64_t(get<2>(problem_shape_mnkl)) < 0 || int64_t(get<3>(problem_shape_mnkl)) < 0 ||
        uint64_t(get<0>(problem_shape_mnkl)) > uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(get<1>(problem_shape_mnkl)) > uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(get<2>(problem_shape_mnkl)) > uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(get<3>(problem_shape_mnkl)) > uint64_t(std::numeric_limits<int>::max())) {
      return false;
    }
    int const M = int(get<0>(problem_shape_mnkl));
    int const N = int(get<1>(problem_shape_mnkl));
    int const K = int(get<2>(problem_shape_mnkl));
    int const L = int(get<3>(problem_shape_mnkl));
    return can_implement_operand<kAlignmentA, BlockM>(args.ptr_A, args.dA, M, K, L) &&
        can_implement_operand<kAlignmentB, BlockN>(args.ptr_B, args.dB, N, K, L);
  }

  // Whole K tiles can use the unpredicated mainloop after parameter validation.
  template <class ProblemShape>
  static bool
  is_aligned_access(ProblemShape const& problem_shape, Params const& params)
  {
    using namespace hute;
    auto problem_shape_mnkl = append<4>(problem_shape, Int<1>{});
    int const K = int(get<2>(problem_shape_mnkl));
    int const L = int(get<3>(problem_shape_mnkl));
    uint64_t const base_a = uint64_t(reinterpret_cast<uintptr_t>(params.ptr_A));
    uint64_t const base_b = uint64_t(reinterpret_cast<uintptr_t>(params.ptr_B));
    uint64_t const row_bytes_a = uint64_t(get<0>(params.dA)) * sizeof(ElementA);
    uint64_t const row_bytes_b = uint64_t(get<0>(params.dB)) * sizeof(ElementB);
    uint64_t const batch_bytes_a = L > 1
        ? uint64_t(get<2>(params.dA)) * sizeof(ElementA) : 0;
    uint64_t const batch_bytes_b = L > 1
        ? uint64_t(get<2>(params.dB)) * sizeof(ElementB) : 0;
    return ((base_a | row_bytes_a | batch_bytes_a) &
            (ASourceBytes - 1)) == 0 &&
        ((base_b | row_bytes_b | batch_bytes_b) &
         (BCopyOp::kTransactionBytes - 1)) == 0 &&
        K % BlockK == 0;
  }

private:
  template <int Alignment, int TileRows, class Element, class Stride>
  static bool can_implement_operand(Element const* ptr, Stride const& stride,
                                    int rows, int K, int L) {
    using namespace hute;
    constexpr uint64_t bytes = sizeof(Element);
    uint64_t extent = 0;
    if (ptr == nullptr || !detail::gfx938_warpspecialized_extent_bytes(
            rows, K, L, stride, bytes, extent)) {
      return false;
    }
    constexpr uint64_t address_limit = uint64_t{1} << 48;
    uint64_t const base = uint64_t(reinterpret_cast<uintptr_t>(ptr));
    if (base >= address_limit || extent > address_limit - base) {
      return false;
    }
    if (rows == 0 || K == 0 || L == 0) {
      return true;
    }
    if (K % Alignment != 0 || base % (bytes * Alignment) != 0 ||
        (rows > 1 && get<0>(stride) % Alignment != 0) ||
        (L > 1 && get<2>(stride) % Alignment != 0)) {
      return false;
    }
    constexpr uint64_t maximum = MubufSrsrc::kMaxExtentBytes;
    uint64_t const row_elements = uint64_t(get<0>(stride));
    if (row_elements > maximum / bytes) {
      return false;
    }
    uint64_t const ld_bytes = row_elements * bytes;
    uint64_t const rounded_k = ((uint64_t(K) + BlockK - 1) / BlockK) * BlockK * bytes;
    // Bound every nominal transaction, including masked tile rows.
    return rounded_k <= maximum &&
        ld_bytes <= (maximum - rounded_k) / uint64_t(TileRows - 1);
  }

  // DW2 ends at the last valid row of this CTA. K predication keeps each
  // enabled transaction inside its own row.
  template <bool AssumeAlignedMainloop, class Element, class GTensor>
  HUTE_DEVICE static hute::MubufSrsrc
  make_operand_srsrc(
      GTensor const& g_tile,
      Element const* ptr_base,
      detail::Gfx938WaspInputBounds const& bounds,
      hute::MubufCopyControl control,
      bool full_rows,
      bool clear_cache_swizzle_stride)
  {
    using namespace hute;
    uint32_t const issued = full_rows
        ? bounds.issued_extent_full
        : bounds.issued_extent_tail;
    // A scalar step can reach another row. Include it in the bounds check.
    if (clear_cache_swizzle_stride) {
      control.base_hi_control_bits &= MubufSrsrc::kCacheSwizzleEnableBit;
    }
    uint32_t extent = issued;
    if constexpr (!AssumeAlignedMainloop) {
      uint64_t const cta_offset = uint64_t(
          raw_pointer_cast(g_tile.data()) - ptr_base) * sizeof(Element);
      uint64_t const remaining = bounds.storage_extent_bytes - cta_offset;
      extent = remaining < issued ? uint32_t(remaining) : issued;
    }
    extent = __builtin_amdgcn_readfirstlane(extent);
    return make_mubuf_srsrc(raw_pointer_cast(g_tile.data()), extent, control);
  }

  // Allocate one K half of A in the order expected by the LDS copy.
  template <class ThrMma, class TensorS>
  HUTE_DEVICE static auto make_fragment_a(ThrMma const& mma_thread_slice,
                                           TensorS const& sA) {
    using namespace hute;
    if constexpr (MmaKAtomsPerHalf > 1 && MmaKAtomsPerHalf % 2 != 0) {
      using FragmentLayout = Layout<Shape<_8, Int<MmaMRepeats>, Int<MmaKAtomsPerHalf>>,
                                    Stride<_1, Int<8 * MmaKAtomsPerHalf>, _8>>;
      return make_fragment_like<ElementA>(FragmentLayout{});
    } else {
      Tensor tCsA = mma_thread_slice.partition_A(sA(_, _, _0{}));
      Tensor tCsA_halves = logical_divide(tCsA, make_tile(_, _, Int<MmaKAtomsPerHalf>{}));
      return mma_thread_slice.make_fragment_A(tCsA_halves(_, _, make_coord(_, _0{})));
    }
  }

  template <class ThrCopy, class TensorS>
  HUTE_DEVICE static auto partition_smem_a(ThrCopy const& smem_thr_copy_a,
                                            TensorS const& sA, int consumer_id) {
    using namespace hute;
    if constexpr (MmaKAtomsPerHalf % 2 == 0) {
      Tensor sA_warp = local_tile(sA, Shape<Int<BlockM / WarpM>, Int<BlockK>>{},
                                  make_coord(consumer_id % WarpM, _0{}));
      return smem_thr_copy_a.partition_S(sA_warp);
    } else {
      Tensor tCsA = smem_thr_copy_a.partition_S(sA);
      return tCsA.compose(make_layout(
          Shape<_8, Int<MmaMRepeats>, Int<MmaKRepeats>, Int<Stages>>{}));
    }
  }

  template <class ThrCopy, class TensorR>
  HUTE_DEVICE static auto retile_smem_a(ThrCopy const& smem_thr_copy_a, TensorR& tCrA) {
    using namespace hute;
    Tensor tCrA_copy = smem_thr_copy_a.retile_D(tCrA);
    if constexpr (MmaKAtomsPerHalf % 2 == 0) {
      return tCrA_copy;
    } else {
      return tCrA_copy.compose(make_layout(
          Shape<_8, Int<MmaMRepeats>, Int<MmaKAtomsPerHalf>>{}));
    }
  }

  template <int Half, class TensorA, class TensorB, class Accumulator>
  HUTE_DEVICE static void mma_k_half(TensorA const& tCrA,
                                    TensorB const& tCrB, Accumulator& accum) {
    using namespace hute;
    TiledMma tiled_mma;
    constexpr int k_atom = Half * MmaKAtomsPerHalf;
    hute::gemm(tiled_mma, accum(_, _0{}, _0{}), tCrA(_, _0{}, _0{}),
         tCrB(_, _0{}, Int<k_atom>{}), accum(_, _0{}, _0{}));
    set_warp_priority<3>();
    for_each(make_seq<MmaMRepeats * MmaNRepeats * MmaKAtomsPerHalf - 1>{},
             [&](auto index) {
      constexpr int i = decltype(index)::value + 1;
      constexpr int k = i / (MmaMRepeats * MmaNRepeats);
      constexpr int m = (i / MmaNRepeats) % MmaMRepeats;
      constexpr int n = i % MmaNRepeats;
      hute::gemm(tiled_mma, accum(_, Int<m>{}, Int<n>{}), tCrA(_, Int<m>{}, Int<k>{}),
                 tCrB(_, Int<n>{}, Int<k_atom + k>{}), accum(_, Int<m>{}, Int<n>{}));
    });
    set_warp_priority<0>();
  }

public:
  //
  // Barrier protocol. Producer and consumer warps share one CTA barrier, so
  // both roles issue the same number of s_barrier per K tile:
  //   prologue:  2 (B/A tile 0 issued, then completed)
  //   K tile:    2 (producer: issue/complete A; consumer: two MMA halves)
  //   epilogue:  2 (producer idles while consumers release the A stages)
  //

  // Producer warps: stream A tiles from global memory into LDS.
  //   gA: (BLK_M,BLK_K,k) global tile of this CTA.
  template <
      bool AssumeAlignedMainloop,
      bool AssumeFullOutputTile,
      class TensorA, class ResidueMNK>
  HUTE_DEVICE static void
  producer(
      Params const& params,
      TensorA const& gA_in,
      ResidueMNK residue_mnk,
      int k_tile_count,
      int producer_id,
      int lane_id,
      char* smem_buf)
  {
    using namespace hute;
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_A), SmemLayoutA{});   // (BLK_M,BLK_K,PIPE)
    int const residue_m = int(get<0>(residue_mnk));
    int const residue_k = int(get<2>(residue_mnk));

    MubufSrsrc const srsrc_A = make_operand_srsrc<AssumeAlignedMainloop>(
        gA_in, params.ptr_A, params.bounds_A, params.control_A,
        residue_m >= BlockM,
        (!AssumeFullOutputTile && residue_m < BlockM) ||
            (!AssumeAlignedMainloop && residue_k != 0));
    Tensor gA = make_tensor(make_mubuf_ptr<ElementA const>(srsrc_A), gA_in.layout());
    Tensor cA = make_identity_tensor(Shape<Int<BlockM>, Int<BlockK>>{});

    GmemTiledCopyA gmem_tiled_copy_a;
    uint32_t const copy_thread_idx = uint32_t(producer_id) * WarpSize +
        AThrID{}(uint32_t(lane_id));
    auto gmem_thr_copy_a = gmem_tiled_copy_a.get_slice(copy_thread_idx);
    Tensor tAgA = gmem_thr_copy_a.partition_S(gA);                       // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = [&] {
      if constexpr (APlaneCount == 4) {
        // The layout check proves that rebasing a lane-zero slice gives
        // the same view as partitioning directly by this lane.
        auto warp_slice = gmem_tiled_copy_a.get_slice(
            uint32_t(producer_id) * WarpSize + AThrID{}(_0{}));
        Tensor sA_lane = make_tensor(sA.data() + lane_id * sizeof(uint32_t), sA.layout());
        return warp_slice.partition_D(sA_lane);
      } else {
        return gmem_thr_copy_a.partition_D(sA);
      }
    }();
    Tensor tAcA = tensor<0>(gmem_thr_copy_a.partition_S(cA));
    HUTE_STATIC_ASSERT_V(size<1>(tAgA) == _1{});
    HUTE_STATIC_ASSERT_V(size<2>(tAgA) == _1{});

    // Start single-group copies and the predicated path at a fixed LDS stage.
    constexpr bool SeparatePrologue = !AssumeAlignedMainloop || size<1>(tAcA) == _1{};
    if constexpr (APlaneCount == 4 && AssumeAlignedMainloop && AssumeFullOutputTile) {
      set_warp_priority<1>();
    }
    for_each(make_seq<SeparatePrologue ? 2 : 1>{}, [&](auto pass) {
      constexpr bool prologue = SeparatePrologue && decltype(pass)::value == 0;
      constexpr int k_tile_begin = !SeparatePrologue || prologue ? 0 : 1;
      int const k_tile_end = prologue ? 1 : k_tile_count;
      constexpr bool PairStages = APlaneCount == 4 && AssumeAlignedMainloop;
      constexpr int TileStep = PairStages ? Stages : 1;
      HYTLASS_PRAGMA_NO_UNROLL
      for (int k_tile_base = k_tile_begin; k_tile_base < k_tile_end; k_tile_base += TileStep) {
        for_each(make_seq<TileStep>{}, [&](auto iteration) {
          constexpr int Iteration = decltype(iteration)::value;
          int const k_tile_iter = k_tile_base + Iteration;
          if constexpr (Iteration != 0) {
            if (k_tile_iter >= k_tile_end) return;
          }
          Tensor tAgAk = tensor<0>(uniform_slice_mubuf(
              tAgA, make_coord(_, _0{}, _0{}, uint32_t(k_tile_iter))));
          Tensor tAsAk = [&] {
            if constexpr (PairStages) {
              return tensor<0>(tAsA(_, _0{}, _0{}, Int<(k_tile_begin + Iteration) % Stages>{}));
            } else {
              return tensor<0>(tAsA(_, _0{}, _0{}, k_tile_iter & 1));
            }
          }();
          bool const predicated_k = !AssumeAlignedMainloop &&
              k_tile_iter + 1 == k_tile_count && residue_k != 0;
          if constexpr (APlaneCount == 1) {
            if (!predicated_k) {
              copy(gmem_tiled_copy_a, tAgAk, tAsAk);
            } else {
              constexpr int Packets = ACopyOp::kTransactionCount;
              using Predicate = MubufTransactionMask<Packets>;
              Tensor tApA = make_tensor<Predicate>(make_layout(size<1>(tAcA)));
              HYTLASS_PRAGMA_UNROLL
              for (int group = 0; group < size(tApA); ++group) {
                uint32_t bits = 0;
                HYTLASS_PRAGMA_UNROLL
                for (int packet = 0; packet < Packets; ++packet) {
                  bool const valid = int(get<1>(tAcA(packet * kAlignmentA, group))) <
                      BlockK + residue_k;
                  bits |= uint32_t(valid) << packet;
                }
                tApA(group) = Predicate{bits};
              }
              for_each(make_seq<decltype(size(tApA))::value>{}, [&](auto group) {
                copy(gmem_tiled_copy_a.with(tApA(group)), tAgAk(_, group), tAsAk(_, group));
              });
            }
            asyncmark();
            s_barrier();
            wait_asyncmark<0>();
            s_barrier();
          } else if constexpr (APlaneCount == 4) {
            constexpr int Groups = decltype(size<1>(tAsAk))::value;
            constexpr int Chunks = Groups / ChunkGroups;
            using LdsWord = Copy_Atom<UniversalCopy<uint32_t>, ElementA>;
            Tensor tAsA_scratch = make_tensor(
                make_smem_ptr(storage.smem_A + APlaneStride +
                              producer_id * (ChunkGroups * PanelElements) + lane_id * 4),
                Layout<Shape<_4, Int<ChunkGroups>, Int<ScratchSlots>, Int<APlaneCount - 1>>,
                       Stride<_1, Int<PanelElements>, Int<ScratchSlotElements>,
                              Int<UpperPlaneStride>>>{});

            // Prime both slots. While the consumer computes the second half,
            // overlap each following batch with packing of the older batch.
            // Keep the full-tile and tail batches on separate control paths
            // so their asyncmark dependencies can be tracked independently.
            for_each(make_seq<AssumeAlignedMainloop ? 1 : 2>{}, [&](auto tail) {
              constexpr bool PredicatedK = decltype(tail)::value == 1;
              if constexpr (!AssumeAlignedMainloop) {
                if (predicated_k != PredicatedK) return;
              }
              for_each(make_seq<Chunks + 1>{}, [&](auto step) {
                constexpr int next = decltype(step)::value;
                if constexpr (next < Chunks) {
                  constexpr int first = next * ChunkGroups;
                  constexpr int slot = next % ScratchSlots;
                  for_each(make_seq<APlaneCount>{}, [&](auto plane) {
                    for_each(make_seq<ChunkGroups>{}, [&](auto tx) {
                      auto const group = Int<first>{} + tx;
                      Tensor src_group = tAgAk(_, group);
                      Tensor src = make_tensor(src_group.data() + plane * Int<kAlignmentA>{},
                                               src_group.layout());
                      Tensor dst = [&] {
                        if constexpr (decltype(plane)::value == 0) {
                          return tAsAk(_, group);
                        } else {
                          return tAsA_scratch(_, tx, Int<slot>{}, plane - _1{});
                        }
                      }();
                      if constexpr (!PredicatedK) {
                        copy(gmem_tiled_copy_a, src, dst);
                      } else {
                        int const k_first = int(get<1>(tAcA(_0{}, group))) +
                            int(plane) * kAlignmentA;
                        bool const valid = k_first + kAlignmentA <= BlockK + residue_k;
                        copy(gmem_tiled_copy_a.with(MubufTransactionMask<1>{uint32_t(valid)}),
                             src, dst);
                      }
                    });
                  });
                  asyncmark();
                }
                if constexpr (next == 1) {
                  s_barrier();
                }
                if constexpr (next > 0) {
                  constexpr int first = (next - 1) * ChunkGroups;
                  constexpr int slot = (next - 1) % ScratchSlots;
                  wait_asyncmark<next < Chunks ? 1 : 0>();
                  Tensor tArA = make_tensor<ElementA>(
                      Layout<Shape<_4, Int<ChunkGroups>, Int<APlaneCount>>>{});
                  for_each(make_seq<ChunkGroups>{}, [&](auto tx) {
                    copy(LdsWord{}, tAsAk(_, Int<first>{} + tx), tArA(_, tx, _0{}));
                  });
                  for_each(make_seq<APlaneCount - 1>{}, [&](auto upper) {
                    copy(LdsWord{}, tAsA_scratch(_, _, Int<slot>{}, upper), tArA(_, _, upper + _1{}));
                  });
                  wait_lgkmcnt<0>();
                  Tensor tArA_words = recast<uint32_t>(tArA);
                  for_each(make_seq<ChunkGroups>{}, [&](auto tx) {
                    uint32_t word = tArA_words(_0{}, tx, _0{});
                    for_each(make_seq<APlaneCount - 1>{}, [&](auto upper) {
                      constexpr int plane = decltype(upper)::value + 1;
                      word |= tArA_words(_0{}, tx, Int<plane>{}) << (8 * ASourceBytes * plane);
                    });
                    tArA_words(_0{}, tx, _0{}) = word;
                    copy(LdsWord{}, tArA(_, tx, _0{}), tAsAk(_, Int<first>{} + tx));
                  });
                }
              });
            });
            wait_lgkmcnt<0>();
            s_barrier();
          } else {
            // The low halfword occupies the packed stage. The high halfword
            // uses a single scratch tile shared by both stages.
            Tensor tAsA0 = tensor<0>(tAsA(_, _0{}, _0{}, _0{}));
            Tensor tAsA_scratch = make_tensor(tAsA0.data() + Int<APlaneStride>{}, tAsA0.layout());
            auto tAsA_planes = hute::make_tuple(tAsAk, tAsA_scratch);
            for_each(make_seq<APlaneCount>{}, [&](auto plane) {
              Tensor tAgAp = make_tensor(tAgAk.data() + plane * Int<kAlignmentA>{},
                                         tAgAk.layout());
              auto& tAsAp = get<decltype(plane)::value>(tAsA_planes);
              if (!predicated_k) {
                copy(gmem_tiled_copy_a, tAgAp, tAsAp);
              } else {
                Tensor tApA = make_tensor<bool>(make_layout(size<1>(tAcA)));
                HYTLASS_PRAGMA_UNROLL
                for (int group = 0; group < size(tApA); ++group) {
                  tApA(group) = int(get<1>(tAcA(_0{}, group))) +
                                    int(plane) * kAlignmentA < BlockK + residue_k;
                }
                for_each(make_seq<decltype(size(tApA))::value>{}, [&](auto group) {
                  copy(gmem_tiled_copy_a.with(MubufTransactionMask<1>{uint32_t(tApA(group))}),
                       tAgAp(_, group), tAsAp(_, group));
                });
              }
            });
            asyncmark();
            s_barrier();
            wait_asyncmark<0>();

            using LdsWord = Copy_Atom<UniversalCopy<uint32_t>, ElementA>;
            using Groups = decltype(size<1>(tAsAk));
            Tensor tArA = make_tensor<ElementA>(Layout<Shape<_4, Groups, Int<APlaneCount>>>{});
            for_each(make_seq<APlaneCount>{}, [&](auto plane) {
              copy(LdsWord{}, get<decltype(plane)::value>(tAsA_planes), tArA(_, _, plane));
            });
            wait_lgkmcnt<0>();
            Tensor tArA_words = recast<uint32_t>(tArA);
            for_each(make_seq<Groups::value>{}, [&](auto group) {
              tArA_words(_0{}, group, _0{}) |= tArA_words(_0{}, group, _1{}) << 16;
            });
            copy(LdsWord{}, tArA(_, _, _0{}), tAsAk);
            wait_lgkmcnt<0>();
            s_barrier();
          }
        });
      }
    });

    s_barrier();
    s_barrier();
    if constexpr (APlaneCount == 4 && AssumeAlignedMainloop && AssumeFullOutputTile) {
      set_warp_priority<0>();
    }
  }

  // Consumer warps load B into registers and take A from the two LDS stages.
  template <bool AssumeAlignedMainloop, class TensorB, class ResidueMNK,
            class FrgTensorD>
  HUTE_DEVICE static void consumer(
      Params const& params, TensorB const& gB_in, ResidueMNK residue_mnk,
      int k_tile_count, int consumer_id, int lane_id, FrgTensorD& accum,
      char* smem_buf) {
    using namespace hute;

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    int const residue_n = int(get<1>(residue_mnk));
    int const residue_k = int(get<2>(residue_mnk));
    int const mma_thread_idx = consumer_id * WarpSize + lane_id;

    Tensor sA = make_tensor(make_smem_ptr(storage.smem_A), SmemLayoutA{});

    MubufSrsrc const srsrc_B = make_operand_srsrc<AssumeAlignedMainloop>(
        gB_in, params.ptr_B, params.bounds_B, params.control_B, residue_n >= BlockN,
        !AssumeAlignedMainloop && residue_k != 0);
    Tensor gB = make_tensor(make_mubuf_ptr<ElementB const>(srsrc_B), gB_in.layout());
    Tensor cB = make_identity_tensor(Shape<Int<BlockN>, Int<BlockK>>{});

    TiledMma tiled_mma;
    auto mma_thread_slice = tiled_mma.get_thread_slice(mma_thread_idx);
    SmemTiledCopyA smem_tiled_copy_a;
    auto smem_thr_copy_a = smem_tiled_copy_a.get_slice(
        MmaKAtomsPerHalf % 2 == 0 ? lane_id : mma_thread_idx);
    Tensor tCsA = partition_smem_a(smem_thr_copy_a, sA, consumer_id);
    Tensor tCrA = make_fragment_a(mma_thread_slice, sA);
    Tensor tCrA_copy = retile_smem_a(smem_thr_copy_a, tCrA);

    GmemTiledCopyB gmem_tiled_copy_b;
    auto gmem_thr_copy_b = gmem_tiled_copy_b.get_slice(uint32_t(mma_thread_idx));
    Tensor tBgB = gmem_thr_copy_b.partition_S(gB);                        // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBcB = tensor<0>(gmem_thr_copy_b.partition_S(cB));              // (atom,group)
    HUTE_STATIC_ASSERT_V(size<1>(tBgB) == _1{});
    HUTE_STATIC_ASSERT_V(size<2>(tBgB) == _1{});

    auto frg_layout_b = make_ordered_layout(
        shape(mma_thread_slice.partition_B(cB)), Step<_0, _2, _1>{});
    constexpr int FragmentElements = cosize(decltype(frg_layout_b){});
    constexpr int FragmentBytes = FragmentElements * sizeof(ElementB);
    static_assert(FragmentBytes % sizeof(uint128_t) == 0);
    using BStorage = Layout<Int<FragmentBytes / sizeof(uint128_t)>>;
    Tensor tCrB_raw0 = make_tensor<uint128_t>(BStorage{});
    Tensor tCrB_raw1 = make_tensor<uint128_t>(BStorage{});
    Tensor tCrB0 = make_tensor(recast<ElementB>(tCrB_raw0).data(), frg_layout_b);
    Tensor tCrB1 = make_tensor(recast<ElementB>(tCrB_raw1).data(), frg_layout_b);
    Tensor tBrB0 = gmem_thr_copy_b.retile_D(tCrB0);
    Tensor tBrB1 = gmem_thr_copy_b.retile_D(tCrB1);
    HUTE_STATIC_ASSERT_V(size<1>(tBrB0) == _1{});
    HUTE_STATIC_ASSERT_V(size<2>(tBrB0) == _1{});
    HUTE_STATIC_ASSERT_V(size<0>(tBrB0) == size(tBcB));
    auto tCrB = hute::make_tuple(tCrB0, tCrB1);
    auto tBrB = hute::make_tuple(tensor<0>(tBrB0), tensor<0>(tBrB1));

    constexpr int Reads = MmaKAtomsPerHalf % 2 == 0
        ? MmaKAtomsPerHalf / 2 : MmaKAtomsPerHalf;
    // A layout with an uneven K factor uses explicit LDS atom coordinates.
    constexpr bool GroupedLdsReads = has_single_bit(Reads);
    Tensor tCsA_halves = logical_divide(
        tCsA, make_tile(_, _, Int<GroupedLdsReads ? Reads : 1>{}, _));

    // Specialize the stage and schedule before inlining each K tile. Keep
    // the normal and skewed loops in mutually exclusive branches.
    enum Phase { Prefetch, Normal, FirstSkewed, SteadySkewed };
    auto run_k_tile = [&](auto pipe, auto step, int k_tile_iter) {
      constexpr int stage = decltype(pipe)::value;
      constexpr int next_stage = stage ^ 1;
      constexpr int phase = decltype(step)::value;
      constexpr bool skewed = phase == FirstSkewed || phase == SteadySkewed;

      if constexpr (phase != Prefetch) {
        if constexpr (skewed && phase != FirstSkewed) {
          wait_lgkmcnt<0>();
          mma_k_half<1>(tCrA, get<next_stage>(tCrB), accum);
        }
        if constexpr (GroupedLdsReads) {
          Tensor tCsAk = tCsA_halves(_, _, make_coord(_, _0{}), Int<stage>{});
          for_each(make_seq<MmaMRepeats>{}, [&](auto m) {
            copy(smem_tiled_copy_a, tCsAk(_, m, _), tCrA_copy(_, m, _));
          });
        } else {
          for_each(make_seq<MmaMRepeats>{}, [&](auto m) {
            for_each(make_seq<Reads>{}, [&](auto k) {
              copy(smem_tiled_copy_a, tCsA(_, m, k, Int<stage>{}),
                   tCrA_copy(_, m, k));
            });
          });
        }
        if constexpr (skewed) {
          s_barrier();
        }
        wait_lgkmcnt<0>();
        mma_k_half<0>(tCrA, get<stage>(tCrB), accum);
        if constexpr (!skewed) {
          s_barrier();
        }
        if constexpr (GroupedLdsReads) {
          Tensor tCsAk = tCsA_halves(_, _, make_coord(_, _1{}), Int<stage>{});
          for_each(make_seq<MmaMRepeats>{}, [&](auto m) {
            copy(smem_tiled_copy_a, tCsAk(_, m, _), tCrA_copy(_, m, _));
          });
        } else {
          for_each(make_seq<MmaMRepeats>{}, [&](auto m) {
            for_each(make_seq<Reads>{}, [&](auto k) {
              constexpr int k_read = Reads + decltype(k)::value;
              copy(smem_tiled_copy_a, tCsA(_, m, Int<k_read>{}, Int<stage>{}),
                   tCrA_copy(_, m, k));
            });
          });
        }
      }

      if (phase == Prefetch || k_tile_iter + 1 < k_tile_count) {
        Tensor tBgBk = tensor<0>(uniform_slice_mubuf(tBgB,
            make_coord(_, _0{}, _0{}, uint32_t(k_tile_iter + 1))));
        Tensor tBrBk = get<next_stage>(tBrB);
        constexpr int Groups = decltype(size<1>(tBgBk))::value;
        constexpr int Packets = BCopyOp::kTransactionCount;
        using Predicate = MubufTransactionMask<Packets>;
        bool const predicated_k = !AssumeAlignedMainloop &&
            k_tile_iter + 2 == k_tile_count && residue_k != 0;
        // Issue the first MMA operand last so the other B loads retire with it.
        if (!predicated_k) {
          for_each(make_seq<Groups>{}, [&](auto issued) {
            auto const group = Int<Groups - 1 - decltype(issued)::value>{};
            if constexpr (BCopyOp::kTransactionBytes < sizeof(uint32_t)) {
              Tensor tBrB_word = make_tensor<ElementB>(Layout<Int<GmemCopyAtomB::NumValDst>>{});
              copy(gmem_tiled_copy_b, tBgBk(_, group), tBrB_word);
              copy(Copy_Atom<UniversalCopy<uint32_t>, ElementB>{}, tBrB_word, tBrBk(_, group));
            } else {
              copy(gmem_tiled_copy_b, tBgBk(_, group), tBrBk(_, group));
            }
          });
        } else {
          Tensor tBpB = make_tensor<Predicate>(make_layout(size<1>(tBcB)));
          HYTLASS_PRAGMA_UNROLL
          for (int group = 0; group < size(tBpB); ++group) {
            uint32_t bits = 0;
            HYTLASS_PRAGMA_UNROLL
            for (int packet = 0; packet < Packets; ++packet) {
              bool const valid = int(get<1>(tBcB(packet * kAlignmentB, group))) <
                  BlockK + residue_k;
              bits |= uint32_t(valid) << packet;
            }
            tBpB(group) = Predicate{bits};
          }
          for_each(make_seq<Groups>{}, [&](auto issued) {
            auto const group = Int<Groups - 1 - decltype(issued)::value>{};
            if constexpr (BCopyOp::kTransactionBytes < sizeof(uint32_t)) {
              Tensor tBrB_word = make_tensor<ElementB>(Layout<Int<GmemCopyAtomB::NumValDst>>{});
              copy(gmem_tiled_copy_b.with(tBpB(group)), tBgBk(_, group), tBrB_word);
              copy(Copy_Atom<UniversalCopy<uint32_t>, ElementB>{}, tBrB_word, tBrBk(_, group));
            } else {
              copy(gmem_tiled_copy_b.with(tBpB(group)), tBgBk(_, group), tBrBk(_, group));
            }
          });
        }
      }

      if constexpr (phase == Prefetch) {
        s_barrier();
      } else {
        wait_lgkmcnt<0>();
        if constexpr (!skewed) {
          mma_k_half<1>(tCrA, get<stage>(tCrB), accum);
        }
      }
      s_barrier();
    };

    clear(accum);
    run_k_tile(_1{}, Int<Prefetch>{}, -1);
    if (consumer_id < ConsumerCount / 2) {
      HYTLASS_PRAGMA_NO_UNROLL
      for (int k_tile_iter = 0; k_tile_iter < k_tile_count; k_tile_iter += 2) {
        run_k_tile(_0{}, Int<Normal>{}, k_tile_iter);
        if (k_tile_iter + 1 < k_tile_count) {
          run_k_tile(_1{}, Int<Normal>{}, k_tile_iter + 1);
        }
      }
    } else if ((k_tile_count & 1) != 0) {
      run_k_tile(_0{}, Int<FirstSkewed>{}, 0);
      HYTLASS_PRAGMA_NO_UNROLL
      for (int k_tile_iter = 1; k_tile_iter < k_tile_count - 1; k_tile_iter += 2) {
        run_k_tile(_1{}, Int<SteadySkewed>{}, k_tile_iter);
        run_k_tile(_0{}, Int<SteadySkewed>{}, k_tile_iter + 1);
      }
      wait_lgkmcnt<0>();
      mma_k_half<1>(tCrA, tCrB0, accum);
    } else {
      run_k_tile(_0{}, Int<FirstSkewed>{}, 0);
      HYTLASS_PRAGMA_NO_UNROLL
      for (int k_tile_iter = 1; k_tile_iter < k_tile_count - 1; k_tile_iter += 2) {
        run_k_tile(_1{}, Int<SteadySkewed>{}, k_tile_iter);
        run_k_tile(_0{}, Int<SteadySkewed>{}, k_tile_iter + 1);
      }
      run_k_tile(_1{}, Int<SteadySkewed>{}, k_tile_count - 1);
      wait_lgkmcnt<0>();
      mma_k_half<1>(tCrA, tCrB1, accum);
    }
  }
};

} // namespace hytlass::gemm::collective
