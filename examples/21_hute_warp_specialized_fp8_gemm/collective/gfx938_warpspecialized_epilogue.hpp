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

#include "hute/tensor.hpp"

#include "hute/algorithm/clear.hpp"
#include "hute/algorithm/copy.hpp"
#include "hute/arch/synchronization.hpp"
#include "hute/atom/copy_atom.hpp"
#include "hute/atom/mma_atom.hpp"
#include "hute/swizzle_layout.hpp"

#include "hytlass/detail/helper_macros.hpp"
#include "hytlass/epilogue/thread/linear_combination.h"
#include "hytlass/hip_host_adapter.hpp"
#include "hytlass/hytlass.h"
#include "hytlass/numeric_conversion.h"

#include "dispatch_policy_extra.hpp"

namespace hytlass::epilogue::collective {

inline constexpr int Gfx938EpilogueMChunks = 2;

namespace detail {

// One (EPI_M,EPI_N) staging chunk per consumer warp: half of the warp's
// accumulator rows by all of its columns.
template <class EpilogueTile, int ConsumerCount>
HUTE_HOST_DEVICE constexpr auto make_gfx938_wasp_epilogue_smem_layout() {
  using namespace hute;
  constexpr int rows = size<0>(EpilogueTile{});
  constexpr int columns = size<1>(EpilogueTile{});
  if constexpr ((columns & (columns - 1)) == 0) {
    return composition(
        Swizzle<3, 2, 3>{},
        Layout<Shape<Int<rows>, Int<columns>, Int<ConsumerCount>>,
               Stride<Int<columns>, _1, Int<rows * columns>>>{});
  } else {
    return tile_to_shape(
        composition(Swizzle<3, 2, 3>{},
                    Layout<Shape<_16, _32>, Stride<_32, _1>>{}),
        Shape<Int<rows>, Int<columns>, Int<ConsumerCount>>{});
  }
}

} // namespace detail

/// Warp-specialized gfx938 epilogue.
///
/// Each consumer warp owns a (BLK_M/WarpM, BLK_N/WarpN) sub-tile of the
/// accumulators and stores it in two M chunks. Per chunk:
///   accumulators -> compute -> tCrD -> (R2S) sC -> (S2R) tDrD -> (R2G) gD
/// The smem buffer sC holds one (EPI_M,EPI_N) chunk per consumer warp, so
/// warps never synchronize with each other.
template <
    class TileShape_,
    class EpilogueTile_,
    class StrideC_,
    class StrideD_,
    class ThreadEpilogueOp_,
    class CopyAtomG2R_,
    class CopyAtomR2S_,
    class TiledCopyS2R_,
    class CopyAtomR2G_>
class Gfx938WarpSpecializedEpilogue {
public:
  //
  // Type Aliases
  //
  using TileShape = TileShape_;
  using EpilogueTile = EpilogueTile_;
  using StrideC = StrideC_;
  using StrideD = StrideD_;
  using ThreadEpilogueOp = ThreadEpilogueOp_;
  using CopyAtomG2R = CopyAtomG2R_;
  using CopyAtomR2S = CopyAtomR2S_;
  using TiledCopyS2R = TiledCopyS2R_;
  using CopyAtomR2G = CopyAtomR2G_;

  using ElementAccumulator = typename ThreadEpilogueOp::ElementAccumulator;
  using ElementCompute = typename ThreadEpilogueOp::ElementCompute;
  using ElementScalar = typename ThreadEpilogueOp::ElementScalar;
  using ElementOutput = typename ThreadEpilogueOp::ElementOutput;
  using ElementC = typename ThreadEpilogueOp::ElementC;
  using ElementD = typename ThreadEpilogueOp::ElementD;
  using FragmentAccumulator = typename ThreadEpilogueOp::FragmentAccumulator;
  using FragmentSource = typename ThreadEpilogueOp::FragmentSource;
  using FragmentOutput = typename ThreadEpilogueOp::FragmentOutput;

  using GmemTiledCopyC = void;
  using GmemTiledCopyD = void;

  static_assert(hute::is_static<TileShape>::value && hute::rank(TileShape{}) == 3);
  static_assert(hute::is_static<EpilogueTile>::value && hute::rank(EpilogueTile{}) == 2);
  static constexpr int BlockM = hute::size<0>(TileShape{});
  static constexpr int BlockN = hute::size<1>(TileShape{});
  static constexpr int WarpSize = 64;
  static_assert(BlockM > 0 && BlockM % Gfx938EpilogueMChunks == 0 && BlockN > 0);
  static_assert(hute::size<0>(EpilogueTile{}) == BlockM / Gfx938EpilogueMChunks &&
                hute::size<1>(EpilogueTile{}) == BlockN);
  static constexpr int kAlignmentC = CopyAtomG2R::NumValSrc;
  static constexpr int kAlignmentD = CopyAtomR2G::NumValSrc;

  using DispatchPolicy = hytlass::gemm::EpilogueGfx938WarpSpecialized;

  struct SharedStorage {
    alignas(16) ElementD smem_C[(BlockM / Gfx938EpilogueMChunks) * BlockN];
  };

  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  static_assert(ThreadEpilogueOp::kCount == 2,
                "gfx938 WarpSpecialized epilogue requires two-element fragments.");
  static_assert(SharedStorageSize<=65536);
  static_assert(hute::is_same_v<ElementC,hytlass::bfloat16_t> && hute::is_same_v<ElementD,hytlass::bfloat16_t>);
  static_assert(hute::is_same_v<ElementAccumulator,float> && hute::is_same_v<ElementCompute,float>);

  template <class TiledMma>
  static constexpr bool is_compatible_mma() {
    using namespace hute;
    constexpr TiledMma tiled_mma{};
    using AtomShapeMNK = typename TiledMma::AtomShape_MNK;
    using ThrLayoutVMNK = typename TiledMma::ThrLayoutVMNK;
    constexpr int AtomM = size<0>(AtomShapeMNK{});
    constexpr int AtomN = size<1>(AtomShapeMNK{});

    constexpr int WarpM = size<1>(ThrLayoutVMNK{});
    constexpr int WarpN = size<2>(ThrLayoutVMNK{});
    constexpr int EpiM = BlockM / (Gfx938EpilogueMChunks * WarpM);
    constexpr int EpiN = BlockN / WarpN;
    if constexpr (!is_same_v<ElementAccumulator, typename TiledMma::ValTypeC> ||
                  tile_size<0>(tiled_mma) != BlockM || tile_size<1>(tiled_mma) != BlockN ||
                  size<0>(ThrLayoutVMNK{}) != WarpSize || size<3>(ThrLayoutVMNK{}) != 1 ||
                  BlockM % (Gfx938EpilogueMChunks * WarpM * AtomM) != 0 ||
                  BlockN % (WarpN * AtomN) != 0) {
      return false;
    } else {
      constexpr auto coords = make_identity_tensor(take<0, 2>(TileShape{}));
      constexpr auto tCcD = tiled_mma.get_thread_slice(0).partition_C(coords);
      constexpr auto atom_c = typename TiledMma::AtomLayoutC_TV{};
      constexpr auto cta_c = tiled_mma.get_layoutC_TV();
      if constexpr (size<0>(tCcD) != 4 ||
                    size<1>(tCcD) * AtomM != Gfx938EpilogueMChunks * EpiM ||
                    size<2>(tCcD) * AtomN != EpiN) {
        return false;
      }

      // The value and repeat modes are common to every thread. Both phases
      // must walk the warp's rows in atom order, with four adjacent columns.
      for (int v = 0; v < 4; ++v) {
        if (tCcD(v, 0, 0) != make_coord(0, v)) return false;
      }
      for (int m = 0; m < size<1>(tCcD); ++m) {
        if (tCcD(0, m, 0) != make_coord(m * AtomM, 0)) return false;
      }
      for (int n = 0; n < size<2>(tCcD); ++n) {
        if (tCcD(0, 0, n) != make_coord(0, n * AtomN)) return false;
      }
      for (int warp = 0; warp < WarpM * WarpN; ++warp) {
        int const warp_m = EpiM * Gfx938EpilogueMChunks * (warp % WarpM);
        int const warp_n = EpiN * (warp / WarpM);
        for (int lane = 0; lane < WarpSize; ++lane) {
          int const atom_offset = atom_c(lane, _0{});
          int const m = warp_m + atom_offset % AtomM;
          int const n = warp_n + atom_offset / AtomM;
          if (cta_c(warp * WarpSize + lane, _0{}) != m + BlockM * n) {
            return false;
          }
        }
      }
      return true;
    }
  }

  // Host side epilogue arguments
  struct Arguments {
    typename ThreadEpilogueOp::Params thread{};
    ElementC const* ptr_C = nullptr;
    StrideC dC{};
    ElementD* ptr_D = nullptr;
    StrideD dD{};
  };

  // Device side epilogue params
  using Params = Arguments;

  //
  // Methods
  //

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(
      [[maybe_unused]] ProblemShape const& _,
      Arguments const& args,
      [[maybe_unused]] void* workspace)
  {
    return args;
  }

  template <class ProblemShape>
  static size_t
  get_workspace_size(ProblemShape const&, Arguments const&)
  {
    return 0;
  }

  template <class ProblemShape>
  static hytlass::Status
  initialize_workspace(
      ProblemShape const&,
      Arguments const&,
      void*,
      hipStream_t,
      HipHostAdapter* = nullptr)
  {
    return hytlass::Status::kSuccess;
  }

  template <class ProblemShape>
  HYTLASS_HOST_DEVICE static bool
  can_implement(ProblemShape const& problem_shape, Arguments const& args)
  {
    using namespace hute;
    auto problem_shape_mnkl = append<4>(problem_shape, Int<1>{});
    int const M = int(get<0>(problem_shape_mnkl));
    int const N = int(get<1>(problem_shape_mnkl));
    int const K = int(get<2>(problem_shape_mnkl));
    int const L = int(get<3>(problem_shape_mnkl));
    if (M < 0 || N < 0 || K < 0 || L < 0) {
      return false;
    }
    if (M == 0 || N == 0 || L == 0) {
      return true;
    }
    if (!can_implement_output<kAlignmentD>(args.ptr_D, args.dD, M, N, L)) {
      return false;
    }

    bool const source_may_be_needed =
        args.thread.beta_ptr != nullptr ||
        args.thread.beta_ptr_array != nullptr ||
        args.thread.beta != ElementCompute(0);
    return !source_may_be_needed ||
        can_implement_output<kAlignmentC>(args.ptr_C, args.dC, M, N, L);
  }

  // True when the epilogue is D = convert(accumulators): alpha = 1, beta = 0
  // and no scalar pointers or pointer arrays.
  HYTLASS_HOST_DEVICE static bool
  is_identity(Params const& params)
  {
    auto const& thread = params.thread;
    return thread.alpha == ElementCompute(1) && thread.beta == ElementCompute(0) &&
        thread.alpha_ptr == nullptr && thread.beta_ptr == nullptr &&
        thread.alpha_ptr_array == nullptr && thread.beta_ptr_array == nullptr;
  }

  HYTLASS_HOST_DEVICE explicit
  Gfx938WarpSpecializedEpilogue(Params const& params_)
      : params(params_)
  {}

  HYTLASS_DEVICE bool
  is_source_needed() const
  {
    return ThreadEpilogueOp(params.thread).is_source_needed();
  }

  template <
      bool AssumeFullOutputTile = false,
      bool IdentityEpilogue = false,
      class ProblemShapeMNKL,
      class BlockShapeMNK,
      class BlockCoordMNKL,
      class FrgEngine,
      class FrgLayout,
      class TiledMma,
      class ResidueMNK>
  HYTLASS_DEVICE void
  operator()(
      ProblemShapeMNKL problem_shape_mnkl,
      BlockShapeMNK blk_shape_mnk,
      BlockCoordMNKL blk_coord_mnkl,
      hute::Tensor<FrgEngine, FrgLayout> const& accumulators,
      TiledMma tiled_mma,
      ResidueMNK residue_mnk,
      int thread_idx,
      char* smem_buf)
  {
    using namespace hute;
    static_assert(is_rmem<FrgEngine>::value);
    static_assert(is_same_v<typename Tensor<FrgEngine, FrgLayout>::value_type, ElementAccumulator>);
    static_assert(size<0>(BlockShapeMNK{}) == BlockM && size<1>(BlockShapeMNK{}) == BlockN);
    static_assert(is_compatible_mma<TiledMma>(),
                  "The supplied MMA does not match the epilogue C partition.");
    using ThrLayoutVMNK = typename TiledMma::ThrLayoutVMNK;
    constexpr int WarpM = size<1>(ThrLayoutVMNK{});
    constexpr int WarpN = size<2>(ThrLayoutVMNK{});
    constexpr int EpiM = BlockM / (Gfx938EpilogueMChunks * WarpM);
    constexpr int EpiN = BlockN / WarpN;
    using WarpTile = Shape<Int<EpiM>, Int<EpiN>>;
    constexpr int MmaMRepeats = size<1>(FrgLayout{});
    constexpr int MmaNRepeats = size<2>(FrgLayout{});
    constexpr int MmaMRepeatsPerChunk = MmaMRepeats / Gfx938EpilogueMChunks;
    using AtomShapeMNK = typename TiledMma::AtomShape_MNK;
    static_assert(rank(FrgLayout{}) == 3 && size<0>(FrgLayout{}) == 4,
                  "The epilogue requires four accumulator values per lane and MMA.");
    static_assert(MmaMRepeats % Gfx938EpilogueMChunks == 0 &&
                      MmaMRepeatsPerChunk * size<0>(AtomShapeMNK{}) == EpiM &&
                      MmaNRepeats * size<1>(AtomShapeMNK{}) == EpiN,
                  "The accumulator fragment must cover the epilogue chunks.");

    // Separate out problem shape for convenience
    int const M = int(get<0>(problem_shape_mnkl));
    int const N = int(get<1>(problem_shape_mnkl));
    int const L = int(get<3>(problem_shape_mnkl));
    int const m_coord = int(get<0>(blk_coord_mnkl));
    int const n_coord = int(get<1>(blk_coord_mnkl));
    int const l_coord = int(get<3>(blk_coord_mnkl));
    int const residue_m = int(get<0>(residue_mnk));
    int const residue_n = int(get<1>(residue_mnk));
    int const lane_idx = thread_idx & (WarpSize - 1);
    int const warp_idx = __builtin_amdgcn_readfirstlane(int(uint32_t(thread_idx) / WarpSize));

    // Represent the full output tensors and slice the CTA tile
    Tensor mD_mnl = make_tensor(
        make_gmem_ptr(params.ptr_D),
        make_layout(make_shape(M, N, L), params.dD));                         // (m,n,l)
    Tensor gD_mnl = local_tile(
        mD_mnl, blk_shape_mnk, make_coord(_, _, _), Step<_1, _1, X>{});      // (BLK_M,BLK_N,m,n,l)
    Tensor gD = gD_mnl(_, _, m_coord, n_coord, l_coord);                    // (BLK_M,BLK_N)
    Tensor cD = make_identity_tensor(take<0, 2>(blk_shape_mnk));            // (BLK_M,BLK_N) -> (blk_m,blk_n)

    // Epilogue chunks of this consumer warp
    WarpTile epi_tile;
    int const warp_epi_m = Gfx938EpilogueMChunks * (warp_idx % WarpM);
    int const warp_epi_n = warp_idx / WarpM;
    ThreadEpilogueOp epilogue_op(
        IdentityEpilogue ? typename ThreadEpilogueOp::Params{} : params.thread, l_coord);
    bool const source_needed = epilogue_op.is_source_needed();
    bool const alpha_is_identity = epilogue_op.is_alpha_identity();

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    constexpr auto smem_layout =
        detail::make_gfx938_wasp_epilogue_smem_layout<WarpTile, WarpM * WarpN>();
    static_assert(cosize(smem_layout) == (BlockM / Gfx938EpilogueMChunks) * BlockN);
    auto smem = make_smem_ptr(storage.smem_C);
    Tensor sC_all = make_tensor(smem, smem_layout);
    Tensor sC = sC_all(_, _, warp_idx);

    // Fold both M phases onto the same LDS tile within each consumer warp.
    auto cta_to_warp_storage = make_layout(
        make_shape(make_shape(Int<EpiM>{}, Int<Gfx938EpilogueMChunks>{}, Int<WarpM>{}),
                   make_shape(Int<EpiN>{}, Int<WarpN>{})),
        make_stride(make_stride(_1{}, _0{}, Int<EpiM * EpiN>{}),
                    make_stride(Int<EpiM>{}, Int<EpiM * EpiN * WarpM>{})));
    Tensor sC_cta = make_tensor(smem, composition(smem_layout, cta_to_warp_storage));
    // Unsigned rank arithmetic shortens the shared LDS and source-C indexing
    // for the power-of-two swizzle. The 16x32 tiled layout favors signed ranks.
    using MmaThreadIndex = conditional_t<
        !IdentityEpilogue && has_single_bit(uint32_t(EpiN)), uint32_t, int>;
    auto mma_thread_slice = tiled_mma.get_thread_slice(MmaThreadIndex(thread_idx));
    Tensor tCsC = mma_thread_slice.partition_C(sC_cta);

    // S2R: reload in the global-store layout
    TiledCopyS2R smem_tiled_copy_d;
    auto smem_thr_copy_d = smem_tiled_copy_d.get_slice(lane_idx);
    Tensor tDsC = smem_thr_copy_d.partition_S(sC);                          // ((Atom,AtomNum),ATOM_M,ATOM_N)

    Tensor tCcD = mma_thread_slice.partition_C(cD);                         // (MMA,MMA_M,MMA_N) -> (blk_m,blk_n)

    HYTLASS_PRAGMA_UNROLL
    for (int epi_m = 0; epi_m < Gfx938EpilogueMChunks; ++epi_m) {
      auto epi_coord = make_coord(warp_epi_m + epi_m, warp_epi_n);
      Tensor cDt = local_tile(cD, epi_tile, epi_coord);                     // (EPI_M,EPI_N)
      if constexpr (!AssumeFullOutputTile) {
        auto const first = cDt(_0{}, _0{});
        if (int(get<0>(first)) >= residue_m || int(get<1>(first)) >= residue_n) {
          continue;
        }
      }
      auto const last = cDt(Int<EpiM-1>{}, Int<EpiN-1>{});
      bool const step_is_full = AssumeFullOutputTile ||
          (int(get<0>(last)) < residue_m &&
           int(get<1>(last)) < residue_n);

      // Step 1. Elementwise operation with conversion
      Tensor tCrD = make_tensor<ElementD>(make_ordered_layout(              // (MMA,MMA_M/2,MMA_N)
          make_shape(size<0>(accumulators), Int<MmaMRepeatsPerChunk>{}, Int<MmaNRepeats>{}),
          Step<_0,_2,_1>{}));
      // Each (pair, m, n) handles adjacent accumulators at indices
      // 2 * pair and 2 * pair + 1.
      if (source_needed) {
        Tensor mC_mnl = make_tensor(
            make_gmem_ptr(params.ptr_C),
            make_layout(make_shape(M, N, L), params.dC));                   // (m,n,l)
        Tensor gC_mnl = local_tile(
            mC_mnl, blk_shape_mnk, make_coord(_, _, _), Step<_1, _1, X>{}); // (BLK_M,BLK_N,m,n,l)
        Tensor gC = gC_mnl(_, _, m_coord, n_coord, l_coord);                // (BLK_M,BLK_N)
        Tensor tCgC = mma_thread_slice.partition_C(gC);                     // (MMA,MMA_M,MMA_N)
        constexpr int values = kAlignmentC;
        static_assert(4 % values == 0);
        auto c_copy_layout = make_layout(Shape<Int<values>, Int<4 / values>>{});
        HYTLASS_PRAGMA_UNROLL
        for (int m = 0; m < MmaMRepeatsPerChunk; ++m) {
          HYTLASS_PRAGMA_UNROLL
          for (int n = 0; n < MmaNRepeats; ++n) {
            int const mma_m = epi_m * MmaMRepeatsPerChunk + m;
            Tensor tCrC = make_tensor<ElementC>(Layout<_4>{});
            Tensor tCgCv = coalesce(tCgC(_, mma_m, n));
            HUTE_STATIC_ASSERT_V(stride<0>(tCgCv) == _1{});
            Tensor tCgCp = tCgCv.compose(c_copy_layout);
            Tensor tCrCp = tCrC.compose(c_copy_layout);
            if constexpr (AssumeFullOutputTile) {
              copy(CopyAtomG2R{}, tCgCp, tCrCp);
            } else {
              HYTLASS_PRAGMA_UNROLL
              for (int packet = 0; packet < size<1>(tCrCp); ++packet) {
                auto const coord = tCcD(packet * values, mma_m, n);
                if (int(get<0>(coord)) < residue_m &&
                    int(get<1>(coord)) < residue_n) {
                  copy(CopyAtomG2R{}, tCgCp(_, packet), tCrCp(_, packet));
                } else {
                  clear(tCrCp(_, packet));
                }
              }
            }
            HYTLASS_PRAGMA_UNROLL
            for (int pair = 0; pair < 2; ++pair) {
              int const v0 = pair * 2;
              int const v1 = v0 + 1;
              FragmentOutput converted = epilogue_op.apply_vector2(
                  accumulators(v0, mma_m, n), accumulators(v1, mma_m, n),
                  tCrC(v0), tCrC(v1));
              tCrD(v0, m, n) = converted[0];
              tCrD(v1, m, n) = converted[1];
            }
          }
        }
      } else if (!alpha_is_identity) {
#pragma unroll
        for (int m = 0; m < MmaMRepeatsPerChunk; ++m) {
#pragma unroll
          for (int n = 0; n < MmaNRepeats; ++n) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
              int const mma_m = epi_m * MmaMRepeatsPerChunk + m;
              FragmentOutput converted = epilogue_op.apply_vector2(
                  accumulators(pair * 2, mma_m, n),
                  accumulators(pair * 2 + 1, mma_m, n));
              tCrD(pair * 2, m, n) = converted[0];
              tCrD(pair * 2 + 1, m, n) = converted[1];
            }
          }
        }
      } else {
        hytlass::NumericArrayConverter<
            ElementD,
            ElementAccumulator,
            ThreadEpilogueOp::kCount,
            ThreadEpilogueOp::kRound> convert;
#pragma unroll
        for (int m = 0; m < MmaMRepeatsPerChunk; ++m) {
#pragma unroll
          for (int n = 0; n < MmaNRepeats; ++n) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
              int const mma_m = epi_m * MmaMRepeatsPerChunk + m;
              FragmentOutput converted = convert(
                  accumulators(pair * 2, mma_m, n),
                  accumulators(pair * 2 + 1, mma_m, n));
              tCrD(pair * 2, m, n) = converted[0];
              tCrD(pair * 2 + 1, m, n) = converted[1];
            }
          }
        }
      }

      // Step 2. Copy to SMEM
      HYTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MmaMRepeatsPerChunk; ++m) {
        int const mma_m = epi_m * MmaMRepeatsPerChunk + m;
        if constexpr (IdentityEpilogue) {
          // Keep each MMA's two BF16 pairs together when copying across N.
          auto packets = make_layout(Shape<Shape<_2, _2>, Int<MmaNRepeats>>{});
          auto src = tCrD(_, m, _).compose(packets);
          auto dst = tCsC(_, mma_m, _).compose(packets);
          copy(CopyAtomR2S{}, src, dst);
        } else {
          auto pairs = make_layout(Shape<_2, _2>{});
          HYTLASS_PRAGMA_UNROLL
          for (int n = 0; n < MmaNRepeats; ++n) {
            auto src = tCrD(_, m, n).compose(pairs);
            auto dst = tCsC(_, mma_m, n).compose(pairs);
            copy(CopyAtomR2S{}, src, dst);
          }
        }
      }
      // Step 3. Wait for SMEM writes of this warp to complete
      wait_lgkmcnt<0>();

      // Step 4. Copy from SMEM into a fragment
      Tensor tDrD = make_tensor<ElementD>(make_layout(shape(tDsC)));        // ((Atom,AtomNum),ATOM_M,ATOM_N)
      static_assert(alignof(decltype(tDrD)) >= 16);
      Tensor tDrD_vec = make_tensor(tDrD.data(),                            // (VEC,ATOM_M,ATOM_N)
          coalesce(tDrD.layout(), Step<_1,_1,_1>{}));
      Tensor gDt = local_tile(gD, epi_tile, epi_coord);                     // (EPI_M,EPI_N)
      Tensor tDcD = smem_thr_copy_d.partition_D(cDt);                       // ((Atom,AtomNum),ATOM_M,ATOM_N)
      Tensor tDgD = smem_thr_copy_d.partition_D(gDt);                       // ((Atom,AtomNum),ATOM_M,ATOM_N)
      constexpr int kVec = decltype(size<0>(tDrD_vec))::value;
      copy(smem_tiled_copy_d, tDsC, tDrD);
      wait_lgkmcnt<0>();

      // The host validated N and the row origins at this Copy width.
      // Consequently, the packet's first coordinate predicates the whole copy.
      constexpr int values = CopyAtomR2G::NumValSrc;
      static_assert(kVec % values == 0);
      auto const last_coord = tDcD(Int<kVec - 1>{},
          Int<decltype(size<1>(tDcD))::value - 1>{},
          Int<decltype(size<2>(tDcD))::value - 1>{});
      bool const full = step_is_full ||
          (int(get<0>(last_coord)) < residue_m && int(get<1>(last_coord)) < residue_n);
      auto d_copy_layout = make_layout(Shape<Int<values>, Int<kVec / values>>{});
      HYTLASS_PRAGMA_UNROLL
      for (int n = 0; n < size<2>(tDgD); ++n) {
        HYTLASS_PRAGMA_UNROLL
        for (int m = 0; m < size<1>(tDgD); ++m) {
          Tensor tDgDv = coalesce(tDgD(_, m, n));
          HUTE_STATIC_ASSERT_V(stride<0>(tDgDv) == _1{});
          Tensor tDgDp = tDgDv.compose(d_copy_layout);
          Tensor tDrDp = tDrD_vec(_, m, n).compose(d_copy_layout);
          if (full) {
            copy(CopyAtomR2G{}, tDrDp, tDgDp);
          } else if (int(get<0>(tDcD(_0{}, m, n))) < residue_m) {
            HYTLASS_PRAGMA_UNROLL
            for (int packet = 0; packet < size<1>(tDgDp); ++packet) {
              if (int(get<1>(tDcD(packet * values, m, n))) < residue_n) {
                copy(CopyAtomR2G{}, tDrDp(_, packet), tDgDp(_, packet));
              }
            }
          }
        }
      }
    }
  }

private:
  template <int Alignment, class Element, class Stride>
  HYTLASS_HOST_DEVICE static bool can_implement_output(
      Element const* ptr, Stride const& stride, int M, int N, int L) {
    using namespace hute;
    return ptr != nullptr && int64_t(get<1>(stride)) == 1 &&
        int64_t(get<0>(stride)) >= N && int64_t(get<2>(stride)) >= 0 &&
        N % Alignment == 0 &&
        reinterpret_cast<uintptr_t>(ptr) % (Alignment * sizeof(Element)) == 0 &&
        (M == 1 || get<0>(stride) % Alignment == 0) &&
        (L == 1 || get<2>(stride) % Alignment == 0);
  }

  Params params;
};

} // namespace hytlass::epilogue::collective
