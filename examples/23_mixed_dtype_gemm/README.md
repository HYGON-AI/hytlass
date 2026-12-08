本示例展示如何在 HYTLASS 中实现混合输入数据类型（Mixed-Dtype）Batched GEMM。

## 概览

本示例计算 `D = alpha * (A × B′) + beta * C`。输入 `A` 为 FP16 行主序矩阵，`B` 为 FP8 E4M3 列主序矩阵；主循环按所选转换模式将位宽更窄的 `B` 经寄存器反量化并转换为 FP16 的 `B′`，使用 FP32 累加，最终写回 FP16 行主序矩阵 `D`（`C` 同样为 FP16 行主序）。

程序通过 `GemmUniversalAdapter` 以 `kGemm` 模式提交 `(M, N, K, L)`，其中 `--l` 表示共享同一形状的独立 GEMM 批次数（默认为 1），`A`、`B`、`C`、`D` 按各自 batch stride 寻址。各分组形状不同的混合精度 GEMM 请见 [示例 24](../24_mixed_dtype_grouped_gemm/)。

主循环实现由源码传给 `CollectiveBuilder` 的 `ArchTag` 与 `KernelSchedule` 决定：

* **`gfx928_mixed_dtype_gemm`**：使用 `arch::Gfx928` 和 `KernelMultistage`。将 `HYTLASS_HIPCC_ARCHS` 设为对应架构编号，可在所需架构中使用。
* **`gfx938_mixed_dtype_gemm`**：使用 `arch::Gfx938` 和 `KernelGfx938MlsMultistage`，三种转换模式均由 gfx938 Builder 选择 `MainloopGfx938MlsMixedInput`，通过 `matrix_load` 将输入搬运至 LDS。

### 转换模式

设 `q` 为 `B` 的 E4M3 原值，`s` 和 `z` 分别为 FP16 的 scale 和 additive zero，`h(x)` 表示将 `x` 舍入到 FP16：

| 参数 | 传给 Builder 的 B 类型 | 送入 MMA 的 FP16 值 |
| --- | --- | --- |
| `--mode=0` | `ElementB` | 直接转换为 `h(q)`，可传 `--g=0` |
| `--mode=1`（默认） | `hute::tuple<ElementB, ElementScale>` | 乘以 scale，得到 `p = h(h(q) * s)` |
| `--mode=2` | `hute::tuple<ElementB, ElementScale, ElementZero>` | 缩放后加偏置，得到 `h(p + z)` |

在库接口层面，两个架构的 Builder 均支持 `uint8_t`、`int8_t`、`float_e5m2_t`、`float_e4m3_t`、`half_t` 和 `bfloat16_t` 作为原始输入类型（Two-Stage 路径另支持 `tfloat32_t`），且调用方可在 `A` 或 `B` 任一侧附加 scale 及同类型 additive zero。本示例固定使用 FP16 `A` 与 FP8 E4M3 `B`。

## 性能与使用建议

* **优先使用目标架构原生主循环**：在 `gfx938` 上建议使用 `gfx938_mixed_dtype_gemm` 以利用 `matrix_load` 流水线；`gfx928_mixed_dtype_gemm` 适用于 `gfx928`/`gfx936` 或跨路径对照。
* **分组大小与数据共享**：带 scale/zero 模式按列和 K 分组读取元数据（`B(n, k, l)` 对应 `S(n, floor(k/g), l)`）。在满足精度要求的前提下，选用 `g == K`（逐列广播）或较大的 `64` 倍数分组有助于降低元数据访存开销。直接调用库接口时，还可将输入或 metadata 的 batch stride 设为 `0`，实现多批次共享数据。
* **参考校验与计时**：两个目标均在设备端先将 `B` 单独反量化为 FP16，再以常规 FP16 × FP16 GEMM 计算参考结果并逐元素校验全部 `L` 批输出。传入 `--iterations=0` 时仅执行正确性校验；开启计时后统计 GFLOPS。

## 编译与运行

`HYTLASS_HIPCC_ARCHS` 决定目标设备代码（对应 `--offload-arch`）：

在项目根目录创建 `build` 目录，使用 gfx938 运行 `matrix_load` 流水线。

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DHYTLASS_HIPCC_ARCHS=938 \
  -DHYTLASS_ENABLE_HEADERS_ONLY=ON -DHYTLASS_ENABLE_EXAMPLES=ON
make gfx938_mixed_dtype_gemm -j
```

在 `build` 目录中运行校验（覆盖直接转换、逐列/分组缩放、分组缩放加偏置与计时）：

```bash
exe=./examples/23_mixed_dtype_gemm/gfx938_mixed_dtype_gemm
"$exe" --help
"$exe" --m=65 --n=80 --k=144 --l=2 --mode=0 --g=0 --iterations=0
"$exe" --m=65 --n=80 --k=144 --l=2 --mode=1 --g=144 --iterations=0
"$exe" --m=65 --n=80 --k=144 --l=2 --mode=1 --g=64 --iterations=0
"$exe" --m=65 --n=80 --k=144 --l=2 --mode=2 --g=128 \
  --alpha=0.75 --beta=-0.25 --iterations=0
"$exe" --m=80 --n=64 --k=64 --g=64 --warmup=1 --iterations=1
```

分组 scale 和 zero 用例通过时输出示例：

```text
Running in group scale and zero mode.
  Disposition: Passed
```

## 限制与约束

* 本示例固定使用 FP16 行主序 `A` 与 FP8 E4M3 列主序 `B`，两侧输入均要求 K 维连续。
* `A` 与 `B` 的输入对齐均为 128 位（分别对应 8 个 FP16 元素与 16 个 E4M3 元素）；示例按批紧凑存放，因此要求 `K` 为 `16` 的整数倍。
* 带 scale/zero 的模式（`--mode=1`、`--mode=2`）要求 `g > 0`，且 `g == K`（逐列一组）或 `g` 为 K 方向 tile 大小 `64` 的整数倍（例如 `K=144` 时，`g=128` 分为 128 和 16 两段）。
* Scale 张量 `S` 与 Zero 张量 `Z` 在 B 侧的逻辑形状均为 `(N, ceil_div(K, g), L)`，N 维连续并共用步长 `dS`；通过库接口置于 A 侧时逻辑形状为 `(M, ceil_div(K, g), L)`，additive zero 须与 scale 同类型。
* `gfx938_mixed_dtype_gemm` 仅在 `HYTLASS_HIPCC_ARCHS` 包含 `938` 时构建。

## Copyright

Copyright (c) 2026 Hygon Information Technology Co., Ltd. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

```
  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions are met:

  1. Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

  2. Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

  3. Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
