本示例展示如何在 HYTLASS 中实现面向 MoE（Mixture of Experts）场景的 W8A8 分组矩阵乘（MoE GEMM）。

## 概览

对每个专家 `e`，本示例接收 `M_e × K` 的激活矩阵 `A_e` 与 `N × K` 的权重矩阵 `B_e`，计算 `A_e × B_eᵀ`，并在写回前以 FP32 对累加结果执行逐行（per-token）和逐列（per-channel）反量化缩放、可选的 `alpha` / `beta * C` 融合以及 BF16 类型转换。示例仅处理已按专家分组的数据，不负责 token 路由、重排或结果回填。

* **架构与数据类型**：`gfx938` 提供 FP8 E4M3（FP32 累加）和 INT8（INT32 累加）两条路径；`gfx936` 提供 INT8 `RegisterABK64`（INT32 累加）路径。
* **组件与调度装配**：各示例通过 `CollectiveBuilder` 组合不同的主循环调度（`KernelMlsA`、`KernelMlsAM16PingPong`、`KernelRegisterABK64`、`KernelDirectLdsA`、`KernelDirectLdsACooperative`、`KernelDirectLdsACooperativeDualM`、`KernelWarpSpecialized`、`KernelBufferLdsARegisterBN`）与 Epilogue 调度（`DirectStore` 系列、`LdsExchange` 系列、`WaspHandoffVector8`）。
* **专家分组与块调度**：支持 `Masked`（掩码）和 `Contiguous`（连续分段）两种 `ProblemShape`， 支持 `GroupedRaster`、`ContiguousPaddedRaster`（配合 `Contiguous` 使用）和 `GroupedPersistent` 三种 `TileScheduler` 调度策略。
* **Epilogue 融合模式**：提供三种不同计算次序的输出融合：
  * **Linear**（`LinCombPerRowColScale`）：`alpha * (acc * (row * column)) + beta * C`
  * **Ordered**（`ScaleAccRowThenColumn`）：`(acc * row) * column`
  * **RowAlphaColumn**（`ScaleAccRowAlphaThenColumn`）：`(acc * (row * alpha)) * column`

## 性能与使用建议

* **权重预重排（Packed 布局）**：为获得更优的全局内存合并访存与流水线吞吐，建议将多专家权重 B 离线或初始化时预打包为目标对应的 Packed 布局（`PackedK64N16`、`PackedK64N32` 或 `PackedK64N16Transpose`），打包规则见 [PackedMoeWeight](utils/packed_moe_weight.hpp)。
  每个示例的 `_column_major` 目标使用未打包的 `[E, N, K]` 权重，K 维连续。同一示例的两种目标共用 `ProblemShape`、`TileScheduler` 和融合运算。
* **分组存储选型**：`Masked` 为每个专家分配相同的行容量 `max(m, max(counts))`（不按 `BM` 隐式取整），适合存在空专家或各专家行数差异较大的场景；`Contiguous` 按专家分段边界存放有效行，配合 `PaddedRaster` 减少空行计算。

## 编译与运行

在项目根目录创建 `build` 目录，使用 gfx938 运行 MoE GEMM示例：

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DHYTLASS_HIPCC_ARCHS=938 \
  -DHYTLASS_ENABLE_HEADERS_ONLY=ON -DHYTLASS_ENABLE_EXAMPLES=ON
```

### gfx938：FP8 示例

编译并运行 Masked + Packed 示例（3 个专家分别有 1、0、31 个有效行，覆盖空专家与 K 尾块）：

```bash
make hute_gfx938_moe_gemm_buffer_lds_a_packed_k64n32 -j
./examples/22_moe_gemm/hute_gfx938_moe_gemm_buffer_lds_a_packed_k64n32 --help
./examples/22_moe_gemm/hute_gfx938_moe_gemm_buffer_lds_a_packed_k64n32 \
  --experts=3 --m=31 --counts=1,0,31 --n=256 --k=144 \
  --warmup=1 --iterations=2 --seed=20263925
```

编译并运行 Contiguous + ColumnMajor 示例（该 MLS A 目标的 `BM=64`，各段边界为 64 的倍数，包含空有效行与零长度段）：

```bash
make hute_gfx938_moe_gemm_column_major -j
./examples/22_moe_gemm/hute_gfx938_moe_gemm_column_major \
  --experts=4 --m=129 --counts=7,0,65,0 --offsets=0,64,192,320,320 \
  --n=520 --k=272 --warmup=1 --iterations=2 --seed=20263204
```

### gfx936：INT8 示例

将上一步配置中的 `-DHYTLASS_HIPCC_ARCHS=936` 后，在 `build` 目录中编译并运行：

```bash
make hute_gfx936_moe_gemm_int8_register_k64_m32n256k64_packed_k64n16_transpose -j
./examples/22_moe_gemm/hute_gfx936_moe_gemm_int8_register_k64_m32n256k64_packed_k64n16_transpose \
  --experts=4 --m=35 --counts=35,0,3,15 --n=280 --k=144 \
  --warmup=1 --iterations=2 --seed=20264846
```

### 常用命令行参数

参数须使用 `--name=value` 格式（不支持 `--name value`）。示例根据参数在本地生成测试数据，不从文件读入 A/B：

| 参数 | 说明 |
| --- | --- |
| `--experts`、`--n`、`--k` | 专家数以及各专家共享的 N、K 维度，均为正整数。 |
| `--m`、`--distribution` | 每专家请求行数（非负，非全部专家总行数）与分布策略。默认 `skewed`（专家 `e` 取 `m/(e+1)`）；`uniform` 取统一 `m` 行；`empty` 全为零行。 |
| `--counts` | 逗号分隔的 `experts` 个非负有效行数，覆盖分布生成结果；0 表示空专家。 |
| `--offsets` | 仅 `Contiguous` 支持。`experts+1` 个从 0 开始的非递减分段边界；不传时由示例按 `BM` 自动补齐。 |
| `--alpha`、`--beta` | 默认值为 `1` 和 `0`。 |
| `--seed`、`--warmup`、`--iterations` | 随机种子、预热次数（可为 0）和计时轮数（须为正整数）。 |

运行后打印问题形状、各专家有效行数、耗时、吞吐与参考校验结果：

```text
MoE GEMM (Masked): experts=3, m_counts=[32, 16, 64], N=128, K=256
PackedB time: 0 ms
Runtime: 0.0125568 ms
GFLOPs: 584.544 GFLOP/s
Reference check: PASS
```

## 限制与约束

* 示例仅处理已按专家分组的数据，不包含 MoE token 路由、重排或结果回填逻辑。
* N、K 维度允许存在尾块，但必须满足所选 Mainloop 的访存粒度以及 Epilogue 的写回对齐要求，具体合法性由 `can_implement` 验收。
* `Contiguous` 默认 `PaddedRaster` 目标要求 `--offsets` 的每段长度容纳对应专家有效行且各边界为 `BM` 的倍数。
* 仅 `Linear` 融合且 `beta != 0` 时读取 C 矩阵；允许类型、地址与布局完全一致的 `C == D` 原地输出，禁止部分内存重叠。`RowAlphaColumn` 仅允许修改 `alpha`，`Ordered` 不接受非默认的 `alpha` 或 `beta`。
* 使用自定义 Packed 权重时，必须按目标对应的 Packed 格式准备完整物理填充；Packed stride 中 `n/k` 为物理范围（填 0 表示最小填充），`expert` 以字节计（填 0 表示紧凑专家间距），多专家权重不得重叠。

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
