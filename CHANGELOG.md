# HYGON HYTLASS Changelog

## 0.2.0

HYTLASS 0.2.0 面向多种架构的 HCU 扩展了 HuTe 原语与多级流水 GEMM 组件，新增 Warp Specialized、W8A8 MoE 及混合输入数据类型 GEMM 示例，并将构建工具链切换至 DTK `aicc`。

- **HuTe 原语与 HCU 架构适配**
  - **gfx928**：新增多种位宽的 `buffer_load` Copy 原语，将数据从全局内存读入寄存器。
  - **gfx936**：新增 Direct-to-LDS Copy 原语，将数据从全局内存异步搬运到 LDS。
  - **gfx938**：新增 8 位和 16 位 `matrix_load` 及配套的 `ds_read_matrix`，支持普通和转置的 LDS 布局；扩展 LIT MMAC 原语，覆盖 FP32、TF32、FP16、BF16、FP8（E4M3、E5M2）、INT8 和 UINT8。
- **多级流水 GEMM 主循环与示例**
  - 新增 `gfx936` Direct-to-LDS 多级流水主循环，提供 FP16 GEMM 示例（[19_hute_direct_to_lds](./examples/19_hute_direct_to_lds)）。
  - 新增 `gfx938` Matrix Load 多级流水主循环，提供 [20_hute_matrix_load](./examples/20_hute_matrix_load) 示例，演示通过 `CollectiveBuilder` 选型（[hute_gfx938_mls_gemm.cu](./examples/20_hute_matrix_load/hute_gfx938_mls_gemm.cu)）和手工组合（[hute_gfx938_mls_custom_config.cu](./examples/20_hute_matrix_load/hute_gfx938_mls_custom_config.cu)）两种构建方式。
- **[Warp specialized FP8 GEMM](./examples/21_hute_warp_specialized_fp8_gemm)**
  - 示例当前支持 gfx938。生产者 warp 将 A 矩阵从全局内存搬运至 LDS，消费者 warp 从 LDS 读取 A 矩阵、从全局内存读取 B 矩阵到寄存器，并完成矩阵乘加与结果写回。
- **[W8A8 MoE GEMM](./examples/22_moe_gemm)**
  - 接收按专家分组的输入，仅对各组有效行执行矩阵乘计算；`gfx938` 支持 FP8 和 INT8，`gfx936` 支持 INT8。
  - Epilogue 在写回前以 FP32 对累加结果执行逐行（per-token）与逐列（per-channel）反量化缩放，并支持可选的 `alpha` 系数与 `beta * C` 融合。
  - 支持 `Packed`（打包）和 `ColumnMajor`（列主序）两种权重存储方式、`Masked`（掩码）和 `Contiguous`（连续）两种专家分组存储方式，以及 `GroupedRaster`、`ContiguousPaddedRaster`（配合 `Contiguous` 使用）和 `GroupedPersistent` 三种 `TileScheduler` 调度策略。
- **混合输入数据类型 GEMM 主循环与示例**
  - 新增混合输入数据类型主循环，均支持在 MMA 前直接转换输入类型、沿 K 维分组缩放，以及缩放后加偏置三种模式。支持 Batched GEMM 和 Grouped GEMM。
- **构建与工具链**
  - CMake 构建从 `hipcc` 切换至 DTK 的 `aicc`（详见 [构建说明](./README.md#编译-hytlass)）。
  - [`hytlass_profiler`](./tools/profiler) 的参考校验和示例使用的 hipBLAS 封装适配 hipBLAS V2。


## 0.1.0

HYTLASS 0.1.0 是 HYTLASS 的首次公开提交，基于 NVIDIA CUTLASS 3.5.0，面向海光 HCU 架构构建。

- **CUTLASS 2.x 兼容实现**
  - 支持 `gfx936` 及更早架构下的指令特性，包括矩阵乘加（TensorOp）相关的 `mmac` 及 `ds_read_matrix` 原语。
  - 支持基于上述架构指令特性的模板化矩阵乘法（GEMM）实现，覆盖 TF32、FP16、BF16、INT8、UINT8 等多种数据类型。
  - 支持基于矩阵乘法模板实现的隐式矩阵乘法（Implicit GEMM）二维卷积实现。
- **CUTLASS 3.x 与 HuTe 编程模型实现**
  - 面向海光 HCU 架构将 CUTLASS 3.x 中的 CuTe 编程模型适配为 HuTe，提供 Layout、Tensor、Copy 和 MMA 抽象，支持至 `gfx936` 平台的指令原语。
  - 支持基于 HuTe 模型的矩阵乘法实现，涵盖 MMA 主循环和 Epilogue 部分。
  - 支持基于 HuTe 模型的 Kernel 调度、Tiling 调度等计算任务调度架构，提供多种线程块调度优化策略。
- **十余个计算示例**
  - 2.x 多数据类型（TF32/FP16/BF16/INT8/UINT8）矩阵乘法、卷积及其融合算子示例：[基础 GEMM](./examples/00_hytlass_basic_gemm)、[批量 GEMM](./examples/04_hytlass_batch_gemm)、[分组 GEMM](./examples/05_hytlass_group_gemm)、[融合 GEMM](./examples/08_hytlass_fused_gemm)、[二维卷积](./examples/09_hytlass_tensorop_conv2d)、[Split-K Wgrad 卷积](./examples/10_hytlass_tensorop_wgrad_split_k)、[分组卷积](./examples/11_hytlass_tensorop_group_conv)、[深度卷积](./examples/12_depthwise_simt_conv2dfprop)、[融合卷积](./examples/13_hytlass_tensorop_fused_conv2d_fprop)。
  - 基于 Split-K、Stream-K 等计算优化算法的矩阵乘法示例：[串行 Split-K](./examples/01_hytlass_serial_splitk_gemm)、[并行 Split-K](./examples/02_hytlass_parallel_splitk_gemm)、[Stream-K](./examples/03_hytlass_streamk_gemm)。
  - 基于访问者模式（Epilogue Visitor）的自定义 Epilogue 示例：[Stream-K Broadcast Visitor](./examples/03_hytlass_streamk_gemm/gfx928_gemm_universal_streamk_broadcast.cu)、[GEMM Softmax Visitor](./examples/16_hytlass_gemm_softmax)。
  - 基于 HuTe 的矩阵乘法示例：[Stream-K](./examples/06_hute_streamk)、[Batched GEMM](./examples/07_hute_batch_gemm)、[Grouped GEMM](./examples/15_hute_group_gemm) 及 [HuTe 教程示例](./examples/hute/tutorial)。
  - 基于矩阵乘加指令（TensorOp）加速的 Block ELL 格式稀疏矩阵乘法示例：[Block ELL 稀疏 GEMM](./examples/17_ell_block_sparse_gemm)。
- **构建与工具链**
  - 支持 [`hytlass_profiler`](./tools/profiler)，用于细粒度问题参数下的 kernel tuning。
