# HYTLASS 0.2.0

_HYTLASS 0.2.0 - 2026年12月_

HYTLASS(HYGON HCU Templates for Linear Algebra Subroutines)是一个用于在海光HCU架构下实现高性能矩阵乘法(GEMM)及其衍生计算的C++模板库，其设计思路来源于CUTLASS，将数据搬运、层次化结构等可动部件分解为可复用、模块化的软件组件，
并通过C++模板类进行抽象。

HYTLASS同时兼容了基于CUTLASS 2.x实现的基于C++模板的矩阵乘和卷积，以及基于CUTLASS 3.x引入的CuTe编程模型。

你可以参考[快速入门指南](media/docs/quickstart.md)来快速入门使用HYTLASS。

## HYTLASS 0.2.0 新增

- **HCU 架构与 HuTe 原语**

  - gfx928 新增多种位宽的 `buffer_load`，用于将数据从全局内存读入到寄存器。
  - gfx936 新增 Direct-to-LDS 原语，用于将数据从全局内存异步搬运到 LDS。
  - gfx938 新增 8 位和 16 位 `matrix_load`、配套的 `ds_read_matrix` 及多种 LIT MMAC 原语。

- **HuTe GEMM 组件**

  - 新增 gfx936 Direct-to-LDS 和 gfx938 Matrix Load 多级流水主循环。gfx938 可通过 `CollectiveBuilder` 选型，也可手工组合 GEMM 组件。
  - 新增混合输入数据类型主循环，支持在矩阵乘加前直接转换类型、沿 K 维分组缩放，或缩放后加偏置。

- **新增示例**

  - Direct-to-LDS 与 Matrix Load GEMM 提供各自多级流水主循环的配置与调用。[gfx936 Direct-to-LDS GEMM](examples/19_hute_direct_to_lds) · [gfx938 Matrix Load GEMM](examples/20_hute_matrix_load)
  - [Warp specialized FP8 GEMM](examples/21_hute_warp_specialized_fp8_gemm) 示例当前支持 gfx938。生产者 warp 将 A 矩阵从全局内存搬运至 LDS，消费者 warp 从 LDS 读取 A 矩阵、从全局内存读取 B 矩阵到寄存器，并完成矩阵乘加与结果写回。
  - W8A8 MoE GEMM 接收按专家分组的输入，仅对各组有效行执行矩阵乘计算；gfx938 支持 FP8 和 INT8，gfx936 支持 INT8。Epilogue 在写回前以 FP32 对累加结果执行逐行（per-token）与逐列（per-channel）反量化缩放，并支持可选的 `alpha` 系数与 `beta * C` 融合。支持 `Packed`（打包）和 `ColumnMajor`（列主序）两种权重存储方式、`Masked`（掩码）和 `Contiguous`（连续）两种专家分组存储方式，以及 `GroupedRaster`、`ContiguousPaddedRaster`（配合 `Contiguous` 使用）和 `GroupedPersistent` 三种 `TileScheduler` 调度策略。[MoE GEMM](examples/22_moe_gemm)
  - 混合输入数据类型 Batched GEMM 使用 FP16 × FP8 E4M3，Batch 内共享同一 ProblemShape。混合输入数据类型 Grouped GEMM 使用 BF16 × FP8 E4M3，各 Group 可指定不同 ProblemShape。两者均以 FP32 累加。[Batched GEMM](examples/23_mixed_dtype_gemm) · [Grouped GEMM](examples/24_mixed_dtype_grouped_gemm)

各版本的完整变更见 [CHANGELOG.md](CHANGELOG.md)。

## 编译 HYTLASS

在其他项目中，HYTLASS作为头文件库不需要单独编译，用户将`include/`目录指定至头文件路径即可。

HYTLASS的单元测试、示例及工具链通过CMake编译，其所需编译环境要求如下：

- DTK SDK 和 [aicc 编译器](http://42.228.13.241:18000/ai_cc/Nightly/)。

- CMake 3.19+

- 支持C++17或更高版本的主机端编译器

- Python 3.5+

部分示例和单测中，HYTLASS可能需要编译链接hipBLAS库。

### 配置构建

在HYTLASS项目根目录中创建一个build目录，然后执行cmake，你可以通过CMAKE选项`HYTLASS_HIPCC_ARCHS`指定编译的架构。

```bash
$ mkdir build && cd build

$ cmake .. -DHYTLASS_HIPCC_ARCHS=936               # compiles for HCU BW Architecture
```

### 运行单元测试和示例

在使用 Makefiles 生成器配置的 `build` 目录中，通过 `make test_unit -j` 编译并运行单元测试。下面是单卡 gfx938、Release、`HYTLASS_TEST_LEVEL=0` 下串行运行 40 个 CTest 目标的**全量汇总**，按 GoogleTest 格式整理。

```bash
$ make test_unit -j
...
...
...
[----------] Global test environment tear-down
[==========] 1514 tests from 416 test suites ran. (695284 ms total)
[  PASSED  ] 1514 tests.
```

在所支持的硬件架构下，所有测试都应当通过，尽管不同硬件架构下的单元测试数量可能有所不同。

你也可以通过在build目录下，使用make编译`test_examples*`来执行所有示例或某个示例。

```bash
$ make test_examples -j
...
...
...
[100%] Built target test_examples_xxx
[100%] Built target test_examples
```

或在编译完成后，在`build/examples`目录下单独执行某个示例的可执行文件。

```bash
$ cd examples && ./00_hytlass_basic_gemm/gfx928_gemm_tensor_op
```