# cuSPARSELt 稀疏 GEMM 的 SASS 执行分析

在 H100 PCIe、cuSPARSELt 0.8.1、FP16 输入/输出、FP32 累加条件下，四组尺寸均实际执行了
`HGMMA.SP.REGOFFSET.64x256x32.F32`，证明矩阵乘主循环走 Hopper 的稀疏 Tensor Core 路径。

## 捕获范围与可比性

本次每个尺寸重新调用 `cusparseLtMatmulSearch`，预热 20 次，再在
`cudaProfilerStart/Stop` 之间执行一次 `cusparseLtMatmul`。
四组均捕获到一个 GPU kernel，初始化、剪枝检查、压缩、搜索、FP32 参考计算及正确性校验均在范围外。
每次捕获前后均通过与性能基准相同的 FP32 参考容差检查。

本次搜索选出的 config ID 分别为 **42、6、27、27**。此前性能归档没有记录 cuSPARSELt 的
具体算法 ID，不能证明它与本次计划完全一致；例如 4096³ 本次 workspace 为 8,913,471 bytes，
此前为 2,097,599 bytes。因此，此处分析的是本次重新搜索后实际运行的 kernel，不把新的计数
直接附加到此前某个 kernel 的耗时上。

工具为 Nsight Compute 2025.3.1，使用 kernel replay，共 13 个采集 pass，未控制频率或缓存。
`gpu__time_duration.sum` 仅保留为诊断数据，不替代[此前独立基准的五轮中位耗时](../README.md)。
SASS 插桩会影响同步等待等行为；这些动态指令计数不是无扰动的逐周期执行轨迹。

## 实际执行的指令与次数

四组的稀疏矩阵指令都为 `HGMMA.SP.REGOFFSET.64x256x32.F32`。
下表 HGMMA 是 warp 级动态次数，FFMA 是 predicate 为真的线程级动态次数，单位不同。

| M×N×K | config ID | HGMMA.SP warp 次数 | FFMA 线程次数 | Tensor 管线活跃比例 | 实测 occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 42 | 524,288 | 16,777,216 | 63.0% | 15.6% |
| 8192×8192×8192 | 6 | 4,194,304 | 67,108,864 | 74.4% | 18.7% |
| 16384×16384×16384 | 27 | 33,554,432 | 268,435,456 | 72.4% | 18.7% |
| 5120×4096×16384 | 27 | 2,621,440 | 20,971,520 | 71.8% | 18.5% |

计数来自三个互相核对的数据源：

- `sass__inst_executed_per_opcode_with_modifier_all`：保留 `.SP` 等修饰符的动态 opcode 次数。
- `inst_executed`：每个 PC 的 warp 级次数，归并所有 HGMMA PC 后与前一项一致。
- `sm__inst_executed_pipe_tensor.sum`：硬件 Tensor 管线计数，本次与前两项的 HGMMA 总数一致。

按照 NVIDIA 的定义，`inst_executed` 按 warp 计数且忽略指令 predicate；归档还独立保留了
`thread_inst_executed_true`，可检查 predicate 为真的线程次数。
见[计数口径说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

## 矩阵乘主循环与输出处理

以下是 4096³ kernel 的实际 SASS，按阶段摘录，省略地址和中间指令，并非一个连续基本块：

```text
LDS.U16 R6, [R9+UR15]
WARPGROUP.ARRIVE
HGMMA.SP.REGOFFSET.64x256x32.F32 R24, gdesc[UR16], R24, !UP2, R6, 0x0
UIADD3 UR16, UR16, 0x2, URZ
UIADD3 UR18, UR18, 0x4, URZ
HGMMA.SP.REGOFFSET.64x256x32.F32 R24, gdesc[UR16], R24, R6, 0x1, gsb0
WARPGROUP.DEPBAR.LE gsb0, 0x1

FFMA R24, R21, R24, RZ
F2FP.F16.F32.PACK_AB R24, R25, R24
STSM.16.MT88.4 [R155+UR28], R24
@UP4 UTMASTG.3D [UR28], [UR24]
```

从捕获到的指令可分出四个阶段：

1. **搬运与准备**：`UTMALDG.2D/3D/4D` 从 global 搬运至 shared，部分指令带 `MULTICAST`；
   `LDS.U16` 加载随后稀疏 MMA 使用的元数据。剪枝及压缩已经在捕获前完成。
2. **异步矩阵乘**：`HGMMA.SP...F32` 执行稀疏矩阵乘累加，`WARPGROUP.ARRIVE`、
   `WARPGROUP.DEPBAR.LE` 和 `SYNCS...` 组织流水与依赖；4096³ 还执行 `WARPGROUP.WAIT`。
3. **输出处理**：FFMA 对 FP32 累加器做线性组合；本次 alpha=1、beta=0，实际执行的 FFMA
   线程次数恰好为 `MN`。随后 `F2FP.F16.F32.PACK_AB` 转成并打包 FP16。
4. **写回**：`STSM.16.MT88.4` 整理 shared 中的输出，`UTMASTG.3D/4D` 写回 global。

指令类别可对照[NVIDIA SASS 指令表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)。
库的 CUDA 源码未提供，本文只说明观察到的操作和数据流，不尝试还原完整源码。

### 用计数核对计算量

一个 warpgroup 包含四个 warp。将 warp 级 HGMMA 次数除以 4 后，按每次
`64×256×32` 的矩阵运算计算稠密等效 FLOPs：

```text
4096³:
  warpgroup MMA 次数 = 524288 / 4 = 131072
  等效 FLOPs = 131072 × (2 × 64 × 256 × 32)
             = 137438953472
             = 2 × 4096 × 4096 × 4096
```

四组都满足这个等式。这里是稠密等效工作量，不是非零乘法次数；FMA 按两次 FLOP 计。
warpgroup 与稀疏 WGMMA 的语义见[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。

FFMA 线程次数则全部等于 `MN`，结合其在输出阶段的位置，表明它承担输出处理，而非 GEMM
主乘法的标量计算。其名义 `2MN` FLOPs 与 GEMM 的 `2MNK` 相比为 `1/K`。
HGMMA 只占所有 warp 指令次数约 2.4%–4.2%，但单条完成大量矩阵计算；指令条数占比不等于
耗时或 FLOPs 占比。

## 资源占用与性能解释

所有 kernel 都使用 384 threads/block、168 registers/thread。
4096³ 报告的 shared memory 为 227,432 bytes/block，其余为 233,472 bytes/block，包含工具
报告的 driver 开销；寄存器和 shared memory 都将驻留上限限制为 1 block/SM。
12 warp/block 对应理论 occupancy 18.75%，与后三组的实测值接近。

因此，较低的 occupancy 在这里与大 tile、高寄存器及 shared memory 占用相关，不能单独据此
断言 kernel 效率差。[NVIDIA 也建议结合利用率判断 occupancy](https://docs.nvidia.com/nsight-compute/ComputeTriage/)。
后三组还有少量 `LDL/STL` 寄存器溢出指令；尚无证据将它们认定为主要瓶颈。

Tensor 活跃比例使用 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`，表示
Tensor 管线有活动的周期比例；它**不是按理论 FLOPS 计算的 MFU**。不能将表中的 63%–74%
解释成此前稀疏 MFU 的替代值。同步轮询的指令次数也不能直接换算成等待时间；进一步定位瓶颈
需要结合 stall sampling、访存和调度分析。

## PTX、原始数据与复现

四份 report 中，所有可查询 PC 的 `ptx_by_pc` 均为空，因此本次没有获得与这些 SASS 对应的
原始 PTX。这不代表整个库文件一定不含任何 PTX。

- [`summary.csv`](summary.csv)：关键动态计数、资源占用、算法 ID 和 kernel 名称。
- [`summary.json`](summary.json)：完整导出，包含构建/采集命令、源码哈希、所有 opcode 计数及指标。
- 每个 `cusparselt_*_kernel0.sass.csv`：逐 PC 的 SASS、warp 次数和 predicate 为真的线程次数。
- 本机 `outputs/cusparselt_sass/*.ncu-rep`：完整 Nsight Compute report，可用 GUI 打开。

从仓库根目录执行，首次运行会编译；使用新的输出目录保存新一轮测量：

```bash
/opt/sglang/bin/python scripts/profile_cusparselt_sass.py \
  --cutlass-root /data/lihongbin/whls/sgl-kernel-vendor/repo-cutlass \
  --cusparselt-root /opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt \
  --ncu-python /opt/nvidia/nsight-compute/2025.3.1/extras/python \
  --output-dir outputs/cusparselt_sass_repro
```

捕获入口为 [`profile_cusparselt_sass.cu`](../../../scripts/profile_cusparselt_sass.cu)，
复用已有比较程序的共同输入、压缩和库调用。`--skip-build` 仅用于复用同一输出目录中与当前
源码匹配的二进制。脚本生成 report 和逐 PC 导出；本文目录中的文件是本轮结果的归档副本。
