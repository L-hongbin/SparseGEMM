# Structured Sparsity on NVIDIA B200: Kernel Support and Performance

In matrix multiplication, `D = A × B`, each output element is the dot product of one row of A and one column of B, or `D[m,n] = Σₖ A[m,k] × B[k,n]`. Sparse GEMM can skip the multiply-adds corresponding to zeros in A. For example, if the row is `[0, 4, -3, 0]` and the column is `[2, 1, 3, 5]`, only positions 1 and 2 contribute. The dot product is `4 × 1 + (-3) × 3 = -5`. Positions are numbered from zero throughout.

B200 sparse Tensor Cores require a fixed pattern along the K dimension of A. BF16 and FP8 use scalar 2:4 sparsity, with two retained positions per group of four values. FP4 groups adjacent values into pairs and retains two of every four pairs. Starting with dense A, the computation has three stages.

1. **Pruning** selects the positions to keep and sets the others to zero. The output still uses a dense layout.
2. **Compression** packs the retained values and their position metadata into the layout required by the GEMM kernel.
3. **Sparse GEMM** reads compressed A and dense B. The metadata identifies which elements of B to multiply by each retained value.

## Kernel and precision support

The table covers B200 with the software versions listed under Data and reproduction. √ indicates support and × indicates an unsupported path.

| Stage | Kernel or API | BF16 | FP8 E4M3 | FP4 E2M1 |
| --- | --- | --- | --- | --- |
| Pruning | Custom CUDA STRIP | √ `prune_cuda_bf16` | √ `prune_cuda<false>` | √ `prune_cuda<true>`, pairwise pruning |
| Pruning | cuSPARSELt `cusparseLtSpMMAPrune` (STRIP) | √ | √ | √ pairwise pruning |
| Pruning | PyTorch `_sparse_semi_structured_tile` | √ fused 4×4 greedy pruning and packing in both orientations | × | × |
| Compression | cuSPARSELt `cusparseLtSpMMACompress` | √ | √ | √ |
| Compression | CUTLASS C++ `StructuredSparseCompressor` | √ | √ | √ |
| Compression | TileLang `_compress_fn` | √ natural-order packing | √ natural-order packing | × |
| Compression | PyTorch `_cslt_compress` | √ calls cuSPARSELt | √ calls cuSPARSELt | × |
| Compression | PyTorch tensor reference implementation | √ multiple CUDA kernels | √ multiple CUDA kernels | √ pairwise packing |
| Sparse GEMM | cuSPARSELt `cusparseLtMatmul` | √ | √ native sparse MMA | √ native block-scaled sparse MMA |
| Sparse GEMM | CUTLASS C++ SM100 `tcgen05.mma.sp` | √ | √ | √ block scaling |
| Sparse GEMM | TileLang `T.gemm_sp` | √ warp-level sparse MMA | √ converts to FP16 for warp-level sparse MMA | × layout inference fails |
| Sparse GEMM | PyTorch `_cslt_sparse_mm` | √ calls cuSPARSELt | √ verified with column-major B | × |
| Sparse GEMM | PyTorch semi-structured CUTLASS backend | × this build requires compute capability 8.x | × | × |

## GEMM performance

Each precision uses one SM clock target on B200 GPU 0 (1000 W, memory at 3996 MHz). The first four rows in each table are the original GEMM shapes. An additional row is included only when the highest verified dense MFU for that precision occurs at a different shape. Every sparse implementation is evaluated against the dense time on the same row.

Dense cells show time in ms / MFU. Sparse cells add speedup, calculated as dense time divided by sparse time. All cells use the median of five CUDA-event rounds with BF16 output and elementwise validation. MFU uses 2MNK and dense peaks of 2.25, 4.5 and 9 PFLOP/s for BF16, FP8 and FP4, respectively. The sparse denominators are twice those values. Brackets give the observed SM clock in MHz if it dipped below the target. A ratio on such a pair compares runs at the same requested clock. × denotes an unsupported path.

### BF16 · 1507 MHz

| M×N×K | cuBLASLt dense | cuSPARSELt | CUTLASS C++ | TileLang | PyTorch/cuSPARSELt |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.08875 / 68.83% | 0.05829 / 52.40% / 1.52× | 0.07477 / 40.85% / 1.19× | 0.24363 / 12.54% / 0.36× | 0.06147 / 49.68% / 1.44× |
| 8192×8192×8192 | 0.62826 / 77.78% [1477–1507] | 0.39394 / 62.02% / 1.59× | 0.59362 / 41.16% / 1.06× [1477–1485] | 1.93450 / 12.63% / 0.32× | 0.39831 / 61.34% / 1.58× |
| 16384×16384×16384 | 4.98685 / 78.39% | 3.15219 / 62.01% / 1.58× [1462–1470] | 5.99327 / 32.61% / 0.83× [1380–1387] | 15.76399 / 12.40% / 0.32× | 3.15359 / 61.98% / 1.58× [1440–1477] |
| 5120×4096×16384 | 0.40220 / 75.94% | 0.28019 / 54.50% / 1.44× | 0.34946 / 43.70% / 1.15× | 1.19244 / 12.81% / 0.34× | 0.28246 / 54.06% / 1.42× |
| **65536×16384×16384** | 19.74074 / 79.21% | 12.48126 / 62.64% / 1.58× [1447–1462] | 23.60897 / 33.12% / 0.84× [1395–1410] | 62.90125 / 12.43% / 0.31× | 12.47078 / 62.70% / 1.58× [1447–1462] |

At **65536×16384×16384**, the highest sustained dense MFU was **79.07%** across two independent ten-round runs. Every clock sample matched 1507 MHz.

### FP8 · 1380 MHz

| M×N×K | cuBLASLt dense | cuSPARSELt | CUTLASS C++ | TileLang | PyTorch/cuSPARSELt |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.04939 / 61.84% | 0.03617 / 42.22% / 1.37× | 0.04764 / 32.05% / 1.04× | 7.06933 / 0.22% / 0.007× | 0.03896 / 39.19% / 1.27× |
| 8192×8192×8192 | 0.34131 / 71.59% | 0.21066 / 57.99% / 1.62× | 0.32026 / 38.15% / 1.07× | 55.82643 / 0.22% / 0.006× | 0.25809 / 47.34% / 1.32× |
| 16384×16384×16384 | 2.78661 / 70.15% | 1.63228 / 59.88% / 1.71× [1282–1335] | 3.52918 / 27.69% / 0.79× [1312–1342] | 444.70056 / 0.22% / 0.006× | 1.62180 / 60.26% / 1.72× [1290–1365] |
| 5120×4096×16384 | 0.22945 / 66.55% [1327–1350] | 0.14670 / 52.05% / 1.56× | 0.19811 / 38.54% / 1.16× | 34.95941 / 0.22% / 0.007× | 0.14952 / 51.07% / 1.53× |
| **262144×8192×8192** | 10.59776 / 73.78% | 6.57797 / 59.43% / 1.61× [1320] | 10.48997 / 37.27% / 1.01× | 1798.75903 / 0.22% / 0.006× | 6.56117 / 59.58% / 1.62× [1312–1327] |

At **262144×8192×8192**, the highest sustained dense MFU was **73.79%** across two independent ten-round runs. Every clock sample matched 1380 MHz.

### FP4 · 1342 MHz

| M×N×K | cuBLASLt dense | cuSPARSELt | CUTLASS C++ | TileLang | PyTorch/cuSPARSELt |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.03227 / 47.32% | 0.02672 / 28.57% / 1.21× | 0.03274 / 23.32% / 0.99× | × | × |
| 8192×8192×8192 | 0.20005 / 61.07% | 0.13875 / 44.02% / 1.44× | 0.19362 / 31.55% / 1.03× | × | × |
| 16384×16384×16384 | 1.46301 / 66.80% | 0.97327 / 50.21% / 1.50× | 1.66663 / 29.32% / 0.88× [1125–1185] | × | × |
| 5120×4096×16384 | 0.13362 / 57.15% | 0.09714 / 39.30% / 1.38× | 0.11626 / 32.84% / 1.15× | × | × |
| **131072×16384×16384** | 11.55606 / 67.66% | 7.89080 / 49.54% / 1.46× | 15.19532 / 25.73% / 0.76× [1177–1192] | × | × |

At **131072×16384×16384**, the highest sustained dense MFU was **67.82%** across two independent ten-round runs. Every clock sample matched 1342 MHz.

### Nsight Compute at the highest fixed-clock MFU

**Bottleneck verdict.** At the best measured shapes on this 1000 W B200, dense BF16 and FP8 approach the number of matrix multiply-adds the tensor cores can complete per clock. Dense FP4 is also compute-bound, with visible gaps in tensor execution.

| Precision and fixed SM clock | What limits dense GEMM | What limits sparse GEMM |
| --- | --- | --- |
| BF16 · 1507 MHz | **Near the same-clock compute ceiling.** The kernel performs 1173 FLOP per byte transferred to or from HBM, above the 237 FLOP/B crossover. Data reuse sustains MMA execution for 97.49% of cycles, and useful throughput reaches 97.4% of the estimated ceiling. | **Sustained power constraint with tensor cycles still idle.** Tensor activity is 80.25% and L2 SOL is 76.12%. All 62 samples in the extended power check recorded SW Power Cap, with SM clock falling to 1500 MHz. |
| FP8 · 1380 MHz | **Closest to saturation.** While some warps poll for the next stage, previously issued asynchronous MMAs keep executing. Tensor activity reaches 99.77% and useful throughput reaches 99.2% of the same-clock ceiling. Perfect execution at that clock would raise throughput by at most about 0.8%. | **Power constrains sustained frequency, with gaps between matrix operations.** Tensor activity is 76.97%. All 73 power-check samples recorded SW Power Cap, with a minimum clock of 1372 MHz. |
| FP4 · 1342 MHz | **Primarily compute-bound, with measurable headroom.** Tensor activity is 94.11% and useful throughput reaches 93.8% of the same-clock ceiling. About 5.9% of cycles have no active tensor operation. The samples cannot apportion them among block scaling, mainloop handoffs and the output stage. | **Largest tensor-idle fraction, alongside a power constraint.** Tensor activity is 70.03%. SW Power Cap was active on 58 of 72 samples and the clock dipped to 1335 MHz. The compressed values, metadata and scale factors all participate, but the measurements do not isolate a limiting input. |

All three dense long runs held their requested clock, and their separate power checks recorded zero SW Power Cap samples. DRAM SOL was only 13.35–21.59% across all six profiles. The dense results are consistent with the same-clock compute ceilings. On the sparse paths the power limit constrains sustained frequency, while a one-bin drop alone cannot explain all the unused tensor cycles.

For each winning timing window, compute the same-clock ceiling as 148 enabled SMs (NCU `launch__sm_count`) × observed SM clock in Hz × FLOP per SM per cycle. The dense SM100 rates used here are 8,192 BF16, 16,384 FP8 and 32,768 native NVFP4 FLOP/SM/cycle, counting an FMA as two FLOPs. Structured-sparse rates double under the dense-equivalent 2MNK convention. The last column is the HBM arithmetic intensity from 2MNK / (NCU DRAM bytes read + written), followed by the roofline crossover at the same-clock ceiling / 7.7 TB/s.

| Path | Actual MHz | Measured / same-clock ceiling (PFLOP/s) | Fraction of same-clock ceiling | Measured intensity / crossover (FLOP/B) |
| --- | ---: | ---: | ---: | ---: |
| BF16 dense | 1507 | 1.779 / 1.827 | **97.4%** | 1,173 / 237 |
| FP8 dense | 1380 | 3.320 / 3.346 | **99.2%** | 3,264 / 435 |
| FP8 sparse | 1380 | 5.219 / 6.693 | **78.0%** | 3,892 / 869 |
| FP4 dense | 1342 | 6.104 / 6.508 | **93.8%** | 5,589 / 845 |

A 75–85% tensor-active reading and SM SOL above 80% identify a busy compute pipeline. The same-clock FLOP rate distinguishes high activity from useful throughput near the ceiling. Even perfect execution at these clocks would raise the three dense throughputs by at most about 2.7%, 0.8% and 6.6%, respectively, under this model. Simply rescaling nominal MFU by 1965 MHz / observed MHz would yield 103.1% for BF16 and 105.1% for FP8. The advertised PFLOP/s and the maximum selectable clock do not establish a matching per-cycle reference.

The dense kernels recorded only 0.08–0.61% math-pipe throttle while long scoreboard + wait reached 88.74–93.66%. These are warp-level issue states. For dense FP8, 78.0% of long-scoreboard PC samples landed on NANOSLEEP.SYNCS and 16.3% on BRA, while the tensor pipe remained active for 99.77% of elapsed cycles in the 32-call range. Waiting warps coexist with asynchronous MMA already in flight. Neither dominant math-pipe throttle nor a 10–15% cutoff for long scoreboard + wait is a necessary condition for compute saturation. The wait metric includes fixed-latency dependencies; it cannot isolate barrier overhead.

A power-limit verdict requires both a power-cap event and an observed clock drop. All dense power-check samples stayed at the target with zero SW Power Cap events. The sparse BF16/FP8/FP4 checks reached about 994 W, recorded SW Power Cap on 62/62, 73/73 and 58/72 samples, and dipped by one clock bin. Those observations establish a sustained power constraint. Sparse tensor activity of 80.25%, 76.97% and 70.03% leaves room for better pipeline utilization. The counters do not apportion the idle cycles among on-chip data supply, synchronization and epilogue work. All six arithmetic intensities exceed their HBM roofline crossover and DRAM SOL stays at 13.35–21.59%; HBM latency can still affect individual accesses.

The dense profiles use the 20-round winners shown above. FP8 also reached its highest clock-qualified sparse MFU at 8192³, one of the four original shapes. The BF16 and FP4 sparse peaks occurred outside their respective tables. Their profiles and the full sweep are in the [measurement appendix](gemm_sweep_appendix_en.md). Nsight Compute 2025.3.1 retained external clock control and cache state. MFU comes from unprofiled timing. Hardware throughput comes from a range replay of 32 warmed GEMMs.

| Path | M×N×K | Target MHz | Algorithm ID | MFU | Range SM MHz¹ | Tensor active | SM SOL | DRAM SOL | L2 SOL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 65536×16384×16384 | 1507 | 0 | 79.07% | 1504 | 97.49% | 97.88% | 21.59% | 44.86% |
| FP8 dense | 262144×8192×8192 | 1380 | 0 | 73.79% | 1375 | 99.77% | 99.78% | 13.35% | 58.89% |
| FP8 sparse | 8192×8192×8192 | 1380 | 67 | 57.99% | 1355 | 76.97% | 84.19% | 17.52% | 69.11% |
| FP4 dense | 131072×16384×16384 | 1342 | 4 | 67.82% | 1335 | 94.11% | 96.22% | 15.10% | 42.90% |

¹ SM frequency is estimated from elapsed SM cycles per second inside the profiled range. It is distinct from the NVML clock readback. SOL values use sustained hardware throughput; Tensor active is the fraction of elapsed cycles in which the tensor pipe was active.

**Power and duration.** The four winning windows shown here all reported zero SW Power Cap samples. A separate unprofiled run of the same operation used seven warm-up rounds followed by eight timed rounds, with NVML board power, SM frequency and clock-event samples approximately every 50 ms.

| Path | Original clock hits | Median power (W) | Additional run SM MHz | Additional clock hits | SW Power Cap samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 893/893 | 985.8 | 1507 | 69/69 | 0/69 |
| FP8 dense | 891/891 | 987.0 | 1380 | 71/71 | 0/71 |
| FP8 sparse | 45/45 | 993.8 | 1372–1380 | 59/73 | 73/73 |
| FP4 dense | 902/902 | 981.0 | 1342 | 59/59 | 0/59 |

**Warp stalls and sampled instructions.** The five stall columns are percentages per active warp for one profiled GEMM. The final column is from a separate PC-sampling run and gives the two most frequent opcodes among long-scoreboard samples. The percentages have different denominators.

| Path | Long scoreboard | Short scoreboard | Wait | Barrier | Math throttle | Top long-scoreboard opcodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 91.98% | 4.13% | 1.68% | 0.07% | 0.29% | NANOSLEEP.SYNCS 84.5% / BRA 15.1% |
| FP8 dense | 88.29% | 2.99% | 3.50% | 0.90% | 0.61% | NANOSLEEP.SYNCS 78.0% / BRA 16.3% |
| FP8 sparse | 73.84% | 1.54% | 8.29% | 5.81% | 0.22% | BRA 82.4% / NANOSLEEP.SYNCS 7.7% |
| FP4 dense | 84.29% | 1.91% | 4.45% | 1.49% | 0.08% | BRA 48.3% / NANOSLEEP.SYNCS 45.2% |

**BF16 dense.** The tensor pipe was active for 97.5% of cycles while DRAM reached 21.6% of sustained throughput. At the fixed clock, the remaining margin is primarily in the few idle tensor cycles. The board kept the target throughout the additional run.

**FP8 dense.** Tensor and SM throughput reached 99.8% active cycles and 99.8% SOL. The kernel is effectively compute-limited at this clock. Long-scoreboard samples coexist with nearly continuous MMA execution across the SM.

**FP8 sparse.** Tensor active reached 77.0% and DRAM SOL 17.5%. The short GEMM warrants the 32-call range: single-launch counter replay gave only 1204 MHz versus 1355 MHz in the range. Warp waits and the power cap appear alongside the remaining tensor idle cycles. These counters do not identify a single causal stall.

**FP4 dense.** The tensor pipe ran for 94.1% of cycles with DRAM at 15.1% SOL. Tensor compute accounts for most of the runtime. The remaining 5.9% idle-cycle fraction includes pipeline gaps and is not a direct prediction of MFU gains. The board-power run held 1342 MHz.

Many long-scoreboard samples fall on sleep or branch instructions in polling loops. Their share alone cannot establish HBM bandwidth saturation or distinguish TMA completion, MMA completion and a producer–consumer handoff. Board telemetry, metric CSVs and original profiler reports are under `fixed_shape_sweep/` (`peak_board.csv`, `peak_ncu.csv`, `peak_ncu_range.csv`, `peak_pc.csv` and three report ZIPs).

All native kernels use FP32 accumulation and BF16 output. Sparse GEMM timing starts after compression. CUTLASS C++ uses the SM100 configuration built with CUTLASS 4.5.0. The BF16 and FP8 TileLang tiles are 128×128×128 and 32×64×64. PyTorch uses its bundled cuSPARSELt 0.8.1. Raw kernel timings and clock samples are in `fixed_shape_sweep/gemm.csv` and `fixed_shape_sweep/clocks.csv`.

## 2:4 pruning and compression

The preprocessing comparison uses a **4096×8192** matrix A. All times are in microseconds (µs). Native cuSPARSELt compression takes 4.8–8.8 times as long as STRIP pruning. Compression therefore accounts for most of the preprocessing time when A must be prepared for every GEMM.

| Operation | BF16 | FP8 | FP4 | Output or measurement |
| --- | ---: | ---: | ---: | --- |
| CUDA STRIP | 34.43 | 27.07 | 28.89 | Pruned A in dense layout |
| cuSPARSELt STRIP | 25.61 | 29.55 | 27.47 | Pruned A in dense layout |
| cuSPARSELt compression | 225.81 | 219.40 | 132.04 | Native cuSPARSELt GEMM layout |
| CUTLASS C++ compression | 226.24 | 216.99 | 121.07 | CUTLASS SM100 GEMM layout |
| PyTorch `_cslt_compress` | 227.69 | 222.34 | × | Calls cuSPARSELt compression |
| TileLang compression | 53.35 | 47.19 | × | Natural-order packing |
| PyTorch tensor reference implementation | 519.61 | 509.89 | 251.22 | Natural-order packing, pairwise for FP4 |
| cuSPARSELt STRIP → cuSPARSELt compression | 251.67 | 251.78 | 160.49 | Both stages timed together |
| cuSPARSELt STRIP → CUTLASS compression | 251.71 | 254.49 | 160.25 | Both stages timed together |
| PyTorch `_sparse_semi_structured_tile` | 108.54 | × | × | 4×4 greedy pruning, packing in both orientations, and a mask |

At each precision, the native cuSPARSELt and CUTLASS compressors receive the same STRIP output. Both combined measurements start with cuSPARSELt pruning and time the two stages in sequence. TileLang and the PyTorch reference implementation use independent inputs and pack in natural order. The fused PyTorch operator constrains both rows and columns and produces compressed representations in both orientations, plus a mask. Compression timings exclude quantization and buffer setup. Validation checks the sparsity pattern, the packed representation, or the output of a GEMM consuming it, as appropriate for each path.

## PTX and machine-code analysis

cuSPARSELt 0.10.0 includes PTX entry points matching the B200 pruning kernels. For B200 compression, the instruction analysis uses the machine code (SASS) from the runtime kernels. A separate SM80 FP8 PTX example from the same library shows how position indices fit into a metadata field.

### Pruning

**The input is a dense M×K matrix A.** cuSPARSELt STRIP divides each row into nonoverlapping groups along K. It independently selects two items per group and zeros the remaining positions. An item is one scalar for BF16 and FP8, or a pair of adjacent scalars for FP4.

| Precision | Input per group | Selection rule |
| --- | --- | --- |
| BF16 | Four 16-bit values (8 bytes) | Keep the two largest magnitudes |
| FP8 E4M3 | Four 8-bit values (4 bytes) | Keep the two largest magnitudes |
| FP4 E2M1 | Eight 4-bit values (4 bytes) | Sum the magnitudes within each adjacent pair and keep the two highest-scoring pairs |

**Computing scores from the input bits.** For BF16, `ld.global.nc.v4.b32` loads 16 bytes, enough for eight BF16 values. After shared-memory staging, `abs.bf16` takes the absolute value and `cvt.f32.bf16` converts the magnitude to FP32. For the group `[-1, 4, -3, 2]`, the scores are `[1, 4, 3, 2]`. Registers retain the original signed values for writeback. For FP8, `ld.global.nc.v2.b32` loads eight bytes. Each `cvt.rn.f16x2.e4m3x2` unpacks two E4M3 values into two FP16 values, and `abs.f16` followed by `cvt.f32.f16` produces the four FP32 magnitudes for a group. A vector load can span multiple groups. Each pruning decision still covers exactly one group.

**Choosing two positions.** The BF16 STRIP PTX uses six `add.f32` instructions to score every pair of positions. Each candidate has a four-bit mask, with bit 0 corresponding to position 0.

| Candidate positions | (0,1) | (0,2) | (0,3) | (1,2) | (1,3) | (2,3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sum of magnitudes | 5 | 4 | 3 | 7 | 6 | 5 |
| Candidate mask (binary) | 0011 | 0101 | 1001 | 0110 | 1010 | 1100 |

`setp.leu.f32` writes the comparison result to a predicate register. For finite inputs, `selp` keeps the current candidate when the new score is less than or equal to the best score so far. This resolves ties in favor of the earlier pair. At (1,2), the best score rises from 5 to 7 and the mask changes from `0011` to `0110`. Both remaining candidates score lower, so positions 1 and 2 survive.

These three PTX instructions implement the comparison for (1,2) in the BF16 kernel. Register `%r83` holds the new score of 7 and `%r89` holds the previous best of 5. The comparison gives `%p6 = false`. The second instruction selects the immediate 6 (mask `0110`) into `%r90`. The third selects 7 into `%r91` for the next comparison.

```ptx
setp.leu.f32 %p6, %r83, %r89;
selp.b32 %r90, %r88, 6, %p6;
selp.f32 %r91, %r89, %r83, %p6;
```

**Writing the pruned group.** The BF16 path uses `and.b32` to extract each mask bit and `selp.b16` to select either the original 16-bit value or zero. Position 2 receives the original value `-3`. Its magnitude, 3, was used only for scoring. A vectorized `st.global.v4.b32` writes the results back. The example group becomes `[0, 4, -3, 0]`. The matrix keeps its shape, element width, and row layout. The four-bit pruning mask has served its purpose.

**Scoring pairs in FP4.** Each `ld.global.nc.b64` reads 16 E2M1 values, with two adjacent values per byte. `prmt.b32` and bit operations unpack the data. `abs.f16x2` takes both magnitudes together, then `cvt.f32.f16` and `add.f32` produce one score per pair. For example, `[(-1, 0.5), (4, -1), (-3, 2), (0.5, -2)]` yields pair scores of `[1.5, 5, 5, 2.5]`. Of the six combinations, the middle two pairs give the highest total, 10. The output is `[(0, 0), (4, -1), (-3, 2), (0, 0)]`. One mask bit controls two adjacent K positions.

### Compression

**The input is the pruned M×K matrix A.** cuSPARSELt writes the two retained items from each group into two value slots in their original order. It also records the original position of each item within the group. The group `[0, 4, -3, 0]` therefore produces values `[4, -3]` and positions `[1, 2]`. GEMM uses both to match the packed values to the correct rows of B.

**Detecting zeros on B200.** All three cuSPARSELt 0.10.0 runtime kernel names begin with `cutlass3x_sm100_sparse_compression_`. The library exposes no matching PTX entry points for these kernels. The following instructions come from their disassembled cubins. `LDG` loads from global memory and `LDS` reads the staged values from shared memory. `LOP3.LUT` masks off the sign bits and sets a predicate according to the remaining magnitude bits.

| Precision and kernel name suffix | Shared-memory load and mask | Condition for a nonzero item |
| --- | --- | --- |
| BF16 · `4_2_bf16_16bits_t` | `LDS.U16`, `0x7fff` | At least one of the 15 magnitude bits is set |
| FP8 · `4_2_e4m3_8bits_t` | `LDS.U8`, `0x7f` | At least one of the 7 magnitude bits is set |
| FP4 · `8_4_pairwise_e2m1_4bits_t` | `LDS.U8`, `0x77` | After removing the sign bit from each nibble, either nonzero magnitude retains the whole pair |

**Filling value slots on B200.** In the FP8 kernel, a predicated `STS.U8` writes the original byte to an output slot in shared memory. In the example, the kernel skips the zero at position 0, writes 4 from position 1 to slot 0, and writes -3 from position 2 to slot 1. A counter tracks the number of items written. `SHF.L.U32` shifts the current slot number left by two bits. The following `ISETP` instructions use that result to select which index register receives the current position, 1 or 2. Byte permutations, bit operations, and global stores then arrange the values and metadata in the GEMM input layout. In FP4, one slot holds a pair. For example, `(0, -2)` passes the `0x77` check, so the kernel retains the full byte, including the zero.

**Packing two indices into four bits.** The library’s SM80 FP8 `compressSparseTensor_4_2` PTX shows the encoding directly. `shl.b32` shifts an index into its field, `and.b16` clears the old field, and `or.b16` inserts the new bits. For positions `[1, 2]`, the first index occupies the low two bits and the second occupies the high two bits, giving `1 | (2 << 2) = 0b1001`. The pruning mask `0b0110` identifies which of the four input positions survived. The compression field `0b1001` identifies the source position of each packed slot. This PTX uses `st.u8` to write the retained FP8 values and `st.u16` to write 16 bits of metadata for four groups at once. The example describes the fields within a group. The SM100 kernel determines the physical offsets of groups in the B200 buffer.

For a 4096×8192 input, BF16 and FP8 each have 4096×8192÷4 groups. At four index bits per group, the metadata occupies 4 MiB. FP4 groups eight scalars at a time and uses four bits to record the two retained pair positions, bringing metadata down to 2 MiB. The temporary workspace and GEMM scale factors are allocated separately.

| Precision | Pruned A | Retained values | Position metadata | Total compressed size (% of pruned A) |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 64 MiB | 32 MiB | 4 MiB | 36 MiB (56.25%) |
| FP8 E4M3 | 32 MiB | 16 MiB | 4 MiB | 20 MiB (62.5%) |
| FP4 E2M1 | 16 MiB | 8 MiB | 2 MiB | 10 MiB (62.5%) |

PTX 9.4 also defines `spcompress` and `tcgen05.ld.spcompress`. Their listed target is `sm_107a`. B200 targets `sm_100a`.

### FP4 sparse GEMM on B200: following one K tile

cuSPARSELt configuration 53 computes `M=N=K=16384` with E2M1 values for A and B, UE4M3 block scales, FP32 accumulation, and BF16 output. Two thread blocks (CTAs) cooperate on a logical 256×256 output tile. One main-loop tile spans 256 logical K positions, giving 64 such tiles across K. PCs below are hexadecimal byte offsets from the start of the selected kernel.

The operands occupy **different on-chip memories while the MMA executes**. SMEM is thread-block shared memory. TMEM is Blackwell Tensor Memory used by the Tensor Cores. In SASS, `UR` denotes a warp-uniform register, often holding an address, descriptor, or loop state.

```text
Packed A, dense B     global memory → TMA → SMEM ──────────────────┐
Positions E, S_A/S_B  global memory → TMA → SMEM → UTCCP → TMEM ──┤
                                                                   ↓
                                                       Tensor Core sparse MMA
                                                                   ↓
                                     FP32 partial sums stay in TMEM across K tiles
                                                                   ↓
                        LDTM → thread registers → BF16 conversion → SMEM → TMA → global D
```

Global memory refers to the address space of the matrix buffers. Accesses may hit L2 or reach HBM. Disassembly identifies the address spaces. Cache hit rates require a separate measurement.

#### 1. TMA stages five inputs in shared memory

A CTA contains 256 threads in eight warps. At `0x0350` the kernel reads the thread index. At `0x04b0` it shifts the index right by five to derive the warp index, which is then placed in `UR21`. In the branch examined here, the check at `0x1f60` routes warp 2 to the input path, `0x3930` routes warp 0 to the path containing the MMA, and `0x4d30` routes warps 4–7 to output handling. The producer uses `ELECT` at `0x2ab0` to select the issuing lane. The Tensor Memory Accelerator (TMA) performs the asynchronous tile transfers.

| Load PC | What TMA reads from global memory | SMEM region offset | Consumer |
| --- | --- | --- | --- |
| `0x2cf0` · 3D | Retained A values, two FP4 values per byte | `+0xc800` | First MMA `gdesc` addresses a packed A subtile |
| `0x2d50` · 3D | Dense FP4 values of B across the full K dimension | `+0x18800` | Second MMA `gdesc` addresses a B subtile |
| `0x2d60` · 4D | Block scales S_A for A | `+0x33800` | UTCCP copies the fragments to the S_A region of TMEM |
| `0x2d70` · 4D | Block scales S_B for B | `+0x35000` | UTCCP copies the fragments to the S_B region of TMEM |
| `0x2d80` · 4D | Position metadata E for the retained pairs of A | `+0x30800` | UTCCP copies the fragments to the E region of TMEM |

All five loads carry `.MULTICAST.2CTA`. The 3D and 4D qualifiers describe the TMA tensor maps. The region offsets come from destination address calculations at `0x2c10–0x2c80`. The actual address also includes the CTA base, pipeline slot, and layout offsets. For example, the load into region `+0x30800` matches the compute path at `0x3da0`, which constructs the source descriptor for the E copy at `0x4440`. The other four roles follow from matching their producer and consumer addresses in the same way.

Across the **whole logical tile**, A has 256×256 scalar positions. Keeping half gives 16 KiB of FP4 data. Four index bits per eight positions consume 4 KiB for E. The dense 256×256 B tile occupies 32 KiB. These are useful payload sizes. Per-CTA and HBM traffic also depend on work partitioning, multicast, and caching.

#### 2. Six pipeline slots connect TMA to the compute warp

TMA can prepare upcoming K tiles while the Tensor Cores process the current tile. Before reusing a slot, the producer can check its release state with `SYNCS.PHASECHK.TRANS64.TRYWAIT` at `0x2a60` and execute a transaction-barrier `ARRIVE` at `0x2a80`. It advances the slot number, wraps to zero at six, and flips the phase on wraparound. The next use of slot zero can therefore be distinguished from its previous use. After the five TMA loads, `0x2df0` branches for another input tile if needed.

On the compute path, `0x42d0` checks whether the input stage is ready. If the transfer is outstanding, `0x4320` branches to a wait path at `0x18de0–0x18e20` that rechecks the phase, conditionally sleeps, and returns. The barriers communicate **when a slot can be read or reused**. The FP4 data travels through TMA and the on-chip memories.

#### 3. E and the scales move to TMEM. A and B stay in SMEM for the MMA

UTCCP copies asynchronously from shared memory into TMEM. These three instructions illustrate copies of E, S_A, and S_B, respectively. The `gdesc[...]` operand describes the source fragment in SMEM and `tmem[...]` identifies the destination.

```sass
/*4440*/  UTCCP.T.S.2CTA.128dp128bit tmem[UR16+0x1c0], gdesc[UR18] ;
/*4460*/  UTCCP.T.S.2CTA.4x32dp128bit tmem[UR16+0x1c4], gdesc[UR6] ;
/*4480*/  UTCCP.T.S.2CTA.4x32dp128bit tmem[UR16+0x1cc], gdesc[UR4] ;
```

One `128dp128bit` copy places E at `UR16+0x1c0`. Two `4x32dp128bit` copies place A scales at `+0x1c4, +0x1c8`. Four more place B scales at `+0x1cc, +0x1d0, +0x1d4, +0x1d8`. These offsets use TMEM address encoding. The SMEM offsets in the preceding table are byte offsets. The kernel still supplies scale operands along this path when all scales equal one.

The MMA operand setup ties the copies to their uses. At `0x4100`, `UR48` is set to `UR16+0x1c0`, the destination of the E copy. The first scale addresses are built from `UR52, UR53`, pointing to the S_A fragment at `+0x1c4` and the S_B fragment at `+0x1cc`. In parallel, `0x44f0, 0x4500` construct the shared-memory descriptors for A and B. All five inputs are now available to the Tensor Cores.

#### 4. Two sparse MMAs update one FP32 accumulator tile

```sass
/*4520*/  UTCOMMA.2CTA.4X gdesc[UR8], gdesc[UR4], tmem[UR43], tmem[UR48], idesc[UR49], tmem[UR52], !UPT ;
/*45a0*/  UTCOMMA.2CTA.4X gdesc[UR10], gdesc[UR12], tmem[UR43], tmem[UR46], idesc[UR47], tmem[UR50], UPT ;
/*45c0*/  UTCBAR.2CTA.MULTICAST [UR17], URZ, UR7 ;
/*48d0*/  UTCOMMA.2CTA.4X gdesc[UR10], gdesc[UR8], tmem[UR43], tmem[UR48], idesc[UR49], tmem[UR52], UP3 ;
/*48f0*/  UTCOMMA.2CTA.4X gdesc[UR18], gdesc[UR20], tmem[UR43], tmem[UR46], idesc[UR47], tmem[UR50], UPT ;
/*4900*/  UTCBAR.2CTA.MULTICAST [UR42], URZ, UR31 ;
/*4930*/  BRA.U UP0, 0x4620 ;
```

The operands of `0x4520`, in disassembly order, have the following roles.

| Operand | Action and memory location |
| --- | --- |
| `gdesc[UR8]`, `gdesc[UR4]` | The Tensor Cores read packed A and dense B from SMEM using these descriptors |
| `tmem[UR43]` | Address of the FP32 accumulator tile. The first MMA writes partial sums. With accumulation enabled, the operation also reads the previous sums |
| `tmem[UR48]` | Reads E from TMEM to identify the two pairs of K positions in B corresponding to the retained pairs in A |
| `idesc[UR49]`, `tmem[UR52]` | Instruction descriptor and block-scale operand. The Tensor Cores apply the associated UE4M3 scales to A and B in the multiply-accumulate |
| `!UPT` | Always false, so this MMA initializes the tile with its product. At `0x45a0`, the always-true `UPT` enables accumulation |

At the PTX level, this is a two-CTA, block-scaled sparse `tcgen05.mma.sp`. At each retained position k, the contribution to D[m,n] is `(A[m,k] × S_A) × (B[k,n] × S_B)`, using the scale of the corresponding A block and B block. The `.4X` suffix corresponds to the four-way scale-vector form. VEC32 partitions the 128 logical K positions of one MMA into four groups.

Consider eight K positions. E selects pairs 1 and 3 (zero-based), packed A supplies `[(2,-1),(-0.5,1)]`, and a column of B contains `[(1,2),(3,4),(-1,2),(2,1)]`. With unit scales, this group contributes `2×3 + (-1)×4 + (-0.5)×2 + 1×1 = 2` to the output. E aligns the K positions inside the matrix operation, allowing the main loop to consume A in compressed form.

The first MMA covers 128 logical K positions. At `0x45a0` the kernel switches A and B descriptors, metadata, and scale fragments for the next 128 positions, writing the same `tmem[UR43]`. Together the two MMAs cover one K=256 tile. At `0x45c0`, `UTCBAR.2CTA.MULTICAST` arranges a completion notification for the preceding asynchronous Tensor Core work. Subsequent iterations update the same accumulator at `0x48d0, 0x48f0`, issue another notification at `0x4900`, and branch back at `0x4930` if tiles remain. The FP32 partial sums stay on chip in TMEM across the K loop.

#### 5. Output warps turn TMEM partial sums into a global BF16 matrix

```sass
/*56d0*/  LDTM.16dp256bit.x8 R40, tmem[UR4] ;
/*5720*/  FFMA2 R76, R83.reuse.F32, R40.F32x2.HI_LO, R0.F32 ;
/*5860*/  F2FP.BF16.F32.PACK_AB R4, R5, R4 ;
/*59d0*/  STSM.16.MT88.4 [R8+0x400], R4 ;
/*7410*/  UTMASTG.3D [UR16], [UR8] ;
/*7420*/  UTMASTG.3D [UR24], [UR8] ;
/*7430*/  UTMACMDFLUSH ;
```

At `0x56d0`, LDTM reads an FP32 accumulator fragment from TMEM into thread registers starting at `R40`. The `FFMA2` at `0x5720` consumes FP32 values from that fragment in the elementwise output path. For this operation, `alpha=1, beta=0`, so the numerical result is the final product rounded to BF16. At `0x5860`, `F2FP.BF16.F32.PACK_AB` converts two FP32 values to BF16 and packs them into a 32-bit register. At `0x59d0`, STSM writes the register fragment into SMEM in matrix layout so that TMA can read a tile.

The output path contains `FENCE.VIEW.ASYNC.S` at `0x6880` and a thread barrier at `0x6ce0` to coordinate thread writes to shared memory with asynchronous reads. The two `UTMASTG.3D` instructions at `0x7410, 0x7420` issue global stores to D from separate SMEM fragments, followed by `UTMACMDFLUSH`. The output thus travels from **FP32 in TMEM → FP32/BF16 in thread registers → BF16 in SMEM → global BF16 matrix D**.

These PCs identify representative branches and loop bodies in `b200/sass/cusparselt_fp4.sass`. CUPTI matched all 500 CUDA Graph launches in the final five rounds to this function, and the output passed elementwise validation. The disassembly tracks operands and control flow. Per-stage execution times require separate measurement.

## Data and reproduction

Measurements used one NVIDIA B200 with CUDA 13.0, cuBLASLt 13.1.1, cuSPARSELt 0.10.0, TileLang 0.1.12, and PyTorch 2.13.0+cu130.

The historical CUTLASS C++ benchmarks use commit `3e81d0d41f8741918e7e4f83f37d219d0f3ea6dc`. The script `b200/run.sh` builds and runs the CUDA benchmarks. TileLang GEMM uses `b200/tilelang_sparse.py`. TileLang and PyTorch preprocessing use `b200/tilelang_preprocess.py`.

Per-round timings are under `b200/`. The historical GEMM files are `bf16_gemm.csv`, `results.csv`, `cutlass_results.csv`, `tilelang_bf16_gemm.csv`, `tilelang_results.csv`, and `tilelang_fp8_gemm_tuning.csv`. The preprocessing files are `bf16_preprocess.csv`, `preprocess_extra_shapes.csv`, `report_torch_preprocess.csv`, and `tilelang_preprocess_extra_shapes.csv`.

Run the following commands from the repository root. Set `CUTLASS_ROOT` to the source tree at the commit above and `CUSPARSELT_ROOT` to the directory containing the cuSPARSELt 0.10.0 headers and shared library.

```bash
python -m pip install --no-deps --target /tmp/b200-cusparselt nvidia-cusparselt-cu13==0.10.0

BENCHMARK_PRECISIONS=bf16 CUTLASS_ROOT=/tmp/b200-cutlass \
  CUSPARSELT_ROOT=/tmp/b200-cusparselt/nvidia/cu13 bash b200/run.sh /tmp/bf16_gemm.csv gemm
BENCHMARK_PRECISIONS=bf16 CUTLASS_ROOT=/tmp/b200-cutlass \
  CUSPARSELT_ROOT=/tmp/b200-cusparselt/nvidia/cu13 bash b200/run.sh /tmp/bf16_preprocess.csv preprocess '4096 4096 8192'
LD_PRELOAD=/tmp/b200-cusparselt/nvidia/cu13/lib/libcusparseLt.so.0 \
  /opt/sglang/bin/python b200/tilelang_preprocess.py bf16 4096 8192 --torch-native
```
