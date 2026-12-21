# B200 GEMM measurements by shape and clock

## GEMM performance

The dense cuBLASLt baseline uses the fastest configuration among the heuristic candidates. The cuSPARSELt times come from direct library calls and use whichever plan was faster, the default or the one found by the library’s search.

All paths use FP32 accumulation, BF16 output, batch size 1, `alpha=1`, and `beta=0`. The native library paths share inputs. TileLang uses the same value range, an independent sparsity mask, and row-major output. BF16 and FP8 use scalar 2:4 sparsity. FP4 retains two of every four pairs and uses UE4M3 block scale factors set to one, with VEC16 for dense GEMM and VEC32 for sparse GEMM.

CUDA events measure GEMM calls in a CUDA Graph. Each table reports the median over five rounds for the highest-MFU configuration measured for each implementation and shape. Bold marks the highest sparse MFU for each shape. CUTLASS uses a 256×128 M×N tile with K tile sizes of 64, 128, and 256 for BF16, FP8, and FP4, respectively. The TileLang BF16 results cover three tile configurations. The FP8 results compare the baseline with smaller tiles.

Model FLOP utilization (MFU) is `2MNK / elapsed time / single-GPU peak throughput`. Sparse throughput uses the dense-equivalent FLOP count. The dense and sparse peaks in PFLOP/s are 2.25 and 4.5 for BF16, 4.5 and 9 for FP8, and 9 and 18 for FP4. Speedup is the median dense cuBLASLt time divided by the median sparse time at the same precision and shape. A speedup below 1× means the sparse kernel takes longer. Dense cells show **time in ms / MFU**. Sparse cells show **time in ms / MFU / speedup**.

### Dense and sparse GEMM across shapes at fixed SM clock targets

GPU 0 (B200, 1000 W) ran all 15 distinct GEMM shapes in the earlier four-shape and 13-shape tables. Each precision used its previously selected SM clock target, set before running the benchmark. Memory ran at 3996 MHz. Of 195 measurements, 128 held the requested SM clock at every sample. The summary ranks only those runs. Dense MFU uses nominal peaks of 2.25/4.5/9 PFLOP/s for BF16/FP8/FP4; sparse MFU uses 4.5/9/18 PFLOP/s with dense-equivalent 2MNK.

| Precision | Target SM MHz | Earlier dense frequency sweep (M×N×K · MFU) | Dense shape sweep | Dense long-run verification | Sparse shape sweep |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1507 | 16384×16384×16384 · 78.66% | 65536×16384×16384 · 79.21% | 65536×16384×16384 · 79.07% | cuSPARSELt · 262144×8192×8192 · 65.26% |
| FP8 | 1380 | 8192×8192×8192 · 71.60% | 262144×8192×8192 · 73.78% | 262144×8192×8192 · 73.79% | cuSPARSELt · 8192×8192×8192 · 57.99% |
| FP4 | 1342 | 2048×16384×16384 · 63.74% | 131072×16384×16384 · 67.66% | 131072×16384×16384 · 67.82% | cuSPARSELt · 32768×16384×16384 · 50.45% |

The sweep uses the median of five CUDA-event rounds after warm-up. The dense confirmation column uses the median of 20 rounds from two independent processes with every clock sample on target. Finalists include the highest on-target sweep result, the top two sweep results regardless of throttling, and the earlier winning shape; if needed, further on-target shapes are tested. The earlier sweep column retains the original 20-round result.

Each dense cell reports ms / MFU; a sparse cell adds speedup over the cuBLASLt dense time in that row. A bracketed clock range (MHz) marks a timing window that missed the target. A speedup is a same-target observation when either run shows a clock range. × denotes an unsupported path. The native cuSPARSELt and PyTorch columns are two interfaces to the same library family.

At the dense long-run winning shape, the following sparse path was fastest among pairs whose five-round measurements both held the target. The speedup uses the matched five-round dense measurement.

| Precision | Target MHz | Dense winning M×N×K | Fastest sparse path | Sparse ms | Sparse MFU | Speedup | Fastest at requested setting · speedup · sparse clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1507 | 65536×16384×16384 | TileLang | 62.90125 | 12.43% | 0.31× | PyTorch/cuSPARSELt · 1.58× · 1447–1462 MHz |
| FP8 | 1380 | 262144×8192×8192 | CUTLASS C++ | 10.48997 | 37.27% | 1.01× | PyTorch/cuSPARSELt · 1.62× · 1312–1327 MHz |
| FP4 | 1342 | 131072×16384×16384 | cuSPARSELt | 7.89080 | 49.54% | 1.46× | cuSPARSELt · 1.46× · 1342–1342 MHz |

#### BF16 · 1507 MHz

| M×N×K | cuBLASLt dense | cuSPARSELt | CUTLASS C++ | TileLang | PyTorch/cuSPARSELt |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.08875 / 68.83% | 0.05829 / 52.40% / 1.52× | 0.07477 / 40.85% / 1.19× | 0.24363 / 12.54% / 0.36× | 0.06147 / 49.68% / 1.44× |
| 5120×4096×16384 | 0.40220 / 75.94% | 0.28019 / 54.50% / 1.44× | 0.34946 / 43.70% / 1.15× | 1.19244 / 12.81% / 0.34× | 0.28246 / 54.06% / 1.42× |
| 2048×8192×8192 | 0.17583 / 69.48% [1470–1477] | 0.11556 / 52.86% / 1.52× | 0.14109 / 43.29% / 1.25× | 0.48755 / 12.53% / 0.36× | 0.11918 / 51.25% / 1.48× |
| 8192×8192×8192 | 0.62826 / 77.78% [1477–1507] | 0.39394 / 62.02% / 1.59× | 0.59362 / 41.16% / 1.06× [1477–1485] | 1.93450 / 12.63% / 0.32× | 0.39831 / 61.34% / 1.58× |
| 16384×8192×8192 | 1.24870 / 78.27% [1477–1500] | 0.77786 / 62.82% / 1.61× [1492–1507] | 1.41510 / 34.53% / 0.88× [1440–1462] | 3.85923 / 12.66% / 0.32× | 0.78869 / 61.96% / 1.58× [1485–1507] |
| 32768×8192×8192 | 2.48000 / 78.82% [1477–1500] | 1.53261 / 63.77% / 1.62× | 2.82145 / 34.64% / 0.88× [1425–1440] | 7.64374 / 12.79% / 0.32× | 1.53456 / 63.69% / 1.62× |
| 65536×8192×8192 | 4.94616 / 79.04% [1470–1500] | 3.02024 / 64.72% / 1.64× | 5.65862 / 34.54% / 0.87× [1425–1440] | 15.28074 / 12.79% / 0.32× | 3.03560 / 64.39% / 1.63× |
| 131072×8192×8192 | 9.85204 / 79.36% [1485–1500] | 6.03776 / 64.75% / 1.63× | 11.33322 / 34.49% / 0.87× [1410–1425] | 30.48713 / 12.82% / 0.32× | 6.02809 / 64.85% / 1.63× |
| 262144×8192×8192 | 19.62951 / 79.66% [1485–1500] | 11.98087 / 65.26% / 1.64× | 22.74358 / 34.38% / 0.86× [1410] | 61.00370 / 12.82% / 0.32× | 12.00929 / 65.11% / 1.63× |
| 2048×16384×16384 | 0.65798 / 74.27% [1402–1425] | 0.39670 / 61.59% / 1.66× [1477–1485] | 0.53310 / 45.83% / 1.23× | 1.99952 / 12.22% / 0.33× | 0.39827 / 61.35% / 1.65× [1485–1500] |
| 8192×16384×16384 | 2.49624 / 78.31% | 1.57831 / 61.92% / 1.58× [1462–1485] | 2.39158 / 40.87% / 1.04× [1395–1425] | 7.94806 / 12.30% / 0.31× | 1.58220 / 61.77% / 1.58× [1462–1485] |
| 16384×16384×16384 | 4.98685 / 78.39% | 3.15219 / 62.01% / 1.58× [1462–1470] | 5.99327 / 32.61% / 0.83× [1380–1387] | 15.76399 / 12.40% / 0.32× | 3.15359 / 61.98% / 1.58× [1440–1477] |
| 32768×16384×16384 | 9.92790 / 78.76% | 6.24323 / 62.62% / 1.59× [1447–1462] | 11.84043 / 33.02% / 0.84× [1402–1417] | 31.50039 / 12.41% / 0.32× | 6.24138 / 62.64% / 1.59× [1455–1470] |
| 65536×16384×16384 | 19.74074 / 79.21% | 12.48126 / 62.64% / 1.58× [1447–1462] | 23.60897 / 33.12% / 0.84× [1395–1410] | 62.90125 / 12.43% / 0.31× | 12.47078 / 62.70% / 1.58× [1447–1462] |
| 131072×16384×16384 | 39.67788 / 78.82% [1485–1507] | 25.06312 / 62.39% / 1.58× [1455–1462] | 47.26713 / 33.08% / 0.84× [1395–1402] | 125.79853 / 12.43% / 0.32× | 25.00272 / 62.54% / 1.59× [1455–1462] |

#### FP8 · 1380 MHz

| M×N×K | cuBLASLt dense | cuSPARSELt | CUTLASS C++ | TileLang | PyTorch/cuSPARSELt |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.04939 / 61.84% | 0.03617 / 42.22% / 1.37× | 0.04764 / 32.05% / 1.04× | 7.06933 / 0.22% / 0.007× | 0.03896 / 39.19% / 1.27× |
| 5120×4096×16384 | 0.22945 / 66.55% [1327–1350] | 0.14670 / 52.05% / 1.56× | 0.19811 / 38.54% / 1.16× | 34.95941 / 0.22% / 0.007× | 0.14952 / 51.07% / 1.53× |
| 2048×8192×8192 | 0.09642 / 63.35% | 0.06492 / 47.05% / 1.49× | 0.08500 / 35.93% / 1.13× | 14.07383 / 0.22% / 0.007× | 0.06823 / 44.76% / 1.41× |
| 8192×8192×8192 | 0.34131 / 71.59% | 0.21066 / 57.99% / 1.62× | 0.32026 / 38.15% / 1.07× | 55.82643 / 0.22% / 0.006× | 0.25809 / 47.34% / 1.32× |
| 16384×8192×8192 | 0.67553 / 72.34% | 0.41318 / 59.13% / 1.63× [1350–1372] | 0.66273 / 36.87% / 1.02× | 111.49283 / 0.22% / 0.006× | 0.41696 / 58.60% / 1.62× [1357–1372] |
| 32768×8192×8192 | 1.34295 / 72.78% | 0.82539 / 59.21% / 1.63× [1335–1350] | 1.32512 / 36.88% / 1.01× | 222.89702 / 0.22% / 0.006× | 0.82593 / 59.17% / 1.63× [1335–1357] |
| 65536×8192×8192 | 2.65795 / 73.54% | 1.64449 / 59.43% / 1.62× [1327–1342] | 2.64246 / 36.99% / 1.01× | 445.54773 / 0.22% / 0.006× | 1.64543 / 59.40% / 1.62× [1320–1350] |
| 131072×8192×8192 | 5.30603 / 73.68% | 3.28903 / 59.43% / 1.61× [1320–1335] | 5.25971 / 37.16% / 1.01× | 890.86993 / 0.22% / 0.006× | 3.27457 / 59.69% / 1.62× [1312–1335] |
| 262144×8192×8192 | 10.59776 / 73.78% | 6.57797 / 59.43% / 1.61× [1320] | 10.48997 / 37.27% / 1.01× | 1798.75903 / 0.22% / 0.006× | 6.56117 / 59.58% / 1.62× [1312–1327] |
| 2048×16384×16384 | 0.36115 / 67.66% [1290–1312] | 0.20924 / 58.39% / 1.73× [1342–1350] | 0.30809 / 39.65% / 1.17× | 55.81045 / 0.22% / 0.006× | 0.21023 / 58.11% / 1.72× [1365–1372] |
| 8192×16384×16384 | 1.39800 / 69.91% | 0.81893 / 59.67% / 1.71× [1290–1335] | 1.35823 / 35.98% / 1.03× [1350–1372] | 222.43661 / 0.22% / 0.006× | 0.82655 / 59.12% / 1.69× [1297–1320] |
| 16384×16384×16384 | 2.78661 / 70.15% | 1.63228 / 59.88% / 1.71× [1282–1335] | 3.52918 / 27.69% / 0.79× [1312–1342] | 444.70056 / 0.22% / 0.006× | 1.62180 / 60.26% / 1.72× [1290–1365] |
| 32768×16384×16384 | 5.54983 / 70.44% | 3.17533 / 61.56% / 1.75× [1312–1327] | 6.35491 / 30.76% / 0.87× [1327–1342] | 889.15704 / 0.22% / 0.006× | 3.16814 / 61.70% / 1.75× [1297–1327] |
| 65536×16384×16384 | 10.93524 / 71.50% | 6.31428 / 61.91% / 1.73× [1305–1320] | 12.71143 / 30.75% / 0.86× [1327–1335] | 1777.43701 / 0.22% / 0.006× | 6.32299 / 61.83% / 1.73× [1312–1320] |
| 131072×16384×16384 | 21.80362 / 71.72% | 12.95348 / 60.36% / 1.68× [1290–1297] | 25.45695 / 30.71% / 0.86× [1312–1327] | 3593.72778 / 0.22% / 0.006× | 12.94108 / 60.42% / 1.68× [1282–1297] |

#### FP4 · 1342 MHz

| M×N×K | cuBLASLt dense | cuSPARSELt | CUTLASS C++ | TileLang | PyTorch/cuSPARSELt |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.03227 / 47.32% | 0.02672 / 28.57% / 1.21× | 0.03274 / 23.32% / 0.99× | × | × |
| 5120×4096×16384 | 0.13362 / 57.15% | 0.09714 / 39.30% / 1.38× | 0.11626 / 32.84% / 1.15× | × | × |
| 2048×8192×8192 | 0.05753 / 53.09% | 0.04351 / 35.10% / 1.32× | 0.05336 / 28.62% / 1.08× | × | × |
| 8192×8192×8192 | 0.20005 / 61.07% | 0.13875 / 44.02% / 1.44× | 0.19362 / 31.55% / 1.03× | × | × |
| 16384×8192×8192 | 0.38953 / 62.73% | 0.28157 / 43.39% / 1.38× | 0.38709 / 31.56% / 1.01× | × | × |
| 32768×8192×8192 | 0.76614 / 63.78% | 0.55680 / 43.88% / 1.38× | 0.76433 / 31.97% / 1.00× | × | × |
| 65536×8192×8192 | 1.51318 / 64.59% | 1.09402 / 44.67% / 1.38× | 1.51706 / 32.21% / 1.00× | × | × |
| 131072×8192×8192 | 2.99553 / 65.25% | 2.17087 / 45.02% / 1.38× | 3.02291 / 32.33% / 0.99× | × | × |
| 262144×8192×8192 | 5.96934 / 65.49% | 4.32864 / 45.16% / 1.38× | 6.03430 / 32.39% / 0.99× | × | × |
| 2048×16384×16384 | 0.19134 / 63.85% | 0.13608 / 44.89% / 1.41× | 0.18119 / 33.71% / 1.06× | × | × |
| 8192×16384×16384 | 0.73826 / 66.19% | 0.51028 / 47.88% / 1.45× | 0.69748 / 35.03% / 1.06× | × | × |
| 16384×16384×16384 | 1.46301 / 66.80% | 0.97327 / 50.21% / 1.50× | 1.66663 / 29.32% / 0.88× [1125–1185] | × | × |
| 32768×16384×16384 | 2.89368 / 67.55% | 1.93738 / 50.45% / 1.49× | 3.76244 / 25.98% / 0.77× [1170–1207] | × | × |
| 65536×16384×16384 | 5.79972 / 67.41% | 3.96674 / 49.28% / 1.46× | 7.56416 / 25.84% / 0.77× [1170–1200] | × | × |
| 131072×16384×16384 | 11.55606 / 67.66% | 7.89080 / 49.54% / 1.46× | 15.19532 / 25.73% / 0.76× [1177–1192] | × | × |

The dense input is fully populated. Sparse timings cover GEMM on prepacked A and dense B, with preparation outside the timed region. All measured outputs matched a BF16-output reference elementwise. Native runs used cuBLASLt 13.1.1, cuSPARSELt 0.10.0 (default versus library search) and the project’s SM100 CUTLASS C++ configuration compiled against CUTLASS 4.5.0. TileLang 0.1.12 used 128×128×128 tiles for BF16 and 32×64×64 for FP8. PyTorch 2.13.0+cu130 used its bundled cuSPARSELt 0.8.1, column-major B, and the faster correct configuration from the default and returned algorithm ID. TileLang FP4 and PyTorch FP4 are unsupported here. The PyTorch semi-structured CUTLASS path is unavailable on SM100 for all three precisions. NVML sampled clocks every ~20 ms during timing. Full rounds, clock samples, and per-interface coverage are in `fixed_shape_sweep/gemm.csv`, `clocks.csv`, `dense_verification.csv` and `coverage.csv`.

#### Nsight Compute at the highest fixed-clock MFU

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
| BF16 sparse | 1507 | 2.937 / 3.654 | **80.4%** | 2,280 / 475 |
| FP8 dense | 1380 | 3.320 / 3.346 | **99.2%** | 3,264 / 435 |
| FP8 sparse | 1380 | 5.219 / 6.693 | **78.0%** | 3,892 / 869 |
| FP4 dense | 1342 | 6.104 / 6.508 | **93.8%** | 5,589 / 845 |
| FP4 sparse | 1342 | 9.080 / 13.016 | **69.8%** | 7,044 / 1,690 |

A 75–85% tensor-active reading and SM SOL above 80% identify a busy compute pipeline. The same-clock FLOP rate distinguishes high activity from useful throughput near the ceiling. Even perfect execution at these clocks would raise the three dense throughputs by at most about 2.7%, 0.8% and 6.6%, respectively, under this model. Simply rescaling nominal MFU by 1965 MHz / observed MHz would yield 103.1% for BF16 and 105.1% for FP8. The advertised PFLOP/s and the maximum selectable clock do not establish a matching per-cycle reference.

The dense kernels recorded only 0.08–0.61% math-pipe throttle while long scoreboard + wait reached 88.74–93.66%. These are warp-level issue states. For dense FP8, 78.0% of long-scoreboard PC samples landed on NANOSLEEP.SYNCS and 16.3% on BRA, while the tensor pipe remained active for 99.77% of elapsed cycles in the 32-call range. Waiting warps coexist with asynchronous MMA already in flight. Neither dominant math-pipe throttle nor a 10–15% cutoff for long scoreboard + wait is a necessary condition for compute saturation. The wait metric includes fixed-latency dependencies; it cannot isolate barrier overhead.

A power-limit verdict requires both a power-cap event and an observed clock drop. All dense power-check samples stayed at the target with zero SW Power Cap events. The sparse BF16/FP8/FP4 checks reached about 994 W, recorded SW Power Cap on 62/62, 73/73 and 58/72 samples, and dipped by one clock bin. Those observations establish a sustained power constraint. Sparse tensor activity of 80.25%, 76.97% and 70.03% leaves room for better pipeline utilization. The counters do not apportion the idle cycles among on-chip data supply, synchronization and epilogue work. All six arithmetic intensities exceed their HBM roofline crossover and DRAM SOL stays at 13.35–21.59%; HBM latency can still affect individual accesses.

The dense profiles use the highest verified 20-round MFU per precision. The sparse profiles use the highest five-round cuSPARSELt MFU with every SM clock sample on target. Each profile uses the shape and cuBLASLt candidate or cuSPARSELt configuration shown below. Nsight Compute 2025.3.1 retained the external clock and cache settings. MFU comes from the unprofiled CUDA-event runs. Hardware throughput below comes from range replay of 32 warmed GEMMs.

| Path | M×N×K | Target MHz | Algorithm ID | MFU | Range SM MHz¹ | Tensor active | SM SOL | DRAM SOL | L2 SOL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 65536×16384×16384 | 1507 | 0 | 79.07% | 1504 | 97.49% | 97.88% | 21.59% | 44.86% |
| BF16 sparse | 262144×8192×8192 | 1507 | 98 | 65.26% | 1500 | 80.25% | 88.11% | 18.15% | 76.12% |
| FP8 dense | 262144×8192×8192 | 1380 | 0 | 73.79% | 1375 | 99.77% | 99.78% | 13.35% | 58.89% |
| FP8 sparse | 8192×8192×8192 | 1380 | 67 | 57.99% | 1355 | 76.97% | 84.19% | 17.52% | 69.11% |
| FP4 dense | 131072×16384×16384 | 1342 | 4 | 67.82% | 1335 | 94.11% | 96.22% | 15.10% | 42.90% |
| FP4 sparse | 32768×16384×16384 | 1342 | 50 | 50.45% | 1329 | 70.03% | 84.23% | 16.71% | 72.71% |

¹ SM frequency is estimated from elapsed SM cycles per second inside the profiled range. It is distinct from the NVML clock readback. SOL values use sustained hardware throughput; Tensor active is the fraction of elapsed cycles in which the tensor pipe was active.

**Power and duration.** The original winning windows all reported zero SW Power Cap samples. A separate unprofiled run of the same operation used seven warm-up rounds followed by eight timed rounds, with NVML board power, SM frequency and clock-event samples approximately every 50 ms.

| Path | Original clock hits | Median power (W) | Additional run SM MHz | Additional clock hits | SW Power Cap samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 893/893 | 985.8 | 1507 | 69/69 | 0/69 |
| BF16 sparse | 39/39 | 994.1 | 1500–1507 | 36/62 | 62/62 |
| FP8 dense | 891/891 | 987.0 | 1380 | 71/71 | 0/71 |
| FP8 sparse | 45/45 | 993.8 | 1372–1380 | 59/73 | 73/73 |
| FP4 dense | 902/902 | 981.0 | 1342 | 59/59 | 0/59 |
| FP4 sparse | 45/45 | 994.3 | 1335–1342 | 68/72 | 58/72 |

**Warp stalls and sampled instructions.** The five stall columns are percentages per active warp for one profiled GEMM. The final column is from a separate PC-sampling run and gives the two most frequent opcodes among long-scoreboard samples. The percentages have different denominators.

| Path | Long scoreboard | Short scoreboard | Wait | Barrier | Math throttle | Top long-scoreboard opcodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 91.98% | 4.13% | 1.68% | 0.07% | 0.29% | NANOSLEEP.SYNCS 84.5% / BRA 15.1% |
| BF16 sparse | 87.54% | 0.58% | 4.03% | 2.70% | 0.06% | BRA 49.0% / NANOSLEEP.SYNCS 48.0% |
| FP8 dense | 88.29% | 2.99% | 3.50% | 0.90% | 0.61% | NANOSLEEP.SYNCS 78.0% / BRA 16.3% |
| FP8 sparse | 73.84% | 1.54% | 8.29% | 5.81% | 0.22% | BRA 82.4% / NANOSLEEP.SYNCS 7.7% |
| FP4 dense | 84.29% | 1.91% | 4.45% | 1.49% | 0.08% | BRA 48.3% / NANOSLEEP.SYNCS 45.2% |
| FP4 sparse | 77.34% | 1.63% | 7.87% | 0.89% | 0.27% | BRA 74.1% / NANOSLEEP.SYNCS 20.8% |

**BF16 dense.** The tensor pipe was active for 97.5% of cycles while DRAM reached 21.6% of sustained throughput. At the fixed clock, the remaining margin is primarily in the few idle tensor cycles. The board kept the target throughout the additional run.

**BF16 sparse.** L2 SOL reached 76.1% while DRAM SOL was 18.1%. On-chip data supply and coordination are plausible contributors to the 19.8% tensor-idle fraction. All prolonged-run board samples had SW Power Cap active; the SM clock dipped by one bin.

**FP8 dense.** Tensor and SM throughput reached 99.8% active cycles and 99.8% SOL. The kernel is effectively compute-limited at this clock. Long-scoreboard samples coexist with nearly continuous MMA execution across the SM.

**FP8 sparse.** Tensor active reached 77.0% and DRAM SOL 17.5%. The short GEMM warrants the 32-call range: single-launch counter replay gave only 1204 MHz versus 1355 MHz in the range. Warp waits and the power cap appear alongside the remaining tensor idle cycles. These counters do not identify a single causal stall.

**FP4 dense.** The tensor pipe ran for 94.1% of cycles with DRAM at 15.1% SOL. Tensor compute accounts for most of the runtime. The remaining 5.9% idle-cycle fraction includes pipeline gaps and is not a direct prediction of MFU gains. The board-power run held 1342 MHz.

**FP4 sparse.** Tensor active was 70.0% against 72.7% L2 SOL and 16.7% DRAM SOL. Of the six paths, this one leaves the largest fraction of tensor cycles unused. Its compressed values, metadata and block scales have to arrive before the sparse MMA can issue. The counters localize waits but do not isolate which input is responsible. The sustained power run also recorded throttling.

Many long-scoreboard samples fall on sleep or branch instructions in polling loops. Their share alone cannot establish HBM bandwidth saturation or distinguish TMA completion, MMA completion and a producer–consumer handoff. Board telemetry, metric CSVs and original profiler reports are under `fixed_shape_sweep/` (`peak_board.csv`, `peak_ncu.csv`, `peak_ncu_range.csv`, `peak_pc.csv` and three report ZIPs).

### BF16 GEMM

cuSPARSELt is 1.54–1.62× faster than the dense baseline across the four shapes. The tested CUTLASS configuration reaches 0.85× at 16384³. Even with native sparse MMA, kernel configuration and input shape affect overall throughput.

| M×N×K | cuBLASLt dense | cuSPARSELt sparse | CUTLASS C++ sparse | TileLang sparse |
| --- | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.07803 / 78.28% | **0.04905 / 62.27% / 1.59×** | 0.06190 / 49.34% / 1.26× | 0.19795 / 15.43% / 0.39× |
| 8192×8192×8192 | 0.63569 / 76.87% | **0.39356 / 62.08% / 1.62×** | 0.58158 / 42.01% / 1.09× | 1.62927 / 15.00% / 0.39× |
| 16384×16384×16384 | 4.98043 / 78.49% | **3.19089 / 61.26% / 1.56×** | 5.89359 / 33.17% / 0.85× | 13.56406 / 14.41% / 0.37× |
| 5120×4096×16384 | 0.40426 / 75.55% | **0.26270 / 58.13% / 1.54×** | 0.34265 / 44.57% / 1.18× | 1.00088 / 15.26% / 0.40× |

Dense MFU peaks at 78.49% at 16384³. cuSPARSELt reaches the highest sparse MFU, 62.27%, at 4096³.

### FP8 GEMM

cuSPARSELt achieves 1.50–1.72× speedup, with the largest gain at 5120×4096×16384. On B200 the TileLang path converts FP8 to FP16 before issuing warp-level sparse MMA.

| M×N×K | cuBLASLt dense | cuSPARSELt sparse | CUTLASS C++ sparse | TileLang sparse |
| --- | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.04025 / 75.89% | **0.02667 / 57.26% / 1.51×** | 0.03553 / 42.99% / 1.13× | 5.28659 / 0.29% / 0.008× |
| 8192×8192×8192 | 0.32642 / 74.85% | **0.21805 / 56.03% / 1.50×** | 0.26786 / 45.61% / 1.22× | 41.73960 / 0.29% / 0.008× |
| 16384×16384×16384 | 2.69925 / 72.42% | **1.61947 / 60.35% / 1.67×** | 3.32554 / 29.39% / 0.81× | 332.53613 / 0.29% / 0.008× |
| 5120×4096×16384 | 0.23311 / 65.51% | **0.13580 / 56.23% / 1.72×** | 0.16174 / 47.21% / 1.44× | 26.15435 / 0.29% / 0.009× |

Dense MFU peaks at 75.89% at 4096³. cuSPARSELt reaches the highest sparse MFU, 60.35%, at 16384³.

### FP4 GEMM

cuSPARSELt achieves 1.21–1.56× speedup. At every shape, its FP4 sparse GEMM takes less time than its FP8 sparse GEMM. FP4 has a higher theoretical peak, so the measured throughput represents a smaller fraction of peak.

| M×N×K | cuBLASLt dense | cuSPARSELt sparse | CUTLASS C++ sparse | TileLang sparse |
| --- | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.02338 / 65.32% | **0.01935 / 39.47% / 1.21×** | 0.02391 / 31.93% / 0.98× | × |
| 8192×8192×8192 | 0.19564 / 62.45% | **0.12504 / 48.85% / 1.56×** | 0.15004 / 40.71% / 1.30× | × |
| 16384×16384×16384 | 1.45490 / 67.18% | **0.95308 / 51.27% / 1.53×** | 1.64402 / 29.72% / 0.88× | × |
| 5120×4096×16384 | 0.11577 / 65.95% | **0.07912 / 48.25% / 1.46×** | 0.08681 / 43.98% / 1.33× | × |

Both FP4 utilization peaks occur at 16384³, with 67.18% for dense GEMM and 51.27% for cuSPARSELt sparse GEMM.

### Dense GEMM as batch size and sequence length increase

A linear layer with shared weights flattens `[batch, seq, K]` into `[M, K]`, where `M = batch × seq`. One cuBLASLt call processes all tokens using a K×N weight matrix B. The sweep varies token count at two fixed projection widths. Any batch and sequence length with the same product yield the same GEMM shape.

Both A and B contain nonzero dense values (±0.5 and ±1), with FP32 accumulation, BF16 output, and unit VEC16 block scales for FP4. The earlier dense-versus-sparse comparison used the same 2:4 input A for both paths. This sweep uses fully dense inputs and runs serially on one B200 (GPU 0, 1000 W power limit). Cases affected by a concurrent workload were repeated after the device became idle. The table uses the rerun results for those cases. Each shape and precision requests up to 32 cuBLASLt heuristic candidates. Each candidate is checked against a BF16-input, FP32-accumulated reference and ranked by its median time over three rounds of 10 GEMMs each. The selected configuration runs for five further rounds of 100 CUDA Graph GEMMs each. MFU uses the median per-call time across those five rounds. Bold marks the highest observed MFU per precision.

| N = K | Batch | Seq | M = batch × seq | BF16 MFU | FP8 MFU | FP4 MFU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 1 | 2048 | 2048 | 75.59% | 75.84% | 68.89% |
| 8192 | 2 | 4096 | 8192 | 76.45% | **75.92%** | 64.89% |
| 8192 | 4 | 4096 | 16384 | 77.46% | 72.14% | 66.21% |
| 8192 | 4 | 8192 | 32768 | 78.61% | 73.40% | 64.15% |
| 8192 | 8 | 8192 | 65536 | 78.55% | 73.85% | 64.83% |
| 8192 | 8 | 16384 | 131072 | 78.63% | 74.07% | 64.85% |
| 8192 | 16 | 16384 | 262144 | 78.80% | 74.06% | 66.75% |
| 16384 | 1 | 2048 | 2048 | 75.44% | 70.24% | **69.30%** |
| 16384 | 2 | 4096 | 8192 | 79.73% | 72.54% | 66.13% |
| 16384 | 4 | 4096 | 16384 | **80.20%** | 72.44% | 66.58% |
| 16384 | 4 | 8192 | 32768 | 79.57% | 72.56% | 68.24% |
| 16384 | 8 | 8192 | 65536 | 77.26% | 72.38% | 69.01% |
| 16384 | 8 | 16384 | 131072 | 76.63% | 72.03% | 68.35% |

BF16 reached 80.20% (1.804 PFLOP/s) at M×N×K = 16384×16384×16384. FP8 reached 75.92% (3.416 PFLOP/s) at M×N×K = 8192×8192×8192. FP4 reached 69.30% (6.237 PFLOP/s) at M×N×K = 2048×16384×16384. At N=K=8192, batch 16 and sequence length 16384 give 262144 tokens. At that size the measured MFUs are 78.80% for BF16, 74.06% for FP8, and 66.75% for FP4. At the same width, going from 32768 to 131072 tokens kept BF16 within 78.55%–78.63%, FP8 within 73.40%–74.07%, and FP4 within 64.15%–64.85%. Additional tokens over this range had little effect on sustained utilization.

For the wider 131072×16384×16384 BF16 case, five consecutive one-second device samples reported 100% GPU utilization with the software power cap active. Power draw was approximately 988–993 W and the SM clock was 1552–1590 MHz. GEMM MFU for this case was 76.63%. The GPU utilization counter measures the fraction of the sampling period during which a kernel was executing. MFU measures achieved FLOP/s as a fraction of theoretical peak.

All 39 shape and precision combinations passed elementwise validation. The five raw timings, throughput, and validation results are in `b200/dense_batch_seq.csv`. In the environment described under Data and reproduction, the largest token count can be reproduced with the following command.

```bash
BENCHMARK_PRECISIONS='bf16 fp8 fp4' bash b200/run.sh /tmp/dense_full.csv dense_full '262144 8192 8192'
```

### Tensor Core utilization and the power limit in dense GEMM

Each precision uses the shape and cuBLASLt heuristic index that delivered its highest MFU in the preceding sweep. On B200 GPU 0 with a 1000 W limit, **BF16 comes closest to the compute ceiling under the observed power budget, followed by FP8. FP4 also reaches the power limit but leaves more Tensor pipe cycles idle.** Aggregate HBM bandwidth is well below saturation in all three cases.

| Precision | M×N×K | Candidate index | Best sweep MFU | Tensor pipe active | SM SOL | DRAM SOL | Scheduler issue active |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 0 | 80.20% | **95.92%** | 96.29% | 27.65% | 1.63% |
| FP8 | 8192×8192×8192 | 0 | 75.92% | **93.78%** | 93.89% | 15.59% | 3.98% |
| FP4 | 2048×16384×16384 | 1 | 69.30% | **85.49%** | 87.46% | 17.91% | 6.95% |

Tensor pipe activity measures the fraction of elapsed cycles in which the pipe was active. SM and DRAM speed of light (SOL) measure throughput relative to the respective sustained peaks. A single asynchronous MMA instruction can keep the B200 Tensor Cores occupied across many cycles. This accounts for the combination of a low scheduler issue rate and high Tensor activity. An independent profile measured 96.02%, 94.58% and 85.46% Tensor pipe activity, respectively.

**Where warps wait.** The denominator of `smsp__warp_issue_stalled_*_per_warp_active.pct` is active warp cycles. Several warps can wait simultaneously while an MMA issued earlier is still executing.

| Precision | Math pipe throttle | Long scoreboard | Fixed-latency wait | CTA barrier | Memory barrier |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 0.30% | 92.52% | 1.69% | 0.07% | 0.00% |
| FP8 | 0.61% | 88.35% | 3.51% | 0.89% | 0.00% |
| FP4 | 0.15% | 83.03% | 4.78% | 1.45% | 0.00% |

Long scoreboard denotes a dependency tracked through the L1TEX path. Program-counter samples show where the warps waited. Of 250,092 BF16 and 14,482 FP8 long-scoreboard samples, **84.45% and 79.06%**, respectively, landed on `NANOSLEEP.SYNCS`. At the hot sites, the preceding `SYNCS.PHASECHK.TRANS64.TRYWAIT` tests the barrier phase and the warp waits if the test fails. Of 7,595 FP4 samples, 54.21% landed on `BRA` and 38.51% on `NANOSLEEP.SYNCS`. One hot conditional branch immediately follows a phase check. These instruction addresses identify the wait site. Separating upstream transfer latency from compute completion requires further attribution.

Math-pipe throttle covers multiple execution pipes and stayed below 1% for every precision. Requiring that it dominate, or that long scoreboard plus wait stay below 15%, would misclassify the high-utilization BF16 kernel. The `wait` category covers fixed-latency execution dependencies. Estimating the throughput cost of a dependency requires examining Tensor idle cycles alongside the sampled instructions.

**Sustained throughput and board power.** The same candidate ran continuously in a CUDA Graph for warm-up, then for ten rounds of approximately one second each. MFU uses the median per-GEMM duration across rounds. NVML sampled board-average power, SM clock and clock-event reasons roughly every 200 ms. The last column compares the change in the driver's power-cap time counter to the interval between the first and last sample. The two clocks update at different granularities.

| Precision | Time (ms) | PFLOP/s | Sustained MFU | Median board power (W) | Median SM clock and range (MHz) | SW Power Cap samples | Capped / observed (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 4.9153 | 1.790 | **79.53%** | 994.9 | 1642 (1635–1845) | 48/48 | 9.9 / 9.9 |
| FP8 | 0.3402 | 3.232 | **71.83%** | 988.1 | 1500 (1500–1500) | 58/58 | 11.5 / 11.5 |
| FP4 | 0.1909 | 5.758 | **63.98%** | 993.7 | 1440 (1432–1462) | 58/58 | 11.5 / 11.5 |

During the latter part of the BF16 observation, device memory in use rose from 4,535 MiB to 5,431 MiB, so activity from another process is possible. During the first 4.8 seconds with stable allocations, median power was already 994.8 W and the median SM clock was 1642 MHz, with power capping active in all 23 samples. Device memory use was stable throughout each FP8 and FP4 observation.

The power-cap counter advanced for nearly the entire observation window in each case. Hardware and software thermal slowdown, hardware power brake and sync boost recorded zero additional time. FP4 showed the largest difference between the short sweep and sustained load, from 69.30% to 63.98% MFU. At nearly 96% Tensor activity, BF16 has little room to improve by filling idle pipe cycles. FP4 still has roughly 14.5% idle Tensor cycles. Locating those intervals by tile or pipeline phase could reveal opportunities. That fraction alone cannot predict a speedup because kernel changes can also alter power draw and clock frequency.

The FP4 grid launches 1,024 CTAs in two-CTA clusters, with up to 74 resident clusters on this GPU. The 512 clusters span 6.92 waves. Assuming equal cluster runtimes and wave scheduling, the last wave leaves six of the 518 slots across seven waves empty, about 1.2%. A partial final wave alone is therefore unlikely to explain the 14.5% Tensor idle fraction. A timeline or a controlled tile comparison would be needed to attribute the remaining gaps.

Nsight Compute 2025.3.1 profiled one warmed-up call in `dense_profile`, preserving natural clocks and cache state. The counter pass required 15–16 replays, and a separate run collected instruction samples. Sustained MFU came from `dense_steady` without the profiler. All three outputs passed elementwise validation. The underlying data are in `dense_gemm_ncu.csv`, `dense_gemm_pc.csv`, `dense_steady_gemm.csv` and `dense_steady_nvml.csv` in this directory. The six Nsight Compute reports are in `dense_gemm_ncu_reports.zip`.

#### Dense GEMM at a common 1155 MHz SM clock

In the original container without `CAP_SYS_ADMIN`, GPU 0 denied the request to set 1350 MHz with `nvidia-smi -lgc`. The same three dense GEMMs ran at the B200 driver-selected base clock for the common-frequency comparison. PerfWorks applied `NVPW_DEVICE_CLOCK_SETTING_LOCK_TO_RATED_TDP` before warm-up and restored the default clock policy after each run. All 146 NVML samples during ten-round CUDA Graph timing recorded **1155 MHz SM and 3996 MHz memory clocks**. The power limit remained 1000 W. MFU uses the same nominal dense peaks of 2.25, 4.5 and 9 PFLOP/s for BF16, FP8 and FP4.

| Precision | M×N×K | Index | Unlocked MFU | 1155 MHz MFU | ms/call | PFLOP/s | Median W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 0 | 79.53% | **57.24%** | 6.8298 | 1.288 | 652.3 |
| FP8 | 8192×8192×8192 | 0 | 71.83% | **57.26%** | 0.4267 | 2.577 | 718.2 |
| FP4 | 2048×16384×16384 | 1 | 63.98% | **52.55%** | 0.2325 | 4.729 | 757.3 |

At a common clock, BF16 and FP8 reached similar fractions of their nominal peaks, and FP8 delivered about twice the absolute throughput of BF16. FP4 had the highest absolute throughput and the lowest MFU. Each precision uses its own winning shape from the sweep, so cross-precision differences include the effects of both shape and kernel.

**Single-kernel NCU counters.** An external process held the lock. Nsight Compute 2025.3.1 used `--clock-control none --cache-control none`. All three kernel names matched their unlocked counterparts. The first four percentages use elapsed cycles, and the last four use active warp cycles.

| Precision | Tensor active | SM SOL | DRAM SOL | Issue active | Math throttle | Long scoreboard | Wait | CTA barrier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 96.52% | 96.90% | 17.64% | 1.64% | 0.30% | 91.86% | 1.69% | 0.07% |
| FP8 | 93.54% | 93.65% | 8.60% | 3.97% | 0.61% | 87.90% | 3.52% | 0.89% |
| FP4 | 85.37% | 86.69% | 9.71% | 6.94% | 0.16% | 81.47% | 4.84% | 1.54% |

For every precision the change in Tensor activity from the unlocked profile was below one percentage point. DRAM SOL stayed below 18% and math-pipe throttle below 1%. Of the BF16 and FP8 long-scoreboard PC samples, 84.62% and 78.12% landed on `NANOSLEEP.SYNCS`. FP4 samples concentrated on `BRA` (57.03%) and `NANOSLEEP.SYNCS` (37.06%). Throughput fell at the lower clock while the distribution of hot wait instructions stayed similar.

**Clock readings and capture length.** All 337 NVML clock samples across the three single-kernel profiling runs, including warm-up, also read 1155 MHz. The per-kernel rate computed by `sm__cycles_elapsed.avg.per_second` was lower, especially for the shorter FP8 and FP4 kernels. Under the same clock policy, a separate NCU range captured 32 consecutive calls. The per-call range time includes gaps between calls. MFU uses independent CUDA event timing. The effective rate rose from 896 to 1091 MHz for FP8 and from 874 to 1076 MHz for FP4 when the window was extended. This sensitivity to capture length limits what the rate alone says about the device clock policy.

| Precision | Single SM MHz (counter) | Range SM MHz (counter) | Range ms/call | Range Tensor active | Range DRAM SOL |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1088 | 1084 | 6.9651 | 96.10% | 18.00% |
| FP8 | 896 | 1091 | 0.4330 | 95.95% | 11.75% |
| FP4 | 874 | 1076 | 0.2414 | 87.26% | 12.22% |

The table uses the default NCU Tensor Core boost policy, `stable`. Repeating the 32-call range with `--pipeline-boost-state dynamic` under the same external clock lock gave effective SM rates of 1106, 1090 and 1077 MHz, and Tensor activity of 96.03%, 95.65% and 86.60% for BF16, FP8 and FP4. Both policies gave the same ordering.

Additional device memory allocations appeared late in all three ten-round measurements. A separate five-round check showed constant device memory use within each window and measured **57.32%, 57.31% and 52.61%** MFU, within 0.09 percentage points of the ten-round results. All outputs passed elementwise validation. The instantaneous SW Power Cap bit was clear at every sample during the ten-round measurements, although the device's cumulative power-cap time advanced by 9.38, 9.83 and 10.00 seconds. This discrepancy limits the interpretation of power events. Driver lock state and sampled clock readings independently confirmed the base-clock setting.

Artifacts are under `b200/dense_base_clock/`. The `steady_gemm.csv` and `steady_nvml.csv` files contain timing without the profiler and board telemetry. The `ncu.csv`, `ncu_range.csv`, `pc.csv` and `reports.zip` files contain the hardware counters, PC samples and original reports. With a compiled benchmark, these commands reproduce FP4 sustained timing and the 32-call profile.

```bash
python b200/dense_base_clock/with_base_clock.py 0 ./benchmark 2048 16384 16384 fp4 dense_steady 1
python b200/dense_base_clock/with_base_clock.py 0 ncu --replay-mode range \
  --clock-control none --cache-control none \
  --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  ./benchmark 2048 16384 16384 fp4 dense_profile_range 1
```

#### Dense GEMM with a higher SM clock target

GPU 0 lists 1410 MHz as a supported clock. The driver denied the explicit request `nvidia-smi -i 0 -lgc 1410,1410` in the original container. PerfWorks accepted `NVPW_DEVICE_CLOCK_SETTING_LOCK_TO_TURBO_BOOST` and confirmed the Turbo lock. The SM clock read 1965 MHz under light load. Shapes, cuBLASLt candidates, the 1000 W board limit and nominal MFU denominators match the base-clock comparison.

| Precision | M×N×K | Observed SM median and range (MHz) | 1155 MHz MFU | Unlocked MFU | Turbo MFU | Turbo PFLOP/s | Median W | Tensor active | SM SOL | DRAM SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 1642 (1597–1777) | 57.24% | 79.53% | **79.70%** | 1.793 | 994.7 | 95.91% | 96.28% | 26.45% |
| FP8 | 8192×8192×8192 | 1500 (1432–1732) | 57.26% | 71.83% | **71.80%** | 3.231 | 985.5 | 93.81% | 93.92% | 15.56% |
| FP4 | 2048×16384×16384 | 1462 (1447–1725) | 52.55% | 63.98% | **64.26%** | 5.784 | 991.9 | 85.26% | 87.25% | 17.54% |

Clocks and power were sampled during ten timed rounds without a profiler. Of 159 samples, 159 showed SW Power Cap and 0 showed 1965 MHz. Memory stayed at 3996 MHz. Turbo increased sustained throughput over the 1155 MHz case, with each precision settling at a different SM frequency under the power limit. Tensor activity and DRAM SOL come from separate single-kernel NCU runs. Full counters and three original reports are in `b200/dense_turbo_clock/`.

An independent five-round check measured 79.44%, 70.69%, 64.73% MFU for BF16, FP8 and FP4, respectively. All outputs in both runs passed elementwise validation. The spreads in device memory use were 910, 1614, 1152 MiB during the ten-round runs and 0, 1274, 1149 MiB in the five-round checks.

```bash
python b200/dense_base_clock/with_base_clock.py --level turbo 0 ./benchmark 2048 16384 16384 fp4 dense_steady 1
```

#### Dense GEMM with a 1410 MHz SM clock target

B200 GPU 0 accepted `nvidia-smi -i 0 -lgc 1410,1410` in the new container with `CAP_SYS_ADMIN`. The 1000 W board power limit, cuBLASLt candidates, input shapes and nominal MFU denominators match the preceding measurements. Each precision ran ten CUDA Graph timing rounds after warm-up. The last column counts NVML samples that read 1410 MHz during timing.

| Precision | M×N×K | 1155 MHz MFU | 1410 MHz target MFU | Turbo MFU | ms/call | PFLOP/s | Median W | Observed SM MHz | 1410 MHz samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 57.24% | **73.37%** | 79.70% | 5.3286 | 1.651 | 853.1 | 1410–1410 | 49/49 |
| FP8 | 8192×8192×8192 | 57.26% | **72.65%** | 71.80% | 0.3363 | 3.269 | 993.7 | 1395–1402 | 0/51 |
| FP4 | 2048×16384×16384 | 52.55% | **64.70%** | 64.26% | 0.1888 | 5.823 | 994.0 | 1357–1372 | 0/52 |

| Precision | Tensor active | SM SOL | DRAM SOL | Math throttle | Long scoreboard | Tensor active (32 GEMMs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 96.90% | 97.28% | 18.60% | 0.29% | 92.28% | 96.76% |
| FP8 | 93.91% | 94.01% | 11.90% | 0.61% | 88.19% | 95.51% |
| FP4 | 85.70% | 87.20% | 13.06% | 0.16% | 82.18% | 86.54% |

NCU preserved the external clock policy with `--clock-control none`. The first five metrics describe one warmed-up kernel, and the final column aggregates 32 consecutive GEMMs. All three outputs passed elementwise validation. Raw clock samples, timing and six NCU reports are in `b200/dense_1410mhz/`.

Device memory use varied by 0, 0, 0 MiB during the BF16, FP8 and FP4 timing windows, respectively. The instantaneous SW Power Cap bit was active in 0/49, 51/51, 52/52 samples, respectively.

#### Dense GEMM with a 1350 MHz SM clock target

B200 GPU 0 accepted `nvidia-smi -i 0 -lgc 1350,1350` in the new container with `CAP_SYS_ADMIN`. The 1000 W board power limit, cuBLASLt candidates, input shapes and nominal MFU denominators match the preceding measurements. Each precision ran ten CUDA Graph timing rounds after warm-up. The last column counts NVML samples that read 1350 MHz during timing.

| Precision | M×N×K | 1155 MHz MFU | 1350 MHz target MFU | Turbo MFU | ms/call | PFLOP/s | Median W | Observed SM MHz | 1350 MHz samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 57.24% | **70.10%** | 79.70% | 5.5766 | 1.577 | 818.9 | 1350–1350 | 48/48 |
| FP8 | 8192×8192×8192 | 57.26% | **70.21%** | 71.80% | 0.3480 | 3.160 | 953.6 | 1350–1350 | 50/50 |
| FP4 | 2048×16384×16384 | 52.55% | **63.98%** | 64.26% | 0.1910 | 5.758 | 990.5 | 1350–1350 | 51/51 |

| Precision | Tensor active | SM SOL | DRAM SOL | Math throttle | Long scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 96.78% | 97.16% | 17.85% | 0.29% | 92.20% |
| FP8 | 93.89% | 94.00% | 11.28% | 0.61% | 88.13% |
| FP4 | 86.09% | 87.53% | 13.07% | 0.16% | 82.19% |

All 149 steady-state samples recorded 1350 MHz for the SM and 3996 MHz for memory. At the 1410 MHz target, FP8 and FP4 both showed software power capping throughout their timing windows. Of the two higher targets tested here, 1350 MHz provided a common observed SM frequency for comparing the three kernels. NCU preserved the external clock policy with `--clock-control none`. The counters describe a single warmed-up GEMM. All three outputs passed elementwise validation. Raw clock samples, timing and three NCU reports are in `b200/dense_1350mhz/`.

Device memory use varied by 0, 0, 0 MiB during the BF16, FP8 and FP4 timing windows, respectively. The instantaneous SW Power Cap bit was active in 0/48, 0/50, 0/51 samples, respectively.

#### Retuning cuBLASLt at 1350 MHz

The shapes, 256 MiB workspace, FP32 accumulation and BF16 output match the preceding comparison. Each precision received eight cuBLASLt heuristic candidates. The two fastest candidates per precision were screened with eleven thread-block cluster shapes each. For FP4, both candidates were also screened with the three tile IDs they each advertised. Of 96 candidate/configuration combinations, 86 passed availability checks and elementwise validation and ten cluster configurations failed the availability check. Different settings can select the same kernel. Each valid setting ran five short CUDA Graph timing rounds.

Baseline A and alternative B then ran in one process with the same input and output buffers. The comparison considered the fastest alternative index as well as any modified configuration of the baseline index that beat its original setting in screening. After warm-up, four blocks ran in A–B–B–A order with five rounds of about one second per block. Each MFU uses the median per-GEMM duration across ten rounds for that configuration. The final column reports the alternative minus baseline difference in percentage points.

| Precision | Baseline index | Alternative | Baseline ms | Alternative ms | Baseline MFU | Alternative MFU | Difference (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 0 | 2 (cluster 3) | 5.57624 | 5.57562 | 70.108% | 70.116% | +0.008 |
| FP8 | 0 | 3 | 0.34786 | 0.35633 | 70.239% | 68.569% | -1.670 |
| FP4 | 1 | 0 | 0.19092 | 0.19093 | 63.989% | 63.985% | -0.004 |

All 399 confirmation clock samples read 1350 MHz, with constant device memory use within each run. The BF16 alternative saved about 0.6 microseconds. The original FP8 candidate was faster, while the FP4 candidates traded the lead between timing blocks. The results support retaining the original configurations for these shapes. The original FP4 kernel had 86.09% Tensor activity, making its idle intervals worth investigating. This percentage alone cannot predict an MFU gain.

The files `dense_1350mhz/retune_screen.csv`, `retune_pairs.csv` and `retune_clocks.csv` contain candidate timings, individual confirmation rounds and clock samples.

#### Best sustained fixed clock for each dense precision

Setting the SM clock before starting the dense cuBLASLt process gave the highest validated MFU in this sweep: **78.66% at 1507 MHz for BF16, 71.60% at 1380 MHz for FP8, and 63.74% at 1342 MHz for FP4**. The differences from the earlier common 1350 MHz run were +8.56, +1.39, and −0.24 percentage points, respectively.

On B200 GPU 0 with a 1000 W limit, each precision used its original input shape, data layout, and cuBLASLt candidate (0, 0, 1). The runner applied equal minimum and maximum SM clocks through NVML. Memory ran at 3996 MHz. For each precision, an ascending sweep covered all 83 supported SM settings from 1350 through 1965 MHz. Each short screen used five CUDA Graph timing rounds after warm-up.

The three fastest short-screen configurations with every SM sample on target and stable device memory allocations advanced to long runs. Two bins immediately above the leading short-screen clock were also checked. If no finalist passed twice, lower-ranked short-screen candidates were tried until one did. Untested intermediate bins between the highest qualifying setting and the nearest higher long-run target were also checked. Each long run included eight warm-up rounds and ten timed rounds of approximately one second. Eligibility required zero mismatches, unchanged device memory use within each timing window, and every NVML sample on target in both long runs (sample interval about 50 ms). MFU uses 2MNK divided by the median single-GEMM duration across the 20 rounds and the nominal dense peak of 2.25, 4.5 or 9 PFLOP/s. The table ranks eligible frequencies by this sustained MFU.

| Precision | M×N×K | SM MHz | ms/call | PFLOP/s | Sustained MFU | Run 1 / run 2 MFU | On-target samples | Median W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 1612 | 5.03417 | 1.747 | **77.66%** | 77.68% / 77.64% | 326/326 | 991.6 |
| FP8 | 8192×8192×8192 | 1455 | 0.34671 | 3.171 | **70.47%** | 70.48% / 70.47% | 366/366 | 981.4 |
| FP4 | 2048×16384×16384 | 1432 | 0.19353 | 5.681 | **63.13%** | 63.12% / 63.13% | 376/376 | 992.4 |

The nearest higher long-run setting that failed qualification for each precision is shown below where available.

| Precision | Requested MHz | Observed MHz | On-target samples | SW Power Cap samples |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1620 | 1612–1620 | 29/161 | 159/161 |
| FP8 | 1470 | 1462–1470 | 132/182 | 93/182 |
| FP4 | 1440 | 1425–1432 | 0/188 | 188/188 |

These are the best reproducible settings observed for this card, workload and timing window. The raw screening and validation runs, including throttled runs, are in `dense_clock_sweep/trials.csv`. Per-sample board telemetry and in-process sweep winners are in `telemetry.csv` and `sweep_winners.csv` in that directory.

**Applying the clock before launching the benchmark.**

Each run below starts a new `dense_steady` process after setting `nvidia-smi -lgc F,F`. Starting from the long-run in-process winner, the test brackets the local clock-holding boundary, refines it to adjacent supported bins, and verifies the best candidates in two separate ten-round runs. These tests also require every clock sample to match and stable device memory use. The last three columns and the per-call duration describe the prelaunch result.

| Precision | M×N×K | In-process MHz / MFU | Prelaunch MHz / MFU | Prelaunch ms | PFLOP/s | Run 1 / run 2 MFU | On-target samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16384×16384×16384 | 1612 / 77.66% | 1507 / 78.66% | 4.96979 | 1.770 | 78.66% / 78.66% | 398/398 |
| FP8 | 8192×8192×8192 | 1455 / 70.47% | 1380 / 71.60% | 0.34127 | 3.222 | 71.59% / 71.60% | 399/399 |
| FP4 | 2048×16384×16384 | 1432 / 63.13% | 1342 / 63.74% | 0.19168 | 5.736 | 63.73% / 63.74% | 400/400 |

| Precision | Higher prelaunch target MHz | Observed MHz | On-target samples |
| --- | ---: | ---: | ---: |
| BF16 | 1515 | 1507–1515 | 85/200 |
| FP8 | 1387 | 1372–1387 | 29/200 |
| FP4 | 1350 | 1342–1350 | 137/201 |

FP4 previously reached 63.98% at 1350 MHz, with all 51 clock samples on target at approximately 200 ms intervals. With approximately 50 ms sampling here, 64 of 201 samples in one run and 67 of 201 in a second run registered 1342 MHz. With the target set to 1342 MHz, all 400 samples across the two runs matched.

![B200 dense GEMM clock sweep](dense_clock_sweep/clock_sweep.png)

Across the two procedures, `dense_clock_sweep/winners.csv` gives the highest qualified MFU observed per precision and its clock-setting procedure. The separate winner tables are `sweep_winners.csv` and `prelaunch_winners.csv`. The comparison covers this GPU, the stated shapes, the tested clocks and the measured windows.

### Sparse GEMM at matching batch sizes and sequence lengths

cuSPARSELt 0.10.0 runs structured sparse GEMM for the preceding 13 shapes on the same B200. Each comparison matches the logical dimensions, values of B, input precision, FP32 accumulation, and BF16 output. A carries a 2:4 mask. BF16 and FP8 retain two scalars in every group of four, and FP4 retains two of every four adjacent pairs with unit VEC32 block scales. Speedup is the preceding fully dense cuBLASLt median divided by the sparse median at the same shape and precision.

For each case, the default plan and the plan found by cuSPARSELt search are compared over three rounds. The faster plan by median time then runs for five rounds of 100 GEMMs in a CUDA Graph. Each cell shows **time (ms) / sparse MFU / speedup over dense**. Timing covers multiplication with A already compressed. MFU uses the dense-equivalent operation count `2MNK` and sparse peaks of 4.5, 9, and 18 PFLOP/s for BF16, FP8, and FP4, respectively. Bold marks each precision’s highest measured sparse MFU.

| N = K | Batch | Seq | M | BF16 | FP8 | FP4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 1 | 2048 | 2048 | 0.10402 / 58.73% / 1.55× | 0.05191 / 58.84% / 1.55× | 0.03252 / 46.96% / 1.36× |
| 8192 | 2 | 4096 | 8192 | 0.41317 / 59.14% / 1.55× | 0.21221 / 57.57% / 1.52× | 0.12969 / 47.10% / 1.45× |
| 8192 | 4 | 4096 | 16384 | 0.79327 / 61.60% / 1.59× | 0.41856 / 58.38% / 1.62× | 0.27620 / 44.23% / 1.34× |
| 8192 | 4 | 8192 | 32768 | 1.56857 / 62.31% / 1.59× | 0.82089 / **59.53%** / 1.62× | 0.53556 / 45.62% / 1.42× |
| 8192 | 8 | 8192 | 65536 | 3.12385 / 62.57% / 1.59× | 1.65881 / 58.92% / 1.60× | 1.05013 / 46.53% / 1.44× |
| 8192 | 8 | 16384 | 131072 | 6.47234 / 60.40% / 1.54× | 3.37732 / 57.88% / 1.56× | 2.13054 / 45.87% / 1.41× |
| 8192 | 16 | 16384 | 262144 | 12.87575 / 60.72% / 1.54× | 7.06313 / 55.35% / 1.49× | 4.33821 / 45.06% / 1.35× |
| 16384 | 1 | 2048 | 2048 | 0.39420 / 61.98% / 1.64× | 0.20976 / 58.24% / 1.66× | 0.13099 / 46.63% / 1.35× |
| 16384 | 2 | 4096 | 8192 | 1.58133 / 61.81% / 1.55× | 0.82396 / 59.31% / 1.64× | 0.50714 / 48.18% / 1.46× |
| 16384 | 4 | 4096 | 16384 | 3.19932 / 61.10% / 1.52× | 1.66304 / 58.77% / 1.62× | 0.95519 / **51.16%** / 1.54× |
| 16384 | 4 | 8192 | 32768 | 6.60455 / 59.19% / 1.49× | 3.29248 / 59.37% / 1.64× | 1.91254 / 51.10% / 1.50× |
| 16384 | 8 | 8192 | 65536 | 13.17498 / 59.35% / 1.54× | 6.96731 / 56.11% / 1.55× | 4.04947 / 48.27% / 1.40× |
| 16384 | 8 | 16384 | 131072 | 24.84883 / **62.93%** / 1.64× | 13.93880 / 56.09% / 1.56× | 8.13310 / 48.07% / 1.41× |

Across the 13 shapes, speedups span 1.49–1.64× for BF16, 1.49–1.66× for FP8, and 1.34–1.54× for FP4. All measurements used GPU 0. Cases affected by a concurrent workload were rerun once the device was idle. All 39 outputs matched the reference GEMM elementwise with the same sparsified A. Raw timings, matched dense baselines, and speedups are in `b200/sparse_batch_seq.csv`. To reproduce the case with the most tokens, run the following command.

```bash
BENCHMARK_PRECISIONS='bf16 fp8 fp4' bash b200/run.sh /tmp/sparse.csv sparse '262144 8192 8192'
```

