# MXFP4 W4A16 optimization experiments

Experiment archive for profiler-guided changes to lesson 14. The fused B-staging kernel was promoted into the lesson after it passed the correctness checks and repeated shape comparisons. The lesson contains the runnable public implementation and its retuned defaults; this directory preserves the copied research harness, profiler traces, and original experiment measurements.

The [paired-K staging archive](paired-k-b-staging/README.md) preserves former lesson 05, its exercise, and its prepared-weight implementation. With both kernels independently tuned and the repack included, checkpoint-native lesson 03 won all nine tested shapes. [Checkpoint-to-output timings](README.md#independently-tuned-checkpoint-native-and-cooperative-fused-kernels) · [Prepared-weight timings](results/paired-k-b-staging-gfx1151.json)

`profile_pipeline.py` uses `rocprofv3` ROCTx-selected regions to separate the MXFP4 unpack kernel from the lesson-12 BF16 WMMA kernel. Counter passes are diagnostic and instrumented; use CUDA-graph timing for throughput comparisons.

## Lesson 04 LDS bank conflicts

The LDS profile covers both Quark projections across all 11 activation-row counts in the tile sweep. The unpadded B loads into WMMA fragments explain most of the fused kernels' conflict cycles. [Shape tables and operand analysis](results/lesson04-lds-gfx1151.md) · [Raw counters and probe source](results/lesson04-lds-gfx1151.json)

The padded B layout and K32 staging lane exchange registered zero LDS bank-conflict cycles in all 360 padded dispatches. Fused timings compare lesson 04 with the matched padded settings and with settings selected again after padding. [Profiles and timing tables](results/padded-lds-gfx1151.md) · [Raw samples](results/padded-lds-gfx1151.json)

Lesson 05 puts the K32 row swizzle in the LDS layout, where the staging and WMMA copies share the same logical coordinates. A fresh profile and matched timing comparison use the previous padded kernel as the control. [Default layout results](results/default-lds-gfx1151.md) · [Raw samples](results/default-lds-gfx1151.json)

The three-mode lesson 05 tuner compares the checkpoint-to-output graph with AITER PR #8835 on the same weights. The comparison also times the PR with reusable prepared weights. [Full operator timings and winning schedules](results/lesson05-vs-aiter-full-graph-gfx1151.md)

## Repacked MXFP4 inference

Lesson 06 selects the tile and LDS mode using prepared weights. The three-way inference benchmark runs the selected lesson 05 and 06 schedules alongside AITER PR #8835 on the same GPU and measures load-time repacks separately. [Lesson 06 tuning](results/lesson06-tuned-gfx1151.md) · [Three-way forward timings](results/tuned-inference-gfx1151.md)

Lesson 07 compares one and two LDS slots with the same prepared weights and launch settings. It also retunes the K stage and checks the full checkpoint-to-output cost. [Buffer count timings](results/lds-buffers-gfx1151.md)

The K16-major B experiment reorders each wave group's LDS tile while keeping its allocation size and lesson 07's single-slot launch settings. [Layout timings and LDS counters](results/k16-major-b-lds-gfx1151.md)

The split-nibble experiment compares the RDNA 4 nibble order and a direct scaled BF16 byte lookup at the same lesson 07 launch settings. [Decoder timings and instruction counts](results/split-nibble-lut-gfx1151.md)

The B placement experiment compares direct WMMA fragments with LDS staging across lessons 03–07. [Matched lessons and timing samples](results/right-in-registers-gfx1151.md)

## Archived interleaved decode

The [interleave-dequant archive](interleave-dequant/README.md) contains the former lesson 05 walkthrough, practice, solution, and diagram.

The Quark down and gate/up sweep tunes publication-time decode and fenced interleaving independently at M=16 through M=512. It verifies the selected configurations on four fresh seeds and profiles both matched and tuned schedules with ROCprofiler. [Full timing and profiler tables](results/interleaved-retune-gfx1151.md) · [Trial and dispatch samples](results/interleaved-retune-gfx1151.json)

The M=512, 1024, 2048, and 4096 follow-up measures the same projections with fixed and independently tuned launch settings. It also toggles the fence at the same decode placement and compares against a two-launch path that decodes the weights once per matmul. [Higher-M results and profiles](results/interleaved-high-m-gfx1151.md) · [Raw samples](results/interleaved-high-m-gfx1151.json)

## AMD Quark Qwen3.8-27B MXFP4 against vLLM on gfx1151

This is a linear-layer microbenchmark of [AMD's Quark checkpoint](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4). The [tensor fetcher](fetch_qwen38_quark_linears.py) reads the safetensors header and downloads the byte ranges for six representative TP=1 projections. It assembles vLLM's fused projections in checkpoint shard order. The harness uses the resulting checkpoint weights and E8M0 scales with seeded synthetic activations. [Checkpoint configuration](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4/blob/93245f7c00f1a8964b66a97c6e02e2fd09080be4/config.json)

| vLLM text projection | N | K | Occurrences |
| --- | ---: | ---: | ---: |
| MLP gate/up | 34,816 | 5,120 | 64 |
| MLP down | 5,120 | 17,408 | 64 |
| Gated DeltaNet QKVZ | 16,384 | 5,120 | 48 |
| Gated DeltaNet B/A | 96 | 5,120 | 48 |
| Full attention QKV with output gate | 14,336 | 5,120 | 16 |
| Attention output, shared shape across both attention types | 5,120 | 6,144 | 64 |

On Radeon 8060S, the fork selects `QuarkLinearMethod` → `QuarkOCP_MX` → `EmulationMxfp4LinearKernel`. The checkpoint requests dynamic MXFP4 activations. vLLM quantizes and dequantizes the activation, expands the packed weights to BF16, and calls a BF16 linear. The timed FlyDSL path calls the same activation QDQ operation, then consumes the packed weights with its fused W4A16 kernel. The RDNA hybrid GPTQ/AWQ fast path accepts integer INT4 weights. [Quark scheme](https://github.com/big-yellow-duck/vllm/blob/5b5b371e3217550c79da02b8dd8bd3f1e3859324/vllm/model_executor/layers/quantization/quark/schemes/quark_ocp_mx.py#L240) · [Emulation](https://github.com/big-yellow-duck/vllm/blob/5b5b371e3217550c79da02b8dd8bd3f1e3859324/vllm/model_executor/kernels/linear/mxfp4/emulation.py) · [Hybrid INT4 kernel](https://github.com/big-yellow-duck/vllm/blob/5b5b371e3217550c79da02b8dd8bd3f1e3859324/vllm/model_executor/kernels/linear/mixed_precision/rdna_hybrid_w4a16.py#L836)

The [harness](benchmark_qwen38_vllm.py) runs both paths in one process using vLLM fork `5b5b371e3217550c79da02b8dd8bd3f1e3859324`, FlyDSL 0.4.1, and the PyTorch and Quark runtime from `vllm/vllm-openai-rocm:v0.32.0`. It replays the schedules tuned on matching dimensions and tunes the additional B/A projection with checkpoint weights. GPU events measure shuffled graph replays. Output checks use a dense FP32 reference and repeat after flipping the packed weights' signs.

### Matched linear timings

FlyDSL won all 30 cases on each of the three verification seeds. Each layer-weighted total sums the six measured projection medians multiplied by their occurrence counts above. The totals describe linear calls measured in isolation.

| Activation rows | Tuned FlyDSL (ms) | vLLM selected (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 61.73 | 555.07 | 8.99× |
| 8 | 72.31 | 559.30 | 7.74× |
| 32 | 89.12 | 594.74 | 6.67× |
| 128 | 209.75 | 784.37 | 3.74× |
| 512 | 789.37 | 1279.05 | 1.62× |

Each cell below gives tuned FlyDSL / selected vLLM GPU-event microseconds for one linear call.

| Projection | 1 row | 8 rows | 32 rows | 128 rows | 512 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP gate/up | 430.5 / 3762.2 | 546.1 / 3777.3 | 612.2 / 3870.0 | 1382.8 / 5042.7 | 5192.7 / 7753.9 |
| MLP down | 219.7 / 1977.6 | 241.8 / 1996.7 | 328.8 / 2285.1 | 811.6 / 2792.2 | 3218.7 / 5219.2 |
| GDN QKVZ | 237.3 / 1937.4 | 269.6 / 1947.6 | 315.7 / 2006.7 | 768.0 / 2677.6 | 2631.4 / 3981.5 |
| GDN B/A | 13.2 / 104.4 | 16.7 / 106.5 | 26.0 / 110.4 | 70.7 / 154.7 | 210.2 / 271.2 |
| Attention QKV | 194.3 / 1634.6 | 190.5 / 1644.0 | 258.0 / 1706.1 | 615.0 / 2371.3 | 2364.6 / 3624.9 |
| Attention output | 77.9 / 993.1 | 79.6 / 1013.6 | 130.6 / 1123.4 | 300.2 / 1703.8 | 1200.2 / 2916.3 |

[Raw timings, configurations, and held-out samples](results/qwen38-27b-quark-vllm-gfx1151.json)

To reproduce, run the fetcher from the repository root. Run the benchmark in the ROCm environment with the fork and FlyDSL 0.4.1 on the Python import path.

```bash
experiment=experiments/mxfp4-w4a16-optimization
python "$experiment/fetch_qwen38_quark_linears.py" /tmp/qwen38-quark-weights
BENCHMARK_VLLM_REVISION=5b5b371e3217550c79da02b8dd8bd3f1e3859324 \
  python "$experiment/benchmark_qwen38_vllm.py" --weights /tmp/qwen38-quark-weights \
  --search staged > /tmp/qwen38-quark-paired.json
```

Pass `--configs-from` with a completed report to replay its selected schedules. For a long run, pass `--checkpoint` with a separate file to save and resume completed shapes.

## Findings

The baseline trace for `(M,N,K)=(16,1024,8192)` attributed a median **309 μs** to register unpack and **165 μs** to BF16 WMMA. These are instrumented dispatch durations, so compare them only as a profile; the independent CUDA-graph measurements are in the JSON result files.

The direct E2M1-to-BF16 bit mapping was bitwise correct but did not improve the full path. The useful change was to decode each packed B tile into LDS as the matmul consumes it, removing the global dense-BF16 write and reread. A small fused-kernel sweep selected K unroll 4 for the first two shapes and K unroll 2 for the wide-N shape.

| Shape (M,N,K) | Unpack + BF16 WMMA | Fused path | Torch dense BF16 | Fused vs prior path |
|---|---:|---:|---:|---:|
| (16, 1024, 8192) | 0.406 ms | 0.240 ms | 0.256 ms | 1.69× |
| (32, 1024, 8192) | 0.426 ms | 0.264 ms | 0.262 ms | 1.61× |
| (16, 4096, 8192) | 1.550 ms | 0.758 ms | 1.092 ms | 2.04× |

These are medians over seven batches of 20 CUDA-graph replays, with eight GEMMs per graph. Every fused output matched the quantized BF16 reference within the lesson tolerance. The fused path is about 31% faster than Torch for the wide-N case, about 1% slower for `(32,1024,8192)`, and about 6% faster for `(16,1024,8192)`.

The counter passes support the same diagnosis. For `(16,1024,8192)`, the separate unpack and GEMM passes issued about **168k** combined 128-byte external read requests; the fused pass issued about **40k**. The initial fused configuration used 216 VGPRs per thread; K unroll 4 reduced that to 168 and lowered the raw LDS wait counter. Counter values and profile durations are instrumented and should not be interpreted as elapsed-time equivalents.

## Checkpoint-to-output timing and fused paired-K repacking

On the layer-zero Quark down projection at **M=32, N=5120, K=17408**, rebuilding the prepared weights on every invocation reversed the earlier lesson 05 matmul gain. A first run on the Radeon 8060S measured preparation alone at 5.540 ms for lesson 04 and 6.428 ms for lesson 05. With prepared weights already resident, their steady-state GEMMs took 0.328 and 0.307 ms. The directly measured graphs including preparation took **5.831 and 6.761 ms**. Both channel packing widths divide N evenly on this shape. The extra work in lesson 05 includes materializing its paired byte order. [Preparation-cost samples](results/preparation-cost-down-m32.json)

A second run timed all five paths together, starting from the same GPU-resident BF16 activations, packed checkpoint bytes and E8M0 scales and ending at the BF16 output. Each lesson 04 and 05 baseline calls its preparation function inside every graph replay. Both fused variants use lesson 05’s previously selected 64-channel schedule, including split-K 4 and the midpoint boundary. Lesson 03 uses its public default for this shape. [Configs, sources and raw timing samples](results/fused-repack-down-m32.json)

| Path from checkpoint weights to output | Median ms |
|---|---:|
| Lesson 03, direct checkpoint loads and decode | **1.610** |
| Lesson 04, separate channel repack and matmul | 5.923 |
| Lesson 05, separate paired-K repack and matmul | 7.022 |
| Lesson 05, each lane repacks its own words in registers | 4.773 |
| Lesson 05, four lanes share checkpoint loads and repack in registers | **3.616** |

In the first fused variant each lane loads a dword from each of eight channel rows, selects its two K nibbles from each dword and assembles two channel-packed words for the existing LUT decoder. In the cooperative variant each lane reads two channel rows. Four neighboring lanes exchange bytes to transpose their register values into the same eight-channel words and assemble the matching scales. Both feed the existing lesson 05 LDS and WMMA path directly. [Per-lane kernel patch](fuse_checkpoint_repack.patch) · [Cooperative kernel patch applied on top](cooperate_checkpoint_repack.patch)

The cooperative path cut paired latency by **48.6%** against the lesson 05 full graph and took **2.25×** the time of checkpoint-native lesson 03. Both comparisons had the same direction on all seven seeds. This tests fusion at a fixed paired-K schedule on one shape. The earlier prepared-GEMM sweep below measures the compute stage only.

Each seed used seven shuffled rounds of three graph replays with one GEMM per replay. The benchmark checks an independently decoded reference, flips the original checkpoint sign nibbles to verify that replay reads the raw input, and checks the output sentinel. Both fused paths also passed a (17, 69, 96) case with a partial channel tile and an empty split-K partition. [Benchmark harness](benchmark_fused_repack.py)

```bash
pixi run python experiments/mxfp4-w4a16-optimization/benchmark_fused_repack.py \
  --weights /tmp/qwen38-quark-weights --output /tmp/fused-repack-down-m32.json
```

### Cooperative fused lesson 05 versus lesson 04 across projections

Both graphs start with the original Quark weight and scale bytes on the Radeon 8060S and produce BF16 output. Every lesson 04 replay includes its channel repack. The cooperative lesson 05 path uses the previously tuned 64-channel schedule for each shape, including down M=128. The sweep reused these schedules without retuning after fusion. Down uses (N, K) = (5120, 17408) and gate/up uses (34816, 5120).

| Projection | M | Lesson 04 full graph (ms) | Lesson 05 fused (ms) | Paired latency change |
|---|---:|---:|---:|---:|
| Down | 1 | 6.443 | 3.022 | −53.0% |
| Down | 8 | 7.033 | 0.914 | −87.2% |
| Down | 16 | 6.806 | 3.214 | −52.3% |
| Down | 32 | 6.921 | 3.815 | −44.6% |
| Down | 64 | 6.025 | 2.810 | −53.3% |
| Down | 128 | 6.426 | 1.208 | −81.1% |
| Down | 512 | 8.050 | 10.370 | +27.4% |
| Gate/up | 16 | 18.399 | 1.999 | −89.1% |
| Gate/up | 64 | 18.668 | 9.627 | −48.6% |

All seven fresh seeds agreed on the faster graph at every shape. For down M=512 the fused penalty ranged from 18.1% to 34.5% across seeds. Times are medians of seed medians. Percentages pair the two variants within each shuffled timing round. Reproduce with the command above, adding `--sweep` and choosing a separate output file. [Full configs, sample orders and timings](results/fused-repack-gate-down-gfx1151.json)

### Checkpoint-native lesson 03 versus fused paired-K lesson 05

Both paths read the original Quark checkpoint weights and scales and produce BF16 output. The cooperative fused variant assembles words in registers inside matmul. Lesson 03 uses its public default per shape and the fused variant uses the existing 64-channel schedules. Down uses (N, K) = (5120, 17408) and gate/up uses (34816, 5120). The GPU is a Radeon 8060S (gfx1151).

| Projection | M | Lesson 03 (ms) | Fused lesson 05 (ms) | Paired latency change |
|---|---:|---:|---:|---:|
| Down | 1 | 0.845 | 2.983 | +253.6% |
| Down | 8 | 0.857 | 0.909 | +6.1% |
| Down | 16 | 0.857 | 2.998 | +251.0% |
| Down | 32 | 1.424 | 3.562 | +147.5% |
| Down | 64 | 2.783 | 2.678 | -5.0% |
| Down | 128 | 5.701 | 1.194 | -79.1% |
| Down | 512 | 22.930 | 9.753 | -57.8% |
| Gate/up | 16 | 1.599 | 2.351 | +49.1% |
| Gate/up | 64 | 5.449 | 9.546 | +75.0% |

Lesson 03 won six of nine shapes. The fused paired-K variant won down M=64, 128 and 512. All seven seeds agreed on the winner for each shape. Times are medians of seed medians, and percentages compare the two graphs within each shuffled round. The earlier channel-packed kernel is kept as an experiment baseline for reproducing its historical measurements. [GPU samples and configs](results/checkpoint-native-vs-fused-paired-k-gfx1151.json) · [Archived baseline](channel_packed_baseline.py)

```bash
pixi run python experiments/mxfp4-w4a16-optimization/benchmark_fused_repack.py \
  --sweep 03_native --weights /tmp/qwen38-quark-weights --output /tmp/mxfp4-03-vs-05.json
```

### Independently tuned checkpoint-native and cooperative fused kernels

Both kernels start with the same GPU-resident Quark weights, E8M0 scales and BF16 activations and end at BF16 output on the Radeon 8060S. Lesson 03 uses its checkpoint-native decode. The fused lesson 05 experiment uses the cooperative 64-channel register repack with its midpoint boundary enabled. Kernel source hashes match the previous nine-shape comparison.

Each kernel ran the strategy pass and cache-refinement pass from AITER PR 8835 at `fefed2a`, restricted by its own validator. Each history selected its own cache finalists. Every candidate that compiled was checked against independently decoded weights, a replay with flipped signs in the original checkpoint, and an output sentinel. The eight fastest screen results and the previously used schedule competed over three selection seeds. Seven fresh activation seeds compared the selected winners in seven shuffled rounds of six single-GEMM replays. GPU timing excludes compilation, graph capture and host transfers. CPU compilation finished before GPU timing for each phase.

| Projection | M | Lesson 03 (ms) | Fused lesson 05 (ms) | Paired change for 05 | Seeds won by 05 |
|---|---:|---:|---:|---:|---:|
| Down | 1 | 0.428 | 0.579 | +35.9% | 0/7 |
| Down | 8 | 0.458 | 0.594 | +29.3% | 0/7 |
| Down | 16 | 0.453 | 0.609 | +34.6% | 0/7 |
| Down | 32 | 0.499 | 0.653 | +30.3% | 0/7 |
| Down | 64 | 0.547 | 0.718 | +30.6% | 0/7 |
| Down | 128 | 0.895 | 0.992 | +12.3% | 0/7 |
| Down | 512 | 3.396 | 4.307 | +27.9% | 0/7 |
| Gate/up | 16 | 1.030 | 1.431 | +38.6% | 0/7 |
| Gate/up | 64 | 1.121 | 1.523 | +36.0% | 0/7 |

Lesson 03 won all nine shapes and all 63 held-out seed comparisons. Tuning both kernels reversed the previous down M=64, 128 and 512 results. All 9,150 screened kernel, shape and config combinations passed correctness checks. All 18 selected schedules came from the PR search. Negative paired changes indicate lower latency for lesson 05. The PR limits both the strategy grid and the number of cache finalists, so these are the best schedules found in this run. [Winning configs and held-out samples](results/tuned-checkpoint-03-vs-05-gfx1151.json) · [Every screened config](results/tuned-checkpoint-03-vs-05-gfx1151.trials.tar.gz) · [Tuning harness](tune_checkpoint_kernels.py)

```bash
pixi run python experiments/mxfp4-w4a16-optimization/tune_checkpoint_kernels.py \
  --aiter /path/to/aiter --weights /path/to/weights --work /var/tmp/mx-checkpoint-pruned \
  --output /tmp/tuned-checkpoint-03-vs-05.json
```

## Tune the paired-K WMMA scheduling boundary

Lesson 05 can place a compiler scheduling boundary between the two K=16 halves of its WMMA stage. The tuner searches tile and wave geometry for both boundary settings, then tries split-K, K unroll, A staging, LDS padding, traversal and B cache policy around the best candidates from each side. It measures both settings on the same candidate schedules. Three fresh activation seeds select the finalists. Five further seeds compare the two winners, the public default, and each winner with its boundary toggled.

For one shape, use the checkpoint byte dumps and the AITER PR 8835 checkout containing the gfx1151 config files. Use the default 64-channel preparation or pass `--pack-channels 128` to test the other offline format.

```bash
pixi run python experiments/mxfp4-w4a16-optimization/tune_paired_k_boundary.py \
    --weights /tmp/qwen38-quark-weights --aiter /path/to/aiter \
    --projection mlp_down --m 64 --output /tmp/paired-k-down-m64.json
```

At M=64 with 64-channel packing, the tuned boundary-on kernels reduced paired latency by 5.2% on the down projection and 8.1% on gate/up. At M=128 on the down projection with the same packing, the tuned boundary-off kernel won. The retained rows give both winning configs and the change from toggling only the boundary on each winner. [Timings and selected configs](results/paired-k-boundary-tuning-gfx1151.json) · [All screening, selection and verification samples](results/paired-k-boundary-tuning-gfx1151-samples.json.gz)

## Lessons 04 and 05 under the PR-pruned tuner

The December 2 run used the strategy and cache-refinement phases from AITER PR 8835 at `fefed2a` on a Radeon 8060S (gfx1151), with FlyDSL 0.4.1 and Quark checkpoint weights. Lesson 04 used its legal PR configs. Lesson 05 used the legal intersection with its prepared layout, with the midpoint boundary enabled and LDS padding zero in the PR search. The 128-channel rows use a separate offline weight packing. Each lesson used its own measured history to select the PR's cache finalists. The sweep screened 10,265 distinct shape, layout and schedule combinations, of which 10,265 passed the correctness checks.

Both latency columns include previously measured incumbents in the shortlist. The last column compares winners restricted to the PR search. Negative changes indicate lower latency for lesson 05. Each percentage is a median of five per-seed paired changes. Each time is a median of seed medians in microseconds per GEMM, excluding JIT and offline packing. [PR tuner source](https://github.com/big-yellow-duck/aiter/blob/fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33/op_tests/tuners/tune_mxfp4_w4a16.py) · [Winning configs and paired timings](results/pruned-lessons-fefed2a.json) · [All trials and held-out samples](results/pruned-lessons-fefed2a-raw.tar.gz)

| Projection | M | Pack channels | Lesson 04 µs | Lesson 05 on µs | Best-known change | PR-only change |
|---|---:|---:|---:|---:|---:|---:|
| mlp_down | 1 | 64 | 248.2 | 237.5 | -5.8% | -5.8% |
| mlp_down | 8 | 64 | 249.4 | 228.4 | -5.7% | -5.7% |
| mlp_down | 16 | 64 | 246.5 | 238.0 | -3.6% | -3.6% |
| mlp_down | 32 | 64 | 318.5 | 299.8 | -6.5% | -6.5% |
| mlp_down | 64 | 64 | 461.0 | 456.5 | -1.0% | -1.0% |
| mlp_down | 128 | 64 | 745.9 | 773.1 | +4.0% | +4.0% |
| mlp_down | 128 | 128 | 745.9 | 772.6 | +3.4% | +3.4% |
| mlp_down | 512 | 64 | 2951.7 | 2904.7 | -1.6% | -1.6% |
| mlp_down | 512 | 128 | 2951.7 | 2916.1 | -1.2% | -1.2% |
| mlp_gate_up | 16 | 64 | 460.9 | 432.9 | -5.9% | -5.9% |
| mlp_gate_up | 64 | 64 | 884.3 | 864.6 | -2.5% | -2.5% |

To repeat one shape, use the pinned AITER checkout, the Quark byte dumps, and a work directory for the CPU build cache and resumable per-configuration timings.

```bash
pixi run python experiments/mxfp4-w4a16-optimization/tune_pruned_lessons.py \
    --aiter ../aiter --weights /tmp/qwen38-quark-weights --work /var/tmp/mx-pruned \
    --projection mlp_down --m 64
```

## Artifacts

- [Baseline pipeline profile](results/20261117-baseline-16x1024/summary.json)
- [Fused profile with initial tile config](results/20261117-fused-profile-16x1024/summary.json)
- [Fused profile after K-unroll tuning](results/20261117-fused-tuned-profile-16x1024/summary.json)
- [Fused configuration sweep](results/20261117-fused-tuning.json)
- [Final selected-config comparisons](results/20261117-fused-selected-final.json)
- [E2M1/scale code edge check](verify_fused_edges.py)
