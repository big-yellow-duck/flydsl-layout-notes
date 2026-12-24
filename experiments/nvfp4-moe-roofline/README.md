# Lesson 11 roofline on Radeon 8060S

**The best optimization target is gate/up in MEDIUM.** On the recorded Qwen4 routes, the 632- and 1,224-token calls reached 44.7% and 35.8% of an optimistic roof. Gate/up accounted for 70% and 65% of their profiled kernel time. Changing the whole schedule helped by at most 1.6% in the comparisons here. Investigate how often waves fetch the same expert panels and how many rows they use.

[Lesson 11 source](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py) · [All 18 cases](results/roofline.csv) · [Schedule checks](results/schedules.csv) · [Samples and counters](results/measurements.json.gz)

![Qwen4 useful throughput and measured ceilings](results/roofline.svg)

## One full layer on recorded Qwen4 routes

H = 2,048, I = 512, E = 256, top-8. Inputs include [recorded route IDs and coefficients](../qwen4-bf16-comparison/routing/replays/queue1/manifest.csv) with synthetic hidden states and weights. Each measurement starts after top-k selection and ends at the reduced BF16 output. The stock lesson reads native checkpoint rows. There is no panel conversion or persistent palette.

| Tokens | Dispatch | Active experts | Median µs | Useful TFLOP/s | FLOP/B | Roof reached | Useful math | Requests / payload |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | DIRECT | 8 | 75.5 | 0.67 | 3.6 | 76.6% | 100.0% | 1.00× |
| 8 | STRIPS | 49 | 410.3 | 0.98 | 4.6 | 86.4% | 100.0% | 1.18× |
| 16 | BATCHED | 77 | 653.9 | 1.23 | 5.9 | 85.2% | 20.7% | 1.05× |
| 64 | BATCHED | 170 | 1,515.8 | 2.13 | 10.7 | 81.2% | 34.7% | 1.05× |
| 316 | MIXED | 203 | 2,663.0 | 5.97 | 44.0 | 55.5% | 65.2% | 1.56× |
| 632 | MEDIUM | 222 | 3,638.5 | 8.74 | 79.9 | 44.7% | 50.5% | 1.92× |
| 1,224 | MEDIUM | 232 | 4,801.8 | 12.83 | 146.5 | 35.8% | 66.2% | 2.30× |
| 8,027 | LONG | 251 | 16,465.1 | 24.54 | 791.5 | 58.3% | 92.1% | 4.57× |

* **1–8 tokens.** These points are close to the streaming bandwidth line. At one token the 14.16 MB payload takes at least 57.9 µs at the measured read rate. The full graph took 75.5 µs. The useful projection math alone would take about 2.1 µs on the register dot control.
* **16–64 tokens.** Many down tiles have only a few live rows. At 16 tokens down fills just 10.4% of its rows. Yet the layer reaches 85.2% of the payload roof. Saving arithmetic alone has limited room to improve these calls.
* **316–1,224 tokens.** More routes per expert raise ideal reuse, but each new tile can revisit its weights. At 632 tokens, 5,056 routes consume 313 descriptors of 32 rows. At 1,224 tokens, 9,792 routes consume 462 descriptors. The latter call has 232 active experts and a 420.6 MB ideal payload. The counters report 912.9 MB of read requests and 55.5 MB of writes. Gate/up alone accounts for 720.5 MB of reads. It includes activations and lookup data as well as packed weights and keys. The counters alone cannot isolate redundant weight loads.
* **8,027 tokens.** LONG reaches 24.54 useful TFLOP/s and fills 92.1% of the projection math it issues. The ideal payload puts it on the compute side. Counting profiler requests instead shifts intensity from 792 to 173 FLOP/B, close to the dense reference crossover at 172 FLOP/B. Both data movement and compute deserve attention. Reduction alone takes about 8% of profiled kernel time.

## Is the schedule boundary responsible?

The [paired comparison](results/schedules.csv) uses fresh graphs on the same inputs. It covers nearby candidates rather than every possible configuration. BATCHED beat STRIPS at 16 tokens and MIXED at 64. At 316, pinning MEDIUM increased latency 6.1%. At 1,224, pinning LONG increased it 9.8%. At 8,027, switching back to MEDIUM cost 24.4%.

The exception is 632 tokens. MIXED saved 1.59% on the initial p95 trace. In a second run it saved 0.80% on p95, winning 20/24 rounds. On p50 it cost 0.27%, winning only 8/24. This small reversal at fixed T argues for keeping the current boundary until a wider routing sample shows a repeatable gain.

## Other synthetic model shapes

These cases use seeded synthetic routes as well as synthetic weights. The activation is SiTU with gate and up caps of 7 on Inkling, GELU-tanh on Gemma 4 and SiLU on Qwen. Expert counts and top-k follow the [model shape table](../nvfp4-moe-format/README.md#workloads-and-timing). The different routing distributions make these comparisons descriptive.

| Shape | Tokens | Dispatch | Median µs | Useful TFLOP/s | Roof reached |
| --- | ---: | --- | ---: | ---: | ---: |
| Inkling | 1 | DIRECT | 208.1 | 0.61 | 70.4% |
| Inkling | 16 | BATCHED | 1,933.7 | 1.05 | 83.3% |
| Inkling | 256 | MEDIUM | 3,314.7 | 9.84 | 71.0% |
| Inkling | 1,024 | LONG | 6,359.9 | 20.51 | 48.7% |
| Gemma4 | 1 | DIRECT | 168.5 | 0.56 | 64.9% |
| Gemma4 | 632 | MEDIUM | 4,082.5 | 14.73 | 43.6% |
| Qwen3 | 1 | DIRECT | 112.9 | 0.67 | 76.9% |
| Qwen3 | 632 | MEDIUM | 3,577.7 | 13.34 | 39.4% |
| Qwen3.8 | 1 | DIRECT | 155.1 | 0.63 | 72.9% |
| Qwen3.8 | 632 | MEDIUM | 7,872.8 | 7.89 | 73.8% |

## How to read the roof

The [calibration](calibrate.py) and [dot probe](dot.py) ran on the same Radeon 8060S (gfx1151), PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, FlyDSL 0.4.1 and Triton 3.8.0. Each reference is the fastest 13-sample median of its controls. These are optimistic empirical comparisons. They do not measure hardware utilization directly.

| Control | Rate | Best configuration |
| --- | ---: | --- |
| Triton streaming reads with block sums | 244.70 GB/s | 256 MiB, 2,048 FP32 values per block, eight waves |
| Dense BF16 torch.mm | 42.08 TFLOP/s | 2,048 square with transposed right operand |
| Lesson 11 BF16 pair dot on registers | 23.63 TFLOP/s | Two accumulators, 1,024 iterations |

For T tokens, top-k S, H hidden channels, I intermediate channels, R = T × S valid routes and U distinct active experts, the [analysis](report.py) uses these quantities.

```text
useful FLOP    = 6 R H I
minimum bytes  = 3 U H I × 9/16 + 4 T H + 8 R + 8 U
intensity      = useful FLOP / minimum bytes
memory time    = minimum bytes / streaming read rate
compute time   = useful dot FLOP / dot rate + useful WMMA FLOP / dense rate
roof reached   = max(memory time, compute time) / measured time
```

Each FMA counts as two operations. Each packed weight costs half a byte with one scale byte per 16 weights. The ideal payload reads each active expert once, reads and writes a BF16 hidden state per token and includes one ID and coefficient per route and two FP32 multipliers per active expert. It assumes perfect reuse. The single sloping reference uses the read rate for all bytes. The chart shows the two calibrated compute limits. Direct and strip paths use dots, BATCHED uses dots for gate/up, MIXED uses dots for gate/up on experts with at most four routes and the remaining work uses WMMA.

The timed graph also performs decoding, palette generation, activation, routing, intermediate stores, reduction and arithmetic on padded lanes. Those costs can lower useful throughput. Useful math divides the live projection FLOP by the shape-derived dot and WMMA FLOP including padding. The report reconstructs per-expert lists, checks descriptor counts against the GPU, and accounts for LONG skipping an empty 48-row gate band and using 32-row down tails. The CSV's issued_compute_pct compares modeled padded arithmetic time to elapsed time.

The separate rocprofv3 runs collect FETCH_SIZE and WRITE_SIZE on three eager calls each, sorted by dispatch ID. Both counter passes match the timing run's exact fixtures and schedules. Requests / payload divides the sum of median counter bytes by minimum bytes. These are GL2 interface requests including cache and transaction effects. They can imply rates above the streaming reference, particularly for Inkling and Gemma. They cannot establish DRAM saturation. Stage percentages are medians of each stage's share of summed profiled kernel durations across the six observations. Only unprofiled graph replays determine throughput.

Timing uses 21 HIP event samples per case. The graph rotates through enough independent checkpoint copies to cover at least 64 MiB of active weights and scales, with one warm replay before each sample. Times are per call. Outputs must match eager lesson 11 exactly. Compilation, allocation and capture are excluded. The separate schedule checks use 24 interleaved warm samples with fixed addresses and BF16 tolerances of 0.008 absolute and 0.018 relative. The largest absolute change was 0.00049. The review leaves the dispatch selector unchanged.

## Reproduce

From the repository root, verify the saved [samples](results/measurements.json.gz), source and trace hashes, graph and counter coverage, worklist counts, tables and SVG with Python alone.

```bash
r=experiments/nvfp4-moe-roofline
python3 "$r/report.py"
```

For a fresh measurement, run the following sequentially on an idle GPU. Separate profiler passes respect the device's simultaneous counter limit. The final command generates a new bundle under the temporary directory.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
out=$(mktemp -d)
pixi run --frozen python "$r/calibrate.py" "$out/calibration.json"
pixi run --frozen python "$r/dot.py" "$out/dot.json"
pixi run --frozen python "$r/measure_layer.py" "$out/layer.json"
for metric in FETCH_SIZE WRITE_SIZE; do
    pixi run --frozen rocprofv3 --selected-regions -d "$out/$metric" -o roof \
        --output-format csv --pmc "$metric" -- python "$r/measure_layer.py" \
        "$out/$metric.json" --profile
done
pixi run --frozen python "$r/neighbors.py" "$out/neighbors.json"
pixi run --frozen python "$r/sensitivity.py" "$out/sensitivity.json"
python3 "$r/report.py" --collect "$out" --out "$out/results"
```
