# NVFP4 MoE prefill on Radeon 8060S

[Lesson 12](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-prefill-row-reuse/README.md) cut full-layer latency on **47/47 cases** against [lesson 11](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py). The median per-case saving was **6.74%**. It won 1,864 of 1,880 paired graph timings. The smallest saving was 1.71% on `int4/gsm8k-long-6000-p95` and the largest was 14.63% on the synthetic Gemma4 shape.

Open [the interactive comparison](explore.html) locally to inspect the 40 pairs for any case. It works offline. The [layer table](results/layer.csv), [stage timings](results/stages.csv), [roofline](results/roofline.csv) and [kernel counters](results/counters.csv) are also available as CSV.

| Schedule | Cases | Median saving | Range | Paired wins |
| --- | ---: | ---: | ---: | ---: |
| MEDIUM | 13 | 8.22% | 5.11–14.63% | 520 / 520 |
| LONG | 34 | 5.81% | 1.71–13.24% | 1,344 / 1,360 |

## Where the time went

The [lesson 11 roofline](../nvfp4-moe-roofline/README.md) identified repeated gate/up reads and padded WMMA rows on MEDIUM, and cooperative staging and reduction on LONG. These are new, interleaved measurements of both implementations. Each row starts from the same resident native checkpoint, hidden states, IDs and coefficients. Latency includes the worklist, palette, both projections, activation, weighting and reduction. No prepared expert panels are kept between invocations.

| Recorded Qwen4 case | Lesson 11 → 12 (ms) | Saved | Useful TFLOP/s | Empirical roof reached |
| --- | ---: | ---: | ---: | ---: |
| 632 · mixed p95 | 3.643 → 3.289 | 9.72% | 8.73 → 9.67 | 44.7 → 49.5% |
| 1,224 · mixed p50 | 4.821 → 4.484 | 7.01% | 12.78 → 13.74 | 35.7 → 38.3% |
| 2,342 · GSM8K p50 | 6.774 → 5.996 | 11.49% | 17.40 → 19.66 | 41.3 → 46.7% |
| 8,027 · prefill p50 | 16.536 → 15.621 | 5.54% | 24.43 → 25.86 | 58.1 → 61.5% |

**1. Reuse gate/up weights.** MEDIUM makes a single 48-row worklist for both projections. With 9,792 routes at T = 1,224 the number of descriptors fell from 462 to 359. The gate kernel requested 566.3 MB of reads versus 724.0 MB. This includes input, weight, scale and palette traffic. `FETCH_SIZE` counts GL2 interface requests. It cannot establish the number of physical DRAM reads or identify which operand caused a miss.

**2. Choose the active WMMA bands.** Within a descriptor the live row count is uniform across a wave. A three-way branch specializes the projection for 16, 32 or 48 rows. At T = 632, issued rows per projection fell from 10,016 to 7,264 for 5,056 live routes. Useful projection math rose from 50.5% to 69.6%. The trade-off is register pressure. Gate used 256 VGPRs per lane versus 168 in the original profile.

The first integrated version also hit 256 VGPRs and 60 bytes of reported scratch on Qwen3 down. Switching MEDIUM down at K = 768 from eight to four K16 groups per lane reduced that to 112 VGPRs and zero scratch. The [direct comparison](results/windows.csv) saved another 1.80–5.13% for the full layer versus the eight-group version on six lengths from 513 to 1,536. On the final 632-token replay the down kernel was 7.09% faster than lesson 11 even though its GL2 read requests rose from 128.5 to 215.1 MB. None of the final profiled kernels reported scratch.

**3. Match cooperative staging to the batch.** LONG chooses a 128 × 64 gate tile when `T × top_k ≤ 128 × E`. Four 32-row wave groups share a 64-wide K stage. Empty groups still fill LDS and synchronize. Denser batches retain 96 rows in two 48-row groups. The selector uses configured slots and experts. It needs no CPU histogram or host synchronization. The 128-row version increased LDS per block from 32,256 to 36,864 bytes. At T = 2,342, gate descriptors fell from 340 to 296 and isolated gate time fell 7.87%. Applying the same 128-row tile unconditionally cost 4.52% on the 8,027-token gate in the `long6` trial.

**4. Reuse route metadata and reduce in slot order.** A down lane writes two column panels. On full-width tiles, both panels use the same prefetched route ID and FP32 coefficient. The output still rounds each weighted slot to BF16 before summation. LONG at H = 2,048 and top-8 uses 768 scalar reduction threads. The original 128-thread reducer covers other shapes. At T = 8,027 the main down kernel issued about 315 million instructions instead of 376 million. Down including the tail took 10.81% less time. The reducer saved 5.40% while reading the same 263 MB. Gate time changed only 0.06% at this length. Stage measurements use their own captures and cannot be summed to reconstruct graph latency.

### Does scratch placement matter?

A second 40-pair run used separate temporary allocations for each implementation. Lesson 12 won all 160 pairs. Latency fell 9.74% on Qwen4 at 632 tokens, 5.80% on Qwen3 at 632, 10.62% on Qwen4 at 2,342 and 2.25% on Qwen4 at 8,027. The last result is smaller than the 5.54% in the primary comparison. The runs also happened at different times, so the difference cannot be attributed to allocation alone. See `independent` in the experiment archive.

## How to read these numbers

* **Device.** AMD Radeon 8060S Graphics, `gfx1151`, FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385.
* **Primary grid.** [grid.py](grid.py) includes all 42 [recorded Qwen4 inputs](../qwen4-bf16-comparison/routing/replays/) above 512 tokens from `queue1`, `small` and `int4`. Five seeded inputs cover Inkling at 256 and 1,024 tokens and Gemma4, Qwen3 and Qwen3.8 at 632. See the [shape table](../nvfp4-moe-format/README.md#workloads-and-timing). Inkling uses SiTU with both caps at 7, Gemma4 uses tanh GELU and Qwen uses SiLU. All weights and hidden states are synthetic. Some of these inputs informed tuning. Each case has the same weight in the summary regardless of serving frequency.
* **Timing.** [run.py](run.py) alternates the order of the two captured HIP graphs. Both receive three warmups, plus one untimed replay immediately before each timed sample. Matching scratch tensors share allocations in the full-layer test. For each case, `saved = 100 × (1 − median(new) / median(old))`. Promotion requires correct outputs, a strictly lower median and more paired wins than losses on every input. The isolated stage runs use 36 pairs and independent workspaces. [profile.py](profile.py) collects three warmed eager calls per counter pass, separately from graph timing.
* **Correctness.** Every case matches lesson 11 exactly on initial inputs and after capture with invalid IDs, duplicate routes, changed experts, poisoned temporary tensors and restored inputs. [check.py](check.py) checks six route states per configuration against both lesson 11 and a PyTorch reference on 20 small configurations. PyTorch uses `rtol = 0.018` and `atol = 0.008`. It also tests empty calls, both sides of the 128-row threshold and expert 1,024 at byte offsets 2³² and 2³¹ for gate/up and down. The standalone exercise checks the exact 17-to-16 row transition.
* **Roofline.** The useful projection work is `6 × T × top_k × H × I` FLOP. Useful math compares that with padded projection work. The optimistic roof takes the smaller of 42.08 BF16 TFLOP/s and payload intensity times 244.70 GB/s, using the [same calibration and payload definition](../nvfp4-moe-roofline/README.md#how-to-read-the-roof). These percentages describe one routed layer. They exclude router selection, shared experts, expert parallelism and model serving.

## Reproduce and audit

The measured lesson 12 source is archived at [results/lesson12.py](results/lesson12.py); the live lesson also includes the later selector tuning.

From the repository root, audit the [saved measurements](results/measurements.json.gz) and recover the [experiment snapshots](results/history.json.gz) on CPU. The audit checks the source digests, trace digests, per-expert lists, timing samples and counter order before comparing the generated tables to disk.

```bash
e=experiments/nvfp4-moe-workgroups
python "$e/report.py" --history
```

To repeat the primary measurements, run the following on an idle GPU. Run [warm.py](warm.py) first if you want to fill the FlyDSL compilation cache with masked inputs. The harness excludes compilation in either case.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
out=$(mktemp -d)
pixi run --frozen python "$e/check.py" 12 "$out/checks.json"
pixi run --frozen python "$e/run.py" "$out/layer.json" \
    --variants 12 --cases all --rounds 40 --share-work

cases="m632 m1224 ink256 gemma q3 q38 ink1k int4/prefill-1024-2048-p95 p2342 small/prefill-2049-4096-p95 p4k p8027"
for stage in gate down; do
    pixi run --frozen python "$e/run.py" "$out/$stage.json" \
        --variants 12 --cases $cases --rounds 36 --stage "$stage"
done
pixi run --frozen python "$e/run.py" "$out/reduce.json" \
    --variants 12 --cases int4/prefill-1024-2048-p95 p2342 \
    small/prefill-2049-4096-p95 p4k p8027 p8h --rounds 36 --stage reduce

for metric in FETCH_SIZE WRITE_SIZE; do
    extra=""
    if test "$metric" = FETCH_SIZE; then extra="SQ_WAVES_sum SQ_INSTS_ALL_sum"; fi
    pixi run --frozen rocprofv3 --selected-regions -d "$out/$metric" -o counter \
        --output-format csv --pmc "$metric" $extra -- python "$e/profile.py" \
        "$out/$metric.meta.json" --cases $cases
done
python "$e/report.py" --collect "$out" --out "$out/results"
```

## Experiments kept outside the progression

The history contains 38 runs with 217 distinct trial sources. Each delta applies to lesson 11 in a temporary directory. [variants.py](variants.py) checks the result against its SHA-256 digest. The early screens usually use the original routes only. The archived `quick`, `stage` and `rounds` fields describe each run. Trials with `dots` in their name allow the PyTorch tolerance because packed dots change accumulation order. Neither those trials nor their timing boundaries determine promotion.

| Archive runs | What they compared |
| --- | --- |
| `visit1`, `rows1–2`, `adaptive1`, `medium_all`, `bands1–2` | Descriptor traversal, split lists, in-wave row specialization and 32- through 80-row caps |
| `long1–6`, `order1–2`, `group1–3`, `split1–2` | Wider weight loads, LDS pitches and swizzles, workgroup geometry, panel order and gate tails |
| `store1`, `pair1`, `metadata1` | Unmasked stores, paired panels and route prefetch placement |
| `red1–4`, `blend1–2` | Scalar and vector reduction widths, worker counts and combined graphs |
| `draft1`, `wide_*`, `q3_layer`, `q3_down` | Integrated controls, the original scratch profile and the K = 768 fix |
| `independent`, `q3_recheck` | Repeat with separate allocations and retest the shorter window |

For example, recheck the Qwen3 comparison or the unconditional gate geometry. Timing output goes to fresh files.

```bash
pixi run --frozen python "$e/run.py" "$out/independent.json" \
    --variants 12 --cases m632 q3 p2342 p8027 --rounds 40
pixi run --frozen python "$e/run.py" "$out/windows.json" \
    --variants wide768 window768 --cases q3 q3_513 q3_811 q3_1024 q3_1224 q3_1536 \
    --rounds 36 --share-work
pixi run --frozen python "$e/run.py" "$out/tiles.json" \
    --variants longtileg128x64x4x32 --cases p2342 p8027 --rounds 20 --stage gate
```
