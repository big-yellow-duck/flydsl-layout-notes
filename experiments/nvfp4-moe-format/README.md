# Which NVFP4 decoder wins for routed experts?

**For a full BF16 output, decode four weights per lane. For a routed BF16 dot on gfx1151, build a scaled palette and consume the weights in registers.** These are the last steps that improved every declared case under each output contract. Only the second contract resembles a fused expert projection. Neither measures an entire MoE forward.

[Standalone lessons 01–03](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/README.md) · [Projection lessons 04–06](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/README.md) · [100 paired comparisons](results/progression.csv)

## Verified progression

AMD Radeon 8060S Graphics (gfx1151), FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385. Every row compares the same inputs through the same final output. A positive value means lower latency. The three percentages summarize the 20 individual case savings, each computed as 100 × (1 − candidate median / baseline median).

| Output | Change | Minimum | Median | Maximum | Faster cases | Paired rounds won |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BF16 weights | 01 → 02, take both nibbles | 35.39% | 36.41% | 45.87% | 20/20 | 400/400 |
| BF16 weights | 02 → 03, take two bytes | 14.65% | 16.29% | 37.34% | 20/20 | 400/400 |
| FP32 projection | 03 plus dot → 04, fuse decode | 54.86% | 84.68% | 90.14% | 20/20 | 400/400 |
| FP32 projection | 04 → 05, use register lookup | 12.96% | 19.20% | 25.39% | 20/20 | 396/400 |
| FP32 projection | 05 → 06, build route palettes | 29.31% | 48.92% | 56.99% | 20/20 | 400/400 |

For example, on Inkling-shaped gate/up with eight distinct routes, materializing weights and doing the dot took 913.97 µs versus 128.22 µs for inline arithmetic. In the final pair, register lookup took 102.96 µs versus 46.52 µs with the palette. The latter includes populating 8 × 256 × 16 bytes of lookup data. Compare timings within each pair because each baseline is measured again.

## Workloads and timing

| Shape | H | I | Experts | Selected per token |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 2048 | 512 | 256 | 8 |
| Qwen3 | 2048 | 768 | 128 | 8 |
| Qwen3.8 | 2560 | 640 | 512 | 10 |
| Inkling | 2304 | 1152 | 128 | 8 |
| Gemma 4 | 2816 | 704 | 128 | 8 |

[measure.py](measure.py) generates seeded synthetic checkpoint bytes, positive finite scale keys, expert multipliers, activations and routes. These model names denote shapes. Each shape runs gate/up (2I, H) and down (H, I) independently. The distinct case selects different experts for one token. The repeated case uses the same list twice with separate activation rows. It tests repeated IDs without grouping or deduplicating them. There are 5 × 2 × 2 cases for each output.

1. Check every BF16 output bit against independent Torch decoding. Compare projection results bitwise with the same wave reduction fed those reference weights. Separately compare the reduction to a Torch FP32 sum with absolute tolerance 2e−6 times the sum of absolute products. Test both eager execution and graph replay.
2. Capture a graph from original inputs to final output. Include all required palette construction, nibble permutation, tiling, intermediate writes and reduction. Exclude allocation, compilation, verification and fixture generation. Reuse a common output. The independent projection has no router, activation function or top-k sum.
3. Warm each graph three times. In the broad sweep rotate position and predecessor order across 24 rounds. HIP events bracket one replay. The [paired run](results/paired.json.gz) alternates A/B and B/A over 20 rounds. A warm replay of that same graph immediately precedes each timed replay. All required setup executes again inside the timed replay.
4. [report.py](report.py) checks that all 20 cases improve in **both** sweeps for each step. It also requires at least 18 of 20 paired wins per case as a repeatability check. A tie, missing case, changed input list or regression fails the check. These are repeated measurements on one device, not a confidence interval across GPUs.

## What failed to generalize?

[All candidate timings](results/all.json.gz) include every round. [candidates.py](candidates.py) supplies the aligned, valid-route controls. The lesson variants additionally handle masked IDs and partial blocks. The physical layout experiments prepare only the selected routes on each replay. They use 64 × 64 logical panels with weights shaped (R, N/64, K/64, 64, 32) and scales shaped (R, N/64, K/64, 64, 4).

| Alternative | BF16 cases beating 03 | Projection cases beating 06 |
| --- | ---: | ---: |
| K8 register lookup / K8 palette | 3 / 3 | Not tested |
| K16 arithmetic / register lookup / palette | 2 / 2 / 2 | See progression |
| Separate low and high halves of each K8 word | 1 | 0 |
| Tile weights only | 1 | 0 |
| Tile scales only | 2 | 0 |
| Tile both | 1 | 0 |

These results include a fresh layout conversion on every replay. They cannot determine whether tiling once at checkpoint load is worthwhile. Likewise, lesson 06 creates a table per route. A persistent per-expert table has a different memory and setup cost. The [prepared-weight experiments](../nvfp4-moe-prepared/README.md) measure that cost, repeated use, rectangular panels and full routed layers.

**Execution order matters.** In the broad Inkling gate/up distinct case, the palette beat register lookup in only 12 of 24 rounds, with a 10.48% median saving. In the separately warmed pair it won 20 of 20 rounds with 54.82% savings. Use the broad sweep to see sensitivity to preceding kernels. The benchmark does not identify the hardware cause. Test a full MoE graph before using this result for dispatch.

Earlier measurements are preserved for review. The [initial decoder sweep](results/screen.json.gz) uses scalar1, scalar2, scalar4, reg8, reg16, pal8 and pal16. The [exploratory sweep](results/main.json.gz) and [exploratory pairs](results/confirm.json.gz) used the benchmark kernels before extraction into standalone projection lessons. The table above uses the final runnable lessons.

## Reproduction

From the repository root, verify the included measurements without a GPU.

```bash
python3 experiments/nvfp4-moe-format/report.py
```

Run fresh comparisons on a compatible GPU with the pinned environment. Each run writes raw samples as JSON and progress to stderr.

```bash
exp=experiments/nvfp4-moe-format
pixi run python "$exp/measure.py" > /tmp/format-all.json
pixi run python "$exp/measure.py" --confirm > /tmp/format-paired.json
pixi run python "$exp/report.py" --all /tmp/format-all.json --paired /tmp/format-paired.json --csv /tmp/format.csv
```
