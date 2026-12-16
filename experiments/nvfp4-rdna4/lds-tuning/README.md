# RDNA 4 NVFP4 W4A8 · LDS tuning

Compare [07 · Single-pass repack](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/07-single-pass-repack/README.md) with [08 · LDS tuning](../../../lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/08-lds-tuning/README.md) on Radeon AI PRO R9700 (gfx1201, FlyDSL 0.4.1). The two projections ran on separate R9700s. Each pair ran on the same GPU with identical FP8 activations, packed bytes, group scales, tensor multiplier and BF16 output shape. Down uses (N,K) = (5120,17408) and gate uses (17408,5120).

Of 30 projection and M combinations, 17 changed machine code. Each of those 17 reduced raw latency on all five verification seeds. The other 13 retained the previous instructions.

## Where the gain comes from

- **Down M=256 isolates the layout.** The 128 × 64 K128 tile, four waves, one slot, unroll one, traversal four and paired loads stay fixed. Swizzling just A saved 2.99% and swizzling both saved 5.17% in the [focused sweep](down_focus_times.csv). The [fresh comparison](down_final_times.csv) confirmed 5.20% with both operands. The shared frame shrank from 26,624 to 25,088 bytes while [VGPRs](down_final_isa.csv) rose from 200 to 206 per thread.
- **Down M=512 needs a different tile.** The [focused comparison](down_focus_times.csv) measured 793.71 µs for lesson 07, 799.19 µs for XOR on its 128 × 128 K64 tile and 751.17 µs for the narrower 128 × 64 K128 XOR tile. Only the last schedule advanced. At M=8196 it also changes the 8192-row bulk launch. The tail still uses the M=16 preset.
- **Small staged projections can keep padding.** Exchanging paired producer lanes for the padded K64 tile saved 0.31–1.45% end to end. The smallest differences are close to timing noise. The direct register presets at M=1 and 16 have no operand LDS to tune.
- **Large gate keeps padding.** At M=8192 the deeper XOR candidate took 10,050.27 µs versus 9,994.79 µs in the [focused comparison](gate_focus_times.csv). Small traversal-only differences did not justify changing the preset.

## Matched HIP graph results

Times are µs per projection. **Raw** includes the single-pass repack and all WMMA launches through the BF16 store on every replay. **Prepared** starts with reusable panels. M=8196 times both launches together. Saved time is `100 × (1 − median08 / median07)`. The tables use unrounded source values for percentages. Each shape receives equal weight. For identical WMMA machine code, `same` shows both measurements and counts as zero change in the geometric mean.

### Down

| M | 08 layout | Raw 07 | Raw 08 | Saved | Prepared 07 | Prepared 08 | Saved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | same | 213.79 | 213.85 | — | 83.69 | 83.75 | — |
| 16 | same | 210.76 | 210.94 | — | 85.19 | 85.36 | — |
| 32 | same | 224.25 | 224.19 | — | 95.97 | 96.09 | — |
| 48 | lanes K64 | 254.60 | 252.04 | 1.01% | 104.91 | 102.44 | 2.35% |
| 64 | lanes K64 | 257.15 | 255.30 | 0.72% | 110.35 | 108.71 | 1.49% |
| 96 | same | 304.58 | 305.04 | — | 158.23 | 157.43 | — |
| 128 | lanes K64 | 333.84 | 328.99 | 1.45% | 187.84 | 186.43 | 0.75% |
| 256 | swizzle K128 | 478.55 | 453.68 | 5.20% | 330.28 | 304.44 | 7.82% |
| 384 | swizzle K128 | 661.15 | 630.30 | 4.67% | 508.70 | 477.08 | 6.21% |
| 512 | swizzle K128 | 792.37 | 747.39 | 5.68% | 638.73 | 597.06 | 6.52% |
| 1024 | swizzle K128 | 1397.03 | 1334.37 | 4.48% | 1246.13 | 1177.98 | 5.47% |
| 2048 | swizzle K128 | 2586.57 | 2514.81 | 2.77% | 2449.69 | 2380.63 | 2.82% |
| 4096 | swizzle K128 | 5008.00 | 4910.46 | 1.95% | 4888.71 | 4784.91 | 2.12% |
| 8192 | swizzle K128 | 9925.98 | 9770.94 | 1.56% | 9798.31 | 9670.15 | 1.31% |
| 8196 | swizzle K128 | 10052.99 | 9910.36 | 1.42% | 9936.12 | 9789.43 | 1.48% |

Geometric mean raw latency reduction across 15 shapes is 2.08%.

### Gate

| M | 08 layout | Raw 07 | Raw 08 | Saved | Prepared 07 | Prepared 08 | Saved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | same | 208.46 | 208.62 | — | 83.91 | 83.93 | — |
| 16 | same | 209.53 | 209.71 | — | 86.45 | 86.23 | — |
| 32 | same | 214.31 | 214.70 | — | 89.85 | 89.72 | — |
| 48 | same | 240.54 | 239.59 | — | 99.41 | 99.45 | — |
| 64 | lanes K64 | 246.71 | 245.94 | 0.31% | 103.28 | 102.61 | 0.64% |
| 96 | swizzle K64 | 284.32 | 278.54 | 2.04% | 134.64 | 130.07 | 3.40% |
| 128 | swizzle K128 | 317.90 | 307.30 | 3.33% | 168.64 | 157.09 | 6.85% |
| 256 | swizzle K128 | 472.94 | 456.02 | 3.58% | 326.19 | 306.72 | 5.97% |
| 384 | swizzle K128 | 618.74 | 610.83 | 1.28% | 467.69 | 460.64 | 1.51% |
| 512 | swizzle K128 | 771.98 | 761.98 | 1.30% | 615.99 | 606.02 | 1.62% |
| 1024 | same | 1363.76 | 1362.93 | — | 1197.27 | 1200.87 | — |
| 2048 | same | 2539.73 | 2544.96 | — | 2410.20 | 2409.66 | — |
| 4096 | same | 4950.35 | 4965.60 | — | 4829.25 | 4831.89 | — |
| 8192 | same | 9773.82 | 9775.53 | — | 9655.18 | 9656.91 | — |
| 8196 | same | 9860.91 | 9851.41 | — | 9724.72 | 9717.42 | — |

Geometric mean raw latency reduction across 15 shapes is 0.80%.

The combined reduction across 30 shapes is 1.44%.

## How to reproduce

Run from the repository root. [tune_lds.py](tune_lds.py) uses the [course graph harness](../auto-width/course/sweep.py) and copies lesson 07 under separate kernel symbols. The three passes write independent files in this directory.

```bash
bench=experiments/nvfp4-rdna4/lds-tuning
for projection in down gate; do
    pixi run --locked python "$bench/tune_lds.py" "$projection"
    pixi run --locked python "$bench/tune_lds.py" "$projection" --focus
    pixi run --locked python "$bench/tune_lds.py" "$projection" --verify
done
pixi run --locked python "$bench/report.py"
```

1. Screen the lesson 07 geometry with plain rows, eight-byte padding, the earlier B permutation, sixteen-byte padding and the shared swizzle. Compare [down](down_times.csv) and [gate](gate_times.csv). The [down ISA](down_isa.csv) and [gate ISA](gate_isa.csv) tables record load width, compiler resources and instruction hashes.
2. `--focus` tests one-operand swizzles, the paired lane exchange, stage depth, tile shape, traversal and unroll. Inspect the [down schedules](down_focus_isa.csv) and [gate schedules](gate_focus_isa.csv). Each search uses a prepared-panel screen, then confirms the control and two fastest candidates on three fresh seeds with both graph types. Blank raw cells mark screening runs. A tag identifies the first M that used a particular schedule. Read the `m` column for the actual workload.
3. `--verify` measures the shipped presets from scratch. It uses five fresh seeds when the binary changes and one for identical code. Every confirmation rotates through three input sets per graph. The [timer](../auto-width/compare.py) randomizes graph order, runs one untimed predecessor before each timed replay and takes the median of 15 event timings after three warmups. [report.py](report.py) takes the median across seeds. The [down results](down_final_times.csv) and [gate results](gate_final_times.csv) include all 30 shape pairs.
4. Before timing, each graph must reproduce the full lesson 07 BF16 output bit for bit and match an independent CPU decode on sampled rows and columns. All audited binaries had zero SGPR and VGPR spills, private segment bytes and scratch operations. The [down](down_final_isa.csv) and [gate](gate_final_isa.csv) audits include the two components of M=8196 under their reused bulk and tail tags.

## LDS counter check

[Counter samples](counters.csv) show the limitation of this gfx1201 run. Both `SQC_LDS_BANK_CONFLICT` and `SQC_LDS_IDX_ACTIVE` returned zero, including the padded lesson 07 control. `SQ_INSTS_LDS` also read zero. A larger control produced 640 waves and nonzero GUI activity while the LDS metrics stayed zero. The conflict ratio is undefined. The lesson's distinct-address counts describe specific K8 accesses. The speedups come from graph timings. Empty counter fields indicate events omitted from that capture.

[probe.py](probe.py) runs each configuration three times. Controls 07 and 08 use (256,256,1024), and large uses (512,5120,17408). Use these commands to repeat the counter checks.

```bash
bench=experiments/nvfp4-rdna4/lds-tuning
for variant in 07 08; do
    pixi run --locked rocprofv3 -d "/tmp/nvfp4-lds-$variant" -f csv \
        --kernel-include-regex '.*nvfp4_wmma.*' \
        --pmc SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE SQ_INSTS_LDS \
        -- python "$bench/probe.py" "$variant"
done
pixi run --locked rocprofv3 -d /tmp/nvfp4-lds-large -f csv \
    --kernel-include-regex '.*nvfp4_wmma.*' \
    --pmc SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE SQ_INSTS_WAVE32_LDS SQ_WAVES GRBM_GUI_ACTIVE \
    -- python "$bench/probe.py" large
```
