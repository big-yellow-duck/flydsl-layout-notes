# R9700 · Streaming loads on 64-row tiles

[Next comparison · Split-K counter initialization](counters.md)

To restore this version from the next checkout, apply [counters-control.patch](counters-control.patch) in a copy of its `rdna4` directory and [counters-wrapper.patch](counters-wrapper.patch) in the parent directory.

[Batch and projection tables](streaming-tables.md) · [Per-shape CSV](gfx1201-vllm-streaming.csv) · [Paired graph timings and ISA](gfx1201-vllm-streaming.json.gz) · [Search and checks](gfx1201-vllm-streaming-search.json.gz)

Eight schedules change in the [399-case catalog](README.md). All eight ran faster on both compilers. Full-layer time on those cases fell by 1.36% and 1.26% on FlyDSL 0.4.1 and 0.5.5 respectively, using geometric means. Across the 17 wide M=64 projections, median fused efficiency rose from 75.7% to 77.3% on 0.4.1 and from 76.0% to 77.7% on 0.5.5. Both medians are below the 85% goal.

## Dispatch

The two changes use cache modifier 6 on reads. Graph replay measures their impact on time. We did not measure cache hit rates. Tile sizes, split counts, the number of launches and all arithmetic are unchanged.

* **BF16 activation reads.** A converter workgroup loads a token once, computes its scale and writes the same FP8 input for reuse by WMMA. The streaming path uses one 128-bit buffer read per eight BF16 values. A lane keeps its original contiguous slice. The compiled converter key includes the read policy so dynamic batches can safely alternate between both variants.
* **Packed weight and scale reads.** In the existing four-column-wave path for small grids at 33–64 rows, extend the K=4096 cache policy through K=8192. Previously the other unsplit reductions in this range used modifier 0. The selector still gives priority to its existing short-stage and narrow-tile cases. This affects Qwen QKV at N=7168 and K=5120 in the catalog.

Streaming BF16 loads require a supported standalone converter and N divisible by 64. The selector enables the path on these grids. All other cases keep the previous converter.

| M | N | K |
| --- | --- | --- |
| 33–64 | 4096–5120 | ≥14336 |
| 48–64 | 4608–5120 | 6144–14335 |
| 56–64 | 14848–16896 | 3072–8192 |

## Full BF16 layer at M=64

The [draft](README.md), [previous selector](panels.md) and new selector ran in randomized order on the same card per projection. Two R9700s split the catalog. Each graph rotates through at least 128 MiB of weights and alternates two input buffers. Six projections use checkpoint weights and the rest use seeded weights. The comparison uses 13 measured rounds after three warmup rounds and three graph replays per round through M=128, one thereafter. Times are median microseconds per layer. Changes use medians of paired time ratios, so they can differ slightly from ratios of the displayed medians.

| FlyDSL | M | N | K | Previous | New | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 64 | 4096 | 14336 | 74.87 | 73.57 | -2.37% | 75.2% | 74.6% → 76.0% |
| 0.4.1 | 64 | 5120 | 14336 | 91.55 | 90.17 | -1.46% | 75.9% | 75.6% → 76.8% |
| 0.4.1 | 64 | 5120 | 32768 | 192.98 | 192.54 | -0.12% | 80.5% | 81.2% → 81.4% |
| 0.4.1 | 64 | 5120 | 17408 | 110.78 | 108.45 | -2.45% | 76.4% | 75.7% → 77.3% |
| 0.4.1 | 64 | 5120 | 6144 | 43.96 | 43.46 | -1.48% | 68.8% | 68.8% → 69.6% |
| 0.4.1 | 64 | 7168 | 5120 | 51.62 | 51.20 | -0.63% | 67.8% | 68.1% → 68.6% |
| 0.4.1 | 64 | 16384 | 3072 | 61.90 | 60.99 | -1.37% | 78.9% | 78.6% → 79.8% |
| 0.4.1 | 64 | 16384 | 5120 | 100.65 | 99.93 | -0.97% | 78.1% | 78.5% → 79.0% |
| 0.5.5 | 64 | 4096 | 14336 | 74.36 | 71.93 | -2.22% | 76.9% | 75.2% → 77.7% |
| 0.5.5 | 64 | 5120 | 14336 | 91.05 | 89.80 | -1.33% | 76.2% | 76.0% → 77.1% |
| 0.5.5 | 64 | 5120 | 32768 | 192.32 | 192.44 | -0.31% | 80.6% | 81.5% → 81.4% |
| 0.5.5 | 64 | 5120 | 17408 | 110.82 | 109.77 | -1.25% | 75.5% | 75.7% → 76.4% |
| 0.5.5 | 64 | 5120 | 6144 | 44.09 | 43.36 | -1.16% | 69.0% | 68.6% → 69.8% |
| 0.5.5 | 64 | 7168 | 5120 | 52.07 | 51.69 | -0.95% | 67.2% | 67.5% → 68.0% |
| 0.5.5 | 64 | 16384 | 3072 | 60.97 | 59.65 | -1.74% | 80.7% | 79.8% → 81.6% |
| 0.5.5 | 64 | 16384 | 5120 | 102.68 | 101.55 | -1.08% | 76.8% | 76.9% → 77.8% |

### Repeatability

Each card independently rebuilt the three graphs three times per shape using the catalog seed. The new selector won 95 of 96 comparisons. The one regression was 0.33% at N=7168, K=5120 on 0.5.5. The extra runs are separate from the comparison above.

| FlyDSL | N | K | Faster runs | Median change | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 14336 | 6/6 | -3.56% | -5.34% to -2.70% |
| 0.4.1 | 5120 | 6144 | 6/6 | -2.98% | -3.14% to -2.16% |
| 0.4.1 | 5120 | 14336 | 6/6 | -1.70% | -2.03% to -1.30% |
| 0.4.1 | 5120 | 17408 | 6/6 | -2.43% | -2.62% to -1.83% |
| 0.4.1 | 5120 | 32768 | 6/6 | -0.46% | -1.28% to -0.14% |
| 0.4.1 | 7168 | 5120 | 6/6 | -1.30% | -2.29% to -0.26% |
| 0.4.1 | 16384 | 3072 | 6/6 | -1.77% | -2.15% to -1.33% |
| 0.4.1 | 16384 | 5120 | 6/6 | -1.43% | -1.53% to -1.14% |
| 0.5.5 | 4096 | 14336 | 6/6 | -2.77% | -4.57% to -1.47% |
| 0.5.5 | 5120 | 6144 | 6/6 | -2.57% | -3.30% to -1.46% |
| 0.5.5 | 5120 | 14336 | 6/6 | -1.35% | -1.81% to -0.53% |
| 0.5.5 | 5120 | 17408 | 6/6 | -2.05% | -2.36% to -1.40% |
| 0.5.5 | 5120 | 32768 | 6/6 | -0.33% | -0.78% to -0.12% |
| 0.5.5 | 7168 | 5120 | 5/6 | -1.00% | -1.83% to +0.33% |
| 0.5.5 | 16384 | 3072 | 6/6 | -1.81% | -2.13% to -1.35% |
| 0.5.5 | 16384 | 5120 | 6/6 | -1.30% | -1.79% to -1.11% |

## All 399 cases

Time changes are geometric means over equally weighted shapes. The eight-case and wide M=64 columns use the previous selector as the control.

| FlyDSL | Time vs draft | Time vs previous | Changed 8 | Wide M=64 | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.5% | -0.07% | -1.36% | -0.68% | 79.1% | 90.3% | 176 | 290 |
| 0.5.5 | -19.8% | -0.03% | -1.26% | -0.62% | 80.6% | 90.7% | 179 | 294 |

Holding the other 391 cases fixed gives an aggregate change of -0.03% and -0.03%. The unchanged cases can move across the threshold between runs. The [ideal roofline](README.md#roofline-definitions) assumes 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and a register loop with NVFP4 decode and K16 scaling. For 125 cases, 85% of ideal would require exceeding that measured reference.

| FlyDSL | Shapes | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 36.3% | 0/42 | 49.9% | 0/42 |
| 0.4.1 | M=1–16 | 90.2% | 164/204 | 91.2% | 169/204 |
| 0.4.1 | M=32 | 86.5% | 10/17 | 87.4% | 10/17 |
| 0.4.1 | M=64 | 76.4% | 2/17 | 77.3% | 2/17 |
| 0.4.1 | M=128 | 47.1% | 0/17 | 86.8% | 10/17 |
| 0.4.1 | M ≥ 256 | 35.6% | 0/102 | 94.4% | 99/102 |
| 0.5.5 | N ≤ 1024 | 37.2% | 1/42 | 50.3% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 166/204 | 91.1% | 171/204 |
| 0.5.5 | M=32 | 86.8% | 10/17 | 87.8% | 10/17 |
| 0.5.5 | M=64 | 76.8% | 2/17 | 77.7% | 2/17 |
| 0.5.5 | M=128 | 48.0% | 0/17 | 87.1% | 10/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 96.0% | 100/102 |

## Separating conversion from WMMA

In a separate paired run, WMMA consumed an already converted FP8 input and token scales. The comparison checks that the BF16 output is bitwise identical. The time difference includes the intermediate buffer and cache effects. For both columns the numerator is the fused reference time for the original BF16 layer. This estimates the opportunity if an upstream operation can share its FP8 output. It is not the core's own roofline.

| FlyDSL | M | Layer | Prepared | Median time saved | ≥85% of 17 wide projections |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 32 | 87.3% | 92.3% | 5.7% | 10 → 15 |
| 0.4.1 | 64 | 80.3% | 86.3% | 7.5% | 3 → 11 |
| 0.4.1 | 128 | 89.3% | 95.3% | 5.9% | 12 → 15 |
| 0.5.5 | 32 | 87.9% | 92.5% | 6.1% | 11 → 16 |
| 0.5.5 | 64 | 77.6% | 84.1% | 7.1% | 2 → 6 |
| 0.5.5 | 128 | 86.9% | 92.2% | 5.6% | 10 → 14 |

At M=64 on FlyDSL 0.5.5, the budget is the maximum layer time in µs for 85% of the measured fused reference. The final column gives the further reduction needed even if all activation preparation were free.

| N | K | Budget | BF16 layer | Prepared | Further cut |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 28672 | 254.24 | 267.35 | 255.95 | 0.7% |
| 5120 | 17408 | 98.63 | 108.00 | 99.66 | 1.0% |
| 7168 | 5120 | 41.33 | 51.89 | 47.98 | 13.9% |
| 16384 | 5120 | 92.90 | 98.91 | 94.08 | 1.3% |
| 5120 | 14336 | 81.44 | 90.47 | 83.17 | 2.1% |
| 5120 | 32768 | 184.35 | 192.68 | 180.03 | 0.0% |
| 5120 | 6144 | 35.60 | 42.59 | 38.86 | 8.4% |
| 2048 | 8192 | 19.99 | 27.80 | 24.46 | 18.3% |
| 8192 | 3840 | 35.78 | 41.73 | 38.39 | 6.8% |
| 4096 | 14336 | 65.75 | 72.24 | 66.48 | 1.1% |
| 5120 | 2048 | 12.66 | 18.60 | 15.86 | 20.2% |
| 14336 | 5120 | 81.34 | 85.41 | 79.61 | 0.0% |
| 6144 | 4096 | 28.74 | 33.53 | 30.88 | 6.9% |
| 16384 | 3072 | 57.23 | 59.98 | 54.59 | 0.0% |
| 28672 | 4096 | 130.70 | 133.84 | 128.60 | 0.0% |
| 51200 | 5120 | 287.73 | 281.54 | 277.56 | 0.0% |
| 34816 | 5120 | 195.80 | 191.43 | 186.83 | 0.0% |

## Search and validation

* The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) records the losing register, LDS and prefetch trials. In the input boundary sweep all 75 selected cases ran faster per compiler. The geometric mean time reduction was 2.26% on 0.4.1 and 2.09% on 0.5.5. For the weight policy 57 of 60 and 55 of 60 cases ran faster with geometric mean reductions of 1.67% and 1.52%. The worst individual regression was 0.71% at M=33, N=6656, K=6144.
* All 399 cases on each compiler matched the previous selector bitwise and passed sampled FP32 checks. The [full-output checks](check_columns.py) cover 264 cases around cache transitions and 150 fused cases per compiler. Relative L2 error was below 0.18% throughout.
* The [ISA audit](audit.py) checked 78 activation binaries and 106 WMMA binaries on each compiler. All 368 had zero private bytes, scratch instructions, VGPR spills and SGPR spills. Converting K=32768 used one more VGPR per lane, reaching 88 on 0.4.1 and 87 on 0.5.5. The other five new converter variants kept the original counts.
* The vLLM checkout passed 81 focused tests and 362 dynamic full-graph calls. The Qwen3-4B smoke test on 16 sequences of length 256 gave mean token negative log likelihood of 1.577625 with FlyDSL and 1.570515 with emulation. This check exercises the backend more broadly than the new dispatch ranges.

### Search archive

The suffix `13` means FlyDSL 0.5.5 and `41` means 0.4.1. Match samples by GPU, M, N, K and round. Candidate `i=-1` selects the previous schedule and other indices reference ISA entries. Each series uses three warmups. `repeat` keys end with the compiler suffix and GPU number. `cols` and `fused` contain the full-output checks.

| Sweep | Measured rounds | Candidate set |
| --- | ---: | --- |
| regs13 | 11 | Direct registers with byte scales (0), packed scales (1), lane exchange (2–3), or duplicate 128-bit reads (4) |
| ahead13 | 11 | One to four extra stages of both operands (5–8), one or two of A (9–10) or B (13–14) |
| cp13 | 11 | Packed B in LDS with alternate strides, padding, XOR and permutations (17–26) |
| coalesce13 | 11 | Up to 12 layers, varying values per thread. Contiguous reads (0), vectors striped across the block or wave (1–2), striped with modifier 6 (3–4) |
| source | 13 | Full rotations, selectors 3–4 and contiguous buffer reads with modifiers 6, 0, 2 and 4 (5–8) |
| bounds | 19 | Contiguous modifier 6 input reads across 24 projections, reusing the source builds |
| policy13 | 11 | All other pairs of activation and weight cache policies 0, 2, 4 and 6 in WMMA |
| weights | 21 | Weight modifiers 6 and 4 across 15 projections |

## Replay

Run `python dispatch.py --streaming` here to validate the archive and regenerate the tables and CSV on CPU. For GPU replay set `vllm` to the checkout containing this version of the backend, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The [control patch](streaming-control.patch) recreates the preceding selector in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/streaming-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/streaming.jsonl" --streaming
HIP_VISIBLE_DEVICES=0 python check_columns.py "$weights" "$run/fused.jsonl"
for mode in --retile --prepared; do
    for i in 0 1; do
        HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" "$mode" --index "$i" --total 2 &
        workers[$i]=$!
    done
    wait "${workers[0]}"
    wait "${workers[1]}"
done
```

After both runs use `python dispatch.py --streaming --data "$run041" "$run055" --backend "$backend"`.
