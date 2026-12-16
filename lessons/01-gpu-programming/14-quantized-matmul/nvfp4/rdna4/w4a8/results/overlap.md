# R9700 · Overlapping KV-A conversion with WMMA

[Next comparison · Paired token scales](vectors.md)

To replay this version from the next checkout, apply [vectors-control.patch](vectors-control.patch) in a copy of the `rdna4` directory.

[Batch and projection tables](overlap-tables.md) · [Per-shape CSV](gfx1201-vllm-overlap.csv) · [Graph samples and ISA](gfx1201-vllm-overlap.json.gz) · [Search and repeats](gfx1201-vllm-overlap-search.json.gz)

The DeepSeek-V3 standalone KV-A projection uses N=576 and K=7168. For M ≥ 3840 the BF16 path now overlaps part of the activation conversion with WMMA on the same stream. The two affected [catalog cases](README.md) took **4.39% and 4.16% less time** on FlyDSL 0.4.1 and 0.5.5 respectively, compared with the [previous selector](pairs.md). Both remain below 85% of the measured fused reference.

| FlyDSL | M | N | K | Previous µs | New µs | Change | Ideal | Fused, previous → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 576 | 7168 | 367.86 | 357.87 | -3.00% | 28.7% | 62.7% → 64.4% |
| 0.4.1 | 8192 | 576 | 7168 | 734.78 | 693.40 | -5.76% | 29.1% | 62.7% → 66.5% |
| 0.5.5 | 4096 | 576 | 7168 | 360.61 | 349.83 | -3.06% | 29.4% | 63.9% → 65.9% |
| 0.5.5 | 8192 | 576 | 7168 | 717.78 | 680.11 | -5.26% | 29.7% | 64.2% → 67.8% |

For each compiler and batch size we ran three additional graph comparisons on each R9700.

| FlyDSL | M | Faster runs | Median change | Range |
| --- | ---: | ---: | ---: | --- |
| 0.4.1 | 4096 | 6/6 | -2.81% | -3.32% to -2.55% |
| 0.4.1 | 8192 | 6/6 | -5.48% | -5.68% to -5.35% |
| 0.5.5 | 4096 | 6/6 | -2.78% | -3.23% to -2.70% |
| 0.5.5 | 8192 | 6/6 | -5.33% | -5.54% to -5.07% |

## How the overlap works

At M=8192, [standalone conversion](pairs.md#where-tuning-still-matters) read 112 MiB of BF16 activations and wrote 56 MiB of FP8 values plus token scales in about 290 µs. The existing converter was already close to the 275 µs required to stream those values once at 640 GB/s. The new schedule still writes the intermediate FP8 tensor. It changes when the converter runs.

For example, a graph with M=4096 previously ran two kernels in sequence. The new path runs three kernels.

1. Convert the first 2304 rows. Each row gets one FP32 token scale.
2. Launch one grid with 162 projection workgroups and 1792 conversion workgroups. Each projection group computes a 128×64 tile from the first 2304 rows. Each conversion group prepares one of the remaining rows. The first 486 workgroups repeat the pattern WMMA, conversion, conversion. The remaining groups finish conversion. Neither set reads data written by the other.
3. Run WMMA on the remaining 1792 rows using the existing tile and reduction order. The stream orders this launch after the mixed grid.

Both tasks in the middle kernel use 128 threads. Conversion assigns each lane seven vectors of eight BF16 values, covering 7168 inputs. Neighboring lanes read neighboring vectors. Each lane packs 56 FP8 values using the same rounding and token-scale logic as the standalone converter. WMMA uses the same tile implementation as the ordinary launch. The two row ranges keep separate storage. No CPU synchronization or auxiliary stream is needed.

The selector rounds half of M down to a multiple of 128 and keeps at least 2304 rows in the first range. This gives 18 or more full row tiles with nine column tiles each. At M=8192 it chooses 4096 rows for each range. The selection is specific to the existing unsplit 128×64 schedule and BF16 activation path. Other projections, prepared FP8 inputs and small batches keep their previous schedules.

## Batch boundaries

On the deployed path, both compilers won all 30 sampled cases from M=3840 through 16384. Each graph rotated all 58 weights, with three warmups and 11 randomized rounds. The geometric mean time change was −3.88% on 0.4.1 and −4.19% on 0.5.5. The table groups the sampled batches by size.

| FlyDSL | Sampled M | Batches | Median change | Range |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 3840–4607 | 11 | -2.90% | -3.98% to -2.07% |
| 0.4.1 | 4608–8191 | 11 | -4.05% | -5.65% to -1.75% |
| 0.4.1 | 8192–16384 | 8 | -4.69% | -5.89% to -4.01% |
| 0.5.5 | 3840–4607 | 11 | -3.48% | -4.70% to -2.07% |
| 0.5.5 | 4608–8191 | 11 | -4.74% | -5.90% to -2.95% |
| 0.5.5 | 8192–16384 | 8 | -4.88% | -5.94% to -3.79% |

A preliminary trial at M=2048 lost at least 6% across 36 options. At M=3072 an equal split lost on both compilers and at M=3584 the benefit of a larger first range was small. The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) includes the full fusion, cache-policy and two-stream trials.

## Full catalog

Two R9700s split the 19 projections and ran all 21 batch sizes. Each comparison ran the draft (`10a409c`), previous selector and current selector in randomized order on the same GPU. Each graph cycles through at least 128 MiB of weights and two activation buffers. Timing includes conversion and BF16 output. We used 13 rounds after three warmups, with three graph replays through M=128 and one thereafter.

| FlyDSL | Time vs draft | Time vs previous | Holding 397 fixed | Changed two | Median ideal | Median fused | ≥85% ideal | ≥85% fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | -20.6% | -0.03% | -0.023% | -4.39% | 79.8% | 90.2% | 177 | 293 |
| 0.5.5 | -19.9% | +0.02% | -0.021% | -4.16% | 80.4% | 90.4% | 178 | 296 |

Time changes use geometric means of paired ratios. Holding the 397 unchanged schedules fixed shows the contribution of the affected cases. The geometric mean time change on the 397 unchanged schedules was -0.01% and +0.04% respectively. Small fluctuations in these timings can move cases across the threshold.

| FlyDSL | Shapes | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | N ≤ 1024 | 37.0% | 0/42 | 49.6% | 1/42 |
| 0.4.1 | M=1–16 | 90.2% | 165/204 | 91.2% | 171/204 |
| 0.4.1 | M=32 | 86.4% | 10/17 | 87.3% | 10/17 |
| 0.4.1 | M=64 | 78.4% | 2/17 | 79.3% | 2/17 |
| 0.4.1 | M=128 | 47.2% | 0/17 | 86.8% | 10/17 |
| 0.4.1 | M ≥ 256 | 36.0% | 0/102 | 95.5% | 99/102 |
| 0.5.5 | N ≤ 1024 | 37.1% | 1/42 | 50.0% | 1/42 |
| 0.5.5 | M=1–16 | 90.1% | 166/204 | 91.1% | 171/204 |
| 0.5.5 | M=32 | 86.7% | 10/17 | 87.7% | 10/17 |
| 0.5.5 | M=64 | 77.3% | 1/17 | 78.2% | 2/17 |
| 0.5.5 | M=128 | 47.9% | 0/17 | 87.5% | 12/17 |
| 0.5.5 | M ≥ 256 | 36.2% | 0/102 | 96.3% | 100/102 |

The first row per compiler covers the two narrow projections. Other rows cover the 17 wider projections. The [ideal roofline](README.md#roofline-definitions) assumes 640 GB/s and 383 dense FP8 TFLOP/s. The measured fused reference uses streaming bandwidth and a register loop that includes NVFP4 decode and K16 scaling. On 125 cases, reaching 85% of ideal would exceed this measured reference. On 14 small cases the 85% ideal budget is shorter than the [2.18 µs launch probe](launch.json).

### Qwen BA repeat check

The 0.5.5 catalog pass showed an unexpected slowdown on the unchanged Qwen BA projection (N=96, K=5120). At M=4096 the previous graph took 103.0 µs and the new graph took 108.2 µs. The paired ratio increased 5.18%. At M=8192 it increased 2.73%. Those measurements remain in the catalog.

The two checkouts produced byte-identical final assembly for this BA kernel on each compiler. We repeated the three-way comparison four times per card, alternating which of the two tuned graphs was captured first. The draft was always captured first and replay order was randomized. Each row summarizes two comparisons per GPU. All outputs matched. The size and direction of the difference varied between runs despite identical instructions. We could not attribute the original change to the new selector.

| FlyDSL | M | Capture order after draft | Median change | Range |
| --- | ---: | --- | ---: | ---: |
| 0.4.1 | 4096 | Previous first | -2.21% | -4.61% to +0.19% |
| 0.4.1 | 4096 | New first | -2.18% | -4.43% to +0.29% |
| 0.4.1 | 8192 | Previous first | -1.05% | -2.26% to +0.05% |
| 0.4.1 | 8192 | New first | -0.84% | -2.15% to +0.13% |
| 0.5.5 | 4096 | Previous first | -2.50% | -5.08% to +0.07% |
| 0.5.5 | 4096 | New first | -2.38% | -4.98% to +0.10% |
| 0.5.5 | 8192 | Previous first | -1.41% | -2.71% to -0.04% |
| 0.5.5 | 8192 | New first | -0.93% | -2.60% to +0.28% |

## Remaining latency gap

| FlyDSL | KV-A M | Current µs | Budget for 85% fused, µs | Still to save, µs |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 4096 | 357.87 | 271.19 | 86.68 |
| 0.4.1 | 8192 | 693.40 | 542.38 | 151.03 |
| 0.5.5 | 4096 | 349.83 | 271.19 | 78.64 |
| 0.5.5 | 8192 | 680.11 | 542.38 | 137.74 |

On FlyDSL 0.5.5 at M=8192, 85% of the fused reference allows 542.38 µs. In the [previous standalone measurements](pairs.md#where-tuning-still-matters), WMMA with prepared FP8 took 456.57 µs. If WMMA kept that speed, the budget would leave 85.81 µs for conversion and other costs that cannot overlap. Standalone conversion took 290.02 µs. These separate graphs have different cache states, so the subtraction gives a time budget. It cannot measure the overlap itself. The stricter 85% ideal target allows just 237.50 µs for the entire layer.

The five lowest measured efficiencies among wide M=64 projections on FlyDSL 0.5.5 are shown below.

| N | K | Current µs | Fused | Still to save for 85% fused, µs |
| ---: | ---: | ---: | ---: | ---: |
| 5120 | 2048 | 17.75 | 60.6% | 5.09 |
| 2048 | 8192 | 25.05 | 67.8% | 5.06 |
| 7168 | 5120 | 50.99 | 68.9% | 9.66 |
| 8192 | 3840 | 42.58 | 71.4% | 6.79 |
| 6144 | 4096 | 33.97 | 71.9% | 5.23 |

## Validation

* All catalog cases matched the previous layer output exactly on both compilers. The [captured graph checks](check_overlap.py) exercised 17 sizes with two different inputs each, including partial tiles, zero rows and small magnitudes. Every output matched the separate FP8 conversion and WMMA path. Full-output relative L2 error against FP32 stayed below 0.0017.
* The [ISA audit](audit.py) covered 86 converters or fused kernels and 106 WMMA kernels per compiler. All retained their previous resource counts. The mixed kernel used 207 VGPRs on 0.4.1 and 205 on 0.5.5 with 25,104 bytes of LDS. All 386 binaries had zero VGPR spills, SGPR spills, scratch instructions and private segment bytes.
* The vLLM checks covered 88 passing tests and 418 dynamic full-graph calls. On Qwen3-4B, 16 sequences of 256 tokens gave mean negative log likelihood 1.577625 with FlyDSL and 1.570515 with emulation, unchanged from the previous run. This smoke test exercises the shared WMMA code. The dedicated KV-A checks above cover the new schedule.

## Replay

Run `python dispatch.py --overlap` here to regenerate the CSV and tables on CPU. For GPU replay set `vllm` to the tuned checkout, `weights` to the [checkpoint directory](README.md#reproduce) and `run` to a fresh absolute directory per compiler. The [control patch](overlap-control.patch) builds a separate package for the previous kernels. The comparison calls those kernels directly.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/overlap-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
HIP_VISIBLE_DEVICES=0 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --retile --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs use `python dispatch.py --overlap --data "$run041" "$run055" --backend "$backend"`.

For the BA order check, use projection index 16 with `--total 19` and a separate output directory for each run. To reverse capture order in a disposable copy of [compare.py](compare.py), insert `cases[1:] = reversed(cases[1:])` immediately before `for case in cases:`. This keeps the draft first. The search archive stores the two assembly SHA-256 digests under `asm41` and `asm13`, and the additional timings under `ba41-0` through `ba13-1`.
