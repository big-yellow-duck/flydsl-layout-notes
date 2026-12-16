# R9700 · Two buffers for KV-A prefill

To reproduce this version from the [next selector](hints.md), apply [hints-control.patch](hints-control.patch) in a copy of the `rdna4` directory.

[Timing tables](reuse-tables.md) · [89-size CSV](gfx1201-vllm-reuse.csv) · [Paired samples and ISA](gfx1201-vllm-reuse.json.gz) · [Eight-wave selector and full catalog](mixed.md)

The [eight-wave schedule](mixed.md) converts the first chunk of input before it starts overlapping projection and conversion. That initial allocation stayed live until the layer returned. Now it uses the same allocation as the third chunk, and the second chunk shares its buffer with the fourth. Each launch reads one buffer and writes the other. A projection finishes reading a chunk before the next launch can overwrite it on the same stream.

### Combined performance

These HIP graph timings compare the final selector, including buffer reuse, directly with the [four-wave implementation](midrows.md) and the initial PR on the same GPU. They measure conversion from BF16, NVFP4 decoding, group scaling, projection and BF16 output for N=576, K=7168. Each comparison rotates 58 weights for 13 paired rounds. Percentage changes use the median of paired ratios.

| FlyDSL | M | Graph µs | Change vs four waves | Change vs draft | Ideal | Fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 2048 | 185.23 → 181.42 | -2.03% | -17.71% | 29.3% | 62.2% → 63.5% |
| 0.4.1 | 4096 | 344.05 → 338.65 | -1.65% | -16.11% | 30.3% | 67.0% → 68.1% |
| 0.4.1 | 8192 | 661.23 → 615.02 | -7.06% | -23.01% | 32.8% | 69.7% → 75.0% |
| 0.5.5 | 2048 | 183.49 → 180.08 | -1.83% | -15.95% | 29.5% | 62.8% → 64.0% |
| 0.5.5 | 4096 | 338.99 → 333.42 | -1.67% | -16.34% | 30.8% | 68.0% → 69.1% |
| 0.5.5 | 8192 | 652.40 → 609.12 | -6.63% | -22.82% | 33.1% | 70.7% → 75.7% |

## Additional workspace trials

Six new inputs for each size on GPU 1. These results are separate from the 89-size comparison.

| FlyDSL | M | Faster / trials | Median paired change |
| --- | ---: | ---: | ---: |
| 0.4.1 | 4096 | 6/6 | -0.18% |
| 0.4.1 | 4608 | 4/6 | -0.15% |
| 0.4.1 | 8192 | 6/6 | -0.48% |
| 0.4.1 | 8193 | 5/6 | -0.16% |
| 0.5.5 | 4096 | 6/6 | -0.24% |
| 0.5.5 | 4608 | 4/6 | -0.22% |
| 0.5.5 | 8192 | 6/6 | -0.21% |
| 0.5.5 | 8193 | 6/6 | -0.37% |

The [full 399-case comparison](mixed-tables.md) uses the eight-wave schedule with separate storage for the first chunk. The final comparison reran the 21 KV-A cases per compiler. The other 378 cases never use this workspace. The [roofline definitions](README.md#roofline-definitions) use both hardware peak and measured fused throughput.

### Temporary storage

Each row needs 7168 bytes of FP8 activations and one FP32 scale. For each buffer, allocate enough rows for its largest chunk. At M=8192 the chunks contain 1536, 1792, 1792, 1792 and 1280 rows. Both buffers therefore need 1792 rows. The first conversion writes only the first 1536 rows of buffer 0.

| M | Four waves | Eight waves | Eight waves with reuse | Peak including output, before → after reuse |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 14.01 MiB | 14.01 MiB | 14.01 MiB | 16.26 → 16.26 MiB |
| 4096 | 28.02 MiB | 28.02 MiB | 21.01 MiB | 32.52 → 25.51 MiB |
| 8192 | 31.52 MiB | 35.02 MiB | 24.51 MiB | 44.52 → 33.51 MiB |

Across the 297,898 row counts from 1696 through 299,593, the maximum temporary allocation fell from 36.77 to 24.51 MiB. All 296,009 cases with at least three chunks need less temporary storage than the separate initial allocation. The remaining cases use two chunks and the same amount of storage. This enumeration checks workspace sizes on the CPU. GPU measurements extend through M=32768.

### Effect of reuse alone

These measurements hold the workgroup tile, chunk sizes and number of launches fixed. Each version used 179 trials across 89 sizes, including 30 sizes checked on both GPUs in both capture orders. Every trial checked the complete final output bit for bit. Both compilers had lower peak allocations on all 52 multi-chunk sizes.

| FlyDSL | Storage | Faster / tested | Geomean time change | Worst change | Max workspace MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Reused | 40/52 | -0.21% | +0.61% | 36.77 → 24.51 |
| 0.4.1 | Two chunks | 13/37 | +0.06% | +0.43% | 24.51 → 24.51 |
| 0.5.5 | Reused | 46/52 | -0.35% | +0.28% | 36.77 → 24.51 |
| 0.5.5 | Two chunks | 23/37 | +0.00% | +0.54% | 24.51 → 24.51 |

Reusing the first allocation saves up to 12.26 MiB. Its timing effect is small. The largest increase was 0.61% at M=4608 on 0.4.1, measured in a single trial. In six additional trials on GPU 1 using new inputs and both capture orders, M=4608 was faster in four of six trials on each compiler. The median change was −0.15% on 0.4.1 and −0.22% on 0.5.5. The [additional trials](reuse-tables.md#additional-workspace-trials) are excluded from the original averages. Eager execution showed mixed results, including a 0.44% increase at M=8192 on 0.4.1.

### Validation and reproduction

Both compilers passed 104 captured output comparisons at 52 sizes against separate FP8 conversion and WMMA. The three mixed kernels had identical register, LDS and spill counts before and after buffer reuse. All 21 KV-A catalog cases retained their previous sampled errors. The two-buffer checkout passed 107 focused vLLM tests and 630 dynamic full-graph calls. The 16-sample Qwen3-4B smoke check gave the same negative log likelihood as the preceding run, 1.57762 with FlyDSL and 1.57051 with emulation.

Run `python reuse.py` in this directory to check the archived data and regenerate the tables. For live runs, use the [same setup](mixed.md#reproduce) and separate absolute paths for each compiler. Set `backend` to the NVFP4 directory in the tuned checkout. Create two control directories, one for each comparison. The [first patch](reuse-control.patch) recovers the version with a separate initial buffer. Applying [mixed-control.patch](mixed-control.patch) next recovers the four-wave comparison. The last patch sequence builds the original PR control from a copy of those four-wave files.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous" "$run/four/previous" "$run/draft"
cp "$backend"/rdna4/{activation,config,wmma,__init__}.py "$run/previous/"
patch_file="$PWD/reuse-control.patch"
(cd "$run/previous" && git apply --no-index "$patch_file")
cp "$run"/previous/*.py "$run/four/previous/"
patch_file="$PWD/mixed-control.patch"
(cd "$run/four/previous" && git apply --no-index "$patch_file")
cp "$run/four"/previous/*.py "$run/draft/"
for patch in midrows-control rowwaves-control grid-control ba-control kva-control interleave-control reciprocal-control chunks-control vectors-control overlap-control pairs-control counters-control streaming-control panels-control striped-control narrow-control prefill-control geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=1 python check_overlap.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python repeat_mixed.py "$weights" "$run" --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
HIP_VISIBLE_DEVICES=1 python repeat_mixed.py "$weights" "$run" --index 1 --confirm
HIP_VISIBLE_DEVICES=1 python eager_mixed.py "$weights" "$run"
PYTHONPATH="$run/four:$PYTHONPATH" HIP_VISIBLE_DEVICES=0 python compare.py "$weights" "$run" --retile --index 0 --total 19
```

After both runs, use `python reuse.py --data "$run041" "$run055" --backend "$backend"` to archive the new samples.
