# Adaptive repack

**How can one FP8 weight buffer serve both decode and prefill?** Select a physical panel from the weight shape `[N,K]` when loading the layer. Every call then reads that same buffer. The activation row count M can change the compute tile, while the order of the weight bytes stays fixed.

This experimental follow-up to [03 · Dispatch](../../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md) passed the numerical checks on all 54 lesson cases. Its paired median latency was lower in **54 of 54**, with a geometric mean speedup of 1.047×. It cleared the performance threshold in **14 of 54**. It remains outside the numbered progression. See the [paired results](timings.md) for all M values and the [solution](solution.py) for the complete standalone kernel.

## Trace a single byte

Take the output projection with N = 5120 and K = 6144. The selector chooses 32 rows and 512 bytes per row. First view the checkpoint as `[160,32,12,512]`. Swapping the two middle axes and copying once creates contiguous storage of shape `[160,12,32,512]`.

The weight at logical coordinate `(35,529)` belongs to panel `(1,1)` at local coordinate `(3,17)`. The packed index is `[1,1,3,17]`. The next byte in K is its neighbor. The next row within this panel begins 512 bytes after the current row. Moving to the next K panel of the same row advances by 32 × 512 bytes.

At M = 1, the dot kernel gives one channel to a wave. Its 32 lanes each read 16 consecutive codes, together covering that 512-byte span. At M = 256, a WMMA wave stages eight rows of 64 codes each. The FlyDSL view in `_panels` splits the K index into eight parts inside each physical panel. The global copy and LDS store assign each K16 vector to the same owner. Only the address calculation changes. Each launch converts FP8 to BF16 in registers, accumulates in FP32, applies the original scale and writes BF16 output.

## Choose once

`_padded_shape` rounds both dimensions to multiples of 16. It tries K128 alignment first and then N128, allowing at most 5% more bytes than the minimum rounded matrix. This limits optional padding even for small layers. The 5% budget is a heuristic. Padding is zero, activation loads guard partial K vectors, and stores guard logical N.

| Shape condition in order | Panel rows | Panel width |
| --- | ---: | ---: |
| Padded K divisible by 1024 | 32 if N ≤ K and padded N is divisible by 32, otherwise 8 | 512 |
| Padded K divisible by 64 | 32 if padded N is divisible by 32, otherwise 16 | 64 |
| Remaining shapes | 16 | 16 |

The dot kernel unrolls two K512 steps, explaining the 1024 condition. A K of 4608 is divisible by 512 and takes the second branch. A logical K of 5100 can round to 5120 and take the first. The panel choice has no call frequency, runtime search, saved timing table or M input.

```python
from solution import matmul_fp8, prepare_once

weights = prepare_once(b)
for x in batches:
    y = matmul_fp8(x, weights, scales)
```

Use a contiguous finite E4M3FN matrix or its raw bytes, a contiguous aligned BF16 activation matrix and a contiguous FP32 scalar or per-channel multiplier on the same gfx11 GPU. The result has shape `[M,N]`. The optional BF16 `out=` buffer must be disjoint from inputs. The packed object owns the weight bytes, so a caller can release its original checkpoint tensor after preparation. A partial panel may need temporary padded storage during preparation. Prepared data should remain immutable.

## How the rule was selected

The [first screen](../once.py) compared eleven layouts against lesson 03 with the same launch presets. For output at M = 256, even the best layout lost. The [tile screen](../once_tiles.py) held the weight bytes fixed and varied the launch. Switching the 256-row WMMA tile from padded LDS to swizzled LDS and staggering by 64 K positions recovered that loss. The final comparison measures the combination of panel order, the finite FP16 conversion path and this tile change.

The second screen tested five flat packs and six two-level packs. The latter subdivide a 128 × 512 panel into smaller panels. For each candidate, take the smallest ratio of baseline to candidate median latency over nine M values and all projections in a shape family. Choose the highest minimum. Each short screen used six interleaved rounds. The [selection table](timings.md#initial-panel-selection) shows how close the choices were. N ≤ K had one training projection and N > K had two. These data support a heuristic for this device.

The [output](../results/once/out-nested.json), [QKV](../results/once/qkv-nested.json) and [QKVZ](../results/once/qkvz-nested.json) screens led to 32 × 512, 16 × 512 and 16 × 512 respectively. In the first [QKV](../results/once/first/qkv-test.json) and [QKVZ](../results/once/first/qkvz-test.json) validation, the wider projections lost about 0.6–0.7% at M = 12 and 16. Changing the [QKV](../results/once/qkv-16x512-split.json) and [QKVZ](../results/once/qkvz-16x512-split.json) split-K configurations gave no consistent remedy.

A follow-up varied panel heights at widths 256 and 512. Eight rows at width 512 fit 4 KiB. Two such panels supply the sixteen output channels in a split-K block. On a second screen across all 18 M values, this pack raised the worst paired median to 1.005× on [QKV](../results/once/qkv-eight.json) and 1.002× on [QKVZ](../results/once/qkvz-eight.json). The final rule therefore uses eight rows for these projections. Each of the three full projections takes exactly one byte per logical weight. The smaller-width branches cover shapes where the dot kernel is unavailable.

## Benchmark

The [harness](../once.py) runs the standalone solution and lesson 03 on Radeon 8060S gfx1151 with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The [checkpoint loader](../../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py) reads three layers per shape. Each matrix is prepared once before capture. The harness checks reconstruction and the address of the retained buffer across all M. Separate replay checks vary activations, flip the weight signs and halve scales to verify that captured inputs remain live. Every output is checked against scaled FP32 matmul with relative tolerance 0.004 and absolute tolerance 0.0001, with guard rows.

Only fused forward graphs are timed. The three fresh seeds each run eleven interleaved rounds, with three graph replays through M = 64, two through M = 256 and one above. A win requires each seed median above 1.05× and the corrected lower bound above 1.02×. The 54 lesson cases and 12 additional cases form separate comparisons. The additional shapes are K projection `[1024,5120]`, Z projection `[6144,5120]`, output cropped to `[5120,4864]` and K projection cropped to `[1024,1552]`.

See [all paired medians and raw samples](timings.md) for the final validation with seeds 2861, 5507 and 9133. The solution hash in each timing file ties the measurements to the tested code. The offline screens and the earlier 16-row results are excluded from the final counts.

See the [fixed-panel comparison](../fixed.md) to isolate how much the N and K rule contributes when the decoder and launch presets stay the same.

## Practice

In [practice.py](practice.py), complete the row rule for K512 and the transpose that moves the K panel index ahead of the local row. Keep the K16 vectors intact. The checker reuses each buffer for five M values, checks one-hot projections with channel scales, verifies padding and checks output guards.

Run from the repository root. The standalone exercises use generated inputs. The measurement scripts require the cached checkpoint.

```bash
dir=experiments/fp8-w8a16-rdna3/adaptive
pixi run --locked python "$dir/adaptive-repack/solution.py"
pixi run --locked python "$dir/adaptive-repack/practice.py"
pixi run --locked python "$dir/once.py"
pixi run --locked python "$dir/once_tiles.py"
pixi run --locked python "$dir/once.py" --nested
pixi run --locked python "$dir/once.py" --validate
pixi run --locked python "$dir/once.py" --additional
pixi run --locked python "$dir/once.py" --short --cases qkv qkvz
pixi run --locked python "$dir/once.py" --eight --cases qkv qkvz
pixi run --locked python "$dir/once_report.py"
```

## Revision

Why can a projection packed at K512 still run a K64 WMMA stage without a second copy of its weights?

<details>
<summary>Answer</summary>

A physical panel sets the strides in memory. A compute stage selects a subrange of those coordinates. A K64 stage selects one eighth of the K512 row, and the next stage can advance by 64 bytes until it crosses the panel boundary. The tiled copy uses the mapped strides for each lane.

</details>
