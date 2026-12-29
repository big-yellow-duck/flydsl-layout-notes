# Adaptive FP8 weight packing on gfx11

Pick one layout at weight load time and keep it for every M. The [fused kernel](adaptive.py) selects the dot or WMMA tile for each call. It reads the original BF16 activation shape and writes the logical output shape, including when N and K end inside a tile. A [rocprofv3 trace](results/launches.json) recorded one kernel per forward for all 45 combinations of matrix, workload and M checked.

The [gfx1151 selector and vLLM integration](../gfx1151/README.md) cover 24 distinct dense FP8 weight shapes from six checkpoints, with [Stage 3 tuning results](../gfx1151/results/README.md).

**The biggest gain came from which compute tile the padding enabled.** On a 5,130 × 5,100 crop, the best choice for the mixed sequence was ordinary rows padded to 5,248 × 5,120. That cost 2.70% over the logical byte count. The sequence ran 2.15× faster than rows padded to 5,136 × 5,104, the minimum supported by this implementation. The medium sequence on the same matrix preferred a panel transpose.

See the [panel width sweep](panel_k.md) for a controlled comparison of K32 through K512 at equal padding, including profiler counters and fresh workload replays.

The [Adaptive repack exercise](adaptive-repack/README.md) uses only N and K for preparation. Its [54-case comparison](adaptive-repack/timings.md) reuses the same buffers through M = 2048.

The [fixed-panel comparison](fixed.md) holds the decoder and compute presets constant to isolate the value of adapting the weight layout across layers.

The [rotation and scheduling study](rotation.md) keeps the 8 × 512 layout fixed and measures exact byte rotation, conversion overlap and 512-row weight reuse.

The [N-group experiment](wave_n.md) compares direct register decoding, wave-private LDS and shared activation panels, with a specialized output-projection launch.

The [profiler-guided strategy study](strategies.md) tests six more matmul optimizations and adds an optional QKVZ schedule for M = 17–32.

## Use a persistent matrix

For the [measured gfx1151 shapes](../gfx1151/README.md#what-actually-reaches-the-kernel),
use [prepare_tuned](tuned.py). It chooses a single packed weight layout at load
time and dispatches by the current number of token rows on every call. All
other shapes retain the fixed-panel policy.

```python
from tuned import matmul_fp8, prepare_tuned

weights = prepare_tuned(b)  # E4M3FN [N, K]
for x in batches:  # contiguous BF16 [M, K]
    y = matmul_fp8(x, weights, scales)  # FP32 scalar or per-channel scales
```

From this directory, pass the expected call counts by M to [prepare_adaptive](policy.py). Counts can also be positive relative frequencies. The example models 16 calls, half of them at M = 1.

```python
from adaptive import matmul_fp8
from policy import prepare_adaptive

counts = {1: 8, 8: 4, 32: 2, 64: 1, 256: 1}
weights = prepare_adaptive(b, counts)
print(weights.layout, weights.padded, weights.data.nbytes)

# All batches use this same buffer. M can change, including to an unseen size.
for x in batches:
    y = matmul_fp8(x, weights, scale)
```

Use contiguous finite E4M3FN or raw byte `b[N,K]`, contiguous 16-byte aligned BF16 `x[M,K]` and a contiguous FP32 scale on the same gfx11 GPU. The scale can be a scalar, `[1]`, `[N]` or `[N,1]`. An optional contiguous BF16 `out[M,N]` must be disjoint from inputs. Inputs and output require positive dimensions and signed 32-bit byte offsets. The launcher limits M to 65,535 × 16. Treat prepared weights as immutable. Already aligned rows may alias the checkpoint.

A `max_bytes=` argument caps **persistent weight storage**. The selector drops candidates beyond the cap and reports an error if even the minimum 16 × 16 rounding does not fit. At preparation time, the caller may still own the original matrix and a panel transpose can temporarily need a separate padded buffer. The pack retains only the chosen representation. No per-call repack, activation padding kernel, output slice or auxiliary GEMM is needed.

## Separate panel dimensions from padding

| Layout | Physical order inside each panel | Round N to | Round K to |
| --- | --- | ---: | ---: |
| `rows` | Entire row | 16 | 16 |
| `small` | 16 × 16 | 16 | 16 |
| `pitch` | Entire row | 16 | 128 |
| `aligned` | Entire row | 128 | 128 |
| `panel` | 128 × 64 | 128 | 64 |
| `wide` | 128 × 64 | 128 | 128 |
| `strip` | 16 × 128 | 16 | 128 |

The four axes of a prepared tensor are row group, K group, local row and local K. Physical panel dimensions can be smaller or larger than the compute tile. The FlyDSL B view splits the appropriate local or grid axis to map the same K16 vector to its owner. All paths use the finite [FP16 bridge](../format/forward.md) with the bias correction before the BF16 dot or WMMA.

For 5,130 × 5,100, minimum rounding leaves K = 5,104, divisible by 16 but not 32. The dispatcher uses the small `edge` kernel. Rounding to K = 5,120 permits K512 dot loads and the existing larger WMMA schedules. Rounding N to 5,248 also permits 128-channel blocks. At M = 64 the isolated [calibration](results/edge.json) measured 537 µs for minimum rows, 214 µs for aligned rows and 208 µs for panels with that same alignment. The large ratio to minimum rows includes the schedule change.

**Tail handling.** B receives zero bytes during preparation. The A buffer descriptor handles the last M tile. It cannot guard a read that crosses K into the next live row. The kernel uses a uniform branch for partial or wholly padded stages. It zeros the fragment, predicates complete eight-value copies and uses guarded 16-bit copies for any remaining BF16 values. Output predicates follow the dot or WMMA thread's actual channel coordinates. The scale descriptor covers only the original channels. [Tests](check.py) cover all eight BF16 vector remainders, guard storage, a NaN in the next activation row, signed FP8 codes, changed M, invalid frequencies and storage budgets.

## How selection works

The [calibration harness](bench.py) removes layouts with identical physical dimensions and order. With matching architecture, N, K and all requested M values in [profiles.json](profiles.json), the policy minimizes the sum of call counts times median forward latency. Within 2% of the lowest estimated cost, it prefers lower storage, then minimum rows, then measured latency. This tie rule is a selection heuristic. The validation test below uses a separate, stricter threshold.

For missing profiles, the shape rule considers up to 5% extra storage over the minimum 16 × 16 rounding, also respecting the caller's cap. It favors K alignment for decode, panels when most calls have 17–64 rows and aligned rows when larger tiles may benefit. This heuristic has limited validation. To measure a different shape, pass three representative same-shaped weight and scale pairs to the offline harness. Calibration holds the candidate buffers simultaneously and should run separately from serving.

```python
from bench import calibrate

profile = calibrate([(b0, s0), (b1, s1), (b2, s2)], sizes=[1, 32, 128])
weights = prepare_adaptive(b0, {1: 10, 32: 1, 128: 1}, profile=profile)
```

## Sequence results

The [replay](replay.py) used different timing seeds and activations from calibration. Each workload keeps the same weight buffer throughout its sequence, rotating through three layers at each call. Decode uses four M = 1 calls and one M = 8 call. Medium uses one each at M = 32 and 64. Mixed uses the 16 calls in the example above.

All times below are median µs per forward with preparation, compilation, allocation and graph capture excluded. Ratios are paired medians against `rows` with the same guarded kernel and FP16 bridge. For irregular crops the original W8A16 lesson cannot run on the logical dimensions directly. Only the uncropped output and QKV measurements have a direct original-dispatcher control.

| Matrix N × K | Workload | Chosen order | Extra bytes vs logical | Minimum rows µs | Chosen µs | Paired speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [5,130 × 5,100](results/edge.json) | decode | `pitch` | 0.51% | 164.1 | 119.8 | **1.371×** |
| [5,130 × 5,100](results/edge.json) | medium | `panel` | 2.70% | 399.0 | 177.7 | **2.240×** |
| [5,130 × 5,100](results/edge.json) | mixed | `aligned` | 2.70% | 353.8 | 163.7 | **2.154×** |
| [2,037 × 4,059](results/compact.json) | decode | `small` | 0.66% | 42.0 | 39.2 | 1.065× |
| [2,037 × 4,059](results/compact.json) | medium | `strip` | 1.46% | 86.3 | 74.0 | **1.185×** |
| [2,037 × 4,059](results/compact.json) | mixed | `strip` | 1.46% | 68.0 | 58.9 | **1.157×** |
| [257 × 1,981](results/narrow.json) | decode | `strip` | 9.42% | 14.9 | 6.7 | **2.244×** |
| [257 × 1,981](results/narrow.json) | medium | `strip` | 9.42% | 18.4 | 12.6 | **1.460×** |
| [257 × 1,981](results/narrow.json) | mixed | `strip` | 9.42% | 15.3 | 8.8 | **1.743×** |
| [5,120 × 6,144](results/out.json) | decode | `strip` | 0.00% | 149.8 | 144.3 | 1.038× |
| [5,120 × 6,144](results/out.json) | medium | `small` | 0.00% | 217.5 | 199.0 | **1.095×** |
| [5,120 × 6,144](results/out.json) | mixed | `strip` | 0.00% | 180.5 | 174.6 | 1.035× |
| [14,336 × 5,120](results/qkv.json) | decode | `rows` | 0.00% | 325.4 | 324.8 | 1.001× |
| [14,336 × 5,120](results/qkv.json) | medium | `panel` | 0.00% | 383.4 | 361.2 | **1.059×** |
| [14,336 × 5,120](results/qkv.json) | mixed | `rows` | 0.00% | 384.4 | 386.0 | 0.999× |

Bold ratios passed the [paired test](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/benchmark.py). All three seed medians must exceed 1.05× and the adjusted lower bound must exceed 1.02×. The [samples](results/replay.json) include all 11 rounds per seed, the conservative 30-comparison correction and the original-dispatcher controls. The medium mix beat the original dispatcher by **1.127× on output and 1.086× on QKV**. Neither decode nor mixed cleared that bar on those two aligned projections. Keep the original W8A16 dispatcher as the default.

A [separate 3,073 × 5,079 crop](results/unseen.json) was absent from the profile table. The shape rule picked `pitch`, `panel` and `aligned` respectively, with paired speedups of 1.068×, 1.252× and 1.205× over minimum rows. A single unseen matrix cannot establish general performance.

## Reproduce

From the repository root, run the checks with the pinned environment. Only `check.py` runs without the [cached checkpoint](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py). The other commands regenerate the profiles, raw timing samples or dispatch trace.

```bash
pixi run python experiments/fp8-w8a16-rdna3/adaptive/check.py
pixi run python experiments/fp8-w8a16-rdna3/adaptive/bench.py
pixi run python experiments/fp8-w8a16-rdna3/adaptive/replay.py
pixi run python experiments/fp8-w8a16-rdna3/adaptive/unseen.py
pixi run python experiments/fp8-w8a16-rdna3/adaptive/trace.py
```

Measured on Radeon 8060S gfx1151 with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The three irregular matrices are top-left crops of QKV, output and QKV respectively. The harness checks against FP32 matmul with FP32 scaling at `rtol=0.004` and `atol=0.0001`. One-hot tail tests require exact BF16 equality.

[FP8 experiments](../README.md) · [Decoder study](../format/forward.md) · [W8A16 lessons](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/README.md)
