# Choosing the FP8 panel width along K

**Try a 512-byte panel for decode when the padded K enables the dot kernel.** On the Radeon 8060S (gfx1151), changing only the width from 128 to 512 at 32 rows improved the decode sequence by 1.170× for output and 1.182× for QKV. The advantage over the previous adaptive selector was much smaller. Neither the divisibility rule nor the calibrated choice cleared the promotion threshold against that selector on any of the 18 workload tests.

## The rule and its control

[select_panel](policy.py) picks 32 × 128 for logical K divisible by 512, then 32 × 64 for multiples of 256, then 64 × 64 otherwise. [The sweep](panel_sweep.py) holds the padded N, padded K, launch preset and decoder fixed within each comparison. It tries 32 and 64 rows with widths 32, 64, 128, 256 and 512 wherever they fit the same physical extent. Controls include ordinary rows, 128 × 64 and 16 × 128. K = 5100 uses rows padded to 5120 for a fair comparison.

The table shows median microseconds per fused forward at M = 1. Each link includes all seven M values. A dash means the width required extra padding.

| Logical N × K | Kernel | Rows | Rule | Rule µs | 32 × 64 | 32 × 128 | 32 × 512 |
|---|---|---:|---|---:|---:|---:|---:|
| [5120 × 6144](results/panel_k/out.json) | dot4 | 148.2 | 32 × 128 | 164.7 | 146.6 | 164.7 | 139.2 |
| [5120 × 4608](results/panel_k/k512.json) | split16 | 109.1 | 32 × 128 | 110.5 | 105.8 | 110.5 | 108.6 |
| [5120 × 4864](results/panel_k/k256.json) | thin | 125.6 | 32 × 64 | 121.3 | 121.3 | 121.8 | — |
| [5120 × 4992](results/panel_k/other.json) | thin | 130.5 | 64 × 64 | 123.7 | 124.2 | 124.9 | — |
| [5120 × 5100](results/panel_k/tail.json) | dot4 | 122.2 | 64 × 64 | 139.7 | 122.9 | 136.0 | 117.6 |
| [14336 × 5120](results/panel_k/qkv.json) | dot4 | 325.2 | 32 × 128 | 372.0 | 330.4 | 372.0 | 314.4 |

The four middle rows are K crops of the output projection. K = 4608 divides into nine 512-byte chunks. The [dispatcher](adaptive.py) requires **padded K divisible by 1024** for dot at M ≤ 8, so this case uses WMMA. K = 5100 rounds up to 5120 under the rule and uses dot even though the logical K fails both divisibility tests.

Across M = 1, 8, 16, 32, 64, 128 and 256, the rule had 7 clear wins and 6 clear losses against matched rows in 42 comparisons. The geometric mean of paired speedups was 0.998×. At fixed panel N = 32, width 512 beat width 128 decisively in all six dot cases and in none of the 22 eligible WMMA cases. For output at M = 256, width 64 took 514.9 µs, width 128 took 556.0 µs and width 512 took 539.6 µs.

## What becomes contiguous

Each lane loads 16 consecutive FP8 bytes. In the dot kernel, a wave covers one row of 512 bytes. With 32 × 128 panels the four 128-byte spans begin at offsets 0, 4096, 8192 and 12288 within the first panel group. With 32 × 512 they start at 0, 128, 256 and 384. Both touch four aligned 128-byte lines. Successive dot iterations for a given row still advance by 16 KiB in the 32 × 512 layout. Row-major storage already has contiguous K across iterations.

WMMA waves instead cover four rows of 128 bytes or eight rows of 64 bytes in these launches. A matching width puts that wave's 512 bytes together. Timing also depends on the access pattern across waves and iterations.

[rocprofv3 samples](results/panel_k/counters.json) show median read request volumes in MiB. Each pair lists GL1 to GL2 reads followed by external reads from GL2. These counters cover the whole dispatch, including activations and scales. The three repeated launches per configuration ran separately from timing.

| Projection and M | Stage K | 32 × 64 | 32 × 128 | 32 × 512 |
|---|---:|---:|---:|---:|
| Output 1 | 512 | 32.24 / 30.18 | 30.34 / 30.06 | 30.38 / 30.06 |
| QKV 1 | 512 | 70.96 / 70.05 | 70.73 / 70.09 | 70.85 / 70.09 |
| QKV 32 | 128 | 78.95 / 72.17 | 78.74 / 72.25 | 90.40 / 72.61 |
| QKV 256 | 64 | 307.99 / 86.41 | 369.39 / 99.87 | 367.30 / 103.43 |

At M = 1, width 512 and width 128 had equal vector load instruction counts, 104 VGPRs and zero scratch. The counters show essentially unchanged external read volume. They cannot establish the cause of the latency change. At QKV M = 256, width 64 reduced external requests by 13.5% compared with width 128, while latency fell only 1.8%.

## One pack for changing M

[Fresh sequence replay](results/panel_k/replay.json) uses one fixed representation per layer for the entire [call mix](policy.py). Values are median µs per forward. Calibration minimizes expected time for that mix with the existing 2% storage tie break. Each candidate uses the same three rotating layers, activations and output buffers.

| Projection | Mix | Previous adaptive | Rule | 32 × 512 | Calibrated pack | Calibrated µs |
|---|---|---:|---:|---:|---|---:|
| Output | Decode | 144.0 | 164.8 | 140.7 | 64 × 512 | 139.7 |
| Output | Medium | 204.9 | 207.7 | 204.9 | 16 × 128 | 203.3 |
| Output | Mixed | 173.3 | 188.1 | 170.9 | 64 × 512 | 169.9 |
| QKV | Decode | 324.6 | 373.3 | 315.8 | 64 × 512 | 313.8 |
| QKV | Medium | 374.0 | 373.4 | 388.1 | 32 × 128 | 373.4 |
| QKV | Mixed | 383.2 | 416.3 | 377.9 | Rows | 383.2 |

The [paired test](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/benchmark.py) requires each seed median above 1.05× and a corrected lower bound above 1.02×. The sweep budgets 336 directional comparisons and replay budgets 108. Speedups use paired ratios. Ratios of the tabulated medians can differ slightly.

## Try it

From this directory, choose a single preparation method. The default profiles remain unchanged.

```python
import json
from adaptive import matmul_fp8, prepare
from panel_sweep import RESULTS
from policy import prepare_adaptive, prepare_panel

# Use output projection weights with shape [5120, 6144] on gfx1151.
profile = json.loads((RESULTS / "out.json").read_text())
weights = prepare_adaptive(b, {1: 4, 8: 1}, profile=profile)
# For the divisibility rule use prepare_panel(b).
# For a fixed width use prepare(b, "32x512").
y = matmul_fp8(x, weights, scale)
```

From the repository root, use the [cached checkpoint](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py) for the sweep, replay and profiler. The report reads saved data. Preparation and graph capture are excluded from timing. All 504 sweep entries were checked against scaled FP32 references with output guards. Each timing used three seeds and 11 interleaved rounds per seed.

```bash
dir=experiments/fp8-w8a16-rdna3/adaptive
pixi run --locked python "$dir/check.py"
pixi run --locked python "$dir/panel_sweep.py"
pixi run --locked python "$dir/panel_replay.py"
pixi run --locked python "$dir/profile_panels.py"
pixi run --locked python "$dir/panel_report.py"
```
