# Profiling FP8 W8A16 schedules on gfx1151

**The shared-LDS control in the hybrid experiment produced the most useful launch.** On the Radeon 8060S, it won at every M from 17 through 32 on the 16384 × 5120 QKVZ projection. The [optional dispatcher](tuned.py) uses that launch only there. It inherits the [N-group output projection](wave_n.md) and all other schedules from [grouped.py](grouped.py).

```python
from tuned import matmul_fp8, prepare_shared

w = prepare_shared(b)
for x in batches:
    y = matmul_fp8(x, w, scales)
```

Preparation keeps ordinary E4M3FN bytes in padded 8 × 512 panels. N and K determine the packing. All M values reuse one allocation. The [kernel](adaptive.py) selects the compute tile at launch, accumulates in FP32 and applies the scale once before the BF16 store.

For the newer gfx1151 selector, see the [model projection benchmarks](../gfx1151/README.md). Use `prepare_shared` to repeat this fixed-panel experiment.

## Confirming the shared tile

The first signal came at M = 32 on [QKVZ](results/strategies/test-refined-qkvz.json), using a tile selected on QKV. We compared K64 and K128 at M = 17, 24 and 32, then replayed K64 at **every** integer in the range with new seeds. Ratios above one favor K64. Each table entry is a geometric mean of per-M paired median speedups.

| Projection | Over grouped | Min–max | Wins | Over lesson 03 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| [QKVZ](results/strategies/range-qkvz.json) | 1.093× | 1.063–1.126× | 16/16 | 1.138× | 16/16 |
| [QKV](results/strategies/range-qkv.json) | 1.088× | 1.040–1.158× | 12/16 | 1.137× | 16/16 |

QKV fell short of the threshold against grouped at M = 18, 19, 20 and 24. [Output](results/strategies/shared-out.json) had zero clear wins against grouped at the three sampled sizes. Both keep their existing schedules. At M = 32, QKVZ median latency was 451.2 µs for lesson 03, 436.7 µs for grouped and 388.9 µs for K64. The ratios use paired rounds, so they can differ from ratios of these medians.

**Ownership.** A 32 × 16 block has four waves, each owning every fourth K64 panel. Each wave stages a 32 × 64 A panel and a 16 × 64 decoded B panel in swizzled LDS. Its WMMA tiled copies consume four K16 steps. The four FP32 partial tiles use 8 KiB in addition to 24 KiB for the operands. Split zero reduces and stores the tile after the barrier.

The [M = 32 profile](results/strategies/counters-shared.json) gives a useful comparison. The previous QKVZ tile uses two M waves, no split and 13 KiB of LDS. The K64 tile issued 2.978 million LDS instructions against 3.604 million for that tile. Both used 248 VGPRs and zero scratch. Holding four splits fixed, doubling the stage to K128 raised LDS from 32 to 56 KiB with similar load counts. [K128](results/strategies/shared-qkvz.json) had no decisive win against grouped. These counters describe the trade-offs. They do not isolate a single cause.

## Six strategies

[Launch configurations](strategies.py) change one mechanism against a matched tile where possible. A second comparison always uses the actual grouped dispatcher. For example, a hybrid can improve a particular shared tile while trailing the dispatcher. The first five rows below use [aligned finalists](validate_strategies.py) on output, QKV and QKVZ. Each refined row uses a [second sweep](refine_strategies.py) with its own M set.

| Strategy | M | Cases | Over grouped | Wins |
| --- | --- | ---: | ---: | ---: |
| Independent A and B cache modifiers | 4, 16, 64, 128, 512 | 15 | 1.002× | 0 |
| Outer K unroll by 2 or 4 | 4, 16, 64, 128, 512 | 15 | 0.961× | 0 |
| Packed register prefetch | 16, 32, 64 | 9 | 0.770× | 0 |
| A or B in registers, peer in LDS | 16, 32, 64, 128, 512 | 15 | 0.854× | 0 |
| Inter-block split K | 16, 32, 64 | 9 | 0.609× | 0 |
| Refined packed prefetch | 16, 32, 64 | 9 | 0.796× | 0 |
| Refined hybrid | 16, 32, 64, 512 | 12 | 0.914× | 0 |

**Mixed-width tail loads** cover a separate problem. The A copy keeps full 128-bit vectors, then consumes the remaining BF16 values in groups of at most two or four, down to one. B padding stays zero. We cropped output and QKV to leave 3, 6 or 7 values after the last complete vector, testing M = 4, 32, 64 and 256. Lesson 03 cannot directly consume these shapes.

| BF16 remainder | Width 2 over scalar | Wins / losses in 8 | Width 4 over scalar | Wins / losses in 8 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.942× | 0 / 2 | 0.940× | 0 / 2 |
| 6 | 1.042× | 2 / 0 | 0.944× | 2 / 1 |
| 7 | 0.819× | 1 / 5 | 0.812× | 0 / 4 |

On the [K = 6142 output crop](results/strategies/test-edge6-out.json), width two gained 1.197× at M = 32 and 1.128× at M = 64. The [K = 6143 crop](results/strategies/test-edge7-out.json) regressed at both sizes. The actual output projection has K = 6144. The dispatcher keeps the scalar tail.

## How profiling changed the experiments

[Initial counters](results/strategies/counters.json) and [follow-up counters](results/strategies/counters-refined.json) were collected separately from timings. The table uses output at M = 512. Load counts are millions of SQ_INSTS_TEX_LOAD instructions. External reads estimate MiB from GL2C_EA_RDREQ counts weighted by request size.

| Tile | VGPRs | Scratch bytes | LDS KiB | Loads | External reads MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grouped | 256 | 12 | 48 | 0.615 | 46.9 |
| A in registers, K32 | 256 | 636 | 8 | 2.090 | 2931.3 |
| B in registers, K32 | 232 | 0 | 16 | 1.475 | 159.8 |
| A in registers, eight M waves, K32 | 184 | 0 | 8 | 2.213 | 66.2 |
| One A fragment per K16 step | 224 | 0 | 16 | 2.090 | 69.8 |

* **Register pressure.** The full A stage spilled heavily. We halved the rows per wave, tried one and two LDS slots, and used K8 weight loads for the 256 × 128 × 32 tile. Loading A one K16 fragment at a time also eliminated reported scratch. It still issued 3.4× as many load instructions as grouped. The best [per-step output variant](results/strategies/step-out.json) reached 0.825× at M = 512.
* **Repeated decoding.** Direct B at K32 issued 61.0 million VALU instructions against 11.8 million for grouped. We tried a single M wave with two or four N waves to avoid repeating B conversion across M waves. For direct prefetch we varied stage length, primed packed B or both operands, and drained the final fragment without another load. Refined prefetch won four of nine comparisons against its matching direct tile.
* **Split traffic.** Each grid partition writes its FP32 partials and updates an acquire-release counter per output owner. The last arrival reduces in split order, stores the result and resets the counter. The workspace belongs to one stream. At QKV M = 64, the N32 four-split grid path removed 32 KiB of LDS and raised estimated external reads from 73.8 to 440.9 MiB against the matching in-block tile.
* **Cache and unroll.** On output M = 512, modifier 2 on B raised estimated reads to 77.8 MiB. Unroll by two raised reported scratch from 12 to 32 bytes. The normal loop and default hints remain in use.

## Measurement and reproduction

The [recordings](results/strategies) contain the complete tiles, device and software versions, individual timing samples and counter passes. We screened 362 trials with six interleaved rounds each. QKVZ used the aligned QKV choices unchanged during finalist validation. Three layers rotate per replay. Each validation uses three seeds and 11 shuffled or reversed rounds per seed. A win requires every seed median above 1.05× and a corrected lower bound above 1.02× using a budget of 4,096 directional comparisons for this study. The [report](strategy_report.py) recomputes 1,012 directional comparisons and checks the LDS allocation against 146 profiled cases.

Timings cover the fused forward including all partial writes, reductions and counter resets. They exclude weight packing, workspace allocation, compilation and graph capture. Outputs are checked against FP32 matmul and scaling with relative tolerance 0.004 and absolute tolerance 0.0001. The [strategy checks](check_strategies.py) also exercise one-hot ownership, guard storage, poisoned rows, split counter reuse and schedule boundaries.

These experiments cover subsets of the workload. They stay outside the numbered progression. Run from the repository root with the [checkpoint snapshot](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py) available. The timing and profile scripts overwrite corresponding records.

```bash
a=experiments/fp8-w8a16-rdna3/adaptive
pixi run --locked python "$a/check_strategies.py"
pixi run --locked python "$a/strategies.py" cache unroll prefetch edge
pixi run --locked python "$a/profile_strategies.py"
pixi run --locked python "$a/strategies.py" hybrid grid
pixi run --locked python "$a/validate_strategies.py"
pixi run --locked python "$a/refine_strategies.py"
pixi run --locked python "$a/validate_strategies.py" --edge --cases out qkv
pixi run --locked python "$a/profile_strategies.py" --refined
pixi run --locked python "$a/refine_strategies.py" --per-step
pixi run --locked python "$a/validate_strategies.py" --refined
pixi run --locked python "$a/check_shared_tile.py"
pixi run --locked python "$a/profile_strategies.py" --shared
pixi run --locked python "$a/strategy_report.py"
```
