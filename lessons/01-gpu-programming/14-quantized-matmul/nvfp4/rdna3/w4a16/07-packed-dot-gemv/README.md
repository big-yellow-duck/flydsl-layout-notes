# 07 · Packed BF16 pair dots for small M

A single activation row uses just one row of a 16-row WMMA tile. The gfx1151 packed-dot kernel accumulates only the active rows. It shares each decoded weight pair across those rows.

## Match the two operands

[WMMA lesson 06](../06-repacked-weights/README.md) and [format lesson 06](../../format/06-repacked-weights/README.md) use the same split-nibble layout. [Format lesson 07](../../format/07-dequant-lookup/README.md) prepares the scaled lookup tables used here. The repacker transforms checkpoint bytes `10 32 54 76` into `40 51 62 73` in hex. Low nibbles carry K0–K3 and high nibbles carry K4–K7. This rearrangement happens once when preparing a layer.

The fused kernel loads eight bytes and a scale for each K16 group. The scale indexes one 16-byte row in the BF16 table. For each K8 word, `_decode_word` selects the magnitude bytes, applies the signs and assembles four BF16 pairs.

| Register | K positions | Activation pair index |
| --- | --- | ---: |
| `w0` | 0, 1 | 0 |
| `w1` | 4, 5 | 2 |
| `w2` | 2, 3 | 1 |
| `w3` | 6, 7 | 3 |

`pack_a_pairs` reads activation pairs in order `0, 2, 1, 3`. Each dot consumes the decoded pair directly without another weight shuffle. Add eight to the K positions for the second word. Both words use the same table row.

The kernel applies `v_dot2_f32_bf16` to each pair and accumulates FP32. Every
row in the tile uses the same decoded pairs with its own activation pairs and
accumulators. After the K loop, lanes combine partials with wave shuffles. A
workgroup that assigns several waves to the same columns combines those
partial sums through one FP32 LDS exchange, then writes BF16 output.

## Load register fragments with tiled copies

The kernel defines the activation, weight, scale, palette and output views
inline with `fx.make_view`. As in lesson 06, the packed and scale views share
the channel and K16 axes. Each dot load takes one group, so the last axis
holds eight weight bytes or one scale byte. `flat_divide` creates the copy and output tiles
from those views. A's tiled copy uses the K lane as its thread slice. The
weight and scale plans share the same slice. For example, with 16 K lanes,
local column 2 and lane group 3 select slice 35.

```python
copy_lane = fx.get_scalar(fx.crd2idx((local_column, lane_group, 0), b_thread_layout))
weight_thread_copy = weight_plan.get_slice(copy_lane)
scale_thread_copy = scale_plan.get_slice(copy_lane)
```

Each plan uses `make_layout_tv` and `make_tiled_copy` to partition
the source, then `retile` to write directly into register fragments.
`compute_chunk` uses those fragments for the palette lookup, decode and dot.
With at least five four-row M tiles, A's bounded descriptor supplies zeros for
inactive rows and C's descriptor drops writes beyond the last row. Shorter
grids predicate inactive rows. K and N tails also need predicates where a load
or store could cross into the next row.

The one-dimensional grid maps each block to an M × N tile with `fx.idx2crd`. Waves cover columns first, then split K within the same workgroup. Only the cross-wave reduction needs LDS.

The common eight-column tile uses four wave32s and 512 K elements per stage.
With `lanes_per_column=4`, each wave has eight groups of four lanes, one group
per output column. All four waves cooperate across K, giving each column
16 K lanes. A stage has 32 K16 groups, so each lane processes two groups per
stage.

The lesson applies the dot schedules for a 20-CU gfx1151 and stays on dot for every example. For the 108 [recorded small-batch cases](../results/gfx1151-vllm-pr-ready.json.gz) where vLLM selected dot, the schedules and BF16 outputs matched production bit for bit with seeded inputs.

## Practice

In [practice.py](practice.py), complete `_dot_bf16_pair`. The supplied
bitcasts turn packed 32-bit registers into `vector<2xbf16>` operands. Call
the ROCDL BF16 pair-dot operation with the FP32 accumulator and wrap its
result. Set `EXERCISE_COMPLETE` to `True` to run the GPU checks.

~~~bash
nv=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run --locked python "$nv/07-packed-dot-gemv/practice.py"
pixi run --locked python "$nv/07-packed-dot-gemv/solution.py"
pixi run --locked python "$nv/07-packed-dot-gemv/solution.py" --benchmark 4 5120 17408
~~~

The completed exercise checks nine shapes and three HIP graph replays with changing inputs. The benchmark rotates at least 64 MiB of prepared weights. It reports synchronized wall-clock time per matmul, including graph replay overhead, over nine rounds of eight replays. Preparation and compilation happen before timing.

<details>
<summary>Historical timings for the earlier checkpoint-order kernel</summary>

These results predate the split-nibble layout. The earlier experiments included input staging and cross-workgroup split-K options.

Paired HIP graph timing on Radeon 8060S used FlyDSL 0.4.1 and Triton 3.8.
Each point has 29 rounds of eight replays with at least 64 MiB of rotating
weights. The Qwen3.8 rows use QUASAR-NVFP4 checkpoint weights. The other
shapes use seeded NVFP4 data. The ratios are FlyDSL latency divided by Triton
latency. With both operands in registers and `split_k=1`, the median paired
ratio against the earlier register-only kernel stayed within 0.4% of parity
on all 50 cases. [Timing samples and configurations](results/gfx1151-graphs.json.gz)

| M | Cases | Median latency ratio | Range |
| ---: | ---: | ---: | ---: |
| 1 | 21 | 0.985× | 0.908×–1.002× |
| 2 | 9 | 0.671× | 0.495×–0.929× |
| 4 | 9 | 0.489× | 0.254×–0.650× |
| 8 | 8 | 0.341× | 0.249×–0.552× |
| 15 | 3 | 0.265× | 0.160×–0.267× |

| Projection | M | Triton GEMV (µs) | FlyDSL (µs) |
| --- | ---: | ---: | ---: |
| Qwen3.8 linear attention BA | 1 | 4.52 | 4.11 |
| Qwen3.8 full attention QKV | 1 | 186.55 | 184.17 |
| Qwen3.8 MLP down | 1 | 224.12 | 220.71 |
| Qwen3.8 full attention QKV | 4 | 744.97 | 264.43 |
| Qwen3.8 MLP down | 4 | 896.06 | 315.05 |
| DeepSeek-V3 KV-A dimensions | 4 | 35.76 | 17.52 |

The earlier default used both register inputs and `split_k=1`. The following probe
keeps the default tile geometry and changes the operand routing or split
count. The split-K columns use both register inputs. The best B-in-LDS
column uses the fastest of the three B layouts with A in registers.

| Qwen3.8 projection | M × N × K | Registers (µs) | A in LDS (µs) | Best B in LDS (µs) | Split-K 2 (µs) | Split-K 4 (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear attention BA | 1 × 96 × 5120 | 4.20 | 5.05 | 5.00 | 4.43 | 4.76 |
| Full attention QKV | 1 × 14336 × 5120 | 184.36 | 184.75 | 184.85 | 183.62 | 183.08 |
| MLP down | 4 × 5120 × 17408 | 317.76 | 247.02 | 370.16 | 234.88 | 233.31 |

</details>

[vLLM dot and WMMA crossover and roofline results](../results/gfx1151-vllm-k-stage-scheduling.md)

[Previous · Repacked weights](../06-repacked-weights/README.md) · [NVFP4 W4A16](../README.md) · [Next · LDS tuning](../08-lds-tuning/README.md)
