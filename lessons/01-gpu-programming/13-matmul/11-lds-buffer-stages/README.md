# 11 · Double-buffer the prefetched K loop in LDS

[Stage 10c](../10c-k-unrolling/README.md) prefetches the next global A and B
tiles into private registers while WMMA consumes the current LDS tiles.
With one LDS slot per operand, every reader must finish before the next
tiles can overwrite it. Set `Config.lds_buffer_stages` to `2` to alternate
between two slots and remove that extra reader barrier from each steady step.
Both depths prefetch one K tile ahead.

## Lay out two slots

Use the wide workload `(M,N,K) = (16,4096,8192)`. A and B are row-major
BF16 and C is the BF16 result of FP32 accumulation. Each 64-thread block
contains two independent wave32 groups, each producing a 16×64 output tile.
Follow block 0, group `(0,0)`, which computes rows 0–15 and columns 0–63.
There is one K split and each K tile covers 16 values.

Each slot contains the original per-group LDS layouts. A's tile has shape
`(16,16)` and element strides `(24,1)`. B's tile has shape `(16,64)` and
strides `(64,1)`. The second slot starts after both groups' tiles, so the slot
strides are `2 * 16 * 24 = 768` A elements and `2 * 16 * 64 = 2048` B
elements. For example, A element `(row=1, local_k=2)` in group `(0,0)`
has offset 26 in slot 0 and 794 in slot 1, measured from the start of A's
LDS array. `_lds_slot_view` adds the slot offset to the selected group's
view and preserves its layout. One slot uses 5,632 bytes per block and two
slots use 11,264 bytes.

## Follow the handoff

![The prologue publishes K tile 0 to slot 0. Steady steps read the current slot and publish the next tile to the other slot.](../../../../assets/01-gpu-programming/13-matmul/11-lds-buffer-stages/slot-rotation.svg)

Read each steady step from left to right. The global load of the next tile
goes into private staging registers before the WMMA read shown in the left
column. The publish in the right column copies those registers to LDS and ends
with a barrier at the synchronization scope introduced in stage 10a.

```python
def advance(relative_tile):
    gmem2reg_load_tile(initial_tile_k + relative_tile)
    compute_stage(_lds_slot(relative_tile - 1, LDS_BUFFER_STAGES))
    if fx.const_expr(LDS_BUFFER_STAGES == 1):
        lds_barrier()
    publish_stage(_lds_slot(relative_tile, LDS_BUFFER_STAGES))
```

In steady step 2, the wave reads tile 1 from slot 1 and publishes tile 2 to
slot 0. All readers of tile 0 already crossed the barrier that published tile
1, so slot 0 is safe to reuse. With one slot, the read and write use the same
addresses. The extra barrier before the publish protects the current readers.

Slot selection uses the tile's index within its split. Each split primes slot
0 even if its first global K tile is odd. Full unroll groups and the remainder
use the same `advance` function. With the wide shape, the drain computes tile
511 in slot 1 with two buffers. For a single-tile split, the drain reads slot 0
immediately after the prologue.

## Practice

Fill TODO 1, `slot_index`, in [practice.py](practice.py). Use the split-local
tile index and the number of slots. With two slots the first four tiles map to
`0, 1, 0, 1`. With one slot every tile maps to `0`. The scaffold supplies the
LDS layouts, prefetch, barrier placement, split-K finalization, and checker.

Run from the repository root.

```bash
pixi run python lessons/01-gpu-programming/13-matmul/11-lds-buffer-stages/practice.py --lds-buffer-stages 2
pixi run python lessons/01-gpu-programming/13-matmul/11-lds-buffer-stages/solution.py --lds-buffer-stages 2
pixi run python lessons/01-gpu-programming/13-matmul/11-lds-buffer-stages/tune.py
```

Repeat with `--lds-buffer-stages 1` on the practice and solution. The unfinished
starter reports `Practice not finished:`. The [worked solution](solution.py)
checks the entire output against a CPU reference, checks sentinels and split-K
workspace reuse, and exercises one-, two-, and three-tile splits and the unroll
boundary. The wide trace reports `[8.0, 5.0, 2.0, -1.0]` for the first four
outputs in row 0.

## Compare the two depths

On the Radeon AI PRO R9700 (`gfx1201`), FlyDSL 0.4.1 and PyTorch
2.13.0+rocm10.1.0, the harness held geometry, split count, cache hint, and
unroll fixed for each shape. Both kernels used the same row-major BF16 inputs
and preallocated output. The table shows median microseconds per GEMM from
five shuffled batches of synchronized host timing, each replaying a warm
32-GEMM graph eight times. [Raw samples and configurations](results/gfx1201-lds-depth.json)

| M,N,K | One slot (µs) | Two slots (µs) | LDS bytes per block, one → two |
| --- | ---: | ---: | ---: |
| 16, 1024, 8192 | 16.68 | 16.75 | 5,376 → 10,752 |
| 32, 1024, 8192 | 15.69 | 14.98 | 12,800 → 25,600 |
| 16, 4096, 8192 | 103.15 | 100.38 | 5,632 → 11,264 |

The narrow M=16 workload was effectively tied. Two slots had lower medians
for the other two workloads in this run. The lesson defaults to one slot.
Two slots double the LDS occupied by staged operands, which can limit the
number of resident blocks, and configurations above 64 KiB are rejected.
The compiled M=16, N=1024 kernel contains eight barrier signal/wait pairs
with one slot and five with two. Both variants use 99 VGPRs and zero bytes
of private scratch. These are static instruction and resource counts.
In stages 12–16, the same knob sizes the LDS used by whichever operands take
that path.

**Check yourself.** Split 1 starts at global K tile 3 and has three tiles.
Which slot does it drain with two buffers?

<details><summary>Answer</summary>

Its global tiles 3, 4, and 5 have local indices 0, 1, and 2. They occupy
slots 0, 1, and 0, so the drain reads slot 0.

</details>

For related implementations, see the [upstream FlyDSL GEMM pipeline](https://github.com/ROCm/FlyDSL/blob/888d7d80528f0cf2abab8a86610d5ccca47f205d/kernels/gemm/rdna3_f16_gemm.py) and the [quantized LDS-buffering lesson](../../14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds/README.md).

[Previous · K-loop unrolling](../10c-k-unrolling/README.md) · [Matmul series](../README.md) · [Next · Operand paths](../12-operand-paths/README.md)
