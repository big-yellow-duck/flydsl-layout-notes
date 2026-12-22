# 03 · Fuse both projections through LDS

The previous lesson sends every activation through global memory between launches. Here each expert block computes both projections for up to 16 matching routes before advancing to its next batch. The second launch reduces slots.

## Follow a complete activation tile

For `H = 2048` and `I = 512`, the wave loops over 32 gate/up column tiles of width 16. Each tile reduces over 128 input stages. Two FP32 fragments hold matching gate and up results. The WMMA C copy plan gives each lane its row and column coordinates.

![Work assignment for the example](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/03-fused-expert/ownership.svg)

The full activation tile takes `16 × 512 × 2 = 16,384` bytes. Two 16×16 BF16 input tiles require another 1,024 bytes. The ID scan reserves 1,028 bytes for two lists and a count. The launcher checks that the combined allocation fits the 64 KiB teaching budget.

```python
activated[row, channel] = (_silu(gate) * up).to(fx.BFloat16)
```

## Switch the reduction axis

After the last gate/up tile, `fx.barrier()` makes the complete activation visible to the workgroup. The down projection consumes 32 stages along I for each of its 128 output tiles. When I is divisible by 16, the A copy plan reads the activation fragment directly from the full LDS tile. Odd widths use the padded 16×16 staging tile. The kernel reads row `row` from LDS but writes to the original route’s token and slot. For route 3 in the small trace, the rounded activation is 7.03125. The down weight is 1 and the routing coefficient is 0.75.

Keeping every intermediate channel in one workgroup saves a launch and a global buffer. It also serializes the output tiles of that group. The [measurements](../README.md#measurements) show how much this matters for small batches.

## Practice

In [practice.py](practice.py), fill in TODO 1 for `gate`. Read the gate accumulator for the current WMMA element. Round to BF16, then convert to FP32 for SiLU. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/03-fused-expert/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/03-fused-expert/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Why does the barrier follow the entire gate/up loop?

<details><summary>Answer</summary>

Each down dot product consumes all I intermediate values. A barrier after just the first 16 channels would leave the remaining input incomplete.

</details>

[Previous](../02-register-weights/README.md) · [Track and sources](../README.md) · [Next](../04-register-gather/README.md)
