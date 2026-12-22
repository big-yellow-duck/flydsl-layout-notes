# 02 · Stage token rows and read weights directly

Keep the expert and route window from lesson 01. Change the data transfers inside the K loop. With 16 valid rows, each stage needs a 16×16 input tile and matching gate and up weight tiles.

## Gather the A tile

Consider a full batch with the skew fixture’s repeated IDs and `H = 64`. Lane 6 and lane 7 load the same compact row. The route ID selects a token for gate/up or an activation row for down. On K stage 0 the two lanes read columns 0–7 and 8–15 respectively.

![Lane ownership in the aligned gather](../../../../../assets/01-gpu-programming/15-bf16-moe/expert-ownership/02-register-weights/ownership.svg)

```python
k = (lane % 2) * 8
chunks = fx.flat_divide(matrix, (1, 8))
src = fx.slice(chunks, (0, None, idx, (base + k) // 8))
fx.copy(input_atom, src, reg)
```

Eight BF16 values occupy 16 bytes. The launcher checks the start address before choosing the 128-bit atom. The scalar atom also handles a contiguous matrix whose first value is offset by two bytes. A partial reduction width uses guarded scalar loads and zero padding.

## Load the B fragment

The weight rows come from a single expert. When both extents divide evenly by 16, a tile can feed the WMMA B registers directly. The B copy plan already describes which elements each lane needs.

```python
tiles = fx.flat_divide(matrix, (MMA, MMA))
block = fx.slice(tiles, (None, None, n_base // MMA, k_base // MMA))
fx.copy(bf16, b_copy.partition_S(block), b_dest)
```

This removes the B staging writes and barriers on that path. For a partial width or depth the helper fills a bounded LDS tile before feeding the same registers. The activation still crosses the kernel boundary in global memory.

## Practice

In [practice.py](practice.py), complete TODO 1. Find the compact `row` shared by each adjacent pair of lanes. Both lanes 6 and 7 must select row 3. Compare with [solution.py](solution.py) after trying the exercise.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/02-register-weights/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/expert-ownership/02-register-weights/solution.py
```

The starter reports `Practice not finished`. A completed run checks the Torch reference, odd widths, duplicate selections, invalid IDs and preallocated buffers. The trace should store `5.28125` at `contributions[1, 1, 0]` and return `[0.73046875, 5.28125, 4.28125]`.

## Review

Why does the A operand still need the route list?

<details><summary>Answer</summary>

Two compact neighbors can refer to unrelated tokens. The list maps each row to its original input, while the weight tile uses a single expert matrix.

</details>

[Previous](../01-expert-wmma/README.md) · [Track and sources](../README.md) · [Next](../03-fused-expert/README.md)
