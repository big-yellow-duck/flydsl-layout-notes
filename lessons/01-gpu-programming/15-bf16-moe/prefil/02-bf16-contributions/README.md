# 02 · Keep rounded contributions in BF16

[Row waves](../01-row-waves/README.md) rounds each weighted down result to BF16, widens it back to FP32 and writes it to the slot buffer. That buffer holds `T * TOP_K * H` elements. At 8,192 tokens, top-8 and hidden width 2,048, storing those rounded values in BF16 saves **256 MiB**. The sum still uses FP32.

## Follow one store and its consumer

Run `_row_example()` in [solution.py](solution.py). Its 70 BF16 token rows have width 256. Each begins with 2 and then zeros. The row-major gate/up and down tensors have shapes `(2, 128, 256)` and `(2, 256, 64)`. All tokens select experts `[0, 1]` with weights `[0.75, 0.25]`. Expert 0 has gate and up weights 1 and 2 on the first channel, and down weight 1 at `[83, 0]`. All remaining entries are zero.

Four preparation launches form the same four row tiles as before. The gate/up and down grids use eight and 32 workgroups of 256 threads respectively. The activation at sorted row 50, column 0 is 7.03125. In down workgroup 4, wave 7 owns the dot at sorted row 50 and channel 83.

![The weighted dot rounds to 5.28125, takes two bytes in the route buffer and enters an FP32 sum.](../../../../../assets/01-gpu-programming/15-bf16-moe/prefil/02-bf16-contributions/prefill.svg)

```python
route = sorted_ids[start + row]
weighted = (value * weights[route]).to(fx.BFloat16)
c[route, channel] = weighted
```

The multiplication gives `7.03125 * 0.75 = 5.2734375`. The BF16 result is **5.28125**. For `r = sorted_ids[50]`, its byte offset in the contiguous `(140, 256)` buffer is `2 * (r * 256 + 83)`. The FP32 buffer used twice that many bytes per row.

The final grid has two 128-thread blocks for each of 70 tokens. In block `(0, r // 2)`, thread 83 visits the two slots in order. For each valid expert it loads one contribution and widens it.

```python
contribution = contributions[route, channel].to(fx.Float32)
total = total + contribution
```

Slot 1 contributes zero. The final BF16 token value is 5.28125. An invalid slot can contain stale data in a reused workspace. The ID check must precede the load.

## Check the traffic

On Radeon 8060S, [2,048 balanced tokens](../README.md#measurements) went from 13.173 to 12.454 ms per graph replay. In the second [counter sample](../results/counters.csv), the reduction fetched 131,136 KiB before and 65,600 KiB after. Gate/up and down kept the same workgroup shapes. The change affects the workspace ABI. Callers that supply `contributions` must allocate BF16 through `_workspace_spec`. Tokens, router coefficients and the final output retain their original dtypes.

## Practice

In [practice.py](practice.py), complete TODO 1 for `contribution`. Use the route and channel provided by the scaffold. Read the BF16 entry and widen it before adding to `total`. Check that the exercise returns 5.28125 at channel 83.

```bash
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/02-bf16-contributions/practice.py
pixi run python lessons/01-gpu-programming/15-bf16-moe/prefil/02-bf16-contributions/solution.py
```

The starter reports `Practice not finished`. The completed program checks the buffer dtype and value, activation, final output, caller-owned storage, odd widths, invalid IDs, repeated choices and partial row tiles against Torch.

## Review

Would the same argument allow storing the running sum in BF16 after each slot?

<details><summary>Answer</summary>

No. The down epilogue already rounds each product once. Rounding a partial sum adds extra rounding points and can change the result when there are several slots.

</details>

[PyTorch tensor dtypes](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) · [Previous](../01-row-waves/README.md) · [Track](../README.md) · [Next](../03-reuse-rows/README.md)
