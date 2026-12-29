# 03 · Requantize each route and reduce the down projection

The two slots for a token start with the same BF16 hidden state. After [gate/up](../02-gate-up/README.md) they can have different peaks. Give each live row a fresh FP8 scale before multiplying by its expert’s down matrix.

```python
y = moe_nvfp4(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids)
```

| Input | Dtype | Contiguous shape |
| --- | --- | --- |
| x | BF16 | [T,H] |
| w1, w2 | uint8 | [E,2I,H/2] and [E,H,I/2] |
| s1, s2 | E4M3FN or its uint8 bytes | [E,2I,H/16] and [E,H,I/16] |
| g1, g2 | FP32 | [E] per projection |
| topk_weights, topk_ids | FP32 and int32 | [T,S] |

The [solution](solution.py) uses 16-byte aligned GPU tensors, widths divisible by 64 and a BF16 result [T,H]. All three activations from lesson 02 are available. Pass a preallocated `out=` or use the returned tensor. For reusable scratch see `_workspace_spec((T,H,E,I,S))`. Both projections still expand every checkpoint row.

## Carry one worklist through both projections

The gate now writes its activated value at the sorted position, keeping adjacent rows of an expert together. To quantize a row, find the maximum absolute value across the waves in its workgroup and divide it by 448. Store scale 1 for an all-zero row. Each lane converts eight BF16 values with packed FP8 instructions.

For a route with row peak 7, the scale is 1/64. Its value 3.5 becomes the exactly representable FP8 number 224. A second route with peak 14 stores 112 for that same value. Each route still reconstructs 3.5. The down projection reads the FP8 row by its sorted position and writes the weighted BF16 contribution using the original route ID.

Suppose the down results at one channel are 4 and −2 and their router weights are 0.75 and 0.25. The two contributions are 3 and −0.5. The reducer adds them in FP32, then stores **2.5** in BF16. It checks each ID before accessing scratch. Invalid slots can contain old data after graph replay.

![Different row scales map 3.5 to 224 or 112. The two weighted down results add to 2.5.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/03-down-reduction/rescale.svg)

## Measured gain

The [nine eager comparisons](../../../../../../../experiments/nvfp4-moe-rdna4/progression.csv) use the same inputs as lesson 02. Its two-stage reference calls the routed matmul again for down and finishes the weighted sum in PyTorch. Reusing the worklist and reducing the weighted contributions in one kernel won all 24 rounds in each case against tuned lesson 02. Median paired savings ranged from 50.06% to 52.04%.

## Practice

Complete the route index in [practice.py](practice.py). A token occupies TOP consecutive slots. Check which slot the reducer reads for token 2 and slot 1 when TOP is 8. Check the all-invalid token and the all-zero token in `solve()`.

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/03-down-reduction
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Full-layer comparison](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [Next · Packed WMMA](../04-packed-wmma/README.md)
