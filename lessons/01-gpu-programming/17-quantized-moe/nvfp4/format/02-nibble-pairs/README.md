# 02 · Use both nibbles in one lane

The [scalar decoder](../01-expert-weights/README.md) gives adjacent threads the same packed byte. Give the byte to one thread and share its decoded scale across two results.

## Follow the data

The fixture has three experts, two rows and K = 32. Each packed row has 16 bytes and two scale bytes. The five route IDs are `[2, 0, 2, −1, 3]`. Follow route 0 into expert 2, row 1. The launch uses five blocks of 128 threads, one block per route for this example. The output is BF16 `out[5,2,32]`. The last two routes are masked and write zeros.

A lane now owns two K positions. There are 16 lanes per row. Thread 25 owns row 1 and begins at K18. It selects packed byte 9 and scale group 1. The scale is 2.0 and expert 2's multiplier is 0.5.

![Use both nibbles in one lane](../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/format/02-nibble-pairs/pair.svg)

The division by two in the packed coordinate converts weight positions into bytes. The low nibble always comes first.

```python
first = (lane % (K // 2)) * 2
for i in fx.range_constexpr(2):
    code = (word >> (4 * i)) & 15
```

A byte load of 0xD2 supplies codes 2 and 13, giving +1 and −3. The 32-bit copy atom writes both results to elements 50 and 51. Two adjacent K coordinates can share the scale because the pair starts at an even position and each scale owns 16 positions.

## Practice

Open [practice.py](practice.py) and compare with [solution.py](solution.py) after completing the two assignments. The launcher and checker are supplied.

1. Compute `first` from the within-row lane. Thread 25 begins at K18.
2. Derive `code` for each `i`. The scaffold multiplies by the combined scale and stores both BF16 values.

The checker verifies signed zeros and all 4,064 combinations of a finite scale byte and a weight code. It also tests a partial last block, repeated experts, invalid IDs, and both allocated and supplied outputs.

```bash
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/02-nibble-pairs/practice.py
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/02-nibble-pairs/solution.py
```

## Measurement

Pair ownership reduced median latency by 35.39–45.87% versus lesson 01 across the 20 cases. It won 400 of 400 paired rounds. The [paired measurements](../../../../../../experiments/nvfp4-moe-format/README.md) cover both projections, five model shapes and two routing patterns on a Radeon 8060S.

## Check your understanding

Does using one load per pair guarantee half the memory traffic?

<details>
<summary>Answer</summary>

No. Adjacent threads can already share memory transactions. The measured change also includes fewer lane computations and a wider store.

</details>

[FlyDSL primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) · [Previous](../01-expert-weights/README.md) · [Track](../README.md) · [Next](../03-wide-loads/README.md)
