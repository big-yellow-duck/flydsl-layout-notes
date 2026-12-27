# 06 · Build a scaled BF16 palette for each route

[Lesson 05](../05-register-lookup/README.md) still multiplies and converts every magnitude. For one projection the expert multiplier is fixed. Precompute eight scaled magnitudes for each possible scale byte before consuming the weights.

## Follow the data

The fixture has three experts, two rows and K = 32. Each packed row has 16 bytes and two scale bytes. The five route IDs are `[2, 0, 2, −1, 3]`. Follow route 0 into expert 2, row 1. The launch uses five blocks of 128 threads, one block per route for this example. The projection reads `x[5,32]` and writes FP32 `out[5,2]`. Wave 1 of block (0, 0) owns row 1. Its lane 1 is thread 33 and takes K16 through K31. Only positions 18 and 19 of activation row 0 are nonzero, both 1. A separate preparation launch runs five blocks of 256 threads first.

The table has shape (5, 256, 4) in 32-bit words. Preparation thread 64 of block 0 decodes E4M3FN key 0x40 as 2.0 and reads expert 2's factor 0.5. This row starts at word 256. Its first two words hold the eight low bytes of the BF16 magnitudes and the next two hold the eight high bytes.

![Build a scaled BF16 palette for each route](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/06-route-palettes/palette.svg)

```python
level = scale * factor
signs = (codes << 4) & 0x80808080
```

The projection reads the scale byte for group 1, then copies the corresponding 16-byte palette entry into registers. A permutation interleaves codes from the low and high nibbles of the checkpoint bytes. Code 13 selects magnitude 5, the BF16 value 3.0 (0x4040). XOR its high byte with 0x80 to obtain −3.0 (0xC040). Interleave the low and high bytes again to feed the packed dot. The other nonzero contribution is +1, so lane 0 stores −2.

Route 2 also selects expert 2. This version constructs another copy for that route. One bank costs 4 KiB per route. Keeping a persistent bank per expert would require a different lifetime and invalidation policy.

## Practice

Open [practice.py](practice.py) and compare with [solution.py](solution.py) after completing the two assignments. The launcher and checker are supplied.

1. Compute `level` once for this expert and scale key. Key 64 in route 0 gives 1.0.
2. Derive `signs` for four codes at a time. The high byte selected for code 13 must change from 0x40 to 0xC0.

The checker compares every row with a PyTorch reference, including duplicate and masked IDs, partial waves of useful K work, an incomplete final row block and a cancellation example. It bounds FP32 error by `2e-6 × sum(abs(products))` and checks the worked result exactly.

```bash
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/06-route-palettes/practice.py
pixi run python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/format/06-route-palettes/solution.py
```

## Measurement

With palette preparation included, the paired latency fell 29.31–56.99% versus lesson 05. All 400 warm paired rounds won. In the broader sweep the advantage varied with execution order. The next step is [routed WMMA](../../w4a16/01-routed-wmma/README.md), which adds work sharing and changes the comparison. The [paired measurements](../../../../../../../experiments/nvfp4-moe-format/README.md) cover both projections, five model shapes and two routing patterns on a Radeon 8060S.

## Check your understanding

Which index selects a palette row and which index selects a magnitude?

<details>
<summary>Answer</summary>

The route and the raw scale byte select one 16-byte row. The low three bits of each weight code choose one of the eight magnitudes in that row.

</details>

[FlyDSL primitives](https://github.com/ROCm/FlyDSL/blob/0653ff888bad3787c759eabeeeefbfa1aa2df50b/python/flydsl/expr/primitive.py) · [Previous](../05-register-lookup/README.md) · [Track](../README.md) · [Next](../../w4a16/README.md)
