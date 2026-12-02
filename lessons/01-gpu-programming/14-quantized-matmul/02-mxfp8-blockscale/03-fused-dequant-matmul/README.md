# 03 · Fuse MXFP8 decode into matmul

Decode A and B as each K stage arrives, then feed the BF16 fragments to gfx11 WMMA with FP32 accumulation. The kernel consumes the four original byte tensors and publishes the final BF16 C. Dense A and B tiles exist in LDS or registers during the stage. [Separate decode baseline](../02-dequant-matmul/README.md)

## Trace the stage at K=44

Use `(M,N,K) = (17,77,46)`. A and B have the contiguous shapes `(17,46)` and `(46,77)`. Their scale tensors have shapes `(17,2)` and `(2,77)`. The kernel keeps the operand views in their original axis order and wraps each in a buffer descriptor bounded by its byte count.

![A and B look up independent E8M0 scales at K=44](../../../../../assets/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/03-fused-dequant-matmul/blockscale-lookups.svg)

For the contribution to `C[16,76]`, K=44 selects scale group `44 // 32 = 1` on both operands. A code `0x7e` at byte offset 780 takes scale 119 at offset 33 and decodes to `1.75`. B code `0x66` at byte offset 3464 takes scale 120 at offset 153 and decodes to `0.4375`. WMMA adds their product, `0.765625`, to the FP32 sum.

## Load, decode, publish

1. An A lane reads eight neighboring K codes from one row and loads one scale for the whole chunk. At the K edge, 4-, 2-, and 1-byte copy atoms assemble the valid suffix into its register word.
2. A cooperative B lane reads eight neighboring N codes from one K row. It loads one scale per column and can reuse those scales across K rows from the same group. A wide copy can cross a logical row boundary for N padding while it fits inside the allocation. At the allocation boundary, the suffix uses smaller copy atoms. The C store masks extra columns.
3. Expand each FP8 byte to FP16 bits and apply the compensated E8M0 power with FP32 `ldexp`. Mask padded K contributions to zero and store each eight-value BF16 span to LDS. WMMA reads one K=16 slice at a time while the next stage is prefetched. [Widening and scale arithmetic](../01-mxfp8-format/02-vector-dequant/README.md#widen-the-code-then-apply-the-scale)

A remains cooperative in LDS. The tuner can also assign B directly to its WMMA register owners. In that route each owner gathers its column and expands the same FP8 values without an LDS B tile. [B register staging](../../../13-matmul/16-right-register-staging/README.md)

## Practice

Fill two expressions in [practice.py](practice.py).

1. `scale_column` in `load_a_stage` selects the scale group shared by the lane's eight K codes.
2. `scale_row` in `load_b_stage` selects the scale group for the first K row assigned to the lane's scale slot.

The first four outputs are `[-1.1796875, 4.53125, 9.625, 5.09375]` and the fixture gives `C[16,76] = 2.40625`. The checker compares the whole output with a CPU reference. It checks output guards and split-K counters, and `--edge-checks` adds short rows, all seven suffix widths, poisoned backing storage, and NaN inputs. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/03-fused-dequant-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/03-fused-dequant-matmul/solution.py --edge-checks
```

## Compare complete GPU work

The benchmark records GPU events inside each captured graph. All paths start with the same four byte tensors and end at the same BF16 output. The two multi-kernel paths include both operand conversions and the multiply. The validation replays each graph after changing A codes, B codes, A scales, and B scales independently. [Full timings and tuning commands](../results/README.md#full-matmul-pipelines)

On Radeon 8060S, fusing `32×1024×8192` takes 86.1 µs versus 118.8 µs for the separate FlyDSL decodes and matmul. At `512³`, fusion takes 33.3 µs and the separate path takes 26.8 µs. The separate path decodes each operand once per operation, while fusion decodes tiles wherever they feed different output blocks. [Full-pipeline comparison](../results/README.md#full-matmul-pipelines)

## Revision question

Why does an A lane need one E8M0 scale and a B staging lane need eight for the same eight-byte load?

<details><summary>Answer</summary>

The A lane reads eight positions along K inside one scale group. The B lane reads eight columns at one K position, so it takes one scale from each of those columns.

</details>

[Previous · Decode, then multiply](../02-dequant-matmul/README.md) · [MXFP8 block-scaled matmul](../README.md) · [Next · NVFP4 format](../../03-nvfp4-w4a16/01-nvfp4-format/README.md)
