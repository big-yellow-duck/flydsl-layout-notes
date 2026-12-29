# 05 · Decode directly from router slots

At M = 1, a top-8 router can send the token to eight different experts. [Packed WMMA](../04-packed-wmma/README.md) would issue eight tiles of at least 16 rows. Here each dot uses a single live row. Gate/up and down both keep the original slot order.

This branch covers M = 1, 2, 4, 8 and 16 for the [five measured geometries](../../../../../../../experiments/nvfp4-moe-rdna4/timings.md). The [solution](solution.py) uses the [same full-layer call](../03-down-reduction/README.md) as lesson 04. Start at `moe_nvfp4` and follow the `quant_dot` and `quant_sum` cases for the shortest calls.

## Follow one channel

Suppose H = 2048 and 32 lanes split K. There are 128 groups of 16 values. With one group per lane per step, lane 7 consumes groups 7, 39, 71 and 103. Each group contributes four FP8 dot4 instructions. Expand the nibbles in registers and apply its E4M3FN scale before adding to the channel accumulator. XOR shuffles combine the lanes' FP32 values.

![Lane 7 reads K16 groups 7, 39, 71 and 103 across four steps.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/05-direct-decode/groups.svg)

Gate and up use the same input and different weight rows. Lane 0 applies the token and expert factors, rounds both projections to BF16, and writes the activated product to the route's intermediate row. The down kernel must find a **new** peak for this row.

For a fused down projection with eight slots and 16 lanes per slot, a workgroup has 128 threads. Each wave finishes two slots. Apply the router coefficient and round each contribution to BF16 before accumulating the four wave sums in FP32. Invalid slots contribute zero. A group of ten slots can leave part of the last wave idle.

## Turn a nibble into an FP8 operand

The checkpoint's E2M1 nibble has one sign bit and three magnitude bits. The [format lesson](../../format/04-fp8-experts/README.md) gives the unscaled FP8 values. A second exact encoding places the three magnitude bits in positions 2–4 of an E4M3FN byte and the sign in position 7.

| E2M1 magnitude | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 byte for magnitude / 64 | 0x00 | 0x04 | 0x08 | 0x0c | 0x10 | 0x14 | 0x18 | 0x1c |

For example, `0xd6` holds 4 in the low nibble and −3 in the high nibble. The two new bytes are `0x18` and `0x94`. They represent 4/64 and −3/64 exactly. Even 0.5/64 survives as an FP8 subnormal. One shift and mask can extract four magnitudes from a 32-bit register in parallel.

Apply each K16 block scale to its own dot product as before. Restore the common factor of 64 in FP32 before rounding the projection. This also works when the expert factor carries the 64. The binary point moves inside the kernel. Checkpoint storage and the row quantization of activations stay the same.

## Where to do the conversion

In the two-kernel path each subgroup reads the BF16 row, finds its peak and forms FP8 words while computing the projection. Repeating conversion can cost less than a standalone launch at M = 1. At larger M the `dot` path converts rows once and reads the resulting bytes. Visiting short strips of channels across routes changes which expert matrices are in flight.

## Budget one token

The [Qwen4 measurement](../../../../../../../experiments/nvfp4-moe-rdna4/timings.md) at M = 1 uses H = 2,048 and I = 512. All eight selected experts are distinct. Count the traffic for the gate, up and down projections together.

| Payload | Calculation | Bytes |
| --- | --- | ---: |
| Checkpoint weights | 8 × 3 × 2,048 × 512 / 2 | 12,582,912 |
| K16 scales | 8 × 3 × 2,048 × 512 / 16 | 1,572,864 |
| Expert factors | 8 × 2 × 4 | 64 |
| BF16 input and output | 2 × 2,048 × 2 | 8,192 |
| Router IDs and coefficients | 8 × 2 × 4 | 64 |
| **Total** | | **14,164,096** |

At the [measured streaming rate](../../../../../../../experiments/nvfp4-moe-rdna4/README.md#which-roof) of 631.88 GB/s, this payload takes **22.42 µs**. The 50,331,648 useful floating-point operations take only 0.55 µs at the measured dot4 rate. The larger time sets the reference. Reaching 85% means finishing the complete call in 26.37 µs or less, including finding both row peaks and reducing the eight slots.

The read estimate counts each active expert once. Reusing an expert across tokens changes that count. Two tokens can require almost twice the payload or nearly the same payload, depending on their routes.

## Practice

In [practice.py](practice.py), find the lane within a subgroup of SUB threads. For SUB = 16, threads 7 and 23 should both own K lane 7. Check that the zero token and the token with no valid expert produce zeros.

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/05-direct-decode
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Paired measurements](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [Batched decode](../06-batched-decode/README.md) · [Selector](../08-selector/README.md)
