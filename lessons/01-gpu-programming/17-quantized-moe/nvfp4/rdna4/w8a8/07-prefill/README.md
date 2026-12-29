# 07 · Share the prefill tile across waves

At M = 8,192 with 128 experts and eight slots, a uniform batch averages 512 routes per expert. A weight row can serve hundreds of tokens. The [solution](solution.py) starts from the [packed layer](../04-packed-wmma/README.md) and stages a slice of both operands in workgroup memory, called LDS on AMD GPUs.

This branch covers M = 256, 512, 1,024, 2,048, 4,096 and 8,192 for each measured geometry. The shorter prompts can still prefer [split-K](../06-batched-decode/README.md). The public entry point remains [`moe_nvfp4`](../03-down-reduction/README.md).

## Trace a gate/up tile

Consider a tile of BM = 128 rows, BN = 64 paired output channels and BK = 64 input values. One wave owns GM = 64 rows and GN = 16 channel pairs. The workgroup has (128 / 64) × (64 / 16) = **eight waves**.

![Four waves reuse a token panel and two waves reuse a weight panel.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill/reuse.svg)

| Quantity for one K slice | Elements | Bytes |
| --- | ---: | ---: |
| FP8 token tile | 128 × 64 | 8,192 |
| Packed gate and up from global memory | 2 × 64 × 64 | 4,096 |
| Expanded FP8 gate and up in LDS | 2 × 64 × 64 | 8,192 |
| Block scales for the two projections | 2 × 64 × 4 | 512 |

These are distinct payloads. The 4,096 packed bytes feed the 8,192 decoded bytes. With compact XOR addressing the two FP8 panels together need 16 KiB of LDS. The two row groups reuse each weight panel and the four column groups reuse each activation panel.

1. Fetch a contiguous vector of checkpoint bytes. Decode the low and high nibbles into the order used by the FP8 activation. Publish both tiles to LDS.
2. Start loads for the next K slice. Compute four independent K16 partials from the current slice. Each output channel has four different scale bytes.
3. All waves participate in the barriers. A wave with no live output row can still own an input vector that another wave needs.
4. At the end of K, round the gate and up projections, apply the activation, and write one BF16 intermediate per route and channel. Down uses a fresh FP8 scale, applies the router coefficient once and leaves a BF16 contribution for the reducer.

The register grouping near the end of `_panel_impl` uses tied vector operands. The empty assembly string preserves the values. In some schedules this lets LLVM place adjacent accumulators where two FP32 multiply-adds can issue together. The [tuning results](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) include the alternatives.

## Change which rows are neighbors

A wave reads eight consecutive FP8 values from one row at a time. In a row-major panel, the next row begins BK + PAD bytes later. Another option places the first eight bytes of all rows together, then the next eight bytes of all rows. With one gap row between groups, row 3 and K index 18 of a 144-row activation panel land at byte **2,346**.

```text
group, byte = divmod(18, 8) = (2, 2)
address     = group × (144 + 1) × 8 + 3 × 8 + byte
```

This order adds one unused eight-byte row to each group. With BK = 128, the 144 activation rows now take 18,560 bytes. The 64 gate and 64 up rows use another 16,512 bytes. The [layout experiment](../../../../../../../experiments/nvfp4-moe-rdna4/search/README.md#change-the-pitch-of-an-lds-panel) used this 35,072-byte arrangement on Qwen4 at M = 4,096. Changing the LDS address calculation leaves the global checkpoint untouched.

## Use one LDS read for two matrix steps

Return to the 64-row wave in the first example. It produces four groups of 16 rows and two groups of 16 output channels, one for gate and one for up. At each K16 step the wave needs four activation fragments and two weight fragments. The eight pairings issue eight WMMA instructions.

Consider one output channel and the 16 checkpoint bytes for K = 0–31. Call the four 32-bit words W0 through W3. Each expands to eight FP8 values. The [paired read](../../../../../../../experiments/nvfp4-moe-rdna4/prefill/README.md#follow-two-k16-steps-through-one-lane) puts the following two fragments together in each lane's 16-byte LDS vector.

| Wave lanes | First eight bytes | Next eight bytes |
| --- | --- | --- |
| 0–15 | W0, K = 0–7 | W2, K = 16–23 |
| 16–31 | W1, K = 8–15 | W3, K = 24–31 |

The activation loads use the same K indices. Within each group of eight values, both operands use the even indices followed by the odd ones. The first WMMA uses the first half of each vector, with both half-waves contributing to K = 0–15. Scale that result with scale byte 0. The second WMMA uses the remaining bytes and scale byte 1.

For BK = 64 the wave now issues 12 vector reads of matrix operands instead of 24. It still issues 32 WMMA instructions. Each gives eight FP32 partials per lane, so the scale and accumulate step takes 256 multiply-adds per lane. Two of these operations can share a dual instruction. Holding more partials lets the wave work on another product before reading the first result, but it also uses more registers.

## Count the useful rows

Suppose a descriptor holds 43 routes for one expert. Take BM = 96 and GM = 32. For each group of channels, three waves start at rows 0, 32 and 64.

| Wave | Live rows | Rows computed with fixed fragments | Rows computed with a 16-row tail |
| --- | ---: | ---: | ---: |
| 0 | 32 | 32 | 32 |
| 1 | 11 | 32 | 16 |
| 2 | 0 | 0 | 0 |

Skipping the empty wave's arithmetic leaves 43 / 64 = 67.2% useful rows. Trimming the second wave raises this to 43 / 48 = 89.6%. The third wave still participates in the shared loads and barriers. The first two waves store exactly 43 rows in total. Trimming can cost more than it saves when most descriptors are full, so measure the actual route histogram.

## Change which K panel comes first

In Qwen3 gate/up, H = 2,048 and BK = 128 give 16 panels. Consider the M = 512 tile with BM = 48 and BN = 64. The [rotation experiment](../../../../../../../experiments/nvfp4-moe-rdna4/search/README.md#rotate-the-k-loop) assigned each workgroup a first panel using its output column tile q and its row descriptor t.

```text
start = 8 × (q + t) mod 16
panel = (start + iteration) mod 16
```

At t = 0, the group writing columns 0–63 starts at panel 0. Its neighbor writing columns 64–127 starts at panel 8. The second group visits panels 8–15 and then 0–7. At t = 1 they trade starting points. In either order each group fetches all 16 panels. For panel 8 the activation starts at K = 1,024, the packed weight at byte 512 of its row, and the scale at byte 64 of its row.

Why change the order? Neighboring groups now issue requests for different K ranges at the same iteration. This can spread requests across the memory system. Moving just the weight address would multiply the wrong values. Move the activation and the block scale with it. Rotating the additions can also change FP32 rounding, so check the final BF16 output before measuring.

### Match a prefetched panel with its scale bytes

Inkling has H = 2,304. With BK = 128, gate/up needs 18 panels of eight scale bytes per weight row. The [Inkling prefill check](../../../../../../../experiments/nvfp4-moe-rdna4/TUNING.md#check-the-panel-and-its-scale) combines two decisions. Fetch one panel ahead and load the scale bytes for **two consecutive panels** in one 16-byte read.

For example, start at panel 8. Its activation and weight data use the first eight bytes of the scale vector. The next fetch is already for panel 9, so that fetch needs the other eight bytes.

| Panel being fetched | K range | Vector read | Bytes used from this weight row |
| ---: | --- | --- | --- |
| 8 | 1,024–1,151 | 64–79 | 64–71 |
| 9 | 1,152–1,279 | Reuse | 72–79 |
| 10 | 1,280–1,407 | 80–95 | 80–87 |
| 11 | 1,408–1,535 | Reuse | 88–95 |

The rotation for this example always starts on an even panel. Panel 17 consumes the second half of the last vector and panel 0 starts a fresh vector. In `step_panel`, advancing by `AHEAD` must also advance the index used to select the scale bytes. A mistake here can give finite outputs of the right shape with nearly every value wrong.

## Finish a short K panel

Gemma4 has I = 704. In down, K = I. A BK = 256 kernel can run two complete panels and one short panel without padding the checkpoint.

| Panel | K indices | K16 products per output | Scale bytes per weight row |
| --- | --- | ---: | ---: |
| 0 | 0–255 | 16 | 16 |
| 1 | 256–511 | 16 | 16 |
| 2 | 512–703 | 12 | 12 |

The scale row has 44 bytes. Its stride guarantees four-byte alignment, so the kernel reads scales in groups of four bytes. For the last panel, producers whose vector would cross the row boundary reuse a valid address. The consumer issues only 12 K16 products. Repeated values outside those 12 groups never enter the sum.

The [short-panel experiment](../../../../../../../experiments/nvfp4-moe-rdna4/search/README.md#finish-a-short-k-panel) measured this change with the entire gate/up path and final reduction in the graph.

## Follow one down window

With 8,192 tokens, eight slots and H = 2,048, storing all BF16 contributions at once would take 8,192 × 8 × 2,048 × 2 bytes, or **256 MiB**. Four column windows need just 64 MiB for a single reusable contribution buffer. Compute channels 0–511, reduce the eight slots into the corresponding output columns, then reuse that buffer for 512–1,023 and the remaining windows. Each window sees all K values and the original expert stride. A smaller buffer costs extra launches, which the full-layer timer includes.

With more than one buffer, a second stream can reduce window 0 as the first stream computes window 1. For example, Qwen3.8 at M = 4,096 has 40,960 routes. Five windows divide H = 2,560 into groups of 512 columns. One BF16 buffer takes 40 MiB. Three buffers give this sequence.

| Window | Columns | Buffer | Wait before writing |
| ---: | --- | --- | --- |
| 0 | 0–511 | A | None |
| 1 | 512–1,023 | B | None |
| 2 | 1,024–1,535 | C | None |
| 3 | 1,536–2,047 | A | Reduction of window 0 |
| 4 | 2,048–2,559 | B | Reduction of window 1 |

The reducer waits for each producer. The producer needs to wait only before reusing a buffer. Finally the calling stream waits for the last reduction. This version spends 120 MiB on contributions, compared with 200 MiB for one full-width allocation. A second stream also costs synchronization time. Check the [window measurements](../../../../../../../experiments/nvfp4-moe-rdna4/search/README.md#overlap-down-with-reduction) before choosing the buffer count.

The lifetime of the BF16 buffer matters too. Gate/up writes a row that route encoding will soon read. Down writes a contribution that the reducer will soon read. A buffer store can tell the cache how to treat the write. For example, `store_policy=3` in a measured tile produced a write-back hint. In the [store experiment](../../../../../../../experiments/nvfp4-moe-rdna4/search/README.md#cache-the-bf16-intermediate), a window that improved one layer size could slow down another. Include the reader when you time the writer.

## Let the last producer finish the row

With I = 512 and BN = 64, eight gate/up workgroups each produce a different slice of the same routed rows. The FP8 scale of an intermediate row depends on all 512 activated values. A partial peak computed from 64 channels cannot determine that scale.

The [fused path](../../../../../../../experiments/nvfp4-moe-rdna4/prefill/README.md#can-the-producer-finish-its-own-rows) gives each row descriptor a counter initialized to zero. Each workgroup stores its BF16 slice, synchronizes its threads and increments the counter once. The atomic operation returns the previous count. The group that sees **7** reads the complete rows, finds each peak and writes the FP8 values and scales. All earlier groups can exit. Any of the eight groups can be last.

Down uses one counter for each token and output column block. Suppose the token has eight slots, including two invalid IDs. Initialize the counter to 2 and clear the two missing contributions. Six producers add one credit each. The producer that sees **7** reads the BF16 contributions, sums them in FP32 and writes the BF16 output. Repeated expert IDs still have distinct slots. If every slot is invalid, initialization clears the output because no producer will arrive.

Both counters use acquire-release ordering across workgroups. The workgroup barriers make the stores visible to the thread publishing a completion and let the other threads use its result. The counters are reinitialized on every replay. This scheme can reduce a full prompt to three launches, including routing and input quantization. The measured selector also considers separate kernels because counter traffic and the extra work in the final group cost time.

## Practice

Complete the activation tile size in [practice.py](practice.py). The compact layout has PAD = 0. A padded layout adds PAD entries to **every** row. With eight-byte groups, count the extra rows in every group. Check the calculation for 128 rows, BK = 64 and PAD = 8 in row-major order, then try the 144-row example above.

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Timings by shape](../../../../../../../experiments/nvfp4-moe-rdna4/timings.md) · [Next · Select a complete graph](../08-selector/README.md)
