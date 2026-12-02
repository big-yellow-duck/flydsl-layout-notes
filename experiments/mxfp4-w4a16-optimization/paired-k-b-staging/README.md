# Archived experiment · Paired-K B staging

Former MXFP4 lesson 05. On the Radeon 8060S, building paired words inside the kernel increased checkpoint-to-output latency by 12.3–38.6% across the nine independently tuned shapes. The exercise below uses prepared words to illustrate the layout. [Tuned comparison](../README.md#independently-tuned-checkpoint-native-and-cooperative-fused-kernels)

This layout illustration groups eight adjacent channels at each K position and places two of those words together during preparation. One eight-byte buffer copy then brings sixteen weights into a lane. Each word uses the same register LUT and shares eight scale bytes with the other word. [Checkpoint-native fused matmul](../../../lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/03-fused-dequant-matmul/README.md) · [Register LUT](../../../lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/01-mxfp4-format/03-register-lut/README.md)

## Prepare two K words for one lane

The checkpoint supplies packed weights of shape `(N, K // 2)` and scales of shape `(N, K // 32)`. K must contain complete 32-weight MX blocks. Call the preparation function once on the weight device and reuse the result across activation batches.

```python
weights = prepare_paired_k_weights(packed, scales)
c = matmul_mxfp4_paired_k(a, weights)
```

Preparation first packs adjacent **channels** into a byte, with the even channel in the low nibble. Four bytes now cover eight channels at one K. Let P be N rounded up to the packing width and T the number of channel tiles in P. The kernel’s global views match the prepared tensors exactly.

| Packing width | Packed byte view in axis order (MX block, channel tile, pair, lane, byte) | K distance between words | Scale byte view |
|---|---|---:|---|
| 64 channels (default) | `(K // 32, T, 4, 32, 8)` | 4 | `(K // 32, P)` |
| 128 channels | `(K // 32, T, 2, 128, 8)` | 8 | `(K // 32, P)` |

To see how a pair is formed, label the seven axes of `byte_axes` as `(block, pair, half, k_lane, tile, channel_word, byte_in_word)`. Move them to `(block, tile, pair, k_lane, channel_word, half, byte_in_word)` and materialize the result contiguously. Flattening the two four-byte halves gives one eight-byte record. Flattening `(k_lane, channel_word)` gives its packed lane index. For 128-channel packing, that index spans four wave32 waves. Both formats issue the same eight-byte copies. Changing formats requires preparing the weights again.

## Trace wave 0, lane 3

Take **(M, N, K) = (32, 128, 64)** with default packing. A is BF16 with shape (32, 64). The prepared weight and scale views have shapes (2, 2, 4, 32, 8) and (2, 128). One workgroup of 128 threads computes the output, with four waves along N and two successive K=32 stages. Follow stage 0.

1. **Find the record.** The first eight lanes cover K=0. Each owns eight channels, so lane 3 owns channels 24…31. Its first record starts at coordinate `(0, 0, 0, 3, 0)`, byte offset 24. Its two words hold K=0 and K=4. Wave 1 covers the second channel tile. Waves 2 and 3 cover pair 1, so wave 0 next takes pair 2 for K=16 and K=20.
2. **Copy the pair.** The lane view begins at byte 24. Its copy plan partitions a (1, 8) source, then `BufferCopy64b` loads the record into registers. A second copy with the same atom reads scale bytes 24…31 in scale row 0. Both owned pairs reuse that scale register. At K=32 the lane fetches the next scale row.
3. **Decode and publish.** Reinterpret the eight packed bytes as two uint32 words. Each word goes through two `perm_b32` lookups for the even and odd nibbles. The decoder restores the sign and applies each channel’s scale. A 128-bit copy writes the eight resulting BF16 elements to their K row in LDS.

![Lane 3 reads bytes 24 through 31. The highlighted bytes contain channel 27 at K=0 and K=4.](paired-words.svg)

```python
pair_source = b_thread_load.partition_S(pair_view)
pair_register = fx.make_fragment_like(pair_source)
fx.copy(b_load, pair_source, pair_register)
words = fx.memref_load_vec(pair_register).bitcast(fx.Uint32)
```

Channel 27 is the high nibble of the second byte in each word. Bytes `0x45` and `0x32` give E2M1 codes 4 and 3, or 2.0 and 1.5. Scale byte 128 multiplies both by two. The lane writes **4.0** at LDS element offset `0 * 128 + 27 = 27` and **3.0** at `4 * 128 + 27 = 539`. In the fixture only A[0,0] and A[0,4] are one in that activation row. WMMA accumulates both products and the output store writes **C[0,27] = 7.0**.

## Schedule the next load around WMMA

Each stage prefetches the next packed B into registers, computes on the current LDS tile, then publishes the next tile. A 32-row stage has two K=16 WMMA halves. With the midpoint option enabled, the compiler sees a scheduling boundary after the first half.

```python
fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
at_midpoint = inner_k == 0
if fx.const_expr(MIDPOINT_BOUNDARY and at_midpoint):
    fx.rocdl.sched_barrier(0)
```

The scheduler can issue the next stage’s weight load early enough to overlap the current WMMA work. The existing LDS barriers still order reads and writes between participating lanes. In the M=32 profiler experiment, adding the compiler boundary moved the first B load from after six WMMA instructions to before the first. Both steady-state loop bodies had four hardware barriers. At M=128, reducing K unroll from four to one with 64-channel packing shortened the compiled loop and reduced VGPR use from 256 to 248. At M=512, 128-channel packing worked best with split-K one, which also eliminated workspace reduction. These observations come from the profiled variants. [Profiler runs, controls, and ISA](../results/paired-k-scheduling-gfx1151.md)

## Checkpoint-to-output timings

The exercise prepares paired words to illustrate lane ownership. The cooperative fused experiment builds the same words in registers while reading checkpoint weights inside matmul. On the Radeon 8060S, the AITER pruned tuner independently selected schedules for both checkpoint-input kernels. Lesson 03 and the cooperative fused variant took 0.499 and 0.653 ms at down M=32, and 0.895 and 0.992 ms at down M=128. Both start with the same Quark weights, scales and activations. [All nine shapes, winning configs and timing method](../README.md#independently-tuned-checkpoint-native-and-cooperative-fused-kernels)

## Practice

1. Fill in `pair_axes`. Reorder the seven named axes so both words for the same lane are adjacent. The first record for lane 3 must contain the eight bytes in the figure.
2. Fill in `pair_offset`. Start from the flattened channel tile `tile_index`, select `first_pair + pair * PAIR_STEP`, then the lane, then byte zero of its record. The first offset for lane 3 is 24 bytes.
3. Fill in `lds_k`. Start from `first_lds_k`. Every two register slots advance by one owned pair, and the second slot in each pair advances by `PACK_K_LANES`. Wave 0, lane 3 publishes its four slots to rows 0, 4, 16, and 20.
4. Fill in `at_midpoint` to place the optional compiler boundary after the first of the two WMMA halves. Verify its performance with graph timings. Either choice computes the same dot product.

The starter supplies the copy atoms, LUT, WMMA, split-K reduction, and output checker. The solution checks all output elements against a dense reference decoded from the original checkpoint bytes. Edge checks cover both packings, padded N, partial M tiles, empty split-K stages, and output sentinels. [Practice](practice.py) · [Solution](solution.py)

```bash
experiment=experiments/mxfp4-w4a16-optimization/paired-k-b-staging
pixi run python "$experiment/practice.py"
pixi run python "$experiment/solution.py" --edge-checks
pixi run python "$experiment/solution.py" --pack-channels 128 --shape 33 129 96
```

To repeat the tuning and held-out checkpoint-to-output comparison, use the layer-zero Quark weight dumps and AITER PR 8835 at commit `fefed2a`. [Checkpoint fetcher](../fetch_qwen38_quark_linears.py) · [Upstream kernel sources](../../../SOURCES.md#channel-packed-mxfp4-b-staging)

```bash
pixi run python experiments/mxfp4-w4a16-optimization/tune_checkpoint_kernels.py \
    --aiter /path/to/aiter --weights /path/to/quark-dumps \
    --work /var/tmp/mx-checkpoint-pruned --output /tmp/tuned-03-vs-05.json
```

Which K rows does wave 2, lane 3 read in its first record of the worked example?

<details><summary>Answer</summary>

Wave 2 selects channel tile 0 and pair 1. Its lane 3 still owns channels 24…31. Pair 1 begins at K=8 and its second word holds K=12. Both use scale row 0.

</details>

[MXFP4 optimization experiments](../README.md)
