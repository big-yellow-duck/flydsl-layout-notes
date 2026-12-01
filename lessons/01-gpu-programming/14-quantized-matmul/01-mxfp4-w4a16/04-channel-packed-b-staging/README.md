# 14.1.4 · Channel-packed B staging

[Lesson 03](../03-fused-dequant-matmul/README.md) loads eight K-adjacent weights from one channel into a lane. Here a lane loads eight channels at one K position. It brings their eight scales into a register once, then reuses that register as it moves along K. Both lessons fuse the two `perm_b32` lookups into BF16 WMMA.

## Prepare the weights once

Call `prepare_channel_packed_weights(packed, scales)` on checkpoint tensors, then pass the result to each `matmul_mxfp4_channel_packed(a, weights)` call. Let P be N rounded up to eight channels. Preparation pairs neighboring channels into a byte, with the even channel in the low nibble. It pads any unused channels with zeros and keeps the logical N for the output. K must contain complete 32-weight MX blocks.

| Tensor | Checkpoint shape | Prepared global view | Contiguous lane copy |
|---|---|---|---|
| E2M1 weights | (N, K/2) | (K, P/2) bytes | 4 bytes for 8 channels at one K |
| E8M0 scales | (N, K/32) | (K/32, P) bytes | 8 bytes for the same channels |

The kernel wraps these two byte views in bounded buffers. It divides a row into eight-channel words and gives each lane one word. The 32-bit and 64-bit buffer copy atoms use the same thread mapping and different value widths.

## Follow lane 3 through LDS

Take (M, N, K) = (1, 64, 64), a 64-channel tile, a 32-row K stage, and one wave of 32 lanes. There are eight channel words per row. Lanes 0–7 cover the first row, lanes 8–15 cover the second, and so on. Lane 3 owns channel word 3, starting at channel 24. Its first K row is 0 and its next is 4.

![Lane 3 reuses the same scale bytes for its eight K rows.](../../../../../assets/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/04-channel-packed-b-staging/lane-scale-reuse.svg)

At K=4, lane 3's four packed bytes start at byte offset `4 * 32 + 24 // 2 = 140`. The example bytes `10 32 54 76` (hex) contain codes 0…7. The eight scale bytes start at offset `(4 // 32) * 64 + 24 = 24`. Both source views start at the lane’s own byte offset. Each copy plan uses `get_slice(0)` because the view contains just that lane’s word. The last word in a padded row still gets a full-width copy. Lanes starting beyond the padded row are directed to the end of the bounded buffer, which returns zero.

```python
first_channel = output_group_col * GROUP_TILE_N + b_channel_word * 8
packed_offset = (row * padded_n + first_channel) // 2
packed_lane_view = b_lane_view(b_packed_buffer, packed_offset, 4, k * packed_width, first_channel)
packed_source = b_packed_thread_copy.partition_S(packed_lane_view)
packed_word = fx.make_fragment_like(packed_source)
fx.copy(b_packed_load, packed_source, packed_word)
```

Lane 3 issues eight weight loads for K = 0, 4, …, 28. They all use scale slot 0. During publication the LUT decodes eight nibbles and applies byte i of the scale word to nibble i. For channel 27, code 3 has magnitude 1.5 and scale 128 multiplies it by two. The resulting 3.0 goes to LDS at offset `4 * 64 + 27 = 283` BF16 elements. WMMA sees logical (N, K) with strides (1, 64). At K=36, the same channel uses the next scale row. In the checker that byte is 127, so selecting K=4 and K=36 with unit activations gives C[0,27] = 4.5.

For this two-stage example, the gfx1151 assembly contains 16 weight loads (`buffer_load_b32`), two scale loads (`buffer_load_b64`), and 32 LUT lookups (`v_perm_b32`). Each stage issues eight packed loads and one scale load per participating lane.

## Decode directly into the WMMA B fragment

Use `Config(right_in_registers=True)` with the same prepared weights. WMMA assigns columns to lanes. In the 64-channel, single-wave example, lanes 3 and 19 both need columns 3, 19, 35, and 51. Follow their first column, channel 3. Its code occupies the high nibble of packed byte 1 in every K row. To assemble K=0…7, each lane reads byte offsets 1, 33, 65, …, 225, extracts the eight high nibbles, and packs them into one LUT word. The byte for scale group 0, channel 3 supplies all four LUT words for K=0…31.

![Lane 3 gathers the high nibble for channel 3 across eight K rows.](../../../../../assets/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/04-channel-packed-b-staging/register-column.svg)

The LUT places each decoded BF16 directly in that lane’s B fragment at `(local_k % 16, column_slot, local_k // 16)`. For K=20 and the first column slot the coordinate is `(4, 0, 1)`. WMMA consumes successive K steps from these registers. With A also in registers, the kernel allocates zero LDS and needs no stage barrier. Setting `left_in_registers=False` retains A’s LDS staging and barriers.

## Practice

1. Fill in `b_channel_word` to select a lane's word within its row. In this tile, lanes 3 and 11 must both select word 3.
2. Fill in `scale_slot` to select the saved scale word during publication. If one scale word serves eight row slots, slots 0…7 use word 0 and slot 8 uses word 1.
3. On the register path, fill in `b_register_coordinate` to select the element inside the K=16 fragment, the lane’s column slot, and the K step.

The [starter](practice.py) supplies the copies, LUT and WMMA loop. The [solution](solution.py) checks the complete BF16 output against independently decoded checkpoint weights. Its edge checks also exercise the lane-3 example, odd channel counts, NaN scales, partially occupied stages, and split-K with empty stages.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16/04-channel-packed-b-staging
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py" --right-in-registers --shape 1 64 64
pixi run python "$lesson/solution.py" --edge-checks
```

## Measured gain

Both public launchers ran on the same Radeon 8060S (gfx1151) with FlyDSL 0.4.1, layer-zero Quark Qwen3.8-27B weights, and the same shipped PR config for each row. Timings are microseconds per GEMM, reported as the median of three seed medians. Each seed used seven shuffled batches, six graph replays per batch, and four GEMMs per graph. Every graph passed a BF16 reference check, a weight sign-flip replay, and an output sentinel check.

| Projection | M | Lesson 03 | Channel-packed | Speedup |
|---|---:|---:|---:|---:|
| Down (N=5120, K=17408) | 1 | 716.7 | 279.0 | 2.57× |
| Down | 8 | 739.5 | 278.8 | 2.65× |
| Down | 32 | 769.8 | 368.9 | 2.09× |
| Down | 128 | 934.2 | 781.5 | 1.20× |
| Down | 512 | 3783.0 | 3143.6 | 1.20× |
| Gate/up (N=34816, K=5120) | 16 | 15845.6 | 590.3 | 26.84× |

Preparation was measured separately on the GPU. The median of five warmed repacks was 5.81 ms for down and 18.25 ms for gate/up. At down M=1, the measured saving of 437.7 µs per call pays back preparation after about 14 calls with the same weight matrix. Both benchmark shapes are multiples of eight, so the prepared weights and scales occupy the same number of bytes as the checkpoint tensors. Keeping both copies resident uses additional memory. [Raw timings and configurations](../results/channel-packed-lane-addresses-gfx1151.json) · [Benchmark harness](../../../../../experiments/mxfp4-w4a16-optimization/benchmark_channel_packed.py)

To reproduce with the layer-zero weight dumps and AITER PR 8835 at commit `9de41aaf`, run the following from the repository root. [AITER B staging implementation](https://github.com/big-yellow-duck/aiter/blob/9de41aaf5c62e95991a7dfd93c374b5235bd2c4b/aiter/ops/flydsl/kernels/gemm/mxfp4_w4a16/rdna3/mxfp4_w4a16.py#L613)

```bash
pixi run python experiments/mxfp4-w4a16-optimization/benchmark_channel_packed.py --weights /path/to/weight-dumps --aiter /path/to/aiter
```

### Effect of selecting the lane address before the copy

A separate paired run used FlyDSL 0.5.3 for both revisions of this lesson and AITER PR 8835. At down M=128 the median GPU latency was 815.0 µs with the row-wide copy plan, 773.1 µs with the lane-local view, and 774.2 µs for AITER. The lane-local view reduced latency by 4.2% in paired batches. The four-stage inner loop still issues 16 packed loads and four scale loads. Its two scratch loads and two scratch stores disappeared. Across the six configs, the updated lesson was within 0.7% of AITER in paired batches. [Per-batch timings, code diff, and ISA counts](../results/channel-packed-lane-addresses-gfx1151.json)

### B through LDS versus B in registers

The following run changes only `right_in_registers` on each of the six schedules above. Both paths use the same prepared weights and launch through the lesson’s public API. LDS staging had lower latency on every measured row. Direct B eliminates the LDS handoff, but each lane gathers its own K values with byte loads and the two half-waves need the same B columns. For the single-wave (1, 64, 64) example with A and B in registers, the gfx1151 assembly confirms zero LDS bytes and zero stage barriers.

| Projection | M | B through LDS (µs) | B in registers (µs) |
|---|---:|---:|---:|
| Down | 1 | 254.8 | 790.4 |
| Down | 8 | 253.9 | 881.6 |
| Down | 32 | 356.9 | 549.7 |
| Down | 128 | 752.5 | 4927.4 |
| Down | 512 | 3045.2 | 20866.0 |
| Gate/up | 16 | 490.2 | 869.3 |

Pass `--compare-b-routes` to the benchmark command above to reproduce. [Raw timings and configurations](../results/channel-packed-right-registers-gfx1151.json)

### How wide should a lane load B?

The validator accepts one, two, or four independent wave groups along M or N, subject to the thread and LDS limits. On gfx1151, the public launcher passed the checkpoint reference for the gate/up configs with four groups along N at M=4, 8, and 32. A separate run on FlyDSL 0.5.3 produced bit-identical BF16 outputs to AITER PR 8835 on all three rows.

For the 64-channel, 32-row, single-wave tile above, the same 32 packed bytes per lane can be distributed three ways. Each lane still decodes eight nibbles at a time.

| Channels per lane at each K | Packed copies per lane per stage | Scale copies per lane per stage |
|---:|---:|---:|
| 8 | 8 × 4 bytes | 1 × 8 bytes |
| 16 | 4 × 8 bytes | 1 × 16 bytes |
| 32 | 2 × 16 bytes | 2 × 16 bytes |

Wider stripes reduce the number of packed load instructions. More lanes then cover distinct K rows for the same channels, so their scale reads overlap. These byte counts describe lane requests. The memory system can combine requests within a wave.

In aligned-shape experiments on the nine tuned rows tested, the 16-channel variant reduced paired latency by 11.9% at gate/up M=32 (11.0% in a second run) and increased it on the other eight rows. The worked kernel uses eight channels per lane. A separate register-only experiment used a four-byte packed load per lane and wave shuffles to gather K values into WMMA order. This reduced register-only latency by 22.8% at down M=128 and increased it by 13.1% at M=1. [Measurements, ISA counts, and prototype diffs](../results/channel-packed-b-load-widths-gfx1151.json)

When lane 3 moves from K=28 to K=32, which inputs change?

<details><summary>Answer</summary>

It loads a new four-byte weight word for channels 24…31. K=32 starts a new MX block, so it also loads eight scale bytes from scale row 1.

</details>

[Previous · Fused dequant matmul](../03-fused-dequant-matmul/README.md) · [MXFP4 W4A16](../README.md) · [Next · MXFP8 block-scale matmul](../../02-mxfp8-blockscale/README.md)
