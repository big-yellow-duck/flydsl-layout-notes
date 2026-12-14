# 14.1.3 · Fuse MXFP4 dequantization into BF16 matmul

The [two-launch lesson](../02-dequant-matmul/README.md) writes a full BF16 weight matrix to global memory, then reads it for linear. This lesson runs the same register LUT during B staging. Packed weights and E8M0 scales come from global memory. Each stage expands just the B tile that the BF16 WMMA pipeline will consume. [Mixed-width BF16 staging](../../../../../13-matmul/15-edge-load-widths/README.md)

Lesson 03 is the course’s performance baseline for checkpoint-native MXFP4 on Radeon 8060S (gfx1151). With each kernel independently tuned, it beat fused paired-K staging on all nine tested Quark down and gate/up projection shapes. At down projection `(M, N, K) = (32, 5120, 17408)`, checkpoint-to-output GPU latency was 0.499 ms for lesson 03 and 0.653 ms for paired-K. [Timings and winning configs](../../../../../../../experiments/mxfp4-w4a16-optimization/README.md#independently-tuned-checkpoint-native-and-cooperative-fused-kernels)

## Follow one word through LDS

The fused kernel takes the same two checkpoint tensors as the standalone register LUT. For activations `A[M, K]` and weights `W[N, K]`, the result is `C = A @ W.T`. K must be a positive multiple of 32.

| Global view | Shape | Address for weight `W[channel, k]` |
| --- | --- | --- |
| `b_packed_global_view` | `(N, K // 2)` | `(channel, k // 2)`, low nibble for even k |
| `b_scales_global_view` | `(N, K // 32)` | `(channel, k // 32)`, shared by 32 weights |

Follow the checker with `(M, N, K) = (8, 1, 32)`. Channel 0 contains four copies of the packed word `[0x91, 0xb2, 0xd4, 0xf6]` and its scale byte is 126. Activation row `i` selects K position `i`, so the eight output rows reveal the first decoded word.

![The register lookup maps the even and odd selectors from the four packed bytes to doubled magnitudes.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/register-lookup.svg)

1. **Prefetch.** A copy tile spans the group’s output channels at one K position. Each packed-copy slot selects one channel’s four contiguous bytes. For a word starting at `first_k`, `BufferCopy32b` copies those bytes at `(channel, first_k // 2)` into lane registers. A second tiled-copy plan uses `BufferCopy8b` at `(channel, first_k // 32)` for the shared scale. Each word starts on an eight-weight boundary and fits within one scale group.
2. **Decode and publish.** The two `perm_b32` lookups in `_decode_mxfp4_word` produce doubled magnitudes. The decoder restores the signs and applies the shared scale. A 128-bit copy publishes the eight BF16 values into consecutive K positions of the channel’s LDS row.
3. **Consume.** WMMA reads its B fragment from LDS. In this example `C[:, 0]` is `[0.25, -0.25, 0.5, -0.75, 1.0, -1.5, 2.0, -3.0]`. [Eight-weight register LUT](../../../format/03-register-lut/README.md)

A 64-weight GPU stage can end with just one complete 32-weight MXFP4 group. Both copies keep the checkpoint’s physical row stride. Padded N channels therefore land beyond the bounded buffer and read zero. On a partial K stage, a word past K could alias the next channel. The kernel selects the buffer end as the tile origin for that word. Every lane still executes the same full-width copy.

On Radeon 8060S at `(17, 1046, 8224)`, the LDS path took 45.82 µs with these tiled copies and 46.06 µs with raw buffer loads. Guarding each copy had previously increased latency by 68.2% on the same shape. [Paired benchmarks for both staging routes](../results/README.md#channel-first-tiled-copies-against-raw-buffer-loads)

## Publish B directly to WMMA registers

With `right_in_registers=True`, WMMA assigns each lane an output channel. The lane reads the same contiguous four-byte words along K, reuses the scale for words in the same group, and publishes each decoded value directly into its WMMA B fragment.

To compare placement with a fixed shape, pass `--right-in-registers` or `--no-right-in-registers` to the solution. The fused tuner also evaluates both placements. [Matched placement benchmarks](../../../../../../../experiments/mxfp4-w4a16-optimization/results/right-in-registers-gfx1151.md)

## Practice

In `publish_b_to_lds`, fill in `b_lds_destination`. The group's LDS tile has shape `(GROUP_TILE_N, STAGE_K)`. Each `word` owns eight adjacent K values, so its destination begins at BF16 offset `word * 8` from the iterator of `b_group_staging_view`. [Practice](practice.py)

For the default `(17, 77, 96)` exercise, the first four output values are **`[13.1875, -16.125, 4.40625, 4.28125]`**. The checker compares the full output with a CPU FP32 matmul using decoded BF16 B. The edge checks include odd N widths, partially occupied GPU stages, split-K, and output sentinels. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py --edge-checks
```

## Compare the two-launch and fused paths

The archived native sweep measured an earlier fused kernel and a separate scalar decoder that both read flat-packed B. It predates the channel-first global views used here. At `(16, 1024, 8192)` on Radeon 8060S, separate decode plus BF16 matmul took 136.33 µs and fused LUT took 30.00 µs. These are end-to-end timings with independently tuned schedules. [GPU measurements and benchmark controls](../results/README.md#scalar-fused-arithmetic-and-fused-lut-sweep)

## Revision question

Where does the decoded B tile live immediately before WMMA for each route?

<details><summary>Answer</summary>

The LDS route publishes an eight-value slice from each lane to the group's LDS tile, then loads the WMMA operands from it. The register route publishes directly to each lane's B fragment. Both keep the BF16 values local to the current stage.

</details>

[Previous · Decode MXFP4, then run BF16 matmul](../02-dequant-matmul/README.md) · [MXFP4 W4A16](../README.md) · [Next · Tune MXFP4 matmul](../04-tune-matmul/README.md)
