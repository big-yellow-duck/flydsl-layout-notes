# 14.3.5 · Reuse decoded NVFP4 scales

Step 04 reuses each packed E4M3 scale word but converts its bytes inside the weight loop. Decode the eight scale bytes once for each lane-owned scale slot. Keep those FP32 values live while publishing the rows that share them. [Step 04 · Register lookup](../04-lut-decode/README.md)

## Follow the first lane in the K-major staging trace

Use the same `(M,N,K) = (2,9,17)` example and `16×64×32` group tile. Lane 0 owns B columns `0–7` and eight K positions. The first four positions use scale row 0 and the next four use scale row 1.

![Lane 0 decodes one scale word for K slots 0, 4, 8, and 12, then decodes the next for slots 16, 20, 24, and 28. Only K slot 16 is valid in the second group.](../../../../../assets/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/05-scale-reuse/decoded-scale-reuse.svg)

Follow column 1 from the second scale word. The byte `0x3c` decodes to FP32 `1.5` and is stored in `b_decoded_scales[1]`. The first row slot in this group is `1 * 4 + 0 = 4`, and its K coordinate is `0 + 4 * 4 = 16`. The FP4 lookup gives 1 for `B[16,1]`, so the result before BF16 conversion is `(1 × 1.5) × 0.5 = 0.75`. Slots for K rows 20, 24, and 28 publish zeros.

In `publish_stage`, the outer loop selects a scale word and fills `b_decoded_scales`. The inner loop publishes the rows that use it. Each row reconstructs signed FP32 weights from the lookup bytes and multiplies by the decoded block scale and tensor scale in that order. The LDS path selects zero for padded K rows after both multiplications and then casts to BF16. The next scale slot overwrites the same eight FP32 values. [Matched K-tail timings](../../results/README.md#masking-the-quantized-k-tail)

For this geometry, the source describes 16 E4M3 conversions per lane per stage. Step 04 describes 64. Generated instructions can differ because the compiler can eliminate repeated work.

## Read checkpoint-native B

The layer 0 down and gate projections in both Qwen3.8-27B NVFP4 exports store weights as `uint8[N, K/2]` and scales as `E4M3FN[N, K/16]`. Down stores 5,120 rows of 8,704 packed bytes and 1,088 scale bytes. Gate stores 17,408 rows of 2,560 packed bytes and 320 scale bytes. With `A[M,K]`, the matmul uses the transpose of the logical weight matrix `W[N,K]`. [Unsloth Safetensors](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/main/model.safetensors) · [NVIDIA Safetensors](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/blob/main/model-00001-of-00003.safetensors)

For checkpoint inputs, the LDS path assigns each lane a column and a 16-weight K group. It reads eight consecutive bytes from `b_packed[column, group * 8 : group * 8 + 8]` and one scale from `b_scales[column, group]`. It decodes the scale once, applies it to two eight-weight LUT words, and publishes two eight-value BF16 spans to LDS. The register path uses the same group loads and writes the decoded values directly to the WMMA operand fragment. Both routes read the checkpoint layout directly.

For an Unsloth export, pass `weight_packed`, `weight_scale`, and `weight_global_scale` with `scale_is_divisor=True`. For NVIDIA ModelOpt, pass `weight`, `weight_scale`, and the scalar `weight_scale_2` using the default multiplier convention. Pass the tensors on the same ROCm device as the BF16 activations. [Scale conventions in vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py)

```python
c = matmul_nvfp4_w4a16(
    a, weight_packed, weight_scale, weight_global_scale, scale_is_divisor=True
)
```

GPU checks compared both B routes against an independent decode and BF16 matmul using the first 37 output rows of each down and gate projection in both exports. The archived timing tables below use the K-major staging inputs.

## Practice

Fill `row_slot` in [practice.py](practice.py). Map the pair `(scale_slot, row_in_scale)` to the index in `b_packed_fragment` using `ROW_SLOTS_PER_SCALE`. The expected checkpoint is **`C[0, 1] = 0.75, C[1, 1] = 1.25`**. The checker covers partial tiles, split-K, both A staging paths, and a geometry with one owned row per scale slot. It also checks checkpoint rows through both B routes. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/05-scale-reuse/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/05-scale-reuse/solution.py
```

## Where the work changes

Scale reuse saves repeat E4M3 conversions when several owned K rows share a scale slot. The eight FP32 scales stay live for the whole slot. Check the measured shape defaults for end-to-end timings and the selected staging route. [NVFP4 tuning results](../results/README.md)

The earlier tuned gfx1151 defaults took **51.97 µs** at `16×1024×8192`, compared with 83.45 µs for the previous schedule. B uses LDS. The `2×9×17` launcher default uses B through registers and takes 2.15 µs, compared with 2.84 µs previously. The practice trace supplies its LDS config explicitly so the lane coordinates match the diagram.

## Matched decoder update

On Radeon 8060S (gfx1151), the FP32-bit lookup and E4M3 scale expansion were timed against the earlier decoder at the same launch settings. Times are medians of 11 batches of 40 graph replays with 16 matmuls per graph.

| Shape (M,N,K) | Earlier LUT (µs) | FP32-bit LUT (µs) | Latency change |
| --- | ---: | ---: | ---: |
| (16, 1024, 8192) | 52.08 | 49.49 | -5.0% |
| (16, 4096, 8192) | 146.13 | 134.97 | -7.6% |
| (31, 1025, 8193) | 87.96 | 81.98 | -6.8% |
| (2, 9, 17) | 2.09 | 2.07 | -1.3% |

## Compare at fixed geometry

Both paths use the same tile, waves, cache policy, split count, and packed inputs. The comparison checks the CPU reference and output sentinel and replays each graph with changed weights. [Measured results](results/README.md)

In the earlier doubled-magnitude implementation on Radeon 8060S at `31×1025×8193`, reuse took 132.17 µs versus 225.23 µs for the LUT-only path at matched geometry. The generated kernel shows 48 static scale-decode sites versus 144 and uses 32 more VGPRs. The aligned `16×1024×8192` shape has identical scale-decode site counts and effectively flat latency. The separately tuned defaults answer a different question, which schedule to use for each shape.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16/05-scale-reuse/compare.py \
  --output /tmp/nvfp4-scale-reuse.json
```

## Revision question

What reuse remains if a lane owns only one K row per scale slot?

<details><summary>Answer</summary>

Each decoded scale value is used once for that lane's row and column. That geometry gives the source no cross-row reuse, though each scale word still supplies eight columns.

</details>

[Previous · Register lookup](../04-lut-decode/README.md) · [NVFP4 W4A16](../README.md) · [Quantized matmul](../../README.md)
