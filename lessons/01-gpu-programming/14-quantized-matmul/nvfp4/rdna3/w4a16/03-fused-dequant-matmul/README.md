# 03 · Fuse NVFP4 decode into matmul

Start with the same checkpoint rows as [the unfused lesson](../02-dequant-matmul/README.md). The fused kernel decodes each B tile inside the WMMA pipeline. It reuses one decoded E4M3FN scale across the two eight-weight LUT words in a group.

## Read checkpoint-native B

Both Qwen3.8-27B NVFP4 exports store packed weights as `uint8[N,K/2]` and scales as `E4M3FN[N,K/16]`. The layer 0 down projection has packed shape `(5120,8704)` and scale shape `(5120,1088)`. The gate projection has packed shape `(17408,2560)` and scale shape `(17408,320)`. [Unsloth Safetensors](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/main/model.safetensors) · [NVIDIA Safetensors](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/blob/main/model-00001-of-00003.safetensors)

The launcher requires K to be divisible by 16 and checks both checkpoint shapes. Each K16 group uses one 64-bit packed-weight load and one byte load for its E4M3FN scale. A short final matmul stage can contain fewer complete groups than the stage has room for.

## Follow a lane from its packed group to LDS

Use `(M,N,K) = (2,2,32)` and the solution's 32-row K stage. Each output channel has two K groups per stage. Lane 1 owns channel 0, group 1, so it reads packed bytes 8–15 and scale `b_scales[0,1]`.

![Lane 1 reads eight packed bytes and uses scale 0x3c for both LUT words before writing two BF16 spans to LDS.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/03-fused-dequant-matmul/decoded-scale-reuse.svg)

Bytes 8–11 cover K=16–23 and bytes 12–15 cover K=24–31. The scale byte `0x3c` decodes to 1.5. The first code is 1, so the kernel computes `(1 × 1.5) × 0.5 = 0.75` before the BF16 cast. The lane writes two contiguous eight-value spans to LDS with 128-bit copies. WMMA consumes the staged values and produces the same `C[0,0] = 0.75` and `C[1,0] = 1.25` as the two-launch example. The register route uses the same packed group loads and writes to the WMMA operand fragment.

For Unsloth, pass `weight_packed`, `weight_scale`, and `weight_global_scale` with `scale_is_divisor=True`. For NVIDIA ModelOpt, pass `weight`, `weight_scale`, and the scalar multiplier `weight_scale_2`. [Scale conventions in vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py)

```python
c = matmul_nvfp4_w4a16(
    a, weight_packed, weight_scale, weight_global_scale, scale_is_divisor=True
)
```

## Practice

Fill `k_group` in [practice.py](practice.py) to map the K stage and the lane-local group to the checkpoint row's scale group. The [solution](solution.py) checks the full output and covers N edges, a short final K stage, split-K, and both B routes.

```bash
nvfp4=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run python "$nvfp4/03-fused-dequant-matmul/practice.py"
pixi run python "$nvfp4/03-fused-dequant-matmul/solution.py"
```

## Revision question

Which checkpoint K group does lane 1 read in stage 1, when a row has at least four groups?

<details>
<summary>Answer</summary>

Stage 1 starts at group 2, so lane 1 selects group 3. Its two LUT words cover K=48–55 and K=56–63 with the same scale.

</details>

[Previous · Decode, then multiply](../02-dequant-matmul/README.md) · [Next · Tune matmul across M](../04-tune-matmul/README.md) · [NVFP4 W4A16](../README.md) · [Checkpoint timings](../results/README.md#checkpoint-native-fused-versus-unfused) · [Archived scale-reuse timings](results/README.md)
