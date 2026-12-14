# RDNA 4 · Expand NVFP4 to FP8

Start after [shared lesson 05](../../format/05-scale-reuse/README.md). Each launcher returns `(values, scales, multiplier)`. Only the E2M1 codes expand. The two scale tensors are the original inputs. To recover a weight in FP32, multiply `values[n,k]` by the E4M3FN value of `scales[n,k // 16]` and the tensor multiplier.

- [06 · Decode E2M1 with an FP8 register table](06-fp8-register-lut/README.md)
- [07 · Pair the low and high K4 halves](07-repacked-weights/README.md)
- [08 · Write one K16 group per lane](08-dequant-lookup/README.md)

Lessons 07 and 08 include a PyTorch repack on each call. Compare their register layouts with lesson 06. These exercises make no timing claims. All three use integer permutes for exact conversion and need no matrix instructions.

[Shared format](../../format/README.md) · [NVFP4](../../README.md)
