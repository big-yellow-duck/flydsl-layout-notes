# RDNA 4 · Decode NVFP4 and apply K16 scales

Start after [shared lesson 05](../../format/05-scale-reuse/README.md). Lessons 06–08 return `(values, scales, multiplier)`. Only the E2M1 codes expand. The two scale tensors are the original inputs. To recover a weight in FP32, multiply `values[n,k]` by the E4M3FN value of `scales[n,k // 16]` and the tensor multiplier.

- [06 · Decode E2M1 with an FP8 register table](06-fp8-register-lut/README.md)
- [07 · Repack NVFP4 weights into 4D panels](07-repacked-weights/README.md)
- [08 · Write one K16 group per lane](08-dequant-lookup/README.md)
- [09 · Apply both scales and store BF16 weights](09-scaled-dequant/README.md)
- [10 · Scale each FP8 WMMA result at the K16 boundary](10-fp8-wmma/README.md)

Lessons 07–10 share the same 64 × 64 panels. Lesson 08 combines two K8 lookups into one K16 store per lane. Lesson 09 applies both scales to the decoded weights. Lesson 10 feeds the FP8 values directly into WMMA and scales each K16 partial before accumulation.

Continue to [W4A8 matmul](../w4a8/README.md) for the repacked WMMA port, tuning and roofline analysis.

[Shared format](../../format/README.md) · [NVFP4](../../README.md)
