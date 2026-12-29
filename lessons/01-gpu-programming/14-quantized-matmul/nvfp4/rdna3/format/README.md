# RDNA 3 and 3.5 · Decode scaled weights

Continue from [shared lesson 05](../../format/05-scale-reuse/README.md). Prepare panels once per checkpoint. Choose the lookup path when the tensor multiplier stays fixed.

| Exercise | What changes |
| --- | --- |
| [06 · Repack NVFP4 weights into panels](06-repacked-weights/README.md) | Split each K8 word into two K4 halves, pack weights and scales into 4D panels, and apply the layer scale at runtime. |
| [07 · Look up scaled NVFP4 weights](07-dequant-lookup/README.md) | Bind the layer scale once and reuse one BF16 or FP16 lookup row per K16 group. |
| [08 · Two lookups per expert](08-expert-palettes/README.md) | Read one palette row with the scale byte and use magnitude bits to select BF16 bytes in registers. |

[Standalone decoder timings and ISA](results/README.md)

[Lesson 05 presets](results/timings.md) · [W4A16 matmul](../w4a16/README.md) · [NVFP4](../../README.md)
