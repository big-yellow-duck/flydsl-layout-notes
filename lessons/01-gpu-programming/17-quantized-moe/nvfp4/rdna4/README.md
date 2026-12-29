# RDNA 4 · NVFP4 experts with W8A8 compute

A four-bit checkpoint can feed an eight-bit dot product. Every signed E2M1 value has an exact E4M3FN representation. Decode those codes to FP8 and keep their scales separate. A K16 group has one block scale per output channel. Multiply each FP32 partial by that scale before accumulating. The activation and weight fragments entering the dot4 or WMMA instruction are both eight bits, hence **W8A8**.

Start after [shared expert format 03](../format/03-wide-loads/README.md). The examples target wave32 on gfx1201. Each practice and solution is self-contained. To run the tuned layer directly, copy the [selector solution](w8a8/08-selector/solution.py).

## Build the layer

| Exercise | What to check |
| --- | --- |
| [Format 04 · FP8 experts](format/04-fp8-experts/README.md) | Recover both nibbles in byte `0xB2` for expert 1. |
| [01 · Routed matmul](w8a8/01-routed-matmul/README.md) | Group tokens and restore an FP32 vector for each original slot. |
| [02 · Gate/up](w8a8/02-gate-up/README.md) | Read a token once for paired gate and up rows, then apply the activation. |
| [03 · Down and reduction](w8a8/03-down-reduction/README.md) | Requantize each live route, weight its down result and sum the slots into BF16. |
| [04 · Packed WMMA](w8a8/04-packed-wmma/README.md) | Decode only the needed weights and permute FP8 activations to match. |

Expansion in the first examples writes 3EHI extra bytes per layer, even for a one-token call. The packed lessons take the original checkpoint rows and scales every time. They require no permanent repack.

## Choose work for the number of routes

Three branches specialize lesson 04. Each comparison uses the same inputs through the final weighted BF16 result, including preparation. The goal is a lower median and a strict majority of paired wins for **every** case in that branch. Overlap near the boundaries is useful for selecting a complete graph.

| Branch | Declared token counts per geometry | Main idea |
| --- | --- | --- |
| [05 · Direct decode](w8a8/05-direct-decode/README.md) | 1, 2, 4, 8, 16 | Skip sorting and share K across lanes. |
| [06 · Batched decode](w8a8/06-batched-decode/README.md) | 32, 64, 128 | Reuse weights across a few routes and split K across waves. |
| [07 · Prefill](w8a8/07-prefill/README.md) | 256, 512, 1024, 2048, 4096, 8192 | Share activation and weight panels across a workgroup. |
| [08 · Selector](w8a8/08-selector/README.md) | All 70 measured shapes | Choose both projections, their conversions and the reduction together. |

The [measurement report](../../../../../experiments/nvfp4-moe-rdna4/README.md) separates a win over the tuned predecessor from reaching 85% of the hardware reference. See [the per-shape table](../../../../../experiments/nvfp4-moe-rdna4/timings.md) for actual latency, the 85% target and the alternative K16 compute control.

[NVFP4 experts](../README.md) · [Format](format/README.md) · [W8A8](w8a8/README.md) · [Dense NVFP4 matmul](../../../14-quantized-matmul/nvfp4/rdna4/w4a8/README.md)
