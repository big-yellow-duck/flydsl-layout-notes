# FP8 weights with BF16 activations

A mixed-precision checkpoint can contain several kinds of low-precision tensors. The projection format determines the matmul. In [NVIDIA Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD/blob/cd46ab575a5a687f0bc3e54251016fc2cc1a6aef/config.json) the [attention weight inventory](rdna3/w8a16/results/inventory.json) includes 94 ordinary E4M3FN matrices. Each has one FP32 multiplier. The model name describes only part of the checkpoint.

| Weight payload | Scope of a scale | Where scaling enters the sum |
| --- | --- | --- |
| [FP8 W8A16](rdna3/w8a16/README.md) | One tensor or output channel | After the K reduction |
| [MXFP8](../mxfp8/README.md) | One E8M0 scale per 32 values | Within the K reduction |
| [NVFP4](../nvfp4/README.md) | E4M3 scale per 16 FP4 weights and a tensor multiplier | Block scaling within K, tensor scaling can follow |

Explore [exact decoding and one-time panel packing](rdna3/format/README.md) independently. The [repacking experiment](../../../../experiments/fp8-w8a16-rdna3/format/README.md) measures both setup and repeated calls.

Start with [one wave reading FP8 rows](rdna3/w8a16/01-register-decode/README.md), then [expand four codes per word](rdna3/w8a16/02-packed-decode/README.md) and [choose a kernel by shape](rdna3/w8a16/03-dispatch/README.md). Every lesson reads B in `[N,K]` order. The [projection benchmark](rdna3/w8a16/results/README.md) measures the complete forward pass from those bytes and BF16 A.

[Quantized matmul](../README.md) · [GPU programming](../../README.md)
