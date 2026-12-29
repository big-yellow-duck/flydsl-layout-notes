# 17 · Quantized MoE

How do you keep a weight packed until the expert that needs it actually runs? Start with [NVFP4 on RDNA 3](nvfp4/rdna3/w4a16/README.md). The input is a BF16 hidden state plus a router's choices. The output is the weighted sum of the chosen experts.

The first worked example follows one high nibble through a gate projection, a nonlinear activation, a down projection and the final sum. The performance exercises replay the expert IDs and coefficients recorded from [coding, GSM8K and general requests on Qwen4-35B-A3B](../../../experiments/qwen4-bf16-comparison/routing/README.md). The checkpoint bytes and hidden states in the benchmark are seeded test data.

| Start here | What to follow |
| --- | --- |
| [NVFP4](nvfp4/README.md) | Read the two weight matrices and their scales at the router boundary. |
| [Expert format](nvfp4/format/README.md) | Follow the same byte through scalar, pair and four-weight decoding. |
| [RDNA 4 W8A8](nvfp4/rdna4/README.md) | [Expand to FP8](nvfp4/rdna4/format/04-fp8-experts/README.md), follow the [routed WMMA projection](nvfp4/rdna4/w8a8/01-routed-matmul/README.md) through down and reduction, then [dispatch decode and prefill](nvfp4/rdna4/w8a8/08-selector/README.md). |
| [RDNA 3 format](nvfp4/rdna3/format/README.md) | Compare arithmetic, register lookup and scaled palettes inside a routed dot. |
| [Routed WMMA](nvfp4/rdna3/w4a16/01-routed-wmma/README.md) | Group routes by expert, compute the two projections and restore the slots. |
| [Decode](nvfp4/rdna3/w4a16/decode/README.md) | Choose work for experts with few live rows. |
| [Prefill](nvfp4/rdna3/w4a16/prefil/README.md) | Share a weight fragment across rows, then across waves. |
| [Integrated dispatch](nvfp4/rdna3/w4a16/11-integrated-dispatch/README.md) | Use one standalone `moe_nvfp4` with four schedules and an optional override. |
| [Tuned dispatch](nvfp4/rdna3/w4a16/12-tuned-dispatch/README.md) | Fit WMMA work to expert row counts and follow a replay that removes one tile. |
| [Measurements](nvfp4/rdna3/w4a16/results/README.md) | Compare complete graphs and inspect the counters behind the changes. |

For the prerequisites, use [NVFP4 format](../14-quantized-matmul/nvfp4/format/README.md) and [BF16 expert ownership](../15-bf16-moe/expert-ownership/README.md).

[Previous · Attention](../16-attention/README.md) · [GPU programming](../README.md) · [Next · NVFP4](nvfp4/README.md)
