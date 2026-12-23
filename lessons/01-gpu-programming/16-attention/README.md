# 16 · Attention decode on RDNA3.5

Qwen3.8-27B uses a recurrent state for its Gated DeltaNet layers and a paged K/V history for full attention. Inkling 2 Mini also uses paged K/V, with a learned relative score and a short sliding window on local layers. Start with one state row or query head, then follow the same operation through register tiling, fusion, and the model's head geometry. [Qwen3.8-27B configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) · [Inkling 2 Mini configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)

| Stage | Worked example |
| --- | --- |
| [00 · Gated DeltaNet recurrence](00-gdn-recurrence/README.md) | Keep one FP32 state row live through prediction, correction, and output. |
| [01 · Fused GDN decode](01-fused-gdn-decode/README.md) | Give a block the Q/K convolution history and the value heads that consume it. |
| [02 · Paged GQA decode](02-paged-gqa-decode/README.md) | Translate a logical key through the block table and update an online softmax. |
| [03 · Split-KV decode](03-split-kv-decode/README.md) | Share K/V within a query group, then merge partials in a common exponent frame. |
| [04 · WMMA paged decode](04-wmma-paged-decode/README.md) | Use the wave32 accumulator layout to turn a QK tile into the PV operand. |
| [05 · Inkling relative bias](05-inkling-relative-bias/README.md) | Add the learned relative score inside a live attention tile and include the sink during the merge. |

Each worked program checks its outputs against a Torch reference. The recurrent and Inkling exercises also verify the state written for the next step. The benchmark programs use GPU graph replay and the same raw inputs for each route. [Benchmark methods and results](results/README.md)

[Previous · BF16 MoE](../15-bf16-moe/README.md) · [GPU programming](../README.md) · [Roadmap](../../../ROADMAP.md#16--attention) · [Next · Quantized MoE](../17-quantized-moe/README.md)
