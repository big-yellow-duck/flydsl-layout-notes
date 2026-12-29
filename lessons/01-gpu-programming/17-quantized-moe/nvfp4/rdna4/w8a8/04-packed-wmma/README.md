# 04 · Keep NVFP4 packed until the wave needs it

[Lesson 03](../03-down-reduction/README.md) expands 3EHI bytes of FP8 weights on every call. For Qwen4 (256 experts, H = 2048, I = 512) that is **768 MiB** of temporary weight storage. A one-token top-8 call uses eight experts. How can a wave decode only the rows its routes need?

The [solution](solution.py) keeps the full-layer API, precision and worklist. Each half-wave reads a 32-bit checkpoint word for eight K values of its channel. Two byte permutations look up the FP8 magnitudes and bit operations restore the signs. A wave now holds the FP8 fragment in registers. Each block scale still multiplies just its K16 partial.

## Move the permutation to the activation

Four adjacent bytes hold `(0,1) (2,3) (4,5) (6,7)` in K order. One lookup decodes all four low nibbles and the next decodes all four high nibbles. The weight fragment arrives as `0 2 4 6 | 1 3 5 7`.

Apply the same order to each eight-value activation slice during quantization. The product pairs stay matched and none cross a scale boundary. Do this once per token for gate/up and once per live route for down. Both WMMA operands are E4M3FN, even though the permanent weights still take four bits each.

![Matching even and odd K indices in the activation and weight words preserve the dot product.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/04-packed-wmma/permute.svg)

## Measured gain

The [70 full-layer comparisons](../../../../../../../experiments/nvfp4-moe-rdna4/progression.csv) include checkpoint decoding in both graphs. The packed implementation won all 24 rounds on each shape against tuned lesson 03. The smallest median paired saving was 23.14% on Inkling with 8,192 tokens. The largest was 99.20% on Qwen3.8 at one token. Expanding every expert is especially expensive when only ten experts see the token.

## Practice

In [practice.py](practice.py), set the first activation index for each four-byte word j. The remaining three values use stride two. Check your result against the independent PyTorch reference, which walks the unpermuted checkpoint.

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/04-packed-wmma
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Measured comparisons](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [Direct decode](../05-direct-decode/README.md) · [Batched decode](../06-batched-decode/README.md) · [Prefill](../07-prefill/README.md)
