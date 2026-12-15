# Unfused NVFP4 dequantization and BF16 matmul on gfx1151

**Keep the row-major decoder and pass `decoded.t()` to PyTorch.** On Radeon 8060S, writing column-major weights increased median end-to-end latency by 24.2% across 86 BF16 cases and 19.8% across 204 FP16 cases. The existing path was faster in 282 of 290 cases. We kept the decoder and selector unchanged.

## Which dimension is contiguous?

Both paths start from the same 4D split-nibble panels and scaled lookup table. Only the dense output layout changes. For `X[M,K] @ W.T[K,N]`, the current transpose creates a view without copying data. K already has stride one in both operands.

| Decoder | Storage written by the kernel | Strides of the matmul RHS [K,N], in elements |
| --- | --- | --- |
| Current | Row-major `W[N,K]` | `(1, K)` |
| Experimental | Column-major `W[N,K]`, stored as contiguous `[K,N]` | `(N, 1)` |

The current decoder writes two consecutive K8 vectors per lane. The prototype transposed each 64 × 64 tile in padded LDS and wrote along N in the same FlyDSL launch. It required no separate transpose kernel. Timing matmul alone showed that the alternative RHS layout also cost time independently of the decoder.

## Latency change with column-major weights

Positive values mean the prototype took longer. Each entry is the median of per-case percentage changes relative to the current layout. Decode alone counts each distinct weight shape once, covering 33 BF16 and 46 FP16 shapes.

| Measurement | BF16 | FP16 |
| --- | ---: | ---: |
| Decode alone | +21.8% | +25.5% |
| Plain `torch.matmul` alone | +14.5% | +16.5% |
| Decode and plain `torch.matmul` | +17.0% | +19.9% |
| Matmul alone with production scheduling | +21.9% | +16.6% |
| Decode and matmul with production scheduling | **+24.2%** | **+19.8%** |

All eight initial wins repeated in a longer run. For example, BF16 at `M=704, N=96, K=6144` improved by 5.7% in both runs. At `M=6144, N=96, K=5120`, the same layout change raised BF16 latency from 335.9 to 569.1 µs. The limited wins did not justify a second decoder and dispatch rule.

## Measurement and evidence

We used the unfused cases selected by [vLLM revision 6765233](https://github.com/big-yellow-duck/vllm/blob/67652335d010cf614bdd23373a9d987482d3049b/vllm/model_executor/kernels/linear/nvfp4/rdna3/dequant.py) on a 20-CU gfx1151 with seeded synthetic inputs. Each pair used identical inputs and the same chunking or batching. We separately reran the 69 scheduled cases that used chunking or batching with plain `torch.matmul`. The other 221 already used plain matmul.

After warmup, we alternated layout order and timed synchronized HIP graph replays. Each case used eight samples per layout, ten for the plain-matmul follow-up and 32 for the winner retest. Preparation and compilation were outside the timed region. Full-path timings came from separate graph captures. Decoded weights matched bitwise after accounting for orientation. Matmul outputs passed `torch.testing.assert_close` with `rtol=0.012` and `atol=0.008`.

[Per-case timings and changes](unfused-layout-gfx1151.csv) · [Raw samples](unfused-layout-gfx1151.json.gz)

The CSV reports microseconds and percentage changes. Blank retest columns indicate cases that did not advance to the retest. The compressed JSON groups records by `scheduled`, `plain` and `retest`. Each `dec`, `mm` or `full` entry contains the current median, prototype median and both sample arrays in that order.
