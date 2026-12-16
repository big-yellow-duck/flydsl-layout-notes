# R9700 · Two and four rows in fused WMMA

[Selector and method](short.md) · [All comparisons](gfx1201-vllm-short.csv) · [Updated catalog](gfx1201-vllm-short-catalog.csv) · [Raw trials](gfx1201-vllm-short.json.gz)

Time changes are medians of paired ratios within each trial and then across four trials per shape. Each group uses the geometric mean of those ratios. Negative changes indicate faster layers.

| FlyDSL | Group | Faster | Change | Worst change |
| --- | --- | ---: | ---: | ---: |
| 0.4.1 | Changed model shapes | 6/6 | -5.70% | -2.90% |
| 0.4.1 | All changed | 117/117 | -10.19% | -0.01% |
| 0.4.1 | Unchanged controls | 21/35 | -0.04% | +0.78% |
| 0.5.5 | Changed model shapes | 6/6 | -5.18% | -2.32% |
| 0.5.5 | All changed | 117/117 | -10.05% | -0.00% |
| 0.5.5 | Unchanged controls | 23/35 | -0.05% | +0.57% |

## Catalog changes

| FlyDSL | Projection | M | Layer µs | Change | Ideal | Fused | Faster trials |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 2 | 7.153 → 6.711 | -6.46% | 51.4% → 54.8% | 52.0% → 55.4% | 4/4 |
| 0.4.1 | SmolLM2-1.7B MLP down | 2 | 18.984 → 18.337 | -3.32% | 78.0% → 80.8% | 78.9% → 81.7% | 4/4 |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 3 | 7.385 → 6.776 | -8.26% | 50.2% → 54.6% | 50.7% → 55.3% | 4/4 |
| 0.4.1 | SmolLM2-1.7B MLP down | 3 | 18.870 → 18.219 | -3.46% | 78.7% → 81.5% | 79.5% → 82.4% | 4/4 |
| 0.4.1 | DeepSeek-V3 standalone KV-A | 4 | 7.341 → 6.640 | -9.58% | 50.7% → 56.1% | 51.3% → 56.7% | 4/4 |
| 0.4.1 | SmolLM2-1.7B MLP down | 4 | 18.857 → 18.293 | -2.90% | 78.9% → 81.3% | 79.8% → 82.2% | 4/4 |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 2 | 7.088 → 6.635 | -6.38% | 51.9% → 55.4% | 52.5% → 56.0% | 4/4 |
| 0.5.5 | SmolLM2-1.7B MLP down | 2 | 18.936 → 18.370 | -3.04% | 78.2% → 80.6% | 79.1% → 81.6% | 4/4 |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 3 | 7.333 → 6.774 | -7.58% | 50.5% → 54.7% | 51.1% → 55.3% | 4/4 |
| 0.5.5 | SmolLM2-1.7B MLP down | 3 | 18.802 → 18.244 | -2.99% | 78.9% → 81.4% | 79.8% → 82.3% | 4/4 |
| 0.5.5 | DeepSeek-V3 standalone KV-A | 4 | 7.259 → 6.633 | -8.60% | 51.3% → 56.2% | 51.9% → 56.8% | 4/4 |
| 0.5.5 | SmolLM2-1.7B MLP down | 4 | 18.791 → 18.354 | -2.32% | 79.2% → 81.0% | 80.1% → 82.0% | 4/4 |

## Catalog coverage

The updated estimate carries forward unchanged entries from the [medium-batch catalog](medium-catalog.md). Each projection and token count has equal weight. The ideal reference uses hardware peaks and the fused reference uses measured bandwidth and kernel throughput.

| FlyDSL | Median ideal | ≥85% ideal | Median fused | ≥85% fused |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 81.31% | 178/399 | 90.64% | 296/399 |
| 0.5.5 | 81.09% | 180/399 | 90.71% | 296/399 |
