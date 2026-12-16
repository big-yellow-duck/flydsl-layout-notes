# R9700 · Narrow prefill and sharing Qwen inputs

[Short batches and streaming loads](narrow.md) · [Full catalog before this change](geometry.md) · [Paired replay data](gfx1201-vllm-prefill.json.gz) · [Shared input benchmark](shared_input.py)

The selector now changes how it converts BF16 inputs for Qwen linear attention BA at N=96, K=5120 and M=3072–12288. It still prepares FP8 activations and token scales once, then runs the same WMMA kernel. The [399-case comparison](geometry.md) includes two cases in this range. We reran all 21 BA batches on each R9700 with both compilers and report the two changed cases below.

## Independent BA projection

A thread loads eight BF16 values in a 128-bit buffer read with cache modifier 6. The 640-thread workgroup handles one token. The converter assigns the highest row to the first workgroup, so it finishes with the rows that WMMA will read first. This ordering aims to increase cache reuse. We measured time without using cache counters. The previous converter used 320 threads with 16 values each in forward order.

Each graph rotates through 486 prepared BA weights and alternates two activation buffers. Times in microseconds are medians across 13 randomized rounds. Changes use the median paired latency ratio. Both percentages use the [same BF16 layer references](README.md#roofline-definitions) as the full comparison.

| FlyDSL | GPU | M | Previous | New | Change | Ideal | Fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | 0 | 4096 | 136.65 | 131.97 | -3.37% | 50.9% | 51.5% |
| 0.4.1 | 1 | 4096 | 137.10 | 131.82 | -3.86% | 51.0% | 51.5% |
| 0.4.1 | 0 | 8192 | 276.86 | 268.02 | -3.14% | 50.0% | 50.5% |
| 0.4.1 | 1 | 8192 | 276.93 | 267.87 | -3.29% | 50.0% | 50.5% |
| 0.5.5 | 0 | 4096 | 135.55 | 130.52 | -3.71% | 51.5% | 52.0% |
| 0.5.5 | 1 | 4096 | 137.54 | 131.63 | -3.87% | 51.0% | 51.6% |
| 0.5.5 | 0 | 8192 | 275.18 | 265.22 | -3.60% | 50.5% | 51.1% |
| 0.5.5 | 1 | 8192 | 279.59 | 270.11 | -3.25% | 49.6% | 50.1% |

The search compared 11 row counts from 3072 through 12288 on each card. The selected variant improved all 44 comparisons. The median time reduction was 3.1% on 0.4.1 and 3.4% on 0.5.5. At 2048 rows it took 11.7–12.0% longer, so that batch retains the forward converter. The case at M=8192 still spends much of its time on the input path. A separate screen on 0.5.5 took 77–80 µs with FP8 activations ready and 276–282 µs with BF16 input. The difference includes temporary storage and cache effects.

## Sharing one conversion across two projections

The sequential Qwen GDN path can pass the same hidden states to QKVZ (N=16384) and BA (N=96). This experiment gives each projection its own weights and tensor multiplier. For both shared cases, QKVZ's converter produces E4M3 activations and per-token scales once. Both WMMA calls consume that pair within the same graph. The independent control runs each layer through its regular vLLM dispatch.

The table reports combined latency for both projections. Baseline times are means of the two GPU medians in microseconds. Each change shows the range of the two paired medians, one per GPU. Each graph contains four projection pairs. Each of 13 randomized rounds replays each graph five times through M=256 and once for larger batches.

| M | Independent 0.4.1 | QKVZ first | BA first | Independent 0.5.5 | QKVZ first | BA first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 93.55 | -3.01% to -2.86% | -3.01% to -2.77% | 93.31 | -3.07% to -2.92% | -3.00% to -2.97% |
| 64 | 105.56 | -3.24% to -2.44% | -3.04% to -2.26% | 108.22 | -2.99% to -2.82% | -3.97% to -3.21% |
| 128 | 172.00 | -1.70% to -1.07% | -1.31% to -1.23% | 174.02 | -1.93% to -1.37% | -1.68% to -0.60% |
| 256 | 332.79 | -0.18% to -0.09% | -0.89% to -0.80% | 321.70 | -0.06% to +0.05% | -1.48% to -0.16% |
| 512 | 639.21 | -1.85% to -1.79% | -1.85% to -1.27% | 665.41 | -2.71% to -1.23% | -2.02% to -1.94% |
| 1024 | 1271.65 | -2.02% to -1.93% | -2.56% to -2.39% | 1272.10 | -2.94% to -2.14% | -3.10% to -1.76% |
| 2048 | 2553.67 | -2.10% to -1.89% | -2.26% to -2.24% | 2473.37 | -1.72% to -1.49% | -2.40% to -2.01% |
| 4096 | 5070.71 | -1.68% to -1.62% | -1.92% to -1.88% | 4941.55 | -1.84% to -1.74% | -2.11% to -1.95% |
| 8192 | 10112.13 | -1.65% to -1.62% | -1.75% to -1.74% | 9841.31 | -1.62% to -1.53% | -1.81% to -1.72% |

Sharing requires a caller that owns both projections and can establish that they use the same input and quantization. The per-layer selector has no such guarantee. This benchmark uses W4A16 with BF16 inputs and dynamic per-token conversion. W4A4 can round the input differently for each layer. No cross-call cache was added.

## Checks and search data

Both compilers emitted 24 VGPRs per lane, 10 SGPRs and 80 bytes of LDS for the new converter. Neither emitted register spills, scratch operations or private segment bytes. At M=3073, 4096 and 8192 the FP8 bytes and FP32 token scales exactly matched vLLM dynamic quantization, including zero, tiny and large rows. The sampled relative L2 error for the updated BA dispatch peaked at approximately 0.001951. The last outputs of both shared projections and the independent BA replay matched the corresponding controls bit for bit. The vLLM checkout passed 62 RDNA 4 tests and 212 calls through dynamic full-graph compilation.

In the compressed JSON, suffix 41 indicates FlyDSL 0.4.1 and 13 indicates 0.5.5. Times are microseconds per layer or projection pair.

* `ba` holds all 21 BA batches per GPU, `isa` the converter metadata and `shared` the paired projections.
* In the screening runs, 0 denotes the unchanged BF16 layer and −1 denotes the prepared FP8 core. The initial screen uses nine measured rounds and checks output equality. The `dir` runs use 20 prepared layers. The final three digits encode BF16 values per thread. Prefix 1 reverses the regular loads, 2 and 3 use forward and reverse buffer loads, and 4 and 5 add modifier 6. The `bound` runs test 5008 with the full 486 layers and 13 rounds.
* `run13` and `reuse13` try smaller row blocks with 32 prepared layers. Positive keys give block sizes. The second pass releases temporary buffers between blocks. Both passes retained the full-batch WMMA schedule. Splitting 8192 rows into two halves saved about 1% on BA and increased time for DeepSeek KV-A. We kept the two-launch path.

## Replay

For this historical run, first apply the [short-batch control patch](narrow-control.patch) in the backend’s `rdna4` folder of a disposable checkout. Run from this directory with an absolute path to the updated vLLM checkout in `vllm`, the [checkpoint directory](README.md) in `weights` and a fresh absolute path in `run` per GPU and compiler. Set `HIP_VISIBLE_DEVICES` to the GPU under test. Projection index 16 selects BA.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4/rdna4"
mkdir -p "$run/previous" "$run/draft"
cp "$backend"/{config,activation,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/prefill-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
cp "$run"/previous/*.py "$run/draft/"
for patch in geometry-control tiles-control scales-control retile-control eight-control decode-control previous; do
    control="$PWD/$patch.patch"
    (cd "$run/draft" && git apply --no-index "$control")
done
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
python compare.py "$weights" "$run" --geometry --index 16 --total 19
python shared_input.py "$weights" "$run/shared.json"
```
