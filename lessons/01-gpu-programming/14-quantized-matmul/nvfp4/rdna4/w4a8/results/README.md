# R9700 · Initial vLLM NVFP4 roofline

[M=128 and remaining roofline gaps](tall-words.md) · [Packed WMMA scale reads](lds-words.md) · [Streaming dot reads](dot-stream.md) · [Short BA and two-row KV-A](halves.md) · [Scale reads and register order](fragment-scale.md) · [Streaming weights in fused WMMA](short-reads.md) · [BF16 maxima in LDS](peaks.md) · [Fused WMMA at small M](fused-fence.md) · [WMMA instruction scheduling](fence.md) · [Four column waves for wider QKV](band.md) · [Five row fragments](panel.md) · [BF16 reads and KV-A prefill](pipeline.md) · [Weight cache hints](cache.md) · [Narrow dot reads and split-K partials](arrivals.md) · [Eight-row WMMA and final barriers](waves.md) · [Full selector rerun and fused QKV](qkv-pairs.md) · [DeepSeek KV-A reads and prefill](kv-reads.md) · [Packed BF16 maxima at M=5–16](packed-max.md) · [Two and four rows in fused WMMA](short.md) · [Medium batches and narrow grids](medium.md) · [Split-K weight reads](hints.md) · [Two KV-A buffers](reuse.md) · [KV-A conversion and projection](mixed.md) · [Tiles for M=33–64](midrows.md) · [M=64 row waves](rowwaves.md) · [KV-A prefill grid](grid.md) · [Narrow dot and BA fusion](ba.md) · [KV-A workgroup tiles](kva.md) · [Workgroup split-K order](interleave.md) · [Narrow WMMA conversion](reciprocal.md) · [Pipelined KV-A prefill](chunks.md) · [Paired token scales](vectors.md) · [Overlapping KV-A conversion](overlap.md) · [Paired LDS reduction for BA](pairs.md) · [Split-K counter initialization](counters.md) · [Streaming reads on 64-row tiles](streaming.md) · [Narrow projection fusion](panels.md) · [Alternating K stages](striped.md) · [Short batches and streaming loads](narrow.md) · [Narrow prefill and shared inputs](prefill.md) · [Four column waves and full-panel fusion](geometry.md) · [Two WMMA tiles](tiles.md) · [Packed group scales](scales.md) · [Medium batches](retile.md) · [Eight-row conversion](eight.md) · [Earlier decode pass](decode.md)

[Fused dot and dynamic activation dispatch](dispatch.md)

[See the tuned selector and the paired comparison](selector.md) for the next run.

This is the preliminary selector from [draft PR #74581](https://github.com/vllm-project/vllm/pull/74581) at [10a409c](https://github.com/big-yellow-duck/vllm/commit/10a409cac671068e54a0090070dcba89dcbcfc3d). No schedules were retuned. The workload follows the [RDNA 3 model catalog](../../../rdna3/w4a16/results/gfx1151-vllm-model-shapes.md) and [small-batch sweep](../../../rdna3/w4a16/results/gfx1151-vllm-pr-ready.md).

[Per-projection tables and geometric means](tables.md) · [399 cases in CSV](gfx1201-vllm-initial.csv) · [Raw HIP samples, schedules, compiler metadata and probes](gfx1201-vllm-initial.json.gz)

## How close is the typical projection?

Each cell is the **median across 19 projections**. The core begins with prepared E4M3 activations and FP32 token scales. The BF16 layer runs vLLM's weight-only path, including dynamic per-token FP8 quantization. Both return BF16. The ideal columns use the R9700's published bandwidth and dense FP8 throughput. The fused columns use measured streaming bandwidth and a register-only loop that includes NVFP4 lookup and group scaling.

| M | Core / ideal | BF16 layer / ideal | Core / fused | BF16 layer / fused | BF16 layer TFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91.0% | 85.1% | 92.1% | 86.1% | 1.9 |
| 16 | 89.1% | 84.7% | 90.2% | 85.7% | 30.4 |
| 32 | 82.9% | 73.6% | 83.9% | 74.5% | 51.6 |
| 64 | 67.5% | 61.9% | 68.3% | 62.5% | 83.0 |
| 128 | 40.7% | 39.5% | 72.4% | 66.9% | 98.2 |
| 256 | 31.6% | 29.0% | 85.7% | 78.4% | 111.0 |
| 512 | 33.9% | 32.1% | 90.7% | 85.6% | 123.0 |
| 2048 | 34.5% | 32.8% | 91.8% | 87.6% | 125.3 |
| 8192 | 34.9% | 33.3% | 92.8% | 89.1% | 127.4 |

**Coverage matters.** At M=1, 13 cores and 10 complete layers reach 85% of ideal. Two narrow shapes pull the layer geometric mean down to 61.2%. Across the 95 main cases the layer geometric mean is 36.9% of ideal and 71.3% of the fused reference. The RDNA 3 report uses a measured BF16 GEMM reference on a different device. Its percentages are not directly comparable.

## Where to tune first

1. **Narrow projections at small M.** Qwen BA launches just six 16-column workgroups at M=1. DeepSeek KV-A launches 36. Both use one wave per group without K splitting. Test splitting K across more workers and compare with packed FP8 dot on those shapes. The logical minimum for BA is below one microsecond, so compare absolute latency as well as percentages.
2. **M=64–128 across models.** At M=64 no core reaches 85% of ideal. At M=128 only two cores reach 85% of the fused reference. Try smaller tiles and additional K parallelism where the grid is small. The selector specializes Qwen down, but its gate preset tests N=17408. vLLM's merged gate/up has N=34816 and uses the generic preset.
3. **Conversion on narrow prefill.** At M=8192, 18 of 19 cores reach at least 85% of the fused reference. The median layer time is 5.2% above core time, but DeepSeek KV-A takes 792 µs versus 509 µs and Qwen BA takes 293 µs versus 111 µs. Measure reuse of quantized inputs for projections sharing activations. The layer–core gap also includes differences in temporary storage and cache behavior.

| M=1 projection | N × K | Core µs | BF16 layer µs | Ideal BF16 layer µs | Layer / ideal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B BA | 96 × 5120 | 16.36 | 19.85 | 0.45 | 2.3% |
| DeepSeek-V3 KV-A | 576 × 7168 | 19.86 | 23.53 | 3.65 | 15.5% |
| SmolLM2-1.7B down | 2048 × 8192 | 25.31 | 28.99 | 14.78 | 51.0% |
| Qwen3 32B gate/up | 51200 × 5120 | 240.84 | 244.73 | 230.58 | 94.2% |

## Roofline definitions

Use logical dimensions with M tokens, N outputs and K inputs. The ideal time assumes one read of each input and one write of the output. The packed weights consume half a byte per element, plus one E4M3 scale per 16 elements and one FP32 tensor multiplier per matrix.

```text
work          = 2 M N K
common_bytes  = 9 N K / 16 + 4 + 2 M N
core_bytes    = common_bytes + M K + 4 M
layer_bytes   = common_bytes + 2 M K
ideal_us      = max(bytes / 640e3, work / 383e6)
percent       = 100 × ideal_us / median_us
```

The [theoretical limits](../01-fused-matmul/results/README.md) are 640 GB/s and 383 dense FP8 TFLOP/s. The BF16 layer has a larger logical input than the core, so its percentage can be higher even when its latency is longer. The ideal model excludes panel padding, intermediate FP8 materialization, redundant loads, split-K scratch, launch latency and partial tiles. All their actual costs during graph replay are timed.

The two measured references replace the bandwidth and compute terms using the corresponding card below. Streaming bandwidth is the best median over 256 and 512 MiB reads with 2048, 4096 or 8192 FP32 elements per block. [Lesson 03](../03-compute-roofline/README.md) provides both register loops. Its fused loop includes LUT decode and K16 scaling. It is a diagnostic for this instruction mix. Different schedules and clock rates can exceed 100% of this reference.

| R9700 shard | Stream GB/s | FP8 WMMA TFLOP/s | Fused loop TFLOP/s |
| --- | ---: | ---: | ---: |
| 0 | 633.2 | 259.39 | 146.73 |
| 1 | 632.4 | 253.78 | 139.93 |

## Measurement and validation

- Two gfx1201 cards split the projections by catalog index. Each measurement uses one card and TP=1. The environment used FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and Triton 3.8.0.
- The 95 main and 228 small cases share 19 M=1 results. Five extra token counts (32, 64, 256, 1024, 4096) give 399 unique cases. Six projections use [pinned Qwen checkpoint weights](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4/tree/a07bf63ed441cfa8b58731c2ad1ff60fe243ce91). The other 13 use seeded synthetic NVFP4 weights and scales. All activations are seeded BF16. The catalog records the checkpoint component order for merged weights.
- HIP events measure warmed graph replays with two alternating activation buffers and at least 128 MiB of distinct weight and scale allocations per rotation. Each case uses 13 shuffled paired rounds after three warm rounds, with three rotations per sample through M=128 and one above. Times are per projection. Compilation, weight preparation, W4A4 activation rounding and serving overhead are excluded.
- The last outputs of both graphs matched bit-for-bit and were finite for every case. Up to 32 evenly spaced rows and 32 columns per case were checked against independently unpacked weights and FP32 multiplication of the same quantized activations. The worst relative L2 error was 0.2041% against a 0.5% limit. This checks implementation accuracy after activation quantization.
- All 77 distinct WMMA binaries used 93–221 VGPRs with zero VGPR or SGPR spills, zero private segment bytes and no scratch loads or stores. The binary key includes N, K and the selected configuration. M is dynamic.

## Reproduce

Run `python report.py` here to validate the archive and regenerate the tables and CSV without a GPU. For a fresh run use the vLLM commit above with its ROCm extensions and FlyDSL installed. Run the following from this directory with two idle R9700s. The checkpoint script uses HTTP byte ranges and saves the tensor data outside the repository.

```bash
set -e
run=$(mktemp -d)
python checkpoint.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python audit.py "$run" --total 2 --index "$i"
done
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python benchmark.py "$run" --total 2 --index "$i" &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python bandwidth.py "$run/bw-$i.json"
    mkdir -p "$run/probe$i/results"
    cp ../03-compute-roofline/{measure,solution}.py "$run/probe$i/"
    HIP_VISIBLE_DEVICES=$i python "$run/probe$i/measure.py"
done
python report.py "$run"
```
