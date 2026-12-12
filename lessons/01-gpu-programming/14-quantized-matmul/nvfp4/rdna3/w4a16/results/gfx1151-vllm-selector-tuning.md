# gfx1151 NVFP4 selector validation

The retuned selector improved median latency at all 41 listed points where it
chose a different route or tile. The number of listed points reaching at least
85% of the empirical roof rose from 44 to 62. The remaining 33 points are below
85%.

| Sample | Points | Changed | Geometric mean latency reduction | Points at ≥85% of roof |
| --- | ---: | ---: | ---: | ---: |
| Model shape list | 95 | 41 | 6.2% | 44 → 62 |
| Other shape probes | 103 | 53 | 12.1% | 12 → 23 |
| Boundary retests | 14 | 10 | 15.4% | 2 → 5 |
| Final held-out shapes | 10 | 9 | 25.6% | 2 → 5 |
| Qwen3.8 MLP down sweep | 15 | 3 | 7.6% | 6 → 9 |

## Model shape list

Cells report **roofline time ÷ measured time**. Cells with a different selector
choice show **PR selector → retuned selector**. The roof uses 244.7 GB/s and
33.90 BF16 TFLOP/s on Radeon 8060S. It counts padded NVFP4 weights and scales
plus BF16 input and output once. See the earlier shape catalog for checkpoint
sources and the calibration method. [Shape catalog and empirical roofline](gfx1151-vllm-model-shapes.md)

| Projection | N × K | M=1 | M=128 | M=512 | M=2048 | M=8192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | 45.1% → 70.5% | 53.0% → 65.2% | 65.8% → 74.5% | 58.4% → 78.0% | 63.5% → 87.1% |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 65.6% → 76.1% | 66.2% → 71.0% | 74.7% → 91.1% | 73.8% → 82.0% | 84.4% |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 79.1% | 85.1% | 91.8% | 92.9% | 93.0% |
| Mistral NeMo MLP down | 5120 × 14336 | 77.5% → 85.2% | 69.9% → 88.9% | 96.1% | 94.7% | 92.7% |
| Llama 3.1 8B QKV | 6144 × 4096 | 75.7% → 77.0% | 79.9% → 88.6% | 80.6% → 90.5% | 87.1% | 88.7% |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 79.7% → 85.2% | 85.7% | 93.2% | 92.6% | 92.2% |
| Llama 3.1 8B MLP down | 4096 × 14336 | 77.6% → 85.0% | 67.2% → 75.1% | 76.3% | 84.1% | 87.8% |
| Qwen3 14B QKV | 7168 × 5120 | 77.5% → 82.9% | 79.2% → 87.2% | 92.8% | 91.3% | 90.6% |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 66.7% → 71.9% | 82.8% → 89.7% | 89.7% | 73.3% → 84.6% | 72.2% → 86.0% |
| Gemma 3 12B text QKV | 8192 × 3840 | 83.6% | 79.3% → 86.1% | 83.9% → 91.7% | 93.9% | 92.3% |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 83.9% | 70.6% → 84.1% | 92.9% | 78.3% → 81.6% | 78.0% → 82.4% |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 89.0% | 78.3% → 83.0% | 93.0% | 90.9% | 92.2% |
| Llama 3.3 70B MLP down | 8192 × 28672 | 70.6% → 87.5% | 79.6% → 89.2% | 82.0% → 83.4% | 87.6% | 86.0% |
| Qwen3.8-27B MLP down | 5120 × 17408 | 83.8% | 78.4% → 91.7% | 95.6% | 97.3% | 102.0% |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 87.7% | 80.3% → 85.3% | 94.9% | 92.6% | 99.7% |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 81.1% → 88.8% | 85.7% | 90.2% | 90.4% | 90.0% |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 19.7% → 33.9% | 39.4% → 57.2% | 54.1% → 70.5% | 75.4% | 61.5% |
| Qwen3.8-27B Attention output | 5120 × 6144 | 71.6% → 77.7% | 69.1% → 93.1% | 87.6% | 88.9% | 86.8% |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 76.2% → 80.1% | 83.4% | 91.2% | 91.1% | 92.9% |

## Benchmark coverage

Both selectors ran on the same inputs in each BF16 pair with at least 64 MiB of
pointer-distinct packed weights. The Qwen3.8 rows use checkpoint weights in
W4A16. The other shapes use seeded NVFP4 data. Most comparisons used nine HIP
graph timing rounds. The boundary retests and the final held-out pass used 11
rounds. The 10 final held-out shapes were chosen after freezing the selector.

The HIP graph correctness suite passed 15 tests. The Qwen3.8 MLP down sweep
covers powers of two from M=1 through M=8192 and adds M=257. Four FP16 checks
exercised narrow decode, medium prefill, and two row splits. The listed BF16
and the FP16 choices were checked again against the final shape rules.
[Timing samples, config choices and source hashes](gfx1151-vllm-selector-tuning.json.gz)

For Qwen3.8 MLP down at M=257, the two row schedules cut measured latency from
3.000 ms to 1.508 ms and reached 89.6% of the empirical roof. At M=64, the
deeper K stage cut latency from 0.554 ms to 0.394 ms and reached 85.5%.

The largest paired median latency ratio among the changed BF16 points was
0.989× at M × N × K = 2048 × 8192 × 2048. The largest ratio in the FP16
checks was 1.001×, within the timing spread of the original schedule.

For the Qwen3.8 BA projection at M=1, the packed matrix-vector route took
4.57 µs. The 85% target gives a 1.82 µs budget. A one-store graph node took
1.71 µs on this device. A contiguous read-and-reduce control took 3.35 µs
for a 286,720-byte payload, rotating across 235 buffers.
