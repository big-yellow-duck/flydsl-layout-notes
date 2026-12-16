# R9700 · Packed scale reads at M=128 and remaining roofline gaps

[399-case catalog](gfx1201-vllm-tall-words-isolated-catalog.csv) · [Per-card times](gfx1201-vllm-tall-words-isolated.csv) · [Paired comparison](gfx1201-vllm-tall-words.csv) · [Prior selector](lds-words.md)

Four projections account for **73 of the 81 cases** below 85% of the measured fused roofline on both FlyDSL versions. DeepSeek KV-A has the largest absolute gap. At M=8192 the BF16 layer takes 605.2 µs on 0.4.1 and 600.0 µs on 0.5.5. Reaching 85% would require saving about 63 and 58 µs respectively. Qwen BA has the lowest percentage at M=6, where the entire layer takes only 3.7 µs.

## Which shapes still fall below 85%?

The [reference measurements](README.md) use the same BF16 input and output byte counts for both comparisons. The **fused roofline** uses each card’s streaming bandwidth and its register benchmark with LUT decode, FP8 WMMA and K16 scaling. The **hardware roofline** uses 640 GB/s and 383 dense FP8 TFLOP/s. At M ≥ 256 the median is 94.9–95.6% of the fused reference and 35.9–36.4% of hardware. The gap between these references reflects the cost of the instruction mix even in the register benchmark.

| FlyDSL | Fused median | ≥85% fused | Hardware median | ≥85% hardware |
| --- | ---: | ---: | ---: | ---: |
| 0.4.1 | 93.3% | 316/399 | 84.5% | 198/399 |
| 0.5.5 | 92.8% | 318/399 | 84.7% | 199/399 |

The catalog refresh covers all 19 projections at M=128 and the two affected QKV projections at M=1024 per compiler. The remaining 378 cases retain their [previous measurements](gfx1201-vllm-lds-words-isolated-catalog.csv). Cases have equal weight regardless of model frequency. Counts include results above 95% as meeting the target.

Ranges include only tested M values. We measured M = 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192. Each table lists the M values below 85% on both versions and the additional misses specific to each compiler. The lowest percentage is the mean of the two versions at the worst M for that projection.

### Measured fused roofline

| Projection | N × K | Both | Only 0.4.1 | Only 0.5.5 | Lowest mean |
| --- | ---: | --- | --- | --- | ---: |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | All | — | — | 39.6% at M=64 |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 1–1024, 4096, 8192 | — | — | 14.4% at M=6 |
| Qwen3 30B-A3B QKV | 5120 × 2048 | 1–256 | — | — | 63.6% at M=64 |
| SmolLM2-1.7B MLP down | 2048 × 8192 | 1–256 | 2048 | — | 70.7% at M=64 |
| Llama 3.1 8B QKV | 6144 × 4096 | 32, 64 | — | — | 78.3% at M=64 |
| Qwen3.8-27B Attention output | 5120 × 6144 | 32, 64 | — | — | 79.6% at M=64 |
| Gemma 3 12B text QKV | 8192 × 3840 | 32, 64 | — | — | 83.4% at M=64 |
| Qwen3 14B QKV | 7168 × 5120 | 64 | — | — | 81.4% at M=64 |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 64 | — | — | 83.6% at M=64 |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | — | 64 | — | 85.1% at M=64 |

### Hardware roofline

| Projection | N × K | Both | Only 0.4.1 | Only 0.5.5 | Lowest mean |
| --- | ---: | --- | --- | --- | ---: |
| SmolLM2-1.7B MLP down | 2048 × 8192 | All | — | — | 31.0% at M=2048 |
| DeepSeek-V3 standalone KV-A | 576 × 7168 | All | — | — | 31.1% at M=2048 |
| Qwen3 30B-A3B QKV | 5120 × 2048 | All | — | — | 33.4% at M=512 |
| Qwen3.8-27B Linear attention BA | 96 × 5120 | 1–1024, 4096, 8192 | — | — | 14.2% at M=6 |
| Llama 3.1 8B QKV | 6144 × 4096 | 2, 32–8192 | — | — | 35.1% at M=2048 |
| Gemma 3 12B text QKV | 8192 × 3840 | 32–8192 | — | — | 33.5% at M=2048 |
| Qwen3.8-27B Attention output | 5120 × 6144 | 32–8192 | — | — | 33.9% at M=2048 |
| Qwen3.8-27B Linear attention QKVZ | 16384 × 5120 | 64–8192 | — | — | 33.6% at M=512 |
| Mistral NeMo MLP down | 5120 × 14336 | 64–8192 | — | — | 34.0% at M=1024 |
| Qwen3 14B QKV | 7168 × 5120 | 64–8192 | 32 | — | 34.5% at M=2048 |
| Phi-3.5 Mini merged gate/up | 16384 × 3072 | 64–8192 | — | — | 34.6% at M=512 |
| Qwen3.8-27B Full attention QKV | 14336 × 5120 | 64–8192 | — | — | 35.6% at M=512 |
| Llama 3.1 8B MLP down | 4096 × 14336 | 128–8192 | — | — | 34.0% at M=1024 |
| Qwen3.8-27B MLP down | 5120 × 17408 | 128–8192 | — | — | 34.0% at M=1024 |
| Llama 3.1 8B MLP gate/up | 28672 × 4096 | 128–8192 | — | — | 34.2% at M=512 |
| Mistral Small 3.2 24B text MLP down | 5120 × 32768 | 128–8192 | — | — | 35.0% at M=512 |
| Qwen3 32B MLP gate/up | 51200 × 5120 | 128–8192 | — | — | 35.5% at M=512 |
| Llama 3.3 70B MLP down | 8192 × 28672 | 128–8192 | — | — | 35.8% at M=512 |
| Qwen3.8-27B MLP gate/up | 34816 × 5120 | 128–8192 | — | — | 36.7% at M=512 |

## What changed

The [M=128 screen](../../../../../../../experiments/nvfp4-rdna4/README.md#screening-scale-reads-at-m128) identified two ways to reuse the existing packed weight layout. Both read four K16 scales in a single LDS word and select the appropriate byte as each group is converted. The selector keeps the existing workgroup geometry, split-K, launch count and configuration fields.

* On the 128×64×128 unsplit tile, each lane reads a scale word on demand. A compiler scheduling fence follows every pair of K16 steps. This applies to selected QKV and wide MLP projections at M=97–128. The same QKV tile also appears at M=1024–1280.
* At K=2048 and 4096 < N < 8192, the selected 64×64×128 tile uses four column waves. The kernel updates the eight independent registers of each fragment in reverse order. The [shape checks](tall_shapes.py) cover the neighboring schedules and direct FP8 inputs.

## Confirmation on two R9700s

The paired HIP graphs include BF16 activation conversion and projection. Each GPU ran 82 changed cases and 22 controls per compiler. The two weight rotations use at least 128 MiB and 1 GiB respectively, with reversed capture order. We alternate two inputs and shuffle the replay order over 13 measured rounds after 12 or six warmups. Each round includes a settling replay followed by three timed replays through M=128 and one at larger M. We take the median paired ratio on each card, then the median across cards and geometric mean across shapes. Negative values mean shorter times.

| FlyDSL | Coverage | Faster at 128 MiB | Time change | Faster at 1 GiB | Time change |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4.1 | Changed catalog | 11/11 | −1.73% | 11/11 | −1.72% |
| 0.5.5 | Changed catalog | 11/11 | −2.31% | 11/11 | −2.29% |
| 0.4.1 | All changed | 79/82 | −2.10% | 82/82 | −1.98% |
| 0.5.5 | All changed | 82/82 | −2.45% | 82/82 | −2.30% |
| 0.4.1 | Controls | 15/22 | −0.11% | 10/22 | −0.01% |
| 0.5.5 | Controls | 13/22 | −0.07% | 13/22 | −0.01% |

On 0.4.1 three neighboring cases at N=6144, K=4352 slowed by 0.01%, 0.44% and 0.16% at M=128, 1024 and 1152 respectively. All three improved at 1 GiB. The Qwen3 32B M=128 gate/up improvement on 0.4.1 came from one card. The two-card change was −0.37% and −0.11% respectively.

The separate [catalog timing procedure](sweep_words.py) also showed gains on all 11 changed cases, averaging 1.99% on 0.4.1 and 2.45% on 0.5.5. The [paired timings](gfx1201-vllm-tall-words-catalog.csv) produce different absolute roofline percentages. The tables above use the short catalog procedure to keep measurements consistent across M.

## Verification

Both compilers passed 27 changed kernel builds each with zero spills, scratch operations or private segment allocations. The updated builds use 154–202 VGPRs on 0.4.1 and 198–226 on 0.5.5. All 82 shifted-diagonal cases per compiler matched the reference exactly. The paired graphs compared outputs bit for bit before timing. All 120 selected vLLM tests passed, together with 20 dynamic full-graph calls using the eager backend of `torch.compile`. The 16-sample Qwen3-4B smoke test across 252 layers reproduced the preceding selector’s negative log likelihood of 1.577625 and top-1 accuracy of 68.16%.

## Reproduce the measurements

Run `python fence_results.py --tall` and `python sweep_words.py --rows-128` from this directory to check the [paired archive](gfx1201-vllm-tall-words.json.gz) and [catalog archive](gfx1201-vllm-tall-words-isolated.json.gz) and rebuild the CSVs. For live measurements use a fresh absolute run directory per compiler and the [checkpoint directory](README.md#reproduce). The [control patch](tall-words-control.patch) restores the preceding WMMA code in a separate package.

```bash
set -e
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{__init__,activation,config,wmma}.py "$run/previous/"
control="$PWD/tall-words-control.patch"
(cd "$run/previous" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
python tall_shapes.py
HIP_VISIBLE_DEVICES=0 python audit_cache.py "$run" 0 1 --tall
HIP_VISIBLE_DEVICES=0 python check_ba.py --tall
for i in 0 1; do
    (
        export HIP_VISIBLE_DEVICES=$i
        python repeat_reads.py --tall "$weights" "$run" --index "$i"
        python sweep_words.py --rows-128 --weights "$weights" --output "$run" --index "$i"
    ) &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

To replace the archives with the new measurements, run both commands after both compiler versions finish.

```bash
python fence_results.py --tall --backend "$backend" --data "$run041" "$run055"
python sweep_words.py --rows-128 --data "$run041" "$run055"
```
