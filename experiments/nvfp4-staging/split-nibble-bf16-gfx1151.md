# Split-nibble BF16 lookup for fixed-scale NVFP4

The split-nibble repack sped up gate M=64 by 2.9–3.4% and gate M=128 by 0.7–1.5% on Radeon 8060S. All other tested shapes were within 1.1% in paired forward latency. The prototype increased one-time preparation from about 0.7 ms to 5.2 ms per projection. On gate M=64, dividing the extra preparation time by the forward savings gives roughly 280–400 forwards to break even. The installed NVFP4 lesson retains its current decoder.

## Decode change

Lesson 06 already uses a 4 KiB palette containing the BF16 magnitudes after applying both NVFP4 scales. The baseline gathers the low and high bytes for the even and odd K positions, builds BF16 pairs, then reorders the pairs into contiguous K. The candidate puts K0–3 in the low nibbles and K4–7 in the high nibbles of each prepared word. The decoder can then build BF16 pairs in order. It still XORs the weight sign into the palette's sign bit because either NVFP4 scale can make the palette entry negative. Each group still loads eight packed bytes, one scale byte and one 16-byte palette row. [MXFP4 reference](../mxfp4-w4a16-optimization/results/split-nibble-lut-gfx1151.md) · [NVFP4 prototype patch](split-nibble-bf16.patch)

For gate M=64, the generated kernel went from 192 to 128 static `v_perm_b32` sites. The next-free VGPR index rose from 207 to 209. Both variants allocated 4096 LDS bytes. Both variants used zero private bytes per thread. The forward benchmark holds the launch schedule and LDS layout fixed.

## Forward timings

The input weights are layer-0 down (N=5120, K=17408) and gate (N=17408, K=5120). The original sweep covered M=1, 16, 32, 64, 128, 256 and 512 on both projections. Each row uses the embedded fixed-scale scheduling preset from the pinned lesson, which matched its installed table. Gate M=512 uses the generic fixed-scale fallback.

The time columns give the median of three seed medians. Change is the median of the seed-wise medians of paired batch ratios. Each seed runs 11 shuffled batches of five single-GEMM graph replays. GPU events inside the graphs measure the full forward, including split-K reduction where applicable. Preparation runs before capture and is timed separately over nine warmed repetitions.

| Run | Projection | M | Baseline ms | Candidate ms | Paired change |
| --- | --- | ---: | ---: | ---: | ---: |
| Sweep | Gate | 64 | 0.3950 | 0.3838 | −2.9% |
| Repeat | Gate | 64 | 0.4149 | 0.4008 | −3.2% |
| Sweep | Gate | 128 | 0.7006 | 0.6901 | −1.5% |
| Repeat | Gate | 128 | 0.7425 | 0.7351 | −1.0% |
| Archived benchmark sweep | Gate | 64 | 0.4220 | 0.4060 | −3.4% |
| Archived benchmark repeat | Gate | 64 | 0.4229 | 0.4089 | −3.1% |
| Archived benchmark sweep | Gate | 128 | 0.7459 | 0.7397 | −1.1% |
| Archived benchmark repeat | Gate | 128 | 0.7534 | 0.7503 | −0.7% |

Each sweep and repeat used three activation seeds. The archived benchmark reran both sets using a safetensors subset with the same six tensor hashes. All timed GEMMs agreed bit for bit and passed a separate BF16 reference GEMM, an output guard check and a sign-flipped graph replay. The standalone candidate also passed the lesson's repack check, signed E4M3 scale-byte check, three LDS modes and split-K tail cases. [Raw samples, tensor hashes and ISA counts](split-nibble-bf16-gfx1151.json.gz)

## Reproduce

The benchmark compiles standalone copies of the pinned baseline and the experiment patch in a temporary directory. Use the [Qwen3.8-27B NVFP4 checkpoint](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615af3548b88e2d8e382457bc705b00479cf/model.safetensors) or its six layer-0 projection tensors in a safetensors subset. Timing requires `safetensors` on the Python import path.

```bash
bench=experiments/nvfp4-staging/benchmark_split_nibble_bf16.py
OMP_NUM_THREADS=4 pixi run --locked python "$bench" --check-only
OMP_NUM_THREADS=4 pixi run --locked python "$bench" "$checkpoint" \
    --output /tmp/nvfp4-split-sweep.json
OMP_NUM_THREADS=4 pixi run --locked python "$bench" "$checkpoint" \
    --projections gate --rows 32 64 128 --seeds 3037 3041 3049 \
    --output /tmp/nvfp4-split-repeat.json
```
