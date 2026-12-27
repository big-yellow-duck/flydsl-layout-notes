# Choosing NVFP4 expert panels on gfx1151

**Start with K alignment when looking for an alternative to 64×64.** On six held-out shapes the ratio-only policy saved 0.05% in the complete layer, effectively flat. Alignment saved 0.58%. Most of the benefit came from moving away from native rows in the first place. For frozen weights, benchmark both projections together before committing to a layout. Keep checkpoint rows for a single invocation. These results stay in experiments.

[Per-projection results](results/stages.csv) · [Full-layer results](results/layers.csv) · [Selection code](policy.py) · [Earlier layout sweep](../nvfp4-moe-prepared/README.md)

The [wave ownership follow-up](../nvfp4-moe-ownership/README.md) tests 16- and 32-row waves, shared and duplicated K loads, and separate launches for short work items.

## How much does shape selection buy?

The table shows latency saved on the held-out shapes. Positive means faster. Each column uses 100 × (1 − geometric mean of candidate/control median times). The projections column covers 24 measurements with equal weight. The layer columns cover 12 calls, six per token count. Each candidate and the square and native controls use a cached expert palette here.

| Policy | Projections vs 64×64 | Layer vs 64×64 | 8 tokens | 632 tokens | Layer vs native |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 | 0 | 0 | 0 | 0 | +7.71% |
| Prior 16×128 | −0.97% | −1.18% | −1.18% | −1.18% | +6.62% |
| Constant 32×128 | −0.60% | −0.33% | −0.68% | +0.01% | +7.40% |
| Aspect | −0.01% | +0.05% | −0.31% | +0.42% | +7.76% |
| Alignment | +0.54% | +0.58% | +1.27% | −0.12% | +8.24% |
| Tuned on target projections | +1.18% | +1.04% | +1.74% | +0.34% | +8.67% |

The 8- and 632-token columns compare full layers to 64×64. Alignment beat the square control on eight cases, chose exactly the same panels twice and lost twice. At H = 2560, I = 640, the 8-token call went from 682.51 to 655.47 µs, while the 632-token call went from 3468.51 to 3472.41 µs. The largest loss was 2.66% at H = 2048, I = 640 and 632 tokens. The tuned policy beat cached native on all 12 held-out calls, but against square it had seven wins, three losses and two inconclusive results.

On the 24 training cases the full-layer gain over square was 0.91% for aspect and 1.29% for alignment. Across all 36 cases alignment saved 1.05% over square with 26 wins, two identical layouts, six losses and two inconclusive comparisons. Against cached native it saved 6.20% with 32 wins and four losses. Including conversion, every repacking policy lost all 36 comparisons against stock lesson 11. None qualifies for the lesson sequence.

**Same ratio, different layouts.** These held-out down projections all have N/K = 2. The isolated optimum is the panel minimizing geometric mean time across both token counts. Tiny margins such as 0.13% give little reason to switch.

| N × K | Best shared panel | Saved vs square | Alignment choice |
| --- | --- | ---: | --- |
| 1792 × 896 | 8×128 | 0.13% | 64×64 |
| 1920 × 960 | 16×64 | 1.09% | 64×64 |
| 3072 × 1536 | 32×128 | 4.01% | 32×128 |

Across all 36 matrices, just six had the same lowest median at both token counts. For example the 1280 × 2048 gate/up reader preferred native rows at eight tokens, while 64×256 was fastest at 632. For a deployment dominated by one token regime, use its traffic mix when tuning. The equal-weight rule here is a compromise.

## Does conversion pay for itself?

For the alignment rule, preparing both packed banks plus one invocation cost 4.06× stock lesson 11 on the held-out grid by geometric mean. For the 11 held-out cases with a steady win against stock, the estimated number of identical calls needed to recover setup was 10–273. At H = 3072, I = 1536 and eight tokens even the steady median exceeded stock. The CSV estimates the first integer call count greater than setup time divided by the median per-call saving. It leaves non-wins blank. This estimate excludes the cost of running an offline tuning sweep and assumes reuse without invalidation.

## What changes when the panel changes?

[Lesson 11](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py) reads the original row-major checkpoint. Here 64×64 is the square control. The earlier prepared layer used 16×128 with a 16×64 fallback. Dimensions are logical FP4 values. Gate/up has (N, K) = (2I, H) and down has (H, I). The gate and up halves remain separate.

Each expert stores both operands as [N/TN, K/TK, TN, TK/unit], with units of 2 for packed weights and 16 for scale keys. Panels contain complete K16 groups and require no padding here. Each projection gets one layout at load time, shared across requests. No per-token repacking or duplicate production copies are assumed. The benchmark keeps several versions resident to interleave timings.

TN and TK change which addresses neighboring lanes read. **They do not change the number of waves launched.** At eight tokens a wave divides its lanes into groups based on the largest power of two dividing K/64, capped at 32 lanes for gate/up and 8 for down. At 632 tokens a WMMA lane reads 128 values when K is divisible by 256 and 64 otherwise on this grid. TK = 64 splits a K128 read across two panels with separate scale loads. Holding the compute schedule fixed isolates the layout and its address and load instructions. A test of work distribution across more waves would need a separate launch change.

## Rules fitted to the projection measurements

We tested row-major, TN ∈ {16, 32, 64} crossed with TK ∈ {64, 128, 256}, plus 8×128 and 128×128 when legal. For each rule, each bucket chooses the layout minimizing the geometric mean of median latency relative to 64×64. Both token counts and each projection carry equal weight. We halve TK until it divides K. For the two special heights, an unavailable panel first falls back to height 16 or 64. The rules below include the fitted labels before those fallbacks.

| Policy | Choice for one (N, K) |
| --- | --- |
| Constant | 32×128 |
| Aspect | 32×64 for N/K ≤ 1.25, 32×128 through 2.25, then 64×256 |
| Alignment | 32×128 if K is divisible by 512, otherwise 32×64 if divisible by 256, otherwise 64×64 |
| Tuned | Measure both token counts on the target projection, then keep the best shared panel or native rows |

Aspect had an extra cut at 0.75 and alignment at multiples of 1024. Adjacent buckets learned the same choice. The tuned row uses measurements on **each target shape**, so it is a reference for offline calibration. Only the full-layer run uses fresh inputs for this row.

## Measurement and checks

* Hardware was a Radeon 8060S (gfx1151) with PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and FlyDSL 0.4.1. All weights, hidden states and routes were synthetic. We held E = 128, top-k = 8, SiLU and BF16 fixed. Routing draws precede all shape-dependent draws. The projection sweeps touched 50 experts at eight tokens and all 128 at 632 tokens.
* The training grid crossed H ∈ {1536, 2048, 2304} and I ∈ {512, 768, 1024, 1152}. The six other shapes test changes in scale, ratio and alignment. The bucket definitions and objective stayed fixed. Only training samples determined the bucket choices.
* Projection sweeps use seed 611 with lesson 11's worklist. They time gate/up including activation or down including route weighting, excluding table construction, conversion, scheduling and final reduction. All 790 legal layout and projection combinations passed. Each candidate must match the original lesson's intermediate tensor exactly both eagerly and on replay. Each graph occupies each timing position twice.
* Full-layer runs use seed 1672. They cover scheduling where needed, both projections, activation, weighting and reduction. Replays must match lesson 11 exactly on changed IDs including duplicate, negative and out-of-range IDs, then on restored IDs. Short direct batches use route-indexed palettes in lesson 11. All cached readers use expert IDs, even when the route count is smaller than E.
* Steady timing reuses prepared weights and the 1 MiB expert palette for both projections combined. Single-use timing starts at checkpoint bytes and includes conversion and palette construction. Stock lesson 11 builds its own palette on every call. Setup measures preparation alone. GPU timings exclude allocation, graph capture, compilation, host dispatch and upstream top-k selection.
* HIP events time interleaved warm graph replays with fixed addresses. At eight tokens each steady sample averages four calls. Other samples use one. Full-layer steady timings use at least 20 rounds. Single-use timings rotate through every position twice. Setup uses six samples. Identical choices share a graph and samples. A win requires both a lower median and a strict majority of faster paired rounds. The CSV labels an identical graph as `same`.

## Reproduce

From the repository root, audit the compressed samples, source hashes, layout choices, coverage, sample counts and both CSVs with Python alone.

```bash
a=experiments/nvfp4-moe-aspect
python3 "$a/report.py"
```

Run the benchmarks sequentially on an idle GPU. The first invocation can take longer to compile the readers. The full-layer program reads both projection files from its output directory.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
out=$(mktemp -d)
pixi run --frozen python "$a/sweep.py" train "$out/train.json"
pixi run --frozen python "$a/sweep.py" test "$out/test.json"
pixi run --frozen python "$a/layer_check.py" "$out/full.json"
python3 "$a/report.py" --results "$out" --write
```

## Does K alignment help standalone dequantization?

For the [format 03 decoder](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/03-wide-loads/solution.py), keep native rows. The K-aligned layout beat the 64×64 control on every gate/up measurement, but lost to native on every gate/up measurement. The contractions in the layer results above consume weights in registers. This test writes a full row-major BF16 tensor.

| Output | Latency saved vs native | Latency saved vs 64×64 |
| --- | ---: | ---: |
| Gate/up weights | −3.30% | +3.07% |
| Down weights | −5.40% | −0.80% |
| Both, equally weighted | −4.35% | +1.15% |

[Run one](results/decode.json.gz) and [run two](results/decode2.json.gz) each use the [five model configurations](../nvfp4-moe-format/README.md#workloads-and-timing), both projections and distinct and repeated expert lists. This uses model-specific expert counts and top-k with seeded synthetic data. Timing starts with prepared packed bytes and scale keys. We changed only their addressing, kept the four-values-per-lane decoder and checked every BF16 output bit against the Torch reference eagerly and on replay. No repacking, dot, activation or route reduction is timed. Each graph gets 24 interleaved warm samples, or 20 when K alignment already chooses the square control. The two rules coincide in 12 of the 40 measurements. Against native the rule lost 38 and won two. Across runs the geometric mean penalty ranged from 3.31% to 5.40%.

```bash
a=experiments/nvfp4-moe-aspect
python3 "$a/dequant_report.py"
out=$(mktemp -d)
for run in decode decode2; do
    FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6 pixi run --frozen python "$a/dequant.py" "$out/$run.json"
done
```
