# R9700 · RDNA 4 NVFP4 layer tuning

[Latest BF16 layer results and roofline coverage](geometry.md)

[Batch results](refined-tables.md) · [Per-shape CSV](gfx1201-vllm-refined.csv) · [Graph samples and ISA audits](gfx1201-vllm-refined.json.gz)

Each comparison covers 399 BF16-input layer shapes on two gfx1201 R9700s. We used the same 19 projections and 21 batch sizes as the [initial run](README.md). The draft uses the original schedule at [10a409c](https://github.com/big-yellow-duck/vllm/commit/10a409cac671068e54a0090070dcba89dcbcfc3d) with vLLM's dynamic quantizer. The middle control uses the [previous activation dispatch](dispatch.md). The final column counts the shapes that reach at least 85% of the measured fused reference.

| FlyDSL | Time vs draft | Time vs previous | Median / ideal | Median / fused | ≥85% fused, draft → previous → final |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.4.1 | −17.6% | −1.8% | 78.5% | 89.2% | 181 → 244 → 265 |
| 0.5.5 | −16.8% | −1.6% | 78.3% | 89.6% | 200 → 245 → 267 |

The median reaches the target range on both compilers. Coverage varies sharply by shape. For N ≥ 2048, the median is 90.1% and 90.3% on FlyDSL 0.4.1 and 0.5.5 respectively. Only one of 42 cases with N=96 or 576 reaches 85% on either compiler (M=2048, N=96). At N=96, K=5120, M=1, reaching 85% would require 0.527 µs for the whole projection. The [small graph control](dispatch.md) alone took 2.18 µs on this system.

The [ideal and fused rooflines](README.md#roofline-definitions) answer different questions. The ideal uses 640 GB/s and 383 dense FP8 TFLOP/s. The fused model uses each card's measured streaming bandwidth and its register-only FP8 WMMA loop with NVFP4 decoding and K16 scaling. Neither model charges a launch cost. Of 399 layers, 152 and 155 reach 85% of the ideal on the two compilers. At M=8192 the median reaches 95.4–97.4% of the fused reference and 35.8–36.6% of the ideal.

## Where the time changed

Median graph times in µs on FlyDSL 0.5.5 include BF16 to FP8 conversion. The pre-split column uses the [selector before this round of split-K tuning](pre-split.patch). A dash means the path stayed unchanged in this round.

| M | N | K | Draft | Previous | Pre-split | Final | Fused, previous → final |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5120 | 2048 | 15.86 | 14.69 | — | 13.15 | 63.6% → 71.0% |
| 16 | 7168 | 5120 | 40.94 | 40.07 | 39.90 | 38.26 | 83.0% → 86.9% |
| 32 | 2048 | 8192 | 47.43 | 23.53 | 22.33 | 21.27 | 67.8% → 75.0% |
| 32 | 5120 | 32768 | 286.94 | 239.65 | 169.39 | 168.57 | 63.8% → 90.7% |
| 32 | 28672 | 4096 | 127.23 | 123.28 | 122.78 | 116.51 | 87.4% → 92.5% |
| 32 | 34816 | 5120 | 189.10 | 178.83 | 179.19 | 175.05 | 90.8% → 92.8% |
| 32 | 51200 | 5120 | 275.92 | 259.60 | 259.30 | 252.19 | 92.0% → 94.7% |
| 64 | 16384 | 5120 | 110.46 | 108.30 | — | 105.01 | 72.9% → 75.2% |
| 64 | 28672 | 4096 | 172.59 | 137.00 | 138.77 | 132.13 | 81.1% → 84.1% |
| 64 | 8192 | 28672 | 305.20 | 291.87 | — | 271.49 | 74.0% → 79.6% |
| 64 | 34816 | 5120 | 227.93 | 199.37 | — | 190.18 | 83.5% → 87.5% |
| 64 | 51200 | 5120 | 328.77 | 284.18 | — | 276.92 | 86.1% → 88.3% |
| 128 | 96 | 5120 | 35.93 | 8.46 | 7.77 | 7.78 | 30.1% → 32.7% |
| 128 | 5120 | 14336 | 202.91 | 166.80 | 165.92 | 151.19 | 80.5% → 88.8% |
| 128 | 5120 | 32768 | 443.29 | 359.65 | 359.00 | 323.96 | 81.4% → 90.4% |
| 128 | 8192 | 28672 | 494.67 | 454.49 | 449.54 | 423.46 | 90.2% → 96.8% |
| 256 | 576 | 7168 | 53.85 | 31.79 | 27.79 | 28.03 | 45.3% → 51.4% |
| 512 | 96 | 5120 | 41.16 | 16.29 | 14.70 | 14.65 | 54.5% → 60.6% |

For one token at K=2048, the fused dot path now handles 16 columns per workgroup on widths divisible by 16 between 2048 and 5120. This changes one catalog case, Qwen3 30B-A3B QKV. Workgroups use four waves each and avoid a separate quantizer launch. M=2 stays on WMMA for this projection. A separate 31-round check at N=2048, 3072, 3584, 4096, 4608 and 5120 measured 8.7–21.9% less time than the updated quantizer plus WMMA across the two compilers. The selector uses fused dot for 15 of the 399 catalog cases.

At M=32 the median reaches 87.3% and 87.4% of the fused reference on FlyDSL 0.4.1 and 0.5.5 respectively. Four waves share a swizzled K128 stage for most medium-width projections. At N=2048 and deep K, all four waves reduce different K slices over the same 16 columns. This cut layer time by 1.4% and 5.0% for K=8192 compared with two K slices and two column waves. Narrow projections use register staging with eight K workers at M=128, N=96 and M=256, N=576. M=512, N=96 uses four workers. All three use K128 stages.

At M=64, four column waves share the activation tile on grids with N ≥ 24576. These grids use the default weight cache policy. At N=28672, K=4096 this reduced full-layer time by 2.9% and 4.6%. The M=64 medians remain at 74.6% and 74.3%. Only the two widest projections reached 85% on both compilers.

The archive includes 60 candidates for four M=64 projections on each compiler. We excluded 12 spilling variants on 0.5.5. In 31 additional rounds with ten graph replays per sample, the default cache policy saved 3.5% and 5.5% at N=28672, K=4096. At N=16384, K=5120 a four-wave K64 stage saved 0.9% on 0.5.5 but cost 3.0% on 0.4.1, so the selector keeps the existing 2×2 wave layout and K128 stage. The longer comparisons are in `long41` and `long13`.

## Split-K follow-up

Compared with the pre-split control, the 204 affected layers took 0.82% and 1.08% less time in the geometric mean. The 85% fused coverage count rose from 249 to 265 on 0.4.1 and from 250 to 267 on 0.5.5.

* **M ≤ 16.** For 2048 ≤ N ≤ 8192 and 3072 < K ≤ 8192 the selector uses weight cache modifier 6. At 5120 < N ≤ 7168 it also uses four K slices with one stage per iteration. All 60 affected cases improved on each compiler, with geometric mean time reductions of 1.8% and 1.9% against the pre-split control.
* **M=128.** A 128×64 tile with a 2×2 wave layout reuses decoded weights across the full row tile. For aligned output widths in (2048, 8192] and K ≥ 5120, two workgroups split K to keep the grid large enough. Across the eight affected projections with N > 576, the geometric mean time fell by 3.8% and 6.8%. The medians over all 19 projections rose from 80.7% and 78.5% in the prior sweep to 84.7% and 85.9%.
* **Reduction.** Neighboring lanes now store adjacent vectors of four FP32 values. Within a workgroup, split zero keeps its own partial in registers across the barrier. Only its peers need LDS storage. With two workgroups the last arriving thread adds the other thread’s partial to its own registers. More than two workgroups still accumulate in fixed K order. The reduction stays in the original kernel.

The [split-K search archive](gfx1201-vllm-split-search.json.gz) records the trials and rejected variants. Among 219 tall-tile candidates, 39 spilled. A second set of 75 with striped partials had 14 spills. The two-way reduction passed the spill check on all 55 follow-up candidates per compiler. We also screened 143 scale-load variants, row chunking, local reductions, cache controls and a 60-candidate retune of the 2048 × 8192 projection. The eight spilling candidates in that retune on 0.5.5 were excluded from timing. Keys ending in 13 and 41 refer to 0.5.5 and 0.4.1.

The M=32 follow-up screened another 110 schedules per compiler. The first screen reused one output buffer. On the two widest shapes its preferred weight cache policy lost time when we replayed the full layer. The `prod13` and `prod41` records retest all 22 candidates for each of the three widest shapes with vLLM output allocation. Their indices refer to `wave13` and `wave41`. At N=28672, K=4096 the selector uses two K slices and cache modifier 6. At N=34816 or 51200, K=5120 it uses four column waves with the default cache policy. The archive keeps discarded full-layer schedules in `superseded` and the longer checks on 0.4.1 in `repeats41`.

The isolated 0.5.5 measurements before this round put M=64 at 81.8% of its prepared-input reference and 74.4% for the full layer. The median paired time difference was 4.78 µs. This includes conversion, intermediate storage and changes in cache behavior. Even the prepared-input median fell short of 85%.

## How we checked the results

For each shape, we ran HIP graphs in randomized order for three warm-up rounds and 13 measured rounds. They shared inputs and rotated through at least 128 MiB of weights. We report median times per shape and geometric means of the per-shape median paired ratios. We repeated the draft, previous and final timings for the 204 affected shapes on each compiler, adding the pre-split control on the same GPU. The CSV includes its time and the paired final/pre-split ratio. The other 195 cases retain the earlier measurements. The archive checks both compilers against the same schedules. Timing used Python 3.13.18, PyTorch 2.13 and ROCm 10.1. It excludes weight preparation, W4A4 input rounding, model execution and serving.

Every paired time ratio improved over the draft. Against the previous selector, the largest slowdowns were 0.72% on 0.4.1 and 2.87% on 0.5.5. At M=128, N=576, K=7168 on 0.5.5, a separate 31-round check gave 20.80 µs previously and 20.00 µs with the final kernel. The main table retains the 13-round comparison.

Against the pre-split control, the two largest slowdowns on 0.4.1 were at N=576, K=7168. The initial paired differences were +2.67% at M=1024 and +1.41% at M=128. In 31 additional rounds they were −0.71% and −0.74%. At M=32, N=5120, K=32768 the slowdown of 1.29% on 0.4.1 persisted in the repeat (169.58 to 171.60 µs). None of 22 screened variants improved on the pre-split control for this projection on 0.4.1. We retained a shared reduction across the two compiler versions. This case still reaches 89.0% of the fused reference on 0.4.1 and 90.7% on 0.5.5.

The 0.5.5 repeat at M=64, N=28672, K=4096 confirmed a 2.18% slowdown against the previous selector with cache modifier 6. That result prompted the four-projection sweep above. The final comparison uses the default cache policy. The longer measurements made before this last change are in `repeats13`.

On each compiler we checked 105 WMMA variants, 12 quantizers and eight fused dot variants. None used scratch operations, private memory or VGPR or SGPR spills. The largest sampled relative L2 error against FP32 was 0.204%. Where the activation path and WMMA schedule stayed the same, layer results matched the previous selector bit for bit. A different order of K reduction can change the final BF16 rounding.

The vLLM integration checks passed 39 focused tests and 36 dynamic full-graph calls including the 8196-row split. A separate W4A4 check on 252 Qwen3-4B linear layers used 16 sequences of 256 tokens. The tuned backend gave mean negative log likelihood 1.577625 and top-1 accuracy 68.16%. Emulation gave 1.570515 and 68.01%. This small check can detect gross errors, but cannot establish model-wide quality equivalence.

## Activation conversion and WMMA loads

The [previous selector](dispatch.md) computed a full FP32 division for each BF16 value. The updated conversion shares one reciprocal per thread. It multiplies each value by the reciprocal, uses a fused multiply-add to find the residual against the original scale, then corrects the quotient with a second fused multiply-add. Plain reciprocal multiplication sometimes rounds to the wrong E4M3 value. For example, with a row peak of 1.53125, the input 1.3671875 should round to 384. The uncorrected product rounds to 416.

The [rounding check](rounding.py) matched the vLLM FP8 bytes and FP32 token scales on 144,703,488 inputs on each compiler. It covers all 128 BF16 significands, peak exponents from −10 to 127, 21 relative exponents, both signs and signed zero. It also covers the minimum token scale. The standalone K5120 converter used 42 VGPRs on FlyDSL 0.5.5, down from 90.

The WMMA implementation now copies 16 contiguous FP8 activations per load on selected K128 stages with a 2 × 2 wave layout. The LDS address swizzle keeps all 16 bytes together. K64 stages, edge tiles with incomplete K or N, and tall tiles with narrow or 4096-aligned output widths keep the 8-byte path. Both versions consume the usual eight values per lane at each WMMA step.

## What the sweeps ruled out

The [load experiments](gfx1201-vllm-load-search.json.gz) compare the prepared core against the control at each step. Each trial used a rotating-weight HIP graph. Index −1 is the control for that sweep. Nonnegative indices join the rows to their compiled variants. The `quantizer_us` section gives isolated conversion medians.

* The 114 register-staging trials used 16-byte weight reads and half-wave shuffles. None beat the M=64 control. Rearranging each panel in advance to remove the shuffles gave small, inconsistent gains in a second set of 114 trials. We kept the existing weight panels and the four-byte per-lane register load.
* We tested 78 variants with 16-byte writes into LDS on the activation side, the decoded weight side, or both. The consistent improvements came from changing the activation side alone. A 43-variant follow-up checked that choice on each compiler.
* We kept the original K64 path after a roughly 3% regression on N=16384, K=3072, M=64 on FlyDSL 0.4.1.
* At M=32 we compiled 145 candidates, rejected one that spilled and timed 144. The narrow-output sweep compiled 84 candidates and the M=64 and 128 follow-up added 111 variants. We rechecked 11 of the M=64 candidates on both compilers.
* In the `sc/select` experiment, FP8 conversion selected a byte directly from each packed scale word. This eliminated the separate byte extraction in the ISA. Across 17 larger projections on FlyDSL 0.5.5 it cut M=64 core time by 0.4% but increased M=128 time by 1.6%, with a slowdown on every M=128 projection. We kept the existing scale conversion.

The archive also includes full-layer measurements. In `dot_wide` and the additional K2048 checks, key 0 is WMMA with a separate activation kernel. The other keys specify the number of fused dot columns per workgroup. The `narrow_recheck` and `wide_recheck` entries record earlier checks before split-K tuning. The two wider dot screens are stored in `cases0.jsonl` and `cases1.jsonl` for the two GPU shards on FlyDSL 0.5.5. In the follow-up file names, 13 identifies FlyDSL 0.5.5 and 41 identifies 0.4.1.

## Reproduction

Run `python dispatch.py --refine` in this directory to verify the archive and regenerate the tables without a GPU. For a fresh comparison follow the [initial setup](README.md#reproduce). Use a separate copy of the vLLM worktree as the backend. First apply the [decode control patch](decode-control.patch) in its `vllm/model_executor/kernels/linear/nvfp4/rdna4` directory with `git apply --no-index` and an absolute patch path. This restores the split-K version measured here. The steps below use that version throughout. The [control patch](previous.patch) reconstructs the previous selector and kernels in a separate directory. Set `weights` to the directory populated by `checkpoint.py` and `vllm` to the vLLM worktree. Set `run` to a fresh absolute output directory for each FlyDSL version.

```bash
backend="$vllm/vllm/model_executor/kernels/linear/nvfp4"
mkdir -p "$run/previous"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/previous/"
touch "$run/previous/__init__.py"
control="$PWD/previous.patch"
(cd "$run/previous" && git apply --no-index "$control")
mkdir -p "$run/refined"
cp "$backend"/rdna4/{activation,config,wmma}.py "$run/refined/"
touch "$run/refined/__init__.py"
control="$PWD/pre-split.patch"
(cd "$run/refined" && git apply --no-index "$control")
export PYTHONPATH="$run:$vllm:${PYTHONPATH:-}"
HIP_VISIBLE_DEVICES=0 python rounding.py
HIP_VISIBLE_DEVICES=0 python audit.py "$run" --activation
HIP_VISIBLE_DEVICES=0 python audit.py "$run"
for i in 0 1; do
    HIP_VISIBLE_DEVICES=$i python compare.py "$weights" "$run" --refine --pre-split --index "$i" --total 2 &
    workers[$i]=$!
done
wait "${workers[0]}"
wait "${workers[1]}"
```

After both runs finish, use `python dispatch.py --refine --data "$run041" "$run055" --backend "$backend"`.
