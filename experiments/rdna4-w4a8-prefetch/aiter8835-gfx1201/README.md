# Tune lesson 12 for Qwen3.8-27B on the R9700

This experiment times the standalone RDNA 4 W4A8 GEMM on the six TP=1 projections in AITER PR 8835. The upstream W4A16 schedules for gfx1151 seed the search. All deployment timings come from the lesson's W4A8 kernel on gfx1201. Each tensor comes from the pinned Quark checkpoint. The MLP and gated delta network weights come from layer 0, and attention weights come from layer 3. [Lesson 12](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves/README.md) · [Upstream tuning algorithm](https://github.com/ROCm/aiter/blob/a51789f81ffbe54d1b45b91367153b311f82d470/op_tests/tuners/tune_mxfp4_w4a16.py) · [Upstream shape tables](https://github.com/ROCm/aiter/tree/a51789f81ffbe54d1b45b91367153b311f82d470/aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16) · [Checkpoint](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4/tree/93245f7c00f1a8964b66a97c6e02e2fd09080be4)

For the direct W4A8 comparison with the upstream register and hybrid kernels, see the [88-shape FlyDSL PR 1374 benchmark](flydsl-pr1374.md).

## Deployment results

Lesson 12 selects a measured config for all **88** exact shapes on an R9700 reporting gfx1201 and 32 multiprocessors. Across shapes, the geometric-mean score improved **1.37×** over the previous lesson defaults. Each row below gives equal weight to the shapes in that projection. The last column counts shapes where the tuned score beat the incumbent by over 2% on each confirmation seed. [All 88 winners and finalists](winners.json) · [Raw hot and evicted trial samples](trials.jsonl.gz) · [Search coverage and matched comparisons](search-summary.json)

The tuner measured 6,566 passing screening configs across the 88 shapes. The challenger pass changed 38 selections. Five beat the first-pass winner by more than 2% on both confirmation seeds. Five deployed configs use unroll 8. A 256-row group tile won on 32 shapes and a 256-column group tile on four. Eight-wave workgroups won on 39 shapes, multiple independent groups on 21, and keeping both operands in registers on ten.

The default-launch check ran each shape on the opposite R9700 with fresh activations using the standalone solution or completed practice and compared all 1,294,168,992 BF16 outputs against a separate FP32 decode. Relative RMS error ranged from 0.145% to 0.190%, and three repeated forwards per shape matched bit for bit. The largest selected split-K workspace was 10.08 MiB for `mlp_down` at M=256. [Deployment verification](deployment-check.json)

Six small-M schedules trade some evicted latency for faster hot reuse. At attention output M=8, hot latency fell from 21.16 to 16.18 µs while evicted latency rose from 38.34 to 42.40 µs. The published score weights both conditions equally. The raw finalists include the old default for each shape.

Six candidate trials failed numerical screening. At M=8192, one attention-QKV 256×128 specialization and one GDN QKV/Z 256×256 specialization each failed two isolated retries in both eager and graph execution with original and changed activations. The attention-QKV failure also reproduced on the other board. The cause of the corruption in those two specializations is unresolved. [Rejected configurations and retry results](rejected-config-checks.json)

| Projection | Shapes | Previous / tuned hot | Previous / tuned evicted | Previous / tuned score | >2% faster on both seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP gate/up | 16 | 1.314× | 1.309× | 1.311× | 13 |
| MLP down | 16 | 1.236× | 1.136× | 1.185× | 11 |
| GDN QKV/Z | 14 | 1.390× | 1.212× | 1.298× | 14 |
| GDN B/A | 14 | 2.589× | 1.646× | 2.064× | 14 |
| Attention QKV | 14 | 1.369× | 1.203× | 1.283× | 14 |
| Attention output | 14 | 1.343× | 1.216× | 1.278× | 14 |
| **All shapes** | 88 | 1.475× | 1.274× | 1.371× | 80 |

Hot and evicted medians in microseconds for the deployed schedules follow. Each cell gives hot / evicted.

| M | Attention output | Attention QKV | GDN B/A | GDN QKV/Z | MLP down | MLP gate/up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.3 / 36.4 | 25.0 / 69.0 | 5.4 / 17.2 | 26.8 / 77.7 | 37.2 / 90.6 | 149.8 / 157.8 |
| 2 | 18.1 / 36.9 | 25.0 / 68.8 | 5.8 / 18.0 | 27.0 / 77.9 | 37.2 / 90.8 | 151.3 / 156.9 |
| 4 | 16.1 / 42.3 | 25.2 / 69.2 | 5.4 / 17.1 | 27.0 / 77.6 | 37.2 / 90.8 | 150.6 / 158.6 |
| 8 | 16.2 / 42.4 | 25.3 / 69.1 | 5.4 / 17.2 | 28.2 / 77.9 | 37.9 / 90.8 | 150.3 / 158.2 |
| 16 | 16.9 / 42.3 | 29.0 / 69.0 | 5.4 / 17.2 | 31.2 / 78.2 | 42.7 / 90.8 | 150.1 / 159.3 |
| 32 | 23.0 / 44.1 | 39.9 / 74.6 | 5.4 / 17.2 | 42.6 / 80.6 | 61.3 / 96.6 | 156.0 / 163.4 |
| 64 | 35.8 / 42.0 | 63.5 / 73.3 | 5.9 / 17.2 | 67.5 / 81.7 | 91.5 / 104.2 | 173.9 / 170.4 |
| 128 | 57.5 / 56.0 | 107.2 / 111.8 | 7.5 / 17.4 | 120.0 / 126.6 | 157.8 / 170.4 | 258.5 / 259.7 |
| 256 | 94.1 / 98.2 | 195.2 / 200.2 | 8.5 / 19.4 | 222.6 / 224.7 | 256.3 / 266.8 | 440.4 / 443.4 |
| 512 | 164.6 / 169.8 | 389.0 / 392.0 | 12.0 / 15.5 | 439.8 / 441.1 | 484.9 / 498.4 | 765.5 / 758.9 |
| 513 | — | — | — | — | 608.2 / 620.0 | 1,011.1 / 999.8 |
| 768 | — | — | — | — | 723.9 / 747.5 | 1,116.6 / 1,096.7 |
| 1024 | 306.3 / 304.4 | 729.0 / 750.7 | 12.8 / 22.9 | 799.5 / 839.8 | 900.3 / 940.0 | 1,483.8 / 1,454.3 |
| 2048 | 622.8 / 621.2 | 1,266.0 / 1,418.9 | 22.8 / 28.5 | 1,446.3 / 1,482.0 | 1,601.3 / 1,803.5 | 2,966.8 / 2,934.4 |
| 4096 | 1,121.7 / 1,125.8 | 2,423.0 / 2,425.3 | 33.6 / 54.4 | 2,790.0 / 2,788.0 | 3,056.5 / 3,090.2 | 6,058.8 / 5,997.8 |
| 8192 | 2,056.2 / 2,042.0 | 4,901.3 / 4,866.0 | 59.4 / 97.8 | 5,650.6 / 5,648.9 | 6,130.2 / 6,190.8 | 12,389.0 / 12,217.1 |

## Shapes and timing

All six projections use M = 1, 2, 4, …, 8192. The two MLP projections also include 513 and 768, for 88 exact shapes. The early search interleaves small, medium and large M. Each shape runs on a single board, including its previous lesson default.

| Projection | N | K | Physical R9700 |
| --- | ---: | ---: | ---: |
| MLP gate/up | 34816 | 5120 | 0 |
| Attention output | 5120 | 6144 | 0 |
| GDN B/A | 96 | 5120 | 0 |
| MLP down | 5120 | 17408 | 1 |
| GDN QKV/Z | 16384 | 5120 | 1 |
| Attention QKV | 14336 | 5120 | 1 |

**Repacking is outside the measured interval.** Each forward starts with prequantized E4M3FN activations and lane-packed weights and ends with a preallocated BF16 output. For split-K the captured forward includes its required workspace operations. A separate graph reads 256 MiB and then reads the activations. The next forward gives the weight-evicted sample. Immediate repeats give the hot sample. These labels describe the conditioning procedure. Large projections can exceed the GPU cache capacity even on immediate reuse.

Screening uses three randomized rounds. The four leading schedules and the incumbent advance, with duplicate configs measured once. Each finalist gets 11 rounds on each of two fresh activation seeds. The selection score in microseconds is the geometric mean of the pooled hot and evicted medians, giving the two regimes equal weight. Each hot sample averages eight launches below M=128, two below M=2048, and one thereafter. [Measurement engine](../tune_measure.py)

For every timed config the runner checks an eager forward, captured replay, replay with changed activation rows, and output/workspace guards against the original checkpoint's FP4 levels and per-K32 E8M0 scales. Each selected winner additionally passes a full FP32-reference comparison across every output. The numerical tests require relative RMS error at most 0.5% and a per-element bound that accounts for BF16 rounding. Each shape records the weight digests, source hashes, device, compiler environment, screen budgets and confirmation samples.

## Search and pruning

The strategy stage starts with the lesson's incumbent, neighboring measured W4A8 schedules and nearby PR schedules. It reserves trials for 256×256, 256×N and M×256 group tiles on shapes large enough to use them, then samples the remaining legal schedules for coverage. The register-pressure, padding and occupancy estimates influence priority. Legal high-register configurations can still run. Both axes of a group tile range from 16 to 256. A workgroup can contain up to eight waves, including asymmetric 1×8, 8×1, 2×4 and 4×2 grids. Multiple independent groups each contain one wave. Their combined block tile can exceed 256 elements on an axis. Both operands can use registers or LDS, and both values of `panel_waves` are available. [Candidate generator](../tune_candidates.py)

The first phase normally measures 36 schedules. The next 24 trials vary the split, unroll, K stage, traversal, layout, cache hints and geometry around the fastest distinct geometries. A new leader found during refinement earns up to 12 further trials. The search preserves its trial plans and results on disk. The review tool compares configs differing in exactly one field, calculates median changes for each shape, then counts how many shapes agree in both cache conditions. Filter by projection or M range to inspect narrower evidence before changing any pruning rule. [Driver](../tune_pr_shapes.py) · [Review and export](../review_pr_tuning.py)

The final pass addresses two gaps observed during the sweep. The initial refinements reached K-unroll 1, 2 and 4 much more often than 8 or 16. Early shapes also had fewer measured neighbors. For each shape the final pass tests previously unseen unrolls 8 and 16 at the winner's K stage and at stage 16, within a 1024-element unrolled K span. It also tries up to three previously untested schedules from nearby M values in the same projection. The incumbent and first-pass winner compete again against the leading challengers in the same two-seed confirmation. The new winner passes the full-output check before replacing the first-pass selection.

## Tuning reviews

At 19:12 UTC on December 3, 30 minutes after launch, GPU 0 had completed 38 shapes and GPU 1 had completed 32. The journals contained 5,563 successful measurement rows and five accuracy rejections. Across 32 matched pairs on 30 shapes, increasing the K stage from 16 to 64 improved both cache conditions by more than 2% on every shape. The median shape's score ratio was 0.654. The search retained stage 16 for the high-unroll pass because these comparisons mostly used shorter unrolls. Register placement also warranted continued coverage. With every other field held fixed, moving B to registers improved both conditions by more than 2% on six shapes and regressed on 35. The rest were mixed or within 2%.

The final challenger exited at 19:33 UTC. At unroll 8 and 16, the stage-64 advantage held on 24 of 25 matched shapes, with a counterexample at GDN QKV/Z M=32. There, stage 64 took about 7% longer than 16 in both conditions at the matched geometry. The completed search kept both K stages available and used all 88 verified schedules for deployment.

## Reproduce

From the repository root, fetch the six weight/scale pairs and set up a fresh run directory. The driver downloads the six pinned PR JSON files on first use.

```bash
exp=experiments/rdna4-w4a8-prefetch
weights=/tmp/qwen38-quark-weights
run_dir="$HOME/.cache/rdna4-w4a8/aiter8835-retest"
pr_dir="$HOME/.cache/rdna4-w4a8/aiter8835-pr"
pixi run python experiments/mxfp4-w4a16-optimization/fetch_qwen38_quark_linears.py "$weights"
args=(--weights "$weights" --run-dir "$run_dir" --pr-config-dir "$pr_dir")
HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 pixi run python "$exp/tune_pr_shapes.py" "${args[@]}" --shard 0 &
gpu0=$!
HIP_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 pixi run python "$exp/tune_pr_shapes.py" "${args[@]}" --shard 1 &
gpu1=$!
pixi run python "$exp/prebuild_pr_tuning.py" --weights "$weights" --run-dir "$run_dir" --workers 6 &
wait "$gpu0"
wait "$gpu1"

HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 pixi run python "$exp/tune_pr_shapes.py" "${args[@]}" --shard 0 --challenge &
gpu0=$!
HIP_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 pixi run python "$exp/tune_pr_shapes.py" "${args[@]}" --shard 1 --challenge &
gpu1=$!
wait "$gpu0"
wait "$gpu1"
```

The CPU prebuilder is optional. On a single GPU use `HIP_VISIBLE_DEVICES=0` and run shard 0 and shard 1 sequentially. A stopped run resumes with the same command and input identity. A fresh run starts with the defaults in the current lesson source. The archived results record the incumbent actually used at measurement time.

```bash
pixi run python "$exp/review_pr_tuning.py" "$run_dir"
pixi run python "$exp/review_pr_tuning.py" "$run_dir" --projection mlp_down --m-max 16
pixi run python "$exp/review_pr_tuning.py" "$run_dir" --export /tmp/rdna4-w4a8-verified
```

Export requires all 88 shapes, both confirmation seeds, complete hot and evicted samples, agreement between recomputed scores and the selected winner, and a passing full-output verification.

To check the shipped selector directly, run the two shards on the opposite boards from tuning. The verifier checks the archived checkpoint digests and each selected config, then calls the public launcher with its default arguments. [Deployment verifier](../verify_pr_deployment.py)

```bash
HIP_VISIBLE_DEVICES=0 pixi run python "$exp/verify_pr_deployment.py" --weights "$weights" --shard 1 --output /tmp/r9700-check-1.json
HIP_VISIBLE_DEVICES=1 pixi run python "$exp/verify_pr_deployment.py" --weights "$weights" --shard 0 --output /tmp/r9700-check-0.json
```
