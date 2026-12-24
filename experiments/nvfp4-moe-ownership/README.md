# Expert panels and WMMA work distribution on gfx1151

**Keep 32 routed rows per wave.** On this grid changing how the half-waves read K was a small improvement over K alignment. The extra work from splitting every descriptor into two waves cost considerably more. These variants stay in experiments. Lesson 11 and the vLLM backend are unchanged.

[Projection medians](results/stages.csv) · [Full-layer comparisons](results/layers.csv) · [Short work items](results/tails.csv) · [Previous panel sweep](../nvfp4-moe-aspect/README.md)

## Which load pattern transferred to the complete layer?

For the 18 MEDIUM shapes, the training rule independently recovered the K-aligned panels. The joint and aligned_wave policies chose identical kernels. In both projections keep the default 32-row wave. When K is divisible by 256 but not 512, the gate/up reader chose `64d` and the down reader chose `64s`. The only down width in this class was 768. All other choices kept the existing reader. This is a measurement on this device and shape grid.

The rule changed eight of 18 MEDIUM configurations. Seven improved against the K-aligned control and one was inconclusive. The two changes on held-out shapes saved 0.25% at (H, I) = (2816, 704) and 0.71% at (1792, 896). All six original regressions against square panels remained.

| MEDIUM policy | All 18 vs 64×64 | All 18 vs cached native | Six held-out vs 64×64 | Six held-out vs cached native |
| --- | ---: | ---: | ---: | ---: |
| K alignment | −0.56% | +5.55% | −0.43% | +5.88% |
| Joint | −0.27% | +5.81% | −0.27% | +6.03% |
| Calibrated on target | +0.51% | +6.55% | +0.07% | +6.35% |

The joint rule saved 0.28% against K alignment on the 18 MEDIUM calls. Including the eight-token control gives 0.14% across 36 calls. Relative to 64×64 the joint rule won 26, tied twice and lost eight across those 36. With conversion included, the joint rule lost all 36 comparisons against lesson 11.

## What changed inside the projection?

All six previous losses for K-aligned panels against 64×64 occurred on the 632-token MEDIUM path. We kept the eight-token STRIPS kernel as a control for sharing one layout across token counts. We used [lesson 11](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py) as the checkpoint-to-output reference.

* The three physical candidates for each matrix were native rows, 64×64, and a 32-row panel of width 128 if K is divisible by 512 or 64 otherwise. Both packed bytes and K16 scale keys move together. The original K-alignment rule picks 32×128 at multiples of 512, 32×64 at other multiples of 256 and 64×64 elsewhere.
* `m32` assigns each work item of up to 32 routed rows to a wave per 16 output channels. `m16` launches twice as many waves. The second skips work when the descriptor has at most 16 rows. Both use the same sorted route list.
* `64s` and `128s` assign adjacent K64 or K128 windows to the two half-waves. Shuffles share each window. `64d` and `128d` load the same window in both halves and skip the shuffles. We require K to divide into complete windows, twice as wide for the shared modes. The default uses 128s at multiples of 256, 64s at other multiples of 128, and 64d otherwise on this grid. The K16 accumulation order stays fixed.
* `tail` uses two launches on the same descriptor list. One computes only work items with 17–32 rows and one computes the rest using a 16-row wave. Both launches are timed, including the cost of skipping the other items. Neither the scheduler nor the routing inputs change.

## Is splitting all work items useful?

In the projection sweep, the 5,056 routes made 244 work items. Only 109 had 16 or fewer rows. Splitting increased active waves per output block from 244 to 379. The larger descriptors needed two waves that read the same expert weights. Compared with the same storage, projection and K load pattern at 32 rows, the split cost 7.87% overall.

| Projection | Matched comparisons | Split wins | Split losses | Extra latency |
| --- | ---: | ---: | ---: | ---: |
| Gate/up | 213 | 11 | 202 | 8.96% |
| Down | 180 | 1 | 179 | 6.59% |

Every split win came with duplicated loads. No 16-row reader made the training-based selection.

## Does a separate launch for short work items help?

We reran the six original MEDIUM losses in a separate interleaved run. Each option lost all six comparisons against the same storage with one 32-row launch per projection. Applying the split to gate/up alone cost 17.25% on K-aligned panels. Down alone cost 6.61%. Both together cost 23.47% on K-aligned panels and 38.30% on native rows. The two launches each scan the grid, including descriptors they skip. These measurements include the cost of that implementation.

The square control beat K alignment on four of six in this repeat. The other two reversed by less than 0.4% each, a reminder that small margins can change between runs. Compare rows within each run.

## Selection and validation

The grid, BF16 inputs, SiLU, E = 128 and top-k = 8 match the [aspect experiment](../nvfp4-moe-aspect/README.md). Synthetic routes and data use seed 611 for the projection sweep and 1672 for full layers. On a Radeon 8060S we used PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and FlyDSL 0.4.1.

The selector groups training projections by gate/up or down, K-aligned panel and default WMMA mode. It minimizes the geometric mean of relative median times with equal weight per shape and token count. One physical panel must serve both token counts. Unseen buckets keep the original reader. The 12 training and six held-out shapes are listed in [panels.py](../nvfp4-moe-aspect/panels.py). The held-out shapes were also used in the earlier panel experiment, so these tests measure transfer of the new ownership choices within that grid.

| CSV policy | Storage | Reader |
| --- | --- | --- |
| native | Row-major | Default |
| square | 64×64 | Default |
| alignment | K-aligned | Default |
| native_wave | Row-major | Learned on training shapes |
| aligned_wave | K-aligned | Learned on training shapes |
| joint | Learned on training shapes | Learned together with storage |
| joint_panel | Same as joint | Default |
| calibrated | Chosen from the target projection timings | Chosen on the same target shape |
| 11 | Original checkpoint | Original lesson including palette construction |

The screen checks each of 894 legal projection variants against the original lesson's intermediate tensors, eagerly and after graph replay. It reuses the worklist and palette. Full-layer checks compare exact final outputs after changing expert IDs, including duplicates and invalid IDs, then restoring them. A case is written only after its checks pass. Full timings include routing worklist construction where applicable, gate/up, activation, weighted down and reduction. Steady timings reuse the weights and cached per-expert lookup tables. Single-use timings include both repacking and table construction from the checkpoint. The stock graph builds its table every call. Allocation, JIT, capture and the upstream top-k operation are outside the timings.

Warm HIP graph replays use rotating, interleaved order. The screen takes at least 18 samples per graph, steady layers at least 20 and single-use layers two complete rotations. Eight-token steady samples average four calls. Other samples use one. Identical choices reuse a graph and its samples. A win requires a lower median and a strict majority of faster rounds. Percent saved is 100 × (1 − geometric mean of candidate/control median times). Negative savings mean slower.

## Reproduce

Run the CPU audit from the repository root. It checks the source and input file hashes, case coverage, sample counts, legal configurations, trained choices, shared layouts and the generated CSVs.

```bash
j=experiments/nvfp4-moe-ownership
python3 "$j/audit.py"
```

Run the three jobs sequentially on an idle GPU. The optional compiler warm-up in `kernels.py` takes a zero-based worker index and total workers. It uses inactive descriptors and collects no timings.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
out=$(mktemp -d)
pixi run --frozen python "$j/screen.py" "$out/screen.json"
pixi run --frozen python "$j/full.py" "$out/full.json"
pixi run --frozen python "$j/tails.py" "$out/tails.json"
python3 "$j/audit.py" --results "$out" --write
```
