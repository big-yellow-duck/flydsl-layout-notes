# Lesson 13 deployment on two R9700s

The guarded gfx1201 selector covers 88 exact Qwen3.8-27B shapes. Tuning changed 46 configurations. Each implementation prepared its checkpoint weights before timing. Each shape ran against the public FlyDSL PR #1374 dispatcher on **both** R9700s after the selector was installed. [Lesson 13](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds/README.md) · [Pinned FlyDSL source](https://github.com/ROCm/FlyDSL/tree/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4)

Across all 88 shapes, the tuned dispatcher gives **1.040×** the previous lesson performance. Against FlyDSL it takes **2.1% less time with hot weights, 2.6% more after eviction, and 0.23% more on the balanced score**. The two largest remaining balanced losses are MLP down at M=8 and attention output at M=512.

Each ratio is baseline latency divided by tuned lesson latency. Above 1.00× favors lesson 13. The balanced score is the geometric mean of hot and evicted medians. Both boards and each shape receive equal weight. In the last three columns, a win or loss needs a balanced advantage greater than 1.02×. The middle column counts the shapes inside that band.

| Projection | Shapes | Prior / tuned balanced | PR / tuned hot | PR / tuned evicted | PR / tuned balanced | Wins | Within 2% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP gate/up | 16 | 1.026× | 1.014× | 1.001× | 1.008× | 7 | 5 | 4 |
| MLP down | 16 | 1.051× | 0.978× | 0.992× | 0.985× | 1 | 8 | 7 |
| GDN QKV/Z | 14 | 1.008× | 1.014× | 1.004× | 1.009× | 3 | 7 | 4 |
| GDN B/A | 14 | 1.068× | 1.163× | 0.868× | 1.005× | 4 | 6 | 4 |
| Attention QKV | 14 | 1.013× | 1.000× | 0.993× | 0.997× | 3 | 4 | 7 |
| Attention output | 14 | 1.079× | 0.975× | 0.992× | 0.984× | 0 | 9 | 5 |
| **All** | 88 | 1.040× | 1.021× | 0.975× | 0.998× | 18 | 39 | 31 |

A separate retest runs the upstream dispatcher’s selected configuration through lesson 13 on every shape. [Mapped PR configurations and confirmation timings](pr-config-retest.md)

## Where the schedule matters

- **MLP gate/up M=513.** A 192×64×64 group tile with 1 LDS slot gives 1.243× the previous lesson performance. The tuned forward takes 865.25/863.33 µs hot/evicted. The PR takes 881.46/877.47 µs.
- **Attention output M=32.** A 32×32×256 group tile with 2 LDS slots gives 1.200× the previous lesson performance. The tuned forward takes 23.48/33.98 µs hot/evicted. The PR takes 23.60/34.74 µs.
- **Attention output M=1.** A 16×16×256 group tile with 1 LDS slot gives 1.115× the previous lesson performance. The tuned forward takes 15.89/33.80 µs hot/evicted. The PR takes 14.99/33.64 µs.
- **GDN B/A M=512.** A 64×32×256 group tile with 2 LDS slots gives 1.166× the previous lesson performance. The tuned forward takes 9.74/14.24 µs hot/evicted. The PR takes 11.71/13.84 µs.

## What the search selected

27 shapes use two LDS slots. 10 shapes keep both WMMA operands in registers. 39 final schedules came from candidates beyond the prior selector and the broad-search winner. [Deployed configurations and per-shape checks](winners.json) · [PR-geometry screens and confirmations](pr-geometry.json.gz)

Shapes using two slots include MLP gate/up M=32,64,128,512 · MLP down M=32,64,512,768,1024,2048 · GDN QKV/Z M=128,1024,2048 · GDN B/A M=128,256,512,1024,2048,4096,8192 · Attention QKV M=32,128,1024,2048 · Attention output M=32,64,128.

## Timing and accuracy

Both AMD Radeon AI PRO R9700 boards reported gfx1201 and 32 multiprocessors through PyTorch. The environment used FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385.

The benchmark compares the deployed lesson, the pre-tuning lesson 13 selector, and the pinned upstream PR on the same checkpoint weights and prequantized E4M3FN inputs with unit activation scales. Each comparison runs on one board. It randomizes their order for 21 rounds. Each hot sample warms the graph and times eight forwards below M=128 or two otherwise. Each evicted sample reads 256 MiB, warms the activation and times one forward. Event boundaries include captured split-K workspace initialization. Replays are checked after changing activation signs. The two boards use different seeds. Times below are geometric means of board medians in microseconds. [Raw paired samples and upstream engine choices](flydsl-pr1374-paired.json.gz)

The standalone public launchers reproduced the selected configs on the opposite board from the broad search. An independent FP32 checkpoint decode checked all 1,294,168,992 BF16 output elements on another activation seed. Each shape repeated three times with bitwise-identical results. Relative RMS error was 0.145% to 0.190%. The worst element used 0.741 of its tolerance. [Fresh-input deployment checks](deployment-check.json)

The isolated worked solution, unfinished starter and completed practice produced their expected results. The repository-wide GPU walkthrough reached the unrelated `16-attention/04-wmma-paged-decode` lesson and stopped on an LLVM invalid-cast assertion.

## Search and confirmation

The broad search recorded 6 rejected trial rows. The PR-geometry pass rejected 0 candidates on its numerical checks. The deployed table contains only fully verified schedules. Affected broad-search cases include Attention QKV M=512, Attention QKV M=2048, Attention QKV M=8192, GDN QKV/Z M=4096, GDN QKV/Z M=8192.

The first pass screens tile dimensions through 256, cooperative and independent wave groups, operand placement, K stages, split-K, traversal, cache hints, panel layout, and LDS buffer count. It starts with previously measured lesson configs and the W4A16 shape manifest. The second pass challenges each winner with neighboring measured schedules and longer K unrolls. Its finalists get eleven rounds on each of two seeds. [Broad search statistics](search-summary.json) · [Broad-search finalists](search-winners.json.gz) · [Raw trials](trials.jsonl.gz)

The last pass translates the actual upstream W4A8 register or hybrid geometry for each shape into the lesson kernel. It tests feasible buffer counts and schedules, including the 192×64 tile at M=513. Seven-round screens use a shared anchor. The stock winner, previous selector, and two leading candidates advance to two fresh 17-round confirmations. Changing the previous selector requires a gain on both seeds, over 1% improvement in their geometric mean, and a full-output accuracy check. Both LDS depths stayed eligible throughout. [PR-geometry challenger](../challenge_pr_geometry.py) · [Tuning and checkpoint setup](../aiter8835-gfx1201/README.md#reproduce)

An interim comparison identified a residual small-M gap for 5120 output channels. A final targeted search covered K stages 96, 192, 256 and 384 at M=1, then tested the best three on M=2, 4, 8 and 16 for attention output and MLP down. The three leading attention-output schedules also ran at all five small M values for MLP gate/up, GDN QKV/Z and attention QKV. Two additional 21-round seeds and a checkpoint verification promoted 9 schedules. [Small-M sweep](narrow-projections.json.gz) · [Runner](../challenge_narrow_projection.py)

A fresh refinement screened stage depths 160–640 at MLP down M=8 and attention output M=16. It varied independent wave groups, unroll, cache policy and B layout. The top three schedules advanced to the four remaining small M values. Two new 21-round seeds and full-reference checks promoted 2 shapes. The final head-to-head uses different inputs and launch orders on each board. [Refinement trials and confirmations](depth-refinement.json.gz)

At the first 30-minute review, 70 shapes had completed the broad first pass. The 378 fixed-geometry one/two-slot comparisons included six shapes with over 2% improvement in both regimes and 25 with over 2% regression in both. The search kept both depths eligible.

GPU 1 initially shared a previous counter-profiling job. The complete affected shard was set aside and restarted after the board returned to automatic clocks. Only the fresh run contributes to the published results.

## All measured shapes

| Projection | M | PR engine | LDS slots | Prior hot / evicted µs | Tuned hot / evicted µs | PR hot / evicted µs | PR / tuned balanced |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MLP gate/up | 1 | register | 1 | 148.90 / 157.08 | 148.51 / 157.14 | 154.34 / 157.86 | 1.022× |
| MLP gate/up | 2 | register | 1 | 149.61 / 156.00 | 149.10 / 156.08 | 154.75 / 158.06 | 1.025× |
| MLP gate/up | 4 | register | 1 | 152.87 / 161.64 | 149.57 / 158.60 | 157.20 / 160.30 | 1.031× |
| MLP gate/up | 8 | register | 1 | 149.92 / 159.10 | 149.56 / 159.06 | 159.73 / 162.88 | 1.046× |
| MLP gate/up | 16 | register | 1 | 150.37 / 160.34 | 149.61 / 160.20 | 162.28 / 164.86 | 1.057× |
| MLP gate/up | 32 | hybrid | 2 | 156.05 / 165.18 | 155.13 / 161.80 | 164.15 / 167.92 | 1.048× |
| MLP gate/up | 64 | hybrid | 2 | 173.76 / 168.12 | 170.73 / 165.36 | 171.75 / 172.84 | 1.025× |
| MLP gate/up | 128 | hybrid | 2 | 261.35 / 258.91 | 234.45 / 236.85 | 233.98 / 230.48 | 0.985× |
| MLP gate/up | 256 | hybrid | 1 | 413.43 / 408.97 | 410.15 / 418.33 | 404.35 / 407.38 | 0.980× |
| MLP gate/up | 512 | hybrid | 2 | 792.92 / 775.53 | 753.86 / 741.93 | 746.02 / 745.41 | 0.997× |
| MLP gate/up | 513 | hybrid | 1 | 1091.64 / 1057.00 | 865.25 / 863.33 | 881.46 / 877.47 | 1.018× |
| MLP gate/up | 768 | hybrid | 1 | 1162.47 / 1137.20 | 1160.01 / 1137.00 | 1133.42 / 1113.43 | 0.978× |
| MLP gate/up | 1024 | hybrid | 1 | 1543.95 / 1523.50 | 1544.92 / 1518.36 | 1503.50 / 1491.62 | 0.978× |
| MLP gate/up | 2048 | hybrid | 1 | 3134.19 / 3121.53 | 3156.54 / 3113.34 | 3089.70 / 3057.70 | 0.980× |
| MLP gate/up | 4096 | hybrid | 1 | 6482.22 / 6307.04 | 6492.51 / 6322.71 | 6393.76 / 6151.98 | 0.979× |
| MLP gate/up | 8192 | hybrid | 1 | 13072.60 / 12537.20 | 13071.32 / 12513.97 | 12920.46 / 12255.95 | 0.984× |
| MLP down | 1 | register | 1 | 37.39 / 90.26 | 37.21 / 81.82 | 34.20 / 81.20 | 0.955× |
| MLP down | 2 | register | 1 | 37.39 / 90.40 | 36.51 / 81.86 | 34.47 / 81.20 | 0.968× |
| MLP down | 4 | register | 1 | 37.37 / 91.34 | 36.66 / 82.74 | 34.32 / 82.16 | 0.964× |
| MLP down | 8 | register | 1 | 37.49 / 91.48 | 37.11 / 82.72 | 32.25 / 82.24 | 0.930× |
| MLP down | 16 | register | 1 | 40.59 / 91.32 | 41.78 / 84.44 | 38.24 / 82.44 | 0.945× |
| MLP down | 32 | hybrid | 2 | 61.79 / 97.80 | 57.14 / 84.04 | 59.76 / 83.58 | 1.020× |
| MLP down | 64 | hybrid | 2 | 80.88 / 94.18 | 77.85 / 93.80 | 84.14 / 92.31 | 1.031× |
| MLP down | 128 | hybrid | 1 | 153.73 / 161.90 | 140.02 / 147.25 | 136.08 / 140.16 | 0.962× |
| MLP down | 256 | hybrid | 1 | 243.46 / 248.57 | 246.86 / 253.16 | 244.84 / 250.00 | 0.990× |
| MLP down | 512 | hybrid | 2 | 439.25 / 449.94 | 420.35 / 426.52 | 409.42 / 414.85 | 0.973× |
| MLP down | 513 | hybrid | 1 | 548.17 / 559.85 | 481.21 / 498.41 | 488.89 / 494.05 | 1.004× |
| MLP down | 768 | hybrid | 2 | 622.49 / 641.43 | 600.95 / 597.42 | 597.40 / 605.74 | 1.004× |
| MLP down | 1024 | hybrid | 2 | 800.65 / 829.27 | 758.67 / 762.32 | 768.77 / 777.26 | 1.016× |
| MLP down | 2048 | hybrid | 2 | 1555.63 / 1550.57 | 1537.78 / 1488.03 | 1530.53 / 1504.21 | 1.003× |
| MLP down | 4096 | hybrid | 1 | 3131.93 / 3090.14 | 3144.63 / 3077.04 | 3170.07 / 3067.86 | 1.003× |
| MLP down | 8192 | hybrid | 1 | 6522.18 / 6232.86 | 6517.21 / 6197.38 | 6481.51 / 6210.65 | 0.998× |
| GDN QKV/Z | 1 | register | 1 | 26.54 / 78.36 | 26.55 / 78.30 | 26.10 / 77.84 | 0.989× |
| GDN QKV/Z | 2 | register | 1 | 26.59 / 78.30 | 26.59 / 78.38 | 26.22 / 77.88 | 0.990× |
| GDN QKV/Z | 4 | register | 1 | 26.63 / 78.20 | 26.65 / 78.26 | 26.30 / 78.06 | 0.992× |
| GDN QKV/Z | 8 | register | 1 | 27.36 / 78.40 | 27.58 / 78.36 | 28.16 / 78.56 | 1.012× |
| GDN QKV/Z | 16 | register | 1 | 30.58 / 78.24 | 30.11 / 78.36 | 34.16 / 79.44 | 1.073× |
| GDN QKV/Z | 32 | hybrid | 1 | 43.31 / 81.02 | 43.18 / 81.12 | 52.10 / 84.12 | 1.119× |
| GDN QKV/Z | 64 | hybrid | 1 | 66.06 / 81.98 | 66.03 / 82.00 | 71.89 / 93.64 | 1.115× |
| GDN QKV/Z | 128 | hybrid | 2 | 125.05 / 131.80 | 122.26 / 125.92 | 121.90 / 124.46 | 0.993× |
| GDN QKV/Z | 256 | hybrid | 1 | 221.93 / 219.79 | 219.59 / 221.94 | 215.34 / 221.22 | 0.989× |
| GDN QKV/Z | 512 | hybrid | 1 | 378.80 / 383.89 | 387.61 / 387.77 | 372.39 / 379.82 | 0.970× |
| GDN QKV/Z | 1024 | hybrid | 2 | 745.81 / 735.82 | 710.98 / 710.08 | 701.18 / 710.33 | 0.993× |
| GDN QKV/Z | 2048 | hybrid | 2 | 1516.83 / 1478.97 | 1443.71 / 1402.76 | 1403.30 / 1380.55 | 0.978× |
| GDN QKV/Z | 4096 | hybrid | 1 | 2969.86 / 2907.50 | 2979.28 / 2915.26 | 2880.82 / 2816.80 | 0.967× |
| GDN QKV/Z | 8192 | hybrid | 1 | 6167.69 / 5915.99 | 6169.15 / 5921.06 | 5900.65 / 5733.05 | 0.962× |
| GDN B/A | 1 | register | 1 | 6.14 / 17.12 | 6.13 / 17.12 | 7.68 / 12.78 | 0.967× |
| GDN B/A | 2 | register | 1 | 6.13 / 17.10 | 6.12 / 17.14 | 7.71 / 12.78 | 0.969× |
| GDN B/A | 4 | register | 1 | 6.11 / 17.08 | 6.10 / 17.04 | 7.69 / 12.78 | 0.972× |
| GDN B/A | 8 | register | 1 | 6.11 / 16.98 | 6.10 / 17.00 | 7.70 / 12.78 | 0.974× |
| GDN B/A | 16 | register | 1 | 6.12 / 16.96 | 6.08 / 17.00 | 8.09 / 13.04 | 1.010× |
| GDN B/A | 32 | register | 1 | 6.14 / 17.00 | 6.14 / 17.06 | 8.10 / 13.02 | 1.003× |
| GDN B/A | 64 | register | 1 | 6.47 / 17.04 | 6.15 / 17.32 | 8.09 / 12.98 | 0.993× |
| GDN B/A | 128 | register | 2 | 10.75 / 17.16 | 9.34 / 13.22 | 9.56 / 13.00 | 1.003× |
| GDN B/A | 256 | register | 2 | 11.46 / 18.60 | 9.36 / 13.34 | 10.50 / 13.30 | 1.058× |
| GDN B/A | 512 | register | 2 | 12.25 / 15.40 | 9.74 / 14.24 | 11.71 / 13.84 | 1.081× |
| GDN B/A | 1024 | hybrid | 2 | 13.43 / 15.48 | 13.45 / 15.82 | 13.51 / 16.64 | 1.028× |
| GDN B/A | 2048 | hybrid | 2 | 22.45 / 28.44 | 19.81 / 22.38 | 20.84 / 23.34 | 1.047× |
| GDN B/A | 4096 | hybrid | 2 | 35.31 / 49.28 | 31.54 / 51.60 | 31.46 / 50.60 | 0.989× |
| GDN B/A | 8192 | hybrid | 2 | 63.57 / 96.72 | 58.45 / 89.92 | 57.74 / 87.70 | 0.982× |
| Attention QKV | 1 | register | 1 | 24.65 / 69.30 | 24.73 / 69.24 | 23.28 / 69.00 | 0.969× |
| Attention QKV | 2 | register | 1 | 24.82 / 69.12 | 24.78 / 69.30 | 23.38 / 68.64 | 0.967× |
| Attention QKV | 4 | register | 1 | 24.90 / 69.30 | 24.86 / 69.22 | 23.65 / 68.84 | 0.973× |
| Attention QKV | 8 | register | 1 | 25.25 / 69.62 | 25.33 / 69.48 | 25.02 / 69.40 | 0.993× |
| Attention QKV | 16 | register | 1 | 27.96 / 69.50 | 27.58 / 69.58 | 30.42 / 70.98 | 1.061× |
| Attention QKV | 32 | hybrid | 2 | 41.18 / 74.80 | 39.72 / 71.66 | 46.84 / 72.10 | 1.089× |
| Attention QKV | 64 | hybrid | 1 | 62.72 / 73.70 | 62.39 / 74.08 | 66.00 / 72.84 | 1.020× |
| Attention QKV | 128 | hybrid | 2 | 112.52 / 117.46 | 107.34 / 109.72 | 110.01 / 112.10 | 1.023× |
| Attention QKV | 256 | hybrid | 1 | 188.18 / 190.70 | 184.07 / 186.53 | 179.43 / 181.22 | 0.973× |
| Attention QKV | 512 | hybrid | 1 | 343.52 / 346.64 | 342.90 / 337.75 | 334.32 / 337.58 | 0.987× |
| Attention QKV | 1024 | hybrid | 2 | 637.44 / 640.03 | 622.99 / 626.99 | 618.71 / 625.79 | 0.996× |
| Attention QKV | 2048 | hybrid | 2 | 1284.31 / 1251.81 | 1260.49 / 1232.13 | 1224.49 / 1211.73 | 0.977× |
| Attention QKV | 4096 | hybrid | 1 | 2588.34 / 2525.21 | 2583.85 / 2514.78 | 2509.33 / 2448.86 | 0.972× |
| Attention QKV | 8192 | hybrid | 1 | 5378.65 / 5145.87 | 5378.68 / 5151.24 | 5142.55 / 4996.61 | 0.963× |
| Attention output | 1 | register | 1 | 18.15 / 36.78 | 15.89 / 33.80 | 14.99 / 33.64 | 0.969× |
| Attention output | 2 | register | 1 | 18.63 / 36.74 | 15.93 / 33.92 | 15.45 / 33.66 | 0.981× |
| Attention output | 4 | register | 1 | 16.78 / 42.52 | 16.03 / 33.96 | 15.75 / 33.80 | 0.989× |
| Attention output | 8 | register | 1 | 16.99 / 42.60 | 16.23 / 34.06 | 15.84 / 33.94 | 0.986× |
| Attention output | 16 | register | 1 | 18.55 / 42.42 | 17.47 / 34.34 | 16.18 / 33.84 | 0.956× |
| Attention output | 32 | hybrid | 2 | 25.93 / 44.28 | 23.48 / 33.98 | 23.60 / 34.74 | 1.014× |
| Attention output | 64 | hybrid | 2 | 37.35 / 42.38 | 34.41 / 39.24 | 33.34 / 40.48 | 1.000× |
| Attention output | 128 | hybrid | 2 | 63.12 / 66.15 | 54.99 / 59.60 | 55.84 / 59.06 | 1.003× |
| Attention output | 256 | hybrid | 1 | 102.93 / 106.98 | 98.42 / 101.68 | 96.58 / 101.00 | 0.987× |
| Attention output | 512 | hybrid | 1 | 171.41 / 173.75 | 173.96 / 172.72 | 162.05 / 160.97 | 0.932× |
| Attention output | 1024 | hybrid | 1 | 301.15 / 304.62 | 303.49 / 303.55 | 293.19 / 299.40 | 0.976× |
| Attention output | 2048 | hybrid | 1 | 554.42 / 565.95 | 552.92 / 557.44 | 542.15 / 541.91 | 0.976× |
| Attention output | 4096 | hybrid | 1 | 1078.03 / 1067.76 | 1078.94 / 1067.96 | 1081.51 / 1060.92 | 0.998× |
| Attention output | 8192 | hybrid | 1 | 2187.60 / 2125.95 | 2176.55 / 2129.03 | 2201.01 / 2148.55 | 1.010× |

## Reproduce the deployed comparison

Set `weights` to the six original checkpoint byte pairs and `flydsl_src` to a checkout of FlyDSL at `0556505ab5877ba66b794f73bf1a8cbd4f36a1a3`. Run each shard on each idle GPU, timing one process per board. The compressed selector patch reconstructs the exact pre-tuning source for the third series.

```bash
exp=experiments/rdna4-w4a8-prefetch
lesson=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/13-double-buffered-lds
gzip -dc "$exp/lesson13-gfx1201/prior-selector.patch.gz" | patch --output=/tmp/lesson13-prior.py "$lesson/solution.py"
for gpu in 0 1; do
  (for shard in 0 1; do
    HIP_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 pixi run python "$exp/compare_deployed_pr1374.py" \
      --lesson "$lesson/solution.py" --prior-lesson /tmp/lesson13-prior.py --winners "$exp/lesson13-gfx1201/winners.json" \
      --weights "$weights" --flydsl-src "$flydsl_src" --shard "$shard" \
      --seed "$((370133 + gpu * 10000))" --rounds 21 --output "paired-$gpu-$shard.json" || exit 1
  done) &
done
wait
```

To repeat the search, use the reconstructed prior source for all phases. Set `search_dir` to a fresh result directory and `pr_configs` to the six pinned AITER manifests or an empty download directory. The commands below run the two shards concurrently. Each background process owns one GPU.

```bash
for gpu in 0 1; do
  (set -e
   export HIP_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1
   args=(--lesson /tmp/lesson13-prior.py --weights "$weights" --run-dir "$search_dir")
   for pass in broad challenge; do
     flags=()
     if [[ "$pass" == challenge ]]; then flags+=(--challenge); fi
     pixi run python "$exp/tune_pr_shapes.py" "${args[@]}" --pr-config-dir "$pr_configs" --shard "$gpu" "${flags[@]}"
   done
   pixi run python "$exp/challenge_pr_geometry.py" "${args[@]}" --shard "$gpu" --flydsl-src "$flydsl_src"
  ) &
done
wait
for projection in attention_out mlp_down mlp_gate_up gdn_qkvz attention_qkv; do
  HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 pixi run python "$exp/challenge_narrow_projection.py" --lesson /tmp/lesson13-prior.py --weights "$weights" --run-dir "$search_dir" --flydsl-src "$flydsl_src" --projection "$projection" || exit 1
done
```

For the final depth refinement, repeat the narrow-projection command for `attention_out` and `mlp_down` with `--refine-small-m`.
