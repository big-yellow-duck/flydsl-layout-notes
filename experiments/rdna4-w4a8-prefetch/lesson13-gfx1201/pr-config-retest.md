# Lesson 13 with the FlyDSL dispatcher’s configurations

On two R9700s, each of the 88 folded-weight shapes ran the tuned lesson, the lesson with the mapped PR configuration, and the upstream register or hybrid kernel. The benchmark used one set of inputs per board, randomized order, 31 paired rounds and the deployment benchmark’s graph boundaries. The timed region excludes both weight preparations. Each board ran every shape. Lower latency is better. [Raw samples and both configurations per shape](pr-config-retest.json.gz) · [Pinned dispatcher](https://github.com/ROCm/FlyDSL/tree/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4)

For register dispatch the mapping uses the PR’s M16/N16 repeats and wave grid, K32 stages, effective K unroll, both operands in registers and adjacent panels. Hybrid dispatch uses the selected M/N/K tile, wave grid, M traversal group, adjacent panels, A in registers, fragment-layout B in LDS and the PR’s two-slot, two-tile loop. All mapped configurations use split-K 1. Lesson 13 retains its register magnitude decoder, prefetch timing and epilogue. PR instruction scheduling, operand-prefetch distance, table mode and epilogue hints are specific to its kernels. [Benchmark mapping](../compare_deployed_pr1374.py)

Each entry below divides mapped lesson **latency** by the indicated baseline and subtracts one. Positive values mean the mapped lesson took longer. The balanced metric gives equal weight to hot and evicted latency, each board, and each shape.

| PR engine | Shapes | vs tuned, hot | vs tuned, evicted | vs tuned, balanced | vs upstream, balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| register | 35 | +105.94% | +54.65% | +78.46% | +79.25% |
| hybrid | 53 | +3.43% | +2.26% | +2.84% | +2.61% |
| All | 88 | +36.02% | +20.55% | +28.05% | +28.10% |

Across the 88 shapes, the mapped configuration was over 2% faster on one shape, within 2% on 29, and over 2% slower on 58. Seven mapped configurations already matched the tuned selector exactly.

## Independent confirmation

Configurations different from the deployed selector advanced when the first run showed a balanced gain on both boards and over 1% pooled. Each finalist was retested for 61 rounds per board on fresh activations and launch orders.

| Shape | Screen tuned / mapped | Confirmation GPU 0 | Confirmation GPU 1 | Confirmation tuned / mapped |
| --- | ---: | ---: | ---: | ---: |
| gdn_qkvz M=256 | 1.031× | 0.999× | 0.999× | 0.999× |
| gdn_qkvz M=512 | 1.020× | 1.021× | 1.041× | 1.031× |

GDN QKV/Z at M=512 was the reproducible gain. Both lesson schedules use a 256×128×128 tile with a 4×2 wave grid. The mapped schedule uses fragment LDS, two slots, M traversal group 2 and zero cache modifiers for A and B. The deployed schedule uses padded LDS, one slot, traversal group 1 and cache modifiers 2. The comparison measures these changes together. Hot / evicted confirmation times were **380.56 / 383.24 µs** for the tuned lesson, **369.60 / 371.23 µs** for the mapped lesson, and **379.05 / 396.72 µs** for the PR. Applying this one gain to an equally weighted 88-shape score would improve it by about 0.035%, assuming the other schedules retain their timings.

## All measured shapes

Hot / evicted times are microseconds. Each cell is the geometric mean of the two board medians. Ratios above one in the final column favor the mapped configuration.

| Projection | M | PR engine | Tuned lesson | Mapped lesson | Upstream PR | Tuned / mapped balanced |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| attention_out | 1 | register | 15.89 / 33.80 | 34.78 / 54.48 | 14.95 / 33.76 | 0.532× |
| attention_out | 2 | register | 15.89 / 33.84 | 34.67 / 54.82 | 15.33 / 33.60 | 0.532× |
| attention_out | 4 | register | 16.02 / 33.92 | 34.52 / 54.66 | 15.54 / 33.66 | 0.537× |
| attention_out | 8 | register | 16.30 / 34.04 | 34.39 / 54.22 | 15.85 / 33.82 | 0.545× |
| attention_out | 16 | register | 17.03 / 34.30 | 34.96 / 55.06 | 16.02 / 33.80 | 0.551× |
| attention_out | 32 | hybrid | 23.25 / 33.96 | 23.33 / 33.96 | 23.35 / 34.34 | 0.998× |
| attention_out | 64 | hybrid | 34.22 / 39.06 | 34.36 / 39.40 | 33.07 / 39.72 | 0.994× |
| attention_out | 128 | hybrid | 54.53 / 58.18 | 54.96 / 59.08 | 54.78 / 57.96 | 0.988× |
| attention_out | 256 | hybrid | 96.83 / 100.54 | 99.99 / 104.66 | 96.18 / 99.43 | 0.964× |
| attention_out | 512 | hybrid | 177.95 / 180.78 | 183.58 / 183.67 | 172.26 / 170.51 | 0.977× |
| attention_out | 1024 | hybrid | 299.45 / 306.48 | 323.21 / 328.46 | 291.95 / 295.73 | 0.930× |
| attention_out | 2048 | hybrid | 543.16 / 556.51 | 577.63 / 584.43 | 536.36 / 538.53 | 0.946× |
| attention_out | 4096 | hybrid | 1067.09 / 1065.57 | 1112.84 / 1114.82 | 1073.16 / 1059.52 | 0.957× |
| attention_out | 8192 | hybrid | 2155.42 / 2148.70 | 2242.85 / 2240.25 | 2190.43 / 2169.35 | 0.960× |
| attention_qkv | 1 | register | 24.76 / 69.58 | 33.91 / 71.28 | 23.38 / 69.00 | 0.844× |
| attention_qkv | 2 | register | 24.77 / 69.58 | 33.74 / 71.32 | 23.47 / 69.02 | 0.846× |
| attention_qkv | 4 | register | 24.91 / 69.44 | 33.93 / 71.38 | 23.64 / 68.84 | 0.845× |
| attention_qkv | 8 | register | 25.19 / 69.38 | 34.06 / 71.40 | 25.99 / 69.18 | 0.848× |
| attention_qkv | 16 | register | 29.38 / 69.52 | 35.22 / 71.58 | 30.99 / 70.94 | 0.900× |
| attention_qkv | 32 | hybrid | 41.24 / 71.60 | 48.29 / 70.86 | 48.91 / 72.00 | 0.929× |
| attention_qkv | 64 | hybrid | 63.28 / 73.66 | 68.57 / 72.20 | 67.52 / 73.30 | 0.970× |
| attention_qkv | 128 | hybrid | 107.95 / 110.91 | 109.06 / 112.18 | 109.94 / 114.53 | 0.989× |
| attention_qkv | 256 | hybrid | 190.03 / 190.84 | 187.13 / 192.15 | 183.44 / 188.00 | 1.004× |
| attention_qkv | 512 | hybrid | 338.54 / 341.21 | 332.57 / 341.22 | 338.74 / 345.78 | 1.009× |
| attention_qkv | 1024 | hybrid | 616.95 / 618.35 | 617.85 / 618.45 | 614.97 / 623.66 | 0.999× |
| attention_qkv | 2048 | hybrid | 1248.46 / 1233.07 | 1248.73 / 1234.92 | 1209.31 / 1207.60 | 0.999× |
| attention_qkv | 4096 | hybrid | 2543.53 / 2546.88 | 2558.57 / 2524.51 | 2456.12 / 2451.84 | 1.001× |
| attention_qkv | 8192 | hybrid | 5273.98 / 5194.39 | 5262.04 / 5205.31 | 5080.64 / 4974.27 | 1.000× |
| gdn_ba | 1 | register | 6.15 / 17.04 | 24.58 / 38.56 | 7.65 / 12.70 | 0.332× |
| gdn_ba | 2 | register | 6.08 / 17.10 | 24.41 / 38.46 | 7.64 / 12.68 | 0.333× |
| gdn_ba | 4 | register | 6.04 / 16.92 | 24.24 / 38.30 | 7.62 / 12.70 | 0.332× |
| gdn_ba | 8 | register | 6.02 / 16.86 | 24.12 / 38.18 | 7.63 / 12.66 | 0.332× |
| gdn_ba | 16 | register | 6.03 / 16.84 | 26.43 / 40.84 | 7.99 / 12.88 | 0.307× |
| gdn_ba | 32 | register | 6.05 / 16.90 | 26.25 / 40.58 | 7.97 / 12.84 | 0.310× |
| gdn_ba | 64 | register | 6.10 / 17.26 | 26.07 / 40.40 | 7.97 / 12.80 | 0.316× |
| gdn_ba | 128 | register | 9.30 / 13.16 | 27.40 / 40.28 | 9.43 / 12.82 | 0.333× |
| gdn_ba | 256 | register | 9.33 / 13.28 | 27.68 / 40.46 | 10.34 / 13.18 | 0.333× |
| gdn_ba | 512 | register | 9.64 / 14.18 | 27.61 / 40.54 | 11.84 / 13.74 | 0.349× |
| gdn_ba | 1024 | hybrid | 13.51 / 15.56 | 13.55 / 15.56 | 13.58 / 16.54 | 0.999× |
| gdn_ba | 2048 | hybrid | 20.22 / 22.59 | 20.26 / 22.77 | 21.10 / 23.59 | 0.995× |
| gdn_ba | 4096 | hybrid | 32.02 / 51.28 | 32.49 / 52.98 | 31.70 / 50.52 | 0.977× |
| gdn_ba | 8192 | hybrid | 59.25 / 90.18 | 59.91 / 91.86 | 59.22 / 88.02 | 0.985× |
| gdn_qkvz | 1 | register | 26.50 / 78.24 | 36.04 / 80.14 | 25.86 / 77.68 | 0.847× |
| gdn_qkvz | 2 | register | 26.78 / 78.12 | 36.26 / 80.28 | 26.44 / 77.92 | 0.848× |
| gdn_qkvz | 4 | register | 26.74 / 78.30 | 36.18 / 80.30 | 26.62 / 77.92 | 0.849× |
| gdn_qkvz | 8 | register | 27.66 / 78.18 | 36.38 / 80.34 | 30.24 / 78.56 | 0.860× |
| gdn_qkvz | 16 | register | 31.87 / 78.20 | 39.43 / 80.40 | 35.04 / 79.54 | 0.887× |
| gdn_qkvz | 32 | hybrid | 44.26 / 80.86 | 54.41 / 81.86 | 53.88 / 83.58 | 0.896× |
| gdn_qkvz | 64 | hybrid | 69.73 / 81.70 | 76.29 / 94.62 | 73.59 / 90.60 | 0.888× |
| gdn_qkvz | 128 | hybrid | 122.57 / 126.26 | 123.03 / 125.72 | 121.63 / 126.59 | 1.000× |
| gdn_qkvz | 256 | hybrid | 221.90 / 222.06 | 213.45 / 217.15 | 219.60 / 222.05 | 1.031× |
| gdn_qkvz | 512 | hybrid | 383.28 / 390.25 | 374.50 / 384.13 | 387.81 / 389.90 | 1.020× |
| gdn_qkvz | 1024 | hybrid | 703.09 / 700.62 | 703.60 / 701.29 | 698.42 / 708.97 | 0.999× |
| gdn_qkvz | 2048 | hybrid | 1426.02 / 1404.08 | 1424.63 / 1407.44 | 1386.18 / 1384.43 | 0.999× |
| gdn_qkvz | 4096 | hybrid | 2910.62 / 2907.65 | 2963.33 / 2909.67 | 2818.41 / 2822.38 | 0.991× |
| gdn_qkvz | 8192 | hybrid | 6043.83 / 5897.77 | 6029.17 / 5924.41 | 5838.02 / 5659.37 | 0.999× |
| mlp_down | 1 | register | 36.35 / 81.62 | 92.71 / 137.62 | 33.79 / 81.12 | 0.482× |
| mlp_down | 2 | register | 36.39 / 81.76 | 92.75 / 137.96 | 33.96 / 81.16 | 0.482× |
| mlp_down | 4 | register | 36.65 / 82.56 | 92.67 / 137.84 | 33.98 / 82.08 | 0.487× |
| mlp_down | 8 | register | 37.14 / 82.60 | 92.02 / 142.58 | 32.36 / 82.22 | 0.484× |
| mlp_down | 16 | register | 43.29 / 84.20 | 92.20 / 142.88 | 40.44 / 82.50 | 0.526× |
| mlp_down | 32 | hybrid | 57.43 / 83.72 | 61.73 / 82.92 | 62.72 / 83.44 | 0.969× |
| mlp_down | 64 | hybrid | 84.63 / 96.42 | 89.55 / 88.18 | 89.39 / 90.94 | 1.017× |
| mlp_down | 128 | hybrid | 144.42 / 151.40 | 145.53 / 150.72 | 146.07 / 150.56 | 0.998× |
| mlp_down | 256 | hybrid | 261.64 / 269.42 | 273.39 / 279.36 | 263.09 / 267.98 | 0.961× |
| mlp_down | 512 | hybrid | 422.52 / 440.37 | 490.68 / 498.29 | 425.09 / 433.91 | 0.872× |
| mlp_down | 513 | hybrid | 492.33 / 523.71 | 575.48 / 595.15 | 499.22 / 525.97 | 0.868× |
| mlp_down | 768 | hybrid | 586.18 / 599.00 | 657.32 / 685.02 | 588.05 / 601.93 | 0.883× |
| mlp_down | 1024 | hybrid | 745.78 / 749.32 | 821.83 / 863.61 | 753.22 / 767.50 | 0.887× |
| mlp_down | 2048 | hybrid | 1517.49 / 1486.66 | 1581.75 / 1580.57 | 1510.93 / 1494.72 | 0.950× |
| mlp_down | 4096 | hybrid | 3107.52 / 3078.80 | 3206.02 / 3171.72 | 3104.10 / 3072.71 | 0.970× |
| mlp_down | 8192 | hybrid | 6381.27 / 6213.49 | 6602.78 / 6356.41 | 6387.38 / 6138.82 | 0.972× |
| mlp_gate_up | 1 | register | 148.77 / 156.78 | 181.01 / 184.70 | 154.65 / 158.14 | 0.835× |
| mlp_gate_up | 2 | register | 146.98 / 156.06 | 181.38 / 185.00 | 154.83 / 158.06 | 0.827× |
| mlp_gate_up | 4 | register | 150.06 / 158.30 | 184.02 / 187.00 | 157.41 / 160.60 | 0.831× |
| mlp_gate_up | 8 | register | 150.02 / 159.60 | 185.47 / 188.36 | 159.75 / 162.44 | 0.828× |
| mlp_gate_up | 16 | register | 150.19 / 160.38 | 186.19 / 188.42 | 162.09 / 164.70 | 0.829× |
| mlp_gate_up | 32 | hybrid | 155.29 / 161.72 | 162.17 / 165.62 | 164.15 / 167.50 | 0.967× |
| mlp_gate_up | 64 | hybrid | 170.99 / 164.90 | 171.21 / 171.70 | 171.10 / 172.02 | 0.979× |
| mlp_gate_up | 128 | hybrid | 238.91 / 242.47 | 241.35 / 241.10 | 236.12 / 238.35 | 0.998× |
| mlp_gate_up | 256 | hybrid | 405.81 / 419.52 | 406.39 / 413.03 | 411.95 / 412.93 | 1.007× |
| mlp_gate_up | 512 | hybrid | 755.82 / 746.75 | 750.04 / 745.97 | 748.56 / 743.66 | 1.004× |
| mlp_gate_up | 513 | hybrid | 875.57 / 870.87 | 953.49 / 946.42 | 892.39 / 882.69 | 0.919× |
| mlp_gate_up | 768 | hybrid | 1151.68 / 1143.07 | 1152.26 / 1132.08 | 1128.19 / 1124.80 | 1.005× |
| mlp_gate_up | 1024 | hybrid | 1534.05 / 1525.26 | 1539.61 / 1522.36 | 1502.32 / 1485.95 | 0.999× |
| mlp_gate_up | 2048 | hybrid | 3129.46 / 3112.61 | 3176.57 / 3166.73 | 3062.12 / 3054.28 | 0.984× |
| mlp_gate_up | 4096 | hybrid | 6488.71 / 6322.49 | 6620.48 / 6421.31 | 6479.77 / 6211.33 | 0.982× |
| mlp_gate_up | 8192 | hybrid | 13351.72 / 12640.71 | 13425.46 / 12799.11 | 13268.15 / 12349.87 | 0.991× |

## Reproduce

The mapped kernel passed full-output FP32 checkpoint checks on both boards for all 88 shapes. Relative RMS error ranged from 0.150% to 0.184%. Graph replays also checked changed activation signs. Use the [deployment comparison command](README.md#reproduce-the-deployed-comparison) with `--pr-config`, omit `--prior-lesson`, set `--rounds 31`, and use base seeds 631447 and 641447 on GPUs 0 and 1 respectively.
