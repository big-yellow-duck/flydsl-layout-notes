# Deployed lesson 12 versus FlyDSL PR 1374

This benchmark records the scalar B-staging revision of lesson 12. The subsequent load-width sweep includes fresh paired measurements against the PR for the current implementation. [Current 88-shape results](vector-b-loads.md)

Each pair runs on the same R9700 using identical checkpoint bytes prepared separately for each kernel, the same prequantized E4M3FN activations, unit activation scales and preallocated BF16 output. Both public launchers select their own defaults. Weight preparation and compilation happen before capture. The upstream checkout is the PR head `0556505ab5877ba66b794f73bf1a8cbd4f36a1a3`. [Upstream kernel](https://github.com/ROCm/FlyDSL/tree/0556505ab5877ba66b794f73bf1a8cbd4f36a1a3/kernels/gemm/rdna4_mxfp4) · [Paired measurements, configs and full-output errors](flydsl-pr1374-paired.json.gz)

Ratios are PR time divided by lesson time. Above 1 favors lesson 12. For each shape the balanced score gives equal weight to hot and evicted median time using a geometric mean. The aggregate weights each shape equally. The last three columns count balanced ratios above 1.02, within a factor of 1.02, and below 1/1.02.

| Group | Shapes | Hot | Evicted | Balanced | Lesson ahead | Within 2% | PR ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All shapes | 88 | 0.981× | 0.924× | 0.952× | 12 | 20 | 56 |
| attention_out | 14 | 0.917× | 0.903× | 0.910× | 0 | 2 | 12 |
| attention_qkv | 14 | 0.998× | 0.985× | 0.991× | 2 | 4 | 8 |
| gdn_ba | 14 | 1.054× | 0.778× | 0.906× | 0 | 2 | 12 |
| gdn_qkvz | 14 | 1.020× | 0.996× | 1.008× | 4 | 5 | 5 |
| mlp_down | 16 | 0.921× | 0.912× | 0.916× | 0 | 2 | 14 |
| mlp_gate_up | 16 | 0.992× | 0.981× | 0.987× | 6 | 5 | 5 |
| hybrid | 53 | 0.964× | 0.946× | 0.955× | 5 | 12 | 36 |
| register | 35 | 1.008× | 0.891× | 0.947× | 7 | 8 | 20 |

Each measurement uses 21 shuffled rounds. A hot sample immediately follows replay of the same graph. An evicted sample follows a 256 MiB read and activation warm-up. Both graphs also replay with sign-flipped inputs. Both complete outputs are checked against an independent FP32 checkpoint decode. This measures prepared GPU forward latency with one fresh activation seed per shape.

| Projection | M | PR engine | Lesson hot (µs) | PR hot (µs) | Lesson evicted (µs) | PR evicted (µs) | Balanced ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| attention_out | 1 | register | 17.23 | 14.88 | 36.52 | 33.64 | 0.892× |
| attention_out | 2 | register | 17.93 | 15.22 | 36.92 | 33.76 | 0.881× |
| attention_out | 4 | register | 17.42 | 15.45 | 42.04 | 33.52 | 0.841× |
| attention_out | 8 | register | 17.45 | 15.62 | 42.12 | 33.80 | 0.847× |
| attention_out | 16 | register | 18.37 | 15.98 | 42.00 | 33.76 | 0.836× |
| attention_out | 32 | hybrid | 25.68 | 22.36 | 43.76 | 34.24 | 0.825× |
| attention_out | 64 | hybrid | 35.27 | 31.85 | 42.16 | 39.52 | 0.920× |
| attention_out | 128 | hybrid | 59.06 | 52.74 | 61.76 | 55.56 | 0.896× |
| attention_out | 256 | hybrid | 96.90 | 91.86 | 101.44 | 95.96 | 0.947× |
| attention_out | 512 | hybrid | 172.74 | 160.90 | 173.72 | 162.96 | 0.935× |
| attention_out | 1024 | hybrid | 324.14 | 315.02 | 330.00 | 314.96 | 0.963× |
| attention_out | 2048 | hybrid | 554.25 | 538.09 | 569.57 | 561.65 | 0.978× |
| attention_out | 4096 | hybrid | 1,047.89 | 1,037.53 | 1,049.85 | 1,045.65 | 0.993× |
| attention_out | 8192 | hybrid | 2,078.08 | 2,114.14 | 2,085.74 | 2,094.14 | 1.011× |
| attention_qkv | 1 | register | 24.76 | 23.36 | 69.56 | 68.92 | 0.967× |
| attention_qkv | 2 | register | 24.64 | 23.51 | 69.60 | 68.76 | 0.971× |
| attention_qkv | 4 | register | 24.78 | 24.84 | 69.28 | 69.00 | 0.999× |
| attention_qkv | 8 | register | 27.04 | 26.93 | 69.36 | 69.00 | 0.995× |
| attention_qkv | 16 | register | 30.12 | 30.66 | 69.48 | 71.00 | 1.020× |
| attention_qkv | 32 | hybrid | 40.29 | 49.00 | 74.64 | 72.48 | 1.087× |
| attention_qkv | 64 | hybrid | 58.98 | 62.91 | 73.72 | 73.08 | 1.028× |
| attention_qkv | 128 | hybrid | 108.68 | 105.98 | 112.40 | 110.36 | 0.978× |
| attention_qkv | 256 | hybrid | 192.10 | 197.16 | 197.08 | 199.60 | 1.020× |
| attention_qkv | 512 | hybrid | 353.62 | 332.10 | 359.72 | 348.56 | 0.954× |
| attention_qkv | 1024 | hybrid | 632.19 | 612.07 | 640.69 | 627.05 | 0.973× |
| attention_qkv | 2048 | hybrid | 1,250.74 | 1,192.34 | 1,238.14 | 1,196.10 | 0.960× |
| attention_qkv | 4096 | hybrid | 2,482.85 | 2,413.13 | 2,502.35 | 2,400.99 | 0.966× |
| attention_qkv | 8192 | hybrid | 5,167.63 | 5,011.67 | 5,074.63 | 4,924.59 | 0.970× |
| gdn_ba | 1 | register | 6.22 | 7.64 | 17.16 | 12.68 | 0.953× |
| gdn_ba | 2 | register | 6.19 | 7.52 | 16.96 | 12.52 | 0.947× |
| gdn_ba | 4 | register | 6.09 | 7.51 | 16.88 | 12.48 | 0.955× |
| gdn_ba | 8 | register | 6.06 | 7.54 | 16.80 | 12.48 | 0.961× |
| gdn_ba | 16 | register | 6.09 | 7.86 | 16.76 | 12.76 | 0.991× |
| gdn_ba | 32 | register | 6.04 | 7.89 | 16.72 | 12.76 | 0.999× |
| gdn_ba | 64 | register | 6.49 | 7.92 | 16.80 | 12.72 | 0.961× |
| gdn_ba | 128 | register | 10.58 | 9.36 | 16.88 | 12.76 | 0.818× |
| gdn_ba | 256 | register | 11.54 | 10.28 | 18.88 | 13.08 | 0.786× |
| gdn_ba | 512 | register | 12.04 | 11.92 | 15.24 | 13.80 | 0.947× |
| gdn_ba | 1024 | hybrid | 16.62 | 13.44 | 23.12 | 16.52 | 0.760× |
| gdn_ba | 2048 | hybrid | 21.78 | 20.30 | 28.60 | 22.84 | 0.863× |
| gdn_ba | 4096 | hybrid | 36.12 | 30.50 | 53.92 | 50.44 | 0.889× |
| gdn_ba | 8192 | hybrid | 63.02 | 55.88 | 97.68 | 87.68 | 0.892× |
| gdn_qkvz | 1 | register | 26.52 | 26.04 | 78.40 | 77.64 | 0.986× |
| gdn_qkvz | 2 | register | 26.57 | 26.04 | 78.04 | 77.60 | 0.987× |
| gdn_qkvz | 4 | register | 27.41 | 28.15 | 78.08 | 77.96 | 1.013× |
| gdn_qkvz | 8 | register | 28.96 | 30.06 | 78.20 | 78.68 | 1.022× |
| gdn_qkvz | 16 | register | 32.11 | 34.90 | 78.20 | 79.32 | 1.050× |
| gdn_qkvz | 32 | hybrid | 43.41 | 55.14 | 80.88 | 83.92 | 1.148× |
| gdn_qkvz | 64 | hybrid | 65.71 | 72.95 | 81.88 | 90.00 | 1.105× |
| gdn_qkvz | 128 | hybrid | 117.88 | 122.34 | 126.52 | 124.48 | 1.010× |
| gdn_qkvz | 256 | hybrid | 214.52 | 205.42 | 215.92 | 212.40 | 0.971× |
| gdn_qkvz | 512 | hybrid | 382.65 | 385.90 | 401.97 | 398.93 | 1.000× |
| gdn_qkvz | 1024 | hybrid | 719.33 | 689.97 | 731.33 | 699.33 | 0.958× |
| gdn_qkvz | 2048 | hybrid | 1,469.38 | 1,362.66 | 1,442.10 | 1,353.10 | 0.933× |
| gdn_qkvz | 4096 | hybrid | 2,854.58 | 2,778.50 | 2,842.12 | 2,781.56 | 0.976× |
| gdn_qkvz | 8192 | hybrid | 5,943.72 | 5,745.27 | 5,733.63 | 5,582.63 | 0.970× |
| mlp_down | 1 | register | 37.86 | 33.62 | 89.92 | 81.04 | 0.895× |
| mlp_down | 2 | register | 37.87 | 33.88 | 90.00 | 81.12 | 0.898× |
| mlp_down | 4 | register | 37.79 | 33.81 | 91.00 | 82.04 | 0.898× |
| mlp_down | 8 | register | 39.95 | 32.31 | 91.04 | 82.20 | 0.855× |
| mlp_down | 16 | register | 43.73 | 39.96 | 91.44 | 82.44 | 0.908× |
| mlp_down | 32 | hybrid | 62.25 | 61.75 | 96.84 | 83.24 | 0.923× |
| mlp_down | 64 | hybrid | 91.36 | 83.64 | 106.76 | 90.64 | 0.882× |
| mlp_down | 128 | hybrid | 160.66 | 141.98 | 170.20 | 148.24 | 0.877× |
| mlp_down | 256 | hybrid | 266.66 | 259.48 | 268.76 | 266.64 | 0.983× |
| mlp_down | 512 | hybrid | 478.73 | 428.21 | 500.05 | 458.05 | 0.905× |
| mlp_down | 513 | hybrid | 557.71 | 506.97 | 587.73 | 526.57 | 0.902× |
| mlp_down | 768 | hybrid | 673.05 | 630.97 | 707.77 | 689.33 | 0.956× |
| mlp_down | 1024 | hybrid | 812.11 | 758.95 | 902.77 | 769.21 | 0.892× |
| mlp_down | 2048 | hybrid | 1,563.28 | 1,504.38 | 1,597.74 | 1,490.98 | 0.948× |
| mlp_down | 4096 | hybrid | 3,094.14 | 3,022.74 | 3,165.12 | 3,062.56 | 0.972× |
| mlp_down | 8192 | hybrid | 6,420.88 | 6,275.64 | 6,223.16 | 6,153.44 | 0.983× |
| mlp_gate_up | 1 | register | 148.52 | 154.62 | 156.84 | 158.04 | 1.024× |
| mlp_gate_up | 2 | register | 149.44 | 154.75 | 156.00 | 157.84 | 1.024× |
| mlp_gate_up | 4 | register | 150.35 | 157.52 | 159.48 | 160.44 | 1.027× |
| mlp_gate_up | 8 | register | 149.51 | 159.59 | 158.80 | 162.32 | 1.045× |
| mlp_gate_up | 16 | register | 149.73 | 161.90 | 160.16 | 164.56 | 1.054× |
| mlp_gate_up | 32 | hybrid | 156.18 | 164.02 | 164.56 | 166.92 | 1.032× |
| mlp_gate_up | 64 | hybrid | 172.61 | 170.49 | 166.08 | 171.80 | 1.011× |
| mlp_gate_up | 128 | hybrid | 261.80 | 238.56 | 270.24 | 240.28 | 0.900× |
| mlp_gate_up | 256 | hybrid | 422.50 | 416.36 | 426.45 | 422.08 | 0.988× |
| mlp_gate_up | 512 | hybrid | 762.99 | 738.39 | 764.77 | 735.85 | 0.965× |
| mlp_gate_up | 513 | hybrid | 1,051.03 | 869.35 | 1,018.45 | 861.49 | 0.836× |
| mlp_gate_up | 768 | hybrid | 1,128.03 | 1,114.97 | 1,122.33 | 1,100.25 | 0.984× |
| mlp_gate_up | 1024 | hybrid | 1,511.86 | 1,481.86 | 1,497.30 | 1,461.42 | 0.978× |
| mlp_gate_up | 2048 | hybrid | 3,072.93 | 2,980.93 | 3,054.59 | 2,987.27 | 0.974× |
| mlp_gate_up | 4096 | hybrid | 6,315.19 | 6,200.53 | 6,180.47 | 6,082.83 | 0.983× |
| mlp_gate_up | 8192 | hybrid | 12,723.16 | 12,564.88 | 12,225.85 | 12,045.81 | 0.986× |

Run the following command for each shard, setting `HIP_VISIBLE_DEVICES` to the respective physical GPU. [Driver](../compare_deployed_pr1374.py) · [Checkpoint setup](README.md#reproduce)

```bash
HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 pixi run python experiments/rdna4-w4a8-prefetch/compare_deployed_pr1374.py --flydsl-src /tmp/FlyDSL-1374 --weights /tmp/qwen38-quark-weights --shard 0 --output /tmp/shard0.json
```

A follow-up profiled GDN B/A at M=1024 and compared configuration changes, vector B loads and double buffering on both R9700 boards. [Profile and hand-tuning results](gdn-ba-m1024-profile.md)
