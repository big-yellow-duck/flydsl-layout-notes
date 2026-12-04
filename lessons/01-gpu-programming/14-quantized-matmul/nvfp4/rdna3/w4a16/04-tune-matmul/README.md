# 04 · Tune NVFP4 matmul across M

Each workgroup in the [fused matmul](../03-fused-dequant-matmul/README.md) decodes the packed B slice it needs. Workgroups covering different activation rows use the same weights. A taller M tile lets those rows share a decode. At sufficiently large M, the [unfused pipeline](../02-dequant-matmul/README.md) can do better by decoding the entire weight matrix once, then passing it to a BF16 matmul.

## Follow one weight slice at M=128

Use Qwen down with `(M,N,K) = (128,5120,17408)`. A has shape `(128,17408)`. Packed B has shape `(5120,8704)`, with scales at `(5120,1088)`. Follow the slice at channels N=0–63 and weights K=0–31.

![Two 64-row M tiles decode the same B slice twice. One 128-row M tile decodes it once for all 128 rows.](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16/04-tune-matmul/reuse-across-m-tiles.svg)

The former `64×64×32` configuration uses two wave32s along M and four K splits. For this slice, the workgroup covering rows 0–63 decodes it, and the one covering rows 64–127 repeats the decode. The tuned `128×128×64` configuration has four wave32s along N and stages both A and B in LDS. All four waves participate in decode and WMMA. The B slice is part of a wider K stage and is decoded once for the 128 rows. One K split keeps the accumulators in the same workgroup through all of K, so the kernel can store BF16 directly.

The exercise fills each packed byte with `0x22`, so both four-bit weights are 1. It uses scale `0x38` (1) throughout, except for scale `0x3c` (1.5) in K group 1 of every even channel. The tensor scale divisor is 2. All A rows select K=16 and rows 64 onward also select K=15. For channel 0 that gives `C[0,0] = 0.75` and `C[64,0] = 0.75 + 0.5 = 1.25`. The solution checks these values as part of the entire output. It also runs the unfused route for gate at M=512.

## Choose the configuration

`select_config` takes `(M,N,K)` and returns a fused configuration or `None` for unfused. The table encodes the gfx1151 sweep for down `(N,K) = (5120,17408)` and gate `(17408,5120)`. Within each fused range the launcher uses the next measured power-of-two M bucket, with one shared bucket for M=1–16.

| M bucket | Down tile / waves / K splits | Gate tile / waves / K splits |
| ---: | --- | --- |
| ≤16 | 16×128×64 / 1×4 / 2 | 16×128×64 / 1×4 / 2 |
| 32 | 64×64×32 / 2×1 / 2 | 32×64×32 / 2×1 / 4 |
| 64 | 64×64×32 / 2×1 / 2 | 64×64×32 / 2×1 / 4 |
| 128 | 128×128×64 / 1×4 / 1 | 128×128×64 / 1×4 / 1 |
| 256 | 256×128×64 / 2×4 / 1 | 256×128×32 / 2×4 / 1 |
| 512 | 256×128×32 / 2×4 / 1 | Unfused |
| >512 | Unfused | Unfused |

Tile dimensions are M×N×K stage, and the wave dimensions are M×N. The fused buckets through M64 stage A in registers. The M128 and larger fused buckets stage A in LDS and use K unroll 1. All fused buckets stage decoded B in LDS. Split-K increases the number of workgroups for small M. The larger tiles create enough independent work to favor one split in the measured M128–512 cases.

## Results on gfx1151

**Fused wins through M=512 for down and through M=256 for gate** at the tested powers of two. Unfused wins at every larger tested M for each projection. A fresh nine-batch run at M=512 confirmed the crossover. Down favored fused in all nine batches (3.116 vs 3.455 ms), and gate favored unfused in all nine (3.261 vs 3.391 ms).

The Radeon 8060S (`gfx1151`) sweep used the full layer 0 down and gate weights from the Unsloth Qwen3.8-27B NVFP4 checkpoint. Both paths started with the same packed weights, scales, and BF16 activations. Unfused included the decode launch and its 170 MiB dense BF16 workspace write on each call. [Checkpoint revision](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/blob/16b6615/model.safetensors)

Times are median milliseconds per matmul over seven shuffled GPU-event batches with warmed graphs. Bold marks the lower latency for each projection. Each size passed a full output comparison before timing, a sign-flip and restore check with graph replay, and output and workspace guard checks. Timings use FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. [Raw samples, tested configs and compiler resources](results/gfx1151-power-of-two-m.json)

| M | Down fused | Down unfused | Gate fused | Gate unfused |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.446** | 1.826 | **0.480** | 1.800 |
| 2 | **0.444** | 1.876 | **0.480** | 1.850 |
| 4 | **0.446** | 1.873 | **0.478** | 1.860 |
| 8 | **0.447** | 1.874 | **0.481** | 1.857 |
| 16 | **0.451** | 1.880 | **0.486** | 1.861 |
| 32 | **0.743** | 1.914 | **0.753** | 1.862 |
| 64 | **0.778** | 1.928 | **0.790** | 1.882 |
| 128 | **0.894** | 2.076 | **0.868** | 1.998 |
| 256 | **1.585** | 2.634 | **1.741** | 2.450 |
| 512 | **3.269** | 3.506 | 3.476 | **3.334** |
| 1024 | 6.344 | **5.704** | 6.020 | **5.084** |
| 2048 | 12.764 | **10.746** | 12.129 | **9.208** |
| 4096 | 24.635 | **24.506** | 23.832 | **17.968** |
| 8192 | 50.740 | **45.655** | 49.794 | **40.847** |

### Fused configurations at M=128

The initial sweep compared the 16- and 64-row tiles in the same run. The 128-row result comes from the seven-batch confirmation above. Times are in milliseconds.

| Fused tile | Compute waves M×N | K splits | B decodes across M | Down | Gate |
| --- | --- | ---: | ---: | ---: | ---: |
| 16×64×32 | 1×1 | 4 | 8 | 5.533 | 5.691 |
| 64×64×32 | 2×1 | 4 | 2 | 1.568 | 1.533 |
| 128×128×64 | 1×4 | 1 | 1 | **0.894** | **0.868** |

At M=8192 the best fused configuration still decodes each B slice for 32 M tiles. The two branches were close on down in screening, and unfused won the confirmation and the separate nine-batch repeat.

At M8192 the `256×128×32` fused tile uses 192 VGPRs per lane and 28 KiB LDS per workgroup. Its K64 sibling uses 254 VGPRs and 52 KiB. Both compile with zero scratch. A packed-FP16 decode pilot on the winning fused geometries reduced paired latency by about 1–3% at M128 and M8192. The crossover stayed in the same place.

## Practice

Fill in the two assignments in [practice.py](practice.py). The configuration table and both GPU launches are supplied. The checker tests the route at each cutoff, the bucket just above M16, and the full down and gate outputs with guards. [Worked solution](solution.py)

1. Set `fused_m_limit` from the projection's `(n,k)` pair. Down stays fused through M512 and gate through M256. The supplied branch selects unfused above that limit.
2. Set `m_bucket` to the smallest power of two at least as large as `m`, with a floor of 16. For positive M, `1 << (m - 1).bit_length()` rounds up to a power of two. For example, M17 selects bucket 32.

```bash
nvfp4=lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16
pixi run python "$nvfp4/04-tune-matmul/practice.py"
pixi run python "$nvfp4/04-tune-matmul/solution.py"
```

## Revision question

How many workgroups decode the same B slice across M at M256 with a 64-row tile? What does a 256-row tile change?

<details>
<summary>Answer</summary>

A 64-row tile needs four workgroups across M, so the slice is decoded four times. A 256-row tile needs one workgroup across M and shares one decode across all 256 rows.

</details>

[Previous · Fused dequant and matmul](../03-fused-dequant-matmul/README.md) · [NVFP4 W4A16](../README.md) · [Next · B staging in LDS](../05-lds-bank-conflicts/README.md)
