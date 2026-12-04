# LDS bank conflicts in MXFP4 lesson 04

All 120 fused configurations measured a nonzero LDS bank-conflict ratio on the Radeon 8060S (`gfx1151`). This covers the 119 configurations in the lesson's timing sweep and the additional configuration selected by the lesson for down at M=1. The unpadded B loads into WMMA fragments account for most of the conflict cycles. Three marked dispatches per shape and configuration followed a full output check against the FP32-accumulated reference. [Lesson 04](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/04-tune-matmul/README.md) · [Every configuration, raw counter sample, and probe source](lesson04-lds-gfx1151.json)

The profile uses the current fused kernel with the original Quark weights and launch settings from the lesson's timing sweep. The ratio is `100 × SQC_LDS_BANK_CONFLICT_sum / SQC_LDS_IDX_ACTIVE_sum`. It describes indexed LDS cycles. Both events appear as emulated counters on this device. [Archived timing sweep](large-tiles-gfx1151.json) · [AMD gfx1151 counter formulas](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/7.13.0-preview/conceptual/rdna/tcp-cache.html)

## Results by shape

Down uses `(N,K) = (5120,17408)`. Gate/up uses `(34816,5120)`. The fused columns show the fastest fused configuration from the original timing sweep at each shape, including the shapes where lesson 04 dispatches separate dequant and BF16 GEMM.

| M | Down best fused tile | Down ratio | Gate/up best fused tile | Gate/up ratio | Lesson 04 dispatch |
| ---: | --- | ---: | --- | ---: | --- |
| 1 | 16×64×64 | 82.35% | 16×128×64 | 82.35% | Fused |
| 16 | 16×64×64 | 82.35% | 16×128×64 | 82.35% | Fused |
| 32 | 32×64×64 | 82.35% | 32×64×64 | 82.35% | Fused |
| 64 | 64×32×32 | 66.67% | 64×64×64 | 82.35% | Fused |
| 128 | 128×128×32 | 36.84% | 128×128×64 | 53.85% | Fused |
| 256 | 256×128×32 | 37.84% | 256×128×32 | 37.84% | Fused |
| 512 | 256×128×32 | 37.84% | 256×128×32 | 37.84% | Fused |
| 513 | 128×128×32 | 36.84% | 128×128×64 | 53.85% | Two launches |
| 768 | 256×128×64 | 54.90% | 256×128×32 | 37.84% | Two launches |
| 1024 | 256×128×32 | 37.84% | 256×128×32 | 37.84% | Two launches |
| 2048 | 256×128×32 | 37.84% | 256×128×32 | 37.84% | Two launches |

The lesson 04 selection for down at M=1 has a different cache setting from the fastest fused timing row and the same 82.35% conflict ratio. The other fused selections match the timing table. The standalone decoder used zero indexed LDS cycles. The BF16 `torch.mm` kernels used LDS and recorded zero bank-conflict cycles at all 22 shapes.

The matched `256×128` tile with `2×4` waves measured 37.84% at K32 and 54.90% at K64 for both projections at every tested M from 256 to 2048. At down M=512, the variants each executed 16.02 million LDS instructions. The conflict count doubled from 38.99 million to 77.99 million cycles. Holding K32 fixed across M keeps the access pattern per wave fixed.

## Trace the LDS accesses

B is staged in `(N,K)` order with an unpadded row stride. A is staged with eight extra BF16 values per row from the M=128 bucket onward. The emitted `ds_load_b128` reads eight consecutive BF16 values per lane. At a fixed K offset, neighboring B channels are 64 bytes apart at K32 and 128 bytes apart at K64. The latter returns to the same banks in a 32-bank slice. Padded A rows advance by 80 and 144 bytes, respectively. [Staging layouts and WMMA loads](../../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py) · [AMD RDNA 3.5 ISA §12.1](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=129)

A wave32 probe issued 256 repeated 128-bit operations using the same lane addresses. Loads select row `lane % 16`, as the WMMA fragments duplicate rows or channels across half-waves. Store cases reproduce the cooperative staging addresses. The read probe first initializes LDS. The store probe reads back one vector per lane to check the writes.

| Probe pattern | Row spacing | Conflict ratio |
| --- | ---: | ---: |
| Contiguous read control | 16 B | 0.00% |
| B K32 fragment read | 64 B | 74.64% |
| B K64 fragment read | 128 B | 87.29% |
| Padded A K32 fragment read | 80 B | 0.00% |
| Padded A K64 fragment read | 144 B | 0.00% |
| B contiguous staging store | Contiguous lane words | 0.00% |
| Padded A K32 staging store | 80 B | 50.00% |
| Padded A K64 staging store | 144 B | 0.39% |

The per-wave access model matches the raw LDS instruction, indexed-cycle, and conflict-cycle counts for all 120 fused configurations. For the `256×128×32` tile, eight B fragment reads contribute 96 conflict cycles per wave per stage, and four padded A staging stores contribute 16. The corresponding K64 tile doubles the per-stage B reads and raises the modeled conflict cost per B read from 12 to 28 cycles. With half as many K stages, the total conflict count still doubles.

## Reproduce

Use the original Quark byte dumps described in lesson 04. Pass `--projection` or `--m` to run smaller batches. The driver accepts `--config selected`, `--config best_fused`, `--config two_launch`, or a name from the original sweep.

```bash
experiment=experiments/mxfp4-w4a16-optimization
pixi run --locked rocprofv3 --selected-regions --kernel-rename --marker-trace \
  --output-format csv --output-directory /tmp/mxfp4-lesson04-lds --output-file lesson04 \
  --pmc 'SQC_LDS_BANK_CONFLICT_sum SQC_LDS_IDX_ACTIVE_sum SQ_INSTS_LDS_sum LDSBankConflict' \
  -- python "$experiment/profile_lesson04_lds.py" \
  --weights /tmp/qwen38-quark-weights --metadata /tmp/mxfp4-lesson04-lds.json
```

The raw archive contains the HIP probe in `wave32_probe.asm_source`. Compile it with `pixi run --locked hipcc -O3 -std=c++17 --offload-arch=gfx1151` and run the binary under the same `--pmc` group with `--kernel-include-regex 'lds_(read|write)'`.
