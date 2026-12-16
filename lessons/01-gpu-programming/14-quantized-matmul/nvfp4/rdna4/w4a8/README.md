# RDNA 4 · NVFP4 W4A8 matmul

Start with the [K16 FP8 WMMA example](../format/10-fp8-wmma/README.md), then continue to [01 · Fused matmul with repacked weights](01-fused-matmul/README.md).

This path ports the [RDNA 3 repacked WMMA kernel](../../rdna3/w4a16/06-repacked-weights/README.md). It retains the panel layout and scheduling choices, uses FP8 activation and weight fragments, and applies the tensor multiplier at the BF16 store. The [R9700 measurements](01-fused-matmul/results/README.md) cover prepared weights and the complete repack-plus-matmul pipeline.

[Large batches](01-fused-matmul/results/large/README.md) compare tuned WMMA and BF16 torch.mm through M=8196, including activation conversion and checkpoint preparation.

[vLLM selector tuning](results/selector.md) compares the [initial selector](results/README.md) with the tuned schedules on 19 model projections at 21 token counts. It measures the FP8 core and the complete BF16-input layer separately. The [KV-A prefill comparison](results/mixed.md) includes the [full BF16 layer results](results/mixed-tables.md) for both FlyDSL versions. The [two-buffer follow-up](results/reuse.md) retests the 21 KV-A cases after reducing temporary storage. The [split-K read comparison](results/hints.md) measures three MLP down projections at every M from 32 through 65. The [96-row comparison](results/medium.md) fills in every M from 65 through 96 for 17 projections and follows SmolLM2 down through M=129. The [two- and four-row comparison](results/short.md) measures fused WMMA at M=2–4 on DeepSeek KV-A and SmolLM2 down. The [packed BF16 comparison](results/packed-max.md) extends 32-column fusion to M=5–16 on seven catalog projections.

Continue to [02 · Packed FP8 dot GEMV](02-packed-dot-gemv/README.md) to split K across lanes and [compare the two kernels at M=1–16](02-packed-dot-gemv/results/README.md).

On gfx1201, lessons 04–08 use [two WMMA launches at M=8196](../../../../../../experiments/nvfp4-rdna4/README.md#row-splitting-at-m8196) for down and gate. The main grid handles 8192 rows and a skinny tile handles the last four. Both launches share the prepared panels. [Lesson 07](07-single-pass-repack/README.md#count-the-launches) shows how to request the tuned single-launch alternative.

## Optimize the fused WMMA path

Resume from lesson 01 for the following experiments. Lesson 02 remains the small-batch dot path.

| Lesson | R9700 finding |
| --- | --- |
| [03 · Compute roofline](03-compute-roofline/README.md) | Adding LUT decode and K16 scaling reduced the register-only rate from 258.87 to 146.89 TFLOP/s. |
| [04 · Column scaling](04-column-scaling/README.md) | Every WMMA tile now scales one 16-column fragment at a time. Retuning improved both large projections. |
| [05 · Double-buffered LDS](05-double-buffered-lds/README.md) | Two slots reduced down projection time at M=512 with K32. Use `lds_buffers` to compare one and two slots. |
| [06 · Tune stage depth](06-tune-stages/README.md) | One K64 slot with paired loads beat both K32 options at M=512. |
| [07 · Single-pass repack](07-single-pass-repack/README.md) | Writing both panels in one GPU pass cut raw checkpoint to output time by about 6× at M=128. |
| [08 · LDS tuning](08-lds-tuning/README.md) | Compact XOR reduced end-to-end down latency by 5.20% at M=256 on the same tile. Retuning the tile saved 5.68% at M=512. |

All six WMMA lessons [derive weight load width from the schedule](01-fused-matmul/README.md#automatic-weight-loads). The [per-lesson R9700 sweeps](../../../../../../experiments/nvfp4-rdna4/auto-width/course/README.md) compare each kernel with its earlier presets. The [thread-count comparison](../../../../../../experiments/nvfp4-rdna4/auto-width/README.md) and [width search](../../../../../../experiments/nvfp4-rdna4/auto-width/retune/README.md) explain the 64-bit LDS fallback.

[Wider direct weight loads](../../../../../../experiments/nvfp4-rdna4/lanes/README.md) matched small-M throughput after tuning and slowed large gate projections. All WMMA lessons keep the original panel layout.

[Experiment log and timing data](../../../../../../experiments/nvfp4-rdna4/README.md) include the rejected variants and separate prepared-panel and raw-checkpoint timings.

[NVFP4](../../README.md) · [Quantized matmul](../../../README.md)
