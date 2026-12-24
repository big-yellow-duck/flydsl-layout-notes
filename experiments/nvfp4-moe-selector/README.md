# vLLM NVFP4 MoE selector baseline on Radeon 8060S

[Profiler-guided selector tuning](TUNING.md) compares this baseline with the revised dispatch policy and includes validation on checkpoint activations.

This baseline uses the local `rdna3-nvfp4-moe` working tree after integrating the lesson 12 kernels and before retuning the selector. The sweep uses each model's top-k, expert count and activation at every power of two from 1 to 8192 tokens. No schedule was forced.

![Roof reached and dispatch by token count](baseline.svg)

[All 70 cases](baseline.csv) · [Timings, expert histograms, seeds and backend file hashes](samples.jsonl) · [Reference calibration](../nvfp4-moe-roofline/README.md)

| Shape | H | I | Experts | Top-k | Activation |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen4 | 2048 | 512 | 256 | 8 | SiLU |
| Qwen3 | 2048 | 768 | 128 | 8 | SiLU |
| Qwen3.8 | 2560 | 640 | 512 | 10 | SiLU |
| Inkling 2 | 2304 | 1152 | 128 | 8 | SiTU, both caps 7 |
| Gemma4 | 2816 | 704 | 128 | 8 | Tanh GELU |

## Where to compare schedules

Each shape reaches its lowest fraction near the transition between the two ideal limits. The minimum occurs at 32 to 80 routes per active expert despite an eightfold spread in token count. For these uniform draws all experts are active at those minima, so M × top-k / E is a useful candidate predictor with no device reads. The roof changes slope at this transition. A dip alone cannot identify the fastest schedule.

| Shape | M at minimum | Routes per active expert | Selected | Median ms | Ideal ms | Roof reached |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Qwen4 | 2048 | 64 | LONG | 5.741 | 2.449 | 42.7% |
| Qwen3 | 512 | 32 | MIXED | 3.391 | 1.406 | 41.4% |
| Qwen3.8 | 4096 | 80 | LONG | 18.466 | 9.568 | 51.8% |
| Inkling 2 | 1024 | 64 | LONG | 5.842 | 3.100 | 53.1% |
| Gemma4 | 1024 | 64 | MEDIUM | 5.153 | 2.315 | 44.9% |

## Measurement

Each point uses seeded synthetic BF16 hidden states, native NVFP4 weights and independent uniform expert scores. Each token selects distinct experts and applies softmax to the selected scores. This controls routing across shapes. Actual serving traces may concentrate work on fewer experts and change both latency and the ideal payload.

The timer starts with resident route IDs and coefficients and ends at reduced BF16 output. HIP graphs include palette generation, worklists where applicable, gate/up, activation, down, route weighting and reduction. Compilation, allocation and router scoring are outside the graph. Small cases cycle through enough separate weight banks to touch at least 64 MiB of active weights per replay. Times are per layer. Each case passed a finite-output check. The CSV reports the 10th percentile, median and 90th percentile of 21 warmed graph samples for a single routing draw.

## Reading the roof

For R = M × top-k and U active experts, useful projection work is 6HIR FLOPs. Ideal bytes are 3HIU × 9/16 for weights and scales, 4MH for input and output, 8R for routes and 8U for expert factors. Each active expert is read once under this assumption. The calibrated streaming read rate is 244.70 GB/s. The compute time adds the useful dot and WMMA work divided by their respective rates of 23.63 and 42.08 TFLOP/s. The slower of ideal memory and compute times divided by measured median time gives the roof fraction. The ideal limit identifies which term dominates this model. Actual traffic and hardware utilization require profiling.

The CSV also estimates useful projection FLOPs as a percentage of issued FLOPs from the route histogram. MEDIUM uses 48-row descriptors and rounds live bands up to 16 rows. LONG gate/up uses 32-row bands for 128-row tiles and 48-row bands for 96-row tiles. LONG down rounds to 32 rows. This estimate excludes dequantization, activation and reduction.

## Reproduction

Run from the sibling vLLM worktree in the ROCm environment described in [the tuning notes](TUNING.md#reproduction). The measurement script reconstructs the original backend in a temporary directory and resumes matching samples. Move the existing samples file aside for a fresh run.

```bash
p=../flydsl-layout-notes/experiments/nvfp4-moe-selector
python "$p/measure.py"
python "$p/chart.py"
```
