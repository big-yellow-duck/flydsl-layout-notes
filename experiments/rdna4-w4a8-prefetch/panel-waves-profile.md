# Panel wave ownership on gfx1201

Adjacent panels improve vector L0 locality on the large hybrid tiles. At gate/up M=1024 they remove about seven million L0 misses per hot GEMM. Read traffic leaving L2 stays within 0.5 MiB and the LDS bank-conflict counter stays at zero. Enabling the same mapping on the all-register gate/up kernel introduces spills.

## M=1024

Each cell reads **interleaved → adjacent** (`panel_waves=False → True`). Latencies are unprofiled medians in microseconds from 51 randomized rounds, seed 8519. Counters are medians of seven hot dispatches. The CSV includes the evicted counters, both timing seeds, tile geometry and resource counts for every case. [48 measurement rows](panel-waves-gfx1201.csv)

| Projection and operand placement | Hot µs | Evicted µs | Vector L0 hit | L0 misses, millions | L2 hit | Reads leaving L2, MiB |
|---|---:|---:|---:|---:|---:|---:|
| Gate/up, A registers + B LDS | 1547.3 → 1521.1 | 1530.2 → 1494.1 | 81.65% → 85.36% | 34.90 → 27.86 | 96.68% → 95.87% | 215.42 → 215.87 |
| Down, A registers + B LDS | 824.5 → 815.5 | 836.3 → 823.7 | 83.00% → 84.52% | 15.69 → 14.28 | 95.50% → 95.07% | 162.40 → 162.37 |
| Gate/up, both registers | 2338.1 → 2388.0 | 2305.4 → 2332.8 | 71.74% → 67.23% | 56.50 → 72.88 | 97.95% → 96.64% | 216.28 → 258.36 |
| Down, both registers | 1221.1 → 1228.0 | 1212.1 → 1211.7 | 74.30% → 74.32% | 27.99 → 27.97 | 96.19% → 96.18% | 249.99 → 250.09 |

**Hybrid.** Gate/up issues 190.23M vector L0 requests with either mapping. L2 misses stay near 1.16M as fewer requests reach L2, explaining how its hit percentage can fall while the kernel speeds up. The gate/up tile has four waves along M and two along N. Adjacent physical wave IDs now work on the same A row panels across the two N partitions. That creates an opportunity to reuse A earlier. The kernel derives global A prefetch addresses from the WMMA layout. The cooperative global B and scale loads use the same thread and slot coordinates with either setting. The counters aggregate the dispatch, so attributing individual hits to A is an inference. [Lesson 12 kernel](../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/12-panel-waves/solution.py)

**Both registers.** The direct B prefetch also follows wave ownership. At gate/up M=1024 both settings allocate 256 VGPRs. Adjacent panels raise the private segment from 0 to 168 bytes per work-item. The emitted adjacent-panel ISA contains 36 scratch loads and 35 scratch stores counted statically. Total hot vector L0 requests rise from 199.95M to 222.38M. Down M=1024 uses 240 VGPRs and zero scratch in both settings and shows little movement in cache traffic.

**LDS.** Every hybrid dispatch recorded zero bank-conflict cycles. At M=1024 the indexed LDS activity was 27.85M cycles on gate/up and 25.07M on down with either mapping. Both-register dispatches had zero indexed LDS activity. A separate volatile LDS read probe on each board recorded 0 conflict cycles for consecutive words and 8,126,464 conflict cycles out of 8,421,376 indexed-active cycles (96.5%) for a stride of 64 words between lanes.

**Cache depth.** The profiler's vector L0 metric uses TCP cache-line requests and misses. The L2 hit rate uses GL2C hits divided by hits plus misses. Read MiB uses the size-weighted GL2C read requests sent past L2 (`FetchSize / 1024`). The exposed gfx1201 events provide no Infinity Cache hit count or way to distinguish an Infinity Cache hit from a VRAM access in that byte total. The evicted run still permits reuse within the GEMM.

## Controls and repeatability

- Two Radeon AI PRO R9700s, down on GPU 0 and gate/up on GPU 1. Both settings of each pair ran on the same board with identical checkpoint weights, activation values, tile, cache modifiers and prefetch schedule. Qwen3.8-27B-Quark layer-0 weights were lane-packed before collection. On/off outputs matched bit for bit over the full BF16 output. A separate decode checked 64 sampled output columns across all rows.
- At M=64 both geometries map the same panels to each wave. Hot hybrid times in the first run were 172.1 → 172.2 µs for gate/up and 87.6 → 88.4 µs for down. At M=256, gate/up hybrid L0 misses fell from 5.18M to 4.38M and hot time fell on both seeds. Down hybrid showed no consistent timing gain at M=256.
- A second independent timing run used seed 197 and reversed the M order. At M=1024 adjacent panels again reduced hot hybrid time by 1.8% on gate/up and 1.0% on down. With evicted weights the reductions were 2.8% and 1.2%. The gate/up all-register hot time again increased, by 1.1%.
- Timing used ordinary clocks and HIP graph events. Hot runs replayed the same graph immediately before measurement. Evicted runs read a 256 MiB buffer then warmed the activations and their scales. rocprofv3 1.4.1 counter collection ran separately under the driver's standard profiling clock state. The initial ordinary-clock pass returned zero hits and zero misses at L2 even on active dispatches. The standard state produced nonzero traffic and passed the LDS positive control on both devices. [R9700 driver profiling-clock behavior](https://github.com/ROCm/rocprofiler-sdk/issues/155)

## Reproduce

Use the checkpoint and benchmark utilities from the pinned PR checkout at `0556505ab5877ba66b794f73bf1a8cbd4f36a1a3`. The compiler used here was the installed FlyDSL 0.4.1. The source measured before the lesson split had SHA-256 `b4a709019db79596722dc21c65c6f23e5ab6dff2da5756e5eb07e0e54d6bc92b`. [Checkpoint setup](../../lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/results/repacked-vs-pr1374.md#benchmark-inputs-and-commands)

Run this example for gate/up. Substitute GPU 0, `/dev/dri/renderD128` and `mlp_down` for the down run on this host. Match the render node to the GPU on other systems. The counter wrapper holds AMDGPU’s standard profiling state for the lifetime of rocprofv3 and releases it on exit.

```bash
export HIP_VISIBLE_DEVICES=1
worker=experiments/rdna4-w4a8-prefetch/profile_panel_waves.py
geometries=lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/results/prefetch-lane-configs-gfx1201.json
args=(--weights /tmp/pr1374-weights --flydsl-src /tmp/compare-flydsl-pr1374 --projection mlp_gate_up --configs "$geometries")
pixi run python "$worker" "${args[@]}" --rounds 51 --output /tmp/gate-up-timing.json
pixi run python "$worker" "${args[@]}" --rounds 51 --seed 197 --m 1024 256 64 --output /tmp/gate-up-repeat.json

python experiments/rdna4-w4a8-prefetch/with_profiling_clocks.py /dev/dri/renderD129 \
  pixi run rocprofv3 --selected-regions --kernel-rename --marker-trace -f csv \
  -d /tmp/gate-up-counters -o panel \
  --pmc 'SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE SQ_INSTS_LDS LDSBankConflict TCP_REQ TCP_REQ_MISS L0CacheHit GL2C_HIT_sum GL2C_MISS_sum' \
  --pmc 'FetchSize SQ_WAVES_sum TA_BUFFER_LOAD_WAVEFRONTS_sum' \
  -- python "$worker" "${args[@]}" --rounds 7 --profile
```
