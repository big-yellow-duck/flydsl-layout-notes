# Profiling NVFP4 routed experts on gfx1151

[Lessons](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/README.md) · [Timings and limits](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/results/README.md) · [Per-lesson comparisons](results/promotions.csv) · [All replay medians](results/replays.csv) · [Counters](results/counters.csv)

This experiment asks how fast a single GPU can evaluate the routed experts of a Qwen4-35B-A3B-shaped layer directly from NVFP4 weight bytes. The [trace collection](../qwen4-bf16-comparison/routing/README.md) supplies top-eight IDs and FP32 coefficients from real coding, GSM8K and general requests, including reasoning and answer tokens. The recordings came from INT4 model runs. Hidden states and NVFP4 checkpoints are seeded test tensors. These are kernel measurements. They say nothing about output quality, router accuracy under another quantization, or whole-model tokens per second.

## Reproduce one comparison

Run from the repository root with the course Pixi environment. The measurements used a Radeon 8060S, `gfx1151`, 40 compute units, wave32, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385. The lesson progression uses the pinned FlyDSL 0.4.1 environment throughout. Avoid concurrent GPU work.

```bash
export FLYDSL_GPU_ARCH=gfx1151 OMP_NUM_THREADS=6
bench=experiments/nvfp4-moe-rdna3
scratch=$(mktemp -d)
tar -xJf "$bench/results/palette-trials.tar.xz" -C "$scratch" baseline
pixi run --frozen python "$bench/compare.py" old01 old02 old03 01 02 03 04 \
  --source-dir "$scratch/baseline" \
  --rounds 12 --seed 801 --output /tmp/nvfp4-common.json
pixi run --frozen python "$bench/compare.py" 02 03 04 --cases p8k p8h m1224 \
  --rounds 40 --seed 802 --output /tmp/nvfp4-windows.json
pixi run --frozen python "$bench/compare.py" prefil/09 prefil/10 \
  --cases ../int4/coding-long-6000-p50 ../int4/gsm8k-long-6000-p95 \
  ../int4/general-long-6000-p50 p8k p8h --rounds 40 --seed 416 \
  --output /tmp/nvfp4-long.json
pixi run --frozen python "$bench/check.py" decode/batched/09 prefil/10 --standalone
```

Add `--large-bank` to the `check.py` command to test expert offsets at and beyond 4 GiB for gate/up and 2 GiB for down. The test compares three selected experts with a compact PyTorch reference and needs about 7 GiB of free GPU memory.

The [driver](compare.py) resolves each short name to a standalone `solution.py`, and each case name to a recorded NPZ. `d1` is `decode-m1-p50`, `d64` is `decode-m64-p50`, `hot` is `decode-m64-initial-p95`, `m316` is `mixed-129-512-p50` and `p8k` / `p8h` are the p50 / p95 routing samples at 8,027 tokens. The percentile labels describe how examples were chosen. Each reported latency is a median of replays.

A lesson is retained only after passing the checks, improving the median and winning a strict majority of paired rounds **on every case of its comparison**. Results from `--quick`, `--hot`, individual stages, or a profiler run cannot qualify a lesson. A branch can have its own domain. For example, the direct one-row route exercise targets tiny decode calls and is a poor choice for long prefill. The [audit](audit.py) records each predecessor, verifies source and fixture hashes, recomputes medians and paired wins, rebuilds the 2,148 profiler records and checks the archive without compiling kernels.

```bash
pixi run --frozen python "$bench/audit.py"
```

To regenerate the CSV summaries from the saved samples, add `--write` to the audit command. Run `python3 tools/draw_nvfp4_moe_results.py` to redraw the plots. Both steps run without GPU work.

## Reuse the format 06 lookup

The [before and after table](results/palette.csv) pairs each archived lesson with its replacement in [one interleaved run](results/lessonsA.json). The previous 01 and 02 decoded in registers, while 03 already used the scaled BF16 table. The new 01 and 02 also change their load widths. Compare `old02` with `old03` to keep widths fixed. In the [extended comparison](results/long-windows.json), `hw82` has the exact source hash of the final 03. Use `03` to reproduce it.

The [trial archive](results/palette-trials.tar.xz) keeps the prior reports in `original/`, the previous lessons in `baseline/` and the trial sources by SHA-256 in `sources/`. In `trials/`, the private wide-load version in `full` lost at four tokens. The candidate in `verified` passed the short run, but 04 failed to improve on it at 8,027 tokens in `longcheck`. Grouping neighboring tiles in `grid` gave inconsistent results. Splitting gate and up between lanes in `extended` also left 04 tied or slower on long prompts. The final 03 shares packed bytes and reads scale keys in both lanes. The compiler assertion in `compile/` ended a buffer-load trial before timing. The original profiler packets for 01–03 describe the archived sources.

## What was timed

* Each input has `H = 2048`, `I = 512`, `E = 256`, `S = 8`. The two arrays of row-major E2M1 bytes have shapes `[256,1024,1024]` and `[256,2048,256]`. Each 16-weight group has a raw E4M3FN scale. There are two FP32 multipliers per expert, one per projection.
* `tensors()` fixes seed 20261222. Weight bytes cover 0–255. Scale bytes are drawn from 36–64. The actual global multipliers come from `(0.27 + 0.17 × U) / sqrt(K)`. Hidden states use a separately seeded standard normal. IDs and coefficients are copied from the recordings. No logits, prompts, generated text or model weights are required to run these tests.
* Capture begins with GPU-resident operands and routes. It includes the necessary grouping and indexing, palette construction, packed reads, scale application, both expert projections, SiLU and multiply, route weighting, scatter and final reduction. Direct lessons can omit sorting. The checkpoint stays in its original row-major layout. Each graph reconstructs any required lookup tables and scheduling data on the GPU on every invocation.
* The driver checks eager output, captures the complete operation, changes the IDs and reverses the coefficients, replays, restores them and replays again. The reference separately unpacks into BF16, uses FP32 matmuls and applies the intermediate BF16 rounding boundaries. Each output element must satisfy `abs(error) ≤ 0.008 + 0.018 × abs(reference)`. The small worked trace also has an exact check. The correctness path, graph capture, allocation and warmup are outside the timed region.
* The timed interval starts after stream synchronization. It covers only complete graph replays and their completion fence, measured with `perf_counter_ns`. A round shuffles implementations and the next round reverses the order. Divide elapsed time by the number of calls. By default each timing uses 12 replays for up to 4 tokens, 4 through 128, 2 through 1,000 and 1 beyond that. The raw files give the actual rounds and repetitions.
* A single expert has 1,769,472 packed weight and block-scale bytes. For small inputs a graph cycles over identical copies at distinct addresses until at least 64 MiB of active weight data has been visited. This takes five copies for the one-token case. Comparisons divide by the same copy count for every implementation. The `--hot` control uses one address. The 372-input test changes routes at 64 tokens and uses one address per operand.
* The full routing layer here begins after top-k. Router scoring and selection, attention, shared experts, communication, a serving loop and wall-clock model execution are beyond this boundary.

## Replay the recorded workload

The [integrated solution](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py) embeds the six presets. [Integration checks](../moe-integrated-dispatch/README.md) pair its automatic selection with the original policy. The performance progression still covers the 19 constituent lessons.

[replay.py](replay.py) selects a module solely from the token count **before capture**. Live IDs remain inputs to the graph. [changing.py](changing.py) reuses one graph per implementation while changing 372 complete 64-token layer calls from [the larger archive](../bf16-expert-ownership/08-counted-decode/fixtures.zip). It checks every timed output outside its timing window, shuffles cases on every pass and rotates through all six backend orders twice over 12 passes. The median total uses the sum of call times in each pass. There are no idle gaps or input copies in that total.

```bash
pixi run --frozen python "$bench/replay.py" --suite all --output /tmp/nvfp4.json
pixi run --frozen python "$bench/changing.py" --output /tmp/nvfp4-changing.json
pixi run --frozen python "$bench/choices.py" --output /tmp/nvfp4-choices.json
pixi run --frozen python "$bench/choices.py" --suite progression --output /tmp/nvfp4-progression.json
```

The [schedule comparison](choices.py) uses the same 372 inputs and rotation with three FlyDSL implementations in the course environment. The selected path uses four-row dots for gate/up and 16-row WMMA for down. The mixed path chooses between dots and WMMA for gate/up from the live counts. Medium prefill uses 32-row WMMA for both projections. The [results](results/choices.csv) give the medians and paired wins of the two alternatives against the selected path. Choosing the fastest median separately after every measurement is an optimistic estimate of the available savings. A real selection rule has to work from information available at launch or inside the graph.

The `progression` suite puts the first lesson, the last common lesson and the selected specialized kernel in the same 12-round comparison. It uses the original 12 inputs from the first four lessons. The resulting speedups are measured directly, since multiplying gains from different experiments would combine different inputs and measurement conditions.

Each suite has its own [manifest](../qwen4-bf16-comparison/routing/replays/queue1/manifest.csv). `queue1` has 45 entries, `small` has 27 and `int4` has 53. Two two-token entries in `int4` share a file digest. The aggregate keeps one observation per manifest entry. The inputs are equally weighted examples from these collections. They do not encode a deployment's frequency distribution. Some of the same traces informed tuning. `--resume` on `replay.py` checks the stored metadata and fixture hashes before continuing a partial output.

## Compare vLLM in the native ROCm environment

The cross-backend run used one environment for all implementations, with FlyDSL 0.5.5, Triton 3.8.0 and a native ROCm build of [vLLM at 591087e9](https://github.com/big-yellow-duck/vllm/tree/591087e9addd6ab73c4d4f2caf384af4c21b3f33). The JSON reports include package versions and the NVFP4 kernel hash. Point `VLLM_ROOT` at that checkout with its matching virtual environment. Compiled alignment, SiLU and reduction operators are required. The scripts fail visibly if they are missing.

```bash
export VLLM_ROOT=/path/to/vllm
export PATH="$VLLM_ROOT/.venv/bin:$PATH" PYTHONPATH="$VLLM_ROOT"
export VLLM_ROCM_USE_AITER=0 VLLM_MOE_PADDING=0 VLLM_ROCM_MOE_PADDING=0
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
for suite in queue1 small int4; do
  python "$bench/replay.py" --suite "$suite" --with-vllm --rounds 12 \
    --output "/tmp/nvfp4-$suite.json"
done
python "$bench/changing.py" --with-vllm --rounds 12 --output /tmp/changing.json
python "$bench/tiles.py" --cases d1 d4 d16 d64 m316 m632 m1224 \
  ../int4/coding-long-6000-p50 p8k --rounds 12 --output /tmp/tiles.json
python "$bench/controls.py" --rounds 16 > /tmp/controls.json
```

`triton` uses vLLM's [NVFP4 emulation launch function](https://github.com/big-yellow-duck/vllm/blob/591087e9addd6ab73c4d4f2caf384af4c21b3f33/vllm/model_executor/layers/fused_moe/experts/nvfp4_emulation_moe.py) twice. The adapter supplies BF16 activations to match W4A16, runs `moe_align_block_size`, `silu_and_mul` and `moe_sum` on the GPU and includes these calls in capture. The complete emulation class also simulates activation quantization. The comparison isolates the weight-only path. It does not demonstrate an installed vLLM backend or compatibility with the quantized class's full API.

`bf16` invokes vLLM's modular `TritonExperts.apply` through [the existing driver](../../tools/compare_expert_ownership.py). Its dense weights are already expanded before capture. It is useful context for the cost of the routed computation at another storage precision. Both baselines receive exactly the same IDs, coefficients and hidden states as FlyDSL.

The installed vLLM build had no matching tuned configuration for this device and shape. The default comparison follows its fallback tile choice. [tiles.py](tiles.py) also searches a bounded set of launch options exposed by the original vLLM projection kernel. It changes only the per-call configuration, including compact scale loads, tile shapes, warps and M grouping. The fastest tested setting can differ by recording. This gives the comparison the benefit of selecting the best measured median on each input. It is a tuning sensitivity check on nine inputs.

## Collect counters

Run the profiler separately from graph timing. The selected regions cover equivalent warmed eager dispatches. That makes kernel names, order and resource use visible without mixing instrumentation into the speedups. The package providing `rocprofv3` must be installed in the ROCm environment.

```bash
pixi run --frozen rocprofv3 --selected-regions -d /tmp/nvfp4-profile \
  -o profile --output-format csv --pmc FETCH_SIZE SQ_WAVES_sum SQ_INSTS_LDS_sum \
  SQ_WAVE_CYCLES_sum SQ_INSTS_ALL_sum -- python "$bench/compare.py" \
  --quick --profile 3 prefil/09 prefil/10 --cases p8k > /tmp/dispatches.json
python3 "$bench/counters.py" /tmp/dispatches.json \
  /tmp/nvfp4-profile/profile_counter_collection.csv > /tmp/counters.csv
pixi run --frozen python "$bench/stages.py" prefil/09 prefil/10 \
  --cases p8k --rounds 10 --repeats 1
```

[counters.py](counters.py) sorts packets by dispatch ID before joining them to case, implementation, repetition and stage. `FETCH_SIZE` is reported in KiB here and divided by 1,024 for MiB. Fetch requests and the unique packed footprint answer different questions. `SQ_WAVE_CYCLES_sum` adds cycles across waves. It cannot serve as elapsed time. `VGPR_Count` is per thread. Scratch and LDS fields are the sizes supplied by the profiler. The vector ALU pass used `LDSBankConflict SQ_INSTS_FLAT_LOAD_sum SQ_INSTS_FLAT_STORE_sum SQ_INSTS_VALU_sum`. Blank columns mean the pass did not collect that metric.

[stages.py](stages.py) captures each launcher separately with its existing operands. Its purpose is locating a bottleneck. Summing these graphs can give a different result from the full layer because of launch and cache effects. [controls.py](controls.py) times a 256 MiB linear read and dense BF16 matrix multiplication with ordinary and transposed right operands. Their best median rates provide empirical references for [the plots](../../tools/draw_nvfp4_moe_results.py).

## Inspect the evidence

| Record | Contents |
| --- | --- |
| [palette.csv](results/palette.csv) | Changes to lessons 01–03 across all 12 cases, including table preparation. |
| [promotions.csv](results/promotions.csv) | Every declared case and pair. `run` selects the adjacent JSON file with raw samples and hashes. |
| [replays.csv](results/replays.csv) | Individual call medians, timing ratios, paired wins, useful bandwidth and TFLOP/s, row padding and logical weight panel visits from the actual expert counts. |
| [choices.csv](results/choices.csv) · [raw samples](results/choices.json.gz) | Sensitivity to the choice of schedule at a fixed 64 tokens as actual expert counts change. |
| [progression.csv](results/progression.csv) · [raw samples](results/progression.json.gz) | Cumulative speedup from the first routed WMMA and from the last shared step. |
| [queue1](results/queue1.json.gz), [small](results/small.json.gz), [int4](results/int4.json.gz), [changing](results/changing.json.gz), [tiles](results/tiles.json.gz) | Compressed native-environment reports, including every timing sample. |
| [counters.csv](results/counters.csv) · [stages.csv](results/stages.csv) | Dispatch counts and separate stage timing diagnostics. |
| [controls.json](results/controls.json) · [validation.json](results/validation.json) | Local throughput controls and checks for all standalone lessons. |
| [screen.csv](results/screen.csv) · [experiments.tar.xz](results/experiments.tar.xz) | Development trials, candidate sources, counter packets, historical revisions and failed checks. |

Extract the archive into a temporary directory to inspect an unsuccessful experiment. For instance, `bc8x64` changed the ordering of gate panels. It regressed at 32 tokens even though it helped larger batches.

```bash
scratch=$(mktemp -d)
tar -xJf "$bench/results/experiments.tar.xz" -C "$scratch"
pixi run --frozen python "$bench/compare.py" --source-dir "$scratch/candidates" \
  decode/batched/07 bc8x64 --cases d32 d64 m97 --rounds 16
```

`files.csv` in the archive contains hashes. `reports/` stores trial JSON and `counters/` stores the original dispatch records. `history.csv` maps earlier source hashes to their snapshots. `history/` also includes the first selector and initial native baseline runs. The archived first revision of `prefil/10` used a separate one-wave kernel and lost on `p8h`. The retained variant uses four waves and a smaller shared tile.

One early `decode/batched/06` attempt overwrote the result of the half-wave exchange with the original lane's data. It failed the exact two-token example. The archive contains its source in `history/invalid06-proj.py`, verified against the hash from its `dpro` run. The published counters use the corrected `dprofinal` pass. `failures.csv` records failed numerical and compiler trials. `mpbusy` was interrupted during counter collection.

Treat `early` rows as development measurements from the original single-address driver. Some trials skipped correctness checks. The `checked` column and the raw run metadata record the distinction. The archive includes regressions and experimental code with restricted shape assumptions. Only the numbered lesson files and the declared promotion pairs are course material.
