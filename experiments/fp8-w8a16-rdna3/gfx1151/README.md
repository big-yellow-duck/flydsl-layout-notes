# FP8 weight-only linears on Radeon 8060S

Start with [Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) for a mixed NVFP4 and FP8 integration test. Use [Qwen3.8-27B-W8A16-FP8](https://huggingface.co/hoborific/Qwen3.8-27B-W8A16-FP8) to exercise a native weight-only checkpoint without a recipe change.

* [Stage 3 tuning snapshot](results/README.md) and [per-shape CSV](results/stage3.csv) cover 891 cases. The independent performance reruns are paused.
* [Earlier paired timings](results/interim/README.md) compare the previous selector with adaptive repack.
* [Selector](../adaptive/gfx1151.py) and [kernel](../adaptive/adaptive.py) are the sources for the optional `flydsl-w8a16` wheel. This experiment sits outside the lesson progression.

## Which vLLM branch to test

For a native W8A16 checkpoint, use [`rdna3-flydsl-fp8-upstream`](https://github.com/big-yellow-duck/vllm/tree/4e2aa078927778b2c3c484b2e788beac06ae8e62). The [vLLM draft](https://github.com/vllm-project/vllm/pull/78384) contains its own kernel and selector. It requires FlyDSL 0.4.1 or newer and works independently of the wheel in these notes. Commit `4e2aa0789` changes only the schedule table on top of `9932a171f`. All 196,608 dispatches for M=1 through 8,192 across 24 weight shapes matched these notes. The draft's preliminary end-to-end timings used an earlier table.

For the mixed NVFP4 and FP8 QAD checkpoint, use [`rdna3-flydsl-fp8-w8a16`](https://github.com/big-yellow-duck/vllm/tree/9dd9100699ca61b297be3ea29c4d106e5a855a62). It uses the wheel and includes the [NVFP4 work](https://github.com/vllm-project/vllm/pull/73263). The [six-model driver](#reproduce-the-mixed-model-integration) targets this branch.

### Check the draft on another machine

From the draft checkout with a working ROCm vLLM build and FlyDSL installed, check the detected device and run the focused tests. Only gfx1151 selects this path automatically. On another architecture the tests may exercise the fallback.

```bash
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_properties(0).gcnArchName)'
.venv/bin/python -m pytest -q -ra \
    tests/quantization/test_compressed_tensors.py \
    tests/quantization/test_modelopt.py tests/quantization/test_online.py \
    tests/kernels/quantization/test_scaled_mm_kernel_selection.py \
    -k 'w8a16_fp8 or online_gfx1151 or test_scaled_mm_kernel_selection'
```

To require FlyDSL on the native checkpoint, use the per-quantization override. For the Torch control use the same command with `"torch"` in place of `"flydsl"`.

```bash
.venv/bin/vllm serve hoborific/Qwen3.8-27B-W8A16-FP8 \
    --revision e3e1f20932cc02e7892de7a5181037b15a08df5e \
    --dtype bfloat16 --language-model-only --max-model-len 3072 \
    --max-num-batched-tokens 2048 --max-num-seqs 16 --no-enable-prefix-caching \
    --kernel-config '{"linear_backend_per_quant":{"w8a16_fp8":"flydsl"}}'
```

## What actually reaches the kernel

For TP=1 let `X[M,K]` be BF16 and `W[N,K]` be finite E4M3FN. A call returns BF16 `(X @ W.T) * scale` with FP32 accumulation. A scale is either one FP32 multiplier or one per output channel. Channel scales stored as BF16 widen exactly to FP32. The linear layer can add a bias afterwards. M counts flattened token rows. N counts the fused output channels, including all shards owned by this rank.

The [manifest](models.json) pins the revisions, tensor names and download counts observed on Hugging Face during selection. Popularity is a screening signal. For each projection the [fetcher](fetch.py) checks the safetensors header, reads just the representative weight and scale ranges, and verifies the [SHA-256 digests](hashes.json). There are **27 checkpoint projections and 24 distinct (N, K) pairs**. The two Qwen3.8 checkpoints share two shapes but differ in scale granularity. Qwen3.5 and Granite share the 4096 × 4096 shape.

| ID | Checkpoint | Dense calls per pass | Activation recipe used here |
| --- | --- | ---: | --- |
| qad | [NVIDIA Qwen3.8 27B NVFP4 QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD/blob/main/config.json) | 52 | Opt in to ModelOpt W8A16 for FP8 linears only |
| q38 | [Qwen3.8 27B W8A16 FP8](https://huggingface.co/hoborific/Qwen3.8-27B-W8A16-FP8/blob/main/config.json) | 160 | Native compressed-tensors W8A16 |
| q35 | [Red Hat Qwen3.5 9B](https://huggingface.co/RedHatAI/Qwen3.5-9B-FP8-dynamic/blob/main/config.json) | 80 | Dense dynamic FP8 → BF16 |
| gran | [IBM Granite 4.1 30B](https://huggingface.co/ibm-granite/granite-4.1-30b-fp8/blob/main/config.json) | 256 | Dense dynamic FP8 → BF16 |
| g26 | [Red Hat Gemma 4 26B A4B](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic/blob/main/config.json) | 120 | Dense dynamic FP8 → BF16, routed experts keep their original recipe |
| g31 | [Red Hat Gemma 4 31B](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-dynamic/blob/main/config.json) | 240 | Dense dynamic FP8 → BF16 |

The [model checks](vllm_shapes.py) instantiate the language model on the meta device and compare the actual vLLM shapes and layer counts with the manifest for [q35](results/meta-q35.json), [gran](results/meta-gran.json), [g26](results/meta-g26.json) and [g31](results/meta-g31.json).

With the original checkpoint configurations on this gfx1151 build, only q38 selected W8A16 directly. vLLM assigned all 160 of its eligible projections to FlyDSL. For the other five checkpoints the default FP8 activation recipes stopped during model construction because the registry found no compatible scaled matrix multiplication kernel. Installing the optional package preserves those recipes. The comparisons against Torch use the same explicit BF16 activation policy on both backends. They cannot establish an accuracy or performance change against the checkpoint's original W8A8 path.

The entries below are `N × K` with the call count in parentheses.

| ID | Attention output | Fused QKV | Gate and up | Down |
| --- | --- | --- | --- | --- |
| qad | 5120 × 6144 (26) | 14336 × 5120 (16) | — | — |
| q38 | 5120 × 6144 (16) | 14336 × 5120 (16) | 34816 × 5120 (64) | 5120 × 17408 (64) |
| q35 | 4096 × 4096 (8) | 10240 × 4096 (8) | 24576 × 4096 (32) | 4096 × 12288 (32) |
| gran | 4096 × 4096 (64) | 6144 × 4096 (64) | 65536 × 4096 (64) | 4096 × 32768 (64) |
| g26 local | 2816 × 4096 (25) | 8192 × 2816 (25) | 4224 × 2816 (30) | 2816 × 2112 (30) |
| g26 full | 2816 × 8192 (5) | 10240 × 2816 (5) | — | — |
| g31 local | 5376 × 8192 (50) | 16384 × 5376 (50) | 43008 × 5376 (60) | 5376 × 21504 (60) |
| g31 full | 5376 × 16384 (10) | 20480 × 5376 (10) | — | — |

QAD additionally calls **16384 × 5120 QKVZ ten times**. Of its 94 FP8 tensors, 16 attention layers merge Q, K and V and retain the output linear. Ten linear-attention layers merge QKV with Z and retain their output linear. All 307 NVFP4 tensors retain their recipe, yielding 205 other fused linears. Identical scales within a fused matrix collapse to one multiplier during loading. Distinct shard scales remain expanded by output channel. The other Qwen checkpoints have different exclusion lists, so their W8A16 layers do not include QKVZ.

In Gemma full attention the key also supplies the value. The representative weight follows the vLLM fused order Q, K, K. Routed experts, vision, embeddings, the LM head and block scales along K are outside these measurements. For example, the block-scaled recipes in [Qwen3.8 FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/main/config.json) and [Qwen4 35B A3B FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json) would require scaling inside the reduction.

## Roofline and timing

The primary reference is fixed before tuning. The existing [calibrator](../../nvfp4-moe-roofline/calibrate.py) streams a buffer larger than the caches and times square BF16 matrix products with both weight orientations. The best median rates in the [calibration](results/calibration.json) are **245.00 GB/s and 42.85 TFLOP/s**. Compute one ideal time per shape, in microseconds, with decimal rates.

```text
bytes     = N*K + 2*M*(K+N) + 4*number_of_scales
flops     = 2*M*N*K
ideal_us  = max(bytes/(GB_per_s*1e3), flops/(TFLOP_per_s*1e6))
percent   = 100*ideal_us/measured_us
```

This counts the minimum useful traffic for one read of each operand and one output write. The time includes conversion, repeated accesses, reductions and stores. A fused schedule can beat the measured library reference. Ratios above 100% are left visible.

A [second calibration](results/calibration-stage3.json) after freezing the schedules measured 244.81 GB/s and 41.30 BF16 TFLOP/s. The reports keep the original 245.00 GB/s and 42.85 TFLOP/s reference for both sides of every comparison.

The [read-size check](read_sizes.py) reruns the calibrator's streaming read with one launch per weight matrix, rotating disjoint buffers just as in the projection timings. It reads the same number of bytes using FP32 data and writes a partial sum per block. The [17-sample measurements](results/read_sizes.json.gz) cover 22 distinct byte counts. The best medians were 221.12 GB/s for Gemma 26B’s 5.95 MB down projection and 233.51, 240.98 and 242.11 GB/s for Qwen QAD’s output, QKV and QKVZ volumes. The 268.44 MB Granite gate and up volume reached 245.57 GB/s. These rates help explain why short launches have less room for decoding and synchronization. The main grid keeps the same 245.00 GB/s reference at every size.

The [sensitivity table](results/README.md#sensitivity-to-the-ceiling) also compares the same timings with the hardware estimate. The independent benchmark adds a register-only compute reference. The [register test](wmma_rate.py) repeats BF16 dot products on register-resident operands. It verifies that the compiled instructions include WMMA, checks the result against known integer products and records the [13-sample medians](results/wmma.json). This isolates the compute rate while retaining the measured read bandwidth. The hardware estimate uses 256 GB/s for a 256-bit LPDDR5x-8000 interface and 59.392 TFLOP/s for 40 CUs at 2.9 GHz and 512 BF16 operations per CU cycle. See [AMD's Ryzen AI Max+ 395 specifications](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) and [GPUOpen on RDNA 3 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/).

[bench.py](bench.py) uses the frozen [adaptive repack solution](../adaptive/adaptive-repack/solution.py) as the main before result. This is the standalone N and K dependent policy. The same timed rotation includes two other controls.

* [Lesson 03](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/solution.py) reads row-major codes directly.
* [The previous optional selector](../adaptive/tuned.py) runs as `prepare_shared`. It keeps the 8 × 512 panel and the specialized QKVZ and output schedules. The dedicated columns in the paired CSV generated by [report.py](report.py) use `lesson` and `shared` respectively.

Each graph rotates through at least two distinct copies of the same checkpoint matrix with at least 96 MiB of weight data in total. Each rotation has its own BF16 activation, output and scale storage. The graphs use identical inputs and output addresses. HIP events cover graph execution. Packing, JIT compilation, thermal cooldowns, warmup and correctness checks occur outside the timer. If the GPU reaches 83.5 °C between trials the driver waits for 74.5 °C before continuing. Each pair of rounds reverses the randomized order. Seeds also shuffle the projection and M order.

The [grid](workload.py) covers 20 M values from 1 to 8192. All six eager four-request traces also reached M=33, giving 27 additional matched observations. The first Qwen control encountered several prefills just above M=768. A 256-row tile can issue a whole fourth tile for a single extra token. The extra sweep adds 12 intermediate prefill sizes across all 27 projections. In particular, M=800 uses exactly five 160-row tiles and M=960 fits five 192-row tiles when those schedules win. The Qwen evaluation adds every other M seen in either backend’s five-shot runs. Coverage on the common grid counts each of the 540 projection and row-count pairs once. All extra sizes are reported separately. The final paired comparison checks every output element on the first rotation and up to five rows on every additional rotation, including both ends. It verifies untouched sentinel rows and compares to decoded FP32 matmul followed by FP32 scaling, with tolerance `0.0001 + 0.004 * abs(reference)`. [One-hot probes](check_selector.py) test byte ownership, arbitrary row tails, per-channel and scalar scales and persistent buffer identity.

For the independent paired comparison, [bench.py](bench.py) keeps the same FP32 tolerance for every selector. If a value falls outside it, the benchmark gathers the original activation row and weight bytes, computes the dot product in FP64 and repeats the kernel's accumulation order with [Triton](verify_reductions.py). The report requires every flagged result to match that independent implementation exactly. For the new selector it also requires zero FP32 tolerance misses on the paired benchmark. The separate replay on real model activations reports its own error counts.

The byte checks use power-of-two scales to isolate addressing from rounding. For instance, on a Gemma 26B one-hot probe the dot product for a weight of −12 came back from WMMA as −12.000000953674316. With a channel scale of 0.0002422332763671875 the exact product is halfway between two BF16 values. The extra bit changes the rounded result. A separate Triton WMMA probe reproduced all 2,763 such differences in the 64 × 2816 test. The graph check also exercises dense random inputs with eight replays for each distinct schedule and scale type, resetting the output to NaNs and checking both guard rows each time.

Two exploratory schedules exposed shared-memory errors on Gemma's 2816 × 4096 projection. The measured selector excludes both configurations. Both have regression cases in [check_selector.py](check_selector.py).

* At M=64, A stayed in registers and only two of four waves wrote B to shared memory. Each of 128 dense replays had at least one incorrect element. The emitted code reached the barrier without waiting for the conditional stores to finish. A workgroup release inside the publishing branch now emits `s_waitcnt vmcnt(0) lgkmcnt(0)` after those stores.
* At M=96, B stayed in registers and 512 lanes shared 768 activation vectors. With two shared-memory slots, a full second write by all lanes could overwrite the next slot. Now 384 lanes each store two vectors and wait for completion before reaching the barrier.

For each corrected schedule, 128 dense replays agreed exactly with an independent shared-memory schedule. Another 128 one-hot replays per schedule agreed exactly with the decoded FP8 values. The [selector validation](results/checks.json) records the separate full run across all shapes, including the count of one-hot outputs and graphs checked for each matrix.

### Rechecking an inconsistent measurement

In one development run, a 128 × 256 tile with no K stagger on Qwen3.5’s 4096 × 4096 output projection reached only 73.1% at M=4096 and 70.8% at M=8192. A [matched repeat](results/long_prefill.json) alternated the two development builds over the same six packed weight buffers. It covered three schedules on both Qwen3.5 and Granite at those two row counts. The builds were within 1.1% of one another in all 12 comparisons. The initial slowdown did not repeat and its cause remains unresolved.

| Weight | M | Earlier build, 128 × 256 | Later build, 128 × 256 | Later build, 256 × 128 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 | 4096 | 97.6% | 98.5% | 85.8% |
| Qwen3.5 | 8192 | 98.0% | 98.4% | 87.7% |
| Granite | 4096 | 97.8% | 97.7% | 86.1% |
| Granite | 8192 | 98.3% | 97.3% | 87.6% |

The table shows the two most different schedules. Both use K64. The narrower one staggers K and groups four block rows. The archive also includes a staggered 128 × 256 schedule. These development samples are separate from the final paired comparison.

## Which schedules change

The previous [solution](../adaptive/adaptive-repack/solution.py) chooses a persistent weight order from N and K, then fits a schedule by token count. Here the shape set admits a 64 × 32 physical panel for every matrix without padding. Several shapes also benefit from testing 128 × 32 or 256 × 32. The selector chooses a panel across the entire grid for each (N, K). This lets several different compute tiles read the same parameter as the batch changes. No layer stores more than one layout.

The Stage 3 table uses 64 × 32 panels for 16 shapes, 128 × 32 for five and 256 × 32 for three. The 24 shapes each have 27 token buckets. They share 160 compute schedules. Only the schedule can change as M grows. For example, Granite's 4096 × 32768 down projection keeps a 64 × 32 panel. At M=832 the selected 144 × 256 tile covers the rows in six groups, where the earlier 128 × 256 tile took seven. In the same 27 tuning rounds the median fell from 6.043 ms to 5.757 ms (86.2% to 90.5% of the measured roofline). The independent [paired benchmark](bench.py) uses different seeds.

* In the shared-memory schedules the kernel can fetch the next packed weight vector, or both inputs, while decoding an earlier panel. A schedule can also delay expansion until the second half of the current WMMA steps. These choices trade memory latency for register pressure.
* The packed B loads can use a different cache policy from the BF16 activations. The weight modifier uses bits 0, 1 and 2 for GLC, SLC and DLC respectively. See the [AMDGPU builtin reference](https://clang.llvm.org/docs/AMDGPUBuiltinReference.html) and the load policy table in [AMD's RDNA 3.5 ISA, section 4.1.1](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna35_instruction_set_architecture.pdf#page=46). The default is zero. For example, 4 requests DLC alone and 7 sets all three bits. The measurements compare policies by shape, since different row tiles can reuse different amounts of B. The activation and output access policies stay unchanged.
* Some projections benefit from keeping A in registers and staging only the decoded weights in shared memory. The shortlist uses K32 or K64 steps and gives every lane in the main tile a whole number of 16-byte weight loads. For example, with M=96 and a 48-column tile at K64, six waves share the weights. Each of the 192 lanes reads one vector and all six waves participate in the writes. At K32, three waves suffice.
* For workgroups that straddle physical weight panels, each lane computes the address of its sixteen-byte weight vector. A whole number of waves fills each shared tile. The last workgroup can extend past N. The hardware buffer descriptor bounds weight reads and a column predicate protects the output. This makes widths such as 48, 144 and 320 practical with the same packed parameter.
* A few additional columns can leave most of the GPU idle at the end of a launch. The optional `edge=(first_column, rows, columns)` subdivides just the final region. One kernel handles both tile shapes with the same wave arrangement and a shared-memory allocation sized for the larger tile. It keeps the reduction order unchanged. The selector checks that each region covers whole column tiles and that the smaller row count divides the larger one.
* On long K reductions, `accumulation_k` controls how many terms each split sums with WMMA before adding the partial into a second FP32 accumulator. This reduces rounding drift when large terms cancel. The selector requires partials of at most 1024 terms for Granite's K=32768 at every M and for the other K ≥ 16384 shapes through M=64. At larger M on those other shapes it favors that bound when the best qualifying tile comes within 1.5% of the fastest and keeps the score above 85% if the fastest already met that target. The extra accumulator costs registers, so the tuning runs measure it separately.

Early tests varied the pitches of A and B without charging for an input copy. A separate screen timed a Triton activation reorder in the graph. The delivered schedules all consume the contiguous BF16 input directly. The model pass estimates generated by [report.py](report.py) sum timings according to projection multiplicity. They exclude the rest of the transformer.

### Balancing the last columns

Consider M=96 and N=4096. With a 96 × 64 tile the launch has 64 workgroups. The last four groups have the same reduction length and output area as each of the first 60. With `edge=(3840, 32, 64)`, 60 groups still cover columns 0 through 3839. Each remaining 64-column strip gets three groups of 32 rows each. That gives 72 groups with disjoint outputs. Work on the last four strips is spread across 12 groups, and there is no reduction between them. A second option keeps all 96 rows and reduces the column tile width from 48 to 16 in that region. This changes 80 full groups and six more groups, one only partially used, into 80 full groups and 16 narrower groups.

The [width sweep](widths.py) isolates this effect with prefixes of the same Qwen3.5 gate/up matrix. It fixes M=96 and K=4096, runs two uniform schedules with two weight cache policies, and varies how many output channels are kept. The `edge` column repeats `64c7` with the last one to six 64-column strips subdivided as above. Its samples are diagnostic. These prefixes are excluded from model coverage. For every selected subdivision, [check_selector.py](check_selector.py) compares dense outputs bit for bit with the same schedule applied uniformly across the matrix.

## Use the selector

From the [adaptive directory](../adaptive/), `prepare_tuned` chooses the measured policy on gfx1151 for the manifest dimensions. It retains the earlier fixed-panel policy on other inputs. The wheel exposes `prepare_once` and `matmul_fp8`. The vLLM integration checks the architecture, input and output dtypes, quantization key and `SUPPORTED_SHAPES` before choosing it. The W8A16 registry keeps the existing Torch implementation as fallback.

```python
from flydsl_w8a16 import matmul_fp8, prepare_once

# Run once per matrix, after tensor-parallel sharding and fusion.
w = prepare_once(codes)  # contiguous finite E4M3FN or uint8 [N,K] on the GPU
for x in batches:  # contiguous BF16 [M,K], M may change
    y = matmul_fp8(x, w, scale)  # contiguous FP32 scale on the same device
```

Preparation validates the codes and materializes one contiguous byte per weight for the supported shapes. It needs temporary storage. The steady-state projection binds the packed data without copying it and selects a schedule by M, N and K. It performs no online search. The first use of a new kernel specialization may JIT compile. A vLLM custom op with shape propagation keeps this logic outside the Torch compiler. The vLLM wrapper handles unaligned inputs, multi-axis batches, zero rows and optional bias.

Each tensor passed to the FlyDSL kernel must fit signed 32-bit byte offsets. At 16,384 rows, Granite’s 65,536-channel gate and up output takes exactly 2 GiB. The down projection reaches the same input size at 32,768 rows. For long prefills the vLLM operator splits the rows into launches of at most 8,192 and writes each result into its own slice of one output tensor. The [large prefill checks](vllm_bench.py) exercise both limits with an extra row to test the tail.

## Reproduce in the layout notes

The commands below start at the notes repository root. The selector and read-size check can be verified offline. The other report commands require the corresponding archives from a completed rerun. The paired report writes to `results/paired.md`, keeping the tuning snapshot separate.

```bash
d=experiments/fp8-w8a16-rdna3/gfx1151
a=experiments/fp8-w8a16-rdna3/adaptive
python "$d/profiles.py" --csv /tmp/gfx1151-tuning.csv
cmp "$d/results/stage3.csv" /tmp/gfx1151-tuning.csv
python "$d/read_sizes.py"

# After collecting the corresponding runs
python "$d/report.py"
python "$d/widths.py"
python "$d/traffic.py"
python "$d/integration.py"
```

For a new run, first complete the vLLM section below and set `eval_dir` to its output directory. Use the locked ROCm environment on an otherwise idle gfx1151. The reader stores sample weights under `~/.cache/flydsl-w8a16`. Run the calibration separately to check local conditions. All scripts use the calibration in the results directory so the reference stays fixed across selector revisions.

```bash
export FLYDSL_GPU_ARCH=gfx1151
work=$(mktemp -d)
export FLYDSL_RUNTIME_CACHE_DIR="$work/jit"
pixi run --locked python "$d/fetch.py"
pixi run --locked python experiments/nvfp4-moe-roofline/calibrate.py "$work/local-calibration.json"
pixi run --locked python "$d/wmma_rate.py" "$work/local-wmma.json"
pixi run --locked python "$d/read_sizes.py" --collect --output "$work/local-reads.json.gz"
pixi run --locked python "$d/widths.py" --collect --output "$work/local-widths.json.gz"
pixi run --locked python "$d/check_selector.py" --record "$d/results/checks.json"

for seed in 9271 4057 5613
do
    pixi run --locked python "$d/bench.py" "$work/paired-$seed" \
        --candidate "$a/gfx1151.py" --rounds 11 --seed "$seed" \
        --evals "$eval_dir"/{torch,flydsl}-{qad,q38}-eval.json
done
python "$d/report.py" "$work/paired-9271" "$work/paired-4057" "$work/paired-5613"
pixi run --locked python "$d/traffic.py" --collect
```

Omit `--evals` for the common grid, the 33-row checks and the intermediate prefill buckets.

The optional [counter check](traffic.py) runs outside the timers. Separate rocprofv3 passes count requests from GL1 to GL2 and from GL2 to the external interface. Multiply each request count by the corresponding request size and take the median of three launches using disjoint weights. Read ratios use either one unpadded FP8 matrix (`over_weights`) or the minimum bytes for A, B and scales together (`over_inputs`). The write ratio (`over_output`) uses the logical BF16 output size. Writebacks can fall outside the counted dispatch, particularly for small outputs. The roofline always includes one full output write.

Two more passes record issued wavefronts and instructions, including buffer loads, stores, vector arithmetic and shared-memory accesses. The `SQ_` columns in the counter table are medians of the hardware counts. Wave cycles add across concurrent waves, so they cannot be used as elapsed time. Raw samples include the register, scratch and shared memory allocations.

To retune, [tune.py](tune.py) reruns the [shortlisted schedules](results/candidates.json.gz) on the real tensors. The optional parallel workers populate the compiler cache and exit before the timing pass. One process then checks the sampled rows, randomizes candidate order and times each candidate in a captured graph. Three shuffled passes use different activation seeds, with nine rounds per pass. These seeds are separate from the paired validation seeds. Reusing an output directory resumes only a run with matching sources, device, seeds and plan.

The archive contains 1,300 distinct candidate configurations and 14,978 candidate timings per pass across 1,452 combinations of projection, M and panel. A supplemental search at M=832 for Granite down compared 113 schedules. We added the six strongest new candidates and reran the eight original candidates alongside them on all three seeds. The archive contains that expanded comparison and the original measurements for the other 1,451 combinations.

```bash
pixi run --locked python "$d/tune.py" "$work/choices" --jobs 12
python "$d/profiles.py" "$work/choices/candidates.json.gz" --write
```

The second command replaces only the generated section of [gfx1151.py](../adaptive/gfx1151.py). When adopting new choices also replace the local `results/candidates.json.gz` with the new archive, rerun the correctness and paired measurements, and rebuild the wheel. [profiles.py](profiles.py) ranks each candidate using 80% median and 20% upper-quartile latency. Only candidates shared by all observations in a bucket qualify. The panel comparison weights each of the 20 common row counts equally. Within 0.5% of the best geometric mean it favors a panel that meets the 85% target at more row counts. For each token bucket it keeps schedules within 0.5% of the best score on the selected panel and preserves the 85% threshold when the best score reaches it. Among those schedules it favors the ones that qualify in more buckets for the same weight shape. This allows vLLM to reuse a compiled kernel across token counts. Remaining ties favor reuse across weight shapes at the same token count, then the higher score. No row-count frequency is inferred from a single generation run.

## Reproduce the mixed-model integration

Use commit `9dd910069` on the `rdna3-flydsl-fp8-w8a16` branch, based on `d6a70f3a8`. Keep its ROCm PyTorch and FlyDSL installations. From that vLLM root, with its ROCm Python environment active, install the kernel package from the same notes revision used for the benchmarks.

```bash
d=../flydsl-layout-notes/experiments/fp8-w8a16-rdna3/gfx1151
uv pip install --no-deps --reinstall "$d/../adaptive"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export FLYDSL_GPU_ARCH=gfx1151
export FLYDSL_RUNTIME_CACHE_DIR="$(mktemp -d)"
.venv/bin/python -m pytest -q tests/quantization/test_compressed_tensors.py \
    -k w8a16_fp8_rocm_kernel
.venv/bin/python -m pytest -q \
    tests/quantization/test_online.py::test_online_gfx1151_fp8_weight_only_linear
```

For a short check of the native weight-only model, run this command in the same environment. It verifies that vLLM loads all 160 projections with one byte per weight, then runs four prompts. Use `--model qad` for the mixed model.

```bash
.venv/bin/python "$d/vllm_smoke.py" flydsl /tmp/qwen-w8a16.json --model q38
```

The [driver](vllm_smoke.py) passes `hf_overrides=weight_only` for QAD, leaves q38 unchanged and calls `dense_only` on the dynamic checkpoints. The overrides live in [vllm_shapes.py](vllm_shapes.py) and change only the in-memory configuration. It uses one process for model inspection, no prefix caching, a 2 GiB KV cache budget and at most four simultaneous sequences. These full runs need model snapshots, in addition to the small tensor cache used by the isolated kernels.

```bash
work=$(mktemp -d)
for id in q35 gran g26 g31
do
    .venv/bin/python "$d/vllm_shapes.py" "$id" "$work/meta-$id.json"
done
.venv/bin/python "$d/vllm_bench.py" "$work/layers.json"
```

The compiled runs enable vLLM's compilation and graph path. The eager runs also use forward hooks to verify the observed token counts. Each timed run reads `vllm:cudagraph_step_tokens` before and after generation to verify graph coverage. For a direct comparison without this driver, setting `VLLM_DISABLED_KERNELS=Rdna3FlydslW8A16Fp8LinearKernel` selects the Torch fallback in a fresh process. The fallback multiplies the weight by the scale and rounds it to BF16 during loading. FlyDSL applies the scale to the FP32 accumulation. Small numerical differences can change greedy token choices, particularly when logits are close. Neither a prompt match nor a projection error check measures model quality on a task suite.

Run the two backends in separate processes so each can choose its own kernels during model loading. Keep the GPU idle between benchmarks. The longer run needs enough memory to retain the loaded checkpoint, activations, outputs and a second copy of the W8A16 weights in the control layout. The largest Torch control expands its part of the weights to about 55 GiB. The duration below is per paired comparison, with whole pairs completed before stopping.

```bash
for id in qad q38 q35 gran g26 g31
do
    chat=()
    if [[ $id == g26 || $id == g31 ]]
    then
        chat=(--chat-check)
    fi
    for backend in torch flydsl
    do
        sustain=()
        if [[ $backend == flydsl ]]
        then
            sustain=(--sustain 60)
        fi
        .venv/bin/python "$d/vllm_smoke.py" "$backend" \
            "$work/$backend-$id-eager.json" --model "$id" \
            --throughput 7 "${chat[@]}" "${sustain[@]}" \
            --prefill-sizes 16 32 48 64 96 128 192 256 384 512 768 1024 2048
        .venv/bin/python "$d/vllm_smoke.py" "$backend" \
            "$work/$backend-$id-compiled.json" --model "$id" \
            --compile --throughput 7 "${chat[@]}"
    done
done
for id in qad q38
do
    for backend in torch flydsl
    do
        PYTHONPATH="$PWD:${PYTHONPATH:-}" .venv/bin/python "$d/vllm_eval.py" \
            "$backend" "$work/$backend-$id-eval.json" --model "$id" --questions 64
        .venv/bin/python "$d/vllm_batches.py" \
            "$backend" "$work/$backend-$id-batches.json" --model "$id" --rounds 5
    done
done
.venv/bin/python "$d/integration.py" --layers "$work/layers.json" \
    --runs "$work/"*-eager.json "$work/"*-compiled.json \
    --evals "$work/"*-eval.json --batches "$work/"*-batches.json
eval_dir=$work
```

[Replay](vllm_trace.py) uses the exact inputs from the FlyDSL pass, including the decoded tokens it chose. The two pairs compare the original selector to the tuned one and the BF16 Torch fallback to the tuned one. The full order of operations is preserved inside each projection trace. The GPU memory cost of a third weight layout is avoided. A separate [GSM8K check](vllm_eval.py) uses vLLM's own offline evaluator with five demonstrations. It records the actual M histogram at the linears, and has a 256-token limit per answer.

The [compiled Qwen batch sweep](vllm_batches.py) tests 1 through 128 simultaneous requests with prefix caching disabled. A batch of B requests starts with M = 16 × B at prefill, followed by fifteen decode steps with M = B. It requests graph capture at the exact decode sizes and uses the measured step histograms to check execution. The driver rejects a run if the engine splits a batch. This needs more cache space for the linear-attention states than the four-request test. With the 512-token context setting, the initial 18 GiB cache admitted only 93 simultaneous requests on q38. The sweep uses 26 GiB.
