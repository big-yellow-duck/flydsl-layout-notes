# MXFP8 block-scale matmul results

## Full matmul pipelines

The three paths take the same contiguous E4M3FN A and B byte tensors, E8M0 scales, and preallocated BF16 C. The fused kernel decodes in its staging loop. The native multi-kernel path records two FlyDSL decodes and the BF16 matmul. The Torch multi-kernel path records TorchInductor decodes and the same BF16 matmul.

Each captured graph includes 32 complete operations between two GPU event record nodes. A batch averages ten individual graph durations. Each round shuffles the paths in seven batches, and each table row takes the median of three round medians from independent input seeds. GPU work recorded inside capture, including initial split-K workspace zeroing, contributes to the time. The inputs are encoded offline. Compilation and correctness run before timing.

Replay validation changes A codes, B codes, A scales, and B scales independently, then restores the original inputs. Every check compares the full matrix and verifies an output sentinel. [PyTorch graph events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)

Radeon 8060S Graphics (`gfx1151`) ran FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. These are warm GPU timings in microseconds, measured on synthetic MXFP8 inputs. [Configurations and all samples](gfx1151-pipelines.json)

| M × N × K | Fused FlyDSL µs | FlyDSL decode then matmul µs | Torch decode then matmul µs |
| --- | ---: | ---: | ---: |
| 17 × 77 × 46 | **2.946** | 8.347 | 8.250 |
| 32 × 1024 × 8192 | **86.125** | 118.782 | 172.505 |
| 31 × 1025 × 8193 | **105.224** | 113.973 | 187.187 |
| 512 × 512 × 512 | 33.317 | **26.829** | 31.345 |
| 16 × 1 × 4096 | **17.014** | 23.904 | 23.578 |
| 16 × 7 × 4097 | **18.121** | 34.585 | 34.531 |
| 128 × 16 × 4096 | **15.947** | 21.023 | 23.750 |

The fused pipeline wins on the trace and both long-K workloads, and on all three small-N shapes. At `512³`, the separate FlyDSL decodes and matmul take about 19% less time. Fusion decodes an operand tile again wherever it feeds another output tile. The separate path writes both BF16 matrices once per operation and reuses them across the multiply.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/tune.py \
  --verify-only > /tmp/mxfp8-pipelines.json
```

Omit `--verify-only` to search both B routes. Use `--shape M N K` to select one workload and `--beam 2` to widen the search. The tuner retimes its selected configuration alongside the two complete decode-then-matmul paths.

A separate warmed `rocprofv3` trace at `512³` recorded one fused launch. Each multi-kernel baseline recorded two decoder launches followed by the same hipBLASLt matmul. Run the profiler separately to collect dispatch and counter data.

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/profile_mxfp8.py \
  --output /tmp/mxfp8-square-profile
```

## Standalone dequantization

The decoder benchmark starts with E4M3FN codes and E8M0 scales and ends at the stored BF16 matrix. The scalar comparison assigns one element per lane and uses the same FP16 expansion and FP32 `ldexp`. For B with a vector width greater than one, a matched variant uses the selected width and loads scales separately for every K row. The full B geometry reuses its scale span across K rows.

On the same gfx1151 device, each graph records 16 decodes. Seven shuffled batches average five individual graph durations each. [Geometry and raw samples](gfx1151-dequant.json)

| Operand shape | Scale axis | Scalar µs | Vector, one row µs | Selected µs |
| --- | ---: | ---: | ---: | ---: |
| 32 × 8192 | 1 | 6.745 | — | 3.493 |
| 31 × 8193 | 1 | 6.472 | — | 3.606 |
| 512 × 512 | 1 | 6.338 | — | 3.301 |
| 512 × 512 | 0 | 4.848 | 3.663 | 3.572 |
| 8192 × 1024 | 0 | 99.393 | 54.301 | 38.026 |
| 8193 × 1025 | 0 | 109.055 | 52.904 | 39.223 |
| 4097 × 7 | 0 | 3.449 | — | 2.928 |

At `8192×1024`, using four columns per lane reduces B decode from 99.393 to 54.301 µs. Reusing the same scale span over eight K rows brings it to 38.026 µs. The two vector geometries are close at `512×512`.

On gfx1151, the selected `8192×1024` B decoder emits nine 32-bit buffer load sites, one for the scale span and one for each of the eight code spans. It emits eight 64-bit store sites and 32 `v_ldexp_f32` sites. The fused `17×77×46` trace has mixed-width buffer loads and BF16 WMMA. Both kernels use zero private scratch. Use `FLYDSL_DUMP_IR=1` to inspect `22_final_isa.s` for these shapes. [GFX11 instruction reference](https://releases.llvm.org/22.1.0/docs/AMDGPU/AMDGPUAsmGFX11.html)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/benchmark.py \
  > /tmp/mxfp8-dequant.json
```

## Retune small-N fusion

The FP16 expansion and FP32 `ldexp` changed the fastest K stage and wave geometry on small-N inputs. The retune tested 148 valid configurations across both B routes. Every selected configuration uses LDS for B. [All candidates and samples](gfx1151-small-n-retune.json)

| M × N × K | Revised kernel with old config µs | Retuned fused µs | Best B-register finalist µs |
| --- | ---: | ---: | ---: |
| 128 × 16 × 4096 | 22.372 | 15.659 | 19.043 |
| 16 × 1 × 4096 | 19.556 | 17.489 | 20.333 |
| 16 × 7 × 4097 | 21.449 | 18.532 | 32.227 |

A separate comparison reran the previous fused source from `4c7ebb1` and the revised source with their installed configs in the same process. Each capture starts with the original four byte tensors and contains 16 complete operations. The revised source had lower medians on all seven shapes and was faster in 20 of 21 seed rounds. The two long-K cases were 12.7% and 14.6% faster by median. [Prior and revised fused samples](gfx1151-fused-ab.json)

## Earlier kernels and measurements

The following runs use earlier MXFP8 implementations. Their timing harness uses GPU events around batches of graph replays. The predecoded BF16 figures describe dense compute in those runs.

## Shape tuning with B registers

Measured on AMD Radeon 8060S Graphics (`gfx1151`) with FlyDSL 0.4.1,
PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. This sweep timed 326 configurations.
MXFP8 uses cooperative A staging in every candidate.
The tuner screens both B routes with the same packed inputs and preallocated output.
It searches tile and wave geometry, 16/32/64-row K stages, split-K, unroll, cache policy,
and eligible wave groups and traversal. NVFP4 also screens both A routes. Each trial
checks the full output, output sentinels, and replay after a packed sign flip.
The finalists include both B routes and the previous default. Their medians combine
three fresh seeds with seven shuffled batches of seven replays, at 16 GEMMs per graph.
A register default has to beat the best LDS finalist in every verification round.

The largest selected gain is **94.7% lower latency** at `16×7×4097`.
B registers were selected for 0 of 7 measured cases. The route
columns show the lowest verified median within each route. A small difference in medians
can leave the installed default unchanged when it fails the round-by-round comparison.
[Full configurations and samples](gfx1151-route-tuning.json)

| M × N × K | Previous µs | Selected µs | Selected B | Best LDS finalist µs | Best register finalist µs |
| --- | ---: | ---: | --- | ---: | ---: |
| 17 × 77 × 46 | 3.245 | 2.928 | LDS | 2.928 | 2.935 |
| 32 × 1024 × 8192 | 76.620 | 76.620 | LDS | 76.620 | 110.532 |
| 31 × 1025 × 8193 | 99.672 | 95.490 | LDS | 95.490 | 128.838 |
| 512 × 512 × 512 | 26.611 | 26.611 | LDS | 26.611 | 44.178 |
| 16 × 1 × 4096 | 156.426 | 17.769 | LDS | 17.769 | 25.311 |
| 16 × 7 × 4097 | 355.749 | 18.766 | LDS | 18.766 | 32.267 |
| 128 × 16 × 4096 | 209.746 | 14.440 | LDS | 14.440 | 17.882 |

## Subnormal lookup decode

An eight-entry table supplies exact FP16 bits for the E4M3 subnormals. The decoder constructs normal values directly, applies E8M0 in FP32, and rounds to BF16. Every code-and-scale pair matched the CPU in each slot. [Comparison and raw samples](lookup-decode.json)

These GPU-event medians compare the installed decoder with the previous decoder and Torch emulation at matched geometry on Radeon 8060S. The two skinny shapes and `512³` improved in all three rounds. The tiny shape stayed near parity.

| M × N × K | Previous fused ms | Lookup ms / TFLOP/s | Torch emulation ms / TFLOP/s | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| 17 × 77 × 46 | 0.003155 | 0.003135 / 0.038 | 0.007548 / 0.016 | 0.6% |
| 32 × 1024 × 8192 | 0.078200 | 0.077319 / 6.944 | 0.128514 / 4.178 | 1.1% |
| 31 × 1025 × 8193 | 0.099993 | 0.098551 / 5.283 | 0.138577 / 3.757 | 1.4% |
| 512 × 512 × 512 | 0.026817 | 0.026497 / 10.131 | 0.023586 / 11.381 | 1.2% |

The illustrated `16×64×32` group tile compiles to 64-, 32-, 16-, and 8-bit buffer load sites, `v_perm_b32` for the subnormal lookup, and BF16 WMMA. It uses 5,376 bytes of LDS and zero private scratch. [Trace ISA summary](trace-isa.json)

## Torch comparison before the lookup

Radeon 8060S `gfx1151` ran the fused kernel with FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0, and HIP 7.16.26385. Of 110 configurations considered, 101 passed geometry validation, the CPU comparison, and changed-input replay. The tuner screens on seed 17 and reranks on seed 37. [Original tuning search](tuning.json)

The installed configurations were retimed against Torch MXFP8 emulation on seeds 5101, 5202, and 5303. Both paths begin with the same E4M3FN byte tensors and E8M0 scales. TorchInductor decodes both operands to BF16, then `torch.matmul` consumes the decoded matrices. The Torch timing includes both conversions and the multiply. Lesson 15 gives a predecoded BF16 reference. All paths use preallocated output. [Matched emulation results and raw samples](torch-emulation.json)

GPU-event timing uses seven shuffled batches, ten replays per batch, and 32 GEMMs per replay. Each row reports the median of the three round medians and effective throughput using `2 * M * N * K`.

| M × N × K | Fused MXFP8 ms / TFLOP/s | Torch MXFP8 emulation ms / TFLOP/s | Lesson 15 BF16 ms / TFLOP/s | Torch / FlyDSL time |
| --- | ---: | ---: | ---: | ---: |
| 17 × 77 × 46 | 0.003131 / 0.038 | 0.007520 / 0.016 | 0.003602 / 0.033 | 2.40× |
| 32 × 1024 × 8192 | 0.078149 / 6.870 | 0.128364 / 4.182 | 0.035323 / 15.199 | 1.64× |
| 31 × 1025 × 8193 | 0.099821 / 5.216 | 0.138383 / 3.762 | 0.034036 / 15.298 | 1.39× |
| 512 × 512 × 512 | 0.026715 / 10.048 | 0.024286 / 11.053 | 0.010619 / 25.278 | 0.91× |

Fused MXFP8 leads on the tiny and two skinny workloads in all three rounds. Torch emulation takes about 9% less time on `512³`. The long odd workload uses a `32×128×32` group tile, four cooperating N waves, and split-K 4. The original tuning search found a 74% reduction from its initial FP8 configuration.

## Profile the square workload

Before the subnormal lookup, `rocprofv3` collected separate trace and counter passes on Radeon 8060S. Each pass measured eight warmed calls per path. The BF16 control uses the same `64×64×32` group tile, four waves per group, and split-K 2. Both kernels have 512 dispatched waves and use 9,216 bytes of LDS. The Torch trace shows two decode kernels followed by the BF16 GEMM. [Profiler summary and graph samples](profile-square.json)

| Per-dispatch median | Fused MXFP8 | Matched BF16 |
| --- | ---: | ---: |
| Vector ALU instructions | 2,906,617 | 148,981 |
| LDS instructions | 311,296 | 311,296 |
| External 128-byte read requests | 4,439.5 | 10,517 |
| VGPRs / scratch bytes | 120 / 0 | 96 / 0 |

The extra vector work points to decoding and scaling inside each output tile. On this geometry, each A tile feeds eight N tiles and each B tile feeds eight M tiles. The fused path repeats the decode for those output tiles, while Torch decodes each operand once per GEMM. Reusing decoded values across more outputs targets that cost.

Two decoder prototypes replaced the scale calculation with `ldexp`; the second also used subtraction to decode E4M3FN subnormals. Both matched the CPU for all 65,536 code-and-scale pairs. In a separate three-seed graph comparison, the square took 0.02678 ms with the lesson decoder, 0.02753 ms with `ldexp`, and 0.02788 ms with both changes. The combined prototype took 0.09655 ms for `31×1025×8193` versus 0.10037 ms for the lesson decoder, about 3.8% less time. It increased the aligned skinny time from 0.07831 to 0.08275 ms. [Matched prototype samples](profile-square.json)
