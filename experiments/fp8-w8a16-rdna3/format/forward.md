# Fused FP8 forwards with persistent one-byte weights

**For M = 32 and 64, try 128 × 64 panels and the FP16 bridge first.** This reader keeps each E4M3FN byte intact, uses one byte per weight and leaves the FP32 scale unchanged. An alternative packs two codes together to halve the permutation count. Both cleared the paired threshold against [dispatch lesson 03](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/03-dispatch/README.md) in the six-case repeat. The extra bit packing gave no reliable advantage over the simpler panels.

The measurements below cover **only the fused projection**. PyTorch prepares each weight matrix before capture. Each timed call reads a persistent weight buffer, BF16 activations and the original scale for the two main candidates, then writes BF16 output. Neither candidate materializes a BF16 weight matrix. There is no packing, validation scan, scale conversion or allocation in the timed graph.

The [adaptive packing follow-up](../adaptive/README.md) tests how to choose one format for changing M and how to handle irregular N and K.

## What changed

The [first experiment](README.md) changed the address calculation for 4 × 64 panels but kept both correction lookups. Storing the BF16 high bytes and low nibbles ahead of time removed the lookups at a cost of 12 bits per weight. This experiment changes the decoder and layout independently, using the same dot or WMMA launch presets, ownership and reduction order throughout.

The [PyTorch packer and kernel variants](recode.py) use three independent ideas.

1. **Group the loads.** Move the K64 axis inside a group of 128 output channels. The physical shape is `[N/128,K/64,128,64]`. Each 8 KiB panel stays contiguous. The B view reconstructs the original logical tile for both the dot and WMMA kernels. The layout stays fixed across M.
2. **Replace the correction lookups.** For a finite code `x`, construct the FP16 bits `((x & 127) << 7) | ((x & 128) << 8)`. The result is exactly the decoded number divided by 256. Widen to FP32 and multiply by 256 before forming the BF16 pairs. On gfx1151 the compiler emits `v_fma_mix_f32`. This works for signed zero and subnormals, including code `01`. Preparation rejects both NaN codes. The original dispatcher supports them.
3. **Test whether rearranging the bits helps further.** For each group of four codes, pair positions 0 and 2 in the first halfword, 1 and 3 in the second. The first code occupies bits 15 and 13–7 of each halfword. The second uses the spare bits 14, 6 and 5–0 for its sign, lowest magnitude bit and remaining magnitude bits. These masks recover the two pairs in K order.

```python
left = word & 0xBF80BF80
right = ((word & 0x003F003F) << 8) | ((word & 0x40404040) << 1)
```

Both pairs go through the same widening and bias correction. Two final `v_perm_b32` instructions assemble four BF16 values. With ordinary FP8 bytes the bridge needs two additional permutations to construct the input halves.

## What the hardware counted

QKV on Radeon 8060S, gfx1151, M = 64, N = 14,336, K = 5,120. [rocprofv3](profile_decode.py) collected three passes over separate ROCTx regions after warmup. Each variant ran three times per pass. The [counter samples](counters.json) contain dynamic counts. The [assembly counts](isa_recode.json) count static instructions in the whole compiled kernel, including the pipeline prologue and drain.

| Weight order and decoder | VALU instructions per wave | External read requests, MiB | Scratch bytes | Static `v_perm_b32` |
| --- | ---: | ---: | ---: | ---: |
| Original, correction LUT | 29,643 | 72.37 | 0 | 256 |
| 128 × 64, correction LUT | 29,402 | 72.45 | 0 | 256 |
| 128 × 64, FP16 bridge | 20,444 | 72.34 | 0 | 256 |
| 128 × 64, bit pairs and FP16 bridge | 20,443 | 72.37 | 0 | 128 |
| Earlier 12-bit planes | 8,838 | 118.11 | 44 | — |

The two 8-bit bridge kernels execute about 31% fewer vector instructions than the original while issuing nearly the same volume of reads. Their static WMMA and 128-bit buffer load counts are identical at 128 and 32. The pair version halves the permutation count, yet the two versions differ by just **one dynamic VALU instruction per wave**. Rearranging bits trades permutations for other instructions. Counting permutations alone overstates the benefit.

The read estimate sums `GL2C_EA_RDREQ_{32,64,96,128}B_sum` times request size per dispatch, then takes the median. It includes all operands. VALU counts use the median `SQ_INSTS_VALU_sum` divided by the wave count. Hardware counters describe the work issued. [Timings](runtime.py) come from separate runs without instrumentation.

## Which change pays off?

The [main experiment](runtime.json) used 27 shapes, three rotating checkpoint layers, three activation and order seeds and eleven interleaved rounds per seed. The [medium repeat](medium.json) used new seeds and four graph replays per timing sample instead of two. Both captured the original kernel alongside the candidates. The table gives the repeat's median µs per projection and paired speedups over original rows with LUT decoding.

| Projection | M | Original | Panels + LUT | Panels + bridge | Panels + bit pairs | Bridge speedup | Pair speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Output | 32 | 192.0 | 180.3 | 172.7 | 173.0 | 1.111× | 1.107× |
| Output | 64 | 293.8 | 277.9 | 268.0 | 268.0 | 1.098× | 1.096× |
| QKV | 32 | 388.8 | 360.8 | 363.0 | 358.8 | 1.061× | 1.067× |
| QKV | 64 | 443.4 | 442.8 | 406.0 | 411.8 | 1.091× | 1.076× |
| QKVZ | 32 | 454.8 | 430.4 | 428.1 | 426.6 | 1.066× | 1.066× |
| QKVZ | 64 | 547.1 | 538.0 | 490.8 | 501.9 | 1.117× | 1.092× |

At M = 32 the layout explains most of the gain on QKV and QKVZ. At M = 64 on those two projections, keeping the same panels and switching from the LUT to the plain bridge gives another **1.088× and 1.104×** respectively. Neither result establishes a win for the extra pair encoding over the plain bridge.

The following [separate full sweep](bridge.json) tests the simpler panels against the original kernel with a third set of seeds. Each cell is a paired median speedup. Bold cells passed the [paired test](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/benchmark.py). Every seed median must exceed 1.05× and the adjusted lower bound must exceed 1.02×. The comparison counts are 243 for the main run, 30 for the medium repeat and 27 for this sweep.

| M | Output | QKV | QKVZ |
| ---: | ---: | ---: | ---: |
| 1 | 0.939× | 0.873× | 0.872× |
| 8 | **1.072×** | 0.902× | 0.916× |
| 16 | 1.026× | 0.931× | 0.926× |
| 32 | 1.052× | **1.066×** | 1.051× |
| 64 | **1.123×** | **1.098×** | **1.113×** |
| 128 | 1.024× | 1.015× | 1.058× |
| 256 | 0.942× | 1.021× | 1.022× |
| 512 | 0.964× | 1.011× | 1.021× |
| 1024 | 0.990× | 1.009× | 0.999× |

The simpler panels cleared the threshold on 5 of 27 cases. The bit-pair panels cleared it on 6 of 27 in the main experiment, including all three projections at M = 32 and 64. On QKV at M = 1 the simpler panel path reads about the same 70 MiB as the original and executes fewer vector instructions, yet runs slower. At M = 1024 it saves roughly 23% of vector instructions with little change in elapsed time. Neither format is a general replacement for the current dispatcher. A server that handles decode and prefill with the same weights would have to choose one layout, keep two copies, or change how the decode path reads panels.

## Reproduce

Use the pinned Pixi environment and [checkpoint cache](../../../lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/fixtures.py). The first two commands work without checkpoint files. Each measurement command writes its own JSON file here.

```bash
cd experiments/fp8-w8a16-rdna3/format
pixi run python check_recode.py
pixi run python isa_recode.py
pixi run python profile_decode.py
pixi run python runtime.py
pixi run python runtime.py --repeat-medium
pixi run python runtime.py --bridge
```

[Correctness checks](check_recode.py) exhaust finite code pairs including signed zero, check NaN rejection and compare per-channel GPU outputs at irregular M. The benchmark checks each graph against the original dispatcher with exact equality on every generated activation batch and checks output guards. The [ISA audit](isa_recode.py) compiles the same specializations for gfx1151. The profiler and the graph runs use separate processes. All measurements here used FlyDSL 0.4.1, PyTorch 2.13.0+rocm10.1.0 and HIP 7.16.26385.

To use a prepared reader in an experiment, keep its temporary source directory alive while compiling new shapes. The temporary copy changes the B view and decoder in the lesson source. Use the same variant for preparation and launch.

```python
from tempfile import TemporaryDirectory
from recode import build, prepare

variant = "bridge_128_64"
with TemporaryDirectory() as root:
    project = build(variant, root)
    weights, scale = prepare(variant, b, s)
    for x in batches:
        y = project(x, weights, scale)
```

Use contiguous finite weights in complete 128 × 64 panels and the same alignment and dtype requirements as the dispatcher. The packed tensor is exposed as a two-dimensional byte buffer. Its shape alone cannot distinguish it from ordinary rows. `bridge_128_64` needs only a PyTorch transpose and contiguous copy after the finite check. `exact_128_64` adds the bit pairing step. Scales can still change between calls.

The early [decoder screen](decode_screen.json) and [panel sweep](panel_screen.json) retain the six-round QKV samples that led to these candidates. The `finite` control drops only the NaN repair. `half`, `rotated` and `paired` move the factor of 256 to the scale. That move changes the range of intermediate sums and can underflow for extreme activations. The two main candidates restore the factor before the dot or WMMA computation.

[Previous layouts](README.md) · [FP8 experiments](../README.md)
