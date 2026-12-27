# FP8 W8A16 on RDNA 3 and 3.5

The [format exercises](../format/README.md) explain E4M3FN conversion and one-time weight preparation.

The [dispatcher](03-dispatch/solution.py) reads E4M3FN checkpoint weights and BF16 activations in one launch. It uses a wave reduction for small M and BF16 WMMA tiles for larger work. Decoded weights live only in registers or workgroup memory. The kernel stores the BF16 output directly.

| Lesson | Question | Code |
| --- | --- | --- |
| [01 · Register decode](01-register-decode/README.md) | How does a single FP8 code become an exact BF16 WMMA operand? | [Practice](01-register-decode/practice.py) · [Solution](01-register-decode/solution.py) |
| [02 · Packed decode](02-packed-decode/README.md) | How can byte permutations handle subnormals while expanding four weights together? | [Practice](02-packed-decode/practice.py) · [Solution](02-packed-decode/solution.py) |
| [03 · Dispatch](03-dispatch/README.md) | When should a wave split K, and when should waves share decoded B? | [Practice](03-dispatch/practice.py) · [Solution](03-dispatch/solution.py) |

The [primary benchmark](results/README.md) uses three projection shapes and nine row counts. Both retained steps beat the preceding lesson on every case on a Radeon 8060S. Check [the experiments](../../../../../../experiments/fp8-w8a16-rdna3/README.md) for rejected alternatives. These are kernel measurements. They exclude attention, cache operations and serving overhead.

The experimental [Adaptive repack exercise](../../../../../../experiments/fp8-w8a16-rdna3/adaptive/adaptive-repack/README.md) picks one persistent weight layout from N and K for every M. Its paired median latency was lower than lesson 03 in all 54 cases. Only 14 cleared the win rule, so lesson 03 remains the final numbered step.

## Call the final kernel

From the repository root, run the following with the pinned Pixi environment. Each solution and exercise is a standalone Python file.

```bash
pixi run --locked python - <<'PY'
import runpy
import torch

root = "lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16"
lesson = runpy.run_path(f"{root}/03-dispatch/solution.py")
a = torch.ones((4, 1024), dtype=torch.bfloat16, device="cuda")
b = torch.full((256, 1024), 0x3C, dtype=torch.uint8, device="cuda")
s = torch.tensor(0.5, device="cuda")
out = torch.empty((4, 256), device="cuda", dtype=a.dtype)
assert lesson["matmul_fp8"](a, b, s, out=out) is out
assert (out == 768).all().item()
print(lesson["select_schedule"](4, 256, 1024), out[0, 0].item())
PY
```

Each byte `0x3C` means 1.5. Every output is `1024 × 1.5 × 0.5 = 768`. The selector reports `("dot4", 1)`. Four waves each own one channel, giving 128 threads per block and 64 blocks across the 256 channels.

The [launch presets](03-dispatch/solution.py) list every setting by name. To inspect the full preset in the example, print `lesson["_select_tile"](4, 256, 1024)`. The dot kernel has zero LDS stages. WMMA presets use one [LDS mode for both panels](03-dispatch/README.md#choose-one-lds-layout-for-a-and-b).

The launcher infers N, K and scale count from the tensors. It passes the selected settings as named compile-time arguments. The cached call takes only `(a, b, scales, c, stream)`. M can change without recompilation while the device, N, K, scale count and preset stay the same. Warm the intended shapes before graph capture.

## Interface

`matmul_fp8(a, b, scales, *, out=None)` implements a weight-only inference projection on one gfx11 ROCm device. It returns `out` when supplied.

| Argument | Shape | Element type |
| --- | --- | --- |
| `a` | `[M,K]` | BF16 |
| `b` | `[N,K]` in checkpoint order | `torch.float8_e4m3fn` or its raw `torch.uint8` bytes |
| `scales` | scalar, `[1]`, `[N]` or `[N,1]` | FP32 multiplier |
| `out` | `[M,N]` | BF16, disjoint from inputs |

All tensors are contiguous. A and B must be 16-byte aligned. M, N and K are positive. M may end in a partial tile. N and K must be multiples of 16. The current buffer and grid limits require each tensor to be smaller than 2 GiB and M to be at most 1,048,560.

The projection first expands the unscaled E4M3FN code. Every finite E4M3FN value is representable in BF16. It accumulates products into FP32, multiplies the final sum by the scalar or the channel's scale and rounds to BF16. Different K orders can change FP32 rounding. Pre-scaling every weight into BF16 has a further rounding step. The [results](results/README.md) check each convention against its own reference.

Activations stay in BF16 throughout. The launcher has no bias, activation quantizer or backward pass. FNUZ encodings, K-dependent MX scales and packed FP4 weights require other decoders. The target here is an isolated W8A16 linear operation. A full serving integration would also need to select the eligible layers and preserve the requested activation precision.

## Verification

From the repository root run

```bash
track=lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16
pixi run --locked python "$track/03-dispatch/solution.py"
pixi run --locked python "$track/verify.py"
pixi run --locked python "$track/inspect_isa.py" gfx1100
pixi run --locked python "$track/inspect_isa.py" gfx1151
```

[verify.py](verify.py) tests 254 finite codes, both NaNs, per-channel and tensor scales, shape boundaries, invalid inputs and unchanged guard rows. One-hot rows select every K position in each dispatch path and check that changing M within a tile reuses compiled code. [inspect_isa.py](inspect_isa.py) compiles CPU placeholders and checks the target, BF16 instructions, device arguments and workgroup size. The recorded hardware checks use gfx1151. The gfx1100 results are compile-only.

The [benchmark instructions](results/README.md#reproduce-the-measurements) cover both the public checkpoint and offline synthetic fixtures.

[FP8](../../README.md) · [Quantized matmul](../../../README.md)
