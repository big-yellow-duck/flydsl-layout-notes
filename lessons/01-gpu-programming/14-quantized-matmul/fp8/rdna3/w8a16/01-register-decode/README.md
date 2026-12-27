# 01 · Feed FP8 weights to a BF16 wave

How can one GPU launch read a row of single-byte weights and multiply it by BF16 activations? Start from [WMMA ownership](../../../../../13-matmul/05-matrix-instructions/README.md). A wave holds the current decoded values in registers. Only its BF16 output crosses the global store boundary.

## Follow output (0, 1)

Use the fixture in [solution.py](solution.py). A is a contiguous BF16 matrix of shape `(17, 64)` with strides `(64, 1)` in elements. B is the checkpoint matrix of shape `(64, 64)` with strides `(64, 1)` in bytes. Its first dimension is the output channel. Reading B row 1 implements column 1 of the mathematical transpose. A scalar FP32 multiplier of 0.5 is shared by all channels. C has shape `(17, 64)` and strides `(64, 1)` in BF16 elements.

![Register trace showing source offsets, FP8 codes, decoded values and C at row zero column one](../../../../../../../assets/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/01-register-decode/registers.svg)

Read the offset labels under the cells. K position 0 in B row 1 is at byte 64. The two active products use bytes 64 and 65. K positions 2 through 63 have zero activation in row 0.

The grid has four column tiles and two row tiles. Each block consists of one 32-lane wave. In block `(0, 0)`, lanes 0 and 16 bring A row 0. Lanes 1 and 17 bring B row 1. [RDNA 3 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) needs these replicated inputs. Each lane owns eight distinct output positions. Lane 1 writes the even rows of column 1, including row 0.

```python
a_rows = fx.flat_divide(a_buffer, (1, 8))
b_rows = fx.flat_divide(b_buffer, (1, 16))
```

Each 128-bit buffer copy carries eight activations or sixteen weights. Two A copies and one B copy cover one K16 step. The buffer descriptors end at the actual allocation extent. On the second row tile only row 16 is live. Entire missing rows read as zero and their stores are discarded. N and K must be multiples of 16 so no partial column vector can cross into another row.

## Widen one code

E4M3FN stores sign, four exponent bits and three fraction bits. In an FP16 word the sign belongs in bit 15 and the fraction in bits 9 through 7. For `0x3C` the sign is zero and the shifted magnitude is `0x1E00`. Interpreting this bit pattern as FP16 gives 1.5 divided by 256. The biases differ by eight, so multiplying by 256 in FP32 recovers 1.5. The same shift preserves exponent-zero values. Code `0x01` becomes half bits `0x0080`, then recovers 2⁻⁹. Magnitude 127 is reserved for NaN.

```python
half_bits = (magnitude << 7) | ((x & 128) << 8)
half = half_bits.to(fx.Uint16).bitcast(fx.Float16)
value = half.to(fx.Float32) * 256.0
```

WMMA consumes BF16 and accumulates in FP32 over four K16 steps. The dot product is `2 × 1.5 + (−1) × (−2) = 5`. Multiplying the finished sum by the checkpoint scale gives **C[0, 1] = 2.5**. The factor 256 repairs a representation change. The independent factor 0.5 rescales this projection.

On the Radeon 8060S, one QKV projection with M = 1, N = 14,336 and K = 5,120 took 1,165 µs with this kernel. The next lesson reduces the number of scalar conversions and supplies more independent work to the compiler. See the [complete measurements](../results/timings.md).

## Practice

Run from the repository root. Complete [practice.py](practice.py) before comparing with the [solution](solution.py).

1. Form `half_bits` from the supplied unsigned code `x` and `magnitude`. Check that `0xC0` produces `0xA000`.
2. Compute `value` from the FP16 bitcast `half`. Restore the bias in FP32. The scaffold handles NaNs, WMMA, scale selection and output stores.

```bash
lesson=lessons/01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16/01-register-decode
pixi run python "$lesson/practice.py"
pixi run python "$lesson/solution.py"
```

The checker compares all 1,088 outputs with a Torch reference, tests guard rows, and uses an identity matrix to isolate every finite encoding with channel scales. This is the starting point for the [measured progression](../results/README.md).

**Revision.** Can we move a scale that changes every 32 K positions to the final store?

<details><summary>Answer</summary>

Only if the scales agree. Otherwise each partial sum must carry the scale of its own group before the groups are added. See [MXFP8 block scaling](../../../../mxfp8/README.md).

</details>

[Previous · FP8 format](../../format/README.md) · [Next · Packed decode](../02-packed-decode/README.md) · [FP8 W8A16](../README.md)
