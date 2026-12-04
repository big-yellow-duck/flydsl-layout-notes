# 01 · Read the MXFP8 format

An MXFP8 block has 32 FP8 elements and one E8M0 scale byte. This series uses E4M3FN, the variant with a sign bit, four exponent bits, and three fraction bits. Multiplying an element by the block scale gives its decoded value. [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

For matmul, a single scale belongs to 32 positions along K in one A row or B column. With `Q = ceil(K / 32)`, the exercises use these contiguous tensors.

| Tensor | Shape | Coordinate for the term `A[m,k] × B[k,n]` |
| --- | --- | --- |
| A codes | `(M,K)` | `(m,k)` |
| A scales | `(M,Q)` | `(m,k // 32)` |
| B codes | `(K,N)` | `(k,n)` |
| B scales | `(Q,N)` | `(k // 32,n)` |

The format groups 32 elements. The lesson accepts a cropped K extent such as 46, with 14 stored values from the second group and one scale for that group. The kernels use the actual tensor extents to guard those final values.

1. [Decode one K vector](01-dequant-1d/README.md) by tracing the exponent, fraction, sign, and scale across K positions 31 and 32.
2. [Vectorize the decoder](02-vector-dequant/README.md) by expanding FP8 bits in registers, applying E8M0 with `ldexp`, and reusing each lane's scales.

[MXFP8 block-scaled matmul](../rdna3/w8a16/README.md) · [Start · Decode one K vector](01-dequant-1d/README.md)
