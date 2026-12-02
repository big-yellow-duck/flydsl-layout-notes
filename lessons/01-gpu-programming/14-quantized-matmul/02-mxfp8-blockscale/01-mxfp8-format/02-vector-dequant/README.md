# 02 · Vectorize MXFP8 dequantization

The scalar decoder reads each code and applies its scale. Give a lane a contiguous span of the row-major tensor, load that span with a vector copy, and reuse the scales within the lane. The output keeps the input's axis order.

## Give each lane its values and scales

The first views retain the input shape and strides. `flat_divide` partitions each row into column tiles. The thread/value layout assigns consecutive spans within the selected tile, and `partition_S` and `partition_D` select one lane's source and destination.

![A lanes share one scale across K and B lanes reuse a span of scales over K rows](../../../../../../assets/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/02-vector-dequant/scale-ownership.svg)

For A, a lane owns eight adjacent K positions. Its first K coordinate is a multiple of eight, so the span stays in one 32-value group. In the worked input `A[16,44]` belongs to the span starting at K=40. Its scale is `A_scales[16,1] = 119`. Only six bytes remain in that row, so 4- and 2-byte loads cover the suffix.

For B, a lane owns adjacent N columns, each with its own scale. Load the scale span once and reuse it across neighboring K rows. On long B matrices with at least 32 columns the selected geometry uses four columns and eight K rows per lane. The diagram follows rows 40–47 and columns 72–75, all in scale row 1. The small checker uses two K rows per lane. Its final span starts at column 76, so the last column uses a single-byte copy. `B[44,76]` uses `B_scales[1,76] = 120`.

## Widen the code, then apply the scale

Move the E4M3 sign to FP16 bit 15 and shift the seven magnitude bits left by seven. This places the four exponent bits and three fraction bits in the corresponding FP16 fields. FP16 has exponent bias 15 and E4M3 has bias 7. The shifted pattern represents the original value times `2⁻⁸`, including when the FP16 pattern is subnormal. The FP32 conversion keeps those values exact.

```python
half_bits = sign | (magnitude << 7)
value = half_bits.to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32)
power = scale_byte - (127 - 8)
```

FP32 `ldexp(value, power)` restores the factor of `2⁸` and applies E8M0 at the same time. Select NaN explicitly for E4M3FN code `0x7f` or `0xff`, or for an E8M0 byte of 255. Then round to BF16 and store the lane's span. For `A[16,44]`, code `0x7e` widens to FP16 `1.75`, and scale byte 119 makes `power = 0`. The B example yields `0.4375`.

## Practice

Fill the three expressions in [practice.py](practice.py).

1. `half_bits` places the sign, exponent, and fraction in their FP16 bit fields.
2. `power` combines the E8M0 bias and the shift in exponent bias from E4M3FN to FP16.
3. `scale_slot` selects the shared scale for an A span or the corresponding column's scale for a B span.

The checker compares both matrices with an independent CPU reference, tests unaligned bases and output guards, and checks every E4M3FN and E8M0 pair on both scale axes. It compares signed zeros, subnormals, and infinities bit for bit. [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/02-vector-dequant/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/02-mxfp8-blockscale/01-mxfp8-format/02-vector-dequant/solution.py
```

## Compare decoder costs

The standalone benchmark measures the scalar and selected geometries from identical byte and scale tensors, including the BF16 stores. On Radeon 8060S, the `8192×1024` B decode takes 99.4 µs with one value per lane, 54.3 µs with four columns from one row, and 38.0 µs with scales reused across eight K rows. At `512×512`, the two vector geometries differ by about 0.1 µs. [Decoder timings and command](../../results/README.md#standalone-dequantization)

## Revision question

Why can a lane reuse the scale span for eight rows starting at K=40?

<details><summary>Answer</summary>

K positions 40–47 all divide by 32 to give scale row 1. The lane's N columns stay fixed as it advances through those K positions.

</details>

[Previous · Decode one MXFP8 vector](../01-dequant-1d/README.md) · [MXFP8 format](../README.md) · [Next · Decode, then multiply](../../02-dequant-matmul/README.md)
