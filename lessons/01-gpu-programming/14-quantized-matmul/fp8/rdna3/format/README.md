# E4M3FN weights on RDNA 3 and 3.5

Start both exercises with contiguous checkpoint rows `B[N,K]`. Pick the output your consumer needs. Both operations accept `torch.float8_e4m3fn` or the underlying `uint8` bytes and allow a reusable `out=` buffer.

| Exercise | Output | Question |
| --- | --- | --- |
| [01 · Decode through FP16](01-half-bridge/README.md) | BF16 `[N,K]` | Can we preserve every finite code, including negative zero? |
| [02 · Repack panels](02-repack-panels/README.md) | Bytes `[N/4,K/64,4,64]` | Can a half wave put the same codes into the order a tiled reader needs? |

These operations have different outputs. Repacking starts directly from the original bytes. The FP32 multiplier stays separate in both exercises so the [W8A16 projection](../w8a16/README.md) can apply it once at the end of K.

The [repacking study](../../../../../../experiments/fp8-w8a16-rdna3/format/README.md) compares each operation with a baseline producing the same output. It also measures two fused consumers and the cost of preparing their inputs. The [profiler follow-up](../../../../../../experiments/fp8-w8a16-rdna3/format/forward.md) measures repeated forwards on 128 × 64 panels with packing outside capture. The current [dispatcher](../w8a16/03-dispatch/README.md) still takes original rows.

For irregular matrices, the [adaptive packing experiment](../../../../../../experiments/fp8-w8a16-rdna3/adaptive/README.md) separates physical padding from logical tensor dimensions and checks a mix of decode and prefill calls.

[FP8](../../README.md) · [Quantized matmul](../../../README.md)
