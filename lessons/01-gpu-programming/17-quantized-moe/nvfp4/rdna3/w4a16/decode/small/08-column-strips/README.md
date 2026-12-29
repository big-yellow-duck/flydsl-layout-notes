# 08 · Interleave strips of output columns

Skip sorting and give each wave one route. The route index selects the activation and output row directly. With up to three tokens, visit every panel of one route before the next. For larger batches, interleave short strips across routes so nearby blocks can reuse weights.

Start from [Decode · Small · 06 · live palettes](../06-live-palettes/README.md). The [input contract](../../../README.md#one-launcher-throughout) and the [NVFP4 format guide](../../../../../../../14-quantized-matmul/nvfp4/format/README.md) give the packing and rounding rules.

## Read the launcher

Prepare the palette once after loading the weights, before graph capture. In [practice.py](practice.py), PyTorch combines each expert’s FP32 tensor scale with all 256 E4M3FN scale codes and the eight FP4 magnitudes. It rounds to BF16 and packs each row as eight low bytes followed by eight high bytes for `_decode_word`. The packed weights and block scale tensors stay unchanged.

```python
palette = prepare_palette(w13_tensor_scale, w2_tensor_scale)

# Repeat for each batch with the same weights.
out = moe_nvfp4(x, w13, w2, w13_block_scale, w2_block_scale,
                palette, topk_weights, topk_ids)
```

Keep the 16-byte aligned INT32 table `[2 * E, 256, 4]` alive for the layer. The first E tables serve gate/up and the rest serve down. They take 2 MiB for 256 experts. Routing changes only select different rows. If tensor scales or expert order change, rebuild the palette and copy it into the existing buffer before replaying a captured graph.

### Follow one route through three launches

`R = tokens × TOP_K` counts token-slot pairs. `E` counts experts, `H` is the hidden width and `I` is the intermediate width. For a route `r`, `token = r // TOP_K` and `slot = r % TOP_K` identify the selected expert in `topk_ids[token, slot]`. The two projection kernels share the column mapping, palette lookup and BF16 dot products. Each kernel owns its K loop and final store.

1. `_gate_up_impl` reads each K16 activation group once from the token row. It uses that group twice, with rows `safe_column` and `safe_column + I` of the selected expert’s `w13`. After the lane reductions, it rounds gate and up to BF16 and writes `SiLU(gate) × up` to `output[token, slot, output_column]`.
2. `_down_impl` reads the activated route row `workspace13[r]`, projects it through `w2` and multiplies by the route coefficient before storing to `workspace2[r]`.
3. `_moe_nvfp4` sums the valid route contributions into one output row per token.

The gate/up launch allows up to 32 lanes per dot product and down allows up to 8. Both use `_projection_shape` to choose a lane count that divides the available K windows.

### Reuse scratch memory

Call `workspace_shapes(LayerShape(T, H, E, I, TOP_K))` to size two contiguous BF16 buffers and the output. The launcher allocates either missing workspace. This lesson follows vLLM’s modular MoE storage convention.

| Argument | Contents | Last use |
| --- | --- | --- |
| `workspace13` | BF16 activations viewed as `[T, TOP_K, I]` by gate/up and `[routes, I]` by down | Down projection |
| `workspace2` | Weighted BF16 contributions `[routes, H]` | Reduction |
| `out` | BF16 result `[T, H]` | Returned to the caller |

Gate/up sees `activated = workspace13.view(T, TOP_K, I)`. Its strides are `(TOP_K * I, I, 1)` in BF16 elements. With two tokens and two slots, `activated[1, 0, 3]` and `workspace13[2, 3]` address the same element. Down reads that storage directly, without a copy.

Reduction only reads `workspace2` and route IDs, so `out` can reuse the beginning of `workspace13`. Keep the other writable regions separate from each other and from the inputs. The example in `solve()` reserves enough space for the larger of the two views.

## Read the checkpoint inputs

`w13` stacks the gate matrix (W1) and up matrix (W3) along the output rows. `w2` projects the activated intermediate rows back to the hidden width.

| Projection | Packed FP4 weights | E4M3FN block scales | FP32 tensor scales |
| --- | --- | --- | --- |
| Gate and up | `w13` | `w13_block_scale` | `w13_tensor_scale` |
| Down | `w2` | `w2_block_scale` | `w2_tensor_scale` |

For expert `e`, output row `n` and input channel `k`, the palette combines the two weight scales before applying the FP4 magnitude.

```python
scale = decode_e4m3(w13_block_scale[e, n, k // 16]) * w13_tensor_scale[e]
weight = bf16(decode_fp4(code) * scale)
```

Each expert shares one multiplier across all gate and up blocks and has a separate multiplier for down. The router supplies `topk_weights` independently.

### Bind the gate/up activation and palette buffers

The host passes `T=shape.tokens` to `_launch_gate_up_impl` as an `fx.Constexpr`. The launcher derives `R = T * TOP_K` for the grid. The activation tensor still has only `T` rows because all slots for a token share its input.

```python
a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
a_global_view = fx.make_view(fx.get_iter(a_buffer), fx.make_layout((T, H), (H, 1)))
palette_global_view = fx.rocdl.make_buffer_tensor(palette, max_size=False)
```

The buffer descriptors use the tensor sizes for bounds checking. In `_load_buffer_activation`, each K16 group occupies 32 bytes. Divide the source and register fragment into two views of eight BF16 values, then issue one `BufferCopy128b` per view. A palette row holds four INT32 words and needs a single `BufferCopy128b`. Packed weight and scale reads keep their width-specific `UniversalCopy` atoms.

### Choose load widths at compile time

The reduction width is `H` for gate/up and `I` for down. Each K16 group holds 16 BF16 activations, eight packed weight bytes and one scale byte. `_groups_per_window` picks the largest of 4, 2 and 1 that divides the number of complete groups. The lane count then divides the number of windows. Each lane reads whole windows, including on the last iteration.

| Reduction width | Groups per window | Packed weight copies | Scale copy | Required base alignment, weights / scales |
| --- | ---: | --- | --- | --- |
| Multiple of 64 | 4 | 2 × 128 bits | 32 bits | 16 / 4 bytes |
| Multiple of 32 only | 2 | 1 × 128 bits | 16 bits | 16 / 2 bytes |
| Other multiple of 16 | 1 | 1 × 64 bits | 8 bits | 8 / 1 bytes |

Both projections read each activation group with two 128-bit copies. The launcher requires 16-byte alignment for `x`, `workspace13` and the palette. It checks the packed weights and block scales against the table because callers supply those tensors directly. A contiguous slice can have a misaligned starting address. Such a slice raises `ValueError` before launch. The output-column predicate still protects partial panels.

For example, width 96 gives six K16 groups, so a lane window holds two groups. Its scale copy reads two adjacent bytes and its weight copy reads 16 bytes. All three windows fit the row exactly.

## Trace the memory views

`trace_inputs()` sets `T = 2`, `H = I = 256`, `E = 3` and two slots. In contiguous `x[2,256]` the only nonzero inputs are `x[0,163] = 2` and `x[1,163] = 4`. IDs are `[[2,0],[0,1]]` and the coefficients are `[[0.75,0.25],[0.5,0.5]]`.

| View | Shape | Element strides |
| --- | --- | --- |
| `w13`, `w2` in packed bytes | `[3,512,128]`, `[3,256,128]` | `[65536,128,1]`, `[32768,128,1]` |
| `w13_block_scale`, `w2_block_scale` in scale bytes | `[3,512,16]`, `[3,256,16]` | `[8192,16,1]`, `[4096,16,1]` |

For token 0, follow slot 0 into expert 2. Gate channel 3 uses `w13[2,3,81] = 0x20`, up uses `w13[2,259,81] = 0x60`. K index 163 selects the high nibble in both bytes. Scale group 10 contains `0x38` (1.0). Both tensor scales are 0.5. The two weights are 0.5 and 2.

### Follow gate/up ownership from expert to register

Start with the six incoming global views in `_gate_up_impl`. The logical weight matrix has shape `(E, 2 * I, H)` in FP4 elements. Its byte view `w_gate_up_global_view` has shape `(E, 2 * I, H // 2)`. Hidden index `h` selects byte `h // 2` and nibble `h % 2`. The matching scale view uses `h // 16`.

`_column_coordinates` computes ownership from the block and lane IDs before any expert slices. The route identifies `(token, slot)`, and `expert_ids_global_view[token, slot]` selects the expert. `_expert_rows` selects the expert with a 64-bit index. The resulting `w_gate_up_global_expert_view` has shape `(2 * I, H // 2)`. Divide its first axis into two projections and select one half at a time. The scale views follow the same split with `H // 16` bytes per row.

```python
w_gate_up_global_expert_tiles = fx.flat_divide(w_gate_up_global_expert_view, (I, H // 2))
w_gate_global_expert_view = fx.slice(w_gate_up_global_expert_tiles, (None, None, 0, 0))
w_up_global_expert_view = fx.slice(w_gate_up_global_expert_tiles, (None, None, 1, 0))
```

Both views now use local row 3. In the trace, block 0 owns token 0 and columns 0–7. Its four lanes per column each cover 64 input elements. Follow **lane 14**. It owns row `14 // 4 = 3` and window `14 % 4 = 2`.

| Scope | Activation | Gate and up, each | Block scales, each |
| --- | --- | --- | --- |
| Block | `(1, 256)` BF16 | `(8, 128)` bytes | `(8, 16)` bytes |
| Lane 14 | H positions 128–191 | Row 3, bytes 64–95 | Row 3, bytes 8–11 |
| Step 2 | H positions 160–175 | Bytes 80–87 | Byte 10 |

`fx.flat_divide` and `fx.slice` describe these regions without copying data. `_load_lane_bytes` copies the packed lane views and scales into registers before the step loop. The kernel divides `w_gate_register_fragment` into four eight-byte groups. Step 2 selects `w_gate_register_group_view`, where byte 1 is checkpoint byte 81. Its high nibble corresponds to H position 163.

`_dequantize_group` uses scale byte `0x38` to select row 56 of `palette_global_expert_view`, then decodes two packed words in registers. `_dot_group` accumulates eight BF16 pair products. The up projection reuses the same `a_register_fragment`. See [two lookups per expert](../../../../../../../14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/README.md) for the byte permutations.

For `H = 2048`, all 32 lanes cooperate on one column. The block views become `(1, 2048)` for activations, `(1, 1024)` for each packed projection and `(1, 128)` for each scale row. The lane and group widths stay the same.

## Map a block to a panel

A panel is the set of columns produced by one wave. Gate/up reduces over `H` and passes `I` as the output width to `_column_coordinates`. Down reduces over `I` and passes `H`. For either projection, `k_lane` identifies the lane’s share of the dot product.

```python
columns_per_wave = WAVE // lanes_per_column
k_lane = lane % lanes_per_column
num_panels = (output_width + columns_per_wave - 1) // columns_per_wave
tokens = routes // top_k
max_strip_width = 64
if tokens <= 3:
    strip_width = num_panels
else:
    strip_width = min(max_strip_width, num_panels & -num_panels)

band = fx.block_idx.x // strip_width
route = band % routes
panel = _panel(fx.block_idx.x, band, strip_width, routes)
output_column = panel * columns_per_wave + lane // lanes_per_column
```

When a final panel extends beyond the output width, `safe_column` clamps weight reads to the last valid row. The store tests the original `output_column` so extra lanes skip the write.

In the two-token trace there are 32 panels per route. The entire width fits into one strip. Block 0 serves route 0. Lane 12 has `12 // 4 = 3` and takes part in gate channel 3. Down block 0, lanes 20–23 produce channel 5.

![Four tokens give 32 routes per strip and map block 2115 to route 1 and column 67](../../../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/strips.svg)

## Try a second strip

For four Qwen4 tokens, `R = 32`. Gate/up has 512 one-column panels. A strip spans 64 panels, so 2,048 blocks cover one strip across all routes. Block 2,115 has `band = 33` and `route = 1`. Its strip number is 1 and its local offset is 3, so it produces column 67. Down produces four columns per wave. It still has 512 panels per route.

The inverse mapping `block = (panel // strip_width × R + route) × strip_width + panel % strip_width` proves that each pair appears once. The dot products, bank indices and output order stay unchanged.

## Check the launch and result

The trace uses six precomputed tables, 128 waves per projection and four reducer groups. The extra `[4,512]` test uses eight routes, 128 panels per route and two strips. The Qwen4 example launches `32 × 512` groups for each projection.

Gate and up give 1 and 4. Rounding SiLU(1) to BF16 gives 0.73046875, so the activation at channel 3 is **2.921875**. The high nibble of `w2[2,5,1] = 0xC0` gives weight −1 after scaling. Applying the slot coefficient 0.75 and rounding yields −2.1875. Expert 0 contributes +0.73046875 from slot 1. The final BF16 sum is **`out[0,5] = -1.453125`**. The second token gives `out[1,5] = 14.0625`.

## Measure the change

With the PyTorch palette prepared before capture, median forward latency fell by 1.54–3.24% against the earlier column-strips implementation and 3.96–11.77% against lesson 06. All ten small-decode cases improved in 40 interleaved rounds each. The [recorded samples](../../../../../../../../../experiments/nvfp4-moe-rdna3/persistent-palette/torch.json) label the earlier column-strips kernel `baseline` and this one `decode/small/08`.

### Earlier measurements with runtime palette generation

On `answer-majority-2-8-p95` (4 tokens), the median went from **218.9 to 206.7 µs** against the original route-major order, a 1.059× speedup. The gain across the 7 declared inputs ranged from 1.014× to 1.219×. The closest paired result was 28/28 wins.

The four-token decode sample `d4` showed a gate/up fetch counter of 34.0 MiB against 36.1 MiB, while instruction count rose from 11.12 to 11.53 million. The interleave also beat sorted four-row dots on all seven cases. The three-token check favored the previous order.

These are complete GPU graph replays on Radeon 8060S (`gfx1151`) with FlyDSL 0.4.1. The [case table and profiler notes](../../../results/README.md) use recorded Qwen4-35B-A3B routes and coefficients with seeded NVFP4 weights and BF16 hidden states. [Raw run](../../../../../../../../../experiments/nvfp4-moe-rdna3/results/s8.json) · [Reproduce](../../../../../../../../../experiments/nvfp4-moe-rdna3/README.md)

## Practice

1. **TODO 1**  Fill in `panel_number`. Recover the strip number from `band` and `routes`. Scale it by `strip_width` and add the offset of `block` within a strip.

The [starter](practice.py) supplies the remaining kernel, launcher and checks. It reports `Practice not finished` until the TODO is filled. Compare with the [solution](solution.py). Run either from the repository root.

```bash
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/practice.py
pixi run --frozen python lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/decode/small/08-column-strips/solution.py
```

Expect `Exercise passed: out[0, 5] = -1.453125`. The checker compares every output element with a separate PyTorch decode and matmul. A separate fixture has 73 tokens, repeated expert choices and IDs outside the valid range.

<details>
<summary>Why use the lowest set bit of the panel count?</summary>

It is a power of two that divides the panel count. Capping it at 64 preserves divisibility. For 96 panels this gives three strips of 32 without any remainder.

</details>

[NVFP4 W4A16 matmul](../../../../../../../14-quantized-matmul/nvfp4/rdna3/w4a16/README.md) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) · [Sources](../../../../../../../../../SOURCES.md#nvfp4-moe-on-rdna-3-2026-12-23)

[Previous · Decode · Small · 06 · live palettes](../06-live-palettes/README.md) · [Parent · Small decode](../README.md) · [Next · Integrated dispatch](../../../11-integrated-dispatch/README.md)
