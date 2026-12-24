# 12 · Reuse expert weights across live prefill rows

A wave with 17 routed rows needs two 16-row WMMA bands. With 16 rows it needs just one. How can the same captured graph make both choices?

Start from [11 · Integrated dispatch](../11-integrated-dispatch/README.md). The [standalone solution](solution.py) keeps all six schedules, the native NVFP4 checkpoint and the same public launcher. This lesson changes how the MEDIUM and LONG schedules divide work. If you preallocate scratch, call `_workspace_spec` from **this** file. The descriptor capacities have changed.

## Follow one route before and after replay

`_prefill_example()` repeats the two tokens from `trace_inputs()` 65 times. This gives `T = 130`, `H = I = 256`, `E = 3`, `S = 2` and 260 routes. It pins each prefill schedule on the same data. Automatic selection for this small teaching example would choose MIXED.

| View | Shape | Element strides |
| --- | --- | --- |
| BF16 input `x` | `[130,256]` | `[256,1]` |
| Packed gate/up `w1` and down `w2` in bytes | `[3,512,128]` and `[3,256,128]` | `[65536,128,1]` and `[32768,128,1]` |
| Scale bytes `s1` and `s2` | `[3,512,16]` and `[3,256,16]` | `[8192,16,1]` and `[4096,16,1]` |
| IDs and coefficients | `[130,2]` | `[2,1]` |
| Sorted activations and original route contributions | `[260,256]` each | `[256,1]` |

The two ID rows start as `[[2,0],[0,1]]`. Expert counts are `[130,65,65]`. Change only `ids[0,0]` from 2 to 1. The new counts are `[130,66,64]`. A descriptor records `[expert, first sorted row, live rows]`. The device rebuilds these entries on every replay.

### MEDIUM · decode once per wave

A descriptor covers up to 48 rows. Gate/up and down read the same list. For either projection the grid reserves eight descriptors × 16 column panels, or 128 workgroups of 32 threads. Seven descriptors are live. The surplus blocks exit before reading the list.

![Moving one route changes the last descriptor from 17 to 16 live rows and drops one WMMA band](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-prefill-row-reuse/bands.svg)

Follow block 96. It owns descriptor `96 // 16 = 6` and columns 0–15. Before the edit the descriptor is `[2,243,17]`. The wave computes 32 rows, then masks stores for the 15 padded rows. After the edit the descriptor is `[2,244,16]` and the wave computes exactly 16 rows.

```python
if rows <= MMA:
    project(MMA, expert, first, rows, output)
elif rows <= 2 * MMA:
    project(2 * MMA, expert, first, rows, output)
else:
    project(ROWS, expert, first, rows, output)
```

All lanes see the same `rows`. Inside `project` the height is static. `FOLD = height // MMA` determines how many 16-row A fragments consume the same decoded B fragment. At each K step gate and up share A. Down uses its own weights. `fx.flat_divide` forms views over the original checkpoint and `fx.slice` selects the expert panel. The [scaled lookup](../../format/06-route-palettes/README.md) is rebuilt inside the graph.

There is one measured exception to the K window from lesson 11. MEDIUM down with `K = 768` reads four K16 groups per half-wave lane, so both halves cover 128 K values together. The eight-group version used scratch on the Radeon 8060S. The [six-length comparison](../../../../../../../experiments/nvfp4-moe-workgroups/results/windows.csv) checks the shorter window.

### LONG · stage a panel for several waves

`_gate_rows(T * S, E)` uses the number of route slots and the configured expert count. This is a shape decision before capture. Masked slots and how many experts actually receive work can change during replay.

| Mean slots per configured expert | Gate tile | Wave groups along M | Threads | LDS bytes |
| --- | --- | --- | ---: | ---: |
| At most 128 | 128 × 64 | 4 × 32 rows | 256 | 36,864 |
| Above 128 | 96 × 64 | 2 × 48 rows | 128 | 32,256 |

On `gfx1151`, the tuned `ShapeConfig` table can override the token cutoffs, gate tile height and gate/down dot layouts for measured model shapes. This lesson's example uses the default policy above.

The example has `260 ≤ 128 × 3`. Gate descriptors cover `128 + 2` rows for expert 0, 65 for expert 1 and 65 for expert 2. The launch reserves five descriptors × four 64-channel panels. Block 12 reads the fourth descriptor, `[2,195,65]`, for channels 0–63.

![One 128-row gate tile has four pairs of waves. After the edit only two pairs compute while every pair helps fill LDS](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-prefill-row-reuse/staging.svg)

Each K stage covers 64 inputs. The LDS row pitch is 72 BF16 values, including eight for padding. With gate and up, the tile occupies `(128 + 2 × 64) × 72 × 2 = 36,864` bytes. The shape helper is shared by allocation and the GPU indexer. The launch and the kernel also agree on `_row_waves(height)`. A wave with no rows skips its private WMMA work and still participates in both barriers.

### Down and reduction · restore the token slots

Down keeps 64-row main tiles and 32-row tails. A lane owns values from the same rows in two 16-column panels. When the output width fills whole 64-column tiles, the lane loads the route ID and coefficient for each row once, then uses them for both panels. It clamps reads for padding to the final live row and masks the corresponding stores. Partial column tiles use the guarded path.

For token 0, follow slot 0. `x[0,163] = 2` selects the high nibble of packed byte 81 and scale group 10. Gate channel 3 gives 1, up channel 3 gives 4, and the rounded SiLU product is 2.921875. Expert 2 has a negative down weight at output channel 5. Expert 1 has the positive weight. The coefficient stays 0.75.

| Slot 0 expert | Weighted slot 0 | Weighted slot 1 | BF16 `out[0,5]` |
| --- | ---: | ---: | ---: |
| 2 | −2.1875 | +0.73046875 | −1.453125 |
| 1 | +2.1875 | +0.73046875 | +2.921875 |

The reducer sums in original slot order in FP32, then rounds once. LONG at `H = 2048` and top-8 uses 768 threads per block. Three blocks cover a token, with the last 256 lanes masked. The small example uses the existing 128-thread launch.

## Measure the entire layer

On AMD Radeon 8060S (`gfx1151`), lesson 12 beat lesson 11 on all 47 prefill inputs. The median of the per-case latency savings was **6.74%**. Each case won at least 34 of 40 interleaved pairs. The [benchmark and profiler report](../../../../../../../experiments/nvfp4-moe-workgroups/README.md) includes alternate schedules, timing boundaries and the raw samples.

| Qwen4 recorded routes | Lesson 11 | Lesson 12 | Saved |
| --- | ---: | ---: | ---: |
| 632 tokens, mixed p95 | 3.643 ms | 3.289 ms | 9.72% |
| 1,224 tokens, mixed p50 | 4.821 ms | 4.484 ms | 7.01% |
| 2,342 tokens, GSM8K p50 | 6.774 ms | 5.996 ms | 11.49% |
| 8,027 tokens, prefill p50 | 16.536 ms | 15.621 ms | 5.54% |

## Practice

Open [practice.py](practice.py). The starter supplies the scans, kernels, graph replay and PyTorch reference. Complete these assignments in order.

1. `fits_gate` compares the route slots to what one 128-row tile per configured expert would hold. Include the exact boundary.
2. `groups` counts wave groups along M. The 128-row tile uses four. The 96-, 64- and 32-row tiles use two each.

```bash
lesson=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/12-prefill-row-reuse
pixi run --frozen python "$lesson/practice.py"
pixi run --frozen python "$lesson/solution.py"
```

The [solution](solution.py) checks both sides of the cutoff, all six schedules, a masked route, the full reference outputs and restoration after the edit. The checkpoint reads `expert 2 tail 17 -> 16, out[0, 5] = -1.453125 -> 2.921875`.

<details>
<summary>Why can a 48-row descriptor issue just 16 rows on a new replay?</summary>

Only the list capacity and the three compiled fragment shapes are fixed. Every replay writes fresh live counts. Each wave reads its count and takes one uniform branch before allocating the fragments for that path.

</details>

[Previous · Integrated dispatch](../11-integrated-dispatch/README.md) · [W4A16 MoE](../README.md) · [Next · Graph results](../results/README.md) · [FlyDSL](https://github.com/ROCm/FlyDSL) · [AMD wave32 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/)
