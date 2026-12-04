# Compile-time B staging widths on RDNA 4

The 88 shipped lesson 12 geometries were originally tuned with scalar B loads. This experiment keeps the weights, tile, waves, split count, operand placements and WMMA loop fixed. It compares the scalar revision with two policies for cooperative global B loads. The widest policy always takes the largest supported width dividing the per-lane word count. The shipped policy also considers the LDS layout.

Speedup is median scalar latency divided by median candidate latency. Each aggregate gives equal weight to each shape. Balanced is the geometric mean of the hot and evicted ratios. The widths below are in packed 32-bit words per lane.

| Policy or shipped path | Shapes | Hot | Evicted | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Always use widest eligible width | 88 | 0.945× | 0.977× | 0.961× |
| Shipped layout-aware policy | 88 | 1.002× | 1.005× | 1.004× |
| Four words | 13 | 1.014× | 1.020× | 1.017× |
| Two words | 5 | 1.022× | 1.019× | 1.020× |
| One word | 57 | 0.999× | 1.001× | 1.000× |
| Direct B registers | 13 | 0.996× | 1.000× | 0.998× |

The widest policy was eligible for four-word loads at 70 shapes. At attention QKV M=128 it more than doubled the hot latency in the first sweep. A follow-up on this tile also tried two-word loads and panel-major assignment of global loads. Both retained a balanced-latency penalty relative to scalar. The shipped rule preserves scalar lane ownership for this multi-panel row layout. Fragment LDS uses the widest eligible width. Ordinary row LDS uses that width for one N16 panel or up to two words per lane.

| Projection | M | Shipped width | Scalar hot µs | Shipped hot µs | Scalar evicted µs | Shipped evicted µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attention_qkv | 128 | 1 | 112.70 | 112.96 | 114.64 | 116.00 |
| attention_out | 64 | 1 | 35.91 | 35.86 | 42.16 | 42.20 |
| mlp_down | 64 | 4 | 90.23 | 82.26 | 106.60 | 96.12 |
| gdn_ba | 256 | 2 | 11.64 | 11.30 | 19.12 | 18.40 |
| gdn_ba | 1024 | 2 | 16.78 | 16.86 | 23.40 | 23.40 |

The hand-tuned GDN B/A case uses a different geometry from the deployed GDN B/A row above. At M=1024 on the 64×32×256 fragment tile, a fresh 41-round check of the integrated kernel reduced hot latency from 17.32 to 13.52 µs and evicted latency from 24.04 to 17.40 µs. Both used one B buffer.

Each shape ran on one of two R9700s. The scalar kernel, lesson kernel and FlyDSL PR 1374 shared the same prequantized activations, checkpoint bytes and preallocated BF16 output in each run. The harness checks changed-input graph replay and compares the entire output to an independent FP32 decode. All 88 final outputs were bitwise equal to the scalar kernel. Each regime used 21 shuffled graph replays. Eviction reads 256 MiB and warms the activations. Compilation and weight preparation precede capture. The raw data includes both complete sweeps, the focused lane-assignment trials and the upstream config and timing for each timed comparison. [Raw measurements](vector-b-loads.json.gz) · [Benchmark harness](../compare_deployed_pr1374.py)

To repeat the shipped-policy comparison, reverse the vector patch in a temporary copy of lesson 12 as shown in the [GDN reproduction commands](gdn-ba-m1024-profile.md#reproduce-the-combined-kernel). Pass the resulting scalar source to the harness with `--baseline-lesson "$trial/scalar/solution.py"`. Run each shard with the corresponding GPU visible.

```bash
for gpu in 0 1; do
  HIP_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 pixi run python "$exp/compare_deployed_pr1374.py" \
    --baseline-lesson "$trial/scalar/solution.py" --weights "$WEIGHTS" --flydsl-src "$PR_SRC" \
    --shard "$gpu" --output "$trial/vector-b-$gpu.json"
done
```
