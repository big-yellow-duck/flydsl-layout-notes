# 01 · Fuse a Gated DeltaNet decode step

The flat Qwen projection produces `[Q | K | V | Z]` and `[B | A]`. A decode step first applies a four-tap causal convolution to Q/K/V, updates the recurrent state, then applies RMS normalization and the `SiLU(Z)` gate. One block owns a key head and its complete value-head group so the shared Q/K history has a single writer.

## Follow request 1 and key head 0

The fixture has three requests, two key heads, six value heads, and `K=V=32`. It uses four cache slots with slots `(0, 2, 1)` for its requests. Slot zero is padding. A 256-thread block handles each key-head group. Request 1 selects cached state at slot 2. For its first value row, lanes 0 through 7 each own four neighboring FP32 key channels.

![Key-head block and state-vector ownership](../../../../assets/01-gpu-programming/16-attention/01-fused-gdn-decode/state-ownership.svg)

The packed projections keep their two-dimensional global views. The state has shape `(slots, HV, V, K)`. After selecting `state_row`, `state_vectors` divides its K axis into groups the width of the copy atom. `state_copy` partitions those vectors among the lanes of one row subgroup.

```python
state_vectors = fx.flat_divide(state_row, (STATE_WIDTH,))
state_source = state_copy.partition_S(state_vectors)
state_destination = state_copy.partition_D(state_vectors)
```

The prologue writes convolved Q/K/V to LDS. It also shifts the three saved convolution inputs. A subgroup loads its FP32 state tile, reduces the key prediction with lane shuffles, applies the delta, and writes the state back once. A second shuffle reduction gives the output for the value row. The block then gathers the BF16 core outputs for gated RMSNorm.

## Tune the state working set

The real Qwen3.8-27B workload has 16 key heads, 48 value heads, and `K=V=128`. At batch 8, the live FP32 state occupies 24 MiB. Sharing each head's decay and correction factors within the block cuts repeated work, and cache policy 2 helps retain the state between calls.

At batch 16, the state reaches 48 MiB. The streamed path prepares the convolution in one pass so each recurrence block can own fewer value rows. The convolution groups several independent heads in one block and copies four neighboring activations per lane. The staging buffer keeps the convolved values in BF16 and saves the Q/K normalization factors in FP32. Each state wave loads its K and Q channels with the same lane layout it uses for the state row, then applies the factors in registers.

```python
q_fragment[item] = stored_q[item].to(fx.Float32) * q_factor
k_fragment[item] = stored_k[item].to(fx.Float32) * k_factor
```

The benchmark also tries fusing each V convolution with its state row and moving the Q/K factors after the dot products.

Data Parallel Primitives combine FP32 partials within each 16-lane row. A final shuffle joins the two rows. The prediction dot product and the dot product of the decayed state with Q can proceed together. The latter gets its correction from `residual * dot(k, q)`. The final gated RMSNorm reads and writes vectors of four BF16 activations. The comparison captures all of these passes on each replay. [Timings and tuning](../results/README.md) · [AMD wavefront builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cross-arch/wavefront-builtins.html)

## Practice

1. Fill `local_row` to map a lane subgroup and row tile to one value row in its head group.
2. Fill `state_vectors` with the divided key-axis view used by the state copy plan.
3. Fill `next_state` with the rank-one correction to the decayed row fragment.

The checker compares both mutated caches and the BF16 output over two steps, including a padded request. [Practice](practice.py) · [Solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/16-attention/01-fused-gdn-decode/practice.py
pixi run python lessons/01-gpu-programming/16-attention/01-fused-gdn-decode/solution.py
```

<details><summary>Why does the block own a whole head group?</summary>

All value heads in the group consume the same convolved K and Q. Owning the group gives the block one producer for each shared history channel and lets the value rows reuse those results in LDS.

</details>

[Previous · Recurrence](../00-gdn-recurrence/README.md) · [Attention](../README.md) · [Next · Paged GQA](../02-paged-gqa-decode/README.md) · [AITER fused decode](https://github.com/ROCm/aiter/pull/6488)
