# 00 · Update one Gated DeltaNet state row

Gated DeltaNet carries a recurrent state matrix from one decode step to the next. Each value head owns a matrix with one row per value channel and one column per key channel. A new token decays that matrix, predicts its value from the key, then writes a correction using the prediction error.

## Follow one value row

The fixture has `B=1`, one query/key head, two value heads, and `K=V=4`. The launch uses a 32-lane block per value head. Lanes 0 through 3 each own a value row. Follow lane 0 of value head 0 with `q=(1,1,0,0)`, `k=(1,0,0,0)`, `v[0]=3`, decay `0.5`, and beta `0.5`.

![Read, decay, and update the first state row](../../../../assets/01-gpu-programming/16-attention/00-gdn-recurrence/state-row.svg)

The incoming state view is `(B, HV, V, K)` with contiguous key channels. `fx.slice(state_global_view, (batch, value_head, value_channel, None))` fixes the first three coordinates. `fx.copy` loads the row into private registers. The lane keeps the decayed row there while it computes the prediction and correction.

```python
prediction = prediction + decayed * k_fragment[key_channel]
next_state = state_fragment[key_channel] + residual * k_fragment[key_channel]
output_value = output_value + next_state * q_fragment[key_channel]
```

The first row changes from `(2,4,0,0)` to `(2,2,0,0)`. Its dot product with `q` is `4`. The checker compares the full output and state for two consecutive steps against Torch, with the second step consuming the first step's state.

## Practice

1. Fill `query_head` to give the two value heads their shared Q/K head.
2. Fill `residual` with the difference between the observed and predicted value, scaled by beta.

Run from the repository root and compare the checkpoint with the [worked solution](solution.py). [Practice](practice.py)

```bash
pixi run python lessons/01-gpu-programming/16-attention/00-gdn-recurrence/practice.py
pixi run python lessons/01-gpu-programming/16-attention/00-gdn-recurrence/solution.py
```

<details><summary>What happens at beta zero?</summary>

The state carries only the decay of its previous value. The output still uses that decayed state.

</details>

[Attention](../README.md) · [Next · Fused GDN decode](../01-fused-gdn-decode/README.md) · [Gated DeltaNet recurrence](https://arxiv.org/abs/2412.06464)
