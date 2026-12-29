# FlyDSL kernel naming

Name intermediate tensors so a reader can tell which operand they describe, where its data lives, who uses it, and what the variable represents.

```text
{operand}_{memory_space}_{ownership}_{representation}
```

For example, `w_gate_global_lane_view` selects the gate weights that one lane will read from global memory.

| Part | Examples | Meaning |
| --- | --- | --- |
| Operand | `a`, `b`, `c`, `w13`, `w_gate`, `s_gate`, `palette` | Keep the same prefix as an operand moves through memory. Use a more specific prefix after splitting a combined operand. |
| Memory space | `global`, `lds`, `register` | Where the underlying data resides. A lane's slice of global memory is still global. |
| Ownership | `expert`, `block`, `wave`, `lane`, `group` | The scope selected by a view or the unit of work produced by a division. |
| Representation | `tiles`, `view`, `fragment` | A collection of tiles, a selected view, or allocated register storage. |

Use short names for incoming operands, scalar coordinates and accumulators. A lane-local register allocation can omit the implicit lane scope, as in `w_gate_register_fragment`. When selecting a quantization group inside it, name that scope explicitly, as in `w_gate_register_group_view`.

## Follow a gate weight through the kernel

This example assumes one wave per block, one output column per wave and one chunk of `lane_h` logical weights per lane. Two FP4 weights occupy each byte. The incoming `b_packed` has shape `(E, 2 * I, H // 2)`.

```python
# Select the full expert matrix, then separate the gate and up halves.
w13_global_expert_view = fx.slice(b_packed, (expert.to(fx.Int64), None, None))
w13_global_expert_tiles = fx.flat_divide(w13_global_expert_view, (I, H // 2))
w_gate_global_expert_view = fx.slice(w13_global_expert_tiles, (None, None, 0, 0))
w_up_global_expert_view = fx.slice(w13_global_expert_tiles, (None, None, 1, 0))

# Select the block's row, then the lane's packed bytes.
w_gate_global_block_tiles = fx.flat_divide(w_gate_global_expert_view, (1, H // 2))
w_gate_global_block_view = fx.slice(
    w_gate_global_block_tiles, (None, None, output_column, 0)
)
w_gate_global_lane_tiles = fx.flat_divide(w_gate_global_block_view, (1, lane_h // 2))
w_gate_global_lane_view = fx.slice(w_gate_global_lane_tiles, (0, None, 0, k_lane))

# Load the lane's bytes once, then select a K16 group in registers.
w_gate_register_fragment = fx.make_rmem_tensor(lane_h // 2, fx.Uint8)
fx.copy(load_weight, w_gate_global_lane_view, w_gate_register_fragment)
w_gate_register_group_tiles = fx.flat_divide(w_gate_register_fragment, (8,))
w_gate_register_group_view = fx.slice(w_gate_register_group_tiles, (None, step))
```

Use `_tiles` for the collection returned by `fx.flat_divide` and `_view` for the selection returned by `fx.slice`. Both preserve the memory space. Here `fx.copy` moves the data into the register fragment. The full expert matrix is shared across many blocks, so reserve `_block_view` for the rows the block actually consumes.

Keep these names consistent across the solution, starter, TODO guards and README snippets. For tiled copy plans and their source and destination partitions, follow the [contributor conventions](CONTRIBUTING.md).
