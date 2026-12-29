# 08 · Select the complete routed layer

Use the [standalone solution](solution.py) for inference. It contains the kernels, worklist construction, input checks and measured presets. No timing files or other lessons are needed at runtime. Both [direct decode](../05-direct-decode/README.md) and [batched decode](../06-batched-decode/README.md) can win near a transition. [Prefill](../07-prefill/README.md) needs larger weight-sharing tiles as the number of rows per expert grows.

This lesson mirrors [vLLM PR #78656 at `db44ef65`](../../../../../../../experiments/nvfp4-moe-rdna4/integration/README.md). The [paired timings](../../../../../../../experiments/nvfp4-moe-rdna4/timings.md) show when the previous specialist remains faster. Treat this as a dispatch exercise outside the sequence of optimization wins.

## Use a measured shape

Open the [interactive selector table](../../../../../../../experiments/nvfp4-moe-rdna4/selector.html) in a browser to inspect any of the 70 measured choices. Select a model and token count, then expand the example to see the code and all settings.

```python
from solution import make_inputs, moe_nvfp4, select_config

# The public shape order is tokens, hidden width, experts, intermediate width, slots.
shape = (32, 2048, 256, 512, 8)
args = make_inputs(*shape)
name = select_config(*shape)
assert name == "Qwen4-m32"
auto = moe_nvfp4(*args)
pinned = moe_nvfp4(*args, config=name)
assert auto.equal(pinned)
```

The [tensor contract](../03-down-reduction/README.md) is identical for every schedule. Choose the model's activation explicitly. SiLU is the default. The selector uses tensor dimensions on the host and does no device reads or benchmarking. Router IDs, weights and row counts can change on replay.

| Measured geometry | H | E | I | Slots | `activation=` |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen4 | 2048 | 256 | 512 | 8 | `"silu"` |
| Qwen3 | 2048 | 128 | 768 | 8 | `"silu"` |
| Qwen3.8 | 2560 | 512 | 640 | 10 | `"silu"` |
| Inkling 2 | 2304 | 128 | 1152 | 8 | `("situ", 7.0, 7.0)` |
| Gemma4 | 2816 | 128 | 704 | 8 | `"gelu_tanh"` |

Each name selects gate/up, down, both FP8 conversions and the final reduction. A fused stage can eliminate a conversion or reduction launch. The [named presets](../../../../../../../experiments/nvfp4-moe-rdna4/presets.json) list the projection layouts, conversion settings and scratch bytes for each key. The [complete table](../../../../../../../experiments/nvfp4-moe-rdna4/grid.csv) adds medians and roof fractions. Pinning another measured size of the same geometry is allowed. A preset for a different geometry raises an error.

## Inspect a preset on the CPU

`select_config` returns the label accepted by `moe_nvfp4`. Use `select_schedule` to see the kernel families and settings behind that label. Both functions use only integer dimensions. This example prints all 14 Qwen4 choices before any checkpoints have been loaded.

```python
from solution import select_schedule

for power in range(14):
    schedule = select_schedule(1 << power, 2048, 256, 512, 8)
    print(schedule.name, schedule.gate_up.method, schedule.down.method)

print(schedule.gate_up.layout, schedule.down.layout)
print(schedule.token_encoding, schedule.route_encoding)
print(schedule.reduction, schedule.worklist)
```

`schedule.gate_up` describes both halves of the first projection. The [field guide](../../../../../../../experiments/nvfp4-moe-rdna4/PRESETS.md) explains how the layouts fit together. A panel layout starts with the workgroup tile (BM, BN, BK) and the per-wave tile (GM, GN). A striped layout starts with the row limit, load method and K split. The encoding and reduction entries can be `None` when the kernel performs that work internally or the standard conversion applies. When pinning a preset from a different M, the worklist and scratch sizes still depend on the actual number of routes.

## Decide between measurements

Every power of two from 1 to 8,192 has a measured entry. For other sizes take the nearest measured size in log space. The boundary between 16 and 32 is √(16 × 32). Since 22² = 484 and 23² = 529, 22 selects 16 and 23 selects 32. This interpolation is a heuristic. Sizes above 8,192 reuse the largest preset within the accepted shape limits. Zero tokens return an empty tensor. Unknown geometries use a conservative `"generic"` packed WMMA schedule.

![The nearest preset in log space changes between 22 and 23 tokens.](../../../../../../../assets/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/neighbors.svg)

To compare the pinned choices on your own inputs, keep all input tensors fixed while changing only the label. For a repeat of the measured workload, use [the preset tuner](../../../../../../../experiments/nvfp4-moe-rdna4/TUNING.md#rerank-a-model-on-the-current-card). It checks each distinct choice against the reference before timing it.

## Capture and reuse scratch

```python
import torch
from solution import _workspace_spec

x = args[0]
out = torch.empty_like(x)
workspace = {
    key: torch.empty(dims, dtype=dtype, device=x.device)
    for key, dims, dtype in _workspace_spec(shape, config=name)
}


def run():
    return moe_nvfp4(*args, config=name, workspace=workspace, out=out)


stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    run()
    run()
torch.cuda.current_stream().wait_stream(stream)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    run()

# Change the data at the captured addresses. An invalid expert contributes zero.
ids = args[-1]
saved_ids = ids.clone()
ids.fill_(-1)
graph.replay()
assert out.count_nonzero().item() == 0

ids.copy_(saved_ids)
graph.replay()
torch.testing.assert_close(out, auto, atol=0.008, rtol=0.018)
```

The example starts with `args`, `shape`, `name` and `auto` from the Qwen4 call above. Warm the chosen call on a side stream before graph capture. Keep the input, output and workspace tensors alive. Copy new values into them before replay. Recompute the scratch specification and capture again when the shape or pinned configuration changes. Each concurrent graph needs its own writable buffers.

## Practice

Find the lower power of two in [practice.py](practice.py) using integer bit length. Verify the 22/23 boundary, the exact 70 lookup keys and the fallback case. The selector reuses the integration kernels. Reusing a preset is an identity dispatch and earns no additional speedup credit.

```bash
d=lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/practice.py"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python "$d/solution.py"
```

[Full-layer measurements](../../../../../../../experiments/nvfp4-moe-rdna4/README.md) · [W8A8 lessons](../README.md)
