# Reading a routed NVFP4 preset

The [selector](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/08-selector/solution.py) makes one decision for the entire layer. A label such as `Qwen4-m512` selects **two** projection layouts and the work that connects them. The [preset table](presets.json) names the fields. The [timing table](grid.csv) uses the tuple order in the standalone Python file.

## Start with one projection

Run this next to the selector solution. The shape order is M, H, experts, I, top-k.

```python
from solution import select_schedule

plan = select_schedule(512, 2048, 256, 512, 8)
print(plan.name)
for projection in (plan.gate_up, plan.down):
    layout = projection.layout
    print(projection.method, layout._asdict() if hasattr(layout, "_asdict") else layout)
print(plan.token_encoding, plan.route_encoding, plan.reduction, plan.worklist)
```

Here 512 tokens produce 4,096 routes. Uniform routing averages 16 rows per expert. The gate/up kernel computes 512 pairs of outputs per route over K = 2,048. The down kernel computes 2,048 outputs over K = 512. It needs the activated row, its own FP8 scale and the original slot's router coefficient. An average of 16 rows gives no guarantee that an individual tile is full.

| Method | How to read its layout |
| --- | --- |
| `quant_dot` | Read a BF16 row and recover its FP8 representation in registers. A subgroup computes the paired gate/up dot for an original slot. |
| `quant_sum` | Convert the activated BF16 input within the down dot. Combine contributions across slots in the same workgroup. |
| `dot` | Read FP8 rows. The tuple gives rows per tile, K16 groups per lane per step, cooperating lanes and the channel strip. One row uses direct slot order. Several rows share weights for an expert. |
| `striped` | A wave computes WMMA fragments for one portion of K. `split` waves can cooperate on the same outputs. |
| `panel` | Several waves share an activation panel and a weight panel in workgroup memory. Each WMMA still produces a separate K16 partial. |

## Trace K and the output columns

**Direct dots.** The `lanes` lanes of a subgroup each load `vec` consecutive K16 groups. The subgroup advances by `16 × lanes × vec` inputs per step. `channels` lets the lanes reuse one converted row across several outputs. `adjacent` places them next to each other. The other placement spreads them across equal sections of N. `compact` rounds the slot count to a whole number of subgroups per wave. `strip` changes the number of channel groups visited before moving to the next route.

**Striped WMMA.** Divide K by 64 to count the chunks. `contiguous` assigns an interval of chunks to each wave. Interleaving instead gives wave j chunks j, j + split and so on. `mode` chooses the weight read and exchange pattern inside a wave. `wide` reads 16 activation bytes at a time in the corresponding conversion order. `share` distributes the final additions across waves. `adaptive` lets a partial descriptor use fewer 16-row fragments.

**Panel WMMA.** Read `bm`, `bn`, `bk` as the workgroup's tile of rows, output channels and K values. For a paired gate/up projection, one output channel represents two weight rows. The wave tile is `gm` by `gn`. A single K partition uses `(bm / gm) × (bn / gn)` waves. For example, BM = 64, BN = 64, GM = 16 and GN = 16 use 16 waves. BK = 128 covers eight K16 groups. Each output channel therefore consumes eight independently scaled FP32 partials for this panel.

| Panel fields | What they affect |
| --- | --- |
| `xor`, `wide`, `pairs` | Address swizzle, write width and paired reads in shared memory. Bit 0 of `pairs` selects activation reads and bit 1 selects weight reads. |
| `trans_a`, `trans_b` | Use planes of eight K values for activations or weights. Code zero keeps row-major addressing. Codes 1 through 7 add 0, 1, 2, 4, 6, 8 or 12 rows per plane. |
| `unroll`, `cache_scales`, `lane_scale` | Number of K stages per loop iteration, reuse of a vector of scale bytes across stages and extraction of a selected byte during FP8 conversion. |
| `double`, `ahead`, `lag`, `placement` | A second shared buffer, lead distance for register loads and which trailing fragments can be multiplied while the next panel is published. |
| `stagger` | Select the first complete K panel in a cyclic traversal. In the [16-panel example](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/07-prefill/README.md#change-which-k-panel-comes-first), code 12 advances by eight panels for every column tile or row descriptor. Zero starts at K = 0. |
| `trim`, `skip`, `masked`, `whole` | Reduce arithmetic or loads on short descriptors, predicate edge stores or take a separate path for a full tile. |
| `gather`, `fetch`, `metadata` | Fetch row information early, distribute it between lanes or prepare scaling information during FP8 conversion. |
| `tie`, `fence` | Group accumulators for register allocation or constrain instruction scheduling. A scheduler barrier does not synchronize waves. |
| `binding` | Apply register grouping inside the K loop. For nonzero code c, `(c − 1) % 3` selects 2, 4 or 8 adjacent accumulators and `(c − 1) // 3` selects the instruction boundary. See the [matched experiment](search/README.md#change-register-allocation-without-changing-the-arithmetic). |
| `partition` | Visit subgroups of output rows within a K16 step. Code 1 iterates over 16-row pieces, then over columns. |
| `wave_map` | Change the order of the waves that own output rows and columns. The input vectors keep their original owners. |
| `fixed_stride`, `grid_2d`, `shift` | Derive strides from the known geometry, split the workgroup index into two axes or compute the token index with a shift for power-of-two top-k. |
| `reciprocal`, `rne`, `short_store` | The activation's reciprocal calculation, explicit round-to-nearest-even arithmetic and the final BF16 conversion. |
| `input_policy`, `weight_policy`, `scale_policy` | Cache hints on buffer reads of FP8 inputs, packed checkpoint bytes and block scales, respectively. |
| `store_policy` | Hint on BF16 buffer writes. The [store study](search/README.md#cache-the-bf16-intermediate) checks the emitted instructions. Code 3 gives `TH_STORE_WB` and code 7 gives `TH_STORE_NT_WB` on this build. |
| `extra_buffers` | On a sliced down projection, zero reuses a single buffer. Values one and two let a second stream consume slices from a ring of two or three buffers. |
| `sorted_rows`, `paired_store`, `windows` | Retain expert order, pack two BF16 results in one store or process the hidden width in separate ranges. Reduction must understand the same layout. |

## Read an optimized schedule

Only settings used by a lesson's presets need to appear in that lesson. The [search](search/README.md) also tries alternatives that never become defaults. These settings control the data flow inside a projection.

| Field | Where to look |
| --- | --- |
| `encoding` | How a packed E2M1 byte becomes two FP8 operands. Codes 1, 2 and 4 restore the factor of 64 after the K loop. Codes 5–7 include it in the expert multiplier. The [direct decode example](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/05-direct-decode/README.md#turn-a-nibble-into-an-fp8-operand) works through one byte. |
| `rescale` | Multiplication order for the projection, expert factor, row scale and down coefficient. Gate/up also has choices for the activation arithmetic. All paths retain the BF16 rounding points. |
| `visit` | Order of the workgroups for one projection. This can change which weight and activation rows are resident together. The K order within a row is controlled separately by `stagger`. |
| `bank`, `scale_rotation`, `share_scales` | Keep a block of K16 scales in LDS, permute that block's rows, or exchange scale bytes between half waves. |
| `input_plane`, `weight_plane` | Address the two operands independently in LDS. A plane groups the 32 eight-byte lane operands for a matrix instruction. Checkpoint addressing stays unchanged. |
| `ahead`, `lookahead`, `pipeline` | How far ahead to fetch global data, which of the three inputs to fetch early, and when to write the alternate LDS panel. |
| `issue`, `read_groups`, `vopd`, `products` | Instruction grouping for LDS reads, FP8 matrix products and paired FP32 scale operations. Larger groups can consume more registers. |
| `read_order` | Schedule LDS reads alongside K16 products. With `products` set, several consecutive K16 steps can issue before scaling. [See how the addresses and partial rows work](prefill/README.md#how-do-partial-rows-change-the-loop). |
| `row_pair`, `register_pipe`, `k_pair`, `lds_refill` | Which fragments share a 16-byte LDS read, how long to keep each result live, and where to insert writes for the next panel. [Follow two K16 steps](prefill/README.md#follow-two-k16-steps-through-one-lane). |
| `distribution`, `row_groups`, `fixed_loop` | Assign a partial descriptor to waves and choose whether the row-count decision happens outside the K loop. |
| `row_multiplier` | Compute shared products of row factors before distributing them to the lanes. Some choices also change how BF16 round-to-nearest-even is implemented. |
| `complete`, `finish_rows`, `paired_reduce` | Let the last workgroup encode a full intermediate row or sum a token's weighted contributions. The other settings control the row batch and BF16 addition order. |

For a gate/up panel with nonzero `complete`, the producer that finishes the last slice of a descriptor encodes all its FP8 rows. With nonzero `complete` on down, the last slot reduces a block of token channels. These decisions are independent. When both are active and routing shares the token conversion, the [graph](grid.csv) has three kernels. The input conversion initializes both sets of counters on every call.

## Follow the intermediate buffers

The token encoding describes BF16 to FP8 for the original M rows. Route encoding handles the activated rows between projections. Their first three entries are the thread count, whether the peak reduction uses shuffles across wave results, and the FP8 permutation. An omitted setting can select the default conversion. A fused dot performs its own conversion.

The reduction starts with a vector width, workgroup size and buffer-access choice. A zero workgroup size selects the simple one-wave reducer. A missing reduction accompanies a producer that already returns the final token rows. Worklist settings start with the thread count, whether to keep route data in registers and whether to merge token conversion into the same launch.

When pinning another size, the label stays fixed. Workspace capacities and guards still use the actual token count. Supply the entire name to `config=` to compare two presets. Changing just one tuple can break a producer and consumer's agreement about row order or channel order. [Rerank compatible presets](TUNING.md#rerank-a-model-on-the-current-card) to compare complete, reference-checked alternatives.
