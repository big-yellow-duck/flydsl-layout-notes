# Prefill experiments on a second R9700

[Measurements by case](layouts.csv) · [Full-layer comparisons](comparisons.csv) · [Experiment inventory](studies.csv) · [Search data](results/archive.csv) · [Selector measurements](../README.md)

The first question is whether one weight layout per projection can speed up prompts of different lengths. The second is how much of that improvement survives when timing from the original checkpoint. The layout tests and first searches use GPU 0. The register controls run on both cards. The fusion preview and selector retests use GPU 1. Each pair shares one device, inputs, routing and timing interval. The [selector study](../PROTOCOL.md) uses GPU 1 and its own calibration. A proposal here still has to win on that card to change the lessons.

## A fixed weight layout

[FlyDSL W8A16 for RDNA 3](https://github.com/vllm-project/vllm/pull/78384) selects its panel height from the weight geometry. It transposes the two inner groups of rows and K32 packets at load time. The matmul tile can then vary with M while the weights stay put. This experiment uses the rule from revision `9932a171fd3dfb5f29a78591d71aa66b372094c9` with [a separate search](pack_grid.py) for NVFP4 experts.

The K extent below counts logical weights. In NVFP4 each packet of 32 weights occupies 16 bytes. For a projection with E experts, N outputs and K inputs, [the transform](repack.py) maps

```text
[E, N, K/2] → [E, N/P, P, K/Q, Q/2] → [E, N/P, K/Q, P, Q/2]
```

The last two dimensions form a contiguous panel of P channels by Q/2 bytes. Both weights in a byte stay together. Each expert keeps the original byte count. Gate and up share a rule. Down can use a different one. Checkpoint block scales and expert factors keep their original addresses.

| Geometry | Gate and up, P × Q | Down, P × Q |
| --- | ---: | ---: |
| Qwen4 | 16 × 32 | 32 × 64 |
| Qwen3 | 16 × 32 | 64 × 64 |
| Qwen3.8 | 64 × 64 | 64 × 64 |
| Inkling | 16 × 32 | 64 × 64 |
| Gemma4 | 64 × 32 | 64 × 32 |

[The training comparison](results/fixed.jsonl) tests the shortlisted layouts on an independent draw. [The selection rule](locked_layout.py) requires a win in both halves of the measurements at all six prompt lengths. It maximizes the smallest paired saving among survivors and freezes both layouts before the held-out runs. No run switches the physical layout based on the current batch.

## When does preparation pay for itself?

[The measurements](layouts.csv) compare two ways to start the call.

* **Resident** starts with the chosen representation already loaded. Each location gets three graph captures with 24 interleaved measurements per capture. Swap the weight buffers and repeat. Each row reports 144 pairs. A layout must pass both placements and each capture.
* **Fresh** starts from checkpoint bytes. One captured graph converts both projections and runs the layer. The control uses the checkpoint directly. For M ≥ 256, also time conversion alone. For each placement, divide its median conversion time by the difference between the two resident medians and take the first integer strictly above that ratio. The CSV gives the larger of the two counts. A blank means a placement lacked a positive saving or this case had no fresh timing.

[Panel order alone](results/locked.jsonl) saved a median **0.86%** across 30 resident prefill cases. It won every capture at both placements in 29 cases. Across 25 tiny decode cases the median resident time rose by **29.0%**. A single prefill use paid more for conversion than it saved in every case.

[An alternative encoding](bitlayout.py) also changes the bit positions of the two E2M1 values in each byte. The low value needs just a mask. The decoder restores the exact E4M3FN values with a shared power-of-two factor. The CPU check enumerates all 256 input bytes, including both signs of zero. [This run](results/bytes.jsonl) saved a median **2.37%** across the resident prefill cases and won all captures on 29 of 30. All 30 fresh comparisons lost. These two studies use different draws and kernel revisions. The percentages cannot be subtracted to infer the contribution of the encoding.

[Row order](results/contiguous.jsonl) and [panel order](results/prepared.jsonl) repeat the same encoding on the same held-out draws and presets. Both measure against the corresponding direct checkpoint path. The [original screen](bit_grid.py) also compares panel order, encoding and their combination within a single timing rotation.

| GPU 0 comparison | M | Passed both placements and every capture | Median paired saving |
| --- | ---: | ---: | ---: |
| Recoded rows vs checkpoint | 256–8192 | 24/30 | 1.48% |
| Recoded panels vs checkpoint | 256–8192 | 29/30 | 2.32% |
| Same encoding, panels vs rows | 256–8192 | 24/30 | 0.80% |
| Same encoding, panels vs rows | 32–128 | 15/15 | 1.16% |
| Same encoding, panels vs rows | 1–16 | 2/25 | −28.96% |

The [direct comparison](results/isolated.jsonl) holds the two codes in each byte fixed and changes only the order of packets. It uses a separate draw. The results give little reason to switch all requests to the prepared layouts. Even on prompts, converting the checkpoint and immediately consuming it lost all 30 comparisons with the unmodified path. Across the 29 prompt cases where both placements had a positive resident saving, recoded panels needed a median **29 calls** of the same size to recover conversion. The median preparation time across all 30 was 1,317 µs. For Qwen3.8 at M = 1024, the resident comparison itself lost 0.34%.

[The K64 alternative](lane_packets.py) gives each wave lane four K8 packets in one 16-byte vector. A single vector load supplies the low or high half of four K16 matrix steps. The other half-wave reads complementary packets. A separate option groups four scale bytes in the same order. Both transformations have byte-for-byte inverse checks. [The layer test](packet_layer.py) compares resident inputs with the same tile loading ordinary bytes and with the previous whole-layer winner.

Among 2,148 [trials with prepared inputs](packets.csv) on GPU 0, the fastest per case beat its own tile with ordinary bytes in both halves of 17 of 20 tests. The median paired saving was 2.17%. Against the previous whole-layer winner the median was a 4.36% loss. Only Qwen3.8 at M = 2,048 survived this 14-round screen, at 2,660.52 µs versus 2,699.77 µs. These comparisons exclude preparation.

The [GPU 1 retest](packet_retest.py) used three captures of each graph, 32 rounds, two route draws and two placements that exchanged the addresses of raw and packed data. Each [timing and numerical check](results/packet-retest.jsonl) starts with the same tokens and routes as its control. The packet layout lost all 384 resident pairs against the earlier GPU 0 plan retimed on GPU 1. It also lost all 384 against the stronger [GPU 1 boundary plan](boundary.csv). Keeping just the packed gate and using the boundary plan's down tile still cost 9.43% to 10.45% across the four placements and draws. Repacking the gate and scale bytes alone took 10.04 to 10.64 ms. The selector keeps the original bytes.

### Does the layout still help with fused kernels?

The [GPU 1 comparison](results/panel-reference.jsonl) applies the original rule to the [20 preview plans](preview.csv) at M = 1,024 through 8,192. These include 13 three-launch graphs. Both sides use the original E2M1 encoding and the same stream arrangement. Each case has a new input draw, two weight placements and three captures per placement. The [compiler check](panel_preview.py) covers both versions of both projections for all 20 cases. All 80 compiled without spills or private scratch.

With resident weights, 18 of 20 cases won at both addresses and on all captures. Median paired savings across cases were **0.82%**. The two largest gains both occurred at 64 routes per expert on average.

| Case | Checkpoint order, µs | Panel order, µs | Paired saving | Conversion, µs | Calls to recover conversion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3, M = 1,024 | 976.91 | 903.11 | 7.61% | 991.34 | 14 |
| Qwen4, M = 2,048 | 1,270.95 | 1,215.16 | 4.42% | 1,318.73 | 24 |

Starting from checkpoint bytes, all 20 fresh comparisons lost. Among cases with a positive saving at both addresses, the median time to recover conversion was **85 calls** at the measured shape. See the `panel-reference` rows in [layouts.csv](layouts.csv). These results compare the same tile before and after reordering. A new tile can change the outcome. The standalone selector always accepts the original checkpoint.

The [grouped read test](weight_runs.py) keeps the original layout. A workgroup can read two consecutive K64 panels from the same channel together. The first 32 packed bytes feed the current step. The other 32 stay in registers until the next step. A second measurement keeps the loop unroll and scale loads identical and restores one weight read per step. It isolates the effect of moving the second read.

## Where the K16 loop spends time

[The register experiment](issue_budget.py) issues 1,024 FP8 matrix instructions per wave. Each uses the same register operands again. The scaled loops put each K16 result in an independent fragment before adding eight scaled FP32 values per lane. The sweep varies the number of live fragments, their order and the register offsets. The [disassembly checks](results/budget-isa.jsonl) count matrix and scale operations. Every one of the 306 kernels reproduced two exact draws on each device. The table gives the fastest 18-sample median in TFLOP/s for each loop.

| Register loop | [GPU 0](results/budget.jsonl) | [GPU 1](results/budget-reference.jsonl) |
| --- | ---: | ---: |
| Accumulate directly with WMMA | 386.95 | 378.66 |
| WMMA followed by eight single FP32 multiply-adds | 196.77 | 192.63 |
| WMMA followed by four pairs of FP32 multiply-adds | 227.70 | 222.67 |

Reading a WMMA destination too soon can stall a dependent vector instruction. See [AMD's RDNA 4 instruction set, section 7.12.1](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf#page=100). The fastest scaled sequence kept eight temporary matrix results live. Those 64 extra registers compete with activation fragments, weight loads and running sums in a real layer. These rates exclude operand traffic, nibble conversion, activation, routing and reduction. The selector still uses the measured dense FP8 rate.

### Follow two K16 steps through one lane

A lane needs eight activation bytes and eight expanded weight bytes for each matrix step. In the [paired layout](k_pairs.py), a 16-byte LDS read supplies that lane's eight values from each of two consecutive steps. For a K32 weight packet, number its four 32-bit words 0 through 3. The low half-wave reads the expansion of words 0 and 2. The high half-wave gets words 1 and 3. The two products still have separate scales and enter the sum in order.

The [rotating schedule](rotating_pairs.py) can reuse four operand registers after both steps have issued their last matrix instruction with that operand. The [refill experiment](refill.py) also inserts stores to the *other* K64 panel while computing on the current one. Every wave must finish those stores before the workgroup switches panels. The spare panel doubles LDS use, which can limit how many groups run together.

[A single-panel version](reuse_panel.py) keeps both K32 packets of each operand in registers. After the final LDS read, every wave waits at a workgroup barrier. Now the next panel can overwrite the current one while the matrix instructions use the registers. Even a wave with no live output rows must reach that barrier. A second barrier makes the new panel visible. This saves one LDS panel at the cost of additional live registers and work on partial tiles.

The [register check](register_trace.py) tracks the row, column and K16 index of each operand, pending LDS reads, unscaled products and the scale used by every multiply-add. The [refill check](refill_trace.py) additionally verifies the store addresses, decodes all 256 possible bytes in each word position and checks that the extra instructions leave the original matrix sequence intact. For the single-panel version it checks that all reads precede the barrier and all stores follow it. These checks cover the generated assembly templates. GPU replay tests check the compiled layer.

The [paired LDS layout](paired_planes.py) puts the 16 vectors needed by one half-wave in 256 consecutive bytes. At K = 64, number the vectors in a row from 0 to 3. For the first pair of matrix steps the low and high activation halves use vectors 0 and 2. The weight halves use 0 and 1. For the next pair the corresponding indices are 1 and 3, then 2 and 3. The address check enumerates 140,544 vectors. It checks that each store has a unique destination and that the base address plus the instruction offset matches that destination for every read.

On GPU 0, the paired reads beat the fused baseline on **15 of 19** cases in [the full-layer comparisons](comparisons.csv). The largest improvement was 4.80% on Qwen3 at M = 2,048, winning 72 of 72 pairs. The rotating register schedule reproduced the control output bit for bit in all 13,692 replay checks. It failed to beat the baseline on any of the 19 cases.

The two-panel [refill](refill.py) also failed to improve any of its 17 full-layer cases. Placing the lane vectors consecutively passed all 13,188 replay checks bit for bit, with one win over the fused baseline in 19 cases. Qwen4 at M = 2,048 saved 1.06% and won 61 of 72 pairs.

### What happens when the instructions read real fragments?

The [LDS control](lds_control.py) uses the gate kernel's actual paired K16 assembly. Each workgroup loads two 128 × 64 FP8 panels once. Each wave computes 32 or 64 rows and two 16-channel fragments. It reads every operand from LDS on each pass, converts the four scale bytes per channel and issues 1,024 matrix instructions. The scales stay in registers between passes. This experiment leaves out fetching the next panels, decoding E2M1, repeated barriers, activation and routing.

All [240 compiled loops](results/local-isa.jsonl) had zero spills and no private scratch. Each reproduced two integer-valued input draws exactly. On [GPU 1](results/local-reference.jsonl), the fastest 18-sample medians were **172.84 TFLOP/s** for 32 rows per wave and **177.91 TFLOP/s** for 64. The latter used consecutive vectors and issued eight independent products together. The same schedule with the original LDS addresses reached 176.3 TFLOP/s.

On [GPU 0](results/local.jsonl), the same two sweeps reached 175.53 and 180.31 TFLOP/s. The fastest 64-row loop on each device used the consecutive vectors. The full layer must also arrange those vectors while decoding the next panel.

The [four-column loop](four_columns.py) doubles the use of each activation fragment. Each lane now holds 64, 96 or 128 running sums. The [192 compiled schedules](results/width-isa.jsonl) use 1,536 matrix instructions per wave so that every height runs an integer number of K64 iterations. All passed two exact draws without spills or private scratch. The [GPU 1 medians](results/width-reference.jsonl) peaked at 179.22 TFLOP/s for 32 rows, 178.28 for 48 and **179.76** for 64.

At 85% of the dense FP8 rate the layer would have to sustain 191.33 useful TFLOP/s on compute-limited shapes. None of these paired loops reached that rate even with both panels already on the chip. This is a result for the tested schedules. It does not set a hardware limit or change the scorecard. [A transfer test](issue_transfer.py) takes the best two-column issue order back to the full layer, including global loads, decoding and the epilogues.

### How do partial rows change the loop?

The [K16 read schedule](ordered_reads.py) takes eight bytes per lane from a single matrix step. One LDS instruction can fetch the fragments for two different rows or channels at a fixed stride. In a [48-row wave](stride_tiles.py), three 16-row groups need a paired read and a single read. A shorter final wave can omit the last read and all the matrix work that uses it.

The [16-row wave experiment](column_span.py) assigns four or eight output fragments to each wave. At 128 channels per wave, an 80-row workgroup has five waves. A sixth wave raises capacity to 96 rows. An expert with 81 routed rows then needs just one workgroup per 128 channels. For a smaller expert the additional wave still has to load its share of the operands and participate in the barriers.

The [address experiment](static_offsets.py) moves constant parts of the LDS address into instruction offsets. For K = 128 each lane can keep just one base for each of the two operands. Each successive K16 plane begins another 256 bytes from that base when all eight planes are contiguous. A paired read with 512-byte units needs two bases so that it can also address the odd planes. The CPU check compares the stores with 266,112 reconstructed read addresses, including the variants that XOR low bits of the K16 index into the lane address.

On a [short wave tile](time_tiles.py), a wave covering 16 rows and two 16-channel fragments gets only two independent matrix instructions from one K16 step. Taking two or four consecutive steps together supplies four or eight products. The scale for each product still comes from its own K16 step. The [register check](register_trace.py) follows every destination to verify the order of addition. The [boundary test](border_time.py) applies the same idea to 48-row workgroups.

The [partial-row test](partial_reads.py) leaves each column's running sums at the same register indices on every branch. For a 64-row wave the column needs 32 registers per lane. A last group of 16 rows beginning at row 32 updates only registers 16 through 23. The register check verifies that the surrounding sums stay untouched. The CPU check also enumerates 11,568 nonempty wave assignments and verifies exact coverage of every valid row.

On GPU 0 the [partial-row candidates](results/archive.csv) (`partial-check.jsonl`) improved all 17 cases in this search against their fused controls. Taking the fastest confirmed median per case, the median paired saving was **6.33%**. Those choices won 1,222 of 1,224 paired rounds across three captures per shape. For example, at M = 1,024 Inkling went from 1,531.92 to 1,351.24 µs. All 18,402 [changed-route checks](results/archive.csv) (`partial-edge.jsonl`) matched the control bit for bit. The [follow-up](partial_tune.py) uses those winners as controls while changing instruction order, staged scale reads and the placement of the two operands in LDS.

The [K32 version](partial_pairs.py) keeps those same row assignments. It reads two consecutive K16 fragments of each active operand with one LDS instruction. For example, a 64-row wave producing two column groups normally needs four activation vectors and two weight vectors for a K32 step. If only the first 16 rows are live, it reads one activation vector and both weight vectors. It updates registers 0–7 and 32–39 of the 64 running sums. In either case the two K16 steps use different scale bytes.

In the first prototype each branch packed just its active registers into a shorter vector. LLVM stopped on a register pressure assertion for seven of 44 isolated compilations, all at 48 rows. With a fixed register tuple all 44 compiled. Eight needed spills or private memory and were excluded from timing. The [archive](results/archive.csv) keeps both probes and the failed compilation log.

### What can an LDS barrier overlap?

After a workgroup stores the current panel, another wave may still be writing when the first wave finishes. The [split barrier test](barrier_loads.py) lets each wave signal after its own LDS operations drain, issue global reads for the next panel, then wait for its peers before using LDS again. The last iteration still waits even though there is nothing left to fetch. See [AMD's RDNA 4 instruction set, section 5.2](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf#page=54).

The [control-flow check](barrier_paths.py) follows both sides of branches in the compiled instructions. It rejects a second signal before the matching wait, a signal with outstanding LDS work, an LDS access inside the interval, or an exit with a pending wait. Branches on the wave execution mask or vector comparisons must reach the same next barrier. The compiler pass retains the branch targets and ordering events so the CPU audit can replay this check.

## Can the producer finish its own rows?

The [fused candidates](finish_codes.py) keep the BF16 rounding point between projections. A workgroup publishes a slice and then increments a completion counter with acquire-release ordering. Each gate/up tile has one counter per row descriptor. The last column block computes the complete dynamic FP8 scale and writes the encoded rows. Each down tile has one counter per token and output block. The last live slot reads all the weighted BF16 contributions and sums them in FP32. Initialization accounts for invalid slots and tokens with no live routes. A workgroup that arrives early can exit immediately.

The [short descriptor experiment](tail_tiles.py) launches two producers over the same worklist. Each accepts only its own range of row counts. For instance, with 128 rows per block and a cutoff at 32, only the smaller kernel executes a 27-row descriptor. Both kernels keep the same output width so a token with routes in both ranges still has just one counter per output block. A split must beat the matching single producer as well as the incumbent. The `single_control_pct` column in [comparisons.csv](comparisons.csv) reports that comparison, or the corresponding full-barrier comparison for the split barrier test.

The [GPU 1 preview](preview.csv) records two experiments on the same 20 cases. The first builds a selector from GPU 0 candidates and checks actual HIP graphs on GPU 1. Thirteen have three launches. The first prepares the routing and token quantization, the second finishes gate/up and FP8 conversion, and the third finishes down and reduction. The other seven include separate work. The columns through `changed_replays` describe this preview. The isolated stages can see different cache contents, so their times need not add to the full graph.

The second experiment takes the three fastest proposals per case and retests them against the GPU 1 controls in `held`. A change must win on the whole sample, both halves and each of three graph captures. Nineteen of 20 cases improved. Qwen3.8 at M = 1024 kept its control. For Qwen4 at M = 4096, the paired measurement went from 2,336.05 to 2,148.50 µs and won 60 of 60 pairs. The median paired saving was 8.02%. Later searches can change the final selection.

On GPU 0, [combining earlier K-loop winners with the fused epilogues](inside_commit.py) improved 18 of the 19 cases that already had a fused winner. At M = 1,024 the median paired saving was 6.70% for Inkling and 6.25% for Gemma4, each with 72 wins in 72 pairs. [Wider channel tiles](wide_commit.py) improved eight of the 19 cases against the same fused controls. These percentages use a different starting point from the GPU 1 preview. They cannot be added to its improvements.

[Replay checks](../skew.py) varied the routes at M + 1 and poisoned scratch between runs. The three-launch graphs produced identical outputs on repeated input. The unfused Qwen4 M = 1024 preset had ten replays that differed from the first output across the one-expert and one-live-slot tests. Every changed result passed the reference tolerances. The all-invalid case always returned exact zeros.

The [order check](replay_order.py) repeated the Qwen4 experiment with 1,025 tokens. In this preset the gate starts at K panel `4 * (column_block + tile) % 16`. Assignment to a tile can change when waves place their routes in a different order. With one active expert, four fixed starts cover every possible accumulation order. For each replay, match each routed row to the fixed start for its actual tile. All **295,200** intermediate rows and their BF16 down contributions matched bit for bit. For each of the four fixed starts the output stayed identical even as the route list changed. The [original comparison](order_control.py) also times fixed orders against the rotating one.

[The descriptor order test](row_ranges.py) keeps both projection tiles fixed and changes when different experts visit early and late parts of their route lists. A prefix sum gives each expert a disjoint span inside each group. With one descriptor for both projections they share the reordered list. Otherwise the gate descriptors keep their original order.

[Column traversal](finish_order.py) changes which down workgroups reach their counters close together. The order must still cover each combination of descriptor and column exactly once. The CPU audit checks 4,576 grids, including widths that do not divide the number of descriptors. [Column reads](column_pairs.py) use the BF16 pairs (1, 0) and (0, 1) to select adjacent output channels while retaining the order of the sum over slots.

### Where should the producer put the FP8 rows?

Suppose the down projection reads a 512-byte activation row 64 bytes at a time. The same part of the next row is 512 bytes away in a row-major array. A producer can instead write bytes 0–63 of every row consecutively, then bytes 64–127 of every row and so on. For R rows, byte k of row r goes to this location.

```text
offset = (floor(k / 64) × R + r) × 64 + k mod 64
```

For 64 rows, byte 80 of row 3 goes to byte 4,304. A 16-byte read there consumes the two 8-byte vectors written at 4,304 and 4,312. The matrix instructions still use the same values and scales. The gate producer writes the FP8 vectors only after it has the BF16 peak for the entire row. A second option changes the token converter's writes in the same way, independently of the intermediate.

The [address test](producer_slabs.py) checks 5,453,760 vector placements. It includes the two K permutations, rotated intervals and a layout that groups 16 rows at a time. A short final group uses only its live rows. The experiment reuses the existing activation buffers and leaves all checkpoint bytes in place.

The [merged worklist test](merged_slabs.py) makes the same token layout available to a kernel that builds the worklists and converts the input, including cases where both projections have separate output stages. A pinned preset can also run above its worklist row limit. In that case the separate conversion must write exactly the same layout. The [next sweep](combined_issue.py) checks how the two-step matrix loop performs with those buffers and different tile sizes.

### Does the multiplication order matter?

The [row multiplier test](row_factors.py) moved the product of the expert factor and the activation scale ahead of the final multiplication by the gate result. On Gemma4 at M = 8,192, replaying a graph with repeated expert IDs exposed 13 out-of-tolerance values in 23,068,672 output elements. All 15 failures used the same gate multiplication order. They persisted across three BF16 rounding implementations. The [revised search](factor_order.py) excludes that order for every shape and keeps the same tolerances. Both sets of replays are in the [experiment inventory](studies.csv).

The [workgroup order test](finish_order.py) exposed a second failure on the same replay. This time only the starting panel for the gate accumulation changed. With K = 2,816 and BK = 128, descriptor t started at panel `(8 × t) mod 22` and wrapped at the end of the row. The largest error was 0.0126953125. The run stopped before timing. [The follow-up](fixed_visit.py) keeps the original K starting rules for both projections and tests the order in which the grid visits output tiles.

### Why repeat the capture?

For Gemma4 at M = 8,192, a reduction on another stream made the same plan appear unusually fast or slow across captures. [This control](reduction_order.py) rotates seven plans through all seven positions in the capture order. Each position gets six captures of 12 timed replays on GPU 1. The plans share the inputs, output and compatible scratch. Take one median per capture, then compare all 42 medians per plan.

| Plan | Single stream, µs | Two streams, µs | Single stream span | Two-stream span |
| --- | ---: | ---: | ---: | ---: |
| `adjacent` | 7,424 | 7,467 | 3.72% | 13.20% |
| `rescaled` | 7,308 | 7,373 | 2.96% | 13.08% |
| `reordered` | 7,169 | 7,195 | 4.35% | 13.69% |

Each pair uses the same projection kernels and 11 output windows. The span measures the increase from the fastest capture to the slowest. The [fused plan](reduction_order.csv) takes **6,533 µs** at the median and 6,625 µs at P90, with a 3.79% span. Even its slowest capture beat the fastest capture of any windowed plan. The 8.9% decrease from the best windowed median measures the whole plan. The fused plan also changes the projection tiles, so this comparison cannot assign the entire saving to the reduction.

## Crossing the bandwidth threshold

Two cases have about 32 to 40 routes per expert. The [search on GPU 0](results/archive.csv) (`boundary-check.jsonl`) paired the most promising gate and down kernels. The [retest on GPU 1](boundary.csv) compares the proposals with that card's `rescaled` selector. Both winners use 48 rows per descriptor and 16 per wave, with a K panel of 128. They read ordinary checkpoint bytes.

| Model | M | Control, µs | Selected, µs | P90, µs | Median roof | Pairs won | Rounds at 85% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 1,024 | 867.56 | 792.49 | 793.97 | 92.15% | 144/144 | 144/144 |
| Qwen3.8 | 2,048 | 2,749.48 | 2,659.16 | 2,673.83 | 85.50% | 144/144 | 132/144 |

The 85% budget for Qwen3.8 is 2,674.95 µs. A consistent win against the control can still miss that budget on individual runs. These results cover three captures of 48 interleaved rounds each. [The next set of tiles](medium_tiles.py) tests the scale bank and the weight layout on cases with 64–80 routes per expert. The final lesson comparison repeats the full grid independently.

### Can two K16 steps help at this boundary?

The [short-wave sweep](border_time.py) holds 16 rows and 32 output channels per wave for down. Two K16 steps make four independent matrix products available together. Keep two distinct scales and add the products in their original order. For the fastest passing plans, the gate, the reduction, the number of output windows and the tile dimensions stayed the same. The down kernel also changed register grouping and instruction order.

In [three captures per case on GPU 0](results/archive.csv) (`tempo2-check.jsonl`), Qwen4 at M = 1,024 went from 799.07 to 796.77 µs, winning 71 of 72 pairs. Qwen3.8 at M = 2,048 went from 2,690.45 to 2,658.96 µs, winning all 72. These comparisons qualify the two plans for retesting on GPU 1. The table above uses GPU 1 throughout.

### Can a smaller panel cover more routes?

At 64 routes per expert on average, many experts have a few rows left after the first 64. A second row tile can read the same weights again. The [narrower tile experiment](half_width.py) trades some reuse of the activation panel for room to handle these extra rows.

For example, with 16 rows per wave and 32 output channels per wave, an 80 × 128 tile uses 20 waves. Reducing the width to 64 channels takes ten waves. Gate/up splits that width into 32 pairs. A K256 stage now needs (80 + 64) × 256 = 36,864 bytes of shared memory for the expanded operands. Each weight row supplies 128 packed bytes. The downside is twice as many workgroups across the output, each reading the activation tile. The [offline inspection](results/archive.csv) (`halfwidth-isa.jsonl`) eliminated 49 of 668 specializations before timing.

## How a proposal is checked

[Compile the projection variants](preflight.py) and inspect the emitted instructions. Exclude variants with spills or private scratch before [timing the complete layer](screen_candidates.py). Then [repeat the strongest proposals](check_stages.py) across independent captures. The current kernel uses the same stream arrangement as each challenger. A change in the final reduction schedule gets a separate schedule-only control. [The summary](comparisons.csv) identifies the fastest confirmed proposal for each case and study. When every proposal loses, the row shows the fastest rejected one with `confirmed=0`. These are per-case results and do not qualify an entire lesson.

| Question | Search |
| --- | --- |
| Can an exact exponent change move work outside the K loop? | [Weight codes and expert factor](scale_expert.py), [LDS scale representation](scale_lds.py) |
| Can a CTA finish an activation or a token as its last fragment arrives? | [Gate and down completion](drain_sweep.py), [BF16 pair reduction](pair_sum.py), [row batching](late_rows.py), [fused tile search](commit_shapes.py) |
| How many fragments should each wave compute on a partial expert? | [Row distribution](redistribute.py), [uneven waves](uneven.py), [three or four fragments per wave](large_rows.py), [fixed loop heights](fixed_loop.py) |
| Which operand should be read first? | [Prefetch distance](lead.py), [expert start](expert_start.py), [LDS read grouping](groups.py) |
| Can a lane own consecutive output channels? | [Channel assignment](channel_pairs.py), [shared memory planes](lds_planes.py) |
| Do larger groups of matrix instructions improve scale throughput? | [Four or eight independent products](pulses.py), [paired LDS reads](packed_reads.py), [consecutive K16 steps](k_pairs.py), [rotating operand registers](rotating_pairs.py), [register lifetimes](register_trace.py) |
| How much output work can a row share? | [Broadcast scale and router products](row_factors.py), [reduce adjacent channels](column_sum.py) |
| Do the gains survive at the memory to compute transition? | [Two geometries](threshold.py), [combined proposals](cross_threshold.py) |
| Can the same reductions help short calls? | [BF16 maximum and channel sums in subgroups](subgroup_tree.py) |

## Reproduce the checks

Run from the repository root. The CPU audit verifies source hashes, route counts, the number of rotating checkpoints, reference errors, paired decisions and conversion costs. It reads the two archives without changing either directory.

```bash
e=experiments/nvfp4-moe-rdna4
p=$e/prefill
export PYTHONPATH="$PWD/$e:$PWD/$e/search:$PWD/$p"
export FLYDSL_GPU_ARCH=gfx1201
scratch=$(mktemp -d)
pixi run --frozen python "$p/ledger.py" --write "$scratch/studies.csv"
pixi run --frozen python "$p/outcomes.py" --out "$scratch"
pixi run --frozen python "$p/preview.py" --out "$scratch"
pixi run --frozen python "$p/reduction_order.py" --out "$scratch"
for name in studies layouts comparisons preview boundary reduction_order packets; do
    diff -u "$p/$name.csv" "$scratch/$name.csv"
done
```

For a new GPU run, unpack the exact search source and baseline into separate directories. The following pair repeats the comparison of the two recoded layouts. Run benchmarks one at a time on an idle device. The new files stay under the temporary directory.

```bash
pixi run --frozen python "$e/records.py" "$scratch/main"
pixi run --frozen python "$e/records.py" "$scratch/second" --directory "$p/results"
ROCR_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 pixi run --frozen python "$p/replay_order.py" \
    "$scratch/second/prototypes/finalfold" "$scratch/replay.jsonl"
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
for name in contiguous prepared; do
    flags=()
    if [ "$name" = contiguous ]; then flags+=(--no-panels); fi
    pixi run --frozen python "$p/locked_layout.py" \
        "$scratch/second/prototypes/recode.py" "$scratch/main/results/issued.jsonl" \
        "$p/results/fixed.jsonl" "$scratch/$name.jsonl" \
        --code 5 --fast-copy --fresh --offset 1301 "${flags[@]}"
done
pixi run --frozen python "$p/locked_layout.py" \
    "$scratch/second/prototypes/recode.py" "$scratch/main/results/issued.jsonl" \
    "$p/results/fixed.jsonl" "$scratch/isolated.jsonl" \
    --code 5 --fast-copy --same-code --offset 1723
```

To reproduce the register experiment, first collect the ISA on the CPU, then use the same file as the input to the timing run.

```bash
pixi run --frozen python "$p/issue_budget.py" "$scratch/isa.jsonl"
loops="$scratch/second/prototypes/vector_planes.py"
pixi run --frozen python "$p/lds_control.py" "$loops" "$scratch/local-isa.jsonl"
export PYTHONPATH="$PYTHONPATH:$scratch/second/prototypes"
wide="$scratch/second/prototypes/fourwide.py"
pixi run --frozen python -m width_probe "$wide" "$scratch/width-isa.jsonl"
ROCR_VISIBLE_DEVICES=1 pixi run --frozen python -m width_probe "$wide" \
    "$scratch/width-reference.jsonl" --isa "$scratch/width-isa.jsonl"
for gpu in 0 1; do
    ROCR_VISIBLE_DEVICES=$gpu pixi run --frozen python "$p/issue_budget.py" \
        "$scratch/times-$gpu.jsonl" --isa "$scratch/isa.jsonl"
    ROCR_VISIBLE_DEVICES=$gpu pixi run --frozen python "$p/lds_control.py" \
        "$loops" "$scratch/local-$gpu.jsonl" --isa "$scratch/local-isa.jsonl"
done
```
