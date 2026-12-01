# Lesson authoring patterns

Use this reference for worked examples, native GPU exercises, and figures. Repository paths in this reference are relative to the repository root.

## Plan the walkthrough before drafting

Choose a learning question that has an observable answer, such as “How does a block select its own window?” Choose one small example, then write down:

| Item | Example for block selection |
| --- | --- |
| Existing data | 32 values with `source[i] = 100 + i` |
| Work division | Four windows of eight values |
| Launch | Four blocks, eight threads per block |
| Trace | Block 2, thread 3 |
| Mapping | Base offset 16, local coordinate 3, original offset 19 |
| Actual read | Value 119 |
| Common confusion | Adding the selected view's base offset twice |
| Checker | Compare the complete copied vector, then return one tile as the checkpoint |

Use these facts consistently in the diagram, prose, kernel, and host checker. The small trace explains the operation; the complete check establishes that the other positions work too.

## Narrate the walkthrough

Use natural teaching prose: “Follow thread 2. Its local coordinate is `(1,2)`, so the relative offset is 10. The selected view already carries base offset 20, giving original offset 30.” Avoid reply-style openings such as “Yes, exactly,” and references such as “as discussed earlier” when they rely on a private conversation. Public links to preceding lessons provide the necessary context.

A diagram caption should explain how to read it: “Read the gold window first. The cells show original storage offsets; selecting the window preserves the row stride of 8.” Repeating the image title adds little guidance.

Explain one common point of confusion through the trace. For example, show how slicing retains the original row stride by calculating the first offset in the second row. Label conceptual pseudocode, API fragments, and complete runnable examples. Use a small variation for the revision question and put the answer in `<details><summary>Answer</summary>`, with blank lines around its Markdown content.

## Explain where the gains come from

Connect the changed code path to the work it removes or the resource it saves. Name the resulting cost, such as extra live registers or wider traffic. Separate instruction or resource evidence from timing and identify a proposed explanation as an inference when the measurements do not isolate it.

Put a compact result in the teaching README and link the full report. Give exact shapes and the tested device. When both measurements exist, show the matched comparison that isolates the change and the separately tuned comparison that informs defaults. Include a case where the change loses or ties when available. Describe the verified winner for each workload and keep experimental settings tunable.

## Program contract

Use `flydsl.compiler as flyc`, `flydsl.expr as fx`, and PyTorch host allocation. ROCm PyTorch uses `device="cuda"` here. Check unfamiliar APIs against the installed FlyDSL source.

Use the same integer division in code and walkthrough snippets. Use `math.ceil(a / b)` for host-side round-up, `fx.ceildiv` for round-up in kernels and launch bridges, and `//` for floor division in both. Read `.value` from a static `fx.ceildiv` result when Python needs an integer for a shape or range.

Pass tunable values as explicit `fx.Constexpr` arguments. Use `matmul_bf16` for BF16 matrix products and descriptive operation names for other lessons. Raise specific errors for unsupported calls and use native FlyDSL for the operation. Allocate Split-K partials and counters only for `split_k > 1`, with separate scratch per config, shape, device, stream, and graph capture. Keep benchmarks separate from correctness checks.

Keep practice and solution independent. Supply incidental mechanics such as the structured GPU branch when the learning objective is the condition it tests. Use focused lint suppression only for unused variables introduced by the unfinished scaffold.

## Explain memory views and ownership

- Name intermediate views and reuse input views whose layouts already fit. Keep `slice → flat_divide → slice` explicit when it shows how a block tile becomes a wave group's view. Use the same steps for data and coordinate views so readers can compare the selected axes.
- Explain each map's direction. Some exercises invert a compact coordinate-to-thread layout with `idx2crd`. A thread/value layout maps `(thread_id, value_id)` to tile positions. Show the tile shape and thread/value domain explicitly.
- Show the selected view's base and relative offsets separately. A memory view carries its base after slicing. A coordinate-only view yields indices, and padding its domain leaves the input allocation size unchanged. Fragment allocation leaves its values uninitialized until a load, fill, or store writes them.
- For grouped traversal, assign disjoint block-ID ranges to full groups and the tail. Subtract the first tail ID before decoding with the tail's actual row count. Five tile rows, two columns, two K splits, and a group width of three give full IDs 0–11 and tail IDs 12–19. Also check a later full group and a tail after multiple full groups.
- For Split-K loads, clear both staging destinations, then guard both loads with one stage-exists check in `load_stage`. Keep row and vector-width bounds in the copy helper so output stores can reuse it. Empty stages publish zeros and partial stages mask individual accesses. Use a GPU runtime branch for runtime predicates.

### Copy atoms and lane ownership

For a tiled buffer load, wrap the matching global view with `fx.rocdl.make_buffer_tensor`. Create the transfer atom with `fx.make_copy_atom` and describe lane ownership with `fx.make_tiled_copy`. Select the lane with `get_slice`, partition the tile with `partition_S`, and use `fx.copy` to load its register fragment. For a tiled store, use `partition_D` on the destination.

In fused MXFP4 staging, a `BufferCopy32b` atom over `fx.Uint8` loads four adjacent packed bytes for eight K weights in one channel. A `BufferCopy8b` atom loads the E8M0 scale shared by 32 weights. This replaces the old sequence of extracting a resource with `fx.rocdl.get_buffer_rsrc`, computing a byte offset, and calling `fx.rocdl.raw_ptr_buffer_load`. Keep edge handling on the tiled copy. Apply the same rule to stores and avoid `fx.rocdl.raw_ptr_buffer_store`.

## Checks by lesson type

| Type | Checks that establish the lesson's claim |
| --- | --- |
| Layout-only | Evaluate every small-domain coordinate using thread-dependent inputs. Check the ordered mapping, not just the set of reached offsets. |
| Composition | Check intermediate logical indices as well as final offsets when the distinction matters. Use the original layout's logical size for bounds. |
| Coalescing | Compare corresponding scalar logical positions before and after simplification; the tuple coordinate structure may change. |
| Divide/slice | Fix explicit tile coordinates, preserve the selected view's base and strides, and verify actual loaded values. Compare corresponding named coordinates across variants, since equal scalars can differ. |
| Ownership | Verify each thread's complete value list and coverage/uniqueness for the regular plans being taught. Distinguish slot counts from physical placement. |
| Copy/fragment | Compare the complete destination with an independent host reference. Distinguish fragment allocation from initialization and loading. |
| Tails | Use exact-sized inputs and test tile boundaries as well as a partial tile. Guard both reads and writes per value; output sentinels check stray writes but do not prove read safety. |
| Measurement | Validate both variants, compile and warm up before timing, hold ownership/input size constant, record the timing method and GPU/version, and inspect generated instructions before claiming an instruction-level change. |

Do not claim that all static layout algebra runs as runtime GPU arithmetic: the compiler may fold it. Keep runtime thread coordinates so the checker still exercises the complete example.

## Diagram mechanics

The generators in `tools/` save SVG/PNG pairs under paths relative to `assets/`. For example, a lesson-specific generator can reuse the existing helper like this:

```python
from draw_divide_comparison import COLORS, Figure

fig = Figure(260, "A shape gives four logical positions")
fig.text(32, 70, "Cells show logical coordinates q for shape 4.")
for q in range(4):
    fig.cell(32 + q * 110, 125, q, COLORS[0], 100)
fig.text(32, 205, "Strides determine which offsets these coordinates will reach.")
# Save to assets/<section>/<lesson>/<diagram-name>, supplying a concrete path.
```

Choose the actual lesson path in `fig.save(...)` before running the generator. Keep drawing code under `tools/`, where imports from the existing helpers work when launched as `python3 tools/<generator>.py`. Existing helpers create the destination directories. Use readable labels and text that also survives the PNG font choice; inspect both labels and arrow directions after rendering.

SVGs are the embedded artifacts and PNGs are convenient previews. Keep each pair in the same lesson folder, retain shared figures at their introducing lesson, and update generator commands in `CONTRIBUTING.md` when adding a new entry point.
