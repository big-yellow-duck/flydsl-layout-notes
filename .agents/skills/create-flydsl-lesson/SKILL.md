---
name: create-flydsl-lesson
description: Create or extend FlyDSL lessons in this repository with numbered lesson directories, illustrated README walkthroughs, and runnable practice and solution scripts.
---

# Create a FlyDSL lesson

Teach one concept through a small worked example. Use the same inputs, names, and expected result in the README, diagrams, practice, and solution.

## Set up the lesson directory

Resolve these paths from the repository root.

```text
lessons/<section>/
  README.md                  # Section index
  <number>-<topic>/
    README.md                # Lesson walkthrough and practice guide
    practice.py              # Runnable starter with numbered TODOs
    solution.py              # Worked implementation with correctness checks

assets/<section>/<number>-<topic>/
  <diagram-name>.svg         # Embedded in the lesson README
  <diagram-name>.png         # Matching preview
```

Use a two-digit sequence number and a short lowercase, hyphenated topic slug, such as `03-register-lut`. Assign the next available number when appending to a sequence and preserve existing lesson paths. For a group of lessons, put each exercise in `lessons/<section>/<number>-<group>/<number>-<topic>/` and use the group’s `README.md` as its index. Mirror any nested lesson path under `assets/`.

## Write the README guide

1. **Introduce the concept.** Use a title that names what the reader will learn. Explain why the operation is needed and link to any prerequisites.
2. **Set up a concrete example.** Give the input values, shapes, layouts, and launch dimensions that the reader needs. Identify the coordinate, thread, or block to follow.
3. **Walk through the operation.** Follow that example from inputs to the result with short FlyDSL snippets and diagrams beside the steps they explain. For memory operations, introduce views before work selection and ownership, then show loads, computation, and stores. Label coordinates, offsets, units, and values explicitly.
4. **Guide the practice.** List each numbered TODO in code order using its exact variable name. Explain what to compute, what the scaffold supplies, the expected checkpoint, and what the checker covers. Link `practice.py` and `solution.py` and give commands for both from the repository root.
5. **Help the reader review and continue.** Include one revision question with a collapsible answer, links to relevant upstream sources, and previous, next, and parent links where applicable.

Use the [worked example and diagram guidance](references/authoring-patterns.md) for numerical traces and figures. Keep figure generators in `tools/`, regenerate the SVG/PNG pairs, and inspect the rendered labels against the walkthrough. For performance lessons, include the tested workload, baseline, device, measured gain, and any measured trade-offs. [Performance walkthrough guidance](references/authoring-patterns.md#explain-where-the-gains-come-from)

For performance claims, start every variant from the same original input tensors and time through the final output. In a fused-kernel lesson, perform required repacking, transposes, padding, scale conversion, and other layout preparation inside the timed kernel. Reserve separately prepared inputs for illustrations. If a comparison uses a separate preparation pass, capture it on every replay of the timed graph and label the result as a multi-kernel baseline. A timing that starts from preprocessed inputs cannot establish a lesson speedup.

## Build the solution and practice

Write `solution.py` first. Define a private module-level `@flyc.kernel` named `_<operation>`, a private `@flyc.jit` bridge named `_launch_<operation>`, and one public Python launcher named for the operation. The public launcher validates inputs, infers dimensions, allocates output when omitted, and returns it. In `solve()`, supply fixtures, synchronize, check the complete example against an independent reference, and return a readable checkpoint.

Define each operand’s initial global-memory view with the exact rank, axis order, extents, and element strides of the tensor passed to the kernel. Reuse the incoming view when its layout already supplies that information. For example, checkpoint MXFP4 weights and scales arrive as `(N, K // 2)` and `(N, K // 32)`. Derive tile, lane, or transposed views from the matching global view and show the coordinate mapping where the access changes.

Use `fx.copy` with standard copy atoms for lesson data transfers. Choose `fx.UniversalCopy*` for ordinary view-to-view copies and `fx.rocdl.BufferCopy*` for buffer-backed loads and stores. Raw-pointer buffer loads and stores are prohibited in lesson code. [Copy atoms and lane ownership](references/authoring-patterns.md#copy-atoms-and-lane-ownership)

Derive `practice.py` from the solution. Replace the expressions that teach the concept with numbered TODOs, leaving the launch, fixtures, stores, and checker supplied. Each script includes its own implementation and runs independently.

```python
# TODO 1. Fill in element_offset. See the lesson README.
element_offset = None
if element_offset is None:
    raise NotImplementedError("Fill in element_offset.")
```

Keep the TODO assignment and guard together. Use the same assignment target in the solution so the style checker can fill the starter in a temporary copy. Leave the repository starter unfinished and preserve existing learner edits. The starter reports `Practice not finished: ...` until filled. Completed exercises report `Exercise passed: ...` with the checkpoint.

Use the environment pinned in `pixi.toml` and `pixi.lock`. Follow the [repository conventions](../../../CONTRIBUTING.md) for launchers, naming, and integer division. See the [native exercise guidance](references/authoring-patterns.md#program-contract) for implementation details and the [checks by lesson type](references/authoring-patterns.md#checks-by-lesson-type) for fixtures and assertions.

### Configure BF16 matmul lessons

Keep shared presets in the lesson's `configs/default.csv` and architecture-specific presets in `configs/<gfx>_config.csv`. Use one row per exact shape, with columns `m,n,k` followed by every field in the lesson's `Config` in declaration order. Keep architectures in the same lesson when they share a kernel implementation. Split the lessons when an architecture requires a materially different kernel body. [Contributor workflow](../../../CONTRIBUTING.md)

Use the same config selection in the launcher, CLI, and tuning tools. An explicit `config=` wins. Otherwise, select the exact `(M,N,K)` preset for the input GPU's architecture, then the shared shape preset, then the lesson's general fallback if it supports unlisted shapes.

Edit the CSVs and run `python3 tools/sync_matmul_configs.py` from the repository root to embed the tables in both scripts. Run it again with `--check` to catch stale tables. Copy the solution, unfinished starter, and temporarily completed practice one at a time outside the repository and run each in the project environment to verify that the generated presets work without the CSVs.

## Link and verify the lesson

Update the section index, affected previous and next links, and course overview and roadmap where the learning path changes. Update the cheatsheet for new operations and record sources and the tested FlyDSL version and GPU target in `SOURCES.md`.

Run from the repository root with the actual lesson path.

```bash
pixi run python lessons/<section>/<number>-<topic>/solution.py
pixi run python lessons/<section>/<number>-<topic>/practice.py
pixi run python tools/check_lesson_style.py --practices
pixi run gpu-check
```

Confirm the solution passes and the starter reports the unfinished TODO. The style checker tests temporary practice completions. The GPU walkthrough discovers `solution.py` recursively. Check README links, inspect regenerated figures, run targeted Ruff checks for changed Python files, and run `git diff --check`. Report which GPU checks ran and which remain unverified.
