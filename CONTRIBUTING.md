# Extending these notes

Write every README as a standalone teaching document for a public reader. Introduce the concept, walk through a concrete example, and connect each diagram to the code that follows. Avoid replies to prior feedback, references to a private discussion, and editing-history claims such as exercises having been reset.

Keep each lesson focused on one question. Start with intuition, trace one small example, then explain one common confusion. Finish with a revision question and a collapsible answer.

Use the same program structure in every practice and solution:

- Define a descriptive, private `@flyc.kernel` at module scope, such as `_matmul_bf16` or `_copy_tile`. Pass tunable values as explicit `fx.Constexpr` arguments.
- Put the native `.launch(...)` in a private `@flyc.jit` bridge named `_launch_<operation>`.
- Expose one Python launcher named for the operation, such as `matmul_bf16(a, b, out=None, config=None)` or `copy_tile(source, out=None)`, with optional arguments passed by keyword. It validates dtype, shape, layout, and configuration, allocates output when omitted, and returns it. Unsupported inputs raise a specific error; do not fall back to Torch.
- Keep `solve()` as the independent checker. Infer sizes in the public launcher rather than asking callers to repeat dimensions already present in tensors. Layout-only lessons retain their fixed coordinate-domain APIs.
- Keep the inputs, expected results, and assertions in each practice and solution. Each script must run when copied by itself outside the repository. Benchmark and tuning scripts can import the implementation they measure.
- Print the complete tuning report as JSON to stdout and send progress to stderr. Save a report with shell redirection when needed.
- Allocate partials and counters only for Split-K configurations that need them. Cache scratch separately by config, shape, device, stream, and graph capture; keep guards and counter-reset checks in the checker. Do not hide kernels in `build` factories or expose `run`/`launch_for` aliases.

Run `pixi run python tools/check_lesson_style.py --gpu --practices --output /tmp/lesson-style-check` and `pixi run gpu-check` when changing this structure. Preserve existing learner edits and unfinished expressions; temporary completed copies provide practice validation.

Edit BF16 matmul workload presets in the lesson's `configs/` directory. Put shared rows in `default.csv` and architecture-specific rows in `<gfx>_config.csv`, for example `gfx1201_config.csv`. Use one row per exact shape with columns `m,n,k` followed by every field in that lesson's `Config` in declaration order. Run `python3 tools/sync_matmul_configs.py` to regenerate both standalone scripts. Use `--check` to check for drift without writing. The course style checker runs the same check.

- Preserve the coordinate/offset distinction and show parentheses explicitly.
- Use `math.ceil(a / b)` for host-side integer round-up and `//` for floor division in Python and FlyDSL. In FlyDSL kernels and launches, use `fx.ceildiv` for integer round-up. When a round-up of compile-time constants feeds a Python shape or range, extract the static result with `.value`.
- Use exact diagrams with readable labels; keep the drawing source in `tools/`.
- Use native FlyDSL operations in lessons; do not add a Python layout interpreter. Run `pixi run gpu-check` and record the FlyDSL version and target GPU. Use thread-dependent coordinates to check the whole small domain.
- Link to the relevant upstream source. Mark API patterns, pseudocode, and runnable programs clearly.
- Update the roadmap when a new lesson is completed.

For assisted lesson authoring, use the repository's [create-flydsl-lesson skill](.agents/skills/create-flydsl-lesson/SKILL.md). It connects the teaching style to the exercise, diagram, navigation, and validation requirements. In Codex, include the skill name with the topic, for example:

```text
$create-flydsl-lesson Add a lesson on shared-memory staging after the current GPU sequence.
```

The skill lives under `.agents/skills/`, the [repository skill location documented by OpenAI](https://developers.openai.com/codex/skills/#where-to-save-skills).

To regenerate diagrams, install Pillow in your preferred Python environment, then run:

```bash
python3 tools/draw_diagrams.py
python3 tools/draw_divide_comparison.py
python3 tools/draw_thread_value_layouts.py
python3 tools/draw_lesson_visuals.py
python3 tools/draw_matmul_lessons.py
python3 tools/draw_projection_lessons.py
python3 tools/draw_grouped_traversal.py
python3 tools/draw_split_k.py
python3 tools/draw_skinny_lessons.py
python3 tools/draw_operand_paths.py
python3 tools/draw_edge_safety.py
python3 tools/draw_targeted_guards.py
python3 tools/draw_edge_load_widths.py
python3 tools/draw_mxfp4_lesson.py
python3 tools/draw_mxfp8_lesson.py
python3 tools/draw_fp8_w8a16.py
python3 tools/draw_nvfp4_lesson.py
python3 tools/draw_bf16_moe.py
python3 tools/draw_expert_ownership.py
python3 tools/draw_attention_lessons.py
python3 tools/draw_expert_format.py
python3 tools/draw_nvfp4_moe.py
python3 tools/draw_nvfp4_moe_results.py
python3 tools/draw_moe_dispatch.py
python3 tools/animate_matmul_tuning.py
```

The video generator also requires FFmpeg with the libx264 encoder; pass `--ffmpeg PATH` to select a full FFmpeg build. It writes a chaptered MP4 with keyframes at every visual step for scrubbing.

The lesson-specific generators reuse the drawing helpers in `tools/`. `draw_lesson_visuals.py` covers coordinates, divide selections, block windows, copies, fragments, tails, launches, and copy widths.

Store diagrams under `assets/<section>/<lesson>/`, mirroring the `lessons/` hierarchy, including the four divide tutorial subfolders. Keep each SVG beside its matching PNG preview. Shared figures stay with the lesson that introduces them; other pages link to that same asset. See the [asset directory guide](assets/README.md) for the structure. Generators create their destination folders automatically.

The lessons embed SVGs; PNG copies are included for convenient previews. The numerical walkthrough requires the pinned FlyDSL/ROCm GPU environment. Keep practice TODOs unfinished and solutions runnable.

For new kernels, present data views before ownership and access: create or reuse views, select the work, assign ownership, then load/compute/store. Follow the [kernel naming guide](KERNEL_NAMING.md) for intermediate views, tiles and register fragments. Give each view a name before passing it to a partition operation. Reuse an incoming layout when it already fits. Keep layout-only exercises focused on mappings and keep broad equivalence checks separate from the first access example. Explain coordinate tensors explicitly as index-only views. Keep practice TODO names and README instructions aligned.

Archived research figures can be regenerated separately with `python3 experiments/wave-local-prefetch/draw_figures.py` and `python3 experiments/wave-specialization/draw_figures.py`. Their native sources and raw result snapshots retain the original experiments.

Name copy ownership for its role. A plan shared by global-to-register loads and register-to-LDS stores uses `staging_thread_layout`, `staging_value_layout`, `staging_copy_tile`, `staging_copy_tv`, `staging_copy_plan`, and `thread_staging_copy`. Prefix operand-specific plans with `a_` or `b_`, as in `a_staging_thread_layout` and `a_thread_staging_copy`. Use `a_staging_fragment` / `b_staging_fragment` for temporary registers, `a_global_source` / `b_global_source` for global partitions, and `a_lds_destination` / `b_lds_destination` for LDS partitions. Name operand-consumption plans `a_lds2reg_copy_plan` / `b_lds2reg_copy_plan`; a thread slice uses `a_lds2reg_thread_copy` / `b_lds2reg_thread_copy`. Keep these identifiers consistent in solutions, practice TODOs, and README examples.

For matmul, use `a`, `b`, and `c` for the operands and result in kernels and examples. Use `a_`, `b_`, and `c_` for their views and fragments, and `c_accum` for an FP32 accumulator. For MXFP4, use `b_packed` and `b_scales` for the packed weights and scale bytes. Continue to pass a caller-supplied result buffer with `out=`.
