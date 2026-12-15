"""Retune full and column-sized WMMA partials on the same down projections."""

import csv
import os
import sys
import tempfile
from pathlib import Path

from reproduce import ROOT, build


def candidates(kernel):
    for height, width, wm, wn in (
        (256, 128, 4, 2),
        (128, 128, 2, 2),
        (128, 256, 2, 4),
    ):
        for stage, unroll, traversal, swizzle, paired, buffers in (
            (64, 1, 1, True, True, 1),
            (64, 1, 1, False, True, 1),
            (64, 1, 4, False, True, 1),
            (64, 1, 4, True, True, 1),
            (64, 2, 4, False, True, 1),
            (64, 1, 1, False, False, 1),
            (32, 2, 4, False, False, 1),
            (32, 2, 4, False, False, 2),
        ):
            label = f"{height}x{width}_k{stage}_u{unroll}_t{traversal}_s{int(swizzle)}_p{int(paired)}_b{buffers}"
            yield (
                label,
                kernel.NvFp4GemmConfig(
                    height,
                    width,
                    stage,
                    wm,
                    wn,
                    traversal,
                    k_unroll=unroll,
                    left_in_registers=False,
                    b_lds_mode="padding_swizzle" if swizzle else "padding",
                    paired_weight_loads=paired,
                    lds_buffers=buffers,
                ),
            )


def run(folder):
    build(folder)
    source = (folder / "single.py").read_text()
    start = source.index("    narrow = (")
    stop = source.index("    partial = fx.make_fragment_like", start)
    for name, flag in (("full_tile", False), ("one_column", True)):
        variant = source[:start] + f"    narrow = {flag}\n" + source[stop:]
        (folder / f"{name}.py").write_text(
            variant.replace("_wmma_single", f"_wmma_{name}")
        )
    sys.path.insert(0, str(folder))
    dump = folder / "dump"
    dump.mkdir()
    os.environ.update(
        FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
    )
    import full_tile
    import one_column
    import single
    import torch
    from screen import compare

    torch.set_num_threads(4)
    n, k = 5120, 17408
    cache = {}
    configs = {"solution": single.PRESETS[4096, n, k]}
    kernels = {"solution": single}
    for tag, kernel in (("full", full_tile), ("column", one_column)):
        for label, config in candidates(kernel):
            key = f"{tag}_{label}"
            configs[key] = config
            kernels[key] = kernel
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / "results/column_sweep.csv").open("w") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=[], lineterminator="\n")
        compare(kernels, dump, 4096, n, k, 809, cache, writer, f, configs)
        with Path(f.name).open() as results:
            rows = [row for row in csv.DictReader(results) if row["prepared"]]
        selected = {"solution"}
        for tag in ("full", "column"):
            group = [row for row in rows if row["variant"].startswith(tag + "_")]
            for metric in ("prepared", "raw"):
                for row in sorted(group, key=lambda row: float(row[metric]))[:2]:
                    label = row["variant"].split("_", 1)[1]
                    selected.update(("full_" + label, "column_" + label))
        finalists = {
            name: kernel for name, kernel in kernels.items() if name in selected
        }
        for m in (4096, 8192):
            for seed in (41, 307, 929):
                compare(finalists, dump, m, n, k, seed, cache, writer, f, configs)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
