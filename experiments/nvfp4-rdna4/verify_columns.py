"""Compare the original single-pass kernel and the column-only lesson presets."""

import argparse
import csv
import os
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from reproduce import ROOT, build, original_wmma


def candidates(kernel):
    """Compare A placement, depth, unroll and traversal at M=128."""
    c = kernel.NvFp4GemmConfig
    for size in (64, 128):
        for depth, reg in ((32, False), (64, True), (64, False)):
            if size == 128 and (depth == 32 or reg):
                continue
            for unroll in (1, 2):
                for traversal in (1, 4):
                    label = f"{size}_k{depth}_reg{int(reg)}_u{unroll}_t{traversal}"
                    yield (
                        label,
                        c(
                            size,
                            size,
                            depth,
                            2,
                            2,
                            traversal,
                            k_unroll=unroll,
                            left_in_registers=reg,
                            paired_weight_loads=depth == 64,
                        ),
                    )


def finalists(path, n):
    """Keep the best two schedules per metric and both controls."""
    with path.open() as results:
        rows = [
            row
            for row in csv.DictReader(results)
            if row["prepared"]
            and int(row["n"]) == n
            and row["seed"] == "911"
            and row["variant"] not in ("solution", "stages")
        ]
    keep = {"solution", "columns"}
    for metric in ("prepared", "raw"):
        keep.update(
            row["variant"]
            for row in sorted(rows, key=lambda row: float(row[metric]))[:2]
        )
    return keep


def run(folder, tune):
    build(folder)
    for step, name in (("06", "stages"), ("07", "columns")):
        source = original_wmma(int(step))
        (folder / f"{name}.py").write_text(
            source.replace("_rdna4_nvfp4_wmma", f"_rdna4_nvfp4_wmma_{name}")
        )
    sys.path.insert(0, str(folder))
    dump = folder / "dump"
    dump.mkdir()
    os.environ.update(
        FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
    )
    import columns
    import single
    import stages
    import torch
    from screen import compare

    torch.set_num_threads(4)
    cache = {}
    target = "columns_128.csv" if tune else "columns.csv"
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / "results" / target).open("w") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=[], lineterminator="\n")
        for m in (128,) if tune else (512, 128, 1, 16, 4096, 8192):
            for n, k in ((5120, 17408), (17408, 5120)):
                kernels = {"solution": single, "columns": columns}
                configs = {
                    name: mod.default_config(m, n, k, torch.device("cuda"))
                    for name, mod in kernels.items()
                }
                if m == 512:
                    # Hold tensor preparation fixed for the lesson 05/06 comparison.
                    deep = stages.PRESETS[m, n, k]
                    shallow = replace(deep, stage_k=32, paired_weight_loads=False)
                    configs.update(
                        previous=stages.NvFp4GemmConfig(
                            64, 64, 32, 2, 2, 4, left_in_registers=False
                        )
                        if n == 5120
                        else stages.NvFp4GemmConfig(
                            256, 128, 64, 4, 2, k_unroll=1, left_in_registers=False
                        ),
                        k32_1=shallow,
                        k32_2=replace(shallow, lds_buffers=2),
                        k64_1=deep,
                    )
                    for name in configs:
                        kernels.setdefault(name, stages)
                if m == 128:
                    kernels["stages"] = stages
                    # Keep the pre-retuning geometry reproducible after preset updates.
                    old = asdict(single.PRESETS[m, n, k])
                    configs["columns"] = columns.NvFp4GemmConfig(**old)
                    configs["stages"] = stages.NvFp4GemmConfig(**old)
                    if tune:
                        for name, cfg in candidates(columns):
                            if cfg != configs["columns"]:
                                kernels[name] = columns
                                configs[name] = cfg
                        compare(kernels, dump, m, n, k, 911, cache, writer, f, configs)
                        keep = finalists(Path(f.name), n)
                        kernels = {
                            name: mod for name, mod in kernels.items() if name in keep
                        }
                        for name in list(kernels):
                            if name not in ("solution", "columns"):
                                kernels["stages_" + name] = stages
                                configs["stages_" + name] = stages.NvFp4GemmConfig(
                                    **asdict(configs[name])
                                )
                for seed in (101, 337, 643) if tune else (173, 421, 859):
                    compare(kernels, dump, m, n, k, seed, cache, writer, f, configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune-128", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), parser.parse_args().tune_128)
