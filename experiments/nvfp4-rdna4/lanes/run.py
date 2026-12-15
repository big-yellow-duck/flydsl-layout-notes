"""Rebuild the two lane-major trials in isolation and compare with lesson 07."""

import argparse
import contextlib
import csv
import importlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reproduce import REPO, SOURCE, original_wmma

TRIALS = {
    "presets": (1, 16, 128, 512, 4096, 8192, 8196),
    "small": (1, 16),
    "staging": (128, 512, 4096),
    "rotate": (1, 16),
    "gate": (128, 4096),
    "depth": (128, 4096, 8192),
    "check": (),
    "audit": (),
    "pair": (1, 16, 128, 512, 4096, 8192, 8196),
}


def build(folder):
    shutil.copy(REPO / SOURCE / "tune.py", folder)
    # Both subsequent patches apply to vec, independently of one another.
    source = folder / "solution.py"
    lesson = original_wmma()
    vec = lesson
    for name in ("vec", "reader", "pair"):
        source.write_text(vec)
        subprocess.run(
            [
                "git",
                "apply",
                "--no-index",
                "--unidiff-zero",
                str(ROOT / f"{name}.patch"),
            ],
            cwd=folder,
            check=True,
        )
        src = source.read_text()
        if name == "vec":
            vec = src
        for symbol in ("_rdna4_nvfp4_wmma", "_repack_impl"):
            src = src.replace(symbol, f"{symbol}_{name}")
        (folder / f"{name}.py").write_text(src)
    source.write_text(lesson)


def variants(modules, trial, m, n, k):
    for mod in modules:
        c = mod.PRESETS[m, n, k]
        yield mod.__name__, mod, c
        if trial == "gate":
            choices = [
                ("t2", {"traversal_group_m": 2}),
                ("t4", {"traversal_group_m": 4}),
                ("swizzle", {"b_lds_mode": "padding_swizzle"}),
                ("single", {"paired_weight_loads": False}),
            ]
        elif trial == "depth":
            choices = [
                ("u2", {"k_unroll": 2, "traversal_group_m": 4}),
                (
                    "k32",
                    {
                        "stage_k": 32,
                        "k_unroll": 2,
                        "traversal_group_m": 4,
                        "lds_buffers": 2,
                        "paired_weight_loads": False,
                    },
                ),
            ]
        elif trial in ("small", "rotate"):
            c = replace(
                c,
                traversal_group_m=1,
                wave_groups_n=1,
                right_cache_modifier=0,
                left_cache_modifier=0,
            )
            choices = [
                ("normal", {}),
                ("cache", {"left_cache_modifier": 4, "right_cache_modifier": 4}),
                ("u1", {"k_unroll": 1}),
                ("u4", {"k_unroll": 4}),
                ("k128", {"stage_k": 128, "k_unroll": 1}),
                ("k32", {"stage_k": 32}),
                ("w2", {"wave_groups_n": 2}),
                ("w4", {"wave_groups_n": 4}),
                ("split", {"workgroup_split_k": c.workgroup_split_k * 2}),
                ("sk", {"split_k": 2}),
                ("s2w2", {"split_k": 2, "wave_groups_n": 2}),
                ("s4", {"split_k": 4}),
            ]
            if trial == "rotate":
                choices = [
                    (label, edits)
                    for label, edits in choices
                    if label in ("normal", "cache", "w2", "w4", "u1", "u4")
                ]
        else:
            continue
        for label, edits in choices:
            cfg = replace(c, **edits)
            if cfg != mod.PRESETS[m, n, k]:
                yield mod.__name__ + "_" + label, mod, cfg


def audit(dump, run, cache, mod, n, k, c):
    """Record ISA metadata once per compiled shape and schedule."""
    from tune import resources

    key = mod, n, k, c
    if key not in cache:
        if hasattr(c, "bulk"):
            # Both constituent schedules were compiled earlier in this run.
            pieces = [cache[mod, n, k, cfg] for cfg in (c.bulk, c.tail)]
            cache[key] = {field: max(x[field] for x in pieces) for field in pieces[0]}
        else:
            for f in dump.rglob("*final_isa.s"):
                f.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                run()
            asm = next(dump.rglob("*final_isa.s")).read_text()
            cache[key] = dict(
                **resources(dump),
                **{
                    op: asm.count(op)
                    for op in (
                        "buffer_load_b128",
                        "buffer_load_b64",
                        "buffer_load_b32",
                        "buffer_load_u8",
                        "v_wmma",
                    )
                },
            )
    return cache[key]


def compare(trial, dump, cache, writer, modules, m, n, k, seed):
    import torch
    from screen import graph, measure
    from tune import fixture

    count = 3 if trial == "rotate" else 1
    with contextlib.redirect_stdout(io.StringIO()):
        cases = [fixture(m, n, k, seed + i) for i in range(count)]
    graphs = {}
    panels = {modules[0]: [x[0][1] for x in cases]}
    data = []
    expected = None
    for name, mod, c in variants(modules, trial, m, n, k):
        if mod not in panels:
            panels[mod] = []
            for (_, old, raw), _, _ in cases:
                with contextlib.redirect_stdout(io.StringIO()):
                    p = mod.repack_nvfp4_weights(*raw)
                panels[mod].append(p)
                groups = 2 if mod.__name__ == "pair" else 4
                recovered = (
                    p.packed.view(n // 64, k // 64, 64, 4 // groups, 2, groups, 4)
                    .transpose(-2, -3)
                    .reshape_as(old.packed)
                )
                assert torch.equal(recovered, old.packed) and torch.equal(
                    p.scales, old.scales
                )

        def run(repack=False, mod=mod, c=c):
            for ((a, _, raw), out, _), prepared in zip(cases, panels[mod], strict=True):
                w = mod.repack_nvfp4_weights(*raw) if repack else prepared
                mod.matmul_nvfp4_repacked(a, w, config=c, out=out)

        meta = audit(dump, run, cache, mod, n, k, c)
        spill = any(
            meta[key]
            for key in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
        data.append(
            dict(m=m, n=n, k=k, seed=seed, name=name, prepared="", raw="", **meta)
        )
        if spill:
            continue
        for mode in ("prepared", "raw"):
            graphs[name, mode] = g = graph(
                lambda mode=mode, run=run: run(mode == "raw")
            )
            for _, out, _ in cases:
                out.fill_(float("nan"))
            g.replay()
            if name == "solution" and mode == "prepared":
                expected = [out.clone() for _, out, _ in cases]
            assert expected is not None, "Missing spill-free reference"
            for (_, out, (rr, cc, ref)), want in zip(cases, expected, strict=True):
                torch.testing.assert_close(
                    out[rr[:, None], cc].cpu(), ref, rtol=0, atol=0
                )
                assert torch.equal(out, want), (name, mode, m, n, k)
    timings = measure(graphs)
    for row in data:
        for mode in ("prepared", "raw"):
            if (row["name"], mode) in timings:
                row[mode] = round(timings[row["name"], mode] / count, 3)
        writer.writerow(row)
        print(m, n, seed, row["name"], row["prepared"], row["raw"], flush=True)


def run_trial(folder, trial):
    build(folder)
    if trial == "audit":
        # Reuse the byte and ISA checks on a standalone copy of each repacker.
        audit_path = (REPO / SOURCE).parent / "07-single-pass-repack" / "audit.py"
        for name in ("vec", "pair"):
            audit_dir = folder / name
            audit_dir.mkdir()
            shutil.copy(folder / f"{name}.py", audit_dir / "solution.py")
            shutil.copy(audit_path, audit_dir)
            subprocess.run([sys.executable, "audit.py"], cwd=audit_dir, check=True)
            shutil.copy(audit_dir / "audit.csv", ROOT / f"{name}_audit.csv")
        return
    if trial == "check":
        for name in ("vec", "reader", "pair"):
            subprocess.run(
                [sys.executable, "-I", str(folder / f"{name}.py")],
                cwd=folder,
                check=True,
            )
        return
    sys.path.insert(0, str(folder))
    dump = folder / "dump"
    dump.mkdir()
    os.environ.update(
        FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
    )
    import torch

    torch.set_num_threads(4)
    cache = {}
    names = ["solution", "reader", "vec"] if trial == "staging" else ["solution", "vec"]
    if trial == "pair":
        names = ["solution", "pair"]
    modules = [importlib.import_module(n) for n in names]
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / f"{trial}.csv").open("w") as fcsv,
    ):
        writer = csv.DictWriter(
            fcsv,
            fieldnames=[
                "m",
                "n",
                "k",
                "seed",
                "name",
                "prepared",
                "raw",
                "vgpr_count",
                "sgpr_count",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
                "buffer_load_b128",
                "buffer_load_b64",
                "buffer_load_b32",
                "buffer_load_u8",
                "v_wmma",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for m in TRIALS[trial]:
            for n, k in [(5120, 17408), (17408, 5120)]:
                if trial in ("gate", "depth") and n != 17408:
                    continue
                for seed in (
                    (1013, 1103, 1201)
                    if trial in ("rotate", "pair", "depth")
                    else (911,)
                ):
                    compare(trial, dump, cache, writer, modules, m, n, k, seed)
                    fcsv.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    with tempfile.TemporaryDirectory() as tmp:
        run_trial(Path(tmp), parser.parse_args().trial)
