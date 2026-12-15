"""Compare lesson 07 with weight load width determined entirely at compile time."""

import argparse
import contextlib
import csv
import hashlib
import io
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from reproduce import REPO, SOURCE, original_wmma

SHAPES = {"down": (5120, 17408), "gate": (17408, 5120)}
ROWS = (1, 4, 8, 16, 32, 64, 96, 128, 256, 384, 512, 1024, 2048, 4096, 8192, 8196)


def build(folder, guarded, tuned=False):
    src = original_wmma()
    shutil.copy(REPO / SOURCE / "tune.py", folder)
    (folder / "solution.py").write_text(src)
    patches = ("auto", "guarded") if guarded else ("auto",)
    if tuned:
        patches = ("auto", "guarded", "tuned")
    for name in patches:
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
    source = (folder / "solution.py").read_text()
    for symbol in ("_rdna4_nvfp4_wmma", "_repack_impl"):
        source = source.replace(symbol, symbol + "_auto")
    (folder / "auto_width.py").write_text(source)
    (folder / "solution.py").write_text(src)


def audit(cache, dump, run, mod, c):
    from tune import resources

    key = mod, c
    if key not in cache:
        if hasattr(c, "bulk"):
            parts = [cache[mod, s] for s in (c.bulk, c.tail)]
            cache[key] = {
                k: (
                    "/".join(str(part[k]) for part in parts)
                    if k in ("isa", "bits", "stage_k")
                    else max(p[k] for p in parts)
                )
                for k in parts[0]
            }
        else:
            for f in dump.rglob("*final_isa.s"):
                f.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                run()
            asm = next(dump.rglob("*final_isa.s")).read_text()
            code = asm.split(":\n", 1)[1].split("s_endpgm", 1)[0]
            assert "v_wmma" in code
            wide = asm.count("buffer_load_b128")
            cache[key] = dict(
                stage_k=c.stage_k,
                bits=32 if c.right_in_registers else (128 if wide else 64),
                b128=wide,
                isa=hashlib.sha256(code.encode()).hexdigest()[:16],
                **resources(dump),
            )
    return cache[key]


def schedules(mod, m, n, k, trial):
    if trial == "double":
        return mod.NvFp4GemmConfig(
            128, 128, 32, 2, 2, 4, left_in_registers=False, lds_buffers=2
        )
    return mod.default_config(m, n, k, "cuda")


def check_schedules(old, new):
    if hasattr(old, "bulk"):
        assert old.split_row == new.split_row
        check_schedules(old.bulk, new.bulk)
        check_schedules(old.tail, new.tail)
    else:
        values = asdict(old)
        del values["paired_weight_loads"]
        assert values == asdict(new)


def measure(graphs, seed):
    """Make the previous workload identical for both width policies."""
    import torch

    rng = random.Random(seed)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = {key: [] for key in graphs}
    keys = list(graphs)
    for i in range(18):
        rng.shuffle(keys)
        for key in keys:
            # A raw graph just before a prepared graph changes cache state.
            # Give each timed replay its own untimed predecessor.
            graphs[key].replay()
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            if i >= 3:
                samples[key].append(1000 * start.elapsed_time(end))
    return {key: statistics.median(v) for key, v in samples.items()}


def geometry(modules, m, n, k):
    """Vary wave counts and tile sizes with the original weight format."""
    base, auto = modules
    yield "solution", base, base.default_config(m, n, k, "cuda")
    if m == 64:
        # Compare 128 threads with the 64 that can each load a full pair.
        yield "four_waves", auto, auto.NvFp4GemmConfig(64, 64, 32, 2, 2)
        yield "two_waves", auto, auto.NvFp4GemmConfig(64, 64, 32, 2, 1)
        yield "deeper", auto, auto.NvFp4GemmConfig(64, 64, 64, 2, 2)
        return
    # The failing schedules have N64 K32 and 128 threads. Match their
    # traversal and A placement, first changing only the thread count.
    traversal = 4 if m == 384 else 1
    reg = m != 384
    for name, tm, tk, wn in [
        ("two_waves", 128, 32, 1),
        ("two_waves_m96", 96, 32, 1),
        ("deeper", 128, 64, 2),
        ("deeper_m96", 96, 64, 2),
    ]:
        cfg = auto.NvFp4GemmConfig(tm, 64, tk, 2, wn, traversal, left_in_registers=reg)
        yield name, auto, cfg
    yield "shorter", auto, auto.NvFp4GemmConfig(64, 64, 32, 2, 1)
    if m == 96:
        # Isolate the width change on the exact-fit schedule.
        yield "narrow_m96", base, base.NvFp4GemmConfig(96, 64, 32, 2, 1)


def compare(modules, dump, cache, writer, m, n, k, trial, seed):
    import torch
    from screen import graph
    from tune import fixture

    with contextlib.redirect_stdout(io.StringIO()):
        # Rotate panels so consecutive replays cannot read the same warm weights.
        cases = [fixture(m, n, k, seed + i) for i in range(3)]
    graphs = {}
    records = []
    if trial == "tuned":
        base, auto = modules
        chosen = auto.default_config(m, n, k, "cuda")
        narrow = base.NvFp4GemmConfig(**asdict(chosen), paired_weight_loads=False)
        variants = [
            ("solution", base, base.default_config(m, n, k, "cuda")),
            ("narrow", base, narrow),
            ("tuned", auto, chosen),
        ]
    elif trial == "threads":
        variants = list(geometry(modules, m, n, k))
    else:
        configs = [schedules(mod, m, n, k, trial) for mod in modules]
        check_schedules(*configs)
        variants = [
            (mod.__name__, mod, c) for mod, c in zip(modules, configs, strict=True)
        ]
    expected = None
    for label, mod, c in variants:

        def run(repack=False, mod=mod, c=c):
            for (a, panels, raw), out, _ in cases:
                weights = mod.repack_nvfp4_weights(*raw) if repack else panels
                mod.matmul_nvfp4_repacked(a, weights, config=c, out=out)

        meta = audit(cache, dump, run, mod, c)
        row = dict(
            trial=trial,
            m=m,
            n=n,
            k=k,
            seed=seed,
            variant=label,
            prepared="",
            raw="",
            **meta,
        )
        if trial in ("threads", "tuned"):
            row.update(
                tile_m=c.group_tile_m,
                tile_n=c.group_tile_n,
                threads=c.group_threads,
                reg_a=c.left_in_registers,
                traversal=c.traversal_group_m,
                accumulators=c.group_tile_m * c.group_tile_n // c.group_threads,
            )
        records.append(row)
        if any(
            meta[field]
            for field in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        ):
            continue
        for mode in ("prepared", "raw"):
            with contextlib.redirect_stdout(io.StringIO()):
                g = graph(lambda mode=mode, run=run: run(mode == "raw"))
            graphs[label, mode] = g
            for _, out, _ in cases:
                out.fill_(float("nan"))
            g.replay()
            if expected is None:
                expected = [out.clone() for _, out, _ in cases]
            for (_, out, (rr, cc, ref)), want in zip(cases, expected, strict=True):
                torch.testing.assert_close(
                    out[rr[:, None], cc].cpu(), ref, rtol=0, atol=0
                )
                assert not torch.isnan(out).any()
                assert torch.equal(out, want), (m, n, label, mode)
    times = measure(graphs, seed)
    for row in records:
        for mode in ("prepared", "raw"):
            if (row["variant"], mode) in times:
                row[mode] = round(times[row["variant"], mode] / len(cases), 3)
        writer.writerow(row)
    print(
        trial,
        m,
        n,
        seed,
        *[(r["bits"], r["prepared"], r["raw"]) for r in records],
        records[0]["isa"] == records[1]["isa"] if trial != "threads" else "threads",
        flush=True,
    )


def main(folder, which, guarded, threads, tuned):
    build(folder, guarded, tuned)
    if which == "source":
        print((folder / "auto_width.py").read_text(), end="")
        return
    if which == "check":
        subprocess.run(
            [sys.executable, "-I", str(folder / "auto_width.py")],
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
    import auto_width
    import solution
    import torch

    torch.set_num_threads(4)
    cache = {}
    n, k = SHAPES[which]
    rows = (48, 64, 96, 128, 384, 1024) if guarded else ROWS
    target = f"guarded_{which}" if guarded else which
    if threads:
        target = f"threads_{which}"
    if tuned:
        target = f"tuned_{which}"
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / f"{target}.csv").open("w") as f,
    ):
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "trial",
                "m",
                "n",
                "k",
                "seed",
                "variant",
                "prepared",
                "raw",
                "stage_k",
                "bits",
                "b128",
                "isa",
                "vgpr_count",
                "sgpr_count",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
                *(
                    [
                        "tile_m",
                        "tile_n",
                        "threads",
                        "reg_a",
                        "traversal",
                        "accumulators",
                    ]
                    if threads or tuned
                    else []
                ),
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        trials = [("default", m) for m in rows] + [("double", 512)]
        seeds = (2111, 2203, 2309) if guarded else (1013, 1103, 1201)
        if threads:
            trials = [("threads", m) for m in (64, 96, 384)]
            seeds = (3037, 3109, 3203)
        if tuned:
            trials = [("tuned", m) for m in (64, 96, 384)]
            seeds = (4001, 4111, 4201)
        for trial, m in trials:
            for seed in seeds:
                compare(
                    (solution, auto_width), dump, cache, writer, m, n, k, trial, seed
                )
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=(*SHAPES, "check", "source"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--threads",
        action="store_true",
        help="Retune wave count and tile dimensions for paired loads.",
    )
    modes.add_argument(
        "--guarded",
        action="store_true",
        help="Limit paired loads to the tile geometries selected in the first sweep.",
    )
    modes.add_argument(
        "--tuned",
        action="store_true",
        help="Confirm the chosen geometry against the same tile with narrow loads.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), args.trial, args.guarded, args.threads, args.tuned)
