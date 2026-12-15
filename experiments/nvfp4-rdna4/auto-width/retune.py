"""Matched R9700 search for 64-bit and 128-bit weight copies to LDS."""

import argparse
import csv
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from compare import REPO, ROOT, SHAPES, SOURCE, audit, measure, original_wmma

ROWS = (256, 384, 1024, 2048)


def candidates(kernel, focus):
    # Every geometry is tested with both widths. All use the original B panel.
    geometries = {}

    def add(tm, tn, tk, wm, wn, u=1, t=4, b=1, mode="padding", reg=False):
        c = kernel.NvFp4GemmConfig(
            tm,
            tn,
            tk,
            wm,
            wn,
            t,
            k_unroll=u,
            left_in_registers=reg,
            paired_weight_loads=False,
            b_lds_mode=mode,
            lds_buffers=b,
        )
        kernel._validate_schedule(c)
        label = f"{tm}x{tn}x{tk}_w{wm}{wn}_u{u}_t{t}_b{b}"
        if mode == "padding_swizzle":
            label += "_sw"
        if reg:
            label += "_reg"
        geometries[label] = c

    for tm, tn, wm, wn in ((128, 128, 2, 2), (256, 128, 4, 2), (128, 256, 2, 4)):
        for u, t in ((1, 4), (1, 1), (2, 4)):
            add(tm, tn, 64, wm, wn, u, t)
        add(tm, tn, 64, wm, wn, mode="padding_swizzle")
        add(tm, tn, 32, wm, wn, 2)
    for tm, tn, wm, wn in (
        (96, 64, 2, 2),
        (128, 64, 2, 2),
        (64, 128, 2, 2),
        (64, 64, 2, 2),
        (128, 64, 4, 1),
        (128, 128, 4, 2),
        (128, 128, 2, 4),
    ):
        for u in (1, 2):
            add(tm, tn, 64, wm, wn, u)
    add(128, 64, 32, 2, 2, 2)
    add(128, 128, 32, 2, 2, 2, b=2)
    add(128, 128, 64, 2, 2, 2, b=2)
    add(128, 128, 64, 2, 2, 1, t=2)
    add(128, 128, 64, 2, 2, 1, t=8)
    add(128, 128, 64, 2, 2, 1, t=16)
    add(128, 128, 64, 4, 2, 2, t=1)

    if focus:
        # Keep the M=256 baselines plus the winning 128x64 geometry.
        geometries.clear()
        add(64, 64, 64, 2, 2, 2)
        add(256, 128, 64, 4, 2)
        for u in (1, 2):
            for t in (1, 2, 4):
                add(128, 64, 64, 2, 2, u, t)
            add(128, 64, 64, 2, 2, u, reg=True)
            add(128, 64, 64, 2, 2, u, mode="padding_swizzle")
            add(128, 64, 64, 4, 1, u)
            add(128, 64, 32, 2, 1, u)
        add(128, 64, 64, 2, 2, 2, b=2)
        add(128, 64, 128, 2, 2, 1)
        add(128, 128, 64, 2, 2, 1)
        add(128, 128, 64, 2, 2, 1, 1)
    return {
        (tag, bits): replace(c, paired_weight_loads=bits == 128)
        for tag, c in geometries.items()
        for bits in (64, 128)
    }


def init_worker(folder, n, k, focus):
    global DUMP, PROBE, CONFIGS
    DUMP = folder / str(os.getpid())
    DUMP.mkdir()
    os.environ.update(
        FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(DUMP)
    )
    import contextlib
    import io

    import solution
    import torch
    from tune import fixture

    torch.set_num_threads(1)
    with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
        (a, p, _), out, _ = fixture(1, n, k, 5513)
        PROBE = (a, p, out)
    CONFIGS = candidates(solution, focus)


def compile_one(key):
    import solution
    import torch

    a, p, out = PROBE
    cfg = CONFIGS[key]
    with torch.inference_mode():

        def launch():
            solution.matmul_nvfp4_repacked(a, p, config=cfg, out=out)

        meta = audit({}, DUMP, launch, solution, cfg)
        assert meta["bits"] == key[1], (key, meta)
        # Dumping ISA disables normal disk writes. Publish the exact audited
        # artifact in the private FlyDSL cache for the single timing process.
        jit = solution._launch_nvfp4_wmma
        cache_key, artifact = jit._last_compiled
        jit.cache_manager.set(jit._cache_key_to_str(cache_key), artifact)
        torch.cuda.synchronize()
    return {"tag": key[0], **meta, **asdict(cfg)}


def setup(folder):
    sys.path.insert(0, str(folder))
    os.environ.update(
        FLYDSL_RUNTIME_CACHE_DIR=str(folder / "cache"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    os.environ.pop("FLYDSL_DUMP_IR", None)
    os.environ.pop("FLYDSL_DEBUG_DUMP_ASM", None)


def prepare(folder, which, workers, focus):
    import multiprocessing

    n, k = SHAPES[which]
    (folder / "solution.py").write_text(original_wmma())
    shutil.copy(REPO / SOURCE / "tune.py", folder)
    setup(folder)
    import solution

    configs = candidates(solution, focus)
    for m in (256,) if focus else ROWS:
        assert solution.default_config(m, n, k, "cuda") in configs.values()
    with (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(folder, n, k, focus),
        ) as pool,
        (folder / "isa.csv").open("w") as f,
    ):
        for i, record in enumerate(pool.map(compile_one, configs), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            print(
                which,
                i,
                len(configs),
                record["tag"],
                record["bits"],
                record["vgpr_count"],
                record["vgpr_spill_count"],
                flush=True,
            )


def safe(meta):
    return not any(
        int(meta[name])
        for name in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "scratch_ops",
            "private_segment_fixed_size",
        )
    )


def bench(n, k, m, seed, configs, keys, baseline, rotate):
    import solution
    import torch
    from screen import graph
    from tune import fixture

    cases = [fixture(m, n, k, seed + i) for i in range(3 if rotate else 1)]
    graphs = {}
    expected = None
    for key in [baseline, *sorted(keys - {baseline})]:
        c = configs[key]

        def run(repack=False, c=c):
            for (a, panels, raw), out, _ in cases:
                weights = solution.repack_nvfp4_weights(*raw) if repack else panels
                solution.matmul_nvfp4_repacked(a, weights, config=c, out=out)

        for mode in ("prepared", "raw"):
            g = graph(lambda run=run, mode=mode: run(mode == "raw"))
            # A new JIT compilation here would not be covered by the ISA audit.
            assert solution._launch_nvfp4_wmma._last_compiled is None, key
            graphs[key, mode] = g
            for _, out, _ in cases:
                out.fill_(float("nan"))
            g.replay()
            if expected is None:
                expected = [out.clone() for _, out, _ in cases]
            for (_, out, (rr, cc, ref)), want in zip(cases, expected, strict=True):
                torch.testing.assert_close(
                    out[rr[:, None], cc].cpu(), ref, rtol=0, atol=0
                )
                assert torch.equal(out, want), (key, m, mode)
    times = measure(graphs, seed)
    return [
        {
            "m": m,
            "n": n,
            "k": k,
            "seed": seed,
            "tag": tag,
            "bits": bits,
            "baseline": int((tag, bits) == baseline),
            "prepared": round(times[(tag, bits), "prepared"] / len(cases), 3),
            "raw": round(times[(tag, bits), "raw"] / len(cases), 3),
        }
        for tag, bits in sorted(keys)
    ]


def finalists(screen, keys, baseline):
    # Each width nominates two schedules per metric. Retest both widths
    # on the union, keeping the existing schedule as a control.
    keep = {baseline[0]}
    for bits in (64, 128):
        pool = [r for r in screen if r["bits"] == bits]
        for field in ("raw", "prepared"):
            keep.update(r["tag"] for r in sorted(pool, key=lambda r: r[field])[:2])
    return {key for key in keys if key[0] in keep}


def timings(folder, which, focus):
    setup(folder)
    import solution
    import torch

    torch.set_num_threads(2)
    n, k = SHAPES[which]
    configs = candidates(solution, focus)
    with (folder / "isa.csv").open() as src:
        audit_rows = list(csv.DictReader(src))
    assert [(r["tag"], int(r["bits"])) for r in audit_rows] == list(configs)
    keys = {(r["tag"], int(r["bits"])) for r in audit_rows if safe(r)}
    dest = ROOT / "retune"
    if focus:
        which += "_256"
    dest.mkdir(exist_ok=True)
    shutil.copy(folder / "isa.csv", dest / f"{which}_isa.csv")
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (dest / f"{which}_screen.csv").open("w") as fs,
        (dest / f"{which}_confirm.csv").open("w") as fc,
    ):
        fields = ["m", "n", "k", "seed", "tag", "bits", "baseline", "prepared", "raw"]
        screen, confirm = [
            csv.DictWriter(f, fieldnames=fields, lineterminator="\n") for f in (fs, fc)
        ]
        screen.writeheader()
        confirm.writeheader()
        tested = {}
        for m in (256,) if focus else ROWS:
            baseline = next(
                key
                for key, c in configs.items()
                if c == solution.default_config(m, n, k, "cuda")
            )
            assert baseline in keys
            rows = bench(
                n, k, m, 5501 if focus else 5003, configs, keys, baseline, False
            )
            screen.writerows(rows)
            fs.flush()
            tested[m] = baseline, finalists(rows, keys, baseline)
            print("screen", which, m, len(keys), len(tested[m][1]), flush=True)
            torch.cuda.empty_cache()
        for m, (baseline, top) in tested.items():
            for seed in (5603, 5701, 5801, 5903, 6007) if focus else (5101, 5209, 5303):
                rows = bench(n, k, m, seed, configs, top, baseline, True)
                confirm.writerows(rows)
                fc.flush()
                print("confirm", which, m, seed, len(top), flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection", choices=SHAPES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--focus",
        action="store_true",
        help="Expand the M=256 search around 128 by 64 tiles.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        prepare(path, args.projection, args.workers, args.focus)
        timings(path, args.projection, args.focus)
