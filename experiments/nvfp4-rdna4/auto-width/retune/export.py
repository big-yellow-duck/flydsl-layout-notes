"""Export a standalone kernel or verify each selected binary against its audited ISA."""

import argparse
import contextlib
import csv
import io
import multiprocessing
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from summarize import ROOT, load

sys.path.insert(0, str(ROOT.parent))
from compare import SHAPES, audit, build


def expected_kernel(projection, m):
    if m in (64, 96):
        with (ROOT.parent / f"tuned_{projection}.csv").open() as f:
            row = next(
                r
                for r in csv.DictReader(f)
                if int(r["m"]) == m and r["variant"] == "tuned"
            )
        return f"{m}x64x64_w22_u2_t1_b1", row

    prefix = projection + "_256" if m == 256 else projection
    with (ROOT / "summary.csv").open() as f:
        (winner,) = [
            row["tag128"]
            for row in csv.DictReader(f)
            if row["sweep"] == prefix and int(row["m"]) == m and row["metric"] == "raw"
        ]
    (expected,) = [
        r for r in load(prefix, "isa") if r["tag"] == winner and r["bits"] == "128"
    ]
    return winner, expected


def check(job):
    folder, projection, m = job
    n, k = SHAPES[projection]
    winner, expected = expected_kernel(projection, m)
    sys.path.insert(0, str(folder))
    dump = folder / str(os.getpid())
    dump.mkdir(exist_ok=True)
    os.environ.update(
        FLYDSL_RUNTIME_CACHE_DIR=str(dump / "cache"),
        FLYDSL_DUMP_IR="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(dump),
        OMP_NUM_THREADS="1",
    )
    import auto_width as kernel
    import torch
    from tune import fixture

    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        (a, panels, raw), out, (rr, cc, ref) = fixture(m, n, k, 7001)
        weights = kernel.repack_nvfp4_weights(*raw)
        assert torch.equal(weights.packed, panels.packed) and torch.equal(
            weights.scales, panels.scales
        )
        c = kernel.default_config(m, n, k, a.device)

        def run():
            kernel.matmul_nvfp4_repacked(a, weights, out=out)

        meta = audit({}, dump, run, kernel, c)
        for key in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
        ):
            assert int(meta[key]) == 0, (winner, meta)
        assert all(str(v) == expected[field] for field, v in meta.items()), (
            winner,
            meta,
            expected,
        )
        torch.testing.assert_close(out[rr[:, None], cc].cpu(), ref, atol=0, rtol=0)
        assert not torch.isnan(out).any()
        return projection, m, winner, meta["isa"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=SHAPES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        build(path, guarded=True, tuned=True)
        subprocess.run(
            [
                "git",
                "apply",
                "--unidiff-zero",
                "--no-index",
                str(ROOT / "presets.patch"),
            ],
            cwd=path,
            check=True,
        )
        if args.check:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                for result in pool.map(
                    check,
                    [(path, args.check, m) for m in (64, 96, 256, 384, 1024, 2048)],
                ):
                    print(*result, flush=True)
        else:
            print((path / "auto_width.py").read_text(), end="")
