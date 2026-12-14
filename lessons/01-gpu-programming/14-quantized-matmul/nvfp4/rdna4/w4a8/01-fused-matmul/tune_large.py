"""Screen large-M WMMA schedules using the same graph and ISA checks as lesson 01."""

import csv
import os
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import torch
from tune import bench, fixture

ROWS = (1024, 2048, 3072, 4096, 6144, 8192, 8196)
PROJECTIONS = ((5120, 17408), (17408, 5120))
ROOT = Path(__file__).parent / "results" / "large"


def candidates(m, n, k):
    from solution import NvFp4GemmConfig as C
    from solution import default_config

    baseline = default_config(m, n, k, torch.device("cuda"))
    if isinstance(baseline, C):
        yield baseline
    for h, w, wm, wn in (
        (64, 64, 2, 2),
        (128, 64, 4, 2),
        (64, 128, 2, 4),
        (128, 128, 4, 4),
        (128, 128, 2, 2),
        (256, 128, 4, 2),
        (128, 256, 2, 4),
        (256, 128, 8, 4),
    ):
        c = C(h, w, 32, wm, wn, 4, left_in_registers=False)
        yield c
        yield replace(
            c, stage_k=64, k_unroll=1, traversal_group_m=1, paired_weight_loads=True
        )
    yield C(256, 128, 64, 4, 2, k_unroll=1, left_in_registers=False)
    yield C(128, 128, 64, 2, 2, k_unroll=1, left_in_registers=False)
    yield C(64, 64, 64, 2, 2, paired_weight_loads=True)


def main():
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / "trials.csv").open("w") as f,
    ):
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        writer = None
        for n, k in PROJECTIONS:
            cache = {}
            for m in ROWS:
                cases = [fixture(m, n, k, 201)]
                timings = {}
                for phase in range(2):
                    if phase == 0:
                        configs = list(dict.fromkeys(candidates(m, n, k)))
                    else:
                        best = min(timings, key=timings.get)
                        configs = [
                            replace(best, traversal_group_m=t) for t in (1, 4, 8, 16)
                        ] + [
                            replace(best, right_cache_modifier=2),
                            replace(best, left_cache_modifier=2),
                            replace(best, b_lds_mode="padding_swizzle"),
                        ]
                    for cfg in configs:
                        if cfg in timings:
                            continue
                        data = bench(cases, cfg, Path(tmp), 3, cache)
                        row = dict(m=m, n=n, k=k, **asdict(cfg), **data)
                        if writer is None:
                            writer = csv.DictWriter(
                                f, fieldnames=list(row), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                        if data["status"] == "ok":
                            timings[cfg] = data["us"]
                print(n, m, sorted(timings.values())[:3], flush=True)


if __name__ == "__main__":
    main()
