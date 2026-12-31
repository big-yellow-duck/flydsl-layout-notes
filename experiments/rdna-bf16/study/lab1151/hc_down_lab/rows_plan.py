"""Test the transferred HC strip on exact and partial 16-row tiles."""

import argparse
import csv
import json
import os
from math import ceil

from .grid import ROOT, read, records, route, save

WIDTHS = (24, 32, 40, 48, 56)


def pool(m):
    winners = read("short_pass")
    configs = [winners[route(v)][0] for v in (16, 64, 128)]
    assert [s["group_tile_m"] for s in configs] == [16, 16, 32]
    # Two finalists map the same 16-row tile to a different K stage,
    # and a third changes which groups own the last 16 columns.
    raw = [*configs]
    for r in (
        (16, 32, 512, 8, 1, 0, 0),
        (16, 32, 256, 4, 1, 1, 0),
        (16, 32, 1024, 16, 3, 0, 6),
        (16, 64, 512, 8, 1, 0, 6),
        (16, 64, 256, 4, 1, 1, 0),
        (16, 64, 512, 8, 0, 0, 0),
        (32, 32, 512, 8, 1, 0, 0),
        (32, 32, 512, 8, 3, 1, 6),
        (32, 64, 512, 8, 1, 1, 0),
        (48, 32, 512, 8, 1, 0, 0),
        (48, 32, 256, 4, 1, 0, 6),
        (48, 64, 256, 4, 1, 1, 0),
        (64, 32, 512, 8, 1, 0, 0),
        (64, 64, 256, 4, 1, 0, 0),
    ):
        bm, bn, bk, w, shift, first, cache = r
        raw.append(
            {
                "kernel": "strip_down",
                "group_tile_m": bm,
                "group_tile_n": bn,
                "stage_k": bk,
                "waves_k": w,
                "shift": shift,
                "first": first,
                "cache": cache,
            }
        )
    seen = []
    for spec in raw:
        bm, bn, w = (spec[k] for k in ("group_tile_m", "group_tile_n", "waves_k"))
        tiles = bm * bn // 256
        if m > 32 and m <= 48 and bm == 32:
            # A second 32-row block can exceed the exact-footprint alternatives.
            continue
        if ceil(m / bm) * bm != ceil(m / 16) * 16 or tiles > w and tiles % w:
            continue
        if spec not in seen:
            seen.append(spec)
            yield spec


def inspect():
    import subprocess

    import torch

    from lab1151 import isa

    from . import strip_down
    from .isa import coverage
    from .strip_package import partial
    from .traffic_walk import parse

    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    rows = []
    grid = {}
    for m in WIDTHS:
        candidates = []
        a = torch.empty((m, 8192), dtype=torch.bfloat16)
        b = torch.empty((272, 8256), dtype=a.dtype)[:, :8192]
        c = a.new_empty((m, 272))
        for spec in pool(m):
            fields = {k: v for k, v in spec.items() if k != "kernel"}
            cfg = partial.StripDownConfig(**fields)
            args = partial._parameters(m, cfg)
            tensors = [
                partial.flyc.from_torch_tensor(t, use_32bit_stride=True)
                for t in (a, b, c)
            ]
            binary = partial.flyc.compile(
                partial._launch, *tensors, *args, None, compile_only=True
            )
            info = isa.inspect_code(binary)
            asm = subprocess.check_output(
                [isa.LLVM / "llvm-objdump", "-d", "-"],
                input=binary.binaries()["kernels"],
            ).decode()
            assert parse(asm)[1] == info["digest"]
            (ROOT / ("rows_" + info["digest"][:16] + ".asm")).write_text(asm)
            padded = ceil(m / cfg.group_tile_m) * cfg.group_tile_m
            assert 0 <= padded - m <= 8
            expectations = coverage(padded, strip_down.Config(**fields))
            assert (
                info["wavefront_size"] == 32
                and info["group_segment_fixed_size"]
                == cfg.group_tile_m * cfg.group_tile_n * cfg.waves_k * 4
            )
            spills = any(
                info[k]
                for k in (
                    "scratch",
                    "private_segment_fixed_size",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            )
            rows.append(
                {
                    "m": m,
                    "padded": padded,
                    **spec,
                    **info,
                    **expectations,
                    "spills": int(spills),
                }
            )
            if not spills:
                candidates.append(spec)
        assert candidates
        if m == 32:
            candidates.insert(0, read("short_hold")[route(32)]["current"])
        grid[route(m)] = candidates
        print(m, len(candidates), flush=True)
    records("rows_strip_isa", rows)
    save("rows_grid", grid)


def audit():
    from .strip_walk import dynamic
    from .traffic_walk import parse

    grid = read("rows_grid")
    records_out = []
    with (ROOT / "rows_strip_isa.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["spills"]):
                continue
            m = int(r["m"])
            [spec] = [
                s
                for s in grid[route(m)]
                if all(r.get(k) == str(v) for k, v in s.items())
            ]
            code, digest = parse(
                (ROOT / ("rows_" + r["digest"][:16] + ".asm")).read_text()
            )
            assert digest == r["digest"]
            counts = dynamic(code, int(r["padded"]), spec)
            assert all(
                int(r[k]) == counts[k]
                for k in ("expected_wmma", "expected_loads", "expected_stores")
            )
            records_out.append(
                {"m": m, "padded": int(r["padded"]), "digest": digest, **counts}
            )
    records("rows_paths", records_out)
    print(len(records_out), "verified wave instruction counts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.offline:
        inspect()
    elif args.audit:
        audit()
    else:
        for m in WIDTHS:
            cfgs = list(pool(m))
            print(m, len(cfgs), len({json.dumps(d, sort_keys=True) for d in cfgs}))
