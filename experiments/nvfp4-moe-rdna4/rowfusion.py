"""Hold an entire gate/up row across the workgroup, then reduce and encode in place."""

import argparse
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import compile_panels
import torch
from common import RESULTS, SHAPES, append, digest
from selection import projection
from tune import rows

FUSED = 1 << 31
ARRANGE = 1 << 32
ORIGINAL = compile_panels.operands


def operands(mod, model, gate, cfg):
    args = list(ORIGINAL(mod, model, gate, cfg))
    args[9] = torch.empty_like(args[9], dtype=torch.float8_e4m3fn)
    return tuple(args)


def initialize(path):
    compile_panels.initialize(path)
    compile_panels.operands = operands


def layouts(model):
    h, n, _, _ = SHAPES[model]
    for gm in (16, 32, 48, 64):
        for gn in (16, 32, 48, 64):
            if n % gn or n // gn > 32 or gm * gn > 2048:
                continue
            for bk in (32, 64, 128):
                if h % bk:
                    continue
                for mode in (0, 1, 2, 3):
                    if mode == 0:
                        if gm * bk + 2 * n * bk + 4 * gm * (n // gn) > 65536:
                            continue
                    elif bk == 32:
                        continue
                    if bk == 128 and (gn > 32 or gm > 32):
                        continue
                    for load, activation in ((1, 71), (6, 79), (0, 12)):
                        flags = 4612 | (activation << 47)
                        if mode == 0:
                            load = 0
                        u = 1 + FUSED + (mode << 9) + (load << 11)
                        yield gm, n, bk, gm, gn, flags, u


def prepare(source, out, workers):
    meta = {
        "source": digest(source),
        "driver": digest(__file__),
        "kind": "rowfusion",
    }
    done = set()
    if out.is_file():
        data = rows(out)
        assert next(data) == meta
        done = {(r["model"], tuple(r["config"])) for r in data}
    else:
        append(out, meta)
    pending = [
        (model, True, tile)
        for model in SHAPES
        for tile in dict.fromkeys(layouts(model))
        if (model, tile) not in done
    ]
    print(len(pending), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize,
        initargs=(source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for j, item in enumerate(pool.map(compile_panels.compile_one, pending)):
            append(out, item)
            if j % 20 == 0:
                print(j, item["model"], item["vgpr_count"], flush=True)


def safe(r):
    if any(
        r[k]
        for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size")
    ):
        return False
    _, n, _, _, gn, *_ = r["config"]
    # Keep headroom for the longest wave groups in this screen.
    return math.ceil(n / gn / 4) * math.ceil(r["vgpr_count"] / 8) <= 192


def options(table, model, m):
    _, d, direct, post = table[model, m][1]
    assert not direct
    if len(d) == 7:
        d = (*d[:5], d[5] & ~(1 << 62), d[6])
    op, scheme = projection(d, False, SHAPES[model])
    wide = (op == "striped" and scheme.wide) or (
        op == "panel" and (scheme.pairs & 1 or scheme.local_a and not scheme.small)
    )
    for r in rows(RESULTS / "rowfusion-isa.jsonl"):
        if r.get("model") != model or not safe(r):
            continue
        tile = tuple(r["config"])
        g = (*tile[:6], tile[6] | (ARRANGE if wide else 0))
        yield g, d, False, post & ~(31 << 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.source, args.out, args.workers)
