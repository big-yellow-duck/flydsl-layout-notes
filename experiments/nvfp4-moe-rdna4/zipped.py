"""Pair two columns owned by one WMMA lane and restore their order in reduction."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from extensions import OUTPUT, PROMPTS
from panels import valid
from rank import canonical, projections
from tune import rows, variants

ZIP = 1 << 27


def layouts(shape, gate, tiles):
    """Try aligned 32-bit stores with, and without, a masked row descriptor."""
    if gate:
        return
    h, i, _, _ = shape
    for bm, bn, bk, gm, gn, f, u in tiles:
        if gn % 32 or bn % 64 or u > 7:
            continue
        for mask in (0, 256):
            for addressing in (0, 1 << 49, 5 << 49):
                flags = (f & ~(256 | (5 << 49))) | mask | addressing
                tile = (bm, bn, bk, gm, gn, flags, u | ZIP)
                if valid(False, h, i, tile):
                    yield tile


def options(base, h, choices):
    gate, down, direct, post = base
    assert not direct
    yield base
    if len(down) == 7 and down[4] % 32 == 0 and down[-1] < (1 << 17):
        # The paired path needs at least two BF16 values per thread.
        width = h // ((down[5] >> 21) % 64 or 1)
        if width % 64 == 0 and not down[5] & (1 << 54):
            choices = [(*down[:6], down[6] | ZIP), *choices]
    for j, layout in enumerate(choices[:7]):
        old = down[5] & OUTPUT if len(down) == 7 else 0
        for bits in dict.fromkeys((layout[5] & OUTPUT, old, 1 << 17)):
            width = h // ((bits >> 21) % 64 or 1)
            if width % max(64, layout[1]):
                continue
            flags = (layout[5] & ~OUTPUT) | bits
            new = (*layout[:5], flags, layout[6])
            red = post % 256
            red = (red & 127) + 128 if red % 16 >= 2 else 130
            for code in [red, 130, 148, 168, 210, 228] if j < 2 else [red, 132]:
                yield gate, new, False, (post // 256) * 256 + code


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stages", type=Path, default=RESULTS / "zipped.jsonl")
    parser.add_argument("--base", type=Path, default=RESULTS / "seventeenth.jsonl")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=5600)
    args = parser.parse_args()
    table = decisions(args.base)
    mod = load(args.source)
    stages = projections([args.stages])
    meta = {
        "device": device(),
        "source": digest(args.source),
        "stages": digest(args.stages),
        "base": digest(args.base),
        "driver": digest(__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for model, (h, _, _, _) in SHAPES.items():
        for m in PROMPTS:
            if (model, m) in done:
                continue
            layouts = stages[model, m, "down"]
            choices = list(
                dict.fromkeys(map(canonical, options(table[model, m][1], h, layouts)))
            )
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(choices)
            result = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
