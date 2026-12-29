"""Refine register loads for tiny batches and test further changes on complete layers."""

import argparse
import random
from functools import partial
from pathlib import Path

import torch
from adaptive import layer_candidates
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from rank import canonical, projections, unique
from tune import best, rows, variants


def address(layout, flag):
    rows, chunk, sub, mode = layout
    code = abs(mode) - 1
    if flag & 2:
        # A 2D grid directly selects the route.
        code &= ~(3 << 3)
    code = code + (flag << 16) + 1
    return (rows, chunk, sub, -code if mode < 0 else code)


def registers(plans, model, m):
    tested = [
        p for p in plans if p[2] and p[0][-1] < 0 and p[1][0] == 0 and p[1][-1] > 0
    ]
    if not tested:
        return
    yield from plans[:2]
    gate, down, _, _ = tested[0]
    gates = unique((p[0] for p in tested), 3)
    downs = unique((p[1] for p in tested), 3)
    if model == "Qwen4":
        gates.extend(
            [(1, 2, 32, -3138), (1, 2, 32, -1), (1, 1, 32, -17), (1, 1, 32, -3394)]
        )
        downs.extend(
            [(0, 2, 16, 3138), (0, 2, 16, 1), (0, 1, 16, 3138), (0, 2, 16, 321)]
        )
    for flag in (1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15):
        for g in gates:
            yield address(g, flag), down, True, 0
        for d in downs:
            yield gate, address(d, flag), True, 0
            yield gate, address(d, flag + 16), True, 0
        yield address(gate, flag), address(down, flag + 16), True, 0


def cross(plans, model, m):
    yield from plans[:4]
    direct = plans[0][2]
    available = [p for p in plans if p[2] == direct]
    post = available[0][3]
    if direct:
        available = [
            p for p in available if p[0][-1] < 0 and p[1][0] == 0 and p[1][-1] > 0
        ]
    for a in unique((p[0] for p in available), 6):
        for b in unique((p[1] for p in available), 6):
            yield a, b, direct, post


def bands(plans, model, m):
    """Convert groups of consecutive gate tiles while their BF16 writes are still hot."""
    _, i, _, top = SHAPES[model]
    yield from plans[:2]
    found = [p for p in plans if len(p[0]) == 7 and not p[0][5] & 32]
    used = set()
    for gate, down, _, post in found:
        bm = gate[0]
        if bm in used:
            continue
        used.add(bm)
        alignment = 1 << (gate[5] // 32768 % 4)
        yield gate, down, False, post
        for mib in (6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80):
            span = (mib * 2**20 // (bm * i * 2)) // alignment * alignment
            if span < alignment or span >= 2048 or span * bm > m * top:
                continue
            tile = (*gate[:5], gate[5] + (span << 36), gate[6])
            yield tile, down, False, post
            if mib in (12, 24, 32, 48):
                yield tile, down, False, (post & ~(31 << 8)) | (8 << 8)
        if len(used) >= 2:
            break


METHODS = {"registers": registers, "cross": cross, "bands": bands}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("study", choices=[*METHODS, "adaptive"])
    parser.add_argument("--stages", type=Path, default=RESULTS / "adaptive.jsonl")
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=Path, default=RESULTS / "hints.jsonl")
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", nargs="+", type=int, default=[1])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--time-us", type=int, default=4200)
    args = parser.parse_args()
    groups = best([args.first])
    mod = load(args.source)
    header = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "study": args.study,
        "first": digest(args.first),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    if args.study == "adaptive":
        stages = projections([args.stages])
        header["stages"] = digest(args.stages)
        runner = partial(layer_candidates, stages=stages)
    else:
        runner = METHODS[args.study]
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done or (model, m) not in groups:
                continue
            candidates = runner(groups[model, m], model=model, m=m)
            options = list(dict.fromkeys(map(canonical, candidates)))
            if not options:
                continue
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(options)
            record = variants(mod, model, m, case, options, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
