"""Explore cache policy changes independently for packed weights, scales and activations."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from rank import unique
from tune import best, rows, variants


def modifiers():
    for weight in range(7):
        for scales in dict.fromkeys((0, weight, 1)):
            yield weight, scales
        if weight > 1:
            yield 0, weight


def native(layout):
    head, chunk, lanes, mode = layout
    assert chunk in (1, 2) and mode != 0
    for w, s in modifiers():
        code = ((abs(mode) - 1) | 1) + 1 + 1024 * w + 8192 * s
        yield head, chunk, lanes, -code if mode < 0 else code


def panel(layout):
    for w, s in modifiers():
        yield (*layout[:5], layout[5] + (w << 30) + (s << 33), layout[6])
    for a in range(1, 7):
        yield (*layout[:5], layout[5] + (a << 27), layout[6])


def options(ranking, m):
    yield from ranking[:3]
    if m < 16:
        found = [
            p
            for p in ranking
            if p[2]
            and p[0][3] < 0
            and p[1][0] == 0
            and p[1][3] > 0
            and p[0][1] < 4
            and p[1][1] < 4
        ]
        if not found:
            return
        g, d, _, _ = found[0]
        for candidate in unique((p[0] for p in found), 2):
            for c in native(candidate):
                yield c, d, True, 0
        for candidate in unique((p[1] for p in found), 2):
            for c in native(candidate):
                yield g, c, True, 0
        return
    for side in range(2):
        picked = next(
            (p for p in ranking if len(p[side]) == 7 and not p[side][5] & 64), None
        )
        if not picked:
            continue
        yield picked
        for c in panel(picked[side]):
            yield (
                (picked[0], c, False, picked[3])
                if side
                else (c, picked[1], False, picked[3])
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1, 512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--time-us", type=int, default=3750)
    args = parser.parse_args()
    mod = load(args.source)
    paths = [RESULTS / n for n in ("rank.jsonl", "fan-full.jsonl")]
    groups = [best([p]) for p in paths]
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "trials": [digest(p) for p in paths],
        "mib": 256,
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            choices = list(dict.fromkeys(options(groups[int(m < 16)][model, m], m)))
            random.Random(case[-1]).shuffle(choices)
            record = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
