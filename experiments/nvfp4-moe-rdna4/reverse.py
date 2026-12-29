"""Compare route-order writes with expert-order writes and an inverse gather."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from tune import best, rows, variants


def trials(found, h):
    yield from found[:2]
    panels = [p for p in found if len(p[1]) == 7]
    selected = []
    for p in panels:
        d = p[1]
        if not any(prev[1][:5] == d[:5] for prev in selected):
            selected.append(p)
            if len(selected) == 2:
                break
    for gate, down, _, post in selected:
        for index, stripe in enumerate((0, 32, 64, 128, 256, 512, 1024)):
            if stripe and h % stripe:
                continue
            for inverse in (0, 1):
                code = 2 * index + inverse
                alt = (*down[:5], down[5] + (code << 17), down[6])
                yield gate, alt, False, post
                if index in (0, 2, 4):
                    yield gate, alt, False, post // 256 * 256 + 196


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--time-us", type=int, default=4000)
    parser.add_argument("--trial", type=Path, default=RESULTS / "rank.jsonl")
    args = parser.parse_args()
    mod = load(args.source)
    found = best([args.trial])
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "trial": digest(args.trial),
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
            choices = list(dict.fromkeys(trials(found[model, m], SHAPES[model][0])))
            random.Random(case[-1]).shuffle(choices)
            record = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
