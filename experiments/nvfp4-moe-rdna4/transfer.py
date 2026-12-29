"""Recheck every nominated label of a geometry at each of its 14 token counts."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from tune import rows, variants


def candidates(table, name):
    labels = {}
    for j in range(14):
        m = 1 << j
        specialist, selector = table[name, m]
        labels.setdefault(selector, []).append(m)
        if selector != specialist:
            labels.setdefault(specialist, []).append(-m)
    return labels


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "fourteenth.jsonl")
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[1 << j for j in range(14)]
    )
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--time-us", type=int, default=4800)
    args = parser.parse_args()
    baseline = decisions(args.base)
    mod = load(args.source)
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "base": digest(args.base),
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
    for name in args.models:
        labels = candidates(baseline, name)
        for m in args.ms:
            if (name, m) in done:
                continue
            options = list(labels)
            case = matched_inputs(name, m, mib=256)
            assert samples(name, m)["counts"] == case[-2]
            random.Random(case[-1]).shuffle(options)
            result = variants(mod, name, m, case, options, args.rounds, args.time_us)
            for trial in result["runs"]:
                trial["labels"] = labels[trial["plan"]]
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
