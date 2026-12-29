"""Screen complete prefill calls when the two projections share a layout change."""

import argparse
import random
from pathlib import Path

import torch
from common import SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from extensions import PROMPTS
from rank import canonical
from tune import best, rows, variants


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", type=int, nargs="+", default=PROMPTS)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=5500)
    parser.add_argument("--trials", type=Path, nargs="+")
    args = parser.parse_args()
    table = decisions(args.base)
    mod = load(args.source)
    propose = load(args.sweep).options
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "sweep": digest(args.sweep),
        "base": digest(args.base),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    trials = []
    if args.trials:
        meta["trials"] = [digest(path) for path in args.trials]
        trials = [best([path]) for path in args.trials]
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            current = table[model, m][1]
            proposals = propose(table, model, m, *trials)
            choices = list(dict.fromkeys(map(canonical, (current, *proposals))))
            if len(choices) == 1:
                continue
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(choices)
            result = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
