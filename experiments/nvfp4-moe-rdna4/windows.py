"""Size the weighted BF16 scratch by processing bands of output channels in turn."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from tune import best, rows, variants


def candidates(pairs, h):
    yield pairs[0]
    panels = [p for p in pairs if len(p[1]) == 7 and p[1][1] in (64, 128)]
    used = set()
    for g, d, _, post in panels:
        if d[1] in used:
            continue
        used.add(d[1])
        yield g, d, False, post
        for parts in range(2, 1 + h // d[1]):
            if h % (d[1] * parts):
                continue
            down = (*d[:5], d[5] + (parts << 21), d[6])
            yield g, down, False, post
            width = h // parts
            other = 196 if width % 128 == 0 else 194
            yield g, down, False, post // 256 * 256 + other
        if len(used) == 2:
            break


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", nargs="+", type=int, default=[2048, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--time-us", type=int, default=4900)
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
            choices = list(dict.fromkeys(candidates(found[model, m], SHAPES[model][0])))
            random.Random(case[-1]).shuffle(choices)
            record = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
