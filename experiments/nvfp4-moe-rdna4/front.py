"""Compare a compact worklist with and without concurrent token encoding."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from rank import canonical
from tune import rows, variants


def options(plans, model, m):
    _, _, experts, slots = SHAPES[model]
    yield from plans
    for g, d, direct, post in dict.fromkeys(plans):
        if direct:
            continue
        routes = m * slots
        for width in range(4):
            threads = 128 << width
            if threads < experts:
                continue
            for retain in (0, 1):
                if retain and routes > 32 * threads:
                    continue
                for merge in (0, 1):
                    code = 1 + width + 4 * retain + 8 * merge
                    yield g, d, False, post + (code << 18)
                    if merge:
                        # Keep the activation permutation and change the wave reduction.
                        current = post // 8192
                        token = ((current - 1) % 16) ^ 8
                        yield (
                            g,
                            d,
                            False,
                            (post % 8192) + ((token + 1) << 13) + (code << 18),
                        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "seventh.jsonl")
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512, 1024, 2048]
    )
    parser.add_argument("--rounds", type=int, default=14)
    parser.add_argument("--time-us", type=int, default=5800)
    args = parser.parse_args()
    mod = load(args.source)
    baseline = decisions(args.base)
    header = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "base": digest(args.base),
        "time_us": args.time_us,
        "rounds": args.rounds,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in SHAPES:
        for m in args.ms:
            if (model, m) in done or m * SHAPES[model][-1] > 16384:
                continue
            plans = baseline[model, m]
            if all(p[2] for p in plans):
                continue
            choices = list(dict.fromkeys(map(canonical, options(plans, model, m))))
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(choices)
            result = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
