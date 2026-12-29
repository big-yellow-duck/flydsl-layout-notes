"""Test early down reads during decode and direct FP32 accumulation during prefill."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from rank import canonical
from tune import rows, variants


def warm(plan):
    gate, down, direct, post = plan
    if not direct or gate[-1] >= 0 or down[0] != 0 or down[-1] <= 0:
        return
    for amount in range(1, 8):
        for early in (0, 1):
            for segments in (0, 1, 2):
                for tail in (0, 1):
                    if tail and amount >= 6:
                        continue
                    flag = amount + 8 * early + 16 * segments + 64 * tail
                    other = (*gate[:3], gate[3] - (flag << 21))
                    yield other, down, True, post


def accumulate(plan, h):
    gate, down, _, post = plan
    if len(down) != 7:
        return
    bm, bn, bk, gm, gn, flags, u = down
    layouts = [
        down,
        (64, 128, 64, 32, 32, 516, 1),
        (128, 64, 64, 64, 16, 516, 1),
        (128, 128, 64, 32, 64, 516, 1),
        (64, 64, 64, 32, 32, 4, 1),
    ]
    # Give atomics the same BF16 route rounding. Include clearing the
    # accumulator and converting the result back to BF16 in the graph.
    for bm, bn, bk, gm, gn, flags, u in layouts:
        if h % bn:
            continue
        bits = (flags & ~((1023 << 17) | 256)) | (1 << 54)
        for count in (1, 2, 4, 8):
            if h % (count * bn):
                continue
            code = bits | ((count << 21) if count > 1 else 0)
            yield gate, (bm, bn, bk, gm, gn, code, u), False, post // 256 * 256


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "fourth.jsonl")
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", type=int, nargs="+", default=[1, 2048, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=6200)
    args = parser.parse_args()
    choices = decisions(args.base)
    module = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "base": digest(args.base),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            old = choices[model, m][1]
            candidates = warm(old) if m == 1 else accumulate(old, SHAPES[model][0])
            opts = list(dict.fromkeys(map(canonical, [old, *candidates])))
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(opts)
            result = variants(module, model, m, case, opts, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
