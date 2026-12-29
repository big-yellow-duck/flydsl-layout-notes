"""Time fused peak reduction and multiple channels per dot group on short calls."""

import argparse
import math
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from rank import unique
from tune import best, rows, variants


def trials(model, gate):
    h, i, _, top = SHAPES[model]
    width = h if gate else i
    compact = 32 if not gate and top == 10 else 0
    for sub in (32,) if gate else (8, 16, 32):
        for chunk in (1, 2):
            steps = math.ceil(width / (16 * sub * chunk)) * chunk
            if steps > 6:
                continue
            for multi in (1, 2) if gate else (1, 2, 4):
                if (multi * steps > 12 and not gate) or (multi * steps > 10 and gate):
                    continue
                for pack in (0, 256):
                    for spread in (0, 512) if multi > 1 else (0,):
                        for use_buffer in (0, 1):
                            policy = (
                                compact
                                + (multi.bit_length() - 1) * 64
                                + pack
                                + spread
                                + use_buffer
                            )
                            yield (
                                int(gate),
                                chunk,
                                sub,
                                -1 - policy if gate else 1 + policy,
                            )
                            if gate and multi == 1:
                                for extra in (2, 8, 16):
                                    yield 1, chunk, sub, -1 - policy - extra


def choose(found, model, m, repeat):
    joint = [
        p for p in found[model, m] if p[2] and p[0][3] < 0 and not p[1][0] and p[1][3]
    ]
    yield from joint[:5]
    yield from found[model, m][:2]
    if repeat:
        gates = unique(
            [g for g, _, _, _ in found[model, 1] if g[0] == 1 and g[3] < 0], 6
        )
        downs = unique(
            [d for _, d, _, _ in found[model, 1] if d[0] == 0 and d[3] > 0], 6
        )
        for gate in gates:
            for down in downs:
                yield gate, down, True, 0
    else:
        g, d, _, _ = joint[0]
        for gate in trials(model, True):
            yield gate, d, True, 0
        for down in trials(model, False):
            yield g, down, True, 0


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", nargs="+", type=int, default=[1])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--time-us", type=int, default=3600)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    paths = [RESULTS / "rank.jsonl"] + ([args.repeat] if args.repeat else [])
    mod = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "trials": [digest(p) for p in paths],
        "driver": digest(__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    found = best(paths)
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
            choices = list(dict.fromkeys(choose(found, model, m, args.repeat)))
            random.Random(case[-1]).shuffle(choices)
            record = variants(mod, model, m, case, choices, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
