"""Tune the two fused projections together on the shortest calls."""

import argparse
import math
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from rank import unique
from tune import best, rows, variants


def options(model, m, found):
    _, i, _, top = SHAPES[model]
    direct = [p for p in found if p[2]]
    yield from direct[:5]
    gates = unique((g for g, _, _, _ in direct if g[-1] < 0), 2)
    if not gates:
        gates = [(1, 1, 32, -1)]
    compact = 32 if top == 10 else 0
    downs = []
    for sub in (4, 8, 16, 32):
        for chunk in (1, 2, 4):
            if math.ceil(i / (16 * chunk * sub)) * chunk > 8:
                continue
            for flags in (1, 2) if chunk < 4 else (1,):
                downs.append((0, chunk, sub, compact + flags))
    common = unique(
        [d for _, d, _, _ in direct if d[0] == 0 and d[-1] > 0]
        + [(0, 2, 16, 1), (0, 1, 32, 1)],
        3,
    )
    d0 = (0, common[0][1], common[0][2], compact + 1)
    for d in downs:
        for g in unique(gates + [direct[0][0]], 3):
            yield g, d, True, 0
    for g in unique(gates + [(1, 1, 32, -1), (1, 2, 32, -1)], 3):
        for waves in range(4):
            for strip in (0, 8, 16, 24):
                for buf in (0, 1) if g[1] < 4 else (0,):
                    if waves == 3 and strip > 0:
                        continue
                    if waves > 0 and strip > 0 and g != gates[0]:
                        continue
                    gate = (*g[:3], -(1 + buf + 2 * waves + strip))
                    yield gate, d0, True, 0


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", nargs="+", type=int, default=[1])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--time-us", type=int, default=4500)
    parser.add_argument("--mib", type=int, default=256)
    args = parser.parse_args()
    mod = load(args.source)
    trial = RESULTS / "tiny.jsonl"
    chosen = best([trial])
    header = {
        "device": device(),
        "source": digest(args.source),
        "trial": digest(trial),
        "driver": digest(__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": args.mib,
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
            case = matched_inputs(model, m, mib=args.mib)
            assert case[-2] == samples(model, m)["counts"]
            plans = list(dict.fromkeys(options(model, m, chosen[model, m])))
            record = variants(mod, model, m, case, plans, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
