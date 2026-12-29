"""Retune each size using neighboring winners, then check every domain crossing."""

import argparse
import random
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs, paired
from compare import samples
from confirm import consistent, decisions
from rank import canonical
from tune import restore, rows, variants


def candidates(table, model, m):
    current = table[model, m]
    yield from current
    for neighbor in (m // 2, m * 2, m // 4, m * 4):
        if (model, neighbor) not in table:
            continue
        for other in dict.fromkeys(table[model, neighbor]):
            # A complete neighboring plan can cross from direct to grouped
            # scheduling. Mixed projections must agree on the route order.
            yield other
            a, b, ordered, post = other
            for gate, down, direct, finish in dict.fromkeys(current):
                if ordered != direct:
                    continue
                yield a, down, direct, finish
                yield gate, b, direct, finish
                yield gate, down, direct, post
                if neighbor in (m // 2, m * 2):
                    yield a, b, direct, finish
                    yield a, down, direct, post
                    yield gate, b, direct, post


def crossing(record, incumbents):
    domain, alternative = incumbents
    times = {restore(t["plan"]): t["us"] for t in record["runs"]}
    selected = alternative if consistent(times[domain], times[alternative]) else domain
    return {
        "specialist": domain,
        "selector": selected,
        "versus": paired(times[domain], times[alternative]),
        "switch": selected != domain,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "fifth.jsonl")
    parser.add_argument("--crossings", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=5500)
    args = parser.parse_args()
    table = decisions(args.base)
    module = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "base": digest(args.base),
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
        "crossings": args.crossings,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in SHAPES:
        for j in range(14):
            m = 1 << j
            if (model, m) in done:
                continue
            old = table[model, m]
            if args.crossings:
                if old[0] == old[1]:
                    continue
                opts = list(old)
            else:
                opts = list(dict.fromkeys(map(canonical, candidates(table, model, m))))
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(opts)
            result = variants(module, model, m, case, opts, args.rounds, args.time_us)
            if args.crossings:
                result.update(crossing(result, old))
                print(
                    "Cross-domain speedup confirmed",
                    result["switch"],
                    result["versus"],
                    flush=True,
                )
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
