"""Compare tile-specific and expert-specific K starts on skewed routes."""

import argparse
from pathlib import Path
from statistics import median

import torch
from common import append, device, digest, load, matched_inputs, paired
from confirm import consistent, decisions
from phase import encode
from repeat import check
from tune import restore, variants

MASK = encode(1023)


def policies(plan):
    gate, down, direct, finish = plan
    policy = gate[-1] >> 39 & 31
    assert policy in (11, 12)
    stride = 1 << (policy - 9)
    for name, code in (
        ("tile", policy),
        ("zero", 0),
        ("column", policy - 8),
        ("expert", 32 + 256 + 17 * stride),
    ):
        g = *gate[:6], (gate[-1] & ~MASK) | encode(code)
        yield name, (g, down, direct, finish)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--offset", type=int, default=401)
    args = p.parse_args()
    table = decisions(args.base)
    module = load(args.source)
    assert not args.out.exists()
    append(
        args.out,
        {
            "device": device(),
            "driver": digest(__file__),
            "source": digest(args.source),
            "base": digest(args.base),
            "count": args.count,
            "rounds": args.rounds,
            "offset": args.offset,
        },
    )
    for model, m in (("Qwen4", 256), ("Qwen4", 1024), ("Qwen3", 256), ("Qwen3", 512)):
        plans = dict(policies(table[model, m][1]))
        stress = {}
        for name, plan in plans.items():
            skew = check(module, model, m, plan, args.offset, True, args.count)
            counts = {
                key: max(r[key] for r in skew["replays"])
                for key in ("order", "mid", "sm", "mid8", "parts", "output")
            }
            stress[name] = skew["replays"]
            if name != "tile":
                assert all(n == 0 for key, n in counts.items() if key != "order"), (
                    name,
                    counts,
                )
            print(model, m, name, counts, flush=True)
        case = matched_inputs(model, m, mib=256)
        result = variants(
            module, model, m, case, plans.values(), args.rounds, 8500, captures=2
        )
        us = {restore(v["plan"]): v["us"] for v in result["runs"]}
        assert len(us) == len(plans)
        old = us[plans["tile"]]
        comparison = {
            k: {**paired(old, us[v]), "both_halves": consistent(old, us[v])}
            for k, v in plans.items()
        }
        result.update({"variants": plans, "skew": stress, "paired": comparison})
        append(args.out, result)
        print("us", {k: round(median(us[v]), 3) for k, v in plans.items()}, flush=True)
        del case


if __name__ == "__main__":
    main()
