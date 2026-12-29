"""Recheck one geometry rule per projection on a fresh matched draw."""

import argparse
from pathlib import Path

import torch
from common import SHAPES, append, device, digest, load, matched_inputs
from confirm import decisions
from pack_grid import PLAIN, parse, trial
from pick_layout import RANGES, collect, rank, shortlist
from tune import rows


def choose(data, model, section):
    start, stop = RANGES[section]
    ms = [2**p for p in range(14) if start <= 2**p <= stop]
    fixed = {}
    for side in ("both", "gate", "down"):
        scores = rank(data, model, side, ms)
        fixed[side] = shortlist(scores)
    options = {"row": (PLAIN, PLAIN)}

    def add(name, left, right):
        if (left, right) not in options.values():
            options[name] = left, right

    for side, layouts in fixed.items():
        for label in layouts:
            view = parse(label)
            add(
                side + "-" + label,
                view if side != "down" else PLAIN,
                view if side != "gate" else PLAIN,
            )
    for left in fixed["gate"]:
        for right in fixed["down"]:
            add("mixed-" + left + "-" + right, parse(left), parse(right))
    return options


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=list(SHAPES), default=list(SHAPES)
    )
    parser.add_argument("--select", choices=RANGES, default="prefill")
    parser.add_argument("--test", choices=RANGES, default="prefill")
    parser.add_argument("--offset", type=int, default=701)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--time-us", type=int, default=8500)
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--load-time", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    meta = {
        "device": device(),
        "source": digest(args.source),
        "base": digest(args.base),
        "driver": digest(__file__),
        "files": {f.name: digest(f) for f in args.files},
        "helpers": {
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in ("pack_grid", "repack", "pick_layout")
        },
        **{
            k: v
            for k, v in vars(args).items()
            if not isinstance(v, Path) and k != "files"
        },
    }
    data = collect(args.files)
    table = decisions(args.base)
    mod = load(args.source)
    done = set()
    if args.out.exists():
        stream = rows(args.out)
        assert next(stream) == meta
        done = {(r["model"], r["m"]) for r in stream}
    else:
        append(args.out, meta)
    start, stop = RANGES[args.test]
    for model in args.models:
        h, i, e, top = SHAPES[model]
        variants = choose(data, model, args.select)
        for m in (2**p for p in range(14) if start <= 2**p <= stop):
            if (model, m) in done:
                continue
            plan = table[model, m][1]
            case = matched_inputs(model, m, mib=args.mib, offset=args.offset)
            record = trial(mod, plan, (m, h, e, i, top), case, variants, args)
            append(args.out, {"model": model, "m": m, "plan": plan, **record})
            winners = {
                s: round(p["saved_pct"], 2)
                for s, p in record["paired"].items()
                if p["both_halves"]
            }
            print(model, m, len(variants), winners, flush=True)
            del case


if __name__ == "__main__":
    main()
