"""Compare unforced vLLM dispatch before and after tuning, including graph replay."""

import argparse
from pathlib import Path

from measure import launch
from reference import baseline
from routes import load, skew, traces
from sweep import backend, bench, compare, digest, layout, run_file

SEEDS = {
    "primary": 0,
    "holdout": 712345,
    "biased": 112233,
    "recorded": 0,
    "edge_uniform": 628917,
    "edge_biased": 642111,
}


def edges(model):
    """Both sides of each original or revised change in kernel configuration."""
    h, i, e, k = bench.SHAPES[model]
    modules = (baseline(), launch)
    points = set()
    last = None
    for m in range(1, 8193):
        shape = m, k, e, h, i
        now = [layout(mod, mod.workspace_plan(*shape), shape) for mod in modules]
        if last and now != last:
            points.update((m - 1, m))
        last = now
    return sorted(points)


def cases(suite):
    if suite == "recorded":
        for key, model, m, path in traces():
            yield key, (model, m, path)
        return
    for model in bench.SHAPES:
        sizes = edges(model) if suite.startswith("edge_") else (2**n for n in range(14))
        for m in sizes:
            yield f"{suite}/{model}-{m}", (model, m, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("suite", choices=tuple(SEEDS))
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--changed-only", action="store_true")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    old = baseline()
    assert old is not launch
    variants = {"before": (old, None), "after": (launch, None)}
    meta = {
        "environment": bench.metadata(),
        "suite": args.suite,
        "rounds": args.rounds,
        "independent": args.independent,
        "changed_only": args.changed_only,
        "stress": args.stress,
        "files": {key: backend(mod) for key, (mod, _) in variants.items()},
    }

    def changed(model, m, path):
        h, i, e, k = bench.SHAPES[model]
        shape = m, k, e, h, i
        return layout(old, old.workspace_plan(*shape), shape) != layout(
            launch, launch.workspace_plan(*shape), shape
        )

    def run(model, m, path):
        routing = None
        if path:
            routing = load(path)
        elif args.suite in ("biased", "edge_biased"):
            routing = skew(model, m, (78131 if args.suite == "biased" else 259139) + m)
        offset = SEEDS[args.suite]
        row = compare(
            model,
            m,
            variants,
            args.rounds,
            offset,
            routing,
            replay=True,
            independent=args.independent,
            stress=args.stress,
        )
        if path:
            row["trace"] = digest(path)
        return row

    jobs = {
        k: v
        for k, v in cases(args.suite)
        if (not args.cases or k in args.cases)
        and (not args.changed_only or changed(*v))
    }
    run_file(args.output, meta, jobs, run)


if __name__ == "__main__":
    main()
