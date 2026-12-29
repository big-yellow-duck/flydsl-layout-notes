"""Require an independent repeated improvement for a cross-domain dispatch."""

import argparse
from pathlib import Path

from common import append, digest
from confirm import decisions
from neighbors import crossing
from tune import restore, rows


def resolved(base, check):
    plans = decisions(base)
    data = rows(check)
    meta = next(data)
    assert meta["base"] == digest(base) and meta["crossings"]
    pending = {key for key, (a, b) in plans.items() if a != b}
    for item in data:
        key = item["model"], item["m"]
        pending.remove(key)
        decision = crossing(item, plans[key])
        for name in ("switch", "versus"):
            assert item[name] == decision[name]
        assert restore(item["selector"]) == decision["selector"]
        plans[key] = decision["specialist"], decision["selector"]
    assert not pending
    return plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    entries = resolved(args.base, args.check)
    if args.out.exists():
        raise ValueError("Choose a new output")
    append(
        args.out,
        {
            "baseline": digest(args.base),
            "driver": digest(__file__),
            "check": digest(args.check),
        },
    )
    for (name, m), (domain, auto) in entries.items():
        append(
            args.out, {"model": name, "m": m, "specialist": domain, "selector": auto}
        )
    print(
        len(entries),
        "presets,",
        sum(a != b for a, b in entries.values()),
        "cross-domain wins",
    )


if __name__ == "__main__":
    main()
