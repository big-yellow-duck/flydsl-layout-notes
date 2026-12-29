"""Fold recorded confirmation runs into a new baseline without changing any timings."""

import argparse
from pathlib import Path

from common import append, digest
from confirm import choose, decisions
from tune import restore, rows


def history(paths):
    current = {}
    last = None
    for path in paths:
        data = rows(path)
        header = next(data)
        if "baseline" not in header or "patches" in header or "check" in header:
            if current:
                raise ValueError(
                    "Start a series with the ranking or a combined baseline."
                )
            current = decisions(path)
        else:
            assert header["baseline"] == last
            seen = set()
            for item in data:
                key = item["model"], item["m"]
                assert key not in seen
                seen.add(key)
                result = choose(item, current[key])
                assert item["changes"] == result["changes"]
                pair = tuple(restore(item[k]) for k in ("specialist", "selector"))
                assert pair == (result["specialist"], result["selector"])
                current[key] = pair
        last = digest(path)
    return current


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("series", type=Path, nargs="+")
    args = parser.parse_args()
    current = history(args.series)
    if args.out.exists():
        raise ValueError("Use a new output.")
    append(
        args.out,
        {
            "baseline": digest(args.series[0]),
            "driver": digest(__file__),
            "patches": [digest(t) for t in args.series[1:]],
        },
    )
    for (model, m), (specialist, selector) in current.items():
        append(
            args.out,
            {"model": model, "m": m, "specialist": specialist, "selector": selector},
        )
    print(
        len(current),
        "cases,",
        sum(a != b for a, b in current.values()),
        "cross-domain dispatches",
    )


if __name__ == "__main__":
    main()
