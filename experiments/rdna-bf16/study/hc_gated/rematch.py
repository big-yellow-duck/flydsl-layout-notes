"""Combine finalists timed on separate grids for a common head-to-head screen."""

import argparse
import json
from pathlib import Path
from .review import rank, parse, route_key, save, packed


def pool(old, split, more, sizes):
    base = rank(old)
    extra = rank(split)
    rows = {}
    for k, values in base.items():
        arch, m, pitch = parse(k)
        if m not in sizes:
            continue
        sub = extra.get(route_key(arch, m, 272), [])
        options = [v for _, v in values[:5]] + [v for _, v in sub[:6]]
        for scores in (values, sub):
            for activation in (True, False):
                for _, spec in scores:
                    if spec["silu"] == activation:
                        options.append(spec)
                        break
        for grid in more:
            if k in grid:
                nominees = grid[k]
                options.extend(nominees if isinstance(nominees, list) else [nominees])
        rows[k] = list({packed(v): v for v in options}.values())
    assert {parse(k)[1:] for k in rows} == {(m, p) for m in sizes for p in (256, 272)}
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--old", type=Path, nargs="+", required=True)
    p.add_argument("--split", type=Path, nargs="+", required=True)
    p.add_argument("--more", type=Path, nargs="+", default=[])
    p.add_argument("--ms", type=lambda t: tuple(map(int, t.split(","))), required=True)
    a = p.parse_args()
    # A campaign can include an extra challenger set nominated separately
    # after its initial ISA pass. Preserve that input next to the output plan.
    extra = a.out.with_suffix(".extra.json")
    if extra.is_file() and extra not in a.more:
        print("Including additional nominees from", extra)
        a.more.append(extra)
    plans = pool(a.old, a.split, [json.loads(j.read_bytes()) for j in a.more], a.ms)
    print(len(plans), sum(map(len, plans.values())))
    save(a.out, plans)
