"""HC candidates for the remaining full decode captures at max_num_seqs=64."""

import argparse
import itertools
import json
from pathlib import Path
from .plans import ARCHES, pack, route_key, parse
from .review import packed, save, rank

MS = (48, 56)


def options(arch, path):
    from .search import tiles
    from .split_search import splits
    from .wmma import WmmaConfig, parameters

    previous = []
    for name in (
        "graph_final",
        "eager_final",
        "graph",
        "eager",
        "graph_live",
        "eager_live",
    ):
        file = path.parent / f"{name}.json"
        if not file.exists():
            continue
        for key, s in json.loads(file.read_bytes()).items():
            if parse(key)[1] in (24, 32, 40, 64, 128) and s["kernel"] in (
                "wmma",
                "split",
            ):
                previous.append(s)
    result = {}
    for m in MS:
        choices = [pack("wmma", v) for v in tiles(arch, m, 112)]
        choices.extend(splits(arch, m, 54))
        for v in previous:
            if v["kernel"] == "wmma":
                v = dict(v, group_m=1)
            choices.extend([v, dict(v, silu=not v["silu"])])
        if m == 48:
            for wn, bk, order, silu, early in itertools.product(
                (1, 2), (32, 64, 128), (0, 1), (False, True), (False, True)
            ):
                c = WmmaConfig(
                    48,
                    16 * wn,
                    bk,
                    1,
                    wn,
                    1,
                    0 if order else (3 if arch == "gfx1201" else 6),
                    order,
                    silu,
                    early,
                )
                try:
                    parameters(m, c)
                except ValueError:
                    continue
                choices.append(pack("wmma", c))
        result[route_key(arch, m, 272)] = list({packed(c): c for c in choices}.values())
    save(path, result)
    print(arch, len(result), sum(map(len, result.values())))


def nominees(arch, logs, plan):
    assert len(logs) in (1, 2)
    cm = [rank([f]) for f in logs]
    raw = json.loads(plan.read_bytes())
    assert all(set(r) == set(raw) for r in cm)
    result = {}
    for m in MS:
        key = route_key(arch, m, 272)
        expected = set(map(packed, raw[key]))
        selected = []
        for r in cm:
            pool = r[key]
            assert {packed(v) for _, v in pool} == expected
            selected.extend(v for _, v in pool[:8])
            for kernel, silu in itertools.product(("wmma", "split"), (False, True)):
                selected.extend(
                    [v for _, v in pool if v["kernel"] == kernel and v["silu"] == silu][
                        :2
                    ]
                )
        for pitch in (256, 272):
            result[route_key(arch, m, pitch)] = list(
                {packed(v): v for v in selected}.values()
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("out", type=Path)
    p.add_argument("--logs", type=Path, nargs="+")
    p.add_argument("--plan", type=Path)
    a = p.parse_args()
    if a.logs:
        choices = nominees(a.arch, a.logs, a.plan)
        save(a.out, choices)
        print(a.arch, len(choices), sum(map(len, choices.values())))
    else:
        options(a.arch, a.out)
