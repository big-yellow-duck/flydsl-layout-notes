"""Check persistent activation and wave dot grids against the best current pair."""

from collections import Counter, defaultdict
import argparse, json
from random import Random

from pair_wide import RUNS, load, dump, packed, freeze


def knobs(m):
    for lanes, waves, j, u in [
        (16, 16, 1, 1),
        (16, 8, 1, 2),
        (16, 4, 1, 4),
        (16, 4, 2, 2),
        (16, 8, 2, 2),
        (32, 2, 1, 4),
        (32, 4, 1, 2),
        (32, 4, 2, 2),
        (32, 8, 2, 1),
        (32, 4, 1, 1),
        (32, 8, 1, 1),
        (32, 2, 2, 2),
        (8, 8, 1, 4),
        (8, 16, 1, 2),
    ]:
        for rotate, cache, red, hot in [
            (0, 6, 1, 0),
            (1, 6, 1, 0),
            (0, 3, 0, 1),
            (3, 6, 2, 0),
        ]:
            yield dict(
                kernel="row_dot",
                lanes=lanes,
                waves=waves,
                cols=j,
                unroll=u,
                rotate=rotate,
                cache=cache,
                reduction=red,
                hot=hot,
            )
    if m <= 4:
        for w, j, t in (
            (1, 1, 2),
            (1, 1, 4),
            (1, 1, 8),
            (1, 1, 16),
            (1, 2, 4),
            (1, 2, 8),
            (2, 2, 2),
            (2, 1, 4),
            (4, 1, 4),
            (1, 4, 2),
        ):
            for inter, rot, pace in [(1, 0, 0), (0, 1, 0), (2, 1, 1), (1, 0, 2)]:
                yield dict(
                    kernel="iterate",
                    waves=w,
                    cols=j,
                    iterations=t,
                    interleave=inter,
                    rotate=rot,
                    cache=6,
                    reduction=1,
                    cadence=pace,
                )


def generate(base):
    from lab1100.rdna_linear.paired import prepare

    measured = defaultdict(list)
    for r in map(json.loads, (RUNS / "addons.jsonl").read_text().splitlines()):
        if r["id"] not in (109, 110, 118, 119):
            continue
        items = [
            q
            for q in r["results"]
            if isinstance(q["spec"], dict)
            and q["spec"]["kernel"] in ("row_dot", "iterate", "stage_a")
        ]
        measured[r["n"], r["m"]] = [
            q["spec"] for q in sorted(items, key=lambda q: q["us"])[:7]
        ]
    assert all(measured[n, m] for n in (12288, 6144, 9216) for m in (1, 2, 4))
    old = load(base + "_extra_grid")
    grid = {}
    sample = {}
    for key in load(base + "_search"):
        shape = tuple(map(int, key.split("/")[1:]))
        m, n, aux, _, _, _ = shape
        current = {prepare(shape, v) for v in old.get(key, [])}
        rng = Random(672918 + n + m)
        options = measured[n, m].copy()
        if n == 4608:
            options.extend(measured[9216, m])
        if m <= 8:
            choices = list(knobs(m))
            options.extend(rng.sample(choices, min(38, len(choices))))
        jobs = {}
        for i, cfg in enumerate(options):
            for order in [0, 1, 2] if base == "dual" and i % 3 == 0 else [0, 1]:
                v = {"config": cfg, "order": order}
                try:
                    plan = prepare(shape, v)
                except (ValueError, TypeError, KeyError):
                    continue
                if plan not in current:
                    jobs[plan] = v
        if jobs:
            grid[key] = list(jobs.values())
            if m in (1, 4, 8):
                sample[key] = [
                    vs[0]
                    for k in ("iterate", "row_dot")
                    if (vs := [v for v in grid[key] if v["config"]["kernel"] == k])
                ] + grid[key][:: max(1, len(jobs) // 6)]
    print(base, Counter(v["config"]["kernel"] for vs in grid.values() for v in vs))
    dump(RUNS / (base + "_dot_grid.json"), grid)
    dump(RUNS / (base + "_dot_sample.json"), sample)


def challenge(base):
    winners = freeze([RUNS / (base + "_dot_scan.jsonl")], keep=4)
    assert winners.keys() == load(base + "_dot_grid").keys()
    prior = load(base + "_pre_dot")
    for key, values in winners.items():
        values.extend(prior[key])
        assert len(set(map(packed, values))) == len(values)
    dump(RUNS / (base + "_dot_short.json"), winners)


def merge(base):
    winners = freeze([RUNS / (base + "_dot_rerun.jsonl")])
    assert winners.keys() == load(base + "_dot_short").keys()
    before = load(base + "_pre_dot")
    print(
        "changes",
        Counter(v[0]["config"]["kernel"] for k, v in winners.items() if before[k] != v),
    )
    before.update(winners)
    dump(RUNS / (base + "_final.json"), before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["generate", "challenge", "merge"])
    ap.add_argument("base", choices=["dual", "qsa"])
    a = ap.parse_args()
    globals()[a.action](a.base)
