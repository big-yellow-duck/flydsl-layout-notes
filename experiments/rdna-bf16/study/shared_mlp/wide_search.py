"""Freeze larger shared-expert candidates before new independent measurements."""

from argparse import ArgumentParser
from itertools import product
import json
import math
from pathlib import Path
from statistics import median, mean
from types import SimpleNamespace

from hc_gated.review import save, score, packed
from .review import records, validate, publish
from .wide_bench import signature

HERE = Path(__file__).resolve().parent
MS = (16, 24, 32, 40, 48, 56, 64, 128, 256, 512, 1024, 1856, 2048, 4096, 6336, 8192)


def ranking(plan, paths, tp):
    samples = {k: [] for k in plan}
    for p in paths:
        seen = {k: [] for k in plan}
        timing = {k: [] for k in plan}
        for row in records(p):
            key = row["key"]
            row["aa"] = True
            count = len(row["specs"]) + 3
            assert row["mode"] == "screen" and row["tp"] == tp
            assert row["offset"] == len(seen[key])
            assert len(row["errors"]) == count and max(row["errors"]) < 0.008
            assert row["errors"][:2] == [0, 0]
            assert all(math.isfinite(v) and v >= 0 for v in row["errors"])
            assert len(row["orders"]) == row["rounds"] >= 4 and all(
                sorted(v) == list(range(count)) for v in row["orders"]
            )
            assert all(
                len(group) == count
                and all(
                    len(v) == row["rounds"] and all(0 < t < 1e6 for t in v)
                    for v in group
                )
                for group in row["times"].values()
            )
            seen[key].extend(row["specs"])
            timing[key].extend(score(row, j) for j in range(3, count))
        assert seen == plan
        for k, values in timing.items():
            samples[k].append(values)

    def metric(t):
        return min(t) * 0.8 + mean(t) * 0.2

    return {
        k: sorted(
            [
                (metric(q), c)
                for c, q in zip(plan[k], zip(*times, strict=True), strict=True)
            ],
            key=lambda pair: (-pair[0], packed(pair[1])),
        )
        for k, times in samples.items()
    }


def nominate(plan, paths, tp, top):
    scores = ranking(plan, paths, tp)
    joint = {}
    for k in sorted(plan):
        arch, s, stage = k.split("/")
        if stage == "down":
            continue
        assert stage == "up"
        assert int(s) in MS
        up = scores[k]
        down = scores[f"{arch}/{s}/down"]
        print(
            arch,
            tp,
            s,
            "best up/down vs faster control",
            round(up[0][0] * 100, 1),
            round(down[0][0] * 100, 1),
        )
        # Allow either single projection to stay independent. Only the full
        # two-stage experiment can nominate a result for a fresh holdout.
        joint[f"{arch}/{s}/shared"] = [
            dict(up=a, down=b)
            for a, b in product(
                [None] + [c for _, c in up[:top]], [None] + [c for _, c in down[:top]]
            )
            if a or b
        ]
    assert 2 * len(joint) == len(scores)
    return joint


def freeze(plan, runs, single):
    rotation = validate(runs, "joint", plan, 40)
    hot = validate(single, "joint", plan, 1)
    frozen = {}
    for k, options in plan.items():
        samples = rotation[k] + hot[k]

        def metric(j, samples=samples):
            values = [score(row, j + 3) for row in samples]
            return min(values) + 0.2 * mean(values)

        best = max(range(len(options)), key=metric)
        frozen[k] = [options[best]]
        print(k, "choice", best, round(100 * metric(best), 1))
    return frozen


def confirm(folder, tp, mode, routes, *, verify=True):
    table = folder / "hold.json"
    control = folder.parent / "controls.json"
    plan = json.loads(table.read_bytes())
    expected = signature(HERE, table, control)
    selected = SimpleNamespace(
        runs=[folder / mode / f"rotate{i}.jsonl" for i in (0, 1)],
        single=[folder / mode / f"single{i}.jsonl" for i in (0, 1)],
        csv=folder / mode / "results.csv",
        routes=routes,
        verify=verify,
        wide=MS,
    )
    for subset in (selected.runs, selected.single):
        for i, file in enumerate(subset):
            for r in records(file):
                assert r["source_sha"] == expected and r["activation"] == mode
                assert r["tp"] == tp and r["rank"] == (i if tp == 2 else 0)
                assert r["offset"] == 0
                early, late = r["rounded_silu_differences"], r["fp32_silu_differences"]
                good, bad = (early, late) if mode == "hip" else (late, early)
                assert (
                    0 <= good <= max(2, r["elements"] // 1000)
                    and good < bad <= r["elements"]
                )
    return publish(selected, plan)


def describe(files):
    for path in files:
        for row in records(path):
            if row["mode"] != "screen":
                continue
            med = list(map(median, row["times"]["rotate"]))
            winner = min(range(3, len(med)), key=med.__getitem__)
            c = row["specs"][winner - 3]
            print(
                row["tp"],
                row["key"],
                *(
                    round(x, 2)
                    for x in [
                        med[0],
                        med[2],
                        med[winner],
                        100 * (1 - med[winner] / min(med[:3])),
                    ]
                ),
                *(c[k] for k in ["bm", "bn", "waves_k", "unroll"]),
                round(max(row["errors"]), 5),
            )


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("describe", "nominate", "freeze", "confirm"))
    ap.add_argument("output", type=Path, nargs="?")
    ap.add_argument("--tp", type=int, choices=(1, 2))
    ap.add_argument("--top", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--runs", nargs="+", type=Path)
    ap.add_argument("--single", nargs="+", type=Path)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.action == "describe":
        describe(a.runs)
    elif a.action == "confirm":
        hip = confirm(a.folder, a.tp, "hip", a.routes, verify=a.verify)
        compiled = confirm(a.folder, a.tp, "compiled", a.routes, verify=a.verify)
        both = {k: v for k, v in hip.items() if compiled.get(k) == v}
        if a.verify:
            assert both == json.loads(a.output.read_bytes())
        else:
            save(a.output, both)
        print(
            "Retained",
            len(both),
            "of",
            len(json.loads((a.folder / "hold.json").read_bytes())),
            "with both activations",
        )
    else:
        plan = json.loads(a.plan.read_bytes())
        result = (
            nominate(plan, a.runs, a.tp, a.top)
            if a.action == "nominate"
            else freeze(plan, a.runs, a.single)
        )
        save(a.output, result)
