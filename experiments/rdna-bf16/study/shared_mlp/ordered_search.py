"""Nominate, freeze and qualify ordered shared-expert schedules."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from hc_gated.review import packed, save
from .review import publish, records
from .wide_search import HERE, ranking, freeze
from .ordered_bench import signature


def shortlist(plan, paths, tp, top):
    scores = ranking(plan, paths, tp)
    mismatches = {k: set() for k in scores}
    for p in paths:
        for row in records(p):
            assert row["changes"][:2] == [0, 0] and row["activation"] == "compiled"
            for cfg, count in zip(row["specs"], row["changes"][3:], strict=True):
                if count:
                    mismatches[row["key"]].add(packed(cfg))
    result = {}
    for key in sorted(plan):
        arch, m, stage = key.split("/")
        if stage == "down":
            continue
        assert stage == "up" and 1 <= int(m) <= 8
        groups = []
        for s in ("up", "down"):
            name = f"{arch}/{m}/{s}"
            good = [
                (v, c) for v, c in scores[name] if packed(c) not in mismatches[name]
            ]
            print(
                name,
                len(good),
                "exact of",
                len(scores[name]),
                round(100 * good[0][0], 2) if good else None,
            )
            groups.append([c for _, c in good[:top]])
        if all(groups):
            result[f"{arch}/{m}/shared"] = [
                dict(up=a, down=b) for a, b in product(*groups)
            ]
    assert result, "No bitwise-identical schedules"
    return result


def select(plan, runs, single):
    selected = freeze(plan, runs, single)
    for p in (*runs, *single):
        for r in records(p):
            assert r["activation"] == "compiled" and r["changes"][:2] == [0, 0]
            if r["key"] in selected:
                (cfg,) = selected[r["key"]]
                if r["changes"][r["specs"].index(cfg) + 3]:
                    del selected[r["key"]]
    assert selected
    return selected


def confirm(folder, tp, mode, routes, *, verify=True):
    table = folder / "hold.json"
    control = folder.parent / "controls.json"
    plan = json.loads(table.read_bytes())
    expected = signature(HERE, table, control)
    args = SimpleNamespace(
        runs=[folder / mode / f"rotate{i}.jsonl" for i in (0, 1)],
        single=[folder / mode / f"single{i}.jsonl" for i in (0, 1)],
        csv=folder / mode / "results.csv",
        routes=routes,
        verify=verify,
        subset=True,
    )
    disallowed = set()
    for paths in (args.runs, args.single):
        for i, path in enumerate(paths):
            for r in records(path):
                assert r["source_sha"] == expected and r["activation"] == mode
                assert r["tp"] == tp and r["rank"] == (i if tp == 2 else 0)
                assert (
                    r["offset"] == 0
                    and r["changes"][:2] == [0, 0]
                    and len(r["changes"]) == 4
                )
                assert set(r["parts"]) == {"swiglu", "sigmoid", "isolated_down"}
                if any(r["parts"].values()) or r["changes"][3]:
                    arch, m, stage = r["key"].split("/")
                    pitch = 2048 if arch == "gfx1201" else 2112
                    disallowed.add(f"{arch}/{m}/{1024 // tp}/2048/{pitch}")
    wins = publish(args, plan)
    if disallowed:
        print("Numerical misses", sorted(disallowed))
    return {k: v for k, v in wins.items() if k not in disallowed}


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("nominate", "freeze", "confirm"))
    ap.add_argument("output", type=Path)
    ap.add_argument("--tp", type=int, required=True, choices=(1, 2))
    ap.add_argument("--top", type=int, default=3, choices=(1, 2, 3))
    ap.add_argument("--runs", nargs=2, type=Path)
    ap.add_argument("--single", nargs=2, type=Path)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.action == "confirm":
        hip = confirm(a.folder, a.tp, "hip", a.routes, verify=a.verify)
        compiled = confirm(a.folder, a.tp, "compiled", a.routes, verify=a.verify)
        result = {k: v for k, v in hip.items() if compiled.get(k) == v}
        print("Qualified", len(result), "ordered shapes")
    else:
        plan = json.loads(a.plan.read_bytes())
        result = (
            shortlist(plan, a.runs, a.tp, a.top)
            if a.action == "nominate"
            else select(plan, a.runs, a.single)
        )
    if a.verify:
        assert result == json.loads(a.output.read_bytes())
    else:
        save(a.output, result)
