"""Rank both short-K implementations and challenge frozen choices on new data."""

from pathlib import Path
from statistics import median
from itertools import permutations
from collections import Counter
import argparse, json, math

from .review import records, prepare
from hc_gated.review import comparison, save


def rank(plan, files, tp):
    measurements = {k: [] for k in plan}
    assert len(files) == 2
    for i, path in enumerate(files):
        ordered = {k: [] for k in plan}
        metrics = {k: [] for k in plan}
        for r in records(path):
            key = r["key"]
            assert (
                r["mode"] == "screen"
                and r["tp"] == tp
                and r["rank"] == (i if tp == 2 else 0)
            )
            assert r["reverse"] == (i == 1)
            assert r["layers"] == 24 and r["rounds"] >= 6
            assert len(r["errors"]) == len(r["specs"]) + 2 and max(r["errors"]) < 0.008
            assert all(math.isfinite(t) and t >= 0 for t in r["errors"])
            times = r["times"]["rotate"]
            assert len(times) == len(r["errors"]) and all(
                len(v) == r["rounds"] for v in times
            )
            ctrl = min(median(v) for v in times[:2])
            ordered[key].extend(r["specs"])
            metrics[key].extend(median(v) / ctrl for v in times[2:])
        assert ordered == plan
        for key, row in metrics.items():
            measurements[key].append(row)
    return {
        key: [
            (max(v), cfg)
            for cfg, v in zip(plan[key], zip(*samples, strict=True), strict=True)
        ]
        for key, samples in measurements.items()
    }


def nominate(a):
    results = rank(json.loads(a.plan.read_bytes()), a.runs, a.tp)
    if a.before:
        if a.base:
            raise ValueError("Choose the discovery grid or an incumbent")
        prev = json.loads(a.before.read_bytes())
        out = {}
        for key, values in sorted(results.items()):
            arch, m, part = key.split("/")
            assert part == "down"
            full = f"{arch}/{m}/shared"
            (incumbent,) = prev[full]
            best, cfg = min(values, key=lambda p: p[0])
            print(key, round(100 * (1 - best), 2), cfg["lanes"], cfg["cols"])
            out[full] = [incumbent, dict(up=incumbent["up"], down=cfg)]
        return out
    assert a.base and a.ordinary
    normal = rank(json.loads(a.base.read_bytes()), a.ordinary, a.tp)
    for key, v in results.items():
        normal[key].extend(v)
    ranked = {}
    for key, values in sorted(normal.items()):
        ordered = sorted(values, key=lambda kv: kv[0])
        ranked[key] = [v for _, v in ordered[:3]]
        print(
            key,
            round(100 * (1 - ordered[0][0]), 2),
            sum("lanes" in s for s in ranked[key]),
        )
    return prepare(ranked)


def compare(a):
    plan = json.loads(a.plan.read_bytes())
    outcomes = {k: [] for k in plan}
    worst = {k: [] for k in plan}
    for layers, paths in [(1, a.single), (40, a.runs)]:
        assert len(paths) == 2
        for i, path in enumerate(paths):
            rows = records(path)
            assert len(rows) == len(plan) and {r["key"] for r in rows} == set(plan)
            for r in rows:
                key = r["key"]
                assert r["mode"] == "challenge" and r["specs"] == plan[key]
                assert r["tp"] == a.tp and r["rank"] == (i if a.tp == 2 else 0)
                assert r["layers"] == layers and r["reverse"] == (i == 1)
                assert len(r["errors"]) == 4 and max(r["errors"]) < 0.008
                assert all(math.isfinite(t) and t >= 0 for t in r["errors"])
                assert r["rounds"] == 24 and Counter(
                    map(tuple, r["orders"])
                ) == Counter(permutations(range(4)))
                assert set(r["times"]) == (
                    {"rotate"} if layers > 1 else {"read", "warm"}
                )
                for mode, times in r["times"].items():
                    assert len(times) == 4 and all(
                        len(v) == 24 and all(0 < t < 1e6 for t in v) for v in times
                    )
                    gain, wins, direction = map(
                        min, zip(*(comparison(r, mode, 3, j) for j in range(3)))
                    )
                    outcomes[key].append(gain >= 0.01 and wins >= 18 and direction > 0)
                    worst[key].append(gain)
    answer = {}
    for key, choices in sorted(plan.items()):
        success = all(outcomes[key])
        print(key, success, round(100 * min(worst[key]), 2), sum(outcomes[key]))
        answer[key] = [choices[int(success)]]
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("nominate", "compare"))
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--before", type=Path)
    p.add_argument("--tp", type=int, choices=(1, 2), required=True)
    p.add_argument("--runs", nargs=2, type=Path, required=True)
    p.add_argument("--single", nargs=2, type=Path)
    p.add_argument("--ordinary", nargs=2, type=Path)
    a = p.parse_args()
    save(a.out, nominate(a) if a.mode == "nominate" else compare(a))
