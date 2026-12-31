"""Qualify a two-stage Qwen4 shared expert against stock and the single projections."""

import argparse
import csv
from collections import Counter
from itertools import permutations, product
import io
import json
from pathlib import Path
import math
from statistics import median, mean
from hc_gated.review import packed, save, comparison, score


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate(files, mode, plan, layers):
    assert len(files) == 2
    result = {}
    for index, p in enumerate(files):
        rows = records(p)
        assert len(rows) == len(plan) and {r["key"] for r in rows} == set(plan)
        for r in rows:
            key = r["key"]
            assert (
                r["specs"] == plan[key] and r["mode"] == mode and r["layers"] == layers
            )
            assert r["reverse"] == (index == 1) and len(r["source_sha"]) == 64
            pair = result.setdefault(key, [])
            if pair:
                assert (
                    pair[0]["source_sha"] == r["source_sha"]
                    and pair[0]["seed"] != r["seed"]
                )
                assert pair[0]["control"] == r["control"]
            pair.append(r)
            r["aa"] = True
            rounds = r["rounds"]
            count = 3 + len(plan[key])
            assert len(r["errors"]) == count and max(r["errors"]) < 0.008
            assert r["errors"][0] == r["errors"][1] == 0
            assert all(math.isfinite(t) and t >= 0 for t in r["errors"])
            assert len(r["orders"]) == rounds and all(
                sorted(q) == list(range(count)) for q in r["orders"]
            )
            assert set(r["times"]) == ({"rotate"} if layers > 1 else {"read", "warm"})
            for values in r["times"].values():
                assert len(values) == count and all(
                    len(seq) == rounds and all(0 < t < 1e6 for t in seq)
                    for seq in values
                )
            if mode == "confirm":
                assert count == 4 and rounds >= 24 and rounds % 24 == 0
                assert Counter(map(tuple, r["orders"])) == Counter(
                    list(permutations(range(4))) * (rounds // 24)
                )
    return result


def prepare(stage):
    assert len(stage) == 16
    arch = next(iter(stage)).split("/")[0]
    choices = {}
    for m in range(1, 9):
        prefix = f"{arch}/{m}/"
        up = stage[prefix + "up"]
        down = stage[prefix + "down"]
        assert len(up) == len(down) == 3
        choices[prefix + "shared"] = [
            dict(up=a, down=b) for a, b in product([None] + up, [None] + down) if a or b
        ]
    return choices


def freeze(args, plan):
    entries = validate(args.runs, "joint", plan, 40)
    singles = validate(args.single, "joint", plan, 1) if args.single else None
    out = {}
    for key, rows in entries.items():

        def level(j):
            repeated = [score(r, j + 3) for r in rows]
            single = [score(r, j + 3) for r in singles[key]] if singles else repeated
            return min(repeated + single) + 0.1 * mean(repeated) + 0.05 * mean(single)

        best = max(range(len(plan[key])), key=level)
        print(key, round(100 * level(best), 1), best)
        out[key] = [plan[key][best]]
    return out


def stats(pair, phase):
    estimates = []
    for row in pair:
        times = [median(v) for v in row["times"][phase]]
        drift = abs(1 - times[0] / times[1])
        threshold = max(0.01, 2 * drift)
        gains = [comparison(row, phase, 3, i) for i in range(3)]
        gain, wins, direction = map(min, zip(*gains))
        estimates.append(
            dict(
                stock_us=mean(times[:2]),
                independent_us=times[2],
                trial_us=times[3],
                drift_pct=100 * drift,
                min_gain_pct=gain * 100,
                min_wins=wins,
                min_ordered_pct=direction * 100,
                passed=gain >= threshold
                and wins >= 0.75 * row["rounds"]
                and direction > 0,
            )
        )
    summary = {}
    for key in estimates[0]:
        cells = [e[key] for e in estimates]
        agg = (
            all
            if key == "passed"
            else max
            if key == "drift_pct"
            else min
            if key.startswith("min_")
            else mean
        )
        summary[key] = agg(cells)
    for name in ("stock", "independent"):
        summary[name + "_saved_pct"] = 100 * (
            1 - summary["trial_us"] / summary[name + "_us"]
        )
    return {phase + "_" + k: v for k, v in summary.items()}


def publish(args, plan):
    wide = getattr(args, "wide", ())
    if wide:
        assert plan and len(plan) <= len(wide) and min(wide) >= 16
    else:
        assert len(plan) == 8 or (getattr(args, "subset", False) and 0 < len(plan) < 8)
    control = json.loads(args.routes.read_bytes())
    single = validate(args.single, "confirm", plan, 1)
    rot = validate(args.runs, "confirm", plan, 40)
    active = {}
    data = []
    for key, pair in sorted(rot.items()):
        arch, t, scope = key.split("/")
        m = int(t)
        assert scope == "shared" and (m in wide if wide else 1 <= m <= 8)
        pitch = 2048 if arch == "gfx1201" else 2112
        tp = pair[0].get("tp", 1)
        assert all(v.get("tp", 1) == tp for v in pair + single[key])
        width = 512 // tp
        target = f"{arch}/{m}/{2 * width}/2048/{pitch}"
        expected = [
            control.get(target),
            control.get(f"{arch}/{m}/2048/{width}/{width}"),
        ]
        full = pair + single[key]
        assert all(r["control"] == expected for r in full)
        assert len({v["seed"] for v in full}) == 4
        results = {
            **stats(pair, "rotate"),
            **stats(single[key], "read"),
            **stats(single[key], "warm"),
        }
        passed = all(results[phase + "_passed"] for phase in ("rotate", "read", "warm"))
        (spec,) = plan[key]
        if passed:
            active[target] = spec
        row = dict(
            arch=arch,
            tp=tp,
            m=m,
            key=target,
            up=bool(spec["up"]),
            down=bool(spec["down"]),
            prior=packed(expected),
            spec=packed(spec),
            status="selected" if passed else "independent",
            weights=any(r["weights"] for r in pair),
            actual=any(r["actual"] for r in pair),
            layers=40,
            rounds=min(v["rounds"] for v in full),
            max_l2=max(v["errors"][3] for v in full),
            **results,
            single="|".join(f.name for f in args.single),
            rotate="|".join(f.name for f in args.runs),
        )
        data.append(row)
        print(
            arch,
            m,
            row["status"],
            *(
                round(row[q], 2)
                for q in (
                    "rotate_stock_us",
                    "rotate_independent_us",
                    "rotate_trial_us",
                    "rotate_min_gain_pct",
                )
            ),
        )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=data[0])
    writer.writeheader()
    writer.writerows(data)
    raw = stream.getvalue().encode()
    if args.verify:
        assert raw == args.csv.read_bytes()
    else:
        args.csv.write_bytes(raw)
    return active


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "freeze", "publish"))
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs=2)
    p.add_argument("--single", type=Path, nargs=2)
    p.add_argument("--routes", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    plan = json.loads(a.plan.read_bytes())
    if a.mode == "prepare":
        result = prepare(plan)
    elif a.mode == "freeze":
        result = freeze(a, plan)
    else:
        result = publish(a, plan)
    if a.verify:
        assert result == json.loads(a.out.read_bytes())
    else:
        save(a.out, result)
    print(a.out, len(result))
