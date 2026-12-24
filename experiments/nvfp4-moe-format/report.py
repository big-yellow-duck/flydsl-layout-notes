"""Verify both sweeps and generate the paired timing table. No GPU required."""

import argparse
import csv
import gzip
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("bf16", "one", "two"),
    ("bf16", "two", "four"),
    ("dot", "materialize", "arith16"),
    ("dot", "arith16", "reg16"),
    ("dot", "reg16", "palette16"),
]
SHAPES = {
    "Qwen4": (2048, 512, 256, 8),
    "Qwen3": (2048, 768, 128, 8),
    "Qwen3.8": (2560, 640, 512, 10),
    "Inkling": (2304, 1152, 128, 8),
    "Gemma4": (2816, 704, 128, 8),
}


def load(path, tasks, rounds):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        report = json.load(stream)
    cases = {}
    for case in report["cases"]:
        task, model, projection, pattern = (
            case[field] for field in ("task", "model", "projection", "pattern")
        )
        key = task, model, projection, pattern
        assert key not in cases and task in tasks, key
        h, i, e, top = SHAPES[model]
        assert projection in ("gate_up", "down") and pattern in ("distinct", "repeated")
        assert (case["n"], case["k"]) == (
            (2 * i, h) if projection == "gate_up" else (h, i)
        )
        assert case["experts"] == e
        ids = case["ids"]
        assert len(set(ids)) == top and min(ids) >= 0 and max(ids) < e
        assert ids == ids[:top] * (2 if pattern == "repeated" else 1)
        for method, samples in case["us"].items():
            assert len(samples) == rounds and all(0 < t < float("inf") for t in samples)
            assert round(statistics.median(samples), 3) == case["median_us"][method]
        cases[key] = case
    assert len(cases) == len(SHAPES) * 4 * len(tasks)
    return report["environment"], cases


def metrics(r, a, b):
    x, y = r["us"][a], r["us"][b]
    before, after = statistics.median(x), statistics.median(y)
    return (
        before,
        after,
        100 * (1 - after / before),
        sum(v < u for u, v in zip(x, y, strict=True)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", type=Path, default=ROOT / "results/all.json.gz")
    parser.add_argument("--paired", type=Path, default=ROOT / "results/paired.json.gz")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    env, wide = load(args.all, {"bf16", "dot"}, 24)
    paired_env, pairs = load(args.paired, {f"{t}_{b}" for t, _, b in STEPS}, 20)
    assert env == paired_env
    print(env)
    table = []
    failures = []
    for task, a, b in STEPS:
        delta = []
        counts = []
        for key, row in wide.items():
            if key[0] != task:
                continue
            _, model, projection, pattern = key
            match = pairs[(f"{task}_{b}", *key[1:])]
            assert match["seed"] == row["seed"] and match["ids"] == row["ids"]
            assert set(match["us"]) == {a, b}
            before, after, pct, wins = metrics(match, a, b)
            wide_pct = metrics(row, a, b)[2]
            if pct <= 0 or wins < 18 or wide_pct <= 0:
                failures.append((key, a, b))
            delta.append(pct)
            counts.append(wins)
            table.append(
                [
                    task,
                    model,
                    projection,
                    pattern,
                    a,
                    b,
                    round(before, 3),
                    round(after, 3),
                    round(pct, 3),
                    wins,
                    round(wide_pct, 3),
                ]
            )
        print(
            f"{a} -> {b}   {min(delta):.2f} / {statistics.median(delta):.2f} / {max(delta):.2f}%   {sum(counts)}/400 rounds"
        )
    if args.csv:
        with args.csv.open("w") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "task",
                    "model",
                    "projection",
                    "pattern",
                    "baseline",
                    "candidate",
                    "baseline_us",
                    "candidate_us",
                    "saved_pct",
                    "wins_of_20",
                    "sweep_saved_pct",
                ]
            )
            writer.writerows(table)
    if failures:
        raise SystemExit(f"Progression failed on {failures}")


if __name__ == "__main__":
    main()
